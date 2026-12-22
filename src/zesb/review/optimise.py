"""Human-in-the-loop multi-objective Bayesian optimisation of the review interface.

During session 1 every participant gets a personal model that sees only this person's blocks.
After session 1 one model over all participants shares information between people. It gives the
best setup for the group and, by partial pooling, the best setup for each participant.

Three objectives are optimised: low exposure, high accuracy with AI advice, and short decision
time. A photo contributes its visible detail to exposure, and a revealed photo contributes 1.
"""

from __future__ import annotations

import logging
import math
from collections.abc import Sequence
from typing import Any

import numpy as np
from numpy.typing import NDArray
from pydantic import BaseModel, Field

from zesb.review.config import DesignSpace, OptimisationSession, Setup
from zesb.review.items import STRICT
from zesb.review.masking import MaskStyle

logger = logging.getLogger(__name__)

OBJECTIVES = ("exposure", "accuracy", "log_time")
REFERENCE = (-1.0, 0.5, -math.log(20.0))
"""Worst acceptable outcome: full exposure, guessing, and 20 s per decision (maximised scale)."""
MC_SAMPLES = 128
PERSON_LENGTHSCALE = 0.05


class BlockResult(BaseModel):
    """Outcome of one block of trials under one setup."""

    model_config = STRICT

    setup: Setup
    block: int = Field(ge=0)
    trials: int = Field(gt=0)
    correct: int = Field(ge=0)
    revealed: int = Field(ge=0)
    log_time_mean: float
    log_time_sd: float = Field(ge=0.0)
    visible_detail: float = Field(ge=0.0, le=1.0)

    @property
    def exposure(self) -> float:
        """Mean visible detail per photo; 1 for unmasked and for revealed photos."""
        share = self.revealed / self.trials
        return self.visible_detail * (1.0 - share) + share

    def objectives(self) -> tuple[list[float], list[float]]:
        """Objectives on a scale to maximise, and the sampling variance of each mean.

        Shares use one added success and failure, so a perfect block keeps some uncertainty.
        """
        n = self.trials
        hit = (self.correct + 1) / (n + 2)
        shown = (self.revealed + 1) / (n + 2)
        return (
            [-self.exposure, self.correct / n, -self.log_time_mean],
            [
                max((1.0 - self.visible_detail) ** 2 * shown * (1.0 - shown) / n, 1e-5),
                hit * (1.0 - hit) / n,
                max(self.log_time_sd**2 / n, 1e-4),
            ],
        )


class Estimate(BaseModel):
    """A setup with its predicted outcomes."""

    model_config = STRICT

    setup: Setup
    exposure: float
    accuracy: float
    log_time: float


class Selection(BaseModel):
    """Chosen setup, the Pareto set it comes from, and the accuracy it had to keep."""

    model_config = STRICT

    chosen: Estimate
    within_tolerance: bool
    required_accuracy: float
    pareto: list[Estimate]


class Encoder:
    """Numeric design matrix: style, uncertainty display, strength, reveal cost."""

    def __init__(self, space: DesignSpace) -> None:
        self.styles = [*space.styles, MaskStyle.NONE]
        self.max_cost = max(*space.reveal_costs, 1)

    def __call__(self, setups: Sequence[Setup]) -> NDArray[np.float64]:
        return np.array(
            [
                [
                    self.styles.index(s.style),
                    float(s.show_uncertainty),
                    s.strength,
                    (s.reveal_cost or 0) / self.max_cost,
                ]
                for s in setups
            ],
            dtype=np.float64,
        )


def initial_setups(space: DesignSpace, count: int, seed: int) -> list[Setup]:
    """Scrambled Sobol points on the grid of setups, different and in random order per seed.

    Order effects therefore average out across participants instead of favouring one setup.
    """
    from scipy.stats import qmc

    points = qmc.Sobol(d=4, scramble=True, rng=seed).random_base2(
        math.ceil(math.log2(max(count, 2)))
    )[:count]
    np.random.default_rng(seed).shuffle(points)

    def pick(options: Sequence[Any], u: float) -> Any:
        return options[int(u * len(options))]

    setups = []
    for point in points:
        style = pick(space.styles, point[0])
        setups.append(
            Setup(
                style=style,
                strength=pick(space.strengths_of(style), point[1]),
                show_uncertainty=pick(space.show_uncertainty, point[2]),
                reveal_cost=pick(space.reveal_costs, point[3]),
            )
        )
    return setups


def _tensors(x: NDArray[np.float64], blocks: Sequence[BlockResult]) -> tuple[Any, Any, Any]:
    import torch

    values, variances = zip(*(b.objectives() for b in blocks), strict=True)
    x_, y_, noise = (torch.tensor(v, dtype=torch.double) for v in (x, values, variances))
    return x_, y_, noise


def fit(model: Any) -> Any:
    """Fit the hyperparameters. Adam takes over when L-BFGS stops abnormally."""
    from botorch.exceptions.errors import ModelFittingError
    from botorch.fit import fit_gpytorch_mll
    from botorch.optim.fit import fit_gpytorch_mll_torch
    from gpytorch.mlls import ExactMarginalLogLikelihood

    likelihood = ExactMarginalLogLikelihood(model.likelihood, model)
    try:
        fit_gpytorch_mll(likelihood)
    except ModelFittingError:
        fit_gpytorch_mll_torch(likelihood, step_limit=500)
    return model.eval()


def propose(
    history: Sequence[BlockResult], session: OptimisationSession, seed: int
) -> tuple[Setup, str]:
    """Setup for the next block and the way it was chosen.

    The first blocks are space-filling (``initial``), later ones come from the model of this
    participant (``model``). If the model cannot be computed, the block continues the
    space-filling sequence (``fallback``), so a numerical problem never stops a session.
    """
    number = len(history)
    if number < session.initial:
        return initial_setups(session.space, session.initial, seed)[number], "initial"
    try:
        return _model_based(history, session.space, seed), "model"
    except (RuntimeError, ValueError, ArithmeticError) as exc:
        logger.warning("Block %d continues without a model: %s", number + 1, type(exc).__name__)
        return initial_setups(session.space, session.blocks, seed + 1)[number], "fallback"


def _model_based(history: Sequence[BlockResult], space: DesignSpace, seed: int) -> Setup:
    """Setup with the largest expected gain in hypervolume over the setups seen so far."""
    import torch
    from botorch.acquisition.multi_objective.logei import qLogNoisyExpectedHypervolumeImprovement
    from botorch.models.gp_regression_mixed import MixedSingleTaskGP
    from botorch.models.model_list_gp_regression import ModelListGP
    from botorch.optim.optimize import optimize_acqf_discrete
    from botorch.sampling.normal import SobolQMCNormalSampler

    torch.manual_seed(seed + len(history))
    encode = Encoder(space)
    candidates = space.setups()
    x, y, noise = _tensors(encode([b.setup for b in history]), history)
    models = [
        fit(MixedSingleTaskGP(x, y[:, [i]], cat_dims=[0, 1], train_Yvar=noise[:, [i]]))
        for i in range(len(OBJECTIVES))
    ]
    acquisition = qLogNoisyExpectedHypervolumeImprovement(
        model=ModelListGP(*models),
        ref_point=list(REFERENCE),
        X_baseline=x,
        sampler=SobolQMCNormalSampler(torch.Size([MC_SAMPLES]), seed=seed),
        prune_baseline=True,
    )
    encoded = encode(candidates)
    best, _ = optimize_acqf_discrete(
        acquisition, q=1, choices=torch.tensor(encoded), max_batch_size=256
    )
    return candidates[int((encoded == best.numpy()).all(axis=1).argmax())]


class GroupModel:
    """Gaussian processes over setups and participants.

    The covariance is the sum of an effect of the setup shared by all people, a constant
    offset per person, a personal deviation from the shared effect, and a practice effect of
    the block number.
    """

    def __init__(self, space: DesignSpace, data: dict[str, Sequence[BlockResult]]) -> None:
        from botorch.models.gp_regression import SingleTaskGP

        self.space = space
        self.encode = Encoder(space)
        self.candidates = space.setups()
        self.people = {code: float(i) for i, code in enumerate(data)}
        blocks = [block for results in data.values() for block in results]
        self.last_block = max(block.block for block in blocks)
        design = self.encode([block.setup for block in blocks])
        context = [
            [block.block / max(self.last_block, 1), self.people[code]]
            for code, results in data.items()
            for block in results
        ]
        x, y, noise = _tensors(np.hstack([design, np.array(context)]), blocks)
        self.models = [
            fit(
                SingleTaskGP(
                    x, y[:, [i]], train_Yvar=noise[:, [i]], covar_module=self._covariance()
                )
            )
            for i in range(len(OBJECTIVES))
        ]

    @staticmethod
    def _covariance() -> Any:
        import torch
        from botorch.models.kernels import CategoricalKernel
        from botorch.models.utils.gpytorch_modules import get_covar_module_with_dim_scaled_prior
        from gpytorch.kernels import RBFKernel, ScaleKernel
        from gpytorch.priors import GammaPrior

        def scaled(kernel: Any) -> Any:
            # Outcomes are standardised, so the variance components should sum to about 1.
            return ScaleKernel(kernel, outputscale_prior=GammaPrior(1.5, 3.0))

        def continuous() -> Any:
            return get_covar_module_with_dim_scaled_prior(
                ard_num_dims=2, use_rbf_kernel=False, active_dims=[2, 3]
            )

        def categorical() -> Any:
            return CategoricalKernel(
                ard_num_dims=2, active_dims=[0, 1], lengthscale_prior=GammaPrior(3.0, 3.0)
            )

        def setup() -> Any:
            return (
                scaled(continuous()) + scaled(categorical()) + scaled(continuous() * categorical())
            )

        def same_person() -> Any:
            kernel = CategoricalKernel(ard_num_dims=1, active_dims=[5])
            kernel.lengthscale = torch.tensor(PERSON_LENGTHSCALE)
            kernel.raw_lengthscale.requires_grad_(False)
            return kernel

        practice = RBFKernel(active_dims=[4], lengthscale_prior=GammaPrior(3.0, 6.0))
        return setup() + scaled(same_person()) + scaled(same_person() * setup()) + scaled(practice)

    def predict(self, setups: Sequence[Setup], person: str | None) -> NDArray[np.float64]:
        """Expected objectives (maximised scale) after practice, for a person or a new person."""
        import torch

        context = [1.0, self.people[person] if person is not None else -1.0]
        x = torch.tensor(np.hstack([self.encode(setups), np.tile(context, (len(setups), 1))]))
        with torch.no_grad():
            means = [model.posterior(x).mean[:, 0].numpy() for model in self.models]
        return np.stack(means, axis=1)

    def select(self, tolerance: float, person: str | None = None) -> Selection:
        """Pareto-optimal setup with the lowest exposure that keeps accuracy within tolerance.

        Accuracy is compared with the predicted accuracy of the unmasked view. When no setup
        qualifies, the most accurate one is returned and marked as outside the tolerance.
        """
        import torch
        from botorch.utils.multi_objective.pareto import is_non_dominated

        predicted = self.predict(self.candidates, person)
        unmasked = self.predict([Setup(style=MaskStyle.NONE)], person)[0, 1]
        required = float(unmasked - tolerance)
        front = np.flatnonzero(is_non_dominated(torch.tensor(predicted)).numpy())
        allowed = front[predicted[front, 1] >= required]
        chosen = (
            allowed[predicted[allowed, 0].argmax()]
            if len(allowed)
            else front[predicted[front, 1].argmax()]
        )

        return Selection(
            chosen=self._estimate(chosen, predicted),
            within_tolerance=bool(len(allowed)),
            required_accuracy=required,
            pareto=[self._estimate(i, predicted) for i in front],
        )

    def options(self, tolerance: float) -> Selection:
        """Group setup and, in place of the Pareto set, the best allowed setup of each style."""
        group = self.select(tolerance)
        predicted = self.predict(self.candidates, None)
        best: dict[MaskStyle, Estimate] = {}
        for i in np.argsort(-predicted[:, 0], kind="stable"):  # lowest exposure first
            if predicted[i, 1] >= group.required_accuracy:
                best.setdefault(self.candidates[i].style, self._estimate(i, predicted))
        return group.model_copy(update={"pareto": list(best.values()) or [group.chosen]})

    def matched(self, setup: Setup, selection: Selection) -> Selection:
        """The given setup with the reveal cost and the predicted exposure of a selected setup."""
        cost = selection.chosen.setup.reveal_cost
        variants = [
            setup.model_copy(update={"strength": strength, "reveal_cost": cost})
            for strength in self.space.strengths_of(setup.style)
        ]
        predicted = self.predict(variants, None)
        closest = int(np.abs(-predicted[:, 0] - selection.chosen.exposure).argmin())
        estimate = self._estimate(closest, predicted, variants)
        return Selection(
            chosen=estimate,
            within_tolerance=estimate.accuracy >= selection.required_accuracy,
            required_accuracy=selection.required_accuracy,
            pareto=[estimate],
        )

    def _estimate(
        self, i: Any, predicted: NDArray[np.float64], setups: Sequence[Setup] | None = None
    ) -> Estimate:
        exposure, accuracy, log_time = predicted[i]
        return Estimate(
            setup=(setups or self.candidates)[int(i)],
            exposure=float(np.clip(-exposure, 0.0, 1.0)),
            accuracy=float(np.clip(accuracy, 0.0, 1.0)),
            log_time=float(-log_time),
        )
