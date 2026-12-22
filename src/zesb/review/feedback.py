"""Simulation of the feedback loop in which reviewer decisions become training labels.

A classifier starts from verified labels. In every round it advises on new items, reviewers
decide, and their decisions are added as labels. Reviewers who accept wrong advice on masked
photos teach the classifier its own errors. The mitigation has the least certain items of each
round labelled on the original photo.
"""

from __future__ import annotations

import csv
from collections import Counter
from collections.abc import Callable, Mapping, Sequence
from pathlib import Path
from typing import Any

import numpy as np
from numpy.typing import NDArray
from pydantic import BaseModel, Field

from zesb.review.items import STRICT
from zesb.schemas import SafeError

Array = NDArray[Any]


class ReviewRates(BaseModel):
    """Probability that a reviewer's decision is correct, by correctness of the advice."""

    model_config = STRICT

    advice_right: float = Field(ge=0.0, le=1.0)
    advice_wrong: float = Field(ge=0.0, le=1.0)


def observed_rates(trials: Path) -> dict[str, ReviewRates]:
    """Rates per condition of session 2 from an exported trial table, plus perfect review."""
    seen: Counter[tuple[str, str]] = Counter()
    correct: Counter[tuple[str, str]] = Counter()
    with trials.open(encoding="utf-8", newline="") as handle:
        for row in csv.DictReader(handle):
            if row["session"] == "2" and row["phase"] != "practice":
                cell = (row["condition"], row["advice_correct"])
                seen[cell] += 1
                correct[cell] += int(row["correct"])
    conditions = list(dict.fromkeys(condition for condition, _ in seen))
    if not conditions or any(seen[c, kind] == 0 for c in conditions for kind in "01"):
        raise SafeError("Every condition needs session 2 trials with right and with wrong advice")
    rates = {
        c: ReviewRates(
            advice_right=correct[c, "1"] / seen[c, "1"], advice_wrong=correct[c, "0"] / seen[c, "0"]
        )
        for c in conditions
    }
    return {"perfect": ReviewRates(advice_right=1.0, advice_wrong=1.0)} | rates


class LoopSettings(BaseModel):
    """Size of the simulated loop."""

    model_config = STRICT

    seed_labels: int = Field(default=100, gt=1)
    rounds: int = Field(default=8, gt=0)
    items_per_round: int = Field(default=300, gt=0)
    verified_share: float = Field(default=0.0, ge=0.0, le=1.0)


def logistic_model() -> Any:
    """Default classifier for decisions on frozen embeddings."""
    from sklearn.linear_model import LogisticRegression

    return LogisticRegression(C=10.0, max_iter=2000)


class AutoGluonModel:
    """AutoGluon ensemble with the scikit-learn interface that the simulation uses."""

    def __init__(self, time_limit: int = 60) -> None:
        self.time_limit = time_limit

    def _frame(self, x: Array) -> Any:
        import pandas as pd

        return pd.DataFrame(x, columns=[f"e{i}" for i in range(x.shape[1])])

    def fit(self, x: Array, y: Array) -> AutoGluonModel:
        """Train on embeddings and binary labels."""
        import tempfile

        from autogluon.tabular import TabularPredictor

        frame = self._frame(x).assign(label=y)
        self.predictor = TabularPredictor(
            label="label", path=tempfile.mkdtemp(), verbosity=0, problem_type="binary"
        ).fit(frame, time_limit=self.time_limit)
        return self

    def predict_proba(self, x: Array) -> Array:
        """Class probabilities in the order 0, 1."""
        return np.asarray(self.predictor.predict_proba(self._frame(x))[[0, 1]])


def run_loop(
    features: Array,
    target: Array,
    test: tuple[Array, Array],
    rates: ReviewRates,
    settings: LoopSettings,
    seed: int,
    make_model: Callable[[], Any] = logistic_model,
) -> list[dict[str, float]]:
    """Accuracy on unseen items and share of wrong training labels after every round."""
    rng = np.random.default_rng(seed)
    order = rng.permutation(len(target))
    known, rest = order[: settings.seed_labels], order[settings.seed_labels :]
    labels = target[known].copy()
    history = []
    for number in range(settings.rounds + 1):
        model = make_model().fit(features[known], labels)
        predicted = np.asarray(model.predict_proba(test[0]))[:, 1] > 0.5
        history.append(
            {
                "round": float(number),
                "accuracy": float((predicted == test[1]).mean()),
                "missed": float((~predicted[test[1] == 1]).mean()),
                "wrong_labels": float((labels != target[known]).mean()),
                "labels": float(len(labels)),
            }
        )
        batch, rest = rest[: settings.items_per_round], rest[settings.items_per_round :]
        if number == settings.rounds or len(batch) == 0:
            break
        score = np.asarray(model.predict_proba(features[batch]))[:, 1]
        advice = (score > 0.5).astype(target.dtype)
        right = advice == target[batch]
        chance = np.where(right, rates.advice_right, rates.advice_wrong)
        verified = np.zeros(len(batch), dtype=bool)
        count = round(settings.verified_share * len(batch))
        verified[np.argsort(np.abs(score - 0.5))[:count]] = True
        correct = verified | (rng.random(len(batch)) < chance)
        known = np.concatenate([known, batch])
        labels = np.concatenate([labels, np.where(correct, target[batch], 1 - target[batch])])
    return history


def compare_loops(
    features: Array,
    target: Array,
    test: tuple[Array, Array],
    conditions: Mapping[str, ReviewRates],
    settings: Sequence[LoopSettings],
    seeds: int = 10,
    make_model: Callable[[], Any] = logistic_model,
) -> list[dict[str, Any]]:
    """Run the loop for several review conditions and settings with the same item orders."""
    return [
        {"condition": name, "verified_share": setting.verified_share, "seed": seed, **row}
        for setting in settings
        for name, rates in conditions.items()
        for seed in range(seeds)
        for row in run_loop(features, target, test, rates, setting, seed, make_model)
    ]
