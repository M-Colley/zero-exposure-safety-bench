"""Study configuration. Everything that defines a study is declared here and validated on load."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Literal

import yaml
from pydantic import BaseModel, Field, model_validator

from zesb.review.items import STRICT
from zesb.review.masking import MaskStyle
from zesb.schemas import SafeError

Unit = Field(ge=0.0, le=1.0)


class Setup(BaseModel):
    """One configuration of the review interface.

    ``show_advice: false`` with ``reveal_cost: null`` (no original available) measures what people
    see in the masked photo alone.
    """

    model_config = STRICT

    style: MaskStyle
    strength: float = Field(default=0.0, ge=0.0, le=1.0)
    show_uncertainty: bool = False
    reveal_cost: int | None = Field(default=0, ge=0)
    show_advice: bool = True

    def same_view(self, other: Setup) -> bool:
        """Whether both setups use the same masking style and the same advice display."""
        return (self.style, self.show_uncertainty) == (other.style, other.show_uncertainty)


class Points(BaseModel):
    """Points per decision. A missed target costs more than a false alarm."""

    model_config = STRICT

    correct: int = Field(default=10, gt=0)
    miss: int = Field(default=-20, lt=0)
    false_alarm: int = Field(default=-10, lt=0)

    @model_validator(mode="after")
    def _check(self) -> Points:
        if self.miss >= self.false_alarm:
            raise ValueError("a miss must cost more than a false alarm")
        return self


class BlockPlan(BaseModel):
    """Trials of one block. Item sampling fixes the accuracy of the AI decisions exactly."""

    model_config = STRICT

    trials: int = Field(gt=0)
    ai_accuracy: float = Unit
    source: str

    @model_validator(mode="after")
    def _check(self) -> BlockPlan:
        errors = self.trials * (1.0 - self.ai_accuracy)
        if abs(errors - round(errors)) > 1e-9:
            raise ValueError("trials x (1 - ai_accuracy) must be a whole number of AI errors")
        return self

    @property
    def errors(self) -> int:
        """Number of trials with a wrong AI decision."""
        return round(self.trials * (1.0 - self.ai_accuracy))


class DesignSpace(BaseModel):
    """Setups the optimiser may propose. All combinations are enumerated.

    ``ranges`` limits the strength of single styles, for example ``{blur: [0.3, 1.0]}``.
    """

    model_config = STRICT

    styles: list[MaskStyle] = Field(min_length=1)
    strengths: list[float] = Field(min_length=2)
    show_uncertainty: list[bool] = Field(min_length=1)
    reveal_costs: list[int] = Field(min_length=1)
    ranges: dict[MaskStyle, tuple[float, float]] = Field(default_factory=dict)

    @model_validator(mode="after")
    def _check(self) -> DesignSpace:
        if MaskStyle.NONE in self.styles:
            raise ValueError("the unmasked view is measured in the baseline block")
        for style in self.styles:
            if len(self.strengths_of(style)) < 2:
                raise ValueError(f"the style {style.value} needs at least two strengths")
        return self

    def strengths_of(self, style: MaskStyle) -> list[float]:
        """Allowed strengths of a style."""
        low, high = self.ranges.get(style, (0.0, 1.0))
        return [s for s in self.strengths if low - 1e-9 <= s <= high + 1e-9]

    def within(self, limits: dict[MaskStyle, tuple[float, float]]) -> DesignSpace:
        """The same space without strengths outside the given limits."""
        ranges = {}
        for style in self.styles:
            low, high = self.ranges.get(style, (0.0, 1.0))
            ranges[style] = (max(low, limits[style][0]), min(high, limits[style][1]))
        return DesignSpace.model_validate(self.model_dump() | {"ranges": ranges})

    def setups(self) -> list[Setup]:
        """Every setup in the space."""
        return [
            Setup(style=style, strength=strength, show_uncertainty=shown, reveal_cost=cost)
            for style in self.styles
            for strength in self.strengths_of(style)
            for shown in self.show_uncertainty
            for cost in self.reveal_costs
        ]


class OptimisationSession(BaseModel):
    """Session 1: unmasked baseline, then one setup per block chosen for each participant.

    ``fixed`` replaces the optimiser by a given list of setups in rotated order. It serves
    prototype reviews and is the fallback when the optimiser cannot be used.
    """

    model_config = STRICT

    space: DesignSpace
    block: BlockPlan
    blocks: int = Field(default=15, gt=0)
    initial: int = Field(default=8, gt=0)
    fixed: list[Setup] = Field(default_factory=list)

    @model_validator(mode="after")
    def _check(self) -> OptimisationSession:
        if self.initial > self.blocks:
            raise ValueError("initial designs must not exceed the number of blocks")
        if self.fixed and len(self.fixed) != self.blocks:
            raise ValueError("a fixed list needs one setup per block")
        return self


class TestSession(BaseModel):
    """Session 2: fixed setups in counterbalanced blocks, repeated in every phase.

    ``personal: model`` takes the personal setup from the model over all people. With few trials
    per person, this is often the group setup. ``personal: choice`` lets each person choose
    between the best setups of all styles that keep the accuracy within the tolerance.

    ``match_exposure`` gives ``standard`` the reveal cost of the group setup and the strength at
    which the model predicts the same exposure. Without it, a difference between both setups can
    come from the amount of detail alone. Two rules make the comparison possible. All styles are
    limited to the strengths that the style of ``standard`` can produce. The selected setups
    differ from ``standard`` in style or advice display.
    """

    __test__ = False
    model_config = STRICT

    phases: list[BlockPlan] = Field(min_length=1)
    standard: Setup
    personal: Literal["model", "choice"] = "model"
    match_exposure: bool = False
    earliest_day: int = Field(default=6, ge=0)
    latest_day: int = Field(default=12, ge=0)


class Payment(BaseModel):
    """Payments per person in pounds, checked against the budget at the highest bonus."""

    model_config = STRICT

    session_1: float = Field(ge=0.0)
    session_2: float = Field(ge=0.0)
    completion: float = Field(default=0.0, ge=0.0)
    max_bonus: float = Field(default=0.0, ge=0.0)
    participants: int = Field(gt=0)
    pilots: int = Field(default=0, ge=0)
    budget: float = Field(gt=0.0)

    @property
    def highest(self) -> float:
        """Payment for both sessions with the full bonus."""
        return self.session_1 + self.session_2 + self.completion + self.max_bonus

    @model_validator(mode="after")
    def _check(self) -> Payment:
        total = self.highest * (self.participants + self.pilots)
        if total > self.budget + 1e-9:
            raise ValueError(f"highest total payment {total:.2f} exceeds {self.budget:.2f}")
        return self


def _merged(base: dict[str, Any], changes: dict[str, Any]) -> dict[str, Any]:
    """Base settings with changes applied key by key at every level."""
    return base | {
        key: _merged(base[key], value)
        if isinstance(value, dict) and isinstance(base.get(key), dict)
        else value
        for key, value in changes.items()
    }


def _settings(path: Path) -> dict[str, Any]:
    """Settings of a file, on top of those of the file that it extends."""
    raw: dict[str, Any] = yaml.safe_load(path.read_text(encoding="utf-8"))
    base = raw.pop("extends", None)
    return _merged(_settings(path.parent / base), raw) if base else raw


class StudyConfig(BaseModel):
    """A complete study."""

    model_config = STRICT

    name: str
    version: str
    seed: int
    labels: Path
    data: Path
    texts: list[Path] = Field(min_length=1)
    email_domains: list[str] = Field(min_length=1)
    blocked_domains: list[str] = Field(default_factory=list)
    points: Points = Points()
    practice: BlockPlan
    session_1: OptimisationSession
    session_2: TestSession
    accuracy_tolerance: float = Unit
    payment: Payment

    @model_validator(mode="after")
    def _check(self) -> StudyConfig:
        space, standard = self.session_1.space, self.session_2.standard
        if self.session_2.match_exposure and all(s.same_view(standard) for s in space.setups()):
            raise ValueError("match_exposure needs a second style or advice display")
        return self

    @classmethod
    def load(cls, path: Path) -> StudyConfig:
        """Read a study from YAML. Relative paths start at the folder of the file.

        ``texts`` is a folder or a list of folders. The first folder that has a file provides it.

        ``extends: study.yaml`` takes all settings from another file in the same folder, so that
        a variant such as a pilot only lists its differences. The other file can extend a third one.
        """
        try:
            raw = _settings(path)
            for key in ("labels", "data"):
                raw[key] = path.parent / raw[key]
            texts = raw["texts"]
            raw["texts"] = [path.parent / t for t in ([texts] if isinstance(texts, str) else texts)]
            return cls.model_validate(raw)
        except RecursionError:
            raise SafeError("Invalid study configuration: files extend each other") from None
        except (OSError, ValueError, KeyError, TypeError, AttributeError, yaml.YAMLError) as exc:
            raise SafeError(f"Invalid study configuration: {exc}") from None
