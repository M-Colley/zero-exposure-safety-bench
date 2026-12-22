"""Simulated reviewers for dry runs, tests and comparisons of optimiser settings.

A reviewer combines noisy evidence from the visible photo with the AI advice, weighted by the
accuracy this reviewer ascribes to the AI. All parameters are assumptions. Simulated data check
software and design choices and support no claim about people.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Any

import numpy as np

from zesb.review.config import Points, Setup
from zesb.review.engine import Engine
from zesb.review.masking import MASKED_STYLES, MaskStyle
from zesb.review.store import IdentityStore


def _logistic(x: float) -> float:
    return 1.0 / (1.0 + math.exp(-max(-50.0, min(50.0, x))))


@dataclass
class Reviewer:
    """Bayesian observer with individual sensitivity, need for detail, speed and trust."""

    rng: np.random.Generator
    points: Points = field(default_factory=Points)

    def __post_init__(self) -> None:
        draw = self.rng.normal
        self.sensitivity = max(1.5, draw(3.6, 0.5))
        self.hard_photo = 0.65  # photos that the AI gets wrong are harder for people as well
        self.need = {style: float(np.exp(draw(0.0, 0.45))) for style in MASKED_STYLES}
        self.right, self.wrong = 8.0, 2.0  # pseudo-counts behind the ascribed AI accuracy
        self.memory = 0.97
        self.lapse = 0.02
        self.log_seconds = draw(math.log(4.0), 0.25)

    def _separation(self, setup: Setup, detail: float, advice_correct: bool) -> float:
        d = self.sensitivity * (1.0 if advice_correct else self.hard_photo)
        return d if setup.style is MaskStyle.NONE else d * detail ** self.need[setup.style]

    def _value(self, p_target: float) -> float:
        """Expected points of the better decision."""
        gain = self.points
        flag = p_target * gain.correct + (1 - p_target) * gain.false_alarm
        clear = (1 - p_target) * gain.correct + p_target * gain.miss
        return max(flag, clear)

    def review(
        self,
        setup: Setup,
        detail: float,
        target: bool,
        advised_flag: bool,
        uncertain: bool,
        block: int = 0,
    ) -> tuple[bool, float | None, float]:
        """Decision, time of the reveal in ms if there was one, and decision time in ms."""
        correct_advice = advised_flag == target
        noise = float(self.rng.normal())
        ascribed = self.right / (self.right + self.wrong) if setup.show_advice else 0.5
        if setup.show_advice and setup.show_uncertainty:
            certain = 0.5 + 0.5 * max(2 * ascribed - 1, 0.0) ** 0.7
            ascribed = min(ascribed, 0.6) if uncertain else certain
        prior = math.log(ascribed / (1 - ascribed)) * (1 if advised_flag else -1)

        def evidence(d: float) -> float:
            """Log likelihood ratio for a target from the photo alone."""
            return d * ((d / 2 if target else -d / 2) + noise)

        llr = evidence(self._separation(setup, detail, correct_advice))
        belief = _logistic(llr + prior)
        seconds = math.exp(self.log_seconds + 0.5 * (1 - abs(2 * belief - 1))) * (block + 1) ** -0.1
        seconds *= math.exp(float(self.rng.normal(0.0, 0.35)))
        revealed = None
        if setup.style is not MaskStyle.NONE and setup.reveal_cost is not None:
            after = 0.95 * self.points.correct + 0.05 * self.points.miss
            if after - setup.reveal_cost > self._value(belief):
                revealed = 600.0 * seconds
                seconds *= 1.6
                llr = evidence(self._separation(Setup(style=MaskStyle.NONE), 1.0, correct_advice))
                belief = _logistic(llr + prior)
        gain = self.points
        threshold = (gain.correct - gain.false_alarm) / (
            2 * gain.correct - gain.false_alarm - gain.miss
        )
        flagged = belief > threshold
        if self.rng.random() < self.lapse:
            flagged = not flagged

        if not setup.show_advice:
            return flagged, revealed, 1000.0 * seconds
        # The reviewer learns about the AI only as far as the photo itself is informative.
        own = _logistic(llr if advised_flag else -llr)
        weight = (2 * own - 1) ** 2
        self.right = self.memory * self.right + weight * own
        self.wrong = self.memory * self.wrong + weight * (1 - own)
        return flagged, revealed, 1000.0 * seconds


class SimulatedParticipant:
    """Drives the web interface through its HTTP API, as a browser would."""

    def __init__(
        self, client: Any, engine: Engine, identity: IdentityStore, email: str, seed: int
    ) -> None:
        self.client, self.engine = client, engine
        self.reviewer = Reviewer(np.random.default_rng(seed), engine.config.points)
        code = identity.issue_code(email)
        self._post("/api/verify", {"email": email, "code": code})

    def _post(self, path: str, body: dict[str, Any]) -> dict[str, Any]:
        response = self.client.post(path, json=body)
        response.raise_for_status()
        result: dict[str, Any] = response.json()
        return result

    def run(self) -> str:
        """Continue until the study shows a final screen; returns the name of that screen."""
        screen = self.client.get("/api/screen").raise_for_status().json()
        while not screen.get("final"):
            if screen["screen"] == "block":
                self._block(screen)
                screen = self.client.get("/api/screen").raise_for_status().json()
            else:
                screen = self._post("/api/step", {"step": screen["step"], **self._answers(screen)})
        return str(screen["step"])

    def _answers(self, screen: dict[str, Any]) -> dict[str, Any]:
        rng = self.reviewer.rng
        answers: dict[str, Any] = {}
        step = next(s for s in self.engine.schedule if s.name == screen["step"])
        if step.kind == "choice":
            return {"answers": {"setup": screen["options"][0]["value"]}}
        form = self.engine.read_form(step)["items"] if step.kind != "text" else []
        checks = {item["id"]: item["expected"] for item in form if "expected" in item}
        for item in screen.get("items", []):
            kind = item.get("type", "scale")
            if item["id"] in checks:
                answers[item["id"]] = checks[item["id"]]
            elif kind == "scale":
                answers[item["id"]] = int(rng.integers(1, 6))
            elif kind == "select":
                answers[item["id"]] = str(rng.choice(item["options"]))
            elif kind == "number":
                answers[item["id"]] = int(rng.integers(item["min"], min(item["max"], 60)))
            else:
                answers[item["id"]] = "yes"
        return {"answers": answers}

    def _block(self, screen: dict[str, Any]) -> None:
        for trial in screen["trials"]:
            token = trial["token"]
            self.client.get(f"/api/photo/{token}").raise_for_status()
            row = self.engine.store.one(
                "SELECT t.*, b.setup, b.visible_detail FROM trials t "
                "JOIN blocks b USING(code, session, block) WHERE token = ?",
                token,
            )
            assert row is not None
            flagged, revealed, time_ms = self.reviewer.review(
                Setup.model_validate_json(row["setup"]),
                row["visible_detail"],
                bool(row["target"]),
                bool(row["advised_flag"]),
                bool(row["uncertain"]),
                block=0 if row["block"] == 100 else row["block"],
            )
            if revealed is not None:
                self._post("/api/reveal", {"token": token, "time_ms": revealed})
                self.client.get(f"/api/original/{token}").raise_for_status()
            self._post("/api/answer", {"token": token, "time_ms": time_ms, "flagged": flagged})
