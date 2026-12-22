"""Flow of the study, independent of the web server.

The engine decides which screen a participant sees next from what the store holds. A reload or a
lost connection therefore continues at the same trial, and the browser never learns the correct
decision, the condition name, or the original photo before it is revealed.
"""

from __future__ import annotations

import json
import math
import secrets
import threading
from collections import defaultdict
from collections.abc import Callable
from datetime import datetime, timedelta
from functools import cached_property
from pathlib import Path
from typing import Any, NamedTuple

import cv2
import numpy as np
import torch
import yaml
from markdown_it import MarkdownIt

from zesb.review.advice import Advice
from zesb.review.config import BlockPlan, Setup, StudyConfig
from zesb.review.items import LabelSet, read_items
from zesb.review.masking import MaskStyle, load_scale
from zesb.review.models import read_rgb, read_segments
from zesb.review.optimise import BlockResult, GroupModel, Selection, propose
from zesb.review.sampling import ItemPool, supply
from zesb.review.store import StudyStore, now
from zesb.schemas import SafeError

MARKDOWN = MarkdownIt("commonmark").enable("table")
UNMASKED = Setup(style=MaskStyle.NONE)
PRACTICE = Setup(style=MaskStyle.BLUR, strength=0.3, show_uncertainty=True, reveal_cost=5)
CONDITIONS = ("unmasked", "standard", "group", "personal")
WILLIAMS_SQUARE = ((0, 1, 3, 2), (1, 2, 0, 3), (2, 3, 1, 0), (3, 0, 2, 1))
"""Orders of four conditions where each follows each other condition once."""
TIME_LIMITS_MS = (200.0, 60_000.0)
"""Decision times are limited to this range before they enter the optimiser."""


class Step(NamedTuple):
    """One entry of a participant's schedule."""

    name: str
    kind: str
    session: int
    block: int = -1


class Engine:
    """Study logic over one data folder and one store."""

    def __init__(self, config: StudyConfig, store: StudyStore, pilot: bool = False) -> None:
        # The models are small. Several threads slow them down by orders of magnitude on a
        # machine that is busy with other work.
        torch.set_num_threads(1)
        self.store = store
        self.pilot = pilot
        self.places = config.payment.pilots if pilot else config.payment.participants
        self.labels = LabelSet.load(config.labels)
        advice = [
            Advice.model_validate_json(line)
            for line in (config.data / "advice.jsonl").read_text(encoding="utf-8").splitlines()
        ]
        self.pool = ItemPool(advice)
        items = read_items(config.data / "items.jsonl")
        self.files = {item.item_id: item.file for item in items}
        # One photo with and one without a target; calibration photos do not occur in the study.
        spare = {self.labels[i.label].target: i.item_id for i in items if i.split == "calibration"}
        self.examples = [spare[key] for key in sorted(spare, reverse=True)]
        self.scale = load_scale(config.data, [*self.pool.by_id, *self.examples])
        self.config = self._limited(config)
        self._locks: defaultdict[str, threading.Lock] = defaultdict(threading.Lock)
        self._optimiser = threading.Semaphore(1)
        self._check_content()

    def _limited(self, config: StudyConfig) -> StudyConfig:
        """Configuration whose optimiser proposes only masks that the styles can produce."""
        limits = self.scale.reachable
        for setup in (config.session_2.standard, *config.session_1.fixed):
            low, high = limits.get(setup.style, (0.0, 1.0))
            if not low - 1e-9 <= setup.strength <= high + 1e-9:
                raise SafeError(
                    f"The style {setup.style.value} offers strengths from {low:.2f} to {high:.2f}, "
                    f"but the study uses {setup.strength:.2f}"
                )
        if config.session_2.match_exposure:  # a match needs strengths that the standard offers
            low, high = limits.get(config.session_2.standard.style, (0.0, 1.0))
            limits = {style: (max(a, low), min(b, high)) for style, (a, b) in limits.items()}
        try:
            space = config.session_1.space.within(limits)
        except ValueError as exc:
            matched = "With match_exposure, all styles share the strengths of the standard. "
            raise SafeError(
                f"The mask scale does not fit the study. "
                f"{matched if config.session_2.match_exposure else ''}{exc}"
            ) from None
        session = config.session_1.model_copy(update={"space": space})
        return config.model_copy(update={"session_1": session})

    def _check_content(self) -> None:
        """Read every text and photo reference now, so gaps appear before participants do."""
        try:
            for step in self.schedule:
                if step.kind in ("text", "choice"):
                    self._text(step.name)
                elif step.kind != "block":
                    self._form(step)
            for name in ("wait", "closed", "full", "expired", "finished"):
                self._text(name)
        except (OSError, yaml.YAMLError, TypeError) as exc:
            raise SafeError(f"Study texts are incomplete or invalid: {exc}") from None
        missing = [
            item_id
            for item_id in self.pool.by_id
            if item_id not in self.files
            or not (self.config.data / "media" / self.files[item_id]).is_file()
        ]
        if missing:
            raise SafeError(f"{len(missing)} items with advice have no photo")
        supply(self.config, self.pool)

    # Schedule

    @cached_property
    def schedule(self) -> list[Step]:
        """All steps of both sessions in order."""
        first, second = self.config.session_1, self.config.session_2
        steps = [Step("consent", "consent", 1), Step("intro_1", "text", 1)]
        steps += [Step("practice_1", "block", 1, 100)]
        steps += [Step(f"block_1_{b}", "block", 1, b) for b in range(first.blocks + 1)]
        steps += [Step("about", "form", 1), Step("end_1", "text", 1)]
        steps += [Step("intro_2", "text", 2)]
        steps += [Step("choice", "choice", 2)] if second.personal == "choice" else []
        steps += [Step("practice_2", "block", 2, 100)]
        for b in range(len(CONDITIONS) * len(second.phases)):
            steps += [Step(f"block_2_{b}", "block", 2, b), Step(f"trust_{b}", "survey", 2, b)]
        return [*steps, Step("closing", "form", 2), Step("debrief", "text", 2)]

    def current(self, code: str) -> Step | None:
        """First unfinished step, or None when the study is complete."""
        done = set(self.store.finished_steps(code))
        rows = self.store.all(
            "SELECT session, block FROM blocks WHERE code = ? AND finished IS NOT NULL", code
        )
        finished = {(row["session"], row["block"]) for row in rows}
        for step in self.schedule:
            if step.kind == "block":
                if (step.session, step.block) not in finished:
                    return step
            elif step.name not in done:
                return step
        return None

    def opening(self, code: str) -> tuple[datetime, datetime] | None:
        """Window for session 2, or None before session 1 is complete. Pilots do not wait."""
        finished = self.store.finished_steps(code).get("end_1")
        if finished is None:
            return None
        end = datetime.fromisoformat(finished)
        plan = self.config.session_2
        first = 0 if self.pilot else plan.earliest_day
        return end + timedelta(days=first), end + timedelta(days=plan.latest_day)

    def screen(self, code: str) -> dict[str, Any]:
        """Description of what the browser shows next."""
        with self._locks[code]:
            self.store.participant(code, self.pilot)
            step = self.current(code)
            if step is None:
                return self._text("finished", final=True)
            frozen = self.store.one("SELECT 1 FROM frozen LIMIT 1") is not None
            if step.session == 1 and frozen:
                return self._text("closed", final=True)
            if step.name == "consent" and self.store.places_taken() >= self.places:
                return self._text("full", final=True)
            if step.session == 2:
                window = self.opening(code)
                assert window is not None
                if now() > window[1] and step.name == "intro_2":
                    return self._text("expired", final=True)
                if now() < window[0] or not frozen:
                    return self._text("wait", final=True, day=f"{window[0]:%A %d %B}")
            if step.kind == "block":
                return self._block(code, step)
            if step.kind == "text":
                return self._text(step.name, points=self.points(code, step.session))
            if step.kind == "choice":
                return self._choice(code)
            return {"screen": step.kind, "step": step.name, **self._form(step)}

    # Content

    def _read(self, name: str) -> str:
        paths = [folder / name for folder in self.config.texts]
        path = next((p for p in paths if p.is_file()), paths[-1])
        return path.read_text(encoding="utf-8")

    def _text(self, step: str, final: bool = False, **values: Any) -> dict[str, Any]:
        targets = ", ".join(label.name for label in self.labels.labels if label.target)
        source = self._read(f"{step}.md")
        for key, value in {**values, "targets": targets}.items():
            source = source.replace("{" + key + "}", str(value))
        html = MARKDOWN.render(source)
        return {"screen": "text", "step": step, "html": html, "final": final}

    def read_form(self, step: Step) -> dict[str, Any]:
        """Form as written in the text folder."""
        name = "trust" if step.kind == "survey" else step.name
        content: dict[str, Any] = yaml.safe_load(self._read(f"{name}.yaml"))
        return content

    def _form(self, step: Step) -> dict[str, Any]:
        content = self.read_form(step)
        if "intro" in content:
            content["intro"] = MARKDOWN.render(content["intro"])
        if step.kind == "survey" and step.block != self._check_block:
            content["items"] = [i for i in content["items"] if "expected" not in i]
        for item in content.get("items", []):
            item.pop("expected", None)
            item.pop("private", None)
        return content

    @cached_property
    def _check_block(self) -> int:
        """Block whose questionnaire holds the attention check."""
        return len(CONDITIONS) * len(self.config.session_2.phases) // 2

    def options(self) -> list[Setup]:
        """Setups from which people choose their personal setup."""
        row = self.store.one("SELECT selection FROM frozen WHERE name = 'options'")
        if row is None:
            raise SafeError("The setups were frozen without options")
        return [e.setup for e in Selection.model_validate_json(row["selection"]).pareto]

    def _choice(self, code: str) -> dict[str, Any]:
        options = self.options()
        number = self.store.participant(code)["number"]
        order = np.random.default_rng([self.config.seed, number]).permutation(len(options))
        return self._text("choice") | {
            "screen": "choice",
            "options": [
                {
                    "value": int(i),
                    "examples": [f"/api/example/{i}/{k}" for k in range(len(self.examples))],
                    **options[i].model_dump(mode="json"),
                }
                for i in order
            ],
        }

    # Blocks

    def _block(self, code: str, step: Step) -> dict[str, Any]:
        row = self.store.one(
            "SELECT * FROM blocks WHERE code=? AND session=? AND block=?",
            code,
            step.session,
            step.block,
        )
        if row is None:
            self._create_block(code, step)
            row = self.store.one(
                "SELECT * FROM blocks WHERE code=? AND session=? AND block=?",
                code,
                step.session,
                step.block,
            )
        assert row is not None
        with self.store.write() as db:
            db.execute(
                "UPDATE blocks SET served = served + 1 WHERE code=? AND session=? AND block=?",
                (code, step.session, step.block),
            )
        setup = Setup.model_validate_json(row["setup"])
        trials = self.store.all(
            "SELECT * FROM trials WHERE code=? AND session=? AND block=? ORDER BY trial",
            code,
            step.session,
            step.block,
        )
        blocks = [s for s in self.schedule if s.kind == "block" and s.session == step.session]
        return {
            "screen": "block",
            "step": step.name,
            "practice": row["phase"] == "practice",
            "style": setup.style.value,
            "reveal_cost": setup.reveal_cost,
            "show_advice": setup.show_advice,
            "show_uncertainty": setup.show_uncertainty,
            "points": self.config.points.model_dump(),
            "targets": [label.name for label in self.labels.labels if label.target],
            "position": blocks.index(step) + 1,
            "blocks": len(blocks),
            "total": len(trials),
            "trials": [
                self._trial_view(trial, setup) for trial in trials if trial["answered_at"] is None
            ],
        }

    def _trial_view(self, trial: Any, setup: Setup) -> dict[str, Any]:
        advice = self.pool.by_id[trial["item_id"]]

        def named(label_id: str) -> dict[str, Any]:
            label = self.labels[label_id]
            return {"name": label.name, "flag": label.target}

        view: dict[str, Any] = {
            "token": trial["token"],
            "number": trial["trial"] + 1,
            "revealed": trial["revealed_at"] is not None,
        }
        if setup.show_advice:
            view["advice"] = named(advice.advised_label)
        if setup.show_advice and setup.show_uncertainty:
            view["uncertain"] = advice.uncertain
            view["plausible"] = [named(label) for label in advice.plausible[1:]]
        return view

    def _create_block(self, code: str, step: Step) -> None:
        phase, condition, setup, plan = self._plan(code, step)
        person = self.store.participant(code)
        rng = np.random.default_rng([self.config.seed, person["number"], step.session, step.block])
        items = self.pool.draw(
            plan, rng, seen=self.store.items_seen(code), usage=self.store.item_usage()
        )
        block = {
            "code": code,
            "session": step.session,
            "block": step.block,
            "phase": phase,
            "condition": condition,
            "setup": setup.model_dump_json(),
            "visible_detail": self.scale.visible_detail(setup.style, setup.strength),
            "started": now().isoformat(),
        }
        trials = [
            {
                "token": secrets.token_urlsafe(16),
                "code": code,
                "session": step.session,
                "block": step.block,
                "trial": number,
                "item_id": a.item_id,
                "source": a.source,
                "label": a.label,
                "target": self.labels[a.label].target,
                "advised_label": a.advised_label,
                "advised_flag": a.advised_flag,
                "advice_correct": a.decision_correct,
                "uncertain": a.uncertain,
                "set_size": len(a.plausible),
            }
            for number, a in enumerate(items)
        ]
        self.store.add_block(block, trials)

    def _plan(self, code: str, step: Step) -> tuple[str, str, Setup, BlockPlan]:
        if step.block == 100:
            return "practice", "practice", self._plain(PRACTICE), self.config.practice
        if step.session == 1:
            if step.block == 0:
                return "baseline", "unmasked", self._plain(UNMASKED), self.config.session_1.block
            person = self.store.participant(code)
            if fixed := self.config.session_1.fixed:
                setup = fixed[(step.block - 1 + person["number"]) % len(fixed)]
                return "fixed", "fixed", setup, self.config.session_1.block
            history = self.block_results(code)[1:]
            with self._optimiser:
                setup, phase = propose(
                    history, self.config.session_1, seed=self.config.seed + 1000 * person["number"]
                )
            return phase, "optimisation", setup, self.config.session_1.block
        half, position = divmod(step.block, len(CONDITIONS))
        number = self.store.test_order(code)
        # The order changes between phases, and all pairs of orders occur equally often.
        order = WILLIAMS_SQUARE[(number // len(CONDITIONS) ** half) % len(CONDITIONS)]
        condition = CONDITIONS[order[position]]
        return (
            f"phase_{half + 1}",
            condition,
            self.setup_for(code, condition),
            self.config.session_2.phases[half],
        )

    def _plain(self, setup: Setup) -> Setup:
        """Practice and baseline have neither advice nor originals if no fixed setup has advice."""
        fixed = self.config.session_1.fixed
        if not fixed or any(s.show_advice for s in fixed):
            return setup
        return setup.model_copy(
            update={"show_advice": False, "show_uncertainty": False, "reveal_cost": None}
        )

    def setup_for(self, code: str, condition: str) -> Setup:
        """Setup of a session 2 condition for one participant."""
        if condition == "unmasked":
            return UNMASKED
        if condition == "standard" and not self.config.session_2.match_exposure:
            return self.config.session_2.standard
        if condition == "personal" and self.config.session_2.personal == "choice":
            answer = self.store.one(
                "SELECT value FROM answers WHERE code = ? AND step = 'choice' AND item = 'setup'",
                code,
            )
            assert answer is not None
            return self.options()[int(answer["value"])]
        name = code if condition == "personal" else condition
        row = self.store.one("SELECT selection FROM frozen WHERE name = ?", name)
        if row is None:
            raise SafeError("No frozen setup exists for this participant")
        return Selection.model_validate_json(row["selection"]).chosen.setup

    # Results

    def block_results(self, code: str) -> list[BlockResult]:
        """Finished blocks of session 1 without practice, in order."""
        rows = self.store.all(
            "SELECT * FROM blocks WHERE code = ? AND session = 1 AND block < 100 "
            "AND finished IS NOT NULL ORDER BY block",
            code,
        )
        results = []
        for row in rows:
            trials = self.store.all(
                "SELECT correct, revealed_at, time_ms FROM trials "
                "WHERE code = ? AND session = 1 AND block = ?",
                code,
                row["block"],
            )
            times = np.log(np.clip([t["time_ms"] for t in trials], *TIME_LIMITS_MS) / 1000.0)
            results.append(
                BlockResult(
                    setup=Setup.model_validate_json(row["setup"]),
                    block=row["block"],
                    trials=len(trials),
                    correct=sum(t["correct"] for t in trials),
                    revealed=sum(t["revealed_at"] is not None for t in trials),
                    log_time_mean=float(times.mean()),
                    log_time_sd=float(times.std(ddof=1)) if len(times) > 1 else 0.5,
                    visible_detail=row["visible_detail"],
                )
            )
        return results

    def points(self, code: str, session: int) -> int:
        """Points of a session after reveal costs, never below zero."""
        rows = self.store.all(
            "SELECT t.points, t.revealed_at, b.setup FROM trials t JOIN blocks b "
            "USING(code, session, block) WHERE t.code = ? AND t.session = ? "
            "AND b.phase != 'practice' AND t.answered_at IS NOT NULL",
            code,
            session,
        )
        total = 0
        for row in rows:
            cost = json.loads(row["setup"])["reveal_cost"] if row["revealed_at"] else 0
            total += row["points"] - cost
        return max(total, 0)

    def _open_trial(self, code: str, token: str) -> Any:
        row = self.store.one("SELECT * FROM trials WHERE token = ? AND code = ?", token, code)
        if row is None:
            raise SafeError("Unknown trial")
        return row

    def reveal(self, code: str, token: str, time_ms: float) -> None:
        """Register that the participant asks for the original photo."""
        trial = self._open_trial(code, token)
        block = self.store.one(
            "SELECT setup FROM blocks WHERE code=? AND session=? AND block=?",
            code,
            trial["session"],
            trial["block"],
        )
        assert block is not None
        if Setup.model_validate_json(block["setup"]).reveal_cost is None:
            raise SafeError("Originals are not available in this block")
        self.store.reveal(token, _milliseconds(time_ms))

    def answer(
        self, code: str, token: str, flagged: bool, time_ms: float, hidden_ms: float
    ) -> dict[str, Any]:
        """Store a decision. Only practice trials return whether it was correct."""
        trial = self._open_trial(code, token)
        target = bool(trial["target"])
        correct = flagged == target
        points = self.config.points
        earned = points.correct if correct else points.miss if target else points.false_alarm
        self.store.answer(
            token, flagged, correct, earned, _milliseconds(time_ms), _milliseconds(hidden_ms)
        )
        if trial["block"] != 100:
            return {}
        label = self.labels[trial["label"]]
        return {"correct": correct, "name": label.name, "flag": label.target}

    def submit(self, code: str, step: str, answers: dict[str, Any]) -> None:
        """Complete the current step if it is the submitted one; ignore repeated submissions."""
        with self._locks[code]:
            self.store.participant(code, self.pilot)
            current = self.current(code)
            if current is None or current.name != step or current.kind == "block":
                return
            if step == "choice" and answers.get("setup") not in range(len(self.options())):
                raise SafeError("Please choose one of the views")
            self.store.finish_step(code, step, answers)

    def photo(self, code: str, token: str, original: bool) -> bytes:
        """JPEG of a trial. The original is available only after it was revealed."""
        trial = self._open_trial(code, token)
        if original and trial["revealed_at"] is None:
            raise SafeError("The original has not been revealed")
        if original:
            return self._jpeg(trial["item_id"], UNMASKED)
        row = self.store.one(
            "SELECT setup FROM blocks WHERE code=? AND session=? AND block=?",
            code,
            trial["session"],
            trial["block"],
        )
        assert row is not None
        return self._jpeg(trial["item_id"], Setup.model_validate_json(row["setup"]))

    def example(self, option: int, number: int) -> bytes:
        """JPEG of an example photo under one of the options."""
        options = self.options()
        if option not in range(len(options)) or number not in range(len(self.examples)):
            raise SafeError("This example does not exist")
        return self._jpeg(self.examples[number], options[option])

    def _jpeg(self, item_id: str, setup: Setup) -> bytes:
        rgb = read_rgb(self.config.data / "media" / self.files[item_id])
        stored = setup.style is MaskStyle.SILHOUETTE and self.scale.segments
        path = self.config.data / "segments" / f"{item_id}.png"
        segments = read_segments(path) if stored else None
        rgb = self.scale.apply(rgb, setup.style, setup.strength, segments)
        bgr = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)
        return bytes(cv2.imencode(".jpg", bgr, [cv2.IMWRITE_JPEG_QUALITY, 90])[1])

    def freeze(self, fit: Callable[..., GroupModel] = GroupModel) -> dict[str, Selection]:
        """Choose the setups for session 2 from all complete session 1 data and lock them."""
        rows = self.store.all("SELECT code FROM steps WHERE step = 'end_1' ORDER BY code")
        data = {row["code"]: self.block_results(row["code"]) for row in rows}
        if len(data) < 2:
            raise SafeError("At least two participants must have completed session 1")
        model = fit(self.config.session_1.space, data)
        standard = self.config.session_2.standard
        if self.config.session_2.match_exposure:
            model.candidates = [s for s in model.candidates if not s.same_view(standard)]
        tolerance = self.config.accuracy_tolerance
        chosen = {"group": model.select(tolerance)}
        chosen |= {code: model.select(tolerance, person=code) for code in data}
        if self.config.session_2.personal == "choice":
            chosen["options"] = model.options(tolerance)
        if self.config.session_2.match_exposure:
            chosen["standard"] = model.matched(standard, chosen["group"])
        self.store.freeze({name: s.model_dump_json() for name, s in chosen.items()})
        return chosen


def _milliseconds(value: float) -> float:
    if not math.isfinite(value) or value < 0:
        raise SafeError("Times must be positive numbers")
    return min(float(value), 3_600_000.0)


def open_engine(config_path: Path, instance: Path, pilot: bool = False) -> Engine:
    """Engine for a configuration and an instance folder that holds the databases."""
    return Engine(StudyConfig.load(config_path), StudyStore(instance / "study.sqlite"), pilot)
