"""Pseudonymous data export and payment list."""

from __future__ import annotations

import csv
import json
from collections.abc import Iterable, Sequence
from datetime import datetime
from pathlib import Path
from typing import Any

import numpy as np

from zesb.review.engine import Engine
from zesb.review.optimise import REFERENCE, Selection
from zesb.review.store import IdentityStore


def _write(path: Path, rows: Iterable[dict[str, Any]], delimiter: str = ",") -> int:
    rows = list(rows)
    if rows:
        with path.open("w", encoding="utf-8", newline="") as handle:
            writer = csv.DictWriter(handle, fieldnames=list(rows[0]), delimiter=delimiter)
            writer.writeheader()
            writer.writerows(rows)
    return len(rows)


def _pareto_flags(values: np.ndarray) -> np.ndarray:
    """Rows that no other row beats on all objectives (larger is better)."""
    import torch
    from botorch.utils.multi_objective.pareto import is_non_dominated

    return np.asarray(is_non_dominated(torch.tensor(values)))


def _hypervolume(values: np.ndarray) -> float:
    import torch
    from botorch.utils.multi_objective.hypervolume import Hypervolume

    front = torch.tensor(values[_pareto_flags(values)])
    return float(Hypervolume(torch.tensor(REFERENCE, dtype=torch.double)).compute(front))


def optimisation_rows(engine: Engine, codes: Sequence[str]) -> list[dict[str, Any]]:
    """One row per session 1 block in the column layout of the iBO observation log."""
    rows = []
    for number, code in enumerate(codes):
        results = [r for r in engine.block_results(code) if r.block > 0]
        if not results:
            continue
        values = np.array([r.objectives()[0] for r in results])
        flags = _pareto_flags(values)
        phases = {
            row["block"]: row["phase"]
            for row in engine.store.all(
                "SELECT block, phase FROM blocks WHERE code = ? AND session = 1", code
            )
        }
        for i, result in enumerate(results):
            rows.append(
                {
                    "UserID": code,
                    "ConditionID": "session_1",
                    "GroupID": number,
                    "Iteration": result.block,
                    "Phase": {"initial": "sampling", "model": "optimization"}.get(
                        phases[result.block], phases[result.block]
                    ),
                    "IsPareto": str(bool(flags[i])).upper(),
                    "Exposure": round(result.exposure, 6),
                    "Accuracy": round(result.correct / result.trials, 6),
                    "LogTime": round(result.log_time_mean, 6),
                    "Style": result.setup.style.value,
                    "Strength": result.setup.strength,
                    "ShowUncertainty": int(result.setup.show_uncertainty),
                    "RevealCost": result.setup.reveal_cost,
                    "Hypervolume": round(_hypervolume(values[: i + 1]), 6),
                }
            )
    return rows


def _participant_rows(engine: Engine) -> list[dict[str, Any]]:
    """Completion and duration of both sessions. Dates stay in the database."""
    rows = []
    for person in engine.store.all("SELECT * FROM participants ORDER BY number"):
        steps = engine.store.finished_steps(person["code"])

        def minutes(first: str, last: str, steps: dict[str, str] = steps) -> float | None:
            if last not in steps:
                return None
            start, end = (datetime.fromisoformat(steps[name]) for name in (first, last))
            return round((end - start).total_seconds() / 60, 1)

        row = dict(person)
        del row["created"]
        rows.append(
            row
            | {
                "complete_1": int("end_1" in steps),
                "complete_2": int("debrief" in steps),
                "minutes_1": minutes("intro_1", "end_1"),
                "minutes_2": minutes("intro_2", "debrief"),
            }
        )
    return rows


def export_study(engine: Engine, out: Path) -> dict[str, int]:
    """Write all tables without addresses and dates. Practice blocks are marked by their phase.

    Answers to form items marked ``private: true`` go to ``answers_private.csv``. This file is
    not meant for publication, because demographic data and free text can identify a person.
    """
    out.mkdir(parents=True, exist_ok=True)
    store = engine.store
    people = _participant_rows(engine)
    private = {
        (step.name, item["id"])
        for step in engine.schedule
        if step.kind == "form"
        for item in engine.read_form(step)["items"]
        if item.get("private")
    }
    answers = [dict(row) for row in store.all("SELECT * FROM answers ORDER BY code, step, item")]
    trials = []
    for row in store.all(
        "SELECT t.*, b.phase, b.condition, b.setup, b.visible_detail, b.served, p.pilot "
        "FROM trials t JOIN blocks b USING(code, session, block) JOIN participants p USING(code) "
        "WHERE t.answered_at IS NOT NULL ORDER BY p.number, t.session, b.started, t.trial"
    ):
        record = dict(row)
        record["revealed"] = int(record["revealed_at"] is not None)
        for name in ("token", "shown_at", "revealed_at", "answered_at"):
            del record[name]
        setup = json.loads(record.pop("setup"))
        trials.append(record | setup)
    frozen = []
    for row in store.all("SELECT name, selection FROM frozen ORDER BY name"):
        selection = Selection.model_validate_json(row["selection"])
        for estimate in selection.pareto:
            frozen.append(
                {
                    "code": row["name"],
                    "chosen": int(estimate == selection.chosen),
                    "within_tolerance": int(selection.within_tolerance),
                    "required_accuracy": selection.required_accuracy,
                    **estimate.setup.model_dump(mode="json"),
                    **estimate.model_dump(exclude={"setup"}),
                }
            )
    codes = [person["code"] for person in people]
    return {
        "participants": _write(out / "participants.csv", people),
        "trials": _write(out / "trials.csv", trials),
        "answers": _write(
            out / "answers.csv", [a for a in answers if (a["step"], a["item"]) not in private]
        ),
        "answers_private": _write(
            out / "answers_private.csv", [a for a in answers if (a["step"], a["item"]) in private]
        ),
        "optimisation": _write(
            out / "optimisation.csv", optimisation_rows(engine, codes), delimiter=";"
        ),
        "setups": _write(out / "setups.csv", frozen),
    }


def waiting_rows(engine: Engine, identity: IdentityStore) -> list[dict[str, Any]]:
    """People who still have to take session 2, with the first and last day to start it."""
    rows = []
    for person in identity.all("SELECT email, code FROM people ORDER BY email"):
        window = engine.opening(person["code"])
        if window and engine.current(person["code"]):
            first, last = (f"{day:%Y-%m-%d}" for day in window)
            rows.append({"email": person["email"], "first_day": first, "last_day": last})
    return rows


def payment_rows(engine: Engine, identity: IdentityStore) -> list[dict[str, Any]]:
    """Amount due per person. The bonus is the share of the highest possible score."""
    plan, config = engine.config.payment, engine.config
    best = {
        1: config.session_1.block.trials * (config.session_1.blocks + 1),
        2: sum(phase.trials for phase in config.session_2.phases) * 4,
    }
    rows = []
    for person in identity.all("SELECT email, code FROM people ORDER BY email"):
        steps = engine.store.finished_steps(person["code"])
        done = {1: "end_1" in steps, 2: "debrief" in steps}
        if not done[1]:
            continue
        earned = sum(engine.points(person["code"], s) for s in (1, 2) if done[s])
        share = earned / (config.points.correct * sum(best.values()))
        amount = plan.session_1 + plan.max_bonus * min(share, 1.0)
        if done[2]:
            amount += plan.session_2 + plan.completion
        rows.append(
            {"email": person["email"], "sessions": sum(done.values()), "due": round(amount, 2)}
        )
    return rows
