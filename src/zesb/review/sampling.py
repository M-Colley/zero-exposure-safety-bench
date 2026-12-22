"""Selection of review items, so that every block has the planned AI accuracy.

Each AI error is a real error of the model. Errors are split evenly between missed targets and
false alarms, and correct advice is balanced so that half of all trials show a target. An item
appears at most once per person, and items shown least often so far are preferred.
"""

from __future__ import annotations

from collections import Counter
from collections.abc import Collection, Iterable, Mapping
from typing import NamedTuple

import numpy as np

from zesb.review.advice import Advice
from zesb.review.config import BlockPlan, StudyConfig
from zesb.schemas import SafeError


class Cell(NamedTuple):
    """Kind of trial: data source, whether the item is a target, whether the advice is right."""

    source: str
    target: bool
    correct: bool


def cell_of(advice: Advice) -> Cell | None:
    """Cell of an item, or None when the AI names the wrong label but decides correctly.

    Such items are left out, because the shown label would contradict a correct decision.
    """
    if advice.decision_correct and not advice.label_correct:
        return None
    target = advice.advised_flag == advice.decision_correct
    return Cell(advice.source, target, advice.decision_correct)


def cell_counts(plan: BlockPlan, extra_miss: bool = False) -> dict[Cell, int]:
    """Number of trials per cell. ``extra_miss`` decides which error type gets an odd trial."""
    misses = (plan.errors + int(extra_miss)) // 2
    targets = plan.trials // 2 + (plan.trials % 2) * int(extra_miss)
    return {
        Cell(plan.source, True, False): misses,
        Cell(plan.source, False, False): plan.errors - misses,
        Cell(plan.source, True, True): targets - misses,
        Cell(plan.source, False, True): plan.trials - targets - (plan.errors - misses),
    }


class ItemPool:
    """Items grouped by cell."""

    def __init__(self, advice: Iterable[Advice]) -> None:
        self.by_id = {a.item_id: a for a in advice}
        self.cells: dict[Cell, list[str]] = {}
        for item_id, a in self.by_id.items():
            cell = cell_of(a)
            if cell is not None:
                self.cells.setdefault(cell, []).append(item_id)

    def draw(
        self,
        plan: BlockPlan,
        rng: np.random.Generator,
        seen: Collection[str] = (),
        usage: Mapping[str, int] | None = None,
    ) -> list[Advice]:
        """Items for one block in random order."""
        usage = usage or {}
        chosen: list[str] = []
        for cell, count in cell_counts(plan, extra_miss=bool(rng.integers(2))).items():
            available = [i for i in self.cells.get(cell, []) if i not in seen]
            if len(available) < count:
                kind = "correct" if cell.correct else "wrong"
                raise SafeError(f"Too few items from {cell.source} with {kind} advice")
            tie_break = rng.random(len(available))
            order = sorted(
                range(len(available)), key=lambda k: (usage.get(available[k], 0), tie_break[k])
            )
            chosen += [available[k] for k in order[:count]]
        rng.shuffle(chosen)
        return [self.by_id[item_id] for item_id in chosen]


class Supply(NamedTuple):
    """Demand and supply of one cell over the whole study."""

    cell: Cell
    available: int
    per_person: int
    views_per_item: float


def supply(config: StudyConfig, pool: ItemPool, conditions: int = 4) -> list[Supply]:
    """How often items of each cell are needed. Raises when one person would run out of items."""
    need: Counter[Cell] = Counter()
    first = config.session_1
    # The baseline block uses the same plan as the optimisation blocks.
    for plan, blocks in (
        (config.practice, 2),
        (first.block, first.blocks + 1),
        *((phase, conditions) for phase in config.session_2.phases),
    ):
        for cell, count in cell_counts(plan, extra_miss=True).items():
            need[cell] += count * blocks
        # An odd number of errors can add one trial to either error type.
    rows = []
    people = config.payment.participants + config.payment.pilots
    for cell, count in sorted(need.items()):
        available = len(pool.cells.get(cell, []))
        if available < count:
            raise SafeError(f"{cell} needs {count} items per person, but only {available} exist")
        rows.append(Supply(cell, available, count, count * people / max(available, 1)))
    return rows
