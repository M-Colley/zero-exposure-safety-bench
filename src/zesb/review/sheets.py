"""Static pages: a blind check of the AI errors and example material for interviews."""

from __future__ import annotations

import base64
import csv
import html
import json
import shutil
from collections import defaultdict
from collections.abc import Sequence
from importlib.resources import files
from pathlib import Path

import cv2
import numpy as np

from zesb.review.advice import Advice
from zesb.review.items import Item, LabelSet
from zesb.review.masking import MASKED_STYLES, MaskScale
from zesb.review.models import read_rgb
from zesb.review.sampling import Cell, cell_of
from zesb.schemas import SafeError


def write_audit(
    items: Sequence[Item],
    advice: Sequence[Advice],
    labels: LabelSet,
    media_dir: Path,
    out: Path,
    per_cell: int,
    seed: int = 0,
) -> int:
    """Page on which raters judge photos with wrong AI decisions without knowing the AI answer.

    The dataset label and the AI answer appear in random order. Photos where raters prefer the
    AI answer hold a labelling error of the dataset and must not count as AI errors.
    """
    rng = np.random.default_rng(seed)
    cells: dict[Cell, list[Advice]] = defaultdict(list)
    for a in advice:
        cell = cell_of(a)
        if cell is not None and not cell.correct:
            cells[cell].append(a)
    chosen = [
        group[i]
        for _, group in sorted(cells.items())
        for i in rng.permutation(len(group))[:per_cell]
    ]
    rng.shuffle(chosen)
    names = {item.item_id: item.file for item in items}
    (out / "media").mkdir(parents=True, exist_ok=True)
    rows = []
    for a in chosen:
        options = [(name, labels[name].name) for name in (a.label, a.advised_label)]
        rng.shuffle(options)
        rows.append({"id": a.item_id, "file": names[a.item_id], "options": options})
        shutil.copyfile(media_dir / names[a.item_id], out / "media" / names[a.item_id])
    template = (files("zesb.review") / "static" / "audit.html").read_text(encoding="utf-8")
    page = template.replace("ITEMS", json.dumps(rows).replace("</", "<\\/"))
    (out / "index.html").write_text(page, encoding="utf-8")
    return len(rows)


def apply_audit(advice: Sequence[Advice], ratings: Sequence[Path]) -> tuple[list[Advice], float]:
    """Keep wrong advice only where every rater chose the dataset label.

    Returns the remaining advice and the agreement of the first two raters (Cohen's kappa).
    """
    from sklearn.metrics import cohen_kappa_score

    votes: list[dict[str, str]] = []
    for path in ratings:
        with path.open(encoding="utf-8", newline="") as handle:
            votes.append({row["item_id"]: row["choice"] for row in csv.DictReader(handle)})
    if len(votes) < 2:
        raise SafeError("The audit needs the ratings of two people")
    shared = sorted(set(votes[0]) & set(votes[1]))
    truth = {a.item_id: a.label for a in advice}

    def verdict(vote: str, item_id: str) -> str:
        return "label" if vote == truth[item_id] else vote if "_" in vote else "other"

    kappa = float(cohen_kappa_score(*([verdict(vote[i], i) for i in shared] for vote in votes[:2])))
    kept = [
        a
        for a in advice
        if a.decision_correct or all(vote.get(a.item_id) == a.label for vote in votes)
    ]
    return kept, kappa


def write_probes(
    items: Sequence[Item],
    labels: LabelSet,
    scale: MaskScale,
    media_dir: Path,
    out: Path,
    strengths: Sequence[float] = (0.2, 0.5, 0.8),
) -> None:
    """Self-contained page with masked examples and advice displays for the interviews."""

    def picture(rgb: np.ndarray) -> str:
        height = 170
        small = cv2.resize(rgb, (round(rgb.shape[1] * height / rgb.shape[0]), height))
        encoded = cv2.imencode(".jpg", cv2.cvtColor(small, cv2.COLOR_RGB2BGR))[1]
        return f"<img alt='' src='data:image/jpeg;base64,{base64.b64encode(encoded).decode()}'>"

    sections = []
    for number, item in enumerate(items, start=1):
        rgb = read_rgb(media_dir / item.file)
        rows = "".join(
            f"<tr><th>{style.value.capitalize()}</th>"
            + "".join(f"<td>{picture(scale.apply(rgb, style, s))}</td>" for s in strengths)
            + "</tr>"
            for style in MASKED_STYLES
        )
        name = html.escape(labels[item.label].name)
        sections.append(
            f"<section><h2>Example {number}</h2><table><tr><th></th><th>Weak</th><th>Medium</th>"
            f"<th>Strong</th></tr>{rows}</table><details><summary>Original</summary>"
            f"{picture(rgb)} {name}</details></section>"
        )
    out.write_text(
        "<!doctype html><meta charset='utf-8'><title>Interview examples</title><style>"
        "body{font:16px/1.5 system-ui;margin:1.5rem}th{text-align:left;padding-right:1rem}"
        "td{padding:.3rem}section{break-after:page}</style>" + "".join(sections),
        encoding="utf-8",
    )
