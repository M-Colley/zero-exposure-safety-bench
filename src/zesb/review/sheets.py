"""Static pages: a blind check of the AI errors and example material."""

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
from zesb.review.items import MAX_SIDE, Item, LabelSet
from zesb.review.masking import (
    MASKED_STYLES,
    RAW_RANGE,
    ImageArray,
    MaskScale,
    MaskStyle,
    Segments,
    apply_raw,
    fallback_segments,
)
from zesb.review.models import read_rgb, read_segments
from zesb.review.sampling import Cell, cell_of
from zesb.schemas import SafeError


def write_preview(photos: Sequence[tuple[ImageArray, Segments]], out: Path) -> None:
    """JPEG with photos next to their finest silhouettes, to judge a segmentation by eye."""
    sheet = np.full((MAX_SIDE * len(photos), MAX_SIDE * 2, 3), 255, dtype=np.uint8)
    for number, (rgb, segments) in enumerate(photos):
        masked = apply_raw(rgb, MaskStyle.SILHOUETTE, RAW_RANGE[MaskStyle.SILHOUETTE][0], segments)
        for column, image in enumerate((rgb, masked)):
            top, left = number * MAX_SIDE, column * MAX_SIDE
            sheet[top : top + image.shape[0], left : left + image.shape[1]] = image
    encoded = cv2.imencode(".jpg", cv2.cvtColor(sheet, cv2.COLOR_RGB2BGR))[1]
    out.write_bytes(encoded.tobytes())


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


ADVICE_DISPLAYS = """<section><h2>Two displays of the AI advice</h2><div class='panels'>
<div class='panel'><small>Display A</small><p><b>Ramen</b><br>Flag</p></div>
<div class='panel'><small>Display B</small><p><b>Ramen</b><br>Flag</p>
<p>Also plausible:<br>Pho (do not flag)</p>
<p class='uncertain'>Uncertain: the plausible answers need different decisions.</p></div>
<div class='panel'><small>Below the masked photo</small>
<p><button>Show original: costs 5 points</button></p></div></div></section>"""


def write_probes(
    items: Sequence[Item], labels: LabelSet, scale: MaskScale, data: Path, out: Path
) -> None:
    """Self-contained page with masked examples and advice displays for the interviews."""

    def picture(rgb: np.ndarray) -> str:
        height = 170
        small = cv2.resize(rgb, (round(rgb.shape[1] * height / rgb.shape[0]), height))
        encoded = cv2.imencode(".jpg", cv2.cvtColor(small, cv2.COLOR_RGB2BGR))[1]
        return f"<img alt='' src='data:image/jpeg;base64,{base64.b64encode(encoded).decode()}'>"

    def row(style: MaskStyle, rgb: np.ndarray, segments: np.ndarray) -> str:
        low, high = scale.reachable[style]
        cells = "".join(
            f"<td>{picture(scale.apply(rgb, style, strength, segments))}"
            f"<br><small>strength {strength:.2f}</small></td>"
            for strength in (low, (low + high) / 2, high)
        )
        return f"<tr><th>{style.value.capitalize()}</th>{cells}</tr>"

    sections = []
    for number, item in enumerate(items, start=1):
        rgb = read_rgb(data / "media" / item.file)
        stored = data / "segments" / f"{item.item_id}.png"
        segments = read_segments(stored) if stored.exists() else fallback_segments(rgb)
        rows = "".join(row(style, rgb, segments) for style in MASKED_STYLES)
        sections.append(
            f"<section><h2>Example {number}</h2><table><tr><th></th><th>Weakest</th>"
            f"<th>Medium</th><th>Strongest</th></tr>{rows}</table>"
            f"<details><summary>Original</summary>{picture(rgb)} "
            f"{html.escape(labels[item.label].name)}</details></section>"
        )
    out.write_text(
        "<!doctype html><html lang='en-GB'><meta charset='utf-8'><title>Interview examples</title>"
        "<style>body{font:16px/1.5 system-ui;margin:1.5rem}th{text-align:left;padding-right:1rem}"
        "td{padding:.3rem}section{break-after:page}.panels{display:flex;gap:1rem}"
        ".panel{border:1px solid #bbb;border-radius:6px;padding:.8rem 1rem;width:16rem}"
        ".uncertain{background:#fff4d6;padding:.3rem .5rem}</style>"
        + "".join(sections)
        + ADVICE_DISPLAYS,
        encoding="utf-8",
    )
