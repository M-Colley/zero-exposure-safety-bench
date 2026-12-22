"""Synthetic demonstration study: drawn shapes, made-up model scores, and short texts.

It needs no dataset, model or network, so tests and the container use it to run every part.
"""

from __future__ import annotations

import hashlib
import shutil
from importlib.resources import files
from pathlib import Path

import cv2
import numpy as np

from zesb.review.advice import Advice, build_advice
from zesb.review.items import Item, LabelSet, Split, write_jsonl
from zesb.review.masking import MASKED_STYLES, RAW_RANGE, MaskScale, fit_scale
from zesb.review.models import softmax

SHAPES = {"circle": 0, "triangle": 3, "square": 4, "pentagon": 5, "star": -5, "cross": -4}


def draw_shape(name: str, rng: np.random.Generator) -> np.ndarray:
    """RGB photo stand-in with one shape on a noisy background."""
    background = rng.integers(60, 200, 3)
    canvas = np.clip(rng.normal(background, 12, (384, 512, 3)), 0, 255).astype(np.uint8)
    colour = tuple(int(v) for v in rng.integers(0, 256, 3))
    centre = np.array([256, 192]) + rng.integers(-40, 40, 2)
    radius, turn = int(rng.integers(80, 140)), rng.uniform(0, 2 * np.pi)
    corners = SHAPES[name]
    if corners == 0:
        cv2.circle(canvas, tuple(int(v) for v in centre), radius, colour, -1)
        return canvas
    count = 2 * abs(corners) if corners < 0 else corners
    angles = turn + np.arange(count) * 2 * np.pi / count
    lengths = np.where(np.arange(count) % 2 == 1, 0.45 if corners < 0 else 1.0, 1.0) * radius
    points = centre + np.stack([np.cos(angles), np.sin(angles)], axis=1) * lengths[:, None]
    cv2.fillPoly(canvas, [points.astype(np.int32)], colour)
    return canvas


def demo_scale() -> MaskScale:
    """Mask scale from an assumed smooth loss of accuracy."""
    grid = {style: np.geomspace(*RAW_RANGE[style], 9) for style in MASKED_STYLES}
    accuracy = {style: np.linspace(0.95, 0.20, 9) for style in MASKED_STYLES}
    return fit_scale("demo", grid, accuracy, unmasked_accuracy=0.97, chance=1 / len(SHAPES))


def create_demo(out: Path, per_label: int = 260, seed: int = 0) -> Path:
    """Write configuration, texts, photos and advice; returns the configuration path."""
    package = files("zesb.review") / "demo_study"
    out.mkdir(parents=True, exist_ok=True)
    shutil.copytree(str(package), out, dirs_exist_ok=True)
    labels = LabelSet.load(out / "labels.yaml")
    data, media = out / "data", out / "data" / "media"
    media.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(seed)

    items: list[Item] = []
    logits = []
    for column, label in enumerate(labels.labels):
        for number in range(per_label):
            encoded = cv2.imencode(".jpg", draw_shape(label.id, rng))[1].tobytes()
            digest = hashlib.sha256(encoded).hexdigest()
            (media / f"{digest}.jpg").write_bytes(encoded)
            split: Split = "calibration" if number % 4 == 0 else "pool"
            items.append(
                Item(
                    item_id=digest[:16],
                    file=f"{digest}.jpg",
                    label=label.id,
                    source="demo",
                    split=split,
                )
            )
            row = rng.normal(0.0, 1.0, len(labels.labels))
            row[column] += 2.6
            logits.append(row)
    write_jsonl(data / "items.jsonl", items)
    advice: list[Advice] = build_advice(items, softmax(np.array(logits)), labels, ai_accuracy=0.8)
    write_jsonl(data / "advice.jsonl", advice)
    demo_scale().save(data / "mask_scale.json")
    return out / "study.yaml"
