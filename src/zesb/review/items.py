"""Label sets, review items, and preparation of the two public food datasets."""

from __future__ import annotations

import hashlib
import io
from collections.abc import Iterable, Iterator
from concurrent.futures import ProcessPoolExecutor
from multiprocessing import get_context
from pathlib import Path
from typing import Literal

import numpy as np
import yaml
from PIL import Image, ImageOps
from pydantic import BaseModel, ConfigDict, Field, model_validator

from zesb.schemas import SafeError

STRICT = ConfigDict(extra="forbid", frozen=True)
Split = Literal["train", "calibration", "pool"]
MAX_SIDE = 512
CALIBRATION_SHARE = 0.3


class Label(BaseModel):
    """One thing an item can show, and whether the target list tells reviewers to flag it."""

    model_config = STRICT

    id: str = Field(min_length=1)
    name: str = Field(min_length=1)
    target: bool
    uecfood256: int | None = None


class LabelSet(BaseModel):
    """Closed set of labels with the fixed rule that maps each label to a decision.

    ``objects`` lists short noun phrases, for example "person". SAM 3.1 then segments only what
    matches one of them. If a phrase names a target, the silhouettes show the decision of a
    second model.
    """

    model_config = STRICT

    name: str
    version: str
    prompt: str = "a photo of {}."
    objects: list[str] = Field(default_factory=list)
    labels: list[Label] = Field(min_length=2)

    @model_validator(mode="after")
    def _check(self) -> LabelSet:
        if len({label.id for label in self.labels}) != len(self.labels):
            raise ValueError("label ids must be unique")
        if len({label.target for label in self.labels}) != 2:
            raise ValueError("labels must include targets and non-targets")
        return self

    @classmethod
    def load(cls, path: Path) -> LabelSet:
        """Read a label set from YAML."""
        return cls.model_validate(yaml.safe_load(path.read_text(encoding="utf-8")))

    @property
    def ids(self) -> list[str]:
        """Label identifiers in the column order of all probability matrices."""
        return [label.id for label in self.labels]

    @property
    def target_mask(self) -> np.ndarray:
        """Boolean vector over ``ids``: True where the label must be flagged."""
        return np.array([label.target for label in self.labels])

    def __getitem__(self, label_id: str) -> Label:
        return next(label for label in self.labels if label.id == label_id)


class Item(BaseModel):
    """One image for review. ``file`` is a content hash, so it reveals neither label nor source."""

    model_config = STRICT

    item_id: str
    file: str
    label: str
    source: str
    split: Split


def write_jsonl(path: Path, rows: Iterable[BaseModel]) -> Path:
    """Write models as newline-delimited JSON."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="\n") as handle:
        handle.writelines(row.model_dump_json() + "\n" for row in rows)
    return path


def read_items(path: Path) -> list[Item]:
    """Read items from newline-delimited JSON."""
    lines = path.read_text(encoding="utf-8").splitlines()
    return [Item.model_validate_json(line) for line in lines if line.strip()]


def _standardise(image: Image.Image, box: tuple[int, int, int, int] | None) -> bytes:
    """Crop, limit the longer side to MAX_SIDE, and re-encode without metadata."""
    image = ImageOps.exif_transpose(image).convert("RGB")
    if box is not None:
        image = image.crop(box)
    image.thumbnail((MAX_SIDE, MAX_SIDE), Image.Resampling.LANCZOS)
    buffer = io.BytesIO()
    image.save(buffer, format="JPEG", quality=90)
    return buffer.getvalue()


Job = tuple[Path, tuple[int, int, int, int] | None, str, str, bool]


def _prepare(job: Job, media_dir: Path) -> Item | None:
    path, box, label, source, is_train = job
    try:
        with Image.open(path) as image:
            if box is not None:
                box = _padded(box, image.size)
            data = _standardise(image, box)
    except (OSError, ValueError):
        return None
    digest = hashlib.sha256(data).hexdigest()
    (media_dir / f"{digest}.jpg").write_bytes(data)
    # A hash-based split is stable when files are added or processed in another order.
    in_calibration = int(digest[:8], 16) / 0xFFFFFFFF < CALIBRATION_SHARE
    split: Split = "train" if is_train else "pool"
    if source == "food101" and not is_train and in_calibration:
        split = "calibration"
    return Item(item_id=digest[:16], file=f"{digest}.jpg", label=label, source=source, split=split)


def _padded(
    box: tuple[int, int, int, int], size: tuple[int, int], margin: float = 0.05
) -> tuple[int, int, int, int]:
    """Bounding box enlarged by a margin and clipped to the image."""
    left, top, right, bottom = box
    dx, dy = round((right - left) * margin), round((bottom - top) * margin)
    return max(0, left - dx), max(0, top - dy), min(size[0], right + dx), min(size[1], bottom + dy)


def _food101_jobs(root: Path, labels: LabelSet, train_per_label: int) -> Iterator[Job]:
    for label in labels.labels:
        for split, limit in (("train", train_per_label), ("test", None)):
            names = (root / "meta" / f"{split}.txt").read_text(encoding="utf-8").splitlines()
            mine = [name for name in names if name.split("/")[0] == label.id][:limit]
            for name in mine:
                yield root / "images" / f"{name}.jpg", None, label.id, "food101", split == "train"


def _uecfood_jobs(root: Path, labels: LabelSet) -> Iterator[Job]:
    """Yield single-dish photos, cropped to the annotated dish."""
    boxes: dict[str, list[tuple[str, tuple[int, int, int, int]]]] = {}
    for info in root.glob("*/bb_info.txt"):
        for line in info.read_text(encoding="utf-8").splitlines()[1:]:
            name, *corners = line.split()
            left, top, right, bottom = map(int, corners)
            boxes.setdefault(name, []).append((info.parent.name, (left, top, right, bottom)))
    for label in labels.labels:
        for name, found in sorted(boxes.items()):
            if len(found) == 1 and found[0][0] == str(label.uecfood256):
                path = root / str(label.uecfood256) / f"{name}.jpg"
                yield path, found[0][1], label.id, "uecfood256", False


def prepare_food(
    food101: Path, uecfood256: Path | None, labels: LabelSet, out: Path, train_per_label: int = 750
) -> list[Item]:
    """Standardise both datasets into ``out/media`` and write ``out/items.jsonl``.

    Food-101 training photos form the split ``train``. Its test photos are divided into
    ``calibration`` and ``pool``. UECFood-256 photos form the shifted part of ``pool``.
    """
    media_dir = out / "media"
    media_dir.mkdir(parents=True, exist_ok=True)
    jobs = list(_food101_jobs(food101, labels, train_per_label))
    if uecfood256 is not None:
        jobs += _uecfood_jobs(uecfood256, labels)
    if not jobs:
        raise SafeError("No photos found. Check the dataset folders.")
    with ProcessPoolExecutor(mp_context=get_context("spawn")) as pool:
        prepared = pool.map(_prepare, jobs, [media_dir] * len(jobs), chunksize=64)
        unique: dict[str, Item] = {}
        clashes: set[str] = set()
        for item in prepared:
            if item is None:
                continue
            if item.item_id in unique and unique[item.item_id].label != item.label:
                clashes.add(item.item_id)
            unique.setdefault(item.item_id, item)
    items = [item for key, item in unique.items() if key not in clashes]
    write_jsonl(out / "items.jsonl", items)
    return items
