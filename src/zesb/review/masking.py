"""Four masking styles with a common strength scale.

Raw parameters are fractions of the shorter image side, so a setting removes the same detail at
every resolution. ``MaskScale`` maps a strength in [0, 1] to the raw parameter of each style.
The map is calibrated with classifiers trained on masked photos or with people. Strength 0 keeps
most of the detail that they use, strength 1 removes nearly all of it, and equal strengths leave
equal detail in all styles.
"""

from __future__ import annotations

import json
from collections.abc import Callable, Iterable, Sequence
from enum import StrEnum
from pathlib import Path
from typing import Any

import cv2
import numpy as np
from numpy.typing import NDArray
from pydantic import BaseModel, Field

from zesb.review.items import STRICT
from zesb.schemas import SafeError

ImageArray = NDArray[np.uint8]
Segments = NDArray[np.uint8]


class MaskStyle(StrEnum):
    """Ways to hide detail. ``NONE`` shows the original."""

    NONE = "none"
    BLUR = "blur"
    PIXELATE = "pixelate"
    LINES = "lines"
    SILHOUETTE = "silhouette"


MASKED_STYLES: tuple[MaskStyle, ...] = tuple(s for s in MaskStyle if s is not MaskStyle.NONE)

RAW_RANGE: dict[MaskStyle, tuple[float, float]] = {
    MaskStyle.BLUR: (0.004, 0.16),
    MaskStyle.PIXELATE: (0.01, 0.40),
    MaskStyle.LINES: (0.002, 0.05),
    MaskStyle.SILHOUETTE: (0.0005, 0.35),
}
"""Search range per style: blur SD, cell size, edge smoothing SD, and smallest segment area."""


def _reduced_blur(rgb: ImageArray, sd: float, pixels: float) -> ImageArray:
    """Blur at the lowest resolution where the blur still spans ``pixels`` pixels.

    Wide blurs leave no detail that full resolution would keep, so this only saves time.
    """
    height, width = rgb.shape[:2]
    sigma = sd * min(height, width)
    factor = max(1.0, sigma / pixels)
    size = (max(1, round(width / factor)), max(1, round(height / factor)))
    small = _resize(rgb, size, cv2.INTER_AREA) if factor > 1.0 else rgb
    return np.asarray(cv2.GaussianBlur(small, (0, 0), sigma / factor), dtype=np.uint8)


def blur(rgb: ImageArray, sd: float) -> ImageArray:
    """Gaussian blur with a standard deviation given as a fraction of the shorter side."""
    size = (rgb.shape[1], rgb.shape[0])
    return _resize(_reduced_blur(rgb, sd, pixels=4.0), size, cv2.INTER_CUBIC)


def pixelate(rgb: ImageArray, cell: float) -> ImageArray:
    """Square cells of the mean colour; ``cell`` is a fraction of the shorter side."""
    height, width = rgb.shape[:2]
    size = max(1.0, cell * min(height, width))
    grid = (max(1, round(width / size)), max(1, round(height / size)))
    return _resize(_resize(rgb, grid, cv2.INTER_AREA), (width, height), cv2.INTER_NEAREST)


def line_drawing(rgb: ImageArray, smoothing: float) -> ImageArray:
    """Black contours on white. Stronger smoothing leaves fewer and coarser lines."""
    gray = cv2.cvtColor(_reduced_blur(rgb, smoothing, pixels=1.5), cv2.COLOR_RGB2GRAY)
    # Thresholds follow the gradient distribution, because smoothing lowers all gradients.
    gx, gy = cv2.Sobel(gray, cv2.CV_16S, 1, 0), cv2.Sobel(gray, cv2.CV_16S, 0, 1)
    high = max(8.0, float(np.quantile(np.abs(gx).astype(np.int32) + np.abs(gy), 0.92)))
    edges = np.asarray(cv2.Canny(gx, gy, 0.4 * high, high), dtype=np.uint8)
    lines = _resize(edges, (rgb.shape[1], rgb.shape[0]), cv2.INTER_LINEAR) > 96
    return np.repeat(np.where(lines, 0, 255).astype(np.uint8)[..., None], 3, axis=2)


def silhouette(rgb: ImageArray, segments: Segments, min_area: float) -> ImageArray:
    """Flat mean colour per segment. Segments below ``min_area`` of the photo are dropped.

    ``segments`` holds 0 for background and 1, 2, ... for objects.
    """
    labels = _resize(segments, (rgb.shape[1], rgb.shape[0]), cv2.INTER_NEAREST)
    counts = np.bincount(labels.ravel(), minlength=256)
    kept = counts >= min_area * labels.size
    kept[0] = True
    if not kept[1:].any() and counts[1:].any():
        kept[1 + int(counts[1:].argmax())] = True
    labels = np.where(kept[labels], labels, 0)
    totals = np.stack(
        [np.bincount(labels.ravel(), rgb[..., c].ravel(), minlength=256) for c in range(3)], axis=1
    )
    sizes = np.maximum(np.bincount(labels.ravel(), minlength=256), 1)[:, None]
    colours = np.round(totals / sizes).astype(np.uint8)
    return np.asarray(colours[labels], dtype=np.uint8)


def _resize(image: NDArray[Any], size: tuple[int, int], interpolation: int) -> ImageArray:
    return np.asarray(cv2.resize(image, size, interpolation=interpolation), dtype=np.uint8)


def apply_raw(
    rgb: ImageArray, style: MaskStyle, raw: float, segments: Segments | None = None
) -> ImageArray:
    """Mask an image with a raw style parameter."""
    simple: dict[MaskStyle, Callable[[ImageArray, float], ImageArray]] = {
        MaskStyle.BLUR: blur,
        MaskStyle.PIXELATE: pixelate,
        MaskStyle.LINES: line_drawing,
    }
    if style is MaskStyle.NONE:
        return rgb
    if style is MaskStyle.SILHOUETTE:
        return silhouette(rgb, segments if segments is not None else fallback_segments(rgb), raw)
    return simple[style](rgb, raw)


class MaskScale(BaseModel):
    """Calibrated relation between strength, raw parameter, and visible detail.

    ``raw`` and ``detail`` are tabulated on a common grid of strengths per style. ``detail`` is
    the classifier accuracy that remains, rescaled so that 0 is chance and 1 is unmasked.
    ``reachable`` holds the lowest and highest strength that a style can produce. A line drawing,
    for example, always lacks colour, so it has no weak version. ``segments`` names the model
    behind the silhouettes and is empty for the segmentation without a neural network.
    """

    model_config = STRICT

    proxy: str
    segments: dict[str, str] = Field(default_factory=dict)
    strengths: list[float] = Field(min_length=2)
    raw: dict[MaskStyle, list[float]]
    detail: dict[MaskStyle, list[float]]
    reachable: dict[MaskStyle, tuple[float, float]]

    def raw_value(self, style: MaskStyle, strength: float) -> float:
        """Raw parameter of a style at a strength in [0, 1]."""
        return float(np.interp(strength, self.strengths, self.raw[style]))

    def visible_detail(self, style: MaskStyle, strength: float) -> float:
        """Share of task-relevant detail that stays visible; 1 for an unmasked photo."""
        if style is MaskStyle.NONE:
            return 1.0
        return float(np.interp(strength, self.strengths, self.detail[style]))

    def apply(
        self,
        rgb: ImageArray,
        style: MaskStyle,
        strength: float,
        segments: Segments | None = None,
    ) -> ImageArray:
        """Mask an image at a strength in [0, 1]."""
        if style is MaskStyle.NONE:
            return rgb
        return apply_raw(rgb, style, self.raw_value(style, strength), segments)

    def save(self, path: Path) -> None:
        """Write the scale as JSON."""
        path.write_text(json.dumps(self.model_dump(mode="json"), indent=1) + "\n", encoding="utf-8")

    @classmethod
    def load(cls, path: Path) -> MaskScale:
        """Read a scale from JSON."""
        return cls.model_validate_json(path.read_text(encoding="utf-8"))


def segments_source(data: Path) -> dict[str, str]:
    """Model and objects behind the stored segments; empty if there are none."""
    path = data / "segments" / "source.json"
    if not path.exists():
        return {}
    return {str(k): str(v) for k, v in json.loads(path.read_text(encoding="utf-8")).items()}


def load_scale(data: Path, item_ids: Iterable[str]) -> MaskScale:
    """Strength scale of a data folder, if it fits the silhouettes of all given photos."""
    scale, source = MaskScale.load(data / "mask_scale.json"), segments_source(data)
    if source != scale.segments:
        raise SafeError(
            "The strength scale was measured with other silhouettes. Run 'zesb review calibrate'"
        )
    missing = sum(not (data / "segments" / f"{item_id}.png").exists() for item_id in item_ids)
    if source and missing:
        raise SafeError(f"{missing} photos have no segments. Run 'zesb review segment' again")
    return scale


def fit_scale(
    proxy: str,
    raw_grid: dict[MaskStyle, NDArray[np.float64]],
    accuracy: dict[MaskStyle, NDArray[np.float64]],
    unmasked_accuracy: float,
    chance: float,
    detail_range: tuple[float, float] = (0.9, 0.05),
    steps: int = 21,
    precision: float = 0.01,
) -> MaskScale:
    """Turn measured classifier accuracy per raw parameter into a common strength scale.

    Accuracy is made monotone with isotonic regression over the logarithm of the parameter.
    Strength then lowers the visible detail linearly between the two ends of ``detail_range``.
    Strengths at which a style misses the wanted detail by more than ``precision`` are outside its
    reachable range.
    """
    from sklearn.isotonic import IsotonicRegression

    strengths = np.linspace(0.0, 1.0, steps)
    wanted = np.interp(strengths, [0.0, 1.0], detail_range)
    raw: dict[MaskStyle, list[float]] = {}
    detail: dict[MaskStyle, list[float]] = {}
    reachable: dict[MaskStyle, tuple[float, float]] = {}
    for style, grid in raw_grid.items():
        share = np.clip((accuracy[style] - chance) / (unmasked_accuracy - chance), 0.0, 1.0)
        log_raw = np.log(grid)
        smooth = IsotonicRegression(increasing=False).fit_transform(log_raw, share)
        # A small slope makes flat stretches invertible without changing the values visibly.
        smooth = smooth - 1e-6 * np.arange(len(smooth))
        position = np.interp(-wanted, -smooth, log_raw)
        raw[style] = [float(v) for v in np.exp(position)]
        reached = np.interp(position, log_raw, smooth)
        detail[style] = [float(v) for v in reached]
        hits = strengths[np.abs(reached - wanted) <= precision]
        if not len(hits):
            raise SafeError(f"The style {style.value} never keeps between 5% and 90% of the detail")
        reachable[style] = (float(hits[0]), float(hits[-1]))
    return MaskScale(
        proxy=proxy,
        strengths=[float(s) for s in strengths],
        raw=raw,
        detail=detail,
        reachable=reachable,
    )


def fallback_segments(rgb: ImageArray, scale: float = 300.0) -> Segments:
    """Graph-based segmentation without a neural network, used for photos without stored masks."""
    from skimage.segmentation import felzenszwalb

    height, width = rgb.shape[:2]
    factor = 256 / max(height, width)
    small = _resize(rgb, (round(width * factor), round(height * factor)), cv2.INTER_AREA)
    return rank_by_area(felzenszwalb(small, scale=scale, sigma=0.8, min_size=60) + 1)


def rank_by_area(labels: NDArray[Any], limit: int = 254) -> Segments:
    """Renumber segments by falling area; 0 stays background and small surplus joins it."""
    ids, inverse, counts = np.unique(labels, return_inverse=True, return_counts=True)
    counts = np.where(ids == 0, -1, counts)
    order = np.argsort(-counts, kind="stable")
    rank = np.zeros(len(ids), dtype=np.int64)
    rank[order] = np.arange(1, len(ids) + 1)
    rank[(ids == 0) | (rank > limit)] = 0
    return np.asarray(rank[inverse].reshape(labels.shape), dtype=np.uint8)


SEGMENTERS = {
    "sam3": "facebook/sam3",
    "sam3.1": "unsloth/sam3.1",
    "sam2": "facebook/sam2.1-hiera-large",
}
"""Short names of segmentation models. SAM 3 and 3.1 use the SAM License, SAM 2.1 Apache-2.0."""


def load_segmenter(model: str, objects: Sequence[str]) -> Callable[[ImageArray], Segments]:
    """Segmenter of everything in a photo or, for SAM 3, of the ``objects`` in the label set."""
    from transformers import AutoConfig

    checkpoint = SEGMENTERS.get(model, model)
    try:
        kind = AutoConfig.from_pretrained(checkpoint).model_type
        if objects and kind.startswith("sam3"):
            return ObjectSegmenter(checkpoint, objects)
        if kind == "sam3":
            raise SafeError("This model needs the list 'objects' in the label set")
        return GridSegmenter(checkpoint)
    except OSError as exc:
        if "gated repo" not in str(exc):
            raise
        raise SafeError(
            f"Accept the license at https://huggingface.co/{checkpoint}, then log in with "
            "'hf auth login'. SAM 2.1 needs neither: --model sam2"
        ) from None


def label_map(masks: Iterable[NDArray[np.bool_]], shape: tuple[int, int]) -> Segments:
    """Label map of object masks. Smaller objects lie on top of larger ones."""
    labels = np.zeros(shape, dtype=np.int64)
    for number, mask in enumerate(sorted(masks, key=lambda m: -int(m.sum())), start=1):
        labels[mask] = number
    return np.asarray(cv2.medianBlur(rank_by_area(labels), 7), dtype=np.uint8)  # drops speckles


class ObjectSegmenter:
    """Masks of all objects that match short noun phrases, from SAM 3."""

    def __init__(self, checkpoint: str, objects: Sequence[str], threshold: float = 0.5) -> None:
        import torch
        from transformers import Sam3Model, Sam3Processor

        self.torch, self.threshold = torch, threshold
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        self.model = Sam3Model.from_pretrained(checkpoint, dtype="auto").eval().to(self.device)
        self.processor = Sam3Processor.from_pretrained(checkpoint)
        self.prompts = [self.processor(text=o, return_tensors="pt") for o in objects]

    def __call__(self, rgb: ImageArray) -> Segments:
        """Label map of the photo. The image is encoded once for all phrases."""
        from PIL import Image

        image = self.processor(images=Image.fromarray(rgb), return_tensors="pt")
        pixels = image["pixel_values"].to(self.device, self.model.dtype)
        masks: list[NDArray[np.bool_]] = []
        with self.torch.inference_mode():
            view = self.model.get_vision_features(pixel_values=pixels)
            for prompt in self.prompts:
                output = self.model(vision_embeds=view, **prompt.to(self.device))
                found = self.processor.post_process_instance_segmentation(
                    output, threshold=self.threshold, target_sizes=[rgb.shape[:2]]
                )
                masks.extend(found[0]["masks"].cpu().numpy().astype(bool))
        return label_map(masks, (rgb.shape[0], rgb.shape[1]))


class GridSegmenter:
    """Masks of everything in a photo, from SAM 3 or SAM 2.1 with a grid of points."""

    def __init__(self, checkpoint: str, points: int = 16) -> None:
        import torch
        from transformers import pipeline

        self.points = points
        self.pipe = pipeline(
            "mask-generation", model=checkpoint, device=0 if torch.cuda.is_available() else -1
        )

    def __call__(self, rgb: ImageArray) -> Segments:
        """Label map of the photo."""
        from PIL import Image

        found = self.pipe(
            Image.fromarray(rgb),
            points_per_batch=64,
            points_per_crop=self.points,
            pred_iou_thresh=0.7,  # The usual limits (0.88 and 0.95) drop most dishes
            stability_score_thresh=0.8,
        )
        masks = (np.asarray(mask, dtype=bool) for mask in found["masks"])
        return label_map(masks, (rgb.shape[0], rgb.shape[1]))
