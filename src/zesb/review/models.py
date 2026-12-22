"""Offline image models that turn photos into label probabilities.

Embeddings are computed once per checkpoint and cached. Zero-shot classification, the trained
classification head and the visible-detail proxy all reuse the cached embeddings.
"""

from __future__ import annotations

import json
import string
from collections.abc import Callable, Sequence
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any
from zlib import crc32

import cv2
import numpy as np
from numpy.typing import NDArray

from zesb.review.items import Item, LabelSet
from zesb.review.masking import (
    MASKED_STYLES,
    RAW_RANGE,
    SEGMENTERS,
    MaskScale,
    MaskStyle,
    apply_raw,
    fallback_segments,
    fit_scale,
    load_segmenter,
    segments_source,
)
from zesb.schemas import SafeError

Array = NDArray[np.float32]
ImageArray = NDArray[np.uint8]
Transform = Callable[[ImageArray, Item], ImageArray]

CHECKPOINTS = {
    "resnet18": "microsoft/resnet-18",
    "clip": "openai/clip-vit-base-patch32",
    "siglip2": "google/siglip2-base-patch16-224",
    "tipsv2": "google/tipsv2-b14",
    "qwen3.5": "Qwen/Qwen3.5-9B",
    "qwen3.8": "Qwen/Qwen3.8-27B",
    "qwen3-vl-embedding": "Qwen/Qwen3-VL-Embedding-2B",
}
"""Short names. Every other name is read as a Hugging Face repository or a local folder."""


def read_rgb(path: Path) -> ImageArray:
    """Read an image as RGB. Errors do not name the file."""
    raw = cv2.imdecode(np.fromfile(path, dtype=np.uint8), cv2.IMREAD_COLOR)
    if raw is None:
        raise SafeError("An image could not be decoded")
    return np.asarray(cv2.cvtColor(raw, cv2.COLOR_BGR2RGB), dtype=np.uint8)


def _torch() -> Any:
    try:
        import torch
    except ImportError:
        raise SafeError("Install the extra 'models' to run image models") from None
    return torch


def _pooled(output: Any) -> Any:
    return getattr(output, "pooler_output", output)


class Embedder:
    """Frozen image encoder from the Hugging Face hub or from a local folder."""

    def __init__(self, checkpoint: str) -> None:
        from transformers import AutoImageProcessor, AutoModel

        self.torch = _torch()
        self.checkpoint = CHECKPOINTS.get(checkpoint, checkpoint)
        self.device = "cuda" if self.torch.cuda.is_available() else "cpu"
        self.model = AutoModel.from_pretrained(self.checkpoint).eval().to(self.device)
        self.processor = AutoImageProcessor.from_pretrained(self.checkpoint)
        # Half precision is two to three times as fast where the hardware supports it.
        supported = getattr(self.torch.cpu, "_is_avx512_bf16_supported", lambda: False)
        self.half = self.device == "cuda" or supported()

    def images(self, batch: Sequence[ImageArray]) -> Array:
        """Unit-length embeddings of RGB images."""
        half = self.torch.autocast(self.device, dtype=self.torch.bfloat16, enabled=self.half)
        with self.torch.inference_mode(), half:
            inputs = self.processor(images=list(batch), return_tensors="pt").to(self.device)
            if hasattr(self.model, "get_image_features"):
                features = _pooled(self.model.get_image_features(**inputs))
            else:
                features = _pooled(self.model(**inputs)).flatten(1)
            return self._unit(features)

    def zero_shot(self, features: Array, labels: LabelSet) -> Array:
        """Label probabilities from the similarity between images and label names."""
        from transformers import AutoTokenizer

        tokenizer = AutoTokenizer.from_pretrained(self.checkpoint)
        prompts = [labels.prompt.format(label.name.lower()) for label in labels.labels]
        with self.torch.inference_mode():
            # SigLIP and TIPS were trained with padding to 64 tokens; CLIP ignores the padding.
            tokens = tokenizer(prompts, padding="max_length", max_length=64, truncation=True)
            tokens = tokenizer.pad(tokens, return_tensors="pt").to(self.device)
            text = self._unit(_pooled(self.model.get_text_features(**tokens)))
            if hasattr(self.model, "logit_scale"):
                scale = float(self.model.logit_scale.exp())
            else:  # TIPS stores the temperature itself
                scale = 1.0 / float(self.model.temperature)
        return softmax(scale * features @ text.T)

    def _unit(self, features: Any) -> Array:
        return np.asarray(
            self.torch.nn.functional.normalize(features.float(), dim=-1).cpu(), dtype=np.float32
        )


class SentenceEmbedder(Embedder):
    """Image encoder in the Sentence Transformers format, for example Qwen3-VL-Embedding."""

    def __init__(self, checkpoint: str) -> None:
        from sentence_transformers import SentenceTransformer

        self.checkpoint = CHECKPOINTS.get(checkpoint, checkpoint)
        self.model = SentenceTransformer(self.checkpoint, model_kwargs={"dtype": "auto"})

    def images(self, batch: Sequence[ImageArray]) -> Array:
        """Unit-length embeddings of RGB images."""
        from PIL import Image

        photos = [Image.fromarray(image) for image in batch]
        return np.asarray(
            self.model.encode(photos, normalize_embeddings=True, show_progress_bar=False),
            dtype=np.float32,
        )

    def zero_shot(self, features: Array, labels: LabelSet) -> Array:
        """Not defined: these checkpoints have no calibrated image-text temperature."""
        raise SafeError("This model needs a trained head")


def load_embedder(checkpoint: str) -> Embedder:
    """Encoder for a name in ``CHECKPOINTS``, a Hugging Face repository, or a local folder."""
    from transformers.utils import cached_file

    marker = cached_file(
        CHECKPOINTS.get(checkpoint, checkpoint),
        "modules.json",
        _raise_exceptions_for_missing_entries=False,
        _raise_exceptions_for_connection_errors=False,
    )
    return SentenceEmbedder(checkpoint) if marker else Embedder(checkpoint)


def softmax(logits: NDArray[Any]) -> Array:
    """Row-wise softmax."""
    shifted = np.exp(logits - logits.max(axis=1, keepdims=True))
    return np.asarray(shifted / shifted.sum(axis=1, keepdims=True), dtype=np.float32)


def cached_features(cache: Path, items: Sequence[Item]) -> Array | None:
    """Stored embeddings if they belong to exactly these items."""
    if cache.exists():
        with np.load(cache) as stored:
            if np.array_equal(stored["item_ids"], [item.item_id for item in items]):
                return np.asarray(stored["features"], dtype=np.float32)
    return None


def embed_items(
    embedder: Embedder,
    items: Sequence[Item],
    media_dir: Path,
    cache: Path | None = None,
    transform: Transform | None = None,
    batch_size: int = 32,
) -> Array:
    """Embed items in order and store the result in ``cache``."""

    def load(item: Item) -> ImageArray:
        image = read_rgb(media_dir / item.file)
        return image if transform is None else transform(image, item)

    chunks = []
    with ThreadPoolExecutor() as pool:
        for start in range(0, len(items), batch_size):
            images = list(pool.map(load, items[start : start + batch_size]))
            chunks.append(embedder.images(images))
    features = np.concatenate(chunks)
    if cache is not None:
        cache.parent.mkdir(parents=True, exist_ok=True)
        np.savez(cache, item_ids=[item.item_id for item in items], features=features)
    return features


def train_head(features: Array, item_labels: Sequence[str], labels: LabelSet) -> Any:
    """Logistic regression on frozen embeddings; columns follow the label set."""
    from sklearn.linear_model import LogisticRegression

    index = {label_id: i for i, label_id in enumerate(labels.ids)}
    head = LogisticRegression(C=100.0, max_iter=2000)
    return head.fit(features, np.array([index[label] for label in item_labels]))


def calibrate_masks(
    embedder: Embedder,
    train: Sequence[Item],
    test: Sequence[Item],
    media_dir: Path,
    labels: LabelSet,
    segments_dir: Path | None = None,
    grid: int = 6,
) -> tuple[MaskScale, dict[str, Any]]:
    """Measure how much usable detail each mask setting leaves and build the strength scale.

    For every setting, a classifier is trained on photos masked in this way and tested on other
    photos masked in the same way. A classifier trained on unmasked photos would not do, because
    it fails on line drawings of any precision: they are an unfamiliar kind of image to it. The
    test photos must not occur in the study.
    """
    items = [*train, *test]
    index = {label_id: i for i, label_id in enumerate(labels.ids)}
    truth = np.array([index[item.label] for item in test])
    segments: dict[str, NDArray[np.uint8]] = {}

    def accuracy(style: MaskStyle, raw: float) -> float:
        def mask(image: ImageArray, item: Item) -> ImageArray:
            if style is MaskStyle.SILHOUETTE and item.item_id not in segments:
                segments[item.item_id] = (
                    fallback_segments(image)
                    if segments_dir is None
                    else read_segments(segments_dir / f"{item.item_id}.png")
                )
            return apply_raw(image, style, raw, segments.get(item.item_id))

        features = embed_items(embedder, items, media_dir, transform=mask)
        head = train_head(features[: len(train)], [item.label for item in train], labels)
        return float((head.predict(features[len(train) :]) == truth).mean())

    unmasked = accuracy(MaskStyle.NONE, 0.0)
    raw_grid = {style: np.geomspace(*RAW_RANGE[style], grid) for style in MASKED_STYLES}
    measured = {
        style: np.array([accuracy(style, float(raw)) for raw in raws])
        for style, raws in raw_grid.items()
    }
    scale = fit_scale(
        proxy=embedder.checkpoint,
        raw_grid=raw_grid,
        accuracy=measured,
        unmasked_accuracy=unmasked,
        chance=1.0 / len(labels.labels),
    )
    record = {
        "training_photos": len(train),
        "test_photos": len(test),
        "unmasked_accuracy": unmasked,
        "raw": {style.value: raws.tolist() for style, raws in raw_grid.items()},
        "accuracy": {style.value: values.tolist() for style, values in measured.items()},
    }
    return scale, record


def segment_items(
    data: Path, items: Sequence[Item], model: str, objects: Sequence[str], limit: int | None = None
) -> None:
    """Store the segments of all photos that have none yet. Maps of unknown origin are replaced."""
    folder, known = data / "segments", segments_source(data)
    source = {"model": SEGMENTERS.get(model, model), "objects": ", ".join(objects)}
    if known not in ({}, source):
        raise SafeError(
            "The folder 'segments' belongs to another model or list of objects. Delete it first"
        )
    missing = [i for i in items if not (known and (folder / f"{i.item_id}.png").exists())][:limit]
    if not missing:
        return
    segmenter = load_segmenter(model, objects)
    folder.mkdir(exist_ok=True)
    (folder / "source.json").write_text(json.dumps(source, indent=1) + "\n", encoding="utf-8")
    for item in missing:
        encoded = cv2.imencode(".png", segmenter(read_rgb(data / "media" / item.file)))[1]
        part = folder / f"{item.item_id}.part"  # An interrupted run leaves no broken map
        part.write_bytes(encoded.tobytes())
        part.replace(folder / f"{item.item_id}.png")


def read_segments(path: Path) -> NDArray[np.uint8]:
    """Read a stored label map."""
    raw = cv2.imdecode(np.fromfile(path, dtype=np.uint8), cv2.IMREAD_GRAYSCALE)
    if raw is None:
        raise SafeError("A segment map could not be decoded")
    return np.asarray(raw, dtype=np.uint8)


class VisionLanguageChooser:
    """Vision-language model that answers a multiple-choice question about each photo.

    Every label is assigned one letter. The probabilities are the softmax over the
    next-token logits of these letters, so one forward pass scores all labels. Small models
    prefer early options, so the order of the labels changes from photo to photo.
    """

    def __init__(self, checkpoint: str, labels: LabelSet) -> None:
        from transformers import AutoModelForImageTextToText, AutoProcessor

        self.torch = _torch()
        self.device = "cuda" if self.torch.cuda.is_available() else "cpu"
        name = CHECKPOINTS.get(checkpoint, checkpoint)
        self.model = AutoModelForImageTextToText.from_pretrained(name, dtype="auto").eval()
        self.model.to(self.device)
        self.processor = AutoProcessor.from_pretrained(name)
        self.names = [label.name for label in labels.labels]
        letters = string.ascii_uppercase + string.ascii_lowercase
        if len(self.names) > len(letters):
            raise SafeError(f"At most {len(letters)} labels fit into one multiple-choice question")
        self.letters = letters[: len(self.names)]
        self.letter_ids = [self.processor.tokenizer.encode(letter)[0] for letter in self.letters]

    def score(self, items: Sequence[Item], media_dir: Path, cache: Path) -> Array:
        """Label probabilities of all items; finished items are stored and not scored again."""
        known: dict[str, Array] = {}
        if cache.exists():
            with np.load(cache) as stored:
                known = dict(zip(stored["item_ids"], stored["probabilities"], strict=True))
        cache.parent.mkdir(parents=True, exist_ok=True)
        missing = [item for item in items if item.item_id not in known]
        for number, item in enumerate(missing, start=1):
            order = np.random.default_rng(crc32(item.item_id.encode())).permutation(len(self.names))
            known[item.item_id] = self.probabilities(read_rgb(media_dir / item.file), order)
            if number % 500 == 0 or number == len(missing):
                np.savez(cache, item_ids=list(known), probabilities=np.stack(list(known.values())))
        return np.stack([known[item.item_id] for item in items])

    def probabilities(self, image: ImageArray, order: NDArray[np.int64]) -> Array:
        """Label probabilities of one photo when the labels are offered in the given order."""
        from PIL import Image

        options = "\n".join(
            f"{letter}. {self.names[i]}" for letter, i in zip(self.letters, order, strict=True)
        )
        question = f"Which option does the photo show?\n{options}\nAnswer with one letter."
        content = [
            {"type": "image", "image": Image.fromarray(image)},
            {"type": "text", "text": question},
        ]
        inputs = self.processor.apply_chat_template(
            [{"role": "user", "content": content}],
            add_generation_prompt=True,
            tokenize=True,
            return_dict=True,
            return_tensors="pt",
            enable_thinking=False,  # the next token must be the letter
        ).to(self.device)
        with self.torch.inference_mode():
            logits = self.model(**inputs, logits_to_keep=1).logits[0, -1, self.letter_ids]
        result = np.empty(len(order), dtype=np.float32)
        result[order] = softmax(np.asarray(logits.float().cpu())[None])[0]
        return result
