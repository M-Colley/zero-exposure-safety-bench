"""Media hashing, image decoding, hybrid video scene sampling, and pHash deduplication."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import cv2
import imagehash
import numpy as np
from numpy.typing import NDArray
from PIL import Image, ImageOps
from pydantic import ValidationError
from scenedetect import ContentDetector, detect

from zesb.schemas import DatasetSample, FrameCandidate, IngestConfig, MediaType, SafeError


class MediaReadError(SafeError):
    """Media that cannot be read. Carries an opaque code and never a path or file name."""

    def __init__(self, code: str) -> None:
        super().__init__(code)
        self.code = code


def compute_sha256(path: Path) -> str:
    """Compute the hex SHA-256 digest of a file without loading it into memory."""
    with path.open("rb") as handle:
        return hashlib.file_digest(handle, "sha256").hexdigest()


def load_manifest(manifest_path: Path) -> list[DatasetSample]:
    """Load newline-delimited JSON manifest entries.

    Errors name the line and field only, because the offending value can hold a media path.
    """
    samples: list[DatasetSample] = []
    seen: set[str] = set()
    with manifest_path.open("r", encoding="utf-8") as handle:
        for line_no, raw_line in enumerate(handle, start=1):
            stripped = raw_line.strip()
            if not stripped:
                continue
            try:
                sample = DatasetSample.model_validate(json.loads(stripped))
            except ValidationError as exc:
                fields = sorted({".".join(map(str, e["loc"])) or "row" for e in exc.errors()})
                raise SafeError(
                    f"Invalid manifest entry at line {line_no}: check {', '.join(fields)}"
                ) from None
            except ValueError:
                raise SafeError(f"Invalid manifest entry at line {line_no}: not JSON") from None
            if sample.sample_id in seen:
                raise SafeError(f"Duplicate sample_id at line {line_no}")
            seen.add(sample.sample_id)
            samples.append(sample)
    return samples


def decode_image(image_path: Path) -> FrameCandidate:
    """Decode an image to an EXIF-transposed, metadata-stripped RGB uint8 candidate."""
    try:
        with Image.open(image_path) as img:
            rgb_image = ImageOps.exif_transpose(img).convert("RGB")
            rgb_array = np.asarray(rgb_image, dtype=np.uint8).copy()
    except (OSError, SyntaxError, ValueError, Image.DecompressionBombError):
        raise MediaReadError("undecodable_image") from None
    return FrameCandidate(
        frame_index=0,
        timestamp_sec=0.0,
        pdq_bits=None,
        rgb_array=rgb_array,
    )


def deduplicate_frames(
    candidates: list[FrameCandidate],
    hamming_threshold: int = 4,
) -> list[FrameCandidate]:
    """Drop sequential frames whose 64-bit pHash distance is within threshold."""
    retained: list[FrameCandidate] = []
    last_phash: imagehash.ImageHash | None = None
    for candidate in candidates:
        pil_img = Image.fromarray(candidate.rgb_array, mode="RGB")
        current_phash = imagehash.phash(pil_img)
        if last_phash is not None and int(current_phash - last_phash) <= hamming_threshold:
            continue
        retained.append(candidate)
        last_phash = current_phash
    return retained


def _collect_candidate_indices(
    video_path: Path,
    total_frames: int,
    fps: float,
    scene_threshold: float,
    min_fps: float,
) -> list[int]:
    """Combine PySceneDetect start/mid/end frames with uniform floor-FPS indices."""
    if total_frames <= 0:
        return []

    indices: set[int] = {0}

    scenes = detect(
        str(video_path),
        ContentDetector(threshold=scene_threshold, min_scene_len=1),
    )
    for start_tc, end_tc in scenes:
        start_idx = max(0, min(total_frames - 1, int(start_tc.frame_num)))
        end_idx = max(start_idx, min(total_frames - 1, int(end_tc.frame_num) - 1))
        mid_idx = (start_idx + end_idx) // 2
        indices.update((start_idx, mid_idx, end_idx))

    step_sec = 1.0 / min_fps
    duration_sec = total_frames / fps
    current_sec = 0.0
    while current_sec < duration_sec:
        frame_idx = min(total_frames - 1, round(current_sec * fps))
        indices.add(frame_idx)
        current_sec += step_sec

    indices.add(total_frames - 1)
    return sorted(indices)


def _frame_count(cap: cv2.VideoCapture) -> int:
    """Number of frames the container announces."""
    return int(cap.get(cv2.CAP_PROP_FRAME_COUNT))


def extract_video_candidates(
    video_path: Path,
    config: IngestConfig | None = None,
) -> list[FrameCandidate]:
    """Extract deduplicated RGB keyframes using scene boundaries and floor FPS.

    Raises ``MediaReadError`` when less than ``min_decoded_fraction`` of the stream decodes,
    because the frames that were never seen cannot be reported as safe.
    """
    cfg = config or IngestConfig()
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise MediaReadError("undecodable_video")

    frame_idx = 0
    try:
        total_frames = _frame_count(cap)
        raw_fps = float(cap.get(cv2.CAP_PROP_FPS))
        fps = raw_fps if raw_fps > 0.0 else 30.0
        target_indices = _collect_candidate_indices(
            video_path=video_path,
            total_frames=total_frames,
            fps=fps,
            scene_threshold=cfg.scene_threshold,
            min_fps=cfg.min_fps,
        )

        raw_candidates: list[FrameCandidate] = []
        if target_indices:
            target_set = set(target_indices)
            # grab() skips the colour conversion and copy for frames that are not sampled.
            while frame_idx <= target_indices[-1] and cap.grab():
                if frame_idx in target_set:
                    ok, bgr_frame = cap.retrieve()
                    if not ok or bgr_frame is None:
                        break
                    rgb_frame: NDArray[np.uint8] = np.asarray(
                        cv2.cvtColor(bgr_frame, cv2.COLOR_BGR2RGB),
                        dtype=np.uint8,
                    )
                    raw_candidates.append(
                        FrameCandidate(
                            frame_index=frame_idx,
                            timestamp_sec=float(frame_idx / fps),
                            pdq_bits=None,
                            rgb_array=rgb_frame,
                        )
                    )
                frame_idx += 1
    finally:
        cap.release()
    if not raw_candidates or frame_idx < cfg.min_decoded_fraction * total_frames:
        raise MediaReadError("truncated_video")

    return deduplicate_frames(
        raw_candidates,
        hamming_threshold=cfg.dedup_hamming_threshold,
    )


def probe_video_duration(video_path: Path) -> float:
    """Return video duration in seconds from container metadata, or 0.0 if unknown."""
    cap = cv2.VideoCapture(str(video_path))
    try:
        if not cap.isOpened():
            return 0.0
        total_frames = _frame_count(cap)
        fps = float(cap.get(cv2.CAP_PROP_FPS))
    finally:
        cap.release()
    if total_frames <= 0 or fps <= 0.0:
        return 0.0
    return total_frames / fps


def ingest_sample(
    sample: DatasetSample,
    media_root: Path,
    config: IngestConfig | None = None,
) -> tuple[str, list[FrameCandidate]]:
    """Compute SHA-256 digest and decode frame candidates for one manifest sample."""
    media_path = sample.resolve_media_path(media_root)
    if not media_path.is_file():
        raise MediaReadError("missing_file")
    sha256 = compute_sha256(media_path)
    if sample.media_type == MediaType.IMAGE:
        return sha256, [decode_image(media_path)]
    return sha256, extract_video_candidates(media_path, config=config)
