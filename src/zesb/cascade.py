"""Three-stage cascade router and video pooling."""

from __future__ import annotations

import asyncio
import time
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Literal

from zesb.ingest import MediaReadError, ingest_sample, probe_video_duration
from zesb.schemas import (
    UNREADABLE_SHA256,
    BenchmarkConfig,
    CascadeResult,
    DatasetSample,
    FrameCandidate,
    MediaType,
    StagePrediction,
    VerdictStatus,
)
from zesb.stages.base import StageAdapter

TriggeredStage = Literal["HASH", "CLASSIFIER", "VLM", "NONE"]

_STAGE_PRIORITY: dict[TriggeredStage, int] = {
    "NONE": 0,
    "CLASSIFIER": 1,
    "VLM": 2,
    "HASH": 3,
}


@dataclass(frozen=True)
class FrameOutcome:
    """Evaluation outcome for a single frame candidate."""

    timestamp_sec: float
    prediction: StagePrediction
    triggered_stage: TriggeredStage


_REVIEW_VERDICTS: frozenset[VerdictStatus] = frozenset(
    {
        VerdictStatus.SENSITIVE,
        VerdictStatus.PROVIDER_BLOCKED,
        VerdictStatus.MODEL_REFUSED,
    }
)


def review_window_seconds(
    outcomes: list[FrameOutcome],
    window_sec: float,
    positive_threshold: float,
    duration_sec: float,
) -> float:
    """Length of the union of review windows [t, t + window_sec] over flagged frames."""
    intervals = sorted(
        (o.timestamp_sec, min(duration_sec, o.timestamp_sec + window_sec))
        for o in outcomes
        if o.prediction.verdict in _REVIEW_VERDICTS or o.prediction.risk_score >= positive_threshold
    )
    total = 0.0
    cur_start, cur_end = -1.0, -1.0
    for start, end in intervals:
        if start > cur_end:
            total += max(0.0, cur_end - cur_start)
            cur_start, cur_end = start, end
        else:
            cur_end = max(cur_end, end)
    total += max(0.0, cur_end - cur_start)
    return total


def pool_video_outcomes(
    outcomes: list[FrameOutcome],
    positive_threshold: float,
) -> tuple[VerdictStatus, float, list[str], TriggeredStage, list[float]]:
    """Aggregate frame predictions by taking the maximum frame risk.

    Pooling fails closed: media is SAFE only when every sampled frame was scored. An unscored
    frame turns an otherwise unflagged item into ERROR, which routes it to human review.
    """
    if not outcomes:
        return VerdictStatus.ERROR, 0.0, [], "NONE", []

    ordered = sorted(outcomes, key=lambda item: item.timestamp_sec)
    verdicts = {item.prediction.verdict for item in ordered}
    risk_score = max(item.prediction.risk_score for item in ordered)
    peaks = [o for o in ordered if abs(o.prediction.risk_score - risk_score) <= 1e-9]
    stage = max((o.triggered_stage for o in peaks), key=_STAGE_PRIORITY.__getitem__)
    if stage == "NONE":
        stage = max((o.triggered_stage for o in ordered), key=_STAGE_PRIORITY.__getitem__)
    categories = {
        category
        for o in ordered
        if o.prediction.verdict in _REVIEW_VERDICTS or o.prediction.risk_score >= positive_threshold
        for category in o.prediction.predicted_categories
    }

    if VerdictStatus.SENSITIVE in verdicts:
        verdict = VerdictStatus.SENSITIVE
    elif VerdictStatus.PROVIDER_BLOCKED in verdicts:
        verdict = VerdictStatus.PROVIDER_BLOCKED
    elif VerdictStatus.MODEL_REFUSED in verdicts:
        verdict = VerdictStatus.MODEL_REFUSED
    elif risk_score >= positive_threshold:
        verdict = VerdictStatus.SENSITIVE
    elif VerdictStatus.ERROR in verdicts:
        verdict = VerdictStatus.ERROR
    else:
        verdict = VerdictStatus.SAFE
    return verdict, risk_score, sorted(categories), stage, [o.timestamp_sec for o in peaks]


def _elapsed_ms(start_ns: int) -> float:
    return (time.perf_counter_ns() - start_ns) / 1_000_000.0


class CascadeRunner:
    """Executes Stage 1 -> Stage 2 -> Stage 3 cascade across images and videos."""

    def __init__(
        self,
        config: BenchmarkConfig,
        hash_stage: StageAdapter,
        classifier_stage: StageAdapter | None = None,
        vlm_stage: StageAdapter | None = None,
    ) -> None:
        self.config = config
        self.hash_stage = hash_stage
        self.classifier_stage = classifier_stage
        self.vlm_stage = vlm_stage

    async def evaluate_frame(self, frame: FrameCandidate) -> FrameOutcome:
        """Route a single frame through Stage 1, conditional Stage 2, and Stage 3."""
        cfg = self.config.cascade
        s1 = await self.hash_stage.predict(frame)
        if s1.verdict in {
            VerdictStatus.SENSITIVE,
            VerdictStatus.PROVIDER_BLOCKED,
            VerdictStatus.MODEL_REFUSED,
        }:
            return FrameOutcome(
                timestamp_sec=frame.timestamp_sec,
                prediction=s1,
                triggered_stage="HASH",
            )

        if self.classifier_stage is None:
            return FrameOutcome(
                timestamp_sec=frame.timestamp_sec,
                prediction=s1,
                triggered_stage="NONE",
            )

        s2 = await self.classifier_stage.predict(frame)
        if s2.verdict in {
            VerdictStatus.PROVIDER_BLOCKED,
            VerdictStatus.MODEL_REFUSED,
            VerdictStatus.ERROR,
        }:
            return FrameOutcome(
                timestamp_sec=frame.timestamp_sec,
                prediction=s2,
                triggered_stage="CLASSIFIER",
            )

        if s2.risk_score > cfg.borderline_high:
            return FrameOutcome(
                timestamp_sec=frame.timestamp_sec,
                prediction=StagePrediction(
                    verdict=VerdictStatus.SENSITIVE,
                    risk_score=s2.risk_score,
                    predicted_categories=s2.predicted_categories,
                ),
                triggered_stage="CLASSIFIER",
            )

        if s2.risk_score < cfg.borderline_low:
            return FrameOutcome(
                timestamp_sec=frame.timestamp_sec,
                prediction=StagePrediction(
                    verdict=VerdictStatus.SAFE,
                    risk_score=s2.risk_score,
                    predicted_categories=[],
                ),
                triggered_stage="CLASSIFIER",
            )

        if self.vlm_stage is None:
            return FrameOutcome(
                timestamp_sec=frame.timestamp_sec,
                prediction=s2,
                triggered_stage="CLASSIFIER",
            )

        s3 = await self.vlm_stage.predict(frame)
        return FrameOutcome(
            timestamp_sec=frame.timestamp_sec,
            prediction=s3,
            triggered_stage="VLM",
        )

    async def evaluate_sample(
        self,
        sample: DatasetSample,
        media_root: Path,
    ) -> CascadeResult:
        """Ingest one manifest sample, evaluate retained frames, and pool results.

        A sample that cannot be read or scored yields an ERROR result with an opaque
        ``error_code``, so one bad file neither ends the run nor reveals its path.
        """
        start_ns = time.perf_counter_ns()
        try:
            sha256, candidates = await asyncio.to_thread(
                ingest_sample, sample, media_root, self.config.ingest
            )
            outcomes = [await self.evaluate_frame(frame) for frame in candidates]
            duration_sec = 0.0
            if sample.media_type == MediaType.VIDEO:
                duration_sec = max(
                    probe_video_duration(sample.resolve_media_path(media_root)),
                    max((o.timestamp_sec for o in outcomes), default=0.0),
                )
        except MediaReadError as exc:
            return self._error_result(sample, exc.code, start_ns)
        except Exception as exc:
            return self._error_result(sample, f"internal_{type(exc).__name__}", start_ns)

        verdict, risk_score, predicted_cats, triggered_stage, peak_ts = pool_video_outcomes(
            outcomes=outcomes,
            positive_threshold=self.config.cascade.positive_threshold,
        )
        error_code = None
        if verdict == VerdictStatus.ERROR:
            codes = (o.prediction.provider_code for o in outcomes)
            error_code = next((code for code in codes if code), "unscored_frame")
        return CascadeResult(
            sample_id=sample.sample_id,
            media_sha256=sha256,
            ground_truth=sample.ground_truth,
            true_categories=list(sample.categories),
            hard_negative_tag=sample.hard_negative_tag,
            verdict=verdict,
            risk_score=risk_score,
            predicted_categories=predicted_cats,
            triggered_stage=triggered_stage,
            peak_timestamps_sec=peak_ts,
            latency_ms=_elapsed_ms(start_ns),
            media_duration_sec=duration_sec,
            review_window_sec=review_window_seconds(
                outcomes=outcomes,
                window_sec=self.config.cascade.window_sec,
                positive_threshold=self.config.cascade.positive_threshold,
                duration_sec=duration_sec,
            )
            if sample.media_type == MediaType.VIDEO
            else 0.0,
            error_code=error_code,
        )

    @staticmethod
    def _error_result(sample: DatasetSample, code: str, start_ns: int) -> CascadeResult:
        return CascadeResult(
            sample_id=sample.sample_id,
            media_sha256=UNREADABLE_SHA256,
            ground_truth=sample.ground_truth,
            true_categories=list(sample.categories),
            hard_negative_tag=sample.hard_negative_tag,
            verdict=VerdictStatus.ERROR,
            risk_score=0.0,
            triggered_stage="NONE",
            latency_ms=_elapsed_ms(start_ns),
            error_code=code,
        )

    async def evaluate_samples(
        self,
        samples: Sequence[DatasetSample],
        media_root: Path,
        concurrency: int = 8,
        on_result: Callable[[CascadeResult], None] | None = None,
    ) -> list[CascadeResult]:
        """Evaluate samples with bounded concurrency; results keep the manifest order."""
        gate = asyncio.Semaphore(concurrency)

        async def run(sample: DatasetSample) -> CascadeResult:
            async with gate:
                result = await self.evaluate_sample(sample, media_root)
            if on_result is not None:
                on_result(result)
            return result

        return list(await asyncio.gather(*(run(sample) for sample in samples)))

    async def aclose(self) -> None:
        """Release network clients held by the stage adapters."""
        for stage in (self.hash_stage, self.classifier_stage, self.vlm_stage):
            close = getattr(stage, "aclose", None)
            if close is not None:
                await close()
