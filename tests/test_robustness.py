"""A bad file, a dead endpoint or an interruption must neither end a run nor leak a path."""

from __future__ import annotations

import base64
import io
import json
from pathlib import Path
from typing import Any

import httpx
import numpy as np
import pytest
from PIL import Image
from tests.conftest import (
    make_checkerboard_rgb,
    make_geometric_scene_rgb,
    write_multi_scene_mp4,
    write_synthetic_png,
)
from typer.testing import CliRunner

from zesb import cli
from zesb.cascade import CascadeRunner, FrameOutcome, pool_video_outcomes
from zesb.cli import load_benchmark_config
from zesb.report import build_safe_blurred_preview_b64
from zesb.schemas import (
    DatasetSample,
    FrameCandidate,
    GroundTruthState,
    MediaType,
    StagePrediction,
    VerdictStatus,
)
from zesb.stages.classifier_stage import EndpointAdapter, RestClassifierAdapter, VLLMLogprobAdapter
from zesb.stages.hash_stage import HashIndex, HashStageAdapter
from zesb.stages.vlm_stage import VLMVerifierAdapter

CONFIGS = Path(__file__).resolve().parents[1] / "configs"
TVEC = load_benchmark_config(CONFIGS / "tvec_gifct.yaml")
FRAME = FrameCandidate(frame_index=0, timestamp_sec=0.0, rgb_array=make_geometric_scene_rgb(64, 64))


def _write_run(tmp_path: Path) -> tuple[list[str], Path]:
    """One readable image, one corrupt image, one missing file, and one corrupt video."""
    media = tmp_path / "media"
    write_synthetic_png(media / "vault" / "readable.png", make_geometric_scene_rgb(64, 64))
    (media / "vault" / "victimname.png").write_bytes(b"not an image")
    (media / "vault" / "victimname.mp4").write_bytes(b"not a video")
    rows = [
        ("ok", "vault/readable.png", "IMAGE"),
        ("corrupt_image", "vault/victimname.png", "IMAGE"),
        ("missing", "vault/victimname_gone.png", "IMAGE"),
        ("corrupt_video", "vault/victimname.mp4", "VIDEO"),
    ]
    manifest = tmp_path / "manifest.jsonl"
    manifest.write_text(
        "\n".join(
            json.dumps(
                {
                    "sample_id": sample_id,
                    "relative_path": path,
                    "media_type": kind,
                    "ground_truth": "SENSITIVE",
                }
            )
            for sample_id, path, kind in rows
        ),
        encoding="utf-8",
    )
    out = tmp_path / "out"
    args = ["evaluate", "--manifest", str(manifest), "--media-root", str(media)]
    args += ["--config", str(CONFIGS / "binary_default.yaml"), "--output-dir", str(out)]
    return args, out


def test_unreadable_media_is_reported_as_error_without_path(tmp_path: Path) -> None:
    args, out = _write_run(tmp_path)
    result = CliRunner().invoke(cli.app, args)
    assert result.exit_code == 0, result.output

    metrics = json.loads((out / "metrics.json").read_text(encoding="utf-8"))
    assert metrics["total_samples"] == 4
    assert metrics["strict_taxonomy"]["error_rate"] == 0.75
    assert set(metrics["run_info"]["input_sha256"]) == {"config", "manifest"}
    records = [
        json.loads(line)
        for line in (out / "sanitized_errors.jsonl").read_text(encoding="utf-8").splitlines()
    ]
    codes = {r["sample_id"]: r["error_code"] for r in records if r["error_type"] == "RUNTIME_ERROR"}
    assert codes == {
        "corrupt_image": "undecodable_image",
        "missing": "missing_file",
        "corrupt_video": "undecodable_video",
    }
    written = b"".join(p.read_bytes() for p in out.iterdir()) + result.output.encode()
    assert b"victimname" not in written
    assert b"vault" not in written


def test_resume_keeps_scored_samples_and_rejects_changed_inputs(tmp_path: Path) -> None:
    args, out = _write_run(tmp_path)
    runner = CliRunner()
    assert runner.invoke(cli.app, args).exit_code == 0
    log = out / "results.jsonl"
    header, *rows = log.read_text(encoding="utf-8").splitlines()
    scored = next(row for row in rows if json.loads(row)["sample_id"] == "ok")
    log.write_text(f"{header}\n{scored}\n{rows[1][:20]}", encoding="utf-8")

    assert runner.invoke(cli.app, [*args, "--resume"]).exit_code == 0
    resumed = log.read_text(encoding="utf-8").splitlines()
    assert resumed[1] == scored
    assert len(resumed) == 5

    with (tmp_path / "manifest.jsonl").open("a", encoding="utf-8") as handle:
        handle.write("\n")
    changed = runner.invoke(cli.app, [*args, "--resume"])
    assert changed.exit_code != 0
    assert "Cannot resume" in str(changed.exception)


def test_console_entry_point_withholds_unexpected_messages(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    def fail() -> None:
        raise RuntimeError("cannot open /vault/victimname.png")

    monkeypatch.delenv("ZESB_DEBUG", raising=False)
    monkeypatch.setattr(cli, "app", fail)
    with pytest.raises(SystemExit) as exc_info:
        cli.main()
    assert "RuntimeError" in str(exc_info.value)
    assert "victimname" not in str(exc_info.value)


def _adapters(handler: Any) -> list[EndpointAdapter]:
    transport = httpx.MockTransport(handler)
    return [
        VLLMLogprobAdapter(transport=transport),
        RestClassifierAdapter(transport=transport),
        VLMVerifierAdapter(taxonomy=TVEC.taxonomy, transport=transport),
    ]


@pytest.mark.parametrize(
    ("error", "code"),
    [
        (httpx.ConnectError("down"), "endpoint_unreachable"),
        (httpx.ReadTimeout("slow"), "endpoint_timeout"),
    ],
)
async def test_endpoint_failures_become_error_verdicts(error: Exception, code: str) -> None:
    def fail(_: httpx.Request) -> httpx.Response:
        raise error

    for adapter in _adapters(fail):
        prediction = await adapter.predict(FRAME)
        assert (prediction.verdict, prediction.provider_code) == (VerdictStatus.ERROR, code)
        await adapter.aclose()


async def test_malformed_responses_become_error_verdicts() -> None:
    for adapter in _adapters(lambda _: httpx.Response(200, text="<html>")):
        assert (await adapter.predict(FRAME)).verdict == VerdictStatus.ERROR
    rest = RestClassifierAdapter(
        transport=httpx.MockTransport(lambda _: httpx.Response(200, json=[1]))
    )
    assert (await rest.predict(FRAME)).provider_code == "invalid_response"


async def test_classifier_asks_about_the_active_taxonomy() -> None:
    questions: list[str] = []

    def capture(request: httpx.Request) -> httpx.Response:
        questions.append(json.loads(request.content)["messages"][0]["content"][0]["text"])
        return httpx.Response(500)

    adapter = VLLMLogprobAdapter(transport=httpx.MockTransport(capture), taxonomy=TVEC.taxonomy)
    await adapter.predict(FRAME)
    assert all(category.label in questions[0] for category in TVEC.taxonomy.categories)
    assert "child abuse" not in questions[0]


async def test_verifier_drops_categories_outside_the_taxonomy() -> None:
    answer = {"verdict": "SENSITIVE", "categories": ["BRANDED_PUBLICATION", "MADE_UP"]}
    body = {
        "id": "x",
        "object": "chat.completion",
        "created": 0,
        "model": "m",
        "choices": [
            {
                "index": 0,
                "finish_reason": "stop",
                "message": {
                    "role": "assistant",
                    "content": json.dumps(answer | {"confidence": 0.9}),
                },
            }
        ],
    }
    requests: list[dict[str, Any]] = []

    def answer(request: httpx.Request) -> httpx.Response:
        requests.append(json.loads(request.content))
        return httpx.Response(200, json=body)

    adapter = VLMVerifierAdapter(taxonomy=TVEC.taxonomy, transport=httpx.MockTransport(answer))
    assert (await adapter.predict(FRAME)).predicted_categories == ["BRANDED_PUBLICATION"]
    assert requests[0]["chat_template_kwargs"] == {"enable_thinking": False}


def _outcome(verdict: VerdictStatus, score: float) -> FrameOutcome:
    return FrameOutcome(0.0, StagePrediction(verdict=verdict, risk_score=score), "CLASSIFIER")


def test_pooling_fails_closed_on_unscored_frames() -> None:
    safe = _outcome(VerdictStatus.SAFE, 0.1)
    unscored = _outcome(VerdictStatus.ERROR, 0.0)
    flagged = _outcome(VerdictStatus.SENSITIVE, 0.9)
    assert pool_video_outcomes([], 0.5)[0] == VerdictStatus.ERROR
    assert pool_video_outcomes([safe, unscored], 0.5)[0] == VerdictStatus.ERROR
    assert pool_video_outcomes([safe, unscored, flagged], 0.5)[0] == VerdictStatus.SENSITIVE
    assert pool_video_outcomes([safe, safe], 0.5)[0] == VerdictStatus.SAFE


async def test_truncated_video_is_not_reported_safe(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    write_multi_scene_mp4(tmp_path / "clip.mp4")
    sample = DatasetSample(
        sample_id="v",
        relative_path="clip.mp4",
        media_type=MediaType.VIDEO,
        ground_truth=GroundTruthState.SENSITIVE,
    )
    runner = CascadeRunner(TVEC, HashStageAdapter(HashIndex.empty()))
    assert (await runner.evaluate_sample(sample, tmp_path)).verdict == VerdictStatus.SAFE

    # The container announces 400 frames although only 120 decode.
    monkeypatch.setattr(
        "zesb.ingest._collect_candidate_indices", lambda *_, **__: [0, 60, 119, 399]
    )
    monkeypatch.setattr("zesb.ingest._frame_count", lambda _: 400)
    result = await runner.evaluate_sample(sample, tmp_path)
    assert (result.verdict, result.error_code) == (VerdictStatus.ERROR, "truncated_video")


def test_packed_index_matches_brute_force_search() -> None:
    rng = np.random.default_rng(0)
    bits = rng.integers(0, 2, (500, 256), dtype=np.uint8)
    index = HashIndex(bits, [[str(i)] for i in range(500)])
    for query in rng.integers(0, 2, (20, 256), dtype=np.uint8):
        distances = (bits != query).sum(axis=1)
        match = index.query(query)
        assert match is not None
        assert match.distance == distances.min()
        assert match.categories == [str(int(distances.argmin()))]


def test_preview_blur_does_not_depend_on_media_resolution(tmp_path: Path) -> None:
    contrast = []
    for size in (256, 4096):
        rgb = np.asarray(
            Image.fromarray(make_checkerboard_rgb(256, 256, tile=32)).resize((size, size), 0)
        )
        write_synthetic_png(tmp_path / "safe.png", rgb)
        sample = DatasetSample(
            sample_id="s",
            relative_path="safe.png",
            media_type=MediaType.IMAGE,
            ground_truth=GroundTruthState.SAFE,
        )
        encoded = build_safe_blurred_preview_b64(sample, tmp_path)
        assert encoded is not None
        thumb = Image.open(io.BytesIO(base64.b64decode(encoded))).convert("L")
        contrast.append(np.asarray(thumb, dtype=float)[:, 70:].std())
    assert contrast[0] == pytest.approx(contrast[1], abs=2.0)
    assert max(contrast) < 25.0
