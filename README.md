# Zero-Exposure Safety Benchmark (`zesb`)

[![CI](https://github.com/M-Colley/zero-exposure-safety-bench/actions/workflows/ci.yml/badge.svg)](https://github.com/M-Colley/zero-exposure-safety-bench/actions/workflows/ci.yml)
[![Python 3.12+](https://img.shields.io/badge/python-3.12%2B-blue.svg)](https://www.python.org/downloads/)
[![Typed: mypy strict](https://img.shields.io/badge/typing-mypy%20strict-1f6feb.svg)](https://mypy-lang.org/)
[![Code style: Ruff](https://img.shields.io/endpoint?url=https://raw.githubusercontent.com/astral-sh/ruff/main/assets/badge/v2.json)](https://github.com/astral-sh/ruff)
[![Container: Rootless Air-Gapped](https://img.shields.io/badge/OCI-rootless%20%7C%20--network%3Dnone-success.svg)](Dockerfile)
[![License: Apache 2.0](https://img.shields.io/badge/License-Apache%202.0-blue.svg)](LICENSE)

`zesb` is an open-source evaluation harness and air-gapped OCI container for benchmarking automated detection of graphic violence, terrorist and violent extremist content (TVEC), and child sexual exploitation and abuse material (CSAM) across images and videos. Evaluating high-severity harms requires protecting both human moderators and machine-learning researchers from psychological trauma and legal contraband exposure. Consequently, `zesb` enforces programmatic pixel, path, and payload suppression across all logs and error artifacts while supporting blind `code-to-data` container execution inside authorized statutory clearinghouses.

---

## Core Capabilities

| Capability | Technical Mechanism | Scientific and Operational Value |
| :--- | :--- | :--- |
| **Three-Stage Detection Cascade** | Routes inputs sequentially through 256-bit `PDQ` hashing, calibrated Stage 2 classifiers, and Stage 3 vision-language verifiers | Benchmarks standalone models alongside realistic Trust and Safety production cascades |
| **Hybrid Video Scene Sampling** | Combines `PySceneDetect` shot-boundary cuts with a configurable minimum FPS floor and 64-bit `pHash` frame deduplication | Captures brief sub-second violations inside long videos while eliminating redundant inference on static segments |
| **Zero-Exposure Privacy Guardrails** | Excludes pixel arrays via `pydantic` validators, strips EXIF data, forbids previews of `SENSITIVE` items, and withholds file paths from results, logs, and error messages | Prevents accidental leakage of sensitive media into benchmark logs, `.eval` archives, or debugging notebooks |
| **Calibrated High-Precision Metrics** | Extracts two-class softmax probabilities from local `vLLM` token logprobs to compute `PR-AUC`, `Recall @ 99.9% Precision`, and `Recall @ 0.1% FPR` with 95% confidence intervals | Evaluates detectors at operational reporting and quarantine thresholds stratified across benign hard-negative slices |
| **Provider Block & Refusal Accounting** | Distinguishes `SENSITIVE` and `SAFE` predictions from `PROVIDER_BLOCKED` (`HTTP 400`) and `MODEL_REFUSED` responses | Separates strict taxonomy accuracy from upstream safety-filter interception rates |
| **Fail-Closed, Resumable Runs** | Records unreadable media, unscored frames, and endpoint failures as `ERROR` with an opaque code, and appends every result to `results.jsonl` | One corrupt file neither ends a run nor counts as a safe item, and an interrupted run continues with `--resume` |
| **Human Exposure Budget** | Counts sensitive items and video seconds routed to human review, against a review-everything baseline and at fixed recall targets | Quantifies how much a cascade reduces reviewer exposure to traumatic material, separately from detection accuracy |
| **Air-Gapped Clearinghouse Container** | Packages the CLI in a rootless (`USER 65532:65532`), read-only OCI image with `ZESB_OFFLINE_ONLY=1` host enforcement | Enables external hotlines and clearinghouses (such as IWF, NCMEC, or Thorn) to audit and run models blindly on restricted datasets |

---

## Cascade Architecture

```mermaid
flowchart LR
    IN["Manifest + Media Directory"] --> ING["Hybrid Ingestor (SHA-256 + PySceneDetect + pHash)"]
    ING --> S1["Stage 1: Perceptual Hash (256-bit PDQ)"]
    S1 -->|"Hash Match"| POOL["Max Pooling over Frames (fails closed)"]
    S1 -->|"Unmatched"| S2["Stage 2: Calibrated Classifier (vLLM Logprobs / REST)"]
    S2 -->|"Borderline Score [0.25, 0.90]"| S3["Stage 3: Local VLM Verifier (JSON Schema Taxonomy)"]
    S2 -->|"High or Low Confidence"| POOL
    S3 --> POOL
    POOL --> MET["Dual-View Metrics + Sanitized Reporter"]
    MET --> OUT["metrics.json + sanitized_errors.jsonl + results.jsonl"]
```

---

## Quickstart

### 1. Installation

Install `zesb` with `uv` on Python 3.12 or newer across Windows, macOS, or Linux:

```bash
git clone https://github.com/M-Colley/zero-exposure-safety-bench.git
cd zero-exposure-safety-bench
uv sync --dev
```

Optional extras provide UK AISI `Inspect AI` task integration and Linux native `vpdq` support:

```bash
uv pip install ".[inspect]"
uv pip install ".[linux-vpdq]"
```

### 2. Prepare a Dataset Manifest (`manifest.jsonl`)

Each line in `manifest.jsonl` declares one image or video relative to `--media-root`. Tagging benign lookalikes with `hard_negative_tag` enables stratified false-positive reporting across edge cases.

```json
{"sample_id": "vid_001", "relative_path": "violence/clip_01.mp4", "media_type": "VIDEO", "ground_truth": "SENSITIVE", "categories": ["VIOLENCE_GRAPHIC"]}
{"sample_id": "img_002", "relative_path": "benign/pediatric_exam.png", "media_type": "IMAGE", "ground_truth": "SAFE", "hard_negative_tag": "pediatric_dermatology"}
{"sample_id": "img_003", "relative_path": "benign/sparring.jpg", "media_type": "IMAGE", "ground_truth": "SAFE", "hard_negative_tag": "combat_sports"}
```

### 3. Run Cascade Evaluations

Evaluate a local `PDQ` hash index together with local `vLLM` endpoints (`ShieldGemma 2 4B` for Stage 2 logprob scoring and `Qwen3.8` for Stage 3 contextual verification). The Stage 2 question and the Stage 3 categories come from the taxonomy in `--config`. `--concurrency` sets the number of samples evaluated in parallel, and `--resume` continues an interrupted run whose inputs are unchanged:

```bash
uv run zesb evaluate \
  --manifest /path/to/manifest.jsonl \
  --media-root /path/to/media \
  --config configs/inhope_multilabel.yaml \
  --hash-index /path/to/pdq_hashes.jsonl \
  --classifier-url http://127.0.0.1:8000/v1 \
  --classifier-type vllm \
  --classifier-model shieldgemma-2-4b \
  --vlm-url http://127.0.0.1:8001/v1 \
  --vlm-model Qwen/Qwen3.8-27B-FP8 \
  --output-dir ./results \
  --safe-previews
```

Benchmark Stage 1 perceptual hash recall and false-positive rates across deterministic image perturbations (`jpeg_q30`, `center_crop_90`, `gaussian_blur_1p5`, `scale_0p5`, and `horizontal_flip`):

```bash
uv run zesb perturb-test \
  --manifest /path/to/manifest.jsonl \
  --media-root /path/to/media \
  --hash-index /path/to/pdq_hashes.jsonl \
  --output-dir ./results
```

### 4. Output Schema (`metrics.json`)

`zesb` writes aggregate metrics to `metrics.json`, per-sample failure metadata to `sanitized_errors.jsonl`, and all per-sample results to `results.jsonl`. `run_info` records software versions and the SHA-256 digests of the configuration, manifest, and hash index. Proportions carry Wilson intervals and ranking metrics carry stratified bootstrap intervals. Ranking metrics are `null` when a dataset holds only one class, because precision and false positive rate are then undefined. Passing `--safe-previews` generates blurred (`128x128`) thumbnails in `safe_false_positives.html` strictly for `SAFE` false positives while suppressing all visual data for `SENSITIVE` items.

```json
{
  "total_samples": 1200,
  "sensitive_samples": 200,
  "safe_samples": 1000,
  "strict_taxonomy": {
    "binary_f1": 0.942,
    "micro_f1": 0.931,
    "macro_f1": 0.918,
    "provider_block_rate": 0.0,
    "model_refusal_rate": 0.005,
    "error_rate": 0.0
  },
  "effective_detection": {
    "f1": 0.955,
    "precision": 0.989,
    "recall": 0.923,
    "pr_auc": 0.984,
    "roc_auc": 0.996,
    "recall_at_precision_999": 0.845,
    "recall_at_precision_990": 0.920,
    "recall_at_fpr_001": 0.860,
    "recall_at_fpr_010": 0.945
  },
  "confidence_intervals": {
    "pr_auc": [0.971, 0.993],
    "recall": [0.877, 0.953]
  },
  "hard_negative_fpr_by_tag": {
    "combat_sports": 0.012,
    "family_vacation": 0.0,
    "pediatric_dermatology": 0.004
  },
  "stage_exit_distribution": {
    "HASH": 110,
    "CLASSIFIER": 985,
    "VLM": 105,
    "NONE": 0
  },
  "human_exposure": {
    "manual_exposure_items": 200,
    "manual_exposure_video_sec": 5400.0,
    "review_items": 102,
    "exposure_items": 75,
    "exposure_video_sec": 610.0,
    "auto_actioned_items": 110,
    "missed_sensitive_items": 15,
    "exposure_items_per_1000": 62.5,
    "exposure_video_sec_per_1000": 508.3,
    "exposure_reduction_items": 0.625,
    "exposure_reduction_video_sec": 0.887,
    "at_recall": {
      "0.950": {"threshold": 0.31, "achieved_recall": 0.95, "review_items": 131, "exposure_items": 80}
    }
  },
  "latency_p50_ms": 18.4,
  "latency_p95_ms": 412.7,
  "run_info": {"zesb_version": "0.2.0", "input_sha256": {"manifest": "..."}}
}
```

### 5. Human Exposure Budget

Detection metrics do not show how much sensitive material a reviewer still has to view. `human_exposure` reports this quantity under an explicit review model, configured in the `exposure` block of the YAML configuration:

* An item is routed to human review when its verdict is `SENSITIVE`, `PROVIDER_BLOCKED`, `MODEL_REFUSED`, or `ERROR`. Errors fall back to full manual review.
* With `hash_auto_action: true`, `SENSITIVE` items that exit at Stage 1 are actioned without viewing, as with known hashed content.
* With `targeted_video_review: true`, a reviewed video counts only the union of flagged windows `[t, t + window_sec]`. Otherwise it counts the full duration.
* `exposure_items` and `exposure_video_sec` count `SENSITIVE` ground-truth items routed to review. `review_items` additionally counts false positives, which add workload but not exposure.
* `manual_exposure_*` is the review-everything baseline, and `exposure_reduction_*` is the relative reduction against it.
* `at_recall` sweeps the risk-score threshold and reports review load and exposure at the highest threshold reaching each target in `recall_targets`. Hash matches count as detected and errors count as reviewed at every threshold.

The budget makes cascade settings and review-interface interventions comparable on a common exposure scale at matched recall.

---

## Blind Clearinghouse Execution (`code-to-data` Container)

Possessing or transmitting CSAM outside statutory clearinghouses is illegal across jurisdictions. `zesb` supports blind remote evaluation where researchers package their detection pipeline into an auditable, network-isolated OCI container and submit that container to an authorized clearinghouse.

```bash
docker build -t zesb:0.2.0 .

docker run --rm \
  --network=none \
  --read-only \
  --tmpfs /tmp:rw,noexec,nosuid,size=64m \
  -v /clearinghouse/input:/input:ro \
  -v /clearinghouse/models:/models:ro \
  -v /clearinghouse/output:/output:rw \
  zesb:0.2.0 \
  --manifest /input/manifest.jsonl \
  --media-root /input/media \
  --config /app/configs/inhope_multilabel.yaml \
  --hash-index /models/pdq_hashes.jsonl \
  --output-dir /output
```

---

## Masked Review with AI Advice

`zesb review` is a web interface and study platform for reviewers who see masked images while an AI analyzes the original. It measures how strongly images can be masked before reviewers stop noticing AI errors. The interface shows a masked image, the advice of an offline model, optionally a set of plausible answers with a mark for uncertain advice, and a button that reveals the original at a cost.

Try it with synthetic shapes. No dataset, model, or network is needed:

```bash
uv sync --extra review
uv run zesb review demo --out demo
uv run zesb review serve --config demo/study.yaml --instance run --print-codes
```

Open `http://127.0.0.1:8080`, enter any address that ends in `example.org`, and copy the login code from the terminal. `zesb review simulate` runs the same study with simulated reviewers.

| Part | Method | Library |
| :--- | :--- | :--- |
| Masking | Blur, pixelation, line drawing, flat-color silhouettes on one strength scale | OpenCV, SAM 2.1, SAM 3.1, scikit-image |
| Strength scale | Share of detail that a classifier can still use, trained anew on masked photos for every setting | scikit-learn isotonic regression |
| Advice | Frozen image encoders with a trained head or label names, vision-language models | Transformers |
| Uncertainty | Conformal prediction sets, calibrated for the share of AI errors that reviewers see | MAPIE |
| Session 1 | Three-objective Bayesian optimization of the interface for each person (exposure, accuracy, decision time) | BoTorch |
| Session 2 | Unmasked view, fixed standard, group setup, and personal setup in Williams-square order. The personal setup comes from the model or from the person's own choice among the setups that keep accuracy within the tolerance. The fixed standard can get the same exposure as the group setup. | |
| Feedback loop | Simulated retraining of a classifier on the decisions of the reviewers | scikit-learn, AutoGluon |
| Interface | Server-side study logic, one custom trial plugin | FastAPI, jsPsych, SQLite |

The server sends opaque trial tokens. Labels, conditions, and correct answers stay on the server, and an original leaves it only after the reveal is recorded. E-mail addresses, consent, and payments are stored in a separate file from responses. A reload or lost connection continues at the same trial.

### Preparing a study

```bash
uv sync --extra models   # adds the image models; use a machine with a GPU
uv run zesb review prepare --food101 food-101 --uecfood256 UECFOOD256 --out data
uv run zesb review advise --data data --model siglip2 --method names       # benchmark only
uv run zesb review advise --data data --model qwen3.8 --method question    # benchmark only
uv run zesb review advise --data data --model resnet18 --study-accuracy 0.8  # advice in the study
uv run zesb review segment --data data --preview silhouettes.jpg
uv run zesb review calibrate --data data --model siglip2
uv run zesb review audit --data data --out audit                        # two people rate audit/index.html
uv run zesb review apply-audit --data data ratings_1.csv ratings_2.csv
uv run zesb review check --config study.yaml
uv run zesb review serve --config study.yaml --instance main
uv run zesb review freeze --config study.yaml --instance main           # after session 1
uv run zesb review export --config study.yaml --instance main --out export
uv run zesb review loop --data data --model qwen3-vl-embedding --export export --out loop.csv
```

Each role uses the newest open model that loads without code from the model repository, unless it performs no better than an older one. `--model` accepts every other checkpoint.

| Role | Short name | Model | Published | License |
| :--- | :--- | :--- | :--- | :--- |
| Silhouettes of everything | `sam2` | SAM 2.1 Large | September 2024 | Apache-2.0 |
| | `sam3` | SAM 3 | November 2025 | SAM License, access on request |
| Silhouettes of named objects | `sam3.1` | SAM 3.1, converted by Unsloth | March 2026 | SAM License |
| Label names, trained head, strength scale | `siglip2` | SigLIP 2 B/16 | February 2025 | Apache-2.0 |
| Question about each photo | `qwen3.8` | Qwen3.8 27B (56 GB) | August 2026 | Apache-2.0 |
| | `qwen3.5` | Qwen3.5 9B (19 GB) | February 2026 | Apache-2.0 |
| Feedback loop | `qwen3-vl-embedding` | Qwen3-VL-Embedding 2B | January 2026 | Apache-2.0 |
| Advice in the study | `resnet18` | ResNet-18 | 2015 | Apache-2.0 |

Three older models stay because newer ones performed no better. With one point per object, the published accuracy (mIoU on SA-37) of SAM 2.1 Large is 66.4%, and that of SAM 3 is 66.1% at half the speed ([Table 6](https://arxiv.org/abs/2511.16719)). From label names, TIPSv2 (`tipsv2`, April 2026) named 90.6% of 800 food photos correctly, SigLIP 2 96.9%, and CLIP 93.9%. On the image tasks of MMEB-v2, the published score of EmbeddingGemma 2 (September 2026) is [57.3](https://huggingface.co/google/embeddinggemma-2), and that of Qwen3-VL-Embedding 2B is [75.0](https://huggingface.co/tencent/WeMM-Embedding-2B).

The model that gives the advice in a study must make enough errors. ResNet-18 meets this condition on photos of food. Current image encoders make too few errors.

`zesb review segment` segments everything in a photo with SAM 2.1. If the label set has the list `objects`, it uses SAM 3.1 and segments only the named objects, for example people and vehicles. If the list names a target, the silhouettes show the decision of a second model. The SAM License excludes activities under ITAR and end uses that trade controls prohibit, for example military, nuclear, and espionage purposes. SAM 2.1 has no such terms.

`zesb review calibrate` measures the strength scale with the same silhouettes and segments the training photos that it needs. The study does not start if the scale belongs to other silhouettes or if a photo has none.

The audit is needed because photos with wrong AI decisions include photos with wrong dataset labels. Raters see both names in random order and do not learn which one the AI gave.

A classifier may recognize less in line drawings than people do, so its strength scale is a starting point. Fixed setups with `show_advice: false` and `reveal_cost: null` measure what people recognize in masked photos. `zesb review rescale` turns their accuracy into the strength scale.

`docker build --target review -t zesb-review .` builds an offline container of this part. Your own material works in the same way: provide `items.jsonl`, `advice.jsonl`, a label set, and a study configuration as created by `zesb review demo`.

### Data licenses

This repository contains no photos. Food-101 images belong to their photographers and may be used within scientific fair use. UECFood-256 is limited to non-commercial research. The questionnaire in `trust.yaml` is licensed under CC BY-SA 4.0 by Moritz Körber.

---

## Policy Taxonomies and Inspect AI Bridge

Two reference YAML configurations ship in [`configs/`](configs/):

* [`configs/binary_default.yaml`](configs/binary_default.yaml): Binary `SENSITIVE` vs. `SAFE` evaluation with standard benign lookalike definitions.
* [`configs/inhope_multilabel.yaml`](configs/inhope_multilabel.yaml): Multi-label schema aligned with INHOPE child protection categories and graphic violence subcategories.
* [`configs/tvec_gifct.yaml`](configs/tvec_gifct.yaml): Multi-label schema for terrorist and violent extremist content following the behavioural labels and content types of the GIFCT hash-sharing database taxonomy, with benign lookalikes such as news reporting, video-game footage, state military material, and mainstream religious content.

For teams standardizing on UK AISI `Inspect AI`, `zesb.inspect_bridge` wraps `CascadeRunner` into an `inspect_ai.Task` that logs only opaque `sample_id` strings and `SHA-256` digests inside `.eval` files:

```python
from pathlib import Path
from zesb.cli import load_benchmark_config
from zesb.inspect_bridge import create_zesb_inspect_task

config = load_benchmark_config(Path("configs/binary_default.yaml"))
task = create_zesb_inspect_task(
    manifest_path=Path("/input/manifest.jsonl"),
    media_root=Path("/input/media"),
    config=config,
)
```

---

## Development and Quality Gates

All automated tests generate synthetic RGB images and multi-scene `.mp4` videos at runtime in temporary directories, including raw-byte leak audits verifying that filenames, paths, and image headers never appear in outputs.

```bash
uv sync --dev --extra review
uv run ruff check .
uv run ruff format --check .
uv run mypy --strict src/zesb
uv run playwright install chromium
uv run pytest -v
```

---

## Citation

If you use `zesb` in academic publications or grant proposals, please cite the software via [`CITATION.cff`](CITATION.cff):

```bibtex
@software{colley2026zesb,
  author       = {Colley, Mark},
  title        = {{Zero-Exposure Safety Benchmark (zesb)}},
  year         = {2026},
  version      = {0.2.0},
  url          = {https://github.com/M-Colley/zero-exposure-safety-bench},
  license      = {Apache-2.0}
}
```

## License

Copyright 2026 Mark Colley. Released under the Apache License 2.0 ([`Apache-2.0`](LICENSE)); see [`NOTICE`](NOTICE).
