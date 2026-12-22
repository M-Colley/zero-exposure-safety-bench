"""Command line interface of the masked review study."""

from __future__ import annotations

import csv
import json
import sys
from collections import Counter
from collections.abc import Sequence
from enum import StrEnum
from pathlib import Path
from typing import TYPE_CHECKING, Annotated, Any

import numpy as np
import typer

from zesb.review.advice import Advice, benchmark, build_advice
from zesb.review.items import Item, LabelSet, prepare_food, read_items, write_jsonl
from zesb.schemas import SafeError

if TYPE_CHECKING:
    from zesb.review.engine import Engine
    from zesb.review.models import Array
    from zesb.review.store import IdentityStore

app = typer.Typer(help="Masked review with AI advice.", no_args_is_help=True)

LabelsOption = Annotated[Path, typer.Option("--labels", help="Label set (YAML).")]
DataOption = Annotated[Path, typer.Option("--data", help="Folder with items.jsonl and media.")]
ConfigOption = Annotated[Path, typer.Option("--config", help="Study configuration (YAML).")]
InstanceOption = Annotated[Path, typer.Option("--instance", help="Folder with the databases.")]
FOOD_LABELS = Path("configs/labels_food.yaml")


def _json(path: Path, content: Any) -> None:
    path.write_text(json.dumps(content, indent=1) + "\n", encoding="utf-8")


def _print_table(rows: list[dict[str, Any]]) -> None:
    if rows:
        writer = csv.DictWriter(sys.stdout, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


class Method(StrEnum):
    """How a model turns a photo into label probabilities."""

    HEAD = "head"
    NAMES = "names"
    QUESTION = "question"


def _features(model: str, items: list[Item], data: Path) -> Array:
    """Embeddings of all items. The model is loaded only if they are not stored yet."""
    from zesb.review.models import CHECKPOINTS, cached_features, embed_items, load_embedder

    cache = data / "embeddings" / f"{CHECKPOINTS.get(model, model).replace('/', '_')}.npz"
    stored = cached_features(cache, items)
    if stored is not None:
        return stored
    return embed_items(load_embedder(model), items, data / "media", cache=cache)


def _read_advice(path: Path) -> list[Advice]:
    lines = path.read_text(encoding="utf-8").splitlines()
    return [Advice.model_validate_json(line) for line in lines]


@app.command()
def prepare(
    food101: Annotated[Path, typer.Option("--food101", help="Extracted Food-101 folder.")],
    out: Annotated[Path, typer.Option("--out", help="Data folder to create.")],
    uecfood256: Annotated[
        Path | None, typer.Option("--uecfood256", help="Extracted UECFood-256 folder.")
    ] = None,
    labels: LabelsOption = FOOD_LABELS,
    train_per_label: Annotated[int, typer.Option("--train-per-label", min=1)] = 750,
) -> None:
    """Standardise the two food datasets and split them into training, calibration and pool."""
    items = prepare_food(food101, uecfood256, LabelSet.load(labels), out, train_per_label)
    for (source, split), count in sorted(Counter((i.source, i.split) for i in items).items()):
        typer.echo(f"{source:12s} {split:12s} {count}")


@app.command()
def advise(
    data: DataOption,
    model: Annotated[
        str,
        typer.Option(
            "--model", help="resnet18, clip, siglip2, tipsv2, qwen3.5, qwen3.8, or any checkpoint."
        ),
    ],
    labels: LabelsOption = FOOD_LABELS,
    method: Annotated[
        Method,
        typer.Option(
            "--method",
            help="Head trained on embeddings, similarity to label names, or multiple-choice "
            "question to a vision-language model.",
        ),
    ] = Method.HEAD,
    coverage: Annotated[float, typer.Option("--coverage", min=0.5, max=0.99)] = 0.90,
    study_accuracy: Annotated[
        float | None,
        typer.Option(
            "--study-accuracy",
            help="Use this model as the study's AI, with sets calibrated for this AI accuracy.",
        ),
    ] = None,
) -> None:
    """Benchmark one offline model and optionally store its advice for the study."""
    from zesb.review.models import CHECKPOINTS, VisionLanguageChooser, load_embedder, train_head

    label_set, items = LabelSet.load(labels), read_items(data / "items.jsonl")
    name = f"{CHECKPOINTS.get(model, model)} ({method.value})"
    if method is Method.QUESTION:
        items = [item for item in items if item.split != "train"]
        cache = data / "embeddings" / f"{CHECKPOINTS.get(model, model).replace('/', '_')}_q.npz"
        probabilities = VisionLanguageChooser(model, label_set).score(items, data / "media", cache)
    else:
        features = _features(model, items, data)
        if method is Method.HEAD:
            train = np.array([item.split == "train" for item in items])
            names = [item.label for item in items if item.split == "train"]
            probabilities = train_head(features[train], names, label_set).predict_proba(features)
        else:
            probabilities = load_embedder(model).zero_shot(features, label_set)
    advice = build_advice(items, probabilities, label_set, coverage)
    reports = [report.model_dump() for report in benchmark(name, advice)]
    path = data / "benchmark.json"
    known = json.loads(path.read_text(encoding="utf-8")) if path.exists() else []
    _json(path, [r for r in known if r["model"] != name] + reports)
    for report in reports:
        typer.echo(
            f"{report['source']:12s} dish {report['label_accuracy']['value']:.3f}  decision "
            f"{report['decision_accuracy']['value']:.3f}  ECE {report['calibration_error']:.3f}  "
            f"coverage {report['coverage']['value']:.3f}  set size {report['mean_set_size']:.2f}"
        )
    if study_accuracy is not None:
        advice = build_advice(items, probabilities, label_set, coverage, study_accuracy)
        write_jsonl(data / "advice.jsonl", advice)
        (data / "advice_unaudited.jsonl").unlink(missing_ok=True)


@app.command()
def segment(
    data: DataOption,
    model: Annotated[
        str, typer.Option("--model", help="sam3, sam2, or a checkpoint of one of them.")
    ] = "sam3",
    labels: LabelsOption = FOOD_LABELS,
    limit: Annotated[
        int | None, typer.Option("--limit", min=1, help="Stop after this number of photos.")
    ] = None,
    preview: Annotated[
        Path | None,
        typer.Option("--preview", help="JPEG with ten photos next to their silhouettes."),
    ] = None,
) -> None:
    """Segment all photos outside the training split for the silhouette style."""
    import cv2

    from zesb.review.masking import SEGMENTERS, load_segmenter
    from zesb.review.models import read_rgb, read_segments
    from zesb.review.sheets import write_preview

    folder, objects = data / "segments", LabelSet.load(labels).objects
    source, method = folder / "source.json", {"model": SEGMENTERS.get(model, model)}
    method["objects"] = ", ".join(objects)
    if source.exists() and json.loads(source.read_text(encoding="utf-8")) != method:
        raise SafeError("The folder 'segments' holds masks of another model. Delete it first")
    segmenter = load_segmenter(model, objects)
    folder.mkdir(exist_ok=True)
    _json(source, method)
    items = [item for item in read_items(data / "items.jsonl") if item.split != "train"]
    photos = [(data / "media" / i.file, folder / f"{i.item_id}.png") for i in items]
    for photo, path in [(p, s) for p, s in photos if not s.exists()][:limit]:
        path.write_bytes(cv2.imencode(".png", segmenter(read_rgb(photo)))[1].tobytes())
    done = [(photo, path) for photo, path in photos if path.exists()]
    typer.echo(f"{len(done)} of {len(photos)} photos segmented")
    if preview is not None:
        write_preview([(read_rgb(p), read_segments(s)) for p, s in done[:10]], preview)


@app.command()
def calibrate(
    data: DataOption,
    model: Annotated[str, typer.Option("--model", help="Encoder that measures detail.")],
    labels: LabelsOption = FOOD_LABELS,
    train_per_label: Annotated[int, typer.Option("--train-per-label", min=5)] = 50,
    test_per_label: Annotated[int, typer.Option("--test-per-label", min=5)] = 30,
) -> None:
    """Measure the detail each mask setting removes and write the common strength scale."""
    from zesb.review.models import calibrate_masks, load_embedder

    label_set, items = LabelSet.load(labels), read_items(data / "items.jsonl")

    def sample(split: str, count: int) -> list[Item]:
        groups = ([i for i in items if (i.split, i.label) == (split, k)] for k in label_set.ids)
        return [item for group in groups for item in group[:count]]

    segments = data / "segments"
    scale, record = calibrate_masks(
        load_embedder(model),
        sample("train", train_per_label),
        sample("calibration", test_per_label),
        data / "media",
        label_set,
        segments_dir=segments if segments.exists() else None,
    )
    scale.save(data / "mask_scale.json")
    (data / "mask_scale_classifier.json").unlink(missing_ok=True)
    _json(data / "mask_calibration.json", record)
    typer.echo(f"Unmasked accuracy {record['unmasked_accuracy']:.3f}")
    for style, (low, high) in scale.reachable.items():
        typer.echo(f"{style.value:12s} strengths {low:.2f} to {high:.2f}")


@app.command()
def rescale(config: ConfigOption, instance: InstanceOption) -> None:
    """Replace the classifier's mask scale by one from people who decided without AI advice."""
    from zesb.review.config import StudyConfig
    from zesb.review.export import people_scale
    from zesb.review.masking import MaskScale
    from zesb.review.store import StudyStore

    data = StudyConfig.load(config).data
    original = data / "mask_scale_classifier.json"
    if not original.exists():
        (data / "mask_scale.json").rename(original)
    scale, rows = people_scale(StudyStore(instance / "study.sqlite"), MaskScale.load(original))
    scale.save(data / "mask_scale.json")
    _print_table(rows)
    for style, (low, high) in scale.reachable.items():
        typer.echo(f"{style.value:12s} strengths {low:.2f} to {high:.2f}")


@app.command()
def audit(
    data: DataOption,
    out: Annotated[Path, typer.Option("--out", help="Folder for the rating page.")],
    labels: LabelsOption = FOOD_LABELS,
    per_cell: Annotated[int, typer.Option("--per-cell", min=1)] = 200,
) -> None:
    """Create the page on which two people check the photos with wrong AI decisions."""
    from zesb.review.sheets import write_audit

    count = write_audit(
        read_items(data / "items.jsonl"),
        _read_advice(data / "advice.jsonl"),
        LabelSet.load(labels),
        data / "media",
        out,
        per_cell,
    )
    typer.echo(f"{count} photos to rate in {out / 'index.html'}")


@app.command("apply-audit")
def apply_audit_command(
    data: DataOption,
    ratings: Annotated[list[Path], typer.Argument(help="Rating files of at least two people.")],
) -> None:
    """Remove wrong advice that was not confirmed by all raters."""
    from zesb.review.sheets import apply_audit

    original = data / "advice_unaudited.jsonl"
    if not original.exists():
        (data / "advice.jsonl").rename(original)
    advice = _read_advice(original)
    kept, kappa = apply_audit(advice, ratings)
    write_jsonl(data / "advice.jsonl", kept)
    wrong = [sum(not a.decision_correct for a in group) for group in (advice, kept)]
    typer.echo(f"Confirmed {wrong[1]} of {wrong[0]} AI errors, kappa {kappa:.2f}")


@app.command()
def check(config: ConfigOption) -> None:
    """Report whether enough items exist and how often the plausible sets hold the truth."""
    from zesb.review.config import StudyConfig
    from zesb.review.sampling import ItemPool, supply

    study = StudyConfig.load(config)
    advice = _read_advice(study.data / "advice.jsonl")
    typer.echo("source       target  advice   items  per person  views per item")
    for row in supply(study, ItemPool(advice)):
        cell = row.cell
        typer.echo(
            f"{cell.source:12s} {'yes' if cell.target else 'no':6s}  "
            f"{'right' if cell.correct else 'wrong':6s} {row.available:7d} {row.per_person:11d} "
            f"{row.views_per_item:15.1f}"
        )
    for plan in dict.fromkeys([study.session_1.block, *study.session_2.phases]):
        rows = [a for a in advice if a.source == plan.source]
        right = np.mean([a.label in a.plausible for a in rows if a.label_correct])
        wrong = np.mean([a.label in a.plausible for a in rows if not a.decision_correct])
        share = plan.ai_accuracy * right + (1 - plan.ai_accuracy) * wrong
        typer.echo(
            f"Plausible sets hold the truth in {share:.1%} of trials at {plan.ai_accuracy:.0%} "
            f"AI accuracy ({plan.source})"
        )


@app.command()
def probes(
    data: DataOption,
    out: Annotated[Path, typer.Option("--out", help="HTML file to write.")],
    labels: LabelsOption = FOOD_LABELS,
    examples: Annotated[int, typer.Option("--examples", min=1)] = 4,
) -> None:
    """Write masked example photos for the interviews as one HTML file."""
    from zesb.review.masking import MaskScale
    from zesb.review.sheets import write_probes

    label_set = LabelSet.load(labels)
    advice = sorted(_read_advice(data / "advice.jsonl"), key=lambda a: a.confidence)
    clearest = {a.label: a.item_id for a in advice if a.label_correct}
    names = [label for label in label_set.ids if label in clearest]
    wanted = {clearest[label] for label in names[:: max(1, len(names) // examples)][:examples]}
    chosen = [item for item in read_items(data / "items.jsonl") if item.item_id in wanted]
    write_probes(chosen, label_set, MaskScale.load(data / "mask_scale.json"), data, out)


@app.command()
def demo(
    out: Annotated[Path, typer.Option("--out", help="Folder to create.")],
    per_label: Annotated[int, typer.Option("--per-label", min=40)] = 260,
) -> None:
    """Create a synthetic demonstration study that needs no dataset or model."""
    from zesb.review.demo import create_demo

    typer.echo(create_demo(out, per_label))


def _open(config: Path, instance: Path, pilot: bool = False) -> tuple[Engine, IdentityStore]:
    from zesb.review.engine import open_engine
    from zesb.review.store import IdentityStore

    return open_engine(config, instance, pilot), IdentityStore(instance / "identity.sqlite")


@app.command()
def serve(
    config: ConfigOption,
    instance: InstanceOption,
    host: Annotated[str, typer.Option("--host")] = "127.0.0.1",
    port: Annotated[int, typer.Option("--port")] = 8080,
    pilot: Annotated[
        bool, typer.Option("--pilot", help="Mark people as pilot; session 2 opens at once.")
    ] = False,
    print_codes: Annotated[
        bool, typer.Option("--print-codes", help="Print login codes; for local tests only.")
    ] = False,
    exclude: Annotated[
        list[Path] | None,
        typer.Option("--exclude", help="Earlier instance whose people cannot take part again."),
    ] = None,
) -> None:
    """Run the study website. Put a reverse proxy with HTTPS in front of it."""
    import uvicorn

    from zesb.review.server import create_app, smtp_mailer
    from zesb.review.store import IdentityStore

    engine, identity = _open(config, instance, pilot)

    def print_code(email: str, code: str) -> None:
        typer.echo(f"Login code for {email}: {code}")

    mailer = print_code if print_codes else smtp_mailer()
    earlier = []
    for folder in exclude or []:
        if not (folder / "identity.sqlite").exists():
            raise SafeError(f"There is no earlier instance in {folder}")
        earlier.append(IdentityStore(folder / "identity.sqlite"))
    web = create_app(engine, identity, mailer, not print_codes, earlier)
    uvicorn.run(web, host=host, port=port, access_log=False, server_header=False)


@app.command()
def status(config: ConfigOption, instance: InstanceOption) -> None:
    """Show how many people are at which step."""
    engine, _ = _open(config, instance)
    codes = [row["code"] for row in engine.store.all("SELECT code FROM participants")]
    steps = Counter(step.name if (step := engine.current(code)) else "complete" for code in codes)
    order = [step.name for step in engine.schedule] + ["complete"]
    for name in sorted(steps, key=order.index):
        typer.echo(f"{steps[name]:4d}  {name}")


@app.command()
def freeze(config: ConfigOption, instance: InstanceOption) -> None:
    """Close session 1, choose the group and personal setups, and open session 2."""
    engine, _ = _open(config, instance)
    chosen = engine.freeze()
    group, options = chosen.pop("group"), chosen.pop("options", None)
    standard = chosen.pop("standard", None)
    within = sum(s.within_tolerance for s in chosen.values())
    typer.echo(f"Group setup: {group.chosen.setup.model_dump_json()}")
    typer.echo(
        f"Predicted exposure {group.chosen.exposure:.2f}, accuracy {group.chosen.accuracy:.2f}, "
        f"required accuracy {group.required_accuracy:.2f}"
    )
    if standard:
        typer.echo(
            f"Standard with matched exposure {standard.chosen.exposure:.2f}: "
            f"{standard.chosen.setup.model_dump_json()}"
        )
    same = sum(s.chosen.setup == group.chosen.setup for s in chosen.values())
    typer.echo(f"Personal setups within the tolerance: {within} of {len(chosen)}")
    typer.echo(f"Personal setups equal to the group setup: {same} of {len(chosen)}")
    for option in options.pareto if options else []:
        typer.echo(f"Option for the personal choice: {option.setup.model_dump_json()}")


@app.command()
def export(
    config: ConfigOption,
    instance: InstanceOption,
    out: Annotated[Path, typer.Option("--out", help="Folder for the tables.")],
) -> None:
    """Write pseudonymous CSV tables for the analysis."""
    from zesb.review.export import export_study

    engine, _ = _open(config, instance)
    for name, rows in export_study(engine, out).items():
        typer.echo(f"{rows:7d}  {name}.csv")


@app.command()
def reminders(config: ConfigOption, instance: InstanceOption) -> None:
    """Print who still has to take session 2 and when. Personal data: handle accordingly."""
    from zesb.review.export import waiting_rows

    _print_table(waiting_rows(*_open(config, instance)))


@app.command()
def payments(config: ConfigOption, instance: InstanceOption) -> None:
    """Print the payment list with e-mail addresses. Personal data: handle accordingly."""
    from zesb.review.export import payment_rows

    _print_table(payment_rows(*_open(config, instance)))


@app.command()
def invite(
    config: ConfigOption,
    instance: InstanceOption,
    url: Annotated[str, typer.Option("--url", help="Public address of the study website.")],
    count: Annotated[int, typer.Option("--count", min=1)] = 1,
) -> None:
    """Print personal links for people who take part without giving an e-mail address."""
    _, identity = _open(config, instance)
    for token in identity.invite(count):
        typer.echo(f"{url.rstrip('/')}/enter/{token}")


@app.command()
def withdraw(
    config: ConfigOption, instance: InstanceOption, email: Annotated[str, typer.Argument()]
) -> None:
    """Delete the study data of a person who withdraws."""
    engine, identity = _open(config, instance)
    engine.store.delete(identity.withdraw(email.strip().lower()))


@app.command()
def loop(
    data: DataOption,
    model: Annotated[str, typer.Option("--model", help="Encoder of the simulated classifier.")],
    export: Annotated[Path, typer.Option("--export", help="Folder with the exported study data.")],
    out: Annotated[Path, typer.Option("--out", help="Table to write (CSV).")],
    labels: LabelsOption = FOOD_LABELS,
    verified: Annotated[
        list[float] | None,
        typer.Option("--verified", help="Share of uncertain items labelled on the original."),
    ] = None,
    seeds: Annotated[int, typer.Option("--seeds", min=1)] = 10,
    autogluon: Annotated[
        int | None,
        typer.Option("--autogluon", help="Seconds per AutoGluon fit instead of a linear model."),
    ] = None,
) -> None:
    """Simulate a classifier that is retrained on the decisions of the reviewers."""
    from zesb.review.feedback import (
        AutoGluonModel,
        LoopSettings,
        compare_loops,
        logistic_model,
        observed_rates,
    )

    label_set, items = LabelSet.load(labels), read_items(data / "items.jsonl")
    features = _features(model, items, data)
    target = np.array([int(label_set[item.label].target) for item in items])
    source = items[0].source
    train = np.array([i.split == "train" and i.source == source for i in items])
    test = np.array([i.split == "pool" and i.source == source for i in items])
    rows = compare_loops(
        features[train],
        target[train],
        (features[test], target[test]),
        observed_rates(export / "trials.csv"),
        [LoopSettings(verified_share=share) for share in verified or [0.0, 0.1]],
        seeds,
        logistic_model if autogluon is None else lambda: AutoGluonModel(autogluon),
    )
    with out.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    last = max(row["round"] for row in rows)
    for share in sorted({row["verified_share"] for row in rows}):
        for condition in dict.fromkeys(row["condition"] for row in rows):
            final = [
                row
                for row in rows
                if (row["condition"], row["verified_share"], row["round"])
                == (condition, share, last)
            ]
            means = {
                key: float(np.mean([row[key] for row in final]))
                for key in ("accuracy", "missed", "wrong_labels")
            }
            typer.echo(
                f"{condition:10s} verified {share:.2f}  accuracy {means['accuracy']:.3f}  "
                f"missed {means['missed']:.3f}  wrong labels {means['wrong_labels']:.3f}"
            )


@app.command()
def simulate(
    config: ConfigOption,
    instance: InstanceOption,
    participants: Annotated[int, typer.Option("--participants", min=2)] = 4,
    seed: Annotated[int, typer.Option("--seed")] = 0,
    parallel: Annotated[
        int, typer.Option("--parallel", min=1, help="People at the same time; 1 is reproducible.")
    ] = 1,
) -> None:
    """Run the whole study with simulated reviewers through the web interface."""
    if (instance / "study.sqlite").exists():
        raise SafeError("Use a new instance folder for simulated data")
    engine, identity = _open(config, instance, pilot=True)
    finals = simulate_study(engine, identity, participants, seed, parallel)
    typer.echo(f"Session 1: {finals[0]}  Session 2: {finals[1]}")


def simulate_study(
    engine: Engine, identity: IdentityStore, participants: int, seed: int, parallel: int = 1
) -> Sequence[Counter[str]]:
    """Both sessions for a group of simulated people; returns their final screens."""
    from concurrent.futures import ThreadPoolExecutor

    from starlette.testclient import TestClient

    from zesb.review.server import create_app
    from zesb.review.simulate import SimulatedParticipant

    engine.places = participants
    web = create_app(engine, identity, mailer=lambda *_: None, secure_cookie=False)
    domain = engine.config.email_domains[0]
    people = [
        SimulatedParticipant(TestClient(web), engine, identity, f"sim{i}@{domain}", seed + i)
        for i in range(participants)
    ]
    with ThreadPoolExecutor(parallel) as pool:
        first = Counter(pool.map(SimulatedParticipant.run, people))
        engine.freeze()
        return first, Counter(pool.map(SimulatedParticipant.run, people))
