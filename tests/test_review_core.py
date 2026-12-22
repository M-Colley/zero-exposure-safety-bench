"""Label sets, masking, conformal advice, item sampling and the feedback loop."""

from __future__ import annotations

import hashlib
import json
import string
from collections import Counter
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import cv2
import numpy as np
import pytest

pytest.importorskip("mapie")
pytest.importorskip("skimage")

from PIL import Image
from tests.conftest import make_geometric_scene_rgb

from zesb.review.advice import Advice, benchmark, build_advice, plausible_sets
from zesb.review.cli import calibrate, segment
from zesb.review.config import BlockPlan, DesignSpace, Payment, Setup
from zesb.review.demo import demo_scale
from zesb.review.feedback import LoopSettings, ReviewRates, run_loop
from zesb.review.items import Item, LabelSet, prepare_food, read_items, write_jsonl
from zesb.review.masking import (
    MASKED_STYLES,
    RAW_RANGE,
    SEGMENTERS,
    MaskStyle,
    fallback_segments,
    fit_scale,
    label_map,
    load_scale,
)
from zesb.review.models import VisionLanguageChooser, calibrate_masks, softmax
from zesb.review.sampling import ItemPool, cell_counts, cell_of
from zesb.review.sheets import apply_audit, write_audit
from zesb.review.simulate import Reviewer
from zesb.schemas import SafeError

ROOT = Path(__file__).resolve().parents[1]
FOOD = LabelSet.load(ROOT / "configs" / "labels_food.yaml")
PHOTO = make_geometric_scene_rgb(320, 240)


def test_food_labels_map_to_distinct_datasets_and_are_balanced() -> None:
    assert len(FOOD.labels) == 34
    assert len({label.uecfood256 for label in FOOD.labels}) == 34
    assert FOOD.target_mask.sum() == 18
    assert FOOD["ramen"].target and not FOOD["pho"].target


def test_prepare_food_hides_labels_and_keeps_only_single_dish_photos(tmp_path: Path) -> None:
    rng = np.random.default_rng(0)

    def photo(path: Path, size: tuple[int, int] = (700, 500)) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        pixels = rng.integers(0, 255, (size[1] // 20, size[0] // 20, 3), dtype=np.uint8)
        Image.fromarray(pixels).resize(size, 0).save(path)

    food, uec = tmp_path / "food-101", tmp_path / "uec"
    (food / "meta").mkdir(parents=True)
    for split in ("train", "test"):
        names = [f"ramen/{split}{i}" for i in range(8)]
        (food / "meta" / f"{split}.txt").write_text("\n".join(names), encoding="utf-8")
        for name in names:
            photo(food / "images" / f"{name}.jpg")
    for folder, rows in {
        "23": ["1 50 50 450 350", "2 0 0 300 300"],
        "206": ["2 300 0 600 300"],
    }.items():
        for row in rows:
            photo(uec / folder / f"{row.split()[0]}.jpg")
        (uec / folder / "bb_info.txt").write_text("img x1 y1 x2 y2\n" + "\n".join(rows))

    items = prepare_food(food, uec, FOOD, tmp_path / "out", train_per_label=5)
    counts = Counter((item.source, item.split) for item in items)
    assert counts["food101", "train"] == 5
    assert counts["food101", "calibration"] + counts["food101", "pool"] == 8
    assert counts["uecfood256", "pool"] == 1  # photo 2 shows two dishes
    assert items == read_items(tmp_path / "out" / "items.jsonl")
    assert not any("ramen" in item.file for item in items)
    shifted = next(item for item in items if item.source == "uecfood256")
    assert Image.open(tmp_path / "out" / "media" / shifted.file).size == (440, 330)


@pytest.mark.parametrize("style", MASKED_STYLES)
def test_masks_remove_more_detail_with_strength_at_every_resolution(style: MaskStyle) -> None:
    rng = np.random.default_rng(0)
    photo = cv2.GaussianBlur(rng.integers(0, 255, (240, 320, 3), dtype=np.uint8), (0, 0), 4)
    photo = np.asarray(cv2.normalize(photo, None, 0, 255, cv2.NORM_MINMAX))
    scale = demo_scale()
    detail = [scale.visible_detail(style, s) for s in np.linspace(0, 1, 11)]
    assert detail == sorted(detail, reverse=True)
    assert detail[0] > 0.8 and detail[-1] < 0.1
    segments = fallback_segments(photo, scale=20.0)
    weak, strong = (scale.apply(photo, style, s, segments) for s in (0.0, 1.0))
    assert weak.shape == strong.shape == photo.shape
    # Compressed size measures the information that is left in the image.
    sizes = [len(cv2.imencode(".png", image)[1]) for image in (strong, weak)]
    assert sizes[0] < sizes[1]
    if style in (MaskStyle.BLUR, MaskStyle.PIXELATE):
        large = np.asarray(Image.fromarray(photo).resize((1280, 960), 2))
        reduced = Image.fromarray(scale.apply(large, style, 0.6)).resize((320, 240), 5)
        difference = np.asarray(reduced, float) - scale.apply(photo, style, 0.6).astype(float)
        assert np.abs(difference).mean() < 6.0


class _Gradients:
    """Stand-in for an image encoder that sees the direction of clear edges."""

    checkpoint = "gradients"

    def images(self, batch: list[np.ndarray]) -> np.ndarray:
        rows = [[np.abs(np.diff(i.mean(axis=2), axis=a)).mean() for a in (0, 1)] for i in batch]
        return np.round(rows).astype(np.float32)


def test_calibration_measures_accuracy_on_masked_photos(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    rng, items = np.random.default_rng(0), []
    for number in range(24):
        wave = np.where((np.arange(256) + rng.integers(16)) % 16 < 8, 60, 200)
        stripes = np.tile(wave, (256, 1)) + rng.normal(0, 8, (256, 256))
        grey = np.clip(stripes if number % 2 else stripes.T, 0, 255)
        cv2.imwrite(str(tmp_path / f"{number}.png"), grey.astype(np.uint8))
        label = FOOD.ids[number % 2]
        items.append(
            Item(item_id=str(number), file=f"{number}.png", label=label, source="s", split="train")
        )
    calls: list[int] = []

    def segment(image: np.ndarray) -> np.ndarray:
        calls.append(1)
        return fallback_segments(image)

    monkeypatch.setattr("zesb.review.models.fallback_segments", segment)
    encoder: Any = _Gradients()
    scale, record = calibrate_masks(encoder, items[:16], items[16:], tmp_path, FOOD, grid=4)
    assert record["unmasked_accuracy"] == 1.0
    assert record["accuracy"]["blur"][0] > record["accuracy"]["blur"][-1]
    assert len(calls) == len(items)  # one segmentation per photo, not one per strength
    assert scale.raw_value(MaskStyle.BLUR, 0.2) < scale.raw_value(MaskStyle.BLUR, 0.8)


def test_styles_offer_only_strengths_that_they_can_produce() -> None:
    grid = {style: np.geomspace(*RAW_RANGE[style], 6) for style in MASKED_STYLES}
    accuracy = {style: np.linspace(0.95, 0.03, 6) for style in MASKED_STYLES}
    accuracy[MaskStyle.LINES] = np.linspace(0.50, 0.20, 6)  # no colour, but edges always remain
    scale = fit_scale("test", grid, accuracy, unmasked_accuracy=0.97, chance=0.03)
    assert scale.reachable[MaskStyle.BLUR] == (0.0, 1.0)
    low, high = scale.reachable[MaskStyle.LINES]
    assert (low, high) == pytest.approx((0.5, 0.85))
    assert scale.visible_detail(MaskStyle.LINES, 0.6) == pytest.approx(
        scale.visible_detail(MaskStyle.BLUR, 0.6), abs=0.01
    )
    space = DesignSpace(
        styles=list(MASKED_STYLES),
        strengths=[0.0, 0.25, 0.5, 0.75, 1.0],
        show_uncertainty=[False],
        reveal_costs=[1],
        ranges={MaskStyle.BLUR: (0.2, 1.0)},
    )
    limited = space.within(scale.reachable)
    assert limited.strengths_of(MaskStyle.LINES) == [0.5, 0.75]
    assert limited.strengths_of(MaskStyle.BLUR) == [0.25, 0.5, 0.75, 1.0]
    assert len(limited.setups()) == 2 + 4 + 5 + 5
    with pytest.raises(ValueError, match="at least two strengths"):
        space.within(scale.reachable | {MaskStyle.LINES: (0.9, 1.0)})


def test_simulated_reviewer_can_lose_all_trust_in_the_ai() -> None:
    reviewer = Reviewer(np.random.default_rng(0))
    reviewer.right, reviewer.wrong = 1.0, 4.0
    setup = Setup(style=MaskStyle.BLUR, strength=0.5, show_uncertainty=True, reveal_cost=5)
    for _ in range(50):
        flagged, _, time_ms = reviewer.review(setup, 0.4, True, False, uncertain=False)
        assert isinstance(flagged, bool) and time_ms > 0


def test_small_objects_lie_on_top_of_large_ones() -> None:
    small, large = np.zeros((80, 120), dtype=bool), np.ones((80, 120), dtype=bool)
    small[20:60, 20:60], large[:, 100:] = True, False
    large[70, ::2] = False  # noise at the edge of a mask
    segments = label_map([large, small], (80, 120))
    assert segments[40, 40] == 2 and segments[40, 80] == 1 and segments[40, 110] == 0
    assert (segments[70, :90] == 1).all()
    assert not label_map([], (80, 120)).any()


def test_segmentation_resumes_and_never_mixes_two_models(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    labels, media, calls = ROOT / "configs" / "labels_food.yaml", tmp_path / "media", []
    media.mkdir()
    items = [
        Item(item_id=str(n), file=f"{n}.png", label="pho", source="food101", split=split)
        for n, split in enumerate(("train", "calibration", "pool", "pool"))
    ]
    write_jsonl(tmp_path / "items.jsonl", items)
    for item in items:
        Image.fromarray(PHOTO).save(media / item.file)

    def load(model: str, objects: list[str]) -> Any:
        assert objects == FOOD.objects
        return lambda rgb: calls.append(model) or fallback_segments(rgb)

    monkeypatch.setattr("zesb.review.models.load_segmenter", load)
    (tmp_path / "segments").mkdir()
    (tmp_path / "segments" / "1.png").write_bytes(b"map of unknown origin")
    segment(tmp_path, None, labels, limit=1)
    segment(tmp_path, "sam2", labels, limit=None, preview=tmp_path / "preview.jpg")
    assert calls == ["sam2"] * 3
    with Image.open(tmp_path / "preview.jpg") as preview:
        assert preview.size == (1024, 3 * 512)
    assert sorted(p.stem for p in (tmp_path / "segments").glob("*.png")) == ["1", "2", "3"]
    with pytest.raises(SafeError, match="another model"):
        segment(tmp_path, "sam3", labels, limit=None)

    def measure(_: Any, train: list[Item], test: list[Item], *__: Any, segments_dir: Path) -> Any:
        assert [i.item_id for i in (*train, *test)] == ["0", "1"]
        assert all((segments_dir / f"{i.item_id}.png").exists() for i in (*train, *test))
        return demo_scale(), {"unmasked_accuracy": 1.0}

    demo_scale().save(tmp_path / "mask_scale.json")
    with pytest.raises(SafeError, match="other silhouettes"):
        load_scale(tmp_path, [])
    monkeypatch.setattr("zesb.review.models.load_embedder", lambda name: None)
    monkeypatch.setattr("zesb.review.models.calibrate_masks", measure)
    calibrate(tmp_path, "siglip2", labels)  # also segments the training photos that it needs
    assert calls == ["sam2"] * 3 + [SEGMENTERS["sam2"]]
    assert load_scale(tmp_path, "0123").segments == {"model": SEGMENTERS["sam2"], "objects": ""}
    with pytest.raises(SafeError, match="1 photos have no segments"):
        load_scale(tmp_path, "01234")


def test_question_changes_the_order_of_the_labels_but_not_of_the_result(tmp_path: Path) -> None:
    torch = pytest.importorskip("torch")
    chooser = VisionLanguageChooser.__new__(VisionLanguageChooser)
    chooser.torch, chooser.device = torch, "cpu"
    chooser.names = [label.name for label in FOOD.labels]
    chooser.letters = (string.ascii_uppercase + string.ascii_lowercase)[: len(chooser.names)]
    chooser.letter_ids = list(range(len(chooser.names)))
    answers: list[int] = []

    class Inputs(dict[str, Any]):
        def to(self, _: str) -> Inputs:
            return self

    def template(messages: list[dict[str, Any]], **options: Any) -> Inputs:
        assert options["enable_thinking"] is False
        lines = messages[0]["content"][1]["text"].splitlines()
        answers.append(next(n for n, line in enumerate(lines[1:]) if line.endswith(". Pho")))
        return Inputs()

    def model(logits_to_keep: int) -> Any:
        logits = torch.zeros(1, logits_to_keep, len(chooser.names))
        logits[0, -1, answers[-1]] = 9.0
        return SimpleNamespace(logits=logits)

    chooser.processor, chooser.model = SimpleNamespace(apply_chat_template=template), model
    Image.fromarray(PHOTO).save(tmp_path / "photo.png")
    items = [
        Item(item_id=str(n), file="photo.png", label="pho", source="food101", split="pool")
        for n in range(6)
    ]
    scores = chooser.score(items, tmp_path, tmp_path / "scores.npz")
    assert len(set(answers)) > 1
    assert [FOOD.ids[int(row.argmax())] for row in scores] == ["pho"] * 6
    assert np.allclose(scores.sum(axis=1), 1.0)
    chooser.score(items, tmp_path, tmp_path / "scores.npz")
    assert len(answers) == 6


def test_unmasked_style_returns_the_photo_with_full_detail() -> None:
    scale = demo_scale()
    assert np.array_equal(scale.apply(PHOTO, MaskStyle.NONE, 0.0), PHOTO)
    assert scale.visible_detail(MaskStyle.NONE, 0.0) == 1.0


def _scores(n: int, strength: float, rng: np.random.Generator) -> tuple[np.ndarray, np.ndarray]:
    truth = rng.integers(0, len(FOOD.labels), n)
    logits = rng.normal(0, 1, (n, len(FOOD.labels)))
    logits[np.arange(n), truth] += strength
    return softmax(logits), truth


def test_plausible_sets_reach_the_coverage_for_exchangeable_data_only() -> None:
    rng = np.random.default_rng(3)
    calibration, truth = _scores(3000, 3.0, rng)
    same, same_truth = _scores(4000, 3.0, rng)
    shifted, shifted_truth = _scores(4000, 1.5, rng)
    sets = plausible_sets(calibration, truth, same, 0.9)
    assert sets[np.arange(4000), same_truth].mean() == pytest.approx(0.9, abs=0.02)
    assert sets[np.arange(4000), same.argmax(1)].all()
    moved = plausible_sets(calibration, truth, shifted, 0.9)
    assert moved[np.arange(4000), shifted_truth].mean() < 0.85


def _advice(n: int = 3000, seed: int = 0) -> tuple[list[Item], list[Advice]]:
    rng = np.random.default_rng(seed)
    scores, truth = _scores(n, 3.0, rng)
    items = [
        Item(
            item_id=f"{i:05d}",
            file=f"{i:05d}.jpg",
            label=FOOD.ids[t],
            source="food101",
            split="calibration" if i % 3 == 0 else "pool",
        )
        for i, t in enumerate(truth)
    ]
    return items, build_advice(items, scores, FOOD)


def test_advice_is_uncertain_when_plausible_labels_need_different_decisions() -> None:
    items, advice = _advice()
    assert {a.item_id for a in advice} == {i.item_id for i in items if i.split == "pool"}
    for a in advice:
        decisions = {FOOD[label].target for label in a.plausible}
        assert a.uncertain == (len(decisions) == 2)
        assert a.plausible[0] == a.advised_label
        assert a.decision_correct == (a.advised_flag == FOOD[a.label].target)
    report = benchmark("m", advice)[0]
    assert report.decision_accuracy.value >= report.label_accuracy.value
    assert report.coverage.value == pytest.approx(0.9, abs=0.02)


def test_sets_of_an_accurate_model_inform_only_when_calibrated_for_the_study() -> None:
    rng = np.random.default_rng(1)
    scores, truth = _scores(16000, 4.2, rng)
    items = [
        Item(
            item_id=f"{i:05d}",
            file=f"{i:05d}.jpg",
            label=FOOD.ids[t],
            source="food101",
            split="calibration" if i % 2 == 0 else "pool",
        )
        for i, t in enumerate(truth)
    ]
    natural = build_advice(items, scores, FOOD)
    assert np.mean([len(a.plausible) for a in natural]) < 1.01

    study = build_advice(items, scores, FOOD, ai_accuracy=0.8)
    right = [a.label in a.plausible for a in study if a.label_correct]
    wrong = [a.label in a.plausible for a in study if not a.decision_correct]
    assert 0.8 * np.mean(right) + 0.2 * np.mean(wrong) == pytest.approx(0.9, abs=0.025)
    assert np.mean([a.uncertain for a in study if not a.decision_correct]) > 0.4


@pytest.mark.parametrize("accuracy", [0.7, 0.8, 0.9])
def test_blocks_have_the_exact_accuracy_and_half_targets(accuracy: float) -> None:
    plan = BlockPlan(trials=20, ai_accuracy=accuracy, source="food101")
    pool = ItemPool(_advice()[1])
    block = pool.draw(plan, np.random.default_rng(0))
    assert sum(a.decision_correct for a in block) == round(20 * accuracy)
    assert sum(FOOD[a.label].target for a in block) == 10
    wrong = [FOOD[a.label].target for a in block if not a.decision_correct]
    assert sum(wrong) * 2 == len(wrong)
    assert all(a.label_correct for a in block if a.decision_correct)
    assert len({a.item_id for a in block}) == 20


def test_sampling_avoids_repeats_and_prefers_rarely_shown_items() -> None:
    plan = BlockPlan(trials=10, ai_accuracy=0.8, source="food101")
    pool = ItemPool(_advice()[1])
    rng = np.random.default_rng(0)
    usage: Counter[str] = Counter()
    seen: set[str] = set()
    for _ in range(12):
        block = {a.item_id for a in pool.draw(plan, rng, seen, usage)}
        assert not block & seen
        seen |= block
        usage.update(block)
    fresh = {a.item_id for a in pool.draw(plan, rng, (), usage)}
    assert not fresh & seen
    with pytest.raises(SafeError, match="Too few items"):
        pool.draw(plan, rng, seen=set(pool.by_id))


def test_plans_that_cannot_be_exact_or_exceed_the_budget_are_rejected() -> None:
    with pytest.raises(ValueError, match="whole number"):
        BlockPlan(trials=15, ai_accuracy=0.9, source="x")
    with pytest.raises(ValueError, match="exceeds"):
        Payment(session_1=10, session_2=10, max_bonus=5, participants=70, budget=1600)
    odd = BlockPlan(trials=10, ai_accuracy=0.9, source="x")
    for extra in (False, True):
        counts = cell_counts(odd, extra)
        assert sum(counts.values()) == 10
        assert sum(n for cell, n in counts.items() if not cell.correct) == 1


def test_audit_is_blind_and_drops_unconfirmed_errors(tmp_path: Path) -> None:
    items, advice = _advice(900)
    for item in items:
        (tmp_path / "media").mkdir(exist_ok=True)
        (tmp_path / "media" / item.file).write_bytes(b"jpg")
    count = write_audit(items, advice, FOOD, tmp_path / "media", tmp_path / "audit", per_cell=20)
    page = (tmp_path / "audit" / "index.html").read_text(encoding="utf-8")
    rows = json.loads(page.split('type="application/json">')[1].split("</script>")[0])
    assert count == len(rows) == 40
    truth = {a.item_id: a for a in advice}
    first = [row["options"][0][0] == truth[row["id"]].label for row in rows]
    assert 5 < sum(first) < 35  # the dataset label is not always the first option

    for rater in range(2):
        lines = ["item_id,choice"]
        for i, row in enumerate(rows):
            a = truth[row["id"]]
            confirmed = i >= 10 or (rater == 1 and i >= 5)
            lines.append(f"{a.item_id},{a.label if confirmed else a.advised_label}")
        (tmp_path / f"r{rater}.csv").write_text("\n".join(lines), encoding="utf-8")
    kept, kappa = apply_audit(advice, [tmp_path / "r0.csv", tmp_path / "r1.csv"])
    assert sum(not a.decision_correct for a in kept) == 30
    assert sum(a.decision_correct for a in kept) == sum(a.decision_correct for a in advice)
    assert 0.0 < kappa < 1.0


def test_accepting_wrong_advice_teaches_the_model_its_errors() -> None:
    rng = np.random.default_rng(0)
    x = rng.normal(size=(4000, 12))
    y = (x[:, 0] + 0.7 * x[:, 1] * x[:, 2] + rng.normal(0, 0.4, 4000) > 0).astype(int)
    settings = LoopSettings(seed_labels=60, rounds=5, items_per_round=300)

    def final(rates: ReviewRates, share: float = 0.0) -> dict[str, float]:
        plan = settings.model_copy(update={"verified_share": share})
        return run_loop(x[:3000], y[:3000], (x[3000:], y[3000:]), rates, plan, seed=1)[-1]

    perfect = final(ReviewRates(advice_right=1.0, advice_wrong=1.0))
    reliant = final(ReviewRates(advice_right=0.98, advice_wrong=0.2))
    mitigated = final(ReviewRates(advice_right=0.98, advice_wrong=0.2), share=0.3)
    assert perfect["wrong_labels"] == 0.0
    assert perfect["accuracy"] > reliant["accuracy"]
    assert reliant["wrong_labels"] > mitigated["wrong_labels"] > 0.0


def test_items_with_a_wrong_name_but_right_decision_are_not_used() -> None:
    _, advice = _advice()
    mixed = [a for a in advice if a.decision_correct and not a.label_correct]
    assert mixed and all(cell_of(a) is None for a in mixed)


def test_vendored_files_match_their_recorded_checksums() -> None:
    folder = ROOT / "src" / "zesb" / "review" / "static" / "vendor"
    rows = [
        line.replace("`", "").split("|")
        for line in (folder / "README.md").read_text(encoding="utf-8").splitlines()
        if line.startswith("| `")
    ]
    recorded = {row[1].strip(): row[4].strip() for row in rows}
    assert set(recorded) == {p.name for p in folder.iterdir()} - {"README.md", "LICENSE"}
    for name, digest in recorded.items():
        assert hashlib.sha256((folder / name).read_bytes()).hexdigest() == digest
