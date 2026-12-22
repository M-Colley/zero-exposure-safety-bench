"""Optimiser, web interface, and the complete study with simulated people."""

from __future__ import annotations

import csv
import json
import re
import shutil
from collections import Counter, defaultdict
from datetime import timedelta
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import pytest
import yaml

pytest.importorskip("botorch")
pytest.importorskip("fastapi")

from starlette.testclient import TestClient

from zesb.review import optimise
from zesb.review.cli import probes, simulate_study
from zesb.review.config import Setup, StudyConfig
from zesb.review.demo import create_demo, demo_scale
from zesb.review.engine import CONDITIONS, WILLIAMS_SQUARE, Engine, open_engine
from zesb.review.export import export_study, payment_rows, people_scale, waiting_rows
from zesb.review.feedback import observed_rates
from zesb.review.items import read_items
from zesb.review.masking import MASKED_STYLES, MaskStyle
from zesb.review.optimise import (
    BlockResult,
    GroupModel,
    Selection,
    initial_setups,
    propose,
)
from zesb.review.server import create_app, normalise_email
from zesb.review.simulate import SimulatedParticipant
from zesb.review.store import CODES_PER_MINUTE, PLACE_RESERVED, IdentityStore, now
from zesb.schemas import SafeError


@pytest.fixture(scope="session")
def demo_config(tmp_path_factory: pytest.TempPathFactory) -> Path:
    return create_demo(tmp_path_factory.mktemp("demo"), per_label=160)


class Site:
    """A running study with helpers for one browser per person."""

    def __init__(self, config: Path, instance: Path) -> None:
        self.engine = open_engine(config, instance)
        self.identity = IdentityStore(instance / "identity.sqlite")
        self.codes: dict[str, str] = {}
        self.app = create_app(
            self.engine, self.identity, self.codes.__setitem__, secure_cookie=False
        )

    def login(self, email: str) -> TestClient:
        client = TestClient(self.app)
        assert client.post("/api/login", json={"email": email}).status_code == 200
        body = {"email": email, "code": self.codes[email]}
        assert client.post("/api/verify", json=body).status_code == 200
        return client


@pytest.fixture
def site(demo_config: Path, tmp_path: Path) -> Site:
    return Site(demo_config, tmp_path)


def _finish(client: TestClient, step: str, **answers: Any) -> dict[str, Any]:
    response = client.post("/api/step", json={"step": step, "answers": answers})
    assert response.status_code == 200, response.text
    result: dict[str, Any] = response.json()
    return result


def _start(site: Site, email: str = "ann@example.org") -> tuple[TestClient, dict[str, Any]]:
    client = site.login(email)
    _finish(client, "consent", agree="yes")
    return client, _finish(client, "intro_1")


# Access


@pytest.mark.parametrize(
    ("email", "expected"),
    [
        (" Ann.Lee+study@UCL.ac.uk ", "ann.lee@ucl.ac.uk"),
        ("zc123@live.ucl.ac.uk", "zc123@live.ucl.ac.uk"),
        ("ann@alumni.ucl.ac.uk", None),
        ("ann@fakeucl.ac.uk", None),
        ("ann@ucl.ac.uk.example.com", None),
        ("@ucl.ac.uk", None),
    ],
)
def test_only_eligible_addresses_are_accepted(email: str, expected: str | None) -> None:
    domains, blocked = ["ucl.ac.uk"], ["alumni.ucl.ac.uk"]
    if expected is None:
        with pytest.raises(SafeError):
            normalise_email(email, domains, blocked)
    else:
        assert normalise_email(email, domains, blocked) == expected


def test_login_codes_expire_after_wrong_attempts_and_single_use(site: Site) -> None:
    client = TestClient(site.app)
    email = "ann@example.org"
    assert client.get("/api/screen").status_code == 401
    client.post("/api/login", json={"email": email})
    code = site.codes[email]
    wrong = f"{(int(code) + 1) % 10**6:06d}"
    for _ in range(5):
        assert client.post("/api/verify", json={"email": email, "code": wrong}).status_code == 400
    assert client.post("/api/verify", json={"email": email, "code": code}).status_code == 400

    other = site.login("bob@example.org")
    used = {"email": "bob@example.org", "code": site.codes["bob@example.org"]}
    assert other.post("/api/verify", json=used).status_code == 400


def test_the_website_cannot_be_used_to_send_mail_in_bulk(site: Site) -> None:
    for number in range(CODES_PER_MINUTE):
        site.identity.issue_code(f"p{number}@example.org")
    answer = TestClient(site.app).post("/api/login", json={"email": "ann@example.org"})
    assert answer.status_code == 400
    assert "try again in a minute" in answer.json()["detail"]


def test_people_from_an_earlier_part_cannot_take_part_again(site: Site, tmp_path: Path) -> None:
    site.login("ann@example.org")
    later = IdentityStore(tmp_path / "later" / "identity.sqlite")
    app = create_app(site.engine, later, lambda *_: None, earlier=[site.identity])
    client = TestClient(app)
    refused = client.post("/api/login", json={"email": "Ann+2@example.org"})
    assert refused.status_code == 400 and "earlier part" in refused.json()["detail"]
    assert client.post("/api/login", json={"email": "bob@example.org"}).status_code == 200


def test_consent_is_required_and_personal_data_stay_separate(site: Site) -> None:
    client = site.login("ann@example.org")
    assert client.get("/api/screen").json()["screen"] == "consent"
    assert client.post("/api/step", json={"step": "intro_1"}).status_code == 403
    _, _ = _start(site, "bob@example.org")
    site.engine.store.connection.execute("PRAGMA wal_checkpoint(TRUNCATE)")
    assert b"example.org" not in site.engine.store.path.read_bytes()


def test_invitation_links_work_without_an_address(site: Site) -> None:
    token = site.identity.invite(1)[0]
    client = TestClient(site.app)
    assert client.get(f"/enter/{token}").status_code == 200
    assert client.get("/api/screen").json()["screen"] == "consent"
    assert TestClient(site.app).get("/enter/wrong").status_code == 404


def test_paid_places_are_limited_and_unused_places_become_free(
    site: Site, monkeypatch: pytest.MonkeyPatch
) -> None:
    site.engine.places = 1
    first = site.login("ann@example.org")
    second = site.login("bob@example.org")
    _finish(first, "consent", agree="yes")
    assert _finish(second, "consent", agree="yes")["step"] == "full"
    assert first.get("/api/screen").json()["step"] == "intro_1"
    later = now() + PLACE_RESERVED
    monkeypatch.setattr("zesb.review.store.now", lambda: later)
    assert second.get("/api/screen").json()["step"] == "consent"


def test_fixed_setups_replace_the_optimiser_in_rotated_order(
    demo_config: Path, tmp_path: Path
) -> None:
    styles = StudyConfig.load(demo_config).session_1.space.styles
    fixed = [{"style": style.value, "strength": 0.5} for style in styles]
    path = demo_config.with_name("fixed.yaml")
    changes = {"extends": demo_config.name, "session_1": {"blocks": 4, "fixed": fixed}}
    path.write_text(yaml.safe_dump(changes), encoding="utf-8")
    engine = open_engine(path, tmp_path)
    assert engine.config.session_2 == StudyConfig.load(demo_config).session_2
    expected = engine.config.session_1.fixed
    steps = [s for s in engine.schedule if s.session == 1 and 0 < s.block < 100]
    for number, code in enumerate(("P1", "P2")):
        engine.store.participant(code)
        setups = [engine._plan(code, step)[2] for step in steps]
        assert setups == expected[number:] + expected[:number]

    changes["session_1"]["fixed"] = fixed[:2]
    path.write_text(yaml.safe_dump(changes), encoding="utf-8")
    with pytest.raises(SafeError, match="one setup per block"):
        StudyConfig.load(path)


def test_people_without_advice_yield_a_new_mask_scale(demo_config: Path, tmp_path: Path) -> None:
    fixed = [
        {"style": style.value, "strength": s, "show_advice": False, "reveal_cost": None}
        for style in MASKED_STYLES
        for s in (0.0, 0.5, 1.0)
    ]
    own = demo_config.with_name("texts_masks")
    own.mkdir(exist_ok=True)
    (own / "intro_1.md").write_text("# Only photos", encoding="utf-8")
    path = demo_config.with_name("masks.yaml")
    changes = {
        "extends": demo_config.name,
        "texts": ["texts_masks", "texts"],
        "session_1": {"blocks": 12, "fixed": fixed},
        "session_2": {"phases": [{"trials": 10, "ai_accuracy": 1.0, "source": "demo"}]},
    }
    path.write_text(yaml.safe_dump(changes), encoding="utf-8")
    site = Site(path, tmp_path)
    client, screen = _start(site)
    assert screen["screen"] == "block" and not screen["show_advice"]
    assert "Only photos" in site.engine._text("intro_1")["html"]
    assert all("advice" not in t and "plausible" not in t for t in screen["trials"])
    request = {"token": screen["trials"][0]["token"], "time_ms": 5}
    assert client.post("/api/reveal", json=request).status_code == 400

    for number in range(6):
        person = SimulatedParticipant(
            TestClient(site.app), site.engine, site.identity, f"p{number}@example.org", number
        )
        assert person.run() == "wait"
    used = site.engine.scale
    scale, rows = people_scale(site.engine.store, used)
    assert scale.proxy == "people" and len(rows) == 12
    assert sum(row["decisions"] for row in rows) == 6 * 12 * 10
    for style in MASKED_STYLES:
        assert scale.detail[style] == sorted(scale.detail[style], reverse=True)


# Trials


def test_browser_never_receives_the_answer_or_an_unrevealed_original(site: Site) -> None:
    client, screen = _start(site)
    assert screen["screen"] == "block"
    trial = screen["trials"][0]
    row = site.engine.store.one("SELECT * FROM trials WHERE token = ?", trial["token"])
    assert row is not None
    text = str(screen)
    assert row["item_id"] not in text
    assert not {"condition", "phase", "label", "target", "correct", "source"} & (
        set(screen) | set(trial)
    )

    token = trial["token"]
    masked = client.get(f"/api/photo/{token}")
    assert masked.headers["cache-control"] == "no-store"
    assert client.get(f"/api/original/{token}").status_code == 400
    client.post("/api/reveal", json={"token": token, "time_ms": 800})
    original = client.get(f"/api/original/{token}")
    assert original.status_code == 200
    assert original.content != masked.content

    stranger, _ = _start(site, "bob@example.org")
    assert stranger.get(f"/api/photo/{token}").status_code == 400


def test_first_answer_counts_and_a_reload_continues_at_the_next_trial(site: Site) -> None:
    client, screen = _start(site)
    token = screen["trials"][0]["token"]
    row = site.engine.store.one("SELECT target FROM trials WHERE token = ?", token)
    assert row is not None
    right = bool(row["target"])
    first = client.post("/api/answer", json={"token": token, "time_ms": 900, "flagged": right})
    assert first.json()["correct"] is True  # practice gives feedback
    client.post("/api/answer", json={"token": token, "time_ms": 1, "flagged": not right})
    stored = site.engine.store.one("SELECT * FROM trials WHERE token = ?", token)
    assert stored is not None
    assert (stored["flagged"], stored["time_ms"], stored["points"]) == (right, 900, 10)

    again = client.get("/api/screen").json()
    assert [t["token"] for t in again["trials"]] == [t["token"] for t in screen["trials"][1:]]


def test_main_trials_give_no_feedback(site: Site) -> None:
    client, screen = _start(site)
    for trial in screen["trials"]:
        client.post("/api/answer", json={"token": trial["token"], "time_ms": 900, "flagged": True})
    baseline = client.get("/api/screen").json()
    assert (baseline["practice"], baseline["style"]) == (False, "none")
    token = baseline["trials"][0]["token"]
    body = {"token": token, "time_ms": 900, "flagged": True}
    assert client.post("/api/answer", json=body).json() == {}


# Optimiser


def _result(setup: Setup, block: int, correct: int = 9, revealed: int = 0) -> BlockResult:
    return BlockResult(
        setup=setup,
        block=block,
        trials=10,
        correct=correct,
        revealed=revealed,
        log_time_mean=1.4,
        log_time_sd=0.4,
        visible_detail=1.0 if setup.style is MaskStyle.NONE else 1.0 - 0.9 * setup.strength,
    )


def test_revealed_photos_count_as_full_exposure() -> None:
    setup = Setup(style=MaskStyle.BLUR, strength=0.5)
    assert _result(setup, 1).exposure == pytest.approx(0.55)
    assert _result(setup, 1, revealed=10).exposure == 1.0
    assert _result(setup, 1, revealed=4).exposure == pytest.approx(0.55 * 0.6 + 0.4)
    assert _result(Setup(style=MaskStyle.NONE), 0).exposure == 1.0


def test_initial_setups_cover_all_styles_and_differ_between_people(demo_config: Path) -> None:
    space = StudyConfig.load(demo_config).session_1.space
    orders = [[s.style for s in initial_setups(space, 8, seed)] for seed in range(40)]
    assert all(Counter(order) == dict.fromkeys(space.styles, 2) for order in orders)
    assert initial_setups(space, 8, 3) == initial_setups(space, 8, 3)
    first = Counter(order[0] for order in orders)
    assert len(first) == 4 and max(first.values()) < 20


def test_interview_page_shows_every_style_and_needs_no_other_file(
    demo_config: Path, tmp_path: Path
) -> None:
    out = tmp_path / "probes.html"
    probes(data=demo_config.parent / "data", out=out, labels=demo_config.with_name("labels.yaml"))
    page = out.read_text(encoding="utf-8")
    assert all(page.count(f"<th>{style.value.capitalize()}</th>") == 4 for style in MASKED_STYLES)
    assert page.count("<img") == page.count("src='data:image/jpeg;base64,")
    assert "Display B" in page


def test_model_proposal_is_reproducible_and_failure_falls_back(
    demo_config: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    session = StudyConfig.load(demo_config).session_1
    history = [
        _result(setup, i + 1, correct=10 - round(5 * setup.strength))
        for i, setup in enumerate(initial_setups(session.space, session.initial, 5))
    ]
    first = propose(history, session, seed=5)
    assert first == propose(history, session, seed=5)
    assert first[1] == "model" and first[0] in session.space.setups()

    def fail(*_: Any) -> Setup:
        raise RuntimeError("matrix is singular")

    monkeypatch.setattr(optimise, "_model_based", fail)
    setup, phase = propose(history, session, seed=5)
    assert phase == "fallback" and setup in session.space.setups()


def test_group_model_finds_the_strongest_mask_within_the_tolerance(demo_config: Path) -> None:
    session = StudyConfig.load(demo_config).session_1
    rng = np.random.default_rng(0)
    data = {}
    for person in range(12):
        # Lines keep accuracy at all strengths; other styles lose it in proportion to strength.
        setups = initial_setups(session.space, 16, person)
        rows = [_result(Setup(style=MaskStyle.NONE), 0, correct=int(rng.binomial(10, 0.92)))]
        for i, setup in enumerate(setups, start=1):
            loss = 0.0 if setup.style is MaskStyle.LINES else 0.4 * setup.strength
            rows.append(_result(setup, i, correct=int(rng.binomial(10, 0.92 - loss))))
        data[f"P{person}"] = rows
    model = GroupModel(session.space, data)
    group = model.select(tolerance=0.08)
    assert group.within_tolerance
    assert group.chosen.setup.style is MaskStyle.LINES
    assert group.chosen.setup.strength >= 0.75
    assert group.chosen.accuracy >= group.required_accuracy
    assert group.chosen in group.pareto
    strict = model.select(tolerance=-0.5)
    assert not strict.within_tolerance
    assert strict.chosen.accuracy == max(e.accuracy for e in strict.pareto)


# Complete study


@pytest.fixture(scope="session")
def completed(demo_config: Path, tmp_path_factory: pytest.TempPathFactory) -> tuple[Site, Path]:
    site = Site(demo_config, tmp_path_factory.mktemp("instance"))
    first, second = simulate_study(site.engine, site.identity, participants=5, seed=0, parallel=5)
    assert first == {"wait": 5}
    assert second == {"finished": 5}
    out = tmp_path_factory.mktemp("export")
    export_study(site.engine, out)
    return site, out


def _table(path: Path, delimiter: str = ",") -> list[dict[str, str]]:
    with path.open(encoding="utf-8", newline="") as handle:
        return list(csv.DictReader(handle, delimiter=delimiter))


def test_exported_trials_follow_the_design(completed: tuple[Site, Path]) -> None:
    site, out = completed
    blocks = defaultdict(list)
    seen = defaultdict(list)
    for row in _table(out / "trials.csv"):
        blocks[row["code"], row["session"], int(row["block"])].append(row)
        seen[row["code"]].append(row["item_id"])
    assert all(len(items) == len(set(items)) for items in seen.values())
    for (_, _, block), rows in blocks.items():
        plan = site.engine.config.practice if block == 100 else site.engine.config.session_1.block
        assert len(rows) == plan.trials
        assert sum(int(r["advice_correct"]) for r in rows) == plan.trials - plan.errors
        assert sum(int(r["target"]) for r in rows) == plan.trials // 2
        for r in rows:
            assert int(r["correct"]) == int(r["flagged"] == r["target"])
            assert (r["advised_flag"] == r["target"]) == (r["advice_correct"] == "1")


def test_export_separates_identifying_answers_and_dates(completed: tuple[Site, Path]) -> None:
    _, out = completed
    assert {(r["step"], r["item"]) for r in _table(out / "answers_private.csv")} == {
        ("about", "age"),
        ("closing", "comment"),
    }
    assert {r["step"][:5] for r in _table(out / "answers.csv")} == {"trust"}
    for row in _table(out / "participants.csv"):
        assert (row["complete_1"], row["complete_2"]) == ("1", "1")
        assert float(row["minutes_1"]) >= 0
    for table in out.glob("*.csv"):
        text = table.read_text(encoding="utf-8")
        assert "@" not in text
        assert not re.search(r"20\d\d-\d\d-\d\d", text)


def test_conditions_are_counterbalanced_and_use_the_frozen_setups(
    completed: tuple[Site, Path],
) -> None:
    site, out = completed
    orders = defaultdict(dict)
    chosen = {r["code"]: r for r in _table(out / "setups.csv") if r["chosen"] == "1"}
    for row in _table(out / "trials.csv"):
        if row["session"] == "2" and row["block"] != "100":
            orders[row["code"]][int(row["block"])] = row["condition"]
            if row["condition"] in ("group", "personal"):
                frozen = chosen["group" if row["condition"] == "group" else row["code"]]
                assert (row["style"], row["strength"]) == (frozen["style"], frozen["strength"])
    found = [tuple(order[b] for b in range(4)) for order in orders.values()]
    allowed = {tuple(CONDITIONS[i] for i in row) for row in WILLIAMS_SQUARE}
    assert set(found) == allowed  # five people cover all four orders
    with pytest.raises(SafeError, match="already frozen"):
        site.engine.freeze()


def test_williams_square_balances_position_and_succession() -> None:
    assert all(sorted(column) == [0, 1, 2, 3] for column in zip(*WILLIAMS_SQUARE, strict=True))
    pairs = [(row[i], row[i + 1]) for row in WILLIAMS_SQUARE for i in range(3)]
    assert len(set(pairs)) == 12


def test_optimisation_log_and_payments(completed: tuple[Site, Path]) -> None:
    site, out = completed
    log = _table(out / "optimisation.csv", delimiter=";")
    assert Counter(row["Phase"] for row in log) == {"sampling": 20, "optimization": 5}
    volumes = defaultdict(list)
    for row in log:
        volumes[row["UserID"]].append(float(row["Hypervolume"]))
    assert all(v == sorted(v) for v in volumes.values())
    rows = payment_rows(site.engine, site.identity)
    plan = site.engine.config.payment
    assert len(rows) == 5
    assert all(plan.session_1 + plan.session_2 < r["due"] <= plan.highest for r in rows)


def test_study_shows_the_silhouettes_that_the_scale_was_measured_with(
    demo_config: Path, tmp_path: Path
) -> None:
    data = shutil.copytree(demo_config.parent, tmp_path / "study") / "data"
    setup = Setup(style=MaskStyle.SILHOUETTE, strength=0.0)

    def contrast() -> float:
        engine = open_engine(data.parent / demo_config.name, tmp_path)
        photo = np.frombuffer(engine._jpeg(engine.examples[0], setup), dtype=np.uint8)
        return float(cv2.imdecode(photo, cv2.IMREAD_COLOR).std(axis=(0, 1)).max())

    assert contrast() > 5
    (data / "segments").mkdir()
    one_area = cv2.imencode(".png", np.ones((384, 512), dtype=np.uint8))[1].tobytes()
    for item in read_items(data / "items.jsonl"):
        (data / "segments" / f"{item.item_id}.png").write_bytes(one_area)
    source = {"model": "test", "objects": ""}
    (data / "segments" / "source.json").write_text(json.dumps(source), encoding="utf-8")
    with pytest.raises(SafeError, match="other silhouettes"):
        contrast()
    demo_scale().model_copy(update={"segments": source}).save(data / "mask_scale.json")
    assert contrast() < 1


def test_people_can_choose_their_personal_setup(demo_config: Path, tmp_path: Path) -> None:
    folder = shutil.copytree(demo_config.parent, tmp_path / "study")
    path = folder / "choice.yaml"
    changes = {
        "extends": demo_config.name,
        "session_2": {"personal": "choice", "match_exposure": True},
    }
    path.write_text(yaml.safe_dump(changes), encoding="utf-8")
    scale_file = folder / "data" / "mask_scale.json"
    scale = json.loads(scale_file.read_text(encoding="utf-8"))
    scale["reachable"]["blur"] = [0.0, 0.8]
    scale_file.write_text(json.dumps(scale), encoding="utf-8")
    site = Site(path, tmp_path)
    assert max(s.strength for s in site.engine.config.session_1.space.setups()) <= 0.8
    assert simulate_study(site.engine, site.identity, 2, seed=0)[1] == {"finished": 2}
    options = site.engine.options()
    assert len({setup.style for setup in options}) == len(options) >= 1
    choices = site.engine.store.all("SELECT code, value FROM answers WHERE step = 'choice'")
    assert len(choices) == 2
    for row in choices:
        blocks = site.engine.store.all(
            "SELECT setup FROM blocks WHERE code = ? AND condition = 'personal'", row["code"]
        )
        chosen = {Setup.model_validate_json(block["setup"]) for block in blocks}
        assert chosen == {options[int(row["value"])]}
    assert site.engine.example(0, 1)[:2] == b"\xff\xd8"

    frozen = {
        row["name"]: Selection.model_validate_json(row["selection"]).chosen
        for row in site.engine.store.all("SELECT name, selection FROM frozen")
    }
    standard = site.engine.config.session_2.standard
    assert frozen["standard"].setup.same_view(standard)
    assert not any(s.same_view(standard) for s in (frozen["group"].setup, *options))
    assert frozen["standard"].setup.reveal_cost == frozen["group"].setup.reveal_cost
    assert abs(frozen["standard"].exposure - frozen["group"].exposure) < 0.2
    used = site.engine.store.all("SELECT setup FROM blocks WHERE condition = 'standard'")
    assert {Setup.model_validate_json(r["setup"]) for r in used} == {frozen["standard"].setup}
    with pytest.raises(SafeError, match="does not exist"):
        site.engine.example(len(options), 0)

    variant = folder / "variant.yaml"
    variant.write_text(f"extends: {path.name}\nname: variant\n", encoding="utf-8")
    assert StudyConfig.load(variant).session_2.personal == "choice"
    changes["session_1"] = {"space": {"styles": ["blur"], "show_uncertainty": [False]}}
    path.write_text(yaml.safe_dump(changes), encoding="utf-8")
    with pytest.raises(SafeError, match="match_exposure needs"):
        StudyConfig.load(variant)
    path.write_text(f"extends: {variant.name}\n", encoding="utf-8")
    with pytest.raises(SafeError, match="extend each other"):
        StudyConfig.load(variant)


def test_feedback_loop_uses_the_observed_review_rates(
    completed: tuple[Site, Path], tmp_path: Path
) -> None:
    table = completed[1] / "trials.csv"
    rates = observed_rates(table)
    assert next(iter(rates)) == "perfect"
    assert set(rates) == {"perfect", *CONDITIONS}
    wrong = [
        int(row["correct"])
        for row in _table(table)
        if (row["session"], row["condition"], row["advice_correct"]) == ("2", "standard", "0")
    ]
    assert rates["standard"].advice_wrong == pytest.approx(np.mean(wrong))
    empty = tmp_path / "trials.csv"
    empty.write_text(table.read_text(encoding="utf-8").splitlines()[0] + "\n", encoding="utf-8")
    with pytest.raises(SafeError, match="right and with wrong advice"):
        observed_rates(empty)


def test_withdrawal_deletes_all_responses(demo_config: Path, tmp_path: Path) -> None:
    site = Site(demo_config, tmp_path)
    client, _ = _start(site)
    code = site.identity.withdraw("ann@example.org")
    site.engine.store.delete(code)
    for table in ("participants", "blocks", "trials", "steps", "answers"):
        assert not site.engine.store.all(f"SELECT 1 FROM {table}")
    assert client.get("/api/screen").status_code == 401


def test_reminders_list_people_between_the_sessions(site: Site) -> None:
    _start(site)
    assert waiting_rows(site.engine, site.identity) == []
    code = site.identity.all("SELECT code FROM people")[0]["code"]
    site.engine.store.finish_step(code, "end_1")
    [row] = waiting_rows(site.engine, site.identity)
    assert row["email"] == "ann@example.org"
    assert row["first_day"] <= row["last_day"]


def test_session_2_opens_only_inside_its_window(
    demo_config: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    config = StudyConfig.load(demo_config)
    session_2 = config.session_2.model_copy(update={"earliest_day": 6, "latest_day": 12})
    site = Site(demo_config, tmp_path)
    engine = site.engine
    engine.config = config.model_copy(update={"session_2": session_2})
    code = "P1"
    engine.store.participant(code)
    for step in engine.schedule:
        if step.session == 1 and step.kind != "block":
            engine.store.finish_step(code, step.name)
    monkeypatch.setattr(
        Engine, "current", lambda self, c: next(s for s in self.schedule if s.session == 2)
    )
    real_now = __import__("zesb.review.store", fromlist=["now"]).now

    def screen_after(days: float) -> str:
        monkeypatch.setattr("zesb.review.engine.now", lambda: real_now() + timedelta(days=days))
        return str(engine.screen(code)["step"])

    assert screen_after(7) == "wait"  # the setups are not frozen yet
    engine.store.freeze({"group": "{}"})
    assert [screen_after(d) for d in (5, 7, 13)] == ["wait", "intro_2", "expired"]
    engine.pilot = True
    assert screen_after(0.1) == "intro_2"
