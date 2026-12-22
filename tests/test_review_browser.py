"""One person walks through the first steps of the study in a real browser."""

from __future__ import annotations

import os
import threading
import time
from collections.abc import Iterator
from pathlib import Path

import pytest

pytest.importorskip("botorch")
uvicorn = pytest.importorskip("uvicorn")
sync_api = pytest.importorskip("playwright.sync_api")

from zesb.review.demo import create_demo
from zesb.review.engine import Engine, open_engine
from zesb.review.server import create_app
from zesb.review.store import IdentityStore

pytestmark = pytest.mark.browser


@pytest.fixture
def running(tmp_path: Path) -> Iterator[tuple[str, Engine, dict[str, str]]]:
    engine = open_engine(create_demo(tmp_path / "demo", per_label=80), tmp_path / "instance")
    codes: dict[str, str] = {}
    identity = IdentityStore(tmp_path / "instance" / "identity.sqlite")
    app = create_app(engine, identity, codes.__setitem__, secure_cookie=False)
    server = uvicorn.Server(uvicorn.Config(app, port=0, log_level="warning"))
    thread = threading.Thread(target=server.run, daemon=True)
    thread.start()
    while not server.started:
        time.sleep(0.05)
    port = server.servers[0].sockets[0].getsockname()[1]
    yield f"http://127.0.0.1:{port}", engine, codes
    server.should_exit = True
    thread.join(timeout=10)


def test_person_logs_in_reveals_a_photo_and_reaches_the_main_blocks(
    running: tuple[str, Engine, dict[str, str]],
) -> None:
    url, engine, codes = running
    with sync_api.sync_playwright() as playwright:
        browser = playwright.chromium.launch(
            executable_path=os.environ.get("ZESB_CHROME"), args=["--no-sandbox"]
        )
        page = browser.new_page(viewport={"width": 1280, "height": 800})
        errors: list[str] = []
        page.on("pageerror", lambda error: errors.append(str(error)))
        page.goto(url)
        page.fill("input[name=email]", "ann@example.org")
        page.click("text=Send code")
        page.wait_for_selector("input[name=code]")
        page.fill("input[name=code]", codes["ann@example.org"])
        page.click("text=Log in")
        page.check("input[name=agree]")
        page.click("input[type=submit]")
        page.click("text=Continue")
        page.click("text=Start")

        lost: list[bool] = []

        def lose_first_request(route: sync_api.Route) -> None:
            if lost:
                route.continue_()
            else:
                lost.append(True)
                route.abort()

        page.route("**/api/answer", lose_first_request)
        for number in range(1, 5):
            page.wait_for_selector(f"text=Photo {number} of 4")
            page.wait_for_selector("button.flag:enabled")  # the photo is visible
            masked = page.get_attribute(".photo img", "src")
            if number == 1:
                page.keyboard.press("r")
                page.wait_for_function(
                    "old => document.querySelector('.photo img').src !== old", arg=masked
                )
            page.click("button.flag" if number % 2 else "button.clear")
            if number == 1:
                page.wait_for_selector("#offline:visible")
            page.click("text=Next photo")
            assert page.locator("#offline").is_hidden()
        page.wait_for_selector("text=You see the original photos.")
        browser.close()

    assert errors == []
    rows = engine.store.all("SELECT * FROM trials WHERE answered_at IS NOT NULL ORDER BY trial")
    assert [bool(row["flagged"]) for row in rows] == [True, False, True, False]
    assert [row["revealed_at"] is not None for row in rows] == [True, False, False, False]
    assert 0 < rows[0]["reveal_time_ms"] < rows[0]["time_ms"]
