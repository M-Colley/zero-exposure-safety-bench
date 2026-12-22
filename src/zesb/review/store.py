"""SQLite storage. Study data and personal data live in two separate files.

``study.sqlite`` holds participant codes and responses. ``identity.sqlite`` holds e-mail
addresses, consent and payment, and is the only place that links an address to a code.
"""

from __future__ import annotations

import hashlib
import json
import secrets
import sqlite3
import threading
from collections import Counter
from collections.abc import Iterator, Sequence
from contextlib import contextmanager
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any

from zesb.schemas import SafeError

CODE_VALID = timedelta(minutes=20)
CODE_INTERVAL = timedelta(seconds=30)
CODES_PER_MINUTE = 30
MAX_ATTEMPTS = 5
LOGIN_VALID = timedelta(hours=12)
INVITATION_VALID = timedelta(days=60)
PLACE_RESERVED = timedelta(hours=3)

STUDY_SCHEMA = """
CREATE TABLE IF NOT EXISTS participants(
    code TEXT PRIMARY KEY, number INTEGER UNIQUE NOT NULL, pilot INTEGER NOT NULL,
    created TEXT NOT NULL, device TEXT, test_order INTEGER UNIQUE);
CREATE TABLE IF NOT EXISTS steps(
    code TEXT NOT NULL REFERENCES participants(code), step TEXT NOT NULL, finished TEXT NOT NULL,
    PRIMARY KEY(code, step));
CREATE TABLE IF NOT EXISTS blocks(
    code TEXT NOT NULL REFERENCES participants(code), session INTEGER NOT NULL,
    block INTEGER NOT NULL, phase TEXT NOT NULL, condition TEXT NOT NULL, setup TEXT NOT NULL,
    visible_detail REAL NOT NULL, started TEXT NOT NULL, finished TEXT,
    served INTEGER NOT NULL DEFAULT 0,
    PRIMARY KEY(code, session, block));
CREATE TABLE IF NOT EXISTS trials(
    token TEXT PRIMARY KEY, code TEXT NOT NULL, session INTEGER NOT NULL, block INTEGER NOT NULL,
    trial INTEGER NOT NULL, item_id TEXT NOT NULL, source TEXT NOT NULL, label TEXT NOT NULL,
    target INTEGER NOT NULL, advised_label TEXT NOT NULL, advised_flag INTEGER NOT NULL,
    advice_correct INTEGER NOT NULL, uncertain INTEGER NOT NULL, set_size INTEGER NOT NULL,
    flagged INTEGER, correct INTEGER, points INTEGER, time_ms REAL, shown_at TEXT,
    revealed_at TEXT, reveal_time_ms REAL, answered_at TEXT, hidden_ms REAL,
    UNIQUE(code, session, block, trial),
    FOREIGN KEY(code, session, block) REFERENCES blocks(code, session, block));
CREATE INDEX IF NOT EXISTS trials_item ON trials(item_id);
CREATE TABLE IF NOT EXISTS answers(
    code TEXT NOT NULL REFERENCES participants(code), step TEXT NOT NULL, item TEXT NOT NULL,
    value TEXT, PRIMARY KEY(code, step, item));
CREATE TABLE IF NOT EXISTS frozen(
    name TEXT PRIMARY KEY, selection TEXT NOT NULL, created TEXT NOT NULL);
"""

IDENTITY_SCHEMA = """
CREATE TABLE IF NOT EXISTS people(
    email TEXT PRIMARY KEY, code TEXT UNIQUE NOT NULL, created TEXT NOT NULL,
    consent TEXT, consent_version TEXT, withdrawn TEXT);
CREATE TABLE IF NOT EXISTS login_codes(
    email TEXT PRIMARY KEY, digest TEXT NOT NULL, issued TEXT NOT NULL,
    attempts INTEGER NOT NULL);
CREATE TABLE IF NOT EXISTS logins(
    digest TEXT PRIMARY KEY, code TEXT NOT NULL, expires TEXT NOT NULL);
"""


def now() -> datetime:
    """Current time in UTC."""
    return datetime.now(UTC)


def _digest(text: str) -> str:
    return hashlib.sha256(text.encode()).hexdigest()


class Database:
    """One SQLite file with a connection per thread and explicit write transactions."""

    def __init__(self, path: Path, schema: str) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        self.path = path
        self._local = threading.local()
        with self.write() as db:
            db.executescript(schema)

    @property
    def connection(self) -> sqlite3.Connection:
        """Connection of the calling thread."""
        found: sqlite3.Connection | None = getattr(self._local, "connection", None)
        if found is None:
            found = sqlite3.connect(self.path, timeout=30.0, isolation_level=None)
            found.row_factory = sqlite3.Row
            found.execute("PRAGMA journal_mode=WAL")
            found.execute("PRAGMA synchronous=FULL")
            found.execute("PRAGMA foreign_keys=ON")
            self._local.connection = found
        return found

    @contextmanager
    def write(self) -> Iterator[sqlite3.Connection]:
        """Transaction that holds the write lock from the start, so checks and writes agree."""
        db = self.connection
        db.execute("BEGIN IMMEDIATE")
        try:
            yield db
        except BaseException:
            db.rollback()
            raise
        else:
            if db.in_transaction:
                db.commit()

    def all(self, query: str, *values: Any) -> list[sqlite3.Row]:
        """All rows of a query."""
        return self.connection.execute(query, values).fetchall()

    def one(self, query: str, *values: Any) -> sqlite3.Row | None:
        """First row of a query."""
        row: sqlite3.Row | None = self.connection.execute(query, values).fetchone()
        return row


class IdentityStore(Database):
    """Addresses, login codes, consent and the link to participant codes."""

    def __init__(self, path: Path) -> None:
        super().__init__(path, IDENTITY_SCHEMA)

    def knows(self, email: str) -> bool:
        """Whether this address has logged in."""
        return self.one("SELECT 1 FROM people WHERE email = ?", email) is not None

    def issue_code(self, email: str) -> str | None:
        """New six-digit login code, or None when the last one was issued seconds ago."""
        code = f"{secrets.randbelow(10**6):06d}"
        with self.write() as db:
            row = db.execute("SELECT issued FROM login_codes WHERE email = ?", (email,)).fetchone()
            if row is not None and row["issued"] > (now() - CODE_INTERVAL).isoformat():
                return None
            recent = db.execute(
                "SELECT COUNT(*) AS n FROM login_codes WHERE issued > ?",
                ((now() - timedelta(minutes=1)).isoformat(),),
            ).fetchone()
            if recent["n"] >= CODES_PER_MINUTE:
                raise SafeError("Too many people log in right now. Please try again in a minute.")
            db.execute(
                "INSERT OR REPLACE INTO login_codes VALUES (?, ?, ?, 0)",
                (email, _digest(email + code), now().isoformat()),
            )
        return code

    def redeem(self, email: str, code: str) -> str | None:
        """Login token for a correct, unexpired code. Registers the person at first login."""
        with self.write() as db:
            row = db.execute("SELECT * FROM login_codes WHERE email = ?", (email,)).fetchone()
            oldest = (now() - CODE_VALID).isoformat()
            if row is None or row["issued"] < oldest or row["attempts"] >= MAX_ATTEMPTS:
                return None
            if not secrets.compare_digest(row["digest"], _digest(email + code)):
                db.execute(
                    "UPDATE login_codes SET attempts = attempts + 1 WHERE email = ?", (email,)
                )
                return None
            db.execute("DELETE FROM login_codes WHERE email = ?", (email,))
            db.execute(
                "INSERT OR IGNORE INTO people(email, code, created) VALUES (?, ?, ?)",
                (email, "P" + secrets.token_hex(4), now().isoformat()),
            )
            person = db.execute("SELECT code FROM people WHERE email = ?", (email,)).fetchone()
            db.execute("DELETE FROM logins WHERE expires < ?", (now().isoformat(),))
            return self._login(db, person["code"], LOGIN_VALID)

    def invite(self, count: int) -> list[str]:
        """Login tokens for people who take part without giving an address."""
        with self.write() as db:
            codes = ["P" + secrets.token_hex(4) for _ in range(count)]
            db.executemany(
                "INSERT INTO people(email, code, created) VALUES (?, ?, ?)",
                [(f"invitation {code}", code, now().isoformat()) for code in codes],
            )
            return [self._login(db, code, INVITATION_VALID) for code in codes]

    @staticmethod
    def _login(db: sqlite3.Connection, code: str, valid: timedelta) -> str:
        token = secrets.token_urlsafe(32)
        expires = (now() + valid).isoformat()
        db.execute("INSERT INTO logins VALUES (?, ?, ?)", (_digest(token), code, expires))
        return token

    def who(self, token: str | None) -> str | None:
        """Participant code of a login token."""
        if not token:
            return None
        row = self.one(
            "SELECT code FROM logins WHERE digest = ? AND expires > ?",
            _digest(token),
            now().isoformat(),
        )
        return str(row["code"]) if row else None

    def consent(self, code: str, version: str) -> None:
        """Record consent once."""
        with self.write() as db:
            db.execute(
                "UPDATE people SET consent = ?, consent_version = ? "
                "WHERE code = ? AND consent IS NULL",
                (now().isoformat(), version, code),
            )

    def has_consented(self, code: str) -> bool:
        """Whether the person consented and has not withdrawn."""
        row = self.one("SELECT consent, withdrawn FROM people WHERE code = ?", code)
        return row is not None and row["consent"] is not None and row["withdrawn"] is None

    def withdraw(self, email: str) -> str:
        """Mark a person as withdrawn and return the code whose data must be deleted."""
        with self.write() as db:
            row = db.execute("SELECT code FROM people WHERE email = ?", (email,)).fetchone()
            if row is None:
                raise SafeError("This address is not registered")
            db.execute(
                "UPDATE people SET withdrawn = ? WHERE email = ?", (now().isoformat(), email)
            )
            db.execute("DELETE FROM logins WHERE code = ?", (row["code"],))
        return str(row["code"])


class StudyStore(Database):
    """Pseudonymous study data."""

    def __init__(self, path: Path) -> None:
        super().__init__(path, STUDY_SCHEMA)

    def participant(self, code: str, pilot: bool = False) -> sqlite3.Row:
        """Participant record; created with the next running number at first use."""
        row = self.one("SELECT * FROM participants WHERE code = ?", code)
        if row is None:
            with self.write() as db:
                db.execute(
                    "INSERT OR IGNORE INTO participants(code, number, pilot, created) VALUES "
                    "(?, (SELECT COALESCE(MAX(number), -1) + 1 FROM participants), ?, ?)",
                    (code, int(pilot), now().isoformat()),
                )
            row = self.one("SELECT * FROM participants WHERE code = ?", code)
        assert row is not None
        return row

    def places_taken(self) -> int:
        """People who finished session 1 or started it so recently that they may still finish."""
        row = self.one(
            "SELECT COUNT(DISTINCT code) AS n FROM steps "
            "WHERE step = 'end_1' OR (step = 'consent' AND finished > ?)",
            (now() - PLACE_RESERVED).isoformat(),
        )
        assert row is not None
        return int(row["n"])

    def test_order(self, code: str) -> int:
        """Running number of the participant among those who started session 2.

        Counting starters keeps the condition orders balanced when people drop out earlier.
        """
        with self.write() as db:
            db.execute(
                "UPDATE participants SET test_order = "
                "(SELECT COALESCE(MAX(test_order), -1) + 1 FROM participants) "
                "WHERE code = ? AND test_order IS NULL",
                (code,),
            )
        row = self.one("SELECT test_order FROM participants WHERE code = ?", code)
        assert row is not None
        return int(row["test_order"])

    def finish_step(self, code: str, step: str, answers: dict[str, Any] | None = None) -> None:
        """Complete a step and store its answers. Repeated submissions change nothing."""
        with self.write() as db:
            done = db.execute(
                "INSERT OR IGNORE INTO steps VALUES (?, ?, ?)", (code, step, now().isoformat())
            )
            if done.rowcount and answers:
                db.executemany(
                    "INSERT INTO answers VALUES (?, ?, ?, ?)",
                    [(code, step, item, json.dumps(value)) for item, value in answers.items()],
                )

    def finished_steps(self, code: str) -> dict[str, str]:
        """Completed steps with their completion times."""
        rows = self.all("SELECT step, finished FROM steps WHERE code = ?", code)
        return {row["step"]: row["finished"] for row in rows}

    def item_usage(self) -> Counter[str]:
        """How often each item has been shown to anyone."""
        rows = self.all("SELECT item_id, COUNT(*) AS n FROM trials GROUP BY item_id")
        return Counter({row["item_id"]: row["n"] for row in rows})

    def items_seen(self, code: str) -> set[str]:
        """Items this participant has already been assigned."""
        return {row["item_id"] for row in self.all("SELECT item_id FROM trials WHERE code=?", code)}

    def add_block(self, block: dict[str, Any], trials: Sequence[dict[str, Any]]) -> None:
        """Insert a block with its trials."""
        with self.write() as db:
            for table, rows in (("blocks", [block]), ("trials", trials)):
                columns = list(rows[0])
                marks = ", ".join("?" * len(columns))
                db.executemany(
                    f"INSERT INTO {table}({', '.join(columns)}) VALUES ({marks})",
                    [tuple(row[column] for column in columns) for row in rows],
                )

    def reveal(self, token: str, time_ms: float) -> None:
        """Record the first request to see the original photo."""
        with self.write() as db:
            db.execute(
                "UPDATE trials SET revealed_at = ?, reveal_time_ms = ? "
                "WHERE token = ? AND revealed_at IS NULL AND answered_at IS NULL",
                (now().isoformat(), time_ms, token),
            )

    def answer(
        self,
        token: str,
        flagged: bool,
        correct: bool,
        points: int,
        time_ms: float,
        hidden_ms: float,
    ) -> bool:
        """Store a decision once. Returns False when the trial was already answered."""
        with self.write() as db:
            stored = db.execute(
                "UPDATE trials SET flagged = ?, correct = ?, points = ?, time_ms = ?, "
                "hidden_ms = ?, answered_at = ? WHERE token = ? AND answered_at IS NULL",
                (flagged, correct, points, time_ms, hidden_ms, now().isoformat(), token),
            )
            db.execute(
                "UPDATE blocks SET finished = ? WHERE finished IS NULL AND (code, session, block) "
                "= (SELECT code, session, block FROM trials WHERE token = ?) AND NOT EXISTS "
                "(SELECT 1 FROM trials t WHERE t.code = blocks.code AND "
                "t.session = blocks.session AND t.block = blocks.block AND t.answered_at IS NULL)",
                (now().isoformat(), token),
            )
        return stored.rowcount == 1

    def freeze(self, selections: dict[str, str]) -> None:
        """Store the setups for session 2. They cannot be changed afterwards."""
        with self.write() as db:
            if db.execute("SELECT 1 FROM frozen LIMIT 1").fetchone():
                raise SafeError("The setups for session 2 are already frozen")
            db.executemany(
                "INSERT INTO frozen VALUES (?, ?, ?)",
                [(name, text, now().isoformat()) for name, text in selections.items()],
            )

    def delete(self, code: str) -> None:
        """Delete all data of a withdrawn participant."""
        with self.write() as db:
            for table in ("trials", "blocks", "answers", "steps", "frozen", "participants"):
                key = "name" if table == "frozen" else "code"
                db.execute(f"DELETE FROM {table} WHERE {key} = ?", (code,))
