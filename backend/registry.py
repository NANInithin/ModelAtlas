"""Per-account registry of compiled specs: save a model once, reuse it later.

Every signed-in account has its own registry, kept in the accounts database
(see auth.py) next to the sessions.  An entry is one validated ArchitectureSpec
plus the few fields the listing shows; entries are scoped by email, so one
account never sees another's models.

Saving the same model twice replaces the entry it already has, so a registry
holds one entry per model.  A spec carries no key material: byok.py keeps a
visitor's key out of every spec, and nothing here stores one.
"""

from __future__ import annotations

import secrets
import sqlite3
from contextlib import contextmanager
from datetime import datetime, timezone
from typing import Iterator, Optional

from . import config as settings
from .schemas import ArchitectureSpec, RegistryEntry

#: Entries one account may keep; saving beyond that drops its oldest entry.
MAX_ENTRIES = 200
#: Largest spec (UTF-8 bytes of its JSON) the registry accepts.
MAX_SPEC_BYTES = 4_000_000

_SCHEMA = """
CREATE TABLE IF NOT EXISTS registry (
    id TEXT NOT NULL,
    email TEXT NOT NULL,
    source_key TEXT NOT NULL,
    model_name TEXT NOT NULL,
    source_type TEXT NOT NULL,
    model_id TEXT,
    url TEXT,
    total_params INTEGER NOT NULL,
    active_params INTEGER NOT NULL,
    num_layers INTEGER NOT NULL,
    generator TEXT NOT NULL,
    spec TEXT NOT NULL,
    saved_at INTEGER NOT NULL,
    PRIMARY KEY (email, id)
);
CREATE UNIQUE INDEX IF NOT EXISTS registry_source ON registry (email, source_key);
"""

_COLUMNS = (
    "id, model_name, source_type, model_id, url, total_params, active_params, num_layers, generator, saved_at"
)


class SpecTooLargeError(ValueError):
    """The spec does not fit in a registry entry."""


class RegistryBusyError(RuntimeError):
    """The registry could not be written (a lost race, or a locked database)."""


@contextmanager
def _database() -> Iterator[Optional[sqlite3.Connection]]:
    """Connection to the accounts database, or None when no account exists yet."""

    path = settings.accounts_database()
    if not path.is_file():
        yield None
        return
    db = sqlite3.connect(path)
    try:
        db.executescript(_SCHEMA)
        yield db
    finally:
        db.close()


def _source_key(spec: ArchitectureSpec) -> str:
    """What makes two specs the same model: its Hugging Face id, else its URL, else its name."""

    return (spec.source.model_id or spec.source.url or spec.model_name).strip().casefold()


def _timestamp(seconds: int) -> str:
    return datetime.fromtimestamp(seconds, timezone.utc).isoformat(timespec="seconds")


def _entry(row: tuple) -> RegistryEntry:
    return RegistryEntry(
        id=row[0],
        model_name=row[1],
        source_type=row[2],
        model_id=row[3],
        url=row[4],
        total_params=row[5],
        active_params=row[6],
        num_layers=row[7],
        generator=row[8],
        saved_at=_timestamp(row[9]),
    )


def list_entries(email: str) -> list[RegistryEntry]:
    """The account's models, most recently saved first."""

    with _database() as db:
        if db is None:
            return []
        rows = db.execute(
            f"SELECT {_COLUMNS} FROM registry WHERE email = ? ORDER BY saved_at DESC, rowid DESC", (email,)
        ).fetchall()
    return [_entry(row) for row in rows]


_UPDATE = """UPDATE registry SET model_name = ?, source_type = ?, model_id = ?, url = ?,
    total_params = ?, active_params = ?, num_layers = ?, generator = ?, spec = ?, saved_at = ?
    WHERE email = ? AND id = ?"""

_INSERT = """INSERT INTO registry (email, id, source_key, model_name, source_type, model_id, url,
    total_params, active_params, num_layers, generator, spec, saved_at)
    VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)"""


def save(email: str, spec: ArchitectureSpec) -> RegistryEntry:
    """Keep a spec in the account's registry, replacing the entry of the same model."""

    stored = spec.model_copy(update={"cache_hit": False})
    payload = stored.model_dump_json()
    if len(payload.encode("utf-8")) > MAX_SPEC_BYTES:
        raise SpecTooLargeError(f"This model is larger than {MAX_SPEC_BYTES // 1_000_000} MB and was not saved.")
    key = _source_key(stored)
    now = int(datetime.now(timezone.utc).timestamp())
    summary = (
        stored.model_name,
        stored.source_type,
        stored.source.model_id,
        stored.source.url,
        stored.metrics.total_params,
        stored.metrics.active_params,
        stored.metrics.num_layers,
        stored.generator,
    )
    with _database() as db:
        if db is None:
            raise RegistryBusyError("There is no account database to save into.")
        for _ in range(5):
            try:
                with db:
                    row = db.execute(
                        "SELECT id FROM registry WHERE email = ? AND source_key = ?", (email, key)
                    ).fetchone()
                    if row is not None:
                        entry_id = row[0]
                        db.execute(_UPDATE, (*summary, payload, now, email, entry_id))
                    else:
                        count = db.execute("SELECT COUNT(*) FROM registry WHERE email = ?", (email,)).fetchone()[0]
                        if count >= MAX_ENTRIES:
                            db.execute(
                                "DELETE FROM registry WHERE email = ? AND id ="
                                " (SELECT id FROM registry WHERE email = ? ORDER BY saved_at, rowid LIMIT 1)",
                                (email, email),
                            )
                        entry_id = secrets.token_hex(6)
                        db.execute(_INSERT, (email, entry_id, key, *summary, payload, now))
                return _entry((entry_id, *summary, now))
            except sqlite3.IntegrityError:
                # Another save of the same model won the race: look it up again.
                continue
            except sqlite3.OperationalError as exc:
                raise RegistryBusyError("The registry is busy. Try again in a moment.") from exc
    raise RegistryBusyError("The registry is busy. Try again in a moment.")


def load(email: str, entry_id: str) -> Optional[str]:
    """The stored JSON of one of the account's models, or None when it has no such entry."""

    with _database() as db:
        if db is None:
            return None
        row = db.execute("SELECT spec FROM registry WHERE email = ? AND id = ?", (email, entry_id)).fetchone()
    return row[0] if row is not None else None


def delete(email: str, entry_id: str) -> bool:
    """Remove one of the account's models; False when it has no such entry."""

    with _database() as db:
        if db is None:
            return False
        with db:
            removed = db.execute("DELETE FROM registry WHERE email = ? AND id = ?", (email, entry_id)).rowcount
    return removed > 0
