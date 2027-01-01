"""Local store for personal memories: preferences, facts and decisions about the user.

A memory is a short model-written summary plus the user's own words that support it
(its sources). Mutations run in one BEGIN IMMEDIATE transaction, so the content, its
sources, its revision history and the search index change together or not at all.
Forgetting erases the text, scope, key, sensitivity, effective and expiry dates, sources
and history. The row keeps its id, kind, revision, creation and update (forget) times and
'forgotten' status, so later calls can say "forgotten" instead of "not found".
Memory text is never logged, only ids.
"""

import builtins
import logging
import re
from collections.abc import Iterator, Sequence
from contextlib import contextmanager
from dataclasses import dataclass
from datetime import UTC, datetime
from sqlite3 import Connection, IntegrityError, Row

from ..storage import connect_with

log = logging.getLogger(__name__)

KINDS = ("preference", "fact", "decision")
ORIGINS = ("voice", "dashboard")

MEMORY_SCHEMA = """
CREATE TABLE IF NOT EXISTS memories (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    kind TEXT NOT NULL CHECK (kind IN ('preference', 'fact', 'decision')),
    summary TEXT NOT NULL,          -- '' once forgotten
    scope TEXT NOT NULL DEFAULT 'global',
    key TEXT,                       -- optional structured name, e.g. a brief field
    sensitive INTEGER NOT NULL DEFAULT 0,
    status TEXT NOT NULL DEFAULT 'active' CHECK (status IN ('active', 'forgotten')),
    revision INTEGER NOT NULL DEFAULT 1,
    created_at TEXT NOT NULL,       -- UTC, fixed width, so text order is time order
    updated_at TEXT NOT NULL,
    effective_at TEXT,
    expires_at TEXT
);
CREATE UNIQUE INDEX IF NOT EXISTS memories_active_key
    ON memories(key) WHERE key IS NOT NULL AND status = 'active';

CREATE TABLE IF NOT EXISTS memory_sources (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    memory_id INTEGER NOT NULL REFERENCES memories(id),
    origin TEXT NOT NULL CHECK (origin IN ('voice', 'dashboard')),
    excerpt TEXT NOT NULL,          -- the user's own turns, supplied by the caller
    observed_at TEXT NOT NULL,
    superseded INTEGER NOT NULL DEFAULT 0  -- 1 once a correction replaced what it supported
);
CREATE INDEX IF NOT EXISTS memory_sources_memory ON memory_sources(memory_id);

-- One row per summary change: the summary that was replaced, and the revision that replaced it.
CREATE TABLE IF NOT EXISTS memory_revisions (
    memory_id INTEGER NOT NULL REFERENCES memories(id),
    revision INTEGER NOT NULL,
    prior_summary TEXT NOT NULL,
    changed_at TEXT NOT NULL,
    change_source TEXT NOT NULL,
    PRIMARY KEY (memory_id, revision)
);

CREATE TABLE IF NOT EXISTS memory_embeddings (
    memory_id INTEGER PRIMARY KEY REFERENCES memories(id),
    revision INTEGER NOT NULL,
    model TEXT NOT NULL,
    vector BLOB NOT NULL
);
CREATE TRIGGER IF NOT EXISTS invalidate_memory_embedding AFTER UPDATE ON memories BEGIN
    DELETE FROM memory_embeddings WHERE memory_id = old.id;
END;

-- Full-text index over the summaries of active memories. The triggers keep it in sync,
-- so code only writes to memories; a forgotten memory drops out of the index.
CREATE VIRTUAL TABLE IF NOT EXISTS memories_fts USING fts5(
    summary, content='memories', content_rowid='id'
);
CREATE TRIGGER IF NOT EXISTS memories_ai AFTER INSERT ON memories
WHEN new.status = 'active' BEGIN
    INSERT INTO memories_fts(rowid, summary) VALUES (new.id, new.summary);
END;
CREATE TRIGGER IF NOT EXISTS memories_ad AFTER DELETE ON memories
WHEN old.status = 'active' BEGIN
    INSERT INTO memories_fts(memories_fts, rowid, summary) VALUES ('delete', old.id, old.summary);
END;
CREATE TRIGGER IF NOT EXISTS memories_au AFTER UPDATE ON memories BEGIN
    INSERT INTO memories_fts(memories_fts, rowid, summary)
    SELECT 'delete', old.id, old.summary WHERE old.status = 'active';
    INSERT INTO memories_fts(rowid, summary) SELECT new.id, new.summary WHERE new.status = 'active';
END;
"""


class MemoryError(Exception):
    """Base for memory store errors; the message says why."""


class MemoryNotFound(MemoryError):
    """No such memory, or it has expired."""


class MemoryForgotten(MemoryError):
    """The memory existed and was forgotten; its content is gone (see forget())."""


class MemoryConflict(MemoryError):
    """A stale expected_revision, or a second active memory for the same key."""


@dataclass(frozen=True)
class Source:
    origin: str  # 'voice' or 'dashboard'
    excerpt: str  # the user's own words
    observed_at: datetime | None = None  # timezone-aware; defaults to now


@dataclass(frozen=True)
class Memory:
    id: int
    kind: str
    summary: str
    scope: str
    key: str | None
    sensitive: bool
    status: str
    revision: int
    created_at: datetime
    updated_at: datetime
    effective_at: datetime | None
    expires_at: datetime | None
    sources: tuple[Source, ...] = ()


def _ts(moment: datetime | None = None) -> str:
    moment = moment or datetime.now(UTC)
    if moment.tzinfo is None:
        raise ValueError("datetimes must be timezone-aware")
    # isoformat always pads the year to 4 digits (strftime's %Y does not on glibc), which the
    # text comparisons on these timestamps depend on.
    return moment.astimezone(UTC).isoformat(timespec="microseconds").replace("+00:00", "Z")


def _opt_ts(moment: datetime | None) -> str | None:
    return None if moment is None else _ts(moment)


def _dt(text: str) -> datetime:
    return datetime.fromisoformat(text)


def _opt_dt(text: str | None) -> datetime | None:
    return None if text is None else _dt(text)


@contextmanager
def _connection() -> Iterator[Connection]:
    conn = connect_with(MEMORY_SCHEMA)
    try:
        conn.execute("PRAGMA secure_delete=ON")  # freed pages are zeroed, not left holding old text
        yield conn
    finally:
        conn.close()


@contextmanager
def _read() -> Iterator[Connection]:
    """One read transaction, so every query inside sees the same snapshot."""
    with _connection() as conn:
        conn.execute("BEGIN")
        yield conn


@contextmanager
def _write() -> Iterator[Connection]:
    """One transaction: committed on success, rolled back on any exception."""
    with _connection() as conn, conn:
        conn.execute("BEGIN IMMEDIATE")
        yield conn


def _check_source(source: Source) -> None:
    if source.origin not in ORIGINS:
        raise ValueError(f"source origin must be one of {ORIGINS}")
    if not source.excerpt.strip():
        raise ValueError("a source needs the user's words")


def _add_sources(conn: Connection, memory_id: int, sources: Sequence[Source]) -> None:
    for s in sources:
        conn.execute(
            "INSERT INTO memory_sources (memory_id, origin, excerpt, observed_at) VALUES (?,?,?,?)",
            (memory_id, s.origin, s.excerpt, _ts(s.observed_at)),
        )


def _row(conn: Connection, memory_id: int) -> Row:
    """The memory's row, or the error that explains why it can't be used."""
    r = conn.execute("SELECT * FROM memories WHERE id = ?", (memory_id,)).fetchone()
    if r is None:
        raise MemoryNotFound(f"no memory {memory_id}")
    if r["status"] == "forgotten":
        raise MemoryForgotten(f"memory {memory_id} was forgotten")
    return r


def _decode(conn: Connection, r: Row) -> Memory:
    sources = conn.execute(
        "SELECT origin, excerpt, observed_at FROM memory_sources WHERE memory_id = ? AND NOT superseded ORDER BY id",
        (r["id"],),
    ).fetchall()
    return Memory(
        id=r["id"],
        kind=r["kind"],
        summary=r["summary"],
        scope=r["scope"],
        key=r["key"],
        sensitive=bool(r["sensitive"]),
        status=r["status"],
        revision=r["revision"],
        created_at=_dt(r["created_at"]),
        updated_at=_dt(r["updated_at"]),
        effective_at=_opt_dt(r["effective_at"]),
        expires_at=_opt_dt(r["expires_at"]),
        sources=tuple(Source(s["origin"], s["excerpt"], _dt(s["observed_at"])) for s in sources),
    )


def _check_revision(r: Row, expected_revision: int) -> None:
    if r["revision"] != expected_revision:
        raise MemoryConflict(
            f"memory {r['id']} is at revision {r['revision']}, not {expected_revision}"
        )


def save(
    kind: str,
    summary: str,
    *,
    sources: Sequence[Source],
    sensitive: bool = False,
    scope: str = "global",
    key: str | None = None,
    effective_at: datetime | None = None,
    expires_at: datetime | None = None,
) -> int:
    """Store a new memory and return its id. At most one active memory may hold a key."""
    if kind not in KINDS:
        raise ValueError(f"kind must be one of {KINDS}")
    if not summary.strip() or not scope.strip():
        raise ValueError("summary and scope can't be empty")
    if not sources:
        raise ValueError("a memory needs at least one source")
    for s in sources:
        _check_source(s)
    now = _ts()
    try:
        with _write() as conn:
            memory_id = conn.execute(
                """INSERT INTO memories (kind, summary, scope, key, sensitive, created_at,
                   updated_at, effective_at, expires_at) VALUES (?,?,?,?,?,?,?,?,?)""",
                (
                    kind,
                    summary.strip(),
                    scope,
                    key,
                    int(sensitive),
                    now,
                    now,
                    _opt_ts(effective_at),
                    _opt_ts(expires_at),
                ),
            ).lastrowid
            _add_sources(conn, memory_id, sources)
    except IntegrityError as e:
        if "memories.key" not in str(e):  # only the active-key unique index means a duplicate
            raise
        raise MemoryConflict(f"an active memory already has key {key!r}") from e
    log.info("memory %s saved (kind=%s)", memory_id, kind)
    return memory_id


def get(memory_id: int) -> Memory:
    """An active, unexpired memory, sensitive or not (the caller already holds its id).

    Raises MemoryForgotten for a forgotten one and MemoryNotFound for an unknown or expired one.
    """
    with _read() as conn:
        r = _row(conn, memory_id)
        if r["expires_at"] is not None and r["expires_at"] <= _ts():
            raise MemoryNotFound(f"memory {memory_id} has expired")
        return _decode(conn, r)


_LIVE = (
    "m.status = 'active' AND (m.expires_at IS NULL OR m.expires_at > ?) AND (? OR m.sensitive = 0)"
)


def list(  # noqa: A001 - the name this API is specified with
    *,
    include_sensitive: bool = False,
    kind: str | None = None,
    scope: str | None = None,
    limit: int | None = None,
) -> builtins.list[Memory]:
    """Active, unexpired memories, newest first; sensitive ones only when asked for."""
    sql = f"""SELECT m.* FROM memories m WHERE {_LIVE}
              AND (? IS NULL OR m.kind = ?) AND (? IS NULL OR m.scope = ?)
              ORDER BY m.id DESC LIMIT ?"""
    args = (_ts(), include_sensitive, kind, kind, scope, scope, -1 if limit is None else limit)
    with _read() as conn:
        return [_decode(conn, r) for r in conn.execute(sql, args).fetchall()]


def search(
    query: str, *, include_sensitive: bool = False, limit: int = 10
) -> builtins.list[Memory]:
    """Active, unexpired memories whose summary has any word in `query`, best first.

    Words of 3 or more characters also match as prefixes, so "Taiwan" finds "Taiwanese".
    """
    # Punctuation is dropped, so "what's" can't become the prefix "s"*; quoting keeps words
    # such as OR from being read as FTS5 syntax.
    match = " OR ".join(
        f'"{w}"*' if len(w) >= 3 else f'"{w}"' for w in re.findall(r"[^\W_]+", query)
    )
    if not match:
        return []
    sql = f"""SELECT m.* FROM memories_fts JOIN memories m ON m.id = memories_fts.rowid
              WHERE memories_fts MATCH ? AND {_LIVE} ORDER BY memories_fts.rank, m.id DESC LIMIT ?"""
    with _read() as conn:
        rows = conn.execute(sql, (match, _ts(), include_sensitive, limit)).fetchall()
        return [_decode(conn, r) for r in rows]


def correct(memory_id: int, new_summary: str, *, expected_revision: int, source: Source) -> int:
    """Replace the summary, keep the old one in the revision history, return the new revision.

    A stale expected_revision raises MemoryConflict and changes nothing.
    """
    if not new_summary.strip():
        raise ValueError("summary can't be empty")
    _check_source(source)
    now = _ts()
    with _write() as conn:
        r = _row(conn, memory_id)
        _check_revision(r, expected_revision)
        revision = expected_revision + 1
        conn.execute(
            "INSERT INTO memory_revisions VALUES (?,?,?,?,?)",
            (memory_id, revision, r["summary"], now, source.origin),
        )
        conn.execute(
            "UPDATE memories SET summary = ?, revision = ?, updated_at = ? WHERE id = ?",
            (new_summary.strip(), revision, now, memory_id),
        )
        conn.execute("UPDATE memory_sources SET superseded = 1 WHERE memory_id = ?", (memory_id,))
        _add_sources(conn, memory_id, [source])
    log.info("memory %s corrected to revision %s", memory_id, revision)
    return revision


def set_sensitive(memory_id: int, value: bool, *, expected_revision: int) -> int:
    """Mark or unmark a memory sensitive and return the new revision."""
    revision = expected_revision + 1
    with _write() as conn:
        _check_revision(_row(conn, memory_id), expected_revision)
        conn.execute(
            "UPDATE memories SET sensitive = ?, revision = ?, updated_at = ? WHERE id = ?",
            (int(value), revision, _ts(), memory_id),
        )
    log.info("memory %s sensitive=%s", memory_id, value)
    return revision


def forget(memory_id: int) -> bool:
    """Erase the summary, scope, key, sensitivity, effective and expiry dates, sources and history.

    The row stays, marked 'forgotten', with its id, kind, revision, created_at and updated_at.

    Returns True once the WAL checkpoint has fully truncated the log, so no copy of the text
    remains on disk. False means a reader blocked it; call forget() again to finish. Safe to
    repeat: an already-forgotten memory only re-runs the checkpoint.
    """
    with _write() as conn:
        r = conn.execute("SELECT status FROM memories WHERE id = ?", (memory_id,)).fetchone()
        if r is None:
            raise MemoryNotFound(f"no memory {memory_id}")
        if r["status"] == "active":
            conn.execute("DELETE FROM memory_sources WHERE memory_id = ?", (memory_id,))
            conn.execute("DELETE FROM memory_revisions WHERE memory_id = ?", (memory_id,))
            # The update trigger removes the summary from the index, but FTS5 only tombstones
            # it; rebuilding rewrites the index from the (now blank) table, dropping the text.
            conn.execute(
                """UPDATE memories SET status = 'forgotten', summary = '', scope = '', key = NULL,
                   sensitive = 0, effective_at = NULL, expires_at = NULL, updated_at = ?
                   WHERE id = ?""",
                (_ts(), memory_id),
            )
            conn.execute("INSERT INTO memories_fts(memories_fts) VALUES('rebuild')")
            log.info("memory %s forgotten", memory_id)
    # Committed text can still sit in the WAL file until it is checkpointed and truncated.
    with _connection() as conn:
        busy = conn.execute("PRAGMA wal_checkpoint(TRUNCATE)").fetchone()[0]
    if busy:
        log.info("memory %s: WAL checkpoint busy, call forget again to finish", memory_id)
    return not busy
