"""One store for tasks, exams, assignments and personal deadlines.

Each mutation runs in one BEGIN IMMEDIATE transaction and bumps `revision`. Opening the store
also migrates the legacy `deadlines` table into `tasks` (see _migrate). Task text is never
logged, only ids and counts.
"""

import logging
import re
from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import dataclass
from datetime import date, datetime, timedelta
from sqlite3 import Connection, Row

from ..config import TZ
from ..storage import connect_with

log = logging.getLogger(__name__)

KINDS = ("task", "exam", "assignment", "application")
STATUSES = ("open", "done", "cancelled")

# kind and status are checked in code, not by CHECK: legacy deadlines.kind was free text, and a
# CHECK would make the migration of such a row fail on every start.
TASKS_SCHEMA = """
CREATE TABLE IF NOT EXISTS tasks (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    title TEXT NOT NULL,
    kind TEXT NOT NULL DEFAULT 'task',
    course TEXT,
    notes TEXT,
    priority INTEGER NOT NULL DEFAULT 2 CHECK (priority IN (1, 2, 3)),  -- 1 urgent, 3 low
    due_date TEXT,                  -- YYYY-MM-DD
    due_time TEXT CHECK (due_time IS NULL OR due_date IS NOT NULL),  -- HH:MM
    parent_id INTEGER REFERENCES tasks(id),
    series_id INTEGER,
    weight REAL,
    prep_hours_needed REAL,
    muted_until TEXT,
    status TEXT NOT NULL DEFAULT 'open',
    completed_at TEXT,
    created_at TEXT NOT NULL,
    updated_at TEXT NOT NULL,
    revision INTEGER NOT NULL DEFAULT 1
);
"""

_UPDATABLE = (
    "title",
    "kind",
    "course",
    "notes",
    "priority",
    "due_date",
    "due_time",
    "weight",
    "prep_hours_needed",
)


class TaskError(Exception):
    """Base for task store errors; the message says why."""


class TaskNotFound(TaskError):
    """No such task."""


class TaskConflict(TaskError):
    """A stale expected_revision."""


@dataclass(frozen=True)
class Task:
    id: int
    title: str
    kind: str
    course: str | None
    notes: str | None
    priority: int
    due_date: str | None
    due_time: str | None
    parent_id: int | None
    series_id: int | None
    weight: float | None
    prep_hours_needed: float | None
    muted_until: str | None
    status: str
    completed_at: str | None
    created_at: str
    updated_at: str
    revision: int


def _now(moment: datetime | None = None) -> str:
    return (moment or datetime.now(TZ)).isoformat()


@contextmanager
def _connection() -> Iterator[Connection]:
    conn = connect_with(TASKS_SCHEMA)
    try:
        _migrate(conn)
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


def _has_deadlines(conn: Connection) -> bool:
    return (
        conn.execute(
            "SELECT 1 FROM sqlite_master WHERE type='table' AND name='deadlines'"
        ).fetchone()
        is not None
    )


def _copy_deadlines(conn: Connection, now: str) -> None:
    # Explicit ids on an AUTOINCREMENT table move its counter to the highest id inserted,
    # so new tasks continue after the highest migrated id.
    conn.execute(
        """INSERT INTO tasks (id, title, kind, course, notes, due_date, weight, prep_hours_needed,
               muted_until, status, completed_at, created_at, updated_at, revision, priority)
           SELECT id, name, COALESCE(kind, 'exam'), course, topics, date, weight, prep_hours_needed,
               muted_until, CASE WHEN completed_at IS NOT NULL THEN 'done' ELSE 'open' END,
               completed_at, ?, ?, 1, 2
           FROM deadlines""",
        (now, now),
    )


def _migrate(conn: Connection) -> None:
    """Move legacy `deadlines` rows into `tasks`, once.

    Runs on every connection, so the cheap unlocked check comes first and the real check is
    repeated inside the write transaction: a second process that waited on the lock finds the
    table gone and does nothing. Any error rolls back and leaves `deadlines` untouched.
    """
    if not _has_deadlines(conn):
        return
    rows = 0
    try:
        with conn:
            conn.execute("BEGIN IMMEDIATE")
            if not _has_deadlines(conn):
                return
            rows = conn.execute("SELECT COUNT(*) FROM deadlines").fetchone()[0]
            _copy_deadlines(conn, _now())
            conn.execute("DROP TABLE deadlines")
    except Exception as e:
        log.error("tasks migration rolled back: %s (%d deadline rows)", type(e).__name__, rows)
        raise
    log.info("migrated %d deadline rows into tasks", rows)


def _check_date(value: str) -> None:
    if not (isinstance(value, str) and re.fullmatch(r"\d{4}-\d{2}-\d{2}", value, re.ASCII)):
        raise ValueError("dates must be YYYY-MM-DD")
    date.fromisoformat(value)  # rejects 2026-02-30


def _check_fields(fields: dict) -> None:
    """Validate the given fields; absent ones are not checked (legacy rows may not conform)."""
    if "title" in fields and not (isinstance(fields["title"], str) and fields["title"].strip()):
        raise ValueError("title can't be empty")
    if "kind" in fields and fields["kind"] not in KINDS:
        raise ValueError(f"kind must be one of {KINDS}")
    if "priority" in fields and fields["priority"] not in (1, 2, 3):
        raise ValueError("priority must be 1, 2 or 3")
    if fields.get("due_date") is not None:
        _check_date(fields["due_date"])
    due_time = fields.get("due_time")
    if due_time is not None and not (
        isinstance(due_time, str) and re.fullmatch(r"([01]\d|2[0-3]):[0-5]\d", due_time, re.ASCII)
    ):
        raise ValueError("due_time must be HH:MM")


def _check_time_needs_date(due_date: str | None, due_time: str | None) -> None:
    if due_time is not None and due_date is None:
        raise ValueError("due_time needs a due_date")


def _row(conn: Connection, task_id: int) -> Row:
    r = conn.execute("SELECT * FROM tasks WHERE id = ?", (task_id,)).fetchone()
    if r is None:
        raise TaskNotFound(f"no task {task_id}")
    return r


def _decode(r: Row) -> Task:
    return Task(**dict(r))


def add(
    title: str,
    *,
    kind: str = "task",
    due_date: str | None = None,
    due_time: str | None = None,
    priority: int = 2,
    course: str | None = None,
    notes: str | None = None,
    weight: float | None = None,
    prep_hours_needed: float | None = None,
) -> int:
    """Store a new open task and return its id. Raises ValueError on bad input."""
    _check_fields(
        {
            "title": title,
            "kind": kind,
            "priority": priority,
            "due_date": due_date,
            "due_time": due_time,
        }
    )
    _check_time_needs_date(due_date, due_time)
    now = _now()
    with _write() as conn:
        task_id = conn.execute(
            """INSERT INTO tasks (title, kind, course, notes, priority, due_date, due_time, weight,
                   prep_hours_needed, created_at, updated_at)
               VALUES (?,?,?,?,?,?,?,?,?,?,?)""",
            (
                title,
                kind,
                course,
                notes,
                priority,
                due_date,
                due_time,
                weight,
                prep_hours_needed,
                now,
                now,
            ),
        ).lastrowid
    log.info("task %s added (kind=%s)", task_id, kind)
    return task_id


def get(task_id: int) -> Task:
    """Raises TaskNotFound when the task does not exist."""
    with _read() as conn:
        return _decode(_row(conn, task_id))


def list_tasks(
    *,
    status: str | None = "open",
    start: str | None = None,
    end: str | None = None,
    undated: bool | None = None,
    overdue_before: str | None = None,
    include_muted: bool = True,
    now: datetime | None = None,
    limit: int | None = None,
) -> list[Task]:
    """Tasks ordered by due date (undated last), then priority, then id.

    status=None matches any status. start/end bound due_date inclusively, so they exclude undated
    tasks; undated=True keeps only undated tasks, False only dated ones. overdue_before keeps
    due_date < that date. include_muted=False hides a muted task unless its mute has expired or
    it is due within a day of `now`.
    """
    now = now or datetime.now(TZ)
    sql = "SELECT * FROM tasks WHERE 1=1"
    args: list = []
    if status is not None:
        sql += " AND status = ?"
        args.append(status)
    if start is not None:
        sql += " AND due_date >= ?"
        args.append(start)
    if end is not None:
        sql += " AND due_date <= ?"
        args.append(end)
    if undated is not None:
        sql += " AND due_date IS NULL" if undated else " AND due_date IS NOT NULL"
    if overdue_before is not None:
        sql += " AND due_date < ?"
        args.append(overdue_before)
    if not include_muted:
        sql += " AND (muted_until IS NULL OR muted_until < ? OR due_date <= ?)"
        args += [now.isoformat(), (now.date() + timedelta(days=1)).isoformat()]
    sql += " ORDER BY due_date IS NULL, due_date, priority, id LIMIT ?"
    args.append(-1 if limit is None else limit)
    with _read() as conn:
        return [_decode(r) for r in conn.execute(sql, args).fetchall()]


def update(task_id: int, *, expected_revision: int | None = None, **fields) -> int:
    """Change fields and return the new revision.

    A stale expected_revision raises TaskConflict and changes nothing; None skips the check.
    """
    unknown = set(fields) - set(_UPDATABLE)
    if unknown:
        raise ValueError(f"cannot update {sorted(unknown)}")
    if not fields:
        raise ValueError("nothing to update")
    _check_fields(fields)
    with _write() as conn:
        r = _row(conn, task_id)
        if expected_revision is not None and r["revision"] != expected_revision:
            raise TaskConflict(
                f"task {task_id} is at revision {r['revision']}, not {expected_revision}"
            )
        merged = {**dict(r), **fields}
        _check_time_needs_date(merged["due_date"], merged["due_time"])
        revision = r["revision"] + 1
        sets = ", ".join(f"{k} = ?" for k in fields)  # keys are checked against _UPDATABLE
        conn.execute(
            f"UPDATE tasks SET {sets}, revision = ?, updated_at = ? WHERE id = ?",
            (*fields.values(), revision, _now(), task_id),
        )
    log.info("task %s updated to revision %s", task_id, revision)
    return revision


def _set(task_id: int, **columns) -> bool:
    sets = ", ".join(f"{k} = ?" for k in columns)  # keys come from this module's callers only
    with _write() as conn:
        return (
            conn.execute(
                f"UPDATE tasks SET {sets}, revision = revision + 1, updated_at = ? WHERE id = ?",
                (*columns.values(), _now(), task_id),
            ).rowcount
            > 0
        )


def complete(task_id: int) -> bool:
    """Mark done. False when the task does not exist."""
    return _set(task_id, status="done", completed_at=_now())


def cancel(task_id: int) -> bool:
    """Mark cancelled. False when the task does not exist."""
    return _set(task_id, status="cancelled")


def mute(task_id: int, days: int) -> bool:
    """Hide the task from reminders for `days`; 0 unmutes. False when the task does not exist."""
    return _set(task_id, muted_until=_now(datetime.now(TZ) + timedelta(days=days)))
