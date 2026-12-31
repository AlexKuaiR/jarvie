"""One store for tasks, exams, assignments and personal to-dos.

Each mutation runs in one BEGIN IMMEDIATE transaction and bumps `revision`. Opening the store
also migrates the legacy `deadlines` table into `tasks` (see _migrate). Task text is never
logged, only ids and counts.
"""

import json
import logging
import re
from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import dataclass
from datetime import date, datetime, timedelta
from sqlite3 import Connection, Row

from ..config import TZ
from ..storage import connect_with
from .recurrence import first_on_or_after, next_after, parse_rule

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
CREATE TABLE IF NOT EXISTS task_series (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    rule TEXT NOT NULL,          -- JSON, normalized by recurrence.parse_rule
    anchor_date TEXT NOT NULL,   -- YYYY-MM-DD
    active INTEGER NOT NULL DEFAULT 1,
    created_at TEXT NOT NULL,
    updated_at TEXT NOT NULL
);
CREATE UNIQUE INDEX IF NOT EXISTS tasks_series_due ON tasks(series_id, due_date)
    WHERE series_id IS NOT NULL;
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


class OpenSubtasks(TaskError):
    """The parent still has open subtasks; `open_ids` lists them."""

    def __init__(self, task_id: int, open_ids: list[int]) -> None:
        super().__init__(f"task {task_id} has open subtasks {open_ids}")
        self.open_ids = open_ids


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


@dataclass(frozen=True)
class Series:
    id: int
    rule: dict
    anchor_date: str
    active: bool


def _today() -> date:
    return datetime.now(TZ).date()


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
def _write(*, refresh_links: bool = False) -> Iterator[Connection]:
    """One transaction: committed on success, rolled back on any exception."""
    with _connection() as conn, conn:
        conn.execute("BEGIN IMMEDIATE")
        yield conn
    if refresh_links:
        from ..reminders import sources

        sources.refresh("task")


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
    parent_id: int | None = None,
    repeat: dict | None = None,
) -> int:
    """Store a new open task and return its id. Raises ValueError on bad input.

    parent_id makes it a subtask of an open, top-level, non-recurring task (TaskNotFound when the
    parent is missing). repeat starts a series (see recurrence.parse_rule): the due date is moved
    onto the schedule, or set to the first scheduled day from today when absent.
    """
    if repeat is not None and parent_id is not None:
        raise ValueError("a subtask can't repeat")
    _check_fields(
        {
            "title": title,
            "kind": kind,
            "priority": priority,
            "due_date": due_date,
            "due_time": due_time,
        }
    )
    rule = None if repeat is None else parse_rule(repeat)
    if rule is not None:
        start = _today() if due_date is None else date.fromisoformat(due_date)
        due_date = first_on_or_after(rule, start, start).isoformat()
    _check_time_needs_date(due_date, due_time)
    now = _now()
    with _write() as conn:
        if parent_id is not None:
            _check_parent(conn, parent_id)
        series_id = None
        if rule is not None:
            series_id = conn.execute(
                """INSERT INTO task_series (rule, anchor_date, created_at, updated_at)
                   VALUES (?,?,?,?)""",
                (json.dumps(rule), due_date, now, now),
            ).lastrowid
        task_id = conn.execute(
            """INSERT INTO tasks (title, kind, course, notes, priority, due_date, due_time, weight,
                   prep_hours_needed, parent_id, series_id, created_at, updated_at)
               VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?)""",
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
                parent_id,
                series_id,
                now,
                now,
            ),
        ).lastrowid
    log.info("task %s added (kind=%s, series=%s, parent=%s)", task_id, kind, series_id, parent_id)
    return task_id


def _check_parent(conn: Connection, parent_id: int) -> None:
    parent = _row(conn, parent_id)
    if parent["status"] != "open":
        raise ValueError(f"task {parent_id} is {parent['status']}, not open")
    if parent["parent_id"] is not None:
        raise ValueError(f"task {parent_id} is already a subtask")
    if parent["series_id"] is not None:
        raise ValueError(f"task {parent_id} repeats and can't have subtasks")


def get_series(series_id: int) -> Series:
    """Raises TaskNotFound when the series does not exist."""
    with _read() as conn:
        r = conn.execute("SELECT * FROM task_series WHERE id = ?", (series_id,)).fetchone()
    if r is None:
        raise TaskNotFound(f"no series {series_id}")
    return Series(r["id"], json.loads(r["rule"]), r["anchor_date"], bool(r["active"]))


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
    parent_id: int | None = None,
) -> list[Task]:
    """Tasks ordered by due date (undated last), then priority, then id.

    status=None matches any status. start/end bound due_date inclusively, so they exclude undated
    tasks; undated=True keeps only undated tasks, False only dated ones. overdue_before keeps
    due_date < that date. include_muted=False hides a muted task unless its mute has expired or
    it is due within a day of `now`. parent_id keeps only that task's subtasks.
    """
    now = now or datetime.now(TZ)
    sql = "SELECT * FROM tasks WHERE 1=1"
    args: list = []
    if parent_id is not None:
        sql += " AND parent_id = ?"
        args.append(parent_id)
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
    with _write(refresh_links=True) as conn:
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


def _mark(conn: Connection, task_id: int, **columns) -> bool:
    sets = ", ".join(f"{k} = ?" for k in columns)  # keys come from this module's callers only
    return (
        conn.execute(
            f"UPDATE tasks SET {sets}, revision = revision + 1, updated_at = ? WHERE id = ?",
            (*columns.values(), _now(), task_id),
        ).rowcount
        > 0
    )


def _open_subtasks(conn: Connection, task_id: int) -> list[int]:
    rows = conn.execute(
        "SELECT id FROM tasks WHERE parent_id = ? AND status = 'open' ORDER BY id", (task_id,)
    )
    return [r[0] for r in rows]


def _free_date(
    conn: Connection, series_id: int, rule: dict, anchor: date, day: date, task_id: int
) -> date:
    """`day`, or the next scheduled date that no other occurrence of the series already holds."""
    while conn.execute(
        "SELECT 1 FROM tasks WHERE series_id = ? AND due_date = ? AND id != ?",
        (series_id, day.isoformat(), task_id),
    ).fetchone():
        day = next_after(rule, anchor, day)
    return day


def _next_occurrence(conn: Connection, r: Row, was_open: bool) -> Task | None:
    """The series' open occurrence after closing `r`, created when `r` was open.

    Only a task that was open creates one, so closing it twice never makes two.
    """
    series_id = r["series_id"]
    if series_id is None:
        return None
    s = conn.execute("SELECT * FROM task_series WHERE id = ?", (series_id,)).fetchone()
    if was_open and s["active"]:
        rule, anchor, today = json.loads(s["rule"]), date.fromisoformat(s["anchor_date"]), _today()
        due = next_after(rule, anchor, date.fromisoformat(r["due_date"] or today.isoformat()))
        if due < today:
            due = first_on_or_after(rule, anchor, today)
        due = _free_date(conn, series_id, rule, anchor, due, r["id"])
        now = _now()
        # New row: status open, revision 1 and muted_until NULL come from the column defaults.
        conn.execute(
            """INSERT OR IGNORE INTO tasks (title, kind, course, notes, priority, due_date,
                   due_time, weight, prep_hours_needed, series_id, created_at, updated_at)
               SELECT title, kind, course, notes, priority, ?, due_time, weight,
                   prep_hours_needed, series_id, ?, ?
               FROM tasks WHERE id = ?""",
            (due.isoformat(), now, now, r["id"]),
        )
    nxt = conn.execute(
        "SELECT * FROM tasks WHERE series_id = ? AND status = 'open' ORDER BY due_date LIMIT 1",
        (series_id,),
    ).fetchone()
    return None if nxt is None else _decode(nxt)


def complete(task_id: int, *, include_subtasks: bool = False) -> Task | None:
    """Mark done and return the series' next occurrence, or None when the task doesn't repeat.

    Raises TaskNotFound, or OpenSubtasks (changing nothing) when the task has open subtasks and
    include_subtasks is False; with it, those subtasks are completed too.
    """
    with _write(refresh_links=True) as conn:
        r = _row(conn, task_id)
        open_ids = _open_subtasks(conn, task_id)
        if open_ids and not include_subtasks:
            raise OpenSubtasks(task_id, open_ids)
        now = _now()
        for sub in open_ids:
            _mark(conn, sub, status="done", completed_at=now)
        if r["status"] != "done":
            _mark(conn, task_id, status="done", completed_at=now)
        nxt = _next_occurrence(conn, r, was_open=r["status"] == "open")
    log.info("task %s completed (%d subtasks, next=%s)", task_id, len(open_ids), nxt and nxt.id)
    return nxt


def cancel(task_id: int, *, stop_series: bool = False) -> Task | None:
    """Cancel an open task and its open subtasks; raises TaskNotFound.

    For a repeating task this skips one occurrence and returns the next, unless stop_series,
    which also ends the series and returns None.
    """
    with _write(refresh_links=True) as conn:
        r = _row(conn, task_id)
        open_ids = _open_subtasks(conn, task_id)
        for sub in open_ids:
            _mark(conn, sub, status="cancelled")
        if r["status"] == "open":
            _mark(conn, task_id, status="cancelled")
        if stop_series and r["series_id"] is not None:
            # Stopping via an earlier occurrence also cancels the open one it led to.
            for (other,) in conn.execute(
                "SELECT id FROM tasks WHERE series_id = ? AND status = 'open'", (r["series_id"],)
            ).fetchall():
                _mark(conn, other, status="cancelled")
            conn.execute(
                "UPDATE task_series SET active = 0, updated_at = ? WHERE id = ?",
                (_now(), r["series_id"]),
            )
        nxt = None if stop_series else _next_occurrence(conn, r, was_open=r["status"] == "open")
    log.info(
        "task %s cancelled (%d subtasks, stop_series=%s, next=%s)",
        task_id,
        len(open_ids),
        stop_series,
        nxt and nxt.id,
    )
    return nxt


def update_series(task_id: int, repeat: dict) -> Task:
    """Change the rule of the series holding this open occurrence and return the occurrence.

    The due date stays when it is today or later and on the new schedule; otherwise it moves to
    the first scheduled day from today. Raises ValueError for a task that doesn't repeat.
    """
    rule = parse_rule(repeat)
    with _write(refresh_links=True) as conn:
        r = _row(conn, task_id)
        if r["series_id"] is None:
            raise ValueError(f"task {task_id} does not repeat")
        if r["status"] != "open":
            raise ValueError(f"task {task_id} is {r['status']}, not open")
        today = _today()
        due = date.fromisoformat(r["due_date"]) if r["due_date"] else today
        series = conn.execute(
            "SELECT rule, anchor_date FROM task_series WHERE id = ?", (r["series_id"],)
        ).fetchone()
        old_anchor = date.fromisoformat(series["anchor_date"])
        yearly = rule["freq"] == "yearly"
        if yearly and json.loads(series["rule"])["freq"] == "yearly":
            # The yearly anchor supplies the month and day, including Feb 29.
            anchor = old_anchor
            if due < today or first_on_or_after(rule, anchor, due) != due:
                due = first_on_or_after(rule, anchor, today)
            due = _free_date(conn, r["series_id"], rule, anchor, due, task_id)
        else:
            if due < today or first_on_or_after(rule, due, due) != due:
                due = first_on_or_after(rule, today, today)
            due = _free_date(conn, r["series_id"], rule, due, due, task_id)
            keep = yearly and first_on_or_after(rule, old_anchor, due) == due
            anchor = old_anchor if keep else due
        conn.execute(
            "UPDATE task_series SET rule = ?, anchor_date = ?, updated_at = ? WHERE id = ?",
            (json.dumps(rule), anchor.isoformat(), _now(), r["series_id"]),
        )
        _mark(conn, task_id, due_date=due.isoformat())
        task = _decode(_row(conn, task_id))
    log.info("series %s rule changed via task %s", r["series_id"], task_id)
    return task


def mute(task_id: int, days: int) -> bool:
    """Hide the task from reminders for `days`; 0 unmutes. False when the task does not exist."""
    with _write() as conn:
        return _mark(conn, task_id, muted_until=_now(datetime.now(TZ) + timedelta(days=days)))
