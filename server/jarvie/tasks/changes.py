"""Proposed and applied Google Calendar changes.

propose() validates a change, records the event's etag and any conflicts, and stores it as
`proposed` for EXPIRY. apply() claims it (proposed -> applying) in one transaction, calls the
calendar outside it, and records `applied` or `failed`. A create carries a client event id
chosen at proposal time, so retrying it never makes a second event. A create is retried only
once nobody holds it: its call failed transiently, or CLAIM_LEASE passed. Event titles and
descriptions are never logged, only ids, actions and counts.
"""

import json
import logging
import secrets
from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import dataclass, replace
from datetime import datetime, timedelta
from sqlite3 import Connection, Row

from googleapiclient.errors import HttpError

from .. import calendar
from ..calendar import CalendarError, CalendarNotAuthorized
from ..config import TZ
from ..storage import connect_with
from .recurrence import parse_rule

log = logging.getLogger(__name__)

EXPIRY = timedelta(minutes=10)
CLAIM_LEASE = timedelta(minutes=5)
ACTIONS = ("create", "update", "delete")
SCOPES = ("instance", "series")
IN_PROGRESS = "this change is already in progress or was interrupted; check the calendar"

CHANGES_SCHEMA = """
CREATE TABLE IF NOT EXISTS calendar_changes (
  id INTEGER PRIMARY KEY,
  action TEXT NOT NULL CHECK (action IN ('create', 'update', 'delete')),
  scope TEXT NOT NULL DEFAULT 'instance' CHECK (scope IN ('instance', 'series')),
  payload TEXT NOT NULL,        -- JSON: the requested fields
  summary TEXT NOT NULL,        -- the one line read back to the user
  conflicts TEXT NOT NULL,      -- JSON list of {title, start, end}, as found at proposal time
  event_id TEXT,                -- target for update/delete; the client id for create
  expected_etag TEXT,
  result_etag TEXT,
  task_id INTEGER,              -- set by t4's "Schedule time"; nullable
  status TEXT NOT NULL CHECK (status IN ('proposed', 'applying', 'applied', 'failed', 'expired')),
  error TEXT,                   -- an error type and short message, never event text
  created_at TEXT NOT NULL,
  expires_at TEXT NOT NULL,
  updated_at TEXT NOT NULL
);
"""

_BASE32HEX = "0123456789abcdefghijklmnopqrstuv"


@dataclass(frozen=True)
class Change:
    id: int
    action: str
    scope: str
    payload: dict
    summary: str
    conflicts: list
    event_id: str | None
    expected_etag: str | None
    result_etag: str | None
    task_id: int | None
    status: str
    error: str | None
    created_at: str
    expires_at: str
    updated_at: str


@contextmanager
def _connection() -> Iterator[Connection]:
    conn = connect_with(CHANGES_SCHEMA)
    try:
        yield conn
    finally:
        conn.close()


@contextmanager
def _write() -> Iterator[Connection]:
    """One transaction: committed on success, rolled back on any exception."""
    with _connection() as conn, conn:
        conn.execute("BEGIN IMMEDIATE")
        yield conn


def _row(conn: Connection, change_id: int) -> Row:
    r = conn.execute("SELECT * FROM calendar_changes WHERE id = ?", (change_id,)).fetchone()
    if r is None:
        raise ValueError(f"no calendar change {change_id}")
    return r


def _decode(r: Row) -> Change:
    d = dict(r)
    return Change(
        **{**d, "payload": json.loads(d["payload"]), "conflicts": json.loads(d["conflicts"])}
    )


def _quote(title: str | None) -> str:
    """A title as quoted data on one short line."""
    text = " ".join((title or "(no title)").split())
    return f"'{text[:80]}{'…' if len(text) > 80 else ''}'"


def _clock(t: datetime) -> str:
    hour = t.hour % 12 or 12
    return f"{hour}" if t.minute == 0 else f"{hour}:{t.minute:02d}"


def _meridiem(t: datetime) -> str:
    return "am" if t.hour < 12 else "pm"


def _day(t: datetime) -> str:
    return f"{t:%A %b} {t.day}"


def _times(start: datetime, end: datetime, sep: str) -> str:
    """'3 to 5 pm', '11 am to 1:30 pm', or with the day repeated when the span crosses days."""
    start, end = start.astimezone(TZ), end.astimezone(TZ)
    if start.date() != end.date():
        return f"{_clock(start)} {_meridiem(start)}{sep}{_day(end)}, {_clock(end)} {_meridiem(end)}"
    if _meridiem(start) == _meridiem(end):
        return f"{_clock(start)}{sep}{_clock(end)} {_meridiem(end)}"
    return f"{_clock(start)} {_meridiem(start)}{sep}{_clock(end)} {_meridiem(end)}"


def _when(start: datetime, end: datetime) -> str:
    return f"{_day(start.astimezone(TZ))}, {_times(start, end, ' to ')}"


def _item_when(item: dict) -> str:
    return _when(datetime.fromisoformat(item["start"]), datetime.fromisoformat(item["end"]))


def _summary(head: str, scope: str, found: list[dict]) -> str:
    if scope == "series":
        head += " (whole series)"
    for c in found:
        span = _times(datetime.fromisoformat(c["start"]), datetime.fromisoformat(c["end"]), "–")
        head += f" · overlaps {_quote(c['title'])} {span}"
    return head


def _validate(
    action: str, scope: str, fields: dict, event_id: str | None, now: datetime
) -> dict | None:
    """Raise ValueError on bad input; return the normalized recurrence rule, if any."""
    if action not in ACTIONS:
        raise ValueError(f"action must be one of {ACTIONS}")
    if scope not in SCOPES:
        raise ValueError(f"scope must be one of {SCOPES}")
    if "title" in fields and not (isinstance(fields["title"], str) and fields["title"].strip()):
        raise ValueError("title can't be empty")
    start, end = fields.get("start"), fields.get("end")
    for value in (start, end):
        if value is not None and (not isinstance(value, datetime) or value.utcoffset() is None):
            raise ValueError("start and end must be timezone-aware datetimes")
    if start is not None and end is not None:
        calendar.check_times(start, end)
    if action == "create":
        if event_id is not None or scope != "instance":
            raise ValueError("a create takes no event_id and has instance scope")
        if "title" not in fields or start is None or end is None:
            raise ValueError("a create needs a title, start and end")
        if start < now:
            raise ValueError(
                f"a new event can't start in the past; today is {now:%A, %Y-%m-%d}, "
                "so check the date and year"
            )
        return None if "recurrence" not in fields else parse_rule(fields["recurrence"])
    if not event_id:
        raise ValueError(f"an {action} needs an event_id")
    if "recurrence" in fields:
        raise ValueError("only a create can set a recurrence")
    if action == "update" and not fields:
        raise ValueError("an update needs at least one change")
    if action == "delete" and fields:
        raise ValueError("a delete takes only an event_id")
    return None


def _conflict_rows(found: list[dict]) -> list[dict]:
    return [{"title": c["title"], "start": c["start"], "end": c["end"]} for c in found]


def propose(
    action: str,
    *,
    title: str | None = None,
    start: datetime | None = None,
    end: datetime | None = None,
    location: str | None = None,
    description: str | None = None,
    recurrence: dict | None = None,
    event_id: str | None = None,
    scope: str = "instance",
    task_id: int | None = None,
    now: datetime | None = None,
) -> Change:
    """Record a change for the user to confirm, and return it.

    Raises ValueError on bad input and CalendarNotAuthorized without the write scope, both
    before any row write. CalendarNotAuthorized and _validate's input checks also come before
    any calendar call; checks against the existing event (all-day, not repeating, bad new
    times) read it first.
    """
    now = now or datetime.now(TZ)
    named = dict(
        title=title,
        start=start,
        end=end,
        location=location,
        description=description,
        recurrence=recurrence,
    )
    fields = {k: v for k, v in named.items() if v is not None}
    rule = _validate(action, scope, fields, event_id, now)
    if rule is not None:
        fields["recurrence"] = rule
    if not calendar.can_write():
        raise CalendarNotAuthorized()

    expected_etag, found = None, []
    if action == "create":
        assert start is not None and end is not None  # checked by _validate
        found = calendar.conflicts(start, end)
        head = f"Create {_when(start, end)}, {_quote(title)}"
    else:
        assert event_id is not None  # checked by _validate
        event = calendar.get_event(event_id)
        if event["all_day"]:
            raise ValueError(f"event {event_id} is all-day; all-day writes aren't supported")
        target = event
        if scope == "series":
            if not event["recurring_event_id"]:
                raise ValueError(f"event {event_id} doesn't repeat")
            # A series write changes the master, so the master's etag is the one to check.
            target = calendar.get_event(event["recurring_event_id"])
        expected_etag = target["etag"]
        old = f"{_quote(event['title'])}, {_item_when(event)}"
        if action == "delete":
            head = f"Delete {old}"
        elif start is not None or end is not None:
            if scope == "series":
                calendar.series_times(event, target, start, end)  # raises on a day change
            new_start, new_end = calendar.new_times(event, start, end)
            found = calendar.conflicts(new_start, new_end, exclude_id=event_id)
            head = f"Move {old} to {_when(new_start, new_end)}"
        else:
            head = f"Edit {old}"
        if action == "update" and title is not None:
            head += f", renamed {_quote(title)}"
        edited = [k for k in ("location", "description") if k in fields]
        if edited:
            head += f", new {' and '.join(edited)}"
    summary = _summary(head, scope, found)

    payload = {k: v.isoformat() if isinstance(v, datetime) else v for k, v in fields.items()}
    stamp = now.isoformat()
    with _write() as conn:
        change_id = conn.execute(
            """INSERT INTO calendar_changes (action, scope, payload, summary, conflicts, event_id,
                   expected_etag, task_id, status, created_at, expires_at, updated_at)
               VALUES (?,?,?,?,?,?,?,?,'proposed',?,?,?)""",
            (
                action,
                scope,
                json.dumps(payload),
                summary,
                json.dumps(_conflict_rows(found)),
                event_id,
                expected_etag,
                task_id,
                stamp,
                (now + EXPIRY).isoformat(),
                stamp,
            ),
        ).lastrowid
        assert change_id is not None
        if action == "create":
            # The salt keeps ids unique if the database is ever reset and row ids repeat.
            salt = "".join(secrets.choice(_BASE32HEX) for _ in range(8))
            conn.execute(
                "UPDATE calendar_changes SET event_id = ? WHERE id = ?",
                (calendar.make_event_id(change_id, salt), change_id),
            )
        change = _decode(_row(conn, change_id))
    log.info(
        "calendar change %s proposed (action=%s, scope=%s, conflicts=%d)",
        change_id,
        action,
        scope,
        len(found),
    )
    return change


def _expired(r: Row, now: datetime) -> bool:
    return r["status"] == "proposed" and now >= datetime.fromisoformat(r["expires_at"])


def _set(change_id: int, when: tuple[str, ...], **columns) -> None:
    """Update the row only while its status is in `when`, so a racing apply can't undo a result."""
    sets = ", ".join(f"{k} = ?" for k in columns)  # keys come from this module only
    marks = ", ".join("?" for _ in when)
    with _write() as conn:
        conn.execute(
            f"UPDATE calendar_changes SET {sets}, updated_at = ? "
            f"WHERE id = ? AND status IN ({marks})",
            (*columns.values(), datetime.now(TZ).isoformat(), change_id, *when),
        )


def _run(change: Change) -> str | None:
    """Make the calendar call for a change and return the resulting etag."""
    p = change.payload
    start = datetime.fromisoformat(p["start"]) if "start" in p else None
    end = datetime.fromisoformat(p["end"]) if "end" in p else None
    event_id = change.event_id
    assert event_id is not None  # every action stores its event id at proposal time
    if change.action == "create":
        assert start is not None and end is not None
        return calendar.create_event(
            event_id=event_id,
            title=p["title"],
            start=start,
            end=end,
            location=p.get("location"),
            description=p.get("description"),
            recurrence=p.get("recurrence"),
        )["etag"]
    etag = change.expected_etag
    assert etag is not None  # update and delete record it at proposal time
    if change.action == "update":
        return calendar.update_event(
            event_id,
            expected_etag=etag,
            scope=change.scope,
            title=p.get("title"),
            start=start,
            end=end,
            location=p.get("location"),
            description=p.get("description"),
        )["etag"]
    calendar.delete_event(event_id, expected_etag=etag, scope=change.scope)
    return None


def _error_text(error: Exception) -> str:
    # HttpError text can echo request details, so only its status is kept. CalendarError and
    # ValueError messages come from calendar.py and carry ids only; other text isn't kept.
    if isinstance(error, HttpError):
        return f"HttpError {error.resp.status}"
    if isinstance(error, (CalendarError, ValueError)):
        return f"{type(error).__name__}: {error}"[:200]
    return type(error).__name__


def _transient(error: Exception) -> bool:
    if isinstance(error, HttpError):
        return error.resp.status == 429 or error.resp.status >= 500
    return isinstance(error, OSError)


def apply(change_id: int, *, now: datetime | None = None) -> Change:
    """Apply a proposed change. Applying an applied change returns it unchanged.

    Raises ValueError for a failed, expired, in-flight or interrupted change. A failed call is
    recorded and re-raised: as `failed`, or left `applying` when a timeout may have reached Google.
    """
    now = now or datetime.now(TZ)
    retaken = False
    with _write() as conn:
        r = _row(conn, change_id)
        expired = _expired(r, now)
        if expired:
            conn.execute(
                "UPDATE calendar_changes SET status = 'expired', updated_at = ? WHERE id = ?",
                (now.isoformat(), change_id),
            )
        elif r["status"] == "proposed":
            conn.execute(
                "UPDATE calendar_changes SET status = 'applying', updated_at = ? WHERE id = ?",
                (now.isoformat(), change_id),
            )
        elif r["status"] == "applying" and r["action"] == "create":
            # error NULL means in flight or crashed; julianday compares across UTC offsets.
            retaken = (
                conn.execute(
                    "UPDATE calendar_changes SET error = NULL, updated_at = ? "
                    "WHERE id = ? AND status = 'applying' "
                    "AND (error IS NOT NULL OR julianday(updated_at) < julianday(?))",
                    (now.isoformat(), change_id, (now - CLAIM_LEASE).isoformat()),
                ).rowcount
                == 1
            )
        change = _decode(r)
    if expired:
        raise ValueError(f"change {change_id} is expired; propose it again")
    if change.status == "applied":
        return change
    if change.status in ("failed", "expired"):
        raise ValueError(f"change {change_id} is {change.status}; propose it again")
    if change.status == "applying" and not retaken:
        # Only a create is ever retaken (client id plus 409 read-back); an edit or delete isn't.
        raise ValueError(IN_PROGRESS)

    try:
        etag = _run(change)
    except Exception as error:
        if _transient(error):
            # A timeout, dropped connection, 429 or 5xx may have reached Google, so the row
            # stays applying: a create retries under its client id; an edit or delete asks to
            # check the calendar.
            _set(change_id, ("applying",), error=_error_text(error))
            log.warning("calendar change %s interrupted: %s", change_id, type(error).__name__)
        else:
            # Any other error (a refused call, a credential refresh failure) changed nothing.
            _set(change_id, ("applying",), status="failed", error=_error_text(error))
            log.warning("calendar change %s failed: %s", change_id, type(error).__name__)
        raise
    # A racing apply of the same create may have recorded `failed`; the event exists, so say so.
    _set(change_id, ("applying", "failed"), status="applied", result_etag=etag, error=None)
    if change.action != "create":
        from ..reminders import sources

        sources.refresh("event")
    log.info("calendar change %s applied (action=%s)", change_id, change.action)
    return get(change_id)


def get(change_id: int) -> Change:
    """Raises ValueError when the change does not exist."""
    with _connection() as conn:
        return _decode(_row(conn, change_id))


def recent(limit: int = 20, *, now: datetime | None = None) -> list[Change]:
    """The newest changes first; a proposal past its expiry is reported as expired."""
    now = now or datetime.now(TZ)
    with _connection() as conn:
        rows = conn.execute(
            "SELECT * FROM calendar_changes ORDER BY id DESC LIMIT ?", (limit,)
        ).fetchall()
    return [replace(_decode(r), status="expired") if _expired(r, now) else _decode(r) for r in rows]
