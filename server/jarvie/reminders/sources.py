"""Resolve exact source IDs outside the reminder clock."""

import sqlite3
import threading
from datetime import UTC, datetime, timedelta

from loguru import logger

from .. import calendar, tasks
from ..config import TZ
from . import store


def active(row: dict) -> bool:
    return bool(row["next_due"]) or row["status"] in ("scheduled", "ringing")


def local(value: str) -> datetime:
    """An ISO date and time without an offset, in Jarvie's timezone."""
    at = datetime.fromisoformat(value).replace(tzinfo=TZ)
    if at.utcoffset() != at.replace(fold=1).utcoffset():  # skipped or repeated by a clock change
        raise ValueError("Choose an unambiguous local time")
    return at


def due(source_type: str, source_id: str, offset_minutes: int) -> datetime | None:
    if not isinstance(source_id, str) or not source_id.strip() or type(offset_minutes) is not int:
        raise ValueError("Specify an exact source ID and integer offset")
    if source_type == "task":
        if not source_id.isascii() or not source_id.isdecimal() or not 0 < int(source_id) < 2**63:
            raise ValueError("Specify an exact task ID")
        try:
            task = tasks.get(int(source_id))
        except tasks.TaskNotFound:
            return None
        if task.status != "open":
            return None
        if not task.due_date or not task.due_time:
            return None
        start = local(f"{task.due_date}T{task.due_time}")
    elif source_type == "event":
        try:
            event = calendar.live_event(source_id)
        except Exception as exc:
            raise ValueError("Calendar unavailable") from exc
        if event is None:
            return None
        if event.get("all_day"):
            return None
        if event.get("id") != source_id or event.get("recurrence"):
            raise ValueError("Specify one timed event occurrence by ID")
        start = datetime.fromisoformat(event["start"])
        if start.tzinfo is None:
            raise ValueError("Event start needs a UTC offset")
    else:
        raise ValueError("Specify task or event and an exact source ID")
    try:
        return start.astimezone(UTC) - timedelta(minutes=offset_minutes)
    except OverflowError as exc:
        raise ValueError("Offset out of range") from exc


def refresh(source_type: str | None = None) -> bool:
    """Return whether all local reads and writes completed, even during a calendar outage."""
    try:
        rows = store.list_reminders()
    except Exception as exc:
        logger.warning("Cannot list linked reminders: {}", type(exc).__name__)
        return False
    complete = True
    for row in rows:
        source = row["source_type"]
        if not source or (source_type and source != source_type) or not active(row):
            continue
        try:
            at = due(source, row["source_id"], row["offset_minutes"])
            error = None
        except sqlite3.Error as exc:
            logger.warning("Cannot read reminder source {}: {}", row["id"], type(exc).__name__)
            complete = False
            continue
        except Exception as exc:
            at = None
            error = str(exc) if isinstance(exc, ValueError) else "Source unavailable"
        try:
            store.sync_source(row["id"], row["revision"], at=at, error=error)
        except Exception as exc:
            logger.warning("Cannot sync reminder {}: {}", row["id"], type(exc).__name__)
            complete = False
    return complete


def run(stop: threading.Event, ready: threading.Event) -> None:
    """Check linked alerts before their first delivery, even while jobs are blocked."""
    while not stop.is_set():
        if refresh():
            ready.set()
        stop.wait(60 if ready.is_set() else 5)
