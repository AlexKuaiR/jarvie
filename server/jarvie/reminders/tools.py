"""Shared reminder commands and Pipecat tools."""

import asyncio
from datetime import datetime

from pipecat.services.llm_service import FunctionCallParams

from .. import jobs
from . import sources, store


def _instant(value: str | None) -> datetime | None:
    if value is None:
        return None
    if not isinstance(value, str):
        raise ValueError("Specify an ISO datetime with a UTC offset")
    at = datetime.fromisoformat(value)
    if at.tzinfo is None:
        raise ValueError("Specify date and time with a UTC offset")
    return at


def create(
    message: str,
    kind: str,
    at: str | None,
    seconds: int | None,
    repeat: str | None,
    source_type: str | None,
    source_id: str | None,
    offset_minutes: int,
) -> dict:
    instant = _instant(at)
    if source_type or source_id or offset_minutes:
        if not source_type or not source_id or at or seconds is not None or repeat:
            raise ValueError("Link one source by type and ID without another schedule")
        instant = sources.due(source_type, source_id, offset_minutes)
        if instant is None:
            raise ValueError("Source missing or no longer active")
    return store.create(
        message=message,
        kind=kind,
        at=instant,
        seconds=seconds,
        repeat=repeat,
        source_type=source_type,
        source_id=source_id,
        offset_minutes=offset_minutes,
    )


def change(
    action: str,
    reminder_id: int,
    revision: int,
    message: str | None,
    at: str | None,
    minutes: int | None,
) -> dict:
    if any(type(n) is not int or not 0 < n < 2**63 for n in (reminder_id, revision)):
        raise ValueError("List reminders and use the exact ID and revision")
    if action == "edit" and minutes is None and (message is not None or at is not None):
        return store.edit(reminder_id, revision, message=message, at=_instant(at))
    if message is None and at is None:
        if action == "snooze" and minutes is not None:
            return store.snooze(reminder_id, revision, minutes)
        if minutes is None and action in ("cancel", "dismiss"):
            return (store.cancel if action == "cancel" else store.dismiss)(reminder_id, revision)
    raise ValueError("Specify one action with its required fields")


async def _reply(params: FunctionCallParams, command, *args) -> None:
    try:
        result = await asyncio.to_thread(command, *args)
        key = "reminders" if isinstance(result, list) else "reminder"
        response = {key: result, "worker_running": await asyncio.to_thread(jobs.worker_running)}
    except ValueError as exc:
        response = {"error": str(exc)}
    await params.result_callback(response)


async def list_reminders(params: FunctionCallParams) -> None:
    """List reminders, alarms and timers with IDs, revisions, next due, failures and worker status."""
    await _reply(params, store.list_reminders)


async def create_reminder(
    params: FunctionCallParams,
    message: str,
    kind: str = "reminder",
    at: str | None = None,
    seconds: int | None = None,
    repeat: str | None = None,
    source_type: str | None = None,
    source_id: str | None = None,
    offset_minutes: int = 0,
) -> None:
    """Create a reminder, alarm or timer. Ask before acting if time or source is ambiguous.

    Args:
        message: What to announce.
        kind: reminder, alarm or timer.
        at: ISO datetime with explicit UTC offset for a reminder or alarm.
        seconds: Timer duration instead of at.
        repeat: daily or weekly for a fixed-time alert.
        source_type: task or event instead of at. Look up the exact occurrence first.
        source_id: Exact task or calendar occurrence ID from the lookup, as a string.
        offset_minutes: Minutes before the linked source.
    """
    await _reply(
        params, create, message, kind, at, seconds, repeat, source_type, source_id, offset_minutes
    )


async def change_reminder(
    params: FunctionCallParams,
    action: str,
    reminder_id: int,
    revision: int,
    message: str | None = None,
    at: str | None = None,
    minutes: int | None = None,
) -> None:
    """Edit, cancel, snooze or dismiss a reminder, alarm or timer. List first. Ask which
    one if ambiguous. Never guess IDs or revisions or automatically retry stale changes.

    Args:
        action: edit, cancel, snooze or dismiss.
        reminder_id: Exact ID from list_reminders.
        revision: Revision from that same row.
        message: Replacement message for edit only.
        at: Replacement ISO datetime with explicit UTC offset for edit only.
        minutes: Snooze duration for snooze only.
    """
    await _reply(params, change, action, reminder_id, revision, message, at, minutes)
