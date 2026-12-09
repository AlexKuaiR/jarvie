"""Deadline API over the task store, kept for existing callers until t1 replaces it."""

from datetime import datetime, timedelta

from .config import TZ
from .tasks import OpenSubtasks, TaskNotFound, store

# deadline field name -> tasks column
_COLUMNS = {
    "course": "course",
    "name": "title",
    "kind": "kind",
    "date": "due_date",
    "weight": "weight",
    "topics": "notes",
    "prep_hours_needed": "prep_hours_needed",
}


def add(
    name: str,
    date: str,
    course: str | None = None,
    kind: str = "exam",
    weight: float | None = None,
    prep_hours_needed: float | None = None,
    topics: str | None = None,
) -> int:
    """
    Insert a deadline and return its id.

    args:
        name: human label, e.g. Midterm 1
        date: "YYYY-MM-DD"
    """
    return store.add(
        name,
        kind=kind,
        due_date=date,
        course=course,
        notes=topics,
        weight=weight,
        prep_hours_needed=prep_hours_needed,
    )


def _item(t, days_key: str, days: int) -> dict:
    return {
        "id": t.id,
        "course": t.course,
        "name": t.title,
        "kind": t.kind,
        "date": t.due_date,
        "weight": t.weight,
        "topics": t.notes,
        days_key: days,
    }


# upcoming events within `days` that are not muted. A mute is bypassed once it has expired, or
# if the deadline is within a day, or when include_muted is set (a question about my upcoming
# rather than the startup briefing).
def upcoming(
    days: int = 7, include_muted: bool = False, *, now: datetime | None = None
) -> list[dict]:
    now = now or datetime.now(TZ)
    today = now.date()
    tasks = store.list_tasks(
        start=today.isoformat(),
        end=(today + timedelta(days=days)).isoformat(),
        include_muted=include_muted,
        now=now,
    )
    return [
        _item(t, "days_away", (datetime.fromisoformat(t.due_date).date() - today).days)
        for t in tasks
    ]


def update(item_id: int, **fields) -> bool:
    unknown = set(fields) - set(_COLUMNS)
    if unknown:
        raise ValueError(f"cannot update {sorted(unknown)[0]}")
    if not fields:
        return False
    try:
        store.update(item_id, **{_COLUMNS[k]: v for k, v in fields.items()})
    except TaskNotFound:
        return False
    return True


# the user can tell the model that a certain task is complete
def complete(item_id: int) -> bool:
    try:
        store.complete(item_id)
    except (TaskNotFound, OpenSubtasks):  # open subtasks: nothing changed, so report False
        return False
    return True


# mute a notification
def mute(item_id: int, days: int = 3) -> bool:
    return store.mute(item_id, days)


# get overdue assignments
def overdue(*, now: datetime | None = None) -> list[dict]:
    # Compare dates, not datetimes: stored dates are "YYYY-MM-DD", and as strings
    # "2026-10-04" < "2026-10-04T17:00..." would make anything due today look overdue.
    today = (now or datetime.now(TZ)).date()
    tasks = store.list_tasks(overdue_before=today.isoformat())
    return [
        _item(t, "days_overdue", (today - datetime.fromisoformat(t.due_date).date()).days)
        for t in tasks
    ]
