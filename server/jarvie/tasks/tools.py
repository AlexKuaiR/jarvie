"""Voice tools for the task store: to-dos, assignments, exams, and recurring chores."""

import sqlite3
from datetime import date, datetime, timedelta

from pipecat.services.llm_service import FunctionCallParams

from ..config import TZ
from . import store
from .recurrence import describe, parse_rule
from .store import OpenSubtasks, Task, TaskError, TaskNotFound

UNDATED_LIMIT = 5
_WEEKDAYS = ["mon", "tue", "wed", "thu", "fri", "sat", "sun"]


def item_dict(task: Task, today: date | None = None) -> dict:
    """The one shape every task takes when handed to the model."""
    today = today or datetime.now(TZ).date()
    item = {
        "id": task.id,
        "title": task.title,
        "kind": task.kind,
        "course": task.course,
        "notes": task.notes,
        "priority": task.priority,
        "due_date": task.due_date,
        "due_time": task.due_time,
        "parent_id": task.parent_id,
        "recurs": None
        if task.series_id is None
        else describe(store.get_series(task.series_id).rule),
        "weight": task.weight,
    }
    if task.due_date:
        item["days_away"] = (date.fromisoformat(task.due_date) - today).days
    return item


def undated_tasks(limit: int) -> list[Task]:
    """Open, undated, top-level tasks: priority first, then id."""
    found = store.list_tasks(undated=True)  # already ordered by priority, id
    return [t for t in found if t.parent_id is None][:limit]


def repeat_rule(
    repeat: str | None, every: int | None, weekdays: list[str] | None, day_of_month: int | None
) -> dict | None:
    """Flat voice parameters to a rule dict; raises ValueError on bad input."""
    if repeat is None:
        if every is not None or weekdays or day_of_month is not None:
            raise ValueError("every, weekdays and day_of_month need repeat")
        return None
    rule: dict = {"freq": repeat, "interval": 1 if every is None else every}
    if weekdays is not None:
        names = [d.lower() for d in weekdays]
        unknown = [d for d in names if d not in _WEEKDAYS]
        if unknown:
            raise ValueError(
                f"unknown weekday {unknown[0]!r}; use mon, tue, wed, thu, fri, sat, sun"
            )
        rule["weekdays"] = [_WEEKDAYS.index(d) for d in names]
    if day_of_month is not None:
        rule["day"] = day_of_month
    return parse_rule(rule)


async def _reply_error(params: FunctionCallParams, exc: Exception, **extra) -> None:
    message = "not found" if isinstance(exc, TaskNotFound) else str(exc)
    await params.result_callback({**extra, "error": message})


async def get_tasks(params: FunctionCallParams, days: int = 7, include_undated: bool = True):
    """Get the user's tasks, assignments, exams, and what's coming up.

    Call this for any question about to-dos, due dates, tests, or what's on the list.
    Always call it rather than guessing. Each item's id is what update_task,
    complete_task, mute_task and cancel_task need; ids only come from this tool
    or from a task you just added.

    "items" are dated tasks from today through the horizon. "overdue" are past due and
    not finished: mention them and ask if the user finished; if so, call complete_task.
    "undated" are a few tasks with no date. A subtask carries its parent's id as
    parent_id. A recurring task has "recurs" text such as "every Sunday".

    Args:
        days: How many days ahead to look.
        include_undated: Include tasks that have no due date.
    """
    try:
        today = datetime.now(TZ).date()
        upcoming = store.list_tasks(
            start=today.isoformat(), end=(today + timedelta(days=days)).isoformat()
        )
        late = store.list_tasks(overdue_before=today.isoformat())
        undated = undated_tasks(UNDATED_LIMIT) if include_undated else []
        result = {
            "found": bool(upcoming or late or undated),
            "items": [item_dict(t, today) for t in upcoming],
            "overdue": [item_dict(t, today) for t in late],
            "undated": [item_dict(t, today) for t in undated],
        }
    except (ValueError, TaskError) as exc:
        await _reply_error(params, exc)
        return
    await params.result_callback(result)


async def add_task(
    params: FunctionCallParams,
    title: str,
    due_date: str | None = None,
    due_time: str | None = None,
    kind: str = "task",
    priority: int = 2,
    parent_id: int | None = None,
    repeat: str | None = None,
    every: int | None = None,
    weekdays: list[str] | None = None,
    day_of_month: int | None = None,
    course: str | None = None,
    notes: str | None = None,
    weight: float | None = None,
    prep_hours_needed: float | None = None,
):
    """Add a task, assignment, exam, or recurring chore to the user's list.

    Call this when the user mentions something to do or something due that isn't
    already tracked, e.g. "I have a chem midterm on the 24th", "remind me to email
    my advisor Friday", "every Sunday I do laundry".

    Resolve relative dates yourself from today's date in the system message. If the
    user corrects themselves, act on their final wording. If the date is vague, such
    as "sometime next week", ask; never guess. A task with no date is fine: leave
    due_date empty. Only fill optional fields the user mentioned. Use priority 1 only
    when the user signals urgency.

    Recurring tasks do not send reminders yet, so never promise a notification. The
    task shows up when the user asks or at the start of a session. After adding, read
    back the stored date from the result in a few words.

    To break a task into steps, call this once per step with parent_id set to the
    parent's id; a subtask can't repeat. When the user names a task to break up
    ("split the lab report into..."), assume it is already on the list and call
    get_tasks first to find its id, even if you haven't seen it in this conversation.
    Add the parent only if get_tasks doesn't have it. Never guess an id.

    Args:
        title: Short label, e.g. "Email Professor Lee".
        due_date: ISO 8601, "YYYY-MM-DD". Leave out when there is no date.
        due_time: "HH:MM" in 24-hour time. Needs a due_date.
        kind: "task", "exam", "assignment", or "application".
        priority: 1 urgent, 2 normal, 3 low.
        parent_id: Id of the task this is a step of.
        repeat: "daily", "weekly", "monthly", or "yearly" for a recurring task.
        every: Repeat interval, e.g. 2 with "weekly" for every other week.
        weekdays: With "weekly": lowercase three-letter days, "mon" through "sun".
        day_of_month: With "monthly": the day number, 1 through 31.
        course: Course name or code, e.g. "CHEM 101".
        notes: Details in the user's own words.
        weight: Fraction of the course grade, e.g. 0.25 for 25%.
        prep_hours_needed: The user's estimate of study hours needed.
    """
    try:
        task_id = store.add(
            title,
            kind=kind,
            due_date=due_date,
            due_time=due_time,
            priority=priority,
            course=course,
            notes=notes,
            weight=weight,
            prep_hours_needed=prep_hours_needed,
            parent_id=parent_id,
            repeat=repeat_rule(repeat, every, weekdays, day_of_month),
        )
        added = item_dict(store.get(task_id))
    except (ValueError, TaskError) as exc:
        await _reply_error(params, exc)
        return
    await params.result_callback({"added": True, "task": added})


async def update_task(
    params: FunctionCallParams,
    item_id: int,
    title: str | None = None,
    due_date: str | None = None,
    due_time: str | None = None,
    kind: str | None = None,
    priority: int | None = None,
    course: str | None = None,
    notes: str | None = None,
    weight: float | None = None,
    prep_hours_needed: float | None = None,
    repeat: str | None = None,
    every: int | None = None,
    weekdays: list[str] | None = None,
    day_of_month: int | None = None,
):
    """Change details of a task that already exists.

    Call this when something about a tracked task changes: the date moved, the
    priority changed, the repeat schedule changed. "The midterm got pushed to the
    18th", "make that urgent", "do laundry every other Sunday instead".

    Only pass the fields that are changing. A passed field replaces the old value, so
    for notes write the full new text. Resolve relative dates from today's date in the
    system message and act on the user's final wording. Passing repeat changes the
    schedule of a recurring task; it can't make a one-off task recur.

    Use the id from get_tasks. If you don't have one, call get_tasks first. If it's
    unclear which task they mean, ask. Read back the stored date from the result.

    Args:
        item_id: The task's id.
        title: New short label.
        due_date: ISO 8601, "YYYY-MM-DD".
        due_time: "HH:MM" in 24-hour time.
        kind: "task", "exam", "assignment", or "application".
        priority: 1 urgent, 2 normal, 3 low.
        course: Course name or code.
        notes: The full new notes.
        weight: Fraction of the course grade, e.g. 0.25 for 25%.
        prep_hours_needed: The user's estimate of study hours needed.
        repeat: New schedule: "daily", "weekly", "monthly", or "yearly".
        every: Repeat interval, used with repeat.
        weekdays: With "weekly": lowercase three-letter days, "mon" through "sun".
        day_of_month: With "monthly": the day number, 1 through 31.
    """
    fields = {
        k: v
        for k, v in {
            "title": title,
            "due_date": due_date,
            "due_time": due_time,
            "kind": kind,
            "priority": priority,
            "course": course,
            "notes": notes,
            "weight": weight,
            "prep_hours_needed": prep_hours_needed,
        }.items()
        if v is not None
    }
    try:
        rule = repeat_rule(repeat, every, weekdays, day_of_month)
        task = store.get(item_id)
        if rule is not None and (task.series_id is None or task.status != "open"):
            raise ValueError("only an open recurring task can change its schedule")
        if fields:
            store.update(item_id, **fields)
        elif rule is None:
            raise ValueError("nothing to update")
        if rule is not None:
            store.update_series(item_id, rule)
        updated = item_dict(store.get(item_id))
    except sqlite3.IntegrityError:
        await params.result_callback(
            {"error": "that change collides with another occurrence of the same task"}
        )
        return
    except (ValueError, TaskError) as exc:
        await _reply_error(params, exc)
        return
    await params.result_callback({"updated": True, "task": updated})


async def complete_task(params: FunctionCallParams, item_id: int, include_subtasks: bool = False):
    """Mark a task as finished so it stops appearing in reminders.

    Call this when the user says they've done something: "I finished the essay",
    "took the midterm", "I did laundry". This is different from mute_task: complete
    means the work is done, mute means the user just doesn't want to hear about it now.

    Use the id from get_tasks. If you don't have one, call get_tasks first.

    For a recurring task, "next" is the following occurrence; tell the user its date.
    If the result has "open_subtasks", nothing was changed: ask the user whether to
    finish those too, and only if they say yes call this again with include_subtasks
    true.

    Args:
        item_id: The task's id.
        include_subtasks: Also finish the task's open subtasks. Only after the user agrees.
    """
    try:
        nxt = store.complete(item_id, include_subtasks=include_subtasks)
    except OpenSubtasks as exc:
        subtasks = [item_dict(store.get(i)) for i in exc.open_ids]
        await params.result_callback({"completed": False, "open_subtasks": subtasks})
        return
    except (ValueError, TaskError) as exc:
        await _reply_error(params, exc, completed=False)
        return
    await params.result_callback({"completed": True, "next": nxt and item_dict(nxt)})


async def mute_task(params: FunctionCallParams, item_id: int, days: int = 3):
    """Stop reminding the user about a specific task for a few days.

    Call this when the user acknowledges a task: "got it", "I know about that one",
    "stop reminding me about the midterm". If they say they finished it, call
    complete_task instead.

    Use the id from get_tasks. If you don't have one, call get_tasks first.

    Args:
        item_id: The task's id.
        days: How many days to stay quiet. Use 0 to un-mute.
    """
    try:
        ok = store.mute(item_id, days)
    except (ValueError, TaskError) as exc:
        await _reply_error(params, exc, muted=False)
        return
    await params.result_callback({"muted": ok})


async def cancel_task(params: FunctionCallParams, item_id: int, stop_series: bool = False):
    """Drop a task the user no longer needs to do.

    Call this when the user says to forget a task: "scratch that", "I don't need to
    do it anymore". This is different from complete_task, which means it was done.

    Cancelling one occurrence of a recurring task only skips it; "next" is the
    following occurrence, so tell the user its date. Set stop_series true only when
    the user wants the repetition to end for good, e.g. "stop the laundry reminders
    altogether".

    Use the id from get_tasks. If you don't have one, call get_tasks first.

    Args:
        item_id: The task's id.
        stop_series: End the repetition of a recurring task instead of skipping one.
    """
    try:
        nxt = store.cancel(item_id, stop_series=stop_series)
    except (ValueError, TaskError) as exc:
        await _reply_error(params, exc, cancelled=False)
        return
    await params.result_callback({"cancelled": True, "next": nxt and item_dict(nxt)})


TASK_TOOLS = [get_tasks, add_task, update_task, complete_task, mute_task, cancel_task]
