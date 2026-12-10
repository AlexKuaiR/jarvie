"""Dashboard pages for tasks and for confirming calendar changes."""

import logging
import math
import sqlite3
from collections import defaultdict
from dataclasses import replace
from datetime import datetime, timedelta, timezone
from urllib.parse import quote

from fastapi import FastAPI, Form, HTTPException, Request
from fastapi.responses import HTMLResponse, RedirectResponse, Response

from ..calendar import CalendarConflict, CalendarNotAuthorized
from ..config import TZ
from ..dashboard import NAV, back, render
from . import changes, store
from .recurrence import describe
from .tools import repeat_rule

log = logging.getLogger(__name__)

STALE = "Conflict: this task changed since you opened it. Nothing was saved."
BUSY = "this change is already being applied; refresh in a moment"
WEEKDAYS = ("mon", "tue", "wed", "thu", "fri", "sat", "sun")
GROUPS = ("Overdue", "Today", "This week", "Later", "Undated")
FILTERS = ("open", "done", "all")
MUTE_DAYS = (1, 3, 7)
# Text inputs of the add and edit forms; every one is read as a string and parsed in _parse.
FIELDS = (
    "title",
    "kind",
    "due_date",
    "due_time",
    "priority",
    "course",
    "notes",
    "weight",
    "prep_hours_needed",
    "repeat",
    "every",
    "day_of_month",
)
BLANK = {"kind": "task", "priority": "2", "weekdays": []}


def _raw(form) -> dict:
    """The form as typed, so a rejected submit can be shown again unchanged."""
    raw = {k: str(form.get(k, BLANK.get(k, ""))) for k in FIELDS}
    raw["notes"] = raw["notes"].replace("\r\n", "\n")  # browsers submit CRLF line breaks
    raw["weekdays"] = [str(d) for d in form.getlist("weekdays")]
    return raw


def _number(raw: dict, key: str, cast: type[int] | type[float]):
    text = raw[key].strip()
    if not text:
        return None
    try:
        value = cast(text)
    except ValueError:
        raise ValueError(f"{key.replace('_', ' ')} must be a number") from None
    if not math.isfinite(value):
        raise ValueError(f"{key.replace('_', ' ')} must be a number")
    return value


def _parse(raw: dict) -> tuple[dict, dict | None]:
    """Typed fields for store.add/update and the repeat rule; raises ValueError on bad input."""

    def text(key: str) -> str | None:
        return raw[key].strip() or None

    fields = {
        "title": raw["title"].strip(),
        "kind": text("kind"),
        "due_date": text("due_date"),
        "due_time": text("due_time"),
        "priority": _number(raw, "priority", int),
        "course": text("course"),
        "notes": text("notes"),
        "weight": _number(raw, "weight", float),
        "prep_hours_needed": _number(raw, "prep_hours_needed", float),
    }
    rule = repeat_rule(
        text("repeat"),
        _number(raw, "every", int),
        raw["weekdays"] or None,
        _number(raw, "day_of_month", int),
    )
    return fields, rule


def _values(task: store.Task, rule: dict | None) -> dict:
    """The form values that describe the task as stored."""

    def show(value: object) -> str:
        return "" if value is None else str(value)

    f = {k: show(getattr(task, k)) for k in FIELDS if hasattr(task, k)}
    f |= {"repeat": "", "every": "", "day_of_month": "", "weekdays": []}
    if rule is not None:
        f["repeat"], f["every"] = rule["freq"], str(rule["interval"])
        f["day_of_month"] = show(rule.get("day"))
        f["weekdays"] = [WEEKDAYS[d] for d in rule.get("weekdays", [])]
    return f


def _input_type(value: str | None, kind: str) -> str:
    """A date or time input shows nothing for a malformed value, so a rejected one gets a text box."""
    value = value or ""  # templates pass an undefined value for a blank form
    fmt = "%Y-%m-%d" if kind == "date" else "%H:%M"
    try:
        # round-trip: strptime accepts unpadded "2026-1-5", which the date box can't show
        valid = datetime.strptime(value, fmt).strftime(fmt) == value
    except ValueError:
        valid = False
    return kind if valid or not value else "text"


def _is_muted(task: store.Task, now: datetime) -> bool:
    if task.status != "open" or not task.muted_until:
        return False
    until = datetime.fromisoformat(task.muted_until)
    return until.replace(tzinfo=until.tzinfo or TZ) > now  # migrated rows may lack an offset


def _stamp(iso: str) -> str:
    return datetime.fromisoformat(iso).astimezone(TZ).strftime("%a %b %d, %H:%M")


def _recent_changes() -> list[changes.Change]:
    try:
        return changes.recent(10)
    except Exception as e:  # the task list must render even if the change log can't be read
        log.warning("recent calendar changes unavailable: %s", type(e).__name__)
        return []


def _list_page(
    request: Request,
    status: str = "open",
    *,
    f: dict | None = None,
    error: str | None = None,
    status_code: int = 200,
) -> Response:
    status = status if status in FILTERS else "open"
    now = datetime.now(TZ)
    recurs: dict[int, str] = {}

    def row(task: store.Task) -> dict:
        if task.series_id is not None and task.series_id not in recurs:
            recurs[task.series_id] = describe(store.get_series(task.series_id).rule)
        return {
            "task": task,
            "recurs": recurs.get(task.series_id),
            "muted": _is_muted(task, now),
            "subs": [],
        }

    groups: list[tuple[str, list[dict]]] = []
    flat: list[dict] = []
    if status == "open":
        tasks = store.list_tasks()
        subs = defaultdict(list)
        for t in tasks:
            if t.parent_id is not None:
                subs[t.parent_id].append(row(t))
        today = now.date()
        week_end = (today + timedelta(days=7)).isoformat()
        bucket: dict[str, list[dict]] = {name: [] for name in GROUPS}
        for t in tasks:
            if t.parent_id is not None:
                continue
            if t.due_date is None:
                name = "Undated"
            elif t.due_date < today.isoformat():
                name = "Overdue"
            elif t.due_date == today.isoformat():
                name = "Today"
            else:
                name = "This week" if t.due_date <= week_end else "Later"
            bucket[name].append({**row(t), "subs": subs[t.id]})
        groups = [(name, rows) for name, rows in bucket.items() if rows]
    else:
        tasks = store.list_tasks(status="done" if status == "done" else None)
        tasks.sort(key=lambda t: datetime.fromisoformat(t.updated_at), reverse=True)
        flat = [row(t) for t in tasks]
    response = render(
        request,
        "tasks.html",
        "/tasks",
        task=None,
        status=status,
        filters=FILTERS,
        groups=groups,
        flat=flat,
        kinds=store.KINDS,
        weekdays=WEEKDAYS,
        input_type=_input_type,
        f=f,
        blank=BLANK,
        error=error,
        recent=_recent_changes(),
        stamp=_stamp,
    )
    response.status_code = status_code
    return response


def _detail_page(
    request: Request,
    task_id: int,
    *,
    error: str | None = None,
    f: dict | None = None,
    submitted: dict | None = None,
    form_revision: str | None = None,
    open_subs: list[store.Task] | None = None,
    step: dict | None = None,
    note: str | None = None,
    status_code: int = 200,
) -> Response:
    try:
        task = store.get(task_id)
        rule = None if task.series_id is None else store.get_series(task.series_id).rule
    except store.TaskNotFound:
        return back("/tasks", f"task {task_id} not found")
    now = datetime.now(TZ)
    response = render(
        request,
        "tasks.html",
        "/tasks",
        task=task,
        recurs=None if rule is None else describe(rule),
        repeating=rule is not None and task.status == "open",
        subs=store.list_tasks(status=None, parent_id=task_id),
        muted=_is_muted(task, now),
        f=f if f is not None else _values(task, rule),
        submitted=submitted,
        form_revision=form_revision if form_revision is not None else task.revision,
        open_subs=open_subs,
        step=step or {},
        kinds=store.KINDS,
        weekdays=WEEKDAYS,
        input_type=_input_type,
        mute_days=MUTE_DAYS,
        note=note,
        error=error,
    )
    response.status_code = status_code
    return response


def _after(task: store.Task) -> str:
    return "/tasks" if task.parent_id is None else f"/tasks/{task.parent_id}"


def _next_page(next_task: store.Task | None, task: store.Task, verb: str) -> RedirectResponse:
    """Where to land after closing a task: the next occurrence when it repeats."""
    if next_task is None:
        return back(_after(task))
    note = f"{verb}. Next due {next_task.due_date or 'with no date'}."
    return RedirectResponse(f"/tasks/{next_task.id}?note={quote(note)}", status_code=303)


def _schedule_values(task: store.Task) -> dict:
    now = datetime.now(TZ)
    next_hour = now.replace(minute=0, second=0, microsecond=0) + timedelta(hours=1)
    next_hour = next_hour.astimezone(timezone.utc).astimezone(TZ)  # skips a spring-forward gap
    return {
        "title": task.title,
        # with no due date, follow next_hour so that a late-night default isn't in the past
        "date": task.due_date or (now if task.due_time else next_hour).date().isoformat(),
        "start": task.due_time or next_hour.strftime("%H:%M"),
        "duration": str(
            60 if task.prep_hours_needed is None else round(task.prep_hours_needed * 60)
        ),
        "location": "",
    }


def _schedule_page(
    request: Request,
    task: store.Task,
    f: dict,
    *,
    error: str | None = None,
    status_code: int = 200,
) -> Response:
    response = render(
        request,
        "calendar_change.html",
        "/tasks",
        title="Schedule time",
        change=None,
        task=task,
        f=f,
        input_type=_input_type,
        error=error,
    )
    response.status_code = status_code
    return response


def _change(change_id: int) -> changes.Change:
    """The change, with a proposal past its expiry shown as expired; 404 when unknown."""
    try:
        change = changes.get(change_id)
    except (ValueError, OverflowError):  # OverflowError: an id too big for SQLite
        raise HTTPException(404, "no such calendar change") from None
    expired = datetime.now(TZ) >= datetime.fromisoformat(change.expires_at)
    return replace(change, status="expired") if change.status == "proposed" and expired else change


def _change_page(
    request: Request, change_id: int, *, error: str | None = None, status_code: int = 200
) -> Response:
    change = _change(change_id)
    task = None
    if change.task_id is not None:
        try:
            task = store.get(change.task_id)
        except store.TaskNotFound:
            pass
    response = render(
        request,
        "calendar_change.html",
        "/tasks",
        title="Calendar change",
        change=change,
        task=task,
        stamp=_stamp,
        error=error,
    )
    response.status_code = status_code
    return response


def add_routes(app: FastAPI) -> None:
    NAV.append(("/tasks", "Tasks"))

    @app.get("/tasks", response_class=HTMLResponse)
    def tasks_page(request: Request, status: str = "open", error: str | None = None):
        return _list_page(request, status, error=error)

    @app.post("/tasks")
    async def add_task(request: Request):
        form = await request.form()
        raw = _raw(form)
        parent_id = None
        try:
            if str(form.get("parent_id", "")).strip():
                parent_id = int(str(form["parent_id"]))
            fields, rule = _parse(raw)
            store.add(**fields, parent_id=parent_id, repeat=rule)
        except store.TaskNotFound as e:
            return back("/tasks", str(e))
        except (ValueError, store.TaskError) as e:
            if parent_id is not None:
                return _detail_page(request, parent_id, error=str(e), step=raw, status_code=400)
            return _list_page(request, f=raw, error=str(e), status_code=400)
        return back("/tasks" if parent_id is None else f"/tasks/{parent_id}")

    @app.get("/tasks/{task_id}", response_class=HTMLResponse)
    def inspect(request: Request, task_id: int, note: str | None = None, error: str | None = None):
        return _detail_page(request, task_id, note=note, error=error)

    @app.post("/tasks/{task_id}/edit")
    async def edit(request: Request, task_id: int):
        form = await request.form()
        raw = _raw(form)
        form_revision = str(form.get("revision", ""))
        try:
            task = store.get(task_id)
            repeating = task.series_id is not None and task.status == "open"
            try:
                revision = int(form_revision)
            except ValueError:
                raise ValueError("the form has no revision; reload the page") from None
            # A stale form must report a conflict, not a 400 from parsing or the status rules
            # below (voice may have completed the task since). store.update re-checks atomically.
            # shortcut: a check-then-act race window between this read and update_series;
            # close it if update_series ever takes expected_revision
            if task.revision != revision:
                raise store.TaskConflict(STALE)
            # Everything is parsed and checked before the first write, so bad input saves nothing.
            fields, rule = _parse(raw)
            if rule is not None and not repeating:
                raise ValueError("only an open recurring task can change its schedule")
            if repeating and rule is None:
                raise ValueError(
                    "a repeating task needs a repeat rule; use Stop repeating to end it"
                )
            if task.series_id is not None and fields["due_date"] is None:
                raise ValueError("an occurrence of a repeating task needs a due date")
            changed = {k: v for k, v in fields.items() if getattr(task, k) != v}
            if changed:
                store.update(task_id, expected_revision=revision, **changed)
            # The rule changes only after the field update succeeded, so a conflict saves nothing.
            if rule is not None and rule != store.get_series(task.series_id).rule:
                store.update_series(task_id, rule)
        except store.TaskConflict:
            return _detail_page(request, task_id, error=STALE, submitted=raw, status_code=409)
        except store.TaskNotFound as e:
            return back("/tasks", str(e))
        except sqlite3.IntegrityError:
            error = "that change collides with another occurrence of the same task"
            return _detail_page(
                request, task_id, error=error, f=raw, form_revision=form_revision, status_code=400
            )
        except (ValueError, store.TaskError) as e:
            return _detail_page(
                request, task_id, error=str(e), f=raw, form_revision=form_revision, status_code=400
            )
        return back(f"/tasks/{task_id}")

    @app.post("/tasks/{task_id}/complete")
    def complete(request: Request, task_id: int, include_subtasks: str = Form("")):
        try:
            task = store.get(task_id)
            nxt = store.complete(task_id, include_subtasks=include_subtasks == "1")
        except store.OpenSubtasks as e:
            error = f"Nothing changed: this task has {len(e.open_ids)} open steps."
            return _detail_page(
                request,
                task_id,
                error=error,
                open_subs=[store.get(i) for i in e.open_ids],
                status_code=409,
            )
        except (ValueError, store.TaskError) as e:
            return back("/tasks", str(e))
        return _next_page(nxt, task, "Completed")

    @app.post("/tasks/{task_id}/cancel")
    def cancel(
        request: Request,
        task_id: int,
        stop_series: str = Form(""),
        confirmed: str = Form(""),
    ):
        try:
            task = store.get(task_id)
            stopping = stop_series == "1"
            # Skipping one occurrence is cheap to undo; cancelling or ending a series is not.
            if (stopping or task.series_id is None) and confirmed != "yes":
                return _detail_page(
                    request, task_id, error="Tick the box to confirm.", status_code=400
                )
            nxt = store.cancel(task_id, stop_series=stopping)
        except (ValueError, store.TaskError) as e:
            return back("/tasks", str(e))
        return _next_page(nxt, task, "Skipped")

    @app.post("/tasks/{task_id}/mute")
    def mute(request: Request, task_id: int, days: int = Form()):
        if days not in (0, *MUTE_DAYS):
            return _detail_page(request, task_id, error="Mute for 1, 3 or 7 days.", status_code=400)
        if not store.mute(task_id, days):
            return back("/tasks", f"task {task_id} not found")
        return back(f"/tasks/{task_id}")

    @app.get("/tasks/{task_id}/schedule", response_class=HTMLResponse)
    def schedule_form(request: Request, task_id: int):
        try:
            task = store.get(task_id)
        except store.TaskNotFound as e:
            return back("/tasks", str(e))
        return _schedule_page(request, task, _schedule_values(task))

    @app.post("/tasks/{task_id}/schedule")
    def schedule(
        request: Request,
        task_id: int,
        title: str = Form(""),
        date: str = Form(""),
        start: str = Form(""),
        duration: str = Form(""),
        location: str = Form(""),
    ):
        try:
            task = store.get(task_id)
        except store.TaskNotFound as e:
            return back("/tasks", str(e))
        f = dict(title=title, date=date, start=start, duration=duration, location=location)

        def rejected(error: str, status_code: int) -> Response:
            return _schedule_page(request, task, f, error=error, status_code=status_code)

        try:
            begin = datetime.strptime(f"{date} {start}", "%Y-%m-%d %H:%M").replace(tzinfo=TZ)
            length = timedelta(minutes=int(duration))
            # added in UTC so that the duration holds across a daylight saving change
            end = (begin.astimezone(timezone.utc) + length).astimezone(TZ)
        except (ValueError, OverflowError):
            return rejected("give a date, a start time and a duration in minutes", 400)
        # a time the clocks skip over doesn't survive the round trip through UTC
        if begin.astimezone(timezone.utc).astimezone(TZ).time() != begin.time():
            return rejected("that start time is skipped by the daylight saving change", 400)
        try:
            change = changes.propose(
                "create",
                title=title.strip(),
                start=begin,
                end=end,
                location=location.strip() or None,
                # only the link: task notes never go to Google
                description=f"Task: http://localhost:7861/tasks/{task_id}",
                task_id=task_id,
            )
        except ValueError as e:
            return rejected(str(e), 400)
        except CalendarNotAuthorized as e:
            return rejected(str(e), 503)
        except Exception as e:  # reading conflicts can fail in Google, auth or network code
            log.warning("calendar proposal for task %s failed: %s", task_id, type(e).__name__)
            return rejected("couldn't reach the calendar; nothing was saved", 502)
        return back(f"/calendar-changes/{change.id}")

    @app.get("/calendar-changes/{change_id}", response_class=HTMLResponse)
    def calendar_change(request: Request, change_id: int):
        return _change_page(request, change_id)

    @app.post("/calendar-changes/{change_id}/confirm")
    def confirm_change(request: Request, change_id: int):
        before = _change(change_id).status  # 404 first: apply raises ValueError for an unknown id

        def rejected(error: str, status_code: int) -> Response:
            return _change_page(request, change_id, error=error, status_code=status_code)

        # apply would retry an interrupted create; the page refuses every in-progress change.
        # shortcut: two simultaneous confirms can both pass this check, and the client event id
        # still prevents a second event; close it if apply ever refuses in-progress creates
        if before == "applying":
            return rejected(BUSY, 409)
        try:
            changes.apply(change_id)
        except CalendarConflict as e:
            return rejected(str(e), 409)
        except CalendarNotAuthorized as e:
            return rejected(str(e), 503)
        except Exception as e:  # Google's error text is never shown or logged
            # apply raises ValueError to refuse a change, and calendar calls raise it too;
            # only a failed call turns a proposed change into a failed one
            if isinstance(e, ValueError) and not (
                before == "proposed" and changes.get(change_id).status == "failed"
            ):
                return rejected(BUSY if str(e) == changes.IN_PROGRESS else str(e), 409)
            log.warning("calendar change %s confirm failed: %s", change_id, type(e).__name__)
            return rejected("the calendar change failed", 502)
        return back(f"/calendar-changes/{change_id}")
