import ast
import asyncio
from datetime import datetime, timedelta
from pathlib import Path

import pytest
from pipecat.processors.aggregators.llm_context import LLMContext

from jarvie import tasks
from jarvie.config import TZ
from jarvie.tasks.tools import (
    TASK_TOOLS,
    add_task,
    cancel_task,
    complete_task,
    get_tasks,
    mute_task,
    update_task,
)

pytestmark = pytest.mark.usefixtures("temp_db")

ITEM_KEYS = {
    "id",
    "title",
    "kind",
    "course",
    "notes",
    "priority",
    "due_date",
    "due_time",
    "parent_id",
    "recurs",
    "weight",
}


class FakeParams:
    def __init__(self):
        self.result = None

    async def result_callback(self, result):
        self.result = result


def call(tool, **kwargs) -> dict:
    params = FakeParams()
    asyncio.run(tool(params, **kwargs))
    return params.result


def in_days(n: int) -> str:
    return (datetime.now(TZ).date() + timedelta(days=n)).isoformat()


def task_count() -> int:
    return len(tasks.list_tasks(status=None))


# --- registration and schema ---------------------------------------------------


def test_task_tool_schemas_required_fields():
    schemas = LLMContext(tools=TASK_TOOLS).tools.standard_tools
    assert {s.name: s.required for s in schemas} == {
        "get_tasks": [],
        "add_task": ["title"],
        "update_task": ["item_id"],
        "complete_task": ["item_id"],
        "mute_task": ["item_id"],
        "cancel_task": ["item_id"],
    }


def test_bot_registers_task_tools():
    # Parse bot.py instead of importing it: importing loads server/.env.
    source = (Path(__file__).resolve().parent.parent / "bot.py").read_text()
    starred = [
        n.value.id
        for n in ast.walk(ast.parse(source))
        if isinstance(n, ast.Starred) and isinstance(n.value, ast.Name)
    ]
    assert "TASK_TOOLS" in starred
    assert "from jarvie.tasks.tools import TASK_TOOLS" in source
    assert "task titles" in source and "deadline" not in source


# --- get_tasks -----------------------------------------------------------------


def test_get_tasks_empty():
    assert call(get_tasks) == {"found": False, "items": [], "overdue": [], "undated": []}


def test_get_tasks_separates_items_overdue_and_undated_with_item_shape():
    late = tasks.add("Chem homework", due_date=in_days(-2))
    soon = tasks.add("Essay", kind="assignment", due_date=in_days(3), due_time="09:30", course="E1")
    far = tasks.add("Far", due_date=in_days(30))
    floating = tasks.add("Desk")
    step = tasks.add("Step", parent_id=floating)
    weekly = tasks.add("Laundry", due_date=in_days(0), repeat={"freq": "weekly", "weekdays": [0]})

    got = call(get_tasks)
    assert got["found"] is True
    assert [i["id"] for i in got["overdue"]] == [late]
    assert far not in [i["id"] for i in got["items"]]
    assert [i["id"] for i in got["undated"]] == [floating]  # subtasks stay out of undated
    essay = next(i for i in got["items"] if i["id"] == soon)
    assert set(essay) == ITEM_KEYS | {"days_away"}
    assert (essay["days_away"], essay["due_time"], essay["course"]) == (3, "09:30", "E1")
    assert got["overdue"][0]["days_away"] == -2
    assert "days_away" not in got["undated"][0]
    assert weekly in [i["id"] for i in got["items"]]
    # A dated subtask shows its parent.
    tasks.update(step, due_date=in_days(1))
    assert next(i for i in call(get_tasks)["items"] if i["id"] == step)["parent_id"] == floating


def test_get_tasks_found_with_only_overdue_and_undated_options():
    tasks.add("Chem homework", due_date=in_days(-1))
    for n in range(7):
        tasks.add(f"Floating {n}", priority=3 if n == 6 else 2)
    got = call(get_tasks)
    assert got["found"] is True and got["items"] == []
    assert [i["title"] for i in got["undated"]] == [f"Floating {n}" for n in range(5)]
    assert call(get_tasks, include_undated=False)["undated"] == []


def test_get_tasks_includes_muted_but_overdue_is_by_date():
    muted = tasks.add("Lab report", due_date=in_days(4))
    tasks.mute(muted, 3)
    today = tasks.add("Due today", due_date=in_days(0))
    done = tasks.add("Done", due_date=in_days(-2))
    tasks.complete(done)
    got = call(get_tasks)
    assert [i["id"] for i in got["items"]] == [today, muted]
    # Due today is not overdue, even though "today" sorts before a timed datetime.
    assert got["overdue"] == []


# --- add_task ------------------------------------------------------------------


def test_add_task_returns_stored_item():
    result = call(add_task, title="Email Lee", due_date=in_days(2), priority=1, course="BIO")
    assert result["added"] is True
    assert set(result["task"]) == ITEM_KEYS | {"days_away"}
    assert result["task"]["due_date"] == in_days(2) and result["task"]["priority"] == 1
    assert tasks.get(result["task"]["id"]).course == "BIO"


def test_add_task_without_date_and_with_prep_hours():
    result = call(add_task, title="Desk", prep_hours_needed=2.0)
    assert result["task"]["due_date"] is None and "days_away" not in result["task"]
    assert tasks.get(result["task"]["id"]).prep_hours_needed == 2.0


def test_add_task_flat_repeat_creates_recurring_task():
    weekly = call(add_task, title="Laundry", repeat="weekly", weekdays=["sun"])["task"]
    assert weekly["recurs"] == "every Sunday"
    assert datetime.fromisoformat(weekly["due_date"]).weekday() == 6
    monthly = call(add_task, title="Rent", repeat="monthly", day_of_month=1, every=2)["task"]
    assert monthly["recurs"] == "every 2 months on the 1st"
    assert tasks.get_series(tasks.get(monthly["id"]).series_id).rule["day"] == 1
    assert call(add_task, title="Birthday", repeat="yearly", due_date=in_days(1))["task"]["recurs"]
    assert call(add_task, title="Water", repeat="daily")["task"]["recurs"] == "every day"


@pytest.mark.parametrize(
    "kwargs",
    [
        {"due_date": "next friday"},
        {"due_date": "2026-13-40"},
        {"priority": 4},
        {"repeat": "weekly", "weekdays": ["funday"]},
        {"repeat": "weekly"},
        {"repeat": "fortnightly"},
        {"repeat": "daily", "every": 0},
        {"repeat": "monthly", "day_of_month": 40},
        {"weekdays": ["mon"]},
        {"every": 2},
        {"every": 1},
        {"due_time": "09:00"},
        {"kind": "chore"},
        {"parent_id": 9999},
    ],
)
def test_add_task_bad_input_returns_error_and_writes_nothing(kwargs):
    result = call(add_task, title="Bad", **kwargs)
    assert set(result) == {"error"} and result["error"]
    assert task_count() == 0
    with tasks.store._read() as conn:
        assert conn.execute("SELECT COUNT(*) FROM task_series").fetchone()[0] == 0


def test_a_due_date_in_the_wrong_year_is_refused_but_recent_overdue_is_not():
    refused = call(add_task, title="Dentist form", due_date=in_days(-360))
    assert set(refused) == {"error"}
    assert "check the year" in refused["error"] and in_days(0) in refused["error"]
    assert task_count() == 0
    item = call(add_task, title="Essay", due_date=in_days(-180))["task"]["id"]
    assert "check the year" in call(update_task, item_id=item, due_date=in_days(-181))["error"]
    assert tasks.get(item).due_date == in_days(-180)


def test_add_task_subtask_of_parent_and_repeat_conflict():
    parent = tasks.add("Lab report")
    sub = call(add_task, title="Outline", parent_id=parent)["task"]
    assert sub["parent_id"] == parent
    assert "error" in call(add_task, title="Nope", parent_id=parent, repeat="daily")


def test_weekday_names_are_case_insensitive():
    assert call(add_task, title="Gym", repeat="weekly", weekdays=["Mon", "WED"])["task"]["recurs"]


# --- update_task ---------------------------------------------------------------


def test_update_task_changes_only_passed_fields():
    item = tasks.add("Midterm 1", due_date="2099-01-10", course="CHEM")
    result = call(update_task, item_id=item, due_date="2099-01-12")
    assert result["updated"] is True
    assert (result["task"]["title"], result["task"]["due_date"]) == ("Midterm 1", "2099-01-12")
    assert tasks.get(item).course == "CHEM"


def test_update_task_errors():
    item = tasks.add("Quiz", due_date=in_days(2))
    assert call(update_task, item_id=9999, title="x") == {"error": "not found"}
    assert "error" in call(update_task, item_id=item)  # nothing to change
    assert "error" in call(update_task, item_id=item, due_date="soon")
    assert "error" in call(update_task, item_id=item, priority=9)
    assert "error" in call(update_task, item_id=item, repeat="weekly", weekdays=["mon"])
    assert "error" in call(update_task, item_id=item, repeat="weekly", weekdays=["xyz"])
    assert tasks.get(item).due_date == in_days(2) and tasks.get(item).revision == 1


def test_update_task_repeat_changes_series_rule():
    item = tasks.add("Laundry", due_date=in_days(0), repeat={"freq": "weekly", "weekdays": [6]})
    result = call(update_task, item_id=item, repeat="weekly", every=2, weekdays=["sat"])
    assert result["task"]["recurs"] == "every 2 weeks on Saturday"
    rule = tasks.get_series(tasks.get(item).series_id).rule
    assert (rule["interval"], rule["weekdays"]) == (2, [5])
    # A title change alongside keeps working.
    both = call(update_task, item_id=item, title="Wash", repeat="daily")
    assert both["task"]["title"] == "Wash" and both["task"]["recurs"] == "every day"


def test_update_task_date_collision_returns_error_instead_of_raising():
    item = tasks.add("Laundry", due_date=in_days(0), repeat={"freq": "weekly", "weekdays": [0]})
    first_date = tasks.get(item).due_date  # the store may snap it to the rule
    nxt = call(complete_task, item_id=item)["next"]
    result = call(update_task, item_id=nxt["id"], due_date=first_date)
    assert set(result) == {"error"} and result["error"]
    assert tasks.get(nxt["id"]).due_date == nxt["due_date"]


# --- complete_task -------------------------------------------------------------


def test_complete_task_clears_overdue_and_returns_no_next():
    item = tasks.add("Chem homework", due_date=in_days(-2))
    assert call(complete_task, item_id=item) == {"completed": True, "next": None}
    assert call(get_tasks)["overdue"] == []


def test_complete_task_returns_next_occurrence():
    item = tasks.add("Laundry", due_date=in_days(0), repeat={"freq": "daily"})
    result = call(complete_task, item_id=item)
    assert result["completed"] is True
    assert result["next"]["title"] == "Laundry" and result["next"]["id"] != item
    assert result["next"]["due_date"] == in_days(1) and result["next"]["recurs"] == "every day"


def test_complete_task_with_open_subtasks_changes_nothing_until_confirmed():
    parent = tasks.add("Lab report")
    subs = [tasks.add("Outline", parent_id=parent), tasks.add("Draft", parent_id=parent)]
    result = call(complete_task, item_id=parent)
    assert result["completed"] is False
    assert [i["id"] for i in result["open_subtasks"]] == subs
    assert {tasks.get(i).status for i in [parent, *subs]} == {"open"}

    done = call(complete_task, item_id=parent, include_subtasks=True)
    assert done == {"completed": True, "next": None}
    assert {tasks.get(i).status for i in [parent, *subs]} == {"done"}


def test_complete_task_unknown_id_reports_not_found():
    assert call(complete_task, item_id=9999) == {"completed": False, "error": "not found"}


# --- mute_task and cancel_task -------------------------------------------------


def test_mute_task_hides_it_from_the_briefing_not_from_get_tasks():
    item = tasks.add("Lab report", due_date=in_days(4))
    assert call(mute_task, item_id=item) == {"muted": True}
    assert tasks.list_tasks(include_muted=False) == []
    assert [i["id"] for i in call(get_tasks)["items"]] == [item]
    assert call(mute_task, item_id=item, days=0) == {"muted": True}
    assert len(tasks.list_tasks(include_muted=False)) == 1


def test_mute_task_unknown_id():
    assert call(mute_task, item_id=9999) == {"muted": False}


def test_mute_hides_unless_due_within_a_day():
    later = tasks.add("Later", due_date=in_days(5))
    tomorrow = tasks.add("Tomorrow", due_date=in_days(1))
    call(mute_task, item_id=later)
    call(mute_task, item_id=tomorrow)
    assert [t.id for t in tasks.list_tasks(include_muted=False)] == [tomorrow]


def test_cancel_task_plain_and_unknown():
    item = tasks.add("Desk")
    assert call(cancel_task, item_id=item) == {"cancelled": True, "next": None}
    assert tasks.get(item).status == "cancelled"
    assert call(cancel_task, item_id=9999) == {"cancelled": False, "error": "not found"}


def test_cancel_occurrence_skips_to_next_and_stop_series_ends_it():
    item = tasks.add("Laundry", due_date=in_days(0), repeat={"freq": "daily"})
    skipped = call(cancel_task, item_id=item)
    assert skipped["cancelled"] is True and skipped["next"]["due_date"] == in_days(1)
    nxt = skipped["next"]["id"]
    series = tasks.get(nxt).series_id

    ended = call(cancel_task, item_id=nxt, stop_series=True)
    assert ended == {"cancelled": True, "next": None}
    assert tasks.get_series(series).active is False
    assert tasks.list_tasks() == []
