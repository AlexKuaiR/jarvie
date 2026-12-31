import asyncio
import re
from datetime import datetime, timedelta

import pytest
from pipecat.processors.aggregators.llm_context import LLMContext

from jarvie import calendar, jobs, note, tasks, tools
from jarvie.config import TZ
from jarvie.tasks.tools import CALENDAR_TOOLS, TASK_TOOLS

pytestmark = pytest.mark.usefixtures("temp_db")


class FakeParams:
    """Stands in for Pipecat's FunctionCallParams: just records what the tool reports back."""

    def __init__(self):
        self.result = None

    async def result_callback(self, result):
        self.result = result


def call(tool, **kwargs) -> dict:
    """Run an async tool to completion and return what it reported.

    The tools are async; asyncio.run drives one without needing a pytest plugin.
    """
    params = FakeParams()
    asyncio.run(tool(params, **kwargs))
    return params.result


def in_days(n: int) -> str:
    return (datetime.now(TZ).date() + timedelta(days=n)).isoformat()


# --- what the LLM sees -------------------------------------------------------


def test_tool_schemas_required_fields():
    # Pipecat builds each tool's schema from its signature: no default = required.
    schemas = LLMContext(tools=tools.ALL_TOOLS).tools.standard_tools
    required = {s.name: s.required for s in schemas}
    assert required == {
        "list_reminders": [],
        "create_reminder": ["message"],
        "change_reminder": ["action", "reminder_id", "revision"],
        "get_events": [],
        "get_daily_briefing": [],
        "get_note": [],
        "add_note": ["text"],
        "update_note": ["item_id"],
        "complete_note": ["item_id"],
        "find_papers": ["query"],
        "find_paper_by_doi": ["doi"],
        "search_papers": ["query"],
        "get_paper": ["paper_id"],
        "add_paper_note": ["paper_id", "text"],
    }


# --- briefing ----------------------------------------------------------------


def test_briefing_none_when_nothing_due():
    assert tools.briefing() is None


def test_briefing_mentions_upcoming_item():
    tasks.add("Midterm 1", due_date=in_days(7))
    tasks.add("Midterm 2", due_date=in_days(8))
    brief = tools.briefing()
    assert brief is not None
    assert "Midterm 1" in brief
    assert "Midterm 2" not in brief
    assert "mute_task" in brief
    # Finishing an upcoming item should complete it, not just mute it.
    assert "complete_task" in brief


def test_briefing_mentions_overdue_item():
    tasks.add("Chem homework", due_date=in_days(-3))
    brief = tools.briefing()
    assert "Chem homework" in brief
    assert "complete_task" in brief


def test_briefing_asks_to_mention_upcoming_alongside_overdue():
    # Regression: with both kinds present, only the overdue part told the model to
    # speak, so the upcoming item was never brought up.
    tasks.add("Chem homework", due_date=in_days(-3))
    tasks.add("Data 88 project", due_date=in_days(5))
    brief = tools.briefing()
    assert "Chem homework" in brief
    assert "Data 88 project" in brief
    assert "Mention at most the two most urgent" in brief


def test_briefing_names_only_registered_tools():
    tasks.add("Chem homework", due_date=in_days(-3))
    tasks.add("Data 88 project", due_date=in_days(5))
    registered = {f.__name__ for f in tools.ALL_TOOLS + TASK_TOOLS + CALENDAR_TOOLS}
    text = tools.briefing() + tools.get_daily_briefing.__doc__
    verbs = "get|add|update|complete|mute|cancel|find|search|recall|propose|confirm|check"
    named = set(re.findall(rf"\b(?:(?:{verbs})_[a-z_]+|[a-z_]+_task)\b", text))
    assert {"complete_task", "mute_task"} <= named <= registered


def test_briefing_ranks_priority_one_first_then_soonest():
    tasks.add("Later", due_date=in_days(2))
    tasks.add("Soon", due_date=in_days(1))
    tasks.add("Urgent far", due_date=in_days(6), priority=1)
    brief = tools.briefing()
    assert brief.index("Urgent far") < brief.index("Soon") < brief.index("Later")


def test_briefing_hides_mute_unless_due_within_a_day():
    later = tasks.add("Later one", due_date=in_days(5))
    tomorrow = tasks.add("Tomorrow one", due_date=in_days(1))
    tasks.mute(later, 3)
    tasks.mute(tomorrow, 3)
    brief = tools.briefing()
    assert "Tomorrow one" in brief and "Later one" not in brief


def test_reconnect_briefing_reports_job_counts_without_calendar_or_external_text(monkeypatch):
    def unexpected_calendar(*_):
        pytest.fail("startup contacted the calendar")

    monkeypatch.setattr(calendar, "agenda_events", unexpected_calendar)
    finished = jobs.enqueue("discover_postings")
    jobs.finish(finished, {"summary": "Result text from an external source"})
    failed = jobs.enqueue("find_contacts")
    jobs.fail(failed, "Provider-specific error")

    brief = tools.briefing()
    assert brief is not None
    assert "1 finished and 1 failed" in brief
    assert "Result text" not in brief
    assert "Provider-specific error" not in brief


def test_daily_briefing_tool_returns_local_items_and_reports_calendar_failure(monkeypatch):
    def offline(*_):
        raise ConnectionError("calendar unavailable")

    monkeypatch.setattr(calendar, "agenda_events", offline)
    item_id = tasks.add("Assignment", due_date=in_days(0))
    result = call(tools.get_daily_briefing)
    assert [(item["source"], item["id"]) for item in result["items"]] == [("task", item_id)]
    assert result["calendar_available"] is False
    assert call(tools.get_daily_briefing, days=8) == {"error": "days must be between 1 and 7"}


# --- get_events (calendar faked out; no Google calls) ------------------------


def test_get_events_asks_for_the_right_day(monkeypatch):
    seen = {}

    event = {
        "id": "abc",
        "title": "Chem lecture",
        "start": "s",
        "end": "e",
        "location": None,
        "all_day": False,
        "declined": False,
    }

    def fake_agenda_events(start, end):
        seen["start"], seen["end"] = start, end
        return [{**event, "etag": '"1"', "href": "https://calendar.google.com/x"}]

    monkeypatch.setattr(calendar, "agenda_events", fake_agenda_events)

    result = call(tools.get_events, day_offset=1)

    tomorrow = datetime.now(TZ).date() + timedelta(days=1)
    assert result == {
        "date": tomorrow.isoformat(),
        "found": True,
        "events": [event],
    }
    assert seen["start"].date() == tomorrow
    assert seen["start"].hour == 0
    assert seen["end"] - seen["start"] == timedelta(days=1)


def test_get_events_reports_calendar_failure(monkeypatch):
    def broken(start, end):
        raise RuntimeError("token expired")

    monkeypatch.setattr(calendar, "agenda_events", broken)

    assert call(tools.get_events) == {"found": False, "error": "Calendar unavailable."}


def test_get_note_lists_open_notes():
    new_id = note.add("log wake word misses")
    result = call(tools.get_note)
    assert result["found"] is True
    assert [item["id"] for item in result["items"]] == [new_id]


def test_get_note_bad_status_returns_error_instead_of_raising():
    result = call(tools.get_note, status="pending")
    assert "error" in result
    assert "pending" in result["error"]
