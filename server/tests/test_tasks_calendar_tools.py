"""Calendar voice tools: two-step changes gated on a real user turn. No Google calls."""

import ast
import asyncio
from datetime import datetime, timedelta
from pathlib import Path
from types import SimpleNamespace

import pytest
from loguru import logger
from openai.types.chat import ChatCompletionChunk
from pipecat.frames.frames import LLMContextFrame
from pipecat.processors.aggregators.llm_context import LLMContext
from pipecat.services.openai.llm import OpenAILLMService
from pipecat.tests.utils import SleepFrame, run_test

from jarvie import calendar, tools
from jarvie.config import TZ
from jarvie.memory import intent
from jarvie.tasks import changes
from jarvie.tasks.tools import (
    CALENDAR_TOOLS,
    check_availability,
    confirm_event_change,
    propose_event_change,
)
from tests.test_calendar_writes import READONLY, at, setup_calendar, timed

pytestmark = pytest.mark.usefixtures("temp_db")


def run(tool, context=None, **kwargs) -> dict:
    results: list[dict] = []

    async def result_callback(result):
        results.append(result)

    params = SimpleNamespace(context=context or LLMContext(), result_callback=result_callback)
    asyncio.run(tool(params, **kwargs))
    return results[0]


def say(context: LLMContext, text: str) -> None:
    context.add_message({"role": "user", "content": text})


def propose_create(context: LLMContext) -> dict:
    say(context, "put studying on the fifteenth at three")
    return run(
        propose_event_change,
        context,
        action="create",
        title="Study",
        date="2099-01-15",
        start_time="15:00",
    )


def status(change_id: int) -> str:
    return changes.get(change_id).status


def test_tool_schemas_required_fields():
    schemas = LLMContext(tools=CALENDAR_TOOLS).tools.standard_tools
    assert {s.name: s.required for s in schemas} == {
        "propose_event_change": ["action"],
        "confirm_event_change": ["change_id"],
        "check_availability": [],
    }


def test_bot_registers_the_calendar_tools():
    # Parsed, not imported: the context is built inside run_bot().
    source = (Path(__file__).resolve().parent.parent / "bot.py").read_text()
    (context,) = [
        n
        for n in ast.walk(ast.parse(source))
        if isinstance(n, ast.Call) and getattr(n.func, "id", None) == "LLMContext"
    ]
    (listed,) = [k.value for k in context.keywords if k.arg == "tools"]
    assert isinstance(listed, ast.List)
    assert "*CALENDAR_TOOLS" in [ast.unparse(item) for item in listed.elts]


@pytest.fixture
def logged():
    lines: list[str] = []
    sink = logger.add(lines.append, level="TRACE")
    yield lines
    logger.remove(sink)


def test_pipecat_logs_never_quote_a_tool_call(logged):
    """A real Pipecat LLM service logs the context and the arguments of the call it runs."""
    ran: list[str] = []

    async def note_title(params, title: str):
        """Record a title.

        Args:
            title: The title.
        """
        ran.append(title)
        await params.result_callback({})

    call = {"name": "note_title", "arguments": '{"title": "Secret biopsy"}'}
    delta = {"tool_calls": [{"index": 0, "id": "t", "function": call}]}
    chunk = ChatCompletionChunk.model_validate(
        {
            "id": "c",
            "object": "chat.completion.chunk",
            "created": 0,
            "model": "m",
            "choices": [{"index": 0, "delta": delta}],
        }
    )

    async def stream():
        yield chunk

    async def create(**kwargs):
        return stream()

    llm = OpenAILLMService(api_key="test")
    llm._client.chat.completions.create = create
    context = LLMContext(
        messages=[{"role": "user", "content": "add Secret biopsy"}], tools=[note_title]
    )
    asyncio.run(run_test(llm, frames_to_send=[LLMContextFrame(context), SleepFrame(0.2)]))
    assert ran == ["Secret biopsy"]
    assert any("redacted" in line for line in logged)
    assert not [line for line in logged if "biopsy" in line]


def test_moving_an_event_to_the_wrong_year_is_refused(monkeypatch, tmp_path):
    setup_calendar(monkeypatch, tmp_path, events=[timed("study", at(15), at(17))])
    last_year = (datetime.now(TZ).date() - timedelta(days=360)).isoformat()
    result = run(propose_event_change, action="update", event_id="study", date=last_year)
    assert "check the year" in result["error"] and changes.recent() == []


def test_confirm_needs_a_new_user_turn_then_applies(monkeypatch, tmp_path):
    fake = setup_calendar(monkeypatch, tmp_path)
    context = LLMContext()
    proposed = propose_create(context)
    change_id = proposed["change_id"]
    assert proposed["needs_confirmation"] and proposed["expires_in_minutes"] == 10
    assert proposed["conflicts"] == [] and "Study" in proposed["summary"]

    context.add_message({"role": "assistant", "content": "ok?"})
    refused = run(confirm_event_change, context, change_id=change_id)
    assert "hasn't answered" in refused["error"]
    assert status(change_id) == "proposed" and not fake.writes()

    say(context, "yes")
    result = run(confirm_event_change, context, change_id=change_id)
    assert result["applied"] and result["status"] == "applied"
    event = fake.store[result["event_id"]]
    assert datetime.fromisoformat(event["end"]["dateTime"]) == at(16)  # 60 minutes by default
    assert len(fake.writes()) == 1


def test_confirm_refused_in_another_context_or_for_an_unknown_change(monkeypatch, tmp_path):
    fake = setup_calendar(monkeypatch, tmp_path)
    context, other = LLMContext(), LLMContext()
    change_id = propose_create(context)["change_id"]
    say(other, "yes")
    say(context, "yes")
    for where, which in ((other, change_id), (context, change_id + 1)):
        refused = run(confirm_event_change, where, change_id=which)
        assert "wasn't proposed in this conversation" in refused["error"]
    assert status(change_id) == "proposed" and not fake.writes()


def test_injected_message_is_not_an_answer(monkeypatch, tmp_path):
    fake = setup_calendar(monkeypatch, tmp_path)
    context = LLMContext()
    change_id = propose_create(context)["change_id"]
    greeting = {"role": "user", "content": "Please introduce yourself."}
    context.add_message(greeting)
    intent.mark_injected(context, greeting)
    assert "error" in run(confirm_event_change, context, change_id=change_id)
    assert status(change_id) == "proposed" and not fake.writes()


def test_expired_proposal_writes_nothing(monkeypatch, tmp_path):
    fake = setup_calendar(monkeypatch, tmp_path)
    context = LLMContext()
    monkeypatch.setattr(changes, "EXPIRY", timedelta(0))
    change_id = propose_create(context)["change_id"]
    say(context, "yes")
    result = run(confirm_event_change, context, change_id=change_id)
    assert result == {"error": f"change {change_id} is expired; propose it again"}
    assert not fake.writes()


def test_an_in_flight_change_is_not_reported_as_failed(monkeypatch, tmp_path):
    setup_calendar(monkeypatch, tmp_path)
    context = LLMContext()
    change_id = propose_create(context)["change_id"]
    say(context, "yes")

    def in_flight(change_id):
        raise ValueError(changes.IN_PROGRESS)

    monkeypatch.setattr(changes, "apply", in_flight)
    result = run(confirm_event_change, context, change_id=change_id)
    assert "already being applied" in result["error"]


def test_duplicate_confirmation_writes_once(monkeypatch, tmp_path):
    fake = setup_calendar(monkeypatch, tmp_path)
    context = LLMContext()
    change_id = propose_create(context)["change_id"]
    say(context, "yes")
    first = run(confirm_event_change, context, change_id=change_id)
    assert run(confirm_event_change, context, change_id=change_id) == first
    assert len(fake.writes()) == 1


@pytest.mark.parametrize(
    "asked, start, end",
    [
        ({"start_time": "16:30"}, at(16, 30), at(18, 30)),
        ({"date": "2099-01-16"}, at(15) + timedelta(days=1), at(17) + timedelta(days=1)),
        ({"duration_minutes": 30}, at(15), at(15, 30)),
    ],
)
def test_move_sends_both_sides(monkeypatch, tmp_path, asked, start, end):
    setup_calendar(monkeypatch, tmp_path, events=[timed("study", at(15), at(17))])
    result = run(propose_event_change, action="update", event_id="study", **asked)
    payload = changes.get(result["change_id"]).payload
    assert datetime.fromisoformat(payload["start"]) == start
    assert datetime.fromisoformat(payload["end"]) == end


def test_series_move_keeps_the_masters_length(monkeypatch, tmp_path):
    master = timed("sync", at(10), at(10, 30))
    moved = timed("sync_1", at(11), at(13), recurringEventId="sync")
    setup_calendar(monkeypatch, tmp_path, events=[master, moved])
    result = run(
        propose_event_change,
        action="update",
        event_id="sync_1",
        scope="series",
        start_time="09:00",
    )
    payload = changes.get(result["change_id"]).payload
    assert datetime.fromisoformat(payload["start"]) == at(9)
    assert datetime.fromisoformat(payload["end"]) == at(9, 30)


@pytest.mark.parametrize(
    "asked",
    [
        {"action": "create", "title": "Gym", "date": "2099-01-15", "start_time": "09:00"},
        {"action": "update", "event_id": "study", "start_time": "09:00"},
    ],
)
def test_unauthorized_proposal_names_the_command_and_writes_no_row(monkeypatch, tmp_path, asked):
    setup_calendar(monkeypatch, tmp_path, scopes=READONLY)
    result = run(propose_event_change, **asked)
    assert "--authorize" in result["error"]
    assert "authorized" in result["say"]
    assert changes.recent() == []


def test_bad_input_marks_no_point(monkeypatch, tmp_path):
    setup_calendar(monkeypatch, tmp_path)
    context = LLMContext()
    result = run(propose_event_change, context, action="create", title="Gym")
    assert "needs a title, start and end" in result["error"]
    assert intent.user_turns_since(context, "change:1") is None
    assert changes.recent() == []


def test_check_availability_returns_gaps(monkeypatch):
    day = datetime.now(TZ).date() + timedelta(days=1)
    event = {
        "id": "x",
        "start": at(10, day=day).isoformat(),
        "end": at(12, day=day).isoformat(),
        "all_day": False,
        "free": False,
        "declined": False,
    }
    monkeypatch.setattr(calendar, "agenda_events", lambda start, end: [event])
    assert run(check_availability, day_offset=1) == {
        "date": day.isoformat(),
        "found": True,
        "slots": [["08:00", "10:00"], ["12:00", "22:00"]],
    }


def test_check_availability_hides_the_calendar_error(monkeypatch):
    def broken(start, end):
        raise RuntimeError("secret detail")

    monkeypatch.setattr(calendar, "agenda_events", broken)
    assert run(check_availability) == {"found": False, "error": "Calendar unavailable."}


def test_get_events_gives_ids_but_no_etag(monkeypatch, tmp_path):
    now = datetime.now(TZ).replace(hour=12, minute=0, second=0, microsecond=0)
    event = timed("abc", now, now + timedelta(hours=1), htmlLink="https://example.test")
    setup_calendar(monkeypatch, tmp_path, events=[event])
    (found,) = run(tools.get_events)["events"]
    assert found["id"] == "abc"
    assert set(found) == {"id", "title", "start", "end", "location", "all_day", "declined"}


def test_get_events_logs_no_event_text(monkeypatch, logged):
    def broken(start, end):
        raise RuntimeError("Secret biopsy")

    monkeypatch.setattr(calendar, "agenda_events", broken)
    assert run(tools.get_events) == {"found": False, "error": "Calendar unavailable."}
    assert any("RuntimeError" in line for line in logged)
    assert not [line for line in logged if "biopsy" in line]


def test_change_and_save_points_are_independent():
    context = LLMContext()
    say(context, "first")
    intent.mark_point(context, "change:1")
    say(context, "second")
    assert intent.user_turns_since_last_save(context) == ["first", "second"]
    intent.mark_saved(context)
    assert intent.user_turns_since(context, "change:1") == ["second"]
    assert intent.user_turns_since_last_save(context) == []
    say(context, "third")
    intent.mark_point(context, "change:2")
    assert intent.user_turns_since_last_save(context) == ["third"]
