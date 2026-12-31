import asyncio
import sys
import threading

import pytest
from pipecat.processors.aggregators.llm_context import LLMContext

from jarvie.memory.intent import mark_injected, mark_saved, user_turns_since_last_save


@pytest.fixture(autouse=True)
def _db(temp_db):
    return temp_db


def _context_with_greeting() -> LLMContext:
    ctx = LLMContext([{"role": "system", "content": "You are Jarvie."}])
    greeting = {"role": "user", "content": "Please introduce yourself.\nBriefing: 3 emails"}
    ctx.add_message(greeting)
    mark_injected(ctx, greeting)
    return ctx


def test_only_the_injected_greeting_gives_no_turns():
    assert user_turns_since_last_save(_context_with_greeting()) == []


def test_assistant_tool_and_briefing_text_are_excluded():
    ctx = _context_with_greeting()
    ctx.add_message({"role": "assistant", "content": "Hello! You have 3 emails."})
    ctx.add_message({"role": "user", "content": "remember I like aisle seats"})
    ctx.add_message({"role": "assistant", "content": None, "tool_calls": []})
    ctx.add_message({"role": "tool", "tool_call_id": "1", "content": "saved"})
    assert user_turns_since_last_save(ctx) == ["remember I like aisle seats"]


def test_mark_saved_hides_earlier_turns_but_not_new_ones():
    ctx = _context_with_greeting()
    ctx.add_message({"role": "user", "content": "I like aisle seats"})
    mark_saved(ctx)
    assert user_turns_since_last_save(ctx) == []
    ctx.add_message({"role": "user", "content": "and I hate mornings"})
    assert user_turns_since_last_save(ctx) == ["and I hate mornings"]


def test_a_request_split_across_messages_is_returned_in_order():
    ctx = _context_with_greeting()
    for text in ("so, um", "remember that", "my sister's birthday is May 3"):
        ctx.add_message({"role": "user", "content": text})
        ctx.add_message({"role": "assistant", "content": "mm-hm"})
    assert user_turns_since_last_save(ctx) == [
        "so, um",
        "remember that",
        "my sister's birthday is May 3",
    ]


def test_string_and_list_of_parts_content():
    ctx = LLMContext()
    ctx.add_message({"role": "user", "content": "plain"})
    ctx.add_message(
        {
            "role": "user",
            "content": [
                {"type": "text", "text": "first"},
                {"type": "image_url", "image_url": {"url": "x"}},
                {"type": "text", "text": "second"},
            ],
        }
    )
    assert user_turns_since_last_save(ctx) == ["plain", "first second"]


def test_contexts_are_independent():
    a, b = _context_with_greeting(), _context_with_greeting()
    a.add_message({"role": "user", "content": "hi"})
    b.add_message({"role": "user", "content": "hi"})
    mark_saved(a)
    assert user_turns_since_last_save(a) == []
    assert user_turns_since_last_save(b) == ["hi"]


def test_trimming_messages_does_not_resurface_saved_turns():
    ctx = _context_with_greeting()
    ctx.add_message({"role": "user", "content": "old"})
    mark_saved(ctx)
    ctx.set_messages(ctx.get_messages()[-1:])  # e.g. context summarization drops history
    ctx.add_message({"role": "user", "content": "new"})
    assert user_turns_since_last_save(ctx) == ["new"]


@pytest.fixture
def bot_session(monkeypatch):
    """Drives the real on_client_ready handler in bot.run_bot with stubbed services."""
    # Re-import under conftest's load_dotenv stub; bot loads .env at import time.
    monkeypatch.delitem(sys.modules, "bot", raising=False)
    import bot

    captured = {"events": []}

    class Fake:
        Settings = staticmethod(lambda **kw: None)

        def __init__(self, *args, **kwargs):
            pass

        def input(self):
            return None

        def output(self):
            return None

        def event_handler(self, name):
            def register(fn):
                captured.setdefault("handlers", {})[name] = fn
                return fn

            return register

    class FakePair:
        def __new__(cls, *args, **kwargs):
            return (Fake(), Fake())

    class FakeTask(Fake):
        def __init__(self, *args, **kwargs):
            self.queued = []
            self.rtvi = self
            captured["task"] = self

        async def cancel(self):
            captured["events"].append("pipeline cancelled")

        async def queue_frames(self, frames):
            self.queued.extend(frames)

    class FakeRunner(Fake):
        async def run(self, task):
            await captured["scenario"](task, captured["handlers"])

    class FakeContext(LLMContext):
        def __init__(self, *args, **kwargs):
            super().__init__(*args, **kwargs)
            captured["context"] = self

    async def fake_watch_jobs(watcher, speak, is_busy):
        captured["is_busy"] = is_busy
        captured["events"].append("watcher started")
        try:
            await asyncio.Future()
        finally:
            # Make stopping asynchronous so cancellation alone cannot pass the test.
            await asyncio.sleep(0)
            captured["events"].append("watcher stopped")

    def fake_strategies(start, stop):
        captured["start"] = start

    monkeypatch.setattr(bot, "UserTurnStrategies", fake_strategies)
    monkeypatch.setattr(bot, "Pipeline", lambda steps: captured.update(steps=steps))

    for name in (
        "DeepgramSTTService",
        "CartesiaTTSService",
        "OpenAILLMService",
        "SileroVADAnalyzer",
        "LocalSmartTurnAnalyzerV3",
        "UsageObserver",
        "LLMUserAggregatorParams",
    ):
        monkeypatch.setattr(bot, name, Fake)
    monkeypatch.setattr(bot, "LLMContextAggregatorPair", FakePair)
    monkeypatch.setattr(bot, "PipelineTask", FakeTask)
    monkeypatch.setattr(bot, "PipelineRunner", FakeRunner)
    monkeypatch.setattr(bot, "LLMContext", FakeContext)
    monkeypatch.setattr(bot, "watch_jobs", fake_watch_jobs)
    monkeypatch.setattr(bot, "briefing", lambda: "Briefing: 3 emails")

    def run(scenario):
        captured["scenario"] = scenario
        asyncio.run(bot.run_bot(Fake()))
        return captured

    return run


@pytest.mark.parametrize("ready_first", [True, False])
def test_disconnect_stops_watcher_before_pipeline_and_blocks_late_ready(bot_session, ready_first):
    async def scenario(task, handlers):
        if ready_first:
            await handlers["on_client_ready"](task)
        disconnect = asyncio.create_task(handlers["on_client_disconnected"](None, None))
        await asyncio.sleep(0)
        await handlers["on_client_ready"](task)
        await disconnect

    captured = bot_session(scenario)
    expected = ["watcher started", "watcher stopped"] if ready_first else []
    assert captured["events"] == [*expected, "pipeline cancelled"]
    assert len(captured["task"].queued) == int(ready_first)


def test_disconnect_during_briefing_never_queues_a_late_greeting(bot_session, monkeypatch):
    async def scenario(task, handlers):
        loop = asyncio.get_running_loop()
        started = asyncio.Event()
        release = threading.Event()

        def briefing():
            loop.call_soon_threadsafe(started.set)
            assert release.wait(5)
            return "Late briefing"

        monkeypatch.setattr(sys.modules["bot"], "briefing", briefing)
        ready = asyncio.create_task(handlers["on_client_ready"](task))
        await asyncio.wait_for(started.wait(), timeout=5)
        await handlers["on_client_disconnected"](None, None)
        release.set()
        await ready

    captured = bot_session(scenario)
    assert captured["events"] == ["watcher started", "watcher stopped", "pipeline cancelled"]
    assert captured["task"].queued == []


def test_bot_greeting_is_injected_and_marked_and_triggers_a_run(bot_session):
    from pipecat.frames.frames import LLMRunFrame

    async def scenario(task, handlers):
        await handlers["on_client_ready"](task)

    import bot

    captured = bot_session(scenario)
    assert captured["events"] == ["watcher started", "watcher stopped"]
    # A "stop" heard by the start strategy silences the LLM and holds job notices.
    wake, start = captured["start"]
    gate = next(s for s in captured["steps"] if isinstance(s, bot.PauseGate))
    assert captured["steps"].index(gate) == 4  # transport, STT, sleep command, user turns, gate
    assert isinstance(start, bot.CommandStart)
    assert start._reply is gate._reply is wake._reply
    assert not captured["is_busy"]()
    start._reply.cut()
    assert captured["is_busy"]()

    ctx = captured["context"]
    assert any("Briefing: 3 emails" in str(m["content"]) for m in ctx.get_messages())
    assert user_turns_since_last_save(ctx) == []
    ctx.add_message({"role": "user", "content": "remember aisle seats"})
    assert user_turns_since_last_save(ctx) == ["remember aisle seats"]
    assert any(isinstance(f, LLMRunFrame) for f in captured["task"].queued)
