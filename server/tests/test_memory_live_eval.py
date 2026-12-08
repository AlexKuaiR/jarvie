"""Plumbing of jarvie.memory.live_eval with a fake OpenAI client: no network, no .env."""

import asyncio
import json
from types import SimpleNamespace

import pytest
from openai.types.chat import ChatCompletionMessage
from openai.types.chat.chat_completion_message_tool_call import (
    ChatCompletionMessageFunctionToolCall,
    Function,
)

from jarvie.memory import live_eval, store


class FakeClient:
    """Replays canned assistant messages and records what each request sent."""

    def __init__(self, *messages: ChatCompletionMessage):
        self.messages = list(messages)
        self.requests: list[dict] = []
        self.chat = SimpleNamespace(completions=SimpleNamespace(create=self.create))

    async def create(self, **request):
        self.requests.append(request)
        return SimpleNamespace(choices=[SimpleNamespace(message=self.messages.pop(0))])


def text(content: str) -> ChatCompletionMessage:
    return ChatCompletionMessage(role="assistant", content=content)


def tool_call(name: str, **args) -> ChatCompletionMessage:
    call = ChatCompletionMessageFunctionToolCall(
        id="call_1", type="function", function=Function(name=name, arguments=json.dumps(args))
    )
    return ChatCompletionMessage(role="assistant", content=None, tool_calls=[call])


def test_session_runs_tools_against_the_store(temp_db, monkeypatch):
    fake = FakeClient(
        text("Hi, I'm Jarvie."),
        tool_call("remember", summary="Likes oat milk", kind="preference", sensitive=False),
        text("Saved: likes oat milk."),
    )
    monkeypatch.setattr(live_eval, "client", fake, raising=False)

    async def run():
        session = await live_eval.Session.open("plumbing")
        return session, await session.say("i like oat milk remember that")

    session, (reply, calls) = asyncio.run(run())

    assert session.greeting == "Hi, I'm Jarvie."
    assert reply == "Saved: likes oat milk."
    assert [name for name, _ in calls] == ["remember"]
    assert [m.summary for m in store.list()] == ["Likes oat milk"]
    # The model sees the real system prompt and the memory tools, and the tool result
    # goes back to it on the next request.
    last = fake.requests[-1]
    assert last["messages"][0] == {"role": "system", "content": live_eval.PROMPT}
    assert {t["function"]["name"] for t in last["tools"]} >= {"remember", "recall_memory"}
    assert json.loads(last["messages"][-1]["content"])["saved"] is True


@pytest.mark.parametrize("seed", [True, False])
def test_fresh_db_never_uses_the_real_database(seed, monkeypatch):
    from jarvie import db

    real = db.DB_PATH
    monkeypatch.setattr(db, "DB_PATH", real)  # restored after the test
    live_eval.fresh_db(seed=seed)
    assert db.DB_PATH != real
    assert len(store.list(include_sensitive=True)) == (3 if seed else 0)


def test_start_brief_never_runs_a_search(temp_db, monkeypatch):
    seen = []

    async def recording_start_brief(params, **args):
        seen.append(args)
        await params.result_callback({"brief_id": 1})

    fake = FakeClient(
        text("Hi."),
        tool_call("start_brief", kind="find_contacts", answers={"roles": "recruiters"}, start=True),
        text("Started."),
    )
    monkeypatch.setattr(live_eval, "client", fake, raising=False)
    monkeypatch.setitem(live_eval.BY_NAME, "start_brief", recording_start_brief)

    async def run():
        session = await live_eval.Session.open("guard")
        return await session.say("find recruiters and start it")

    asyncio.run(run())
    assert [a["start"] for a in seen] == [False]
