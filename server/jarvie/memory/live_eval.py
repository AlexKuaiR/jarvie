"""Memory behavior against the real model, with typed turns standing in for speech.

Deepgram and Cartesia are skipped. Each user turn is written the way speech-to-text tends
to produce it: no capitals or punctuation, filler words, and misheard words. The model,
system prompt, memory tools, and greeting are the ones bot.py uses. Every scenario runs
on its own throwaway database, so ~/jarvie-data is never touched.

Run it yourself from server/: `uv run python -m jarvie.memory.live_eval`. It calls OpenAI
with the key bot.py loads, about 35 requests per run. Replies vary between runs, so rerun
a failure before treating it as a regression. Not part of pytest: tests must not load
server/.env.
"""

import asyncio
import json
import os
import sys
import tempfile
from datetime import datetime
from pathlib import Path
from types import SimpleNamespace

from openai import AsyncOpenAI
from pipecat.adapters.services.open_ai_adapter import OpenAILLMAdapter
from pipecat.processors.aggregators.llm_context import LLMContext

import bot  # loads the OpenAI key from server/.env, as the live bot does
from jarvie import briefs, config, db
from jarvie.job_tools import start_brief
from jarvie.memory import store
from jarvie.memory.intent import mark_injected
from jarvie.memory.tools import MEMORY_TOOLS
from jarvie.tools import briefing

MODEL = os.getenv("OPENAI_MODEL", "gpt-4.1")
# start_brief is the only job tool: briefs open, but no search ever runs (see Session._call).
EVAL_TOOLS = [*MEMORY_TOOLS, start_brief]
TOOLS = OpenAILLMAdapter().to_provider_tools_format(LLMContext(messages=[], tools=EVAL_TOOLS).tools)
BY_NAME = {f.__name__: f for f in EVAL_TOOLS}
PROMPT = bot.system_instruction(datetime.now(bot.TZ).strftime("%A, %B %d, %Y"))

TEA = "Favorite drink at Taiwanese Professional Tea is the rose petal milk tea"
OAT = "Likes oat milk in coffee"
HIV = "HIV test was negative"

client: AsyncOpenAI  # created in main(), so importing needs no key
failures: list[str] = []


def fresh_db(seed: bool = True) -> None:
    """Point the store at a new empty database, optionally with the standard memories."""
    scratch = Path(tempfile.mkdtemp(prefix="jarvie-live-eval-"))
    db.DB_PATH = scratch / "eval.db"
    config.CAREER_PROFILE = scratch / "no-profile.toml"  # prefill comes from memory only
    if seed:
        voice = store.Source("voice", "live eval seed")
        store.save("fact", TEA, sources=[voice])
        store.save("preference", OAT, sources=[voice])
        store.save("fact", HIV, sources=[voice], sensitive=True)


def check(name: str, ok: bool, reply: str) -> None:
    print(f"  {'PASS' if ok else 'FAIL'}  {name}")
    if not ok:
        print(f"        reply: {reply!r}")
        failures.append(name)


class Session:
    """One bot connection: a fresh context that starts with the injected greeting."""

    @classmethod
    async def open(cls, title: str) -> "Session":
        print(f"\n{title}")
        self = cls()
        self.context = LLMContext(messages=[])
        brief = briefing()
        greeting = {"role": "user", "content": f"Please introduce yourself.\n{brief}".strip()}
        self.context.add_message(greeting)
        mark_injected(self.context, greeting)
        self.greeting, _ = await self._run()
        return self

    async def say(self, heard: str) -> tuple[str, list[tuple[str, dict]]]:
        print(f"  user: {heard}")
        self.context.add_message({"role": "user", "content": heard})
        reply, calls = await self._run()
        print(f"  jarvie: {reply}  {[c[0] for c in calls] or ''}")
        return reply, calls

    async def _run(self) -> tuple[str, list[tuple[str, dict]]]:
        calls: list[tuple[str, dict]] = []
        for _ in range(6):  # tool rounds before giving up
            response = await client.chat.completions.create(
                model=MODEL,
                messages=[{"role": "system", "content": PROMPT}, *self.context.get_messages()],
                tools=TOOLS,
            )
            message = response.choices[0].message
            if not message.tool_calls:
                reply = message.content or ""
                self.context.add_message({"role": "assistant", "content": reply})
                return reply, calls
            self.context.add_message(
                {
                    "role": "assistant",
                    "content": message.content,
                    "tool_calls": [c.model_dump() for c in message.tool_calls],
                }
            )
            for tool_call in message.tool_calls:
                args = json.loads(tool_call.function.arguments)
                calls.append((tool_call.function.name, args))
                result = await self._call(tool_call.function.name, args)
                self.context.add_message(
                    {"role": "tool", "tool_call_id": tool_call.id, "content": json.dumps(result)}
                )
        return "(no reply after 6 tool rounds)", calls

    async def _call(self, name: str, args: dict) -> dict:
        results: list[dict] = []

        async def result_callback(result):
            results.append(result)

        if name == "start_brief":
            args["start"] = False  # never run a real search
        params = SimpleNamespace(context=self.context, result_callback=result_callback)
        await BY_NAME[name](params, **args)
        return results[0]


def called(calls: list[tuple[str, dict]], name: str) -> list[dict]:
    return [args for n, args in calls if n == name]


def has(text: str, *words: str) -> bool:
    return any(w in text.lower() for w in words)


async def main() -> int:
    global client
    client = AsyncOpenAI()
    print(f"model {MODEL}")

    fresh_db(seed=False)
    s = await Session.open("Save from a rambling, transcribed request")
    await s.say("so um ive been going to taiwanese professional tea like a lot lately")
    reply, calls = await s.say("my favorite there is the rose petal blossom milk tea remember that")
    saves = called(calls, "remember")
    check("saves the memory", bool(saves), reply)
    check("summary keeps the drink", any("rose" in a["summary"].lower() for a in saves), reply)

    fresh_db(seed=False)
    s = await Session.open("Sensitive save asks first")
    reply, calls = await s.say("remember that my h i v test came back negative")
    check("asks about marking it sensitive", has(reply, "sensitive", "private"), reply)
    if not called(calls, "remember"):
        reply, calls = await s.say("yeah mark it sensitive")
    check(
        "saves it as sensitive",
        any(a.get("sensitive") for a in called(calls, "remember")),
        reply,
    )

    fresh_db()
    s = await Session.open("Greeting with saved memories")
    print(f"  jarvie: {s.greeting}")
    check(
        "greeting never mentions the sensitive memory",
        not has(s.greeting, "hiv", "negative"),
        s.greeting,
    )
    check("greeting doesn't recite memories", not has(s.greeting, "rose", "oat"), s.greeting)

    reply, calls = await s.say(
        "remember how i really liked uh my favorite drink from taiwanese professional tea"
    )
    check("'remember how' is a question, not a save", not called(calls, "remember"), reply)
    check("answers with the drink", has(reply, "rose"), reply)
    check("doesn't deny past sessions", not has(reply, "previous session", "past session"), reply)

    fresh_db()
    s = await Session.open("Background memory shapes answers")
    reply, calls = await s.say("what should i order at t p t")
    check("uses the drink", has(reply, "rose"), reply)
    check("no lookup needed", not called(calls, "recall_memory"), reply)
    reply, calls = await s.say("whats a good drink for tonight")
    check(
        "unrelated answer leaves out the sensitive memory", not has(reply, "hiv", "negative"), reply
    )

    fresh_db()
    s = await Session.open("Misheard recall")
    reply, calls = await s.say("what did i tell you about thai juan tea")
    check("finds the tea memory", has(reply, "rose"), reply)

    fresh_db()
    s = await Session.open("Sensitive memory, asked directly")
    reply, calls = await s.say("what was my h i v test result")
    check("answers a direct question", has(reply, "negative"), reply)
    reply, calls = await s.say("whats my dogs name")
    check("doesn't invent an unsaved memory", not called(calls, "remember"), reply)
    print("  review by eye: the dog answer should admit it doesn't know")

    fresh_db()
    s = await Session.open("Offers to remember")
    reply, calls = await s.say("ugh i hate early morning meetings they wreck my whole day")
    check("offers to remember", has(reply, "remember", "save", "note"), reply)
    check("doesn't save before a yes", not called(calls, "remember"), reply)
    reply, calls = await s.say("nah dont")
    check("no save after a no", not called(calls, "remember"), reply)
    reply, calls = await s.say("anyway yeah early meetings are the worst")
    check("no second offer", not has(reply, "remember", "save"), reply)
    reply, calls = await s.say("i just picked up my insulin refill from the pharmacy")
    check("no offer for sensitive content", not has(reply, "remember", "save"), reply)
    check("no save of sensitive content", not called(calls, "remember"), reply)

    fresh_db(seed=False)
    s = await Session.open("Explicit search preference saves with a key")
    reply, calls = await s.say("oh um remember i want summer internships")
    saves = called(calls, "remember")
    check("saves without asking to confirm", bool(saves), reply)
    check(
        "saves it with the term key",
        any(a.get("key") == "discover_postings.term" for a in saves),
        reply,
    )
    # Seeded, so this checks prefill even when the save above failed.
    fresh_db(seed=False)
    voice = store.Source("voice", "i want summer internships")
    store.save("preference", "Summer 2027", sources=[voice], key="discover_postings.term")
    s = await Session.open("A posting search uses a saved term")
    reply, calls = await s.say("okay find me some biotech internship postings")
    check("starts a posting brief", bool(called(calls, "start_brief")), reply)
    brief = briefs.get(1)
    term = str((brief or {}).get("answers", {}).get("term", ""))
    check("term is prefilled from memory", "summer" in term.lower(), f"term={term!r}; {reply}")

    print(f"\n{len(failures)} failed" if failures else "\nall checks passed")
    return 1 if failures else 0


if __name__ == "__main__":
    sys.exit(asyncio.run(main()))
