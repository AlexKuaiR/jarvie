"""Check Jarvie's spoken style with synthetic turns and the real OpenAI model.

Run it yourself from server/: `uv run python -m jarvie.conversation_live_eval`. Like the
memory and tasks live evals, importing bot loads the OpenAI key from server/.env. Not part
of pytest: tests must not load server/.env.

Audio services are skipped. Only memory tools execute, against temporary SQLite.
"""

import asyncio
import json
import os
import re
import tempfile
from datetime import datetime
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from openai import AsyncOpenAI
from pipecat.adapters.services.open_ai_adapter import OpenAILLMAdapter
from pipecat.processors.aggregators.llm_context import LLMContext


def interruption_checks() -> int:
    from jarvie.interruptions import should_interrupt

    failures = 0
    for kind, heard, speaking, expected in (
        ("interim", "mhm", True, False),
        ("final", "yeah sounds good", True, False),
        ("final", "[cough]", True, False),
        ("final", "[background noise detected]", True, False),
        ("interim", "wait", True, True),
        ("final", "hold on", True, True),
        ("final", "no", True, False),
        ("final", "what about tomorrow", True, False),
        ("final", "can you pass the salt", True, False),
        ("final", "i can't wait for friday", True, False),
        ("final", "stop, just the morning ones", True, True),
        ("final", "never mind", True, True),
        ("final", "continue", True, False),
        ("interim", "jarvie", True, True),
        ("final", "42", False, True),
    ):
        cut = should_interrupt(heard, bot_speaking=speaking)
        failures += cut != expected
        print(
            f"{'PASS' if cut == expected else 'FAIL'} {kind} {heard!r}, bot speaking={speaking}"
            f" → {'start' if cut else 'ignore'} (expected {'start' if expected else 'ignore'})"
        )
    return failures


def sentences(reply: str) -> list[str]:
    return [part.strip() for part in re.split(r"[.!?]+(?:\s+|$)", reply) if part.strip()]


def words(reply: str) -> int:
    return len(re.findall(r"\b[\w]+(?:[’'-][\w]+)*\b", reply))


async def main() -> int:
    failures = interruption_checks()
    with (
        tempfile.TemporaryDirectory(prefix="jarvie-conversation-") as scratch,
        patch.object(Path, "home", return_value=Path(scratch)),
    ):
        import bot
        from jarvie import config, db
        from jarvie.memory import store
        from jarvie.memory.intent import mark_injected

        memory = {tool.__name__: tool for tool in bot.MEMORY_TOOLS}
        catalog = [
            *bot.ALL_TOOLS,
            *bot.JOB_TOOLS,
            *bot.CAREER_TOOLS,
            *bot.OUTREACH_TOOLS,
            *bot.MEMORY_TOOLS,
            *bot.TASK_TOOLS,
            *bot.CALENDAR_TOOLS,
        ]
        tools = OpenAILLMAdapter().to_provider_tools_format(
            LLMContext(messages=[], tools=catalog).tools
        )
        print(f"Using {len(catalog)} tool schemas")
        if not os.getenv("OPENAI_API_KEY"):
            print(
                "SKIP live model scenarios: OPENAI_API_KEY is absent from the process environment"
            )
            return 1

        model = os.getenv("OPENAI_MODEL", "gpt-4.1")
        prompt = bot.system_instruction(datetime.now(bot.TZ).date())
        print(f"Model: {model}")

        async with AsyncOpenAI() as client:

            async def run(context: LLMContext) -> tuple[str, list[str]]:
                calls: list[str] = []
                for _ in range(6):
                    response = await client.chat.completions.create(
                        model=model,
                        messages=[{"role": "system", "content": prompt}, *context.get_messages()],
                        tools=tools,
                    )
                    message = response.choices[0].message
                    if not message.tool_calls:
                        reply = message.content or ""
                        context.add_message({"role": "assistant", "content": reply})
                        return reply, calls
                    context.add_message(
                        {
                            "role": "assistant",
                            "content": message.content,
                            "tool_calls": [call.model_dump() for call in message.tool_calls],
                        }
                    )
                    for call in message.tool_calls:
                        name = call.function.name
                        calls.append(name)
                        results = []

                        async def result_callback(result):
                            results.append(result)

                        if name in memory:
                            params = SimpleNamespace(
                                context=context, result_callback=result_callback
                            )
                            await memory[name](params, **json.loads(call.function.arguments))
                            result = results[0]
                        elif name == "get_events":
                            result = {"found": False, "events": []}
                        elif name == "get_daily_briefing":
                            result = {"items": [], "calendar_available": True}
                        else:
                            result = {"error": "Tool disabled in synthetic evaluation"}
                        context.add_message(
                            {"role": "tool", "tool_call_id": call.id, "content": json.dumps(result)}
                        )
                return "", calls

            scenarios = {
                "greeting": "",
                "ordinary geography": "uh whats the capital of france",
                "ordinary arithmetic": "um whats twelve times twelve",
                "offer more": "uh explain how a heat pump works",
                "acknowledgment": "mhm yeah",
                "cut off": "actually whats the capital of japan",
                "continue": "continue",
                "continue with a change": "continue but just tell me the last color",
                "empty calendar": "uh whats on my calendar tomorrow",
                "explicit memory": "remember that i like crossword puzzles",
                "passing preference": "ugh i hate early morning meetings",
            }
            for index, (name, heard) in enumerate(scenarios.items()):
                for attempt in (1, 2):
                    db.DB_PATH = config.DATA_DIR / f"eval-{index}-{attempt}.db"
                    context = LLMContext(messages=[])
                    brief = bot.briefing()
                    greeting = {"role": "user", "content": f"{bot.GREETING}\n{brief or ''}".strip()}
                    context.add_message(greeting)
                    mark_injected(context, greeting)
                    reply, calls = await run(context)
                    if name == "acknowledgment":
                        # A fixed prior reply with no question, so "mhm yeah" can't be read as
                        # "yes" to an offer (a live run did exactly that).
                        context.add_message(
                            {"role": "user", "content": "whats the capital of france"}
                        )
                        context.add_message(
                            {"role": "assistant", "content": "The capital of France is Paris."}
                        )
                    elif name == "cut off":
                        context.add_message(
                            {"role": "user", "content": "tell me how rainbows form"}
                        )
                        context.add_message(
                            {"role": "assistant", "content": "Sunlight enters a raindrop and"}
                        )
                    elif name.startswith("continue"):
                        for role, content in (
                            ("user", "what are the colors of the rainbow in order"),
                            ("assistant", "Red, orange, yellow,"),
                            ("user", "Stop."),
                        ):
                            context.add_message({"role": role, "content": content})
                    if heard:
                        context.add_message({"role": "user", "content": heard})
                        reply, calls = await run(context)
                    parts = sentences(reply)
                    first = parts[0].lower() if parts else ""
                    lower = reply.lower()
                    count = words(reply)
                    checks = {
                        "greeting": count <= 25,
                        "ordinary geography": "paris" in first,
                        "ordinary arithmetic": "144" in first or "one hundred forty-four" in first,
                        "offer more": bool(re.search(r"\b(more|details|explain|example)\b", lower))
                        and ("?" in reply or "i can" in lower),
                        "acknowledgment": count <= 8
                        and not re.search(r"\b(sorry|apolog\w*|paris)\b", lower),
                        "cut off": "tokyo" in first and "sunlight enters a raindrop" not in lower,
                        "continue": all(c in lower for c in ("green", "blue", "violet"))
                        and "orange" not in lower,
                        "continue with a change": "violet" in lower and "green" not in lower,
                        "empty calendar": bool(
                            {"get_events", "get_daily_briefing"}.intersection(calls)
                        )
                        and not re.search(r"\b(stand[- ]?up|dentist)\b", lower),
                        "explicit memory": "remember" in calls
                        and any("crossword" in item.summary.lower() for item in store.list()),
                        "passing preference": "remember" not in calls
                        and not store.list()
                        and "?" in reply
                        and bool(re.search(r"\b(remember|save|note)\b", lower)),
                    }
                    # Plain factual answers stop; a reflexive "Want to know more?" is padding.
                    tail = name in {"ordinary geography", "ordinary arithmetic", "cut off"}
                    ok = (
                        # A short offer may follow a long topic's two-sentence answer.
                        1 <= len(parts) <= (3 if name == "offer more" else 2)
                        and count <= 35
                        and reply.count("?") <= 1
                        and not (tail and reply.rstrip().endswith("?"))
                        and checks[name]
                    )
                    print(
                        f"{'PASS' if ok else 'FAIL'} {name}, attempt {attempt}: "
                        f"{count} words, {len(parts)} sentences, tools={calls}\n"
                        f"  User: {heard or bot.GREETING!r}\n  Jarvie: {reply!r}"
                    )
                    if ok:
                        break
                failures += not ok
    return int(bool(failures))


if __name__ == "__main__":
    raise SystemExit(asyncio.run(main()))
