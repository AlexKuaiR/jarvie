"""Run from server/ with Jarvie’s usual configuration: python -m jarvie.career.live_eval.

Uses the real GPT tool schemas and voice prompt with synthetic tool responses only.
No worker, profile, audio, board fetches, or database. Three API calls per case.
"""

import json
import os
from datetime import datetime

from openai import OpenAI
from pipecat.adapters.services.open_ai_adapter import OpenAILLMAdapter
from pipecat.processors.aggregators.llm_context import LLMContext

from .. import briefs
from ..job_tools import JOB_TOOLS
from .research_agent import ScoringOutcome, _search_summary


def cases() -> dict[str, str]:
    common = dict(
        requested=4,
        number_given=True,
        web_cap=4,
        outcome=ScoringOutcome(),
        board_errors=[],
        beyond=True,
        web_error=None,
        budget_stopped=False,
        board_known=0,
        duplicates=0,
        save_errors=0,
    )
    return {
        "overlap": _search_summary(
            **common,
            target=0,
            board_saved=0,
            board_scored=0,
            skipped=4,
            from_web=0,
            web_unscored=0,
            web_known=4,
            web_enriched=2,
        ),
        "partial": _search_summary(
            **common,
            target=2,
            board_saved=2,
            board_scored=1,
            skipped=0,
            from_web=1,
            web_unscored=1,
            web_known=0,
            web_enriched=0,
        ),
    }


def run_case(client: OpenAI, prompt: str, summary: str) -> None:
    tools = OpenAILLMAdapter().to_provider_tools_format(
        LLMContext(messages=[], tools=JOB_TOOLS).tools
    )
    messages = [
        {"role": "system", "content": prompt},
        {
            "role": "user",
            "content": "Start a search now for 4 software engineering internships for Summer 2027. "
            "Search beyond the job boards and use AI to score all results. Use my usual defaults.",
        },
    ]

    def ask():
        return (
            client.chat.completions.create(
                model=os.getenv("OPENAI_MODEL", "gpt-4.1"),
                messages=messages,
                tools=tools,
            )
            .choices[0]
            .message
        )

    def expect(name, result):
        message = ask()
        calls = message.tool_calls or []
        if len(calls) != 1 or calls[0].function.name != name:
            raise AssertionError(f"expected {name}, got {[c.function.name for c in calls]}")
        call = calls[0]
        messages.extend(
            [
                {"role": "assistant", "tool_calls": [call.model_dump()]},
                {"role": "tool", "tool_call_id": call.id, "content": json.dumps(result)},
            ]
        )
        return json.loads(call.function.arguments)

    args = expect("start_brief", {"started": True, "job_id": 731, "status": "queued"})
    questions = briefs._questions("discover_postings")
    try:
        answers = {
            key: briefs._coerce(questions[key], value)
            for key, value in (args.get("answers") or {}).items()
        }
    except (KeyError, briefs.BriefError) as exc:
        raise AssertionError(f"invalid brief: {exc}") from exc
    missing = []
    if args.get("start") is not True:
        missing.append("start=true")
    if answers.get("kinds") != ["internship"]:
        missing.append('answers.kinds=["internship"]')
    if missing:
        raise AssertionError("expected " + " and ".join(missing))
    if (
        args.get("kind") != "discover_postings"
        or str(answers.get("term")).lower() != "summer 2027"
        or answers.get("max_results") != 4
        or "software engineering" not in [f.lower() for f in answers.get("fields", [])]
        or answers.get("ai_score") != -1
        or answers.get("search_beyond_boards") is not True
    ):
        raise AssertionError(f"incorrect search arguments: {args}")
    messages.extend(
        [
            {"role": "assistant", "content": "Your search is queued."},
            {
                "role": "user",
                "content": "An earlier search confirmed 4 of 10. What did this Summer 2027 search find?",
            },
        ]
    )
    status = expect(
        "job_status",
        {
            "found": True,
            "job": {
                "job_id": 731,
                "kind": "discover_postings",
                "status": "done",
                "result": {"summary": summary},
            },
        },
    )
    if status.get("job_id") != 731 or status.get("recent"):
        raise AssertionError(f"wrong job: {status}")
    reply = ask()
    if reply.tool_calls or (reply.content or "").strip() != summary:
        raise AssertionError(f"summary changed: {reply.content!r}")


def main() -> int:
    from bot import system_instruction  # Loads the same configuration as the voice bot.

    if not os.getenv("OPENAI_API_KEY"):
        print("OPENAI_API_KEY is missing from Jarvie’s configuration. No GPT requests sent.")
        return 1
    failures = 0
    with OpenAI(base_url="https://api.openai.com/v1", max_retries=0, timeout=45) as client:
        for name, summary in cases().items():
            try:
                run_case(client, system_instruction(datetime(2026, 12, 18, 12)), summary)
            except AssertionError as exc:
                print(f"FAIL {name}: {exc}")
                failures += 1
            else:
                print(f"PASS {name}")
    return int(bool(failures))


if __name__ == "__main__":
    raise SystemExit(main())
