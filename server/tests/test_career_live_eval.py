"""Exercise the real SDK request format against an in-memory HTTP transport."""

import json

import httpx
import pytest
from openai import OpenAI

from jarvie.career import live_eval


@pytest.mark.parametrize("scenario", ["ok", "stale", "omitted"])
def test_gpt_search_round_trip(scenario):
    summary = live_eval.cases()["overlap"]
    calls = [
        (
            "start_brief",
            {
                "kind": "discover_postings",
                "start": True,
                "answers": {
                    "term": "Summer 2027",
                    "kinds": ["internship"],
                    "fields": ["software engineering"],
                    "max_results": 4,
                    "ai_score": "all",
                    "search_beyond_boards": True,
                },
            },
        ),
        ("job_status", {"job_id": 731}),
    ]

    if scenario == "omitted":
        args = calls[0][1]
        del args["start"], args["answers"]["kinds"]

    def respond(request):
        data = json.loads(request.content)
        assert "job_status" in {tool["function"]["name"] for tool in data["tools"]}
        description = data["tools"][0]["function"]["description"]
        assert "start=true" in description and "answers.kinds" in description
        message = {"role": "assistant"}
        if calls:
            name, args = calls.pop(0)
            message["tool_calls"] = [
                {
                    "type": "function",
                    "id": "call_" + name,
                    "function": {"name": name, "arguments": json.dumps(args)},
                }
            ]
        else:
            assert summary in data["messages"][-1]["content"]
            message["content"] = "Confirmed 4 of 10." if scenario == "stale" else summary
        return httpx.Response(
            200, json={"choices": [{"index": 0, "message": message, "finish_reason": "stop"}]}
        )

    with OpenAI(
        api_key="synthetic", http_client=httpx.Client(transport=httpx.MockTransport(respond))
    ) as client:
        if scenario == "omitted":
            with pytest.raises(AssertionError, match=r"start=true and answers\.kinds"):
                live_eval.run_case(client, "synthetic prompt", summary)
        elif scenario == "stale":
            with pytest.raises(AssertionError, match="summary changed"):
                live_eval.run_case(client, "synthetic prompt", summary)
        else:
            live_eval.run_case(client, "synthetic prompt", summary)


def test_main_loads_bot_configuration_before_checking_key(monkeypatch):
    import sys
    from unittest.mock import MagicMock

    def load_config(**kwargs):
        monkeypatch.setenv("OPENAI_API_KEY", "synthetic")

    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    monkeypatch.delitem(sys.modules, "bot", raising=False)
    monkeypatch.setattr("dotenv.load_dotenv", load_config)
    monkeypatch.setattr(live_eval, "OpenAI", MagicMock())
    run = MagicMock()
    monkeypatch.setattr(live_eval, "run_case", run)
    assert live_eval.main() == 0
    assert run.call_count == len(live_eval.cases())
