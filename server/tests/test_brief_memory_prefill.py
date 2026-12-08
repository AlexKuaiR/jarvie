import asyncio
from types import SimpleNamespace

import pytest
from fastapi.testclient import TestClient
from test_career_phase1 import write_profile
from test_memory_tools import call, greeted, say

from jarvie import briefs, config, job_tools
from jarvie.dashboard import create_app
from jarvie.memory import store
from jarvie.memory.tools import recall_memory, remember

pytestmark = pytest.mark.usefixtures("temp_db")


@pytest.fixture(autouse=True)
def no_profile(tmp_path, monkeypatch):
    monkeypatch.setattr(config, "CAREER_PROFILE", tmp_path / "absent.toml")


def keep(key, value, **kwargs):
    source = store.Source("voice", value)
    return store.save("preference", value, sources=[source], key=key, **kwargs)


def by_voice(kind):
    results = []

    async def result_callback(result):
        results.append(result)

    params = SimpleNamespace(result_callback=result_callback)
    asyncio.run(job_tools.start_brief(params, kind))
    return briefs.get(results[0]["brief_id"])


def by_dashboard(kind):
    client = TestClient(create_app(), base_url="http://127.0.0.1:7861")
    client.post("/briefs", data={"kind": kind})
    return briefs.open_briefs()[0]


@pytest.mark.parametrize("start", [by_voice, by_dashboard])
def test_remembered_preferences_prefill_and_stay_editable(start):
    keep("discover_postings.term", "Summer 2027")
    keep("discover_postings.exclude_companies", "Meta, Merck")
    brief = start("discover_postings")
    assert brief["answers"] == {"term": "Summer 2027", "exclude_companies": ["Meta", "Merck"]}
    assert brief["status"] == "open" and brief["job_id"] is None
    changed = briefs.answer(brief["id"], {"term": "Fall 2027"})
    assert changed["answers"]["term"] == "Fall 2027"


def test_only_allowlisted_keys_are_used():
    for kind, questions in briefs.QUESTIONS.items():
        for q in questions:
            if (kind, q.key) not in job_tools.PREFILL_ALLOWED:
                keep(f"{kind}.{q.key}", "1")
    keep("term", "Summer 2027")  # no kind, so not a prefill key
    assert job_tools._brief_prefill("discover_postings") == {}
    assert job_tools._brief_prefill("find_contacts") == {}
    never = {"ai_score", "search_beyond_boards", "draft_after", "max_results", "max_contacts"}
    never |= {"resume", "paid_only"}
    assert not never & {question for _, question in job_tools.PREFILL_ALLOWED}


def test_sensitive_and_unusable_memories_are_skipped():
    keep("find_contacts.roles", "recruiter", sensitive=True)
    keep("find_contacts.schools", "Stanford")  # not one of the choices
    keep("find_contacts.purpose", "coffee chat")
    keep("discover_postings.include_companies", "promising startups")  # no names in it
    assert job_tools._brief_prefill("find_contacts") == {"purpose": "coffee_chat"}
    assert job_tools._brief_prefill("discover_postings") == {}


@pytest.mark.parametrize("line, expected", [("min_prestige = 1\n", 1), ("", 4)])
def test_profile_value_wins(tmp_path, monkeypatch, line, expected):
    path = write_profile(tmp_path)
    kept = [x for x in path.read_text().splitlines() if not x.startswith("min_prestige")]
    path.write_text(line + "\n".join(kept))
    monkeypatch.setattr(config, "CAREER_PROFILE", path)
    keep("discover_postings.min_prestige", "4")
    assert job_tools._brief_prefill("discover_postings")["min_prestige"] == expected


def test_remember_with_key():
    context = greeted()
    say(context, "Always search Summer 2027. Remember that.")
    args = {"summary": "Summer 2027", "kind": "preference", "sensitive": False}
    refused = call(remember, context, key="discover_postings.ai_score", **args)
    assert refused["saved"] is False and store.list() == []
    saved = call(remember, context, key="discover_postings.term", **args)
    assert store.get(saved["id"]).key == "discover_postings.term"
    [found] = call(recall_memory, context, query="summer")["memories"]
    assert found["key"] == "discover_postings.term"
    say(context, "Remember Summer 2027 again.")
    again = call(remember, context, key="discover_postings.term", **args)
    assert (again["saved"], again["id"], again["revision"]) == (False, saved["id"], 1)
