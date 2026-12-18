"""Phase 2: research agent, worker, cost caps, and the real SDK path (mocked HTTP)."""

import pytest
from agent_fakes import FakeAgent, message, mock_anthropic
from career_fakes import board_client, call, write_profile

from jarvie import briefs, config, jobs, worker
from jarvie.career import postings, profile
from jarvie.career import tools as career_tools
from jarvie.llm import ClaudeAgent, LLMError, cached_system

pytestmark = pytest.mark.usefixtures("temp_db")


@pytest.fixture
def prof(tmp_path, monkeypatch):
    path = write_profile(tmp_path)
    monkeypatch.setattr(config, "CAREER_PROFILE", path)
    return profile.load(path)


def ctx_with(agent, prof) -> worker.WorkerContext:
    return worker.WorkerContext(
        agent=agent, profile_loader=lambda: prof, extra={"http_client": board_client()}
    )


def score_everything(prompt, tools):
    """Script: score each posting_id in the prompt; for open web searches, save one lab."""
    import re

    save = tools["save_posting"]
    ids = [int(i) for i in re.findall(r"posting_id (\d+)", prompt)]
    for i in ids:
        save(
            company="x",
            title="x",
            posting_id=i,
            prestige=4,
            prestige_reason="known",
            competitiveness=4,
            competitiveness_reason="selective",
            ownership=3,
            ownership_reason="standard",
            fit_score=0.7,
            fit_reasons="good",
            process=["oa"],
        )
    if not ids and "Search the web" in prompt:
        save(
            company="Kim Lab, UC Berkeley",
            title="Undergraduate Researcher",
            kind="research",
            url="https://kimlab.berkeley.edu/join",
            fields=["biology"],
            prestige=2,
            fit_score=0.6,
        )
    return f"scored {len(ids)}"


# --- score_posting ---------------------------------------------------------------


def test_pasted_handshake_text_is_scored_and_saved(prof):
    def script(prompt, tools):
        assert "<posting>" in prompt
        tools["save_posting"](
            company="Acme",
            title="Bio Intern",
            kind="internship",
            fields=["biology"],
            paid=True,
            pay="$30/hr",
            fit_score=0.8,
            skills=["PCR"],
            process=["interview"],
        )

    agent = FakeAgent(script)
    job_id = call(career_tools.add_posting, url_or_text="Handshake: Acme Bio Intern, $30/hr")[
        "job_id"
    ]
    assert worker.run_pending(ctx_with(agent, prof)) == 1

    job = jobs.get(job_id)
    assert job["status"] == "done" and job["cost_usd"] == pytest.approx(0.10)
    [pid] = job["result"]["saved"]
    p = postings.get(pid)
    assert (p["source"], p["pay"], p["skills"]) == ("handshake", "$30/hr", ["PCR"])
    assert agent.calls[0]["web_fetch"] == 0  # pasted text needs no fetching
    # The resume and rubric go in the cached system prompt.
    assert "Alex K" in agent.calls[0]["system"][0]["text"]
    assert agent.calls[0]["system"][0]["cache_control"] == {"type": "ephemeral"}


def test_url_posting_allows_fetching(prof):
    agent = FakeAgent(lambda prompt, tools: "login wall, nothing saved")
    job_id = jobs.enqueue("score_posting", {"url": "https://jobs.example.com/1"})
    worker.run_pending(ctx_with(agent, prof))
    assert agent.calls[0]["web_fetch"] == 2
    job = jobs.get(job_id)
    assert job["status"] == "failed"  # not a misleading "done" with nothing saved
    assert "login wall" in job["error"] and "Paste the posting's text" in job["error"]


def test_bad_tool_arguments_are_returned_to_the_model(prof):
    replies = []

    def script(prompt, tools):
        replies.append(tools["save_posting"](company="A", title="B", prestige=9))
        replies.append(tools["save_posting"](company="A", title="B", fit_score=3))
        replies.append(tools["save_posting"](company="A", title="B", posting_id=999))

    jobs.enqueue("score_posting", {"text": "x"})
    worker.run_pending(ctx_with(FakeAgent(script), prof))
    assert all(r.startswith("error") for r in replies)
    assert postings.search() == []


# --- discover_postings -----------------------------------------------------------


def test_discovery_from_brief_ingests_then_scores_then_searches_web(prof):
    bid = briefs.start("discover_postings")
    briefs.answer(
        bid,
        {
            "kinds": "both",
            "fields": "machine learning, biology, biotech",
            "term": "Summer 2027",
            "max_results": 10,
            "search_beyond_boards": "yes",
            "ai_score": "all",
        },
    )
    job_id = briefs.submit(bid)
    agent = FakeAgent(score_everything)
    worker.run_pending(ctx_with(agent, prof))

    job = jobs.get(job_id)
    assert job["status"] == "done", job["error"]
    result = job["result"]
    assert result["from_job_boards"] >= 1
    assert len(result["scored"]) == result["from_job_boards"] + 1  # + the web-found lab
    lab = [p for p in postings.search(kind="research") if "Kim Lab" in p["company"]]
    assert lab and lab[0]["url"] == "https://kimlab.berkeley.edu/join"
    scored = postings.get(result["scored"][0])
    assert scored["prestige"] == 4 and scored["fit_score"] == 0.7
    assert agent.calls[-1]["web_search"] == 8  # the open web search step


def test_discovery_stops_at_job_budget(prof, monkeypatch):
    monkeypatch.setenv("CAREER_JOB_BUDGET_USD", "0.05")
    job_id = jobs.enqueue(
        "discover_postings",
        {
            "kinds": ["internship", "research"],
            "max_results": 25,
            "ai_score": -1,
            "search_beyond_boards": True,
        },
    )
    agent = FakeAgent(score_everything, cost=0.10)
    worker.run_pending(ctx_with(agent, prof))
    result = jobs.get(job_id)["result"]
    assert result["stopped_early_for_budget"] is True
    assert len(agent.calls) == 1  # one chunk, then the budget was spent


# --- worker ----------------------------------------------------------------------


def test_worker_records_expected_failures_and_crashes(prof):
    def fail(prompt, tools):
        raise LLMError("Anthropic API key missing or invalid (set ANTHROPIC_API_KEY)")

    bad = jobs.enqueue("score_posting", {"text": "x"})
    empty = jobs.enqueue("score_posting", {})
    worker.run_pending(ctx_with(FakeAgent(fail), prof))
    assert "ANTHROPIC_API_KEY" in jobs.get(bad)["error"]
    assert "needs posting_ids, a url or text" in jobs.get(empty)["error"]

    def crash(prompt, tools):
        raise RuntimeError("bug")

    boom = jobs.enqueue("score_posting", {"text": "x"})
    after = jobs.enqueue("score_posting", {"text": "y"})
    worker.run_pending(ctx_with(FakeAgent(crash), prof))
    assert jobs.get(boom)["error"].startswith("internal error")
    assert jobs.get(after)["status"] == "failed"  # the loop kept going


def test_daily_budget_leaves_jobs_queued(prof, monkeypatch):
    monkeypatch.setenv("JARVIE_DAILY_BUDGET_USD", "0.15")
    for _ in range(3):
        jobs.enqueue("score_posting", {"text": "x"})

    def save_one(prompt, tools):
        tools["save_posting"](company="A", title="B")

    ran = worker.run_pending(ctx_with(FakeAgent(save_one, cost=0.10), prof))
    assert ran == 2
    assert [j["status"] for j in jobs.recent()] == ["queued", "done", "done"]


def test_missing_profile_fails_the_job_clearly(monkeypatch, tmp_path):
    monkeypatch.setattr(config, "CAREER_PROFILE", tmp_path / "missing.toml")
    job_id = jobs.enqueue("score_posting", {"text": "x"})
    worker.run_pending(worker.WorkerContext(agent=FakeAgent(lambda p, t: None)))
    error = jobs.get(job_id)["error"]
    assert "career_profile.example.toml" in error and not error.startswith("internal")


# --- real SDK path with a mocked HTTP layer (no API key needed) -------------------


def test_claude_agent_runs_tool_loop_against_mocked_api():
    seen: list = []
    client = mock_anthropic(
        [
            message(
                [{"type": "tool_use", "id": "t1", "name": "save_x", "input": {"name": "Acme"}}],
                stop="tool_use",
                cache_read_input_tokens=500,
                server_tool_use={"web_search_requests": 2},
            ),
            message([{"type": "text", "text": "Saved."}]),
        ],
        seen,
    )
    got = []

    def save_x(name: str) -> str:
        """Save x.

        Args:
            name: Name.
        """
        got.append(name)
        return "ok"

    result = ClaudeAgent(client=client).run(cached_system("stable"), "go", [save_x], web_search=3)
    assert got == ["Acme"] and result.text == "Saved."
    assert result.usage.web_searches == 2
    # 2200 in, 200 out, 500 cache reads, 2 searches at Opus 5.5 prices
    assert result.usage.cost_usd == pytest.approx((2000 * 4 + 200 * 20 + 500 * 0.2) / 1e6 + 0.02)
    body = seen[0]["body"]
    assert body["model"] == "claude-opus-5-5"
    assert body["thinking"] == {"type": "adaptive"}
    assert body["fallbacks"] == "default"
    assert "server-side-fallback-2026-07-01" in seen[0]["headers"]["anthropic-beta"]
    assert {t["name"] for t in body["tools"]} == {"save_x", "web_search"}


def test_refusal_becomes_an_llm_error():
    client = mock_anthropic([message([{"type": "text", "text": ""}], stop="refusal")])
    with pytest.raises(LLMError, match="declined"):
        ClaudeAgent(client=client).run(cached_system("s"), "go", [])


def test_missing_anthropic_key_is_a_clear_error(monkeypatch):
    import anthropic
    import httpx2
    from pydantic import BaseModel

    from jarvie.llm import ClaudeWriter

    for var in ("ANTHROPIC_API_KEY", "ANTHROPIC_AUTH_TOKEN", "ANTHROPIC_PROFILE"):
        monkeypatch.delenv(var, raising=False)
    # Either the SDK finds no credentials (TypeError) or a stored profile is rejected (401).
    unauthorized = httpx2.MockTransport(
        lambda r: httpx2.Response(
            401, json={"type": "error", "error": {"type": "authentication_error", "message": "x"}}
        )
    )
    client = anthropic.Anthropic(
        max_retries=0, http_client=anthropic.DefaultHttpxClient(transport=unauthorized)
    )

    class Out(BaseModel):
        x: str

    with pytest.raises(LLMError, match="ANTHROPIC_API_KEY"):
        ClaudeAgent(client=client).run(cached_system("s"), "go", [])
    with pytest.raises(LLMError, match="ANTHROPIC_API_KEY"):
        ClaudeWriter(client=client).write(cached_system("s"), "go", Out)


# --- getting the number of postings asked for ------------------------------------


def posting_ids_in(prompt):
    import re

    return [int(i) for i in re.findall(r"posting_id (\d+):", prompt)]


def score(tools, pid):
    tools["save_posting"](company="x", title="x", posting_id=pid, fit_score=0.7)


def scores_except(never: set[int] | None = None, first_seen_fails: bool = False):
    """Script: score what it's given, except certain postings, as a model that skips them."""
    never = set() if never is None else never

    def script(prompt, tools):
        ids = posting_ids_in(prompt)
        if first_seen_fails and not never and ids:
            never.add(ids[0])
        for pid in ids:
            if pid not in never:
                score(tools, pid)

    script.never = never
    return script


def run_search(prof, agent, **params):
    job_id = jobs.enqueue(
        "discover_postings",
        {"kinds": ["internship", "research"], "max_results": 2, "ai_score": -1, **params},
    )
    worker.run_pending(ctx_with(agent, prof))
    return jobs.get(job_id)


def test_posting_the_model_skips_once_is_retried(prof):
    seen = []

    def script(prompt, tools):
        ids = posting_ids_in(prompt)
        seen.append(ids)
        for pid in ids[: 1 if len(seen) == 1 else None]:  # first call leaves one out
            score(tools, pid)

    job = run_search(prof, FakeAgent(script))
    assert job["status"] == "done", job["error"]
    r = job["result"]
    assert len(r["scored"]) == 2 and r["failed"] == [] and r["replacements"] == []
    assert seen[1] == seen[0][1:]  # only the missing one goes back to the model


def test_posting_that_keeps_failing_is_replaced_and_stays_saved_unscored(prof):
    script = scores_except(first_seen_fails=True)
    job = run_search(prof, FakeAgent(script))
    assert job["status"] == "done", job["error"]
    r = job["result"]
    [bad] = script.never
    [failed] = r["failed"]
    assert failed["posting_id"] == bad and failed["reason"]
    assert len(r["scored"]) == 2 and bad not in r["scored"]
    assert len(r["replacements"]) == 1 and r["replacements"][0] in r["scored"]
    assert postings.get(bad)["fit_score"] is None  # kept, and can be scored later
    assert r["unscored"] == 1 and r["from_job_boards"] == 3
    assert failed["title"] in r["summary"] and "replac" in r["summary"]
    assert r["dropped"].get("over max_results", 0) == 0  # the replacement came from there


def test_failed_model_call_does_not_end_the_search(prof):
    calls = []

    def script(prompt, tools):
        calls.append(prompt)
        if len(calls) == 1:
            raise LLMError("codex took longer than 600s")
        for pid in posting_ids_in(prompt):
            score(tools, pid)

    job = run_search(prof, FakeAgent(script))
    assert job["status"] == "done", job["error"]
    assert len(job["result"]["scored"]) == 2 and job["result"]["failed"] == []


def test_model_that_never_works_still_fails_the_job_clearly(prof):
    def script(prompt, tools):
        raise LLMError("codex isn't signed in; run `codex` once in a terminal and log in")

    agent = FakeAgent(script)
    job = run_search(prof, agent)
    assert job["status"] == "failed" and "isn't signed in" in job["error"]
    assert len(agent.calls) == 2  # two failed calls in a row end it


def test_subscription_limit_requeues_the_job(prof):
    from jarvie.cli_models import SubscriptionLimit

    def script(prompt, tools):
        raise SubscriptionLimit("codex: plan usage limit reached")

    assert run_search(prof, FakeAgent(script))["status"] == "queued"


def test_rerun_after_a_limit_does_not_score_more_than_asked(prof):
    from jarvie.career import research_agent
    from jarvie.cli_models import SubscriptionLimit
    from jarvie.llm import Usage

    def limit_on_web(prompt, tools):
        ids = posting_ids_in(prompt)
        for pid in ids:
            score(tools, pid)
        if not ids:
            raise SubscriptionLimit("codex: plan usage limit reached")

    job = {
        "id": 77,
        "params": {
            "kinds": ["internship", "research"],
            "max_results": 2,
            "ai_score": 2,
            "search_beyond_boards": True,
        },
    }

    def run(script):
        return research_agent.discover_postings(
            job, lambda: FakeAgent(script), prof, Usage(), board_client()
        )

    with pytest.raises(SubscriptionLimit):
        run(limit_on_web)
    first = [p["id"] for p in postings.search(limit=50) if p["fit_score"] is not None]
    assert len(first) == 2
    r = run(scores_except())
    assert sorted(r["scored"]) == sorted(first)  # the same two, not two more
    assert [p["id"] for p in postings.search(limit=50) if p["fit_score"] is not None] == first


def test_shortfall_is_reported_when_candidates_run_out(prof):
    script = scores_except(first_seen_fails=True)
    job = run_search(prof, FakeAgent(script), max_results=50)
    assert job["status"] == "done", job["error"]
    r = job["result"]
    assert r["requested"] == 50 and len(r["failed"]) == 1
    assert "No more matching postings" in r["summary"]


def test_rounds_are_capped_when_cost_never_stops_them(prof, monkeypatch):
    from jarvie.career import research_agent

    monkeypatch.setattr(research_agent, "MAX_SCORING_ROUNDS", 2)
    agent = FakeAgent(lambda prompt, tools: "nothing", cost=0)
    job = run_search(prof, agent)
    assert job["status"] == "done", job["error"]
    assert len(agent.calls) == 2
    assert job["result"]["scored"] == [] and len(job["result"]["failed"]) == 2
    assert "retry limit" in job["result"]["summary"]


def test_ai_score_smaller_than_max_results_scores_only_that_many(prof):
    job = run_search(prof, FakeAgent(scores_except()), ai_score=1)
    r = job["result"]
    assert len(r["scored"]) == 1 and r["from_job_boards"] == 2 and r["unscored"] == 1


def test_ai_score_failure_uses_a_saved_posting_before_saving_another(prof):
    script = scores_except(first_seen_fails=True)
    job = run_search(prof, FakeAgent(script), ai_score=1)
    r = job["result"]
    assert len(r["scored"]) == 1 and len(r["failed"]) == 1
    assert r["from_job_boards"] == 2  # the replacement was already saved


def test_repeat_search_finds_new_postings(prof):
    first = run_search(prof, FakeAgent(scores_except()))["result"]
    second = run_search(prof, FakeAgent(scores_except()), max_results=1)["result"]
    assert len(second["scored"]) == 1 and not set(first["scored"]) & set(second["scored"])
    assert second["skipped_already_scored"] == 2
    assert "already scored" in second["summary"]


def test_saved_but_unscored_postings_are_still_eligible(prof):
    saved = run_search(prof, FakeAgent(scores_except()), ai_score=0)["result"]
    assert saved["scored"] == [] and saved["from_job_boards"] == 2
    found = {p["id"] for p in postings.search(limit=50)}
    again = run_search(prof, FakeAgent(scores_except()))["result"]
    assert set(again["scored"]) == found and again["skipped_already_scored"] == 0


def web_saver(per_call: int):
    made = []

    def script(prompt, tools):
        for _ in range(per_call):
            n = len(made)
            made.append(
                tools["save_posting"](
                    company=f"Lab {n}",
                    title="Researcher",
                    url=f"https://lab{n}.example.edu/join",
                    kind="research",
                    fit_score=0.6,
                )
            )

    script.made = made
    return script


def test_web_search_is_capped_at_the_number_asked_for(prof):
    script = web_saver(per_call=3)
    agent = FakeAgent(script)
    job = run_search(prof, agent, ai_score=0, search_beyond_boards=True)
    r = job["result"]
    assert r["from_web"] == 2 and "at most 2" in agent.calls[0]["prompt"]
    assert not script.made[2].startswith("error")  # no repair round for hitting the cap
    assert script.made[2].startswith("not saved")
    assert len(agent.calls) == 1
    assert "Web search saved 2 of up to 2" in r["summary"]


def test_web_search_tries_once_more_when_short(prof):
    script = web_saver(per_call=1)
    agent = FakeAgent(script)
    r = run_search(prof, agent, ai_score=0, max_results=3, search_beyond_boards=True)["result"]
    assert len(agent.calls) == 2 and r["from_web"] == 2  # one follow-up, not a loop
    assert "Lab 0" in agent.calls[1]["prompt"] and "at most 2" in agent.calls[1]["prompt"]
    assert "Web search saved 2 of up to 3" in r["summary"]


def test_web_postings_already_scored_do_not_use_the_cap(prof):
    postings.save("Old Lab", "Researcher", "web", url="https://old.example.edu", fit_score=0.5)
    replies = []

    def script(prompt, tools):
        replies.append(
            tools["save_posting"](company="Old Lab", title="R", url="https://old.example.edu")
        )
        replies.append(
            tools["save_posting"](company="New Lab", title="R", url="https://new.example.edu")
        )

    agent = FakeAgent(script)
    r = run_search(prof, agent, ai_score=0, max_results=1, search_beyond_boards=True)["result"]
    assert r["from_web"] == 1 and r["web_already_known"] == 1
    assert all(reply.startswith("saved") for reply in replies)
    assert len(agent.calls) == 1


def test_web_failure_keeps_board_results_and_is_reported(prof):
    def script(prompt, tools):
        ids = posting_ids_in(prompt)
        if not ids:
            raise LLMError("couldn't reach the Anthropic API")
        for pid in ids:
            score(tools, pid)

    job = run_search(prof, FakeAgent(script), search_beyond_boards=True)
    assert job["status"] == "done", job["error"]
    assert len(job["result"]["scored"]) == 2
    assert "couldn't reach the Anthropic API" in job["result"]["summary"]


def test_every_save_rejection_is_logged(prof):
    from jarvie.career import research_agent

    log = research_agent.SaveLog()
    save = research_agent.make_save_posting(log, None, "web", ("swe", "mle"))
    save(company="A", title="B", fit_score=3)
    save(company="A", title="B", posting_id=999)
    save(company="A", title="B", resume="nope")
    assert len(log.errors) == 3


def test_summary_reaches_the_chatbot_and_the_dashboard(prof):
    from fastapi.testclient import TestClient

    from jarvie import job_tools
    from jarvie.dashboard import create_app

    job = run_search(prof, FakeAgent(scores_except()))
    reply = call(job_tools.job_status, job_id=job["id"])
    assert reply["job"]["result"]["summary"].startswith("You asked for 2.")
    assert (
        "You asked for 2."
        in TestClient(create_app(), base_url="http://localhost:7861").get("/jobs").text
    )


def test_errors_ending_scoring_report_every_posting_that_was_tried(prof):
    calls = []

    def script(prompt, tools):
        ids = posting_ids_in(prompt)
        calls.append(ids)
        if len(calls) == 1:
            score(tools, ids[0])  # one gets through, so the job isn't a total failure
            return
        raise LLMError("codex failed: boom")

    job = run_search(prof, FakeAgent(script))
    assert job["status"] == "done", job["error"]
    r = job["result"]
    assert len(calls) == 3  # the retry and the replacement both errored, which ends it
    assert len(r["scored"]) == 1 and r["from_job_boards"] == 3
    assert [f["reason"] for f in r["failed"]] == ["codex failed: boom"] * 2
    assert "repeated errors" in r["summary"] and "boom" in r["summary"]


def test_postings_never_tried_are_not_reported_as_failed(prof):
    from jarvie.career import research_agent
    from jarvie.llm import Usage

    saved = [
        postings.get(postings.save(f"Co {i}", "Intern", "web", url=f"https://x.example/{i}"))
        for i in range(25)
    ]
    calls = []

    def script(prompt, tools):
        calls.append(posting_ids_in(prompt))
        if len(calls) == 1:
            score(tools, calls[0][0])
            return
        raise LLMError("codex failed: boom")

    outcome = research_agent.score_to_target(
        saved,
        lambda n: [],
        25,
        FakeAgent(script),
        prof,
        Usage(),
        None,
        research_agent.SaveLog(),
    )
    assert [len(c) for c in calls] == [8, 8, 8]  # stopped before the last chunk of 1
    assert len(outcome.scored) == 1 and len(outcome.failed) == 23
    assert saved[24]["id"] not in {f["posting_id"] for f in outcome.failed}
    assert outcome.model_error == "codex failed: boom"


def test_summary_says_when_the_boards_ran_out_even_if_all_scored(prof):
    r = run_search(prof, FakeAgent(scores_except()), max_results=50)["result"]
    assert r["failed"] == [] and len(r["scored"]) == r["from_job_boards"] < 50
    assert "No more matching postings" in r["summary"]


def test_rerun_after_a_limit_does_not_save_more_web_postings_than_asked(prof):
    from jarvie.career import research_agent
    from jarvie.cli_models import SubscriptionLimit
    from jarvie.llm import Usage

    job = {
        "id": 78,
        "params": {
            "kinds": ["research"],
            "max_results": 2,
            "ai_score": 0,
            "search_beyond_boards": True,
        },
    }

    def save(tools, n):
        return tools["save_posting"](
            company=f"Lab {n}", title="R", url=f"https://lab{n}.example.edu", fit_score=0.6
        )

    def interrupted(prompt, tools):
        save(tools, 0)
        raise SubscriptionLimit("codex: plan usage limit reached")

    replies = []

    def rerun(prompt, tools):
        replies.extend(save(tools, n) for n in (0, 1, 2))

    def run(script):
        return research_agent.discover_postings(
            job, lambda: FakeAgent(script), prof, Usage(), board_client()
        )

    with pytest.raises(SubscriptionLimit):
        run(interrupted)
    r = run(rerun)
    assert r["from_web"] == 2 and replies[2].startswith("not saved")


# --- the same job listed on two boards ---------------------------------------------


def duplicate_board_client(**simplify_fields):
    """The usual boards, with Acme's ML internship also listed on Simplify."""
    import httpx
    from career_fakes import SIMPLIFY, board_handler

    extra = {
        "company_name": "Acme Bio, Inc.",
        "title": "Machine Learning Intern - Summer 2027",
        "url": "https://acme.wd1.myworkdayjobs.com/ml",
        "locations": ["South San Francisco, CA"],
        "terms": ["Summer 2027"],
        "active": True,
        "is_visible": True,
        "category": "Data Science, AI & Machine Learning",
        **simplify_fields,
    }

    def handler(request):
        if "SimplifyJobs/Summer2027-Internships" in str(request.url):
            return httpx.Response(200, json=[extra, *SIMPLIFY])
        return board_handler(request)

    return httpx.AsyncClient(transport=httpx.MockTransport(handler))


def board_search(prof, client, **params):
    job_id = jobs.enqueue(
        "discover_postings",
        {"kinds": ["internship", "research"], "max_results": 50, "ai_score": 0, **params},
    )
    ctx = worker.WorkerContext(
        agent=FakeAgent(scores_except()), profile_loader=lambda: prof, extra={"http_client": client}
    )
    worker.run_pending(ctx)
    return jobs.get(job_id)


GREENHOUSE_URL = "https://boards.greenhouse.io/acme/jobs/1"
SIMPLIFY_URL = "https://acme.wd1.myworkdayjobs.com/ml"


def acme_ml_rows():
    return [p for p in postings.search(limit=50, query="acme") if "Machine" in p["title"]]


def test_same_job_on_two_boards_is_saved_once_with_the_company_board_link(prof):
    r = board_search(prof, duplicate_board_client())["result"]
    [row] = acme_ml_rows()
    assert row["url"] == GREENHOUSE_URL  # the apply assistant can fill this one
    assert r["dropped"]["duplicate listing"] == 1


def test_same_title_in_another_city_is_a_different_job(prof):
    board_search(prof, duplicate_board_client(locations=["Boston, MA"]))
    assert {p["url"] for p in acme_ml_rows()} == {GREENHOUSE_URL, SIMPLIFY_URL}


def test_listing_of_a_job_already_saved_elsewhere_reuses_that_row(prof):
    pid = postings.save(
        "Acme Bio", "Machine Learning Intern, Summer 2027", "simplify", url=SIMPLIFY_URL
    )
    job = board_search(prof, duplicate_board_client(active=False))
    [row] = acme_ml_rows()
    assert row["id"] == pid and row["url"] == SIMPLIFY_URL
    assert row["raw_text"]  # gained the description the first listing lacked
    assert row["found_by_job"] == job["id"]


def test_job_scored_under_another_listing_does_not_count_as_new(prof):
    postings.save(
        "Acme Bio",
        "Machine Learning Intern, Summer 2027",
        "simplify",
        url=SIMPLIFY_URL,
        fit_score=0.8,
    )
    r = board_search(prof, duplicate_board_client(active=False))["result"]
    assert r["skipped_already_scored"] == 1 and len(acme_ml_rows()) == 1


def test_web_result_for_a_saved_job_updates_it_and_does_not_use_the_cap(prof):
    pid = postings.save("Kim Lab", "Undergraduate Researcher", "web", url="https://a.example")
    replies = []

    def script(prompt, tools):
        replies.append(
            tools["save_posting"](
                company="Kim Lab",
                title="Undergraduate Researcher",
                url="https://b.example/join",
                kind="research",
                fit_score=0.9,
            )
        )

    agent = FakeAgent(script)
    r = run_search(prof, agent, ai_score=0, max_results=1, search_beyond_boards=True)["result"]
    assert postings.get(pid)["fit_score"] == 0.9 and postings.get(pid)["url"] == "https://a.example"
    assert r["from_web"] == 0 and r["web_already_known"] == 1


# --- a search with no number given ---------------------------------------------------


def test_web_search_keeps_its_small_cap_when_no_number_was_given(prof):
    bid = briefs.start("discover_postings")
    briefs.answer(
        bid,
        {
            "kinds": "both",
            "fields": "biology",
            "term": "Summer 2027",
            "search_beyond_boards": "yes",
            "ai_score": "none",
        },
    )
    job_id = briefs.submit(bid)
    agent = FakeAgent(web_saver(per_call=20))
    worker.run_pending(ctx_with(agent, prof))
    r = jobs.get(job_id)["result"]
    assert "at most 8" in agent.calls[0]["prompt"] and r["from_web"] == 8
    assert "No number given" in r["summary"] and "up to 8" in r["summary"]


def test_web_search_uses_the_number_you_say(prof):
    bid = briefs.start("discover_postings")
    briefs.answer(
        bid,
        {
            "kinds": "both",
            "fields": "biology",
            "term": "Summer 2027",
            "search_beyond_boards": "yes",
            "ai_score": "none",
            "max_results": 12,
        },
    )
    job_id = briefs.submit(bid)
    agent = FakeAgent(web_saver(per_call=20))
    worker.run_pending(ctx_with(agent, prof))
    r = jobs.get(job_id)["result"]
    assert "at most 12" in agent.calls[0]["prompt"] and r["from_web"] == 12
    assert r["summary"].startswith("You asked for 12.")


def test_repeated_web_hits_count_first_scores_once(prof):
    for i in range(4):
        postings.save(
            f"Lab {i}", "Intern", "web", url=f"https://lab{i}.example", terms=["Summer 2027"]
        )

    def script(prompt, tools):
        for i in range(4):
            tools["save_posting"](
                company=f"Lab {i}",
                title="Intern",
                url=f"https://lab{i}.example",
                term="Summer 2027",
                fit_score=0.8,
            )

    result = run_search(
        prof,
        FakeAgent(script),
        kinds=["research"],
        fields=["quant"],
        max_results=4,
        term="Summer 2027",
        ai_score=4,
        search_beyond_boards=True,
    )["result"]
    assert result["from_web"] == result["new_postings"] == 0
    assert result["existing_postings"] == result["web_existing_newly_scored"] == 4
    assert len(result["scored"]) == result["newly_scored"] == 4
    assert "4 received their first AI score" in result["summary"]


def test_web_discovery_distinguishes_recruiting_cycles(prof):
    old = postings.save(
        "Lab", "Intern", "web", url="https://lab.example", terms=["Summer 2026"], fit_score=0.3
    )

    def script(prompt, tools):
        save = tools["save_posting"]
        assert "error" in save(
            company="Lab", title="Intern", url="https://lab.example", term="Summer 2026"
        )
        save(
            company="Lab",
            title="Intern",
            url="https://lab.example",
            term="Summer 2027",
            fit_score=0.8,
        )

    result = run_search(
        prof,
        FakeAgent(script),
        max_results=1,
        term="Summer 2027",
        ai_score=0,
        search_beyond_boards=True,
    )["result"]
    assert result["from_web"] == 1 and postings.get(old)["fit_score"] == 0.3
    assert postings.get(result["scored"][0])["terms"] == ["Summer 2027"]


@pytest.mark.parametrize("url", ["https://delta.wd1.myworkdayjobs.com/x", "https://old.example"])
def test_previous_board_cycle_does_not_hide_current_internship(prof, url):
    old = postings.save(
        "Delta Therapeutics",
        "Computational Biology Intern",
        "simplify",
        url=url,
        terms=["Summer 2026"],
        fit_score=0.6,
    )
    result = board_search(prof, board_client(), term="Summer 2027")["result"]
    rows = postings.search(query="Delta Therapeutics")
    assert result["skipped_already_scored"] == 0
    assert len(rows) == 2 and postings.get(old)["terms"] == ["Summer 2026"]
    assert next(row for row in rows if row["id"] != old)["terms"] == ["Summer 2027"]
