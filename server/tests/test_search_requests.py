"""What a spoken search request turns into, company matching, and the worker heartbeat."""

import threading
import time

import pytest
from career_fakes import call, write_profile
from fastapi.testclient import TestClient

from jarvie import config, jobs, worker
from jarvie.career import filters
from jarvie.career import tools as career_tools
from jarvie.career.filters import Criteria, company_key, judge
from jarvie.career.sources import RawPosting
from jarvie.dashboard import create_app
from jarvie.job_tools import job_status, start_brief, submit_brief

pytestmark = pytest.mark.usefixtures("temp_db")


@pytest.fixture
def profile_path(tmp_path, monkeypatch):
    path = write_profile(tmp_path)
    monkeypatch.setattr(config, "CAREER_PROFILE", path)
    return path


# --- what the user said replaces the profile's defaults ----------------------------


def test_request_answers_replace_profile_defaults(profile_path):
    # "Five paid biotech positions at big companies like Eli Lilly, not Merck or J&J"
    started = call(
        start_brief,
        kind="discover_postings",
        answers={
            "fields": "biotech",
            "max_results": 5,
            "include_companies": ["Eli Lilly"],
            "exclude_companies": "Merck and Johnson & Johnson",
        },
    )
    a = started["answers"]
    assert a["fields"] == ["biotech"]  # not the profile's four fields
    assert a["max_results"] == 5 and a["include_companies"] == ["Eli Lilly"]
    assert a["exclude_companies"] == ["Merck", "Johnson & Johnson"]
    assert a["paid_only"] is True  # still pre-filled from the profile
    assert "term" in [q["key"] for q in started["questions"]]


def test_a_bad_request_answer_keeps_the_brief_open(profile_path):
    started = call(start_brief, kind="discover_postings", answers={"max_results": "lots"})
    assert "number" in started["error"] and started["brief_id"]
    assert started["answers"]["fields"]  # profile defaults are still there


# --- company names match loosely -------------------------------------------------------


@pytest.mark.parametrize(
    "a, b",
    [
        ("Johnson & Johnson", "Johnson and Johnson"),
        ("Eli Lilly and Company", "eli lilly"),
        ("Merck & Co., Inc.", "Merck"),
        ("Genentech, Inc", "GENENTECH"),
    ],
)
def test_company_names_match(a, b):
    assert company_key(a) == company_key(b)


def test_coinbase_is_not_coin():
    assert company_key("Coinbase") != company_key("Coin")


def raw(company):
    return RawPosting(
        source="greenhouse",
        ats="greenhouse",
        company=company,
        title="Biotech Research Intern",
        url=f"https://x/{company}",
        location="Boston, MA",
        text="Protein engineering.",
    )


def test_exclude_and_include_use_loose_matching(profile_path):
    from datetime import date

    c = Criteria(
        graduation=date(2028, 5, 1),
        fields=["biotech"],
        include_companies=["Eli Lilly"],
        exclude_companies=["Johnson and Johnson", "Merck"],
    )
    assert judge(raw("Johnson & Johnson"), c).reason == "excluded company"
    assert judge(raw("Merck & Co."), c).reason == "excluded company"
    lilly, other = raw("Eli Lilly and Company"), raw("Acme Bio")
    assert filters.relevance(lilly, judge(lilly, c), c) > filters.relevance(
        other, judge(other, c), c
    )


# --- the worker heartbeat ----------------------------------------------------------


def test_no_worker_means_a_warning(profile_path):
    started = call(
        start_brief,
        kind="discover_postings",
        answers={"term": "Summer 2027", "search_beyond_boards": "no", "ai_score": "none"},
    )
    result = call(submit_brief, brief_id=started["brief_id"])
    assert result["worker_running"] is False and "jarvie.worker" in result["tell_user"]
    assert "jarvie.worker" in call(job_status, job_id=result["job_id"])["tell_user"]
    assert call(job_status)["worker_running"] is False
    letter = call(career_tools.write_cover_letter, posting_id=1)
    assert letter["worker_running"] is False
    assert (
        "worker isn't running"
        in TestClient(create_app(), base_url="http://localhost:7861").get("/jobs").text
    )


def test_running_worker_means_no_warning(profile_path):
    jobs.heartbeat()
    jobs.enqueue("find_email", {"name": "A B", "domain": "x.com"})
    assert jobs.worker_running() and jobs.worker_note() == {}
    assert (
        "worker isn't running"
        not in TestClient(create_app(), base_url="http://localhost:7861").get("/jobs").text
    )
    jobs.heartbeat(alive=False)  # clean shutdown
    assert not jobs.worker_running()


def test_stale_heartbeat_counts_as_stopped(monkeypatch):
    jobs.heartbeat()
    now = time.time()
    monkeypatch.setattr(jobs.time, "time", lambda: now + jobs.HEARTBEAT_STALE + 1)
    assert not jobs.worker_running()  # e.g. the worker crashed or the laptop slept


def test_worker_main_beats_while_running_and_clears_on_exit(monkeypatch):
    seen = []
    stop_after = threading.Event()

    def fake_pending(ctx, stop):
        seen.append(jobs.worker_running())
        return 0

    monkeypatch.setattr(worker, "run_pending", fake_pending)
    monkeypatch.setattr(worker, "run_ticks", lambda ctx: stop_after.set())
    monkeypatch.setattr("sys.argv", ["worker", "--once"])
    monkeypatch.setattr("dotenv.load_dotenv", lambda **kw: None)
    worker.main()
    assert seen == [True]  # alive while it ran
    assert not jobs.worker_running()  # cleared when it stopped


# --- company names as spoken --------------------------------------------------------


@pytest.mark.parametrize(
    "said, names, phrases",
    [
        ("Eli Lilly or promising start ups", ["Eli Lilly"], ["promising start ups"]),
        ("Merck and Johnson and Johnson", ["Merck", "Johnson and Johnson"], []),
        ("Merck and Pfizer", ["Merck", "Pfizer"], []),
        ("Johnson & Johnson, Merck", ["Johnson & Johnson", "Merck"], []),
        (["Merck", "Johnson & Johnson"], ["Merck", "Johnson & Johnson"], []),
        ("big companies like Eli Lilly", ["Eli Lilly"], ["big companies like Eli Lilly"]),
        ("none", [], []),
    ],
)
def test_company_names_from_speech(said, names, phrases):
    from jarvie.briefs import company_names

    assert company_names(said) == (names, phrases)


def test_descriptions_given_as_companies_move_to_notes(profile_path):
    from jarvie import briefs

    bid = briefs.start("discover_postings")
    a = briefs.answer(
        bid,
        {
            "include_companies": "Eli Lilly or promising start ups",
            "exclude_companies": "Merck and Johnson and Johnson",
        },
    )["answers"]
    assert a["include_companies"] == ["Eli Lilly"]
    assert a["exclude_companies"] == ["Merck", "Johnson and Johnson"]
    assert a["notes"] == "promising start ups"


def test_failed_jobs_can_be_retried_from_the_dashboard(profile_path):
    job_id = jobs.enqueue("discover_postings", {"ai_score": 0})
    jobs.claim_next()
    jobs.fail(job_id, "no handler for discover_postings")
    web = TestClient(create_app(), base_url="http://localhost:7861")
    assert "Retry" in web.get("/jobs").text
    web.post(f"/jobs/{job_id}/retry")
    job = jobs.get(job_id)
    assert job["status"] == "queued" and job["error"] is None
    assert "a failed job" in web.post(f"/jobs/{job_id}/retry").text


def test_every_page_shows_every_tab(profile_path):
    web = TestClient(create_app(), base_url="http://localhost:7861")
    tabs = [
        "Postings",
        "Pipeline",
        "Documents",
        "Compare",
        "Searches",
        "Jobs",
        "Contacts",
        "Outreach",
    ]
    for path in ("/", "/jobs", "/briefs", "/contacts", "/outreach", "/compare"):
        page = web.get(path).text
        nav = page[page.index("<nav>") : page.index("</nav>")]
        assert all(f">{t}</a>" in nav for t in tabs), (path, nav)


def test_status_tracks_submitted_job_in_this_conversation(profile_path):
    import asyncio

    from career_fakes import FakeParams
    from pipecat.processors.aggregators.llm_context import LLMContext

    params = FakeParams()
    params.context = LLMContext(messages=[])
    asyncio.run(
        start_brief(
            params,
            kind="discover_postings",
            start=True,
            answers={
                "term": "Summer 2027",
                "ai_score": "all",
                "search_beyond_boards": "yes",
            },
        )
    )
    submitted = params.result["job_id"]
    newer = jobs.enqueue("discover_postings", {})
    asyncio.run(job_status(params))
    assert params.result["job"]["job_id"] == submitted
    asyncio.run(job_status(params, job_id=newer))
    assert params.result["job"]["job_id"] == newer
    asyncio.run(job_status(params, recent=True))
    assert params.result["jobs"][0]["job_id"] == newer
    params.context = LLMContext(messages=[])
    asyncio.run(job_status(params))
    assert "jobs" in params.result
