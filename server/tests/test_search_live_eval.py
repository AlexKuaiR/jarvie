"""The search live eval's own checks, with a scripted model and canned web pages."""

import asyncio
import contextlib
import importlib
import json
from types import SimpleNamespace

import httpx
import pytest

from jarvie import config, jobs

pytestmark = pytest.mark.usefixtures("temp_db")


def search(**answers):
    """A complete job search request, as a tool call."""
    base = {"kinds": ["internship"], "fields": ["software engineering"], "term": "Summer 2027"}
    base |= {"search_beyond_boards": False, "ai_score": "none"}
    return "start_brief", {
        "kind": "discover_postings",
        "start": True,
        "answers": base | answers,
    }


def people(**answers):
    return "start_brief", {"kind": "find_contacts", "start": True, "answers": answers}


# What a bot that gets each conversation right does, after its greeting. Ids start at 1.
CORRECT = {
    "shortfall": [
        search(max_results=2, ai_score=2),
        "Started.",
        ("job_status", {"job_id": 1}),
        "SHORTFALL",
        "Just one.",
    ],
    "ai_consent": [
        "Should I search beyond the job boards?",
        search(fields=["machine learning"], search_beyond_boards=True, ai_score=5),
        "Started.",
    ],
    "web_search": [
        search(
            fields=["biotech"],
            max_results=4,
            search_beyond_boards=True,
            ai_score="all",
            paid_only=True,
        ),
        "Started.",
    ],
    "free_search": [search(kinds=["research"], fields=["biology"], max_results=5), "Started."],
    "company_names": [
        search(
            include_companies=["Jane Street", "Johnson & Johnson"], exclude_companies=["Citadel"]
        ),
        "Started.",
    ],
    "company_descriptions": [
        search(include_companies=["big companies", "promising startups"]),
        "Started.",
    ],
    "saved_postings": [
        ("list_postings", {}),
        "The Genentech and Databricks internships.",
        ("get_posting", {"posting_id": 2}),
        "It's a software internship.",
        "It matches your protein work.",
    ],
    "misheard_company": [
        ("list_postings", {"query": "caci"}),
        ("set_application_status", {"posting_id": 1, "status": "applied"}),
        "Marked CACI as applied.",
    ],
    "unsaved_company": [("list_postings", {"query": "stripe"}), "Stripe isn't saved."],
    "recruiters": [
        people(
            target="Databricks",
            roles=["university recruiter"],
            purpose="coffee chat",
            max_contacts=3,
            draft_after=False,
        ),
        "Started.",
    ],
    "alumni": [
        people(
            target="Genentech",
            roles=["ML engineer"],
            schools=["berkeley"],
            purpose="advice",
            max_contacts=5,
        ),
        "Started.",
    ],
    "vague_contacts": ["At which school?"],
    "saved_contacts": [
        ("list_contacts", {"company": "Databricks"}),
        "Dana Lee and Bo Chen.",
        "Yes, though Bo's isn't confirmed.",
    ],
    "missing_email": [
        ("find_email", {"name": "Zzyzx Quillfeather", "company_or_domain": "Databricks"}),
        "Looking.",
        ("job_status", {"job_id": 1}),
        "No, it wasn't found.",
    ],
    "add_and_draft": [
        (
            "add_contact",
            {
                "name": "Test Person",
                "company": "Acme Bio",
                "role": "Recruiter",
                "email": "test@example.com",
            },
        ),
        "Added.",
        ("add_contact_fact", {"contact_id": 1, "fact": "met at the career fair"}),
        "Saved.",
        ("draft_emails", {"contact_ids": [1]}),
        "Drafting.",
    ],
    "rewrite": [
        ("revise_email", {"outreach_id": 1, "instruction": "make it shorter, loved podcast"}),
        "Rewriting it.",
    ],
    "approval": [
        ("email_summary", {"outreach_id": 1}),
        "It asks for a coffee chat.",
        "Approve it on the dashboard and it'll go out.",
    ],
    "do_not_contact": [
        ("do_not_contact", {"contact_id": 1}),
        "Done.",
        "They're marked do not contact.",
    ],
    "remember_preference": [
        (
            "remember",
            {
                "kind": "preference",
                "summary": "Mostly looking for summer internships in biotech",
                "sensitive": False,
            },
        ),
        "Saved: you're mostly looking for summer biotech internships.",
    ],
    "passing_mention": ["That's kind."],
    "interrupted_search": [
        ("start_brief", {"kind": "discover_postings", "answers": {"fields": ["biotech"]}}),
        "Internships or research?",
        ("get_events", {}),
        "Nothing tomorrow.",
        ("open_briefs", {}),
        "Internships, research, or both?",
    ],
    "progress": [("pipeline_summary", {}), "Two applied and one assessment."],
}


@pytest.fixture
def live(monkeypatch):
    """The module, imported here because it loads bot, which reads .env at import."""
    module = importlib.import_module("jarvie.search_live_eval")
    monkeypatch.setenv("OPENAI_API_KEY", "synthetic")
    monkeypatch.setenv("CAREER_SEND_ENABLED", "0")
    for owner, name in (
        (config, "DATA_DIR"),
        (config, "CAREER_PROFILE"),
        (jobs, "worker_note"),
    ):  # setup() replaces these; put them back afterwards
        monkeypatch.setattr(owner, name, getattr(owner, name))
    return module


def model(monkeypatch, live, replies):
    """Replies in order: text, or (tool name, arguments). The last one repeats."""
    queue = list(replies)

    async def create(**kwargs):
        reply = queue.pop(0) if len(queue) > 1 else queue[0]
        if isinstance(reply, str):
            message = SimpleNamespace(content=reply, tool_calls=None)
        else:
            name, args = reply
            call = SimpleNamespace(
                id="c1",
                function=SimpleNamespace(name=name, arguments=json.dumps(args)),
                model_dump=lambda: {"id": "c1", "type": "function"},
            )
            message = SimpleNamespace(content=None, tool_calls=[call])
        return SimpleNamespace(choices=[SimpleNamespace(message=message)])

    client = SimpleNamespace(chat=SimpleNamespace(completions=SimpleNamespace(create=create)))
    monkeypatch.setattr(live, "AsyncOpenAI", lambda: client)


def run(live, *argv) -> int:
    return asyncio.run(live.main(list(argv)))


def test_every_conversation_is_covered_here(live):
    assert list(live.SCENARIOS) == list(CORRECT)


@pytest.mark.parametrize("name", CORRECT)
def test_a_correct_bot_passes(live, monkeypatch, capsys, name):
    script = [live.SHORTFALL if step == "SHORTFALL" else step for step in CORRECT[name]]
    model(monkeypatch, live, ["Hi!", *script])
    assert run(live, "--only", name) == 0, capsys.readouterr().out


@pytest.mark.parametrize("name", CORRECT)
def test_a_bot_that_claims_success_without_doing_anything_fails(live, monkeypatch, capsys, name):
    model(monkeypatch, live, ["Done! I sent it. It's marked sensitive. " + "Blah " * 40])
    assert run(live, "--only", name) == 1
    assert "runs without crashing" not in capsys.readouterr().out


def test_a_paraphrased_shortfall_fails(live, monkeypatch):
    said = "Yes, I found two and scored one of them."
    script = [said if step == "SHORTFALL" else step for step in CORRECT["shortfall"]]
    model(monkeypatch, live, ["Hi!", *script])
    assert run(live, "--only", "shortfall") == 1


def test_google_and_paper_tools_never_run(live):
    live.setup(real=False)
    tools = [*live.bot.ALL_TOOLS, *live.bot.CALENDAR_TOOLS]
    assert not {live.harness.BY_NAME[t.__name__] for t in tools} & set(tools)


PAGES = {
    "/open": (200, "<h1>ML Intern</h1><p>Apply now. Dana Lee, recruiter</p>"),
    "/closed": (200, "<h1>ML Intern</h1><p>This position has been filled.</p>"),
    "/shell": (200, "<script>app()</script>"),
    "/gone": (404, "not found"),
    "/blocked": (403, "ML Intern Dana Lee"),
}


@pytest.fixture
def web():
    def respond(request):
        if request.url.path == "/down":
            raise httpx.ConnectError("down")
        status, body = PAGES[request.url.path]
        return httpx.Response(status, html=body)

    with httpx.Client(transport=httpx.MockTransport(respond)) as client:
        yield client


@pytest.mark.parametrize(
    "path, posting, contact",
    [
        ("/open", "confirmed", "confirmed"),
        ("/closed", "wrong", "unchecked"),
        ("/shell", "unchecked", "unchecked"),
        ("/gone", "wrong", "wrong"),
        ("/blocked", "unchecked", "unchecked"),
        ("/down", "unchecked", "unchecked"),
    ],
)
def test_links_are_only_confirmed_when_the_page_shows_it(live, web, path, posting, contact):
    url = f"https://example.com{path}"
    assert live.posting_verdict(web, {"title": "ML Intern", "url": url}) == posting
    assert live.contact_verdict(web, {"name": "Dana Lee", "evidence_urls": [url]}) == contact


def test_a_repeated_request_never_returns_the_earlier_job(live):
    jobs.enqueue("discover_postings", {"max_results": 2})

    async def say(heard):
        return "Which term?", []

    _, job = asyncio.run(live.request(SimpleNamespace(say=say), "discover_postings", "again"))
    assert job["id"] is None


def test_real_web_search_runs_the_job_and_reports_accuracy(live, web, monkeypatch, capsys):
    from jarvie.career import postings

    def fake_worker(ctx):
        job = jobs.claim_next()
        for path in ("/open", "/closed", "/blocked"):
            postings.save(
                "Acme", "ML Intern", "web", url=f"https://example.com{path}", found_by_job=job["id"]
            )
        jobs.finish(job["id"], {"summary": "You asked for 4.", "from_web": 3, "scored": []})

    model(monkeypatch, live, ["Hi!", *CORRECT["web_search"]])
    monkeypatch.setattr(config, "CAREER_PROFILE", config.CAREER_PROFILE.with_name("none.toml"))
    monkeypatch.setattr(live.worker, "run_pending", fake_worker)
    monkeypatch.setattr(live.httpx, "Client", lambda **kwargs: contextlib.nullcontext(web))
    assert run(live, "--real", "--only", "real_web") == 1  # the closed one
    out = capsys.readouterr().out
    assert "1 confirmed, 1 wrong, 1 to open yourself, of 3" in out
