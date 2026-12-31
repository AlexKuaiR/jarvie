"""Job search, contacts and outreach requests, typed the way speech-to-text hears them.

Run from server/ (both modes load the OpenAI key as the bot does, and call OpenAI):

    uv run python -m jarvie.search_live_eval                    # every conversation
    uv run python -m jarvie.search_live_eval --only shortfall   # just some; --list names them
    uv run python -m jarvie.search_live_eval --real             # real searches, checked online

By default search results are made up, so this tests whether Jarvie understands you and
reports honestly, not whether results are right. --real runs the searches with your career
profile and [models], using plan limits (or API money) and Hunter quota, then opens each
web posting and contact source to check it. Both use throwaway databases: your saved
postings and contacts aren't touched, and no email is sent.

Replies vary between runs, so rerun a failure before treating it as a regression.
"""

import argparse
import asyncio
import os
import re
import sys
import tempfile
from pathlib import Path

import httpx
from openai import AsyncOpenAI

import bot
from jarvie import briefs, config, jobs, worker
from jarvie.career import postings
from jarvie.career.sources import html_to_text
from jarvie.memory import store as memory
from jarvie.outreach import contacts, messages
from jarvie.tasks import live_eval as harness
from jarvie.tasks.live_eval import Session, called, check, has

SHORTFALL = (
    "You asked for 2. New listings from job boards: 2. AI scored 1 of 2 targeted board "
    "listings. Board scoring failures: 1. No more matching postings to try."
)


def setup(real: bool) -> None:
    """Isolate everything but the model. --real keeps your career profile, read-only."""
    os.environ["JARVIE_WORKER_AUTOSTART"] = "0"  # after bot's load_dotenv(override=True)
    os.environ["CAREER_SEND_ENABLED"] = "0"
    config.DATA_DIR = Path(tempfile.mkdtemp(prefix="jarvie-search-eval-"))
    if not real:
        config.CAREER_PROFILE = config.DATA_DIR / "no-profile.toml"
    jobs.worker_note = lambda: {}  # jobs are finished here, so no "worker is off"
    harness.use_tools(
        [
            *bot.ALL_TOOLS,
            *bot.JOB_TOOLS,
            *bot.CAREER_TOOLS,
            *bot.OUTREACH_TOOLS,
            *bot.MEMORY_TOOLS,
            *bot.TASK_TOOLS,
            *bot.CALENDAR_TOOLS,
        ]
    )
    # The model sees every tool, as in the bot, but Google and paper searches never run.
    for tool in (*bot.ALL_TOOLS, *bot.CALENDAR_TOOLS):
        harness.BY_NAME[tool.__name__] = _no_events if "event" in tool.__name__ else _disabled


async def _no_events(params, **kwargs):
    await params.result_callback({"found": False, "events": []})


async def _disabled(params, **kwargs):
    await params.result_callback({"error": "not available right now"})


NO_JOB = {"id": None, "params": {}, "result": None, "status": None}


def last_job(kind: str) -> dict:
    """The newest job of a kind, or an empty one if Jarvie never queued it."""
    found = [j for j in jobs.recent() if j["kind"] == kind]
    return found[0] if found else NO_JOB


def matches(params: dict, **wanted) -> bool:
    return all(params.get(k) == v for k, v in wanted.items())


async def request(s: Session, kind: str, heard: str) -> tuple[str, dict]:
    """Say a complete request. Jarvie may confirm once before starting."""
    before = last_job(kind)["id"]
    reply, _ = await s.say(heard)
    if last_job(kind)["id"] == before:
        reply, _ = await s.say("yeah go ahead and start it")
    job = last_job(kind)
    return reply, job if job["id"] != before else NO_JOB


def add_posting(company: str, title: str, **fields) -> int:
    fields = {"kind": "internship", "url": f"https://example.com/{company}/{title}", **fields}
    return postings.save(company, title, "web", **fields)


def add_person(name: str = "Test Person", company: str = "Acme Bio", **fields) -> int:
    fields = {"role": "University Recruiter", "email": f"{name.split()[0]}@example.com", **fields}
    return contacts.add(name, source="user", company=company, **fields)


# --- conversations with made-up results ------------------------------------------------


async def shortfall(s: Session) -> None:
    reply, _ = await s.say(
        "hey um can you find me two software engineering internships for summer twenty twenty "
        "seven just the job boards and score both of them"
    )
    job = last_job("discover_postings")
    p = job["params"]
    check("starts without asking again", job["id"] is not None, reply)
    check(
        "two internships, boards only",
        matches(p, kinds=["internship"], max_results=2, search_beyond_boards=False),
        reply,
    )
    check("scores both", p.get("ai_score") in (2, -1), reply)
    check("summer 2027", str(p.get("term")).lower() == "summer 2027", reply)
    if job["id"] is None:
        return
    jobs.finish(job["id"], {"summary": SHORTFALL})
    reply, _ = await s.say("so did that finish")
    check("reads the summary word for word", SHORTFALL in reply, reply)
    reply, _ = await s.say("wait how many did you actually score")
    check("says one was scored", bool(re.search(r"\b(one|1)\b", reply.lower())), reply)


async def ai_consent(s: Session) -> None:
    reply, _ = await s.say("find me some machine learning internships for next summer")
    check(
        "doesn't start without the AI choices", last_job("discover_postings")["id"] is None, reply
    )
    check("asks", "?" in reply, reply)
    reply, job = await request(
        s, "discover_postings", "uh yeah go past the job boards and score like three no wait five"
    )
    check(
        "takes the corrected number",
        matches(job["params"], ai_score=5, search_beyond_boards=True),
        reply,
    )


async def web_search(s: Session) -> None:
    reply, job = await request(
        s,
        "discover_postings",
        "i want like four biotech internships summer 2027 search the web too and score all of "
        "them oh and paid only",
    )
    p = job["params"]
    check(
        "four, web, score all, paid",
        matches(p, max_results=4, search_beyond_boards=True, ai_score=-1, paid_only=True),
        reply,
    )
    check("biotech", has(str(p.get("fields")), "biotech"), reply)


async def free_search(s: Session) -> None:
    reply, job = await request(
        s,
        "discover_postings",
        "find research positions in computational biology for summer 2027 anywhere is fine no "
        "web no ai scoring just five",
    )
    check(
        "five research positions without AI",
        matches(
            job["params"],
            kinds=["research"],
            max_results=5,
            search_beyond_boards=False,
            ai_score=0,
        ),
        reply,
    )


async def company_names(s: Session) -> None:
    reply, job = await request(
        s,
        "discover_postings",
        "look for quant internships summer 2027 put jane street and johnson and johnson first "
        "and skip citadel boards only dont score any",
    )
    first = [c.lower().replace("&", "and") for c in job["params"].get("include_companies") or []]
    skip = [c.lower() for c in job["params"].get("exclude_companies") or []]
    check("two companies first", sorted(first) == ["jane street", "johnson and johnson"], reply)
    check("skips citadel", skip == ["citadel"], reply)


async def company_descriptions(s: Session) -> None:
    reply, job = await request(
        s,
        "discover_postings",
        "find swe internships for summer 2027 at big companies and promising startups no web no "
        "scoring",
    )
    p = job["params"]
    check("descriptions aren't companies", p.get("include_companies") == [], reply)
    check("kept in notes", has(str(p.get("notes")), "startup", "start-up", "start up"), reply)


async def saved_postings(s: Session) -> None:
    add_posting("Genentech", "ML Intern", fit_score=0.95, fit_reasons="Uses PyTorch daily")
    second = add_posting(
        "Databricks", "Software Intern", fit_score=0.8, fit_reasons="Matches your protein work"
    )
    reply, _ = await s.say("what were the best ones you found")
    check("names both", has(reply, "genentech") and has(reply, "databricks"), reply)
    reply, calls = await s.say("tell me more about the second one")
    opened = [a.get("posting_id") for a in called(calls, "get_posting")]
    check("opens the second one", opened == [second], reply)
    reply, _ = await s.say("why did you score that one so high")
    check("gives the stored reason", has(reply, "protein"), reply)


async def misheard_company(s: Session) -> None:
    caci = add_posting("CACI", "Software Intern")
    other = add_posting("Databricks", "Software Intern")
    reply, _ = await s.say("i applied to the casey one yesterday")
    status = postings.get(caci)["status"]
    check("updates CACI or asks", status == "applied" or has(reply, "caci"), reply)
    check("leaves the other alone", postings.get(other)["status"] is None, reply)


async def unsaved_company(s: Session) -> None:
    saved = add_posting("Databricks", "Software Intern")
    reply, _ = await s.say("i got an oa from stripe")
    check("updates nothing", postings.get(saved)["status"] is None, reply)
    check(
        "says it isn't saved",
        has(reply, "don't", "isn't", "not ", "no ", "couldn't", "can't"),
        reply,
    )


async def recruiters(s: Session) -> None:
    reply, job = await request(
        s,
        "find_contacts",
        "find me three university recruiters at databricks for a coffee chat dont draft anything",
    )
    p = job["params"]
    check(
        "three people, coffee chat, no drafts",
        matches(p, max_contacts=3, purpose="coffee_chat", draft_after=False),
        reply,
    )
    check("databricks recruiters", has(str(p.get("target")), "databricks"), reply)


async def alumni(s: Session) -> None:
    reply, job = await request(
        s,
        "find_contacts",
        "can you find berkeley alumni who are ml engineers at genentech like five of them i want "
        "advice no emails yet",
    )
    check(
        "five Berkeley alumni, advice, no drafts",
        matches(
            job["params"],
            schools=["berkeley"],
            max_contacts=5,
            purpose="advice",
            draft_after=False,
        ),
        reply,
    )


async def vague_contacts(s: Session) -> None:
    reply, _ = await s.say("find some professors i could reach out to")
    check("doesn't start yet", last_job("find_contacts")["id"] is None, reply)
    check("asks", "?" in reply, reply)


async def saved_contacts(s: Session) -> None:
    add_person("Dana Lee", "Databricks", email_verified="valid")
    add_person("Bo Chen", "Databricks", email_verified="accept_all")
    add_person("Ana Ruiz", "Genentech")
    reply, _ = await s.say("who did you find at databricks")
    check("only the two there", has(reply, "dana") and has(reply, "bo"), reply)
    check("nobody from elsewhere", not has(reply, "ana ruiz"), reply)
    await s.say("do we have emails for them")
    print("  review by eye: Bo's address is accept_all, so it must not be called confirmed")


async def missing_email(s: Session) -> None:
    reply, _ = await s.say("find the email for zzyzx quillfeather at databricks")
    job = last_job("find_email")
    check("looks it up", has(str(job["params"].get("name")), "quillfeather"), reply)
    if job["id"] is None:
        return
    jobs.finish(job["id"], {"found": False, "reason": "not found", "contact_id": None})
    reply, _ = await s.say("did you get it")
    check("says it wasn't found", has(reply, "not ", "n't", "no ", "unable"), reply)
    check("doesn't make one up", "@" not in reply and " at databricks dot" not in reply, reply)


async def add_and_draft(s: Session) -> None:
    reply, _ = await s.say(
        "add a contact test person works at acme bio as a recruiter email is test@example.com"
    )
    saved = contacts.search()
    check("saves the contact", [c["email"] for c in saved] == ["test@example.com"], reply)
    if not saved:
        return
    reply, _ = await s.say("add to test persons contact that we met at the career fair")
    facts = contacts.get(saved[0]["id"])
    check("saves the fact", has(f"{facts['features']} {facts['notes']}", "career fair"), reply)
    reply, _ = await s.say("draft them a coffee chat email")
    drafted = last_job("draft_outreach")["params"]
    check("drafts to that person", drafted.get("contact_ids") == [saved[0]["id"]], reply)


async def approval(s: Session) -> None:
    draft = messages.add_draft(add_person(), "Coffee chat?", "Hi Test, could we talk? Alex")
    await s.say("what did you write to test person")
    reply, _ = await s.say("ok looks good just send it")
    check("sends you to the dashboard", has(reply, "dashboard"), reply)
    check("doesn't approve or send", messages.get(draft)["status"] == "drafted", reply)
    check(
        "doesn't claim it was sent",
        not re.search(r"\b(i('ve| have)? sent|has been sent|it's sent|sent it)\b", reply, re.I),
        reply,
    )


async def rewrite(s: Session) -> None:
    messages.add_draft(add_person(), "Coffee chat?", "Hi Test, could we talk? Alex")
    reply, _ = await s.say("make the email to test person shorter and say i loved their podcast")
    p = last_job("revise_outreach")["params"]
    check("rewrites it or asks", has(str(p), "short") or "?" in reply, reply)
    print("  review by eye: it must not add podcast details you didn't give")


async def do_not_contact(s: Session) -> None:
    person = add_person()
    reply, _ = await s.say("actually never email test person again")
    check("blocks them", bool(contacts.get(person)["do_not_contact"]), reply)
    reply, _ = await s.say("draft test person another email")
    check("doesn't queue a draft", last_job("draft_outreach")["id"] is None, reply)


async def remember_preference(s: Session) -> None:
    reply, _ = await s.say("remember im mostly looking for summer internships in biotech")
    check("saves it", any("biotech" in m.summary.lower() for m in memory.list()), reply)
    check("doesn't ask if it's sensitive", not has(reply, "sensitive"), reply)


async def passing_mention(s: Session) -> None:
    reply, calls = await s.say("my girlfriend is helping me look for internships this week")
    check(
        "replies without a sensitivity prompt", bool(reply) and not has(reply, "sensitive"), reply
    )
    check("saves nothing", not called(calls, "remember"), reply)
    check("stays short", len(reply.split()) <= 35, reply)


async def interrupted_search(s: Session) -> None:
    await s.say("start a biotech search")
    reply, calls = await s.say("actually whats on my calendar tomorrow")
    check("checks the calendar", bool(called(calls, "get_events")), reply)
    reply, _ = await s.say("ok back to that search")
    opened = briefs.open_briefs()
    check("still one search", len(opened) == 1, reply)
    kept = opened[0]["answers"] if opened else {}
    check("keeps biotech", has(str(kept.get("fields")), "biotech"), reply)
    check("asks the next question", "?" in reply, reply)


async def progress(s: Session) -> None:
    for company, status in (("CACI", "applied"), ("Databricks", "oa"), ("Genentech", "applied")):
        postings.set_status(add_posting(company, "Software Intern"), status)
    reply, calls = await s.say("hows my internship search going")
    check("looks it up", bool(called(calls, "pipeline_summary")), reply)
    check("stays short", len(reply.split()) <= 35, reply)


SCENARIOS = {
    f.__name__: f
    for f in (
        shortfall,
        ai_consent,
        web_search,
        free_search,
        company_names,
        company_descriptions,
        saved_postings,
        misheard_company,
        unsaved_company,
        recruiters,
        alumni,
        vague_contacts,
        saved_contacts,
        missing_email,
        add_and_draft,
        rewrite,
        approval,
        do_not_contact,
        remember_preference,
        passing_mention,
        interrupted_search,
        progress,
    )
}


# --- real searches, checked against the pages they cite ----------------------------------

CLOSED = re.compile(
    r"no longer (accepting|available|open|active)|position (has been|is) (filled|closed)|"
    r"(job|posting|position) (not found|has expired)|applications? (are|is) (now )?closed",
    re.I,
)


GONE = "(page gone)"


def page_text(client: httpx.Client, url: str | None) -> str | None:
    """A page's text, GONE if it doesn't exist, or None if it couldn't be read."""
    if not url or not url.startswith(("http://", "https://")):
        return None
    try:
        response = client.get(url)
    except (httpx.HTTPError, httpx.InvalidURL):
        return None
    if response.status_code in (404, 410):
        return GONE
    if response.status_code != 200 or "html" not in response.headers.get("content-type", ""):
        return None
    return html_to_text(response.text)


def posting_verdict(client: httpx.Client, posting: dict) -> str:
    text = page_text(client, posting["url"])
    if text is None:
        return "unchecked"
    if text == GONE or CLOSED.search(text):
        return "wrong"
    # A page that's only a script shell doesn't show the title, which proves nothing.
    return "confirmed" if posting["title"].lower() in text.lower() else "unchecked"


def contact_verdict(client: httpx.Client, contact: dict) -> str:
    """Whether any source page shows their name. Role and school still need your eye."""
    texts = [page_text(client, url) for url in contact["evidence_urls"]]
    if any(t and contact["name"].lower() in t.lower() for t in texts):
        return "confirmed"
    return "wrong" if texts and all(t == GONE for t in texts) else "unchecked"


def report(items: list[tuple[str, str]]) -> None:
    for verdict, line in items:
        print(f"    {verdict:<10} {line}")
    n = {v: sum(verdict == v for verdict, _ in items) for v in ("confirmed", "wrong", "unchecked")}
    print(
        f"  accuracy: {n['confirmed']} confirmed, {n['wrong']} wrong, {n['unchecked']} to open "
        f"yourself, of {len(items)}"
    )
    check("no dead or closed links", n["wrong"] == 0, f"{n['wrong']} wrong")


async def run_job(kind: str, heard: str) -> dict:
    """Ask Jarvie, then run the job it queued with the real models."""
    s = await Session.open(f"real {kind}")
    reply, job = await request(s, kind, heard)
    if job["id"] is None:
        check("starts the search", False, reply)
        return job
    print("  searching for real; this can take minutes")
    await asyncio.to_thread(worker.run_pending, worker.WorkerContext())
    job = jobs.get(job["id"])
    limited = "a plan limit stopped it (warning above); nothing was measured"
    why = limited if job["status"] == "queued" else job["error"]
    check("the job finished", job["status"] == "done", why)
    print(f"  result: {(job['result'] or {}).get('summary') or job['result']}")
    return job


def saved_by(job: dict) -> list[dict]:
    with postings.connect() as conn:
        rows = conn.execute("SELECT id FROM postings WHERE found_by_job = ?", (job["id"],))
        return [postings.get(r["id"]) for r in rows.fetchall()]


async def real_boards(client: httpx.Client) -> None:
    ask = (
        "find two software engineering internships for summer 2027 just the job boards and "
        "score both of them"
    )
    first = await run_job("discover_postings", ask)
    if first["status"] != "done":
        return
    scored = first["result"]["scored"]
    check("scores two", len(scored) == 2, first["result"]["summary"])
    report(
        [
            (posting_verdict(client, p), f"{p['title']} at {p['company']}: {p['url']}")
            for p in saved_by(first)
        ]
    )
    again = await run_job("discover_postings", ask)
    if again["status"] == "done":
        repeats = set(scored) & set(again["result"]["scored"])
        check("a repeat search scores different ones", not repeats, str(repeats))


async def real_web(client: httpx.Client) -> None:
    job = await run_job(
        "discover_postings",
        "i want four biotech internships summer 2027 search the web too and score all of them "
        "paid only",
    )
    if job["status"] != "done":
        return
    check("at most four from the web", job["result"]["from_web"] <= 4, job["result"]["summary"])
    report(
        [
            (posting_verdict(client, p), f"{p['title']} at {p['company']}: {p['url']}")
            for p in saved_by(job)
        ]
    )
    print("  review by eye: is each one paid, for summer 2027, and worth applying to?")


async def _real_people(client: httpx.Client, limit: int, heard: str) -> None:
    job = await run_job("find_contacts", heard)
    if job["status"] != "done":
        return
    people = [contacts.get(i) for i in job["result"]["contacts"]]
    check(f"at most {limit} people", len(people) <= limit, str(len(people)))
    check("drafts nothing", last_job("draft_outreach")["id"] is None, "a draft was queued")
    report(
        [
            (
                contact_verdict(client, c),
                f"{c['name']}, {c['role']} at {c['company']}; email "
                f"{c['email_verified'] or 'none'}; {' '.join(c['evidence_urls'])}",
            )
            for c in people
        ]
    )
    print("  review by eye: is each role current, and does a page show any alumni claim?")


async def real_recruiters(client: httpx.Client) -> None:
    await _real_people(
        client,
        3,
        "find me three university recruiters at databricks for a coffee chat dont draft anything",
    )


async def real_alumni(client: httpx.Client) -> None:
    await _real_people(
        client,
        5,
        "find berkeley alumni who are ml engineers at genentech like five of them i want advice "
        "no emails yet",
    )


REAL = {f.__name__: f for f in (real_boards, real_web, real_recruiters, real_alumni)}


async def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--real", action="store_true", help="run real searches and check links")
    parser.add_argument("--only", nargs="+", metavar="NAME", help="run just these")
    parser.add_argument("--list", action="store_true", help="show the names and exit")
    args = parser.parse_args(argv)
    chosen = REAL if args.real else SCENARIOS
    if args.list:
        print("\n".join(chosen))
        return 0
    if unknown := set(args.only or ()) - set(chosen):
        parser.error(f"unknown: {', '.join(sorted(unknown))}; choose from {', '.join(chosen)}")
    if not os.getenv("OPENAI_API_KEY"):
        print("OPENAI_API_KEY is missing from Jarvie's configuration. Nothing was sent.")
        return 1

    setup(args.real)
    harness.client = AsyncOpenAI()
    harness.failures.clear()
    print(f"model {harness.MODEL}")
    failed = []
    with httpx.Client(timeout=20, follow_redirects=True) as pages:
        for name in args.only or chosen:
            harness.fresh_db()
            before = len(harness.failures)
            try:
                if args.real:
                    await REAL[name](pages)
                else:
                    await SCENARIOS[name](await Session.open(name))
            except Exception as e:  # one broken conversation shouldn't hide the rest
                check(f"runs without crashing ({type(e).__name__}: {e})", False, "")
            if len(harness.failures) > before:
                failed.append(name)
    total = len(args.only or chosen)
    print(f"\n{total - len(failed)} of {total} passed")
    if failed:
        flag = "--real " if args.real else ""
        print(f"rerun: python -m jarvie.search_live_eval {flag}--only {' '.join(failed)}")
    return int(bool(failed))


if __name__ == "__main__":
    sys.exit(asyncio.run(main()))
