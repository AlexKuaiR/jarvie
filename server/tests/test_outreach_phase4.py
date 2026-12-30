"""Phase 4: writer + grounding check, batch drafting, approval queue, scheduling, sending."""

import json
import random
from datetime import datetime, timedelta
from unittest.mock import MagicMock

import pytest
from agent_fakes import FakeWriter, message, mock_anthropic
from career_fakes import call
from fastapi.testclient import TestClient
from google_auth_httplib2 import AuthorizedHttp
from googleapiclient.http import HttpRequest
from httplib2 import Response

from jarvie import config, jobs, worker
from jarvie.cli_models import SubscriptionLimit
from jarvie.config import TZ
from jarvie.dashboard import create_app
from jarvie.llm import ClaudeWriter, LLMError, write_many
from jarvie.outreach import contacts, messages, sender, writer
from jarvie.outreach import tools as outreach_tools
from jarvie.outreach.schema import connect as outreach_db
from jarvie.outreach.writer import DraftEmail, Personalization, Sender, check_draft

pytestmark = pytest.mark.usefixtures("temp_db")

ME = Sender("Alex Kuai", "UC Berkeley EECS '28. Built a protein structure model in PyTorch.")


def dana(**kw) -> int:
    fields = dict(
        name="Dana Lee",
        evidence_urls=["https://acme.bio/team"],
        company="Acme Bio",
        role="University Recruiter",
        alumni_of=["berkeley"],
        email="dana@acme.bio",
        features={"school": "UC Berkeley '18", "team": "university recruiting"},
    )
    fields.update(kw)
    return contacts.add(**fields)


def good_body(extra: str = "") -> str:
    return (
        "Hi Dana,\n\nI'm a Berkeley EECS student and saw that you're a fellow Cal alum on the "
        "university recruiting team at Acme Bio. I've been building protein structure models "
        "in PyTorch and I'm curious how new grads and interns find their footing on your teams. "
        f"{extra}Would you be open to a 15-minute call sometime in the next few weeks? Any time "
        "that works for you is great, and I'm happy to work around your schedule. Thank you "
        "for considering it, and I hope your recruiting season is going well.\n\nBest,\nAlex"
    )


def draft(body: str | None = None, used=("school",)) -> DraftEmail:
    return DraftEmail(
        subject="Berkeley EECS student, quick question about Acme Bio",
        body=body or good_body(),
        personalization_used=[Personalization(feature_key=k, how_used="...") for k in used],
    )


# --- grounding check ---------------------------------------------------------------


def test_good_draft_passes():
    assert check_draft(draft(), contacts.get(dana()), ME) == []


@pytest.mark.parametrize(
    "bad, problem",
    [
        (draft(body="Hi Dana, coffee? Alex"), "words"),
        (draft(used=("hobbies",)), "isn't stored"),
        (draft(body=good_body("I loved your talk at NeurIPS. ")), "talk"),
        (draft(body=good_body().replace("Alex", "[Your Name]")), "placeholder"),
        (draft(body=good_body().replace("Hi Dana", "Hi there")), "by name"),
    ],
)
def test_bad_drafts_are_caught(bad, problem):
    assert any(problem in p for p in check_draft(bad, contacts.get(dana()), ME))


@pytest.mark.parametrize(
    "fact, grounded",
    [
        ("former postdoc at Stanford", False),
        ("wrote a post on hiring", True),
        ("posts about hiring", True),
    ],
)
def test_claimed_work_must_match_a_whole_word_in_the_facts(fact, grounded):
    contact = contacts.get(dana(features={"background": fact}))
    bad = draft(body=good_body("I enjoyed your post on hiring. "), used=("background",))
    problems = check_draft(bad, contact, ME)
    assert problems == (
        [] if grounded else ["mentions their post, which isn't in the stored facts"]
    )


# --- drafting job ------------------------------------------------------------------


def run_draft_job(make, contact_ids, **params):
    job_id = jobs.enqueue("draft_outreach", {"contact_ids": contact_ids, **params})
    fake = FakeWriter(make)
    worker.run_pending(worker.WorkerContext(writer=fake, extra={"sender": ME}))
    return jobs.get(job_id), fake


def test_drafts_are_checked_queued_and_skips_explained():
    ok = dana()
    blocked = dana(name="Bo Chen", email="bo@acme.bio")
    contacts.mark_do_not_contact(blocked)
    no_email = contacts.add("Ana Ruiz", source="user", company="Acme Bio")
    busy = dana(name="Cy Park", email="cy@acme.bio")
    messages.add_draft(busy, "s", "b")

    job, fake = run_draft_job(lambda p, s: draft(), [ok, blocked, no_email, busy, 999])
    assert job["status"] == "done", job["error"]
    r = job["result"]
    assert len(r["drafted"]) == 1 and messages.get(r["drafted"][0])["contact_id"] == ok
    skipped = {int(k): v for k, v in r["skipped"].items()}
    assert skipped == {
        blocked: "do not contact",
        no_email: "no email address",
        busy: "already has an email in progress",
        999: "no such contact",
    }
    assert "UC Berkeley '18" in fake.calls[0] and "Alex Kuai" in fake.calls[0]
    assert job["cost_usd"] == pytest.approx(0.02)  # the summary, then the email


def test_bad_draft_gets_one_retry_with_the_problems():
    attempts = iter([draft(body=good_body("Loved your podcast! ")), draft()])
    job, fake = run_draft_job(lambda p, s: next(attempts), [dana()])
    assert len(job["result"]["drafted"]) == 1
    assert "podcast" in fake.calls[1] and "fix them" in fake.calls[1]


def test_draft_rejected_after_retry_is_not_queued():
    job, _ = run_draft_job(lambda p, s: draft(used=("hobbies",)), [dana()])
    assert job["result"]["drafted"] == []
    assert "isn't stored" in json.dumps(job["result"]["rejected"])
    assert messages.queue() == []


@pytest.mark.parametrize("status", ["sending", "delivery_review"])
def test_contact_with_a_delivery_underway_is_skipped_before_paying_for_a_draft(status):
    busy, ok = dana(), dana(name="Bo Chen", email="bo@acme.bio")
    oid = messages.add_draft(busy, "s", "b")
    with outreach_db() as conn:
        conn.execute("UPDATE outreach SET status = ? WHERE id = ?", (status, oid))

    bo = draft(body=good_body().replace("Hi Dana", "Hi Bo"))
    job, fake = run_draft_job(lambda p, s: draft() if "Recipient: Dana" in p else bo, [busy, ok])

    assert job["status"] == "done", job["error"]
    assert job["result"]["skipped"] == {str(busy): "already has an email in progress"}
    assert len(job["result"]["drafted"]) == 1
    assert len(fake.summary_calls) == len(fake.calls) == 1  # nothing written for busy


def failing_retry(error: Exception):
    """The first contact's draft needs a retry, which raises; the second's is good."""
    bo = draft(body=good_body().replace("Hi Dana", "Hi Bo"))
    replies = iter([draft(used=("hobbies",)), bo])

    def make(prompt, schema):
        if "fix them" in prompt:
            raise error
        return next(replies)

    return make


def test_model_error_on_a_retry_rejects_that_draft_and_keeps_going():
    first, second = dana(), dana(name="Bo Chen", email="bo@acme.bio")
    job, _ = run_draft_job(failing_retry(LLMError("codex took too long")), [first, second])
    assert job["status"] == "done", job["error"]
    assert job["result"]["rejected"] == {str(first): ["codex took too long"]}
    assert [m["contact_id"] for m in messages.queue()] == [second]


def test_plan_limit_on_a_retry_still_requeues_the_job():
    ids = [dana(), dana(name="Bo Chen", email="bo@acme.bio")]
    job, _ = run_draft_job(failing_retry(SubscriptionLimit("plan limit")), ids)
    assert job["status"] == "queued"
    assert jobs.spent_today() == pytest.approx(0.04)  # two summaries and two drafts


def test_posting_link_and_purpose_are_used():
    from jarvie.career import postings

    pid = postings.save(company="Acme Bio", title="ML Intern", source="web", url="https://a/1")
    job, fake = run_draft_job(lambda p, s: draft(), [dana()], purpose="referral", posting_id=pid)
    m = messages.get(job["result"]["drafted"][0])
    assert (m["purpose"], m["posting_id"]) == ("referral", pid)
    assert "ML Intern at Acme Bio" in fake.calls[0] and "referral" in fake.calls[0]


def test_missing_sender_name_fails_clearly(tmp_path, monkeypatch):
    from career_fakes import write_profile

    from jarvie import config

    monkeypatch.setattr(config, "CAREER_PROFILE", write_profile(tmp_path))
    job_id = jobs.enqueue("draft_outreach", {"contact_ids": [dana()]})
    worker.run_pending(worker.WorkerContext(writer=FakeWriter(lambda p, s: draft())))
    assert "[applicant]" in jobs.get(job_id)["error"]


# --- batch path (real SDK, mocked HTTP) ----------------------------------------------


def test_write_many_through_batches_api():
    good = json.dumps(draft().model_dump())
    batch = {
        "id": "b1",
        "type": "message_batch",
        "processing_status": "in_progress",
        "request_counts": {
            "processing": 2,
            "succeeded": 0,
            "errored": 0,
            "canceled": 0,
            "expired": 0,
        },
        "created_at": "2026-10-27T00:00:00Z",
        "expires_at": "2026-10-28T00:00:00Z",
        "ended_at": None,
        "archived_at": None,
        "cancel_initiated_at": None,
        "results_url": None,
    }
    ended = {
        **batch,
        "processing_status": "ended",
        "ended_at": "2026-10-27T00:05:00Z",
        "results_url": "https://api.anthropic.com/v1/messages/batches/b1/results",
    }
    lines = [
        {
            "custom_id": "p1",
            "result": {
                "type": "errored",
                "error": {"type": "error", "error": {"type": "api_error", "message": "x"}},
            },
        },
        {
            "custom_id": "p0",
            "result": {
                "type": "succeeded",
                "message": message([{"type": "text", "text": good}], model="claude-sonnet-5-5"),
            },
        },
    ]
    import httpx2

    seen = []

    def handler(request):
        seen.append(request)
        if request.method == "POST":
            return httpx2.Response(200, json=batch)
        if request.url.path.endswith("/results"):
            return httpx2.Response(
                200,
                text="\n".join(json.dumps(x) for x in lines),
                headers={"content-type": "application/binary"},
            )
        return httpx2.Response(200, json=ended)

    import anthropic

    client = anthropic.Anthropic(
        api_key="sk-test",
        max_retries=0,
        http_client=anthropic.DefaultHttpxClient(transport=httpx2.MockTransport(handler)),
    )
    sleeps = []
    out, usage = write_many(
        ClaudeWriter(client=client),
        [{"type": "text", "text": "s"}],
        ["a", "b"],
        DraftEmail,
        sleep=sleeps.append,
    )
    assert out[0][0].subject == draft().subject and out[0][1] is None
    assert out[1] == (None, "batch request errored")
    assert sleeps == [30.0]
    # Half price: 1000 in, 100 out at Sonnet 5.5 rates.
    assert usage.cost_usd == pytest.approx((1000 * 2 + 100 * 10) / 1e6 * 0.5)
    body = json.loads(seen[0].content)
    params = body["requests"][0]["params"]
    assert params["model"] == "claude-sonnet-5-5"
    assert params["output_config"]["format"]["type"] == "json_schema"


def test_claude_writer_parses_structured_output():
    client = mock_anthropic(
        [
            message(
                [{"type": "text", "text": json.dumps(draft().model_dump())}],
                model="claude-sonnet-5-5",
            )
        ]
    )
    out, usage = ClaudeWriter(client=client).write([{"type": "text", "text": "s"}], "p", DraftEmail)
    assert out.body == good_body() and usage.cost_usd > 0


# --- scheduling and sending ----------------------------------------------------------


def approved(n: int) -> list[int]:
    ids = []
    for i in range(n):
        cid = dana(name=f"Person {i}", email=f"p{i}@acme.bio")
        oid = messages.add_draft(cid, f"subject {i}", good_body())
        messages.set_status(oid, "approved")
        ids.append(oid)
    return ids


def at(s: str) -> datetime:
    return datetime.fromisoformat(s).replace(tzinfo=TZ)


def test_schedule_spreads_over_weekday_hours_with_daily_cap(monkeypatch):
    monkeypatch.setenv("CAREER_DAILY_SEND_CAP", "3")
    ids = approved(5)
    sender.schedule_approved(now=at("2026-10-30T16:30"), rng=random.Random(0))  # Friday 4:30pm
    times = [datetime.fromisoformat(messages.get(i)["scheduled_at"]) for i in ids]
    assert times[0] == at("2026-10-30T16:30")
    assert all(t.weekday() < 5 and 9 <= t.hour < 17 for t in times)
    assert times == sorted(times)
    gaps = [(b - a).total_seconds() / 60 for a, b in zip(times, times[1:]) if a.date() == b.date()]
    assert all(20 <= g <= 60 for g in gaps)
    per_day: dict = {}
    for t in times:
        per_day[t.date()] = per_day.get(t.date(), 0) + 1
    assert max(per_day.values()) <= 3
    assert times[1].date().isoformat() == "2026-11-02"  # Monday, after the weekend


def test_dry_run_send_and_stop_rules(tmp_path):
    first, second, third = approved(3)
    sender.schedule_approved(now=at("2026-10-28T10:00"), rng=random.Random(1))
    contacts.mark_do_not_contact(messages.get(third)["contact_id"])  # stops it while scheduled
    mailer = sender.DryRunMailer(tmp_path / "outbox.jsonl")
    assert sender.send_due(mailer, now=at("2026-10-28T11:00")) == [first]
    assert sender.send_due(mailer, now=at("2026-10-28T11:20")) == [second]
    assert messages.get(first)["gmail_message_id"].startswith("dryrun-")
    assert messages.get(third)["status"] == "stopped"
    lines = [json.loads(x) for x in (tmp_path / "outbox.jsonl").read_text().splitlines()]
    assert [x["to"] for x in lines] == ["p0@acme.bio", "p1@acme.bio"]
    assert sender.check_replies(mailer) == {}  # dry-run threads are never checked


def test_nothing_sends_before_its_time_or_without_approval(tmp_path):
    [oid] = approved(1)
    cid = dana(name="Unapproved", email="u@acme.bio")
    messages.add_draft(cid, "s", good_body())
    sender.schedule_approved(now=at("2026-10-28T10:00"))
    assert sender.send_due(sender.DryRunMailer(tmp_path / "o"), now=at("2026-10-28T09:00")) == []
    assert [m["status"] for m in messages.queue()] == ["scheduled", "drafted"]


class FakeGmail:
    dry_run = False

    def __init__(self, states=None, fail=False):
        self.sent, self.states, self.fail = [], states or {}, fail

    def send(self, to, subject, body):
        if self.fail:
            raise sender.SendNotAttempted("could not prepare send")
        self.sent.append(to)
        return f"m{len(self.sent)}", f"t{len(self.sent)}"

    def thread_state(self, thread_id):
        return self.states.get(thread_id)


def test_recipient_change_after_approval_requires_a_new_review():
    cid = dana()
    oid = messages.add_draft(cid, "Reviewed subject", good_body())
    messages.set_status(oid, "approved")
    now = at("2026-10-28T10:00")
    assert sender.schedule_approved(now=now) == [oid]

    contacts.set_email(cid, "different@example.invalid", "user", None)
    mailer = FakeGmail()
    assert sender.send_due(mailer, now=now) == []
    assert mailer.sent == []
    saved = messages.get(oid)
    assert saved is not None and saved["status"] == "drafted"


@pytest.mark.parametrize("block_contact, expected", [(True, "stopped"), (False, "drafted")])
def test_gmail_rechecks_contact_after_preparing_the_request(monkeypatch, block_contact, expected):
    cid = dana()
    oid = messages.add_draft(cid, "Reviewed subject", good_body())
    messages.set_status(oid, "approved")
    now = at("2026-10-28T10:00")
    assert sender.schedule_approved(now=now) == [oid]

    class FixedClock(datetime):
        @classmethod
        def now(cls, tz=None):
            return now

    request = MagicMock()
    request.execute.return_value = {"id": "fake", "threadId": "fake-thread"}
    service = MagicMock()
    service.users.return_value.messages.return_value.send.return_value = request

    def prepare_service():
        if block_contact:
            contacts.mark_do_not_contact(cid)
        else:
            contacts.set_email(cid, "changed@example.invalid", "user", None)
        return service

    mailer = sender.GmailMailer()
    monkeypatch.setattr(sender, "datetime", FixedClock)
    monkeypatch.setattr(mailer, "service", prepare_service)
    assert sender.send_due(mailer, now=now) == []
    request.execute.assert_not_called()
    saved = messages.get(oid)
    assert saved is not None and saved["status"] == expected


@pytest.mark.parametrize("change", ["hours", "contact", "auth_retry", "none"])
def test_gmail_checks_after_credentials_prepare_the_http_request(monkeypatch, change):
    cid = dana()
    oid = messages.add_draft(cid, "Reviewed subject", good_body())
    messages.set_status(oid, "approved")
    now = at("2026-10-28T16:59")
    assert sender.schedule_approved(now=now) == [oid]
    current = now

    class FixedClock(datetime):
        @classmethod
        def now(cls, tz=None):
            return current

    def prepare_credentials(*_):
        nonlocal current
        if change == "hours":
            current += timedelta(minutes=2)
        elif change == "contact":
            contacts.mark_do_not_contact(cid)

    credentials = MagicMock()
    credentials.before_request.side_effect = prepare_credentials
    transport = MagicMock()
    transport.request.return_value = Response({"status": "200"}), b"{}"
    if change == "auth_retry":
        transport.request.return_value = Response({"status": "401"}), b"{}"
        credentials.refresh.side_effect = lambda *_: contacts.mark_do_not_contact(cid)
    request = HttpRequest(
        AuthorizedHttp(credentials, http=transport),
        lambda *_: {"id": "fake", "threadId": "fake-thread"},
        "https://gmail.googleapis.com/gmail/v1/users/me/messages/send",
        method="POST",
        body="{}",
    )
    service = MagicMock()
    service.users.return_value.messages.return_value.send.return_value = request
    mailer = sender.GmailMailer()
    monkeypatch.setattr(mailer, "service", lambda: service)
    monkeypatch.setattr(sender, "datetime", FixedClock)

    assert sender.send_due(mailer, now=now) == ([oid] if change == "none" else [])
    assert transport.request.call_count == (1 if change in ("auth_retry", "none") else 0)
    saved = messages.get(oid)
    expected = {"hours": "scheduled", "contact": "stopped", "auth_retry": "stopped", "none": "sent"}
    assert saved is not None and saved["status"] == expected[change]


def test_dashboard_rejects_a_stale_reviewed_recipient():
    cid = dana()
    oid = messages.add_draft(cid, "Reviewed subject", good_body())
    route = f"/outreach/{oid}/status"
    web = TestClient(create_app(), base_url="http://localhost:7861")
    contacts.set_email(cid, "different@example.invalid", "user", None)
    response = web.post(route, data={"status": "approved", "recipient": "dana@acme.bio"})
    assert "address changed" in response.text
    saved = messages.get(oid)
    assert saved is not None and saved["status"] == "drafted"


def test_bulk_approval_only_uses_recipients_shown_on_the_page():
    first_contact = dana()
    first = messages.add_draft(first_contact, "First", good_body())
    second = messages.add_draft(dana(email="bo@acme.bio"), "Second", good_body())
    web = TestClient(create_app(), base_url="http://localhost:7861")
    page = web.get("/outreach").text
    assert f'name="recipient-{first}" value="dana@acme.bio"' in page
    assert f'name="recipient-{second}" value="bo@acme.bio"' in page

    third = messages.add_draft(dana(email="new@acme.bio"), "New draft", good_body())
    contacts.set_email(first_contact, "changed@example.invalid", "user", None)
    response = web.post(
        "/outreach/approve-all",
        data={f"recipient-{first}": "dana@acme.bio", f"recipient-{second}": "bo@acme.bio"},
    )
    assert "Review drafts that changed" in response.text
    assert [(m["id"], m["approved_email"]) for m in messages.queue("approved")] == [
        (second, "bo@acme.bio")
    ]
    assert [m["id"] for m in messages.queue("drafted")] == [first, third]


def test_backlog_dispatch_respects_weekends_spacing_and_actual_daily_cap(monkeypatch):
    monkeypatch.setenv("CAREER_DAILY_SEND_CAP", "2")
    first, second, third = approved(3)
    sender.schedule_approved(now=at("2026-10-28T10:00"), rng=random.Random(0))
    mailer = FakeGmail()

    assert sender.send_due(mailer, now=at("2026-10-31T23:00")) == []  # Saturday
    now = at("2026-11-02T09:00")  # Monday
    assert sender.send_due(mailer, now=now) == [first]
    assert sender.send_due(mailer, now=now + timedelta(minutes=19)) == []
    assert sender.send_due(mailer, now=now + timedelta(minutes=20)) == [second]
    assert sender.send_due(mailer, now=now + timedelta(hours=4)) == []
    assert sender.send_due(mailer, now=now + timedelta(days=1)) == [third]


def test_zero_cap_pauses_scheduling_and_dispatch(monkeypatch):
    [scheduled] = approved(1)
    now = at("2026-10-28T10:00")
    assert sender.schedule_approved(now=now) == [scheduled]
    pending = messages.add_draft(dana(email="pending@acme.bio"), "Pending", good_body())
    messages.set_status(pending, "approved")

    monkeypatch.setenv("CAREER_DAILY_SEND_CAP", "0")
    assert sender.schedule_approved(now=now) == []
    assert sender.send_due(FakeGmail(), now=now) == []
    assert [row["id"] for row in messages.queue("approved")] == [pending]
    assert [row["id"] for row in messages.queue("scheduled")] == [scheduled]


def test_legacy_approvals_return_to_draft_and_prior_sends_count(monkeypatch):
    first, pending = approved(2)
    now = at("2026-10-28T10:00").replace(microsecond=950_000)
    with messages.connect() as conn:
        conn.execute("ALTER TABLE outreach DROP COLUMN approved_email")
        conn.execute(
            "UPDATE outreach SET status = 'sent', sent_at = ? WHERE id = ?",
            (now.isoformat(), first),
        )
        conn.execute("UPDATE outreach SET status = 'scheduled' WHERE id = ?", (pending,))

    saved = messages.get(pending)
    assert saved is not None and saved["status"] == "drafted" and saved["approved_email"] is None
    assert saved["scheduled_at"] is None
    messages.set_status(pending, "approved")
    mailer = FakeGmail()
    early = now + timedelta(minutes=20, microseconds=-850_000)
    monkeypatch.setenv("CAREER_DAILY_SEND_CAP", "2")
    assert sender.schedule_approved(now=early) == [pending]
    assert sender.send_due(mailer, now=early) == []
    monkeypatch.setenv("CAREER_DAILY_SEND_CAP", "1")
    assert sender.send_due(mailer, now=now + timedelta(hours=1)) == []
    assert sender.send_due(mailer, now=now + timedelta(days=1)) == [pending]


def test_replies_and_bounces_are_recorded_and_failures_retry():
    a, b = approved(2)
    sender.schedule_approved(now=at("2026-10-28T10:00"))
    assert sender.send_due(FakeGmail(fail=True), now=at("2026-10-28T11:00")) == []
    assert messages.get(a)["status"] == "scheduled"  # retried next tick
    gmail = FakeGmail(states={"t1": "replied", "t2": "bounced"})
    assert sender.send_due(gmail, now=at("2026-10-28T11:00")) == [a]
    assert sender.send_due(gmail, now=at("2026-10-28T11:20")) == [b]
    assert sender.check_replies(gmail) == {a: "replied", b: "bounced"}


def test_pre_dispatch_failure_does_not_block_other_due_messages():
    first, second = approved(2)
    sender.schedule_approved(now=at("2026-10-28T10:00"))

    class SelectiveMailer(FakeGmail):
        def send(self, to, subject, body):
            if to == "p0@acme.bio":
                raise sender.SendNotAttempted("invalid message preparation")
            return super().send(to, subject, body)

    mailer = SelectiveMailer()
    assert sender.send_due(mailer, now=at("2026-10-28T11:00")) == [second]
    saved = messages.get(first)
    assert saved is not None and saved["status"] == "scheduled"
    assert mailer.sent == ["p1@acme.bio"]


def test_unknown_send_outcome_waits_for_review():
    [oid] = approved(1)
    sender.schedule_approved(now=at("2026-10-28T10:00"))

    class LostResponseMailer(FakeGmail):
        def send(self, to, subject, body):
            super().send(to, subject, body)
            raise TimeoutError("lost response after acceptance")

    gmail = LostResponseMailer()
    assert sender.send_due(gmail, now=at("2026-10-28T10:00")) == []
    saved = messages.get(oid)
    assert saved is not None and saved["status"] == "delivery_review"
    assert sender.send_due(gmail, now=at("2026-10-28T10:00")) == []
    assert len(gmail.sent) == 1


@pytest.mark.parametrize("next_day", [False, True])
def test_confirmed_interrupted_attempt_preserves_the_delivery_gap(monkeypatch, next_day):
    first, second = approved(2)
    start = at("2026-10-28T10:00")
    sender.schedule_approved(now=start)

    class InterruptedMailer(FakeGmail):
        def send(self, to, subject, body):
            raise KeyboardInterrupt

    with pytest.raises(KeyboardInterrupt):
        sender.send_due(InterruptedMailer(), now=start)

    reviewed_at = start + (timedelta(days=1) if next_day else timedelta(hours=2))
    monkeypatch.setattr(messages, "_now", lambda: reviewed_at.isoformat())
    messages.resolve_delivery(first, "sending", return_to_draft=False)
    if next_day:
        monkeypatch.setenv("CAREER_DAILY_SEND_CAP", "1")
    mailer = FakeGmail()
    assert sender.send_due(mailer, now=reviewed_at) == []
    assert sender.send_due(mailer, now=reviewed_at + timedelta(minutes=20)) == [second]


def test_in_progress_delivery_cannot_be_sent_twice_or_replaced():
    [oid] = approved(1)
    now = at("2026-10-28T10:00")
    sender.schedule_approved(now=now)

    class ConcurrentMailer(FakeGmail):
        def send(self, to, subject, body):
            claimed = messages.get(oid)
            assert claimed is not None and claimed["status"] == "sending"
            assert sender.send_due(self, now=now) == []
            with pytest.raises(messages.OutreachRefused, match="already has an email in progress"):
                messages.add_draft(claimed["contact_id"], "Second draft", good_body())
            return super().send(to, subject, body)

    gmail = ConcurrentMailer()
    assert sender.send_due(gmail, now=now) == [oid]
    assert len(gmail.sent) == 1


def test_draft_edit_cannot_race_with_approval(monkeypatch):
    oid = messages.add_draft(dana(), "Approved subject", good_body())
    editable = messages._editable

    def approve_after_read(outreach_id):
        current = editable(outreach_id)
        messages.set_status(outreach_id, "approved")
        return current

    monkeypatch.setattr(messages, "_editable", approve_after_read)
    with pytest.raises(messages.OutreachRefused, match="only drafts can be edited"):
        messages.edit_draft(oid, "Unapproved subject")
    saved = messages.get(oid)
    assert saved is not None and saved["subject"] == "Approved subject"
    assert len(messages.revisions(oid)) == 1


def test_interrupted_send_requires_deliberate_dashboard_review(monkeypatch):
    [oid] = approved(1)
    now = at("2026-10-28T10:00")
    sender.schedule_approved(now=now)

    class InterruptedMailer(FakeGmail):
        def send(self, to, subject, body):
            raise KeyboardInterrupt

    gmail = InterruptedMailer()
    with pytest.raises(KeyboardInterrupt):
        sender.send_due(gmail, now=now)
    assert sender.send_due(gmail, now=now) == []

    web = TestClient(create_app(), base_url="http://localhost:7861")
    route = f"/outreach/{oid}/review-delivery"
    assert "Sending or interrupted" in web.get("/outreach").text
    form = {"status": "sending", "action": "draft"}
    web.post(route, data=form)
    saved = messages.get(oid)
    assert saved is not None and saved["status"] == "sending"
    form["confirmed"] = "yes"
    monkeypatch.setattr(jobs, "worker_running", lambda: True)
    web.post(route, data=form)
    saved = messages.get(oid)
    assert saved is not None and saved["status"] == "sending"
    monkeypatch.setattr(jobs, "worker_running", lambda: False)
    web.post(route, data=form)
    saved = messages.get(oid)
    assert saved is not None and saved["status"] == "drafted" and saved["scheduled_at"] is None


def test_classify_thread():
    def thread(*froms):
        return {
            "messages": [{"payload": {"headers": [{"name": "From", "value": f}]}} for f in froms]
        }

    assert sender.classify_thread(thread("me@x.com"), "me@x.com") is None
    assert (
        sender.classify_thread(thread("me@x.com", "Dana <dana@acme.bio>"), "me@x.com") == "replied"
    )
    assert (
        sender.classify_thread(
            thread("me@x.com", "Mail Delivery <MAILER-DAEMON@google.com>"), "me@x.com"
        )
        == "bounced"
    )


def test_sending_switch_follows_the_env_file_not_the_environment(tmp_path, monkeypatch):
    env_file = tmp_path / "settings.env"
    monkeypatch.setattr(config, "ENV_FILE", env_file)
    monkeypatch.delenv("PYTHON_DOTENV_DISABLED", raising=False)
    web = TestClient(create_app(), base_url="http://localhost:7861")
    ctx = worker.WorkerContext()  # one running worker sees every change

    def live():
        is_live = not ctx.get_mailer().dry_run
        assert ("LIVE</span>" in web.get("/outreach").text) == is_live  # the label agrees
        return is_live

    monkeypatch.setenv("CAREER_SEND_ENABLED", "1")  # left over from an older process
    assert not live()  # no file
    env_file.write_text("CAREER_SEND_ENABLED=1\n")
    assert live()
    env_file.write_text("CAREER_SEND_ENABLED=0\n")
    assert not live()
    env_file.write_text("OTHER=1\n")  # line deleted
    assert not live()
    env_file.write_text("CAREER_SEND_ENABLED=1\n")
    monkeypatch.setenv("CAREER_SEND_ENABLED", "0")
    assert live()
    monkeypatch.setenv("PYTHON_DOTENV_DISABLED", "1")
    assert not live()


def test_worker_tick_schedules_and_sends():
    approved(1)
    gmail = FakeGmail()
    ctx = worker.WorkerContext(mailer=gmail)
    worker.run_ticks(ctx)  # schedules now (if inside the window) and sends what's due
    statuses = {m["status"] for m in messages.queue()}
    assert statuses <= {"scheduled", "sent"}


# --- tools and dashboard -------------------------------------------------------------


def test_draft_emails_tool():
    cid = dana()
    r = call(outreach_tools.draft_emails, contact_ids=[cid], purpose="advice")
    assert jobs.get(r["job_id"])["params"]["purpose"] == "advice"
    assert "error" in call(outreach_tools.draft_emails, contact_ids=[cid], purpose="spam")


def test_outreach_page_edit_approve_reject():
    web = TestClient(create_app(), base_url="http://localhost:7861")
    a = messages.add_draft(dana(), "Original", good_body())
    b = messages.add_draft(dana(name="Bo Chen", email="bo@acme.bio"), "Other", good_body())
    page = web.get("/outreach").text
    assert "DRY RUN" in page and "Original" in page
    web.post(f"/outreach/{a}/save", data={"subject": "Edited", "body": good_body()})
    assert messages.get(a)["subject"] == "Edited"
    web.post(f"/outreach/{b}/status", data={"status": "stopped"})
    web.post("/outreach/approve-all", data={f"recipient-{a}": "dana@acme.bio"})
    assert (messages.get(a)["status"], messages.get(b)["status"]) == ("approved", "stopped")
    r = web.post(f"/outreach/{a}/status", data={"status": "sent"})
    assert "Choose approve or cancel" in r.text  # refused: only the sender sends


def test_dashboard_approval_wakes_worker_after_commit(monkeypatch):
    first = messages.add_draft(dana(), "First", good_body())
    second = messages.add_draft(dana(email="bo@acme.bio"), "Second", good_body())
    seen = []

    def ensure_worker():
        seen.append([row["id"] for row in messages.queue("approved")])

    monkeypatch.setattr("jarvie.outreach.web.ensure_worker", ensure_worker)
    web = TestClient(create_app(), base_url="http://localhost:7861")
    web.post(f"/outreach/{first}/status", data={"status": "approved", "recipient": "dana@acme.bio"})
    web.post("/outreach/approve-all", data={f"recipient-{second}": "bo@acme.bio"})
    web.post("/outreach/approve-all")  # No remaining drafts to approve.
    assert seen == [[first], [first, second]]
