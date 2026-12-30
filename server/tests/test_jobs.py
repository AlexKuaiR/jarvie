import os
from datetime import datetime, timedelta

import pytest
from fastapi.testclient import TestClient

from jarvie import autostart, jobs
from jarvie.config import TZ
from jarvie.dashboard import create_app

pytestmark = pytest.mark.usefixtures("temp_db")


def test_job_queue_claims_in_order_once():
    first = jobs.enqueue("score_posting", {"url": "https://x/1"})
    second = jobs.enqueue("find_email", {"name": "Dana Lee", "domain": "acme.bio"})

    claimed = jobs.claim_next()
    assert claimed["id"] == first
    assert claimed["status"] == "running"
    assert claimed["params"] == {"url": "https://x/1"}
    assert jobs.claim_next()["id"] == second
    assert jobs.claim_next() is None


def test_job_finish_fail_and_spend():
    ok = jobs.enqueue("discover_postings")
    bad = jobs.enqueue("draft_outreach", {"contact_ids": [1]})
    jobs.claim_next()
    jobs.claim_next()
    jobs.finish(ok, {"saved": 3}, input_tokens=1000, output_tokens=200, cost_usd=0.25)
    jobs.fail(bad, "rate limited", cost_usd=0.05)

    assert jobs.get(ok)["result"] == {"saved": 3}
    assert jobs.get(ok)["status"] == "done"
    assert jobs.get(bad)["error"] == "rate limited"
    assert jobs.spent_today() == pytest.approx(0.30)
    assert [j["id"] for j in jobs.recent()] == [bad, ok]


def test_spend_counts_on_the_day_the_job_finished_not_the_day_it_was_queued(monkeypatch):
    yesterday = (datetime.now(TZ) - timedelta(days=1)).isoformat()
    with monkeypatch.context() as m:
        m.setattr(jobs, "_now", lambda: yesterday)
        overnight = jobs.enqueue("discover_postings")
        old = jobs.enqueue("discover_postings")
        jobs.finish(old, {}, cost_usd=5.0)
    jobs.claim(overnight)
    jobs.finish(overnight, {}, cost_usd=0.25)

    assert jobs.spent_today() == pytest.approx(0.25)


@pytest.mark.parametrize("second_attempt", ["done", "failed"])
def test_retrying_a_job_keeps_what_its_earlier_attempt_cost(monkeypatch, second_attempt):
    yesterday = (datetime.now(TZ) - timedelta(days=1)).isoformat()
    with monkeypatch.context() as m:
        m.setattr(jobs, "_now", lambda: yesterday)
        job_id = jobs.enqueue("discover_postings")
    jobs.claim(job_id)
    jobs.fail(job_id, "network", cost_usd=5.0)

    assert jobs.retry(job_id)
    waiting = jobs.spent_today()
    jobs.claim(job_id)
    if second_attempt == "done":
        jobs.finish(job_id, {}, cost_usd=1.0)
    else:
        jobs.fail(job_id, "network", cost_usd=1.0)

    assert (waiting, jobs.spent_today()) == (5.0, 6.0)


def test_outreach_kinds_are_independent_of_career():
    assert jobs.KINDS["find_email"] == "outreach"
    assert jobs.KINDS["draft_outreach"] == "outreach"
    assert jobs.KINDS["discover_postings"] == "career"


def test_unknown_job_kind():
    with pytest.raises(ValueError):
        jobs.enqueue("apply_everywhere")


def test_retry_wakes_worker_once_the_job_is_committed(monkeypatch):
    job_id = jobs.enqueue("find_email")
    jobs.fail(job_id, "simulated lookup failure")
    states = []

    def check_status_at_wake():
        job = jobs.get(job_id)
        assert job is not None
        states.append(job["status"])

    monkeypatch.setattr(autostart, "ensure_worker", check_status_at_wake)

    assert jobs.retry(job_id)
    assert not jobs.retry(job_id)
    assert states == ["queued"]


def test_interrupted_job_requires_review_and_recovers_while_another_worker_is_up(monkeypatch):
    job_id = jobs.enqueue("discover_postings")
    attempt = jobs.claim_next()
    assert attempt is not None
    client = TestClient(create_app(), base_url="http://localhost:7861")

    assert "Review and retry" not in client.get("/jobs").text

    def exited(pid, signal):
        assert pid == os.getpid() and signal == 0
        raise ProcessLookupError

    with monkeypatch.context() as mock:
        mock.setattr(os, "kill", exited)
        jobs.heartbeat()
        assert jobs.worker_running()
        page = client.get("/jobs")
        assert "Review and retry" in page.text
        action = f"/jobs/{job_id}/recover"
        fields = {"started_at": attempt["started_at"]}
        assert client.post(action, data=fields, follow_redirects=False).status_code == 303
        stored = jobs.get(job_id)
        assert stored is not None and stored["status"] == "running"
        assert not jobs.retry(job_id)
        fields["confirmed"] = "yes"
        stale = {**fields, "started_at": "2026-12-02T09:00:00"}
        assert client.post(action, data=stale, follow_redirects=False).status_code == 303
        stored = jobs.get(job_id)
        assert stored is not None and stored["status"] == "running"
        assert client.post(action, data=fields, follow_redirects=False).status_code == 303
    stored = jobs.get(job_id)
    assert stored is not None and stored["status"] == "queued"


@pytest.mark.parametrize("legacy", [True, False])
def test_unknown_claim_owner_requires_no_worker_heartbeat_and_an_explicit_retry(legacy):
    job_id = jobs.enqueue("find_email")
    attempt = jobs.claim(job_id)
    assert attempt is not None
    with jobs.connect() as conn:
        if legacy:
            conn.execute("DELETE FROM job_claim_owners WHERE job_id = ?", (job_id,))
        else:
            conn.execute(
                "UPDATE job_claim_owners SET host = 'old-namespace' WHERE job_id = ?", (job_id,)
            )
    jobs.heartbeat()
    assert jobs.interruption_reason(attempt) is None
    assert not jobs.retry(job_id, interrupted_started_at=attempt["started_at"])

    jobs.heartbeat(alive=False)
    assert "could not be identified" in (jobs.interruption_reason(attempt) or "")
    assert not jobs.retry(job_id)
    assert jobs.retry(job_id, interrupted_started_at=attempt["started_at"])


def test_briefing_caps_results_and_orders_by_activity_then_finish_time(monkeypatch):
    old = jobs.enqueue("discover_postings")
    newer = jobs.enqueue("find_contacts")
    active = jobs.enqueue("find_email")
    queued = jobs.enqueue("write_document")
    jobs.claim(old)
    jobs.claim(newer)
    jobs.claim(active)
    monkeypatch.setattr(jobs, "_now", lambda: "2026-12-03T09:00:00")
    jobs.fail(newer, "Lookup refused")
    monkeypatch.setattr(jobs, "_now", lambda: "2026-12-03T10:00:00")
    jobs.finish(old, {})

    assert [job["id"] for job in jobs.for_briefing(1)] == [active, old]
    assert [job["id"] for job in jobs.for_briefing(2)] == [active, queued, old, newer]
