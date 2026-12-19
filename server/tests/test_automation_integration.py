"""Exercise the worker, durable notice queue and dashboard without a live bot."""

from datetime import datetime

import pytest
from fastapi.testclient import TestClient

from jarvie import autostart, calendar, jobs, worker
from jarvie.automation import notices, schedules
from jarvie.config import TZ
from jarvie.dashboard import create_app
from jarvie.reminders.notices import recover
from jarvie.tasks import store


def test_automation_worker_lifetime(temp_db, monkeypatch):
    starts = []
    monkeypatch.setattr(autostart, "ensure_worker", lambda: starts.append(True))
    monkeypatch.delenv("JARVIE_AUTOMATION", raising=False)
    recover()
    assert not starts and not worker.busy()
    monkeypatch.setenv("JARVIE_AUTOMATION", "1")
    recover()
    assert starts == [True] and worker.busy()


def test_worker_to_dashboard(temp_db, monkeypatch):
    monkeypatch.setenv("JARVIE_AUTOMATION", "1")
    monkeypatch.setenv("JARVIE_SHARED_ROOM", "1")
    monkeypatch.setattr(calendar, "_service", lambda: pytest.fail("unexpected calendar service"))
    monkeypatch.setattr(calendar, "agenda_events", lambda *_: [])
    now = datetime(2030, 1, 8, 9, tzinfo=TZ)
    original = schedules.tick
    monkeypatch.setattr(schedules, "tick", lambda: original(now=now))
    worker._register_all()
    from jarvie.outreach.worker_handlers import outreach_tick

    monkeypatch.setattr(worker, "TICKS", [tick for tick in worker.TICKS if tick != outreach_tick])
    task = store.add("Lab report", due_date="2030-01-08")
    ctx = worker.WorkerContext()
    worker.run_ticks(ctx)
    job = jobs.enqueue("discover_postings")
    jobs.claim(job)
    jobs.finish(job, {})
    store.update(task, due_date="2030-01-09")
    worker.run_ticks(ctx)
    worker.run_ticks(worker.WorkerContext())
    feed = notices.recent()
    assert len(feed) == 3
    assert all(entry["status"] == "private" for entry in feed)
    assert notices.claim(now=now) is None
    with TestClient(create_app(), base_url="http://127.0.0.1:7861") as client:
        page = client.get("/automation")
        assert page.status_code == 200
        assert "Lab report" in page.text
        assert "2030-01-09" in page.text
        assert (
            client.post(
                "/automation/evening/pause", headers={"Origin": "https://example.org"}
            ).status_code
            == 403
        )
        assert client.post("/automation/evening/pause").status_code == 200
    original(now=now.replace(hour=19))
    assert notices.recent() == feed
