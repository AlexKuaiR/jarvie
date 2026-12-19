import asyncio
from datetime import datetime

import pytest

from jarvie import automation, job_notices, jobs
from jarvie.automation import notices
from jarvie.config import TZ
from jarvie.interruptions import notice_route
from jarvie.tasks import store

DAY = datetime(2026, 1, 1, 8, tzinfo=TZ)
NIGHT = DAY.replace(hour=22)


@pytest.fixture(autouse=True)
def isolated(temp_db, monkeypatch):
    monkeypatch.setattr(automation, "enabled", lambda: True, raising=False)
    for name in ("FOCUS", "SHARED_ROOM", "ALLOW_URGENT", "QUIET_HOURS", "SPEAK_REMINDERS"):
        monkeypatch.delenv("JARVIE_" + name, raising=False)


def test_policy(monkeypatch):
    assert notice_route(DAY) == ("speak", "available")
    assert notice_route(NIGHT) == ("bundle", "quiet hours")
    assert notice_route(DAY.replace(hour=7))[0] == "bundle"
    monkeypatch.setenv("JARVIE_FOCUS", "1")
    assert notice_route(DAY, urgent=True)[0] == "defer"
    monkeypatch.setenv("JARVIE_ALLOW_URGENT", "1")
    assert notice_route(DAY, urgent=True)[0] == "speak"
    assert notice_route(NIGHT, urgent=True)[0] == "bundle"
    monkeypatch.setenv("JARVIE_QUIET_HOURS", "bad")
    assert notice_route(DAY)[0] == "private"
    monkeypatch.setenv("JARVIE_SHARED_ROOM", "1")
    assert notice_route(DAY, urgent=True) == ("private", "shared room")


def test_baseline_replay_and_digest():
    jobs.fail(jobs.enqueue("find_email", {}), "old")
    task = store.add("private", due_date="2027-01-01")
    notices.tick(now=DAY)
    store.update(task, title="new")
    notices.tick(now=DAY)
    assert not notices.recent()
    store.update(task, due_time="13:00")
    job = jobs.enqueue("discover_postings", {})
    for _ in range(2):
        jobs.finish(job, {"summary": "private"}, 0, 0, 0.0)
        notices.tick(now=NIGHT)
    rows = notices.recent()
    assert len(rows) == 2
    assert all("private" not in row["text"] for row in rows)
    assert notices.claim(now=NIGHT) is None
    assert "2 quiet-hours updates" in notices.claim(now=DAY)
    assert notices.claim(now=DAY) is None


def test_briefing_and_delivery_policy(monkeypatch):
    monkeypatch.setenv("JARVIE_QUIET_HOURS", "00:00-00:00")
    monkeypatch.setenv("JARVIE_FOCUS", "1")
    notices.publish("daily", "first")
    notices.publish("daily", "duplicate")
    assert notices.claim() is None
    monkeypatch.delenv("JARVIE_FOCUS")
    assert notices.claim() == "first"
    notices.publish("daily", "again")
    assert notices.claim() is None
    notices.publish("other", "sensitive")
    monkeypatch.setenv("JARVIE_SHARED_ROOM", "1")
    assert notices.claim() is None
    assert notices.recent()[0]["status"] == "private"


def test_bot_skips_legacy_and_waits_for_idle(monkeypatch):
    watcher = job_notices.JobWatcher()
    notices.tick(now=DAY)
    jobs.fail(jobs.enqueue("discover_postings", {}), "sensitive")
    notices.tick(now=DAY)
    monkeypatch.setenv("JARVIE_QUIET_HOURS", "00:00-00:00")
    spoken = []
    busy = iter([True, True, False, False])

    async def speak(message):
        spoken.append(message)
        raise asyncio.CancelledError

    with pytest.raises(asyncio.CancelledError):
        asyncio.run(job_notices.watch_jobs(watcher, speak, lambda: next(busy), interval=0))
    assert spoken == [notices.recent()[0]["text"]]
    assert "sensitive" not in spoken[0]
    assert notices.claim() is None
