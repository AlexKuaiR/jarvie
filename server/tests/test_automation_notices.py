import asyncio
import threading
from datetime import datetime, timedelta

import pytest

from jarvie import automation, job_notices, jobs, tools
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


def test_baseline_replay_and_digest(monkeypatch):
    monkeypatch.setattr(jobs, "_now", lambda: NIGHT.isoformat())
    monkeypatch.setattr(store, "_now", lambda *args: NIGHT.isoformat())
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
        notices.tick(now=DAY + timedelta(days=1))
    rows = notices.recent()
    assert len(rows) == 2
    assert all("private" not in row["text"] for row in rows)
    assert all(row["status"] == "bundle" for row in rows)
    assert "2 quiet-hours updates" in notices.claim(now=DAY + timedelta(days=1)).text
    assert notices.claim(now=DAY) is None


def test_briefing_and_delivery_policy(monkeypatch):
    monkeypatch.setenv("JARVIE_QUIET_HOURS", "00:00-00:00")
    monkeypatch.setenv("JARVIE_FOCUS", "1")
    notices.publish("daily", "first")
    notices.publish("daily", "duplicate")
    assert notices.claim() is None
    monkeypatch.delenv("JARVIE_FOCUS")
    assert notices.claim().text == "first"
    notices.publish("daily", "again")
    assert notices.claim() is None
    notices.publish("other", "sensitive")
    monkeypatch.setenv("JARVIE_SHARED_ROOM", "1")
    assert notices.claim() is None
    assert notices.recent()[0]["status"] == "private"


def test_bot_skips_legacy_and_waits_for_idle(monkeypatch):
    monkeypatch.setattr(jobs, "_now", lambda: DAY.isoformat())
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


def test_private_reconnect_has_no_legacy_job_or_task_recap(monkeypatch):
    monkeypatch.setenv("JARVIE_SHARED_ROOM", "1")
    notices.tick(now=DAY)
    jobs.fail(jobs.enqueue("discover_postings"), "private")
    notices.tick(now=DAY)
    store.add("Private task", due_date=datetime.now(TZ).date().isoformat())
    assert tools.briefing() is None
    monkeypatch.delenv("JARVIE_SHARED_ROOM")
    monkeypatch.setenv("JARVIE_QUIET_HOURS", "00:00-00:00")
    text = tools.briefing()
    assert "Private task" in text
    assert "Recent background jobs" not in text


def test_slow_claim_does_not_block_voice_or_interrupt_new_turn(monkeypatch):
    monkeypatch.setenv("JARVIE_QUIET_HOURS", "00:00-00:00")
    loop_thread = threading.get_ident()
    busy = iter([False, True, False, False])
    calls = []

    def delayed_claim():
        assert threading.get_ident() != loop_thread
        calls.append("claim")
        return notices.Claim("ready", ("key",))

    monkeypatch.setattr(notices, "claim", delayed_claim)

    def talking():
        value = next(busy)
        calls.append(value)
        return value

    async def speak(message):
        assert message == "ready"
        assert calls == [False, "claim", True, False, False]
        raise asyncio.CancelledError

    with pytest.raises(asyncio.CancelledError):
        asyncio.run(job_notices.watch_jobs(job_notices.JobWatcher(), speak, talking, interval=0))


def test_overnight_deadline_followed_by_daytime_title_edit(monkeypatch):
    task = store.add("Original", due_date="2027-01-01")
    notices.tick(now=DAY)
    monkeypatch.setattr(store, "_now", lambda *args: NIGHT.isoformat())
    store.update(task, due_date="2027-01-02")
    morning = DAY + timedelta(days=1)
    monkeypatch.setattr(store, "_now", lambda *args: morning.isoformat())
    store.update(task, title="Updated")
    notices.tick(now=morning)
    assert notices.recent()[0]["status"] == "bundle"
    assert notices.recent()[0]["created_at"] == NIGHT.isoformat()


def test_new_turn_crosses_quiet_boundary(monkeypatch):
    class Clock(datetime):
        current = NIGHT - timedelta(minutes=1)

        @classmethod
        def now(cls, tz):
            return cls.current

    monkeypatch.setattr(notices, "datetime", Clock)
    notices.publish("late", "private details")
    calls = 0

    def busy():
        nonlocal calls
        calls += 1
        if calls == 2:
            Clock.current = NIGHT
            return True
        if calls > 4:
            raise asyncio.CancelledError
        return False

    async def speak(message):
        pytest.fail("no speech during quiet hours")

    with pytest.raises(asyncio.CancelledError):
        asyncio.run(job_notices.watch_jobs(job_notices.JobWatcher(), speak, busy, interval=0))
    assert notices.recent()[0]["status"] == "bundle"
    assert notices.claim(now=DAY + timedelta(days=1))
    assert notices.claim(now=DAY + timedelta(days=1)) is None


def test_claim_reads_clock_after_acquiring_sqlite_lock(monkeypatch):
    class Clock(datetime):
        current = NIGHT - timedelta(minutes=1)

        @classmethod
        def now(cls, tz):
            return cls.current

    monkeypatch.setattr(notices, "datetime", Clock)
    notices.publish("locked", "private")
    connect = notices.connect_with

    def crossing_boundary(schema):
        conn = connect(schema)

        def wait_for_writer(statement):
            if statement == "BEGIN IMMEDIATE":
                Clock.current = NIGHT

        conn.set_trace_callback(wait_for_writer)
        return conn

    monkeypatch.setattr(notices, "connect_with", crossing_boundary)
    assert notices.claim() is None
    assert notices.recent()[0]["status"] == "bundle"


def test_interrupted_digest_restores_only_its_own_rows(monkeypatch):
    monkeypatch.setenv("JARVIE_QUIET_HOURS", "00:00-00:00")
    notices.publish("older", "already spoken")
    assert notices.claim(now=DAY).text == "already spoken"
    notices.publish("first", "one")
    notices.publish("second", "two")
    monkeypatch.delenv("JARVIE_QUIET_HOURS")
    assert notices.claim(now=NIGHT) is None
    digest = notices.claim(now=DAY)
    digest.hold("defer", "focus")
    assert [item["status"] for item in notices.recent()] == ["bundle", "bundle", "claimed"]
    assert "2 quiet-hours updates" in notices.claim(now=DAY).text
    assert notices.claim(now=DAY) is None


@pytest.mark.parametrize("disconnect", [True, False])
def test_pending_turn_is_bundled_while_still_busy(monkeypatch, disconnect):
    class Clock(datetime):
        current = NIGHT - timedelta(minutes=1)

        @classmethod
        def now(cls, tz):
            return cls.current

    monkeypatch.setattr(notices, "datetime", Clock)
    notices.publish("pending", "private details")
    morning = DAY + timedelta(days=1)
    checks = 0
    spoken = []

    def busy():
        nonlocal checks
        checks += 1
        if checks == 2:
            return True  # A new turn starts after the claim but before quiet hours.
        if checks == 3:
            Clock.current = NIGHT
            if disconnect:
                raise asyncio.CancelledError
            return True
        if checks >= 4:
            Clock.current = morning
        if checks > 6:
            pytest.fail("morning digest was lost")
        return False

    async def speak(message):
        spoken.append(message)
        raise asyncio.CancelledError

    with pytest.raises(asyncio.CancelledError):
        asyncio.run(job_notices.watch_jobs(job_notices.JobWatcher(), speak, busy, interval=0))
    if disconnect:
        assert notices.recent()[0]["status"] == "bundle"
        spoken.append(notices.claim(now=morning).text)
    assert spoken == ["You have 1 quiet-hours update on the dashboard."]
    assert notices.claim(now=morning) is None


def test_disconnect_during_claim_restores_unspoken_notice(monkeypatch):
    monkeypatch.setenv("JARVIE_QUIET_HOURS", "00:00-00:00")
    notices.publish("in-flight", "private")
    claim = notices.claim

    async def scenario():
        loop = asyncio.get_running_loop()
        started = asyncio.Event()
        release = threading.Event()

        def blocked_claim():
            result = claim()
            loop.call_soon_threadsafe(started.set)
            assert release.wait(5)
            return result

        monkeypatch.setattr(notices, "claim", blocked_claim)
        watcher = asyncio.create_task(
            job_notices.watch_jobs(job_notices.JobWatcher(), pytest.fail, lambda: False, interval=0)
        )
        await asyncio.wait_for(started.wait(), timeout=5)
        monkeypatch.setenv("JARVIE_SHARED_ROOM", "1")
        watcher.cancel()
        release.set()
        with pytest.raises(asyncio.CancelledError):
            await watcher

    asyncio.run(scenario())
    assert notices.recent()[0]["status"] == "private"
