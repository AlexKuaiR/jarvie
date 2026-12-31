"""No desktop calls, live data, worker launches, or network."""

import threading
from concurrent.futures import ThreadPoolExecutor
from datetime import UTC, datetime, timedelta

import pytest

from jarvie import autostart, config, worker
from jarvie.config import TZ
from jarvie.reminders import clock, delivery, store

pytestmark = pytest.mark.usefixtures("temp_db")
NOW = datetime(2026, 3, 7, 8, tzinfo=TZ).astimezone(UTC)
DUE = datetime(2026, 3, 7, 9, tzinfo=TZ).astimezone(UTC)


class Fake:
    def __init__(self):
        self.sent = []
        self.playing = set()

    def notify(self, row):
        self.sent.append(row["id"])

    def start_alarm(self, reminder_id):
        self.playing.add(reminder_id)

    def stop_alarm(self, reminder_id):
        self.playing.remove(reminder_id)


def create(**kwargs):
    return store.create(message="check", at=DUE, now=NOW, **kwargs)


def read():
    (row,) = store.list_reminders()
    return row


def test_concurrent_claim_restart_and_stale_completion():
    create()
    with ThreadPoolExecutor(2) as pool:
        claims = list(pool.map(store.claim, [DUE, DUE]))
    (first,) = [row for row in claims if row]
    later = DUE + timedelta(seconds=store.LEASE_SECONDS)
    second = store.claim(later)
    assert second["occurrence_id"] == first["occurrence_id"]
    assert not store.finish(first, later)
    assert store.finish(second, later)
    assert read()["status"] == "delivered"
    assert not store.claim(later)


def test_edit_cancel_and_worker_wake(monkeypatch):
    wakes = []
    monkeypatch.setattr(autostart, "ensure_worker", lambda: wakes.append(store.pending()))
    create()
    assert worker.busy()
    stale = store.claim(DUE)
    store.edit(1, 1, message="new", now=NOW)
    assert not store.valid_claim(stale, DUE)
    with pytest.raises(ValueError):
        store.cancel(1, 1)
    assert not store.finish(stale, DUE)
    store.cancel(1, 2)
    assert not store.claim(DUE)
    assert not store.pending()
    assert wakes == [True, True]


def test_retry_is_bounded_and_error_private(monkeypatch):
    create()
    output = Fake()

    def fail(row):
        output.sent.append(row["id"])
        raise OSError("secret")

    monkeypatch.setattr(output, "notify", fail)
    for delta in (0, 1, 5, 15, 100):
        clock.tick(output, now=DUE + timedelta(seconds=delta))
    assert output.sent == [1] * 3
    assert read()["status"] == "failed"
    assert "secret" not in read()["error"]
    assert not store.pending()


@pytest.mark.parametrize(("repeat", "days"), [("daily", 1), ("weekly", 7)])
def test_snooze_dst_and_late_coalescing(repeat, days):
    create(repeat=repeat)
    output = Fake()
    clock.tick(output, now=DUE)
    expected = DUE + timedelta(days=days, hours=-1)
    assert read()["next_due"] == expected.isoformat()
    store.snooze(1, 2, 10, now=DUE)
    clock.tick(output, now=DUE + timedelta(minutes=10))
    assert read()["next_due"] == expected.isoformat()
    store.dismiss(1, 4)
    assert read()["next_due"] == expected.isoformat()
    late = expected + timedelta(days=21)
    clock.tick(output, now=late)
    clock.tick(output, now=late)
    assert output.sent == [1] * 3
    assert datetime.fromisoformat(read()["next_due"]) > late


def test_timer_elapsed_fall_back():
    start = datetime(2026, 11, 1, 1, 30, tzinfo=TZ)
    row = store.create(message="timer", kind="timer", seconds=3600, now=start)
    end = datetime.fromisoformat(row["next_due"]).astimezone(TZ)
    assert end.hour == 1 and end.fold == 1


def test_source_refresh():
    create(source_type="task", source_id="7", offset_minutes=30)
    assert store.sync_source(1, 1, at=None, error="offline", now=NOW)["next_due"] == DUE.isoformat()
    store.dismiss(1, 1)
    row = store.sync_source(1, 2, at=DUE, now=NOW)
    assert row["status"] == "dismissed" and not row["source_error"]
    moved = DUE + timedelta(days=1)
    assert store.sync_source(1, 2, at=moved, now=NOW)["next_due"] == moved.isoformat()
    assert store.sync_source(1, 3, at=None, now=NOW)["status"] == "cancelled"


def test_alarm_restart_and_dismiss():
    create(kind="alarm")
    output = Fake()
    active = set()
    clock.tick(output, now=DUE, active=active)
    assert output.playing == {1} and store.pending()
    restarted = Fake()
    clock.tick(restarted, now=DUE, active=set())
    assert not restarted.playing
    clock.tick(restarted, now=DUE + timedelta(seconds=2), active=set())
    assert restarted.playing == {1} and not restarted.sent
    store.dismiss(1, 2)
    clock.tick(output, now=DUE, active=active)
    assert not output.playing and not store.pending()


def test_argv(monkeypatch):
    calls = []
    monkeypatch.setattr(delivery.subprocess, "run", lambda argv, **kw: calls.append(argv))
    message = '-e "hello"\n$(echo unsafe)'
    delivery.Desktop().notify({"message": message, "kind": "alarm"})
    assert calls[0][-3:] == ["--", message, "Jarvie alarm"]
    assert message not in calls[0][2]


def test_clock_runs_during_blocked_job(monkeypatch):
    fired = threading.Event()
    output = Fake()
    monkeypatch.setattr(output, "notify", lambda row: fired.set())
    monkeypatch.setattr(delivery, "Desktop", lambda: output)
    monkeypatch.setattr(worker, "run_ticks", lambda ctx: None)
    monkeypatch.setattr(worker.signal, "signal", lambda *args: None)

    def blocked(ctx, stop):
        current = datetime.now(UTC)
        store.create(message="test", at=current, now=current - timedelta(seconds=1))
        assert fired.wait(3)

    monkeypatch.setattr(worker, "run_pending", blocked)
    worker.main(["--once"])
    assert read()["status"] == "delivered"


@pytest.mark.parametrize(
    "kwargs",
    [
        {"at": NOW},
        {"at": NOW.replace(tzinfo=None)},
        {"kind": "timer", "seconds": 0},
        {"kind": "timer", "seconds": True},
        {"at": DUE, "repeat": "monthly"},
        {"at": DUE, "source_type": "event"},
    ],
)
def test_invalid(kwargs):
    with pytest.raises(ValueError):
        store.create(message="check", now=NOW, **kwargs)
    assert not store.pending()


def test_desktop_stops_and_reaps_alarm(monkeypatch):
    from unittest.mock import Mock

    player = Mock()
    player.poll.return_value = None
    launch = Mock(return_value=player)
    monkeypatch.setattr(delivery.subprocess, "Popen", launch)
    desktop = delivery.Desktop()
    desktop.start_alarm(1)
    desktop.start_alarm(1)
    launch.assert_called_once()
    desktop.stop_alarm(1)
    player.terminate.assert_called_once()
    player.wait.assert_called_once_with(timeout=1)
    assert not desktop.players


def test_failed_attempt_retries_same_occurrence():
    create()
    first = store.claim(DUE)
    assert store.finish(first, DUE, "transient")
    assert read()["error"] == "transient"
    assert not store.claim(DUE)
    later = DUE + timedelta(seconds=5)
    second = store.claim(later)
    assert first["occurrence_id"] == second["occurrence_id"]
    assert store.finish(second, later)
    assert read()["error"] is None
    assert not store.pending()


def _travel(monkeypatch, zone):
    monkeypatch.setattr(config, "system_zone", lambda: zone)


def _local_due():
    return datetime.fromisoformat(read()["next_due"]).astimezone(TZ).strftime("%m-%d %H:%M")


@pytest.mark.parametrize("repeat, following", [("daily", "03-08"), ("weekly", "03-14")])
def test_repeating_alerts_keep_their_clock_time_after_travel(monkeypatch, repeat, following):
    create(repeat=repeat)  # 9 AM Pacific, saved at 8 AM
    _travel(monkeypatch, "Pacific/Honolulu")  # west, where it is 6 AM
    output = Fake()
    clock.tick(output, now=DUE)
    assert output.sent == [] and _local_due() == "03-07 09:00"
    clock.tick(output, now=DUE + timedelta(hours=2))
    assert output.sent == [1] and _local_due() == f"{following} 09:00"
    # Back home before the next one: still 9 AM, and not a second time today.
    _travel(monkeypatch, "America/Los_Angeles")
    clock.tick(output, now=DUE + timedelta(hours=3))
    assert output.sent == [1] and _local_due() == f"{following} 09:00"


def test_going_east_skips_a_time_already_past_there(monkeypatch):
    create(repeat="daily")
    _travel(monkeypatch, "America/New_York")  # 11 AM there
    output = Fake()
    clock.tick(output, now=NOW)
    clock.tick(output, now=DUE)
    assert output.sent == [] and _local_due() == "03-08 09:00"


def test_a_missed_repeat_still_rings_once_after_travel(monkeypatch):
    create(repeat="daily")
    _travel(monkeypatch, "America/New_York")
    output = Fake()
    clock.tick(output, now=DUE + timedelta(hours=1))
    assert output.sent == [1] and _local_due() == "03-08 09:00"


def test_travel_leaves_one_time_and_snoozed_alerts_at_the_same_moment(monkeypatch):
    create()
    store.create(message="Daily", repeat="daily", at=DUE, now=NOW)
    store.snooze(2, 1, 30, now=NOW)
    _travel(monkeypatch, "America/New_York")
    clock.tick(Fake(), now=NOW)
    once, daily = sorted(store.list_reminders(), key=lambda r: r["id"])
    assert once["next_due"] == DUE.isoformat()
    assert daily["next_due"] == (NOW + timedelta(minutes=30)).astimezone(UTC).isoformat()
    clock.tick(Fake(), now=NOW + timedelta(minutes=30))
    daily = next(r for r in store.list_reminders() if r["id"] == 2)
    assert daily["next_due"] == "2026-03-08T13:00:00+00:00"  # 9 AM Eastern, daylight time


def test_travel_waits_for_a_delivery_in_progress(monkeypatch):
    create(repeat="daily")
    claimed = store.claim(DUE)
    _travel(monkeypatch, "Pacific/Honolulu")
    assert store.claim(DUE) is None
    assert store.finish(claimed, DUE)
    assert store.claim(DUE) is None
    assert _local_due() == "03-08 09:00"


def test_new_time_set_after_travel_is_not_moved(monkeypatch):
    create(repeat="daily")
    _travel(monkeypatch, "America/New_York")
    store.edit(1, 1, at=datetime(2026, 3, 7, 17, tzinfo=TZ), now=NOW)
    clock.tick(Fake(), now=NOW)
    assert _local_due() == "03-07 17:00"


def test_snooze_records_acknowledgement(temp_db):
    import sqlite3

    create(repeat="daily")
    clock.tick(Fake(), now=DUE)
    store.snooze(1, 2, 5, now=DUE)
    with sqlite3.connect(temp_db) as conn:
        assert (
            conn.execute("SELECT acknowledged_at FROM reminder_occurrences").fetchone()[0]
            == DUE.isoformat()
        )


@pytest.mark.parametrize("failed_output", ["notify", "start_alarm"])
def test_alarm_keeps_working_output(failed_output, monkeypatch):
    def fail(*args):
        raise OSError("private detail")

    create(kind="alarm")
    output = Fake()
    monkeypatch.setattr(output, failed_output, fail)
    clock.tick(output, now=DUE)
    row = read()
    assert row["error"] and "private detail" not in row["error"]
    if failed_output == "notify":
        assert row["status"] == "ringing" and output.playing == {1}
    else:
        assert row["status"] == "delivered" and output.sent == [1]


def test_failed_audio_process_stops_pulsing(monkeypatch):
    from unittest.mock import Mock

    create(kind="alarm")
    output = delivery.Desktop()
    monkeypatch.setattr(output, "notify", lambda row: None)
    launch = Mock()
    launch.return_value.poll.return_value = 1
    monkeypatch.setattr(delivery.subprocess, "Popen", launch)
    active = set()
    for seconds in (0, 2, 4):
        clock.tick(output, now=DUE + timedelta(seconds=seconds), active=active)
    launch.assert_called_once()
    assert read()["status"] == "failed"
    assert read()["error"] == "Alarm playback failed"
    assert not store.pending()


def test_startup_refresh_gates_links_but_not_timers(monkeypatch):
    from jarvie import calendar
    from jarvie.reminders import sources

    create(source_type="event", source_id="lab")
    store.create(kind="timer", message="test", seconds=3600, now=NOW)
    output = Fake()
    ready, stop = threading.Event(), threading.Event()
    moved = DUE + timedelta(hours=2)

    def event(event_id):
        stop.set()
        return {"id": event_id, "start": moved.isoformat()}

    monkeypatch.setattr(calendar, "live_event", event)
    clock.tick(output, now=DUE, include_links=ready.is_set())
    assert output.sent == [2]
    sources.run(stop, ready)
    assert ready.is_set()
    clock.tick(output, now=DUE, include_links=ready.is_set())
    assert output.sent == [2]
    clock.tick(output, now=moved)
    assert output.sent == [2, 1]


@pytest.mark.parametrize("deleted", [True, False])
def test_restart_holds_linked_alarm_pulses_until_checked(monkeypatch, deleted):
    from jarvie import calendar
    from jarvie.reminders import sources

    create(kind="alarm", source_type="event", source_id="lab")
    create(kind="alarm")
    for _ in range(2):
        clock.tick(Fake(), now=DUE)

    resumed = Fake()
    pulse = DUE + timedelta(seconds=2)
    clock.tick(resumed, now=pulse, include_links=False)
    assert resumed.playing == {2}
    event = None if deleted else {"id": "lab", "start": DUE.isoformat()}
    monkeypatch.setattr(calendar, "live_event", lambda event_id: event)
    sources.refresh()
    clock.tick(resumed, now=pulse)
    assert resumed.playing == ({2} if deleted else {1, 2})


@pytest.mark.parametrize("operation", ["list_reminders", "sync_source", "get"])
def test_startup_retries_failed_database_check_without_blocking_timers(monkeypatch, operation):
    import sqlite3

    from jarvie import tasks
    from jarvie.reminders import sources

    create(source_type="task", source_id="42")
    store.create(kind="timer", message="Tea", seconds=3600, now=NOW)
    ready, stop = threading.Event(), threading.Event()
    output = Fake()

    def locked(*args, **kwargs):
        raise sqlite3.OperationalError("database is locked")

    with monkeypatch.context() as patch:
        patch.setattr(tasks if operation == "get" else store, operation, locked)
        patch.setattr(stop, "wait", lambda timeout: stop.set())
        sources.run(stop, ready)
    assert not ready.is_set()
    clock.tick(output, now=DUE, include_links=ready.is_set())
    assert output.sent == [2]
    stop.clear()
    monkeypatch.setattr(stop, "wait", lambda timeout: stop.set())
    sources.run(stop, ready)
    assert ready.is_set()
    assert not store.pending()
