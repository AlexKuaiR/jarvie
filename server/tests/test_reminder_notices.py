from datetime import datetime

import pytest

from jarvie.config import TZ
from jarvie.reminders import notices

pytestmark = pytest.mark.usefixtures("temp_db")


def test_recover_only_when_work_is_pending(monkeypatch):
    calls = []
    monkeypatch.setattr(notices.autostart, "ensure_worker", lambda: calls.append(True))
    for pending in (False, True):
        monkeypatch.setattr(notices.store, "pending", lambda: pending)
        notices.recover()
        assert len(calls) == int(pending)


def test_voice_opt_in_waits_for_silence_and_skips_quiet_hours_and_dismissals(monkeypatch):
    rows = []
    monkeypatch.setattr(notices.store, "list_reminders", lambda: rows)
    monkeypatch.delenv("JARVIE_SPEAK_REMINDERS", raising=False)
    off = notices.ReminderNotices()
    monkeypatch.setenv("JARVIE_SPEAK_REMINDERS", "1")
    watcher = notices.ReminderNotices()
    now = datetime(2026, 5, 5, 9, tzinfo=TZ)
    row = dict(id=1, occurrence_id=1, delivered_at=now, message="Lab", status="delivered")
    rows.append(row)
    assert off.poll(False, now=now) == []
    assert watcher.poll(True, now=now) == []
    assert watcher.poll(False, now=now) == ["Reminder: Lab"]
    assert watcher.poll(False, now=now) == []
    row["occurrence_id"] = 2
    assert watcher.poll(False, now=now.replace(hour=23)) == []
    assert watcher.poll(False, now=now) == []
    row["occurrence_id"] = 3
    assert watcher.poll(True, now=now) == []
    row["status"] = "dismissed"
    assert watcher.poll(False, now=now) == []
