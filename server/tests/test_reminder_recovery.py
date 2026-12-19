"""One lab alert across a changed event, a worker restart and a snooze."""

from datetime import datetime, timedelta

import pytest
from fastapi.testclient import TestClient

from jarvie import agenda, calendar
from jarvie.config import TZ
from jarvie.dashboard import create_app
from jarvie.reminders import clock, notices, sources, store


def test_moved_lab_without_voice(temp_db, monkeypatch):
    day = datetime.now(TZ).replace(hour=8, minute=0, second=0, microsecond=0) + timedelta(days=1)
    event = {
        "id": "lab1",
        "title": "Lab",
        "start": day.replace(hour=14).isoformat(),
        "all_day": False,
    }
    monkeypatch.setattr(calendar, "_service", lambda: pytest.fail("unexpected calendar service"))
    monkeypatch.setattr(calendar, "live_event", lambda event_id: event)
    monkeypatch.setattr(calendar, "agenda_events", lambda *_: [])
    deliveries = []

    class Desktop:
        def notify(self, row):
            deliveries.append(row["message"])

        def start_alarm(self, reminder_id):
            raise AssertionError("a reminder must not ring")

        def stop_alarm(self, reminder_id):
            pass

    original = day.replace(hour=13, minute=30)
    store.create(
        message="Leave for lab",
        at=original,
        source_type="event",
        source_id="lab1",
        offset_minutes=30,
        now=day,
    )
    client = TestClient(create_app(), base_url="http://127.0.0.1:7861")
    assert "Leave for lab" in client.get("/reminders").text
    event["start"] = day.replace(hour=15).isoformat()
    clock.tick(Desktop(), now=original, include_links=False)
    assert deliveries == []
    sources.refresh()
    moved = original + timedelta(hours=1)
    (row,) = store.list_reminders()
    assert datetime.fromisoformat(row["next_due"]) == moved
    assert agenda.daily_briefing(now=day - timedelta(days=1))["reminders"] == []
    assert agenda.daily_briefing(now=day)["reminders"] == [row]
    started = []
    monkeypatch.setattr(notices.autostart, "ensure_worker", lambda: started.append(True))
    notices.recover()
    assert started == [True]
    clock.tick(Desktop(), now=original)
    assert deliveries == []
    clock.tick(Desktop(), now=moved)
    assert deliveries == ["Leave for lab"]
    (row,) = store.list_reminders()
    store.snooze(row["id"], row["revision"], 10, now=moved)
    later = moved + timedelta(minutes=10)
    clock.tick(Desktop(), now=later)
    assert deliveries == ["Leave for lab"] * 2
    (row,) = store.list_reminders()
    client.post(f"/reminders/{row['id']}/dismiss", data={"revision": row["revision"]})
    assert store.list_reminders()[0]["status"] == "dismissed"
    clock.tick(Desktop(), now=later + timedelta(hours=1))
    assert len(deliveries) == 2
    assert agenda.daily_briefing(now=day)["reminders"] == []
