from datetime import UTC, datetime, timedelta
from unittest.mock import Mock

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

from jarvie import automation, calendar, config, tasks
from jarvie.automation import schedules, web
from jarvie.config import TZ

NOW = datetime(2026, 3, 8, 8, tzinfo=TZ)


@pytest.fixture
def notices(temp_db, monkeypatch):
    queue = Mock()
    queue.recent.return_value = []
    monkeypatch.setattr(automation, "enabled", lambda: True, raising=False)
    monkeypatch.setattr(automation, "notices", queue, raising=False)
    monkeypatch.setattr(calendar, "agenda_events", Mock(return_value=[]))
    return queue


def client():
    app = FastAPI()
    web.add_routes(app)
    return TestClient(app)


def test_daily_slots_and_conflicts(notices):
    tasks.add("Homework", due_date="2026-03-08")
    tasks.add("Exam", due_date="2026-03-09")
    calendar.agenda_events.return_value = [
        dict(
            title=title,
            start=NOW.replace(hour=h).isoformat(),
            end=NOW.replace(hour=h + 2).isoformat(),
            all_day=False,
        )
        for title, h in [("Class", 9), ("Meeting", 10)]
    ]
    schedules.tick(NOW - timedelta(minutes=1))
    notices.publish.assert_not_called()
    schedules.tick(NOW)
    schedules.tick(NOW.replace(hour=11))
    notices.publish.assert_called_once()
    key, text = notices.publish.call_args.args
    assert key == f"briefing:morning:{NOW.isoformat()}"
    assert "Homework" in text and "Possible conflicts: Class and Meeting" in text
    calendar.agenda_events.side_effect = RuntimeError()
    schedules.tick(NOW.replace(hour=18))
    assert notices.publish.call_count == 2
    text = notices.publish.call_args.args[1]
    assert "Calendar unavailable" in text
    assert "Unfinished: Homework" in text and "Tomorrow: Exam" in text


def test_pause_and_targeted_retry(notices):
    page = client()
    path = "/automation/morning"
    assert page.post(path + "/pause").status_code == 200
    assert "Resume morning" in client().get("/automation").text
    schedules.tick(NOW)
    notices.publish.assert_not_called()
    page.post(path + "/resume")
    notices.publish.side_effect = RuntimeError("private details")
    schedules.tick(NOW)
    schedules.tick(NOW)
    notices.publish.assert_called_once()
    notices.recent.return_value = [
        dict(text="<secret>", status="held", reason="focus", created_at="today")
    ]
    response = page.get("/automation")
    assert "no-store" in response.headers["cache-control"]
    assert "&lt;secret&gt;" in response.text and "focus" in response.text
    assert "Queueing notice failed" in response.text and "private details" not in response.text
    assert "Retry morning" in response.text
    data = {"slot": NOW.isoformat()}
    assert page.post("/automation/evening/retry", data=data).status_code == 409
    notices.publish.side_effect = None
    assert "Queued" in page.post(path + "/retry", data=data).text
    assert page.post(path + "/retry", data=data).status_code == 409
    assert notices.publish.call_count == 2
    assert notices.publish.call_args_list[0] == notices.publish.call_args_list[1]


def test_flying_west_does_not_repeat_the_morning_briefing(notices, monkeypatch):
    monkeypatch.setattr(config, "system_zone", lambda: "America/New_York")
    schedules.tick(datetime(2026, 3, 9, 8, tzinfo=TZ).astimezone(UTC))
    monkeypatch.setattr(config, "system_zone", lambda: "America/Los_Angeles")
    schedules.tick(datetime(2026, 3, 9, 8, 30, tzinfo=TZ).astimezone(UTC))
    notices.publish.assert_called_once()
    assert "America/Los_Angeles" in client().get("/automation").text
    schedules.tick(datetime(2026, 3, 10, 8, tzinfo=TZ).astimezone(UTC))
    assert notices.publish.call_count == 2


def test_disabled_and_late_start(notices, monkeypatch):
    monkeypatch.setattr(automation, "enabled", lambda: False)
    schedules.tick(NOW)
    page = client()
    assert "disabled" in page.get("/automation").text
    assert page.post("/automation/morning/pause").status_code == 403
    notices.recent.assert_not_called()
    monkeypatch.setattr(automation, "enabled", lambda: True)
    schedules.tick(NOW.replace(hour=19))
    notices.publish.assert_called_once()
    assert notices.publish.call_args.args[0].startswith("briefing:evening:")
