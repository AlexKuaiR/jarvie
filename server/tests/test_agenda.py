from datetime import datetime

import pytest
from fastapi.testclient import TestClient

from jarvie import agenda, calendar, jobs, tasks
from jarvie.career import postings
from jarvie.config import TZ
from jarvie.dashboard import create_app

pytestmark = pytest.mark.usefixtures("temp_db")


def test_agenda_combines_sources_preserving_dates_and_application_state(monkeypatch):
    now = datetime(2026, 3, 8, 9, tzinfo=TZ)
    tasks.add("Assignment", due_date="2026-03-08", priority=1, due_time="14:00")
    tracked = postings.save("Example", "Intern", "manual", deadline="2026-03-08")
    past = postings.save("Past", "Role", "manual", deadline="2026-03-07")
    applied = postings.save("Applied", "Role", "manual", deadline="2026-03-08")
    postings.save("Untracked", "Role", "manual", deadline="2026-03-08")
    postings.set_status(tracked, "interested")
    postings.set_status(past, "interested")
    postings.set_status(applied, "applied")

    def events(start, end):
        assert start.isoformat() == "2026-03-08T00:00:00-08:00"
        assert end.isoformat() == "2026-03-09T00:00:00-07:00"
        return [
            {
                "id": "all-day",
                "title": "Conference",
                "start": "2026-03-08",
                "end": "2026-03-09",
                "all_day": True,
                "href": "https://calendar.google.com/calendar/event?eid=conference",
            },
            {
                "id": "timed",
                "title": "Office hours",
                "start": "2026-03-09T01:00:00+00:00",
                "end": "2026-03-09T02:00:00+00:00",
                "all_day": False,
                "href": "https://calendar.google.com.example.invalid/calendar/event",
            },
        ]

    monkeypatch.setattr(calendar, "agenda_events", events)
    day = agenda.daily_briefing(now=now)
    assert day["calendar_available"] is True
    assert [(i["source"], i["title"]) for i in day["items"]] == [
        ("task", "Assignment"),
        ("application", "Intern at Example"),
        ("calendar", "Conference"),
        ("calendar", "Office hours"),
    ]
    task, application, all_day, timed = day["items"]
    assert (task["day"], task["priority"], task["due_time"], task["parent_id"]) == (
        "2026-03-08",
        1,
        "14:00",
        None,
    )
    assert application["id"] == tracked and application["href"] == f"/postings/{tracked}"
    assert (all_day["start"], all_day["end"]) == ("2026-03-08", "2026-03-09")
    assert all_day["href"].startswith("https://calendar.google.com/")
    assert (timed["id"], timed["day"], timed["start"], timed["href"]) == (
        "timed",
        "2026-03-08",
        "2026-03-08T18:00:00-07:00",
        None,
    )
    saved = postings.get(past)
    assert saved is not None and saved["status"] == "interested"
    assert [event["status"] for event in postings.history(past)] == ["interested"]


def test_calendar_failure_keeps_local_items_and_task_reminder_rules(monkeypatch):
    now = datetime(2026, 3, 8, 9, tzinfo=TZ)
    urgent = tasks.add("Urgent", due_date="2026-03-09")
    later = tasks.add("Muted", due_date="2026-03-11")
    overdue = tasks.add("Late", due_date="2026-03-07")
    completed = tasks.add("Done", due_date="2026-03-08")
    low = tasks.add("Chore", priority=3)
    first = tasks.add("Sort me", priority=1)
    tasks.add("Step", parent_id=first)
    for extra in range(3):
        tasks.add(f"Extra {extra}")
    tasks.mute(urgent, 3)
    tasks.mute(later, 3)
    tasks.complete(completed)

    def offline(*_):
        raise ConnectionError("calendar unavailable")

    monkeypatch.setattr(calendar, "agenda_events", offline)
    day = agenda.daily_briefing(7, now=now)
    assert day["calendar_available"] is False
    assert [item["id"] for item in day["items"]] == [urgent]
    assert [(i["id"], i["title"], i["due_date"]) for i in day["overdue"]] == [
        (overdue, "Late", "2026-03-07")
    ]
    # Top 3 undated top-level tasks by priority, then id; the subtask is left out.
    undated = [item["title"] for item in day["undated"]]
    assert undated == ["Sort me", "Extra 0", "Extra 1"] and low not in [
        item["id"] for item in day["undated"]
    ]


def test_dashboard_briefing_shows_persisted_results_and_links_older_jobs(monkeypatch):
    monkeypatch.setattr(calendar, "agenda_events", lambda *_: [])
    today = datetime.now(TZ).date().isoformat()
    tasks.add("Today’s assignment", due_date=today)
    tasks.add("Overdue chore", due_date="2020-01-01")
    tasks.add("Floating chore")
    tracked = postings.save("Example", "Intern", "manual", deadline=today)
    postings.set_status(tracked, "interested")
    finished = jobs.enqueue("discover_postings")
    jobs.finish(finished, {"summary": "Found 3 listings"})
    for _ in range(51):
        jobs.enqueue("find_contacts")

    web = TestClient(create_app(), base_url="http://localhost:7861")
    response = web.get("/agenda")
    assert response.status_code == 200
    assert "Today’s assignment" in response.text
    assert "Overdue chore" in response.text and "2020-01-01" in response.text
    assert "Floating chore" in response.text
    assert f'href="/postings/{tracked}"' in response.text
    assert "Found 3 listings" in response.text
    assert "queued" in response.text
    assert f'href="/jobs?job_id={finished}#job-{finished}"' in response.text
    assert f'id="job-{finished}"' not in web.get("/jobs").text
    assert f'id="job-{finished}"' in web.get(f"/jobs?job_id={finished}").text
    assert web.get("/agenda?days=8").status_code == 422
