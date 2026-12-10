"""The dashboard tasks page and the calendar change pages."""

import re
from datetime import datetime, timedelta

import httplib2
import pytest
from fastapi.testclient import TestClient
from googleapiclient.errors import HttpError

from jarvie import calendar
from jarvie import tasks as store
from jarvie.config import TZ
from jarvie.dashboard import create_app
from jarvie.tasks import changes
from tests.test_calendar_writes import DAY, at, setup_calendar, timed

AGENDA_EVENTS = calendar.agenda_events  # saved before the client fixture stubs it
SCRIPT = "<script>alert(1)</script>"


@pytest.fixture
def client(temp_db, monkeypatch):
    monkeypatch.setattr(calendar, "agenda_events", lambda *_: [])  # the agenda stays offline
    return TestClient(create_app(), base_url="http://127.0.0.1:7861", follow_redirects=False)


def day(offset: int) -> str:
    return (datetime.now(TZ).date() + timedelta(days=offset)).isoformat()


def titles(client: TestClient, **params) -> str:
    return client.get("/tasks", params=params).text


def form(**kw) -> dict:
    return {"title": "t", "kind": "task", "priority": "2", **kw}


def edit_form(task: store.Task, **kw) -> dict:
    data = form(title=task.title, due_date=task.due_date or "", revision=task.revision)
    return {**data, **kw}


def test_open_list_groups_and_subtasks(client):
    store.add("late one", due_date=day(-2))
    store.add("today one", due_date=day(0))
    store.add("soon one", due_date=day(5), course="CHEM 101")
    store.add("far one", due_date=day(30), priority=1)
    store.add("whenever", notes="n")
    parent = store.add("report", due_date=day(1))
    step = store.add("step far away", due_date=day(40), parent_id=parent)
    store.add("weekly chore", repeat={"freq": "weekly", "weekdays": [0, 2]})
    muted = store.add("muted one", due_date=day(2))
    store.mute(muted, 3)

    page = titles(client)
    order = [page.index(x) for x in ("Overdue", "Today", "This week", "Later", "Undated")]
    assert order == sorted(order)
    assert page.index("Overdue") < page.index("late one") < page.index("Today")
    assert page.index("Today") < page.index("today one") < page.index("This week")
    assert page.index("This week") < page.index("soon one") < page.index("Later")
    assert page.index("Later") < page.index("far one") < page.index("Undated")
    assert page.index("Undated") < page.index("whenever")
    # the step sits right under its parent, though its own date is far later
    assert page.index("report") < page.index("step far away") < page.index("Later")
    indented = 'style="padding-left:28px"><a href="/tasks/'
    assert f'{indented}{step}"' in page and f'{indented}{parent}"' not in page
    assert day(40) in page and "CHEM 101" in page and "P1" in page
    assert "every Monday and Wednesday" in page
    assert "muted until" in page


def test_done_and_all_filters(client):
    open_id = store.add("still open")
    done_id = store.add("finished")
    store.complete(done_id)
    cancelled = store.add("dropped")
    store.cancel(cancelled)

    done = titles(client, status="done")
    assert "finished" in done and "still open" not in done and "dropped" not in done
    everything = titles(client, status="all")
    assert all(t in everything for t in ("still open", "finished", "dropped", "cancelled"))
    assert store.get(open_id).status == "open"
    assert "dropped" not in titles(client)


def test_add_every_field_and_subtask(client):
    data = form(
        title="Midterm",
        kind="exam",
        due_date=day(3),
        due_time="09:30",
        priority="1",
        course="CHEM 101",
        notes="ch 1-4\r\nbring calculator",
        weight="0.25",
        prep_hours_needed="6",
    )
    response = client.post("/tasks", data=data)
    assert response.status_code == 303 and response.headers["location"] == "/tasks"
    task = store.list_tasks()[0]
    assert (task.kind, task.due_date, task.due_time, task.priority) == ("exam", day(3), "09:30", 1)
    assert (task.course, task.weight, task.prep_hours_needed) == ("CHEM 101", 0.25, 6.0)
    assert task.notes == "ch 1-4\nbring calculator"

    weekly = form(title="Gym", repeat="weekly", every="1", weekdays=["mon", "wed"])
    assert client.post("/tasks", data=weekly).status_code == 303
    gym = next(t for t in store.list_tasks() if t.title == "Gym")
    assert store.get_series(gym.series_id).rule["weekdays"] == [0, 2]

    page = client.get(f"/tasks/{task.id}").text
    assert "Add step" in page
    step = form(title="read ch 1", parent_id=task.id, due_date=day(1))
    response = client.post("/tasks", data=step)
    assert response.headers["location"] == f"/tasks/{task.id}"
    assert store.list_tasks(parent_id=task.id)[0].title == "read ch 1"
    assert "read ch 1" in client.get(f"/tasks/{task.id}").text


@pytest.mark.parametrize(
    "bad",
    [
        {"due_date": "2026-13-45"},
        {"priority": "4"},
        {"due_time": "08:00"},
        {"weekdays": ["mon"]},
        {"title": "  "},
        {"weight": "lots"},
    ],
)
def test_add_bad_input_is_400_and_keeps_values(client, bad):
    data = form(title="typed title", notes="typed notes", course="MATH 9") | bad
    response = client.post("/tasks", data=data)
    assert response.status_code == 400
    assert store.list_tasks(status=None) == []
    assert "typed notes" in response.text and "MATH 9" in response.text
    for value in bad.values():
        if isinstance(value, list):
            for v in value:
                assert f'value="{v}" checked' in response.text
        elif value.strip():
            assert value in response.text


@pytest.mark.parametrize("bad_date", ["2026-13-45", "2026-1-5"])
def test_rejected_date_is_visible_in_a_text_box(client, bad_date):
    # a type="date" box renders a malformed value as blank, hiding what the user typed
    page = client.post("/tasks", data=form(due_date=bad_date)).text
    assert f'type="text" aria-label="due date" value="{bad_date}"' in page
    assert 'type="date" aria-label="due date" value=""' in client.get("/tasks").text


def test_tasks_nav_link_follows_agenda(client):
    page = client.get("/tasks").text
    nav = page[page.index("<nav>") : page.index("</nav>")]
    hrefs = re.findall(r'href="([^"]+)"', nav)
    assert hrefs[hrefs.index("/agenda") + 1] == "/tasks"


def test_bad_subtask_keeps_values_on_parent_page(client):
    parent = store.add("parent")
    response = client.post("/tasks", data=form(title="step", parent_id=parent, due_time="10:00"))
    assert response.status_code == 400 and "step" in response.text and "10:00" in response.text
    assert store.list_tasks(parent_id=parent) == []


def test_edit_saves_changed_fields(client):
    task_id = store.add("old title", due_date=day(2), course="A")
    task = store.get(task_id)
    data = edit_form(task, title="new title", course="", priority="1", notes="hello")
    response = client.post(f"/tasks/{task_id}/edit", data=data)
    assert response.status_code == 303
    saved = store.get(task_id)
    assert (saved.title, saved.course, saved.priority, saved.notes) == (
        "new title",
        None,
        1,
        "hello",
    )
    assert saved.due_date == day(2) and saved.revision == task.revision + 1


def test_edit_stale_revision_is_409(client):
    task_id = store.add("title", due_date=day(2))
    task = store.get(task_id)
    client.get(f"/tasks/{task_id}")
    store.update(task_id, title="changed by voice")  # voice edits between GET and POST
    response = client.post(f"/tasks/{task_id}/edit", data=edit_form(task, title="my edit"))
    assert response.status_code == 409
    assert "Conflict: this task changed since you opened it. Nothing was saved." in response.text
    assert "my edit" in response.text and "changed by voice" in response.text
    assert store.get(task_id).title == "changed by voice"


def test_edit_stale_revision_without_field_changes_saves_no_rule(client):
    task_id = store.add("chore", repeat={"freq": "weekly", "weekdays": [0]})
    task = store.get(task_id)
    store.update(task_id, notes="voice")
    # the stale form carries voice's notes, so the only difference from the store is the rule
    data = edit_form(task, notes="voice", repeat="daily", every="1")
    response = client.post(f"/tasks/{task_id}/edit", data=data)
    assert response.status_code == 409
    assert store.get_series(task.series_id).rule["freq"] == "weekly"
    assert store.get(task_id).revision == task.revision + 1


def test_edit_form_of_a_task_completed_by_voice_is_409_not_400(client):
    task_id = store.add("chore", due_date=day(0), repeat={"freq": "daily"})
    task = store.get(task_id)
    store.complete(task_id)  # voice completes it after the page loaded
    data = edit_form(task, repeat="daily", every="1")
    assert client.post(f"/tasks/{task_id}/edit", data=data).status_code == 409


def test_stale_edit_with_a_bad_rule_is_409_not_400(client):
    task_id = store.add("chore", due_date=day(0), repeat={"freq": "weekly", "weekdays": [0]})
    task = store.get(task_id)
    store.update(task_id, title="changed by voice")
    data = edit_form(task, repeat="weekly", every="1")  # every weekday unchecked
    assert client.post(f"/tasks/{task_id}/edit", data=data).status_code == 409
    assert store.get_series(task.series_id).rule["weekdays"] == [0]


def test_cleared_date_on_a_closed_occurrence_is_400(client):
    task_id = store.add("chore", due_date=day(0), repeat={"freq": "daily"})
    store.complete(task_id)
    done = store.get(task_id)
    response = client.post(f"/tasks/{task_id}/edit", data=edit_form(done, due_date=""))
    assert response.status_code == 400
    assert store.get(task_id).due_date == done.due_date


def test_schedule_edit_moves_series(client):
    off_schedule = day(1) if day(1)[8:] != "15" else day(2)
    task_id = store.add("chore", due_date=off_schedule, repeat={"freq": "daily"})
    task = store.get(task_id)
    page = client.get(f"/tasks/{task_id}").text
    assert "every day" in page
    data = edit_form(task, repeat="monthly", every="1", day_of_month="15")
    assert client.post(f"/tasks/{task_id}/edit", data=data).status_code == 303
    assert store.get_series(task.series_id).rule == {"freq": "monthly", "interval": 1, "day": 15}
    moved = store.get(task_id).due_date
    assert moved != off_schedule and moved[8:] == "15" and moved >= day(0)


def test_edit_bad_input_and_cleared_date_on_series(client):
    task_id = store.add("chore", repeat={"freq": "daily"})
    task = store.get(task_id)
    cleared = edit_form(task, due_date="", repeat="daily", every="1")
    assert client.post(f"/tasks/{task_id}/edit", data=cleared).status_code == 400
    bad_rule = edit_form(task, title="renamed", repeat="weekly", every="1")
    response = client.post(f"/tasks/{task_id}/edit", data=bad_rule)
    assert response.status_code == 400 and "renamed" in response.text
    assert store.get(task_id) == task  # nothing was written

    plain = store.add("plain", due_date=day(1))
    data = edit_form(store.get(plain), due_time="09:00", due_date="")
    assert client.post(f"/tasks/{plain}/edit", data=data).status_code == 400
    assert 'name="repeat"' not in client.get(f"/tasks/{plain}").text  # one-off: no repeat fields


def test_complete_plain_and_recurring(client):
    plain = store.add("plain")
    assert client.post(f"/tasks/{plain}/complete").status_code == 303
    assert store.get(plain).status == "done"

    chore = store.add("chore", due_date=day(0), repeat={"freq": "daily"})
    response = client.post(f"/tasks/{chore}/complete")
    nxt = store.list_tasks()[0]
    assert response.status_code == 303 and response.headers["location"].startswith(
        f"/tasks/{nxt.id}"
    )
    page = client.get(response.headers["location"]).text
    assert f"Next due {nxt.due_date}" in page


def test_complete_parent_with_open_subtasks(client):
    parent = store.add("report")
    steps = [store.add(f"step {i}", parent_id=parent) for i in range(2)]
    response = client.post(f"/tasks/{parent}/complete")
    assert response.status_code == 409
    assert "step 0" in response.text and "Complete with its 2 open steps" in response.text
    assert store.get(parent).status == "open"
    assert all(store.get(s).status == "open" for s in steps)

    response = client.post(f"/tasks/{parent}/complete", data={"include_subtasks": "1"})
    assert response.status_code == 303
    assert all(store.get(i).status == "done" for i in (parent, *steps))


def test_skip_stop_and_cancel(client):
    chore = store.add("chore", due_date=day(0), repeat={"freq": "daily"})
    response = client.post(f"/tasks/{chore}/cancel")
    assert (
        response.status_code == 303 and "Skipped" in client.get(response.headers["location"]).text
    )
    assert store.get(chore).status == "cancelled"
    nxt = store.list_tasks()[0]
    assert nxt.id != chore

    unconfirmed = client.post(f"/tasks/{nxt.id}/cancel", data={"stop_series": "1"})
    assert unconfirmed.status_code == 400 and store.get(nxt.id).status == "open"
    client.post(f"/tasks/{nxt.id}/cancel", data={"stop_series": "1", "confirmed": "yes"})
    assert store.list_tasks() == []
    assert not store.get_series(nxt.series_id).active

    plain = store.add("plain")
    assert client.post(f"/tasks/{plain}/cancel").status_code == 400
    assert store.get(plain).status == "open"
    assert client.post(f"/tasks/{plain}/cancel", data={"confirmed": "yes"}).status_code == 303
    assert store.get(plain).status == "cancelled"


def test_mute_and_unmute(client):
    task_id = store.add("noisy", due_date=day(20))
    assert "Unmute" not in client.get(f"/tasks/{task_id}").text
    assert client.post(f"/tasks/{task_id}/mute", data={"days": "3"}).status_code == 303
    assert store.get(task_id).muted_until[:10] == day(3)
    assert "Unmute" in client.get(f"/tasks/{task_id}").text
    assert client.post(f"/tasks/{task_id}/mute", data={"days": "5"}).status_code == 400
    client.post(f"/tasks/{task_id}/mute", data={"days": "0"})
    assert "Unmute" not in client.get(f"/tasks/{task_id}").text


def test_cross_site_posts_are_forbidden(client):
    task_id = store.add("safe")
    task = store.get(task_id)
    evil = {"Origin": "http://evil.example"}
    assert client.post("/tasks", data=form(title="evil"), headers=evil).status_code == 403
    response = client.post(
        f"/tasks/{task_id}/edit", data=edit_form(task, title="evil"), headers=evil
    )
    assert response.status_code == 403
    assert [t.title for t in store.list_tasks(status=None)] == ["safe"]


def test_task_text_is_escaped(client):
    store.add("<script>alert(1)</script>", due_date=day(0), priority=1)
    task = store.list_tasks()[0]
    for path in ("/tasks", f"/tasks/{task.id}", "/agenda"):
        page = client.get(path).text
        assert "<script>alert(1)</script>" not in page and "&lt;script&gt;" in page


def test_agenda_links_and_priority(client):
    today = store.add("urgent today", due_date=day(0), priority=1)
    late = store.add("overdue one", due_date=day(-1))
    loose = store.add("undated one")
    page = client.get("/agenda").text
    for task_id in (today, late, loose):
        assert f'href="/tasks/{task_id}"' in page
    assert "P1" in page


def test_unknown_id_redirects_with_error(client):
    for response in (
        client.get("/tasks/999"),
        client.post("/tasks/999/complete"),
        client.post("/tasks/999/cancel", data={"confirmed": "yes"}),
        client.post("/tasks/999/mute", data={"days": "1"}),
        client.post("/tasks/999/edit", data=form(revision=1)),
    ):
        assert response.status_code == 303
        assert response.headers["location"].startswith("/tasks?error=")
    assert "not found" in client.get("/tasks?error=task 999 not found").text


@pytest.fixture
def fake(client, monkeypatch, tmp_path):
    """A fake calendar with one event, 10:00 to 11:00, whose title is markup."""
    event = timed("busy", at(10), at(11), summary=SCRIPT)
    fake = setup_calendar(monkeypatch, tmp_path, events=[event])
    monkeypatch.setattr(calendar, "agenda_events", AGENDA_EVENTS)  # conflicts() reads the fake
    return fake


def slot(**kw) -> dict:
    data = {"title": "study", "date": DAY.isoformat(), "start": "10:30", "duration": "60"}
    return data | kw


def schedule(client: TestClient, **kw) -> tuple[int, str]:
    task_id = store.add("study", notes="private notes")
    response = client.post(f"/tasks/{task_id}/schedule", data=slot(**kw))
    assert response.status_code == 303
    return task_id, response.headers["location"]


def test_schedule_form_is_prefilled(client):
    task_id = store.add("essay", due_date=day(3), due_time="14:30", prep_hours_needed=2.5)
    page = client.get(f"/tasks/{task_id}/schedule").text
    for value in ("essay", day(3), "14:30", "150"):
        assert f'value="{value}"' in page
    plain = store.add("plain", due_date=day(1))
    page = client.get(f"/tasks/{plain}/schedule").text
    assert 'value="60"' in page and re.search(r'aria-label="start time" value="\d\d:00"', page)
    assert f'href="/tasks/{task_id}/schedule"' in client.get(f"/tasks/{task_id}").text
    zero = store.add("zero", prep_hours_needed=0)
    assert 'value="0"' in client.get(f"/tasks/{zero}/schedule").text


def test_schedule_proposes_without_writing(client, fake):
    task_id, location = schedule(client, location="library")
    [change] = changes.recent()
    assert location == f"/calendar-changes/{change.id}"
    assert (change.status, change.task_id) == ("proposed", task_id)
    assert change.payload["description"] == f"Task: http://localhost:7861/tasks/{task_id}"
    assert change.payload["end"] == at(11, 30).isoformat()
    assert change.payload["location"] == "library"
    assert fake.writes() == []


@pytest.mark.parametrize(
    "bad",
    [
        {"date": "2000-01-01"},
        {"duration": "0"},
        {"duration": "999999999999999999"},
        {"date": "2099-13-45"},
        {"title": " "},
        {"date": "2099-03-08", "start": "02:30"},  # skipped by spring forward
    ],
)
def test_schedule_bad_input_is_400(client, fake, bad):
    task_id = store.add("study")
    response = client.post(f"/tasks/{task_id}/schedule", data=slot(location="typed place") | bad)
    assert response.status_code == 400 and "typed place" in response.text
    for value in bad.values():
        assert f'value="{value}"' in response.text
    assert changes.recent() == [] and fake.writes() == []


def test_schedule_without_write_scope_is_503(client, monkeypatch, tmp_path):
    setup_calendar(monkeypatch, tmp_path, scopes=None)
    task_id = store.add("study")
    response = client.post(f"/tasks/{task_id}/schedule", data=slot())
    assert response.status_code == 503 and "--authorize" in response.text
    assert changes.recent() == []


def test_schedule_when_calendar_is_unreachable_is_502(client, fake):
    fake.fail["list"] = [500]
    task_id = store.add("study")
    response = client.post(f"/tasks/{task_id}/schedule", data=slot())
    assert response.status_code == 502 and "HttpError" not in response.text
    assert changes.recent() == []


def test_confirm_shows_conflicts_and_applies_once(client, fake):
    _, location = schedule(client, title=SCRIPT)
    for path in (location, "/tasks"):
        page = client.get(path).text
        assert SCRIPT not in page and "&lt;script&gt;" in page
    assert f'href="{location}"' in client.get("/tasks").text
    page = client.get(location).text
    assert "Conflicts" in page and ">Confirm</button>" in page
    expires = datetime.fromisoformat(changes.recent()[0].expires_at)
    assert f"Proposal expires {expires:%a %b %d, %H:%M}" in page

    for _ in range(2):
        response = client.post(f"{location}/confirm")
        assert response.status_code == 303 and response.headers["location"] == location
    assert [method for method, _ in fake.writes()] == ["insert"]
    page = client.get(location).text
    assert "applied" in page and ">Confirm</button>" not in page


def test_expired_proposal_cannot_be_confirmed(client, fake):
    past = datetime.now(TZ) - timedelta(hours=1)
    change = changes.propose("create", title="old", start=at(12), end=at(13), now=past)
    path = f"/calendar-changes/{change.id}"
    page = client.get(path).text
    assert "expired" in page and ">Confirm</button>" not in page
    assert client.post(f"{path}/confirm").status_code == 409
    assert fake.writes() == []


def test_stale_etag_is_409_and_failed(client, fake):
    change = changes.propose("update", event_id="busy", title="renamed")
    fake.store["busy"]["etag"] = '"changed"'
    path = f"/calendar-changes/{change.id}/confirm"
    assert client.post(path).status_code == 409
    assert changes.get(change.id).status == "failed" and fake.writes() == []
    assert client.post(path).status_code == 409  # a failed change stays refused


def test_interrupted_update_is_409(client, fake):
    change = changes.propose("update", event_id="busy", title="renamed")
    fake.fail["patch"] = ["timeout"] * 3  # execute retries a timeout twice
    path = f"/calendar-changes/{change.id}/confirm"
    assert client.post(path).status_code == 502
    assert changes.get(change.id).status == "applying"
    assert client.post(path).status_code == 409


def test_interrupted_create_is_409_without_another_insert(client, fake):
    _, location = schedule(client)
    fake.fail["insert"] = ["timeout"] * 3
    assert client.post(f"{location}/confirm").status_code == 502
    sent = len(fake.writes())
    assert client.post(f"{location}/confirm").status_code == 409
    assert len(fake.writes()) == sent


def test_calendar_value_error_on_confirm_is_502(client, fake):
    fake.store["one"] = timed("one", at(14), at(15), recurringEventId="series", etag='"a"')
    fake.store["series"] = timed("series", at(14), at(15), etag='"b"')
    change = changes.propose("delete", event_id="one", scope="series")
    del fake.store["one"]
    path = f"/calendar-changes/{change.id}/confirm"
    response = client.post(path)
    assert response.status_code == 502 and "the calendar change failed" in response.text
    assert client.post(path).status_code == 409 and fake.writes() == []


def test_web_failures_never_log_event_text(client, fake, caplog):
    caplog.set_level("DEBUG")
    text = {"title": "secret-title", "location": "secret-place"}
    fake.fail["list"] = [500]
    task_id = store.add("study")
    assert client.post(f"/tasks/{task_id}/schedule", data=slot(**text)).status_code == 502
    _, location = schedule(client, **text)
    fake.fail["insert"] = [400]
    assert client.post(f"{location}/confirm").status_code == 502
    # both route handlers logged, so the absence checks below mean something
    assert "calendar proposal for task" in caplog.text and "confirm failed" in caplog.text
    for private in ("secret-title", "secret-place", "Task: http"):
        assert private not in caplog.text


def test_confirm_failure_hides_google_text(client, fake):
    _, location = schedule(client)
    raw = b'{"error": {"message": "raw google text"}}'
    fake.fail["insert"] = [HttpError(httplib2.Response({"status": 400}), raw)]
    response = client.post(f"{location}/confirm")
    assert response.status_code == 502
    assert "the calendar change failed" in response.text and "raw google" not in response.text


def test_confirm_without_write_scope_is_503(client, fake, monkeypatch):
    _, location = schedule(client)
    monkeypatch.setattr(calendar, "can_write", lambda: False)
    response = client.post(f"{location}/confirm")
    assert response.status_code == 503 and "--authorize" in response.text
    assert fake.writes() == []


def test_cross_site_calendar_posts_are_forbidden(client, fake):
    task_id, location = schedule(client)
    evil = {"Origin": "http://evil.example"}
    response = client.post(f"/tasks/{task_id}/schedule", data=slot(), headers=evil)
    assert response.status_code == 403
    assert client.post(f"{location}/confirm", headers=evil).status_code == 403
    assert [c.status for c in changes.recent()] == ["proposed"] and fake.writes() == []


def test_no_route_under_tasks_changes(client):
    paths = [getattr(route, "path", "") for route in client.app.routes]
    assert "/calendar-changes/{change_id}" in paths
    assert not [p for p in paths if p.startswith("/tasks/changes")]


def test_unknown_change_and_closed_task(client):
    assert "Recent calendar changes" not in client.get("/tasks").text
    for change_id in (999, 10**30):
        assert client.get(f"/calendar-changes/{change_id}").status_code == 404
        assert client.post(f"/calendar-changes/{change_id}/confirm").status_code == 404
    done, cancelled = store.add("a"), store.add("b")
    store.complete(done)
    store.cancel(cancelled)
    for task_id in (done, cancelled):
        assert "Schedule time" not in client.get(f"/tasks/{task_id}").text


def test_in_progress_refusal_from_apply_is_409(client, fake, monkeypatch):
    _, location = schedule(client)

    def refuse(change_id):
        raise ValueError(changes.IN_PROGRESS)

    monkeypatch.setattr(changes, "apply", refuse)
    response = client.post(f"{location}/confirm")
    assert response.status_code == 409
    assert "this change is already being applied; refresh in a moment" in response.text


def test_schedule_across_fall_back_keeps_the_elapsed_duration(client, fake):
    # Next year's fall-back day (first Sunday of November), so the slot is never in the past.
    first = datetime(datetime.now().year + 1, 11, 1).date()
    day = first + timedelta(days=(6 - first.weekday()) % 7)
    schedule(client, date=day.isoformat(), start="01:30")
    [change] = changes.recent()
    assert change.payload["start"] == f"{day}T01:30:00-07:00"
    assert change.payload["end"] == f"{day}T01:30:00-08:00"


def test_task_title_is_escaped_on_calendar_pages(client, fake):
    title = "<script>task()</script>"  # differs from the conflicting event's title
    escaped = "&lt;script&gt;task()"
    task_id = store.add(title)
    form_path = f"/tasks/{task_id}/schedule"
    location = client.post(form_path, data=slot(title=title)).headers["location"]
    for path in (form_path, location, "/tasks"):
        page = client.get(path).text
        assert title not in page and escaped in page
    assert f'<a href="/tasks/{task_id}">{escaped}' in client.get(location).text
    assert f'<a href="{location}">Create ' in client.get("/tasks").text  # in the recent list
