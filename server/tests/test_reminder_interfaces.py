import asyncio
from datetime import UTC, datetime, timedelta
from types import SimpleNamespace
from unittest.mock import AsyncMock, Mock

import pytest
from fastapi.testclient import TestClient

from jarvie import calendar, tasks
from jarvie.config import TZ
from jarvie.dashboard import create_app
from jarvie.reminders import sources, store, tools

pytestmark = pytest.mark.usefixtures("temp_db")


def voice(command, **kwargs):
    callback = AsyncMock()
    asyncio.run(command(SimpleNamespace(result_callback=callback), **kwargs))
    return callback.await_args.args[0]


@pytest.fixture
def row(monkeypatch):
    item = dict(
        id=7,
        revision=3,
        message="<Tea>",
        kind="timer",
        status="scheduled",
        next_due=datetime.now(TZ).isoformat(),
        source_type=None,
    )
    monkeypatch.setattr(store, "list_reminders", lambda: [item])
    return item


def test_voice_and_dashboard(row, monkeypatch):
    monkeypatch.setattr(calendar, "agenda_events", lambda *_: [])
    web = TestClient(create_app(), base_url="http://localhost:7861")
    assert voice(tools.list_reminders) == {"reminders": [row], "worker_running": False}
    page = web.get("/reminders").text
    assert "Worker offline" in page and "&lt;Tea&gt;" in page and row["next_due"] in page
    assert "&lt;Tea&gt;" in web.get("/agenda").text
    create = Mock(return_value=row)
    monkeypatch.setattr(store, "create", create)
    assert "error" in voice(tools.create_reminder, message="Tea", at="2030-01-01")
    create.assert_not_called()
    response = web.post(
        "/reminders",
        data={
            "kind": "timer",
            "message": "Tea",
            "seconds": "30",
            "at": "",
            "repeat": "",
            "source_type": "",
            "source_id": "",
        },
    )
    assert response.status_code == 200
    assert create.call_args.kwargs["seconds"] == 30
    for action, fields, args in [
        ("snooze", {"minutes": 5}, (5,)),
        ("dismiss", {}, ()),
        ("cancel", {}, ()),
    ]:
        command = Mock(return_value=row)
        monkeypatch.setattr(store, action, command)
        assert (
            voice(tools.change_reminder, action=action, reminder_id=7, revision=3, **fields)[
                "reminder"
            ]
            == row
        )
        command.assert_called_once_with(7, 3, *args)
        web.post(f"/reminders/7/{action}", data={"revision": 3, **fields})
        assert command.call_count == 2
    edit = Mock(side_effect=ValueError("stale revision"))
    monkeypatch.setattr(store, "edit", edit)
    assert (
        "stale revision"
        in web.post("/reminders/7/edit", data={"revision": 2, "message": "Coffee", "at": ""}).text
    )
    edit.assert_called_once_with(7, 2, message="Coffee", at=None)


def test_task_link_after_commit(row, monkeypatch):
    task_id = tasks.add("Tea", due_date="2030-01-01", due_time="09:00")
    row.update(source_type="task", source_id=str(task_id), offset_minutes=15)
    create = Mock(return_value=row)
    sync = Mock()
    monkeypatch.setattr(store, "create", create)
    monkeypatch.setattr(store, "sync_source", sync)
    voice(
        tools.create_reminder,
        message="Tea",
        source_type="task",
        source_id=str(task_id),
        offset_minutes=15,
    )
    assert create.call_args.kwargs["at"] == datetime(2030, 1, 1, 16, 45, tzinfo=UTC)
    tasks.update(task_id, due_time="10:00")
    sync.assert_called_once_with(7, 3, at=datetime(2030, 1, 1, 17, 45, tzinfo=UTC), error=None)
    tasks.complete(task_id)
    sync.assert_called_with(7, 3, at=None, error=None)


def test_event_move_outage_and_deletion(row, monkeypatch):
    row.update(source_type="event", source_id="abc", offset_minutes=30)
    lookup = Mock(
        side_effect=[{"id": "abc", "start": "2030-03-10T03:10:00-07:00"}, TimeoutError(), None]
    )
    monkeypatch.setattr(calendar, "live_event", lookup)
    sync = Mock()
    monkeypatch.setattr(store, "sync_source", sync)
    sources.refresh("task")
    lookup.assert_not_called()
    sources.refresh()
    lookup.assert_called_once_with("abc")
    sync.assert_called_once_with(7, 3, at=datetime(2030, 3, 10, 9, 40, tzinfo=UTC), error=None)
    sources.refresh()
    sync.assert_called_with(7, 3, at=None, error="Calendar unavailable")
    sources.refresh()
    sync.assert_called_with(7, 3, at=None, error=None)


def test_ambiguous_task_time_and_conflicting_schedule_do_not_create(monkeypatch):
    task_id = tasks.add("Tea", due_date="2030-11-03", due_time="01:30")
    create = Mock()
    monkeypatch.setattr(store, "create", create)
    link = dict(message="Tea", source_type="task", source_id=str(task_id))
    assert "unambiguous" in voice(tools.create_reminder, **link)["error"]
    assert "error" in voice(tools.create_reminder, **link, at="2030-01-01T12:00Z")
    create.assert_not_called()


def test_voice_times_are_local_and_relative_times_work_for_any_kind():
    def due(**kwargs):
        row = voice(tools.create_reminder, message="Tea", **kwargs)["reminder"]
        return row, datetime.fromisoformat(row["next_due"])

    # 5 PM in Los Angeles, in winter and in summer, also when read back.
    assert due(kind="alarm", at="2030-01-01T17:00")[1] == datetime(2030, 1, 2, 1, tzinfo=UTC)
    row, summer = due(kind="alarm", at="2030-07-01T17:00")
    assert summer == datetime(2030, 7, 2, 0, tzinfo=UTC)
    assert row["next_due"] == "2030-07-01T17:00:00-07:00"
    assert "2030-07-01T17:00:00-07:00" in [
        r["next_due"] for r in voice(tools.list_reminders)["reminders"]
    ]
    assert due(at="2030-01-01T17:00-05:00")[1] == datetime(2030, 1, 1, 22, tzinfo=UTC)
    moved = voice(
        tools.change_reminder,
        action="edit",
        reminder_id=row["id"],
        revision=row["revision"],
        at="2030-07-01T18:00",
    )["reminder"]
    assert datetime.fromisoformat(moved["next_due"]) == datetime(2030, 7, 2, 1, tzinfo=UTC)
    before = datetime.now(UTC)
    row, at = due(seconds=7200)
    assert row["kind"] == "reminder"
    assert timedelta(0) <= at - before - timedelta(hours=2) < timedelta(seconds=30)


@pytest.mark.parametrize(
    "when",
    [
        {"at": "2020-01-01T09:00"},
        {"at": "2030-03-10T02:30"},  # skipped by the spring clock change
        {"at": "2030-11-03T01:30"},  # happens twice in the fall
        {"at": "2030-01-01T09:00", "seconds": 60},
        {"seconds": 0},
        {"seconds": 10**15},
    ],
)
def test_unusable_times_report_the_current_time_and_save_nothing(when):
    result = voice(tools.create_reminder, message="Tea", **when)
    assert "error" in result and f"{datetime.now(TZ):%Y-%m-%d}" in result["now"]
    assert store.list_reminders() == []


def test_shared_store_prevents_stale_dashboard_edit():
    web = TestClient(create_app(), base_url="http://localhost:7861")
    row = voice(tools.create_reminder, message="Tea", kind="timer", seconds=90)["reminder"]
    path = f"/reminders/{row['id']}/edit"
    web.post(path, data={"revision": row["revision"], "message": "Coffee"})
    (current,) = voice(tools.list_reminders)["reminders"]
    assert current["message"] == "Coffee"
    voice(
        tools.change_reminder, action="cancel", reminder_id=row["id"], revision=current["revision"]
    )
    response = web.post(path, data={"revision": current["revision"], "message": "Tea"})
    assert "changed" in response.text
    (saved,) = voice(tools.list_reminders)["reminders"]
    assert saved["message"] == "Coffee" and saved["status"] == "cancelled"


def test_removing_task_time_retires_its_alert():
    task_id = tasks.add("Lab", due_date="2030-01-01", due_time="09:00")
    row = voice(tools.create_reminder, message="Leave", source_type="task", source_id=str(task_id))[
        "reminder"
    ]
    assert row["next_due"]
    tasks.update(task_id, due_time=None)
    (saved,) = store.list_reminders()
    assert saved["status"] == "cancelled" and saved["next_due"] is None
