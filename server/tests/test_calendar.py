from datetime import datetime
from unittest.mock import Mock

import pytest

from jarvie import calendar
from jarvie.config import TZ


class FakeService:
    """Mimics the Google client's chained calls: service.events().list(...).execute()."""

    def __init__(self, items):
        self.items = items
        self.list_kwargs = None

    def events(self):
        return self

    def list(self, **kwargs):
        self.list_kwargs = kwargs
        return self

    def execute(self):
        return {"items": self.items}


def test_between_parses_timed_and_all_day_events(monkeypatch):
    service = FakeService(
        [
            {
                "summary": "Chem lecture",
                "start": {"dateTime": "2099-01-10T09:00:00-08:00"},
                "end": {"dateTime": "2099-01-10T10:00:00-08:00"},
                "location": "Room 101",
            },
            {
                # No title, all-day event: Google sends "date" instead of "dateTime".
                "start": {"date": "2099-01-10"},
                "end": {"date": "2099-01-11"},
            },
        ]
    )
    monkeypatch.setattr(calendar, "_service", lambda: service)

    start = datetime(2099, 1, 10, tzinfo=TZ)
    end = datetime(2099, 1, 11, tzinfo=TZ)
    events = calendar.between(start, end)

    assert events == [
        {
            "title": "Chem lecture",
            "start": "2099-01-10T09:00:00-08:00",
            "end": "2099-01-10T10:00:00-08:00",
            "location": "Room 101",
            "all_day": False,
        },
        {
            "title": "(no title)",
            "start": "2099-01-10",
            "end": "2099-01-11",
            "location": None,
            "all_day": True,
        },
    ]
    assert service.list_kwargs["timeMin"] == start.isoformat()
    assert service.list_kwargs["timeMax"] == end.isoformat()
    assert service.list_kwargs["singleEvents"] is True


def test_between_no_events(monkeypatch):
    monkeypatch.setattr(calendar, "_service", lambda: FakeService([]))
    start = datetime(2099, 1, 10, tzinfo=TZ)
    assert calendar.between(start, start) == []


def test_agenda_events_follows_pages_and_keeps_event_references(monkeypatch):
    events = [
        {
            "id": name,
            "summary": name,
            "start": {"date": "2099-01-10"},
            "end": {"date": "2099-01-11"},
            "htmlLink": f"https://calendar.google.com/calendar/event?eid={name}",
        }
        for name in ("first", "second")
    ]

    class PagedService(FakeService):
        def execute(self):
            return {"items": [events[0]], "nextPageToken": "next"}

        def list_next(self, request, page):
            assert request is self and page["nextPageToken"] == "next"
            return FakeService([events[1]])

    service = Mock(return_value=PagedService([]))
    monkeypatch.setattr(calendar, "_service", service)
    got = calendar.agenda_events(datetime(2099, 1, 10, tzinfo=TZ), datetime(2099, 1, 11, tzinfo=TZ))
    service.assert_called_once_with(interactive=False)
    assert [(event["id"], event["href"]) for event in got] == [
        (event["id"], event["htmlLink"]) for event in events
    ]


def test_agenda_events_does_not_start_oauth_when_token_missing(tmp_path, monkeypatch):
    oauth = Mock()
    monkeypatch.setattr(calendar, "InstalledAppFlow", oauth)
    monkeypatch.setattr(calendar, "_service_cache", None)
    monkeypatch.setattr(calendar, "GOOGLE_TOKEN", tmp_path / "token.json")
    with pytest.raises(RuntimeError, match="Calendar authorization is required"):
        calendar.agenda_events(datetime(2099, 1, 10, tzinfo=TZ), datetime(2099, 1, 11, tzinfo=TZ))
    oauth.from_client_secrets_file.assert_not_called()
