import copy
import json
import re
from datetime import date, datetime, time, timedelta
from unittest.mock import Mock

import httplib2
import pytest
from google.oauth2.credentials import Credentials
from googleapiclient.errors import HttpError

from jarvie import calendar
from jarvie.calendar import CalendarConflict, CalendarNotAuthorized
from jarvie.config import TZ
from jarvie.tasks.recurrence import to_rrule

READONLY = ["https://www.googleapis.com/auth/calendar.readonly"]
EVENTS = ["https://www.googleapis.com/auth/calendar.events"]
DAY = date(2099, 1, 15)


def at(hour: int, minute: int = 0, day: date = DAY) -> datetime:
    return datetime.combine(day, time(hour, minute), TZ)


def http_error(status: int) -> HttpError:
    return HttpError(httplib2.Response({"status": status}), b"{}")


class FakeRequest:
    def __init__(self, cal, method, kwargs):
        self.cal, self.method, self.kwargs = cal, method, kwargs

    def execute(self, num_retries=0):
        """Retries timeouts like googleapiclient's execute(num_retries=...)."""
        self.cal.retries.append((self.method, num_retries))
        for attempt in range(num_retries + 1):
            try:
                return self.cal.run(self.method, self.kwargs)
            except TimeoutError:
                if attempt == num_retries:
                    raise


class FakeCalendar:
    """Events in a dict behind service.events().<method>(...).execute(num_retries=...).

    fail[method] is a list consumed one per call: an HTTP status or HttpError to raise, "timeout"
    to time out before saving, or "timeout_after_save" to save and then time out.
    """

    def __init__(self, events=()):
        self.store = {}
        self.calls = []
        self.retries = []
        self.fail = {}
        self.revision = 0
        for e in events:
            self.store[e["id"]] = {**e, "etag": e.get("etag") or self.next_etag()}

    def next_etag(self):
        self.revision += 1
        return f'"{self.revision}"'

    def events(self):
        return self

    def __getattr__(self, method):
        if method not in ("list", "get", "insert", "patch", "delete"):
            raise AttributeError(method)
        return lambda **kwargs: FakeRequest(self, method, kwargs)

    def list_next(self, request, page):
        return None

    def calls_to(self, method):
        return [kwargs for m, kwargs in self.calls if m == method]

    def writes(self):
        return [(m, kw) for m, kw in self.calls if m in ("insert", "patch", "delete")]

    def run(self, method, kwargs):
        self.calls.append((method, copy.deepcopy(kwargs)))
        plan = self.fail.get(method)
        failure = plan.pop(0) if plan else None
        if isinstance(failure, int):
            raise http_error(failure)
        if isinstance(failure, HttpError):
            raise failure
        if failure == "timeout":
            raise TimeoutError
        result = getattr(self, "do_" + method)(**kwargs)
        if failure == "timeout_after_save":
            raise TimeoutError
        return copy.deepcopy(result)

    def do_list(self, **kwargs):
        items = sorted(self.store.values(), key=lambda e: str(e["start"]))
        return {"items": [e for e in items if e.get("status") != "cancelled"]}

    def do_get(self, *, calendarId, eventId):
        if eventId not in self.store:
            raise http_error(404)
        return self.store[eventId]

    def do_insert(self, *, calendarId, body, sendUpdates):
        if body["id"] in self.store:
            raise http_error(409)
        self.store[body["id"]] = {**body, "etag": self.next_etag()}
        return self.store[body["id"]]

    def do_patch(self, *, calendarId, eventId, body, sendUpdates):
        if eventId not in self.store:
            raise http_error(404)
        self.store[eventId].update(body, etag=self.next_etag())
        return self.store[eventId]

    def do_delete(self, *, calendarId, eventId, sendUpdates):
        if self.store.pop(eventId, None) is None:
            raise http_error(410)
        return ""


def timed(event_id, start, end, **extra):
    return {
        "id": event_id,
        "summary": event_id,
        "start": {"dateTime": start.isoformat()},
        "end": {"dateTime": end.isoformat()},
        **extra,
    }


def write_token(path, scopes, *, expiry="2999-01-01T00:00:00Z"):
    path.write_text(
        json.dumps(
            {
                "token": "access",
                "refresh_token": "refresh",
                "client_id": "client",
                "client_secret": "secret",
                "scopes": scopes,
                "expiry": expiry,
            }
        )
    )


class NoBrowser:
    def __getattr__(self, name):
        raise AssertionError("InstalledAppFlow used outside authorize()")


def setup_calendar(monkeypatch, tmp_path, scopes=EVENTS, events=()) -> FakeCalendar:
    """A fake service behind the real _service, with a tmp_path token (None: no token)."""
    token = tmp_path / "token.json"
    if scopes is not None:
        write_token(token, scopes)
    fake = FakeCalendar(events)
    monkeypatch.setattr(calendar, "GOOGLE_TOKEN", token)
    monkeypatch.setattr(calendar, "GOOGLE_CREDENTIALS", tmp_path / "credentials.json")
    monkeypatch.setattr(calendar, "_service_cache", None)
    monkeypatch.setattr(calendar, "InstalledAppFlow", NoBrowser())
    monkeypatch.setattr(calendar, "build", lambda *args, **kwargs: fake)
    return fake


def window():
    return at(0), at(23)


# 1. Scope checks


def test_read_only_token_reads_but_refuses_every_write(tmp_path, monkeypatch):
    fake = setup_calendar(monkeypatch, tmp_path, READONLY, [timed("lab", at(9), at(10))])
    assert calendar.can_write() is False
    assert [e["id"] for e in calendar.agenda_events(*window())] == ["lab"]
    assert [e["title"] for e in calendar.between(*window())] == ["lab"]
    fake.calls.clear()

    writes = [
        lambda: calendar.create_event(event_id="jarvie1abc", title="x", start=at(9), end=at(10)),
        lambda: calendar.update_event("lab", expected_etag='"1"', title="y"),
        lambda: calendar.delete_event("lab", expected_etag='"1"'),
    ]
    for write in writes:
        with pytest.raises(CalendarNotAuthorized, match=re.escape(calendar.AUTHORIZE_COMMAND)):
            write()
    assert fake.calls == []


def test_can_write_reflects_granted_scopes_and_never_raises(tmp_path, monkeypatch):
    setup_calendar(monkeypatch, tmp_path, EVENTS)
    assert calendar.can_write() is True
    (tmp_path / "token.json").unlink()
    assert calendar.can_write() is False
    (tmp_path / "token.json").write_text("not json")
    assert calendar.can_write() is False


def test_refreshing_a_read_only_token_keeps_it_read_only(tmp_path, monkeypatch):
    setup_calendar(monkeypatch, tmp_path, None)
    write_token(tmp_path / "token.json", READONLY, expiry="2000-01-01T00:00:00Z")
    asked = []

    def refresh_grant(request, token_uri, refresh_token, client_id, client_secret, **kw):
        asked.append(kw["scopes"])
        return "new", refresh_token, datetime(2999, 1, 1), {"scope": " ".join(kw["scopes"])}, None

    monkeypatch.setattr("google.oauth2.credentials.reauth.refresh_grant", refresh_grant)
    assert calendar.agenda_events(*window()) == []
    assert asked == [READONLY]
    saved = json.loads((tmp_path / "token.json").read_text())
    assert saved["token"] == "new" and saved["scopes"] == READONLY
    assert calendar.can_write() is False


def test_a_narrower_refresh_grant_is_saved_as_the_token_scopes(tmp_path, monkeypatch):
    setup_calendar(monkeypatch, tmp_path, None)
    write_token(tmp_path / "token.json", EVENTS, expiry="2000-01-01T00:00:00Z")

    def refresh_grant(request, token_uri, refresh_token, client_id, client_secret, **kw):
        return "new", refresh_token, datetime(2999, 1, 1), {"scope": " ".join(READONLY)}, None

    monkeypatch.setattr("google.oauth2.credentials.reauth.refresh_grant", refresh_grant)
    calendar.agenda_events(*window())
    assert json.loads((tmp_path / "token.json").read_text())["scopes"] == READONLY
    assert calendar.can_write() is False


# 2. Missing token and authorize()


def test_reads_without_a_token_raise_without_a_browser(tmp_path, monkeypatch):
    setup_calendar(monkeypatch, tmp_path, None)
    assert calendar.can_write() is False
    for read in (calendar.between, calendar.agenda_events):
        with pytest.raises(RuntimeError, match="--authorize"):
            read(*window())


@pytest.mark.parametrize("granted, writes", [(EVENTS, True), (READONLY, False)])
def test_authorize_runs_the_browser_flow_once_and_saves_the_grant(
    tmp_path, monkeypatch, granted, writes
):
    setup_calendar(monkeypatch, tmp_path, None)
    flow = Mock()
    # As google_auth_oauthlib builds them: requested scopes, plus what the user granted.
    flow.from_client_secrets_file.return_value.run_local_server.return_value = Credentials(
        "access",
        refresh_token="refresh",
        client_id="client",
        client_secret="secret",
        scopes=EVENTS,
        granted_scopes=granted,
    )
    monkeypatch.setattr(calendar, "InstalledAppFlow", flow)
    monkeypatch.setattr(calendar, "_service_cache", object())

    calendar.authorize()

    flow.from_client_secrets_file.assert_called_once_with(
        str(tmp_path / "credentials.json"), EVENTS
    )
    flow.from_client_secrets_file.return_value.run_local_server.assert_called_once_with(port=0)
    assert json.loads((tmp_path / "token.json").read_text())["scopes"] == granted
    assert calendar.can_write() is writes
    assert calendar._service_cache is None


def scope_error(reason: str) -> HttpError:
    body = {"error": {"code": 403, "errors": [{"reason": reason}], "status": "PERMISSION_DENIED"}}
    return HttpError(httplib2.Response({"status": 403}), json.dumps(body).encode())


@pytest.mark.parametrize("reason", ["insufficientPermissions", "ACCESS_TOKEN_SCOPE_INSUFFICIENT"])
def test_a_403_for_a_missing_scope_on_any_write_is_not_authorized(tmp_path, monkeypatch, reason):
    # The file lists calendar.events, but Google's grant (after a refresh) lacks it.
    fake = setup_calendar(monkeypatch, tmp_path, EVENTS, [timed("lab", at(9), at(10))])
    writes = {
        "insert": lambda: calendar.create_event(
            event_id="jarvie1abc", title="x", start=at(15), end=at(16)
        ),
        "patch": lambda: calendar.update_event("lab", expected_etag='"1"', title="y"),
        "delete": lambda: calendar.delete_event("lab", expected_etag='"1"'),
    }
    for method, write in writes.items():
        fake.fail[method] = [scope_error(reason)]
        with pytest.raises(CalendarNotAuthorized, match=re.escape(calendar.AUTHORIZE_COMMAND)):
            write()
    assert list(fake.store) == ["lab"] and fake.store["lab"]["summary"] == "lab"

    fake.fail["patch"] = [scope_error("forbidden")]  # any other 403 stays an HttpError
    with pytest.raises(HttpError):
        calendar.update_event("lab", expected_etag='"1"', title="y")


def test_main_authorize_prints_can_write(tmp_path, monkeypatch, capsys):
    setup_calendar(monkeypatch, tmp_path, None)
    monkeypatch.setattr(calendar, "authorize", lambda: write_token(tmp_path / "token.json", EVENTS))
    calendar.main(["--authorize"])
    assert capsys.readouterr().out == "can write: True\n"


# 3. Idempotent create


def test_insert_saved_then_timed_out_reads_back_the_one_event(tmp_path, monkeypatch):
    fake = setup_calendar(monkeypatch, tmp_path)
    fake.fail["insert"] = ["timeout_after_save"]

    got = calendar.create_event(event_id="jarvie7abc", title="Study", start=at(15), end=at(17))

    assert list(fake.store) == ["jarvie7abc"]
    assert got["id"] == "jarvie7abc" and got["etag"] == fake.store["jarvie7abc"]["etag"]
    assert ("insert", 2) in fake.retries
    assert len(fake.calls_to("insert")) == 2  # the saved attempt, then the 409 retry


def test_create_returns_the_inserted_event(tmp_path, monkeypatch):
    fake = setup_calendar(monkeypatch, tmp_path)
    got = calendar.create_event(event_id="jarvie8abc", title="Study", start=at(15), end=at(17))
    assert (got["id"], got["title"], got["etag"]) == ("jarvie8abc", "Study", '"1"')
    assert fake.store["jarvie8abc"]["start"] == {
        "dateTime": "2099-01-15T15:00:00-08:00",
        "timeZone": "America/Los_Angeles",
    }


def test_create_rejects_all_day_naive_and_backwards_times(tmp_path, monkeypatch):
    fake = setup_calendar(monkeypatch, tmp_path)
    bad = [
        (DAY, DAY + timedelta(days=1)),
        (at(9).replace(tzinfo=None), at(10).replace(tzinfo=None)),
        (at(10), at(9)),
        (at(10), at(10)),
    ]
    for start, end in bad:
        with pytest.raises(ValueError):
            calendar.create_event(event_id="jarvie9abc", title="x", start=start, end=end)
    assert fake.calls == []


# 4. Etag checks and deletes that already happened


def test_stale_etag_on_update_and_delete_changes_nothing(tmp_path, monkeypatch):
    fake = setup_calendar(monkeypatch, tmp_path, events=[timed("lab", at(9), at(10))])
    before = copy.deepcopy(fake.store)
    with pytest.raises(CalendarConflict):
        calendar.update_event("lab", expected_etag='"stale"', title="Moved")
    with pytest.raises(CalendarConflict):
        calendar.delete_event("lab", expected_etag='"stale"')
    assert fake.store == before and fake.writes() == []


@pytest.mark.parametrize("on", ["get", "delete"])
@pytest.mark.parametrize("status", [404, 410])
def test_delete_of_a_gone_event_succeeds(tmp_path, monkeypatch, on, status):
    fake = setup_calendar(monkeypatch, tmp_path, events=[timed("lab", at(9), at(10))])
    fake.fail[on] = [status]
    assert calendar.delete_event("lab", expected_etag='"1"') is None


def test_delete_with_current_etag_removes_the_event(tmp_path, monkeypatch):
    fake = setup_calendar(monkeypatch, tmp_path, events=[timed("lab", at(9), at(10))])
    calendar.delete_event("lab", expected_etag='"1"')
    assert fake.store == {}


def test_update_patches_only_given_fields_and_fills_the_other_time(tmp_path, monkeypatch):
    fake = setup_calendar(monkeypatch, tmp_path, events=[timed("lab", at(9), at(10))])
    got = calendar.update_event("lab", expected_etag='"1"', end=at(11))
    (patch,) = fake.calls_to("patch")
    assert set(patch["body"]) == {"start", "end"}
    assert patch["body"]["end"]["dateTime"] == at(11).isoformat()
    assert got["etag"] == '"2"'
    with pytest.raises(ValueError):
        calendar.update_event("lab", expected_etag='"2"', start=at(12))  # after the end


# 5. Request shape


def test_writes_never_invite_and_ignore_extra_keys(tmp_path, monkeypatch):
    fake = setup_calendar(
        monkeypatch,
        tmp_path,
        events=[timed("lab", at(9), at(10), recurringEventId="labs"), timed("labs", at(9), at(10))],
    )
    calendar.create_event(
        event_id="jarvie1abc",
        title="Study",
        start=at(15),
        end=at(17),
        location="Library",
        recurrence={"freq": "weekly", "weekdays": [3]},
    )
    with pytest.raises(ValueError):  # a rule dict can't smuggle extra keys into the body
        calendar.create_event(
            event_id="jarvie2abc",
            title="x",
            start=at(15),
            end=at(17),
            recurrence={"freq": "daily", "attendees": ["x@example.com"]},
        )
    with pytest.raises(TypeError):
        calendar.create_event(
            event_id="jarvie2abc",
            title="x",
            start=at(15),
            end=at(17),
            attendees=[{"email": "x@example.com"}],  # pyright: ignore[reportCallIssue]
        )
    calendar.update_event(
        "lab", expected_etag=fake.store["labs"]["etag"], scope="series", title="L"
    )
    calendar.delete_event("jarvie1abc", expected_etag=fake.store["jarvie1abc"]["etag"])

    writes = fake.writes()
    assert [m for m, _ in writes] == ["insert", "patch", "delete"]
    for _, kwargs in writes:
        assert kwargs["calendarId"] == "primary" and kwargs["sendUpdates"] == "none"
        assert "attendees" not in kwargs.get("body", {})
    insert_body = writes[0][1]["body"]
    assert insert_body["recurrence"] == [
        "RRULE:" + to_rrule({"freq": "weekly", "interval": 1, "weekdays": [3]})
    ]
    assert insert_body["end"]["timeZone"] == "America/Los_Angeles"
    assert writes[1][1]["eventId"] == "labs"


def weekly_series(monkeypatch, tmp_path):
    """A weekly 9-10 am series from DAY and its tenth occurrence, ten weeks later."""
    week10 = DAY + timedelta(weeks=9)
    return setup_calendar(
        monkeypatch,
        tmp_path,
        events=[
            timed("labs", at(9), at(10), recurrence=["RRULE:FREQ=WEEKLY"]),
            timed("labs_w10", at(9, day=week10), at(10, day=week10), recurringEventId="labs"),
        ],
    ), week10


def test_series_time_change_keeps_the_series_start_date(tmp_path, monkeypatch):
    fake, week10 = weekly_series(monkeypatch, tmp_path)
    calendar.update_event(
        "labs_w10", expected_etag=fake.store["labs"]["etag"], scope="series", end=at(11, day=week10)
    )
    (patch,) = fake.calls_to("patch")
    assert patch["eventId"] == "labs"
    assert patch["body"]["start"]["dateTime"] == at(9).isoformat()
    assert patch["body"]["end"]["dateTime"] == at(11).isoformat()

    with pytest.raises(ValueError, match="another day"):
        calendar.update_event(
            "labs_w10",
            expected_etag=fake.store["labs"]["etag"],
            scope="series",
            start=at(9, day=week10 + timedelta(days=1)),
            end=at(10, day=week10 + timedelta(days=1)),
        )
    assert len(fake.writes()) == 1


def test_series_writes_check_the_master_etag(tmp_path, monkeypatch):
    fake, week10 = weekly_series(monkeypatch, tmp_path)
    occurrence_etag = fake.store["labs_w10"]["etag"]
    fake.store["labs"]["etag"] = '"master edited elsewhere"'
    before = copy.deepcopy(fake.store)
    with pytest.raises(CalendarConflict):
        calendar.update_event("labs_w10", expected_etag=occurrence_etag, scope="series", title="x")
    with pytest.raises(CalendarConflict):
        calendar.delete_event("labs_w10", expected_etag=occurrence_etag, scope="series")
    assert fake.store == before and fake.writes() == []

    calendar.delete_event("labs_w10", expected_etag='"master edited elsewhere"', scope="series")
    assert [kw["eventId"] for _, kw in fake.writes()] == ["labs"]


@pytest.mark.parametrize(
    "change, expected",
    [
        ({"end": (11, 30)}, ((9, 0), (11, 30))),  # only end: the master's start stays
        ({"start": (8, 0)}, ((8, 0), (9, 0))),  # only start: the master's hour-long duration
    ],
)
def test_series_time_edit_takes_missing_sides_from_the_master(
    tmp_path, monkeypatch, change, expected
):
    week10 = DAY + timedelta(weeks=9)
    fake = setup_calendar(
        monkeypatch,
        tmp_path,
        events=[
            timed("labs", at(9), at(10), recurrence=["RRULE:FREQ=WEEKLY"]),
            # This occurrence was moved to 10-11 on its own.
            timed("labs_w10", at(10, day=week10), at(11, day=week10), recurringEventId="labs"),
        ],
    )
    times = {side: at(*hm, day=week10) for side, hm in change.items()}
    calendar.update_event(
        "labs_w10", expected_etag=fake.store["labs"]["etag"], scope="series", **times
    )
    (patch,) = fake.calls_to("patch")
    assert patch["eventId"] == "labs"
    (sh, sm), (eh, em) = expected
    assert patch["body"]["start"]["dateTime"] == at(sh, sm).isoformat()
    assert patch["body"]["end"]["dateTime"] == at(eh, em).isoformat()


def test_series_delete_counts_only_a_gone_master_as_deleted(tmp_path, monkeypatch):
    fake, _ = weekly_series(monkeypatch, tmp_path)
    master_etag = fake.store["labs"]["etag"]

    fake.fail["get"] = [404]  # the selected occurrence is gone
    with pytest.raises(ValueError, match="that occurrence is gone"):
        calendar.delete_event("labs_w10", expected_etag=master_etag, scope="series")
    fake.store["labs_w10"]["status"] = "cancelled"
    with pytest.raises(ValueError, match="that occurrence is gone"):
        calendar.delete_event("labs_w10", expected_etag=master_etag, scope="series")
    assert "labs" in fake.store and fake.writes() == []

    del fake.store["labs_w10"]["status"]
    del fake.store["labs"]  # the master is gone: already deleted
    assert calendar.delete_event("labs_w10", expected_etag=master_etag, scope="series") is None
    fake.store["labs"] = {**timed("labs", at(9), at(10)), "status": "cancelled"}
    assert calendar.delete_event("labs_w10", expected_etag=master_etag, scope="series") is None
    assert fake.writes() == []


def test_existing_all_day_events_are_not_written(tmp_path, monkeypatch):
    allday = {"id": "trip", "start": {"date": "2099-01-15"}, "end": {"date": "2099-01-16"}}
    fake = setup_calendar(monkeypatch, tmp_path, events=[allday])
    etag = fake.store["trip"]["etag"]
    with pytest.raises(ValueError, match="all-day"):
        calendar.update_event("trip", expected_etag=etag, title="x")
    with pytest.raises(ValueError, match="all-day"):
        calendar.update_event("trip", expected_etag=etag, start=at(9), end=at(10))
    with pytest.raises(ValueError, match="all-day"):
        calendar.delete_event("trip", expected_etag=etag)
    assert fake.writes() == [] and "trip" in fake.store


def test_series_update_of_a_single_event_raises(tmp_path, monkeypatch):
    fake = setup_calendar(monkeypatch, tmp_path, events=[timed("lab", at(9), at(10))])
    with pytest.raises(ValueError, match="doesn't repeat"):
        calendar.update_event("lab", expected_etag='"1"', scope="series", title="x")
    assert fake.writes() == []


# 6. Conflicts and free time


def test_conflicts_keep_only_busy_overlapping_timed_events(tmp_path, monkeypatch):
    setup_calendar(
        monkeypatch,
        tmp_path,
        events=[
            timed("overlap", at(14, 30), at(15, 30)),
            timed("inside", at(15, 15), at(15, 45)),
            timed("before", at(13), at(15)),  # back-to-back
            timed("after", at(16), at(17)),  # back-to-back
            timed("free", at(15), at(16), transparency="transparent"),
            timed(
                "declined",
                at(15),
                at(16),
                attendees=[{"self": True, "responseStatus": "declined"}],
            ),
            timed("excluded", at(15), at(16)),
            timed("far", at(19), at(20)),
            {"id": "allday", "start": {"date": "2099-01-15"}, "end": {"date": "2099-01-16"}},
        ],
    )
    got = calendar.conflicts(at(15), at(16), exclude_id="excluded")
    assert [e["id"] for e in got] == ["overlap", "inside"]


def test_free_slots_merge_busy_blocks_within_bounds(tmp_path, monkeypatch):
    setup_calendar(
        monkeypatch,
        tmp_path,
        events=[
            timed("early", at(7), at(9)),  # starts before day_start
            timed("a", at(12), at(13, 30)),
            timed("b", at(13), at(14)),  # overlaps a
            timed("short-gap", at(14, 20), at(15)),  # leaves a 20 minute gap
            timed("free", at(16), at(18), transparency="transparent"),
        ],
    )
    assert calendar.free_slots(DAY, 30) == [(at(9), at(12)), (at(15), at(22))]
    assert calendar.free_slots(DAY, 20, day_start=time(10), day_end=time(16)) == [
        (at(10), at(12)),
        (at(14), at(14, 20)),
        (at(15), at(16)),
    ]
    assert calendar.free_slots(DAY, 600) == []


# 7. Event ids


def test_make_event_id_uses_base32hex():
    for change_id, salt in [(0, ""), (1, "abc"), (123456, "0123456789abcdefghijklmnopqrstuv")]:
        assert re.fullmatch(r"[0-9a-v]{5,1024}", calendar.make_event_id(change_id, salt))
    with pytest.raises(ValueError):
        calendar.make_event_id(1, "xyz")


def test_check_times_orders_the_repeated_fall_back_hour_by_instant():
    first = datetime(2027, 11, 7, 1, 30, tzinfo=TZ)  # PDT
    second = first.replace(fold=1)  # PST, one hour later
    calendar.check_times(first, second)
    for start, end in ((first, first), (second, second), (second, first)):
        with pytest.raises(ValueError):
            calendar.check_times(start, end)


def test_live_event_distinguishes_removed_from_unavailable(monkeypatch):
    service = FakeCalendar([timed("abc", at(9), at(10)), {"id": "gone", "status": "cancelled"}])
    monkeypatch.setattr(calendar, "_service", lambda: service)
    assert calendar.live_event("abc")["start"] == at(9).isoformat()
    assert calendar.live_event("gone") is None
    service.fail["get"] = [404, 410, 503]
    assert calendar.live_event("abc") is None
    assert calendar.live_event("abc") is None
    with pytest.raises(HttpError):
        calendar.live_event("abc")
