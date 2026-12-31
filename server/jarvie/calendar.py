"""Google Calendar reads and writes for the primary calendar.

Reads need any calendar token. Writes need the calendar.events scope: every write checks it
first and raises CalendarNotAuthorized before any network call. Writes never send attendees
and always pass sendUpdates="none", so nobody is ever invited or emailed. Event titles and
descriptions are never logged, only ids.
"""

import argparse
import json
import logging
import re
from datetime import date, datetime, time, timedelta, timezone
from threading import Lock

from google.auth.transport.requests import Request
from google.oauth2.credentials import Credentials
from google_auth_oauthlib.flow import InstalledAppFlow
from googleapiclient.discovery import build
from googleapiclient.errors import HttpError

from .config import GOOGLE_CREDENTIALS, GOOGLE_TOKEN, TZ
from .tasks.recurrence import parse_rule, to_rrule

log = logging.getLogger(__name__)

SCOPES = ["https://www.googleapis.com/auth/calendar.events"]
AUTHORIZE_COMMAND = "cd server && uv run python -m jarvie.calendar --authorize"

_service_cache = None
_request_lock = Lock()
_GONE = (404, 410)


class CalendarError(Exception):
    """Base for calendar errors. Messages carry ids, never event text."""


class CalendarNotAuthorized(CalendarError):
    def __init__(self) -> None:
        super().__init__(f"calendar writing isn't authorized yet; run: {AUTHORIZE_COMMAND}")


class CalendarConflict(CalendarError):
    """The event changed since its etag was read."""


def _load_credentials() -> Credentials:
    # No scopes argument: creds.scopes then comes from the token file, so has_scopes reports
    # what was granted and a refresh asks only for those scopes.
    return Credentials.from_authorized_user_file(str(GOOGLE_TOKEN))


def _save_credentials(creds: Credentials) -> None:
    # to_json() writes the requested scopes; google-auth keeps the server's grant separately in
    # granted_scopes, which can be narrower (a user may untick a scope), so save the grant.
    data = json.loads(creds.to_json())
    granted = creds.granted_scopes
    if granted:
        data["scopes"] = granted.split() if isinstance(granted, str) else list(granted)
    GOOGLE_TOKEN.write_text(json.dumps(data))


def _service():
    global _service_cache
    if _service_cache is not None:
        return _service_cache
    creds = _load_credentials() if GOOGLE_TOKEN.exists() else None
    if not creds or not creds.valid:
        if not (creds and creds.expired and creds.refresh_token):
            raise RuntimeError(f"Calendar authorization is required; run: {AUTHORIZE_COMMAND}")
        creds.refresh(Request())
        _save_credentials(creds)
    _service_cache = build("calendar", "v3", credentials=creds, cache_discovery=False)
    return _service_cache


def can_write() -> bool:
    """True when the token file grants the events scope. Reads the file only: no network."""
    try:
        return _load_credentials().has_scopes(SCOPES)
    except Exception:  # missing, unreadable or malformed token
        return False


def _require_write() -> None:
    if not can_write():
        raise CalendarNotAuthorized()


def authorize() -> None:
    """Run the browser consent flow for the events scope and save the token.

    A running bot or dashboard keeps its cached service, so restart it afterwards.
    """
    global _service_cache
    flow = InstalledAppFlow.from_client_secrets_file(str(GOOGLE_CREDENTIALS), SCOPES)
    creds = flow.run_local_server(port=0)
    assert isinstance(creds, Credentials)  # installed-app client secrets give user credentials
    _save_credentials(creds)
    _service_cache = None


def _item(e: dict, *, references: bool = False) -> dict:
    item = {
        "title": e.get("summary", "(no title)"),
        "start": e["start"].get("dateTime") or e["start"].get("date"),
        "end": e["end"].get("dateTime") or e["end"].get("date"),
        "location": e.get("location"),
        "all_day": "dateTime" not in e["start"],
    }
    if references:
        item.update(
            id=e.get("id"),
            href=e.get("htmlLink"),
            etag=e.get("etag"),
            recurring_event_id=e.get("recurringEventId"),
            free=e.get("transparency") == "transparent",
            declined=any(
                a.get("self") and a.get("responseStatus") == "declined"
                for a in e.get("attendees", [])
            ),
        )
    return item


def _full_item(e: dict) -> dict:
    return {
        **_item(e, references=True),
        "description": e.get("description"),
        "recurrence": e.get("recurrence"),
    }


def _between(service, start: datetime, end: datetime, *, references: bool = False) -> list[dict]:
    request = service.events().list(
        calendarId="primary",
        timeMin=start.isoformat(),
        timeMax=end.isoformat(),
        singleEvents=True,
        orderBy="startTime",
        maxResults=50,
    )
    events = []
    while request is not None:
        page = request.execute()
        events.extend(page.get("items", []))
        request = service.events().list_next(request, page) if page.get("nextPageToken") else None
    return [_item(e, references=references) for e in events]


def between(start: datetime, end: datetime) -> list[dict]:
    with _request_lock:
        return _between(_service(), start, end)


def agenda_events(start: datetime, end: datetime) -> list[dict]:
    """Events with ids, links, etags and busy flags; never starts an OAuth browser flow."""
    with _request_lock:
        return _between(_service(), start, end, references=True)


def _get(service, event_id: str) -> dict:
    return service.events().get(calendarId="primary", eventId=event_id).execute(num_retries=2)


def get_event(event_id: str) -> dict:
    """One event in the agenda_events shape plus description and recurrence."""
    with _request_lock:
        return _full_item(_get(_service(), event_id))


def _status(error: HttpError) -> int:
    return error.resp.status


_SCOPE_REASONS = (b"insufficientPermissions", b"ACCESS_TOKEN_SCOPE_INSUFFICIENT")


def _execute_write(request) -> dict:
    """Execute an insert, patch or delete; a 403 for a missing scope is CalendarNotAuthorized.

    can_write() trusts the token file, but a refresh can return a narrower grant than it lists.
    """
    try:
        return request.execute(num_retries=2)
    except HttpError as error:
        if _status(error) == 403 and any(r in (error.content or b"") for r in _SCOPE_REASONS):
            raise CalendarNotAuthorized() from error
        raise


def check_times(start: datetime, end: datetime) -> None:
    """Raise ValueError unless start and end are timezone-aware datetimes with end after start."""
    for value in (start, end):
        if not isinstance(value, datetime):
            raise ValueError("all-day event writes aren't supported; give timed datetimes")
        if value.utcoffset() is None:
            raise ValueError("start and end must be timezone-aware")
    # as instants: two datetimes in one zone compare by wall clock, which ignores fold
    if end.astimezone(timezone.utc) <= start.astimezone(timezone.utc):
        raise ValueError("end must be after start")


def _timed(moment: datetime) -> dict:
    # Google needs the zone name, not just the offset, to expand recurring events.
    return {"dateTime": moment.astimezone(TZ).isoformat(), "timeZone": TZ.key}


def make_event_id(change_id: int, salt: str) -> str:
    """A client event id in Google's base32hex alphabet (0-9, a-v), 5 to 1024 characters."""
    event_id = f"jarvie{change_id}{salt}"
    if not re.fullmatch(r"[0-9a-v]{5,1024}", event_id):
        raise ValueError("event id must use only 0-9 and a-v")
    return event_id


def create_event(
    *,
    event_id: str,
    title: str,
    start: datetime,
    end: datetime,
    location: str | None = None,
    description: str | None = None,
    recurrence: dict | None = None,
) -> dict:
    """Insert an event with a client id; a retry of an already saved insert returns the event."""
    check_times(start, end)
    rrule = None if recurrence is None else to_rrule(parse_rule(recurrence))
    _require_write()
    body = {"id": event_id, "summary": title, "start": _timed(start), "end": _timed(end)}
    if location is not None:
        body["location"] = location
    if description is not None:
        body["description"] = description
    if rrule is not None:
        body["recurrence"] = ["RRULE:" + rrule]
    with _request_lock:
        service = _service()
        try:
            e = _execute_write(
                service.events().insert(calendarId="primary", body=body, sendUpdates="none")
            )
        except HttpError as error:
            if _status(error) != 409:
                raise
            # An earlier attempt timed out after Google saved the event.
            e = _get(service, event_id)
    log.info("calendar event %s created", event_id)
    return _full_item(e)


def _locate(service, event_id: str, scope: str) -> tuple[dict, dict]:
    """The selected event and the resource a write changes: the event itself or its series."""
    e = _get(service, event_id)
    if scope == "instance":
        return e, e
    if scope != "series":
        raise ValueError("scope must be 'instance' or 'series'")
    if not e.get("recurringEventId"):
        raise ValueError(f"event {event_id} doesn't repeat")
    return e, _get(service, e["recurringEventId"])


def _check(target: dict, expected_etag: str) -> None:
    """The etag belongs to the resource being changed, so a series checks its master's."""
    if target.get("etag") != expected_etag:
        raise CalendarConflict(f"event {target.get('id')} changed since it was read")
    if "dateTime" not in target["start"]:
        raise ValueError(f"event {target.get('id')} is all-day; all-day writes aren't supported")


def series_times(
    occurrence: dict, master: dict, start: datetime | None, end: datetime | None
) -> tuple[datetime, datetime]:
    """The master's new times for a time change made on one occurrence.

    A side the caller didn't give comes from the master, never from the occurrence, which may
    have been moved on its own; the occurrence only anchors the same-day check. The master keeps
    its own date, so earlier occurrences stay; only the wall-clock times move.
    """
    occ_start, occ_end = (_local(occurrence[k]) for k in ("start", "end"))
    master_start, master_end = (_local(master[k]) for k in ("start", "end"))
    for given, current in ((start, occ_start), (end, occ_end)):
        if given is None:
            continue
        if given.utcoffset() is None:
            raise ValueError("start and end must be timezone-aware")
        if given.astimezone(TZ).date() != current.date():
            raise ValueError("a whole series can't move to another day; change its times only")
    anchor = master_start.date()
    if start is None:
        new_start = master_start
    else:
        new_start = datetime.combine(anchor, start.astimezone(TZ).time(), TZ)
    if end is None:
        new_end = new_start + (master_end - master_start)
    else:
        local_end = end.astimezone(TZ)
        end_day = anchor + (local_end.date() - occ_start.date())
        new_end = datetime.combine(end_day, local_end.time(), TZ)
    check_times(new_start, new_end)
    return new_start, new_end


def _local(value: str) -> datetime:
    return datetime.fromisoformat(value).astimezone(TZ)


def update_event(
    event_id: str,
    *,
    expected_etag: str,
    scope: str = "instance",
    title: str | None = None,
    start: datetime | None = None,
    end: datetime | None = None,
    location: str | None = None,
    description: str | None = None,
) -> dict:
    """Patch only the given fields. A changed etag raises CalendarConflict and changes nothing."""
    if all(v is None for v in (title, start, end, location, description)):
        raise ValueError("nothing to update")
    if start is not None and end is not None:
        check_times(start, end)
    _require_write()
    with _request_lock:
        service = _service()
        # shortcut: check-then-patch, not If-Match; send the etag as an If-Match header if two
        # writers ever edit the same event concurrently
        e, target = _locate(service, event_id, scope)
        _check(target, expected_etag)
        body: dict = {}
        if title is not None:
            body["summary"] = title
        if location is not None:
            body["location"] = location
        if description is not None:
            body["description"] = description
        if start is not None or end is not None:
            if scope == "series":
                new_start, new_end = series_times(_item(e), _item(target), start, end)
            else:
                new_start, new_end = new_times(_item(e), start, end)
            body["start"], body["end"] = _timed(new_start), _timed(new_end)
        patched = _execute_write(
            service.events().patch(
                calendarId="primary", eventId=target["id"], body=body, sendUpdates="none"
            )
        )
    log.info("calendar event %s updated (scope=%s)", target["id"], scope)
    return _full_item(patched)


def new_times(
    item: dict, start: datetime | None, end: datetime | None
) -> tuple[datetime, datetime]:
    """A timed event's times after a move; a missing side keeps the event's current value."""
    if item["all_day"]:
        raise ValueError("all-day event writes aren't supported")
    new_start = start or datetime.fromisoformat(item["start"])
    new_end = end or datetime.fromisoformat(item["end"])
    check_times(new_start, new_end)
    return new_start, new_end


def _get_live(service, event_id: str) -> dict | None:
    """The event, or None when it is deleted (404 or 410) or cancelled."""
    try:
        e = _get(service, event_id)
    except HttpError as error:
        if _status(error) in _GONE:
            return None
        raise
    return None if e.get("status") == "cancelled" else e


def live_event(event_id: str) -> dict | None:
    """Look up a linked occurrence, distinguishing deletion from a failed request."""
    with _request_lock:
        event = _get_live(_service(), event_id)
        return _full_item(event) if event is not None else None


def delete_event(event_id: str, *, expected_etag: str, scope: str = "instance") -> None:
    """Delete after an etag check. The resource being deleted counts as deleted if it's gone.

    For a series that resource is the master; a gone occurrence raises ValueError, because it
    says nothing about whether the series still exists.
    """
    _require_write()
    if scope not in ("instance", "series"):
        raise ValueError("scope must be 'instance' or 'series'")
    with _request_lock:
        service = _service()
        target = _get_live(service, event_id)
        if scope == "series":
            if target is None:
                raise ValueError(
                    "that occurrence is gone; delete the series from another occurrence"
                )
            if not target.get("recurringEventId"):
                raise ValueError(f"event {event_id} doesn't repeat")
            target = _get_live(service, target["recurringEventId"])
        if target is None:
            return
        _check(target, expected_etag)
        try:
            _execute_write(
                service.events().delete(
                    calendarId="primary", eventId=target["id"], sendUpdates="none"
                )
            )
        except HttpError as error:
            if _status(error) not in _GONE:
                raise
    log.info("calendar event %s deleted (scope=%s)", target["id"], scope)


def _span(item: dict) -> tuple[datetime, datetime]:
    return datetime.fromisoformat(item["start"]), datetime.fromisoformat(item["end"])


def conflicts(start: datetime, end: datetime, *, exclude_id: str | None = None) -> list[dict]:
    """Busy timed events overlapping [start, end): not all-day, free, declined or excluded."""
    out = []
    for item in agenda_events(start, end):
        if item["all_day"] or item["free"] or item["declined"] or item["id"] == exclude_id:
            continue
        event_start, event_end = _span(item)
        if event_start < end and event_end > start:
            out.append(item)
    return out


def free_slots(
    day: date, minutes: int, *, day_start: time = time(8), day_end: time = time(22)
) -> list[tuple[datetime, datetime]]:
    """Gaps of at least `minutes` between day_start and day_end that no busy event covers."""
    lo = datetime.combine(day, day_start, TZ)
    hi = datetime.combine(day, day_end, TZ)
    slots, cursor = [], lo
    for event_start, event_end in sorted(_span(item) for item in conflicts(lo, hi)):
        if event_start - cursor >= timedelta(minutes=minutes):
            slots.append((cursor, event_start))
        cursor = max(cursor, event_end)
    if hi - cursor >= timedelta(minutes=minutes):
        slots.append((cursor, hi))
    return slots


def upcoming(limit: int = 10) -> list[dict]:
    events = (
        _service()
        .events()
        .list(
            calendarId="primary",
            timeMin=datetime.now(timezone.utc).isoformat(),
            maxResults=limit,
            singleEvents=True,
            orderBy="startTime",
        )
        .execute()
        .get("items", [])
    )
    return [{**_item(e), "description": e.get("description")} for e in events]


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(prog="python -m jarvie.calendar")
    parser.add_argument(
        "--authorize", action="store_true", help="grant calendar write access in a browser"
    )
    if parser.parse_args(argv).authorize:
        authorize()
        print(f"can write: {can_write()}")
        return
    for ev in upcoming():
        print(ev)


if __name__ == "__main__":
    main()
