from datetime import datetime, timezone
from threading import Lock

from google.auth.transport.requests import Request
from google.oauth2.credentials import Credentials
from google_auth_oauthlib.flow import InstalledAppFlow
from googleapiclient.discovery import build

from .config import GOOGLE_CREDENTIALS, GOOGLE_TOKEN

SCOPES = ["https://www.googleapis.com/auth/calendar.readonly"]

_service_cache = None
_request_lock = Lock()


def _service(*, interactive: bool = True):
    global _service_cache
    if _service_cache is not None:
        return _service_cache
    creds = None
    if GOOGLE_TOKEN.exists():
        creds = Credentials.from_authorized_user_file(str(GOOGLE_TOKEN), SCOPES)
    if not creds or not creds.valid:
        if creds and creds.expired and creds.refresh_token:
            creds.refresh(Request())
        elif interactive:
            flow = InstalledAppFlow.from_client_secrets_file(str(GOOGLE_CREDENTIALS), SCOPES)
            creds = flow.run_local_server(port=0)
        else:
            raise RuntimeError("Calendar authorization is required")
        GOOGLE_TOKEN.write_text(creds.to_json())
    _service_cache = build("calendar", "v3", credentials=creds, cache_discovery=False)
    return _service_cache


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

    out = []
    for e in events:
        start_val = e["start"].get("dateTime") or e["start"].get("date")
        item = {
            "title": e.get("summary", "(no title)"),
            "start": start_val,
            "end": e["end"].get("dateTime") or e["end"].get("date"),
            "location": e.get("location"),
            "all_day": "dateTime" not in e["start"],
        }
        if references:
            item.update(id=e.get("id"), href=e.get("htmlLink"))
        out.append(item)
    return out


def between(start: datetime, end: datetime) -> list[dict]:
    with _request_lock:
        return _between(_service(), start, end)


def agenda_events(start: datetime, end: datetime) -> list[dict]:
    """Read events for a briefing without starting an OAuth browser flow."""
    with _request_lock:
        return _between(_service(interactive=False), start, end, references=True)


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

    out = []
    for e in events:
        start = e["start"].get("dateTime") or e["start"].get("date")
        out.append(
            {
                "title": e.get("summary", "(no title)"),
                "start": start,
                "end": e["end"].get("dateTime") or e["end"].get("date"),
                "location": e.get("location"),
                "description": e.get("description"),
                "all_day": "dateTime" not in e["start"],
            }
        )
    return out


if __name__ == "__main__":
    for ev in upcoming():
        print(ev)
