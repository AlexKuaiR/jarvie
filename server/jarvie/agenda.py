"""Shared daily briefing for the voice client and local dashboard."""

from datetime import date, datetime, time, timedelta
from urllib.parse import urlsplit

from loguru import logger

from . import calendar, deadlines, jobs
from .career import postings
from .config import TZ


def _calendar_item(event: dict, today: date) -> dict:
    start, end = event["start"], event["end"]
    if not event["all_day"]:
        start = datetime.fromisoformat(start).astimezone(TZ).isoformat()
        end = datetime.fromisoformat(end).astimezone(TZ).isoformat()
    href = event.get("href") or ""
    link = urlsplit(href)
    return {
        "source": "calendar",
        "id": event.get("id"),
        "title": event["title"],
        "location": event.get("location"),
        "day": max(today.isoformat(), start[:10]),
        "start": start,
        "end": end,
        "all_day": event["all_day"],
        "href": href if link.scheme == "https" and link.netloc == "calendar.google.com" else None,
    }


def daily_briefing(days: int = 1, *, now: datetime | None = None) -> dict:
    """Read today's agenda and recent job outcomes, with up to a week of agenda items."""
    if not 1 <= days <= 7:
        raise ValueError("days must be between 1 and 7")
    now = (now or datetime.now(TZ)).astimezone(TZ)
    today = now.date()
    last_day = today + timedelta(days=days - 1)
    personal = deadlines.upcoming(days=days - 1, now=now)
    applications = postings.reminder_deadlines(today, last_day)
    items = [
        {
            **item,
            "source": "deadline",
            "title": item["name"],
            "day": item["date"],
            "all_day": True,
        }
        for item in personal
    ] + [
        {
            "source": "application",
            "id": item["id"],
            "title": f"{item['title']} at {item['company']}",
            "day": item["deadline"],
            "all_day": True,
            "href": f"/postings/{item['id']}",
        }
        for item in applications
    ]
    start = datetime.combine(today, time.min, tzinfo=TZ)
    end = datetime.combine(today + timedelta(days=days), time.min, tzinfo=TZ)
    try:
        items.extend([_calendar_item(event, today) for event in calendar.agenda_events(start, end)])
        calendar_available = True
    except Exception as exc:
        logger.warning("Agenda calendar unavailable: {}", type(exc).__name__)
        calendar_available = False

    items.sort(key=lambda item: (item["day"], not item["all_day"], item.get("start", "")))
    recent_jobs = [
        {
            "id": job["id"],
            "kind": job["kind"],
            "status": job["status"],
            "interruption_reason": jobs.interruption_reason(job),
            "summary": (job["result"] or {}).get("summary"),
            "href": f"/jobs?job_id={job['id']}#job-{job['id']}",
        }
        for job in jobs.for_briefing()
    ]
    return {
        "date": today.isoformat(),
        "days": days,
        "items": items,
        "overdue": deadlines.overdue(now=now),
        "jobs": recent_jobs,
        "calendar_available": calendar_available,
    }
