"""Daily local briefings. The durable notice key covers a crash before saving success."""

from datetime import datetime, time, timedelta
from itertools import combinations

from loguru import logger

from .. import agenda, automation
from ..config import TZ
from ..storage import connect_with

TRIGGERS = {"morning": time(8), "evening": time(18)}
SCHEMA = """
CREATE TABLE IF NOT EXISTS automation_schedules (
    name TEXT PRIMARY KEY,
    paused INTEGER NOT NULL DEFAULT 0,
    last_success TEXT,
    failed_slot TEXT,
    reason TEXT
);
"""


def _summary(items: list[dict]) -> str:
    return (
        ", ".join(
            f"{item.get('due_time') or item.get('start', '')[11:16]} {item['title']}".strip()
            for item in items
        )
        or "none"
    )


def _briefing(name: str, slot: datetime) -> str:
    morning = name == "morning"
    day = agenda.daily_briefing(1 if morning else 2, now=slot)
    today = [i for i in day["items"] if i["day"] == day["date"]]
    lines = [f"{name.capitalize()} briefing · {day['date']}"]
    if not day["calendar_available"]:
        lines.append("Calendar unavailable.")
    if morning:
        lines.append("Today: " + _summary(today))
        if day["overdue"]:
            lines.append("Overdue: " + _summary(day["overdue"]))
        if day["calendar_available"]:
            timed = [i for i in today if not i["all_day"]]
            overlaps = [
                f"{a['title']} and {b['title']}"
                for a, b in combinations(timed, 2)
                if datetime.fromisoformat(a["start"]) < datetime.fromisoformat(b["end"])
                and datetime.fromisoformat(b["start"]) < datetime.fromisoformat(a["end"])
            ]
            lines.append("Possible conflicts: " + (", ".join(overlaps) or "none"))
    else:
        unfinished = day["overdue"] + [i for i in today if i["source"] == "task"]
        tomorrow = [i for i in day["items"] if i["day"] != day["date"]]
        lines.extend(["Unfinished: " + _summary(unfinished), "Tomorrow: " + _summary(tomorrow)])
    return "\n".join(lines)


def schedules(now: datetime) -> list[dict]:
    with connect_with(SCHEMA) as conn:
        saved = {r["name"]: dict(r) for r in conn.execute("SELECT * FROM automation_schedules")}
    rows = []
    for name, trigger in TRIGGERS.items():
        row = saved.get(name, {"name": name, "paused": False})
        slot = datetime.combine(now.date(), trigger, TZ)
        # A late start should never deliver a morning briefing during the evening.
        expired = name == "morning" and now.time() >= TRIGGERS["evening"]
        attempted = row.get("failed_slot") or row.get("last_success")
        # Without the UTC offset: after a trip west, today's briefing isn't due a second time.
        if expired or (attempted and attempted[:19] >= slot.isoformat()[:19]):
            slot += timedelta(days=1)
        rows.append(dict(row, trigger=trigger.strftime("%H:%M"), next_run=slot))
    return rows


def _run(name: str, slot: datetime) -> None:
    from . import notices

    stamp = slot.isoformat()
    stage = "Building briefing"
    reason = None
    try:
        text = _briefing(name, slot)
        stage = "Queueing notice"
        notices.publish(f"briefing:{name}:{stamp}", text)
    except Exception as exc:
        reason = f"{stage} failed ({type(exc).__name__})"
        logger.warning("{} {}: {}", name, stamp, reason)
    with connect_with(SCHEMA) as conn:
        conn.execute(
            """INSERT INTO automation_schedules(name, last_success, failed_slot, reason)
               VALUES (?, ?, ?, ?) ON CONFLICT(name) DO UPDATE SET
               last_success=coalesce(excluded.last_success, last_success),
               failed_slot=excluded.failed_slot, reason=excluded.reason
               WHERE (last_success IS NULL OR last_success < ?)
                 AND (failed_slot IS NULL OR failed_slot <= ?)""",
            (name, None if reason else stamp, stamp if reason else None, reason, stamp, stamp),
        )


def tick(now: datetime | None = None) -> None:
    if not automation.enabled():
        return
    now = (now or datetime.now(TZ)).astimezone(TZ)
    for row in schedules(now):
        if not row["paused"] and row["next_run"] <= now:
            _run(row["name"], row["next_run"])


def change(name: str, action: str, slot: str = "") -> bool:
    if not automation.enabled() or name not in TRIGGERS:
        return False
    with connect_with(SCHEMA) as conn:
        if action in ("pause", "resume"):
            conn.execute(
                """INSERT INTO automation_schedules(name, paused) VALUES (?, ?)
                   ON CONFLICT(name) DO UPDATE SET paused=excluded.paused""",
                (name, action == "pause"),
            )
            return True
        failed = conn.execute(
            "SELECT failed_slot FROM automation_schedules WHERE name=? AND NOT paused",
            (name,),
        ).fetchone()
    if action != "retry" or not failed or failed["failed_slot"] != slot:
        return False
    _run(name, datetime.fromisoformat(failed["failed_slot"]))
    return True
