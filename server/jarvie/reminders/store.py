"""Schedules use UTC instants. The anchor preserves local wall time across snoozes, DST and
timezone changes."""

from collections.abc import Iterator
from contextlib import closing, contextmanager
from datetime import UTC, datetime, timedelta
from sqlite3 import Connection
from zoneinfo import ZoneInfo

from .. import autostart
from ..config import TZ
from ..storage import connect_with

SCHEMA = """
CREATE TABLE IF NOT EXISTS reminders (
 id INTEGER PRIMARY KEY, revision INTEGER NOT NULL DEFAULT 1, message TEXT NOT NULL,
 kind TEXT NOT NULL, timezone TEXT NOT NULL, anchor TEXT NOT NULL, next_due TEXT, repeat TEXT,
 status TEXT NOT NULL DEFAULT 'scheduled', error TEXT, occurrence_id INTEGER, delivered_at TEXT,
 source_type TEXT, source_id TEXT, offset_minutes INTEGER NOT NULL,
 source_checked_at TEXT, source_error TEXT
);
CREATE INDEX IF NOT EXISTS reminder_due ON reminders(next_due);
CREATE TABLE IF NOT EXISTS reminder_occurrences (
 id INTEGER PRIMARY KEY, reminder_id INTEGER NOT NULL REFERENCES reminders(id),
 revision INTEGER NOT NULL, due TEXT NOT NULL, attempts INTEGER NOT NULL DEFAULT 0,
 available TEXT NOT NULL, status TEXT NOT NULL, error TEXT, delivered_at TEXT,
 acknowledged_at TEXT, UNIQUE(reminder_id, revision)
);
"""


@contextmanager
def _transaction() -> Iterator[Connection]:
    with closing(connect_with(SCHEMA)) as conn, conn:
        conn.execute("BEGIN IMMEDIATE")
        yield conn


def instant(value: datetime | None) -> datetime:
    if value is None:
        return datetime.now(UTC)
    if not isinstance(value, datetime) or value.utcoffset() is None:
        raise ValueError("Use a time with a timezone")
    return value.astimezone(UTC)


def _message(value: str) -> str:
    if not isinstance(value, str) or not value.strip() or "\0" in value:
        raise ValueError("Enter a reminder message")
    return value.strip()


def _get(conn: Connection, reminder_id: int, revision: int | None = None) -> dict:
    row = conn.execute("SELECT * FROM reminders WHERE id=?", (reminder_id,)).fetchone()
    if not row or (revision is not None and row["revision"] != revision):
        raise ValueError("Reminder missing or changed. Refresh and try again.")
    return dict(row)


def list_reminders() -> list[dict]:
    with closing(connect_with(SCHEMA)) as conn:
        return [
            dict(r)
            for r in conn.execute("SELECT * FROM reminders ORDER BY next_due IS NULL,next_due,id")
        ]


def pending() -> bool:
    with closing(connect_with(SCHEMA)) as conn:
        return bool(
            conn.execute(
                "SELECT 1 FROM reminders WHERE next_due IS NOT NULL OR status='ringing' LIMIT 1"
            ).fetchone()
        )


def create(
    *,
    message: str,
    kind: str = "reminder",
    at: datetime | None = None,
    seconds: int | None = None,
    repeat: str | None = None,
    source_type: str | None = None,
    source_id: str | None = None,
    offset_minutes: int = 0,
    now: datetime | None = None,
) -> dict:
    current = instant(now)
    if kind not in ("timer", "alarm", "reminder") or repeat not in (None, "daily", "weekly"):
        raise ValueError("Invalid kind or repeat")
    if (
        type(offset_minutes) is not int
        or not -(2**63) <= offset_minutes < 2**63
        or source_type not in (None, "task", "event")
    ):
        raise ValueError("Invalid source or offset")
    if source_type:
        if not isinstance(source_id, str) or not source_id.strip() or repeat or kind == "timer":
            raise ValueError("Expected a linked one-time alert")
    elif source_id is not None or offset_minutes:
        raise ValueError("Missing source")
    if kind == "timer":
        if type(seconds) is not int or seconds <= 0 or at is not None or repeat:
            raise ValueError("Timers need a positive duration only")
        try:
            due = current + timedelta(seconds=seconds)
        except OverflowError as exc:
            raise ValueError("Timer too long") from exc
    else:
        if at is None or seconds is not None or instant(at) <= current:
            raise ValueError("Choose a future time")
        due = instant(at)
    with _transaction() as conn:
        cur = conn.execute(
            """INSERT INTO reminders(message,kind,timezone,anchor,next_due,repeat,source_type,
                source_id,offset_minutes,source_checked_at)
            VALUES(?,?,?,?,?,?,?,?,?,?)""",
            (
                _message(message),
                kind,
                TZ.key,
                due.isoformat(),
                due.isoformat(),
                repeat,
                source_type,
                source_id,
                offset_minutes,
                current.isoformat() if source_type else None,
            ),
        )
        assert cur.lastrowid is not None
        row = _get(conn, cur.lastrowid)
    autostart.ensure_worker()
    return row


def _next(row: dict, now: datetime) -> str | None:
    if not row["repeat"]:
        return None
    zone = ZoneInfo(row["timezone"])
    anchor = datetime.fromisoformat(row["anchor"]).astimezone(zone)
    days = 7 if row["repeat"] == "weekly" else 1
    elapsed = (now.astimezone(zone).date() - anchor.date()).days
    candidate = anchor + timedelta(days=max(0, elapsed // days) * days)
    if candidate.astimezone(UTC) <= now:
        candidate += timedelta(days=days)
    return candidate.astimezone(UTC).isoformat()


def _follow_timezone(conn: Connection, now: datetime) -> None:
    """Keep repeating alerts at the same clock time after the Mac changes timezone."""
    key = TZ.key
    # A delivery in progress finishes on its old schedule and is moved on the next check.
    rows = conn.execute(
        """SELECT * FROM reminders r WHERE repeat IS NOT NULL AND next_due IS NOT NULL
        AND timezone<>? AND NOT EXISTS (
            SELECT 1 FROM reminder_occurrences o WHERE o.reminder_id=r.id
            AND o.revision=r.revision AND o.status IN ('leased','retry'))""",
        (key,),
    ).fetchall()
    for r in rows:
        old, new = ZoneInfo(r["timezone"]), ZoneInfo(key)
        anchor = datetime.fromisoformat(r["anchor"]).astimezone(old)
        due = datetime.fromisoformat(r["next_due"])
        row = {
            **dict(r),
            "timezone": key,
            "anchor": anchor.replace(tzinfo=new).astimezone(UTC).isoformat(),
        }
        # A snoozed alert is due after a duration, not at a clock time, so it stays put.
        if due.astimezone(old).time() == anchor.time():
            moved = due.astimezone(old).replace(tzinfo=new).astimezone(UTC)
            # Going east can put today's time in the past. Skip it rather than ring late.
            row["next_due"] = _next(row, now) if moved <= now < due else moved.isoformat()
        conn.execute(
            "UPDATE reminders SET timezone=:timezone,anchor=:anchor,next_due=:next_due WHERE id=:id",
            row,
        )


def _change(
    reminder_id: int,
    revision: int,
    action: str,
    *,
    message: str | None = None,
    at: datetime | None = None,
    minutes: int | None = None,
    error: str | None = None,
    now: datetime | None = None,
) -> dict:
    current = instant(now)
    if any(type(value) is not int or not 0 < value < 2**63 for value in (reminder_id, revision)):
        raise ValueError("Expected reminder id and revision")
    with _transaction() as conn:
        row = _get(conn, reminder_id, revision)
        if row["status"] == "cancelled":
            raise ValueError("Reminder cancelled")
        due = row["next_due"]
        anchor = row["anchor"]
        zone = row["timezone"]
        status = "scheduled"
        if action == "sync":
            if not row["source_type"]:
                raise ValueError("No linked source")
            conn.execute(
                "UPDATE reminders SET source_checked_at=?,source_error=? WHERE id=?",
                (current.isoformat(), error, reminder_id),
            )
            if error or (at is not None and instant(at).isoformat() == anchor):
                return _get(conn, reminder_id)
            if at is None:
                status, due = "cancelled", None
            else:
                anchor = due = instant(at).isoformat()
        elif action == "cancel":
            status, due = "cancelled", None
        elif action == "dismiss":
            if row["status"] == "dismissed":
                raise ValueError("Already dismissed")
            if due and row["status"] == "scheduled":
                due = _next(row, max(current, datetime.fromisoformat(due)))
            if not due:
                status = "dismissed"
        elif action == "snooze":
            if row["status"] == "dismissed" or type(minutes) is not int or minutes <= 0:
                raise ValueError("Expected positive snooze minutes on an active alert")
            try:
                due = (current + timedelta(minutes=minutes)).isoformat()
            except OverflowError as exc:
                raise ValueError("Snooze too long") from exc
        else:
            if at is not None:
                if row["source_type"] or instant(at) <= current:
                    raise ValueError("Choose a future time for an unlinked alert")
                anchor = due = instant(at).isoformat()
                zone = TZ.key
            elif message is None or not due:
                raise ValueError("Provide a message or new time for an active reminder")
        if action in ("dismiss", "snooze") and row["delivered_at"]:
            conn.execute(
                "UPDATE reminder_occurrences SET acknowledged_at=? WHERE id=?",
                (current.isoformat(), row["occurrence_id"]),
            )
        conn.execute(
            """UPDATE reminder_occurrences SET status='superseded'
            WHERE reminder_id=? AND revision=? AND status IN ('leased','retry')""",
            (reminder_id, revision),
        )
        conn.execute(
            """UPDATE reminders SET revision=revision+1,message=?,anchor=?,timezone=?,next_due=?,status=?,
            error=NULL,delivered_at=NULL,occurrence_id=NULL WHERE id=?""",
            (
                row["message"] if message is None else _message(message),
                anchor,
                zone,
                due,
                status,
                reminder_id,
            ),
        )
        result = _get(conn, reminder_id)
    if due:
        autostart.ensure_worker()
    return result


def edit(
    reminder_id: int,
    revision: int,
    *,
    message: str | None = None,
    at: datetime | None = None,
    now: datetime | None = None,
) -> dict:
    return _change(reminder_id, revision, "edit", message=message, at=at, now=now)


def cancel(reminder_id: int, revision: int) -> dict:
    return _change(reminder_id, revision, "cancel")


def dismiss(reminder_id: int, revision: int) -> dict:
    return _change(reminder_id, revision, "dismiss")


def snooze(reminder_id: int, revision: int, minutes: int, *, now: datetime | None = None) -> dict:
    return _change(reminder_id, revision, "snooze", minutes=minutes, now=now)


def sync_source(
    reminder_id: int,
    revision: int,
    *,
    at: datetime | None,
    error: str | None = None,
    now: datetime | None = None,
) -> dict:
    return _change(reminder_id, revision, "sync", at=at, error=error, now=now)


MAX_ATTEMPTS = 3
LEASE_SECONDS = 30


def claim(now: datetime, *, include_links: bool = True) -> dict | None:
    """Reuse the occurrence on lease expiry. Its attempt number fences stale completions."""
    now = instant(now)
    with _transaction() as conn:
        _follow_timezone(conn, now)
        row = conn.execute(
            """SELECT r.*
            FROM reminders r LEFT JOIN reminder_occurrences o
            ON o.reminder_id=r.id AND o.revision=r.revision
            WHERE (? OR r.source_type IS NULL) AND r.next_due<=? AND (o.available IS NULL OR o.available<=?)
            ORDER BY r.next_due,r.id LIMIT 1""",
            (include_links, now.isoformat(), now.isoformat()),
        ).fetchone()
        if not row:
            return None
        lease = (now + timedelta(seconds=LEASE_SECONDS)).isoformat()
        occurrence = conn.execute(
            """INSERT INTO reminder_occurrences(reminder_id,revision,due,attempts,available,status)
            VALUES(?,?,?,1,?,'leased') ON CONFLICT(reminder_id,revision) DO UPDATE SET
            attempts=attempts+1,available=excluded.available,status='leased' RETURNING id,attempts""",
            (row["id"], row["revision"], row["next_due"], lease),
        ).fetchone()
        return {**row, "occurrence_id": occurrence["id"], "attempts": occurrence["attempts"]}


def valid_claim(row: dict, now: datetime) -> bool:
    with closing(connect_with(SCHEMA)) as conn:
        return bool(
            conn.execute(
                """SELECT 1 FROM reminder_occurrences WHERE id=? AND attempts=?
                AND status='leased' AND available>?""",
                (row["occurrence_id"], row["attempts"], instant(now).isoformat()),
            ).fetchone()
        )


def finish(
    row: dict,
    now: datetime,
    error: str | None = None,
    *,
    warning: str | None = None,
    ringing: bool = False,
) -> bool:
    now = instant(now)
    retry = bool(error and row["attempts"] < MAX_ATTEMPTS)
    status = "retry" if retry else "failed" if error else "delivered"
    delivered = None if error else now.isoformat()
    with _transaction() as conn:
        updated = conn.execute(
            """UPDATE reminder_occurrences SET status=?,delivered_at=?,error=?,available=?
            WHERE id=? AND attempts=? AND status='leased' AND available>?""",
            (
                status,
                delivered,
                error or warning,
                (now + timedelta(seconds=5 * row["attempts"] if retry else 2)).isoformat(),
                row["occurrence_id"],
                row["attempts"],
                now.isoformat(),
            ),
        )
        if not updated.rowcount:
            return False
        if retry:
            conn.execute("UPDATE reminders SET error=? WHERE id=?", (error, row["id"]))
        else:
            if not error and ringing:
                status = "ringing"
            conn.execute(
                """UPDATE reminders SET status=?,revision=revision+1,occurrence_id=?,
                delivered_at=?,error=?,next_due=? WHERE id=?""",
                (
                    status,
                    row["occurrence_id"],
                    delivered,
                    error or warning,
                    _next(row, now),
                    row["id"],
                ),
            )
        return True


def audio_failed(reminder_id: int, occurrence_id: int) -> None:
    with _transaction() as conn:
        conn.execute(
            """UPDATE reminders SET status='failed',error='Alarm playback failed',revision=revision+1
            WHERE id=? AND occurrence_id=? AND status='ringing'""",
            (reminder_id, occurrence_id),
        )


def alarm_updates(
    now: datetime, active: set[int], *, include_links: bool
) -> tuple[set[int], dict[int, int]]:
    """Claim each short sound pulse once, even if two workers are running."""
    with _transaction() as conn:
        ringing = {r[0] for r in conn.execute("SELECT id FROM reminders WHERE status='ringing'")}
        play = {}
        if ringing:
            rows = conn.execute(
                """UPDATE reminder_occurrences SET available=?
                WHERE available<=? AND id IN (
                    SELECT occurrence_id FROM reminders WHERE status='ringing'
                    AND (? OR source_type IS NULL)
                ) RETURNING reminder_id,id""",
                ((now + timedelta(seconds=2)).isoformat(), now.isoformat(), include_links),
            )
            play = {row[0]: row[1] for row in rows}
        return active - ringing, play
