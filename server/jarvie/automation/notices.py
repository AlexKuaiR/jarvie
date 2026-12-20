"""Local automation outbox. The worker observes changes and the connected bot claims speech."""

from dataclasses import dataclass
from datetime import datetime
from sqlite3 import Connection

from .. import jobs
from ..config import TZ
from ..interruptions import notice_route
from ..storage import connect_with
from ..tasks.store import TASKS_SCHEMA

_SCHEMA = """
CREATE TABLE IF NOT EXISTS automation_notices (
    key TEXT PRIMARY KEY, text TEXT NOT NULL, status TEXT NOT NULL,
    reason TEXT NOT NULL, created_at TEXT NOT NULL, urgent INTEGER NOT NULL
);
CREATE TABLE IF NOT EXISTS automation_jobs (id INTEGER PRIMARY KEY);
CREATE TABLE IF NOT EXISTS automation_deadlines (
    id INTEGER PRIMARY KEY, revision INTEGER NOT NULL, due_date TEXT, due_time TEXT
);
"""


# A title edit can replace tasks.updated_at before the worker observes a deadline change.
_DEADLINE_CHANGES = """
CREATE TABLE IF NOT EXISTS automation_deadline_changes (
    id INTEGER PRIMARY KEY, changed_at TEXT NOT NULL
);
CREATE TRIGGER IF NOT EXISTS automation_track_deadline
AFTER UPDATE OF due_date, due_time ON tasks
WHEN NEW.due_date IS NOT OLD.due_date OR NEW.due_time IS NOT OLD.due_time
BEGIN
    INSERT OR REPLACE INTO automation_deadline_changes VALUES (NEW.id, NEW.updated_at);
END;
"""


def _enqueue(conn: Connection, key: str, text: str, now: datetime, urgent: bool = False) -> None:
    status, reason = notice_route(now, urgent=urgent)
    conn.execute(
        """INSERT INTO automation_notices VALUES (?, ?, ?, ?, ?, ?)
           ON CONFLICT(key) DO NOTHING""",
        (key, text, status, reason, now.isoformat(), urgent),
    )


def publish(key: str, text: str) -> None:
    """Persist a briefing once. Storage errors propagate to the publisher."""
    with connect_with(_SCHEMA) as conn:
        _enqueue(conn, f"brief:{key}", text, datetime.now(TZ))


def recent() -> list[dict]:
    with connect_with(_SCHEMA) as conn:
        return [
            dict(row)
            for row in conn.execute(
                """SELECT text, status, reason, created_at FROM automation_notices
               ORDER BY rowid DESC LIMIT 50"""
            )
        ]


def tick(*, now: datetime | None = None) -> None:
    """Baseline existing finishes and each task's first observed deadline without speaking."""
    from . import enabled

    if not enabled():
        return
    now = now or datetime.now(TZ)
    with connect_with(_SCHEMA + jobs.JOBS_SCHEMA + TASKS_SCHEMA + _DEADLINE_CHANGES) as conn:
        conn.execute("BEGIN IMMEDIATE")
        # Job IDs start at one. Keep a baseline marker even for an empty queue.
        first = conn.execute("INSERT OR IGNORE INTO automation_jobs VALUES (0)").rowcount
        for job in conn.execute(
            """SELECT id, kind, status, finished_at FROM jobs WHERE status IN ('done','failed')
               AND id NOT IN (SELECT id FROM automation_jobs) ORDER BY id"""
        ).fetchall():
            conn.execute("INSERT INTO automation_jobs VALUES (?)", (job["id"],))
            if not first:
                label = "job search" if job["kind"] == "discover_postings" else "background job"
                outcome = "finished" if job["status"] == "done" else "failed"
                finished = datetime.fromisoformat(job["finished_at"]) if job["finished_at"] else now
                _enqueue(
                    conn, f"job:{job['id']}", f"Your {label} #{job['id']} {outcome}.", finished
                )

        for task in conn.execute(
            """SELECT t.id, t.revision, t.priority, t.due_date, t.due_time,
                      coalesce(c.changed_at, t.updated_at) AS changed_at
               FROM tasks t JOIN automation_deadlines d ON t.id=d.id
               LEFT JOIN automation_deadline_changes c ON c.id=t.id
               WHERE t.revision != d.revision AND t.status='open'
               AND (t.due_date IS NOT d.due_date OR t.due_time IS NOT d.due_time)"""
        ):
            due = task["due_date"] or "removed"
            if task["due_time"]:
                due += " at " + task["due_time"]
            _enqueue(
                conn,
                f"task:{task['id']}:{task['revision']}",
                f"Task #{task['id']} deadline changed: {due}.",
                datetime.fromisoformat(task["changed_at"]),
                task["priority"] == 1,
            )
        conn.execute(
            """INSERT OR REPLACE INTO automation_deadlines
               SELECT t.id, t.revision, t.due_date, t.due_time FROM tasks t
               LEFT JOIN automation_deadlines d ON t.id=d.id
               WHERE d.id IS NULL OR t.revision != d.revision"""
        )
        conn.execute("DELETE FROM automation_deadline_changes")


@dataclass(frozen=True)
class Claim:
    text: str
    keys: tuple[str, ...]
    urgent: bool = False
    digest: bool = False

    def route(self) -> tuple[str, str]:
        return notice_route(datetime.now(TZ), urgent=self.urgent)

    def hold(self, status: str, reason: str) -> None:
        """Restore the exact rows if speech became restricted after the claim."""
        if self.digest and status != "private":
            status, reason = "bundle", "quiet hours"
        with connect_with(_SCHEMA) as conn:
            conn.executemany(
                """UPDATE automation_notices SET status=?, reason=?
                   WHERE key=? AND status='claimed'""",
                ((status, reason, key) for key in self.keys),
            )


def claim(*, now: datetime | None = None) -> Claim | None:
    """Reserve one utterance before TTS so reconnects cannot replay it."""
    with connect_with(_SCHEMA) as conn:
        conn.execute("BEGIN IMMEDIATE")
        now = now or datetime.now(TZ)
        rows = conn.execute(
            """SELECT * FROM automation_notices WHERE status IN ('speak','defer','bundle')
               ORDER BY rowid"""
        ).fetchall()
        for row in rows:
            status, reason = notice_route(now, urgent=bool(row["urgent"]))
            if row["status"] == "bundle" and status != "private":
                if notice_route(now)[0] != "speak":
                    continue
                keys = tuple(item["key"] for item in rows if item["status"] == "bundle")
                conn.executemany(
                    "UPDATE automation_notices SET status='claimed' WHERE key=?",
                    ((key,) for key in keys),
                )
                count = len(keys)
                text = f"You have {count} quiet-hours update{'s' if count != 1 else ''} on the dashboard."
                return Claim(text, keys, digest=True)
            if status == "speak":
                conn.execute(
                    "UPDATE automation_notices SET status='claimed' WHERE key=?", (row["key"],)
                )
                return Claim(row["text"], (row["key"],), bool(row["urgent"]))
            if status != row["status"]:
                conn.execute(
                    "UPDATE automation_notices SET status=?, reason=? WHERE key=?",
                    (status, reason, row["key"]),
                )
    return None
