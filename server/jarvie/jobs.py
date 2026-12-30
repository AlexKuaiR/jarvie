"""The job queue between the voice bot and the background worker.

The bot only inserts rows (enqueue) and reads them (get). The worker, a separate
process, claims queued rows one at a time, runs them, and writes the result back.
Using a table as the queue means no extra service to run: both processes just share
the SQLite file. Shared by every feature with slow, model-driven work (career search,
outreach), so none of them depends on another.
"""

import os
import socket
import time
from datetime import datetime
from pathlib import Path
from sqlite3 import Connection

from .config import TZ
from .storage import connect_with, dumps, loads

# kind -> which feature runs it. Career kinds search for postings; outreach kinds find
# people and emails and draft messages, and work without any posting involved.
KINDS = {
    "discover_postings": "career",
    "score_posting": "career",
    "write_document": "career",
    "find_contacts": "outreach",
    "find_email": "outreach",
    "draft_outreach": "outreach",
    "revise_outreach": "outreach",
}

JOBS_SCHEMA = """
CREATE TABLE IF NOT EXISTS jobs (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    kind TEXT NOT NULL,
    params TEXT NOT NULL,           -- JSON dict
    status TEXT NOT NULL DEFAULT 'queued',   -- queued, running, done, failed
    result TEXT,
    error TEXT,
    input_tokens INTEGER NOT NULL DEFAULT 0,
    output_tokens INTEGER NOT NULL DEFAULT 0,
    cost_usd REAL NOT NULL DEFAULT 0,       -- total over every attempt
    created_at TEXT NOT NULL,
    started_at TEXT,
    finished_at TEXT                -- when the latest attempt ended; kept on a retry
);
-- One row, written every few seconds by a running worker, so the bot and dashboard
-- can tell you when jobs are queued with nothing to run them.
CREATE TABLE IF NOT EXISTS worker_heartbeat (
    id INTEGER PRIMARY KEY CHECK (id = 1),
    at REAL                         -- unix time; NULL after a clean shutdown
);
CREATE TABLE IF NOT EXISTS job_claim_owners (
    job_id INTEGER PRIMARY KEY REFERENCES jobs(id),
    host TEXT NOT NULL,
    pid INTEGER NOT NULL
);
"""

HEARTBEAT_EVERY = 10.0  # seconds between heartbeats
HEARTBEAT_STALE = 30.0  # no heartbeat for this long = the worker isn't running
START_WORKER = "cd server && .venv/bin/python -m jarvie.worker"


def connect():
    return connect_with(JOBS_SCHEMA)


def _now() -> str:
    return datetime.now(TZ).isoformat()


def _decode(r) -> dict:
    out = dict(r)
    out["params"] = loads(out["params"], {})
    out["result"] = loads(out["result"])
    return out


def insert(conn: Connection, kind: str, params: dict | None = None) -> int:
    """Add a job inside the caller's transaction. Wake the worker after committing."""
    if kind not in KINDS:
        raise ValueError(f"kind must be one of {sorted(KINDS)}")
    return conn.execute(
        "INSERT INTO jobs (kind, params, created_at) VALUES (?, ?, ?) RETURNING id",
        (kind, dumps(params or {}), _now()),
    ).fetchone()[0]


def enqueue(kind: str, params: dict | None = None) -> int:
    with connect() as conn:
        job_id = insert(conn, kind, params)
    # Inserted first, so a worker that's about to go idle sees this job and stays.
    from .autostart import ensure_worker

    ensure_worker()
    return job_id


def get(job_id: int) -> dict | None:
    with connect() as conn:
        r = conn.execute("SELECT * FROM jobs WHERE id = ?", (job_id,)).fetchone()
    return _decode(r) if r else None


def _owner_host() -> str:
    host = socket.gethostname()
    try:
        boot = Path("/proc/sys/kernel/random/boot_id").read_text().strip()
        namespace = os.readlink("/proc/self/ns/pid")
    except OSError:
        return host
    return f"{host}:{boot}:{namespace}"


def _record_claim_owner(conn: Connection, job_id: int) -> None:
    conn.execute(
        """INSERT INTO job_claim_owners (job_id, host, pid) VALUES (?, ?, ?)
           ON CONFLICT (job_id) DO UPDATE SET host = excluded.host, pid = excluded.pid""",
        (job_id, _owner_host(), os.getpid()),
    )


def claim_next() -> dict | None:
    """Mark the oldest queued job as running and return it, or None if the queue is empty."""
    # One UPDATE ... RETURNING statement claims the row atomically, so two workers
    # running at once can never pick up the same job.
    with connect() as conn:
        r = conn.execute(
            """UPDATE jobs SET status = 'running', started_at = ?
               WHERE id = (SELECT id FROM jobs WHERE status = 'queued' ORDER BY id LIMIT 1)
               RETURNING *""",
            (_now(),),
        ).fetchone()
        if r is not None:
            _record_claim_owner(conn, r["id"])
    return _decode(r) if r else None


def queued() -> list[dict]:
    with connect() as conn:
        rows = conn.execute("SELECT * FROM jobs WHERE status = 'queued' ORDER BY id").fetchall()
    return [_decode(r) for r in rows]


def claim(job_id: int) -> dict | None:
    """Claim one specific queued job (None if another worker got it first)."""
    with connect() as conn:
        r = conn.execute(
            """UPDATE jobs SET status = 'running', started_at = ?
               WHERE id = ? AND status = 'queued' RETURNING *""",
            (_now(), job_id),
        ).fetchone()
        if r is not None:
            _record_claim_owner(conn, r["id"])
    return _decode(r) if r else None


def _interruption_reason(conn: Connection, job_id: int) -> str | None:
    owner = conn.execute(
        "SELECT host, pid FROM job_claim_owners WHERE job_id = ?", (job_id,)
    ).fetchone()
    # Signal zero is a non-destructive process probe on POSIX.
    if os.name == "posix" and owner is not None and owner["host"] == _owner_host():
        try:
            os.kill(owner["pid"], 0)
        except ProcessLookupError:
            return "The worker process exited before completing this job."
        except OSError:
            pass
        return None  # A reused PID or permission error must never enable a retry.
    if not _worker_running(conn):
        return "The original worker could not be identified. Verify that it has stopped."
    return None


def interruption_reason(job: dict) -> str | None:
    """Explain why a recorded running job may be safe to review for a retry."""
    if job["status"] != "running":
        return None
    with connect() as conn:
        return _interruption_reason(conn, job["id"])


def retry(job_id: int, *, interrupted_started_at: str | None = None) -> bool:
    """Requeue a failed job, or the exact interrupted attempt the user reviewed.

    cost_usd and finished_at stay, so spent_today still counts the earlier attempt.
    """
    with connect() as conn:
        status = "failed"
        if interrupted_started_at is not None:
            conn.execute("BEGIN IMMEDIATE")
            attempt = conn.execute(
                "SELECT status, started_at FROM jobs WHERE id = ?", (job_id,)
            ).fetchone()
            if (
                attempt is None
                or attempt["status"] != "running"
                or (attempt["started_at"] or "") != interrupted_started_at
                or _interruption_reason(conn, job_id) is None
            ):
                return False
            status = "running"
        cur = conn.execute(
            """UPDATE jobs SET status = 'queued', error = NULL, result = NULL,
               started_at = NULL WHERE id = ? AND status = ?""",
            (job_id, status),
        )
        changed = cur.rowcount > 0
    if changed:
        from .autostart import ensure_worker

        ensure_worker()
    return changed


def requeue(job_id: int, cost_usd: float = 0.0) -> None:
    """Put a running job back in the queue (e.g. a plan limit was hit), keeping its cost."""
    with connect() as conn:
        conn.execute(
            """UPDATE jobs SET status = 'queued', started_at = NULL, cost_usd = cost_usd + ?,
               finished_at = ? WHERE id = ? AND status = 'running'""",
            (cost_usd, _now(), job_id),
        )


def finish(
    job_id: int,
    result: dict,
    input_tokens: int = 0,
    output_tokens: int = 0,
    cost_usd: float = 0.0,
) -> None:
    with connect() as conn:
        conn.execute(
            """UPDATE jobs SET status = 'done', result = ?, input_tokens = ?,
               output_tokens = ?, cost_usd = cost_usd + ?, finished_at = ? WHERE id = ?""",
            (dumps(result), input_tokens, output_tokens, cost_usd, _now(), job_id),
        )


def fail(job_id: int, error: str, cost_usd: float = 0.0) -> None:
    with connect() as conn:
        conn.execute(
            """UPDATE jobs SET status = 'failed', error = ?, cost_usd = cost_usd + ?,
               finished_at = ? WHERE id = ?""",
            (error, cost_usd, _now(), job_id),
        )


def recent(limit: int = 20) -> list[dict]:
    with connect() as conn:
        rows = conn.execute("SELECT * FROM jobs ORDER BY id DESC LIMIT ?", (limit,)).fetchall()
    return [_decode(r) for r in rows]


def for_briefing(limit: int = 5) -> list[dict]:
    """Return up to limit active jobs and up to limit recent finishes."""
    limit = max(0, limit)
    with connect() as conn:
        # Both reads need the same snapshot when a job finishes between them.
        conn.execute("BEGIN")
        rows = conn.execute(
            "SELECT * FROM jobs WHERE status IN ('queued', 'running') ORDER BY id LIMIT ?",
            (limit,),
        ).fetchall()
        rows += conn.execute(
            """SELECT * FROM jobs WHERE status IN ('done', 'failed')
               ORDER BY finished_at DESC, id DESC LIMIT ?""",
            (limit,),
        ).fetchall()
    return [_decode(r) for r in rows]


def spent_today() -> float:
    """Dollars spent on jobs whose latest attempt ended today, for the daily cost cap.

    A job has one running total, so retrying yesterday's job also moves yesterday's cost
    to today: the cap can trip early, never late.
    """
    today = datetime.now(TZ).date().isoformat()
    with connect() as conn:
        return conn.execute(
            "SELECT COALESCE(SUM(cost_usd), 0) FROM jobs WHERE finished_at >= ?", (today,)
        ).fetchone()[0]


def queued_count() -> int:
    with connect() as conn:
        return conn.execute("SELECT COUNT(*) FROM jobs WHERE status = 'queued'").fetchone()[0]


def heartbeat(alive: bool = True) -> None:
    """Called by the worker: alive=True while running, False when it shuts down."""
    with connect() as conn:
        conn.execute(
            "INSERT INTO worker_heartbeat (id, at) VALUES (1, ?) "
            "ON CONFLICT (id) DO UPDATE SET at = excluded.at",
            (time.time() if alive else None,),
        )


def claim_start() -> bool:
    """Atomically take the right to start a worker: True only if none is alive or
    starting. It writes a fresh heartbeat, so a second caller a moment later gets False."""
    now = time.time()
    with connect() as conn:
        cur = conn.execute(
            """INSERT INTO worker_heartbeat (id, at) VALUES (1, ?)
               ON CONFLICT (id) DO UPDATE SET at = excluded.at
               WHERE worker_heartbeat.at IS NULL OR worker_heartbeat.at < ?""",
            (now, now - HEARTBEAT_STALE),
        )
        return cur.rowcount > 0


def worker_running() -> bool:
    with connect() as conn:
        return _worker_running(conn)


def _worker_running(conn: Connection) -> bool:
    r = conn.execute("SELECT at FROM worker_heartbeat WHERE id = 1").fetchone()
    return bool(r and r["at"] and time.time() - r["at"] < HEARTBEAT_STALE)


def worker_note() -> dict:
    """Extra fields for a tool result that queued a job: a warning if nothing will run it."""
    if worker_running():
        return {}
    from .autostart import enabled

    how = (
        "it should start on its own in a moment; if it doesn't, check "
        "~/jarvie-data/logs/worker.log or start it"
        if enabled()
        else "start it"
    )
    return {
        "worker_running": False,
        "tell_user": f"The background worker isn't running, so this is queued; {how}: "
        f"{START_WORKER}",
    }
