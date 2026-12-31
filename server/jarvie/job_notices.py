"""Tell the user out loud when a job search finishes, without waiting to be asked.

The worker is a separate process, so the bot watches the jobs table. The words come from the
job's own result or error (minus raw tool output) and go straight to text-to-speech, so the voice
model can't reword what is said. The text is also added to the model's context, for follow-up
questions, so any text from postings in it does reach the model.
"""

import asyncio
import re
import sqlite3
from collections.abc import Awaitable, Callable

from loguru import logger

from . import jobs
from .reminders.notices import ReminderNotices

ANNOUNCED_KINDS = ("discover_postings",)
POLL_SECONDS = 5.0
_FINISHED = ("done", "failed")
_WINDOW = 50  # most recent jobs looked at; far more than can finish between two polls


def notice_text(job: dict) -> str:
    if job["status"] == "failed":
        # Our own wording comes first; what follows a colon or newline is raw tool output.
        reason = re.split(r":\s|\n", job["error"], maxsplit=1)[0]
        return f"Your job search failed: {reason}"
    summary = (job["result"] or {}).get("summary")
    return f"Your job search finished. {summary}" if summary else "Your job search finished."


class JobWatcher:
    """Finds searches that finished since it was created. Each finish is reported once.

    Remembered in memory only, so a search that finishes while the bot is off isn't announced;
    job_status and the dashboard still have it.
    """

    def __init__(self) -> None:
        self._seen = {j["id"]: j["finished_at"] for j in self._finished()}

    def _finished(self) -> list[dict]:
        return [
            j
            for j in jobs.recent(_WINDOW)
            if j["kind"] in ANNOUNCED_KINDS and j["status"] in _FINISHED
        ]

    def poll(self) -> list[dict]:
        new = [j for j in self._finished() if self._seen.get(j["id"]) != j["finished_at"]]
        self._seen.update({j["id"]: j["finished_at"] for j in new})
        return sorted(new, key=lambda j: j["id"])


async def watch_jobs(
    watcher: JobWatcher,
    speak: Callable[[str], Awaitable[None]],
    is_busy: Callable[[], bool],
    interval: float = POLL_SECONDS,
) -> None:
    """Announce finished searches whenever nobody is talking. Runs until cancelled."""
    reminders = ReminderNotices()
    waiting: list[dict] = []
    while True:
        await asyncio.sleep(interval)
        try:
            waiting += watcher.poll()
            for message in reminders.poll(is_busy() or bool(waiting)):
                await speak(message)
        except sqlite3.Error as e:  # a locked database for a moment isn't fatal
            logger.warning("job notices: couldn't read jobs: {}", e)
        while waiting and not is_busy():
            job = waiting.pop(0)
            logger.info("job notices: announcing job {} ({})", job["id"], job["status"])
            await speak(notice_text(job))
