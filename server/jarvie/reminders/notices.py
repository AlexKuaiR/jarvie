"""Optional voice notices for a connected bot and startup recovery."""

import os
import sqlite3
from datetime import datetime

from loguru import logger

from .. import automation, autostart
from ..config import TZ
from . import store


def recover() -> None:
    """Start the detached worker for work saved before this app started."""
    try:
        if automation.enabled() or store.pending():
            autostart.ensure_worker()
    except (OSError, sqlite3.Error) as exc:
        logger.warning("Worker startup failed: {}", type(exc).__name__)


class ReminderNotices:
    """Speak new desktop deliveries only while connected, after the current turn."""

    def __init__(self) -> None:
        self.enabled = os.getenv("JARVIE_SPEAK_REMINDERS") == "1"
        self.seen = set(self._active()) if self.enabled else set()

    @staticmethod
    def _active() -> dict:
        return {
            (row["id"], row["occurrence_id"], row["delivered_at"]): row["message"]
            for row in store.list_reminders()
            if row["status"] == "delivered"
        }

    def poll(self, busy: bool, *, now: datetime | None = None) -> list[str]:
        if not self.enabled:
            return []
        active = self._active()
        hour = (now or datetime.now(TZ)).astimezone(TZ).hour
        if not 8 <= hour < 22:
            self.seen = set(active)
            return []
        if busy:
            return []
        messages = [f"Reminder: {text}" for key, text in active.items() if key not in self.seen]
        self.seen = set(active)
        return messages
