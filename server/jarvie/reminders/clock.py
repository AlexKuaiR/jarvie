"""Poll independently of jobs. Never hold a database transaction during external output."""

import threading
from datetime import datetime

from loguru import logger

from . import delivery, store


def tick(
    output: delivery.Output, *, now: datetime | None = None, active: set[int] | None = None
) -> None:
    if active is None:
        active = set()
    if row := store.claim(store.instant(now)):
        error = None
        if row["attempts"] > store.MAX_ATTEMPTS:
            error = "Delivery lease expired too many times"
        elif store.valid_claim(row, store.instant(now)):
            try:
                if row["kind"] == "alarm":
                    output.start_alarm(row["id"])
                    active.add(row["id"])
                output.notify(row)
            except Exception as exc:
                # CalledProcessError includes the full private notification in its argv.
                error = f"Delivery failed ({type(exc).__name__})"
                logger.warning("Reminder {}: {}", row["id"], error)
        store.finish(row, store.instant(now), error)
    stopped, play = store.alarm_updates(store.instant(now), active)
    for reminder_id in stopped:
        output.stop_alarm(reminder_id)
        active.remove(reminder_id)
    for reminder_id in play:
        output.start_alarm(reminder_id)
        active.add(reminder_id)


def run(stop: threading.Event, output: delivery.Output | None = None) -> None:
    output = output or delivery.Desktop()
    active: set[int] = set()
    try:
        while not stop.is_set():
            try:
                tick(output, active=active)
            except Exception:
                logger.exception("Reminder clock failed")
            stop.wait(0.5)
    finally:
        for reminder_id in active:
            output.stop_alarm(reminder_id)
