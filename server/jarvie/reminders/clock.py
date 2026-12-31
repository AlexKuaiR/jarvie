"""Poll independently of jobs. Never hold a database transaction during external output."""

import threading
from datetime import datetime

from loguru import logger

from . import delivery, store


def tick(
    output: delivery.Output,
    *,
    now: datetime | None = None,
    active: set[int] | None = None,
    include_links: bool = True,
) -> None:
    if active is None:
        active = set()
    if row := store.claim(store.instant(now), include_links=include_links):
        error = warning = None
        ringing = False
        if row["attempts"] > store.MAX_ATTEMPTS:
            error = "Delivery lease expired too many times"
        elif store.valid_claim(row, store.instant(now)):
            if row["kind"] == "alarm":
                try:
                    output.start_alarm(row["id"])
                    active.add(row["id"])
                    ringing = True
                except Exception as exc:
                    warning = f"Alarm playback failed ({type(exc).__name__})"
            try:
                output.notify(row)
            except Exception as exc:
                # CalledProcessError can include the private message in its arguments.
                failure = f"Delivery failed ({type(exc).__name__})"
                if ringing:
                    warning = failure
                else:
                    error = failure
            if warning or error:
                logger.warning("Reminder {}: {}", row["id"], warning or error)
        store.finish(row, store.instant(now), error, warning=warning, ringing=ringing)
    stopped, play = store.alarm_updates(store.instant(now), active, include_links=include_links)
    for reminder_id in stopped:
        output.stop_alarm(reminder_id)
        active.remove(reminder_id)
    for reminder_id, occurrence_id in play.items():
        try:
            output.start_alarm(reminder_id)
            active.add(reminder_id)
        except Exception:
            store.audio_failed(reminder_id, occurrence_id)
            logger.warning("Alarm playback failed for reminder {}", reminder_id)


def run(
    stop: threading.Event,
    output: delivery.Output | None = None,
    *,
    ready: threading.Event | None = None,
) -> None:
    output = output or delivery.Desktop()
    active: set[int] = set()
    try:
        while not stop.is_set():
            try:
                tick(output, active=active, include_links=ready is None or ready.is_set())
            except Exception:
                logger.exception("Reminder clock failed")
            stop.wait(0.5)
    finally:
        for reminder_id in active:
            output.stop_alarm(reminder_id)
