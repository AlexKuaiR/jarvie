"""Register independent checks so a failed briefing cannot suppress job notices."""

from ..worker import TICKS, WorkerContext
from . import enabled


def check_briefings(ctx: WorkerContext) -> None:
    if enabled():
        from . import schedules

        schedules.tick()


def check_changes(ctx: WorkerContext) -> None:
    if enabled():
        from . import notices

        notices.tick()


TICKS.extend((check_briefings, check_changes))
