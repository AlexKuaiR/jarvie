"""One bar's worth of usage information."""

from dataclasses import asdict, dataclass

# States the widget shows differently: only "ok" and "stale" carry numbers worth reading.
OK = "ok"
STALE = "stale"
NOT_SET_UP = "not_set_up"
ERROR = "error"

# What the numbers mean, which decides how the bar is drawn.
PERCENT = "percent"  # used out of 100
SPEND = "spend"  # used, against a limit the viewer types
REMAINING = "remaining"  # left, against a starting amount the viewer types
COUNT = "count"  # a plain count: no bar can be drawn from it

SESSION_SOURCE = "this bot run only"


@dataclass
class UsageReading:
    service: str
    label: str
    state: str
    kind: str = COUNT
    value: float | None = None  # None means unknown, never zero
    unit: str = ""
    resets_at: int | None = None  # unix seconds
    source: str = ""
    detail: str = ""
    updated_at: float | None = None

    def to_dict(self) -> dict:
        return asdict(self)
