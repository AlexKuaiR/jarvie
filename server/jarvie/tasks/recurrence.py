"""Recurrence rules for repeating tasks: validation, date math, RRULE text and voice readback.

Pure functions over plain dicts and dates; no database access. A schedule is anchored at a date
so that intervals count from it (see parse_rule for the rule shape).
"""

import calendar
from datetime import date, timedelta
from typing import TypeGuard

FREQS = ("daily", "weekly", "monthly", "yearly")
_EXTRA = {"daily": set(), "weekly": {"weekdays"}, "monthly": {"day"}, "yearly": set()}
_DAY_NAMES = ("Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday", "Sunday")
_RRULE_DAYS = ("MO", "TU", "WE", "TH", "FR", "SA", "SU")


def _is_int(value: object) -> TypeGuard[int]:
    return isinstance(value, int) and not isinstance(value, bool)


def parse_rule(obj: dict) -> dict:
    """Validate a rule and return its normalized form; raises ValueError.

    {"freq": "daily"|"weekly"|"monthly"|"yearly", "interval": int >= 1 (default 1),
     "weekdays": sorted unique non-empty list of 0..6 (weekly only, Monday = 0),
     "day": 1..31 (monthly only)}
    """
    if not isinstance(obj, dict):
        raise ValueError("a repeat rule must be a dict")
    freq = obj.get("freq")
    if freq not in FREQS:
        raise ValueError(f"freq must be one of {FREQS}")
    unknown = set(obj) - {"freq", "interval"} - _EXTRA[freq]
    if unknown:
        raise ValueError(f"unknown keys for a {freq} rule: {sorted(unknown, key=repr)}")
    interval = obj.get("interval", 1)
    if not _is_int(interval) or interval < 1:
        raise ValueError("interval must be an integer >= 1")
    rule: dict = {"freq": freq, "interval": interval}
    if freq == "weekly":
        weekdays = obj.get("weekdays")
        if not isinstance(weekdays, list | tuple) or not weekdays:
            raise ValueError("a weekly rule needs weekdays")
        if not all(_is_int(d) and 0 <= d <= 6 for d in weekdays):
            raise ValueError("weekdays must be 0 (Monday) to 6 (Sunday)")
        rule["weekdays"] = sorted(set(weekdays))
    if freq == "monthly":
        day = obj.get("day")
        if not _is_int(day) or not 1 <= day <= 31:
            raise ValueError("a monthly rule needs a day from 1 to 31")
        rule["day"] = day
    return rule


def _clamped(year: int, month: int, day: int) -> date:
    """`day` of the month, or the month's last day when the month is shorter."""
    return date(year, month, min(day, calendar.monthrange(year, month)[1]))


def first_on_or_after(rule: dict, anchor: date, day: date) -> date:
    """The first scheduled date on or after `day`, for a normalized rule anchored at `anchor`."""
    freq, interval = rule["freq"], rule["interval"]
    if freq == "daily":
        return day + timedelta(days=(anchor - day).days % interval)
    if freq == "weekly":
        anchor_monday = anchor - timedelta(days=anchor.weekday())
        # Every interval-week block holds at least one scheduled day, so this loop ends.
        for offset in range(7 * interval):
            d = day + timedelta(days=offset)
            week = (d - timedelta(days=d.weekday()) - anchor_monday).days // 7
            if week % interval == 0 and d.weekday() in rule["weekdays"]:
                return d
        raise AssertionError("unreachable for a normalized weekly rule")
    if freq == "monthly":
        month = day.year * 12 + day.month - 1
        month += (anchor.year * 12 + anchor.month - 1 - month) % interval
        d = _clamped(month // 12, month % 12 + 1, rule["day"])
        if d < day:
            month += interval
            d = _clamped(month // 12, month % 12 + 1, rule["day"])
        return d
    # yearly
    year = day.year + (anchor.year - day.year) % interval
    d = _clamped(year, anchor.month, anchor.day)
    return d if d >= day else _clamped(year + interval, anchor.month, anchor.day)


def next_after(rule: dict, anchor: date, day: date) -> date:
    """The first scheduled date strictly after `day`."""
    return first_on_or_after(rule, anchor, day + timedelta(days=1))


def to_rrule(rule: dict) -> str:
    """RFC 5545 RRULE text, e.g. FREQ=WEEKLY;INTERVAL=1;BYDAY=MO,TH or FREQ=MONTHLY;BYMONTHDAY=15.

    INTERVAL is always written for daily and weekly rules; for monthly and yearly only above 1.
    """
    freq, interval = rule["freq"], rule["interval"]
    parts = [f"FREQ={freq.upper()}"]
    if freq in ("daily", "weekly") or interval > 1:
        parts.append(f"INTERVAL={interval}")
    if freq == "weekly":
        parts.append("BYDAY=" + ",".join(_RRULE_DAYS[d] for d in rule["weekdays"]))
    if freq == "monthly":
        day = rule["day"]
        if day <= 28:
            parts.append(f"BYMONTHDAY={day}")
        else:
            # RRULE skips months without that day; the last candidate keeps the fallback.
            parts.append("BYMONTHDAY=" + ",".join(map(str, range(28, day + 1))) + ";BYSETPOS=-1")
    # shortcut: a yearly rule takes its date from DTSTART, so a Feb 29 anchor skips non-leap
    # years in RRULE; pass the anchor in when Google sync needs that fallback.
    return ";".join(parts)


def _ordinal(n: int) -> str:
    suffix = "th" if 11 <= n % 100 <= 13 else {1: "st", 2: "nd", 3: "rd"}.get(n % 10, "th")
    return f"{n}{suffix}"


def _join(words: list[str]) -> str:
    return words[0] if len(words) == 1 else ", ".join(words[:-1]) + " and " + words[-1]


def describe(rule: dict) -> str:
    """Short English for voice readback, e.g. "every 2 weeks on Monday and Thursday"."""
    freq, n = rule["freq"], rule["interval"]
    if freq == "daily":
        return "every day" if n == 1 else f"every {n} days"
    if freq == "weekly":
        days = _join([_DAY_NAMES[d] for d in rule["weekdays"]])
        return f"every {days}" if n == 1 else f"every {n} weeks on {days}"
    if freq == "monthly":
        on = f"on the {_ordinal(rule['day'])}"
        return f"monthly {on}" if n == 1 else f"every {n} months {on}"
    return "every year" if n == 1 else f"every {n} years"
