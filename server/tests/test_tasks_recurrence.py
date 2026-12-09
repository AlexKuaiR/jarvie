import sqlite3
from datetime import date, datetime, time

import pytest

from jarvie import deadlines
from jarvie.config import TZ
from jarvie.tasks import (
    OpenSubtasks,
    TaskNotFound,
    add,
    cancel,
    complete,
    get,
    get_series,
    list_tasks,
    store,
    update,
    update_series,
)
from jarvie.tasks.recurrence import (
    describe,
    first_on_or_after,
    next_after,
    parse_rule,
    to_rrule,
)

TODAY = date(2026, 6, 10)  # a Wednesday
MONDAYS = {"freq": "weekly", "weekdays": [0]}


@pytest.fixture
def today(temp_db, monkeypatch):
    monkeypatch.setattr(store, "_today", lambda: TODAY)
    return TODAY


def d(text: str) -> date:
    return date.fromisoformat(text)


def rows(path, sql: str, *args) -> list[tuple]:
    conn = sqlite3.connect(path)
    try:
        return conn.execute(sql, args).fetchall()
    finally:
        conn.close()


def run_sql(path, sql: str) -> None:
    conn = sqlite3.connect(path)
    try:
        conn.executescript(sql)
    finally:
        conn.close()


def series_tasks(path, series_id: int) -> list[tuple]:
    return rows(
        path,
        "SELECT due_date, status FROM tasks WHERE series_id = ? ORDER BY due_date",
        series_id,
    )


# ---- rules ----


def test_parse_rule_normalizes():
    assert parse_rule({"freq": "daily"}) == {"freq": "daily", "interval": 1}
    assert parse_rule({"freq": "weekly", "interval": 2, "weekdays": [3, 0, 3]}) == {
        "freq": "weekly",
        "interval": 2,
        "weekdays": [0, 3],
    }
    assert parse_rule({"freq": "monthly", "day": 31}) == {
        "freq": "monthly",
        "interval": 1,
        "day": 31,
    }
    assert parse_rule({"freq": "yearly", "interval": 3}) == {"freq": "yearly", "interval": 3}


@pytest.mark.parametrize(
    "obj",
    [
        {"freq": "hourly"},
        {},
        {"freq": "daily", "interval": 0},
        {"freq": "daily", "interval": -1},
        {"freq": "daily", "interval": "2"},
        {"freq": "weekly"},
        {"freq": "weekly", "weekdays": []},
        {"freq": "weekly", "weekdays": [7]},
        {"freq": "weekly", "weekdays": [-1, 2]},
        {"freq": "monthly"},
        {"freq": "monthly", "day": 32},
        {"freq": "daily", "until": "2027-01-01"},
        {"freq": "daily", "weekdays": [1]},
        {"freq": "yearly", "day": 3},
        {"freq": "daily", "extra": 1, 7: 1},
        "daily",
    ],
)
def test_parse_rule_rejects(obj):
    with pytest.raises(ValueError):
        parse_rule(obj)


def test_daily_every_three_days():
    rule = parse_rule({"freq": "daily", "interval": 3})
    anchor = d("2026-01-01")
    assert first_on_or_after(rule, anchor, anchor) == anchor
    assert first_on_or_after(rule, anchor, d("2026-01-02")) == d("2026-01-04")
    assert next_after(rule, anchor, d("2026-01-04")) == d("2026-01-07")
    assert next_after(rule, anchor, d("2026-01-31")) == d("2026-02-03")


def test_weekly_mon_thu_every_two_weeks_from_anchor_week():
    rule = parse_rule({"freq": "weekly", "interval": 2, "weekdays": [0, 3]})
    anchor = d("2026-01-07")  # Wednesday; its week starts Monday Jan 5
    assert first_on_or_after(rule, anchor, d("2026-01-05")) == d("2026-01-05")
    assert first_on_or_after(rule, anchor, anchor) == d("2026-01-08")
    assert next_after(rule, anchor, d("2026-01-08")) == d("2026-01-19")  # skips Jan 12 week
    assert next_after(rule, anchor, d("2026-01-19")) == d("2026-01-22")
    assert first_on_or_after(rule, anchor, d("2026-01-23")) == d("2026-02-02")


def test_monthly_on_the_31st_falls_back_to_month_end():
    rule = parse_rule({"freq": "monthly", "day": 31})
    anchor = d("2026-01-31")
    dates = [anchor]
    for _ in range(4):
        dates.append(next_after(rule, anchor, dates[-1]))
    assert dates == [d(x) for x in ("2026-01-31", "2026-02-28", "2026-03-31", "2026-04-30")] + [
        d("2026-05-31")
    ]
    assert next_after(rule, d("2028-01-31"), d("2028-01-31")) == d("2028-02-29")


def test_monthly_interval_counts_from_anchor_month():
    rule = parse_rule({"freq": "monthly", "interval": 2, "day": 15})
    anchor = d("2026-01-15")
    assert first_on_or_after(rule, anchor, d("2026-01-16")) == d("2026-03-15")
    assert first_on_or_after(rule, anchor, d("2026-11-20")) == d("2027-01-15")


def test_yearly_on_feb_29():
    rule = parse_rule({"freq": "yearly"})
    anchor = d("2028-02-29")
    assert next_after(rule, anchor, anchor) == d("2029-02-28")
    assert next_after(rule, anchor, d("2029-02-28")) == d("2030-02-28")
    assert next_after(rule, anchor, d("2031-02-28")) == d("2032-02-29")
    every_two = parse_rule({"freq": "yearly", "interval": 2})
    assert next_after(every_two, anchor, anchor) == d("2030-02-28")


@pytest.mark.parametrize(
    "obj, rrule, text",
    [
        ({"freq": "weekly", "weekdays": [0, 3]}, "FREQ=WEEKLY;INTERVAL=1;BYDAY=MO,TH", None),
        ({"freq": "monthly", "day": 15}, "FREQ=MONTHLY;BYMONTHDAY=15", "monthly on the 15th"),
        ({"freq": "weekly", "weekdays": [6]}, "FREQ=WEEKLY;INTERVAL=1;BYDAY=SU", "every Sunday"),
        (
            {"freq": "weekly", "interval": 2, "weekdays": [0, 3]},
            "FREQ=WEEKLY;INTERVAL=2;BYDAY=MO,TH",
            "every 2 weeks on Monday and Thursday",
        ),
        ({"freq": "daily", "interval": 3}, "FREQ=DAILY;INTERVAL=3", "every 3 days"),
        ({"freq": "daily"}, "FREQ=DAILY;INTERVAL=1", "every day"),
        ({"freq": "yearly"}, "FREQ=YEARLY", "every year"),
        ({"freq": "yearly", "interval": 2}, "FREQ=YEARLY;INTERVAL=2", "every 2 years"),
        (
            {"freq": "monthly", "interval": 3, "day": 22},
            "FREQ=MONTHLY;INTERVAL=3;BYMONTHDAY=22",
            "every 3 months on the 22nd",
        ),
        (
            {"freq": "monthly", "day": 31},
            "FREQ=MONTHLY;BYMONTHDAY=28,29,30,31;BYSETPOS=-1",
            "monthly on the 31st",
        ),
        (
            {"freq": "weekly", "weekdays": [0, 2, 4]},
            "FREQ=WEEKLY;INTERVAL=1;BYDAY=MO,WE,FR",
            "every Monday, Wednesday and Friday",
        ),
    ],
)
def test_to_rrule_and_describe(obj, rrule, text):
    rule = parse_rule(obj)
    assert to_rrule(rule) == rrule
    if text is not None:
        assert describe(rule) == text


def test_describe_ordinals():
    days = {1: "1st", 2: "2nd", 3: "3rd", 11: "11th", 12: "12th", 13: "13th", 23: "23rd"}
    for day, word in days.items():
        assert describe(parse_rule({"freq": "monthly", "day": day})) == f"monthly on the {word}"


# ---- add ----


def test_add_repeat_without_due_date_starts_on_first_scheduled_day(today, temp_db):
    task = get(add("Laundry", repeat=MONDAYS))
    assert task.due_date == "2026-06-15"
    series = get_series(task.series_id)
    assert (series.rule, series.anchor_date, series.active) == (
        {"freq": "weekly", "interval": 1, "weekdays": [0]},
        "2026-06-15",
        True,
    )
    assert rows(temp_db, "SELECT COUNT(*) FROM task_series") == [(1,)]
    assert series_tasks(temp_db, task.series_id) == [("2026-06-15", "open")]


def test_add_repeat_moves_off_schedule_due_date(today):
    assert get(add("a", due_date="2026-06-10", repeat=MONDAYS)).due_date == "2026-06-15"
    on_schedule = get(add("b", due_date="2026-06-22", repeat=MONDAYS))
    assert on_schedule.due_date == "2026-06-22"
    assert get_series(on_schedule.series_id).anchor_date == "2026-06-22"


def test_add_repeat_bad_rule_writes_nothing(today, temp_db):
    with pytest.raises(ValueError):
        add("a", repeat={"freq": "weekly"})
    with pytest.raises(ValueError):
        add("a", repeat=MONDAYS, parent_id=add("p"))
    assert rows(temp_db, "SELECT COUNT(*) FROM task_series") == [(0,)]
    assert len(list_tasks()) == 1


def test_get_series_missing(temp_db):
    with pytest.raises(TaskNotFound):
        get_series(42)


# ---- complete / cancel ----


def test_complete_returns_next_occurrence_with_copied_fields(today, temp_db):
    task_id = add(
        "Laundry",
        due_date="2026-06-15",
        due_time="09:00",
        priority=1,
        course="HOME",
        notes="n",
        repeat=MONDAYS,
    )
    store.mute(task_id, 3)
    update(task_id, title="Laundry!")
    nxt = complete(task_id)
    assert nxt is not None
    assert (nxt.title, nxt.priority, nxt.due_time, nxt.course, nxt.notes) == (
        "Laundry!",
        1,
        "09:00",
        "HOME",
        "n",
    )
    assert (nxt.due_date, nxt.muted_until, nxt.status, nxt.revision) == (
        "2026-06-22",
        None,
        "open",
        1,
    )
    assert nxt.series_id == get(task_id).series_id and nxt.parent_id is None
    assert get(task_id).status == "done"

    again = complete(task_id)
    assert again == nxt
    assert series_tasks(temp_db, nxt.series_id) == [
        ("2026-06-15", "done"),
        ("2026-06-22", "open"),
    ]


def test_late_completion_jumps_to_today_or_later(today, temp_db):
    task_id = add("a", due_date="2026-05-18", repeat=MONDAYS)  # three weeks overdue
    nxt = complete(task_id)
    assert nxt is not None and nxt.due_date == "2026-06-15"
    assert d(nxt.due_date) >= TODAY


def test_complete_not_recurring_returns_none(today):
    assert complete(add("a")) is None


def test_completing_skipped_occurrence_creates_nothing(today, temp_db):
    task_id = add("a", due_date="2026-06-15", repeat=MONDAYS)
    nxt = cancel(task_id)
    assert nxt is not None and nxt.due_date == "2026-06-22"
    assert complete(task_id) == nxt
    assert len(series_tasks(temp_db, nxt.series_id)) == 2


def test_cancel_skips_to_next_occurrence(today, temp_db):
    task_id = add("a", due_date="2026-06-15", repeat=MONDAYS)
    nxt = cancel(task_id)
    assert nxt is not None and nxt.due_date == "2026-06-22"
    assert get(task_id).status == "cancelled"
    assert cancel(task_id) == nxt  # cancelling again creates nothing
    assert series_tasks(temp_db, nxt.series_id) == [
        ("2026-06-15", "cancelled"),
        ("2026-06-22", "open"),
    ]


def test_cancel_stop_series(today, temp_db):
    task_id = add("a", due_date="2026-06-15", repeat=MONDAYS)
    series_id = get(task_id).series_id
    assert cancel(task_id, stop_series=True) is None
    assert get_series(series_id).active is False
    assert series_tasks(temp_db, series_id) == [("2026-06-15", "cancelled")]


def test_cancel_stop_series_via_earlier_occurrence(today, temp_db):
    monday = add("a", due_date="2026-06-15", repeat=MONDAYS)
    nxt = cancel(monday)
    assert nxt is not None
    assert cancel(monday, stop_series=True) is None
    assert get_series(nxt.series_id).active is False
    assert series_tasks(temp_db, nxt.series_id) == [
        ("2026-06-15", "cancelled"),
        ("2026-06-22", "cancelled"),
    ]


def test_cancel_stop_series_preserves_completed_occurrence(today, temp_db):
    monday = add("a", due_date="2026-06-15", repeat=MONDAYS)
    nxt = complete(monday)
    assert nxt is not None
    completed = get(monday)
    assert cancel(monday, stop_series=True) is None
    assert get(monday) == completed
    assert get_series(nxt.series_id).active is False
    assert series_tasks(temp_db, nxt.series_id) == [
        ("2026-06-15", "done"),
        ("2026-06-22", "cancelled"),
    ]


def test_complete_after_external_change_skips_taken_dates(today, temp_db):
    # A done occurrence already holds the next date (e.g. after a rule change), so the new
    # occurrence moves past it instead of being dropped by the unique index.
    first = add("a", due_date="2026-06-15", repeat={"freq": "daily"})
    second = complete(first)
    assert second is not None and second.due_date == "2026-06-16"
    complete(second.id)
    run_sql(temp_db, f"UPDATE tasks SET due_date = '2026-06-14' WHERE id = {first}")
    third = list_tasks(status="open")[0]
    run_sql(temp_db, f"UPDATE tasks SET due_date = '2026-06-15' WHERE id = {third.id}")
    nxt = complete(third.id)
    assert nxt is not None and nxt.due_date == "2026-06-17"  # 06-16 is already done


# ---- update_series ----


def test_update_series_keeps_valid_due_date(today):
    task_id = add("a", due_date="2026-06-15", repeat=MONDAYS)
    t = update_series(task_id, {"freq": "weekly", "weekdays": [0, 2]})
    assert (t.due_date, t.revision) == ("2026-06-15", 2)
    series = get_series(t.series_id)
    assert series.rule["weekdays"] == [0, 2] and series.anchor_date == "2026-06-15"


def test_update_series_moves_off_schedule_date(today):
    task_id = add("a", due_date="2026-06-15", repeat=MONDAYS)
    t = update_series(task_id, {"freq": "weekly", "weekdays": [4]})
    assert (t.due_date, t.revision) == ("2026-06-12", 2)
    assert get_series(t.series_id).anchor_date == "2026-06-12"
    nxt = complete(task_id)
    assert nxt is not None and nxt.due_date == "2026-06-19"


def test_update_series_moves_past_date(today):
    task_id = add("a", due_date="2026-06-01", repeat=MONDAYS)  # on schedule but past
    assert update_series(task_id, MONDAYS).due_date == "2026-06-15"


@pytest.mark.parametrize(
    ("today", "expected_due", "remaining"),
    [(date(2029, 2, 1), "2029-02-28", 3), (date(2029, 3, 1), "2030-02-28", 2)],
)
def test_update_series_keeps_yearly_feb_29_anchor(
    monkeypatch, temp_db, today, expected_due, remaining
):
    monkeypatch.setattr(store, "_today", lambda: date(2028, 2, 1))
    first = add("leap", due_date="2028-02-29", repeat={"freq": "yearly"})
    occurrence = complete(first)
    assert occurrence is not None and occurrence.due_date == "2029-02-28"
    monkeypatch.setattr(store, "_today", lambda: today)
    t = update_series(occurrence.id, {"freq": "yearly"})
    assert t.due_date == expected_due
    assert get_series(t.series_id).anchor_date == "2028-02-29"
    nxt = t
    for _ in range(remaining):
        nxt = complete(nxt.id)
        assert nxt is not None
    assert nxt.due_date == "2032-02-29"


def test_update_series_rejects_non_series_and_bad_rule(today):
    with pytest.raises(ValueError):
        update_series(add("a"), MONDAYS)
    task_id = add("b", due_date="2026-06-15", repeat=MONDAYS)
    with pytest.raises(ValueError):
        update_series(task_id, {"freq": "monthly"})
    assert get(task_id).revision == 1
    with pytest.raises(TaskNotFound):
        update_series(999, MONDAYS)


# ---- subtasks ----


def test_subtasks_add_and_list(today):
    parent = add("p")
    a = add("a", parent_id=parent)
    b = add("b", parent_id=parent, due_date="2026-06-11")
    add("other")
    assert [t.id for t in list_tasks(parent_id=parent)] == [b, a]  # existing ordering
    assert get(a).parent_id == parent


def test_subtask_parent_rules(today, temp_db):
    parent = add("p")
    sub = add("s", parent_id=parent)
    recurring = add("r", repeat=MONDAYS)
    done = add("d")
    complete(done)
    for bad_parent in (sub, recurring, done):
        with pytest.raises(ValueError):
            add("x", parent_id=bad_parent)
    with pytest.raises(TaskNotFound):
        add("x", parent_id=999)
    assert rows(temp_db, "SELECT COUNT(*) FROM tasks") == [(4,)]


def test_complete_parent_with_open_subtasks(today):
    parent = add("p")
    a, b = add("a", parent_id=parent), add("b", parent_id=parent)
    with pytest.raises(OpenSubtasks) as err:
        complete(parent)
    assert err.value.open_ids == [a, b]
    assert [get(i).status for i in (parent, a, b)] == ["open"] * 3
    assert [get(i).revision for i in (parent, a, b)] == [1, 1, 1]

    complete(a)
    with pytest.raises(OpenSubtasks) as err:
        complete(parent)
    assert err.value.open_ids == [b]

    assert complete(parent, include_subtasks=True) is None
    assert [get(i).status for i in (parent, a, b)] == ["done"] * 3


def test_cancel_parent_cancels_open_subtasks(today):
    parent = add("p")
    a, b = add("a", parent_id=parent), add("b", parent_id=parent)
    complete(a)
    assert cancel(parent) is None
    assert [get(i).status for i in (parent, a, b)] == ["cancelled", "done", "cancelled"]


# ---- DST ----


def test_weekly_nine_am_keeps_time_across_dst(monkeypatch, temp_db):
    monkeypatch.setattr(store, "_today", lambda: date(2026, 10, 28))
    task_id = add(
        "Standup",
        due_date="2026-10-28",
        due_time="09:00",
        repeat={
            "freq": "weekly",
            "weekdays": [2],
        },
    )
    nxt = complete(task_id)
    assert nxt is not None and (nxt.due_date, nxt.due_time) == ("2026-11-04", "09:00")
    # The two dates are on opposite sides of the DST change in config.TZ.
    offsets = {
        datetime.combine(d(x), time(9), TZ).utcoffset() for x in ("2026-10-28", "2026-11-04")
    }
    assert len(offsets) == 2


# ---- rollback ----


def fail_on(temp_db, event: str, when: str = "") -> None:
    run_sql(
        temp_db,
        f"CREATE TRIGGER fail BEFORE {event} {when} BEGIN SELECT RAISE(ABORT, 'boom'); END;",
    )


def test_add_repeat_rolls_back_series_when_task_insert_fails(today, temp_db):
    add("seed")
    fail_on(temp_db, "INSERT ON tasks")
    with pytest.raises(sqlite3.DatabaseError):
        add("a", repeat=MONDAYS)
    assert rows(temp_db, "SELECT COUNT(*) FROM task_series") == [(0,)]


def test_add_repeat_writes_no_task_when_series_insert_fails(today, temp_db):
    add("seed")
    fail_on(temp_db, "INSERT ON task_series")
    with pytest.raises(sqlite3.DatabaseError):
        add("a", repeat=MONDAYS)
    assert rows(temp_db, "SELECT COUNT(*) FROM tasks") == [(1,)]


def test_complete_rolls_back_when_next_insert_fails(today, temp_db):
    task_id = add("a", due_date="2026-06-15", repeat=MONDAYS)
    fail_on(temp_db, "INSERT ON tasks")
    with pytest.raises(sqlite3.DatabaseError):
        complete(task_id)
    t = get(task_id)
    assert (t.status, t.revision) == ("open", 1)


def test_complete_parent_rolls_back_subtasks(today, temp_db):
    parent = add("p")
    a = add("a", parent_id=parent)
    fail_on(temp_db, "UPDATE ON tasks", f"WHEN OLD.id = {parent}")
    with pytest.raises(sqlite3.DatabaseError):
        complete(parent, include_subtasks=True)
    assert (get(a).status, get(parent).status) == ("open", "open")


def test_update_series_rolls_back_rule(today, temp_db):
    task_id = add("a", due_date="2026-06-15", repeat=MONDAYS)
    fail_on(temp_db, "UPDATE ON tasks")
    with pytest.raises(sqlite3.DatabaseError):
        update_series(task_id, {"freq": "daily"})
    assert get_series(get(task_id).series_id).rule["freq"] == "weekly"


def test_cancel_stop_series_rolls_back(today, temp_db):
    task_id = add("a", due_date="2026-06-15", repeat=MONDAYS)
    series_id = get(task_id).series_id
    fail_on(temp_db, "UPDATE ON task_series")
    with pytest.raises(sqlite3.DatabaseError):
        cancel(task_id, stop_series=True)
    t = get(task_id)
    assert (t.status, t.revision) == ("open", 1)
    assert get_series(series_id).active is True


# ---- deadlines wrapper ----


def test_deadlines_complete_returns_bool(today):
    item = deadlines.add("Midterm", "2026-06-20")
    assert deadlines.complete(item) is True
    assert deadlines.complete(item) is True  # already done: still exists
    assert deadlines.complete(9999) is False


def test_deadlines_complete_with_open_subtask_returns_false(today):
    item = deadlines.add("Project", "2026-06-20")
    sub = add("draft", parent_id=item)
    assert deadlines.complete(item) is False
    assert (get(item).status, get(sub).status) == ("open", "open")
