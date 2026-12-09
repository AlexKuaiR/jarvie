import hashlib
import logging
import sqlite3
import subprocess
import sys
from datetime import datetime, timedelta
from pathlib import Path

import pytest

from jarvie import db, deadlines
from jarvie.config import TZ
from jarvie.tasks import (
    TaskConflict,
    TaskNotFound,
    add,
    cancel,
    complete,
    get,
    list_tasks,
    migration_check,
    mute,
    store,
    update,
)

SERVER_DIR = Path(__file__).resolve().parent.parent
SECRET = "SECRETTITLE"

# The CREATE TABLE deadlines statement db.py contained before the migration.
LEGACY_DDL = """
CREATE TABLE deadlines (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    course TEXT,
    name TEXT NOT NULL,
    kind TEXT DEFAULT 'exam',
    date TEXT NOT NULL,
    weight REAL,
    prep_hours_needed REAL,
    muted_until TEXT,
    topics TEXT,
    completed_at TEXT
);
"""


def in_days(n: int) -> str:
    return (datetime.now(TZ).date() + timedelta(days=n)).isoformat()


def make_legacy(path: Path) -> list[sqlite3.Row]:
    """Write a legacy database at `path` and return its deadlines rows."""
    conn = sqlite3.connect(path)
    conn.row_factory = sqlite3.Row
    conn.executescript(LEGACY_DDL)
    insert = (
        "INSERT INTO deadlines (id, course, name, kind, date, weight, prep_hours_needed,"
        " muted_until, topics, completed_at) VALUES (?,?,?,?,?,?,?,?,?,?)"
    )
    rows = [
        (None, "CHEM", f"{SECRET} plain", "exam", in_days(5), 0.25, 6.0, None, "ch 1-3", None),
        (
            None,
            None,
            f"{SECRET} done",
            "assignment",
            in_days(2),
            None,
            None,
            None,
            None,
            "2026-01-01T09:00:00",
        ),
        (None, "BIO", f"{SECRET} muted", "exam", in_days(4), None, 2.5, in_days(3), None, None),
        (None, None, f"{SECRET} past", "application", in_days(-3), None, None, None, "late", None),
        (None, None, f"{SECRET} nullkind", None, in_days(9), None, None, None, None, None),
        (None, None, "gap filler", "exam", in_days(1), None, None, None, None, None),
    ]
    for r in rows:
        conn.execute(insert, r)
    conn.execute("DELETE FROM deadlines WHERE name = 'gap filler'")  # ids are no longer contiguous
    conn.execute(
        insert, (7, "PHYS", f"{SECRET} seven", "exam", in_days(6), None, None, None, None, None)
    )
    conn.commit()
    legacy = conn.execute("SELECT * FROM deadlines ORDER BY id").fetchall()
    conn.close()
    return legacy


def table_exists(path: Path, name: str) -> bool:
    conn = sqlite3.connect(path)
    try:
        return (
            conn.execute(
                "SELECT 1 FROM sqlite_master WHERE type='table' AND name=?", (name,)
            ).fetchone()
            is not None
        )
    finally:
        conn.close()


def task_count(path: Path) -> int:
    conn = sqlite3.connect(path)
    try:
        return conn.execute("SELECT COUNT(*) FROM tasks").fetchone()[0]
    finally:
        conn.close()


# --- migration -------------------------------------------------------------------------


def test_first_connection_migrates_every_row(temp_db):
    legacy = make_legacy(temp_db)
    assert [r["id"] for r in legacy] == [1, 2, 3, 4, 5, 7]

    tasks = {t.id: t for t in list_tasks(status=None)}
    assert sorted(tasks) == [1, 2, 3, 4, 5, 7]
    for r in legacy:
        t = tasks[r["id"]]
        assert t.title == r["name"]
        assert t.kind == (r["kind"] or "exam")
        assert (t.course, t.due_date, t.notes) == (r["course"], r["date"], r["topics"])
        assert (t.weight, t.prep_hours_needed) == (r["weight"], r["prep_hours_needed"])
        assert (t.muted_until, t.completed_at) == (r["muted_until"], r["completed_at"])
        assert t.status == ("done" if r["completed_at"] else "open")
        assert (t.priority, t.revision) == (2, 1)
    assert not table_exists(temp_db, "deadlines")


def test_second_and_fresh_connections_do_not_migrate(temp_db, caplog):
    make_legacy(temp_db)
    caplog.set_level(logging.INFO)
    list_tasks()
    list_tasks()
    assert caplog.text.count("migrated") == 1


def test_fresh_database_never_has_deadlines(temp_db, caplog):
    caplog.set_level(logging.INFO)
    db.connect().close()
    assert not table_exists(temp_db, "deadlines")
    list_tasks()
    db.connect().close()
    assert not table_exists(temp_db, "deadlines")
    assert "migrated" not in caplog.text


def test_error_during_copy_rolls_back(temp_db, monkeypatch, caplog):
    legacy = make_legacy(temp_db)
    real_copy = store._copy_deadlines

    def copy_then_fail(conn, now):
        real_copy(conn, now)  # rows are inserted, then the transaction must undo them
        raise RuntimeError(f"boom {SECRET}")

    monkeypatch.setattr(store, "_copy_deadlines", copy_then_fail)
    with pytest.raises(RuntimeError):
        list_tasks()
    monkeypatch.setattr(store, "_copy_deadlines", real_copy)

    assert table_exists(temp_db, "deadlines")
    assert task_count(temp_db) == 0
    conn = sqlite3.connect(temp_db)
    conn.row_factory = sqlite3.Row
    assert conn.execute("SELECT * FROM deadlines ORDER BY id").fetchall() == legacy
    conn.close()
    assert SECRET not in caplog.text
    assert "RuntimeError" in caplog.text and "6 deadline rows" in caplog.text

    assert len(list_tasks(status=None)) == 6  # a later start migrates normally


def test_new_task_id_follows_highest_migrated_id(temp_db):
    make_legacy(temp_db)
    assert add("after migration") == 8


def test_migration_logs_no_task_text(temp_db, caplog):
    make_legacy(temp_db)
    caplog.set_level(logging.DEBUG)
    t = add(SECRET + " new")
    update(t, title=SECRET + " renamed")
    complete(t)
    list_tasks()
    assert caplog.text  # something was logged
    assert SECRET not in caplog.text


# --- store operations ------------------------------------------------------------------


def test_add_get_and_defaults(temp_db):
    task_id = add("Read paper")
    t = get(task_id)
    assert (t.title, t.kind, t.priority, t.status, t.revision) == (
        "Read paper",
        "task",
        2,
        "open",
        1,
    )
    assert t.due_date is None and t.due_time is None and t.created_at == t.updated_at
    with pytest.raises(TaskNotFound):
        get(999)


@pytest.mark.parametrize(
    "kwargs",
    [
        {"due_time": "09:00"},
        {"kind": "meeting"},
        {"priority": 0},
        {"priority": 4},
        {"due_date": "2026-13-01"},
        {"due_date": "2026-1-5"},
        {"due_date": "20260105"},
        {"due_date": "2026-01-05", "due_time": "9:00"},
        {"due_date": "2026-01-05", "due_time": "24:00"},
        {"due_date": "2026-01-05", "due_time": "09:60"},
        {"due_date": "2026-01-05", "due_time": "0９:30"},  # fullwidth digit
        {"due_date": "2026-01-0５"},
    ],
)
def test_bad_input_raises_and_writes_nothing(temp_db, kwargs):
    with pytest.raises(ValueError):
        add("x", **kwargs)
    assert list_tasks(status=None) == []


def test_valid_dated_task(temp_db):
    t = get(add("x", due_date="2026-02-28", due_time="23:59", priority=1, kind="exam"))
    assert (t.due_date, t.due_time, t.priority) == ("2026-02-28", "23:59", 1)


def test_update_revisions_and_conflict(temp_db):
    task_id = add("a")
    assert update(task_id, title="b") == 2  # no expected_revision: applied
    assert update(task_id, expected_revision=2, notes="n") == 3

    with pytest.raises(TaskConflict):
        update(task_id, expected_revision=1, title="stale")
    t = get(task_id)
    assert (t.title, t.notes, t.revision) == ("b", "n", 3)

    for op, result in (
        (lambda: complete(task_id), None),  # None: not recurring
        (lambda: mute(task_id, 2), True),
    ):
        before = get(task_id).revision
        assert op() is result
        assert get(task_id).revision == before + 1

    completed = get(task_id)
    assert cancel(task_id) is None
    assert get(task_id) == completed

    open_id = add("open")
    assert cancel(open_id) is None
    assert get(open_id).revision == 2


def test_update_rejects_bad_fields_and_changes_nothing(temp_db):
    task_id = add("a", due_date="2026-03-01", due_time="10:00")
    with pytest.raises(ValueError):
        update(task_id, status="done")
    with pytest.raises(ValueError):
        update(task_id)
    with pytest.raises(ValueError):
        update(task_id, due_date=None)  # would leave due_time without a date
    with pytest.raises(ValueError):
        update(task_id, priority=9)
    assert get(task_id).revision == 1
    assert update(task_id, due_date=None, due_time=None) == 2
    with pytest.raises(TaskNotFound):
        update(999, title="x")


def test_complete_cancel_mute_missing_task(temp_db):
    with pytest.raises(TaskNotFound):
        complete(9)
    with pytest.raises(TaskNotFound):
        cancel(9)
    assert mute(9, 1) is False


def test_complete_and_cancel_set_status(temp_db):
    a, b = add("a"), add("b")
    complete(a)
    cancel(b)
    assert (get(a).status, get(b).status) == ("done", "cancelled")
    assert get(a).completed_at is not None and get(b).completed_at is None
    assert list_tasks() == []
    assert [t.id for t in list_tasks(status=None)] == [a, b]
    assert [t.id for t in list_tasks(status="done")] == [a]


def test_list_ordering_and_filters(temp_db):
    undated = add("undated")
    late_low = add("late low", due_date="2026-05-02", priority=3)
    late_urgent = add("late urgent", due_date="2026-05-02", priority=1)
    early = add("early", due_date="2026-05-01")
    assert [t.id for t in list_tasks()] == [early, late_urgent, late_low, undated]
    assert [t.id for t in list_tasks(undated=True)] == [undated]
    assert [t.id for t in list_tasks(undated=False, limit=2)] == [early, late_urgent]
    assert [t.id for t in list_tasks(start="2026-05-02", end="2026-05-02")] == [
        late_urgent,
        late_low,
    ]
    assert [t.id for t in list_tasks(overdue_before="2026-05-02")] == [early]


def test_mute_rule_in_list(temp_db):
    now = datetime.now(TZ)
    far = add("far", due_date=in_days(5))
    near = add("near", due_date=in_days(1))
    mute(far, 3)
    mute(near, 3)
    assert [t.id for t in list_tasks(include_muted=False)] == [near]
    assert {t.id for t in list_tasks()} == {far, near}
    # once the mute has expired the task shows again
    assert {t.id for t in list_tasks(include_muted=False, now=now + timedelta(days=4))} == {
        far,
        near,
    }
    mute(far, 0)
    assert far in {t.id for t in list_tasks(include_muted=False, now=now + timedelta(seconds=1))}


# --- deadlines.py wrapper --------------------------------------------------------------


def test_wrapper_dict_keys_and_values(temp_db):
    make_legacy(temp_db)
    today = datetime.now(TZ).date()
    up = {d["id"]: d for d in deadlines.upcoming(days=7)}
    assert set(up) == {1, 7}  # 2 done, 3 muted, 4 past, 5 beyond the horizon
    assert up[1] == {
        "id": 1,
        "course": "CHEM",
        "name": f"{SECRET} plain",
        "kind": "exam",
        "date": in_days(5),
        "weight": 0.25,
        "topics": "ch 1-3",
        "days_away": 5,
    }
    assert {d["id"] for d in deadlines.upcoming(days=7, include_muted=True)} == {1, 3, 7}
    assert up[7]["days_away"] == (today + timedelta(days=6) - today).days

    over = deadlines.overdue()
    assert over == [
        {
            "id": 4,
            "course": None,
            "name": f"{SECRET} past",
            "kind": "application",
            "date": in_days(-3),
            "weight": None,
            "topics": "late",
            "days_overdue": 3,
        }
    ]


def test_wrapper_update_maps_fields(temp_db):
    task_id = deadlines.add(name="Quiz", date=in_days(2), topics="old")
    assert deadlines.update(task_id, name="Quiz 2", topics="new", date=in_days(3)) is True
    t = get(task_id)
    assert (t.title, t.notes, t.due_date) == ("Quiz 2", "new", in_days(3))
    assert deadlines.update(9999, name="x") is False


# --- migration_check -------------------------------------------------------------------


def sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def test_migration_check_command(temp_db, tmp_path):
    source = tmp_path / "backup.db"
    make_legacy(source)
    before = sha(source)

    run = subprocess.run(
        [sys.executable, "-m", "jarvie.tasks.migration_check", str(source)],
        cwd=SERVER_DIR,
        capture_output=True,
        text=True,
    )
    assert run.returncode == 0, run.stdout + run.stderr
    assert "OK" in run.stdout and "deadlines table still exists: False" in run.stdout
    assert "'completed': 1" in run.stdout and "'muted': 1" in run.stdout
    assert "'min_id': 1" in run.stdout and "'max_id': 7" in run.stdout
    assert SECRET not in run.stdout + run.stderr
    assert sha(source) == before
    assert table_exists(source, "deadlines")  # the source was never migrated


def test_migration_check_mismatch_exits_1(temp_db, tmp_path, monkeypatch, capsys):
    source = tmp_path / "backup.db"
    make_legacy(source)
    before = sha(source)
    real_copy = store._copy_deadlines

    def lossy_copy(conn, now):
        real_copy(conn, now)
        conn.execute("UPDATE tasks SET status = 'open' WHERE status = 'done'")  # wrong counts

    monkeypatch.setattr(store, "_copy_deadlines", lossy_copy)
    assert migration_check.main([str(source)]) == 1
    out = capsys.readouterr().out
    assert "MISMATCH" in out and SECRET not in out
    assert sha(source) == before


def test_migration_check_failed_migration_exits_1(temp_db, tmp_path, monkeypatch, capsys):
    source = tmp_path / "backup.db"
    make_legacy(source)

    def broken(conn, now):
        raise RuntimeError(SECRET)

    monkeypatch.setattr(store, "_copy_deadlines", broken)
    assert migration_check.main([str(source)]) == 1
    out = capsys.readouterr().out
    assert "RuntimeError" in out and SECRET not in out


def test_migration_check_cancelled_open_row_exits_1(temp_db, tmp_path, monkeypatch, capsys):
    source = tmp_path / "backup.db"
    make_legacy(source)
    real_copy = store._copy_deadlines

    def lossy_copy(conn, now):
        real_copy(conn, now)
        conn.execute("UPDATE tasks SET status = 'cancelled' WHERE status = 'open' AND id = 7")

    monkeypatch.setattr(store, "_copy_deadlines", lossy_copy)
    assert migration_check.main([str(source)]) == 1
    assert "MISMATCH" in capsys.readouterr().out


def test_migration_check_special_chars_and_restores_db_path(temp_db, tmp_path, capsys):
    source = tmp_path / "backup#1 ?x.db"
    make_legacy(source)
    path_before = db.DB_PATH
    assert migration_check.main([str(source)]) == 0
    assert "OK" in capsys.readouterr().out
    assert not (tmp_path / "backup").exists()
    assert db.DB_PATH == path_before
