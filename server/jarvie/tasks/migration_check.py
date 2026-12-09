"""Dry-run the deadlines -> tasks migration on a copy of a real database.

    python -m jarvie.tasks.migration_check <path-to-db>

The source is opened read-only and copied with the sqlite3 backup API; the migration runs on
the copy. Prints counts and ids only, never task text. Exit 0 when every count matches and
`deadlines` is gone, else 1.
"""

import sqlite3
import sys
import tempfile
from pathlib import Path

from .. import db


def _copy(source: Path, dest: Path) -> None:
    src = sqlite3.connect(f"{source.resolve().as_uri()}?mode=ro", uri=True)
    try:
        out = sqlite3.connect(dest)
        try:
            src.backup(out)
        finally:
            out.close()
    finally:
        src.close()


def _counts(conn: sqlite3.Connection, table: str, completed: str, open_: str) -> dict:
    """Row counts per state plus the id range, using the table's own done/open tests."""
    where = {
        "completed": completed,
        "open": open_,
        "muted": "muted_until IS NOT NULL",
    }
    counts = {
        name: conn.execute(f"SELECT COUNT(*) FROM {table} WHERE {sql}").fetchone()[0]
        for name, sql in where.items()
    }
    counts["total"] = conn.execute(f"SELECT COUNT(*) FROM {table}").fetchone()[0]
    counts["min_id"], counts["max_id"] = conn.execute(
        f"SELECT MIN(id), MAX(id) FROM {table}"
    ).fetchone()
    return counts


def _exists(conn: sqlite3.Connection, table: str) -> bool:
    return (
        conn.execute(
            "SELECT 1 FROM sqlite_master WHERE type='table' AND name=?", (table,)
        ).fetchone()
        is not None
    )


def main(argv: list[str] | None = None) -> int:
    args = sys.argv[1:] if argv is None else argv
    if len(args) != 1:
        print("usage: python -m jarvie.tasks.migration_check <path-to-db>", file=sys.stderr)
        return 2
    source = Path(args[0])
    if not source.is_file():
        print(f"not a file: {source}", file=sys.stderr)
        return 2

    from . import store  # imported late so db.DB_PATH is redirected before any connection

    saved_path = db.DB_PATH
    try:
        return _run(source, store)
    finally:
        db.DB_PATH = saved_path


def _run(source: Path, store) -> int:
    with tempfile.TemporaryDirectory() as tmp:
        copy = Path(tmp) / "check.db"
        _copy(source, copy)
        db.DB_PATH = copy

        raw = sqlite3.connect(copy)
        if not _exists(raw, "deadlines"):
            raw.close()
            print("no deadlines table: nothing to migrate (fresh or already migrated)")
            return 0
        before = _counts(raw, "deadlines", "completed_at IS NOT NULL", "completed_at IS NULL")
        raw.close()

        try:
            with store._read() as conn:  # opening the store runs the migration
                after = _counts(conn, "tasks", "status = 'done'", "status = 'open'")
                legacy_left = _exists(conn, "deadlines")
        except Exception as e:  # the store already logged the type and row count
            print(f"migration failed: {type(e).__name__}; the source file was not touched")
            return 1

    print("before (deadlines):", before)
    print("after  (tasks):    ", after)
    print("deadlines table still exists:", legacy_left)
    ok = before == after and not legacy_left
    print("OK" if ok else "MISMATCH")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
