from datetime import UTC, datetime, timedelta
from pathlib import Path
from sqlite3 import IntegrityError

import pytest

from jarvie import db
from jarvie.memory import store
from jarvie.memory.store import (
    MemoryConflict,
    MemoryForgotten,
    MemoryNotFound,
    Source,
)

VOICE = Source("voice", "I always fly aisle seats")
PAST = datetime(2020, 1, 1, tzinfo=UTC)


@pytest.fixture(autouse=True)
def _db(temp_db):
    return temp_db


def _sql(query, *args):
    with store._read() as conn:
        return conn.execute(query, args).fetchall()


def _counts():
    return [
        _sql(f"SELECT COUNT(*) FROM {t}")[0][0]
        for t in ("memories", "memory_sources", "memory_revisions", "memories_fts")
    ]


def test_saved_memory_survives_reopening_the_database():
    memory_id = store.save("preference", "Prefers aisle seats", sources=[VOICE], key="seat")
    # Every call opens a fresh connection; also reopen the file from scratch.
    conn = db.connect()
    conn.close()
    m = store.get(memory_id)
    assert (m.summary, m.kind, m.scope, m.revision, m.status) == (
        "Prefers aisle seats",
        "preference",
        "global",
        1,
        "active",
    )
    assert m.sources[0].excerpt == "I always fly aisle seats"
    assert [x.id for x in store.list()] == [memory_id]


def test_stale_revision_raises_conflict_and_changes_nothing():
    memory_id = store.save("fact", "Lives in Boston", sources=[VOICE])
    assert store.correct(memory_id, "Lives in Newton", expected_revision=1, source=VOICE) == 2
    before = (store.get(memory_id), _counts())
    with pytest.raises(MemoryConflict):
        store.correct(memory_id, "Lives in Austin", expected_revision=1, source=VOICE)
    with pytest.raises(MemoryConflict):
        store.set_sensitive(memory_id, True, expected_revision=1)
    assert (store.get(memory_id), _counts()) == before
    assert before[0].summary == "Lives in Newton" and before[0].revision == 2


def test_correct_writes_revision_row_and_source():
    memory_id = store.save("fact", "Lives in Boston", sources=[VOICE])
    store.correct(
        memory_id, "Lives in Newton", expected_revision=1, source=Source("dashboard", "I moved")
    )
    rows = _sql("SELECT revision, prior_summary, change_source FROM memory_revisions")
    assert [tuple(r) for r in rows] == [(2, "Lives in Boston", "dashboard")]
    assert [s.origin for s in store.get(memory_id).sources] == ["dashboard"]
    assert _sql("SELECT COUNT(*) FROM memory_sources")[0][0] == 2  # the old one is kept, hidden


def test_forget_leaves_no_text_anywhere():
    memory_id = store.save(
        "fact", "Allergic to zorblax", sources=[Source("voice", "zorblax makes me sick")]
    )
    store.correct(
        memory_id,
        "Allergic to quuxberry",
        expected_revision=1,
        source=Source("voice", "quuxberry, not zorblax"),
    )
    keep = store.save("fact", "Likes tea", sources=[VOICE])
    store.forget(memory_id)

    dump = " ".join(
        str(tuple(r))
        for t in ("memories", "memory_sources", "memory_revisions", "memories_fts")
        for r in _sql(
            f"SELECT * FROM {t} WHERE {'memory_id' if t in ('memory_sources', 'memory_revisions') else 'rowid'} = ?",
            memory_id,
        )
    )
    assert "zorblax" not in dump and "quuxberry" not in dump
    assert _sql("SELECT status, summary FROM memories WHERE id = ?", memory_id)[0][:] == (
        "forgotten",
        "",
    )
    assert _sql("SELECT COUNT(*) FROM memory_sources WHERE memory_id = ?", memory_id)[0][0] == 0
    assert (
        _sql("SELECT COUNT(*) FROM memories_fts WHERE memories_fts MATCH 'quuxberry OR zorblax'")[
            0
        ][0]
        == 0
    )
    assert store.search("quuxberry") == [] and [m.id for m in store.search("tea")] == [keep]
    with pytest.raises(MemoryForgotten):
        store.get(memory_id)
    with pytest.raises(MemoryForgotten):
        store.correct(memory_id, "x", expected_revision=2, source=VOICE)
    store.forget(memory_id)  # idempotent
    with pytest.raises(MemoryNotFound):
        store.get(9999)


def test_failure_mid_mutation_rolls_back(monkeypatch):
    def boom(*args):
        raise RuntimeError("disk on fire")

    # context() so undoing the patch doesn't also undo the temp_db fixture's patch
    with monkeypatch.context() as patch:
        patch.setattr(store, "_add_sources", boom)
        with pytest.raises(RuntimeError):
            store.save("fact", "Lives in Boston", sources=[VOICE])
    assert _counts() == [0, 0, 0, 0]

    memory_id = store.save("fact", "Lives in Boston", sources=[VOICE])
    before = (store.get(memory_id), _counts())
    with monkeypatch.context() as patch:
        patch.setattr(store, "_add_sources", boom)
        with pytest.raises(RuntimeError):
            store.correct(memory_id, "Lives in Newton", expected_revision=1, source=VOICE)
    assert (store.get(memory_id), _counts()) == before
    assert [m.id for m in store.search("Boston")] == [memory_id]
    assert store.search("Newton") == []


def test_search_hides_forgotten_superseded_expired_and_sensitive():
    live = store.save("fact", "Cat named Miso", sources=[VOICE])
    old = store.save("fact", "Dog named Rex", sources=[VOICE])
    store.correct(old, "Dog named Max", expected_revision=1, source=VOICE)
    gone = store.save("fact", "Bird named Kiwi", sources=[VOICE])
    store.forget(gone)
    store.save("fact", "Fish named Bubbles", sources=[VOICE], expires_at=PAST)
    secret = store.save("fact", "Cat medication is zyrtec", sources=[VOICE], sensitive=True)

    assert {m.id for m in store.search("named")} == {live, old}
    assert (
        store.search("Rex") == [] and store.search("Kiwi") == [] and store.search("Bubbles") == []
    )
    assert [m.id for m in store.search("cat")] == [live]
    assert {m.id for m in store.search("cat", include_sensitive=True)} == {live, secret}
    assert secret not in [m.id for m in store.list()]
    assert secret in [m.id for m in store.list(include_sensitive=True)]
    with pytest.raises(MemoryNotFound):
        store.get(_sql("SELECT id FROM memories WHERE summary LIKE 'Fish%'")[0][0])

    store.set_sensitive(live, True, expected_revision=1)
    assert store.search("Miso") == []


def test_future_expiry_is_still_visible_and_odd_queries_are_safe():
    memory_id = store.save(
        "decision", "Use pytest", sources=[VOICE], expires_at=datetime.now(UTC) + timedelta(days=1)
    )
    for syntax in ('pytest" OR (', "NOT pytest", "summary:pytest", "NEAR(pytest", "-pytest^*"):
        assert [m.id for m in store.search(syntax)] == [memory_id]
    for no_match in ('" OR (', "*", "NOT"):
        assert store.search(no_match) == []
    assert [m.id for m in store.search("pytest")] == [memory_id]
    assert store.search("   ") == []


def test_search_matches_any_word_and_prefixes():
    tea = store.save("preference", "Likes Taiwanese Professional Tea", sources=[VOICE])
    food = store.save("preference", "Enjoys Taiwanese food", sources=[VOICE])
    store.save("fact", "Has a sister", sources=[VOICE])

    for query in ("Taiwan tea", "Taiwan tea zebra", "what's Taiwan's tea"):
        assert [m.id for m in store.search(query)] == [tea, food]  # more words first
    assert store.search("Ta") == []  # under 3 letters: whole words only


def test_search_matches_prefixes_across_similar_words():
    # recall_memory relies on this being loose and does its own whole-word check.
    hiv = store.save("fact", "HIV test was negative", sources=[VOICE])
    hives = store.save("fact", "Hives testing confirmed a shellfish allergy", sources=[VOICE])
    assert {m.id for m in store.search("hiv test")} == {hiv, hives}


def test_one_active_memory_per_key():
    first = store.save("fact", "Name is Alex", sources=[VOICE], key="name")
    with pytest.raises(MemoryConflict):
        store.save("fact", "Name is Al", sources=[VOICE], key="name")
    assert _counts()[0] == 1
    store.forget(first)
    store.save("fact", "Name is Al", sources=[VOICE], key="name")


def test_legacy_facts_table_is_untouched():
    with db.connect() as conn:
        conn.execute("CREATE TABLE facts (key TEXT PRIMARY KEY, value TEXT, updated_at TEXT)")
        conn.execute("INSERT INTO facts (key, value) VALUES ('existing', 'keep me')")
    memory_id = store.save("fact", "Likes tea", sources=[VOICE])
    store.correct(memory_id, "Likes coffee", expected_revision=1, source=VOICE)
    store.forget(memory_id)
    with db.connect() as conn:
        assert [tuple(r) for r in conn.execute("SELECT key, value, updated_at FROM facts")] == [
            ("existing", "keep me", None)
        ]


def test_input_validation():
    with pytest.raises(ValueError):
        store.save("opinion", "x", sources=[VOICE])
    with pytest.raises(ValueError):
        store.save("fact", "x", sources=[])
    with pytest.raises(ValueError):
        store.save("fact", "x", sources=[Source("email", "hi")])
    with pytest.raises(ValueError):
        store.save("fact", "x", sources=[VOICE], expires_at=datetime(2030, 1, 1))
    assert _counts() == [0, 0, 0, 0]


def test_search_returns_only_sources_for_the_current_summary():
    memory_id = store.save(
        "fact", "I live in Boston", sources=[Source("voice", "I live in Boston")]
    )
    store.correct(
        memory_id,
        "I live in Newton",
        expected_revision=1,
        source=Source("voice", "I moved to Newton"),
    )

    (found,) = store.search("Newton")
    assert [s.excerpt for s in found.sources] == ["I moved to Newton"]
    assert [s.excerpt for s in store.get(memory_id).sources] == ["I moved to Newton"]


def test_search_is_one_snapshot_across_a_concurrent_change(monkeypatch):
    memory_id = store.save("fact", "I live in Boston", sources=[Source("voice", "public excerpt")])
    real_decode = store._decode

    def decode_after_other_writer(conn, row):
        monkeypatch.setattr(store, "_decode", real_decode)
        revision = store.set_sensitive(memory_id, True, expected_revision=1)
        store.correct(
            memory_id,
            "I live in Newton",
            expected_revision=revision,
            source=Source("voice", "secret excerpt"),
        )
        return real_decode(conn, row)

    monkeypatch.setattr(store, "_decode", decode_after_other_writer)
    (found,) = store.search("Boston")

    assert [s.excerpt for s in found.sources] == ["public excerpt"]
    assert store.search("Boston") == [] and store.search("Newton") == []


def test_nul_in_query_is_safe():
    memory_id = store.save("fact", "I drink tea", sources=[VOICE])
    assert [m.id for m in store.search("tea\x00")] == [memory_id]
    assert store.search("\x00") == []


def test_forgotten_text_is_gone_from_the_database_and_wal_files():
    word = "zqxsecretword"
    for i in range(30):
        store.save("fact", f"filler memory number {i} about topic{i}", sources=[VOICE])
    doomed = store.save("fact", f"{word} lives here", sources=[Source("voice", f"my {word}")])
    store.forget(doomed)

    blocks = b"".join(r[0] for r in _sql("SELECT block FROM memories_fts_data"))
    assert word.encode() not in blocks
    raw = b"".join(
        p.read_bytes() for p in (Path(db.DB_PATH), Path(f"{db.DB_PATH}-wal")) if p.exists()
    )
    assert raw.count(word.encode()) == 0


def test_search_ties_come_back_newest_first():
    a = store.save("fact", "tea is good", sources=[VOICE])
    b = store.save("fact", "tea is good", sources=[VOICE])
    assert [m.id for m in store.search("tea")] == [b, a]


def _disk_copies(word):
    files = (Path(db.DB_PATH), Path(f"{db.DB_PATH}-wal"))
    return sum(p.read_bytes().count(word.encode()) for p in files if p.exists())


def test_forget_reports_a_blocked_checkpoint_and_a_retry_finishes_it():
    word = "zqxblockedword"
    for i in range(30):
        store.save("fact", f"filler memory number {i} about topic{i}", sources=[VOICE])
    reader = db.connect()
    reader.execute("BEGIN")
    reader.execute("SELECT COUNT(*) FROM memories").fetchone()  # pins the WAL from here on
    try:
        doomed = store.save("fact", f"{word} lives here", sources=[Source("voice", f"my {word}")])
        assert store.forget(doomed) is False
        assert Path(f"{db.DB_PATH}-wal").read_bytes().count(word.encode()) > 0
    finally:
        reader.rollback()
        reader.close()

    assert store.forget(doomed) is True  # already forgotten: still finishes the checkpoint
    assert _disk_copies(word) == 0
    assert len(store.search("filler")) == 10


def test_non_key_integrity_errors_are_not_reported_as_key_conflicts(monkeypatch):
    def boom(*args):
        raise IntegrityError("FOREIGN KEY constraint failed")

    monkeypatch.setattr(store, "_add_sources", boom)
    with pytest.raises(IntegrityError):
        store.save("fact", "Lives in Boston", sources=[VOICE])


def test_expiry_before_year_1000_is_stored_with_a_4_digit_year():
    store.save("fact", "Ancient fish", sources=[VOICE], expires_at=datetime(999, 1, 1, tzinfo=UTC))
    assert _sql("SELECT expires_at FROM memories")[0][0].startswith("0999-01-01T")
    assert store.search("fish") == []
