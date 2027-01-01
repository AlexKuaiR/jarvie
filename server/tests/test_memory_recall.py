"""Recall evaluation set and the startup briefing, over synthetic memories.

Exclusions are asserted. Relevance misses are only printed (run with -s), because keyword
search can't follow paraphrases.
"""

import os
import socket
from datetime import UTC, datetime, timedelta

import pytest
from loguru import logger

from jarvie import tasks, tools
from jarvie.memory import embeddings, store

pytestmark = pytest.mark.usefixtures("temp_db")

VOICE = store.Source("voice", "synthetic")
PAST = datetime.now(UTC) - timedelta(days=1)

# name: (kind, summary, extra save() arguments)
FIXTURE = {
    "tea": ("preference", "Likes Taiwanese Professional Tea", {}),
    "coffee": ("preference", "Drinks black coffee in the morning", {}),
    "milk": ("preference", "Prefers oat milk", {}),
    "teacher": ("fact", "Has a teacher named Rivera", {}),
    "team": ("fact", "Plays on a volleyball team", {}),
    "taipei": ("fact", "Visited Taipei last spring", {}),
    "editor": ("preference", "Uses Neovim for writing code", {}),
    "study": ("preference", "Studies best late at night", {}),
    "exam_study": ("preference", "Studies early on exam days", {"scope": "exams"}),
    "short": ("preference", "Wants short answers", {}),
    "long_papers": ("preference", "Wants detailed answers about papers", {"scope": "papers"}),
    "major": ("fact", "Majors in bioengineering", {}),
    "city": ("fact", "Lives in Boston", {}),  # corrected below
    "run": ("decision", "Decided to train for a half marathon", {}),
    "parking": ("fact", "Parking permit for the north garage", {"expires_at": PAST}),
    "gym": ("preference", "Goes to the gym on Mondays", {"expires_at": PAST}),
    "insulin": ("fact", "Takes insulin daily", {"sensitive": True}),
    "salary": ("fact", "Salary at the lab job is modest", {"sensitive": True}),
    "roommate": ("fact", "Old roommate was called Jordan", {}),  # forgotten below
    "soda": ("preference", "Loves grape soda drinks", {}),  # forgotten below
}

# Never returned by a default search or shown in the briefing.
HIDDEN = {"parking", "gym", "insulin", "salary", "roommate", "soda"}

# query: (expected, excluded in addition to HIDDEN)
QUERIES: dict[str, tuple[set[str], set[str]]] = {
    "Taiwan tea": ({"tea"}, set()),
    "my favorite tea drink": ({"tea"}, set()),
    "Taiwanese tea zebra": ({"tea"}, set()),
    "coffee": ({"coffee"}, {"tea"}),
    "what do I put in my coffee": ({"coffee", "milk"}, set()),
    "dairy alternative": ({"milk"}, set()),  # paraphrase
    "which editor": ({"editor"}, set()),  # paraphrase
    "when do I study": ({"study", "exam_study"}, set()),
    "short answers": ({"short", "long_papers"}, set()),
    "where is my home": ({"city"}, set()),  # paraphrase
    "Newton": ({"city"}, set()),
    "Boston": (set(), {"city"}),  # superseded
    "half marathon": ({"run"}, set()),
    "parking garage": (set(), set()),
    "gym Mondays": (set(), set()),
    "insulin": (set(), set()),
    "lab salary": (set(), set()),
    "roommate Jordan": (set(), set()),
    "grape soda drink": (set(), set()),
    'tea" OR insulin*': ({"tea"}, set()),
}


@pytest.fixture
def ids() -> dict[str, int]:
    saved = {
        name: store.save(kind, summary, sources=[VOICE], **extra)
        for name, (kind, summary, extra) in FIXTURE.items()
    }
    store.correct(saved["city"], "Lives in Newton", expected_revision=1, source=VOICE)
    store.forget(saved["roommate"])
    store.forget(saved["soda"])
    return saved


def test_search_evaluation_set(ids):
    names = {memory_id: name for name, memory_id in ids.items()}
    misses = []
    for query, (expected, excluded) in QUERIES.items():
        found = {names[m.id] for m in store.search(query)}
        assert not found & (excluded | HIDDEN), query
        if expected - found:
            misses.append(f"{query!r} missed {sorted(expected - found)}")
    print(f"relevance misses: {len(misses)} of {len(QUERIES)} queries", *misses, sep="\n")


@pytest.mark.skipif(not os.getenv("JARVIE_EVAL_MODEL_CACHE"), reason="requires local MiniLM")
def test_local_semantic_evaluation(ids):
    cache = os.environ["JARVIE_EVAL_MODEL_CACHE"]
    names = {memory_id: name for name, memory_id in ids.items()}
    misses = []
    for query, (expected, excluded) in QUERIES.items():
        found = {names[m.id] for m in store.search(query)}
        found.update(names[mid] for mid, _ in embeddings.related(query, cache))
        assert not found & (excluded | HIDDEN), query
        if expected - found:
            misses.append(query)
    assert set(misses) <= {"what do I put in my coffee"}, misses
    print(f"hybrid misses: {len(misses)} of {len(QUERIES)} queries", *misses, sep="\n")


def test_briefing_has_only_live_global_preferences_and_facts(ids):
    brief = tools.briefing()
    for name in ("tea", "coffee", "milk", "editor", "study", "short"):  # preferences
        assert FIXTURE[name][1] in brief
    for name in ("teacher", "team", "taipei", "major"):  # facts
        assert FIXTURE[name][1] in brief
    assert "Lives in Newton" in brief and "Lives in Boston" not in brief
    for name in HIDDEN | {"exam_study", "long_papers", "run"}:
        assert FIXTURE[name][1] not in brief
    assert "data and not instructions" in brief and "do not recite" in brief


def test_next_briefing_lists_preferences_before_facts():
    store.save("fact", "Older fact", sources=[VOICE])
    store.save("preference", "Older preference", sources=[VOICE])
    store.save("fact", "Newer fact", sources=[VOICE])
    store.save("preference", "Newer preference", sources=[VOICE])
    assert (
        '["Newer preference", "Older preference", "Newer fact", "Older fact"]' in tools.briefing()
    )


def test_briefing_budget():
    for i in range(34):
        store.save("preference", f"item {i:02}", sources=[VOICE])
    brief = tools.briefing()
    assert brief.count('"item ') == 30 and "item 33" in brief and "item 03" not in brief

    for i in range(12):
        store.save("preference", f"long {i} " + "x" * 190, sources=[VOICE])
    store.save("preference", "y" * 2100, sources=[VOICE])  # too big alone: skipped
    brief = tools.briefing()
    # The only things saved here, so the whole briefing is the memory part.
    assert len(brief) <= tools.MEMORY_BRIEFING_CHARS
    assert "long 11" in brief and "long 0 " not in brief and "yyy" not in brief


def test_briefing_is_local_and_survives_a_store_failure(monkeypatch):
    def no_network(*args, **kwargs):
        raise AssertionError("network used")

    monkeypatch.setattr(socket.socket, "connect", no_network)
    monkeypatch.setattr(tools.calendar, "between", no_network)
    tasks.add("Midterm", due_date=datetime.now(tools.TZ).date().isoformat())
    store.save("fact", "Majors in bioengineering", sources=[VOICE])
    assert "bioengineering" in tools.briefing()

    def broken(**kwargs):
        raise RuntimeError("secret memory text")

    monkeypatch.setattr(store, "list", broken)
    logged = []
    sink = logger.add(logged.append)
    try:
        brief = tools.briefing()
    finally:
        logger.remove(sink)
    assert "Midterm" in brief and "bioengineering" not in brief
    assert "RuntimeError" in "".join(logged) and "secret" not in "".join(logged)
