import asyncio
import re
import threading
from datetime import datetime
from pathlib import Path
from types import SimpleNamespace

import pytest
from pipecat.processors.aggregators.llm_context import LLMContext

from jarvie.memory import store
from jarvie.memory.intent import mark_injected
from jarvie.memory.tools import (
    MEMORY_TOOLS,
    correct_memory,
    forget_memory,
    recall_memory,
    remember,
)

pytestmark = pytest.mark.usefixtures("temp_db")


def call(tool, context, **kwargs):
    results = []

    async def result_callback(result):
        results.append(result)

    params = SimpleNamespace(context=context, result_callback=result_callback)
    asyncio.run(tool(params, **kwargs))
    assert len(results) == 1
    return results[0]


def say(context, text, role="user"):
    context.add_message({"role": role, "content": text})


def greeted():
    context = LLMContext(messages=[])
    greeting = {"role": "user", "content": "Please introduce yourself."}
    context.add_message(greeting)
    mark_injected(context, greeting)
    return context


def save(context, summary, sensitive=False):
    say(context, f"remember: {summary}")
    return call(remember, context, summary=summary, kind="preference", sensitive=sensitive)


def test_save_reopen_recall_correct_forget():
    context = greeted()
    say(context, "I like oat milk.")
    say(context, "Model text that must not be a source.", role="assistant")
    say(context, "Remember that.")
    saved = call(remember, context, summary="Likes oat milk", kind="preference", sensitive=False)
    assert saved["summary"] == "Likes oat milk"

    later = greeted()  # a new session against the same database
    [found] = call(recall_memory, later, query="oat")["memories"]
    assert found["id"] == saved["id"]
    assert "source_excerpt" not in found
    [source] = store.get(found["id"]).sources
    assert (source.origin, source.excerpt) == ("voice", "I like oat milk.\nRemember that.")

    say(later, "Actually it's soy milk.")
    fixed = call(
        correct_memory,
        later,
        id=found["id"],
        new_summary="Likes soy milk",
        expected_revision=found["revision"],
    )
    assert fixed["corrected"] and fixed["revision"] == 2
    [found] = call(recall_memory, later, query="soy")["memories"]
    assert "source_excerpt" not in found
    [source] = store.get(found["id"]).sources
    assert source.excerpt == "Actually it's soy milk."

    assert call(forget_memory, later, id=found["id"]) == {
        "forgotten": True,
        "cleanup_pending": False,
    }
    gone = call(recall_memory, later, query="soy")
    assert gone["no_direct_match"] is True and gone["memories"] == []


def test_remember_needs_new_user_turns():
    context = greeted()
    args = {"summary": "Likes tea", "kind": "preference", "sensitive": False}
    assert call(remember, context, **args)["saved"] is False
    say(context, "remember I like tea")
    assert call(remember, context, **args)["saved"] is True
    assert call(remember, context, **args)["saved"] is False
    assert len(store.list()) == 1


def test_failed_save_keeps_the_turns():
    context = greeted()
    say(context, "remember I like tea")
    assert not call(remember, context, summary="Likes tea", kind="wish", sensitive=False)["saved"]
    assert call(remember, context, summary="Likes tea", kind="fact", sensitive=False)["saved"]


def test_default_recall_withholds_sensitive_text():
    context = greeted()
    saved = save(context, "Takes insulin daily", sensitive=True)
    assert saved["summary"] == "Takes insulin daily"
    for query in ("insulin", ""):
        result = call(recall_memory, context, query=query)
        assert result["memories"] == [{"id": saved["id"], "revision": 1, "sensitive": True}]
        assert "include_sensitive=true" in result["note"]
        assert "insulin" not in str(result).lower()


def test_direct_ask_returns_sensitive_summary_only_with_a_query():
    context = greeted()
    saved = save(context, "Takes insulin daily", sensitive=True)
    [found] = call(recall_memory, context, query="insulin", include_sensitive=True)["memories"]
    assert found == {
        "id": saved["id"],
        "revision": 1,
        "sensitive": True,
        "summary": "Takes insulin daily",
    }
    for query in ("", "  "):
        refused = call(recall_memory, context, query=query, include_sensitive=True)
        assert "error" in refused and "insulin" not in str(refused).lower()


def test_sensitive_text_unlocks_only_the_clear_best_match():
    context = greeted()
    insulin = save(context, "Insulin dose is 10 units", sensitive=True)["id"]
    save(context, "Antidepressant dose was reduced", sensitive=True)

    # Spoken extras ("whats my", "right now") don't block the match.
    for query in ("insulin dose", "whats my insulin dose right now"):
        result = call(recall_memory, context, query=query, include_sensitive=True)
        assert [m["id"] for m in result["memories"] if "summary" in m] == [insulin]
        assert "Antidepressant" not in str(result) and "note" not in result

    # One shared generic word is not enough.
    result = call(recall_memory, context, query="dose change", include_sensitive=True)
    assert not any("summary" in m for m in result["memories"])
    assert "Do not guess" in result["note"]


def test_tied_sensitive_matches_stay_withheld():
    context = greeted()
    save(context, "Insulin dose is 10 units", sensitive=True)
    save(context, "Insulin dose was 5 units last year", sensitive=True)
    result = call(recall_memory, context, query="insulin dose", include_sensitive=True)
    assert not any("summary" in m for m in result["memories"])
    assert "which one" in result["note"] and "units" not in str(result)


def test_sensitive_text_is_never_unlocked_by_prefix():
    context = greeted()
    pin = save(context, "PIN code is 4821", sensitive=True)["id"]
    pinball = save(context, "Pinball codes unlock a bonus round", sensitive=True)["id"]

    result = call(recall_memory, context, query="PIN code", include_sensitive=True)
    memories = {m["id"]: m for m in result["memories"]}
    assert memories[pin]["summary"] == "PIN code is 4821"
    assert memories[pinball] == {"id": pinball, "revision": 1, "sensitive": True}
    for word in ("pinball", "codes", "unlock", "bonus", "round"):
        assert word not in str(result).lower()


def test_no_match_is_flagged_even_with_nothing_to_offer():
    context = greeted()
    save(context, "Takes insulin daily", sensitive=True)
    result = call(recall_memory, context, query="zebra")
    assert result["no_direct_match"] is True and result["memories"] == []


def test_correct_and_forget_sensitive_memory():
    context = greeted()
    saved = save(context, "Takes insulin daily", sensitive=True)
    say(context, "change it to twice daily")
    fixed = call(
        correct_memory,
        context,
        id=saved["id"],
        new_summary="Takes insulin twice daily",
        expected_revision=1,
    )
    assert fixed["corrected"] and fixed["summary"] == "Takes insulin twice daily"
    assert store.get(saved["id"]).sensitive
    assert call(forget_memory, context, id=saved["id"])["forgotten"]
    assert store.list(include_sensitive=True) == []


def test_stale_revision_changes_nothing():
    context = greeted()
    saved = save(context, "Likes tea")
    say(context, "no, coffee")
    result = call(
        correct_memory, context, id=saved["id"], new_summary="Likes coffee", expected_revision=7
    )
    assert result["conflict"] and not result["corrected"]
    memory = store.get(saved["id"])
    assert (memory.summary, memory.revision) == ("Likes tea", 1)


def test_ambiguous_query_returns_all_candidates():
    context = greeted()
    ids = {save(context, s)["id"] for s in ("Likes green tea", "Dislikes black tea")}
    assert {m["id"] for m in call(recall_memory, context, query="tea")["memories"]} == ids


def test_ambiguous_sensitive_query_returns_all_candidates_without_text():
    context = greeted()
    ids = {
        save(context, s, sensitive=True)["id"]
        for s in ("Takes medication for asthma", "Takes medication for migraines")
    }
    found = call(recall_memory, context, query="medication")["memories"]
    assert sorted(found, key=lambda m: m["id"]) == [
        {"id": i, "revision": 1, "sensitive": True} for i in sorted(ids)
    ]


def test_no_match_falls_back_to_recent_non_sensitive_memories():
    context = greeted()
    ids = [save(context, f"Likes thing number {i}")["id"] for i in range(21)]
    save(context, "Takes insulin daily", sensitive=True)
    for include_sensitive in (False, True):
        result = call(recall_memory, context, query="zebra", include_sensitive=include_sensitive)
        assert result["found"] is False and result["no_direct_match"] is True
        assert result["note"] == (
            "No direct match. These are recent memories; use one only if it is clearly "
            "what the user means."
        )
        assert [m["id"] for m in result["memories"]] == ids[:0:-1]
        assert set(result["memories"][0]) == {"id", "revision", "summary"}
        assert "insulin" not in str(result)


def test_blocked_cleanup_is_reported_as_pending(monkeypatch):
    monkeypatch.setattr(store, "forget", lambda memory_id: False)
    result = call(forget_memory, greeted(), id=1)
    assert result["cleanup_pending"] is True
    assert "cleanup will finish shortly" in result["tell_user"]


def test_forget_does_not_block_the_event_loop(monkeypatch):
    loop_ran = threading.Event()
    monkeypatch.setattr(store, "forget", lambda memory_id: loop_ran.wait(timeout=2))
    results = []

    async def result_callback(result):
        results.append(result)

    async def tick():
        loop_ran.set()

    async def run():
        params = SimpleNamespace(context=greeted(), result_callback=result_callback)
        await asyncio.gather(forget_memory(params, id=1), tick())

    asyncio.run(run())
    assert results == [{"forgotten": True, "cleanup_pending": False}]


def test_unknown_id():
    assert call(forget_memory, greeted(), id=99)["forgotten"] is False


def test_prompt_spells_out_the_next_seven_days_across_new_year():
    import bot  # safe: conftest stubs load_dotenv, so no .env is read

    text = bot.system_instruction(datetime(2026, 12, 27, 17, 5))
    assert "Today is Sunday, December 27, 2026 (2026-12-27). " in text
    assert "This conversation started at 17:05; " in text
    assert (
        "The next seven days are Monday 2026-12-28, Tuesday 2026-12-29, "
        "Wednesday 2026-12-30, Thursday 2026-12-31, Friday 2027-01-01, "
        "Saturday 2027-01-02, Sunday 2027-01-03. "
    ) in text


def test_bot_registers_tools_and_guidance():
    source = (Path(__file__).parents[1] / "bot.py").read_text()
    assert "*MEMORY_TOOLS" in source
    assert LLMContext(messages=[], tools=MEMORY_TOOLS).tools
    import bot  # safe: conftest stubs load_dotenv, so no .env is read

    assert "system_instruction=system_instruction(datetime.now(TZ))" in source
    text = bot.system_instruction(datetime(2026, 1, 5))
    assert "say the saved summary in one short line" in text
    # A field test read "Remember how I liked…" as a save and denied having past sessions.
    assert "call recall_memory before asking them to repeat it" in text
    assert "never say you can't access past sessions" in text
    # Every sentence about sensitivity, exactly: a new or reworded one that changes when
    # Jarvie may ask has to be reviewed here.
    assert [s for s in re.split(r"(?<=\.) ", text) if "sensitiv" in s] == [
        "If what they want remembered sounds sensitive (health, finances, relationships, "
        "credentials, location), ask once whether to mark it sensitive before saving.",
        "Never ask about sensitivity at any other time, including the greeting.",
        "Never bring up a sensitive memory on your own, including in the greeting.",
        # A live eval run asked to mark an already-saved memory when asked about it.
        "When they do, call recall_memory with include_sensitive and their words, then "
        "answer; it is already saved, so don't ask about marking it sensitive.",
        # A live eval run offered to remember an insulin refill and mark it sensitive.
        "Never offer to remember anything about health, medication, finances, "
        "relationships, credentials, or location; for those, just reply, without "
        "mentioning remembering or sensitivity.",
    ]
    for rule in (
        "mentions in passing, without asking you to remember it, a lasting preference",
        "When they ask you to remember something, save it right away; don't ask them to "
        "confirm first.",
        "('I hate early meetings')",
        "asking in a few words whether to remember it, and save it only if they say yes.",
        "Don't offer for a one-off event, a hypothetical, or something you already know.",
        "Offer at most once per topic in a session, and don't offer again after a no.",
        "Never offer during the greeting.",
    ):
        assert rule in text
    assert "Say one only when the user directly asks about it." in text


def test_related_recall_cache_and_privacy(monkeypatch):
    import numpy as np

    from jarvie.memory import embeddings

    calls = []
    main = threading.get_ident()

    class Model:
        def embed(self, texts):
            assert threading.get_ident() != main
            calls.append(texts)
            if texts == ["invalid"]:
                return iter([np.array([np.nan, 0])])
            return iter(np.array([[1, 0] for _ in texts], dtype="f"))

    monkeypatch.setenv("JARVIE_MEMORY_MODEL_CACHE", "fake")
    monkeypatch.setattr(embeddings, "_model", lambda cache: Model())
    source = store.Source("voice", "private source")
    mid = store.save("preference", "oat milk", sources=[source])
    store.save("fact", "secret", sources=[source], sensitive=True)

    def lookup(query="dairy"):
        return call(recall_memory, greeted(), query=query)["memories"]

    assert lookup() == [{"id": mid, "revision": 1, "summary": "oat milk", "related": True}]
    assert lookup("oat") == [{"id": mid, "revision": 1, "summary": "oat milk"}]
    assert calls == [["oat milk"], ["dairy"], ["oat"]]
    assert not call(recall_memory, greeted(), query="invalid")["found"]
    store.correct(mid, "soy milk", expected_revision=1, source=source)
    assert lookup()[0]["summary"] == "soy milk"
    assert calls[-2] == ["soy milk"]
    store.set_sensitive(mid, True, expected_revision=2)
    assert lookup() == []
    with store._read() as conn:
        assert not conn.execute("SELECT * FROM memory_embeddings").fetchall()
    store.set_sensitive(mid, False, expected_revision=3)
    assert lookup()[0]["revision"] == 4
    store.forget(mid)
    with store._read() as conn:
        assert not conn.execute("SELECT * FROM memory_embeddings").fetchall()


def test_related_recall_failure_and_concurrent_forget(monkeypatch):
    from jarvie.memory import embeddings

    source = store.Source("voice", "synthetic")
    mid = store.save("fact", "Neovim", sources=[source])
    monkeypatch.setenv("JARVIE_MEMORY_MODEL_CACHE", "fake")

    def unavailable(cache):
        raise ImportError()

    monkeypatch.setattr(embeddings, "_model", unavailable)
    assert call(recall_memory, greeted(), query="Neovim")["found"]

    def stale(query, cache):
        store.forget(mid)
        return [(mid, 1)]

    monkeypatch.setattr(embeddings, "related", stale)
    assert not call(recall_memory, greeted(), query="Neovim")["found"]


@pytest.mark.parametrize(
    ("scores", "expected"),
    [
        ([0.35], []),
        ([0.35, float("-inf")], []),
        ([0.35, 0.1], [0]),
        ([float("inf"), float("inf"), 0.9], [2]),
        ([float("nan"), float("nan"), 0.9], [2]),
    ],
)
def test_related_ranks_only_finite_scores(monkeypatch, scores, expected):
    import numpy as np

    from jarvie.memory import embeddings

    source = store.Source("voice", "synthetic")
    ids = [store.save("fact", f"memory {i}", sources=[source]) for i in range(len(scores))]
    vectors = {f"memory {i}": [score] for i, score in enumerate(scores)} | {"query": [1.0]}

    class Model:
        def embed(self, texts):
            return iter(np.array([vectors[t] for t in texts], dtype="f"))

    monkeypatch.setattr(embeddings, "_model", lambda cache: Model())
    assert embeddings.related("query", "fake") == [(ids[i], 1) for i in expected]
