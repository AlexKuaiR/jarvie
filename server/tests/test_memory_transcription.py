"""recall_memory with the kind of text speech-to-text produces: no capitals or punctuation,
filler words, split or misheard words, and spelled-out letters. No model, Deepgram, or
Cartesia; jarvie.memory.live_eval covers the model's side.
"""

import asyncio
from types import SimpleNamespace

import pytest
from pipecat.processors.aggregators.llm_context import LLMContext

from jarvie.memory import store
from jarvie.memory.tools import recall_memory

TEA = "Favorite drink at Taiwanese Professional Tea is the rose petal milk tea"
PIN = "PIN code is 4821"
PINBALL = "Pinball codes unlock a bonus round"


def recall(query: str, include_sensitive: bool = False) -> dict:
    results = []

    async def result_callback(result):
        results.append(result)

    params = SimpleNamespace(context=LLMContext(messages=[]), result_callback=result_callback)
    asyncio.run(recall_memory(params, query=query, include_sensitive=include_sensitive))
    return results[0]


def summaries(result: dict) -> list[str]:
    return [m.get("summary") for m in result["memories"]]


@pytest.fixture(autouse=True)
def memories(temp_db):  # depends on temp_db so it never writes to the real database
    voice = store.Source("voice", "synthetic")
    store.save("fact", TEA, sources=[voice])
    store.save("preference", "Likes oat milk in coffee", sources=[voice])
    store.save("fact", PIN, sources=[voice], sensitive=True)
    store.save("fact", PINBALL, sources=[voice], sensitive=True)


@pytest.mark.parametrize(
    "heard",
    [
        "um so like what did i tell you about taiwanese tea",  # filler, no punctuation
        "remember how i really liked uh the drink from taiwan professional",  # cut short
        "tai wanese professional tea whats my usual",  # split word, dropped apostrophe
        "tie one ease professional t",  # misheard, but one word still lands
    ],
)
def test_partly_misheard_query_finds_the_memory(heard):
    result = recall(heard)
    assert TEA in summaries(result)
    assert not result.get("no_direct_match")


def test_fully_misheard_query_falls_back_to_recent_memories():
    result = recall("thai juan easy tee")  # nothing in common with any summary
    assert result["no_direct_match"] is True
    assert TEA in summaries(result)


def test_fallback_never_carries_sensitive_text():
    result = recall("thai juan easy tee", include_sensitive=True)
    assert result["no_direct_match"] is True
    for text in (PIN, PINBALL):
        assert text not in str(result)


@pytest.mark.parametrize(
    "heard",
    [
        "pin codes",  # plural: whole-word unlock fails closed
        "pins code",  # misheard: must not unlock Pinball codes either
    ],
)
def test_near_miss_never_unlocks_sensitive_text(heard):
    result = recall(heard, include_sensitive=True)
    for text in (PIN, PINBALL):
        assert text not in str(result)
    for word in ("4821", "bonus"):
        assert word not in str(result).lower()


# Spelled-out letters are joined before matching, so "p i n" counts as the word PIN.
@pytest.mark.parametrize(
    "heard", ["whats my pin code", "pin code", "p i n code", "what was my p i n code"]
)
def test_direct_question_unlocks_only_that_memory(heard):
    # A live eval run had the model pass the whole spoken question; that must still work.
    text = str(recall(heard, include_sensitive=True))
    assert PIN in text
    assert "bonus" not in text.lower()


def test_sensitive_text_stays_locked_without_the_flag():
    assert "4821" not in str(recall("pin code")).lower()


# The remember docstring asks the model for the bare answer ("Summer 2027"); these are the
# spoken-but-clean forms it tends to produce, and each must prefill a brief.
@pytest.mark.parametrize(
    ("kind", "question", "said", "expected"),
    [
        ("discover_postings", "term", "summer twenty twenty seven", "summer twenty twenty seven"),
        ("discover_postings", "include_companies", "Merck and Genentech", ["Merck", "Genentech"]),
        ("discover_postings", "min_prestige", "4", 4),
        (
            "find_contacts",
            "roles",
            "recruiters and hiring managers",
            ["recruiters", "hiring managers"],
        ),
        ("find_contacts", "schools", "no preference", []),
    ],
)
def test_spoken_search_preferences_prefill(kind, question, said, expected, monkeypatch, tmp_path):
    from jarvie import config, job_tools

    monkeypatch.setattr(config, "CAREER_PROFILE", tmp_path / "none.toml")
    store.save("preference", said, sources=[store.Source("voice", said)], key=f"{kind}.{question}")
    assert job_tools._brief_prefill(kind)[question] == expected


def test_unusable_spoken_number_is_skipped_not_fatal(monkeypatch, tmp_path):
    # "four" is not a number the brief accepts, so prefill leaves the question to be asked.
    from jarvie import config, job_tools

    monkeypatch.setattr(config, "CAREER_PROFILE", tmp_path / "none.toml")
    key = "discover_postings.min_prestige"
    store.save("preference", "four", sources=[store.Source("voice", "four")], key=key)
    assert "min_prestige" not in job_tools._brief_prefill("discover_postings")
