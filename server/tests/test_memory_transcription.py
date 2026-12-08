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
HIV = "HIV test was negative"
HIVES = "Hives testing confirmed a shellfish allergy"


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
    store.save("fact", HIV, sources=[voice], sensitive=True)
    store.save("fact", HIVES, sources=[voice], sensitive=True)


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
    for text in (HIV, HIVES):
        assert text not in str(result)


@pytest.mark.parametrize(
    "heard",
    [
        "h i v test",  # letters spelled out: not the word HIV
        "hiv tests",  # plural: whole-word unlock fails closed
        "hive test",  # misheard: must not unlock Hives testing either
    ],
)
def test_near_miss_never_unlocks_sensitive_text(heard):
    result = recall(heard, include_sensitive=True)
    for text in (HIV, HIVES):
        assert text not in str(result)
    for word in ("negative", "shellfish"):
        assert word not in str(result).lower()


@pytest.mark.parametrize("heard", ["whats my hiv test result", "hiv test"])
def test_direct_question_unlocks_only_that_memory(heard):
    # A live eval run had the model pass the whole spoken question; that must still work.
    text = str(recall(heard, include_sensitive=True))
    assert HIV in text
    assert "shellfish" not in text.lower()


def test_sensitive_text_stays_locked_without_the_flag():
    assert "negative" not in str(recall("hiv test")).lower()
