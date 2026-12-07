import pytest
from pipecat.processors.aggregators.llm_context import LLMContext

from jarvie.memory.intent import mark_injected, mark_saved, user_turns_since_last_save


@pytest.fixture(autouse=True)
def _db(temp_db):
    return temp_db


def _context_with_greeting() -> LLMContext:
    ctx = LLMContext([{"role": "system", "content": "You are Jarvie."}])
    greeting = {"role": "user", "content": "Please introduce yourself.\nBriefing: 3 emails"}
    ctx.add_message(greeting)
    mark_injected(ctx, greeting)
    return ctx


def test_only_the_injected_greeting_gives_no_turns():
    assert user_turns_since_last_save(_context_with_greeting()) == []


def test_assistant_tool_and_briefing_text_are_excluded():
    ctx = _context_with_greeting()
    ctx.add_message({"role": "assistant", "content": "Hello! You have 3 emails."})
    ctx.add_message({"role": "user", "content": "remember I like aisle seats"})
    ctx.add_message({"role": "assistant", "content": None, "tool_calls": []})
    ctx.add_message({"role": "tool", "tool_call_id": "1", "content": "saved"})
    assert user_turns_since_last_save(ctx) == ["remember I like aisle seats"]


def test_mark_saved_hides_earlier_turns_but_not_new_ones():
    ctx = _context_with_greeting()
    ctx.add_message({"role": "user", "content": "I like aisle seats"})
    mark_saved(ctx)
    assert user_turns_since_last_save(ctx) == []
    ctx.add_message({"role": "user", "content": "and I hate mornings"})
    assert user_turns_since_last_save(ctx) == ["and I hate mornings"]


def test_a_request_split_across_messages_is_returned_in_order():
    ctx = _context_with_greeting()
    for text in ("so, um", "remember that", "my sister's birthday is May 3"):
        ctx.add_message({"role": "user", "content": text})
        ctx.add_message({"role": "assistant", "content": "mm-hm"})
    assert user_turns_since_last_save(ctx) == [
        "so, um",
        "remember that",
        "my sister's birthday is May 3",
    ]


def test_string_and_list_of_parts_content():
    ctx = LLMContext()
    ctx.add_message({"role": "user", "content": "plain"})
    ctx.add_message(
        {
            "role": "user",
            "content": [
                {"type": "text", "text": "first"},
                {"type": "image_url", "image_url": {"url": "x"}},
                {"type": "text", "text": "second"},
            ],
        }
    )
    assert user_turns_since_last_save(ctx) == ["plain", "first second"]


def test_contexts_are_independent():
    a, b = _context_with_greeting(), _context_with_greeting()
    a.add_message({"role": "user", "content": "hi"})
    b.add_message({"role": "user", "content": "hi"})
    mark_saved(a)
    assert user_turns_since_last_save(a) == []
    assert user_turns_since_last_save(b) == ["hi"]


def test_trimming_messages_does_not_resurface_saved_turns():
    ctx = _context_with_greeting()
    ctx.add_message({"role": "user", "content": "old"})
    mark_saved(ctx)
    ctx.set_messages(ctx.get_messages()[-1:])  # e.g. context summarization drops history
    ctx.add_message({"role": "user", "content": "new"})
    assert user_turns_since_last_save(ctx) == ["new"]
