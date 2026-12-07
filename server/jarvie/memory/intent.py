"""Which user messages in a voice context can back a new memory.

Memories are model-written summaries, so the server can't match them to the user's words.
It instead proves that real user turns exist and hands them to the store as the source.
Messages are tracked by object identity, so trimming or replacing the context's messages
can't make an old turn look new, and nothing is added to the messages sent to the model.
"""

from typing import Any
from weakref import WeakKeyDictionary

from pipecat.processors.aggregators.llm_context import LLMContext

# context -> {id(message): message}: messages that are not new user turns. Holding the message
# keeps its id from being reused by a later one. Entries go away with the context.
_skipped: WeakKeyDictionary[LLMContext, dict[int, Any]] = WeakKeyDictionary()


def mark_injected(context: LLMContext, message: Any) -> None:
    """Record a message the server added as `user` (the greeting) so it never counts as a turn.

    `message` must be the same object that was added to the context.
    """
    _skipped.setdefault(context, {})[id(message)] = message


def mark_saved(context: LLMContext) -> None:
    """Call after a committed save: every message so far has been used or passed over."""
    skipped = _skipped.setdefault(context, {})
    for m in context.get_messages():
        skipped[id(m)] = m


def _text(content: Any) -> str:
    if isinstance(content, str):
        return content.strip()
    if isinstance(content, list):
        parts = [
            p if isinstance(p, str) else p.get("text", "")
            for p in content
            if isinstance(p, str) or (isinstance(p, dict) and p.get("type") == "text")
        ]
        return " ".join(t.strip() for t in parts if isinstance(t, str) and t.strip())
    return ""


def user_turns_since_last_save(context: LLMContext) -> list[str]:
    """Text of real user messages added since the last save, oldest first."""
    skipped = _skipped.get(context, {})
    turns = []
    for m in context.get_messages():
        if not isinstance(m, dict) or m.get("role") != "user" or id(m) in skipped:
            continue
        if text := _text(m.get("content")):
            turns.append(text)
    return turns
