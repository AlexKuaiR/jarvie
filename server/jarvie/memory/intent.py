"""Which real user turns arrived since a recorded point in a voice context.

The server can't match what the model writes (a memory summary, a calendar confirmation) to
the user's words. It instead proves that real user turns exist: a memory save takes them as
its source, and a calendar change needs one after its proposal. Points are keyed by string,
so "save" and each "change:<id>" are independent.
Messages are tracked by object identity, so trimming or replacing the context's messages
can't make an old turn look new, and nothing is added to the messages sent to the model.
"""

from typing import Any
from weakref import WeakKeyDictionary

from pipecat.processors.aggregators.llm_context import LLMContext

# Holding each message keeps its id from being reused by a later one. Entries go away with
# the context. context -> {id(message): message}: messages that are never a user turn.
_injected: WeakKeyDictionary[LLMContext, dict[int, Any]] = WeakKeyDictionary()
# context -> key -> {id(message): message}: messages already there when `key` was marked.
_points: WeakKeyDictionary[LLMContext, dict[str, dict[int, Any]]] = WeakKeyDictionary()


def mark_injected(context: LLMContext, message: Any) -> None:
    """Keep a `user` message from ever counting as a turn: one the server added (the greeting),
    or a bare "stop" or "continue" (see jarvie/interruptions.py).

    `message` must be the same object that was added to the context.
    """
    _injected.setdefault(context, {})[id(message)] = message


def is_injected(context: LLMContext, message: Any) -> bool:
    return id(message) in _injected.get(context, {})


def mark_point(context: LLMContext, key: str) -> None:
    """Record every current message as seen for `key`."""
    seen = _points.setdefault(context, {}).setdefault(key, {})
    for m in context.get_messages():
        seen[id(m)] = m


def mark_saved(context: LLMContext) -> None:
    """Call after a committed save: every message so far has been used or passed over."""
    mark_point(context, "save")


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


def _turns(context: LLMContext, seen: dict[int, Any]) -> list[str]:
    injected = _injected.get(context, {})
    turns = []
    for m in context.get_messages():
        if not isinstance(m, dict) or m.get("role") != "user":
            continue
        if id(m) in injected or id(m) in seen:
            continue
        if text := _text(m.get("content")):
            turns.append(text)
    return turns


def user_turns_since(context: LLMContext, key: str) -> list[str] | None:
    """Real user turns added since `key` was marked, oldest first; None if never marked."""
    seen = _points.get(context, {}).get(key)
    return None if seen is None else _turns(context, seen)


def user_turns_since_last_save(context: LLMContext) -> list[str]:
    """Text of real user messages added since the last save, oldest first."""
    turns = user_turns_since(context, "save")
    return _turns(context, {}) if turns is None else turns
