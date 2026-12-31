"""When the user's speech cuts Jarvie off, and what happens to the reply it cut.

While Jarvie speaks, only a command cuts in: a phrase below at the start of what was said, or
the name anywhere. Everything else is dropped, so talking to someone else in the room doesn't
end the reply. A turn that is only a command gets no answer:

    "stop", "wait", "jarvie"       pause: silent, and "continue" picks the reply up again
    "never mind", "that's enough"  dismiss: silent, and the name is needed to talk again

Anything said with the command ("stop, just the morning ones") goes to the LLM as usual, which
sees the words spoken before the cut. When Jarvie is quiet, voice activity or any word starts
a turn.
"""

import os
import re
import time
from collections.abc import Callable
from datetime import datetime
from enum import Enum, auto

from pipecat.frames.frames import (
    Frame,
    InterimTranscriptionFrame,
    LLMContextFrame,
    TranscriptionFrame,
    VADUserStartedSpeakingFrame,
)
from pipecat.processors.frame_processor import FrameDirection, FrameProcessor
from pipecat.turns.types import ProcessFrameResult
from pipecat.turns.user_start.min_words_user_turn_start_strategy import (
    MinWordsUserTurnStartStrategy,
)

from .config import TZ
from .memory.intent import mark_injected
from .wake_phrases import JARVIE_SPELLINGS, normalize

PAUSE_PHRASES = (
    "stop talking",
    "stop",
    "wait",
    "hold on",
    "hold up",
    "hang on",
    "pause",
    "one second",
    "one moment",
    "excuse me",
)
DISMISS_PHRASES = (
    "never mind",
    "nevermind",
    "that's enough",
    "forget it",
    "be quiet",
    "shut up",
)
# "go ahead" is left out: it can also be a yes to a calendar proposal.
RESUME_PHRASES = ("continue", "go on", "keep going", "carry on", "resume")
# Words around a command that don't change it: "okay, stop please", "hold on a second".
_FILLER = (
    "okay",
    "ok",
    "oh",
    "no",
    "hey",
    "um",
    "uh",
    "please",
    "now",
    "just",
    "for",
    "a second",
    "a sec",
    "a minute",
    "a moment",
    "it",
    "there",
    "so",
    "well",
    "yes",
    "yeah",
    "actually",
    "alright",
    "all right",
    "sorry",
    "thanks",
    "thank you",
)


def _any(*groups: tuple[str, ...] | list[str]) -> str:
    return "(?:" + "|".join(re.escape(p) for group in groups for p in group) + r")\b ?"


_LEAD_IN = f"(?:{_any(_FILLER, JARVIE_SPELLINGS)})*"
_NAME = re.compile(rf"\b{_any(JARVIE_SPELLINGS)}")
_DISMISS = re.compile(rf"\b{_any(DISMISS_PHRASES)}")
_STARTS_WITH_STOP = re.compile(_LEAD_IN + _any(PAUSE_PHRASES, DISMISS_PHRASES))
_STARTS_WITH_RESUME = re.compile(_LEAD_IN + _any(RESUME_PHRASES))
_ONLY_STOP = re.compile(f"(?:{_any(PAUSE_PHRASES, DISMISS_PHRASES, _FILLER, JARVIE_SPELLINGS)})+")
# Not all filler: "okay, Jarvie" and "no, Jarvie" are answers.
_ONLY_NAME = re.compile(f"(?:{_any(('hey', 'oh', 'um', 'uh'), JARVIE_SPELLINGS)})+")
_ONLY_RESUME = re.compile(f"(?:{_any(RESUME_PHRASES, _FILLER, JARVIE_SPELLINGS)})+")


class Command(Enum):
    PAUSE = auto()
    DISMISS = auto()
    RESUME = auto()


def _clean(text: str) -> str:
    # Drop STT annotations such as "[background noise]".
    return normalize(re.sub(r"\[[^\]]*\]", " ", text))


def should_interrupt(text: str, *, bot_speaking: bool) -> bool:
    """Whether this transcript should start a user turn."""
    said = _clean(text)
    if not bot_speaking:
        return bool(said)
    return bool(_STARTS_WITH_STOP.match(said) or _NAME.search(said))


def starts_with_resume(text: str) -> bool:
    """ "continue", also with details after it ("continue, but only the morning ones")."""
    return bool(_STARTS_WITH_RESUME.match(_clean(text)))


def bare_command(text: str) -> Command | None:
    """The command, if the turn says nothing else."""
    said = _clean(text)
    if _ONLY_STOP.fullmatch(said) and _STARTS_WITH_STOP.match(said):
        return Command.DISMISS if _DISMISS.search(said) else Command.PAUSE
    if _ONLY_NAME.fullmatch(said) and _NAME.search(said):
        return Command.PAUSE
    if _ONLY_RESUME.fullmatch(said) and _STARTS_WITH_RESUME.match(said):
        return Command.RESUME
    return None


class CutReply:
    """Whether a reply was cut off and nothing has replaced it yet.

    Shared by the start strategy (sets it), the wake gate, the pause gate and job notices.
    """

    def __init__(self) -> None:
        self.active = False
        self._last_cut = float("-inf")

    def cut(self) -> None:
        self.active = True
        self._last_cut = time.monotonic()

    def clear(self) -> None:
        self.active = False

    def cut_within(self, seconds: float) -> bool:
        """Also after clear(): "never mind" asks for quiet too."""
        return time.monotonic() - self._last_cut < seconds


class CommandStart(MinWordsUserTurnStartStrategy):
    """Starts a turn on any speech while Jarvie is quiet, and only on a command while it speaks."""

    def __init__(self, reply: CutReply, **kwargs):
        super().__init__(min_words=1, **kwargs)  # the count is unused; see below
        self._reply = reply
        self._began_over_reply = False

    async def process_frame(self, frame: Frame) -> ProcessFrameResult:
        if isinstance(frame, VADUserStartedSpeakingFrame):
            self._began_over_reply = self._bot_speaking
        # While the bot is quiet, voice starts the turn as Pipecat's default did, so job
        # notices see the user talking and Smart Turn keeps the endpoint it already found.
        if isinstance(frame, VADUserStartedSpeakingFrame) and not self._bot_speaking:
            await self.trigger_user_turn_started()
            return ProcessFrameResult.STOP
        return await super().process_frame(frame)

    # Replaces the parent's word count; Pipecat keeps the bot-speaking flag in
    # self._bot_speaking (tests/test_interruptions.py catches a rename on upgrade).
    async def _handle_transcription(
        self, frame: TranscriptionFrame | InterimTranscriptionFrame
    ) -> ProcessFrameResult:
        if should_interrupt(frame.text, bot_speaking=self._bot_speaking):
            # The transcript lags the voice, so a "stop" can land just after the reply ended.
            if self._bot_speaking or (
                self._began_over_reply and should_interrupt(frame.text, bot_speaking=True)
            ):
                self._reply.cut()
            await self.trigger_user_turn_started()
            return ProcessFrameResult.STOP
        # Pipecat appends finals before asking start strategies, and asks them during an
        # active turn too. Only a rejected final over the bot's speech is dropped; anything
        # else (an interim, or digits-free noise mid-turn) must not clear accepted text.
        if isinstance(frame, TranscriptionFrame) and self._bot_speaking:
            await self.trigger_reset_aggregation()
        return ProcessFrameResult.CONTINUE


class PauseGate(FrameProcessor):
    """Keeps Jarvie silent after a bare "stop". Sits between the user aggregator and the LLM."""

    def __init__(self, reply: CutReply, on_dismiss: Callable[[], None]):
        super().__init__()
        self._reply = reply
        self._on_dismiss = on_dismiss

    async def process_frame(self, frame: Frame, direction: FrameDirection):
        await super().process_frame(frame, direction)
        if isinstance(frame, LLMContextFrame) and self._reply.active and self._holds(frame):
            return
        await self.push_frame(frame, direction)

    def _holds(self, frame: LLMContextFrame) -> bool:
        message = frame.context.get_messages()[-1]
        content = message.get("content") if isinstance(message, dict) else None
        command = bare_command(content) if isinstance(content, str) else None
        if command is not None:
            # Neither "stop" nor "continue" answers a calendar proposal that was cut off.
            mark_injected(frame.context, message)
        if command is Command.PAUSE:
            return True
        self._reply.clear()
        if command is Command.DISMISS:
            self._on_dismiss()
            return True
        return False


def notice_route(now: datetime, *, urgent: bool = False) -> tuple[str, str]:
    """Route optional automation speech. Explicit reminder alarms run independently.

    JARVIE_SHARED_ROOM=1 keeps all updates private. JARVIE_QUIET_HOURS is a
    half-open local HH:MM-HH:MM range (default 22:00-08:00, equal ends disable).
    JARVIE_FOCUS=1 holds ordinary notices. Priority 1 deadline changes can
    bypass focus only with JARVIE_ALLOW_URGENT=1. Set on both worker and bot.
    """
    if os.getenv("JARVIE_SHARED_ROOM", "0") != "0":
        return "private", "shared room"
    hours = os.getenv("JARVIE_QUIET_HOURS", "22:00-08:00")
    clock = r"(?:[01][0-9]|2[0-3]):[0-5][0-9]"
    if not re.fullmatch(f"{clock}-{clock}", hours):
        return "private", "invalid quiet hours"
    start, end = hours.split("-")
    local = now.astimezone(TZ).strftime("%H:%M")
    quiet = start <= local < end if start <= end else local >= start or local < end
    if quiet:
        return "bundle", "quiet hours"
    if os.getenv("JARVIE_FOCUS") == "1":
        if urgent and os.getenv("JARVIE_ALLOW_URGENT") == "1":
            return "speak", "urgent during focus"
        return "defer", "focus"
    return "speak", "available"
