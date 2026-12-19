"""When the user's speech should cut Jarvie off.

Pipecat's default start strategies interrupt on 200 ms of voice activity or any single
transcribed word, so a cough or an "mhm" stopped the bot mid-reply (field test Suite A,
session 1). This strategy decides from the transcript instead: while the bot is speaking,
a turn starts on a stop phrase, the wake name, a short final question, or at least `min_words` words that are
not all acknowledgments. Pure acknowledgments are dropped so the LLM never answers "mhm".
When the bot is quiet, voice activity or any word starts a turn, as before.
"""

import os
import re
from datetime import datetime

from pipecat.frames.frames import (
    Frame,
    InterimTranscriptionFrame,
    TranscriptionFrame,
    VADUserStartedSpeakingFrame,
)
from pipecat.turns.types import ProcessFrameResult
from pipecat.turns.user_start.min_words_user_turn_start_strategy import (
    MinWordsUserTurnStartStrategy,
)

from .config import TZ

# Words a listener says to show they're following, not to take the turn.
BACKCHANNEL_WORDS = frozenset(
    "mhm mhmm mm mmm hmm hm uh huh um ah oh ok okay yeah yep yup yes right sure alright "
    "cool nice great wow gotcha got it i see interesting true totally exactly sounds "
    "good makes sense that's".split()
)
# Phrases that mean "stop talking" even when said alone. Interims act on these at once and
# can't be undone, so ambiguous words ("no", as in "oh no worries") are left to the count.
STOP_PHRASES = (
    "stop",
    "wait",
    "hold on",
    "hang on",
    "pause",
    "never mind",
    "nevermind",
    "be quiet",
    "shut up",
    "excuse me",
)
# A final transcript of two or more words starting with one of these is a real question.
QUESTION_WORDS = frozenset(
    "what when where who why how which can could would will is are do does did".split()
)


def _has_phrase(words: list[str], phrases) -> bool:
    text = f" {' '.join(words)} "
    return any(f" {p} " in text for p in phrases)


def should_interrupt(
    text: str,
    *,
    bot_speaking: bool,
    min_words: int,
    names: tuple[str, ...] = (),
    final: bool = True,
) -> bool:
    """Whether this transcript should start a user turn."""
    # Drop STT annotations such as "[background noise]"; keep digits ("7:30" answers questions).
    words = re.findall(r"[a-z0-9']+", re.sub(r"\[[^\]]*\]", " ", text.lower()))
    if not words:
        return False
    if not bot_speaking:
        return True
    if _has_phrase(words, (*STOP_PHRASES, *names)):
        return True
    if all(w in BACKCHANNEL_WORDS for w in words):
        return False
    if final and len(words) >= 2 and words[0] in QUESTION_WORDS:
        return True
    return len(words) >= min_words


class BackchannelAwareStart(MinWordsUserTurnStartStrategy):
    """MinWords start strategy that also ignores acknowledgments and honors stop phrases."""

    def __init__(self, *, min_words: int = 3, names: list[str] | None = None, **kwargs):
        super().__init__(min_words=min_words, **kwargs)
        self._names = tuple(n.lower() for n in names or ())

    async def process_frame(self, frame: Frame) -> ProcessFrameResult:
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
        final = isinstance(frame, TranscriptionFrame)
        if should_interrupt(
            frame.text,
            bot_speaking=self._bot_speaking,
            min_words=self._min_words,
            names=self._names,
            final=final,
        ):
            await self.trigger_user_turn_started()
            return ProcessFrameResult.STOP
        # Pipecat appends finals before asking start strategies, and asks them during an
        # active turn too. Only a rejected final over the bot's speech is dropped; anything
        # else (an interim, or digits-free noise mid-turn) must not clear accepted text.
        if final and self._bot_speaking:
            await self.trigger_reset_aggregation()
        return ProcessFrameResult.CONTINUE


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
