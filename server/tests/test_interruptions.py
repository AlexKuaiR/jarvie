import asyncio

import pytest
from pipecat.frames.frames import (
    BotStartedSpeakingFrame,
    BotStoppedSpeakingFrame,
    InterimTranscriptionFrame,
    TranscriptionFrame,
    VADUserStartedSpeakingFrame,
)
from pipecat.turns.types import ProcessFrameResult

from jarvie.interruptions import BackchannelAwareStart, should_interrupt
from jarvie.wake_phrases import STAGE2_PHRASES

NAMES = tuple(STAGE2_PHRASES)


@pytest.mark.parametrize(
    "heard",
    [
        "Mhm.",
        "uh-huh",
        "Yeah, okay.",
        "Got it.",
        "I see.",
        "Okay, sounds good.",
        "",
        "...",
        "[background noise detected]",
        "no",  # ambiguous alone ("oh no worries"); a longer "no ..." still counts
    ],
)
def test_acknowledgments_and_noise_never_interrupt(heard):
    assert not should_interrupt(heard, bot_speaking=True, min_words=3, names=NAMES)


@pytest.mark.parametrize("heard", ["Stop.", "wait", "Hold on.", "Jarvie", "okay stop"])
def test_stop_phrases_and_the_name_interrupt_alone(heard):
    assert should_interrupt(heard, bot_speaking=True, min_words=3, names=NAMES)


def test_word_count_while_speaking():
    assert not should_interrupt("tell me", bot_speaking=True, min_words=3)
    assert should_interrupt("what about tomorrow", bot_speaking=True, min_words=3)
    # "notice" contains "no"; only whole words count.
    assert not should_interrupt("notice that", bot_speaking=True, min_words=3)


def test_short_final_questions_interrupt_but_interims_wait():
    assert should_interrupt("What time?", bot_speaking=True, min_words=3)
    assert not should_interrupt("what time", bot_speaking=True, min_words=3, final=False)
    assert not should_interrupt("oh no", bot_speaking=True, min_words=3, final=False)


def test_any_word_starts_a_turn_when_the_bot_is_quiet():
    assert should_interrupt("yeah", bot_speaking=False, min_words=3)
    assert should_interrupt("7:30", bot_speaking=False, min_words=3)
    assert not should_interrupt("", bot_speaking=False, min_words=3)


def test_strategy_follows_bot_speech():
    # Also guards the private _bot_speaking flag BackchannelAwareStart reads from Pipecat.
    async def run():
        strategy = BackchannelAwareStart(min_words=3, names=list(STAGE2_PHRASES))
        started, resets = [], []

        @strategy.event_handler("on_user_turn_started")
        async def on_started(*args, **kwargs):
            started.append(True)

        @strategy.event_handler("on_reset_aggregation")
        async def on_reset(*args):
            resets.append(True)

        await strategy.process_frame(BotStartedSpeakingFrame())
        mhm = await strategy.process_frame(TranscriptionFrame("mhm", "user", "t"))
        assert (mhm, started, resets) == (ProcessFrameResult.CONTINUE, [], [True])
        wait = await strategy.process_frame(InterimTranscriptionFrame("wait", "user", "t"))
        assert (wait, started) == (ProcessFrameResult.STOP, [True])
        # A rejected interim must not clear text already aggregated.
        await strategy.process_frame(InterimTranscriptionFrame("uh", "user", "t"))
        assert resets == [True]
        await strategy.process_frame(BotStoppedSpeakingFrame())
        await strategy.process_frame(TranscriptionFrame("yeah", "user", "t"))
        assert len(started) == 2
        # Mid-turn, a final with no words (punctuation) leaves the turn's text alone.
        await strategy.process_frame(TranscriptionFrame("...", "user", "t"))
        assert resets == [True]
        # With the bot quiet, voice activity alone starts the turn, as Pipecat's default did.
        vad = await strategy.process_frame(VADUserStartedSpeakingFrame())
        assert (vad, len(started)) == (ProcessFrameResult.STOP, 3)
        await strategy.process_frame(BotStartedSpeakingFrame())
        vad = await strategy.process_frame(VADUserStartedSpeakingFrame())
        assert (vad, len(started)) == (ProcessFrameResult.CONTINUE, 3)

    asyncio.run(run())


def _run_through_aggregator(frames):
    """Feed frames through the user aggregator configured as bot.py does; return user texts."""
    from pipecat.processors.aggregators.llm_context import LLMContext
    from pipecat.processors.aggregators.llm_response_universal import (
        LLMContextAggregatorPair,
        LLMUserAggregatorParams,
    )
    from pipecat.tests.utils import SleepFrame, run_test
    from pipecat.turns.user_stop import SpeechTimeoutUserTurnStopStrategy
    from pipecat.turns.user_turn_strategies import UserTurnStrategies

    from jarvie.wake import AwakeAtStartWakePhrase

    context = LLMContext(messages=[])
    user, _ = LLMContextAggregatorPair(
        context,
        user_params=LLMUserAggregatorParams(
            user_turn_strategies=UserTurnStrategies(
                start=[
                    AwakeAtStartWakePhrase(phrases=list(STAGE2_PHRASES)),
                    BackchannelAwareStart(min_words=3, names=list(STAGE2_PHRASES)),
                ],
                stop=[SpeechTimeoutUserTurnStopStrategy(user_speech_timeout=0.2)],
            )
        ),
    )
    asyncio.run(run_test(user, frames_to_send=[*frames, SleepFrame(0.6)]))
    return [m["content"] for m in context.get_messages() if m.get("role") == "user"]


def _final(text):
    return TranscriptionFrame(text, "user", "t")


def test_aggregator_drops_acknowledgments_over_bot_speech():
    assert _run_through_aggregator([BotStartedSpeakingFrame(), _final("Mhm.")]) == []


def test_aggregator_keeps_every_segment_of_a_turn():
    # Review pass 1: a rejected segment mid-turn used to clear "set an alarm for".
    from pipecat.frames.frames import VADUserStoppedSpeakingFrame

    texts = _run_through_aggregator(
        [
            VADUserStartedSpeakingFrame(),
            _final("set an alarm for"),
            _final("..."),
            _final("7:30"),
            VADUserStoppedSpeakingFrame(),
        ]
    )
    assert texts == ["set an alarm for ... 7:30"]


def test_aggregator_interim_stop_keeps_the_later_final():
    from pipecat.frames.frames import VADUserStoppedSpeakingFrame
    from pipecat.tests.utils import SleepFrame

    texts = _run_through_aggregator(
        [
            BotStartedSpeakingFrame(),
            VADUserStartedSpeakingFrame(),
            InterimTranscriptionFrame("hold on", "user", "t"),
            SleepFrame(0.3),  # Deepgram's final lags the interim; sent at once, the
            # interruption would discard it in the test pipeline before it lands.
            _final("Hold on, what about Friday?"),
            VADUserStoppedSpeakingFrame(),
        ]
    )
    assert texts == ["Hold on, what about Friday?"]
