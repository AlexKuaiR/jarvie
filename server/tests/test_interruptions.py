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

from jarvie.interruptions import (
    Command,
    CommandStart,
    CutReply,
    PauseGate,
    bare_command,
    should_interrupt,
    starts_with_resume,
)


@pytest.mark.parametrize(
    "heard",
    [
        "Mhm.",
        "Yeah, okay.",
        "",
        "...",
        "[background noise detected]",
        "no",
        "What about tomorrow?",
        "Can you pass the salt?",
        "I can't wait for Friday.",
        "The bus stop is over there.",
        "Continue.",
    ],
)
def test_ordinary_speech_does_not_cut_in(heard):
    assert not should_interrupt(heard, bot_speaking=True)


@pytest.mark.parametrize(
    "heard",
    [
        "Stop.",
        "okay stop",
        "Hold on a second.",
        "Never mind.",
        "Jarvie",
        "Stop, just the morning ones.",
        "Hey Jarvy, what about Friday?",
    ],
)
def test_commands_cut_in(heard):
    assert should_interrupt(heard, bot_speaking=True)


def test_any_word_starts_a_turn_when_the_bot_is_quiet():
    assert should_interrupt("yeah", bot_speaking=False)
    assert should_interrupt("7:30", bot_speaking=False)
    assert not should_interrupt("", bot_speaking=False)
    assert not should_interrupt("[cough]", bot_speaking=False)


@pytest.mark.parametrize(
    "heard, command",
    [
        ("Stop.", Command.PAUSE),
        ("Stop. Stop talking, please.", Command.PAUSE),
        ("Okay, hold on a second.", Command.PAUSE),
        ("Jarvie.", Command.PAUSE),
        ("Jarvie, stop.", Command.PAUSE),
        ("Yeah, stop it.", Command.PAUSE),
        ("Hey Jarvie.", Command.PAUSE),
        ("Okay, Jarvie.", None),  # an answer
        ("No, Jarvie.", None),
        ("Yes, Jarvie.", None),
        ("Thanks, that's enough.", Command.DISMISS),
        ("Never mind.", Command.DISMISS),
        ("Stop, that's enough.", Command.DISMISS),
        ("Continue.", Command.RESUME),
        ("Okay Jarvie, go on.", Command.RESUME),
        ("Stop, just the morning ones.", None),
        ("Stop the timer.", None),
        ("Never mind that, what about Friday?", None),
        ("Continue, but only the morning ones.", None),
        ("Okay.", None),
        ("no", None),
        ("go ahead", None),  # may be a yes to a calendar proposal
        ("", None),
    ],
)
def test_bare_command(heard, command):
    assert bare_command(heard) is command


def test_resume_may_carry_details():
    assert starts_with_resume("Okay, continue, but only the morning ones.")
    assert not starts_with_resume("We should continue tomorrow.")


def test_strategy_follows_bot_speech():
    # Also guards the private _bot_speaking flag CommandStart reads from Pipecat.
    async def run():
        strategy = CommandStart(CutReply())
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


def _converse(frames, timeout=10.0, after_gate=()):
    """Feed frames through the wake gate, user aggregator and pause gate, wired as in bot.py.

    Returns the user texts in the context, the last user text of each LLM run, the context,
    and the wake gate.
    """
    from pipecat.frames.frames import LLMContextFrame
    from pipecat.pipeline.pipeline import Pipeline
    from pipecat.processors.aggregators.llm_context import LLMContext
    from pipecat.processors.aggregators.llm_response_universal import (
        LLMContextAggregatorPair,
        LLMUserAggregatorParams,
    )
    from pipecat.processors.frame_processor import FrameProcessor
    from pipecat.tests.utils import SleepFrame, run_test
    from pipecat.turns.user_stop import SpeechTimeoutUserTurnStopStrategy
    from pipecat.turns.user_turn_strategies import UserTurnStrategies

    from jarvie.wake import AwakeAtStartWakePhrase
    from jarvie.wake_phrases import STAGE2_PHRASES

    asked = []

    class Llm(FrameProcessor):
        async def process_frame(self, frame, direction):
            await super().process_frame(frame, direction)
            if isinstance(frame, LLMContextFrame):
                asked.append(frame.context.get_messages()[-1]["content"])
            await self.push_frame(frame, direction)

    context = LLMContext(messages=[])
    reply = CutReply()
    wake = AwakeAtStartWakePhrase(reply, phrases=list(STAGE2_PHRASES), timeout=timeout)
    user, _ = LLMContextAggregatorPair(
        context,
        user_params=LLMUserAggregatorParams(
            user_turn_strategies=UserTurnStrategies(
                start=[wake, CommandStart(reply)],
                stop=[SpeechTimeoutUserTurnStopStrategy(user_speech_timeout=0.2)],
            )
        ),
    )
    pipeline = Pipeline([user, PauseGate(reply, on_dismiss=wake.sleep), *after_gate, Llm()])
    asyncio.run(run_test(pipeline, frames_to_send=[*frames, SleepFrame(0.6)]))
    said = [m["content"] for m in context.get_messages() if m.get("role") == "user"]
    return said, asked, context, wake


def _run_through_aggregator(frames):
    return _converse(frames)[0]


def _say(text):
    """One utterance while the bot is quiet or speaking, then time for the turn to end."""
    from pipecat.frames.frames import VADUserStoppedSpeakingFrame
    from pipecat.tests.utils import SleepFrame

    return [
        VADUserStartedSpeakingFrame(),
        _final(text),
        VADUserStoppedSpeakingFrame(),
        SleepFrame(0.5),
    ]


def _cut_with(text):
    from pipecat.tests.utils import SleepFrame

    # The transport reports the bot stopped right after the interruption.
    started, *rest = _say(text)
    return [
        BotStartedSpeakingFrame(),
        SleepFrame(0.05),
        started,
        rest[0],
        SleepFrame(0.05),
        BotStoppedSpeakingFrame(),
        *rest[1:],
    ]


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


def test_stop_is_silent_and_continue_reaches_the_llm():
    said, asked, _, _ = _converse([*_cut_with("Stop."), *_say("Continue.")])
    assert said == ["Stop.", "Continue."]
    assert asked == ["Continue."]


def test_a_new_request_with_the_command_is_answered():
    assert _converse(_cut_with("Stop, just the morning ones."))[1] == [
        "Stop, just the morning ones."
    ]
    assert _converse(_cut_with("Jarvie, what about Friday?"))[1] == ["Jarvie, what about Friday?"]


def test_stop_when_nothing_was_cut_is_an_ordinary_turn():
    assert _converse(_say("Stop."))[1] == ["Stop."]


def test_dismiss_needs_the_name_again():
    _, asked, _, wake = _converse(
        [*_cut_with("Never mind."), *_say("Continue."), *_say("Pass the salt.")]
    )
    assert asked == []
    assert wake.state.value == "idle"
    asked = _converse([*_cut_with("Never mind."), *_say("Jarvie, what time is it?")])[1]
    assert asked == ["Jarvie, what time is it?"]


def test_after_the_wake_window_only_continue_or_the_name_resumes():
    from pipecat.tests.utils import SleepFrame

    paused = [*_cut_with("Stop."), SleepFrame(0.8)]
    said, asked, _, wake = _converse(
        [*paused, *_say("Pass the salt."), *_say("Continue, but briefly.")], timeout=0.7
    )
    assert asked == ["Continue, but briefly."]
    assert said == ["Stop.", "Continue, but briefly."]
    # Without a pause, "continue" doesn't wake it.
    assert _converse([SleepFrame(0.9), *_say("Continue.")], timeout=0.7)[1] == []


def test_a_notice_spoken_while_asleep_can_be_stopped():
    from pipecat.tests.utils import SleepFrame

    asked = _converse(
        [SleepFrame(0.9), *_cut_with("Stop."), *_say("Continue.")],
        timeout=0.7,
    )[1]
    assert asked == ["Continue."]


def test_stop_and_continue_do_not_answer_a_calendar_proposal():
    from jarvie.memory.intent import user_turns_since_last_save

    context = _converse([*_cut_with("Stop."), *_say("Continue.")])[2]
    assert user_turns_since_last_save(context) == []
    # Without a cut, "continue" may be the user's yes.
    assert user_turns_since_last_save(_converse(_say("Continue."))[2]) == ["Continue."]


def test_cut_reply_holds_notices_only_for_a_while():
    reply = CutReply()
    assert not reply.cut_within(60)
    reply.cut()
    reply.clear()  # "never mind" asks for quiet too
    assert reply.cut_within(60) and not reply.cut_within(0)


def test_stop_transcribed_just_after_the_reply_ends_is_still_silent():
    from pipecat.tests.utils import SleepFrame

    def late(text):
        started, *rest = _say(text)
        speaking = [BotStartedSpeakingFrame(), SleepFrame(0.05), started, SleepFrame(0.05)]
        return [*speaking, BotStoppedSpeakingFrame(), SleepFrame(0.05), *rest]

    assert _converse(late("Stop."))[1] == []
    _, asked, _, wake = _converse(late("Never mind."))
    assert (asked, wake.state.value) == ([], "idle")
    assert _converse(late("The second one."))[1] == ["The second one."]


def test_cutting_a_notice_while_asleep_wakes_it_for_the_follow_up():
    from pipecat.tests.utils import SleepFrame

    asked = _converse(
        [SleepFrame(0.9), *_cut_with("Hey Jarvie, what about Friday?"), *_say("And Saturday?")],
        timeout=0.7,
    )[1]
    assert asked == ["Hey Jarvie, what about Friday?", "And Saturday?"]
