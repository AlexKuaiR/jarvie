import asyncio

import pytest
from pipecat.frames.frames import EndFrame, TranscriptionFrame, TTSSpeakFrame
from pipecat.pipeline.pipeline import Pipeline
from pipecat.pipeline.runner import PipelineRunner
from pipecat.pipeline.task import PipelineTask
from pipecat.processors.frame_processor import FrameProcessor
from pipecat.turns.user_start.wake_phrase_user_turn_start_strategy import (
    WakePhraseUserTurnStartStrategy,
)

from jarvie.interruptions import CutReply
from jarvie.wake import AwakeAtStartWakePhrase, SleepCommand
from jarvie.wake_phrases import is_sleep_command


def test_starts_awake():
    assert AwakeAtStartWakePhrase(CutReply(), phrases=["jarvis"]).state.value == "awake"


def test_pipecat_default_still_starts_idle():
    # Guards the private-state assumption in jarvie/wake.py: if Pipecat changes how
    # the strategy starts, this fails and the subclass needs a second look.
    assert WakePhraseUserTurnStartStrategy(phrases=["jarvis"]).state.value == "idle"


@pytest.mark.parametrize(
    "heard",
    [
        "Jarvie, go to sleep.",
        "Okay jarvy, go to sleep now please",
        "Jarvie, sleep now.",
        "Jarvie, that's all.",
        "Okay Jarvie, that's all for now.",
        "Jarvie, that is all.",
    ],
)
def test_sleep_command(heard):
    assert is_sleep_command(heard)


@pytest.mark.parametrize(
    "heard",
    [
        "Remind me to go to sleep early.",
        "Jarvie, remind me to go to sleep.",
        "Jarvie, go to sleep mode settings.",
        "Jarvis, go to sleep.",
        "That's all for now.",
        "Jarvie, that's all I need for the report, now email it.",
        "Jarvie, wake up.",
    ],
)
def test_not_a_sleep_command(heard):
    assert not is_sleep_command(heard)


def test_sleep_command_says_goodbye_then_ends_the_pipeline():
    # A real pipeline: it must finish by itself, with the goodbye ahead of the end.
    passed = []

    class Record(FrameProcessor):
        async def process_frame(self, frame, direction):
            await super().process_frame(frame, direction)
            passed.append(frame)
            await self.push_frame(frame, direction)

    async def run():
        task = PipelineTask(Pipeline([SleepCommand(), Record()]))
        for text in ("what's next", "Jarvie, go to sleep."):
            await task.queue_frame(TranscriptionFrame(text, "", ""))
        await asyncio.wait_for(PipelineRunner(handle_sigint=False).run(task), timeout=10)

    asyncio.run(run())
    kinds = (TranscriptionFrame, TTSSpeakFrame, EndFrame)
    kept = [f for f in passed if isinstance(f, kinds)]
    assert [type(f) for f in kept] == list(kinds)
    assert kept[0].text == "what's next"
