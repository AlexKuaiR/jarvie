from pipecat.frames.frames import (
    EndWorkerFrame,
    Frame,
    TranscriptionFrame,
    TTSSpeakFrame,
)
from pipecat.processors.frame_processor import FrameDirection, FrameProcessor
from pipecat.turns.user_start.wake_phrase_user_turn_start_strategy import (
    WakePhraseUserTurnStartStrategy,
    _WakeState,
)

from .wake_phrases import is_sleep_command


class AwakeAtStartWakePhrase(WakePhraseUserTurnStartStrategy):
    """Wake-phrase gate that starts awake, so you can answer the greeting directly.

    After `timeout` seconds of silence it falls back to requiring the wake phrase,
    exactly like the parent class.
    """

    def __init__(self, **kwargs):
        super().__init__(**kwargs)
        # Pipecat has no public "start awake" switch, so set its private state.
        # Re-check this on Pipecat upgrades; tests/test_wake.py will catch a rename.
        self._state = _WakeState.AWAKE


class SleepCommand(FrameProcessor):
    """Ends the conversation on "jarvie, go to sleep". Sits right after speech-to-text, and keeps
    the command from the LLM so it doesn't answer over the goodbye."""

    async def process_frame(self, frame: Frame, direction: FrameDirection):
        await super().process_frame(frame, direction)
        if isinstance(frame, TranscriptionFrame) and is_sleep_command(frame.text):
            await self.push_frame(TTSSpeakFrame("Okay, going to sleep."))
            await self.push_frame(EndWorkerFrame())  # behind the goodbye, so it is spoken first
            return
        await self.push_frame(frame, direction)
