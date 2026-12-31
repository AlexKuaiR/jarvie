from pipecat.frames.frames import (
    BotStartedSpeakingFrame,
    BotStoppedSpeakingFrame,
    EndWorkerFrame,
    Frame,
    TranscriptionFrame,
    TTSSpeakFrame,
)
from pipecat.processors.frame_processor import FrameDirection, FrameProcessor
from pipecat.turns.types import ProcessFrameResult
from pipecat.turns.user_start.wake_phrase_user_turn_start_strategy import (
    WakePhraseUserTurnStartStrategy,
    _WakeState,
)

from .interruptions import CutReply, starts_with_resume
from .wake_phrases import is_sleep_command


class AwakeAtStartWakePhrase(WakePhraseUserTurnStartStrategy):
    """Wake-phrase gate that starts awake, so you can answer the greeting directly.

    After `timeout` seconds of silence it falls back to requiring the wake phrase,
    like the parent class, except that "continue" also works while a cut-off reply waits.
    """

    def __init__(self, reply: CutReply, **kwargs):
        super().__init__(**kwargs)
        self._reply = reply
        self._bot_speaking = False
        # Pipecat has no public "start awake" switch, so set its private state.
        # Re-check this on Pipecat upgrades; tests/test_wake.py will catch a rename.
        self._state = _WakeState.AWAKE

    def sleep(self) -> None:
        """Need the wake phrase again now, without waiting for the timeout."""
        self._transition_to_idle()

    async def handle_user_turn_started(self):
        # A turn can start while idle, by cutting off a job notice or saying "continue".
        self._state = _WakeState.AWAKE
        await super().handle_user_turn_started()

    async def process_frame(self, frame: Frame) -> ProcessFrameResult:
        if isinstance(frame, BotStartedSpeakingFrame):
            self._bot_speaking = True
        elif isinstance(frame, BotStoppedSpeakingFrame):
            self._bot_speaking = False
        if self._state == _WakeState.IDLE:
            # While the bot speaks, CommandStart already ignores all but commands, and it needs
            # these frames to know the bot is speaking.
            if self._bot_speaking or isinstance(frame, BotStoppedSpeakingFrame):
                return ProcessFrameResult.CONTINUE
            if (
                self._reply.active
                and isinstance(frame, TranscriptionFrame)
                and starts_with_resume(frame.text)
            ):
                await self.trigger_user_turn_started()
                return ProcessFrameResult.STOP
        return await super().process_frame(frame)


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
