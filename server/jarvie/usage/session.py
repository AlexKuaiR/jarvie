"""Counts what the voice bot itself used, from the metrics Pipecat already reports."""

from collections import deque
from dataclasses import dataclass

from pipecat.frames.frames import MetricsFrame
from pipecat.metrics.metrics import (
    LLMUsageMetricsData,
    STTUsageMetricsData,
    TTSUsageMetricsData,
)
from pipecat.observers.base_observer import BaseObserver, FramePushed


@dataclass
class SessionTotals:
    """In memory, so it starts again when the bot restarts. None until something is reported."""

    llm_tokens: int | None = None
    tts_characters: int | None = None
    stt_seconds: float | None = None

    def to_dict(self) -> dict:
        return {
            "llm_tokens": self.llm_tokens,
            "tts_characters": self.tts_characters,
            "stt_seconds": self.stt_seconds,
        }


SESSION = SessionTotals()


class UsageObserver(BaseObserver):
    """Adds up usage metrics. A frame is seen once per processor it passes, so it's deduplicated."""

    def __init__(self, totals: SessionTotals = SESSION, **kwargs):
        super().__init__(**kwargs)
        self._totals = totals
        self._seen: deque[int] = deque(maxlen=1000)

    async def on_push_frame(self, data: FramePushed) -> None:
        frame = data.frame
        if not isinstance(frame, MetricsFrame) or frame.id in self._seen:
            return
        self._seen.append(frame.id)
        t = self._totals
        for item in frame.data:
            if isinstance(item, LLMUsageMetricsData):
                t.llm_tokens = (t.llm_tokens or 0) + item.value.total_tokens
            elif isinstance(item, TTSUsageMetricsData):
                t.tts_characters = (t.tts_characters or 0) + item.value
            elif isinstance(item, STTUsageMetricsData):
                t.stt_seconds = (t.stt_seconds or 0.0) + item.value.audio_seconds
