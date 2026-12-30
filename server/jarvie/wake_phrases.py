"""Jarvie's wake phrases, in one place.

Two stages:
    stage 1  a full phrase ("jarvie, wake up") starts the bot. Detected by the local wake-word
             model (jarvie/listener.py), then confirmed in a Deepgram transcript.
    stage 2  while the bot is running, the name alone ("jarvie") opens a turn. Matched in the
             Deepgram transcript by bot.py.

"Jarvis" deliberately does NOT wake Jarvie. Deepgram doesn't know the word "jarvie" and may spell
it several ways, so both stages accept the spellings below, and bot.py asks Deepgram to favour
"Jarvie" (keyterm prompting) so it isn't transcribed as "Jarvis" in the first place.
"""

import re
from collections.abc import Callable
from typing import Any

STAGE1_PHRASES = [
    "jarvie wake up",
    "jarvie help me",
    "jarvie wakie wakie",
    "jarvie are you up",
    "jarvie i need some help",
]

# How Deepgram may write "jarvie" in a transcript. "jarvis" is intentionally absent.
JARVIE_SPELLINGS = [
    "jarvie",
    "jarvy",
    "jarvey",
    "jarvee",
    "jarvi",
    "jervy",
    "jervie",
    "javi",
    "javy",
    "jarbi",
    "jarby",
]

# Stage 2: the name alone, in any of those spellings.
STAGE2_PHRASES = JARVIE_SPELLINGS

# Words Deepgram should listen for (Nova-3 keyterm prompting); improves "Jarvie" vs "Jarvis".
DEEPGRAM_KEYTERMS = ["Jarvie"]

# What the local model was trained on: the only stage-1 phrase the listener accepts today.
LISTENER_PHRASES = ["jarvie wake up"]

# Said while the bot runs, these end the conversation.
SLEEP_PHRASES = [
    "jarvie go to sleep",
    "jarvie sleep now",
    "jarvie that's all",
    "jarvie that's all for now",
    "jarvie that is all",
    "jarvie that is all for now",
]

FOLLOW_WORD_SPELLINGS = {"wakie": ["wakie", "wakey", "wacky", "waky", "wake"]}


# Matching is done on a normalized transcript: lowercase, punctuation other than apostrophes
# removed, spaces collapsed.
def normalize(text: str) -> str:
    text = re.sub(r"[^a-z0-9' ]+", " ", text.lower())
    return re.sub(r"\s+", " ", text).strip()


def phrase_pattern(
    phrases: list[str] = STAGE1_PHRASES, jarvie_spellings: list[str] = JARVIE_SPELLINGS
) -> re.Pattern:
    """One regex matching any stage-1 phrase, with any spelling of "jarvie" (and "wakie").

    Optional comma/pause between the name and the command is already removed by normalize().
    """
    alternatives = []
    for phrase in phrases:
        words = normalize(phrase).split()
        parts = []
        for w in words:
            if w == "jarvie":
                parts.append("(?:" + "|".join(map(re.escape, jarvie_spellings)) + ")")
            elif w in FOLLOW_WORD_SPELLINGS:
                parts.append("(?:" + "|".join(map(re.escape, FOLLOW_WORD_SPELLINGS[w])) + ")")
            else:
                parts.append(re.escape(w))
        alternatives.append(r"\s".join(parts))
    return re.compile(r"\b(?:" + "|".join(alternatives) + r")\b")


def transcript_detects(transcript: str, pattern: re.Pattern | None = None) -> bool:
    return bool((pattern or phrase_pattern()).search(normalize(transcript)))


def is_sleep_command(transcript: str) -> bool:
    """Only at the end of what was said, so "jarvie, go to sleep mode settings" doesn't count."""
    ending = phrase_pattern(SLEEP_PHRASES).pattern + r"(?: now| please)*$"
    return bool(re.search(ending, normalize(transcript)))


# --- Deepgram -------------------------------------------------------------------------------------

Transcriber = Callable[[bytes], str]


def deepgram_transcriber(
    api_key: str, model: str = "nova-3-general", request_options: Any = None
) -> Transcriber:
    """Prerecorded transcription with the same model, keyterm and formatting as the bot's stream."""
    from deepgram import DeepgramClient

    client = DeepgramClient(api_key=api_key)

    def transcribe(audio: bytes) -> str:
        response = client.listen.v1.media.transcribe_file(
            request=audio,
            model=model,
            keyterm=DEEPGRAM_KEYTERMS,
            smart_format=False,
            punctuate=True,
            request_options=request_options,
        )
        channels = getattr(getattr(response, "results", None), "channels", None) or []
        if not channels or not channels[0].alternatives:
            return ""
        return channels[0].alternatives[0].transcript or ""

    return transcribe
