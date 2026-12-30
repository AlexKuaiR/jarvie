"""Turn real recordings (from record_session.py) into livekit-wakeword training clips.

livekit trains on 2.0 s clips at 16 kHz: positives end 0-200 ms after the phrase, negatives are
centred, and every file in a training folder named clip_NNNNNN.wav gets augmented (noise, reverb)
and turned into features. This module trims real recordings into that format and writes
`repeat` copies of each, so each copy is augmented differently and the real data isn't drowned
out by 20,000 synthetic clips.

Expected upload layout (as record_session.py writes it, under --split train):
    <uploads>/<speaker>/<mode>/<kind>[-<similarity>]_<position>_<condition>-<pace>_<mode>_<NNN>.wav
    <uploads>/<speaker>/<mode>/manifest.csv   (what was said in each file)
where mode is "wake" (stage 1), "sleep" or "name" (stage 2: "jarvie" alone) and kind is "pos" or "neg".
"""

from __future__ import annotations

import csv
import hashlib
import json
import random
import re
from dataclasses import dataclass
from pathlib import Path

import numpy as np

SR = 16000
CLIP_SECONDS = 2.0  # livekit's augmentation.clip_duration: 16 embeddings
END_JITTER = 0.2  # livekit places positives 0-200 ms before the clip's end
LONG_SECONDS = 6.0  # recordings longer than this are everyday speech, cut into many clips
REAL_INDEX_START = 900_000  # clip_9NNNNN.wav: well above synthetic indices (< n_samples)
MODES = ("wake", "sleep", "name")

try:  # the single source of truth when the jarvie package is importable (the Mac, tests)
    from jarvie.wake_phrases import JARVIE_SPELLINGS
except ImportError:  # on RunPod only training/ is uploaded; keep in sync (a test checks it)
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


@dataclass(frozen=True)
class RealClip:
    path: Path
    speaker: str
    mode: str  # "wake", "sleep" or "name": which phrase family it was recorded for
    kind: str  # "pos" or "neg"
    similarity: str  # "" for positives
    text: str = ""  # what was said, from manifest.csv ("" if unknown)


def _manifest_texts(folder: Path) -> dict[str, str]:
    path = folder / "manifest.csv"
    if not path.exists():
        return {}
    with path.open(newline="") as f:
        return {row["file"]: row.get("text", "") for row in csv.DictReader(f)}


def collect(uploads: Path) -> list[RealClip]:
    """All recordings under <uploads>/<speaker>/<mode>/, labeled from their file names, with the
    spoken text from each folder's manifest.csv."""
    clips, texts = [], {}
    for path in sorted(uploads.glob("*/*/*.wav")):
        speaker, mode = path.parent.parent.name, path.parent.name
        kind_field = path.stem.split("_")[0]
        kind, _, similarity = kind_field.partition("-")
        if kind not in ("pos", "neg") or mode not in MODES:
            continue
        if path.parent not in texts:
            texts[path.parent] = _manifest_texts(path.parent)
        clips.append(
            RealClip(path, speaker, mode, kind, similarity, texts[path.parent].get(path.name, ""))
        )
    return clips


def says_jarvie(text: str) -> bool:
    """Whether the spoken text contains the name, in any accepted spelling. Delivery notes in
    (parentheses) aren't spoken and are ignored."""
    spoken = re.sub(r"\([^)]*\)", " ", text.lower())
    spoken = re.sub(r"([a-z])\1{2,}", r"\1", spoken)  # stretched takes: "jaaarvie" -> "jarvie"
    words = set(re.findall(r"[a-z']+", spoken))
    return any(s in words for s in JARVIE_SPELLINGS)


def fingerprint(clips: list[RealClip]) -> str:
    """Changes whenever a recording is added, removed or re-recorded (part of the cache key)."""
    items = [(str(c.path.relative_to(c.path.parents[2])), c.path.stat().st_size) for c in clips]
    return hashlib.sha1(json.dumps(items).encode()).hexdigest()[:10]


def summary(clips: list[RealClip]) -> dict[str, dict[str, int]]:
    """Counts per speaker and label, e.g. {"me": {"wake/pos": 120, "wake/neg": 140, ...}}."""
    out: dict[str, dict[str, int]] = {}
    for c in clips:
        key = f"{c.mode}/{c.kind}"
        out.setdefault(c.speaker, {}).setdefault(key, 0)
        out[c.speaker][key] += 1
    return out


def training_roles(clips: list[RealClip], model_mode: str) -> tuple[list[RealClip], list[RealClip]]:
    """(positives, negatives) for one model.

    wake / sleep (stage 1): that phrase family's positives; everything else is a negative, so
    "jarvie, go to sleep" can't wake the bot and "jarvie" alone can't start it either.
    name (stage 2, "jarvie" alone): name positives; negatives are recordings that don't say the name.
    Stage-1 phrases and negatives that do say it ("hey jarvie" as a stage-1 near-miss) are left
    out: for the name model they're neither clearly yes nor clearly no.
    """
    positives = [c for c in clips if c.mode == model_mode and c.kind == "pos"]
    if model_mode == "name":
        negatives = [c for c in clips if c.kind == "neg" and not says_jarvie(c.text)]
    else:
        negatives = [c for c in clips if not (c.mode == model_mode and c.kind == "pos")]
    return positives, negatives


# --- audio processing ------------------------------------------------------------------------


def load(path: Path) -> np.ndarray:
    import soundfile as sf

    audio, sr = sf.read(str(path), dtype="float32")
    if audio.ndim > 1:
        audio = audio.mean(axis=1)
    if sr != SR:
        audio = resample(audio, sr / SR)
    return audio


def resample(audio: np.ndarray, factor: float) -> np.ndarray:
    """Linear-interpolation resampling: factor > 1 makes the clip shorter (faster, higher)."""
    n = max(1, int(round(len(audio) / factor)))
    return np.interp(np.arange(n) * factor, np.arange(len(audio)), audio).astype(np.float32)


def speech_bounds(audio: np.ndarray, sr: int = SR) -> tuple[float, float] | None:
    """(start, end) in seconds of the speech, by frame energy relative to the noise floor."""
    frame = int(0.02 * sr)
    if len(audio) < frame:
        return None
    rms = np.array(
        [
            np.sqrt(np.mean(audio[i : i + frame] ** 2))
            for i in range(0, len(audio) - frame + 1, frame)
        ]
    )
    active = np.where(rms > max(np.percentile(rms, 10) * 4, rms.max() * 0.15, 1e-4))[0]
    if len(active) == 0:
        return None
    return active[0] * frame / sr, (active[-1] + 1) * frame / sr


def phrase_bounds(audio: np.ndarray, sr: int = SR) -> tuple[float, float, bool] | None:
    """(start, end, clear) of the one phrase in a take, in seconds, ignoring background sound.

    clear is False when the background is too close in level to be sure this is the phrase.
    """
    frame = int(0.02 * sr)
    n = len(audio) // frame
    if n == 0:
        return None
    frames = audio[: n * frame].reshape(n, frame)
    rms = np.sqrt(np.mean(frames**2, axis=1))
    # Steady sound (hum, fan) sits at the same level in a frequency bin all take long: remove it.
    power = np.abs(np.fft.rfft(frames * np.hanning(frame), axis=1)) ** 2
    excess = np.maximum(power - 6 * np.percentile(power, 25, axis=0), 0)
    level = rms * np.sqrt(excess.sum(axis=1) / np.maximum(power.sum(axis=1), 1e-20))
    # A 100 ms median, so a tap can't set the peak or the background level.
    smooth = np.median(np.lib.stride_tricks.sliding_window_view(np.pad(level, 2, "edge"), 5), 1)
    peak = smooth.max()
    # What's left outside the loudest 2.4 s (room for a slowed-down phrase) is background.
    width = min(int(2.4 * sr) // frame, n)
    energy = np.concatenate([[0], np.cumsum(smooth**2)])
    lo = int(np.argmax(energy[width:] - energy[: n - width + 1]))
    outside = np.concatenate([smooth[:lo], smooth[lo + width :]])
    background = np.percentile(outside, 90) if len(outside) else 0.0

    threshold = max(peak * 0.15, background * 1.5, 1e-4)
    noisy = max(background * 1.5, np.percentile(rms, 10) * 4) > peak * 0.15
    # The run of frames with the best total: +1 when active, a small cost when not. It bridges the
    # pauses inside a phrase but not the gap to a tap or a drum beat. Quiet rooms bridge further.
    total = np.cumsum(np.where(level > threshold, 1.0, -0.25 if noisy else -0.1))
    before = np.minimum.accumulate(np.concatenate([[0], total[:-1]]))
    last = int(np.argmax(total - before))
    if total[last] <= before[last]:  # nothing stands out: only noise, or background as loud
        loud = speech_bounds(audio, sr)
        return (*loud, False) if loud else None
    first = int(np.flatnonzero(np.concatenate([[0], total[:last]]) == before[last])[-1])
    start, end = first * frame / sr, (last + 1) * frame / sr
    clear = not noisy or bool(background <= peak * 0.45 and 0.2 <= end - start <= 2.8)
    if not clear and speech_bounds(audio, sr) is None:
        return None  # only noise
    return start, end, clear


def _window(audio: np.ndarray, start: int, length: int) -> np.ndarray:
    """audio[start:start+length], zero-padded where the window runs past either end."""
    out = np.zeros(length, dtype=np.float32)
    src_lo, src_hi = max(start, 0), min(start + length, len(audio))
    if src_hi > src_lo:
        out[src_lo - start : src_hi - start] = audio[src_lo:src_hi]
    return out


def trim_positive(audio: np.ndarray, rng: random.Random, sr: int = SR) -> np.ndarray | None:
    """2.0 s ending 0-200 ms after the phrase ends, like livekit's synthetic positives. None if the
    phrase can't be told from the background: a clip of music labelled as the phrase is worse."""
    bounds = phrase_bounds(audio, sr)
    if bounds is None or not bounds[2]:
        return None
    end = int((bounds[1] + rng.uniform(0, END_JITTER)) * sr)
    length = int(CLIP_SECONDS * sr)
    return _window(audio, end - length, length)


def trim_negative(audio: np.ndarray, sr: int = SR) -> np.ndarray | None:
    """2.0 s centred on the speech (a best guess is fine: the background is a negative too)."""
    bounds = phrase_bounds(audio, sr)
    if bounds is None:
        return None
    centre = int((bounds[0] + bounds[1]) / 2 * sr)
    length = int(CLIP_SECONDS * sr)
    return _window(audio, centre - length // 2, length)


def chunk_long(audio: np.ndarray, sr: int = SR, hop_seconds: float = 1.0) -> list[np.ndarray]:
    """Cut a long everyday-speech recording into overlapping 2.0 s clips, skipping silent ones."""
    length, hop = int(CLIP_SECONDS * sr), int(hop_seconds * sr)
    chunks = []
    for start in range(0, max(len(audio) - length, 0) + 1, hop):
        chunk = audio[start : start + length]
        if len(chunk) == length and speech_bounds(chunk, sr) is not None:
            chunks.append(chunk.astype(np.float32))
    return chunks


def speaker_perturb(audio: np.ndarray, rng: random.Random) -> np.ndarray:
    """Speed perturbation (x0.88-1.12): shifts pitch and vocal-tract length together, a standard
    way to make one speaker sound like several. Applied to the full recording, before trimming."""
    return resample(audio, rng.uniform(0.88, 1.12))


# --- writing training copies -----------------------------------------------------------------


def write_copies(
    clips: list[RealClip],
    role: str,
    dest: Path,
    repeat: int,
    speaker_aug: bool,
    seed: str,
    start_index: int = REAL_INDEX_START,
) -> tuple[int, int]:
    """Write `repeat` training clips per recording into `dest` as clip_9NNNNN.wav.

    role is "pos" or "neg" (how this model should treat these recordings). Long recordings are
    cut into many clips and written once each (they're already many examples). Returns
    (next free index, number of recordings skipped); the skipped files are printed.
    """
    import soundfile as sf

    dest.mkdir(parents=True, exist_ok=True)
    index, skipped = start_index, []
    for clip in clips:
        rng = random.Random(f"{seed}:{clip.path.name}:{clip.speaker}")
        audio = load(clip.path)
        if len(audio) / SR > LONG_SECONDS:
            for chunk in chunk_long(audio):
                sf.write(str(dest / f"clip_{index:06d}.wav"), chunk, SR)
                index += 1
            continue
        for copy in range(repeat):
            source = speaker_perturb(audio, rng) if speaker_aug and copy > 0 else audio
            out = trim_positive(source, rng) if role == "pos" else trim_negative(source)
            if out is None:
                if copy == 0:
                    skipped.append(clip)
                    break
                continue  # a borderline take: only this speed-perturbed copy was unclear
            sf.write(str(dest / f"clip_{index:06d}.wav"), out, SR)
            index += 1
    if skipped:
        print(f"  skipped {len(skipped)} {role} recordings (no speech, or background as loud):")
        for clip in skipped:
            print(f"    {clip.speaker}/{clip.mode}/{clip.path.name}")
    return index, len(skipped)
