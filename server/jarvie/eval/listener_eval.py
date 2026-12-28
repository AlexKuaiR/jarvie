"""Try several sensitivities on your recordings through the listener's own code.

Each recording is played into jarvie.listener.wait_for_phrase, so the model, the reset after it
fires, the 3-second clip, the Deepgram request and the phrase check are the ones that run live.
Only the microphone is replaced. Run from server/, with DEEPGRAM_API_KEY in server/.env:

    uv run python -m jarvie.eval.listener_eval           # training takes: choose a threshold here
    uv run python -m jarvie.eval.listener_eval --test    # test takes: only to confirm the choice

The wake model never trained on either set. Clips on which it fires are sent to Deepgram, as they
are live. Transcripts are kept in ~/jarvie-data/listener_eval.jsonl, so a second run sends nothing.
"""

import argparse
import hashlib
import json
import re
import sys
import threading
from collections.abc import Callable, Iterator
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd
from loguru import logger

from training import real_data as rd

from .. import config, listener
from ..wake_phrases import deepgram_transcriber, normalize

THRESHOLDS = (0.3, 0.4, 0.5, 0.6, 0.7, 0.8)
WORKERS = 6


@dataclass
class Result:
    """What the listener did with one recording at one threshold."""

    fired: int = 0  # times the model fired, so times a clip went to Deepgram
    woke: int = 0  # times Deepgram confirmed it
    heard: list[str] = field(default_factory=list)


def is_wake_phrase(clip: rd.RealClip) -> bool:
    spoken = re.sub(r"\([^)]*\)", " ", clip.text.lower())  # "(whispered)" isn't spoken
    spoken = re.sub(r"([a-z])\1{2,}", r"\1", spoken)  # stretched: "waaake up"
    return clip.kind == "pos" and rd.says_jarvie(clip.text) and "wake up" in normalize(spoken)


def blocks_of(audio: np.ndarray) -> Iterator[np.ndarray]:
    """80 ms blocks, with a second of silence on each side."""
    pad = np.zeros(listener.RATE, np.float32)
    audio = np.concatenate([pad, audio, pad])
    for i in range(0, len(audio) - listener.BLOCK + 1, listener.BLOCK):
        yield audio[i : i + listener.BLOCK]


def play(detector, audio: np.ndarray, transcribe, threshold: float) -> Result:
    result = Result()

    def record(clip: bytes) -> str:
        result.fired += 1
        transcript = transcribe(clip)
        result.heard.append(transcript)
        return transcript

    detector.reset()
    blocks = blocks_of(audio)
    while listener.wait_for_phrase(blocks, detector, record, lambda state: None, threshold):
        result.woke += 1  # then carry on: a long recording can wake it more than once
    return result


def cached(transcribe: Callable[[bytes], str], path: Path) -> Callable[[bytes], str]:
    """Send each clip once. A failed request stops the run: the listener would carry on, and the
    failure would be counted as Deepgram hearing something else."""
    known = {}
    if path.exists():
        known = dict(json.loads(line) for line in path.read_text().splitlines())
    lock = threading.Lock()

    def lookup(clip: bytes) -> str:
        key = hashlib.sha1(clip).hexdigest()
        if key not in known:
            try:
                transcript = transcribe(clip)
            except Exception as e:
                raise SystemExit(f"Deepgram request failed, run it again to continue: {e}") from e
            with lock, path.open("a") as f:
                f.write(json.dumps([key, transcript]) + "\n")
                known[key] = transcript
        return known[key]

    return lookup


def sweep(
    clips: list[rd.RealClip], transcribe, thresholds=THRESHOLDS, make_detector=listener.Detector
) -> pd.DataFrame:
    """One row per recording and threshold."""
    local = threading.local()

    def run(clip: rd.RealClip) -> list[dict]:
        if not hasattr(local, "detector"):
            local.detector = make_detector()  # it has state, so one per thread
        audio = rd.load(clip.path)
        seconds = len(audio) / rd.SR
        place, condition = clip.path.stem.split("_")[1:3]
        kind = "long" if seconds > rd.LONG_SECONDS else "wake" if is_wake_phrase(clip) else "other"
        rows = []
        for t in sorted(thresholds):
            # Not firing at one threshold means not firing at any higher one.
            quiet = rows and not rows[-1]["fired"]
            r = Result() if quiet else play(local.detector, audio, transcribe, t)
            rows.append(
                {
                    "threshold": t,
                    "kind": kind,
                    "place": f"{place}/{condition.split('-')[0]}",
                    "file": clip.path.name,
                    "text": clip.text,
                    "seconds": seconds,
                    **vars(r),
                }
            )
        return rows

    with ThreadPoolExecutor(WORKERS) as pool:
        return pd.DataFrame([row for rows in pool.map(run, clips) for row in rows])


def summary(results: pd.DataFrame) -> pd.DataFrame:
    """One row per threshold. "model" is the wake model alone; "woke" is after Deepgram."""
    rows = {}
    for t, d in results.groupby("threshold"):
        wake, other, long = (d[d.kind == k] for k in ("wake", "other", "long"))
        row = {
            "phrase: model": f"{(wake.fired > 0).sum()}/{len(wake)}",
            "phrase: woke": f"{(wake.woke > 0).sum()}/{len(wake)}",
            "other: model": f"{(other.fired > 0).sum()}/{len(other)}",
            "other: woke": f"{(other.woke > 0).sum()}/{len(other)}",
        }
        hours = long.seconds.sum() / 3600
        if hours:
            row["model per hour"] = f"{long.fired.sum() / hours:.1f}"
            row["woke per hour"] = f"{long.woke.sum() / hours:.1f}"
        rows[t] = row
    return pd.DataFrame(rows).T.rename_axis("threshold")


def by_place(results: pd.DataFrame) -> pd.DataFrame:
    wake = results[results.kind == "wake"]
    woke = (wake.woke > 0).groupby([wake.threshold, wake.place])
    return woke.agg(lambda s: f"{s.sum()}/{len(s)}").unstack()


def load_clips(data: Path, test: bool) -> list[rd.RealClip]:
    if not test:
        return rd.collect(data / "real" / "v1")
    # Test takes are in audio/<mode>/; those without a manifest entry are old clips to leave out.
    return [c for c in rd.collect(data) if c.path.parent.parent == data / "audio" and c.text]


def main() -> None:
    import os

    from dotenv import load_dotenv

    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--test", action="store_true", help="use the test takes")
    args = parser.parse_args()
    load_dotenv(listener.SERVER_DIR / ".env", override=True)
    key = os.getenv("DEEPGRAM_API_KEY")
    if not key:
        sys.exit("DEEPGRAM_API_KEY is not set")
    clips = load_clips(config.DATA_DIR, args.test)
    if not any(is_wake_phrase(c) for c in clips):
        sys.exit("no 'jarvie, wake up' recordings found")

    logger.disable("jarvie.listener")
    listener.bot_running = lambda: False  # a running Jarvie must not change the results
    transcribe = deepgram_transcriber(key, request_options={"timeout": 20, "max_retries": 3})
    results = sweep(clips, cached(transcribe, config.DATA_DIR / "listener_eval.jsonl"))

    lowest = results[results.threshold == results.threshold.min()]  # each recording once
    hours = lowest[lowest.kind == "long"].seconds.sum() / 3600
    print(f"\nLive threshold: {listener.THRESHOLD}. Everyday audio: {hours:.2f} hours.\n")
    print(summary(results).to_string())
    print("\n'jarvie, wake up' that woke it, by place:\n")
    print(by_place(results).to_string())
    for title, rows in (
        ("Deepgram rejected a real phrase", lowest[(lowest.kind == "wake") & (lowest.woke == 0)]),
        ("Woke on something else", lowest[(lowest.kind != "wake") & (lowest.woke > 0)]),
    ):
        rows = rows[rows.fired > 0]
        print(f"\n{title}, at {results.threshold.min()}: {len(rows)}")
        for r in rows.itertuples():
            print(f"  {r.file}  said: {r.text!r}  heard: {r.heard}")


if __name__ == "__main__":
    main()
