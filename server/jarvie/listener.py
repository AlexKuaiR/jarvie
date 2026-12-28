"""Wait for "Jarvie, wake up", then start a conversation: python -m jarvie.listener

The Mac menu bar app (server/macos/) turns this on and off. The microphone audio stays on this
machine until the local model fires; then the last 3 seconds go to Deepgram to confirm the phrase.
A confirmed phrase starts bot.py and opens its page. When the conversation ends, it listens again.

It prints one word per state change (listening, checking, talking, silent) for the menu bar app,
and logs to ~/jarvie-data/logs/listener.log.
"""

import io
import os
import queue
import signal
import socket
import subprocess
import sys
import threading
import time
import wave
from collections import deque
from collections.abc import Callable, Generator, Iterator
from pathlib import Path

import numpy as np
from loguru import logger

from . import config
from .wake_phrases import LISTENER_PHRASES, deepgram_transcriber, phrase_pattern, transcript_detects

SERVER_DIR = Path(__file__).resolve().parents[1]
MODEL = SERVER_DIR / "models" / "live" / "jarvie_wake_up.onnx"
THRESHOLD = 0.4  # from jarvie/eval/listener_eval.py; see docs/wakeword-mac-listener-plan.md
RATE = 16000
BLOCK = 1280  # the model takes 80 ms at a time
KEEP_BLOCKS = 38  # about 3 s
TAIL_BLOCKS = 4  # the model can fire before the last word is over
SILENT_BLOCKS = 125  # 10 s of exact zeros: no permission, or a dead device
PORT = 7860


class MicrophoneError(Exception):
    pass


class Detector:
    """Scores 80 ms blocks with a livekit-wakeword 2 model.

    shortcut: copies the stepping code of livekit-wakeword 2's WakeWordModel, because 0.3.0 is
    installed for evaluation; use that class once the project moves to 2.x.
    """

    def __init__(self, path: Path = MODEL):
        import onnxruntime as ort

        options = ort.SessionOptions()
        options.intra_op_num_threads = 1
        # LiveKit's fix for wrong results from onnxruntime on arm64.
        options.add_session_config_entry("mlas.disable_kleidiai", "1")
        self._session = ort.InferenceSession(str(path), options, providers=["CPUExecutionProvider"])
        self._names = [o.name.removesuffix("_out") for o in self._session.get_outputs()[1:]]
        self._state = {
            i.name: np.zeros(i.shape, np.int64 if "int64" in i.type else np.float32)
            for i in self._session.get_inputs()
            if i.name != "chunk"
        }
        for _ in range(25):  # 2 s of silence, as in training
            self.score(np.zeros(BLOCK, np.float32))
        self._warm = self._state

    def score(self, block: np.ndarray) -> float:
        out = self._session.run(None, {"chunk": block[None], **self._state})
        self._state = dict(zip(self._names, out[1:]))
        return float(np.asarray(out[0]).reshape(-1)[0])

    def reset(self) -> None:
        self._state = self._warm


def wav(audio: np.ndarray) -> bytes:
    buffer = io.BytesIO()
    with wave.open(buffer, "wb") as f:
        f.setnchannels(1)
        f.setsampwidth(2)
        f.setframerate(RATE)
        f.writeframes((np.clip(audio, -1, 1) * 32767).astype("<i2").tobytes())
    return buffer.getvalue()


def wait_for_phrase(
    blocks: Iterator[np.ndarray],
    detector: Detector,
    transcribe: Callable[[bytes], str],
    report: Callable[[str], None],
    threshold: float = THRESHOLD,
) -> bool:
    """True once the phrase is heard and confirmed; False if `blocks` ends first (switched off)."""
    pattern = phrase_pattern(LISTENER_PHRASES)
    recent: deque[np.ndarray] = deque(maxlen=KEEP_BLOCKS)
    zeros = 0
    report("listening")
    for block in blocks:
        recent.append(block)
        zeros = 0 if block.any() else zeros + 1
        if zeros >= SILENT_BLOCKS:
            raise MicrophoneError("the microphone delivers only silence")
        score = detector.score(block)
        if score < threshold:
            continue
        detector.reset()
        if bot_running():
            logger.info("score {:.2f}, ignored: something already uses port {}", score, PORT)
            continue
        report("checking")
        for _ in range(TAIL_BLOCKS):
            tail = next(blocks, None)
            if tail is None:
                return False
            recent.append(tail)
        try:
            transcript = transcribe(wav(np.concatenate(recent)))
        except Exception as e:  # offline, timeout, bad key: stay asleep and keep listening
            logger.warning("score {:.2f}, couldn't check it with Deepgram: {}", score, e)
        else:
            confirmed = transcript_detects(transcript, pattern)
            logger.info(
                "score {:.2f}, heard {!r}: {}", score, transcript, "wake" if confirmed else "no"
            )
            if confirmed:
                return True
        report("listening")
    return False


def microphone(stop: threading.Event) -> Generator[np.ndarray, None, None]:
    """80 ms blocks from the system's input device until `stop` is set."""
    import sounddevice as sd

    blocks: queue.Queue[np.ndarray] = queue.Queue()

    def on_audio(data, frames, when, status):
        blocks.put(data[:, 0].copy())

    try:
        with sd.InputStream(
            samplerate=RATE, blocksize=BLOCK, channels=1, dtype="float32", callback=on_audio
        ):
            while not stop.is_set():
                yield blocks.get(timeout=5)
    except queue.Empty:
        raise MicrophoneError("the microphone stopped delivering audio") from None
    except sd.PortAudioError as e:
        raise MicrophoneError(str(e)) from e


def bot_running() -> bool:
    try:
        socket.create_connection(("localhost", PORT), timeout=1).close()
        return True
    except OSError:
        return False


def converse() -> None:
    """Run bot.py for one conversation and wait for it to exit."""
    env = {**os.environ, "JARVIE_ONE_SESSION": "1"}
    with (logs() / "bot.log").open("a") as log:
        bot = subprocess.Popen(
            [sys.executable, "bot.py"],
            cwd=SERVER_DIR,
            env=env,
            stdin=subprocess.DEVNULL,
            stdout=log,
            stderr=subprocess.STDOUT,
        )
    while bot.poll() is None and not bot_running():
        time.sleep(0.1)
    if bot.poll() is not None:
        logger.error("bot.py stopped before it was ready; see {}", logs() / "bot.log")
        return
    try:
        open_window(f"http://localhost:{PORT}/client/?wake=1")
        bot.wait()  # it gives up by itself if the page never connects
    finally:
        close_window()
    logger.info("conversation over")


def logs() -> Path:
    path = config.DATA_DIR / "logs"
    path.mkdir(parents=True, exist_ok=True)
    return path


# --- macOS only: replace these when moving to another machine -------------------------------------


def wake_sound() -> None:
    subprocess.Popen(["afplay", "/System/Library/Sounds/Glass.aiff"])


def _profile() -> str:
    # Its own Chrome profile: remembers the microphone permission, may play sound without a click,
    # and can be closed without touching other windows.
    return f"--user-data-dir={config.DATA_DIR / 'chrome-profile'}"


def open_window(url: str) -> None:
    flags = ["--autoplay-policy=no-user-gesture-required", "--no-first-run"]
    subprocess.run(
        ["open", "-na", "Google Chrome", "--args", _profile(), f"--app={url}", *flags], check=False
    )


def close_window() -> None:
    subprocess.run(["pkill", "-f", "--", _profile()], check=False)


# --------------------------------------------------------------------------------------------------


def report(state: str) -> None:
    try:
        print(state, flush=True)
    except OSError:
        pass  # the menu bar app quit during a conversation


def main() -> None:
    from dotenv import load_dotenv

    load_dotenv(SERVER_DIR / ".env", override=True)
    logger.add(logs() / "listener.log", rotation="1 MB", retention=3)
    key = os.getenv("DEEPGRAM_API_KEY")
    if not key:
        logger.error("DEEPGRAM_API_KEY is not set")
        sys.exit(1)
    transcribe = deepgram_transcriber(key, request_options={"timeout": 5, "max_retries": 0})

    stop = threading.Event()
    for sig in (signal.SIGTERM, signal.SIGINT):
        signal.signal(sig, lambda *_: stop.set())  # a running conversation still finishes
    parent = os.getppid()

    def stop_if_orphaned():  # the menu bar app crashed: don't hold the microphone forever
        while os.getppid() == parent:
            time.sleep(2)
        stop.set()

    threading.Thread(target=stop_if_orphaned, daemon=True).start()

    detector = Detector()
    try:
        while not stop.is_set():
            detector.reset()
            blocks = microphone(stop)
            try:
                woke = wait_for_phrase(blocks, detector, transcribe, report)
            finally:
                blocks.close()  # frees the microphone before the browser needs it
            if woke:
                report("talking")
                wake_sound()
                converse()
    except MicrophoneError as e:
        logger.error("{}; exiting so the menu bar app can start a fresh one", e)
        report("silent")
        sys.exit(1)


if __name__ == "__main__":
    main()
