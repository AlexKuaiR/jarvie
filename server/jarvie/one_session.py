"""Make bot.py exit after one conversation, when the wake-word listener started it.

The listener (jarvie/listener.py) sets JARVIE_ONE_SESSION=1 and listens again once the process
exits. Without that variable every function here does nothing, and bot.py serves until Ctrl-C.
"""

import os
import signal
import threading

CONNECT_SECONDS = 60  # give up if the page never connects
EXIT_SECONDS = 10  # then exit even if a request or connection is stuck

_waiting: threading.Timer | None = None


def enabled() -> bool:
    return os.getenv("JARVIE_ONE_SESSION") == "1"


def _after(seconds: float, action) -> threading.Timer:
    timer = threading.Timer(seconds, action)
    timer.daemon = True
    timer.start()
    return timer


def _stop() -> None:
    _after(EXIT_SECONDS, lambda: os._exit(1))
    os.kill(os.getpid(), signal.SIGTERM)  # uvicorn shuts down cleanly on this


def arm() -> None:
    """Call before serving."""
    global _waiting
    if enabled():
        _waiting = _after(CONNECT_SECONDS, _stop)


def started() -> None:
    if _waiting:
        _waiting.cancel()


def ended() -> None:
    if enabled():
        _stop()
