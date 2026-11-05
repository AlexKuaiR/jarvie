"""Caches readings, so opening or refreshing the page doesn't hit the services each time."""

import threading
import time
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor

import httpx
from loguru import logger

from . import providers
from .readings import ERROR, NOT_SET_UP, SESSION_SOURCE, UsageReading

CACHE_SECONDS = 300.0
MIN_REFRESH_SECONDS = 60.0

Provider = Callable[[], list[UsageReading]]


class UsageService:
    """Runs only when asked: there's no background polling."""

    def __init__(
        self,
        sources: dict[str, Provider],
        cache_seconds: float = CACHE_SECONDS,
        min_refresh_seconds: float = MIN_REFRESH_SECONDS,
        clock: Callable[[], float] = time.monotonic,
    ):
        self._sources = sources
        self._cache_seconds = cache_seconds
        self._min_refresh_seconds = min_refresh_seconds
        self._clock = clock
        self._cache: dict[str, tuple[float, list[UsageReading]]] = {}
        self._lock = threading.Lock()

    def _read_one(self, name: str, force: bool, now: float) -> list[UsageReading]:
        cached = self._cache.get(name)
        if cached:
            max_age = self._min_refresh_seconds if force else self._cache_seconds
            if now - cached[0] < max_age:
                return cached[1]
        try:
            readings = self._sources[name]()
        except Exception as e:  # one service failing must never take the others down
            logger.warning("usage: {} failed: {}", name, type(e).__name__)
            readings = [UsageReading(name, name, ERROR, detail="couldn't read this service")]
        # Session counts change constantly, and "not set up" with no timestamp means nothing was
        # fetched, so neither is worth keeping. Errors are, or a failing service gets retried on
        # every request.
        if not any(
            r.source == SESSION_SOURCE or (r.state == NOT_SET_UP and r.updated_at is None)
            for r in readings
        ):
            self._cache[name] = (now, readings)
        return readings

    def read(self, force: bool = False) -> list[UsageReading]:
        with self._lock:
            now = self._clock()
            with ThreadPoolExecutor(max_workers=len(self._sources) or 1) as pool:
                groups = pool.map(lambda n: self._read_one(n, force, now), self._sources)
                return [r for group in groups for r in group]


def default_service() -> UsageService:
    client = httpx.Client(timeout=providers.HTTP_TIMEOUT)
    return UsageService(
        {
            "deepgram": lambda: providers.deepgram(client),
            "openai": lambda: providers.openai(client),
            "cartesia": lambda: providers.cartesia(client),
            "claude_code": providers.claude_code,
            "codex": providers.codex,
        }
    )
