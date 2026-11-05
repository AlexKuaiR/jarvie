"""Read each service's usage. No model is involved in any of these.

Error text is always one of a few fixed messages rather than an exception's own text, so a key
in a URL or header can never reach the page.
"""

import json
import os
import subprocess
import threading
import time
from collections.abc import Callable
from datetime import UTC, datetime
from pathlib import Path

import httpx
from loguru import logger

from .claude_statusline import SNAPSHOT
from .readings import (
    COUNT,
    ERROR,
    NOT_SET_UP,
    OK,
    PERCENT,
    REMAINING,
    SESSION_SOURCE,
    SPEND,
    STALE,
    UsageReading,
)
from .session import SESSION, SessionTotals

DEEPGRAM_API = "https://api.deepgram.com/v1"
OPENAI_API = "https://api.openai.com/v1"
CARTESIA_API = "https://api.cartesia.ai"
CARTESIA_VERSION = "2026-08-14"
HTTP_TIMEOUT = 10.0
CODEX_TIMEOUT = 20.0
CLAUDE_STALE_AFTER = 6 * 3600  # seconds since Claude Code last refreshed its status line
MAX_PAGES = 5  # a month of daily buckets fits in one; this just stops a runaway loop


def _http_error_message(e: httpx.HTTPError) -> str:
    if isinstance(e, httpx.HTTPStatusError):
        code = e.response.status_code
        if code in (401, 403):
            return "key lacks permission"
        if code == 429:
            return "rate limited, try again soon"
        return f"service returned {code}"
    if isinstance(e, httpx.TimeoutException):
        return "timed out"
    return "couldn't reach the service"


def _guarded(service: str, label: str, fetch: Callable[[], UsageReading]) -> UsageReading:
    try:
        return fetch()
    except httpx.HTTPError as e:
        message = _http_error_message(e)
    except (KeyError, TypeError, ValueError, AttributeError):
        message = "unexpected response"
    logger.warning("usage: {}: {}", service, message)
    return UsageReading(service, label, ERROR, detail=message, updated_at=time.time())


def _month_start(now: datetime | None = None) -> datetime:
    return (now or datetime.now(UTC)).replace(day=1, hour=0, minute=0, second=0, microsecond=0)


def deepgram(client: httpx.Client) -> list[UsageReading]:
    key = os.getenv("DEEPGRAM_API_KEY")
    if not key:
        return [UsageReading("deepgram", "Deepgram", NOT_SET_UP, detail="Set DEEPGRAM_API_KEY")]

    def fetch() -> UsageReading:
        headers = {"Authorization": f"Token {key}"}
        project = os.getenv("DEEPGRAM_PROJECT_ID")
        detail = "Deepgram's reported balance for this project."
        if not project:
            r = client.get(f"{DEEPGRAM_API}/projects", headers=headers)
            r.raise_for_status()
            projects = r.json()["projects"]
            if not projects:
                raise ValueError("no projects")
            project = projects[0]["project_id"]
            if len(projects) > 1:
                detail = "Your key sees several projects; set DEEPGRAM_PROJECT_ID to choose one."
        r = client.get(f"{DEEPGRAM_API}/projects/{project}/balances", headers=headers)
        r.raise_for_status()
        balances = r.json()["balances"]
        if not balances or len({b["units"] for b in balances}) > 1:
            raise ValueError("no single balance")
        return UsageReading(
            "deepgram",
            "Deepgram",
            OK,
            REMAINING,
            sum(b["amount"] for b in balances),
            balances[0]["units"],
            source="Deepgram balances API",
            detail=detail,
            updated_at=time.time(),
        )

    return [_guarded("deepgram", "Deepgram", fetch)]


def _session_reading(
    service: str, label: str, count: float | None, unit: str, key_name: str
) -> UsageReading:
    if count is None:
        return UsageReading(
            service,
            label,
            NOT_SET_UP,
            detail=f"Nothing counted yet. Set {key_name} for account-wide use.",
        )
    return UsageReading(
        service,
        label,
        OK,
        COUNT,
        count,
        unit,
        source=SESSION_SOURCE,
        detail=f"Only what this bot used since it started. Set {key_name} for account-wide use.",
        updated_at=time.time(),
    )


def openai(client: httpx.Client, session: SessionTotals = SESSION) -> list[UsageReading]:
    key = os.getenv("OPENAI_ADMIN_KEY")
    if not key:
        return [
            _session_reading("openai", "OpenAI", session.llm_tokens, "tokens", "OPENAI_ADMIN_KEY")
        ]

    def fetch() -> UsageReading:
        params = {"start_time": int(_month_start().timestamp()), "limit": 31}
        total = 0.0
        currencies = set()
        for _ in range(MAX_PAGES):
            r = client.get(
                f"{OPENAI_API}/organization/costs",
                headers={"Authorization": f"Bearer {key}"},
                params=params,
            )
            r.raise_for_status()
            body = r.json()
            for bucket in body["data"]:
                for result in bucket["results"]:
                    total += float(result["amount"]["value"])
                    currencies.add(result["amount"]["currency"])
            if not body.get("has_more"):
                break
            params["page"] = body["next_page"]
        else:
            raise ValueError("too many pages")
        if len(currencies) > 1:
            raise ValueError("several currencies")
        return UsageReading(
            "openai",
            "OpenAI",
            OK,
            SPEND,
            total,
            (currencies.pop() if currencies else "usd").upper(),
            source="OpenAI Costs API, this month",
            detail="Spend this month. OpenAI has no balance API, so type your own limit.",
            updated_at=time.time(),
        )

    return [_guarded("openai", "OpenAI", fetch)]


def cartesia(client: httpx.Client, session: SessionTotals = SESSION) -> list[UsageReading]:
    key = os.getenv("CARTESIA_ADMIN_KEY")
    if not key:
        return [
            _session_reading(
                "cartesia", "Cartesia", session.tts_characters, "characters", "CARTESIA_ADMIN_KEY"
            )
        ]

    def fetch() -> UsageReading:
        r = client.get(
            f"{CARTESIA_API}/usage/credits",
            headers={"Authorization": f"Bearer {key}", "Cartesia-Version": CARTESIA_VERSION},
            params={"start_ts": _month_start().isoformat()},
        )
        r.raise_for_status()
        return UsageReading(
            "cartesia",
            "Cartesia",
            OK,
            SPEND,
            sum(b["credits"] for b in r.json()["data"]),
            "credits",
            source="Cartesia usage API, this month",
            detail="Credits used this month. Your balance is only on Cartesia's site, "
            "so type your plan's credits as the limit.",
            updated_at=time.time(),
        )

    return [_guarded("cartesia", "Cartesia", fetch)]


def claude_code(path: Path = SNAPSHOT, now: float | None = None) -> list[UsageReading]:
    label = "Claude Code"
    now = now or time.time()
    try:
        saved = json.loads(path.read_text())
        limits, saved_at = saved["rate_limits"], float(saved["saved_at"])
    except FileNotFoundError:
        return [
            UsageReading(
                "claude_code", label, NOT_SET_UP, detail="Appears after Claude Code's next reply."
            )
        ]
    except (OSError, ValueError, KeyError, TypeError):
        return [UsageReading("claude_code", label, ERROR, detail="unexpected response")]
    state = STALE if now - saved_at > CLAUDE_STALE_AFTER else OK
    readings = []
    for key, window in (("five_hour", "5-hour"), ("seven_day", "7-day")):
        item = limits.get(key)
        if not isinstance(item, dict) or item.get("used_percentage") is None:
            continue
        resets_at = item.get("resets_at")
        if resets_at is not None and resets_at <= now:
            continue  # that window has reset, so the old percentage no longer means anything
        readings.append(
            UsageReading(
                "claude_code",
                f"{label} {window}",
                state,
                PERCENT,
                float(item["used_percentage"]),
                "%",
                resets_at,
                "Claude Code status line",
                "Updates only while an interactive Claude Code session is running.",
                saved_at,
            )
        )
    if not readings:
        return [
            UsageReading(
                "claude_code",
                label,
                STALE,
                detail="The last limits seen have reset. Updates on Claude Code's next reply.",
                updated_at=saved_at,
            )
        ]
    return readings


def _codex_limits(popen=subprocess.Popen, timeout: float = CODEX_TIMEOUT) -> dict:
    """Ask a short-lived `codex app-server` for the limits, over stdin and stdout.

    Sends only initialize and the read. The protocol also has calls that spend things, such as
    consuming a reset credit, and nothing here may ever send one.
    """
    proc = popen(
        ["codex", "app-server"],
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        stderr=subprocess.DEVNULL,
        text=True,
    )
    watchdog = threading.Timer(timeout, proc.kill)  # a blocked read ends when the process dies
    watchdog.start()

    def send(message: dict) -> None:
        proc.stdin.write(json.dumps(message) + "\n")
        proc.stdin.flush()

    def reply_to(request_id: int) -> dict:
        for line in proc.stdout:
            try:
                message = json.loads(line)
            except ValueError:
                continue
            if isinstance(message, dict) and message.get("id") == request_id:
                if "error" in message:
                    raise PermissionError
                return message["result"]
        raise TimeoutError

    try:
        send(
            {
                "id": 1,
                "method": "initialize",
                "params": {"clientInfo": {"name": "jarvie", "version": "1"}},
            }
        )
        reply_to(1)
        send({"method": "initialized"})
        send({"id": 2, "method": "account/rateLimits/read"})
        return reply_to(2)
    finally:
        watchdog.cancel()
        proc.kill()
        proc.wait()


def _window_name(minutes: int | None, fallback: str) -> str:
    if minutes is None:
        return fallback
    if minutes % 1440 == 0:
        return "weekly" if minutes == 10080 else f"{minutes // 1440}-day"
    return f"{minutes // 60}-hour" if minutes % 60 == 0 else f"{minutes}-minute"


def codex(popen=subprocess.Popen, timeout: float = CODEX_TIMEOUT) -> list[UsageReading]:
    label = "Codex"
    message = None
    state = ERROR
    try:
        limits = _codex_limits(popen, timeout)["rateLimits"]
    except FileNotFoundError:
        message, state = "Codex isn't installed", NOT_SET_UP
    except PermissionError:
        message, state = "Sign in with ChatGPT: run codex once", NOT_SET_UP
    except TimeoutError:
        message = "timed out"
    except (OSError, KeyError, TypeError, ValueError):
        message = "unexpected response"
    if message:
        logger.warning("usage: codex: {}", message)
        return [UsageReading("codex", label, state, detail=message, updated_at=time.time())]
    readings = []
    for key, fallback in (("primary", "short window"), ("secondary", "long window")):
        window = limits.get(key)
        if not isinstance(window, dict) or window.get("usedPercent") is None:
            continue
        name = _window_name(window.get("windowDurationMins"), fallback)
        readings.append(
            UsageReading(
                "codex",
                f"{label} {name}",
                OK,
                PERCENT,
                float(window["usedPercent"]),
                "%",
                window.get("resetsAt"),
                "codex app-server (experimental)",
                updated_at=time.time(),
            )
        )
    return readings or [
        UsageReading("codex", label, ERROR, detail="unexpected response", updated_at=time.time())
    ]
