"""Opt-in, read-only checks against Jarvie's real provider APIs."""

import os
from datetime import UTC, datetime, timedelta
from urllib.parse import quote

import httpx
import pytest

from jarvie.usage.providers import CARTESIA_API, CARTESIA_VERSION, DEEPGRAM_API, OPENAI_API

live = pytest.mark.skipif(
    os.environ.get("JARVIE_LIVE_KEYS") != "1", reason="set JARVIE_LIVE_KEYS=1 for provider checks"
)


def _probe(key_name, url, expected_field, *, header="Authorization", prefix="Bearer ", **options):
    key = os.environ.get(key_name)
    if not key:
        pytest.skip(f"{key_name} is unset")
    headers = {header: f"{prefix}{key}", **options.pop("headers", {})}
    try:
        response = httpx.get(url, headers=headers, timeout=10, follow_redirects=False, **options)
    except (httpx.HTTPError, ValueError) as exc:
        pytest.fail(f"{key_name}: request failed ({type(exc).__name__})", pytrace=False)
    if response.status_code != 200:
        pytest.fail(f"{key_name}: provider returned HTTP {response.status_code}", pytrace=False)
    try:
        body = response.json()
    except ValueError:
        pytest.fail(f"{key_name}: provider did not return JSON", pytrace=False)
    if not isinstance(body, dict) or expected_field not in body:
        pytest.fail(f"{key_name}: provider response is missing {expected_field}", pytrace=False)


@live
def test_openai_key():
    model = quote(os.environ.get("OPENAI_MODEL", "gpt-4.1"), safe="")
    _probe("OPENAI_API_KEY", f"{OPENAI_API}/models/{model}", "id")


@live
def test_deepgram_key():
    _probe("DEEPGRAM_API_KEY", f"{DEEPGRAM_API}/projects", "projects", prefix="Token ")


@live
def test_cartesia_key():
    voice = quote(
        os.environ.get("CARTESIA_VOICE_ID", "71a7ad14-091c-4e8e-a314-022ece01c121"), safe=""
    )
    _probe(
        "CARTESIA_API_KEY",
        f"{CARTESIA_API}/voices/{voice}",
        "id",
        headers={"Cartesia-Version": CARTESIA_VERSION},
    )


@live
def test_anthropic_key():
    _probe(
        "ANTHROPIC_API_KEY",
        "https://api.anthropic.com/v1/models",
        "data",
        header="x-api-key",
        prefix="",
        headers={"anthropic-version": "2023-06-01"},
        params={"limit": 1},
    )


@live
def test_hunter_key():
    _probe("HUNTER_API_KEY", "https://api.hunter.io/v2/account", "data")


@live
def test_semantic_scholar_key():
    _probe(
        "S2_API_KEY",
        "https://api.semanticscholar.org/graph/v1/paper/ARXIV:1706.03762",
        "paperId",
        header="x-api-key",
        prefix="",
    )


@live
def test_openai_admin_key():
    yesterday = datetime.now(UTC) - timedelta(days=1)
    _probe(
        "OPENAI_ADMIN_KEY",
        f"{OPENAI_API}/organization/costs",
        "data",
        params={"start_time": int(yesterday.timestamp()), "limit": 1},
    )


@live
def test_cartesia_admin_key():
    yesterday = datetime.now(UTC) - timedelta(days=1)
    _probe(
        "CARTESIA_ADMIN_KEY",
        f"{CARTESIA_API}/usage/credits",
        "data",
        headers={"Cartesia-Version": CARTESIA_VERSION},
        params={"start_ts": yesterday.isoformat()},
    )


def test_probe_failure_hides_provider_response(monkeypatch):
    monkeypatch.setenv("EXAMPLE_KEY", "synthetic-secret")

    def reject(*args, **kwargs):
        assert kwargs["headers"]["Authorization"] == "Bearer synthetic-secret"
        return httpx.Response(401, json={"error": "synthetic-secret"})

    monkeypatch.setattr(httpx, "get", reject)
    with pytest.raises(pytest.fail.Exception) as error:
        _probe("EXAMPLE_KEY", "https://example.invalid", "data")
    assert str(error.value) == "EXAMPLE_KEY: provider returned HTTP 401"
