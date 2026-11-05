"""The usage bars: reading each service, caching, and adding the widget to the client page."""

import json
import subprocess

import httpx
import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient
from pipecat.frames.frames import MetricsFrame
from pipecat.metrics.metrics import (
    LLMTokenUsage,
    LLMUsageMetricsData,
    STTUsage,
    STTUsageMetricsData,
    TTSUsageMetricsData,
)
from pipecat.observers.base_observer import FramePushed
from pipecat.processors.frame_processor import FrameDirection

from jarvie.usage import claude_statusline, providers
from jarvie.usage.readings import ERROR, NOT_SET_UP, OK, SESSION_SOURCE, STALE, UsageReading
from jarvie.usage.routes import WIDGET_TAG, page_with_widget, register_usage_routes
from jarvie.usage.service import UsageService
from jarvie.usage.session import SessionTotals, UsageObserver

SECRET = "sk-secret-value-that-must-not-leak"


@pytest.fixture(autouse=True)
def no_real_processes_or_keys(monkeypatch):
    """Nothing here may start the real codex, or find a real key in the environment."""

    def blocked(*args, **kwargs):
        raise AssertionError("a test tried to start a real process")

    monkeypatch.setattr(subprocess, "Popen", blocked)
    for name in (
        "DEEPGRAM_API_KEY",
        "DEEPGRAM_PROJECT_ID",
        "OPENAI_ADMIN_KEY",
        "CARTESIA_ADMIN_KEY",
    ):
        monkeypatch.delenv(name, raising=False)


def http(handler) -> httpx.Client:
    return httpx.Client(transport=httpx.MockTransport(handler))


def status(code: int):
    return http(lambda request: httpx.Response(code, json={"error": SECRET}))


def timing_out():
    def handler(request):
        raise httpx.ConnectTimeout(f"timed out with {SECRET}")

    return http(handler)


# --- Deepgram ------------------------------------------------------------------------


def test_deepgram_needs_a_key():
    [r] = providers.deepgram(http(lambda request: pytest.fail("no key, so no request")))
    assert r.state == NOT_SET_UP and r.value is None


def test_deepgram_finds_the_project_and_reads_the_balance(monkeypatch):
    monkeypatch.setenv("DEEPGRAM_API_KEY", SECRET)

    def handler(request):
        assert request.headers["authorization"] == f"Token {SECRET}"
        if request.url.path == "/v1/projects":
            return httpx.Response(200, json={"projects": [{"project_id": "p1", "name": "x"}]})
        assert request.url.path == "/v1/projects/p1/balances"
        return httpx.Response(
            200,
            json={
                "balances": [
                    {"balance_id": "b", "amount": 150.5, "units": "USD", "purchase_order_id": "o"}
                ]
            },
        )

    [r] = providers.deepgram(http(handler))
    assert (r.state, r.value, r.unit, r.kind) == (OK, 150.5, "USD", "remaining")


def test_deepgram_uses_the_project_you_set(monkeypatch):
    monkeypatch.setenv("DEEPGRAM_API_KEY", SECRET)
    monkeypatch.setenv("DEEPGRAM_PROJECT_ID", "mine")
    paths = []

    def handler(request):
        paths.append(request.url.path)
        return httpx.Response(200, json={"balances": [{"amount": 1, "units": "USD"}]})

    providers.deepgram(http(handler))
    assert paths == ["/v1/projects/mine/balances"]


def test_deepgram_says_when_it_chose_among_several_projects(monkeypatch):
    monkeypatch.setenv("DEEPGRAM_API_KEY", SECRET)

    def handler(request):
        if request.url.path == "/v1/projects":
            return httpx.Response(
                200, json={"projects": [{"project_id": "a"}, {"project_id": "b"}]}
            )
        return httpx.Response(200, json={"balances": [{"amount": 1, "units": "USD"}]})

    [r] = providers.deepgram(http(handler))
    assert "DEEPGRAM_PROJECT_ID" in r.detail


@pytest.mark.parametrize(
    "client, message",
    [
        (status(401), "key lacks permission"),
        (status(403), "key lacks permission"),
        (status(429), "rate limited, try again soon"),
        (status(500), "service returned 500"),
        (timing_out(), "timed out"),
    ],
)
def test_failures_become_fixed_messages_without_the_key(monkeypatch, client, message):
    monkeypatch.setenv("DEEPGRAM_API_KEY", SECRET)
    [r] = providers.deepgram(client)
    assert (r.state, r.detail, r.value) == (ERROR, message, None)
    assert SECRET not in json.dumps(r.to_dict())


def test_malformed_response_is_an_error_not_zero(monkeypatch):
    monkeypatch.setenv("DEEPGRAM_API_KEY", SECRET)
    monkeypatch.setenv("DEEPGRAM_PROJECT_ID", "p")
    [r] = providers.deepgram(http(lambda request: httpx.Response(200, json={"balances": []})))
    assert r.state == ERROR and r.value is None


# --- OpenAI --------------------------------------------------------------------------


def cost_bucket(*values):
    return {
        "object": "bucket",
        "start_time": 1,
        "end_time": 2,
        "results": [{"amount": {"value": v, "currency": "usd"}} for v in values],
    }


def test_openai_sums_every_page_of_costs(monkeypatch):
    monkeypatch.setenv("OPENAI_ADMIN_KEY", SECRET)
    pages = []

    def handler(request):
        assert request.url.path == "/v1/organization/costs"
        assert request.headers["authorization"] == f"Bearer {SECRET}"
        assert int(request.url.params["start_time"]) > 0
        pages.append(request.url.params.get("page"))
        if len(pages) == 1:
            body = {"data": [cost_bucket(1.5, 2.0)], "has_more": True, "next_page": "n2"}
        else:
            body = {"data": [cost_bucket(0.25), cost_bucket()], "has_more": False}
        return httpx.Response(200, json=body)

    [r] = providers.openai(http(handler))
    assert pages == [None, "n2"]
    assert (r.state, r.value, r.unit, r.kind) == (OK, 3.75, "USD", "spend")


def test_openai_without_admin_key_counts_this_run_only():
    fail = http(lambda request: pytest.fail("no admin key, so no request"))
    [empty] = providers.openai(fail, SessionTotals())
    assert empty.state == NOT_SET_UP and "OPENAI_ADMIN_KEY" in empty.detail
    [r] = providers.openai(fail, SessionTotals(llm_tokens=120))
    assert (r.value, r.unit, r.source, r.kind) == (120, "tokens", SESSION_SOURCE, "count")


def test_openai_regular_key_is_never_used_for_account_figures(monkeypatch):
    monkeypatch.setenv("OPENAI_API_KEY", SECRET)
    [r] = providers.openai(http(lambda request: pytest.fail("used the wrong key")), SessionTotals())
    assert r.state == NOT_SET_UP


# --- Cartesia ------------------------------------------------------------------------


def test_cartesia_sums_credits_with_the_required_version_header(monkeypatch):
    monkeypatch.setenv("CARTESIA_ADMIN_KEY", SECRET)

    def handler(request):
        assert request.url.path == "/usage/credits"
        assert request.headers["cartesia-version"] == providers.CARTESIA_VERSION
        assert request.headers["authorization"] == f"Bearer {SECRET}"
        assert "start_ts" in request.url.params
        return httpx.Response(
            200,
            json={
                "data": [
                    {"start_ts": "a", "end_ts": "b", "credits": 1200},
                    {"start_ts": "b", "end_ts": "c", "credits": 980},
                ]
            },
        )

    [r] = providers.cartesia(http(handler))
    assert (r.state, r.value, r.unit, r.kind) == (OK, 2180, "credits", "spend")


def test_cartesia_without_admin_key_counts_this_run_only():
    fail = http(lambda request: pytest.fail("no admin key, so no request"))
    [r] = providers.cartesia(fail, SessionTotals(tts_characters=42))
    assert (r.value, r.unit, r.source) == (42, "characters", SESSION_SOURCE)


# --- Claude Code ---------------------------------------------------------------------


NOW = 1_800_000_000.0


def status_line_input(**limits):
    return json.dumps({"model": {"id": "private"}, "cwd": "/private", "rate_limits": limits})


def test_status_line_saves_only_the_limits(tmp_path):
    path = tmp_path / "usage" / "claude.json"
    assert claude_statusline.save_limits(
        status_line_input(five_hour={"used_percentage": 12, "resets_at": 5}), path
    )
    saved = json.loads(path.read_text())
    assert set(saved) == {"saved_at", "rate_limits"}
    assert "private" not in path.read_text()


@pytest.mark.parametrize("raw", ["not json", "[]", "{}", '{"rate_limits": null}', ""])
def test_status_line_ignores_bad_input_and_keeps_the_last_snapshot(tmp_path, raw):
    path = tmp_path / "claude.json"
    path.write_text("previous")
    assert claude_statusline.save_limits(raw, path) is False
    assert path.read_text() == "previous"


def test_status_line_prints_nothing_and_never_fails(tmp_path, capsys):
    claude_statusline.save_limits("not json", tmp_path / "x.json")
    claude_statusline.save_limits(status_line_input(), tmp_path / "x.json")
    assert capsys.readouterr().out == ""


def snapshot(tmp_path, saved_at=NOW, **limits):
    path = tmp_path / "claude.json"
    path.write_text(json.dumps({"saved_at": saved_at, "rate_limits": limits}))
    return path


def test_claude_reads_both_windows(tmp_path):
    path = snapshot(
        tmp_path,
        five_hour={"used_percentage": 23.5, "resets_at": NOW + 100},
        seven_day={"used_percentage": 41, "resets_at": NOW + 1000},
    )
    five, seven = providers.claude_code(path, NOW)
    assert (five.label, five.value, five.resets_at) == ("Claude Code 5-hour", 23.5, NOW + 100)
    assert (seven.label, seven.value, seven.state) == ("Claude Code 7-day", 41, OK)


def test_claude_handles_one_window_being_absent(tmp_path):
    path = snapshot(tmp_path, seven_day={"used_percentage": 41, "resets_at": NOW + 1000})
    assert [r.label for r in providers.claude_code(path, NOW)] == ["Claude Code 7-day"]


def test_claude_drops_a_window_past_its_reset(tmp_path):
    path = snapshot(
        tmp_path,
        five_hour={"used_percentage": 99, "resets_at": NOW - 1},
        seven_day={"used_percentage": 41, "resets_at": NOW + 1000},
    )
    assert [r.label for r in providers.claude_code(path, NOW)] == ["Claude Code 7-day"]


def test_claude_all_windows_reset_shows_no_number(tmp_path):
    path = snapshot(tmp_path, five_hour={"used_percentage": 99, "resets_at": NOW - 1})
    [r] = providers.claude_code(path, NOW)
    assert r.state == STALE and r.value is None


def test_old_snapshot_is_marked_stale(tmp_path):
    path = snapshot(
        tmp_path,
        saved_at=NOW - providers.CLAUDE_STALE_AFTER - 1,
        seven_day={"used_percentage": 41, "resets_at": NOW + 1000},
    )
    [r] = providers.claude_code(path, NOW)
    assert r.state == STALE and r.value == 41


def test_claude_with_no_snapshot_is_not_set_up(tmp_path):
    [r] = providers.claude_code(tmp_path / "missing.json", NOW)
    assert r.state == NOT_SET_UP


def test_claude_corrupt_snapshot_is_an_error(tmp_path):
    path = tmp_path / "claude.json"
    path.write_text("{")
    assert providers.claude_code(path, NOW)[0].state == ERROR


# --- Codex ---------------------------------------------------------------------------


class FakeStdin:
    def __init__(self, proc):
        self.proc = proc

    def write(self, text):
        self.proc.sent.append(json.loads(text))

    def flush(self):
        pass


class FakeCodex:
    """A stand-in for `codex app-server`: answers each request as it's written."""

    def __init__(self, read_reply: dict, noise: bool = False):
        self.read_reply = read_reply
        self.sent: list[dict] = []
        self.noise = noise
        self.killed = False
        self.stdin = FakeStdin(self)
        self.stdout = self

    def __iter__(self):
        return self

    def __next__(self):
        ids = [m["id"] for m in self.sent if "id" in m]
        answered = getattr(self, "answered", 0)
        if len(ids) <= answered:
            raise StopIteration
        self.answered = answered + 1
        if self.noise and answered == 0:
            self.noise = False
            self.answered = answered
            return "not json\n"
        request_id = ids[answered]
        if request_id == 1:
            return json.dumps({"id": 1, "result": {"userAgent": "codex"}}) + "\n"
        return json.dumps({"id": request_id, **self.read_reply}) + "\n"

    def kill(self):
        self.killed = True

    def wait(self):
        pass


def codex_with(reply, **kwargs):
    fake = FakeCodex(reply, **kwargs)
    calls = []

    def popen(cmd, **popen_kwargs):
        calls.append(cmd)
        return fake

    return fake, popen, calls


LIMITS = {
    "result": {
        "rateLimits": {
            "primary": {"usedPercent": 30, "windowDurationMins": 300, "resetsAt": 1800000100},
            "secondary": {"usedPercent": 12, "windowDurationMins": 10080, "resetsAt": 1800009000},
        }
    }
}


def test_codex_reads_both_windows_and_stops_the_process():
    fake, popen, calls = codex_with(LIMITS)
    five, week = providers.codex(popen)
    assert calls == [["codex", "app-server"]]
    assert (five.label, five.value, five.resets_at) == ("Codex 5-hour", 30, 1800000100)
    assert (week.label, week.value) == ("Codex weekly", 12)
    assert fake.killed


def test_codex_only_ever_sends_the_read_requests():
    # The protocol also has calls that spend things, such as consuming a reset credit.
    fake, popen, _ = codex_with(LIMITS)
    providers.codex(popen)
    assert [m["method"] for m in fake.sent] == [
        "initialize",
        "initialized",
        "account/rateLimits/read",
    ]


def test_codex_skips_lines_that_are_not_json():
    fake, popen, _ = codex_with(LIMITS, noise=True)
    assert [r.value for r in providers.codex(popen)] == [30, 12]


def test_codex_missing_window_is_left_out():
    reply = {"result": {"rateLimits": {"primary": None, "secondary": {"usedPercent": 5}}}}
    _, popen, _ = codex_with(reply)
    [r] = providers.codex(popen)
    assert r.value == 5 and r.label == "Codex long window"


def test_codex_not_signed_in_says_so():
    _, popen, _ = codex_with({"error": {"code": -1, "message": "auth required"}})
    [r] = providers.codex(popen)
    assert r.state == NOT_SET_UP and "Sign in" in r.detail


def test_codex_not_installed_says_so():
    def popen(cmd, **kwargs):
        raise FileNotFoundError

    [r] = providers.codex(popen)
    assert r.state == NOT_SET_UP and "installed" in r.detail


def test_codex_output_ending_early_is_an_error():
    class Silent(FakeCodex):
        def __next__(self):
            raise StopIteration

    fake = Silent({})
    [r] = providers.codex(lambda cmd, **kwargs: fake)
    assert r.state == ERROR and r.value is None and fake.killed


def test_codex_unexpected_shape_is_an_error():
    _, popen, _ = codex_with({"result": {"something": "else"}})
    assert providers.codex(popen)[0].state == ERROR


# --- caching -------------------------------------------------------------------------


def reading(name="x", value=1.0, source="api"):
    return UsageReading(name, name, OK, value=value, source=source)


class Clock:
    now = 1000.0

    def __call__(self):
        return self.now


def counted(calls, **kwargs):
    def source():
        calls.append(1)
        return [reading(**kwargs)]

    return source


def test_repeated_reads_use_the_cache_until_it_expires():
    calls, clock = [], Clock()
    service = UsageService({"x": counted(calls)}, clock=clock)
    service.read()
    clock.now += 299
    service.read()
    assert len(calls) == 1
    clock.now += 2
    service.read()
    assert len(calls) == 2


def test_refresh_is_limited_to_once_a_minute():
    calls, clock = [], Clock()
    service = UsageService({"x": counted(calls)}, clock=clock)
    service.read()
    clock.now += 30
    service.read(force=True)
    assert len(calls) == 1
    clock.now += 31
    service.read(force=True)
    assert len(calls) == 2


def test_session_counts_are_never_cached():
    calls = []
    service = UsageService({"x": counted(calls, source=SESSION_SOURCE)}, clock=Clock())
    service.read()
    service.read()
    assert len(calls) == 2


def test_errors_are_cached_so_a_failing_service_is_not_retried_every_request():
    calls = []

    def failing():
        calls.append(1)
        return [UsageReading("x", "x", ERROR, detail="timed out")]

    service = UsageService({"x": failing}, clock=Clock())
    service.read()
    service.read()
    assert len(calls) == 1


def test_codex_not_signed_in_is_cached_but_a_missing_key_is_rechecked():
    calls = {"codex": 0, "key": 0}

    def signed_out():
        calls["codex"] += 1
        return [UsageReading("codex", "Codex", NOT_SET_UP, updated_at=1.0)]

    def no_key():
        calls["key"] += 1
        return [UsageReading("openai", "OpenAI", NOT_SET_UP)]

    service = UsageService({"codex": signed_out, "openai": no_key}, clock=Clock())
    service.read()
    service.read()
    assert calls == {"codex": 1, "key": 2}


def test_one_failing_service_leaves_the_others():
    def broken():
        raise RuntimeError(SECRET)

    service = UsageService({"a": lambda: [reading("a")], "b": broken}, clock=Clock())
    a, b = service.read()
    assert a.state == OK and b.state == ERROR and SECRET not in json.dumps(b.to_dict())


# --- this bot run's counts -------------------------------------------------------------


def pushed(frame):
    return FramePushed(
        source=None, destination=None, frame=frame, direction=FrameDirection.DOWNSTREAM, timestamp=0
    )


def test_observer_sums_each_kind_and_counts_a_frame_once():
    import asyncio

    totals = SessionTotals()
    observer = UsageObserver(totals)
    frame = MetricsFrame(
        data=[
            LLMUsageMetricsData(
                processor="llm",
                value=LLMTokenUsage(prompt_tokens=10, completion_tokens=5, total_tokens=15),
            ),
            TTSUsageMetricsData(processor="tts", value=40),
            STTUsageMetricsData(processor="stt", value=STTUsage(audio_seconds=2.5)),
        ]
    )
    second = MetricsFrame(data=[TTSUsageMetricsData(processor="tts", value=2)])

    async def scenario():
        for f in (frame, frame, frame, second):  # one frame passes several processors
            await observer.on_push_frame(pushed(f))

    asyncio.run(scenario())
    assert totals.to_dict() == {"llm_tokens": 15, "tts_characters": 42, "stt_seconds": 2.5}


def test_nothing_reported_stays_unknown_rather_than_zero():
    assert SessionTotals().to_dict() == {
        "llm_tokens": None,
        "tts_characters": None,
        "stt_seconds": None,
    }


# --- the page --------------------------------------------------------------------------


@pytest.fixture
def client_app():
    from pipecat.runner.run import _setup_frontend_routes

    app = FastAPI()
    register_usage_routes(
        app,
        UsageService({"x": lambda: [reading("x", 7.0)]}, clock=Clock()),
        SessionTotals(llm_tokens=3),
    )
    _setup_frontend_routes(app)  # the runner's own mount, added after ours as in main()
    return TestClient(app, client=("127.0.0.1", 50000))


def test_client_page_has_the_widget_and_its_assets_still_load(client_app):
    import re

    page = client_app.get("/client/")
    assert page.status_code == 200 and WIDGET_TAG in page.text and 'id="root"' in page.text
    for asset in re.findall(r'(?:src|href)="\./([^"]+)"', page.text):
        assert client_app.get(f"/client/{asset}").status_code == 200, asset


def test_client_without_trailing_slash_reaches_the_widget(client_app):
    assert WIDGET_TAG in client_app.get("/client").text
    assert WIDGET_TAG in client_app.get("/").text


def test_widget_files_are_served(client_app):
    assert "jarvie-usage" in client_app.get("/usage/static/widget.js").text
    assert "jarvie-usage" in client_app.get("/usage/static/widget.css").text


def test_usage_data_has_numbers_and_the_run_counts(client_app):
    body = client_app.get("/usage/data").json()
    assert body["readings"][0]["value"] == 7.0 and body["session"]["llm_tokens"] == 3


def test_usage_data_refuses_other_machines():
    app = FastAPI()
    register_usage_routes(app, UsageService({}, clock=Clock()))
    other = TestClient(app, client=("192.168.1.20", 50000))
    assert other.get("/usage/data").status_code == 403


def test_usage_data_never_contains_a_key(monkeypatch):
    monkeypatch.setenv("DEEPGRAM_API_KEY", SECRET)
    monkeypatch.setenv("OPENAI_ADMIN_KEY", SECRET)
    monkeypatch.setenv("CARTESIA_ADMIN_KEY", SECRET)
    client = status(401)
    service = UsageService(
        {
            "deepgram": lambda: providers.deepgram(client),
            "openai": lambda: providers.openai(client),
            "cartesia": lambda: providers.cartesia(client),
        },
        clock=Clock(),
    )
    app = FastAPI()
    register_usage_routes(app, service)
    text = TestClient(app, client=("127.0.0.1", 50000)).get("/usage/data").text
    assert SECRET not in text and "key lacks permission" in text


def test_page_without_a_head_comes_back_unchanged():
    assert page_with_widget("<html></html>") == "<html></html>"
