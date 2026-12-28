"""The wake-word listener, without a microphone, network, browser or real bot."""

import io
import signal
import wave

import numpy as np
import pytest

from jarvie import listener, one_session

BLOCK = np.full(listener.BLOCK, 0.1, np.float32)


class ScriptedDetector:
    """Fires on the given block numbers."""

    def __init__(self, *fires):
        self.fires, self.seen, self.resets = fires, 0, 0

    def score(self, block):
        self.seen += 1
        return 0.9 if self.seen in self.fires else 0.1

    def reset(self):
        self.resets += 1


@pytest.fixture(autouse=True)
def port_free(monkeypatch):
    monkeypatch.setattr(listener, "bot_running", lambda: False)


def listen(detector, transcribe, blocks=100):
    states = []
    audio = iter([BLOCK] * blocks)
    return listener.wait_for_phrase(audio, detector, transcribe, states.append), states


def test_confirmed_phrase_wakes_and_sends_only_the_last_three_seconds():
    sent = []

    def transcribe(audio):
        sent.append(audio)
        return "Jarvie, wake up."

    woke, states = listen(ScriptedDetector(80), transcribe)
    assert woke and states == ["listening", "checking"]
    with wave.open(io.BytesIO(sent[0])) as f:
        assert (f.getframerate(), f.getnchannels()) == (16000, 1)
        assert f.getnframes() == listener.KEEP_BLOCKS * listener.BLOCK


@pytest.mark.parametrize("heard", ["", "Jarvis, wake up.", "Guys, wake up!", "Jarvie, help me."])
def test_other_words_do_not_wake_and_it_keeps_listening(heard):
    detector = ScriptedDetector(10, 50)
    replies = iter([heard, "jarvy wake up"])
    woke, states = listen(detector, lambda audio: next(replies))
    assert woke and detector.resets == 2
    assert states == ["listening", "checking", "listening", "checking"]


def test_nothing_is_sent_until_the_model_fires():
    def transcribe(audio):
        raise AssertionError("audio left the machine")

    assert listen(ScriptedDetector(), transcribe) == (False, ["listening"])


def test_stays_asleep_when_deepgram_fails():
    def transcribe(audio):
        raise TimeoutError

    assert listen(ScriptedDetector(10), transcribe) == (
        False,
        ["listening", "checking", "listening"],
    )


def test_ignores_the_phrase_while_a_bot_is_running(monkeypatch):
    monkeypatch.setattr(listener, "bot_running", lambda: True)
    assert not listen(ScriptedDetector(10), lambda audio: pytest.fail("sent audio"))[0]


def test_pure_silence_is_reported_as_a_microphone_problem():
    zeros = iter([np.zeros(listener.BLOCK, np.float32)] * listener.SILENT_BLOCKS)
    with pytest.raises(listener.MicrophoneError):
        listener.wait_for_phrase(zeros, ScriptedDetector(), lambda audio: "", lambda state: None)


def test_real_model_scores_silence_low_and_reset_forgets():
    detector = listener.Detector()
    noise = np.random.default_rng(0).normal(0, 0.1, (20, listener.BLOCK)).astype(np.float32)
    first = [detector.score(b) for b in noise]
    detector.reset()
    assert [detector.score(b) for b in noise] == first
    detector.reset()
    assert detector.score(np.zeros(listener.BLOCK, np.float32)) < listener.THRESHOLD


class FakeBot:
    def __init__(self, *polls):
        self.polls, self.waited = list(polls), False

    def poll(self):
        return self.polls.pop(0) if self.polls else None

    def wait(self):
        self.waited = True


@pytest.fixture
def conversation(monkeypatch, tmp_path):
    def run(bot):
        calls = []
        monkeypatch.setattr(listener, "logs", lambda: tmp_path)
        monkeypatch.setattr(listener, "bot_running", lambda: True)
        monkeypatch.setattr(listener, "open_window", lambda url: calls.append(url))
        monkeypatch.setattr(listener, "close_window", lambda: calls.append("closed"))

        def popen(cmd, env, **kwargs):
            calls.append((cmd[1], env["JARVIE_ONE_SESSION"]))
            return bot

        monkeypatch.setattr(listener.subprocess, "Popen", popen)
        listener.converse()
        return calls

    return run


def test_conversation_opens_the_page_waits_and_closes_it(conversation):
    bot = FakeBot()
    assert conversation(bot) == [
        ("bot.py", "1"),
        "http://localhost:7860/client/?wake=1",
        "closed",
    ]
    assert bot.waited


def test_a_bot_that_fails_to_start_opens_nothing(conversation):
    assert conversation(FakeBot(1, 1)) == [("bot.py", "1")]


@pytest.fixture
def kills(monkeypatch):
    sent, timers = [], []

    class FakeTimer:
        def __init__(self, seconds, action):
            self.action, self.cancelled = action, False
            timers.append(self)

        def start(self):
            pass

        def cancel(self):
            self.cancelled = True

    monkeypatch.setattr(one_session.threading, "Timer", FakeTimer)
    monkeypatch.setattr(one_session.os, "kill", lambda pid, sig: sent.append(sig))
    monkeypatch.setattr(one_session, "_waiting", None)
    return sent, timers


def test_bot_started_by_hand_never_exits_by_itself(kills, monkeypatch):
    monkeypatch.delenv("JARVIE_ONE_SESSION", raising=False)
    one_session.arm()
    one_session.started()
    one_session.ended()
    assert kills == ([], [])


def test_bot_started_by_the_listener_exits_after_one_conversation(kills, monkeypatch):
    monkeypatch.setenv("JARVIE_ONE_SESSION", "1")
    sent, timers = kills
    one_session.arm()
    one_session.started()
    assert timers[0].cancelled and not sent
    one_session.ended()
    assert sent == [signal.SIGTERM]


def test_bot_exits_if_the_page_never_connects(kills, monkeypatch):
    monkeypatch.setenv("JARVIE_ONE_SESSION", "1")
    sent, timers = kills
    one_session.arm()
    timers[0].action()
    assert sent == [signal.SIGTERM]
