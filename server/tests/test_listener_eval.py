import numpy as np
import pytest
import soundfile as sf

from jarvie import listener
from jarvie.eval import listener_eval as ev

SR = listener.RATE


class LoudnessDetector:
    """The score is the block's peak, so a recording's level decides when it fires."""

    def score(self, block):
        return float(np.abs(block).max())

    def reset(self):
        pass


@pytest.fixture
def data(tmp_path, monkeypatch):
    monkeypatch.setattr(listener, "bot_running", lambda: False)
    folder = tmp_path / "real/v1/me/wake"
    folder.mkdir(parents=True)
    rows = ["file,text"]

    def add(name, text, *levels, seconds=3.0):
        audio = np.full(int(seconds * SR), 0.01, np.float32)
        for i, level in enumerate(levels):
            at = int((1 + 8 * i) * SR)
            audio[at : at + SR // 20] = level
        sf.write(folder / name, audio, SR, subtype="FLOAT")
        rows.append(f'{name},"{text}"')

    add("pos_desk_quiet-normal_wake_000.wav", "jarvie, wake up", 0.75)
    add("pos_far_music-normal_wake_000.wav", "jarvie, waaake up (tired)", 0.45)
    add("pos_desk_quiet-normal_wake_001.wav", "jarvie, help me", 0.55)
    add("neg-similar_desk_quiet-normal_wake_000.wav", "jarvis, wake up", 0.65)
    add("neg-not-similar_desk_room-normal_wake_000.wav", "everyday", 0.9, 0.9, seconds=20.0)
    (folder / "manifest.csv").write_text("\n".join(rows))
    return tmp_path


def run(data, transcribe):
    return ev.sweep(ev.load_clips(data, False), transcribe, make_detector=LoudnessDetector)


def test_counts_the_model_and_the_deepgram_check_separately(data):
    table = ev.summary(run(data, lambda clip: "Jarvis, wake up."))
    assert table["phrase: model"].to_dict() == {
        0.3: "2/2",
        0.4: "2/2",
        0.5: "1/2",
        0.6: "1/2",
        0.7: "1/2",
        0.8: "0/2",
    }
    assert table.loc[0.5, "other: model"] == "2/2" and table.loc[0.7, "other: model"] == "0/2"
    assert set(table["phrase: woke"]) == {"0/2"} and set(table["other: woke"]) == {"0/2"}
    assert table.loc[0.8, "model per hour"] == "360.0"  # both events in 20 s


def test_a_long_recording_can_wake_it_more_than_once(data):
    results = run(data, lambda clip: "Jarvie, wake up.")
    assert results[(results.kind == "long") & (results.threshold == 0.8)].woke.item() == 2
    assert ev.by_place(results).loc[0.5].to_dict() == {"desk/quiet": "1/1", "far/music": "0/1"}


def test_transcripts_are_reused_and_failures_stop_the_run(tmp_path):
    sent = []
    path = tmp_path / "cache.jsonl"
    first = ev.cached(lambda clip: sent.append(clip) or "hi", path)
    assert [first(b"a"), first(b"a")] == ["hi", "hi"] and sent == [b"a"]

    def offline(clip):
        raise TimeoutError

    again = ev.cached(offline, path)
    assert again(b"a") == "hi"
    with pytest.raises(SystemExit):
        again(b"b")


def test_test_takes_need_a_manifest_entry(tmp_path):
    folder = tmp_path / "audio/wake"
    folder.mkdir(parents=True)
    for i in (0, 1):
        (folder / f"pos_desk_quiet-normal_wake_00{i}.wav").touch()
    (folder / "manifest.csv").write_text(
        'file,text\npos_desk_quiet-normal_wake_001.wav,"jarvie, wake up"\n'
    )
    assert [c.path.name[-7:] for c in ev.load_clips(tmp_path, True)] == ["001.wav"]
