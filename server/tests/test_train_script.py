"""train.py runs cells straight from the notebook, so these use the real notebook with a fake Pipeline."""

import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

from training import train


@pytest.fixture
def calls(monkeypatch):
    log = []

    class FakePipeline:
        def __init__(self, root, phrases, **kwargs):
            self.root, self.phrases = root, phrases
            self.augmentations, self.data_dir = {}, Path(root) / "data"

        def setup_data(self):
            log.append(("data",))

        def prepare_real(self, name):
            log.append(("real", name))

        def run(self, variant, **kwargs):
            log.append(("smoke" if "smoke" in str(self.root) else "run", variant, kwargs))

    monkeypatch.setitem(sys.modules, "wakeword_pipeline", SimpleNamespace(Pipeline=FakePipeline))
    monkeypatch.setattr(sys, "path", list(sys.path))
    monkeypatch.chdir(Path.cwd())  # restores the folder train.main changes
    monkeypatch.setattr(train, "preflight", lambda namespace: None)
    return log


def test_m1_smoke_tests_before_the_long_run(calls):
    train.main(["M1"])
    assert calls == [("data",), ("smoke", "B", {}), ("run", "B", {})]


def test_missing_recordings_are_found_before_any_long_step(calls):
    train.main(["M2"])
    assert calls[0] == ("real", "v1")
    assert calls[-1] == ("run", "B", {"real": "v1"})


def test_m4_makes_sure_its_starting_model_exists(calls):
    train.main(["M4", "--models", "jarvie_name"])
    first, second = [c for c in calls if c[0] == "run"]
    assert first == ("run", "B", {"models": ["jarvie_name"]})
    assert second[2]["init_from"] == ("B", "base") and second[2]["models"] == ["jarvie_name"]


def test_unknown_model_stops_before_any_work(calls):
    with pytest.raises(SystemExit, match="unknown models"):
        train.main(["M1", "--models", "jarvis"])
    assert calls == []


@pytest.mark.parametrize("missing, gpu", [(["onnx: not found"], True), ([], False)])
def test_failed_preflight_stops_the_run(monkeypatch, missing, gpu):
    def fake_cell(cell_id, namespace):
        torch = SimpleNamespace(cuda=SimpleNamespace(is_available=lambda: gpu))
        namespace.update(missing=missing, torch=torch)

    monkeypatch.setattr(train, "run_cell", fake_cell)
    with pytest.raises(SystemExit, match="preflight failed"):
        train.preflight({})


def test_preflight_cell_is_the_one_that_reports_missing_packages():
    cells = train.json.loads(train.NOTEBOOK.read_text(encoding="utf-8"))["cells"]
    source = next("".join(c["source"]) for c in cells if c["id"] == train.PREFLIGHT)
    compile(source, "preflight", "exec")
    assert "missing = []" in source and "import torch" in source
