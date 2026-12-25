"""Train one model family from the pod's terminal, without opening the notebook.

Normally started by run_training.sh, which installs the packages first:
    bash run_training.sh M1
    bash run_training.sh M1 --models jarvie_wake jarvie_name    # leave out the sleep model

It runs the notebook's own preflight, settings, data and smoke-test cells, so the notebook stays
the only place to edit phrases and settings, and both share the same cached stages.
"""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
from typing import Any

HERE = Path(__file__).resolve().parent
NOTEBOOK = HERE / "train_wakeword_runpod.ipynb"
PREFLIGHT, SETTINGS, NAME_MODEL, SMOKE = "cell-04", "cell-06", "name-config", "cell-10"

M1 = dict(variant="B")
# Same calls as the notebook's section 7b.
RUNS: dict[str, list[dict[str, Any]]] = {
    "M1": [M1],
    "M2": [dict(variant="B", real="v1")],
    "M3": [dict(variant="B", real="v1", synthetic=False, models=["jarvie_wake", "jarvie_name"])],
    # M4 starts from M1's weights; M1 is just loaded from the cache if it's already trained.
    "M4": [
        M1,
        dict(
            variant="B",
            trial="ft",
            real="v1",
            synthetic_share=0.1,
            init_from=("B", "base"),
            steps=5000,
            learning_rate=1e-5,
        ),
    ],
}


def run_cell(cell_id: str, namespace: dict[str, Any]) -> None:
    """Execute one notebook code cell in `namespace`, like the kernel would."""
    cells = json.loads(NOTEBOOK.read_text(encoding="utf-8"))["cells"]
    source = next("".join(c["source"]) for c in cells if c.get("id") == cell_id)
    exec(compile(source, f"{NOTEBOOK.name}:{cell_id}", "exec"), namespace)


def preflight(namespace: dict[str, Any]) -> None:
    run_cell(PREFLIGHT, namespace)
    if namespace["missing"]:
        raise SystemExit("preflight failed: see 'missing' above")
    if not namespace["torch"].cuda.is_available():
        raise SystemExit("preflight failed: PyTorch can't see a GPU")


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Train one Jarvie wake-word model family.")
    parser.add_argument("family", choices=RUNS)
    parser.add_argument("--models", nargs="+", help="only these models, e.g. jarvie_wake")
    args = parser.parse_args(argv)

    os.chdir(HERE)  # the cells import wakeword_pipeline from the current folder
    namespace: dict[str, Any] = {"__name__": "__main__"}
    preflight(namespace)
    run_cell(SETTINGS, namespace)
    run_cell(NAME_MODEL, namespace)
    pipe = namespace["pipe"]

    unknown = set(args.models or []) - set(pipe.phrases)
    if unknown:
        raise SystemExit(f"unknown models {sorted(unknown)}; known: {list(pipe.phrases)}")
    runs = [{**run, "models": args.models} if args.models else run for run in RUNS[args.family]]
    for name in {run["real"] for run in runs if "real" in run}:
        pipe.prepare_real(name)  # fails now, not hours in, if the recordings weren't uploaded

    pipe.setup_data()
    run_cell(SMOKE, namespace)
    for run in runs:
        pipe.run(**run)
    print(f"finished {args.family}; models are in {namespace['ROOT'] / 'models'}")


if __name__ == "__main__":
    main()
