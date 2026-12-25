#!/usr/bin/env bash
# Install, check and train on the RunPod pod with one command:
#     bash run_training.sh M1                                    # or M2, M3, M4
#     bash run_training.sh M1 --models jarvie_wake jarvie_name   # leave out the sleep model
# The run lives in a tmux session, so it survives closing the laptop. Leave it running with
# Ctrl+B then D; run this script again to get back to it. Finished stages are cached.
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")"

SESSION=wakeword
PYTHON="${PYTHON:-python}"
LOGS=/workspace/wakeword/logs

if [[ "${1:-}" != "--inside" ]]; then
    if [[ ! "${1:-}" =~ ^M[1-4]$ ]]; then
        echo "usage: bash run_training.sh M1|M2|M3|M4 [--models NAME ...]" >&2
        exit 2
    fi
    if [[ ! -d /workspace ]]; then
        echo "No /workspace here: run this on the pod, with the network volume attached." >&2
        exit 1
    fi
    if tmux has-session -t "$SESSION" 2>/dev/null; then
        echo "A run is already going; showing that one instead of starting another."
        exec tmux attach -t "$SESSION"
    fi
    if ! "$PYTHON" -c 'import sys, torch; assert sys.version_info >= (3, 11) and torch.cuda.is_available()'; then
        echo "$(command -v "$PYTHON" || echo "$PYTHON") isn't Python 3.11+ with a PyTorch that sees the GPU." >&2
        echo "Leave any venv ('deactivate'), or name the template's Python: PYTHON=/path/to/python bash run_training.sh $1" >&2
        exit 1
    fi
    apt-get -qq update
    apt-get -qq install -y tmux espeak-ng ffmpeg >/dev/null

    mkdir -p "$LOGS"
    log="$LOGS/$(date +%Y%m%d-%H%M%S)-$1.log"
    printf -v command '%q ' env "PYTHON=$PYTHON" bash ./run_training.sh --inside "$log" "$@"
    tmux new-session -s "$SESSION" "$command"
    if tmux has-session -t "$SESSION" 2>/dev/null; then
        echo "Still training. Run this script again to watch it."
    else
        tail -n 25 "$log"
    fi
    echo "Full log: $log"
    exit
fi

log="$2"
shift 2
{
    export PIP_CACHE_DIR=/workspace/.pip-cache  # on the volume, so reinstalling is fast
    export PIP_BREAK_SYSTEM_PACKAGES=1          # the template's Python is meant to be installed into
    export PYTHONUNBUFFERED=1
    "$PYTHON" -m pip install -q -r requirements-pod.txt
    "$PYTHON" train.py "$@"
} 2>&1 | tee "$log"
