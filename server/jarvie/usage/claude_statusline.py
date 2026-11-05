"""Claude Code status line command: saves the plan limits it's given, and shows nothing.

Claude Code only shares its 5-hour and 7-day limits with a status line command, on stdin. This
runs on every status line refresh, so it uses the standard library only and never raises: a
failure here must not disturb the terminal. It keeps only rate_limits from the input.
"""

import json
import os
import sys
import tempfile
import time
from pathlib import Path

SNAPSHOT = Path.home() / "jarvie-data" / "usage" / "claude_code.json"


def save_limits(raw: str, path: Path = SNAPSHOT) -> bool:
    """Write rate_limits to path. Without any, the last good snapshot is left alone."""
    try:
        limits = json.loads(raw).get("rate_limits")
        if not limits or not isinstance(limits, dict):
            return False
        path.parent.mkdir(parents=True, exist_ok=True)
        fd, tmp = tempfile.mkstemp(dir=path.parent, suffix=".tmp")
        with os.fdopen(fd, "w") as f:
            json.dump({"saved_at": time.time(), "rate_limits": limits}, f)
        os.replace(tmp, path)
        return True
    except (ValueError, AttributeError, OSError):
        return False


if __name__ == "__main__":
    save_limits(sys.stdin.read())
