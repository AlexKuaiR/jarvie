"""macOS delivery. Alert text is always data, never AppleScript source."""

import subprocess
from typing import Protocol


class Output(Protocol):
    def notify(self, row: dict) -> None: ...
    def start_alarm(self, reminder_id: int) -> None: ...
    def stop_alarm(self, reminder_id: int) -> None: ...


_SCRIPT = """on run argv
display notification (item 1 of argv) with title (item 2 of argv)
end run"""


class Desktop:
    def __init__(self) -> None:
        self.players: dict[int, subprocess.Popen] = {}

    def notify(self, row: dict) -> None:
        subprocess.run(
            ["/usr/bin/osascript", "-e", _SCRIPT, "--", row["message"], "Jarvie " + row["kind"]],
            check=True,
            timeout=5,
            stderr=subprocess.DEVNULL,
        )

    def start_alarm(self, reminder_id: int) -> None:
        player = self.players.get(reminder_id)
        if player is not None:
            code = player.poll()
            if code is None:
                return
            if code:
                self.players.pop(reminder_id)
                raise OSError("Alarm player failed")
        self.players[reminder_id] = subprocess.Popen(
            ["/usr/bin/afplay", "/System/Library/Sounds/Glass.aiff"]
        )

    def stop_alarm(self, reminder_id: int) -> None:
        player = self.players.pop(reminder_id, None)
        if player is not None and player.poll() is None:
            player.terminate()
            try:
                player.wait(timeout=1)
            except subprocess.TimeoutExpired:
                player.kill()
                player.wait()
