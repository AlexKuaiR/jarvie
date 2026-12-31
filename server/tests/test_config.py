import copy
import os
import subprocess
import sys
from datetime import UTC, datetime, timedelta
from pathlib import Path
from zoneinfo import ZoneInfo

import pytest

from jarvie import config
from jarvie.config import TZ


def test_times_follow_the_mac_without_a_restart(monkeypatch):
    noon = datetime(2026, 12, 31, 20, tzinfo=UTC)
    assert noon.astimezone(TZ).isoformat() == "2026-12-31T12:00:00-08:00"
    monkeypatch.setattr(config, "system_zone", lambda: "America/New_York")
    assert noon.astimezone(TZ).isoformat() == "2026-12-31T15:00:00-05:00"
    assert datetime(2026, 7, 1, 17, tzinfo=TZ).isoformat() == "2026-07-01T17:00:00-04:00"
    assert TZ.key == str(TZ) == "America/New_York"


@pytest.mark.parametrize("key", ["America/Los_Angeles", "Europe/London", "Asia/Kolkata"])
def test_matches_zoneinfo_through_clock_changes(monkeypatch, key):
    monkeypatch.setattr(config, "system_zone", lambda: key)
    zone = ZoneInfo(key)
    for hours in range(0, 24 * 366):
        moment = datetime(2026, 1, 1, tzinfo=UTC) + timedelta(hours=hours)
        ours, expected = moment.astimezone(TZ), moment.astimezone(zone)
        assert (ours.isoformat(), ours.fold, ours.tzname(), ours.dst()) == (
            expected.isoformat(),
            expected.fold,
            expected.tzname(),
            expected.dst(),
        )
        assert ours.astimezone(UTC) == moment
    assert copy.deepcopy(ours) == ours


# conftest replaces system_zone in this process, so read the real one in another.
def _real_zone(link: str) -> str:
    code = (
        "import os, sys; sys.platform = 'darwin'; link = sys.argv[1]\n"
        "from jarvie import config\n"
        "def read(path):\n"
        "    if not link: raise OSError\n"
        "    return link\n"
        "os.readlink = read; print(config.system_zone())"
    )
    env = {**os.environ, "PYTHONPATH": str(Path(__file__).parents[1])}
    run = subprocess.run(
        [sys.executable, "-c", code, link], env=env, capture_output=True, text=True, check=True
    )
    return run.stdout.strip()


@pytest.mark.parametrize(
    "link, zone",
    [
        ("/var/db/timezone/zoneinfo/America/New_York", "America/New_York"),
        ("/var/db/timezone/zoneinfo/Not/AZone", config.HOME_ZONE),
        ("/somewhere/else", config.HOME_ZONE),
        ("", config.HOME_ZONE),
    ],
)
def test_reads_the_macs_zone_or_falls_back(link, zone):
    assert _real_zone(link) == zone
