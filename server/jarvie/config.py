import os
import sys
from datetime import datetime, timedelta, tzinfo
from pathlib import Path
from zoneinfo import ZoneInfo

HOME_ZONE = "America/Los_Angeles"  # when the Mac's timezone can't be read, and on a cloud host


def system_zone() -> str:
    """The Mac's timezone name. macOS repoints this link when it detects a new location."""
    if sys.platform != "darwin":
        return HOME_ZONE
    try:
        key = os.readlink("/etc/localtime").partition("/zoneinfo/")[2]
        ZoneInfo(key)
    except (OSError, ValueError, KeyError):  # KeyError: a zone Python doesn't know
        return HOME_ZONE
    return key


class _SystemZone(tzinfo):
    """The Mac's current timezone, looked up on each use, so the worker, dashboard and an open
    conversation follow a trip without a restart."""

    @property
    def key(self) -> str:
        return system_zone()

    def __str__(self) -> str:
        return self.key

    def utcoffset(self, dt: datetime | None) -> timedelta | None:
        return ZoneInfo(self.key).utcoffset(dt)

    def dst(self, dt: datetime | None) -> timedelta | None:
        return ZoneInfo(self.key).dst(dt)

    def tzname(self, dt: datetime | None) -> str | None:
        return ZoneInfo(self.key).tzname(dt)

    def fromutc(self, dt: datetime) -> datetime:
        zone = ZoneInfo(self.key)
        return zone.fromutc(dt.replace(tzinfo=zone)).replace(tzinfo=self)


TZ = _SystemZone()

ENV_FILE = Path(__file__).resolve().parents[1] / ".env"  # server/.env

DATA_DIR = Path.home() / "jarvie-data"
DATA_DIR.mkdir(exist_ok=True)

DB_PATH = DATA_DIR / "jarvie.db"
GOOGLE_CREDENTIALS = DATA_DIR / "credentials.json"
GOOGLE_TOKEN = DATA_DIR / "token.json"
CAREER_PROFILE = DATA_DIR / "career_profile.toml"
