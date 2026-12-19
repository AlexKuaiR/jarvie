"""Opt-in scheduled briefings and change notices."""

import os


def enabled() -> bool:
    return os.getenv("JARVIE_AUTOMATION") == "1"
