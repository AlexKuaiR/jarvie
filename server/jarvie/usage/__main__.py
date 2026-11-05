"""Print each usage reading, to check them against the services' own sites.

Run from server/:  .venv/bin/python -m jarvie.usage

Makes real account reads and starts `codex app-server`. No model is called. Prints numbers only.
"""

from dotenv import load_dotenv

from .service import default_service


def main() -> None:
    load_dotenv(override=True)  # the same keys bot.py uses
    for r in default_service().read():
        value = "unknown" if r.value is None else f"{r.value:g} {r.unit}".strip()
        print(f"{r.label:24} {r.state:11} {value:20} {r.source or r.detail}")


if __name__ == "__main__":
    main()
