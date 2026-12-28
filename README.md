# Jarvie

An ambient voice assistant for a dorm room, built on [Pipecat](https://github.com/pipecat-ai/pipecat).

Today Jarvie handles voice conversations, calendar queries, and academic deadlines. The roadmap
includes a **literature graph** built from your Zotero library and its citations.

> **Note:** while the bot is running, say **"Jarvie"** to talk to it ("Jarvis" deliberately doesn't
> work), or **"Jarvie, go to sleep"** or **"Jarvie, that's all"** to end the conversation. On a Mac, a menu bar button can start
> it when you say "Jarvie, wake up"; see [the listener](docs/wakeword-mac-listener-plan.md).

## What works today

- **Voice conversation** with a spoken wake word ("Jarvie"). Deepgram speech-to-text → OpenAI
  (`gpt-4.1` by default) → Cartesia text-to-speech, with Silero voice-activity detection and
  Pipecat's local smart-turn model deciding when you've finished speaking.
- **Calendar**: "What do I have tomorrow?" reads your Google Calendar (read-only).
- **Deadlines**: tell Jarvie about exams, assignments and applications and it tracks them in a
  local SQLite database. You can add, list, update, complete and mute them by voice.
- **Startup briefing**: when you connect, Jarvie mentions the most urgent deadlines due this week.
  Say "got it" to mute one for 3 days. Anything due today or tomorrow is always mentioned, even if
  muted.
- **Daily briefing** combines Google Calendar events, personal deadlines, deadlines for postings
  marked interested, and recent background jobs. Ask Jarvie for your daily briefing or open
  **Agenda** at `http://localhost:7861/agenda` in the local dashboard.
- **Memory across sessions**: say "remember…" and Jarvie saves a short summary in the local
  database; you can ask about it, correct it, or have it forgotten by voice. A few preferences and
  facts are loaded at startup as background, and Jarvie may offer once to remember a lasting
  preference you mention in passing. Memories marked sensitive are never volunteered, only said
  when you ask directly. Saved search preferences prefill job-search briefs. Review, edit, and
  forget memories at `http://localhost:7861/memory`.

## Roadmap

### Planned features
- **Literature graph**: your local Zotero library (SQLite) plus Semantic Scholar citations, so you
  can ask about papers, authors and what cites what.
- **Raspberry Pi edge device**: an always-on local wake-word detector with speaker identification,
  so only your voice wakes Jarvie and no audio leaves the room until it does. Also a GPIO-driven
  silent alarm (e.g. light or vibration instead of sound, so a roommate isn't woken).

### Scalable tool selection (two-stage tool retrieval)
Today every tool's full description (its docstring and argument schema) is sent to the LLM on every
turn, roughly 1,500 tokens for the current ten tools. That cost grows linearly with each feature added, and a
long tool list also makes it harder for the model to pick the right one. The plan is a
**retrieve-then-select** pipeline, so the LLM only sees the tools relevant to what was just said:

1. **Candidate retrieval (semantic search).** Each tool has a precomputed **embedding** of its
   description, stored in a small vector index. The user's transcribed request is embedded with a
   low-cost embedding model and compared against the index by **cosine similarity**, returning the
   **top-k** (k = 10) candidate tools along with their similarity scores.
2. **Compact tool summaries.** Each tool also carries a one-line summary (a "mini-docstring"). The
   shortlisted candidates are passed to the LLM as these summaries together with their relevance
   scores, which gives the model a cheap, high-signal overview of its options.
3. **Selection with progressive disclosure.** The LLM loads the full docstring and schema only for
   the candidates it is seriously considering, then makes the final tool call, using the
   relevance scores from stage 1 as an additional signal alongside the full descriptions.

The goal is to keep per-turn token usage, latency and API cost roughly constant as the number of
tools grows, rather than reading every docstring on every call. Design points to settle: a fallback
to the full tool list when retrieval confidence is low, a few always-available core tools that
bypass retrieval, and an evaluation set of spoken requests to measure retrieval recall@k before
switching it on.

### Claude Code integration (voice-driven development)
A longer-term idea: update Jarvie itself by voice. You'd say something like *"Jarvie, add a tool
that tells me when the library closes"*, and Jarvie would hand the request to
[Claude Code](https://docs.anthropic.com/en/docs/claude-code) running on this repo.

Sketch of how it could work:
1. A `code_change` tool in Jarvie captures the spoken request and confirms it back to you.
2. It starts Claude Code headless (`claude -p "<request>"`, or the Claude Agent SDK) in the repo,
   on a new git branch, with a restricted set of allowed tools.
3. Claude Code makes the change and runs the test suite and linter. The repo's `CLAUDE.md` and
   `.claude/settings.json` already define the conventions and the permission rules it works within.
4. Jarvie reads back a short spoken summary: what changed, and whether the tests passed.
5. Nothing is merged, pushed or deployed until you approve it, by voice or at your laptop.

Guardrails this needs before it's safe: speaker-ID gating (so a roommate or a video playing can't
trigger code changes), work on a branch only, an explicit spoken confirmation before any commit or
push, and no access to secrets, GPIO or deploys.

## Setup

Requires [uv](https://docs.astral.sh/uv/) and Python 3.11+.

1. **Install dependencies**
   ```bash
   cd server
   uv sync
   ```
   On Linux, also install PortAudio for audio I/O: `sudo apt install libportaudio2`
   (macOS and Windows get it bundled with `sounddevice`).

2. **Set API keys** as environment variables, or in `server/.env` (git-ignored; start from
   `server/.env.example`):

   | Variable | Needed for |
   | --- | --- |
   | `DEEPGRAM_API_KEY` | speech-to-text |
   | `OPENAI_API_KEY` | the LLM |
   | `OPENAI_MODEL` | optional, defaults to `gpt-4.1` |
   | `CARTESIA_API_KEY` | text-to-speech |
   | `CARTESIA_VOICE_ID` | optional, picks the voice |

   Values in `server/.env` override variables already set in your shell.

3. **Connect Google Calendar**: create an OAuth client ("Desktop app") in Google Cloud with the
   Calendar API enabled, and save its JSON as `~/jarvie-data/credentials.json`. The first calendar
   request opens a browser to sign in; the token is saved to `~/jarvie-data/token.json`.

4. **Run the bot**
   ```bash
   uv run bot.py                     # SmallWebRTC, open the printed local URL
   uv run bot.py --transport daily   # Daily
   ```
   Say "Jarvie" to start talking.

Local data (the database of deadlines and memories, and Google credentials) lives in `~/jarvie-data/`, outside the
repo.

For contributor checks, Docker, and Serena, see [Local development setup](docs/development.md).

To start the local dashboard, run `uv run python -m jarvie.dashboard` from `server/`.

## Usage bars

The voice client (`http://localhost:7860/client`) has a **Usage** button in the bottom-left corner.
Click it for one bar per service, click a row for details, and use **Refresh** to re-check. Nothing
here calls a model, so it spends no tokens. Readings are cached for 5 minutes, and only fetched
while the page is open.

| Bar | What it shows | Needs |
|---|---|---|
| Deepgram | Balance left, from Deepgram | `DEEPGRAM_API_KEY`, which may need billing permission. `DEEPGRAM_PROJECT_ID` picks a project if the key sees several |
| OpenAI | Spend this month | `OPENAI_ADMIN_KEY` (an admin key). OpenAI has no balance API, so type your own limit |
| Cartesia | Credits used this month | `CARTESIA_ADMIN_KEY` (`sk_car_admin_...`). The balance is only on Cartesia's site, so type your plan's credits |
| Claude Code | 5-hour and 7-day % used | A `statusLine` in `~/.claude/settings.json` running `jarvie/usage/claude_statusline.py`. Updates only while an interactive session runs |
| Codex | Plan limit windows | Signed in with ChatGPT. Uses `codex app-server`, which is experimental |

Without an admin key, the OpenAI and Cartesia rows show only what this bot used since it started.
Limits you type are stored in your browser. To check the numbers against each service's own site,
run `.venv/bin/python -m jarvie.usage` from `server/`, which makes real account reads.

## Development

From the repo root:

```bash
server/.venv/bin/python -m pytest server -q   # tests (Google and the real database are faked)
server/.venv/bin/ruff check server            # lint (import order)
server/.venv/bin/ruff format server           # format
```

To check memory behavior against the real model without speech services, run
`uv run python -m jarvie.memory.live_eval` from `server/`. It calls OpenAI with your key and uses
throwaway databases; it isn't part of pytest.

`CLAUDE.md` holds the project conventions for working on this repo with Claude Code.

## Project structure

```
.
├── CLAUDE.md                # Conventions for Claude Code
├── .claude/settings.json    # Claude Code permissions and hooks
└── server/
    ├── bot.py               # Pipecat voice pipeline (entry point)
    ├── jarvie/
    │   ├── calendar.py      # Google Calendar access
    │   ├── deadlines.py     # Deadline tracking (add/list/update/mute/complete)
    │   ├── db.py            # SQLite schema and connection
    │   ├── config.py        # Timezone and ~/jarvie-data paths
    │   ├── memory/          # Memory store, voice tools, dashboard page, live eval
    │   ├── usage/           # Usage bars on the voice client page
    │   └── tools.py         # Tools the LLM can call
    ├── tests/               # pytest suite
    ├── scratch/             # Throwaway experiments, not imported by the bot
    ├── pyproject.toml, uv.lock
    └── Dockerfile, pcc-deploy.toml   # Pipecat Cloud deploy config
```

## Deploying to Pipecat Cloud

The project includes Pipecat Cloud config, but it isn't deployable as-is: the `Dockerfile` copies
only `bot.py` (not `jarvie/`), and the calendar needs files from `~/jarvie-data/`, which won't exist
in the container. See the
[Pipecat Cloud docs](https://docs.pipecat.ai/deployment/pipecat-cloud/introduction) once those are
sorted out.

## Learn more

- [Pipecat documentation](https://docs.pipecat.ai/)
- [Pipecat examples](https://github.com/pipecat-ai/pipecat-examples)
- [Claude Code documentation](https://docs.anthropic.com/en/docs/claude-code)

## License

[MIT](LICENSE)
