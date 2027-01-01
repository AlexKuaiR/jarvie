# Jarvie

An ambient voice assistant for a dorm room, built on [Pipecat](https://github.com/pipecat-ai/pipecat).

Today Jarvie handles voice conversations, your calendar and tasks, memory, paper search, and
internship search and outreach. The roadmap includes a **literature graph** built from your Zotero
library and its citations.

> **Note:** while the bot is running, say **"Jarvie"** to talk to it ("Jarvis" deliberately doesn't
> work), or **"Jarvie, go to sleep"** or **"Jarvie, that's all"** to end the conversation. On a Mac, a
> menu bar button can start it when you say "Jarvie, wake up"; see
> [the listener](docs/wakeword-mac-listener-plan.md).

## What works today

- **Voice conversation** with a spoken wake word ("Jarvie"). Deepgram speech-to-text → OpenAI
  (`gpt-4.1` by default) → Cartesia text-to-speech, with Silero voice-activity detection and
  Pipecat's local smart-turn model deciding when you've finished speaking.
- **Wake word (Mac)**: with the menu bar button on, "Jarvie, wake up" starts a conversation and
  "Jarvie, go to sleep" or "Jarvie, that's all" ends it. A local model listens; Deepgram confirms the
  phrase from the last 3 seconds before anything starts.
- **Calendar**: "What do I have tomorrow?" reads your Google Calendar. Jarvie can also check when
  you're free and create, change or delete events, but only after reading the change back and hearing
  you say yes. It never invites or emails anyone.
- **Tasks and deadlines**: tell Jarvie about exams, assignments, applications and to-dos, including
  repeating ones and subtasks, and it tracks them in a local SQLite database. You can add, list,
  update, complete, mute and cancel them by voice.
- **Papers and notes**: find papers through Semantic Scholar, save them with notes, and keep
  development notes for this project.
- **Career and outreach**: search internship postings, track applications, find contacts and draft
  emails. Drafts need your approval, and sending is a dry run by default. See
  [Career pipeline](server/jarvie/career/CAREER_PIPELINE.md).
- **Startup briefing**: when you connect, Jarvie mentions up to two of the most urgent deadlines,
  overdue or due this week. Say "got it" to mute one for 3 days. Muting doesn't hide anything overdue
  or due today or tomorrow.
- **Daily briefing** combines Google Calendar events, tasks, deadlines for postings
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
- **Always-on machine**: move the wake-word listener and bot from the Mac to a PC or Raspberry Pi,
  and add speaker identification so only your voice wakes Jarvie. Also a GPIO-driven
  silent alarm (e.g. light or vibration instead of sound, so a roommate isn't woken).

### Scalable tool selection (two-stage tool retrieval)
Today every tool's full description (its docstring and argument schema) is sent to the LLM on every
turn, roughly 10,000 tokens for the current 49 tools. That cost grows linearly with each feature added, and a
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
   | `DAILY_API_KEY` | only for `--transport daily` |
   | `S2_API_KEY` | optional, for paper search; without it you share one Semantic Scholar rate limit with other keyless users |

   Values in `server/.env` override variables already set in your shell.

3. **Connect Google Calendar**: create an OAuth client ("Desktop app") in Google Cloud with the
   Calendar API enabled, and save its JSON as `~/jarvie-data/credentials.json`. Then run
   `uv run python -m jarvie.calendar --authorize` from `server/` to sign in and allow event changes.
   The token is saved to `~/jarvie-data/token.json`. Restart a running bot or dashboard afterwards.

4. **Run the bot**
   ```bash
   uv run bot.py                     # SmallWebRTC, open the printed local URL
   uv run bot.py --transport daily   # Daily
   ```
   Press Connect. Jarvie greets you and listens right away; after 10 quiet seconds, say "Jarvie" to
   talk again. The session ends after 5 minutes without a turn from you or a reply from Jarvie.

5. **Optional, Mac only: start it by voice.** From the repo root:
   ```bash
   server/macos/build.sh             # needs Xcode's command line tools and Google Chrome
   open ~/Applications/Jarvie.app
   ```
   Put your keys in `server/.env` for this: the app may not see variables set only in your shell.
   Click the microphone in the menu bar to switch listening on or off; right-click for the log and
   Open at Login. The design, limits and checks are in
   [the listener document](docs/wakeword-mac-listener-plan.md).

Local data (the database of tasks and memories, logs, and Google credentials) lives in `~/jarvie-data/`, outside the
repo.

For contributor checks, Docker, and Serena, see [Local development setup](docs/development.md).

To start the local dashboard, run `uv run python -m jarvie.dashboard` from `server/`.

### Optional semantic memory recall

For explicit voice lookups, Jarvie can supplement keyword matches with up to two
related memories. From `server/`, install the optional extra and download MiniLM once
to a private directory. Export the cache path in the bot's shell to enable it.

```sh
uv sync --locked --extra semantic
export JARVIE_MEMORY_MODEL_CACHE="$HOME/.cache/jarvie-memory"
uv run --no-sync python -c 'import os; from fastembed import TextEmbedding; TextEmbedding("sentence-transformers/all-MiniLM-L6-v2", cache_dir=os.environ["JARVIE_MEMORY_MODEL_CACHE"])'
uv run --no-sync bot.py
```

The first lookup can take longer while the local model encodes active, unexpired,
non-sensitive summaries. Vectors stay in the same SQLite database and are removed on
correction, sensitivity change or deletion. Sensitive lookups remain keyword-only.
The model runs offline. Unset `JARVIE_MEMORY_MODEL_CACHE` to disable semantic lookup.
If the model is unavailable, Jarvie falls back to keywords.

#### Automatic recall (off by default)

With the model set up as above, Jarvie can also use a related memory without being asked,
so "help me plan my evening" can draw on a saved study preference. Enable it in the bot's
shell, then restart; unset it to disable it. It needs both variables.

```sh
export JARVIE_MEMORY_AUTO_RECALL=1
```

Matching runs locally, but **the matched summaries are sent to the configured OpenAI service**
with that turn. Only live, non-sensitive, `global` memories are used, at most two, and they are
removed before the next turn or on interruption. In Pipecat's debug line that prints the
context, they show as `[recalled memory]` and looked-up user text as `[looked-up text]`. Other
log lines, such as transcripts and replies, are unchanged and can still contain either.
If the model cache directory does not exist at startup, automatic recall stays off.

Limitations:

- A turn waits at most 250 ms. The first lookup after a start, or after many new memories,
  can take longer and get nothing.
- Matching is approximate: it can miss a relevant memory or supply an irrelevant one.
- Memories already in the startup briefing are not added again. Project, person or other
  non-global memories are never used, though they can take one of the two match slots.
- After "stop" and then "continue", the rest of the reply is generated without the memory.
- A memory edited, forgotten or marked sensitive after the final check before sending is still
  sent, and stays in that turn's context until it ends.

## Usage bars

The voice client (`http://localhost:7860/client`) has a **Usage** button in the bottom-left corner.
Click it for a row per service (Claude Code and Codex get one per limit window), click a row for details, and use **Refresh** to re-check. Nothing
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

To compare keyword and hybrid recall on synthetic memories after the MiniLM setup, run
`JARVIE_EVAL_MODEL_CACHE="$JARVIE_MEMORY_MODEL_CACHE" server/.venv/bin/pytest server/tests/test_memory_recall.py -q -s`
from the repo root.

To check memory behavior against the real model without speech services, run
`uv run python -m jarvie.memory.live_eval` from `server/`. It calls OpenAI with your key and uses
throwaway databases; it isn't part of pytest.

To check job search, contacts and outreach requests the same way, run
`uv run python -m jarvie.search_live_eval`. Add `--real` to run actual searches and open every
result's link; that uses your plan limits and Hunter quota.

`AGENTS.md` holds the project conventions for coding agents; `CLAUDE.md` imports it.

## Project structure

```
.
├── AGENTS.md, CLAUDE.md     # Conventions for coding agents
├── .claude/settings.json    # Claude Code permissions and sandbox settings
├── docs/                    # Development setup, wake-word design and plans
└── server/
    ├── bot.py               # Pipecat voice pipeline (entry point)
    ├── jarvie/
    │   ├── listener.py      # Wake-word listener: "jarvie, wake up" starts bot.py
    │   ├── wake_phrases.py  # Wake and sleep phrases, and transcript matching
    │   ├── calendar.py      # Google Calendar reads and confirmed changes
    │   ├── tasks/           # Task store, voice tools, dashboard pages
    │   ├── career/, outreach/   # Internship search; contacts and emails
    │   ├── worker.py        # Background jobs (searches, drafting, sending)
    │   ├── dashboard.py     # Local dashboard, port 7861
    │   ├── eval/            # Wake-word evaluation
    │   ├── db.py            # SQLite schema and connection
    │   ├── config.py        # Timezone and ~/jarvie-data paths
    │   ├── memory/          # Memory store, voice tools, dashboard page, live eval
    │   ├── usage/           # Usage bars on the voice client page
    │   └── tools.py         # Tools the LLM can call
    ├── macos/               # Menu bar button for the listener
    ├── models/live/         # The wake-word model in use
    ├── training/            # Wake-word recording and training
    ├── tests/               # pytest suite
    ├── scratch/             # Local experiments, git-ignored
    ├── pyproject.toml, uv.lock
    └── Dockerfile, pcc-deploy.toml   # Pipecat Cloud deploy config
```

## Deploying to Pipecat Cloud

The project includes Pipecat Cloud config, but it isn't deployable as-is: the database, calendar token
and career profile live in `~/jarvie-data/`, which won't exist in the container. See the
[Pipecat Cloud docs](https://docs.pipecat.ai/deployment/pipecat-cloud/introduction) once that is
sorted out.

## Learn more

- [Pipecat documentation](https://docs.pipecat.ai/)
- [Pipecat examples](https://github.com/pipecat-ai/pipecat-examples)
- [Claude Code documentation](https://docs.anthropic.com/en/docs/claude-code)

## License

[MIT](LICENSE)
