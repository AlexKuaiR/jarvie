# Career pipeline and outreach: build log

> **History:** the commit table, section 3 and the merge notes describe the original build. It has all been
> merged into `main` and pushed. The other sections describe the current code.

Branch `career-pipeline`, cut from `main`. Every phase is its own commit, with tests:

| Commit | What it added |
|---|---|
| `e30348d` | Phase 0: postings and application tracking, standalone outreach store, job queue, briefs |
| `e920bbf` | Phase 1: job-board feeds, hard filters, dashboard, voice/text tools |
| `71a8f65` | Phase 2: Claude research agent and background worker |
| `2d27fc7` | Phase 3: people finder and Hunter email lookup |
| `79e82e9` | Phase 4: email writer, approval queue, scheduled sending, reply tracking |
| `d90d3dd` | Phase 5: cover letters and essays |
| `e3431e5` | Phase 6: apply assistant (fills forms, never submits) |
| `874c2a7`, `b6586e2` | Fixes found by smoke tests: clear missing-key error, tool-count test |
| (CLAUDE.md commit) | CLAUDE.md describes the new packages |

---

## 1. Architecture

```
 you ── voice ──┐                         you ── browser: http://localhost:7861 (dashboard)
 you ── text box (localhost:7860/client) ─┤                   │ review, edit, approve, set status
                ▼                         ▼                   ▼
   bot.py  (OpenAI gpt-4.1, unchanged)    49 tools ──►  SQLite ~/jarvie-data/jarvie.db  ◄── dashboard.py
     ├─ job_tools.py   briefs + job status          postings · applications · status_events
     ├─ career/tools.py postings, status, docs      documents · contacts · outreach · jobs · briefs
     └─ outreach/tools.py people, email, drafts           ▲
                                                          │ jobs table = queue between processes
                                worker.py  (separate process: python -m jarvie.worker)
          ┌───────────────────────┬────────────────────┬───────────────────────┬──────────────────┐
  career/research_agent.py   career/sources.py     outreach/research.py   outreach/writer.py   outreach/sender.py
  model + web search/        Greenhouse, Lever,    people finder          email drafts +  schedule, send
  fetch, rubric scoring      Ashby, SimplifyJobs   (no LinkedIn)          grounding check,     (dry run / Gmail),
  career/documents.py        (public JSON, free)   + Hunter email lookup  Batches API ≥10      replies, bounces
  letters and essays
  career/apply_assist.py: visible Playwright browser, fills forms, never submits (run by hand)
```

- **Separate models for separate jobs.** The background ones are set under `[models]` in the profile (section 4);
  by default they run on your ChatGPT and Claude subscriptions, not the API.
  - The voice model (OpenAI, `bot.py`) only talks to you, reads the database and queues jobs.
  - The research agent (default Codex) does all web work.
  - Cover letters and essays default to Claude Opus.
  - The writer (default Claude Sonnet) writes emails from the facts stored about each person
    (found by the agent, your contact notes, and facts you add with `add_contact_fact`).
    It writes a summary first (gist, angle, points, facts used, tone), then the email from
    it. You rewrite drafts with it by voice (`revise_email`) or the Outreach tab's Rewrite
    box: it updates the summary from your request, then rewrites the current text, so
    your edits survive. Every version is kept (`outreach_revisions`) and can be restored.
  - Subscription runs go through `jarvie/cli_models.py`. With `"api"`, calls go
    through `jarvie/llm.py`, which uses adaptive thinking, the server-side refusal fallback, cached
    system prompts (your resume and the rubric) and a cost estimate per call.
- **The worker is a separate process.** Model calls take minutes; the voice pipeline must stay
  responsive. The bot and dashboard queue rows in the `jobs` table and read results back
  (the dashboard's retry and recover buttons requeue existing rows). Queuing one can start the
  worker (`jarvie/autostart.py`).
- **Briefs hold the questions asked before a mass search.** The answers live in the database,
  so voice, the text box and the dashboard all edit the same brief. Submitting is refused until
  the required answers are in.
- **Outreach doesn't depend on the career package.**
  - A contact needs no company or posting.
  - An email has a purpose (coffee chat, research inquiry, referral, advice, other) and can
    optionally link to a posting.
  - It still uses the career package for a few things: your name and resume from the career
    profile, field tags for picking a resume, and the optional linked posting.
- **Everything external sits behind an interface with a fake for tests:** `PostingSource`,
  `AgentModel`, `WriterModel`, `EmailFinder`, `Mailer`, `Browser`.

## 2. Features

| Area | What works | How you use it |
|---|---|---|
| Profile | Graduation month and window, fields, kinds, paid only, locations, minimum prestige, dealbreakers, watchlist, `[applicant]` details | `~/jarvie-data/career_profile.toml` (copy the example) |
| Job boards | Greenhouse, Lever and Ashby board APIs plus SimplifyJobs lists; free, no key | `python -m jarvie.career.ingest`, or part of every search |
| Hard filters | Internship or research, field (keyword tags), unpaid, term, location, graduation year window, include/exclude companies; a cheap relevance rank so capped searches keep the best | Automatic |
| Handshake | Paste a link or the posting text; the agent reads and scores it. Never scraped | "Add this posting: …" (voice or text box) |
| Scoring | Prestige, competitiveness and ownership of work (1–5 each, with reasons), fit score 0–1 with reasons, skills, application steps, deadline, pay | Automatic in searches |
| Searches | Brief → job boards (free) → two AI gates you answer each time: **search beyond the boards?** (AI web search for company pages, research programs, REUs, labs) and **how many results should AI score?** (none, a number, or all; the top-ranked go first). Answering no and none gives a free search that never loads a model, needs no key, and still runs after the daily AI budget is spent | "Find me internships", answered by voice, text or dashboard |
| Score on demand | Score any saved posting later, only the ones you care about | "Score the CACI one", or "Score with AI" on a posting page |
| Tracking | Interested, applied, OA, interviewing, offer, rejected, withdrawn, expired (set automatically when a deadline passes unapplied); history with notes; coffee-chat flag; pipeline summary | Voice ("I got an OA from Acme") or the dashboard |
| People finder | Public pages only, LinkedIn refused, an evidence URL required for every person and every alumni claim, capped per job | Brief kind `find_contacts`: "find Berkeley alumni recruiters at Genentech" |
| Email lookup | Hunter finder and verifier; addresses that verify invalid are dropped; works without the career package | "Find the email for Dana Lee at gene.com", or the button on the Contacts page |
| Your own contacts | Add people yourself (no evidence needed) | "Add Professor Kim, kim@berkeley.edu", or the Contacts page form |
| Email drafts | The writer aims for 90–140 words (60–170 accepted) from stored facts. A code check rejects invented facts, placeholders, a missing name or the wrong length; one retry, otherwise rejected. With `writer = "api"`, 10 or more drafts go through the Batches API at half price | "Draft coffee chat emails to them", or "draft after" in a people search |
| Approval | Approve the draft and its displayed recipient. If the recipient changes before dispatch, review the draft again. Do-not-contact stops queued mail, and the database allows one active thread per contact. | Dashboard → Outreach |
| Sending | Weekdays 9 AM to 5 PM Pacific time (`TZ` in `config.py`), with at least 20 minutes between attempts and a default cap of 15 per day. The worker applies these limits to overdue mail after a restart. Dry run is the default. | Automatic in the worker |
| Replies | Gmail thread checked every 10 minutes → replied or bounced; mark "had coffee chat" from a reply, if the email is linked to a posting | Dashboard → Outreach |
| Cover letters and essays | Opus with company research, versioned per posting. Claims about you that aren't in your resume are flagged. Essay word limits are enforced | "Write a cover letter for the Acme one", or "Write with Claude" on a posting |
| Apply assistant | Greenhouse, Lever and Ashby forms: fills your details, uploads your resume and the latest cover letter, takes a screenshot and stops. EEO/demographic questions, checkboxes and custom questions are left for you. Workday and Handshake are refused | `python -m jarvie.career.apply_assist <posting_id>` |
| Several resumes | Named resumes (e.g. swe, mle, qr), each with a text copy, a PDF and the fields it's for. Each posting uses the best match by fields (title first), or the one you pick. Scoring sees all of them and records which it judged against; cover letters, the claim check and the apply assistant's upload use the posting's resume; emails use the one you name, a linked posting's, or the default; "match each person" (`auto`) picks per contact from their role and team. Quant roles are tagged as field `quant` | Posting page → Resume, or "use my QR resume for the Citadel one" |
| Cost control | Per-job budget (`CAREER_JOB_BUDGET_USD`, default $3), daily budget (`JARVIE_DAILY_BUDGET_USD`, default $10), cost logged per job | Dashboard → Jobs |

If a background job was interrupted, check for partial results before confirming **Review and retry**
on the Jobs page. This starts a new attempt with the original parameters.

After upgrading from a version that did not record the approved address, review any returned drafts
in Outreach and approve them again. If the worker stopped during a send, check delivery and resolve
the interrupted send in Outreach before the worker dispatches more mail.

## 3. Test results

- **Branch suite:** 208 passed, 1 skipped, 0 failed
  (`server/.venv/bin/python -m pytest server -q`). The skip is the real-browser test, which runs
  once Chromium is installed. Lint is clean.
- **New tests:**
  - `test_career_profile.py`, `test_career_postings.py`, `test_outreach.py`, `test_jobs.py`,
    `test_briefs.py` (phase 0)
  - `test_career_phase1.py`, `test_career_phase2.py`, `test_outreach_phase3.py`,
    `test_outreach_phase4.py`, `test_career_phase5.py`, `test_career_phase6.py`
  - `test_career_resumes.py` (several resumes)
  - Fakes in `tests/career_fakes.py` and `tests/agent_fakes.py`
- **Trial merge of `career-pipeline` + `semantic-scholar` + `wakeword-eval` into `main`:**
  327 passed, 3 skipped. No files are deleted relative to any branch. Two files need a manual
  merge; see section 6.
- **Live smoke tests, no keys needed:**
  - Real feeds: Anthropic on Greenhouse returned 679 postings, Palantir on Lever 307, OpenAI on
    Ashby 796, Simplify about 4,900.
  - A real ingest saved 1,655 postings from 6,366 fetched, with no errors.
  - The real dashboard server returned 200 on every page.
- **Real SDK code against a mocked Anthropic HTTP layer, no key needed:**
  - The agent's tool loop, server tools, fallback beta, adaptive thinking, cache control and cost
    math.
  - Structured output parsing, the Batches API flow and refusal handling.
- **Real worker run with no keys:**
  - Jobs that need Claude fail with "set ANTHROPIC_API_KEY in server/.env".
  - Email lookups fail with "set HUNTER_API_KEY …".
  - An approved email at 4 AM was scheduled for 9 AM, not sent.
- **Not run live, because these need your keys or accounts:**
  - real Claude calls (agent, writer, batches)
  - Hunter
  - Gmail sending and reply checks
  - Playwright on a real application form

## 4. What's needed now

1. **The profile.** Copy `server/jarvie/career/career_profile.example.toml` to
   `~/jarvie-data/career_profile.toml`, then fill it in:
   - graduation month, fields and companies to watch (watchlist)
   - under `[applicant]`: name and email, needed for signing emails and filling forms
   - your resumes under `[resumes.<name>]` (the example has swe, mle and qr), or a single
     `resume = ...` plus `resume_pdf` under `[applicant]`
   - add `quant` to `fields` if you want quant roles
2. **Each resume as text** at its `text` path, Markdown or `.txt`. The models read this
   version. Its `pdf` is what the apply assistant uploads; models don't read PDFs yet.
3. **Models.** By default the AI jobs run on your subscriptions, not the API, so they
   cost nothing per job (`[models]` in the profile; copy it from the example):
   - `research = "codex,claude-code:sonnet"`: scoring, searches and people finding
     on ChatGPT Plus (Codex CLI), then Claude when Codex hits its limit
   - `documents = "claude-code:opus"`: cover letters and essays on Claude Pro (Claude Code)
   - `writer = "claude-code:sonnet"`: outreach emails
   - Sign in once: run `codex` and `claude` in a terminal. `"api"` uses the Anthropic API
     instead (needs `ANTHROPIC_API_KEY`). A profile that says `research = "codex"` never falls
     back to Claude.
   - When every plan listed for a role is at its limit, the job goes back in the queue and AI jobs pause for 15
     minutes (`JARVIE_LIMIT_PAUSE_MIN`); free jobs keep running.
   - **Compare them on your postings:** `.venv/bin/python -m jarvie.career.compare --n 10`
     scores the same postings with each backend without changing your saved scores; read
     them side by side on the dashboard's Compare tab, then set `research` to the one you trust.
4. **Keys in `server/.env`** (add them yourself):
   - `ANTHROPIC_API_KEY`: only if a `[models]` entry is `"api"`
   - `HUNTER_API_KEY`: email lookup. The free tier is small (about 25 lookups a month).
5. **Optional, for the apply assistant:** `cd server && uv sync --extra apply &&
   .venv/bin/playwright install chromium`. This downloads about 150 MB of browser into
   `~/Library/Caches/ms-playwright`.
6. **Later, to send real email:**
   - Your Google Cloud OAuth client needs the Gmail API enabled, and the `gmail.send` and
     `gmail.readonly` scopes on its consent screen, with you as a test user.
   - Then run `.venv/bin/python -m jarvie.outreach.sender --auth` once. This creates
     `~/jarvie-data/gmail_token.json`, separate from the calendar token.
   - Cancel every approved or scheduled email you don't want sent: live mode sends all of them.
   - Then set `CAREER_SEND_ENABLED=1` in `server/.env`. The worker and the Outreach tab's DRY RUN / LIVE
     label both read that file each time, so it applies within seconds, with no restart. Setting it in the shell
     does nothing.
   - To stop sending, cancel any email still waiting (otherwise it is dry-run sent and marked sent), then set it
     to `0` or delete the line.

| Variable | Default | Meaning |
|---|---|---|
| `ANTHROPIC_API_KEY` | none | Claude API, only for `[models]` entries set to `"api"` (worker only) |
| `HUNTER_API_KEY` | none | Email finder and verifier |
| `CAREER_SEND_ENABLED` | off | `1` in `server/.env` sends from Gmail (a shell variable is ignored); otherwise a dry run to `~/jarvie-data/outbox_dry_run.jsonl` |
| `CAREER_DAILY_SEND_CAP` | 15 | Emails per day |
| `CAREER_JOB_BUDGET_USD` | 3.00 | Stop a search after spending this much |
| `JARVIE_DAILY_BUDGET_USD` | 10.00 | Worker stops claiming AI jobs after this much today; free jobs still run |
| `JARVIE_RESEARCH_MODEL` / `JARVIE_WRITER_MODEL` | `claude-opus-5-5` / `claude-sonnet-5-5` | Model overrides for `"api"`. Export them in the shell: set only in `.env`, a worker started by hand or from the dashboard ignores them |

## 5. Work in progress / not yet verified

- **Real Claude behaviour:**
  - The agent has been tested with fakes and mocked HTTP only.
  - Prompt quality (scoring calibration, how well it finds people, email tone) needs a few real
    runs and probably prompt tuning.
  - The cost estimates use list prices, which are an approximation.
- **The apply assistant's form reader** (`FIELDS_JS` in `career/apply_assist.py`) hasn't run in
  a real browser yet. Run the skipped test after installing Chromium, then try one real
  Greenhouse posting.
- **Gmail** sending and reply/bounce detection are unit-tested only.
- **Resume as PDF:** the models read the text version only.
- **No "summary" voice tool** for "what changed this week". Status history is stored, but no
  tool reads it across postings yet.

## 6. Known issues and edge cases

- **Merging into `main`** (done; kept for history, don't follow)**:** `server/pyproject.toml` and `server/uv.lock` conflict with
  `semantic-scholar`, because both add `httpx` at the same line.
  - To fix: keep this branch's dependency list (it's a superset; the conflict is the `jinja2`
    line) and run `cd server && uv lock`.
  - `uv.lock` also conflicts with `wakeword-eval`. Same fix: `uv lock`.
  - No code files conflict, and I verified the merged result passes all tests.
- **The worker runs one thing at a time.** While a long search runs (minutes), scheduled emails
  wait until it finishes. That's fine at 15 a day, but a send can be a few minutes late.
- **Duplicate postings across sources:** handled for new listings; see section 9 for what it
  still misses.
- **Resume auto-pick is keyword-based:** a "Quant Developer" posting tags both quant and
  software engineering; the title decides, and a tie goes to `default_resume`. Check the
  Resume line on a posting page before writing a letter, and pick one if it's wrong. The
  agent's suggestion during scoring never overrides your pick.
- **"trading" tags quant:** an "Energy Trading Operations" internship gets tagged quant.
- **Keyword tagging is rough:** "Product Management Intern – Data and AI" gets tagged as machine
  learning because of "AI". The agent's scoring is meant to correct this; the hard filter is
  only a first cut.
- **Lever and Ashby company names** are the board slug (`palantir`, `openai`), not the display
  name.
- **SimplifyJobs:** the `Summer2027-Internships` URL currently returns the same data as
  `Summer2026`, apparently a redirect. Its listings carry their own terms, which the term filter
  uses, so this is harmless. Check the repo name each season.
- **Graduation filtering works at the year level:** "class of 2027" passes for a May 2028
  graduation with a ±6-month window. It only drops a posting when no year mentioned is in range.
- **Too many tools for the voice model:** it now has 49 tools.
  gpt-4.1 handles that, but tool choice and latency may get worse. The README's planned
  two-stage tool retrieval would help.
- **Subscription backends:** each job runs `claude -p` or `codex exec` once, with web
  search only (no file edits, empty temp folder, nothing saved). Claude Code has no shell. Codex runs
  with a read-only sandbox; whether it can still run read-only shell commands is unchecked. They can't call
  Jarvie's tools mid-run, so they return the calls as JSON and Jarvie runs them through the
  same checks; a call that fails validation gets one repair round. Runs take ~20s+ each, and
  usage counts against the same limits as your own Claude Code / ChatGPT use. Job costs show
  $0 because nothing is billed per call.
- **The worker starts itself.** Queuing a task (voice, text box or dashboard) starts a
  background worker if none is alive; it exits after the queue has been empty for 60s
  (`JARVIE_WORKER_IDLE_SECONDS`). It stays up while jobs wait on a plan limit or the daily
  budget, and while approved emails are waiting to send. Replies are checked whenever it
  runs, not around the clock. Its log is `~/jarvie-data/logs/worker.log`. Set
  `JARVIE_WORKER_AUTOSTART=0` to run `python -m jarvie.worker` yourself (that one never
  idles out unless you pass `--idle-exit`). A heartbeat every 10s tells the bot and
  dashboard whether a worker is up; they warn if a job is queued and none starts.
- **What you say in a search request replaces the profile's pre-filled answers** (e.g.
  "biotech" replaces your profile's field list). Company lists hold names only;
  descriptions like "promising startups" go to notes. Company names match loosely
  ("Johnson & Johnson" = "Johnson and Johnson", "Eli Lilly and Company" = "Eli Lilly"), but
  naming a company only ranks it first: it's searched only if its board is on your watchlist, or when you search beyond the boards.
- **Voice vs typed is a guess:** the model decides whether you typed or spoke an answer.
  Nothing depends on it; it's recorded for reference only.
- **A search works toward the number you asked for.** A posting counts only once its row has a
  fit score. One the model skips or fails on gets a second try, then is marked failed and replaced
  by the next-best match (a saved posting first, then one past the cap). Failed postings stay saved
  and unscored; score them later on demand. Scoring stops at the target, when candidates run out,
  at the job budget, at 4 passes (`MAX_SCORING_ROUNDS`, since subscription runs cost $0), or after
  2 failed model calls in a row. A shortfall leaves the job "done"; it fails only if nothing got
  scored and a call errored. The result's `summary` says exactly what happened, and the chatbot
  and the Jobs tab show it.
- **Boards and web are capped separately.** Asking for 2 with web search on can give 2 from the
  boards and up to 2 from the web. With no number given it's up to 25 from the boards and 8 from
  the web. The web search gets one follow-up call if it comes back short.
- **Only new postings count.** A search skips postings scored by earlier jobs, so a repeat moves
  down the ranking. Saved-but-unscored postings stay eligible. The `ingest` command doesn't skip.
- **A search that fails partway keeps what it saved:** for example, with no key, or when the
  budget runs out. Job-board postings are saved before scoring starts, so the job can show
  "failed" while new unscored postings appear. Re-running scores them.
- **Dry-run sends count as sent:** they get `dryrun-` ids. Turning on live sending later
  doesn't re-send them, and a contact with a sent email can't get a new draft. Use a contact you haven't
  dry-run sent to.
- **Send times are Pacific time,** not the recipient's.
- **Reply detection:** any message in the thread from someone else counts as a reply. An
  auto-reply ("out of office") counts as a reply too.
- **Hunter:** low free quota; work emails for small labs and high schools are often missing.
  Expect few Newton North matches; high-school alumni rarely appear on public pages.
- **Grounding checks catch common mistakes, not every one:** invented facts, placeholders,
  "your talk/paper" without a source, numbers not in your resume. Read every draft and letter;
  the dashboard flags what it can.
- **Forms:** some React-based forms ignore programmatic filling, and Greenhouse boards embedded
  on company sites run inside iframes. The assistant opens the board URL directly. Ashby's
  `/application` URL is a guess based on its common URL pattern.
- **Policy and etiquette:**
  - Keep the daily cap low and every email personal.
  - Don't scrape Handshake or LinkedIn. The code refuses LinkedIn as a contact source and won't fill Handshake
    forms, but it doesn't stop a pasted link from being fetched. Paste the text instead.
  - Contacts are personal data about third parties, stored only in your local database.
  - `do_not_contact` is permanent. Use it whenever someone asks you to stop.

## 7. Try it now (no keys needed)

Run these from `server/`. Use three terminals for the parts that need servers.

**Step 0: profile and resume (2 minutes)**
```bash
cp -n jarvie/career/career_profile.example.toml ~/jarvie-data/career_profile.toml
open -e ~/jarvie-data/career_profile.toml   # set graduation, fields, [applicant] name + email
# put each resume's text and PDF at its paths, e.g. ~/jarvie-data/resume_swe.md + .pdf
# add a few watchlist slugs, e.g. greenhouse = ["anthropic", "databricks"], ashby = ["openai"]
```

**Step 1: tests**
```bash
.venv/bin/python -m pytest -q          # expect: no failures
```

**Step 2: pull real postings (free, about 30 seconds)**
```bash
.venv/bin/python -m jarvie.career.ingest --max 50 --term "Summer 2027"
# prints: fetched N, saved up to 50, and why the rest were dropped
```

**Step 3: dashboard.** Terminal 1: `.venv/bin/python -m jarvie.dashboard`, then open
http://localhost:7861.
- **Postings:** filter by field, open one, set its status to `applied` with a note, and mark a
  coffee chat.
- **Pipeline:** your counts by stage.
- **Searches:** start `discover_postings`. Your profile answers are pre-filled; type a term,
  answer `no` to search beyond the boards and `none` for AI scoring (a free search), and
  save. Clicking Start search with a required answer missing shows an error. Then submit.
- **Contacts:** add someone yourself, for example a friend's address you control.
- **Jobs:** the search you submitted starts a worker by itself and finishes as done.

**Step 4: voice and text.** Terminal 2: `uv run bot.py`. Open http://localhost:7860/client and
connect. Try:
- "How's my internship search going?" → `pipeline_summary`
- "Show me machine learning internships." → `list_postings`
- "I applied to the first one." → `set_application_status`
- "Find me research positions in biotech." → `start_brief`. Jarvie asks the questions; answer
  some by voice and type the rest in the "Type message…" box. Then refresh the dashboard's
  Searches tab: it's the same brief.
- Paste a Handshake posting's text into the text box with "add this posting" → `add_posting`
  queues a scoring job.

**Step 5: results without keys.** On the Jobs page:
- the search from step 3 shows **done**. Its postings appear on Postings, unscored, because it used no AI.
- without `HUNTER_API_KEY`, email lookups fail with "set HUNTER_API_KEY"

## 8. First real run

Sign in to `codex` and `claude` (section 4), add `HUNTER_API_KEY` to `server/.env` for email lookups, and
keep the dashboard open. The worker starts itself. The costs below apply only with `"api"`; subscription
runs show $0.

1. **Score one posting, about $0.05–0.30.** Paste a posting's text: "add this posting: …". On
   the Postings tab it should show scores with reasons.
2. **A small search, about $0.50–3.** Run a `discover_postings` brief with
   `max_results = 8`, AI scoring `all`, and search beyond the boards `yes`. Check the Jobs tab for cost, then read the reasons on a few postings.
3. **People.** Run a `find_contacts` brief: target = one company, roles = "university recruiter",
   schools = berkeley, max 3, draft after = no. Check that every contact has source links and
   that the emails show as verified.
4. **Drafts.** Say "draft coffee chat emails to them", then read the drafts on the Outreach tab
   and edit or reject them.
5. **Dry-run send.** Approve one. Between 9 and 5 on a weekday it "sends" to
   `~/jarvie-data/outbox_dry_run.jsonl` (labelled DRY RUN on the Outreach tab).
6. **Real send, to yourself first.** Follow "to send real email" in section 4, in that order, and turn on
   sending **before** you approve: approving first can dry-run send it. Then add yourself as a contact at an
   address you haven't dry-run sent to, draft, and approve.
7. **Cover letter.** Click "Write with Claude" on a posting, then check the flagged claims on
   the document page.
8. **Apply assistant**, after installing Chromium: run
   `.venv/bin/python -m jarvie.career.apply_assist <id>` for a Greenhouse posting. Review every
   field and submit yourself.

## 9. Job posting search: issues and how they were resolved

Status of each fix: tested with simulated models and job boards (`tests/test_career_phase2.py`,
`tests/test_job_notices.py`). None has been confirmed on a real model run or in a live voice
session yet.

### Getting the number of postings asked for

**Reported problem:** asking for 2 internships could leave only 1 enriched, with the job still
marked "done". The underlying causes were found by reading the code and the first was reproduced
in a test (`saved 2, scored 1`). Which one hit the original run wasn't determined.

| Issue | Resolution |
|---|---|
| A posting the model skipped went unnoticed, and the CLI repair round only fixes calls that return an error | A posting counts only once its row has a fit score. Anything missing gets a second try |
| Nothing replaced a posting that kept failing, because candidates past the cap were thrown away | `ingest` keeps a ranked `reserve`. A failed posting is replaced by a saved one not yet scored, then one from the reserve. The failed one stays saved and unscored |
| One failed model call, such as a timeout, ended the whole search | The error is recorded against that chunk and the search continues. 2 failed calls in a row end scoring. If nothing got scored the job still fails with the error, so a missing sign-in stays obvious. Plan limits still requeue the job |
| Repeat searches picked the same top matches and scored nothing new | Postings scored by earlier jobs are skipped and don't use the cap. Saved but unscored ones stay eligible |
| A job rerun after a plan limit could score more than asked | A job's own earlier results count toward its number instead of being skipped |
| The web search ignored the request and always allowed 8 | Its cap is the number you asked for, enforced in the tool as well as the prompt, with one follow-up call if short |
| `unscored` and `scored` misreported, and some save rejections were never logged | `unscored` counts rows with no score, `scored` counts rows with one, and every rejection reaches `errors` |

### Reporting what happened

| Issue | Resolution |
|---|---|
| Nothing said a search came up short | Each result has a `summary` built from its counts in code, not written by a model |
| The Jobs tab cut results off at 200 characters | It shows the summary when there is one |
| The chatbot only reported when asked | `jarvie/job_notices.py` watches for finished searches and `bot.py` speaks the summary once nobody is talking. It goes straight to text-to-speech, so the spoken wording is exact. It's also added to the conversation so you can ask follow-ups, which means the text does enter the voice model's context |

Limits: only `discover_postings` jobs are announced. A search that finishes while the bot is off
isn't announced, because the watcher remembers in memory; `job_status` and the Jobs tab still have
it. A long summary is read in full.

### Issues raised by those fixes

| Issue | Resolution |
|---|---|
| With the web cap tied to the number asked, the default of 25 would have made web searches much larger | Briefs now record whether you gave a number (`max_results_given`). With no number the web cap stays at 8 (`DEFAULT_WEB_CAP`), and the summary says no number was given. A number you say applies to both |
| The same job on two boards was saved twice and could count as new | Listings match on company and title, ignoring case, punctuation and endings like "Inc.", unless both give locations and neither contains the other. Within a fetch one listing is kept, preferring the company's own board over Simplify. A listing of a job already saved reuses that row and fills in a missing description. Jobs scored under another listing count as already scored. A web result matching a saved job updates it and doesn't use the cap |
| Retries and replacements use more model calls | Accepted, not removed: it's the cost of the fix. It's bounded at 4 scoring passes (`MAX_SCORING_ROUNDS`, each up to one call per 8 postings) and 2 web calls. Subscription runs cost $0 per call but count against plan limits |

### Known limits

- **Duplicates already in the database aren't merged.** That would change production data, so it
  needs its own decision. New listings match the oldest row.
- **Duplicate matching is deliberately cautious.** Lever and Ashby company names are board slugs, so
  `janestreet` won't match "Jane Street Capital", and a reworded title counts as a different job.
  In those cases you can still get both.
- **Same title and overlapping location merge.** Two separate openings with an identical title in
  the same place are treated as one.
- **`add_posting` isn't deduplicated by role.** A link you add yourself only matches on its URL.
- **On-demand scoring is unchanged.** "Score those three" has no reserve to draw from, and doesn't
  retry or report per-posting failures.

### Checks still needed on real runs

1. Run a real search for 2 with AI scoring on and read the summary on the Jobs tab.
2. With the bot running, start a search and confirm the spoken announcement arrives when nobody is
   talking, doesn't cut anyone off, and that a follow-up question can see it. The text client should
   also be checked, since the announcement is spoken text.

