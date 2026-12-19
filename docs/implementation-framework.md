# Jarvie implementation framework

**Next run — R0.** Decide what counts as a delivered reminder. All runs below are proposed. Existing memory, tasks, calendar changes and agenda are the starting point. Pending field tests stay on a separate list and do not hold up this sequence.

Use this alongside the [product roadmap](../JARVIE_ROADMAP.md) and [calendar and tasks handoff](calendar-tasks-plan.md#path-to-the-p0-milestone). The roadmap sets priorities. This document breaks them into independently testable changes.

## How to run the plan

Work down the tables in order. Each row is one run. Read its first column as the user story, the second as the implementation boundary and the third as the evidence needed to finish. Mark a row done only after recording the changed files, test result and any remaining limitation in the log below. Move the next-run marker forward. Recheck proposed designs against the code at the start of each phase.

| Phase | Runs | What you gain |
|---|---|---|
| 1. Reminders | R0–R6 | Jarvie can alert you after a conversation ends. |
| 2. Automation | A1–A4 | Jarvie knows when to brief you and when to stay quiet. |
| 3. Web and email | W1–W4 | Turn information into commitments you approve. |
| 4. Desktop | D1–D3 | Resume work where you left off. |
| 5. Projector and phone | C1–C4 | See updates and capture tasks away from the desk. |
| 6. Personalized planning | P1–P4 | Replan a day around actual commitments and energy. |
| 7. Specialized assistants | S1–S6 | Apply the same tools to school, research and personal work. |

The first milestone is **R6**. A complete P0 demonstration follows W4. Desktop and display work can use the existing agenda once reminder delivery is stable. Personalized planning needs reliable task and calendar data. It can start without a physical projector or phone.

## What runs where

Paths below are relative to `server/`. The first three rows describe current code. The last two are proposals.

| Part | Responsibility | Boundary |
|---|---|---|
| Voice and dashboard | `bot.py`, `jarvie/tools.py` and `jarvie/dashboard.py` accept requests. `jarvie/tasks/tools.py` and `web.py` show how two interfaces share one store. | Closing a conversation can remove the speech channel. |
| Saved information | `jarvie/tasks/store.py` keeps tasks and deadlines in SQLite. `jarvie/calendar.py` handles Google events. `jarvie/agenda.py` assembles the daily view. | Each source owns its record. A reminder links to it by ID. |
| Background work | `jarvie/autostart.py` starts a separate worker on demand. `jarvie/worker.py` runs jobs, periodic checks and an idle shutdown check. `jarvie/job_notices.py` lets a connected bot announce job searches. | A running worker can be busy for minutes. A heartbeat proves the process is alive, not that an alert fired. |
| Proposed reminder clock | A small timed loop inside the worker checks SQLite independently of long jobs. | It owns timing and recovery. No model call, mail request or calendar fetch belongs in the timing loop. |
| Proposed delivery | A local desktop notification works with the bot closed. An active bot can speak when allowed. The dashboard shows saved status and controls. | The desktop must be awake and able to display alerts. A remote worker would need a paired local client. |

### Follow one reminder through the system

“Remind me 30 minutes before lab.” The voice tool finds the lab event and asks which one if ambiguous. It saves the event ID, occurrence, offset and calculated alert time. The worker wakes at the alert time, reserves that occurrence so another worker cannot take it, and requests a notification. The dashboard can then show “sent to desktop” and offer snooze or dismiss. If lab moves before the alert, the same reminder follows the new time.

**Why a separate clock?** In [worker.py](../server/jarvie/worker.py), the main loop calls `run_pending()` before `run_ticks()`. A long job could delay a two-minute timer. Reuse the worker process and its shutdown signal, with a dedicated timing thread and its own database connection. Use ordinary ticks for less time-sensitive work. No additional queue service is planned.

## Phase 1 — Reliable reminders, alarms and timers

| Run and outcome | What to build | Finish when |
|---|---|---|
| R0 — Define what you can rely on | Write a delivery decision table. Pick the first supported host and notification mechanism. Define a timer as elapsed time, an alarm as a local clock time with a sound, and a reminder as a message at a time or relative to a source. Specify quiet hours, late alerts, missed repeats and daylight-saving behavior. | Worked examples cover a closed bot, sleeping computer, denied notification permission, clock change and restart. Each has an expected user-visible result. |
| R1 — Save and change reminders | Add `jarvie/reminders/store.py` with an additive SQLite migration. Implement create, list, edit, cancel and next occurrence. Reuse compatible date rules from `tasks/recurrence.py`. Keep local timezone and repeat intent alongside the next UTC instant. | Reopening a temporary database preserves timers. Repeating 9 AM stays at 9 AM across a clock change. Editing or cancelling invalidates old pending alerts. |
| R2 — Fire on time | Register pending work with `BUSY_CHECKS`. Call `ensure_worker()` after saving and check outstanding work on application startup. Start and stop the clock with the worker. Reserve due occurrences atomically, recover expired reservations and retry transient failures with a limit. | With a fake clock, a timer fires during a blocked job. Two workers cannot reserve the same occurrence. Restart recovers abandoned work. With nothing pending the worker exits normally. |
| R3 — Reach the user | Implement the R0 desktop mechanism and alarm sound behind a replaceable delivery function. Record accepted, failed or unavailable. Add snooze, dismiss and sound stop. Route optional speech through the active bot using the existing notice pattern. | With simulated outputs and no bot, desktop delivery succeeds. Denied permission is visible. Snooze produces one later alert. Dismiss stops sound and preserves future repeats. |
| R4 — Control it from either interface | Add reminder tools and dashboard routes following `tasks/tools.py` and `tasks/web.py`. Both use the same store. Resolve ambiguous times and names before saving. Show next alert, delivery failures and worker availability. | Create by voice, edit in the dashboard, then query by voice. Both agree. A stale edit cannot undo a cancellation. |
| R5 — Follow tasks and events | Link to task IDs or calendar event occurrences. Recalculate on local changes and refresh external changes outside the clock. Handle completion, deletion and unavailable sources explicitly. Include upcoming reminders in `agenda.daily_briefing()`. | A moved lab changes its alert. A completed task stops its pending reminder. A calendar outage preserves the link and shows when it was last checked. |
| R6 — Prove the whole flow | Combine the store, scheduler, fake calendar, fake outputs and dashboard in one restart scenario. Document startup, shutdown, permissions and recovery. | Schedule a lab alert, move lab, close voice, restart the worker, advance time, snooze once and dismiss. Check the actual delivery log and agenda after every step. |

### What SQLite needs to remember

- **Reminder** — ID, kind, message, timezone, repeat rule, optional source ID and offset, next due time, enabled state and revision. A revision changes whenever you edit the instruction.
- **Delivery occurrence** — reminder ID, revision, scheduled instant, state, reservation expiry, attempt count, next retry, last error category and acknowledgement time. A unique key on the first three fields protects against competing workers. Snoozing creates a new due time for this occurrence and leaves the repeating schedule intact.
- **Delivery meaning** — an output accepting a request does not prove you saw it. Record acknowledgement separately. A crash after the desktop accepts an alert but before SQLite records success can still cause a repeat. Reuse a stable notification ID where supported.

**Availability limit.** Worker autostart can launch a process when something is saved. It cannot wake a sleeping computer or restart itself after a reboot. R0 should decide whether login startup is needed for the chosen host. R2 must expose unavailable delivery and recover overdue work on restart. Do not promise uninterrupted alarms on a sleeping laptop.

## Phase 2 — Proactive automation and briefings

| Run and outcome | What to build | Finish when |
|---|---|---|
| A1 — Control interruptions | Extend `jarvie/interruptions.py` with explicit quiet hours, urgency and shared-room choices. Return speak, display privately, defer or bundle, with a reason. | The same ordinary update is spoken when allowed and held during focus time. R0 alarm rules still apply. |
| A2 — Morning and evening summaries | Schedule calls to the existing agenda builder. Morning covers today and conflicts. Evening covers unfinished work and tomorrow. Save the last successful slot per schedule. | Restarting halfway through the morning does not repeat the summary. An unavailable calendar is clearly labeled. |
| A3 — React to changes | Start with two triggers, a finished background job and a changed deadline. Use existing job IDs and task revisions to recognize repeats. Route through A1 and retire duplicate announcements for covered jobs. | Replaying a result produces one notice. Several quiet-hour updates become one digest. |
| A4 — See and control automation | Show enabled schedules, trigger, next run, last outcome and failure reason in the dashboard. Add pause, resume and retry using the same saved schedule. | Pausing survives restart. Retrying a failed briefing cannot repeat unrelated actions. |

## Phase 3 — General web and email assistance

| Run and outcome | What to build | Finish when |
|---|---|---|
| W1 — Ask a question with sources | Inspect existing retrieval clients. Add a general search tool returning title, URL, retrieval time and supporting excerpt. Keep retrieved text separate from instructions. | Fixture pages with conflicting claims yield linked evidence and visible uncertainty. |
| W2 — Review an inbox privately | Use a separately authorized read-only mailbox connection. Fetch a bounded set of threads and retain source IDs for summaries. Keep career and outreach workflows separate. | A fake thread yields a private summary. Missing access and an empty inbox give different answers. |
| W3 — Convert messages into tasks | Extract proposed commitments with source, date and uncertainty. Preview them, then use existing task and reminder operations after approval. | Rejecting writes nothing. Approving the same message twice creates one task. An unclear date prompts clarification. |
| W4 — Draft replies safely | Show recipients, subject, body and source thread. Save a draft. Bind approval to the exact reviewed version before any separately authorized send. | A recipient or body edit invalidates approval. Tests use a fake sender and verify no unapproved send. |

**P0 demonstration.** A message proposes a deadline. You approve the task and reminder. Jarvie alerts you with voice disconnected, reports the status in the evening briefing and stops reminding after completion.

## Phase 4 — Desktop companion and workspace restoration

| Run and outcome | What to build | Finish when |
|---|---|---|
| D1 — Open a workspace item | Add local actions for known apps, approved file locations and web links. Validate targets and use platform open actions. | A known file opens through a fake launcher. Unsafe paths and arbitrary shell commands are rejected. |
| D2 — Explain selected content | Capture selected text or the requested window on demand. Show the capture scope and discard content after use unless explicitly saved. | Denied access stops capture. Unselected windows stay out of the request. |
| D3 — Resume a project | Save a named list of file references, tabs, apps, notes and next steps. Preview restoration and use D1 to reopen items. | A missing file is reported while the rest opens. Running restore twice avoids duplicate windows where supported. |

## Phase 5 — Projector and phone

| Run and outcome | What to build | Finish when |
|---|---|---|
| C1 — Room display | Add a large-text dashboard view for the agenda, timers and job progress. Filter private content on the server before it reaches the display. | A simulated shared display receives no inbox text or sensitive memory. |
| C2 — Voice-controlled projector | Let voice select a display view, show study material and clear the screen. Start with a browser on the connected display. Keep hardware power control optional. | A simulated display switches views and clears stale content after disconnect. |
| C3 — Phone capture | Build a mobile dashboard using existing task and reminder routes. Define authenticated pairing, encrypted transport and revocation before enabling remote access. | A paired test client creates a task visible on desktop. A revoked client loses access. |
| C4 — Phone alerts and continuity | Add an opt-in phone delivery channel and sync acknowledgements through the occurrence record. Resume an explicitly selected conversation using its saved reference. | A phone dismissal updates the dashboard. Offline retries avoid duplicate alerts. Unshared conversations remain private. |

## Phase 6 — Personalized planning

| Run and outcome | What to build | Finish when |
|---|---|---|
| P1 — Suggest a realistic day | Use calendar availability, task deadlines, priorities and explicit duration estimates. Fit work into free slots and explain what could not fit. | A packed day shows unscheduled work and preserves fixed events. A suggestion changes nothing by itself. |
| P2 — Replan after a disruption | Recompute remaining slots after delays or changes. Show a before-and-after preview and apply approved changes through existing calendar controls. | A late meeting moves only flexible work. A conflicting edit forces a fresh preview. |
| P3 — Learn from outcomes | Collect optional energy check-ins and actual task durations. Show sample counts and allow corrections. Start with user estimates and use observed medians only when supported. | Sparse history falls back to explicit estimates. Removing an observation updates the recommendation. |
| P4 — Explain recommendations | Build a dated timeline linking tasks, decisions and outcomes to their sources. Use observed preferences to suggest adjustments to A1 and P1. | You can trace a recommendation to its evidence, reject it and remove the underlying history. |

## Phase 7 — Specialized assistants

Each run delivers one narrow workflow on top of the shared tools. These can be prioritized independently once their inputs exist.

| Run and outcome | What to build | Finish when |
|---|---|---|
| S1 — Study plan | Link course materials, assessments and weak topics to tasks. Feed exam dates and study estimates into P1. | A sample syllabus produces a reviewable schedule with source references and unknown grades left blank. |
| S2 — Research updates | Extend `papers.py` and `literature.py` with citation links, methods and saved publication searches. Send new matches through A3. | Importing the same DOI twice creates one paper. A finding links back to its source. |
| S3 — Opportunity radar | Extend career discovery with one new category at a time, starting with scholarships. Preserve evidence, expiry checks and dry-run defaults. | Expired listings stay out. A relevant match explains why it qualifies and submits nothing. |
| S4 — Contact follow-ups | Link permitted contact history to approved commitments and reminders. Keep outreach-specific facts in outreach. | A follow-up traces back to the interaction and can be removed without deleting the contact. |
| S5 — Meeting preparation | Combine a calendar event, permitted notes and open commitments into a briefing. Extract proposed follow-ups from authorized notes. | A mock meeting produces a sourced brief. Only approved follow-ups become tasks. |
| S6 — Personal administration | Start with manually entered subscription renewals. Reuse reminders and the agenda. Add purchases and travel records only with authorized sources. | A renewal appears once, can be cancelled and triggers no payment. |

## Run log and validation

For each run, use temporary SQLite data, a controllable clock and simulated external services. Run focused tests first, then shared tests when worker, agenda or tool behavior changes. Follow the [repository checks](development.md) and review the diff. Keep live field observations separate. Record any new permissions, integrations or dependencies before implementing them.

| Run | State | Evidence and remaining work |
|---|---|---|
| R0 | Next | Confirm the delivery host and write the behavior table before adding storage. |
