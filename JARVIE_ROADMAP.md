# Jarvie — Product Roadmap & Development Handoff

## Objective

Evolve Jarvie from a real-time voice assistant into a proactive personal agent that understands the user's context, manages everyday responsibilities, executes background work, and adapts to their routines. Prioritize software-first capabilities using existing computers, phone, and HY350 Max projector. Additional hardware is optional, not a dependency.

## Starting point

Jarvie already has a voice pipeline, a local wake-word listener on the Mac, cross-session memory, calendar reads and confirmed changes, task and deadline management, startup and daily briefings, paper search and storage, career and outreach agents, background workers, persistent storage, and a web dashboard. Further wake-word improvements, literature graph expansion, and dynamic tool retrieval are existing development directions.

This baseline is based on the repository audit, not runtime verification. Before starting, inspect the current code and development notes, identify completed or overlapping functionality, and extend existing systems rather than rebuilding them.

## Priority roadmap

### P0 — Personal assistant fundamentals (build first)

**Status, 2026-12-27:** items 1 and 2 are built; their live field tests are not recorded as complete here. A daily briefing exists on request. Item 3 isn't built. Items 4 and 5 are partly built: web search and email drafts exist only for career and outreach, and background jobs are visible on the dashboard.

| Order | Feature | Expected functionality |
|---|---|---|
| 1 | Unified personal memory | Remember preferences, facts, people, decisions, and ongoing work across sessions. Recall relevant context automatically; allow inspection, correction, and deletion. |
| 2 | Calendar and task management | Create and modify events, detect conflicts, manage recurring tasks, subtasks, priorities, deadlines, and completion status. Deadlines are part of tasks. |
| 3 | Reminders, alarms, and timers | Support one-time, recurring, and contextual reminders; deliver them reliably even when no conversation is active. |
| 4 | General web and email assistance | Search current information with sources; summarize emails, identify action items, and draft replies. Require approval for sending messages by default. |
| 5 | Proactive automation | Support scheduled and event-triggered workflows, morning/evening briefings, monitoring, notifications, and background tasks with visible status. |

**Milestone:** Jarvie can remember a commitment across sessions, schedule it, remind the user at the right time, and report its status without needing repeated instructions.

### P1 — Ambient assistant and daily usability

| Priority | Feature | Expected functionality |
|---|---|---|
| High | Desktop companion | Understand the active application or selected screen content on request; open apps, files, and websites; assist with current work. |
| High | Workspace restoration | Save and resume project contexts, including relevant files, tabs, applications, notes, and next steps. |
| High | Phone companion | Provide remote access, quick capture, notifications, and synchronized conversations and tasks. |
| High | Projector display | Use the HY350 Max as a voice-controlled visual surface for briefings, timers, study explanations, media, knowledge graphs, and background-agent progress. |
| Medium | Everyday utilities | Weather, media and volume control, shopping lists, travel planning, and permissioned document search. |
| Medium | Privacy-aware interaction | Choose voice, silent notification, or display based on user preference, focus state, and shared-room settings. |

**Milestone:** Jarvie is useful throughout the day across voice, desktop, phone, and projector. Projector power control is optional and depends on device compatibility.

### P2 — Personalized intelligence (primary differentiator)

| Priority | Feature | Expected functionality |
|---|---|---|
| High | Adaptive scheduler | Replan the day when tasks run late, commitments change, or priorities shift. Preserve deadlines and user-defined constraints. |
| High | Personal cognitive state | Estimate readiness for different types of work using workload, self-reported energy, and observed task outcomes. Improve recommendations with feedback. |
| High | Interruption intelligence | Decide whether to notify immediately, defer, bundle, or suppress information based on urgency and current activity. |
| Medium | Productivity and task-duration learning | Learn realistic task durations, productive periods, and recurring patterns to improve planning. |
| Medium | Personal timeline | Search past activities, decisions, commitments, and project history with dates and source references. |

**Milestone:** Jarvie suggests a realistic daily plan, adapts when the day changes, and proactively assists without unnecessarily interrupting the user. Begin with simple, transparent estimates; add personalized modeling only when sufficient data exists.

### P3 — Specialized agents and extended capabilities

| Priority | Feature | Expected functionality |
|---|---|---|
| High | Academic intelligence | Track course materials, assignments, grades, exam preparation, weak topics, and personalized study plans. |
| High | Research intelligence | Expand the paper library into a research knowledge graph; monitor new publications, citations, methods, and relevant findings. |
| High | Opportunity radar | Extend the career agent to track internships, research roles, hackathons, scholarships, competitions, and other relevant opportunities. |
| Medium | Personal relationship management | Remember interactions, commitments, follow-ups, and meeting context for relevant contacts. |
| Medium | Meeting and preparation assistant | Prepare briefs before meetings; summarize authorized recordings or notes and extract follow-up tasks. |
| Medium | Personal administration | Track expenses, subscriptions, purchases, and travel arrangements through authorized sources. |

### P4 — Experimental / stretch features

- Voice-created custom automations and reusable multi-step workflows.
- Dynamic tool retrieval as the number of capabilities grows.
- Self-improvement: identify failures, propose changes, and produce regression tests for review.
- Decision journal and multi-agent critique of important plans.
- Personal simulation: compare alternative schedules and potential tradeoffs.
- Optional local acoustic recognition, subject to suitable data, validation, and privacy constraints.

## First development batch

Complete in this order before expanding into new standalone agents:

1. **Audit and consolidate:** document existing capabilities, incomplete features, and overlaps. Establish a short backlog and retain existing working behavior.
2. **Persistent memory:** deliver cross-session recall and user-controlled memory management.
3. **Calendar and tasks:** make scheduling actionable and consolidate deadlines, tasks, and commitments.
4. **Reliable reminders and automation:** make scheduled work and notifications function independently of active voice sessions.
5. **Unified daily briefing:** combine calendar, tasks, reminders, and background-agent results into one useful morning and evening experience.

Development notes, paper notes, and outreach contact facts belong to their existing features.
Older SQLite databases can contain a legacy `facts` table. Persistent memory leaves it
untouched; removing it is a separate step, after the memory field tests pass.

After this batch, prioritize desktop/workspace control and the projector display, then adaptive scheduling. Do not delay the core assistant while developing experimental models.

## Product and architecture principles

- Reuse the existing voice pipeline, tool system, persistent storage, dashboard, and background execution infrastructure where practical.
- Share memory, current user context, tasks, events, permissions, and job status across features instead of creating isolated agents with separate state.
- Keep voice as a natural interface, but make every important capability accessible without voice as well.
- Prefer local processing and free or low-cost integrations where practical. Avoid paid services and new hardware unless they deliver clear value.
- Make actions observable, cancellable where possible, and recoverable. Require explicit approval for sensitive or consequential external actions by default.
- Respect privacy: opt-in data collection, configurable retention, no unnecessary continuous recording, and private display settings.
- Use deterministic behavior where reliability matters; reserve ML and LLMs for tasks where they add measurable value. Evaluate new features against real workflows.
- Deliver small, usable vertical slices with tests and documentation. Update the roadmap as capabilities are verified and completed.

## Definition of success

Jarvie should become an assistant the user actually relies on every day: remembering context, managing commitments, restoring workspaces, preparing information, adapting schedules, and carrying out approved background work. Its distinctive value should come from personalization and proactive behavior, not simply the number of tools it exposes.
