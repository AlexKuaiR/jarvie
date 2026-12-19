# Scheduled briefings and notices

Automation is off by default. Set `JARVIE_AUTOMATION=1` for the dashboard, worker and bot, then restart them with the same settings. Open **Automation** in the local dashboard. The bot or dashboard requests a worker on startup. When worker autostart is disabled, run `python -m jarvie.worker` from `server/` in the project environment.

The existing worker stays up to watch for jobs and deadline changes, even when both briefings are paused. Existing job and outreach processing continues under its usual approval and dry-run rules. Stop the worker with Ctrl-C or SIGTERM. To disable automatic processing, remove the opt-in from each process and restart them. Scheduling requires an awake host and a running worker. Long jobs can delay a briefing until the next worker check.

## Daily briefings

- At 08:00 local time the morning summary lists today's agenda, overdue work and overlapping calendar events.
- At 18:00 the evening summary covers unfinished work and tomorrow. Missing calendar access is labeled.
- A late start can catch up within the same slot. Morning expires at the evening trigger. A successfully queued slot is recorded in SQLite so restarting does not repeat it.
- Pause and resume individual schedules in **Automation**. Retry targets only the failed slot shown on that schedule. Queued means the notice was stored locally. It does not confirm that anyone heard it.

## Privacy and speech

Set the same choices on the worker, bot and dashboard. Settings apply to automation notices. Reminder alarms keep their own [delivery rules](reminders.md).

| Setting | Effect |
|---|---|
| `JARVIE_SHARED_ROOM=1` | Keep new notices on the private dashboard. Use this on a shared speaker. |
| `JARVIE_QUIET_HOURS=22:00-08:00` | Bundle overnight updates into one digest. Equal endpoints disable quiet hours. |
| `JARVIE_FOCUS=1` | Hold ordinary speech until focus ends. |
| `JARVIE_ALLOW_URGENT=1` | Allow priority-one deadline changes to bypass focus. |

The worker records a baseline of existing jobs and tasks. A completed job or changed deadline appears once in the local notice history. Several edits between worker checks can appear as a single change. Keep the dashboard private. Briefings may include calendar titles and task names. Speech requires a connected, idle bot. A notice claimed for speech can be lost if playback fails after the claim.
