# Running reminders on a Mac

Jarvie saves reminders in the same SQLite database as tasks. The local worker checks the clock independently of slow background jobs. The dashboard and voice bot can both change the same reminder. The Mac running the worker is the one that receives notifications.

## Delivery decisions (R0)

| Situation | Expected result |
|---|---|
| “Remind me 30 minutes before lab” | Link the exact calendar occurrence. If lab moves from 2 PM to 3 PM before delivery and the refresh succeeds, the alert moves from 1:30 to 2:30. |
| “Set a timer for 10 minutes” | Save an elapsed interval as a UTC deadline. A daylight-saving change does not add or remove an hour. Manually changing the system clock may affect the result. |
| “Set a daily alarm for 9 AM” | Follow the Mac’s current timezone. Daily and weekly repeats keep their clock time across daylight-saving changes and travel, so 9 AM is always 9 AM local. A time already past where you arrive is skipped that day. One-time and snoozed alerts keep the same moment. An alarm requests sound as well as a notification. |
| Voice session closed | The local worker still requests a desktop notification. Speech is optional and cannot wake a disconnected session. |
| Someone is speaking | Wait until the turn ends for optional speech. Dismissing the alert while waiting removes it from speech. |
| Quiet hours, 10 PM through 7:59 AM | Skip optional speech. Desktop requests and explicit alarm sounds still run. macOS Focus, notification settings and volume control what you see and hear. |
| Laptop sleeps through an alert | No wake request is made. On resume the worker checks overdue alerts. Missed repeats coalesce so there is no backlog of repeated sounds. |
| Reboot or worker outage | Reopen the dashboard process or connect the bot to restart outstanding work. There is no login item. An unfinished reservation can be retried after its lease expires. |
| Notification denied or host unsupported | Surface errors the delivery command reports. macOS can silently suppress a banner even after accepting the request. Delivered means the command accepted it, never proof you saw it. |
| Crash between notification and storage | A retry may repeat an alert. Dismissal is an explicit acknowledgement. Snoozing defers one occurrence and leaves the underlying repeat rule in place. |

## Start, stop and recover

1. Sign into a local macOS desktop. Allow notifications for the application macOS identifies when the alert runs. Check Focus and output volume. A headless server has no local desktop to notify.
2. From the repository root, run `uv run --project server --locked --no-sync python -m jarvie.dashboard` and open [Reminders](http://127.0.0.1:7861/reminders). Saving starts the background worker when autostart is enabled. Close the voice session without stopping the worker.
3. To opt into spoken reminders in a private room, set `JARVIE_SPEAK_REMINDERS=1` on the bot process. The default is silent voice delivery. New reminders may be spoken verbatim through the bot’s speech service. Alarm sounds use the Mac directly.
4. To manage the worker manually, start the applications with `JARVIE_WORKER_AUTOSTART=0` and run `uv run --project server --locked --no-sync python -m jarvie.worker` in a separate terminal. Stop that worker with Ctrl-C. A detached worker can be stopped with SIGTERM. The worker also handles other jobs, so stopping it pauses those too.
5. If an alert is missing, check worker availability, the next alert time, source status and delivery error on the dashboard. Restart the worker if unavailable. Verify notification permission before rescheduling a failed alert. A calendar outage means the most recently saved schedule may be stale.

## What happens when something changes

- The worker checks linked tasks and calendar events once before delivering linked reminders and then roughly once a minute. Linked alarms that were already ringing also wait for this check. A failed local database check retries every five seconds during startup. Unlinked alarms and timers continue during the check. A calendar failure keeps the last saved time and records a warning. A slow lookup may delay linked alerts during startup.
- An open task needs both a date and a time. Completing or cancelling it, removing its time, deleting an event, or converting an event to all-day cancels the linked alert. Create a new alert after restoring a time.
- A repeating 2:30 AM alert in the spring gap moves forward to 3:30 AM for that day. A repeated fall hour fires once, on the first occurrence. A fixed time without a UTC offset is read in Jarvie’s timezone. Add an offset for a time the clock change skips or repeats.
- Alarm audio and the banner are attempted independently. If only the banner fails, the sound continues until dismissal or snooze. If audio cannot start, a successful banner is recorded with a warning. If playback exits with an error, the dashboard shows failure. Delivery failures retry up to three total attempts.

A desktop alert and optional speech are separate outputs. Devices without a signed-in, awake Mac should use another alarm for time-critical commitments.
