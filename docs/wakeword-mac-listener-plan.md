# Plan: "Jarvie, wake up" on this Mac, with an on/off switch

Written 2026-12-27. Status: **built 2026-12-27, not yet tried with a real microphone and conversation.** This is the detailed design for stage 3 of
[wakeword-v2-plan.md](wakeword-v2-plan.md), and it replaces that section.

## Outcome

With the switch on, saying "Jarvie, wake up" opens a Jarvie conversation, hands-free. When the conversation ends, the
Mac goes back to listening. With the switch off, nothing listens and the microphone is released.

The switch is a menu bar button. Install it from your own terminal, because it saves your PATH:

```shell
server/macos/build.sh
open ~/Applications/Jarvie.app
```

- **Click** the microphone icon to switch listening on or off. The setting is remembered.
- **Right-click** for the status, "Open at Login", the log and Quit.
- The first time you switch it on, macOS asks for the microphone. The first time Jarvie wakes, Chrome asks once too.

**Not included:** other wake phrases, a dashboard button, choosing a microphone, streaming audio to another machine, and
recognizing whose voice it is.

## How it works

```
 microphone ─► model ─► transcript check ─► start bot.py ─► open Jarvie window ─► conversation
              (local)   (Deepgram, 3 s)                     (Chrome, connects itself)   │
     ▲                                                                                  │
     └──────────────── bot.py exits: silence, "go to sleep", or window closed ◄─────────┘
```

1. **Listen.** `sounddevice` passes 80 ms blocks to `jarvie_wake_up.onnx`. The last 3 seconds stay in memory only.
2. **Check.** At a score of 0.4 or more, send those 3 seconds to Deepgram and look for "jarvie wake up" in any accepted
   spelling. No match: log it and keep listening. No audio leaves the Mac before this point.
3. **Start.** Close the microphone, play a short system sound, start `bot.py`, and open its page once the server answers.
4. **Wait.** `bot.py` exits when its conversation ends. The listener then closes the window and listens again.

The listener also stays quiet whenever something is already using port 7860, so running `bot.py` by hand still works.

### Why a browser window is involved

`bot.py` is a web server: starting it opens no microphone, and Jarvie hears nothing until its page connects. The earlier
plan missed this. Pipecat can use the Mac's microphone directly, but its local transport has no echo cancellation, so
Jarvie would hear its own voice through the speakers. The browser handles that, so we keep it and automate the click.

The page opens in a separate Chrome profile, in its own small window. This gives it a remembered microphone permission,
lets us close it without touching your normal tabs, and allows the flag that lets a page play sound without a click.

## Decisions

| Decision | Choice | Reason |
|---|---|---|
| Upgrade livekit-wakeword first? | **No** | The model runs on `onnxruntime`, which is already installed. Running it takes about 25 lines, already proven in `score_v2.py`. M1 stays scoreable, and stages 1 and 2 of the v2 plan can wait. |
| How the switch works | A small Swift app, `server/macos/`, that runs the listener as its child | "Off" means no listener process. The app restarts it after a crash. A real app gets a proper microphone prompt, which a LaunchAgent may not. No new Python package. |
| Threshold | 0.4 (was 0.6) | Measured with `jarvie/eval/listener_eval.py`, including the Deepgram check, on the training-session takes. 0.4 woke on 46 of 56 real phrases and 0 of 388 others; 0.6 woke on 43 and 0. Quiet desk takes stay at 12 of 20 either way. Everyday audio was only 10 minutes, so false wakes over time are still unproven. |
| Deepgram unreachable | Stay asleep, log it | The conversation needs Deepgram anyway. |
| Turning it off mid-conversation | The conversation finishes | "Off" stops the listening, not Jarvie. |
| Saving audio of false alarms | Off | Only the time, score, transcript and outcome are logged, in `~/jarvie-data/logs/listener.log`. |

## What was built

| File | Role |
|---|---|
| `server/macos/JarvieMenu.swift`, `build.sh` | The menu bar button and its installer |
| `server/jarvie/listener.py` | Microphone, model, transcript check, and running one conversation |
| `server/jarvie/one_session.py` | Makes `bot.py` exit after one conversation, or after 60 seconds if no page connects. Only when the listener started it. |
| `server/jarvie/wake_phrases.py` | Transcript matching and the Deepgram call, moved from `eval/gating.py`, plus the sleep phrases |
| `server/jarvie/wake.py`, `server/bot.py` | "Jarvie, go to sleep" (or "sleep now", "that's all", "that's all for now") says goodbye and ends the session |
| `server/bot.py` | The 5-minute idle timeout now counts only Jarvie speaking or a turn you start. Before, any voice in the room kept the session open. |
| `server/jarvie/usage/static/widget.js` | Presses Connect on `/client/?wake=1` |
| `server/models/live/jarvie_wake_up.onnx` | The model. Its own folder, because `compare_models.ipynb` loads every `models/jarvie_wake*.onnx` and 0.3.0 can't read this one. |

Two of these affect every session, including ones you start by hand: the sleep phrase and the idle timeout.

## To check on the Mac

1. Switch on: macOS asks for the microphone, and the icon shows a filled microphone, not a warning triangle.
2. Say "Jarvie, wake up": a sound, then the window opens, connects, and Jarvie greets you **aloud without a click**.
3. End it each way: "Jarvie, go to sleep", closing the window, and 5 quiet minutes. It should listen again each time.
4. Switch off: the orange microphone dot disappears.
5. Say it about 20 times, half of them quietly, then read `~/jarvie-data/logs/listener.log`. A line ending in `no` means the model
   fired but Deepgram wrote something else. If that happens to more than 2 real attempts, loosen the transcript check.
6. Leave it on for a day. Suggested limit: one false start.

Avoid a Bluetooth headset as the system input: keeping its microphone open usually drops its sound to call quality.

## Cost on this Mac

- **Listening:** the model takes about 0.7 ms per 80 ms of audio, under 1% of one core, with about 80 MB of memory (measured here
  with this model on made-up audio; microphone handling not included).
- **Waking:** loading the bot's code and local models takes about 1.3 s (measured). The transcript check, window, connection
  and greeting add more, so expect several seconds. That is why it plays a sound first.
- **Limit:** the Mac must be awake. It can't hear you while asleep, which includes a closed lid without an external display.

## Moving to a PC later

Nothing is built for this now. Two boundaries keep the move cheap:

- **Portable:** the model, buffer, transcript check and main loop use only Python, `sounddevice` and `onnxruntime`.
- **Mac-only:** the menu bar app, and the "macOS only" functions in `listener.py` (wake sound, opening and closing Chrome).
  Replace them on the PC with its own startup service and browser command.

The PC also needs `server/.env` and `~/jarvie-data`. The open question is **where the microphone will be**.
If it is plugged into the PC, everything moves together. If you still talk to the Mac, keep this listener
on the Mac and have it open the PC's page instead. That needs HTTPS, because browsers block the microphone on
plain `http://` pages from another machine, and a login, because the bot's page has none.

## Before relying on it

The fresh test set in stage 0 of the v2 plan is still listed as open. Finish it before
leaving the switch on by default; the listener works with any version 2 model. The weak spot so far is quiet speech at the
desk: 14 of 20 caught, at a threshold of 0.5.
