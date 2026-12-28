# Handoff: move Jarvie's wake word to livekit-wakeword 2 (Claude Code to next session)

Written 2026-12-26, about 22:10 EST.

> **Update, 2026-12-27.** This is a dated record; the parts below about status, scope and remaining work are
> superseded. The version 2 model now runs live through the
> [Mac listener](wakeword-mac-listener-plan.md), at a threshold of **0.4** with a Deepgram check, and is
> committed as `server/models/live/jarvie_wake_up.onnx`. 0.3.0 is still installed for evaluation. Still open:
> the fresh test set, to be scored at 0.4 and not at the 0.6 named below. Still useful here: how the model was made, and the evidence against M1.

## Goal and status

The user wants a local model that wakes Jarvie on their voice with few false alarms. The current
choice is M1, trained with livekit-wakeword 0.3.0. A trial model for one phrase, "jarvie wake up",
trained with livekit-wakeword 2.2.0, clearly beat M1 on the user's recordings. It is now running
live on the user's Mac: **4 correct detections and 1 false one so far** (the user's report; the
running time was not recorded).

**Recommendation:** move to version 2 if the live run and a fresh test set hold up. The user has
chosen to start with "jarvie wake up" only and add phrases later. The plan is in
[wakeword-v2-plan.md](wakeword-v2-plan.md); its stages are not approved yet. M1 stays current until then.
No repo code or dependency has changed.

## Authorized scope

- May change: nothing in the code yet. Reading the repo and `~/livekit-trial` (except `.env.local`) is fine.
- Ask the user first: any code or dependency change, commit, push, new pod or other spending.
- Never read `~/jarvie-data` or any `.env*` file, including `~/livekit-trial/.env.local`. The user
  runs anything that needs them.
- Never train on the new test set, or on synthetic variants of it.

## Read first

1. `server/jarvie/wake_phrases.py`: the two wake stages and the five stage-1 phrases.
2. `server/jarvie/eval/wakeword.py`: evaluation, built on 0.3.0's feature models.
3. `server/training/README.md`: why 0.3.0 is pinned (2.x lacks the training code the pipeline uses).
4. `~/livekit-trial/score_v2.py`: compares version 2 with M1, M2 and M4, and shows how to run a v2 model
   without installing 2.x.

## The live run

The command given to the user:

```shell
uvx --from "livekit-wakeword[listener]==2.2.0" livekit-wakeword listen ~/livekit-trial/jarvie_wake_up.onnx
```

- Uses the default threshold of 0.5. Detection is local; audio is not sent to a server.
- It only prints detections. It is not connected to the Jarvie bot.
- Goal: 2-3 hours of normal talking, TV and music. LiveKit calibrates 0.5 for about one false alarm
  every two hours, so 0-2 is fine. At 5 or more, the threshold or the model needs work.
- Printed scores so far: 0.55, 0.54, 0.59, 0.78 (intended) and 0.62 (false). **Don't pick a threshold from
  these.** The listener prints the first score at or above the threshold, then resets, so they aren't peak scores.
  Run a second listener with `--threshold 0.7` to see what a higher threshold would catch.
- Record: start and end time, what was playing, times the phrase was said, times it was caught, false
  detections and what was said just before each one.

**Two-listener run (stage 0, step 1):** the user started both listeners, at 0.5 and 0.7, on 2026-12-26 at
23:14 EST and ran them for about 3 hours. Results are the user's description, not a log:

| Threshold | "Jarvie, wake up" | False detections |
|---|---|---|
| 0.5 | Almost always caught, including later when speaking quietly | "A couple" (about 0.7 per hour if 2) |
| 0.7 | Caught at about normal volume; inconsistent when quieter or whispered | None |

This meets the plan's limit of 1 false detection per hour at 0.5, but narrowly for so short a run. The user
was gaming and thinks they told other players to "wake up", which may have caused the false detections. Exact
counts were not recorded.

**Threshold for the test set: 0.6**, chosen by the user on 2026-12-27, before any scoring. It was not run live, so
its false detections per hour and its recall on quiet speech are unknown. Don't change it after seeing the scores.

The first run above is a small sample. Without the running time and the number of misses, it gives neither a catch rate
nor a false-alarm rate.

## Evidence so far

Scores on the user's recordings: 56 "wake up" takes and 289 other takes. The user ran `score_v2.py`.

| | Version 2 | M1 |
|---|---|---|
| Threshold | 0.50 | 0.87 |
| Caught at that threshold | 47/56 | 31/56 |
| Wrongly fired at that threshold | 14/289 | 14/289 |
| Caught, at most 2% wrongly fire | 41/56 | 22/56 |
| **Caught, at most 5% wrongly fire** | **49/56** | **31/56** |
| Caught, at most 10% wrongly fire | 51/56 | 40/56 |
| Desk, quiet | 14/20 | 10/20 |
| Desk, talking | 12/12 | 9/12 |
| Far, music | 10/12 | 3/12 |
| Far, quiet | 11/12 | 9/12 |

The last four rows use each model's own threshold.

- Neither version 2 nor M1 trained on these takes. M2 and M4 did, so their scores are not a fair comparison.
- The bar set beforehand was a 15-point lead at the 5% limit. The lead is 32 points.
- Version 2 has an easier job: it learned one phrase, M1 learned five.
- Weak spot: quiet desk takes are 6 of its 9 misses.

| Not verified | Why it matters |
|---|---|
| False alarms per hour | Only one 3-hour run, with about 2 at 0.5; exact count not recorded |
| A fresh test set | These takes came from the training recording sessions |
| Training 2.x on the user's own recordings | No option for it was seen in the 2.2.0 guide or commands |
| How 2.x places clips in its window | 0.3.0's placement was linked to M2-M4 false fires |
| 2.x working with the bot's other dependencies | Not tried |

## How the model was made

- Folder: `~/livekit-trial`. Model: `jarvie_wake_up.onnx`, 7.4 MB, SHA-256
  `c4eb1cd029e8ed033075ae445b50bf0b8fdba61af0f187115dd41c8d549f2873`. Committed as
  `server/models/live/jarvie_wake_up.onnx`.
- Settings: `jarvie_wake_up.yaml`, all defaults (500 phrase, 500 similar-sounding and 150 sentence clips;
  5,000 steps). The user listened to the samples and said the pronunciation was right.
- Commands, run in that folder after loading `.env.local`:

```shell
livekit-wakeword setup --wakeword "jarvie wake up"
caffeinate -i livekit-wakeword train --wakeword "jarvie wake up" --type standard
```

- Generated speech and downloads: `~/.cache/livekit-wakeword` (about 4 GB). Keep it: retraining the same
  phrase then needs no LiveKit credit.
- Credit: speech uses LiveKit Inference, not RunPod. The free plan gives $2.50 a month and one phrase was
  estimated at $1.60. Actual use was not checked.
- **Training on this Mac needs macOS 15.1 or later.** On 14.7, PyTorch 2.16 failed at the start and 2.14.1
  failed at calibration. The user updated (now 27.3.1) and training then worked.

## Work remaining

1. Done: the live run, and the threshold (0.6). Score the test set with `--threshold 0.6`.
2. **User:** record a new test set on a day with no training takes: about 40 "jarvie, wake up" takes, half
   of them quiet or whispered at the desk, plus near misses such as "Jarvis, wake up" and "Harvey, wake up".
   Check: version 2 still clearly beats M1 at the 5% limit.
3. Follow [wakeword-v2-plan.md](wakeword-v2-plan.md). Each stage needs the user's go-ahead.

A local name-only model is not needed for now: `server/bot.py` finds "jarvie" in the Deepgram transcript.
v1 training, including the clip placement fix, can stay stopped.

## Stop conditions

- **Live run has 5 or more false alarms in 2-3 hours:** work through stage 0 of the plan before upgrading.
- **Version 2 doesn't clearly beat M1 on the new test set:** keep M1 and tell the user.
- **A step needs a protected file, spending or an unapproved change:** stop and ask.

## Fallback

M1's models are in `server/models/` (`jarvie_wake__B__base.onnx`, `jarvie_name__B__base.onnx`), backed up in
`~/jarvie-wakeword-m1/`. M2-M4 are backed up in `~/jarvie-wakeword-m2-m4/`.
