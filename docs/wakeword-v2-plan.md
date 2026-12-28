# Plan: move to livekit-wakeword 2 with one phrase, "jarvie wake up"

Written 2026-12-26. Evidence and background: [wakeword-v2-handoff.md](wakeword-v2-handoff.md).
Status: **plan only. No code or dependency has changed.** Each stage needs the user's go-ahead.

## Outcome

"Jarvie, wake up" is detected on the Mac by the version 2 model, checked against a transcript, and starts
the bot. "Jarvie" alone keeps working as it does today, through the Deepgram transcript.

**Not included for now:** the other four wake phrases, separate name and sleep models, the stage-2 gate,
the Raspberry Pi, and training on the user's recordings.

## What the code looks like today

- The bot uses no local wake-word model. Only evaluation (`server/jarvie/eval/`) and training
  (`server/training/`) import livekit-wakeword, so upgrading it doesn't change how the bot runs.
- **The upgrade resolves cleanly.** In a throwaway copy of `uv.lock`, 0.3.0 to 2.2.0 changed that one
  package and nothing else. It hasn't been installed or run in the project's environment.
- 2.2.0 can't load M1-M4, and 0.3.0 can't load the new model. The final comparison with M1 therefore
  has to happen **before** the upgrade.
- Both versions give one score per 80 ms, so the false-fires-per-hour code in `compare.py` still applies.

## Stage 0: prove the model (no repo changes)

**Live run so far:** four intended detections and one false one. Total listening time and misses are unknown.

**Don't choose a threshold from the scores the listener prints.** It reports the first score at or above
the threshold and then resets, so 0.55 means "just crossed 0.5", not "barely sure". The false detection's
0.62 can't be compared with the real ones' 0.54-0.78.

1. **User:** run two listeners at once, at 0.5 and 0.7, for 2-3 hours, and log which one catches each
   phrase and each false detection. This shows directly what a higher threshold costs.
2. **Agent, with approval:** write the scoring script and prompts file described below.
3. **User:** record the test set on a day with no training takes.
4. **User:** run the script and paste its output.

### The test-set scoring script

**File:** `~/livekit-trial/score_testset.py`, outside the repo. It starts as a copy of `score_v2.py`, whose version 2
and M1 scoring already works. It is temporary: after stage 1, `compare.py` does this job.

```shell
cd ~/pipecat-quickstart/server
uv run python ~/livekit-trial/score_testset.py ~/livekit-trial/jarvie_wake_up.onnx --threshold 0.6
```

**What changes from `score_v2.py`:**

| | `score_v2.py` | `score_testset.py` |
|---|---|---|
| Recordings | `~/jarvie-data/real/v1` (training takes) | `~/jarvie-data/audio/wake` (test takes) |
| Which takes | All of them | Only those in `manifest.csv`, which leaves out the 57 older clips |
| Models | Version 2, M1, M2, M4 | Version 2 and M1 |
| Threshold | Fixed at 0.5 | `--threshold`, chosen from the live run **before** scoring |

**Rules:**
- A "pos" take whose text says "jarvie, wake up" must fire. Every "neg" take must not. Any other take is skipped, and
  the script prints how many.
- Stop with an error if a test take is identical to a training take, using `check_leakage` in `compare.py`.
- Stop with an error if there are no positive or no negative takes. Print a warning below 40 positives or 60 negatives.
- Read only. It saves nothing and sends nothing anywhere.

**What it prints:**
1. The same table as `score_v2.py`: caught and wrongly fired at each model's threshold, caught by place and condition,
   and caught when at most 2%, 5% and 10% wrongly fire.
2. Every miss and every wrong fire by version 2: file name, spoken text and highest score. Unlike the live listener's
   scores, these are true peaks.
3. PASS or FAIL for the first two checks in the table below. The third comes from the live run.

**Checks before the user runs it**, on made-up files only:
- Fake recordings with known answers give the expected counts, skips, errors and PASS or FAIL.
- On the same made-up audio, its scores match `score_v2.py` exactly.

### The test recordings

**File:** `~/livekit-trial/test_prompts.txt`. The existing prompt sections can't be used because they mix in the other
wake phrases. The recorder's own parser accepts this text:

```
[test-quiet] kind=pos pace=normal mode=wake
jarvie, wake up (whispered)
jarvie wake up (whispered, no pause)
jarvie, wake up (whispered, tired)
jarvie, wake up (very quiet)
jarvie wake up (very quiet, no pause)
jarvie, wake up (quiet, mumbled)
jarvie, wake up (quiet, just woke up)
jarvie ... wake up (quiet, pause after the name)
jarvie, wake up (quiet, facing away from the Mac)
jarvie, wake up (quiet, relaxed)

[test-normal] kind=pos pace=normal mode=wake
jarvie, wake up
jarvie wake up (no pause)
jarvie, wake up (relaxed)
jarvie, wake up (cheerful)
jarvie, wake up? (questioning)
jarvie, wake up! (urgent)
jarvie, wake up (tired)
jarvie ... wake up (pause after the name)
jarvie, wake up (facing away from the Mac)
jarvie, wake up (louder)

[test-near] kind=neg similarity=very-similar pace=normal mode=wake
jarvis, wake up
jarvis wake up (no pause)
harvey, wake up
charlie, wake up
marvin, wake up
jackie, wake up
wake up
hey, wake up
time to wake up
i need to wake up early
jarvie
jarvie, what time is it
jarvie, go to sleep
jarvie, wait up
travis, wake up
```

Run from `server/`, with macOS Mic Mode on Standard. This makes 40 wake phrases and 60 near misses:

```shell
P=~/livekit-trial/test_prompts.txt
uv run python training/record_session.py test-quiet test-near --prompts $P --split test --position desk --condition quiet --repeats 2
uv run python training/record_session.py test-normal test-near --prompts $P --split test --position far --condition quiet
uv run python training/record_session.py test-normal test-near --prompts $P --split test --position far --condition music
```

- `--split test` matters: without it, takes are saved as training data.
- The recorder may warn that whispered takes are very quiet. Keep them if the words are audible on playback, because
  they are the point of that section.
- This set is small: one take is 2.5 percentage points of recall, and "at most 5%" means 3 near misses. Treat a
  result within a take or two of a limit as undecided and record more.

### Passing stage 0

All three must pass, with proposed numbers the user can change:

| Check | Pass |
|---|---|
| Against M1, at most 5% wrongly firing | At least 15 percentage points ahead |
| Recall on quiet desk takes at the chosen threshold | At least 80% (now 14/20) |
| False detections, before the transcript check | At most 1 per hour |

**If it fails,** retrain the same phrase before touching the repo. In order:
1. Add whatever caused false detections as near misses: `setup --hard-negative "..."`.
2. Generate more speech with `--clips`. This multiplies the credit used, so check the balance first.

Both use LiveKit credit ($2.50 a month free, about $1.60 estimated for the first run). Score any
retrained model on new recordings too, because choosing between models on the same test set flatters the winner.

## Stage 1: upgrade and switch the evaluation

One reviewable change. Undo it by reverting the commit; M1 and its 0.3.0 code stay in git and in
`~/jarvie-wakeword-m1/`.

| File | Change |
|---|---|
| `server/pyproject.toml`, `server/uv.lock` | `livekit-wakeword==2.2.0`, still in the `dev` group |
| `server/jarvie/eval/wakeword.py` | Load models with livekit's `WakeWordModel`. `score_clip` resets the model, then feeds 80 ms at a time and keeps every score. Remove the featurizer, window and hop code. |
| `server/jarvie/eval/compare.py` | Update `score_models` to the simpler calls. Tables stay the same. |
| `server/jarvie/eval/gating_eval.ipynb` | Update its model loading and scoring cells |
| `server/jarvie/wake_phrases.py` | `STAGE1_PHRASES = ["jarvie wake up"]` |
| `server/tests/test_wakeword_eval.py`, `test_compare_e2e.py` | Replace the fake 0.3.0 model with a fake streaming one. Point the real-model tests at the new file: they look for `jarvie_wake.onnx`, which no longer exists, so today they are skipped. |
| `server/models/` | Add `jarvie_wake_up.onnx`; move M1-M4 to `old/`. The existing `jarvie_wake*` search finds the new name. |

Things that could go wrong:
- **State carried between clips.** Version 2 remembers earlier audio, so a missing reset would let one clip affect
  the next. Test: a clip scores the same alone and after a loud clip.
- **Accepted phrases shrink.** `STAGE1_PHRASES` also feeds `gating.py`, so "jarvie, help me" stops counting as a
  wake phrase there. `bot.py` doesn't use that list.
- **Old recordings.** Test takes of the other four phrases must not be counted as misses. The new test set has none.

**Done when:** the tests, `ruff` and `pyright` show no new failures, and `compare.py` and the stage 0 script give the
same scores on the same clips to within 0.001.

## Stage 2: remove the 0.3.0 training pipeline

A separate change, so it can be undone on its own. These files only work with 0.3.0:

- `wakeword_pipeline.py`, `train.py`, `run_training.sh`, `requirements-pod.txt`, `monitor.py`
- `train_wakeword_runpod.ipynb`, `train_wakeword_colab.ipynb`
- `tests/test_wakeword_pipeline.py`, `tests/test_train_script.py`
- `jarvie/eval/wakeword_eval.ipynb`, the older single-model notebook that `compare_models.ipynb` replaced

**Keep** `record_session.py`, `recording_prompts.txt` and `real_data.py`, which the recorder uses.

Rewrite the training parts of `server/training/README.md` and `RECORDING_GUIDE.md` around the two commands
that made the new model, including the macOS 15.1 requirement. Keep the results log and add the version 2 scores.

RunPod is no longer needed for this. **The user should check whether the 100 GB training volume still exists:** the
README puts it at about $7 a month even with no pod running. Deleting it is the user's decision, after checking
that nothing on it is still needed.

## Stage 3: the listener that starts the bot

**Replaced by [wakeword-mac-listener-plan.md](wakeword-mac-listener-plan.md) (2026-12-27),** which doesn't need stage 1
first. The sketch below is kept for reference.

This is new behaviour, so it gets its own short design and approval. Proposed shape:

```
microphone -> version 2 model -> transcript check -> start bot.py
   (local)       (local)          (Deepgram, last ~3 s only)
```

- **Listen:** `sounddevice`, already a dependency, passes 80 ms blocks to the model. Keep the last 3 seconds in memory.
- **Check:** only after the model fires, send those 3 seconds to Deepgram and look for the phrase using the existing
  matching in `gating.py`. Ordinary false detections, like the one in the live run, should be stopped here.
  This step decides how many false starts the user actually sees.
- **Start:** launch the bot, stop listening while it runs, and resume when it exits. This needs the
  sleep command and silence limit described in the next section.
- **Dependencies:** move livekit-wakeword from `dev` to the main list. It needs only `numpy` and `onnxruntime`, which the bot
  already installs through Pipecat.
- **Tests:** a scripted detector, a fake transcript and a fake launcher. No microphone, network or real bot.

Decisions for the user at that point:
1. If Deepgram can't be reached, start anyway or stay asleep? Suggested: stay asleep and log it.
2. Start automatically at login, or by hand? Suggested: by hand until it has run well for a week.
3. Save the audio of false detections locally to improve the model? Suggested: off by default.

## The name and sleep models

**Neither needs its own model now.** A local model is needed only while the bot is off and nothing is transcribing.
Both of these phrases are said while the bot is running, when Deepgram already hears everything.

| | "Jarvie" alone | "Jarvie, go to sleep" |
|---|---|---|
| Today | `bot.py` finds the name in the transcript | Nothing: the bot has no sleep command |
| Plan | Keep it as it is | Match it in the transcript and end the session cleanly |
| Train a model later if | Room audio should stop going to Deepgram between turns, or that cost matters | No reason expected |

**Sleep is part of stage 3.** The listener resumes only when the bot exits, so the bot needs ways to stop:
1. **By voice:** "jarvie, go to sleep" or "jarvie, sleep now", in any accepted spelling of the name. Say a short
   goodbye, then end the session.
2. **By silence:** end the session after a set time without speech. Suggested: 5 minutes. Pipecat already does
   this, but any speech in the room resets its timer.

Test both with made-up transcripts, including phrases that must not end the session, such as "remind me to go to
sleep early".

**The name model comes back only with the stage-2 gate** in `server/training/STAGE2_GATE.md`. "Jarvie" alone is short
and hard to detect, and a miss means the user is ignored. If the gate is wanted, train a version 2 "jarvie" model
(about $1.60 of credit) and measure its recall and false detections per hour before building anything. M1's
`jarvie_name` stays in `server/models/old/` as a reference, but 2.2.0 can't load it.

## When more phrases can be added

"Perfected" needs a finish line. Proposed: **one week of normal use with stage 3 running**, in which

- at least 9 of 10 real attempts work the first time, including quiet ones, and
- there is at most one false start a day after the transcript check.

Then add one phrase at a time, in this order: "jarvie help me", "jarvie are you up", "jarvie wakie wakie",
"jarvie i need some help". For each:

1. Train its own model: `setup`, then `train`. At about $1.60 each, the free credit covers roughly one a month.
2. Pass the stage 0 checks for that phrase.
3. Add it to `STAGE1_PHRASES` and load it beside the first. `WakeWordModel` accepts several models at once.
4. Measure false detections with all models running, because each one adds its own.

If most of the value turns out to be in "jarvie, wake up", stopping at one phrase is a good result.

## Order and effort

| Stage | Who | Waits for |
|---|---|---|
| 0. Prove the model | Agent writes the scoring script; user records and runs it | Nothing |
| 1. Upgrade and evaluation | Agent | Stage 0 passes |
| 2. Remove the old pipeline | Agent | Stage 1 is accepted |
| 3. Listener | Agent, after a short design | Stage 1; doesn't need stage 2 |
| More phrases | User trains; agent wires in | One good week of stage 3 |

## Not verified

- The current test suite: this session's sandbox blocks a check of `server/.env` that `pytest` makes, so there is
  no baseline yet. Run the tests before stage 1 begins.
- 2.2.0 installed in the project's environment.
- How well Deepgram transcribes a 3-second "jarvie, wake up" clip, especially a quiet one. If it often misses, the
  check would reject real attempts, so measure it before building stage 3.
