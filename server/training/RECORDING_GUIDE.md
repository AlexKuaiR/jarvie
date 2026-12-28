# Recording guide

Step-by-step: recording your own voice data for the three Jarvie wake-word models, then training and
choosing models. What to say is in `recording_prompts.txt`; the recorder is `record_session.py`.

> **Status, 2026-12-27:** training these models is paused, so don't record sections 2-4 or train (section 5) for now. The
> listener runs a livekit-wakeword 2 model for "jarvie wake up" only (see `README.md` in this folder). What is
> still useful is a fresh test set for it: use the prompts and commands in
> [the version 2 plan](../../docs/wakeword-v2-plan.md) ("The test recordings"), then run
> `uv run python -m jarvie.eval.listener_eval --test` from `server/`. Sections 0 and 1 apply to that too.

| Model | Fires on | Used for | Prompt sections |
|---|---|---|---|
| `jarvie_wake` (stage 1) | "jarvie, wake up", "jarvie, help me", "jarvie, wakie wakie", "jarvie, are you up?" | starting the bot (the live listener uses a separate version 2 model instead) | `wake-*` |
| `jarvie_sleep` | "jarvie, go to sleep", "jarvie, sleep now" | putting it to sleep (not needed: bot.py matches the transcript) | `sleep-*` |
| `jarvie_name` (stage 2) | "jarvie" alone | talking to the bot while it runs (planned; today bot.py matches the transcript) | `name-*` |

Negatives (`neg-*`) are things that must not trigger. "Jarvis" is always a negative.

**Priorities.** The name model is the one that needs the most data: it may gate audio to Deepgram
(see `STAGE2_GATE.md`), which needs high recall in every room condition and a false-fire rate
measured per hour of everyday audio. The sleep model is optional: "jarvie, go to sleep" is said while
the bot runs, and the transcript catches it, so the sessions below no longer record it.

## 0. Once, before the first session

```bash
cd ~/pipecat-quickstart/server    # run the recording commands from here
uv run python training/record_session.py --list     # every section and how many lines it has
```
- macOS: Control Center -> Mic Mode -> **Standard** (Voice Isolation strips background noise).
  Set it for the terminal app you record in, while it's recording: macOS keeps one mode per app. The
  recorder prints the mode at the start of each section and warns after a take if it isn't Standard.
- Use the microphone the detector will use, if you can. If that will be another one (e.g. on a Raspberry
  Pi), record at least part of the test set with it (section 3).
- In another terminal tab: `caffeinate -d` (keeps the Mac awake).

## 1. How one take works

```
[4/16]  say:  hey jarvie
  Enter = record, s = skip, q = quit:        <- Enter, wait for the beep, speak (4 s)
  looks fine                                 <- or WARNING: wrong Mic Mode / clipped / very quiet / cut off at start or end / no clear speech / background too loud
  Enter = keep, r = redo, p = play back, s = discard and skip:
```
Only text outside (parentheses) is said; the parentheses say *how*. For `name-*` say **only the name**,
nothing after it. Wait for the beep to finish before speaking: a first word that starts early is lost.

**What to do with a warning, or a take you're unsure about** (`p` plays it back):
- **"no clear speech detected"**: redo it, a little louder; if it comes back, skip the line. Training would
  probably drop or miscut it.
- **"speech from the very start" / "speech runs to the end"**: play it back; redo it if a word is cut off.
- **"background about as loud as you"**: training skips positives like this. Turn the music or TV down, or
  speak up, and redo it. For a `neg-*` line you can keep it.
- **"very quiet"**: expected for a whispered or quiet line. In quiet at the desk or in bed, keep it if
  you can hear the words.
- **Far or noisy sessions**: press `s` on whispered, mumbled or quiet lines.
- **Anywhere**: skip any take you can't clearly hear when played back. Otherwise plain background noise
  gets labelled as the phrase.

Long takes (`neg-everyday`) are always saved, then checked: a warning means the take was almost silent or
the microphone gave no signal for a while. Listen to it; if it's bad, delete the `.wav` and its line in
`manifest.csv`.

## 2. Training sessions

Go down the table in step order; the session numbers (#) are only names. Sessions 1, 2, 3 and 11 are
recorded. Spread the rest over several days (your voice and the room vary), and split a large session with
`q` (see "Stopping and resuming"). Prefix every command with `uv run python training/record_session.py`.

| Step | # | Where / background | Takes | Sections and flags |
|---|---|---|---|---|
| done | 1 | desk, quiet | 57 | `wake-normal wake-areyouup wake-fast wake-areyouup-fast wake-slow wake-areyouup-slow --position desk --condition quiet` |
| done | 2 | desk, quiet | 53 | `neg-very-similar neg-jarvis neg-similar neg-similar-fast --position desk --condition quiet` |
| done | 3 | desk, quiet | 24 | `name-normal name-fast name-slow --position desk --condition quiet` |
| done | 11 | desk, TV/video on | 5 min | `neg-everyday --position desk --condition talk` |
| 1 | 4 | desk, quiet | 31 | `neg-name-very-similar neg-name-similar --position desk --condition quiet` |
| 1 | 5 | desk, quiet | 5 min | `neg-everyday --position desk --condition quiet` (talking/reading, one take) |
| **2** | **test** | **test day, no training takes** | 256 + everyday | **the commands in section 3** |
| 3 | 6 | across the room, quiet | 96 | `wake-normal wake-areyouup name-normal neg-very-similar neg-jarvis neg-name-very-similar --position far --condition quiet --shuffle` |
| 4 | 12 | desk, TV/video on | 51 | `name-normal name-fast neg-name-very-similar neg-name-similar --position desk --condition talk --shuffle` |
| 4 | 12b | desk, TV/video on | 63 | `wake-normal wake-areyouup neg-very-similar neg-jarvis --position desk --condition talk --shuffle` |
| 5 | 13 | across the room, music on | 37 | `name-normal name-slow neg-name-very-similar --position far --condition music --shuffle` |
| 5 | 13b | across the room, music on | 32 | `wake-normal neg-jarvis --position far --condition music --shuffle` |
| 6 | 7 | desk, music on | 87 | `wake-normal wake-areyouup wake-fast name-normal neg-very-similar neg-jarvis --position desk --condition music --shuffle` |
| 6 | 10 | desk, fan/AC on | 90 | `wake-normal wake-areyouup name-normal neg-very-similar neg-name-very-similar --position desk --condition fan --shuffle` |
| 7 | 8 | bed, quiet | 53 | `wake-normal wake-slow name-normal name-slow --position bed --condition quiet` |
| 7 | 9 | bed, quiet | 42 | `neg-similar neg-name-very-similar name-fast --position bed --condition quiet` |
| any non-test day | 14 | anywhere, normal dorm life | 30 min each | `neg-everyday --position desk --condition room --minutes 30` (passive; repeat on several days) |

- **Don't leave out 12b and 13b.** Every clip in 12 and 13 is a negative for the wake model, so without wake
  phrases recorded there it could learn "TV or music means don't fire".
- **Change the music and the TV content** for each session, test sessions included, so models don't learn
  one song or show.
- **Skip lines you can't hear** in the far, music, TV and fan sessions (section 1).

**Session 14 is passive.** Start it and carry on: calls, videos, talking with your roommate, typing,
music. Don't say "jarvie" during it (if you do, delete that recording). Aim for 1-2 hours in total
across days (never a test day), in 30-minute takes so a crash doesn't lose much. This is what the name
model will actually hear between turns; its false fires per hour are measured on the same kind of audio
in the test set.

**Sleep model (optional).** Only if you decide to keep `jarvie_sleep`: in bed, quiet,
`sleep-normal sleep-fast sleep-slow neg-sleep-similar --position bed --condition quiet --repeats 2`
(about 36 positives).

**Already recorded session 1 before "jarvie, are you up?" existed?** Record just the new phrase as a
catch-up, in the same place:
`wake-areyouup wake-areyouup-fast wake-areyouup-slow --position desk --condition quiet`. Nothing already
recorded needs redoing.

After sessions 1-14 (with 12b and 13b), roughly: ~270 stage-1 positives, ~135 name positives, ~310
negatives (~130 of them from `neg-name-*`; the name model trains on ~275) and 1-2 hours of everyday audio,
a little less after skips. For more name data, repeat 6, 10, 12 and 13 on other days; more clean desk takes
(session 3) help least.

- Files go to `~/jarvie-data/real/v1/me/<wake|sleep|name>/` with a `manifest.csv` of what was said.
- `--position` / `--condition` must be lowercase letters or digits; copy them from the table so a
  typo doesn't create a new label.

### Stopping and resuming
- `q` stops the whole command and prints what to rerun, e.g.
  `Resume with: name-fast name-slow --start 3`. Run those sections with the same flags as before
  (`--position`, `--condition`, `--shuffle`, ...) plus that `--start`; it skips takes in the first
  section only. `--shuffle` gives the same order every time, so resuming skips exactly the takes
  already recorded.
- Numbering continues from the highest existing file per label, so stopping, resuming or recording
  over several days never overwrites anything.
- A bad take noticed later: delete the `.wav` and its line in that folder's `manifest.csv`, or keep it.

### Progress
```bash
uv run python -c "
import glob, pandas as pd
df = pd.concat(pd.read_csv(f) for f in glob.glob('$HOME/jarvie-data/real/v1/*/*/manifest.csv'))
print(df.groupby(['speaker', 'section']).size().to_string())
print(df.groupby(['position', 'condition']).size().to_string()); print('total takes:', len(df))"
```

## 3. Test sessions (a day with no training recordings)

These are what models are judged on; they are never uploaded for training. Record them early (step 2), so
M1 (section 5) can be evaluated and show which conditions fail before you record the rest. The first four
commands are 99, 55, 65 and 37 takes; split them over two days if you like, neither with training takes.
```bash
uv run python training/record_session.py wake-normal wake-areyouup wake-fast wake-slow neg-very-similar neg-jarvis neg-similar --position desk --condition quiet --split test
uv run python training/record_session.py name-normal name-fast name-slow neg-name-very-similar neg-name-similar --position desk --condition quiet --split test
uv run python training/record_session.py wake-normal name-normal neg-jarvis neg-name-very-similar --position far --condition music --split test --shuffle
uv run python training/record_session.py name-normal name-fast neg-name-very-similar --position desk --condition talk --split test --shuffle
uv run python training/record_session.py neg-everyday --position desk --condition room --minutes 30 --split test
```
They go to `~/jarvie-data/audio/<wake|sleep|name>/`; the everyday recordings always go to `audio/wake/`,
and the Gate table finds them there for every `MODE`.

- **Everyday audio** (the last command; passive, as in session 14): repeat it on at least two days without
  training takes, for more than an hour in total. Zero false fires in one hour only shows that the true rate
  is probably below about 3 per hour. M1's first evaluation doesn't have to wait for all of it.
- **Another microphone for the detector?** Connect it to the Mac, select it under System Settings ->
  Sound -> Input, and record at least part of the test set with it. File names don't show the microphone, so
  note which takes used it.
- **Keeping the sleep model?** Also record
  `sleep-normal neg-sleep-similar --position bed --condition quiet --split test`.

## 4. Other people (for the general, deployable model)

Same sections, with `--speaker <short lowercase name>`; one session of 86 takes each:
```bash
uv run python training/record_session.py wake-normal name-normal neg-very-similar neg-jarvis neg-name-very-similar --speaker sam --position desk --condition quiet
```
Keep 1-2 people **test-only** (add `--split test`); their clips go to
`~/jarvie-data/audio-speakers/<name>/<mode>/`.

## 5. Train on RunPod

Two rounds:
- **M1, now**: it uses no recordings. Do steps 1, 2, 4, 6 and 8, then evaluate it (section 6) once the test
  set exists.
- **M2-M4, later**: wait until sessions 4-6, 12, 12b, 13 and 13b are recorded, then do steps 1-5, 7 and 8.

1. Start a pod with the **same network volume**, open a terminal on it (JupyterLab, SSH or VS Code).
2. Get the code: `cd /workspace && git clone https://github.com/AlexKuaiR/jarvie.git` the first time,
   `cd /workspace/jarvie && git pull` after that.

   **Without the notebook:** `bash /workspace/jarvie/server/training/run_training.sh M1` replaces steps 4-7
   (use M2, M3 or M4 after step 3). Otherwise open the notebook from that folder and continue.
3. M2-M4 only: upload the recordings. On the Mac `runpodctl send ~/jarvie-data/real/v1`; in a pod terminal
   `mkdir -p /workspace/wakeword/real/uploads && cd /workspace/wakeword/real/uploads && runpodctl receive <code>`.
4. Notebook: restart the kernel; cells 1-3; **the stage-2 cell** (adds `jarvie_name`); cell 4.
5. M2-M4 only: `pipe.prepare_real("v1")`: check the counts per speaker and label.
6. `pipe.run("B")`: M1. The first run after a phrase-list change regenerates that model's synthetic
   speech (~1-2 h each). Other runs reuse it.
7. Section 7b: M2 `pipe.run("B", real="v1")`, M3 `pipe.run("B", real="v1", synthetic=False)`,
   M4 (the fine-tune cell). Monitor with `watch -n 60 python /workspace/jarvie/server/training/monitor.py`.
   **No sleep recordings** (the sessions above don't make any): M3 trains on your recordings only,
   so run it as `pipe.run("B", real="v1", synthetic=False, models=["jarvie_wake", "jarvie_name"])`;
   `jarvie_sleep` would have no positives at all. M2 and M4 can keep `jarvie_sleep` (synthetic sleep
   speech, with your recordings as negatives); add the same `models=[...]` to skip it.
8. Download `/workspace/wakeword/models/` (`runpodctl send`), **stop the pod**. On the Mac, before
   copying in M1, move the old models into a new folder, so new files with the same names
   (`jarvie_wake__B__base.onnx`) don't mix with them. From the repo root:
   `d=server/models/old/$(date +%F) && mkdir -p $d && mv server/models/*.onnx server/models/results.csv $d/`
   (the notebook only reads `server/models/` itself, not subfolders). Then copy the new `.onnx` files into
   `server/models/`. For M2-M4, skip the move and just add the new files, so M1 stays in the comparison.

## 6. Choose models (Mac)

`server/jarvie/eval/compare_models.ipynb`: set `MODE = "wake"`, Restart, Run All; then `"name"`
(and `"sleep"`, which needs the optional sleep test recording from section 3). The first cell prints `ready to evaluate` or what's still missing
(models in `server/models/`, test recordings); the run stops there until both exist.
- **M1 on its own first**: in "Per-clip scores", the file names show position and condition
  (`pos_far_music-normal_wake_003.wav`). Low scores on `pos_` clips or high ones on `neg-` clips show which
  conditions fail; record more there.
- **Personal model**: the best row in the Personal table (lowest `eer_normal`, then fast/slow recall,
  then the lowest `fires_similar` / `fires_very-similar`). For the name model as a gate, what matters
  most is recall at a low threshold and false fires per hour of everyday audio: the Gate table
  (`gate_recall` within `MAX_FPPH`; see `STAGE2_GATE.md`).
- **Deployment model**: the best row in the General table (needs other people's test recordings);
  it must beat M1 (`B`) there.

Add your results to the results log in `README.md` (this folder).
