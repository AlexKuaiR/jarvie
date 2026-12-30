# Wake-word training and evaluation

How Jarvie's custom wake-word models are recorded, trained (livekit-wakeword on RunPod) and
evaluated on real voice recordings, plus a log of results and the problems hit along the way.
There are three models: `jarvie_wake` (stage 1, a full phrase like "jarvie, wake up"),
`jarvie_name` (stage 2, "jarvie" alone) and `jarvie_sleep` (optional).

**These are not the models Jarvie runs.** Since 2026-12-27 the Mac listener (`server/jarvie/listener.py`)
uses `server/models/live/jarvie_wake_up.onnx`, trained with livekit-wakeword 2.2.0 on one phrase, "jarvie
wake up". How it was made: [wakeword-v2-handoff.md](../../docs/wakeword-v2-handoff.md). How it runs:
[wakeword-mac-listener-plan.md](../../docs/wakeword-mac-listener-plan.md). "Jarvie" alone and "jarvie, go
to sleep" are matched in the Deepgram transcript, with the phrases in `server/jarvie/wake_phrases.py`
("jarvis" deliberately doesn't count).

This folder's training pipeline works only with livekit-wakeword 0.3.0. **Training with it is paused**, and
[the version 2 plan](../../docs/wakeword-v2-plan.md) proposes removing it. The recorder is still in use.

## Files

| Path | What it is |
|---|---|
| `server/training/wakeword_pipeline.py` | Cached, resumable training pipeline around livekit-wakeword |
| `server/training/train_wakeword_runpod.ipynb` | The notebook to run on RunPod; settings in section 3, plus an optional cell after it for the name model |
| `server/training/run_training.sh`, `train.py` | The same training as one terminal command, using the notebook's settings; keeps going when you disconnect |
| `server/training/requirements-pod.txt` | Packages the pod needs, for both the notebook and the script |
| `server/training/monitor.py` | Terminal progress view of every stage, independent of the notebook |
| `server/training/real_data.py` | Trims your recordings to the 2 s training format and writes oversampled copies |
| `server/training/RECORDING_GUIDE.md` | **Start here for recording**: sessions, test days, other people, training, choosing models |
| `server/training/STAGE2_GATE.md` | Design (not built): the name model gating audio to Deepgram, and what that needs from the model |
| `server/training/record_session.py`, `recording_prompts.txt` | Guided recording of training/test clips from a prompt list |
| `server/training/train_wakeword_colab.ipynb` | Earlier Colab version; superseded by the RunPod notebook |
| `server/jarvie/eval/listener_eval.py` | **Start here for the live model**: plays your recordings through the listener's own code, Deepgram check included, at several thresholds |
| `server/jarvie/eval/compare.py`, `compare_models.ipynb` | Evaluation of the 0.3.0 models: every `jarvie_<MODE>*.onnx` in `server/models/` on your and other people's test recordings, plus false fires per hour of everyday audio (run on the Mac) |
| `server/jarvie/eval/wakeword.py` | Scores recorded clips with a trained model; recall / false accepts / thresholds |
| `server/jarvie/eval/wakeword_eval.ipynb` | Older single-model evaluation; expects `jarvie_wake.onnx` / `jarvie_sleep.onnx` exactly |
| `server/jarvie/eval/gating.py`, `gating_eval.ipynb` | Always-on bot vs local wake-word listener: accuracy (Deepgram transcript matching vs a 0.3.0 model) and cost per day |
| `server/models/` | The 0.3.0 `.onnx` models being compared (M1-M4). `live/` holds the version 2 model in use, `old/` earlier ones |
| `server/tests/test_wakeword_pipeline.py`, `test_real_data.py`, `test_record_session.py`, `test_wakeword_eval.py`, `test_compare.py`, `test_compare_e2e.py`, `test_gating.py`, `test_listener_eval.py`, `test_train_script.py` | Tests for the above |

## Workflow

This is the 0.3.0 workflow; training with it is paused. `RECORDING_GUIDE.md` has the full step-by-step
version.

1. **Record** training and test clips on the Mac with `training/record_session.py` (below).
2. **Train** on RunPod with `train_wakeword_runpod.ipynb` (variants A, B, C, the M1-M4 families
   and tuning trials).
3. **Download** the `.onnx` files. Move the previous ones to a new folder in `server/models/old/`, which
   already holds files with the same names (the notebook
   doesn't look in subfolders), then copy the new ones into `server/models/` with their names
   unchanged (`<model>__<variant>__<trial>.onnx`).
4. **Evaluate** with `jarvie/eval/compare_models.ipynb`: set `MODE` (`wake`, `name` or `sleep`),
   restart the kernel, Run All. It prints what's missing if it isn't ready.

### Recording (`training/record_session.py`)

```
uv run python training/record_session.py --list
uv run python training/record_session.py wake-normal name-normal --position desk --condition quiet
uv run python training/record_session.py name-normal --position desk --condition quiet --split test
```

Each section in `recording_prompts.txt` is one label; the recorder beeps, records 4 s per take,
warns about clipped, quiet or cut-off takes (and long takes where the mic went silent), and logs every take (with its text) in the folder's
`manifest.csv`. `q` stops the whole command and prints how to resume (`--start N`).

Clip names: `<kind>[-<similarity>]_<position>_<condition>-<pace>_<mode>_<index>.wav`, e.g.
`neg-very-similar_desk_loud-normal_wake_014.wav`. Pace (`fast`/`normal`/`slow`) is folded into the
condition and similarity (`not-similar`/`similar`/`very-similar`, negatives only) into the kind, so
names keep 5 underscore fields. Numbering continues from the highest existing index per label.
Record with macOS Mic Mode on **Standard** (Voice Isolation strips background noise).

Evaluation only scores test clips listed in a `manifest.csv`, so the 57 clips in
`~/jarvie-data/audio/wake/` from the old `scratch/record.py` (no manifest) stay on disk but are
ignored. Training reads every clip under `~/jarvie-data/real/`, all recorded with `record_session.py`.

## Training pipeline (`wakeword_pipeline.py`)

livekit-wakeword runs every step for a model inside one folder. The pipeline splits that into
three cached stages, each in its own folder named after a hash of the settings that affect it:

| Stage | Contents | Reruns only when you change |
|---|---|---|
| `gen` | speech synthesis (Piper TTS) | phrases, negatives, sample counts, `length_scales` |
| `aug` | augmentation, then feature extraction | the variant's augmentation settings, your noise recordings, or your real recordings and their options |
| `train` | train, export to ONNX, evaluate | training settings (a "trial") |

Each stage hard-links the previous stage's outputs and writes `_done.json` when finished;
augmentation also writes `_augmented.json` and feature extraction `_features.json`, so an
interruption later in the stage doesn't redo them. Re-running unchanged settings (in any session, on any GPU) returns cached results.
`tts_batch_size` is excluded from the key (it only changes speed).

```python
pipe.run("A")  # everything, once
pipe.run("B")  # reuses A's speech
pipe.run("B", trial="lr3e-4", steps=20000, learning_rate=3e-4)  # training only
pipe.prepare_noise("room")
pipe.run("C")  # your room's noise
```

Layout on the RunPod network volume (`/workspace/wakeword/`): `data/` (livekit setup, ~16 GB,
downloaded once), `noise/uploads/<set>/` and `noise/<set>/` (16 kHz copies), `real/uploads/<set>/`, `stages/`, `models/`
(`<model>__<variant>__<trial>.onnx`), `results.csv`.

### Augmentation variants

livekit's default augmentation adds background noise to **every** clip at 5-15 dB SNR, and applies
reverb by convolving with a room response normalized to peak 1.0 with no loudness correction.
Simulated on a real clip, that reverb raised the peak 4-8x (up to ~17x with a long room response);
livekit writes 16-bit WAV, which hard-clips everything above 1.0. Rounds also stack: each round
re-augments the previous one.

| Variant | Noise | Reverb | Clipping | Background audio |
|---|---|---|---|---|
| A | every clip, 5-15 dB | 50%, louder | yes | MUSAN |
| B | 70% of clips, 10-25 dB | 30%, same loudness | prevented (peak 0.95) | MUSAN |
| C | as B | as B | prevented | your room (`noise/uploads/room/`) |

All use 1 round. B and C patch livekit's `AudioAugmentor.apply_rir` / `mix_with_background` only
while their augmentation runs, then restore the originals.

### Model / phrase decisions

- Phrases stay under ~2 s even when slow: livekit trains on 2.0 s windows and crops the *start* of
  longer clips, so "jarvie, I need some help" (slow) lost "jarvie". Replaced by "jarvie, help me".
- `custom_negative_phrases` list the phrases without "jarvie" ("wake up", "help me", ...) and
  sound-alikes; livekit's automatic negatives only swap sounds within single words. The wake and
  sleep models also get each other's phrases as negatives. The listed phrases make up about 25% of the synthetic
  negatives (`LISTED_NEGATIVE_SHARE`); livekit alone would say each about once in 20,000 clips.
- `length_scales` widened to 0.65-1.2 for fast/slow speech; `model_size: medium` for now (`small`
  for the Pi); `n_samples` 20,000, `steps` 80,000, `max_negative_weight` 3000,
  `target_fp_per_hour` 0.1.

## Your own recordings and the four model families

Synthetic-only models reach ~98% recall on synthetic test speech but not on a real voice, and real
near-misses ("jacky wake up") still fire. So real recordings are added to training:

| Family | Training data | Call |
|---|---|---|
| M1 | synthetic (B) | `pipe.run("B")` |
| M2 | synthetic + your recordings | `pipe.run("B", real="v1")` |
| M3 | your recordings only (+ livekit's real background speech as general negatives) | `pipe.run("B", real="v1", synthetic=False, models=["jarvie_wake", "jarvie_name"])` |
| M4 | B fine-tuned on your recordings (+10% synthetic rehearsal) | `pipe.run("B", trial="ft", real="v1", synthetic_share=0.1, init_from=("B", "base"), steps=5000, learning_rate=1e-5)` |

- **Recording**: `uv run python training/record_session.py <section> --position ... --condition ...`
  with the lines in `recording_prompts.txt`. `--split train` (default) goes to
  `~/jarvie-data/real/v1/<speaker>/<mode>/`; `--split test` to `~/jarvie-data/audio/<mode>/` (you) or
  `~/jarvie-data/audio-speakers/<speaker>/<mode>/` (others). `--speaker` names who's speaking.
- **Into training** (`real_data.py`): each recording is trimmed to 2.0 s (positives end 0-200 ms after the
  phrase, negatives centred, long everyday speech cut into many clips), written `real_repeat` times
  (default 20) as `clip_9NNNNN.wav`, and augmented with the synthetic clips. `speaker_aug` speed-perturbs
  copies (x0.88-1.12) so one voice stands in for several. Positives whose phrase can't be told from the
  background (TV as loud as you) are skipped and listed by file name. The other model's phrases count as
  negatives. Aim for real data at ~20-30% of each class; more distinct recordings beat more copies.
- **Warm start** (M4): livekit's `WakeWordTrainer` builds the model, B's weights are loaded into it, then
  its normal 3-phase schedule runs at the low learning rate. Model settings must match B's, and B must
  have been trained on the current phrases (M4 refuses to start from an older B).
- **Choosing**: `jarvie/eval/compare_models.ipynb` has a *personal* table (your held-out recordings) and a
  *general* table (other people's held-out recordings, each speaker weighted equally). The personal model
  is the best on the first; the deployment model must beat M1 on the second. It refuses to score any test
  clip that is also in `~/jarvie-data/real/`.

## Running on RunPod

livekit-wakeword is pinned to **0.3.0**, on the pod and the Mac: 2.x is a rewrite without the training
code this pipeline uses.

- **Pod:** a 100 GB network volume (mounted at `/workspace`), an A40 (any NVIDIA GPU with 24 GB+
  works; on 16 GB set `tts_batch_size=25`), the newest official RunPod PyTorch template (PyTorch
  >= 2.5, Python >= 3.11). Clone the repo onto the volume, so nothing is uploaded by hand:
  `cd /workspace && git clone https://github.com/AlexKuaiR/jarvie.git`. Data and models still go to
  `/workspace/wakeword/`.
- **One command:** `cd /workspace/jarvie && git pull && bash server/training/run_training.sh M1` (or M2-M4;
  add `--models jarvie_wake jarvie_name` to leave out the sleep model). It installs the packages, runs the
  preflight and smoke test, then trains. Ctrl+B then D leaves it running; the same command returns to it.
  Logs are in `/workspace/wakeword/logs/`. Don't run a notebook training cell at the same time.
- **No venv on the pod:** don't run `uv sync` there; it builds the bot's environment. Training uses the
  template's Python, which already has PyTorch for the GPU.
- **From VS Code or Cursor:** expose TCP port 22 on the pod and connect Remote-SSH to its "SSH over exposed
  TCP" address. For the notebook, pick the kernel whose path matches `which python`.
- **Each session, with the notebook:** cell 1 (install) only after the pod was stopped; cell 2 (preflight) first after
  every kernel restart; cell 3 (settings); cell 4 (data, cached); then the variant cells.
- **Progress without the notebook:** `watch -n 60 python /workspace/jarvie/server/training/monitor.py`.
- **Billing:** GPU time and the volume's storage (~$7/month for 100 GB, charged even with no pod
  running) come out of prepaid credit. At $0 the pod stops and the volume can eventually be deleted;
  keep a buffer or enable Auto-Pay. Back up `models/`, `results.csv` and `noise/uploads/` before
  deleting a volume.

### Problems hit, and fixes

| Symptom | Cause | Fix |
|---|---|---|
| Colab: an error every ~20 min asking for a new package | livekit imports most training packages mid-run; `onnx`/`onnxscript` and the `espeak-ng` program aren't in its extras | Install cell installs everything up front; preflight cell checks it |
| `CUDA out of memory ... Skipping 50 clips` on a 15 GB T4 | TTS batch of 50 | `tts_batch_size=25` on 16 GB cards; `PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True` |
| Same error on the A40 (48 GB), in jarvie_sleep's synthesis right after jarvie_wake's training (42.6 GB still allocated) | The previous stage's objects still held GPU memory in the same process | `release_gpu_memory()` runs `gc.collect()` + `torch.cuda.empty_cache()` after every stage and prints GB before -> after; `tts_batch_size=32`. If memory stays high, run stages in subprocesses |
| Feature extraction ~1 clip/s, augmentation ~8 clips/s, GPU 0% | `os.cpu_count()` reports the host's 128 cores; the pod has a ~12-CPU quota; 128 threads oversubscribed it | `available_cpus()` reads the cgroup quota; `limit_threads()` caps numpy/torch/OpenMP; onnxruntime uses <= 8 threads. Benchmark (12-core Mac, livekit's feature models): 3.4 clips/s at 128 threads vs 71 at 8 |
| Notebook shows no output, cell `[*]` | Browser reconnected (refresh, back button, Wi-Fi); output isn't replayed | The run continues on the pod; check with `monitor.py` |
| Code changes have no effect | Kernel still holds the old module | Restart the kernel after `git pull` |
| Uploaded notebook reverted | An open notebook autosaves over the uploaded file | Close the notebook before uploading; on "changed on disk", choose Revert |

## Evaluation (`jarvie/eval/`)

- Scores each clip by sliding the model's 16-embedding window (~1.96 s: each embedding covers
  0.76 s, one every 80 ms) over it; a clip's max score decides detection.
- The featurizer must match livekit's preprocessing exactly: float audio in [-1, 1] into
  livekit's bundled mel/embedding models. An earlier version used openWakeWord's featurizer
  (int16-scale audio), which shifted scores (normal-pace EER 29.4% vs 23.5%).
  `test_featurizer_matches_livekit_wakeword` checks this against livekit's `WakeWordModel`, but it is
  skipped unless `server/models/jarvie_wake.onnx` exists (today it's only in `old/`).
- Normal pace is the primary result. In the older `wakeword_eval.ipynb`, section 10 compares fast, slow, extreme (fast + slow) and
  composite, each against negatives of the same pace (`MATCH_NEGATIVE_PACE`); section 11 breaks
  negatives down by similarity tier.
- With minutes of negative audio, false accepts per hour can't be checked against a 0.1/h budget
  (one false accept = 1/H per hour), so that notebook uses the equal-error-rate (EER) threshold
  until there are >= 10 h of negatives.
- All reported numbers were re-derived with independent code and matched exactly.

## Results log

### 2026-10-12: first model (livekit quick config) on 57 real clips

Trained with livekit defaults except `n_samples=5000`, `steps=30000`; phrases "jarvie, wake up" /
"jarvie, I need some help" / "jarvie, wakie wakie". All clips `desk_loud`. Threshold 0.51 (EER).

| Set | Positives | Negatives | Recall | EER |
|---|---|---|---|---|
| normal (primary) | 17 | 17 | **76.5%** | **23.5%** |
| fast | 5 | 6 | 0% | 18.3% |
| slow | 6 | 6 | 16.7% | 33.3% |
| composite | 28 | 29 | 50.0% | 35.1% |

| Negatives (normal pace) | Clips firing | Worst score |
|---|---|---|
| not similar (6) | 0% | 0.07 |
| similar (8) | 37.5% | 0.88 |
| very similar (3, "jacky") | 33.3% | 0.80 |

Takeaways: everyday speech never triggers it; similar-sounding phrases do; fast/slow speech is
barely detected. Background noise doesn't explain the misses: the clips are clean (~30 dB SNR,
noise floor ~-55 dBFS) and SNR doesn't correlate with score (r = +0.07). Groups are small; treat
differences under ~20 points as noise.

### 2026-10-13: RunPod run A

A40 pod, settings above. Speech synthesis ran at ~41 clips/s (vs ~24 on a Colab T4); 50,500
clips per model (positives, negatives, background; train + test). Augmentation and feature
extraction were throttled by the thread oversubscription above, fixed mid-run; augmentation was
kept and extraction restarted with the fix. The comparison is in the next entry.

### 2026-10-14: A and B vs the old model on the same 57 clips

`jarvie/eval/compare_models.ipynb`. Clips are now padded with 1 s of silence on each side before
scoring, as openWakeWord's `predict_clip` does (training aligns each phrase to the end of its window;
without padding, phrases ending at the very end of a recording had no room to line up).

| Normal-pace EER / threshold | old | A | B |
|---|---|---|---|
| all clips | 23.5% / 0.66 | 35.3% / 0.78 | 32.4% / 0.66 |
| without positives 004-007 | 23.3% / 0.66 | 23.3% / 0.93 | 23.3% / 0.89 |

Recall fast / slow (all clips): old 40% / 17%, A 60% / 33%, B 60% / 33%.
"Similar" negatives firing: old 38%, A and B 63%.

Checks of the evaluation itself: file formats, featurizer parity with livekit, metric
calculations and recording volume (scores barely change at peak 0.9 or half volume) are all fine.
What looks wrong is in the inputs:
- Positives 004-007 score near 0 only on A/B: probably "jarvie, I need some help", which A/B
  weren't trained on (replaced by "jarvie, help me"). To be confirmed by listening.
- Speech runs to the very end of the 3 s recording in about a third of the clips, so some phrases
  are cut off. The old `record.py` (not in the repo) was changed to record 4 s after an audible beep.
- "Similar" negatives 010-013 and "very similar" 016 score 0.9+ on A/B, which forces their
  threshold to ~0.9. Next step: put their wording into `custom_negative_phrases` and retrain.

### 2026-12-26: M1-M4, and livekit-wakeword 2

- On real recordings, the M2-M4 name models fired on roughly half of the negatives, although they scored
  well on synthetic speech. M1 stayed the pick for both 0.3.0 models. Don't rank models on `results.csv` alone.
- A version 2 model for "jarvie wake up" caught 49 of 56 real takes and M1 31, when at most 5% of other
  takes were allowed to fire. Details: [wakeword-v2-handoff.md](../../docs/wakeword-v2-handoff.md).

### 2026-12-27: thresholds for the live listener

`listener_eval.py` on the training-session takes, which this model never trained on. "Woke" is after the
Deepgram check.

| Threshold | Real phrase: model / woke | Other takes: model / woke |
|---|---|---|
| 0.3 | 49/56, 46/56 | 26/388, 0/388 |
| **0.4 (live)** | 49/56, 46/56 | 18/388, 0/388 |
| 0.5 | 47/56, 44/56 | 14/388, 0/388 |
| 0.6 | 45/56, 43/56 | 10/388, 0/388 |
| 0.7 | 41/56, 39/56 | 6/388, 0/388 |
| 0.8 | 30/56, 30/56 | 2/388, 0/388 |

Quiet takes at the desk stay at 12 of 20 from 0.3 to 0.7, so a lower threshold doesn't help them. There were
only 10 minutes of everyday audio, too few to measure false wakes per hour.
