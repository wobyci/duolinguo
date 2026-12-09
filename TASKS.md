# TASKS.md — AceStudioML Korean dub + lip-sync prototype (night runs)

## Context for Claude

We are prototyping a Korean version of scripted live-selling streams for AceStudioML
(Electron + React app, C/D3D11/CUDA engine, Millicast WebRTC output).
This repo is a standalone **GPU sidecar prototype** in Python. It does NOT touch the
AceStudioML app yet. Everything here runs offline on recorded samples first.

Target machine (live): Windows, NVIDIA RTX 4090-class GPU, CUDA, Python 3.11.

### Machines

Night runs happen on more than one dev machine. Each one is an entry in `platforms/machines.json`
(matched by GPU name). The runner runs `python tools/setup_env.py --check` before the first task, stops if
`.venv` is wrong for the GPU, and puts the result line (machine id, GPU, VRAM budget) in your prompt.

| Machine id | GPU | VRAM budget | PyTorch (profile) | Notes |
|---|---|---|---|---|
| `laptop-3060` | RTX 3060 Laptop, 6 GB, sm_86 | 6144 MiB | 2.6.0+cu124 (`cu124`) | First nights, T1–T17. MuseTalk 11.1 fps |
| `laptop-5090` | RTX 5090 Laptop, 24 GB, sm_120 | 20480 MiB | 2.7.1+cu128 (`cu128`) | From 2026-12-09. Blackwell needs cu128. MuseTalk 26.3 fps |

- Python 3.11.9 in `.venv` on every machine; the runner puts `.venv` first on PATH.
- Keep VRAM use under the budget of the machine you are on. Settings that depend on the machine
  (batch size, model size) come from `sidecar.machine.detect()` (`.vram_budget_mib`, `.id`), not from constants
  sized for one GPU. Results must still be correct on the smallest machine (`laptop-3060`, 6 GB), even if slower.
- Every benchmark number in `NIGHT_REPORT.md` names the machine id it was measured on. A threshold that
  passes on one machine and fails on another is reported with both numbers.
- A GPU with no entry still runs with guessed settings (`machine=unknown-...`). Do not add machine entries
  yourself: say in `NIGHT_REPORT.md` that one is needed.

The sample video is portrait 720×1280 @ 25 fps (vertical live-commerce framing). Wherever a task
says 720p or 1280×720, use the sample's native 720×1280.

Pipeline we are proving:

```
sample clip ─► VAD ─► ASR (faster-whisper) ─► script_follower (match to known script line)
                                                    │
script_en.txt ─► script_ko.json (pre-translated) ─► Korean TTS, cloned voice ─► time-stretch
                                                    │
sample clip ─► face track + mouth crop ─► MuseTalk (driven by Korean audio) ─► feathered blend ─► preview mp4
```

## Rules for every run

1. Work only inside this repo, on branch `night/lipsync`. Never push. Never force anything in git.
2. Take the **first** task marked `- [ ]`. Do only that task in a run.
3. A task is done only when its **Check** command passes. Then:
   mark it `- [x]`, append a short entry to `NIGHT_REPORT.md` (what you did, numbers from the check,
   anything surprising), and `git commit` with message `night: T<n> <title>`.
4. Never edit a Check command, its threshold, or a test just to make it pass.
   If a threshold looks unreachable, mark the task `- [!]`, explain why in `NIGHT_REPORT.md` with the
   measured numbers, and move on to the next task.
5. If a task fails its check 3 times, mark it `- [!]` with the reason and move on.
6. If a task needs a file from "Human prep" that is missing, mark it `- [!] BLOCKED: missing <file>` and move on.
7. Never delete or modify anything in `samples/`. Write outputs to `out/`, benchmarks to `bench/`,
   tests to `tests/`, code to `sidecar/`, helper scripts to `tools/`.
8. Pin every dependency version: shared packages in `requirements.txt`; torch, torchaudio and sympy only in
   `platforms/torch-<profile>.txt` (one per PyTorch build). Never `pip install torch` and never
   `pip install -r requirements.txt` on its own: pip would swap in the CPU build. To add a package, pin it in
   `requirements.txt`, then run `python tools/setup_env.py` (installs for this machine) and check its last line
   says `env=OK`. Keep model weights in `models/` (git-ignored).
9. For every model you download, record its name, version/commit and **licence** in
   `NIGHT_REPORT.md` under "Licences". Flag any licence that forbids commercial use.
10. Prefer GPU (CUDA, fp16) everywhere. Every benchmark prints the GPU name from `nvidia-smi`.

## Human prep (done by Jun before the first night, not by Claude)

- `samples/host_10min.mp4` — 10 min of one broadcaster, front-facing, real studio lighting, selling a product
- `samples/script_en.txt` — the selling script, one spoken line per line of text
- `samples/voice_ref_30s.wav` — 30 s clean speech of the same broadcaster (for voice cloning)
- Python 3.11, NVIDIA driver, ffmpeg on PATH, git branch `night/lipsync` created
- Per machine: an entry in `platforms/machines.json`, then `py -3.11 tools/setup_env.py` (creates `.venv`, installs
  the PyTorch build for its GPU plus `requirements.txt`, ends with `env=OK`), then `python tools/setup_cosyvoice.py`
  and `python tools/setup_musetalk.py`. The PyTorch wheels bring their own CUDA libraries; no CUDA toolkit needed.

---

## Phase A — Sidecar foundation

- [x] **T1 Repo skeleton**
  Create `sidecar/` package, `tests/`, `bench/`, `tools/`, `out/`, `models/`, `.gitignore`
  (ignore `out/`, `models/`, `logs/`, `__pycache__/`), `requirements.txt` with pinned versions,
  and `tests/test_smoke.py` that imports `sidecar` and checks `torch.cuda.is_available()`.
  Check: `pytest -q tests/test_smoke.py`

- [x] **T2 Sidecar health server**
  `sidecar/server.py`: asyncio WebSocket server on `127.0.0.1:8765`.
  Message `{"cmd":"health"}` returns `{"ok":true,"gpu":<name>,"cuda":<version>,"models":[...]}`.
  `tools/check_health.py` starts the server, sends health, prints the reply, exits 0 only if `ok` and `gpu` are set.
  Check: `python tools/check_health.py`

## Phase B — Korean voice path (Phase 1 on the whiteboard)

- [x] **T3 Audio extraction + VAD**
  `sidecar/audio.py`: extract 16 kHz mono wav from a video with ffmpeg; segment speech with Silero VAD.
  Save segments to `out/vad_segments.json` as `[{start, end}]` in seconds.
  `tests/test_vad.py`: runs on `samples/host_10min.mp4`; asserts ≥ 20 segments, all inside the clip duration,
  none overlapping, total speech ≥ 40 % of the clip.
  Check: `pytest -q tests/test_vad.py`

- [x] **T4 ASR benchmark (faster-whisper, CUDA fp16)**
  `sidecar/asr.py`: transcribe VAD segments with faster-whisper (try `large-v3`, fall back to `medium`
  if too slow), English, word timestamps. Save `out/transcript.json`.
  `bench/asr_bench.py`: prints model, GPU, real-time factor (processing time / audio time).
  Check: `python bench/asr_bench.py` prints `RTF=` value ≤ 0.30 and `out/transcript.json` exists

- [x] **T5 Script follower**
  `sidecar/script_follower.py`: given rolling ASR text, return `{line_id, confidence, start, end}`
  by fuzzy-matching against `samples/script_en.txt` (rapidfuzz). Must handle skipped lines,
  repeated lines, and ad-libs (confidence below threshold → `line_id: null`).
  `tests/test_script_follower.py`: build synthetic transcripts from the script with 10 % word drops,
  10 % word substitutions, 2 inserted ad-lib sentences and 2 skipped lines; assert line accuracy ≥ 95 %
  and ad-libs return `null` in ≥ 90 % of cases.
  Also write `out/follower_real.json` from the real transcript for human review (not part of the check).
  Check: `pytest -q tests/test_script_follower.py`

- [x] **T6 Korean script (draft for human review)**
  Translate `samples/script_en.txt` into `out/script_ko.json`:
  `[{line_id, en, ko, needs_review: true}]`. Natural spoken Korean for live commerce (해요체),
  keep product names, numbers and prices exactly. Note in `NIGHT_REPORT.md` that Jun must review it.
  `tests/test_script_ko.py`: every line of the English script has exactly one entry, `ko` non-empty,
  every number in `en` also appears in `ko`.
  Check: `pytest -q tests/test_script_ko.py`

- [x] **T7 Korean TTS with voice clone**
  Install CosyVoice 2 (zero-shot clone from `samples/voice_ref_30s.wav`). Generate one wav per line of
  `out/script_ko.json` into `out/tts_ko/<line_id>.wav` (24 kHz or 16 kHz, mono).
  `bench/tts_bench.py`: prints GPU, total lines, failures, average RTF.
  Check: `python bench/tts_bench.py` prints `failures=0` and RTF ≤ 0.5

- [x] **T8 Time-stretch to fit**
  `sidecar/stretch.py`: stretch a wav to a target duration without pitch change (pyrubberband or
  librosa phase vocoder), ratio clamped to 0.80–1.25; outside that range return the clamped result
  and a flag.
  `tests/test_stretch.py`: on 3 generated TTS files, target ±15 % → output duration within 2 % of target,
  pitch (median F0) within 3 % of input; out-of-range target sets the flag.
  Check: `pytest -q tests/test_stretch.py`

- [x] **T9 Offline dub preview (voice only)**
  `tools/render_dub_preview.py`: run follower on `out/transcript.json`, place each matched Korean line at
  the English line's start time, stretched to the English line's duration, duck the original audio to
  -20 dB, mux with the original video into `out/dub_preview.mp4`. Unmatched (ad-lib) parts keep the
  original English audio.
  Check: `python tools/render_dub_preview.py` exits 0, and `ffprobe` shows audio and video durations
  within 1 s of each other (script prints both)

## Phase C — Lip sync (Phase 2 on the whiteboard)

- [x] **T10 Face tracking + mouth crop**
  `sidecar/face_track.py`: detect face per frame (InsightFace or MediaPipe, GPU if available),
  smooth the box over time (One-Euro or EMA), output a stable square crop around the lower face.
  `bench/face_track_bench.py` on the first 2 min of `samples/host_10min.mp4` at 720p prints:
  detection rate, crop-centre jitter (mean px frame-to-frame), fps.
  Check: detection rate ≥ 95 %, jitter ≤ 3 px, fps ≥ 60 (all printed by the bench)

- [!] **T11 MuseTalk setup + speed benchmark** (11.1 fps on the RTX 3060 Laptop, needs 25; see NIGHT_REPORT.md)
  Install MuseTalk and weights into `models/`. Run it on crops from T10, driven by one Korean line from
  `out/tts_ko/`. Save `out/musetalk_sample.mp4` (crop only).
  `bench/musetalk_fps.py`: prints GPU, crop size, batch size, fps, VRAM peak. Try fp16 and a few batch
  sizes; report the best.
  Check: `python bench/musetalk_fps.py` prints fps ≥ 25 at 256×256 crop

- [x] **T12 Feathered blend back into the frame**
  `sidecar/blend.py`: paste the generated mouth region back into the full frame with a feathered mask
  (lower-face only, soft edges, colour-match to the surrounding skin), done in torch on the GPU.
  `tests/test_blend.py`: on 10 frames, pixels outside the mask are unchanged (max diff ≤ 1), no hard
  edge at the mask border (gradient check), and `bench` prints fps ≥ 150 at 1280×720.
  Check: `pytest -q tests/test_blend.py`

- [x] **T13 End-to-end offline preview (voice + lips)**
  `tools/render_lipsync_preview.py`: first 2 min of the sample clip → face track → MuseTalk driven by the
  dub track from T9 → blend → `out/lipsync_preview.mp4` with the Korean audio.
  Print overall fps of the whole video pipeline and per-stage ms/frame.
  Check: script exits 0, output frame count equals source frame count for those 2 min, and it prints
  per-stage timings

## Phase D — Wrap-up for the morning

- [x] **T14 Night summary**
  Rewrite the top of `NIGHT_REPORT.md` as a 10-line summary for Jun: what works, measured fps/RTF per
  stage, what is blocked and why, licence concerns, and the 3 most useful next tasks. Add those 3 as new
  `- [ ]` tasks at the end of this file, each with a Check command.
  Check: `NIGHT_REPORT.md` starts with a section titled `## Summary`

## Phase E — Next steps (added by T14)

- [x] **T15 Faster script follower for live use**
  Make `sidecar/script_follower.py` decide each line sooner and reject the two product-related ad-libs that
  matched by mistake in T5 ("it's really good coffee grinder" → line 4, "deserve it... Okay, thank you so
  much" → line 55; copy the exact ASR text from `out/follower_real.json`).
  `bench/follower_latency.py`: feed the words of `out/transcript.json` one at a time in time order, using no
  later words, and print `median_delay=` and `p90_delay=` (seconds from the end of the line's last word to
  the decision, ASR time not included), `lines=` (distinct script lines matched) and `false_adlib=` (how
  many of those two ad-libs still match a line). Add both ad-libs to `tests/test_script_follower.py` as new
  cases without changing the existing ones.
  Check: `python bench/follower_latency.py` prints `median_delay` ≤ 2.0, `lines` ≥ 68 and `false_adlib=0`,
  and `pytest -q tests/test_script_follower.py` passes

- [x] **T16 Korean lines that fit the English timing**
  Reword the Korean lines that fall outside the 0.80–1.25 stretch range (same meaning, 해요체, same numbers,
  prices and product names). Start from `out/script_ko.json`, including any human review edits, and never
  overwrite it: write `out/script_ko_fit.json` (changed lines keep `needs_review: true`) and the audio to
  `out/tts_ko_fit/`. Keep the new wording in a committed file under `tools/`.
  `bench/fit_bench.py`: using the same placement logic as `tools/render_dub_preview.py`, print
  `placements=`, `out_of_range=` and `late_over_0.5s=` (T9 baseline: 92, 36, 7). `tests/test_script_ko_fit.py`
  applies the checks of `tests/test_script_ko.py` to the new file.
  Check: `python bench/fit_bench.py` prints `out_of_range` ≤ 18 and `late_over_0.5s` ≤ 2, and
  `pytest -q tests/test_script_ko_fit.py` passes

- [x] **T17 Keep the camera picture when the mouth is covered**
  Detect frames where a hand or object covers the mouth and use the camera frame there (no flicker at the
  switch), in `sidecar/occlusion.py`, used by `tools/render_lipsync_preview.py`.
  First, before writing the detector, label frame ranges of the first 2 min by looking at the frames
  (`covered` and `clear`, at least 50 frames each, including 0:21–0:23) into `tests/occlusion_labels.json`
  and commit it unchanged afterwards. Record the licence of any new model; no telemetry (see T10).
  `tests/test_occlusion.py`: ≥ 95 % of `covered` frames are flagged, ≤ 5 % of `clear` frames are flagged,
  and the detector averages ≤ 10 ms per frame.
  Check: `pytest -q tests/test_occlusion.py`

## Phase F — First nights on `laptop-5090` (added 2026-12-09)

These tasks were written for `laptop-5090`; T18 and T22 measure speed there. Code must still run correctly on
`laptop-3060` (6 GB). Speed numbers measured while someone also uses the machine are noisier: if a speed check
misses by a small margin, run it again before counting it as a failure.

- [x] **T18 MuseTalk speed on laptop-5090**
  T11 stays `[!]` (it failed on `laptop-3060`); do not change its mark. Make the batch sizes in
  `bench/musetalk_fps.py` and `tools/render_lipsync_preview.py` come from the machine's VRAM budget
  (`sidecar.machine.detect().vram_budget_mib`) instead of constants sized for 6 GB, keeping today's values when the
  budget is 6144 MiB. Same model as T11: MuseTalk 1.5 as published, full VAE, fp16, 256×256 crop. Report the
  per-stage ms and which batch size won, and how much headroom is left under 40 ms per frame.
  Check: `python bench/musetalk_fps.py` run 3 times prints `fps` ≥ 25 at 256×256 in at least 2 of the 3 runs,
  and `pytest -q tests/test_lipsync.py` passes

- [x] **T19 Dub preview with the new follower and the fitted Korean lines**
  `tools/render_dub_preview.py` still reads `out/tts_ko/` and has no AI label. Make it use `out/tts_ko_fit/` by
  default (`--audio-dir out/tts_ko` gives the old one) and burn the same "AI-generated" label as
  `tools/render_lipsync_preview.py` into `out/dub_preview.mp4` (re-encode with NVENC; keep 25 fps and the frame
  count). Print `audio_dir=`, `out_of_range=`, `late_over_0.5s=` (same counting as `bench/fit_bench.py`) and
  `adlib_dubbed=` (placements whose English span overlaps `ADLIB_SPANS` in `bench/follower_latency.py`).
  Check: `python tools/render_dub_preview.py` exits 0 and prints `audio_dir=out/tts_ko_fit`, `out_of_range` ≤ 18,
  `late_over_0.5s` ≤ 2 and `adlib_dubbed=0`

- [!] **T20 Lip-sync preview with the covered-mouth switch** (covered_0:21-0:23=22 on laptop-5090, needs 40; T17's own labels mark 16 of those 50 frames `clear`; see NIGHT_REPORT.md)
  Re-render `out/lipsync_preview.mp4` with `python tools/render_lipsync_preview.py`, now that it has the T17
  occlusion switch and T19's dub track. Make it print `covered_frames=` (frames where the camera picture was kept
  because of a hand or object) and `covered_0:21-0:23=` (of the 50 frames from 0:21.00 to 0:23.00). Save
  `out/lipsync_hands_t20.jpg` laid out like `out/lipsync_hands.jpg` (camera above, preview below, around 0:22).
  Check: the script exits 0, prints `source_frames=3000 output_frames=3000`, per-stage timings, and
  `covered_0:21-0:23` ≥ 40

- [x] **T21 Live ASR input for the script follower**
  T15 made the follower decide in time, but assumed each word arrives the moment it is spoken. Add
  `sidecar/live_asr.py`: audio arrives in 0.5 s chunks; faster-whisper on a rolling window with a word-agreement
  rule (a word is final once two passes agree on it), feeding `ScriptFollower` live mode word by word.
  `bench/live_asr.py` runs `out/audio_16k.wav` on a simulated clock: a chunk exists at its end time, and a
  decision happens at max(chunk arrival, end of the previous pass) + that pass's measured compute time, so ASR time
  is included and the bench does not need to run in real time. Print `median_delay=` and `p90_delay=` (seconds
  from a line's end in `out/follower_real.json` to its decision), `lines=`, `false_adlib=` (same two ad-libs as
  T15), `rtf=` (compute time / audio time) and the model name. Must also fit in 6 GB.
  Check: `python bench/live_asr.py` prints `median_delay` ≤ 2.0, `lines` ≥ 65, `false_adlib=0` and `rtf` ≤ 0.5

- [ ] **T22 Whole lip-sync pipeline at live speed on laptop-5090**
  T13 measured 6.6 fps on `laptop-3060` (face track 33.8 ms in the pipeline against 8 ms on its own; MuseTalk
  86.9 ms). Make `tools/render_lipsync_preview.py` faster without changing models or quality: run decode, face
  track and occlusion on CPU threads while the GPU runs MuseTalk, find why face tracking is slower in the pipeline,
  and use the T18 batch size. Same models and settings as T20 (MuseTalk 1.5 published, full VAE, 256×256 crop).
  Save the T20 render first as `out/lipsync_preview_t20.mp4` and compare against it.
  Check: `python tools/render_lipsync_preview.py` prints `pipeline_fps` ≥ 25 and `source_frames=3000
  output_frames=3000`, and frames at 0:10, 0:30, 1:00 and 1:30 differ from `out/lipsync_preview_t20.mp4` by
  PSNR ≥ 35 dB (print `psnr_vs_t20=` with the lowest of the four)
