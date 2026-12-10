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
   A tag such as `model=sonnet effort=high` on a task's line tells the runner which model runs it.
   It is Jun's choice: never add, change or remove one.
3. A task is done only when its **Check** command passes. Then:
   mark it `- [x]`, append a short entry to `NIGHT_REPORT.md` (what you did, numbers from the check,
   anything surprising), and `git commit` with message `night: T<n> <title>`,
   with no `Co-Authored-By` trailer.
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

- [x] **T20 Lip-sync preview with the covered-mouth switch** `model=sonnet effort=high` (check changed 2026-12-09 by Jun: the first check
  asked for 40 covered frames in 0:21–0:23, but T17's own labels mark only 19 of those 50 frames `covered`)
  Re-render `out/lipsync_preview.mp4` with `python tools/render_lipsync_preview.py` (T17 occlusion switch, T19's
  dub track, T22's threaded pipeline). It already prints `covered_frames=` and `covered_0:21-0:23=` and saves
  `out/lipsync_hands_t20.jpg`; keep those. Score the switch against the labels in `tests/occlusion_labels.json`
  (do not change that file): print `labelled_covered_kept=` (share of frames labelled `covered` that show the
  camera picture, fully or in a fade) and `labelled_clear_kept=` (share of frames labelled `clear` that show the
  camera picture fully). Frames in no labelled range are not scored.
  Check: the script exits 0, prints `source_frames=3000 output_frames=3000`, per-stage timings,
  `labelled_covered_kept` ≥ 0.95 and `labelled_clear_kept` ≤ 0.05 (the same limits as T17's detector test)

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

- [x] **T22 Whole lip-sync pipeline at live speed on laptop-5090**
  T13 measured 6.6 fps on `laptop-3060` (face track 33.8 ms in the pipeline against 8 ms on its own; MuseTalk
  86.9 ms). Make `tools/render_lipsync_preview.py` faster without changing models or quality: run decode, face
  track and occlusion on CPU threads while the GPU runs MuseTalk, find why face tracking is slower in the pipeline,
  and use the T18 batch size. Same models and settings as T20 (MuseTalk 1.5 published, full VAE, 256×256 crop).
  Save the T20 render first as `out/lipsync_preview_t20.mp4` and compare against it.
  Check: `python tools/render_lipsync_preview.py` prints `pipeline_fps` ≥ 25 and `source_frames=3000
  output_frames=3000`, and frames at 0:10, 0:30, 1:00 and 1:30 differ from `out/lipsync_preview_t20.mp4` by
  PSNR ≥ 35 dB (print `psnr_vs_t20=` with the lowest of the four)

## Phase G — Mandarin Chinese (added 2026-12-09)

Same pipeline, second target language: Mandarin in Simplified Chinese (`zh`), in the broadcaster's cloned voice.
Jun's decisions: Simplified characters; prices stay in pounds as in the English script (英镑, same numbers, no
conversion). The Korean outputs and their numbers must not change in any of these tasks: Korean stays the default
language, and every Korean file name stays as it is. No new models: CosyVoice 2 (already installed) speaks
Mandarin, and MuseTalk is driven by audio, not language. Viewers in mainland China fall under China's own rules for
labelling AI-generated content: note this in `NIGHT_REPORT.md`, do not research or decide it.

- [x] **T23 Language setting for the dub pipeline** `model=opus effort=high`
  Make the language a setting (`--lang ko|zh`, default `ko`) in `bench/tts_bench.py`, `tools/check_tts.py`,
  `bench/fit_bench.py`, `tools/render_dub_preview.py` and `tools/render_lipsync_preview.py`. Paths: `ko` keeps
  every current name; `zh` uses `out/script_zh.json`, `out/script_zh_fit.json`, `out/tts_zh/`, `out/tts_zh_fit/`,
  `out/dub_voice_zh.wav`, `out/dub_mix_zh.wav`, `out/dub_placements_zh.json`, `out/dub_preview_zh.mp4` and
  `out/lipsync_preview_zh.mp4`. Move what is Korean-only in `sidecar/tts.py` (the instruction, `spoken_form`,
  syllable counting, the speaking-rate limits) behind a per-language interface, and add the Mandarin side:
  `spoken_form` reads numbers and prices in Chinese (`39.99英镑` → 三十九点九九英镑, `2年` → 两年, `100单` →
  一百单), and syllables are counted as Chinese characters. Put the Mandarin cases in `tests/test_tts_text.py`
  as new tests; do not change the existing ones.
  Check: `pytest -q` passes, `python bench/fit_bench.py` still prints `placements=90`, `out_of_range=4`,
  `late_over_0.5s=2`, and `python bench/fit_bench.py --lang ko` prints the same

- [x] **T24 Mandarin script (draft for human review)** `model=opus effort=high`
  Translate `samples/script_en.txt` into `out/script_zh.json`: `[{line_id, en, zh, needs_review: true}]`. Natural
  spoken Mandarin for a live-selling stream (直播带货 tone: warm and lively, not formal), Simplified characters only.
  Keep "BrewMate" in Latin letters, keep every number as digits, prices in pounds (`39.99英镑`). Keep the wording in
  a committed file `tools/make_script_zh.py`, as `tools/make_script_ko.py` does. Note in `NIGHT_REPORT.md` that Jun
  must review it, listing the lines with prices, promises (shipping, warranty, refund) and anything changed in meaning.
  `tests/test_script_zh.py`: every English line has exactly one entry; `zh` contains Chinese characters; every number
  in `en` is in `zh`; every price in pounds in `en` appears as `<number>英镑`; `BrewMate` is kept wherever `en` has it;
  no Traditional-only characters (every Chinese character encodes in GB2312).
  Check: `pytest -q tests/test_script_zh.py`

- [x] **T25 Mandarin TTS with the cloned voice** `model=opus effort=high`
  Generate `out/tts_zh/<line_id>.wav` from `out/script_zh.json` with CosyVoice 2 and the same voice prompt as
  Korean. Choose the CosyVoice mode (instruct with a Mandarin instruction, or cross-lingual) by trying both on the
  10 hardest lines. Nobody can listen during the run, so compare Whisper's reading and the speaking rate, and report
  the numbers for both modes.
  `tools/check_tts.py --lang zh` transcribes each line with faster-whisper (`zh`) and scores the character error
  rate against `spoken_form` of the line.
  Check: `python bench/tts_bench.py --lang zh` prints `failures=0` and RTF ≤ 0.5, and
  `python tools/check_tts.py --lang zh` prints a mean character error rate ≤ 0.10 with no line over 0.30

- [x] **T26 Mandarin lines that fit the English timing** `model=opus effort=xhigh`
  Like T16, for Mandarin. First measure with `python bench/fit_bench.py --lang zh` on `out/tts_zh/`. Mandarin is
  often shorter than English, so expect lines that are too short as well as too long: reword (same meaning, same
  numbers, prices and product name; fuller phrasing for short lines) into `out/script_zh_fit.json` (changed lines keep
  `needs_review: true`) and `out/tts_zh_fit/`, never overwriting `out/script_zh.json`. Keep the new wording in
  `tools/make_script_zh_fit.py`. `tests/test_script_zh_fit.py` applies the checks of `tests/test_script_zh.py` to
  the new file. Report the T26 starting numbers next to the result.
  Check: `python bench/fit_bench.py --lang zh` prints `out_of_range` ≤ 18 and `late_over_0.5s` ≤ 2,
  `pytest -q tests/test_script_zh_fit.py` passes, and `python tools/check_tts.py --lang zh --fit` prints a mean
  character error rate ≤ 0.10 with no line over 0.30

- [x] **T27 Mandarin dub and lip-sync previews** `model=sonnet effort=high`
  `python tools/render_dub_preview.py --lang zh` → `out/dub_preview_zh.mp4` (full clip, `out/tts_zh_fit/`, the same
  "AI-generated" label), then `python tools/render_lipsync_preview.py --lang zh` → `out/lipsync_preview_zh.mp4`
  (first 2 min, same covered-mouth switch). Do not re-render or overwrite the Korean previews. Save
  `out/lipsync_zh_sheet.jpg`: 6 frames where Mandarin is spoken, camera above, preview below. Report pipeline fps
  next to the Korean T22 number, and anything about the mouth shapes that differs from Korean.
  Check: `python tools/render_dub_preview.py --lang zh` exits 0 and prints `audio_dir=out/tts_zh_fit`,
  `adlib_dubbed=0`; `python tools/render_lipsync_preview.py --lang zh` exits 0 and prints
  `source_frames=3000 output_frames=3000`; the SHA-256 of `out/dub_preview.mp4` and `out/lipsync_preview.mp4` is the
  same before and after this task

## Phase H — Sharper mouth when the broadcaster leans in (added 2026-12-10)

Jun watched the previews: the voices are fine, but the mouth is blurry and smeared when the broadcaster leans
towards the camera. Measured on the Korean preview, first 2 min, generated frames only (mouth sharpness = Laplacian
variance of the mouth area in the preview divided by the same area in the camera picture): 0.29 for faces 316–400 px
across, 0.21 for 400–427 px, 0.15 for 427–585 px (correlation with face size −0.41). Cause: MuseTalk always
generates at 256×256, and the crop is up to 678 px in the frame, so the generated mouth is enlarged up to 2.65×.
Tracking is not the cause (crop size within 1 % of the face at the median, about 1 frame behind). The generated
mouth also loses stubble and skin detail at every size (T11). Lip timing has not been judged yet.
Keep everything else as it is: models, the covered-mouth switch, the label, the dub tracks, the 25 fps target.

- [x] **T28 Lip-sync quality bench** `model=opus effort=high`
  `bench/lipsync_quality.py --lang ko|zh` (default `ko`) compares a lip-sync preview (`--video`, default the
  language's `out/lipsync_preview*.mp4`) with `samples/host_10min.mp4` over the first 2 min. Score every 5th frame
  where the generated mouth is shown (skip frames on the camera picture). Mouth area: from the YuNet mouth corners,
  1.8× the corner distance wide and 1.3× high, centred on the mouth. Print `sharpness_far=`, `sharpness_mid=`,
  `sharpness_near=` (fixed face-size bins: crop side < 400 px, 400–460 px, > 460 px) and `sharpness_all=` (medians of
  the ratio above), `frames_scored=`, and a lip-sync score: LSE-C and LSE-D from SyncNet (the usual evaluation
  model; record its licence; an evaluation tool may be used even if its licence is not commercial, but flag it).
  Also print `seam=`: how visible the edge of the pasted patch is (mean gradient jump across the mask outline
  compared with the same ring in the camera picture; 1.0 = no visible edge). Save `out/lipsync_quality_<lang>.jpg`:
  the 3 smallest-face and 3 largest-face scored frames, camera above, preview below.
  `tests/test_lipsync_quality.py`: a blurred copy of camera frames scores lower than the frames themselves, and
  the camera picture scored against itself gives 1.0.
  Check: `python bench/lipsync_quality.py` and `python bench/lipsync_quality.py --lang zh` both exit 0 and print
  all values, the Korean run gives `sharpness_near` < `sharpness_far` (the bench sees the problem), and
  `pytest -q tests/test_lipsync_quality.py` passes

- [x] **T29 Paste only the moving mouth, and sharpen it by how much it is enlarged** `model=opus effort=xhigh`
  First copy `out/lipsync_preview.mp4` to `out/lipsync_preview_before_t29.mp4` and `out/lipsync_preview_zh.mp4` to
  `out/lipsync_preview_zh_before_t29.mp4`, and run T28's bench on them (the baseline). In `sidecar/blend.py`, take
  less from the generated crop: the lips and inner mouth, and as much of the chin and cheeks as the jaw movement
  needs, so that skin, stubble and the chin come from the camera picture. Use per-frame landmarks (the camera's
  and, if useful, the generated crop's) rather than a fixed outline, and keep the colour match. Then sharpen the
  generated part by an amount that grows with the enlargement factor (crop side / 256). Render both languages with
  `tools/render_lipsync_preview.py` (`--lang ko` and `--lang zh`); the other outputs of the render stay the same.
  Report the baseline and new bench numbers side by side, and save before/after sheets for leaning-in frames.
  Check, for both `ko` and `zh`: `python bench/lipsync_quality.py` on the new preview prints `sharpness_near` ≥ 0.30
  and `sharpness_all` ≥ 0.35, `seam` ≤ 1.5, LSE-C no more than 0.3 below and LSE-D no more than 0.3 above the
  baseline; the render prints `source_frames=3000 output_frames=3000` and `pipeline_fps` ≥ 25 (laptop-5090);
  `pytest -q` passes

- [x] **T30 Mouth restoration experiment** `model=opus effort=high`
  Try at least two ways to give the generated mouth more detail on top of T29, for example a fast face-restoration
  or super-resolution model on the mouth crop, or MuseTalk at a larger crop if the model allows it. Because the GPU
  has almost no time left, a candidate may use the smaller VAE (TAESD, `--vae tiny`, already recorded under
  Licences) to make room; say so in the results. Only models whose licence allows commercial use may be adopted
  (CodeFormer, for example, is non-commercial: it can be measured, not adopted); record every licence.
  `bench/mouth_restore.py` renders the first 2 min per candidate to `out/restore_<name>_ko.mp4` and prints one line
  per candidate: `name=`, `sharpness_near=`, `sharpness_all=`, LSE-C, LSE-D, `seam=`, `pipeline_fps=`, `licence=`;
  then `adopted=<name>` or `adopted=none`. Adopt a candidate only if it raises `sharpness_near` by ≥ 20 % over T29,
  keeps LSE-C/LSE-D within 0.3 of T29 and `pipeline_fps` ≥ 25 on laptop-5090; then make it the default in
  `tools/render_lipsync_preview.py` and re-render both languages. Save a sheet comparing T29 and every candidate on
  the same leaning-in frames.
  Check: `python bench/mouth_restore.py` exits 0 and prints a line for at least 2 candidates and an `adopted=` line;
  if a candidate was adopted, `python bench/lipsync_quality.py` and `--lang zh` on the new previews meet that
  candidate's numbers, and `pytest -q` passes

## Phase I — Other lip-sync models, compared with sync-3 (added 2026-12-10)

Jun ran two 15 s clips through Sync's commercial sync-3 (cloud, offline only). Compared on the same frames
(0:34–0:49, frames 850–1224) with the same dub audio, sync-3 looks far more real than MuseTalk T29 and scores
LSE-C 4.80 / 4.09 (Korean / Mandarin) against MuseTalk's 2.72 / 2.44 (camera with English audio: 5.40). Our sharpness
score rated MuseTalk higher, so it does not measure realism: use LSE-C/LSE-D and the sheets, and never adopt a model
on sharpness alone. NVIDIA LipSync access was refused, so these tasks try open models that run locally.
Test inputs (git-ignored, do not change): `out/sync3_inputs/` holds three 15 s clips cut from `samples/host_10min.mp4`
(H.264, 720×1280, 25 fps, no audio: `*_video.mp4`) with the dub voice only (`*_audio.wav`): `1_ko_lean_0m34s` (frames
850–1224, Korean), `2_zh_lean_0m34s` (same frames, Mandarin), `3_ko_hand_0m15s` (frames 375–749, Korean, hand over the
mouth at 0:21–0:23). sync-3 outputs: `out/sync3_outputs/translate-dub-01.mp4` (clip 1), `translate-dub-02.mp4` (clip 2);
clip 3 may be added later as `translate-dub-03.mp4`. These tasks do not change the MuseTalk pipeline or its previews.

- [ ] **T31 ComplexSync on the three test clips, with a clip comparison bench** `model=opus effort=high`
  First add `bench/compare_clips.py`: for one clip, score every method's 375-frame output against the camera frames on
  the same frames: LSE-C, LSE-D and offset with the clip's dub audio (T28's SyncNet code), the same for the camera
  frames (lips that do not match the audio), mouth sharpness by face size (T28), and how much the upper face and
  the rest of the frame change. Methods: MuseTalk T29 (the matching frames of `out/lipsync_preview.mp4` /
  `out/lipsync_preview_zh.mp4`; for clip 3 the Korean one), sync-3 where its file exists, plus any
  `out/compare/<method>/<clip>.mp4`. Check frame alignment first (best offset of the upper frame must be 0, else
  stop). Print one row per method and save `out/compare/sheet_<clip>.jpg`: camera, then each method, on the 4
  largest-face frames and the 2 frames where the method changes the mouth most. `tests/test_compare_clips.py` with
  synthetic clips (no GPU). Then install ComplexSync (https://github.com/Playmate111/ComplexSync, pinned commit;
  weights `stage1.pt` and `stage3.pt` from ModelScope `alkdjfklaj/ComplexSync`, pinned; its own dependencies in
  `requirements.txt` if needed, through `tools/setup_env.py`; code under `third_party/`, weights under `models/`).
  Record every licence; the weights licence is not stated on the repo: flag it. Run the 1-step model (`stage3`, the
  real-time one) on all three clips into `out/compare/complexsync_1step/`, and the 12-step model (`stage1`) into
  `out/compare/complexsync_12step/`. Measure fps (frames per second of generation, model load excluded, warm),
  VRAM peak and time to first frame on laptop-5090. Report anything it needs that does not fit live use (whole-clip
  passes, non-causal smoothing, face parsing on CPU) and how it handles the hand in clip 3.
  Check: `python bench/compare_clips.py --clip 1_ko_lean_0m34s`, `--clip 2_zh_lean_0m34s` and `--clip 3_ko_hand_0m15s`
  each exit 0 and print rows for MuseTalk T29 and both ComplexSync models (and sync-3 for clips 1 and 2) with
  LSE-C and LSE-D; each ComplexSync output has 375 frames; `pytest -q` passes

- [ ] **T32 LatentSync 1.6 on the three test clips (offline quality reference)** `model=opus effort=high`
  Install LatentSync 1.6 (https://github.com/bytedance/LatentSync, pinned commit; weights pinned on Hugging Face;
  record the code and weights licences, flagging anything non-commercial). It is a diffusion model (about 6 fps on a
  4090-class GPU), so it is not for live use: it shows where the best open model stands between MuseTalk and sync-3.
  Run it on the three clips into `out/compare/latentsync16/<clip>.mp4` (375 frames each) with its default settings,
  and once more on clip 1 with more inference steps if the default is fewer than 20. Measure fps and VRAM peak on
  laptop-5090 (stay under the 20480 MiB budget; say if it needs more). 
  Check: `python bench/compare_clips.py` for all three clips exits 0 and prints a `latentsync16` row with LSE-C and
  LSE-D next to the T31 rows; each output has 375 frames; `pytest -q` passes. In `NIGHT_REPORT.md`, end with one table
  across all clips and methods (LSE-C, LSE-D, offset, fps on laptop-5090, live-capable yes/no, licence).
