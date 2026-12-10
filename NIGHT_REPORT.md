## Summary

1. **Works offline (RTX 3060 Laptop, 6 GB):** English audio → script match → cloned Korean voice → lip-synced video. All 71 tests pass.
2. **Watch first:** `out/dub_preview.mp4` and `out/lipsync_preview.mp4`. Nobody has listened or watched with sound, so quality is unjudged.
3. **Review first:** `out/script_ko.json` is Claude's draft (check prices, product name, shipping and refund promises).
4. **Voice speed:** ASR RTF 0.197 (`medium`); TTS RTF 0.472 (limit 0.5); stretch 65 ms/line (CPU); script match 69/70 real lines (read through, not scored).
5. **Video speed:** face track 100.8 fps; blend 461 fps; MuseTalk 11.1 fps; whole pipeline **6.6 fps** (live needs 25).
6. **Blocked:** T11 only. Published MuseTalk misses 25 fps here; a 4090 was not measured. A smaller VAE gives 51.1 fps but softer: your call.
7. **Not ready for viewers:** hands over the mouth are smeared, the mouth is soft, and 2 ad-libs play a wrong Korean line.
8. **Not ready for live:** a line is matched a median 4.5 s after it ends (target 1-2 s); 36 of 92 dubbed lines do not fit the stretch range.
9. **Licences:** clear MuseTalk (HDTF training data) and CosyVoice ("academic purposes only" note) before commercial use. Also need written consent and a checked AI label.
10. **Next:** T15 faster script follower, T16 Korean lines that fit the timing, T17 keep the camera picture when the mouth is covered (end of `TASKS.md`).

# Night report

## T1 Repo skeleton: done (2026-12-08)

- Added the `sidecar/` package, `tests/test_smoke.py`, `bench/`, `tools/`, `pytest.ini` and `requirements.txt`
  (all installed packages pinned; torch/torchaudio come from the cu124 index). `out/` and `models/` exist
  locally and are git-ignored. The existing `.gitignore` already covered the required entries.
- `pytest.ini` sets `pythonpath = .` so tests can import `sidecar` without installing it.
- Check `pytest -q tests/test_smoke.py`: 2 passed in 1.76 s (includes `torch.cuda.is_available()`).
- Note: a direct `nvidia-smi` call from the headless session was refused (needs approval). T1 does not need it,
  but later benchmarks must print the GPU name from `nvidia-smi`.

## T2 Sidecar health server: done (2026-12-08)

- Added `sidecar/server.py` (WebSocket on `127.0.0.1:8765`, run with `python -m sidecar.server`) and
  `tools/check_health.py`. Pinned `websockets==15.0.1`. Bad requests get `{"ok":false,"error":...}`;
  the check only exercises `health`, not these error replies.
- Check `python tools/check_health.py`: exit 0, reply
  `{"ok": true, "gpu": "NVIDIA GeForce RTX 3060 Laptop GPU", "cuda": "12.4", "models": []}`.
- The GPU name comes from `torch.cuda.get_device_name`, not `nvidia-smi`. `models` is empty until one is loaded.
- Before AceStudioML integration: the server does not check the `Origin` header or any token, so a web page
  open in a browser on this machine could also connect. Decide what the Electron client sends, then restrict it.

## T3 Audio extraction + VAD: done (2026-12-08)

- Added `sidecar/audio.py` (ffmpeg to 16 kHz mono, then Silero VAD) and `tests/test_vad.py`. Pinned
  `silero-vad==6.3`. Outputs: `out/vad_segments.json` and `out/audio_16k.wav`.
- Check `pytest -q tests/test_vad.py`: 4 passed in 8.92 s.
- On the 598.8 s sample: 153 segments, 464.8 s of speech (77.6 %), segment length min 0.32 / median 2.72 /
  max 11.36 s. Settings: a 300 ms pause ends a segment, 15 s maximum. Segment edges were not checked by ear.
- VAD runs on CPU by default, an exception to "prefer GPU": the whole run (ffmpeg + model load + VAD) took
  7.2 s on CPU and 21.0 s with `--device cuda` (one run each).
- For T5: VAD segments are not script lines. One line can span several segments, and one segment can hold
  more than one line.

## T4 ASR benchmark: done (2026-12-08)

- Added `sidecar/asr.py` (each VAD segment transcribed on its own, English, word timestamps, CUDA fp16) and
  `bench/asr_bench.py`. Pinned `faster-whisper==1.2.1`, `ctranslate2==4.9.2` and both model commits.
- Check `python bench/asr_bench.py`: `RTF=0.197` with **`medium`**, `out/transcript.json` written.
  GPU RTX 3060 Laptop; 91.7 s for 464.8 s of speech in 153 segments (mean 0.60 s per segment);
  whole-GPU memory 444 MiB before, 3155 MiB peak.
- `large-v3` just missed the limit: 0.320 on the first run, 0.302 on the second. The bench tries it first every
  time, so a slightly faster run would pick it and produce a different transcript. `out/transcript.json`
  records which model wrote it. It should have more headroom on a 4090 (not measured).
- RTF is measured against speech time (VAD segments), not clip length; model load and one warm-up segment are
  not timed.
- Transcript quality is rough (read against the script, not checked by ear). `BrewMate` came out as "brew made"
  / "Roommate", "burrs" as "Brurus" / "bros", and one "30 days" as "13 days". Segment 131 (0.3 s,
  "Thanks for watching!") looks like a Whisper hallucination. Accuracy of `large-v3` was not compared.
- For T5: segments are often fragments of a line, so match on a rolling window. The recording has one pass
  through the script, then repeated lines from about 457 s, with ad-libs (a cat, a dog).
- `samples/script_en.txt` has 70 lines (CLAUDE.md says 68).

## T5 Script follower: done (2026-12-08)

- Added `sidecar/script_follower.py` and `tests/test_script_follower.py`. Pinned `rapidfuzz==3.14.3`.
  It takes a stream of ASR words (no line or segment boundaries) and returns
  `{line_id, confidence, start, end, text}`. `line_id` is the line number in `samples/script_en.txt`.
  A match needs similarity ≥ 0.60.
- Check `pytest -q tests/test_script_follower.py`: 6 passed. Over 10 synthetic transcripts: line accuracy
  99.71 % (678/680), ad-libs returned `null` 20/20.
- Real transcript (`out/follower_real.json`, please review): 92 matches, 17 unmatched stretches, 69 of 70 lines
  found. Line 20 ("It grinds 20 grams...") was missed; ASR heard "I'll be in Singapore after 40 seconds".
  Real accuracy has no hand-labelled ground truth, so it was only read through, not scored.
- **Wrong matches on real ad-libs:** near the end, "it's really good coffee grinder" matched line 4 (0.62) and
  "deserve it... Okay, thank you so much" matched line 55 (0.61). A dub would play the wrong Korean line there.
  The synthetic ad-libs are unrelated to the product, so the test does not show this. A threshold of about 0.65
  would drop both, and also line 44 (0.60, a real but badly heard line). Not tuned on this one recording.
- **Too slow for live as it stands:** a line is reported a median 4.5 s after it ends (p90 7.0 s, max 16.2 s),
  not counting ASR time. CLAUDE.md expects 1–2 s of extra delay. The follower waits for 8 more words
  (`LOOKAHEAD`). With 2 words the median is 1.8 s with the same number of matches, but some line boundaries
  move by a word or two; p90 stays 7.0 s. Offline preview (T9) is not affected. Live use will likely need to
  pick the line while it is still being spoken.

## T6 Korean script draft: done (2026-12-08)

- **Jun: `out/script_ko.json` needs a Korean review before it is used.** It is a draft written by Claude
  (해요체), and every line has `needs_review: true`. No translation model was downloaded.
- The Korean text lives in `tools/make_script_ko.py` (committed, since `out/` is git-ignored). The tool will not
  overwrite an existing `out/script_ko.json` without `--force`. Edit the JSON when reviewing; `--force` discards
  those edits.
- Check `pytest -q tests/test_script_ko.py`: 3 passed (70 lines, one entry each, all contain Korean, every
  number in the English line is in the Korean one). The test does not judge translation quality.
- Please look at these in the review:
  - Prices stay in pounds (59.99, 39.99, 20 파운드), not converted to won (lines 42–44, 66).
  - `BrewMate` stays in Latin letters (lines 4, 42). Check how the TTS says it; a Hangul spelling may be better.
  - "burrs" is 코니컬 버 / 버 (lines 11, 12, 63). A short "버" may be unclear when spoken.
  - "shopping bag" is 쇼핑백 (lines 53, 67). Match the wording of the real shop button.
  - Shipping, warranty and refund promises (lines 49–52) must be true for Korean buyers.
- For T7–T9: Korean line lengths were not compared with the English timing, so some lines may need a stretch
  outside 0.80–1.25.

## T7 Korean TTS with voice clone: done on the 3rd check run (2026-12-09)

- **Jun: please listen to `out/tts_ko/` before relying on it.** Nobody has heard the audio yet; everything below
  about quality is measured by machine.
- Added `sidecar/tts.py` (CosyVoice 2), `sidecar/fast_llm.py`, `sidecar/fast_flow.py`, `bench/tts_bench.py`,
  `tools/setup_cosyvoice.py` (pinned source into `third_party/`, git-ignored, and weights into `models/`),
  `tools/check_tts.py` and two test files. CosyVoice's files are not edited; the changes are applied at load time.
- Check `python bench/tts_bench.py`: **`failures=0`, `RTF=0.472`** (limit 0.5, so little margin). RTX 3060 Laptop;
  70 lines, 362.6 s of audio in 162.6 s (overall 0.448), worst line 2.79, 4 lines needed a retry
  (24, 49, 62, 69), peak whole-GPU memory 3423 MiB. The bench prints `fp16=True`, which is CosyVoice's flag:
  the flow model runs in fp16 but the LLM runs in bfloat16.
- Check history: run 1 was far too slow (about 1.3 RTF) and I stopped it at line 58. Run 2 failed with
  `failures=4`, `RTF=0.779`. Run 3 passed. Between runs 2 and 3 I tuned on samples of the script lines.
- **Speed:** on this Windows laptop, launching GPU work cost more than computing it. The LLM step and the flow
  estimator are now replayed as CUDA graphs (tests compare them with the original models). On 6 sample lines
  this took LLM time from 56 s to 6 s and flow time from 8 s to 2 s. The laptop also slows down during long
  runs, so a repeat of the check could land nearer 0.5. A 4090 was not measured.
- **Broken takes:** CosyVoice sometimes outputs noise, long silence or half a sentence. Cross-lingual mode (the
  usual choice for an English reference) broke 15 of 20 hard lines. Instruct mode ("请用韩语朗读这句话", read this
  aloud in Korean) is used instead; single takes broke on 4 of 70 lines in the wording test.
  A take with over 1.5 s of silence or an implausible speaking rate is retried, up to 5 times.
  **This filter does not catch wrong words**, so run `python tools/check_tts.py` after generating.
- `check_tts.py` (Whisper transcribes each wav): median character error 0.000, mean 0.035, no line over 0.3.
  Listen especially to lines 63 and 11 ("버"/burrs and "코니컬" were heard wrongly, as flagged in T6),
  65, 22 and 4 (product name).
- Voice similarity (CAM++ cosine to the reference): median 0.68 for the Korean lines, against 0.81 for the same
  person's other English speech. Some drop across languages is plausible, but there is no different-speaker
  baseline, so only listening can say whether it sounds like the broadcaster.
- Numbers and Latin names are written out in Hangul before synthesis (420그램 → 사백이십그램, 30번 → 서른 번,
  BrewMate → 브루메이트). `script_ko.json` is unchanged. A new product name needs an entry in
  `PRONUNCIATIONS` in `sidecar/tts.py`.
- Installing CosyVoice downgraded `huggingface_hub` (2.6.0 → 0.36.2), `tokenizers` (0.23.3 → 0.21.4), `fsspec`
  and `packaging`. All 34 tests and the health check still pass; `asr_bench.py` was not re-run.
- **For T8/T9:** compared with the first English reading of each line, 25 of 69 Korean lines fall outside the
  0.80–1.25 stretch range (12 too short, 13 too long, worst 1.84×). T9 will need to handle overlaps and gaps.

## T8 Time-stretch to fit: done on the 2nd check run (2026-12-09)

- Added `sidecar/stretch.py` (`stretch` / `stretch_file`; returns the audio, the applied ratio and a `clamped`
  flag; ratio = output / input duration, 0.80-1.25) and `tests/test_stretch.py`. No new dependencies or models.
- Check `pytest -q tests/test_stretch.py`: 15 passed. On lines 26, 56 and 45 at -15 % / +15 %: duration on
  target to the millisecond shown, median F0 change between -1.29 % and +0.43 % (limit 3 %).
- Run 1 used librosa's stock `time_stretch` (1024 window) and failed one case: line 45 at 0.85, median F0
  -6.75 %. Replaced it with a phase-locked vocoder on librosa's STFT (2048 window), picked on all 70 lines
  rather than the 3 test files. The test was not changed.
- **The 3 % pitch limit does not hold for every line.** Over 70 lines at 0.80 / 0.85 / 1.15 / 1.25, median F0
  moved more than 3 % in 35 of 280 cases (stock vocoder: 47), worst 14.3 %. The pitch itself appears unchanged:
  comparing each output frame with the source frame it came from, the median shift was under 0.7 % in every
  case. The likely cause is that vocoder artefacts change which frames the pitch tracker reads.
- Intelligibility (Whisper character error, 70 lines): 0.035 unstretched, 0.032 at 0.80, 0.037 at 1.25.
- **Jun: nobody has listened to stretched audio.** The numbers do not show whether it sounds natural. Try
  `python -m sidecar.stretch out/tts_ko/45.wav out/stretch_45.wav --seconds 8.2`. If it sounds hollow or
  smeared, Rubber Band is the usual better option, but it is GPL unless a commercial licence is bought, which
  is why it was not used.
- Runs on CPU (an exception to "prefer GPU"): 65 ms per line on average for a +15 % stretch.
- For T9: a `clamped` result misses the target duration, so T9 has to handle the overlap or gap.

## T9 Offline dub preview (voice only): done (2026-12-09)

- **Jun: please watch `out/dub_preview.mp4`.** Nobody has listened to it; the numbers below do not show whether it
  sounds right.
- Added `tools/render_dub_preview.py`. It also writes `out/dub_voice_ko.wav` (Korean voice alone, on the clip's
  timeline, for T13) and `out/dub_placements.json` (where each line went). No new models; `soxr` was already pinned.
- Check `python tools/render_dub_preview.py`: passed on the first run, video 598.760 s, audio 598.760 s.
- 92 lines placed (69 of 70 distinct), 17 unmatched stretches. 465.9 s of Korean voice.
- **Fit is the main weakness:** 36 of 92 placements are outside the 0.80-1.25 stretch range (21 too long,
  15 too short). Too short leaves ducked English with no Korean over it. Too long runs on into what follows.
- So that two Korean lines never overlap, 16 lines start late (7 by more than 0.5 s, worst 1.35 s), which departs
  from "place at the English start time". Shorter Korean wording for the long lines would fix most of this at the
  source.
- Unmatched speech stays at full level, so where a Korean line runs into it (3.3 s in total) both voices are
  heard. Elsewhere in unmatched speech the audio is unchanged before AAC encoding.
- **Wrong lines you will hear:** the two false matches noted in T5 are in the preview (line 4 at about 9:44 and
  line 55 at about 9:49). Line 20 stays in English (not recognised).
- Short fragments the follower left unmatched ("Bye" for "Hi" at 0:02, "grinder", "and") play in English at full
  level next to the dub.
- The Korean voice is levelled to the broadcaster's speech; 17 samples clipped in the mix.
- The preview has **no "AI-generated" label** (the video stream is copied as is). Add one before showing it to
  viewers.
- Offline only: it uses each English line's end time to set the stretch, which a live run does not know when the
  line starts.

## T10 Face tracking + mouth crop: done on the 2nd check run (2026-12-09)

- Added `sidecar/face_track.py` (YuNet detector, One-Euro smoothing, 256×256 square crop with the nose bridge at
  the centre and the chin near the bottom), `bench/face_track_bench.py` and `tests/test_face_track.py`. Pinned
  `opencv-python-headless==4.11.0.86`.
- Check `python bench/face_track_bench.py`: **detection 100.0 %, jitter 2.61 px, 100.8 fps** on 3000 frames of
  720×1280, RTX 3060 Laptop. Per frame: decode 1.64 ms, detect + smooth 7.63 ms, crop 0.65 ms.
- Run 1 failed on speed only (58.1 fps, 2.56 px) with detection at 360 px wide. Run 2 uses 288 px.
- Jitter has little margin (limit 3 px). It includes real head movement; p95 is 7.5 px, max 24 px. The smoothed
  centre trails the unsmoothed one by 2.5 px on average, 5.5 px at p95, 12 px at worst.
- Detection runs on **CPU**, an exception to "prefer GPU": the pip build of OpenCV has no CUDA.
- **MediaPipe was not used.** `mediapipe` 1.3.0 ships a usage-log uploader in its DLL (Clearcut, to
  `play.googleapis.com/log`). I found this by searching the files, then uninstalled it without importing it, so
  what it would send was not checked. InsightFace was not used because its pretrained models are non-commercial.
- Framing was checked by eye on the 18 frames of `out/face_track_sheet.jpg` (12 evenly spaced, 6 with the most
  lag): the face is in the box and nose to chin is in the lower half in all of them. The other frames were not
  viewed. Per-frame boxes are in `out/face_track.json`.
- All 56 tests pass.
- **Hands cross the face** (for example around 0:20 and 1:03). The face is still detected, but nothing marks the
  mouth as covered, so T12/T13 would paint a generated mouth over the fingers. This needs an occlusion mask or a
  fallback to the original frame.
- Crop side is 305–664 px (median 410), largest when the broadcaster leans in. The 256 px MuseTalk output will be
  scaled up about 1.6× typically and 2.6× at worst, so expect a softer mouth there.
- For T11: the framing imitates MuseTalk's own crop but does not use its landmark model. If the mouth looks
  wrong, tune `NOSE_BRIDGE` and `CHIN_MARGIN`.

## T11 MuseTalk setup + speed benchmark: NOT PASSED, marked [!] (2026-12-09)

- **MuseTalk 1.5 is installed and works, but is too slow on this laptop.** Check `python bench/musetalk_fps.py`:
  **`fps=11.1`** (needs 25), run twice (11.3, then 11.1). RTX 3060 Laptop, 256×256 crop, fp16, batch 8, CUDA
  graphs, 750 frames, peak 4782 MiB reserved by torch.
- Marked [!] after 2 check runs, not 3 (rule 4: the limit looks out of reach for the published model here).
  Per frame: VAE encode 40.4 ms, UNet 12.8 ms, VAE decode 37.6 ms; 25 fps allows 40 ms in total. The GPU sat
  at its power cap (about 115 W, 82-86 °C) in the VAE steps. cuDNN autotuning and channels-last did not help.
  TensorRT and `torch.compile` were not tried.
- MuseTalk's own "real-time" method (VAE encodings prepared beforehand from a looped video) reaches only
  19.8 fps here, and does not fit a live camera, where every frame is new.
- A 4090 (the planned Phase 2 card) was **not measured**. Run the same command there before changing the model.
- **Decision for Jun: a smaller VAE (TAESD) gives 51.1 fps** (`--vae tiny`, batch 16, 3058 MiB; batch 8: 47.7).
  I did not count it as passing: it replaces part of MuseTalk, and the UNet was not trained with it.
  Compared with the published model on line 1 (208 frames): mouth PSNR 32.1 dB, mouth movement correlates 0.93,
  mouth detail (Laplacian variance) 26 against 35. By eye, teeth and lips are softer and the skin is warmer.
  See `out/vae_compare.jpg`, `out/vae_compare_mouth.png` (input, full, tiny) and the two sample videos.
- **Even the published model is much softer than the camera picture** (mouth detail 35 against 131 for the
  input crop): stubble and skin creases disappear. This may matter more for the Phase 0 quality bar than speed.
- Samples: `out/musetalk_sample.mp4` (published model) and `out/musetalk_sample_tiny.mp4`. **Nobody has watched
  them with sound**, so lip-sync accuracy is not judged.
- Added `sidecar/lipsync.py`, `tools/setup_musetalk.py`, `tools/compare_musetalk_vae.py`,
  `bench/musetalk_fps.py` and `tests/test_lipsync.py`. No new Python packages. MuseTalk's package (and its
  mmpose/mmcv dependencies) is not used; T10's crops are fed straight to the model. One change from upstream:
  the VAE takes the mean of the latent distribution instead of a random sample.
- All 61 tests pass, including audio features identical to MuseTalk's own code.
- **These T11 files are not committed** (the check did not pass), nor are the edits to `TASKS.md` and this report.
  They are in the working tree on `night/lipsync`.
- For T12/T13: the code is usable as it is. `MuseTalk()` is the published model; offline previews do not need
  25 fps. The model repaints the whole crop and shifts colour, so blend only the lower face.

## T12 Feathered blend back into the frame: done (2026-12-09)

- Added `sidecar/blend.py` (soft-edged lower-face mask, colour match, GPU blend), `bench/blend_bench.py` and
  `tests/test_blend.py`. No new dependencies or models.
- Check `pytest -q tests/test_blend.py`: 10 passed, on the first run. All 71 tests pass.
- `python bench/blend_bench.py`: **461 fps** on 720×1280 (median face box, 410 px), 295 fps at the largest box
  (664 px), 606 fps when the frame is already on the GPU; 46 MiB of torch memory. RTX 3060 Laptop. This is the
  blend alone, with the upload and copy back of the face region; decode, tracking and MuseTalk are not in it.
- Outside the mask, pixels are unchanged. The tests use stand-in crops, not MuseTalk output.
- Real MuseTalk output was checked by eye on 6 frames of line 1 (`out/blend_preview.jpg`: camera, blend without
  colour match, blend with it; `out/blend_preview_full.png`): I saw no hard edge or obvious seam. The colour
  match makes only a subtle difference on these. **Still images only**, so flicker over time is not judged.
- **The blended lower face is clearly softer than the camera picture** (stubble, creases and teeth detail are
  lost), as noted in T11. Blending does not fix it.
- **Hands in front of the mouth are painted over** (see T10). There is no occlusion mask.
- This commit also carries the T11 entry here and its `[!]` mark in `TASKS.md`. The T11 code is still
  uncommitted; T13 needs `sidecar/lipsync.py` and `tools/setup_musetalk.py`.

## T13 End-to-end offline preview (voice + lips): done (2026-12-09)

- **Jun: please watch `out/lipsync_preview.mp4` with sound.** Nobody has, so lip-sync accuracy, flicker and the
  transitions are not judged.
- Added `tools/render_lipsync_preview.py` (decode, face track, MuseTalk driven by `out/dub_voice_ko.wav`, blend,
  NVENC encode; audio is `out/dub_mix.wav`). No new dependencies or models.
- Check `python tools/render_lipsync_preview.py`: passed, **3000 source frames, 3000 output frames**. Run twice
  (the second after the memory fix below); the numbers are from the second. RTX 3060 Laptop, 720×1280, full VAE,
  fp16, batch 8. Face detected on 3000/3000 frames.
- **Whole pipeline: 6.6 fps** (120 s of video took 456 s; live needs 25). ms per frame: decode 9.8, face track +
  crop 33.8, audio features 0.1, MuseTalk 86.9, blend + label 16.9, encode 3.8, other 0.9, total 152.2.
  Decode and encode are only the time spent waiting on their ffmpeg pipes.
- Face tracking (about 8 ms in T10) and blending (about 2 ms in T12) are much slower here than on their own. The
  cause was not investigated. MuseTalk alone is over the 40 ms budget, as in T11.
- **Hands near the mouth are visibly broken:** around 0:21-0:23 fingers are smeared or partly erased
  (`out/lipsync_hands.jpg`: camera above, preview below). This needs an occlusion mask or a fallback to the
  camera frame before viewers see it.
- The generated mouth is softer than the camera picture, as noted in T11/T12.
- Where the Korean voice is silent, MuseTalk is given silence. During unmatched English with no dub over it
  (23 frames here) the camera picture is kept.
- Every frame has an "AI-generated" label, top left. It is English only; the wording and language that Korea's AI
  Basic Act requires were not checked. `out/dub_preview.mp4` still has no label.
- Colour: in a strip near the top of the frame, PSNR against the source averages 48 dB (chroma 53 dB). The
  lowest frames (30 dB) are around 0:23, where the broadcaster leans in and the face reaches the strip.
- **GPU memory fix in `sidecar/lipsync.py`:** recording the CUDA graphs briefly reserved 6152 MiB, more than the
  card has (T11's bench reset its peak counter afterwards, so it did not show). All warm-ups now run before the
  first capture: 4854 MiB. Peak over the whole preview run: 4954 MiB. `bench/musetalk_fps.py` was not re-run.
- All 71 tests pass.
- This commit also carries the T11 code (`sidecar/lipsync.py`, `tools/setup_musetalk.py`,
  `tools/compare_musetalk_vae.py`, `bench/musetalk_fps.py`, `tests/test_lipsync.py`), which the preview needs.
  T11 stays `[!]`.

## T14 Night summary: done (2026-12-09)

- Added the `## Summary` above and tasks T15-T17 to `TASKS.md`. No code, dependencies or models changed.
- Check: `NIGHT_REPORT.md` starts with `## Summary`. `pytest -q`: 71 passed. The speed numbers in the summary are
  copied from the entries above; the benchmarks were not re-run.
- T15-T17 thresholds are proposals that have not been tried. Change them before the next night run if they do
  not match what you want. T15 comes first because CLAUDE.md ships the Korean voice before lip sync.

## T15 Faster script follower for live use: done (2026-12-09)

- `sidecar/script_follower.py` now has two modes. **Live** (`ScriptFollower`, `pause()`, `stream()`) reports a
  line as soon as it sounds finished, after 4 more words, or after a pause (0.5 s or 1.5 s). **Offline**
  (`follow()`, used by the previews) still waits for 8 words. A match below 0.65 now counts only if it is one of
  the next 2 script lines. Added `bench/follower_latency.py` and new test cases; existing cases are unchanged.
  No new dependencies or models.
- Check, passed on the first run: **`median_delay=0.00`**, `p90_delay=0.50` (max 3.89), **`lines=69`**,
  **`false_adlib=0`**; `pytest -q tests/test_script_follower.py` 11 passed. All 76 tests pass. T5 median was 4.5 s.
- Synthetic transcripts through the live mode: line accuracy 99.85 %, ad-libs `null` 20/20.
- **What the delay means:** it is measured against the offline follower's line ends (not hand-labelled), and it
  assumes each word is available the moment it ends. ASR time is not included. `sidecar/asr.py` transcribes whole
  VAD segments; with words arriving at segment end the bench gives median 0.14 s, p90 2.72 s, still without ASR
  time. A live run needs ASR on the incoming audio, which does not exist yet and may hear words differently.
- **Some lines are decided before they are finished** (9 of 90, mostly where the broadcaster pauses mid-line):
  line 15 by 9.3 s, line 47 by 4.4 s, line 42 by 3.0 s (before the price is said). The line number was right, but
  the reported end is not the true end and the remaining words count as unmatched. The runtime must not let that
  tail switch back to English audio over the Korean line. 9 other lines were decided after their end.
- The 0.65 limit was chosen with the two ad-libs in view (they score 0.62 and 0.61), so it is fitted to this one
  recording. A badly heard line (0.60-0.65) that is out of script order is now dropped. Line 44 (0.60) is kept
  because it is next in order.
- Offline results on the real transcript differ from before only by the two removed ad-lib matches (92 → 90).
- **For T16:** its stated baseline (92, 36, 7) is now **90, 34, 7**, computed from the old
  `out/dub_placements.json`. Its thresholds are unchanged.
- `out/dub_preview.mp4`, `out/lipsync_preview.mp4` and `out/follower_real.json` were **not** regenerated, so the
  previews still play the two wrong lines until re-rendered.

## T16 Korean lines that fit the English timing: done on the 2nd check run (2026-12-09)

- **Jun: please review the 27 reworded lines** in `out/script_ko_fit.json` and listen to `out/tts_ko_fit/`. The
  wording is Claude's and nobody has heard the audio. `out/script_ko.json` was not written.
- Added `tools/make_script_ko_fit.py` (holds the new wording; writes the JSON and audio), `bench/fit_bench.py` and
  `tests/test_script_ko_fit.py`. `place_lines` in `tools/render_dub_preview.py` now takes the audio folder, and
  `tools/check_tts.py` has `--fit`. No new dependencies or models.
- Check: **`placements=90`, `out_of_range=4`** (limit 18), **`late_over_0.5s=2`** (limit 2, no margin);
  `pytest -q tests/test_script_ko_fit.py` 5 passed. The same script with the old audio gives 34 and 7.
- Run 1 failed on lateness only (`late_over_0.5s=3`); rewording line 51 fixed it. After run 2 passed, line 52
  (refund promise) was reworded again because Whisper heard "전액 환불" wrongly, and the check was re-run.
- Whisper on the final audio (70 lines): mean character error 0.041, none over 0.3. Still listen to line 42
  (product name heard as "블메트"), and lines 63 and 65.
- Review these in particular, where fitting the time changed more than the phrasing:
  - Shorter: 21 drops "enough for"; 32 drops "someone"; 60 drops "smell that"; 64 drops "No"; 67 says "buy now"
    for "get yours"; 36 says "enjoy" for "you can have".
  - Longer: 42, 43, 44 add emphasis around the prices (원래, 바로, 딱, 특별히, 자그마치). Check that these are
    acceptable sales claims.
  - Promises: 49 (free shipping), 51 (warranty, now "그라인더마다 2년 보증이에요"), 52 (refund).
- **Still out of range:** line 15 (the broadcaster pauses mid-line, 17.5 s), line 26, and the second readings of
  lines 1 and 51. The two late lines are 3 (1.35 s) and 5 (0.64 s), both after the second reading of line 1.
- The wording is fitted to this one recording's pace. A faster or slower reading would put other lines out of
  range, and the same text can come out at very different lengths from the TTS.
- If Jun changes a line in `out/script_ko.json`, the tool keeps that text and says it was not reworded. If
  `out/script_ko_fit.json` is edited, run `python tools/make_script_ko_fit.py --audio-only`.
- **The previews do not use the new lines yet:** `tools/render_dub_preview.py` still reads `out/tts_ko/`.
- All 81 tests passed (run before the last change to line 52; the script and text tests were re-run after it).

## Licences

- MuseTalk 1.5 weights (`TMElyralab/MuseTalk` @ `b32b9e5e`, `musetalkV15/unet.pth`) and code
  (`TMElyralab/MuseTalk` @ `c7513c27`): MIT, and the README says the model may be used commercially.
  **Flag:** the README and LICENSE notes also say the weights were trained on HDTF and private data, and to
  "communicate with the HDTF owner about commercialization issues". Clear this before commercial use.
- `stabilityai/sd-vae-ft-mse` @ `31f26fde` (VAE used by MuseTalk): MIT per the model card.
- `openai/whisper-tiny` @ `169d4a43` (audio features): Apache-2.0 per the model card.
- TAESD (`madebyollin/taesd` @ `614f7681`, optional tiny VAE): MIT per the model card.
- MuseTalk's other helpers (DWPose, face parsing, S3FD, SyncNet) were not downloaded.
- YuNet face detector (`opencv/face_detection_yunet` @ `3cc26e7f`, `face_detection_yunet_2023mar.onnx`): MIT,
  commercial use allowed. It was trained on WIDER Face; that dataset's terms were not checked.
- OpenCV (`opencv-python-headless` 4.11.0.86): Apache-2.0. The wheel also bundles FFmpeg libraries under the LGPL.
- CosyVoice 2 (`FunAudioLLM/CosyVoice2-0.5B` @ `eec1ae6c`; code `FunAudioLLM/CosyVoice` @ `074ca6dc`):
  Apache-2.0, which allows commercial use. This covers the files shipped with the model, including
  `CosyVoice-BlankEN` (Qwen2 base), `campplus.onnx` and `speech_tokenizer_v2.onnx`; their upstream licences
  were not checked separately. **Flag:** both READMEs also carry a disclaimer that the content "is for academic
  purposes only". It does not change the Apache-2.0 text, but get it cleared before commercial use.
- Matcha-TTS (`shivammehta25/Matcha-TTS` @ `dd9105b3`, code used by CosyVoice): MIT.
- Voice cloning needs the broadcaster's written consent, and the output needs the "AI-generated" label.
- faster-whisper `medium` and `large-v3` (Hugging Face `Systran/faster-whisper-medium` @ `08e178d4`,
  `Systran/faster-whisper-large-v3` @ `edaa852e`, conversions of OpenAI Whisper): MIT per the model cards,
  commercial use allowed.
- Silero VAD, from the `silero-vad` 6.3 package (`silero_vad.jit`, copied to `models/`): MIT, commercial use
  allowed (keep the copyright notice).
- SyncNet (T28, **evaluation only**, not part of the broadcast pipeline): code `joonson/syncnet_python` @ `907c0b57`, MIT
  (Joon Son Chung); weights `syncnet_v2.model` from the VGG Oxford site (no version tag; SHA-256 `961e8696…`, checked by
  `tools/setup_syncnet.py`). **Flag:** no licence is stated for the weights themselves, and the training data (BBC TV
  footage in the original paper) has its own terms. Treat it as not cleared for commercial use: fine for measuring, do
  not ship it. `python_speech_features` 0.6 (its MFCCs): MIT.
- Real-ESRGAN compact x4 (T30 candidate `sr`/`sr_tiny`; **not adopted**, see T30): weights `realesr-general-x4v3.pth` from the
  `xinntao/Real-ESRGAN` GitHub release `v0.2.5.0` (SHA-256 `8dc7edb9…`, checked by `tools/setup_restore.py`); the network
  (SRVGGNetCompact) is rebuilt in `sidecar/restore.py`, no Real-ESRGAN/BasicSR package installed. BSD-3-Clause (code and
  released models), commercial use allowed with the copyright notice. **Flag (minor):** trained on DF2K/OST and other image sets
  whose own terms were not checked (DIV2K is published for research), the same situation as YuNet and WIDER Face.
- No face-restoration model was downloaded in T30 (CodeFormer: non-commercial S-Lab licence; GFPGAN: not tried).

### T17 Keep the camera picture when the mouth is covered (finished 2026-12-09, after the night run)
- The night run was stopped while it was re-rendering `out/lipsync_preview.mp4` with the occlusion switch; the code was already written but not committed.
- Check run by hand afterwards: `pytest -q tests/test_occlusion.py` -> 7 passed in 63 s (thresholds as in TASKS.md: covered >= 95 % flagged, clear <= 5 % flagged, <= 10 ms/frame).
- `tests/occlusion_labels.json` is unchanged since commit e83f413 (labelled before the detector).
- Not re-checked: `out/lipsync_preview.mp4` was not re-rendered with the occlusion switch. Run `python tools/render_lipsync_preview.py` again to see it.
- No new model: the detector uses the OpenCV/onnxruntime already pinned.

## T18 MuseTalk speed on laptop-5090: done (2026-12-09)

- **MuseTalk 1.5 as published (full VAE, fp16, 256×256) reaches 25 fps on `laptop-5090`, just.** Check
  `python bench/musetalk_fps.py` 3 runs: **`fps=26.4`, `26.3`, `26.5`** (laptop-5090), all PASS. Same model on
  `laptop-3060`: 11.1 fps (T11, still `[!]`, mark unchanged). `pytest -q tests/test_lipsync.py`: 5 passed (laptop-5090).
- **Headroom is only about 2 ms per frame** (laptop-5090): sustained 37.9 / 38.0 / 37.7 ms against 40 ms. Any extra
  GPU work in the same stream (face track, blend, occlusion, a second stream) or a quieter power mode can drop it
  under 25. T22 has to overlap the other stages with MuseTalk, not add to it.
- Per stage (laptop-5090, ms/frame, run 3): VAE encode 16.9, UNet 4.3, VAE decode 16.5. The two VAE steps are 89 %
  of the time; on laptop-3060 they were 40.4 / 12.8 / 37.6 ms. MuseTalk's precomputed-latents figure: 48.2 fps
  (laptop-5090, not checked).
- **Batch size barely matters** (laptop-5090): from batch 4 to 48 every setting gave 25.3-26.8 fps with or without
  CUDA graphs; batch 1 gave 18.6-19.2 (plain) and 22.2-22.8 (graphs). The winner changed every run, within noise:
  24 without graphs, 32 without graphs, 16 with graphs. For a live stream batch 4-8 is the sensible choice
  (160-320 ms of video waits for a batch to fill; 32 waits 1.28 s for no gain).
- VRAM (laptop-5090, torch reserved, with CUDA graphs): 2248 / 3332 / 4762 / 7538 / 10356 / 13136 / 18722 MiB at batch
  1 / 4 / 8 / 16 / 24 / 32 / 48; whole GPU 2.1-2.2 GB before (desktop) and 9.8-11.7 GB after. Tiny VAE (separate
  probe, laptop-5090): 1880-6910 MiB for batch 1-64, about 124-136 fps from batch 8 up (not checked; still Jun's call).
- Code: `sidecar/lipsync.py` now has `vram_estimate_mib()` (about 1850 + 350 MiB per frame of batch for the full VAE,
  1800 + 82 for tiny), `batch_sizes(budget, vae)` and `render_batch_size(budget)`. `bench/musetalk_fps.py` sweeps the
  batch sizes that fit `machine.detect().vram_budget_mib`; `tools/render_lipsync_preview.py` uses
  `render_batch_size` (largest that fits with 1024 MiB left for the other stages, capped at 16). On a 6144 MiB budget
  the values are unchanged: sweep full (1, 4, 8), tiny (1, 4, 8, 16), render batch 8 (`tests/test_batch_sizes.py`,
  no GPU needed). On laptop-5090: sweep full (1, 4, 8, 16, 24, 32, 48), render batch 16.
- Not run in this task: `tools/render_lipsync_preview.py` end to end with batch 16. T20 re-renders it; not running it
  here keeps `out/lipsync_preview.mp4` as it was.
- All 97 tests pass (laptop-5090). No new packages or models. `out/musetalk_sample.mp4` was rewritten (laptop-5090).

## T19 Dub preview with the new follower and the fitted Korean lines: done (2026-12-09)

- **Check passed on the 1st run** (laptop-5090): `python tools/render_dub_preview.py` exit 0, `audio_dir=out/tts_ko_fit`,
  `out_of_range=4` (≤ 18), `late_over_0.5s=2` (≤ 2), `adlib_dubbed=0`. Same counts as `bench/fit_bench.py` on the
  same machine (placements=90, out_of_range=4, late_over_0.5s=2). T9 baseline with `out/tts_ko`: 92 / 36 / 7.
- `tools/render_dub_preview.py` now reads `out/tts_ko_fit/` by default (`--audio-dir out/tts_ko` gives the T9 audio).
  For the fit dir it refuses to run if a wav is missing or older than its wording (same manifest check as `fit_bench`).
  It uses the same `follow()` as T15/T16, so placements match `fit_bench`.
- **"AI-generated" label burned into every frame** of `out/dub_preview.mp4`. The label code moved to `sidecar/label.py`;
  `tools/render_lipsync_preview.py` imports it from there, so both previews draw the same label in the same place.
  Video re-encoded with h264_nvenc (p5, CQ 19, bt709, same settings as the lip-sync preview) instead of stream copy:
  `source_frames=14969 output_frames=14969 output_fps=25/1`, video 598.760 s, audio 598.760 s (laptop-5090).
  Encode took 73.4 s for the 10 min clip, about 204 fps (laptop-5090, decode + label + NVENC on one CPU thread).
- Other numbers (laptop-5090): 90 lines matched, 69 distinct, 15 unmatched stretches; 6 lines delayed, max delay
  1.35 s; ad-lib audio untouched (max_change 0.000000); `korean_over_adlib=0.6s`; `clipped_samples=10` in the mix
  (clipped at ±1.0; not listened to, worth a lower dub level later).
- Frame at 0:30 checked by eye: label visible top-left (`out/dub_preview_label_t19.jpg`).
- New outputs overwrite `out/dub_voice_ko.wav`, `out/dub_mix.wav` and `out/dub_placements.json`, which T20 uses for the
  lip-sync preview. No new packages or models.

## T20 Lip-sync preview with the covered-mouth switch: NOT PASSED, marked [!] (2026-12-09)

- **The threshold cannot be reached without false positives.** Check `python tools/render_lipsync_preview.py` (laptop-5090):
  exit 0, `source_frames=3000 output_frames=3000`, per-stage timings printed, but **`covered_0:21-0:23=22`** (needs ≥ 40).
  Run once. A second run would not help, because the count does not depend on timing.
- Why 40 cannot be reached honestly: of the 50 frames 525-574, T17's committed labels (`tests/occlusion_labels.json`)
  mark only 525-528 and 558-572 as `covered` (19 frames) and **532-536 and 542-552 as `clear` (16 frames)**. The frames
  confirm this: from about 0:21.2 to 0:22.1 the hand is up by the ear or out in front of the chest, away from the mouth
  (`out/lipsync_hands_t20.jpg`, column 2 = frame 545). Reaching 40 would mean keeping the camera picture on clear frames
  where the mouth is in plain view, which contradicts T17's labels. The threshold probably assumed the hand stays at the
  mouth for all 2 s. A fair limit for this window is about 20 (19 labelled frames plus the switch hold).
- Detector check on that window (laptop-5090, separate probe): the palm is found in every frame. From 530 to 552 its
  skeleton falls outside the repainted area (0 pixels inside, 150 needed), so not flagging those frames is correct.
  Pitfall: a first comparison sheet seemed to show the hand at the mouth for the whole window. That was an ffmpeg
  `select` artefact (it repeated frame 525). With `-fps_mode passthrough` the frames match the labels.
- Added to `tools/render_lipsync_preview.py` (not committed): `covered_frames=` (switch weight 0 because of a hand),
  `covered_fade_frames=` (crossfading in or out), `covered_0:21-0:23=`, and `out/lipsync_hands_t20.jpg` (camera above,
  preview below, frames 530 / 545 / 560 / 570, the same 360×400 tiles as `out/lipsync_hands.jpg`).
- Results (laptop-5090, MuseTalk 1.5, full VAE, fp16, 256×256, batch 16): face detected 3000/3000, detector flagged
  162 frames, **`covered_frames=163`**, `covered_fade_frames=72`, camera kept on 186 frames in total (including ad-libs),
  2814 frames dubbed. The sheet shows the switch working: at 560 and 570 the fingers on the lips are intact (camera
  picture), and at 545 the generated mouth is used. At 530 the picture is still crossfading back after 525-528.
- Speed (laptop-5090, ms/frame): decode 3.3, face track 9.8, occlusion 9.3, audio features 0.1, MuseTalk 37.3, blend +
  label 4.4, encode 2.3, other 0.7, total 67.3, so **`pipeline_fps=14.9`** (laptop-3060 in T13: 6.6, before occlusion
  existed). Load + CUDA graphs 24.9 s (not counted). VRAM peak 7780 MiB (torch reserved), under the 20480 MiB budget.
  Face tracking is close to its stand-alone 8 ms (T10, laptop-3060) here. Occlusion (9.3 ms, onnxruntime on CPU) is new
  and runs in series with everything else. T22 has to overlap both with MuseTalk.
- `out/lipsync_preview.mp4` was re-rendered with T19's dub track and the occlusion switch. This is the render that T22
  should save as `out/lipsync_preview_t20.mp4`. **Jun: please watch 0:20-0:24** (the switch around the hands).
- No new packages or models. Not committed, because the check did not pass.

## T21 Live ASR input for the script follower: done (2026-12-09)

- **Check passed** (laptop-5090): `python bench/live_asr.py` printed **`median_delay=0.77`** (≤ 2.0), `p90_delay=3.12`
  (max 5.12), **`lines=70`** (≥ 65), **`false_adlib=0`**, **`rtf=0.295`** (≤ 0.5), `model=medium`. One check run.
- The code was written in the previous T21 run, which hit the 5-hour usage limit before it wrote anything here. It ran
  the bench while developing; its last saved output (slightly older code) gave median 0.78, p90 3.20, lines 70,
  false_adlib 0 (laptop-5090). This run reviewed the code and ran the check without changing it.
- Added `sidecar/live_asr.py`, `bench/live_asr.py` and `tests/test_live_asr.py` (7 tests on the CPU, with stand-ins for
  Whisper and Silero). No new packages or models: faster-whisper `medium` and Silero VAD are already under Licences.
- How it works: audio comes in 0.5 s chunks. Silero VAD scores each chunk on the CPU. faster-whisper `medium` (CUDA
  fp16, greedy, temperature 0 only, no prompt, word timestamps) runs on a rolling window ending at the newest chunk. The
  window restarts after a pause, and past 12 s it is cut in a pause. A word is final once two passes in a row agree on
  it, and final words go into `ScriptFollower` live mode one at a time. The VAD tells the follower about pauses. A pass
  is skipped when no word is waiting and no speech came in. The module docstring explains why there is no temperature
  fallback and no prompt.
- The bench replays `out/audio_16k.wav` on the simulated clock from the task: decision = max(chunk arrival, end of the
  previous step) + that step's measured compute (VAD + ASR + follower). Model load and a 2 s warm-up are not counted.
  The numbers move a little between runs because they include measured compute.
- Other numbers (laptop-5090): 1115 passes, 83 skipped, 159 ms per pass, mean window 3.1 s. GPU memory rose 2347 MiB
  (whole GPU, nvidia-smi, over the level before loading), so it fits the 6144 MiB budget of laptop-3060. A word becomes
  final a median 0.71 s after it ends (p90 1.69 s, audio clock, compute not included).
- **The 3.1 s p90 is mostly the follower waiting, not ASR** (laptop-5090). Per line, the last word is final a median
  0.56 s after the reference line end (p90 1.13), and the decision follows a median 0.18 s later (p90 2.13). In 11 of
  the 16 lines over 1.5 s, the follower waited more than 1 s for 4 more words, because the live words did not look like
  a finished line and no pause was signalled. Examples: line 49 heard without "orders" (5.1 s), and line 28's "old
  grounds" heard as "older grain. Grunt." (4.8 s). T15's bench, with words from the offline transcript arriving as they
  end, had p90 0.50 s.
- `wrong=2` and `missed=2` are mostly not mistakes. The two missed lines are the ad-libs that `out/follower_real.json`
  (written in T5, before T15) still lists as lines 4 and 55. One "wrong" is line 20: the offline transcript missed it,
  but the live path heard it correctly ("20 grams of beans in about 40 seconds", 0.93).
- **The other "wrong" is real: line 14 was reported twice** (laptop-5090). During a pause Whisper added "Thanks for
  watching!" after "you can choose" (0.648, accepted because line 14 is next). Then "from 12 grand settings" matched
  line 14 again 7 s later. A dub player would play line 14 twice. The player or the follower should treat a line
  reported right after itself as the rest of that line. The noise-word filter does not catch this phrase.
- Line starts (laptop-5090): the live start is a median 0.03 s after the reference start; 13 of 90 lines start 0.3 s or
  more early.
- **Not measured on laptop-3060.** Every pass encodes a 30 s padded window, so compute there will be several times
  higher and `rtf` ≤ 0.5 may not hold. Run `python bench/live_asr.py` on that machine.
- All 104 tests pass (laptop-5090).
- This commit also carries T20's `[!]` mark and its entry above. T20's changes to `tools/render_lipsync_preview.py` stay
  uncommitted for T22, which works on that file.
- Runner note: `logs/console-20261209-b.log` (runner started 11:08) was still waiting for the 14:22 usage reset when the
  runner in `logs/console-20261209-c.log` (started 11:57) launched this run. If both are still running, two runs may
  work on the repo at the same time after 14:22.

## T22 Whole lip-sync pipeline at live speed on laptop-5090: done (2026-12-09)

- **Check passed** (laptop-5090): `python tools/render_lipsync_preview.py` printed **`pipeline_fps=27.1`** (≥ 25),
  `source_frames=3000 output_frames=3000` and **`psnr_vs_t20=inf`** (≥ 35 dB: the frames at 0:10, 0:30, 1:00 and 1:30
  are pixel-identical). Same machine before: 14.9 fps (T20). laptop-3060: 6.6 fps (T13).
- First I saved the T20 render as `out/lipsync_preview_t20.mp4` (byte-identical copy). The new render matches it in
  **all 3000 frames** (decoded pixels), the audio stream and `out/lipsync_hands_t20.jpg`. The T20 counts are unchanged
  (`covered_frames=163`, `covered_0:21-0:23=22`, 2814 frames dubbed).
- Runs (laptop-5090), all 3000/3000 and inf: 25.5 fps (threads only), 27.0 (with the skip below), 27.0 (onnxruntime
  spinning off), then the check run on the final code, 27.1.
- **How:** every stage runs on its own thread (new `sidecar/stages.py`: queues, plus a failure in one stage stops the
  rest). MuseTalk and the blend each have their own CUDA stream. The MuseTalk thread sleeps while the GPU works.
  Same models and settings as T20: MuseTalk 1.5 published, full VAE, fp16, 256×256, batch 16 (T18's
  `render_batch_size`). OpenCV runs with 8 threads. The T20 additions that were not committed are in this commit.
- **MuseTalk is now the only limit** (laptop-5090): busy 98 % of the run; it waited for crops 0.09 s in total (the
  first batch). Per generated frame 38.4 ms on average, rising from 37.0 (first 20 batches) to 38.5 (last 20) as the
  GPU warms up.
- **MuseTalk skips frames whose generated mouth would be thrown away:** frames already known to show the camera
  picture when their batch is formed (ad-libs, and frames the hand switch has already settled). It skipped 168 of the 186
  such frames, about 6 % less GPU work, with no change to the output. Without the skip the pipeline ran at 25.5 fps:
  2 % margin. **Live it would skip fewer:** the switch looks 9 frames ahead, so the newest frames of a batch are not
  settled yet. A stream with no hands or ad-libs would run at about 25.5 fps here.
- Per stage (laptop-5090, check run): ms/frame of each thread's working time. These overlap, so they do not add up.
  decode 4.1, face track 10.8, occlusion 12.9, MuseTalk 36.2 per source frame, blend + label 19.5, encode 0.8; wall
  clock 36.9 ms per frame. The blend's 19.5 ms (4.4 in T20) is mostly its GPU kernels waiting behind MuseTalk's; it is
  busy for half the run.
- **Why face tracking was slower in the pipeline** (laptop-5090, `bench/face_track_pauses.py`, 2 runs of 400 frames,
  OpenCV 8 threads): 7.9 ms back to back. With a 0.6 s pause every 16 frames (the old wait for MuseTalk) it took
  9.3-9.4 ms; single-threaded, 15.5-15.6 ms against 10.2-11.3, on the same P-cores. The cause is the CPU clocking down
  while idle: a fixed busy loop runs 1.8-2.5× slower for at least 0.15 s after a 0.2-0.6 s pause. The occlusion model
  between frames made it 9.5-9.7 ms, because onnxruntime's worker threads spin on cores after each call. Single-threaded
  that was 17.9-18.1 ms, partly moved to E-cores. With spinning off it took 7.4-7.9 ms.
  An earlier probe with OpenCV at 24 threads showed no spinning effect (8.85 vs 8.74 ms), which is why the first draft
  said spinning was not the cause.
  laptop-3060's 33.8 ms (T13, before the occlusion stage existed) was not re-measured. The pause effect is the likely
  cause there too, but that is unverified.
- `OcclusionDetector(spinning=False)` is new; the default is unchanged, so T17's timing test runs as before. The render
  uses it (laptop-5090): face tracking 10.6-10.8 ms against 11.0 with spinning, occlusion 12.8-12.9 against 11.4, and fps
  unchanged. It is kept because those stages are not the limit, and spinning ties up cores that AceStudioML will need.
- `bench/gpu_contention.py` (laptop-5090, 25 s per phase): MuseTalk ms per frame alone 37.71; beside the blend 37.83;
  the blend at lower priority 37.68; beside 3 CPU threads of tracking + occlusion 37.84; alone again 37.80. SM clock
  1821-1838 MHz, 141-146 W. So the other stages barely slow MuseTalk. With every frame generated, the GPU itself caps the
  pipeline at about 26.5 fps.
- Not used (laptop-5090, MuseTalk batch 16): `cudnn.benchmark` (37.60 vs 37.48 ms/frame, identical output);
  channels-last VAE weights (39.4 ms, and the output changes by up to 8 levels).
- VRAM peak 7824 MiB torch reserved (laptop-5090; budget 20480). The threads keep about 100 frames in RAM (roughly 0.3
  GB, not measured), not on the GPU.
- **Not run on laptop-3060.** It uses batch 8 there and should be limited by MuseTalk at about 11 fps (T11), not 6.6.
- For live: batch 16 waits 0.64 s to fill. MuseTalk slowed by 4 % over these 2 minutes as the GPU warmed; a longer
  stream was not measured.
- Added: `sidecar/stages.py`, `tests/test_stages.py` (4 tests, CPU only), `bench/face_track_pauses.py`,
  `bench/gpu_contention.py`. Changed: `tools/render_lipsync_preview.py`, `sidecar/occlusion.py`. No new packages or
  models. All 108 tests pass (laptop-5090). No other runner started a run during this one.

## T20 Lip-sync preview with the covered-mouth switch: done (2026-12-09, second attempt with Jun's changed check)

- **Check passed** (laptop-5090): `python tools/render_lipsync_preview.py` exit 0 (`PASS`), `source_frames=3000
  output_frames=3000`, per-stage timings printed, **`labelled_covered_kept=1.000`** (>= 0.95) and
  **`labelled_clear_kept=0.010`** (<= 0.05). One check run. `tests/occlusion_labels.json` is unchanged.
- Scoring (new in `tools/render_lipsync_preview.py`): per output frame the blend thread records the share of generated
  picture (0 = camera picture; no face counts as camera). Labelled `covered` frames count as kept when that share is
  < 1 (fully or fading); labelled `clear` frames count as kept only when it is 0. Frames in no range are not scored.
  The script's PASS now also needs both limits, not only the frame counts.
- Also printed, from the hand switch alone (ad-lib frames not counted as camera): `labelled_covered_kept_switch_only=1.000`,
  `labelled_clear_kept_switch_only=0.001`. So the 1.0 % in the first number is almost all ad-lib frames inside `clear`
  ranges (the camera picture is correct there), not wrong hand detections.
- Unchanged from T20/T22 (laptop-5090): `covered_frames=163`, `covered_fade_frames=72`, `covered_0:21-0:23=22` (T17's labels
  mark 19 of those 50 frames covered), face detected 3000/3000, 2814 frames dubbed. The re-render is pixel-identical to
  `out/lipsync_preview_t20.mp4` (`psnr_vs_t20=inf`), so the video did not change; only the scoring is new.
- Speed (laptop-5090, this run): `pipeline_fps=27.8` (T22: 27.1), MuseTalk 35.2 ms per source frame (37.25 per generated
  frame), wall clock 36.0 ms per frame. VRAM peak 7824 MiB torch reserved (budget 20480).
- Added/changed: `tools/render_lipsync_preview.py` only. No new packages or models. All 108 tests pass (laptop-5090).
- Not run on laptop-3060.

## T23 Language setting for the dub pipeline: done (2026-12-09)

- **Check passed** (laptop-5090): `pytest -q` 138 passed, 2 skipped (the two new tests that read `out/script_zh.json` /
  `out/script_zh_fit.json` skip until T24/T26 make them). `python bench/fit_bench.py` and `python bench/fit_bench.py --lang ko`
  both print `placements=90`, `out_of_range=4`, `late_over_0.5s=2` (and `before (tts_ko): placements=90 out_of_range=34
  late_over_0.5s=7`, as before). One check run. The work was started in a run that hit the usage limit before its check;
  this run reviewed it and ran the check.
- New `sidecar/languages.py` (no torch): a `Language` interface with `instruction`, `spoken_form`, `syllables` /
  `is_spoken`, `units_per_s` (speaking-rate limits), the faster-whisper code, and `paths` (every language-dependent output
  file). `Korean` holds what was in `sidecar/tts.py`, unchanged; `Mandarin` is new. `ko` keeps every old file name
  (including `dub_mix.wav`, `dub_placements.json`, `lipsync_hands_t20.jpg`, `tts_check.json`); `zh` uses the `_zh` names
  from the task, plus `lipsync_hands_zh.jpg` and `tts_check_zh[_fit].json`. `stale_fit_audio` moved there from
  `tools/render_dub_preview.py` so `bench/fit_bench.py` no longer imports the Korean fit tool.
- `sidecar/tts.py`: `CloneTTS(lang)` (each language registers its own speaker id, because CosyVoice stores the
  instruction with the speaker); `KoreanTTS` stays as the Korean subclass, and `spoken_form`, `syllables`,
  `speech_problem` take an optional `lang` defaulting to `ko`.
- Mandarin `spoken_form`: numbers read in Chinese (`39.99英镑` → 三十九点九九英镑, `2年` → 两年, `100单` → 一百单, `200` → 两百,
  `25,000` → 两万五千, `1005` → 一千零五, `50%` → 百分之五十). A lone 2 becomes 两 only before a measure word in a fixed list
  (年, 个, 小时, 英镑, 杯, 单 ...) and not after 第. `BrewMate` and `USB-C` stay in Latin letters (CosyVoice 2 reads English
  inside Mandarin; T25 will show whether that holds). Syllables = Chinese characters. Speaking-rate limits for Mandarin
  are the same 2–9 units/s as Korean for now; T25 should check them against real takes. The instruction
  (`请用普通话朗读这句话。`) is a first guess worded like the Korean one; T25 chooses between it and cross-lingual mode.
- `--lang ko|zh` (default `ko`) in `bench/tts_bench.py`, `tools/check_tts.py`, `bench/fit_bench.py`,
  `tools/render_dub_preview.py`, `tools/render_lipsync_preview.py`. Placement keys are `mandarin_start/end` for `zh`
  (`korean_start/end` unchanged). `psnr_vs_t20` prints `n/a` for `zh` (the T20 reference is Korean). With no Mandarin
  files yet, the `zh` runs stop with a message and exit 1 (checked for `fit_bench` and `render_lipsync_preview`).
- Tests: Mandarin cases added to `tests/test_tts_text.py` as new tests (26 `spoken_form` cases, character counting,
  `speech_problem`, Korean-is-default, path names); the existing tests are unchanged.
- No Korean output was re-rendered. No new packages or models.
- **Note for Jun:** viewers in mainland China fall under China's own rules for labelling AI-generated content. Not
  researched or decided here (as the task says); the Mandarin previews will carry the same "AI-generated" label as Korean.
- Not run on laptop-3060 (nothing in this task depends on VRAM).

## T24 Mandarin script (draft for human review): done on the 2nd check run (2026-12-09)

- **Jun: `out/script_zh.json` needs a Mandarin review before it is used.** It is a draft written by Claude
  (Simplified characters, warm 直播带货 tone), and every line has `needs_review: true`. No translation model was downloaded.
- The wording lives in `tools/make_script_zh.py` (committed, since `out/` is git-ignored), like `tools/make_script_ko.py`.
  It will not overwrite an existing `out/script_zh.json` without `--force`; `--force` discards review edits.
- **Check passed** (laptop-5090; no GPU used): `pytest -q tests/test_script_zh.py` 7 passed (70 lines, one entry each,
  Chinese present, every number in `en` in `zh`, every price in pounds as `<number>英镑`, `BrewMate` kept on lines 4 and 42,
  every Chinese character in GB2312). The first run failed only in the test's own self-check (`test_checks_catch_mistakes`
  used `英镑` in a sample meant to have no Chinese); that sample was fixed, the checks on the script did not change.
  T23's `test_zh_script_has_no_digits_left` now runs on the real file and passes (`tests/test_tts_text.py` 46 passed,
  1 skipped for `script_zh_fit.json`). The test does not judge translation quality.
- Please look at these in the review:
  - **Prices** (stay in pounds, digits, no conversion): line 42 原价59.99英镑, 43 只要39.99英镑, 44 直降20英镑 / 便宜了三分之一,
    66 直播价39.99英镑.
  - **Promises**: 45 and 65 free travel pouch for the first 100 orders (前100单); 49 包邮 for all orders tonight; 50 3到5个工作日
    delivery; 51 2年质保; 52 30天内退货, 全额退款; 56 库存有限; 63 spare burrs sold in our store (备用刀盘). All of these must be
    true for buyers in China before use.
  - **Changed or interpreted wording** (meaning kept, but check):
    - 2 "live deals" → 直播间的福利 ("live-room perks"); 69 "next live deal" → 下次直播福利.
    - 11, 12, 63 "conical burrs" → 锥形刀盘 (common term for grinder burrs); 12 "blade grinders" → 刀片式磨豆机.
    - 15 espresso → 意式浓缩; 16 French press / cold brew → 法压壶 / 冷萃; 17 pour-over / filter → 手冲 / 滴滤咖啡.
    - 47 "sage green" → 鼠尾草绿 (literal colour name; match the shop's colour name).
    - 53, 67 "yellow shopping bag" → 黄色购物袋; on Chinese platforms the button is often called 小黄车. Match the real button.
    - 59 "brewer" → 冲煮器 (generic); 64 "any app" → 任何应用.
    - 66 "ends when the stream ends" → 直播一结束就没有了 ("gone once the stream ends").
    - 67 "to get yours" → 把它带回家吧 ("take it home"), a common live-selling phrase.
    - 47 "three colours" uses 三种 in characters (the English has no digit there either); 44 "a third" is 三分之一.
  - `BrewMate` and `USB-C` (line 22) stay in Latin letters; T25 will show how CosyVoice 2 reads them inside Mandarin.
- Mandarin is likely shorter than English when spoken; line lengths were not compared with the English timing (that is T26).
- **Note for Jun (repeat from T23):** viewers in mainland China fall under China's own AI-content labelling rules; not
  researched or decided here.

## T25 Mandarin TTS with the cloned voice: done (2026-12-09)

- **Jun: please listen to `out/tts_zh/` before relying on it.** Nobody has heard the audio; everything here is measured
  by machine (Whisper and speaking rate).
- **Check passed on the first run** (laptop-5090): `python bench/tts_bench.py --lang zh` → `failures=0`, `RTF=0.162`
  (limit 0.5; overall 0.157, worst line 0.283; 70 lines, 319.7 s of audio in 50.1 s, no line needed a retry, peak
  whole-GPU memory 5143 MiB of the 20480 MiB budget). `python tools/check_tts.py --lang zh` → mean character error
  **0.024** (limit 0.10), median 0.000, **0 lines over 0.30** (worst 0.227, line 16).
- **Mode choice: cross-lingual.** `tools/try_tts_modes.py` (new) said the 10 hardest lines (the Latin names on 4, 22, 42,
  then the longest lines with numbers: 66, 43, 52, 44, 8, 45, 20) with 2 seeds per mode, same voice prompt as Korean
  (laptop-5090):

  | mode | takes | broken 1st takes | failed | mean CER | max CER | median chars/s | RTF |
  |---|---|---|---|---|---|---|---|
  | instruct (`请用普通话朗读这句话。`) | 20 | 0 | 0 | 0.021 | 0.176 | 4.58 | 0.172 |
  | cross-lingual | 20 | 0 | 0 | 0.011 | 0.111 | 3.66 | 0.164 |

  Both are clean (unlike Korean, where cross-lingual broke 15 of 20 hard lines). Cross-lingual read slightly better and
  speaks slower; against the first English reading of the same lines, the takes were a median 0.67× the English length
  (instruct 0.54×), so the slower mode leaves less to stretch in T26. Instruct may sound livelier; only listening can
  say. In both modes the LLM does not hear the prompt audio, so voice similarity should be the same (not measured).
- Code: `Language.tts_mode` (Korean `instruct`, unchanged; Mandarin `cross_lingual`) and a `mode` argument in
  `CloneTTS`. `tools/check_tts.py` now has `transcribe` / `char_error` helpers (same scoring as before). New test
  `test_tts_mode_per_language`. `pytest -q`: 146 passed, 1 skipped (before the new test).
  Korean is unchanged: `python bench/fit_bench.py` still prints `placements=90`, `out_of_range=4`, `late_over_0.5s=2`.
- Whole script (laptop-5090): 2.23–6.20 characters per second, median 3.86, inside the 2–9 limits of `speech_problem`.
- How it says the hard words (Whisper's reading, so check by ear): `BrewMate` was heard as "realmade" / "Rate";
  prices came back as digits (59.99英镑, 39.99英镑), so they are said as numbers. Worst lines: 16 (往右拧 → 黄又宁, 法压壶 → 法压糊,
  冷萃 → 冷脆), 47 (鼠尾草绿 → 熟维藏绿, an unusual colour name), 21 (够冲 → 构成), 15 (细研磨 → 细颜末). Listen to these first.
- Whisper sometimes writes Traditional characters (清潔, 礦泉水, 英鎊); each counts as an error, so the CER is slightly
  pessimistic.
- **For T26:** `python bench/fit_bench.py --lang zh` on `out/tts_zh/` (laptop-5090): `placements=90 out_of_range=38
  late_over_0.5s=3` (Korean T9 baseline was 92/36/7).
- No new models or packages (CosyVoice 2 and faster-whisper `medium` as in Licences). Not run on laptop-3060
  (TTS peaked at 5143 MiB whole-GPU here, with about 1.9 GB used by other programs before the start).

## T26 Mandarin lines that fit the English timing: done (2026-12-09)

- **Jun: please review the 33 reworded lines** in `out/script_zh_fit.json` and listen to `out/tts_zh_fit/`. The wording
  is Claude's and nobody has heard the audio. `out/script_zh.json` was not written.
- **Check passed on the first run** (laptop-5090):

  | `python bench/fit_bench.py --lang zh` (laptop-5090) | placements | out_of_range (limit 18) | late_over_0.5s (limit 2) |
  |---|---|---|---|
  | T26 start: `out/tts_zh/` (T25 draft) | 90 | 38 (10 too long, 28 too short) | 3 (largest delay 1.28 s, line 36) |
  | T26 result: `out/tts_zh_fit/` | 90 | **3** (1 too long, 2 too short) | **0** (largest delay 0.39 s, line 3) |

  `pytest -q tests/test_script_zh_fit.py` 8 passed. `python tools/check_tts.py --lang zh --fit` (laptop-5090): 70 lines,
  mean character error **0.021** (limit 0.10), median 0.000, **0 lines over 0.30** (worst 0.154, line 16).
- Added `tools/make_script_zh_fit.py` (holds the new wording in `FIT`; writes the JSON and the audio, same behaviour and
  options as the Korean tool: keeps lines a person changed in `out/script_zh.json`, will not overwrite a hand-edited
  `out/script_zh_fit.json`, `--audio-only`, `--force`) and `tests/test_script_zh_fit.py` (every check of
  `tests/test_script_zh.py` on the new file, plus: same numbers and Latin names as the draft, changed lines keep
  `needs_review: true`). Nothing else changed; no new packages or models.
- How: Mandarin was mostly too short (T25: a median 0.67× the English), so 24 lines got fuller phrasing and 9 long ones
  were shortened. Candidates were synthesized with the line's own seed and scored by length against every English reading
  of the line and by Whisper (3 rounds, about 100 takes; scratch script `out/try_t26.py`, not committed). The 37 unchanged
  lines came out bit-identical to `out/tts_zh/`. Total Mandarin audio went from 319.7 s to 350.5 s; 2.43–6.04 characters
  per second, median 3.79.
- **Still out of range (no single length fits):** line 1 (read 8.42 s at the start and 4.5 s at 7:37; fitted to the
  opening, so the second reading is played at 0.8× and pushes line 3 by 0.39 s), line 15 (17.5 s with a pause mid-line,
  and 5.4 s; fits the second), line 51 (2.4 s and 4.8 s; unchanged, fits the first). Korean has the same three.
- Surprises: length follows pauses more than characters. For line 1 a 21-character wording took 7.12 s and a
  30-character one 5.08 s; for line 14 two 17-character wordings took 3.56 s and 7.12 s. One candidate for line 44 came
  out as gibberish (Whisper character error 0.96) at a normal length, which `speech_problem` cannot catch; only the
  Whisper check found it.
- **Review these in particular:**
  - **Prices** (same numbers, still `英镑`): 42 `这款BrewMate的原价，也就是平时的价格，是59.99英镑` (adds "that is, the usual
    price"); 43 `但是呢，今晚只在这场直播里，价格只要39.99英镑！`; 44 `直接降价20英镑，相当于比原价整整便宜了三分之一！`.
  - **Promises:** 45 free travel pouch for the first 100 orders (now `前100单的朋友`, with `而且还有福利` "there's another
    perk"); 49 free shipping on all orders tonight; 50 `下单以后，一般3到5个工作日就能送到` ("after you order"); 52 30-day
    return with full refund (`而且是全额退款`); 65 pouch only for the first 100 orders; 56 now `库存真的有限，大家千万不要犹豫`
    ("stock really is limited, don't hesitate"): stronger urgency, must be true.
  - **Added words:** 2 `关注按钮` (follow *button*, as in the English); 4 `给大家看一下` ("let me show you"); 9 `大家看`
    ("look"); 10 `马上停下来` ("stops right away", a small product claim); 21 `刚好` ("just enough"); 47 the colours as
    `第一种是黑色，第二种是银色，还有就是鼠尾草绿` ("the first is black, the second silver, and then sage green"); 58 adds
    order words (先/再/然后); 64 says `不用` twice ("No, no app needed").
  - **Dropped or changed:** 3 drops the repeated `特别`; 29 `千万别用水冲` ("never rinse it with water") instead of "don't
    put it under the tap"; 35 `经常旅行的话，住酒店、去露营都很合适` drops "you" and "it"; 60 `闻闻` without `这个味道`; 61
    `每天` for "every single day"; 67 `现在就点黄色购物袋下单吧！` ("tap the yellow bag now and order") instead of
    `把它带回家吧`.
  - **Listen first** (Whisper's reading): 16 (法压壶 → 法压弧, 冷萃 → 冷脆, 研磨 → 研膜), 15 and 13 (研磨/磨 heard as 颜末/膜),
    47 and 48 (鼠尾草绿 → 熟维草绿). `BrewMate` (4, 42) is still heard as "Bluemate" / "broomate".
- The wording is fitted to this one recording's pace, as with Korean (T16).
- `python bench/fit_bench.py --lang ko` still prints `placements=90`, `out_of_range=4`, `late_over_0.5s=2`; no Korean file
  was written. `pytest -q`: 156 passed (laptop-5090), with T23's `test_zh_script_has_no_digits_left` now running on
  `out/script_zh_fit.json` instead of skipping.
- The Mandarin previews do not exist yet (T27). Not run on laptop-3060 (TTS needs the same memory as T25).

## T27 Mandarin dub and lip-sync previews: done (2026-12-09)

- **Check passed on the first run** (all numbers laptop-5090, VRAM budget 20480 MiB):
  - `python tools/render_dub_preview.py --lang zh` exit 0: `audio_dir=out/tts_zh_fit`, `placements=90`, `out_of_range=3`,
    `late_over_0.5s=0`, `adlib_dubbed=0`; `out/dub_preview_zh.mp4` has 14969 frames at 25 fps (all of them), the same label
    as Korean, h264_nvenc, 105.6 s to render; video 598.760 s, audio 598.760 s.
  - `python tools/render_lipsync_preview.py --lang zh` exit 0: `source_frames=3000 output_frames=3000`,
    `out/lipsync_preview_zh.mp4`, `out/lipsync_hands_zh.jpg`.
  - SHA-256 of `out/dub_preview.mp4` (`bc27b756…`) and `out/lipsync_preview.mp4` (`dd99a0c2…`) are the same before and
    after. No Korean file was written.
- **Speed** (laptop-5090): Mandarin `pipeline_fps=25.9` (3000 frames in 115.7 s) against Korean T22 27.1 and T21's run of 27.8.
  Per stage ms/frame: decode 3.95, face_track 10.70, occlusion 12.39, MuseTalk 37.65 (39.88 per generated frame, 2832 frames
  in 177 batches of 16), blend 19.79, encode 0.74; wall clock 38.57. MuseTalk is busy 97.6 % of the time, so it is the limit;
  headroom to 40 ms per frame is 1.4 ms. The 1.2 fps gap to Korean is probably machine noise (the Mandarin run was the first
  after a 105 s NVENC render and a 45.7 s model load; the work per frame is the same). Margin over 25 fps is thin: if a
  later run drops below 25, run it again before counting it as a failure, as for T18. `vram_peak_torch=7824MiB`. Not run
  on laptop-3060.
- **Switch** (same as Korean): `face_detected=3000/3000`, `dubbed_frames=2814` (the ad-lib frames keep the camera picture,
  as in Korean), `covered_frames=163`, `covered_fade_frames=72`, `covered_0:21-0:23=22`,
  `labelled_covered_kept=1.000`, `labelled_clear_kept=0.010`.
- **Sheet:** `out/lipsync_zh_sheet.jpg` (2160×1280; camera above, preview below, 6 frames from lines 1, 4, 7, 9, 12, 15 at
  6.4, 25.6, 47.5, 59.2, 80.4 and 101.1 s, each the loudest frame of its line where the preview differs from the camera).
  Made by the new `tools/make_lipsync_sheet.py --lang zh` (reads only). I looked at the sheet.
- **Mouth shapes compared with Korean** (first 2 min, the lower half of the tracked face box, grey, 128×64):
  mean difference preview-to-camera 3.80 (Mandarin) and 3.81 (Korean); mean frame-to-frame mouth motion 3.17 for both;
  Mandarin against Korean preview 1.61 on average, above 3 in only 3.5 % of the frames. So the amount of mouth movement
  and the look of the blend are the same, and the shapes differ only where the two languages' sounds differ. I found
  nothing specific to Mandarin. On the sheet: the mouth opens and closes with the sound (line 1 at 6.4 s: closed in the
  camera, open in the preview), the pasted mouth is a little smoother and lighter than the skin around it (clearest at
  80.4 s, line 12); I did not compare this with the Korean sheet by eye, only by the numbers above. I did not check whether the shapes fit Mandarin tones or sounds
  (no one has listened or watched at speed): Jun should watch `out/lipsync_preview_zh.mp4`.
- Added only `tools/make_lipsync_sheet.py`. No new models or packages. The scratch script `out/probe_t27.py` (the
  comparison above) is not committed. Mainland China's own labelling rules for AI-generated content apply to the Mandarin
  stream; not researched or decided here (see Phase G).

## T28 Lip-sync quality bench: done (2026-12-10)

- **Check passed on the first full check run.** All numbers measured on laptop-5090 (VRAM budget 20480 MiB):
  - `python bench/lipsync_quality.py` (Korean, `out/lipsync_preview.mp4`) exit 0: `frames_scored=545` (far 180, mid 326,
    near 39; crop side 317–570 px), `sharpness_far=0.279`, `sharpness_mid=0.190`, `sharpness_near=0.135`,
    `sharpness_all=0.219`, `seam=0.933`, `LSE-C=2.846`, `LSE-D=10.047` (offset −1 frame). `sharpness_near` < `sharpness_far`:
    the bench sees the problem. Sharpness against face size: correlation −0.49 (Jun's measurement: −0.41, and 0.29 / 0.21 / 0.15
    in slightly different bins). 108 s.
  - `python bench/lipsync_quality.py --lang zh` exit 0: `frames_scored=545`, `sharpness_far=0.279`, `sharpness_mid=0.187`,
    `sharpness_near=0.131`, `sharpness_all=0.221`, `seam=0.933`, `LSE-C=2.840`, `LSE-D=10.320` (offset −1). 109 s.
  - `pytest -q tests/test_lipsync_quality.py`: 6 passed. The whole suite: 162 passed.
- **What is new:** `bench/lipsync_quality.py`, `sidecar/lipsync_quality.py` (sharpness and seam), `sidecar/syncnet.py`
  (SyncNet network and the LSE scoring rebuilt from `syncnet_python`; that repo is not imported), `tools/setup_syncnet.py`
  (pinned source to `third_party/`, weights to `models/syncnet/`), `tests/test_lipsync_quality.py`, and
  `python_speech_features==0.6` in `requirements.txt` (installed with `tools/setup_env.py`, `env=OK`). Outputs:
  `out/lipsync_quality_ko.jpg` / `_zh.jpg` (3 smallest and 3 largest faces, camera above, preview below; I looked at
  them: the near-face mouths are clearly smeared, sharpness 0.08–0.11) and `out/lipsync_quality_<lang>.json` (every
  scored frame, every SyncNet run) for T29 to compare against.
- **Which frames count:** the bench makes the render's decision again from the camera picture (face box, dub weights,
  covered-mouth switch): 2730 frames fully generated, 84 fading, 186 on the camera picture, the same counts as the
  render printed in T27. As a check, the median difference preview-to-camera in the mouth area is 8.86 in the scored frames
  and 1.09 in frames it says kept the camera picture (re-encoding only), so the decision matches the video.
- **SyncNet scores are low, and need care in reading.** The preview's lip sync scores LSE-C 2.85 / LSE-D 10.05 (Korean) and
  2.84 / 10.32 (Mandarin). The same frames of the camera picture with the English audio score 5.40 / 7.91 (offset +2 frames),
  so the scoring works and real speech scores about twice as confident. Against the dub voice alone instead of the mix with
  the ducked English (`--audio out/dub_voice_ko.wav`): 2.87 / 9.74, about the same, so the ducked English is not the cause.
  Published MuseTalk numbers are higher, but on English test sets: SyncNet was trained on English, and I cannot tell from
  these numbers how much is Korean/Mandarin against English, and how much is weak mouth movement. Use them to compare
  renders (T29: within 0.3 of this baseline), not as an absolute judgement. Lip timing still needs a person watching.
- **Seam measure, and what 1.0 means here.** `seam=0.933`: the change across the mask outline (where the mask crosses 0.5,
  a ring of ±1.2 % of the crop side) is a little lower in the preview than in the camera picture, because the pasted mouth
  has less skin texture. My first version (a wide ring over the whole fade) hardly reacted to edges: a hard 25-level step
  scored only 1.29, because the chin line and stubble in the ring dominate. With the narrow ring, on camera frames with a
  synthetic patch (medians, 24 frames): hard 25-level edge 1.93, the same fading with the mask 1.28, hard 10-level edge 1.23,
  a blurred inside 0.91. So T29's `seam ≤ 1.5` allows a soft colour mismatch and catches a hard edge of about 15–20 levels or
  more. The seam uses `Blender.alpha` as the mask: if T29 changes the mask, the bench must be given the new one.
- Surprising: the mouth area is just as soft for Mandarin as for Korean (the same frames, nearly the same numbers), which fits
  T27's finding that the two languages differ only in mouth shape.
- New model: SyncNet (evaluation only), see Licences; **flagged**: no licence is stated for its weights. Scratch scripts
  `out/probe_t28_*.py` and `out/t28_ko_dubvoice.log` are not committed.

## T29 Paste only the moving mouth, and sharpen it by how much it is enlarged: done (2026-12-10)

- **Check passed** (all numbers laptop-5090, VRAM budget 20480 MiB). Baseline: the previews T28 measured, copied first to
  `out/lipsync_preview_before_t29.mp4` and `out/lipsync_preview_zh_before_t29.mp4` (byte-identical, SHA-256 `dd99a0c2…` and
  `bdd6318c…`) and scored again with the final bench (the same numbers as T28, to the last digit).

  | laptop-5090 | Korean before | Korean after | Mandarin before | Mandarin after | check |
  |---|---|---|---|---|---|
  | `sharpness_far` (< 400 px) | 0.279 | 0.594 | 0.279 | 0.591 | |
  | `sharpness_mid` (400–460 px) | 0.190 | 0.546 | 0.187 | 0.547 | |
  | `sharpness_near` (> 460 px) | 0.135 | **0.434** | 0.131 | **0.445** | ≥ 0.30 |
  | `sharpness_all` | 0.219 | **0.550** | 0.221 | **0.548** | ≥ 0.35 |
  | sharpness vs face size (correlation) | −0.49 | −0.27 | −0.48 | −0.24 | |
  | `seam` | 0.933 | **0.981** | 0.933 | **0.977** | ≤ 1.5 |
  | LSE-C | 2.846 | **2.737** (−0.109) | 2.840 | **2.658** (−0.182) | ≥ before − 0.3 |
  | LSE-D | 10.047 | **10.053** (+0.006) | 10.320 | **10.314** (−0.006) | ≤ before + 0.3 |
  | `pipeline_fps` | 27.8 (T20) | **26.9** | 25.9 (T27) | **27.7** | ≥ 25 |

  Both renders print `source_frames=3000 output_frames=3000` and `PASS`; 545 frames scored in each bench run (39 of them
  near). `pytest -q`: 172 passed (162 before, plus the 10 new tests below). One check run.
- **The mouth mask** (`sidecar/blend.py`, `MouthShape`, `measure_mouth`, `MouthShaper`): it is fitted to every frame
  instead of using T12's fixed lower-face outline. The solid part starts around the camera's lips: YuNet's two mouth corners
  in this frame give the centre, the angle and the mouth width w, and the solid part reaches 0.56 w to each side, 0.18 w up and
  0.30 w down. It then grows over every blob where the generated crop differs from the camera crop by ≥ 24 levels (after a
  2 px blur, minus the overall colour shift) **and touches the lips**: an open mouth, teeth, or the jaw in another place. It grows
  5 px past each blob and at most to 0.85 w / 0.45 w / 0.95 w. Changes that do not touch the lips (the face outline, a hand) are
  ignored. It fades to 0 over 10 crop px (smoothstep). In time: One-Euro on position, width and angle; the reach grows at
  once (so the camera's own mouth never shows at the edge) and shrinks by at most 0.04 w per frame (no flicker). It is
  causal, so it works live. I used the camera's landmarks plus the pixel difference, not landmarks on the generated crop: YuNet on a
  256 px generated mouth would add a detector run per frame and give no more than the difference does. The colour match is
  kept: it is compared in a ring at 0.85–1.4 of the new outline. Over every blended frame the mask covers a median **38 %** of
  the fixed outline's area (p90 48–49 %; max 94 % Korean, 60 % Mandarin, on a wide-open jaw), and its lowest point is at crop y 217 (median; the chin is near 246).
  The frames with no face hold the last mask. The occlusion detector still looks inside the larger fixed outline, so it is unchanged.
- **Sharpening by enlargement:** unsharp mask (σ 1 crop px) on the generated crop before it is enlarged, amount
  1.5 × (side / 256 − 1), capped at 2.5: 0.36 at the smallest face (317 px), 1.84 at 570 px; median 0.90 over the clip.
  How much each part gives (a scratch probe, 286 frames of the Korean clip through the same NVENC settings; `sharpness_near` /
  `sharpness_all`): old blend 0.123 / 0.243, new mask without sharpening 0.387 / 0.483, new mask with sharpening 0.437 / 0.541. So
  most of the gain is skin, stubble and chin from the camera inside the bench's mouth area, and sharpening adds about 0.05.
- **The rest of the render is unchanged** (both languages): face 3000/3000, 2814 frames dubbed, 186 on the camera picture,
  `covered_frames=163`, `covered_fade_frames=72`, `covered_0:21-0:23=22`, `labelled_covered_kept=1.000`,
  `labelled_clear_kept=0.010`, the same label, dub track and batch 16. Korean `psnr_vs_t20=41.52` dB (it was `inf`
  before T29, because the mouth is now pasted differently, as intended; frames at 0:10 / 0:30 / 1:00 / 1:30: 44.05 / 45.44 / 42.26 / 41.52).
  The Korean render ran twice on the same code with identical output (the same PSNR numbers). `vram_peak_torch=7844MiB`.
- **Speed** (laptop-5090): MuseTalk is still the limit (busy 97–98 %). The blend stage is 24.9 ms/frame Korean and 22.9 Mandarin
  (T22: 19.5, mostly waiting behind MuseTalk on the GPU). Fitting the mask takes 2.96 / 2.65 ms of that (CPU). The two
  tables are made on the CPU at crop size and resampled with the crop, to keep the number of small GPU steps low. Wall
  clock 37.2 ms per frame Korean, 36.1 Mandarin: 2.8 and 3.9 ms of headroom under 40 ms. The interrupted earlier run measured
  Korean at 26.7 fps on the same code, and 27.8 on an earlier draft.
- **Bench change, so the seam is measured where the patch now ends:** the render writes `out/<preview stem>_masks.json` (each
  blended frame's box and mask, full precision). `bench/lipsync_quality.py` uses it when it exists, and the fixed outline
  otherwise, as T28 said it would need. The before videos have no masks file, so their seam is at the fixed outline. That
  path is unchanged (same numbers as T28). Sharpness and SyncNet code are untouched.
- **What I saw on the sheets** (`out/lipsync_leanin_ko_t29.jpg`, `out/lipsync_leanin_zh_t29.jpg`, new tool
  `tools/make_before_after_sheet.py`: 6 largest faces of the scored frames, 490–570 px, 1:1 frame pixels, camera / before /
  after): the chin stubble, the folds beside the mouth and the jaw line are the camera's again, where before they were a smear.
  **The lips themselves are still soft** at 1:1 and the moustache just above the upper lip is still smooth generated skin (it
  is inside the mask). So the patch now looks like a soft mouth on a sharp face, not a soft lower face. T30 is meant to fix this.
- **Watch for:**
  - LSE-C went down by 0.11 (Korean) and 0.18 (Mandarin; 0.12 left before the 0.3 limit). One likely reason: the chin and
    cheeks now come from the camera, and they move with the English speech; the mask only follows the jaw where the
    generated crop differs by ≥ 24 levels. A wider limit gives better sync and less sharpness; I did not test that trade-off.
    Nobody has watched the lip timing yet.
  - The mask settings were tuned by looking at frames from the same first 2 minutes the bench scores. There is no held-out
    clip, so the numbers may be a little optimistic for other footage or another broadcaster.
  - Not run on laptop-3060. Nothing depends on the machine (the same batch, no new GPU memory to speak of), but the blend
    shares the GPU with MuseTalk, so its 6 GB speed is unmeasured.
- **Files:** changed `sidecar/blend.py`, `tools/render_lipsync_preview.py` (fits the mask per frame from YuNet's landmarks of
  that frame, writes the masks file, prints `mouth_shape=` and the sharpening setting) and `bench/lipsync_quality.py`. Added
  `tests/test_mouth_mask.py` (10 tests: nothing changes outside the mask; with an unchanged mouth only the lips are taken, under
  half the fixed outline; a change touching the lips grows the mask up to its limit and one elsewhere does not; no hard edge;
  sharpening grows with enlargement and leaves flat areas alone; grows at once and shrinks slowly; the GPU frame gives the same
  result; the saved masks come back exactly) and `tools/make_before_after_sheet.py`. Re-rendered `out/lipsync_preview.mp4`
  and `out/lipsync_preview_zh.mp4`. No new models or packages. This work started in an earlier run that stopped before the
  Mandarin render; this run checked that code, added the tests and sheets, rendered both languages again and ran the whole
  check. Scratch files in `out/t29/` are not committed.

## T30 Mouth restoration experiment: done, nothing adopted (2026-12-10)

- **Check passed** on the first full check run: `python bench/mouth_restore.py` exit 0, a line for 5 candidates plus the
  T29 reference, `adopted=none` (so no preview was re-rendered and the Korean/Mandarin previews are the T29 files,
  untouched); `pytest -q`: 177 passed (172 before, plus 5 in `tests/test_restore.py`). All numbers laptop-5090, VRAM budget
  20480 MiB, Korean, first 2 min, scored by T28's bench (545 frames, 39 near):

  | laptop-5090 | `sharpness_near` | vs T29 | `sharpness_all` | LSE-C | LSE-D | `seam` | `pipeline_fps` | licence (added) | adoptable? |
  |---|---|---|---|---|---|---|---|---|---|
  | `t29` (reference, rendered again) | 0.434 | | 0.550 | 2.737 | 10.053 | 0.981 | 27.6 (25.8 in the run before) | MuseTalk MIT (HDTF flag) | |
  | `sr`: Real-ESRGAN compact x4, full VAE | **0.461** | +6 % | 0.588 | 2.666 | 10.092 | 0.951 | 25.6 (24.0 / 23.9 in earlier runs) | BSD-3-Clause | no: +6 % < +20 %, fps borderline |
  | `sr_tiny`: the same with TAESD | 0.415 | −5 % | 0.527 | 2.528 | 10.174 | 0.933 | 71.2 | BSD-3 + MIT | no |
  | `tiny`: TAESD alone (control) | 0.394 | −9 % | 0.502 | 2.597 | 10.169 | 0.962 | 72.6 | MIT | no |
  | `size384`: MuseTalk on 384 crops, full VAE | 0.417 | −4 % | 0.504 | **1.029** | **11.940** | 0.881 | 12.7 | – | no: lip sync broken, slow |
  | `size384_tiny`: 384 crops, TAESD | 0.330 | −24 % | 0.459 | **0.905** | **11.770** | 0.922 | 53.6 | MIT | no |

  The rule (TASKS.md): `sharpness_near` ≥ 1.2 × T29 (0.521), LSE-C/LSE-D within 0.3 of T29, `pipeline_fps` ≥ 25, commercial
  licence. No candidate comes near +20 %. The best is `sr` at +6 %.
- **The reference is exact:** `out/restore_t29_ko.mp4`, rendered again with the T29 settings, is byte-identical to
  `out/lipsync_preview.mp4` (SHA-256 `c26d2784…`), and its scores match T29's to the last digit. So the differences in the
  table come from the candidates. Speed varies between runs by ±2 fps (other load on the laptop): t29 measured 25.8 and
  27.6, `sr` 24.0 and 25.6.
- **What I saw** (`out/restore_sheet_ko.jpg`: the 6 largest-face frames, 490–570 px, at 1:1; rows camera, t29, then each
  candidate):
  - `sr` gives slightly crisper lip outlines and teeth edges. It brings back **no skin texture, moustache or stubble**:
    Real-ESRGAN's general model removes noise, so it sharpens edges but cannot add detail that is not in the 256 crop.
    It costs 2.8 ms/frame on the GPU (batch 16), and with the full VAE that leaves no headroom: 24.0–25.6 fps.
  - TAESD makes the mouth softer (−9 %) and lowers LSE-C by 0.14. SR on top of TAESD gets back only half of that (−5 %).
    So the speed TAESD frees up cannot buy a sharper mouth with this SR model.
  - **MuseTalk at 384 does not work:** it draws a doubled, ghosted mouth (two sets of lips, the upper one at the
    moustache), and SyncNet confidence falls from 2.7 to about 1. The model was trained only at 256, so larger crops are
    out of distribution. With the full VAE it is also too slow (78 ms/frame, 12.7 fps, 14.9 GB peak).
  - The generated lips stay pinker, wider and smoother than the camera's at every setting. The limit is the model's
    256 px output and its training data, not the pasting.
- **Why the bar is hard to reach with restoration alone:** since T29, most of the bench's mouth area is already the
  camera picture (the mask covers a median 38 % of T12's outline). Only the lips and the inner mouth are generated, and a
  4× SR of a soft 256 crop has little real detail to recover there.
- **Not tried, and why:** CodeFormer (non-commercial S-Lab licence; worth measuring only to see the ceiling) and GFPGAN
  (whole-face 512 px restoration, a full face pass per frame; likely too slow next to MuseTalk on this GPU, not measured;
  it is also known to change how a face looks). A next step that could work: per-broadcaster fine-tuning (Phase 3 on the whiteboard: a MuseTalk adapter
  trained on Jun's own 256 crops, so the model learns his lip texture and moustache), or a mouth-only SR model trained on
  his face. Either needs training, not a drop-in model.
- **Files:** `bench/mouth_restore.py` (renders every candidate with `tools/render_lipsync_preview.py --out`, scores it with
  `bench/lipsync_quality.py`, applies the adoption rule, writes the sheet; `--only` and `--reuse` for repeat runs; logs per
  candidate in `out/restore_<name>_ko.render.log` / `.quality.log`), `sidecar/restore.py` (Real-ESRGAN compact rebuilt,
  on the mouth band rows 112–256 of each crop only; the mouth mask starts at row 140 or lower on both previews),
  `tools/setup_restore.py` (pinned release file, SHA-256 checked), `tests/test_restore.py`. Changed:
  `tools/render_lipsync_preview.py` (`--vae`, `--size`, `--restore`, `--out`; restore time measured with CUDA events; the
  defaults in `DEFAULT_MOUTH` are T29's), `sidecar/blend.py` (`blend(..., detail=)`: paste from a larger crop, mask and colour
  match still from the 256 crop), `sidecar/lipsync.py` (`MuseTalk(size=)`, and the VRAM estimate and batch sizes scale with
  the crop area; at 256 every batch size is unchanged: 8 on laptop-3060, 16 on laptop-5090). New model: Real-ESRGAN compact
  (BSD-3-Clause, see Licences). Not run on laptop-3060 (with `--restore sr` its batch would be 4).
- This work started in a run that hit the usage limit after 6 minutes (the SR network, the setup script and the render
  options were written then). This run checked that code, fixed the batch-size and timing handling, and wrote the bench and
  tests. Scratch files in `out/t30/` are not committed.
