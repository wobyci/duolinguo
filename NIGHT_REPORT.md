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

## Licences

- faster-whisper `medium` and `large-v3` (Hugging Face `Systran/faster-whisper-medium` @ `08e178d4`,
  `Systran/faster-whisper-large-v3` @ `edaa852e`, conversions of OpenAI Whisper): MIT per the model cards,
  commercial use allowed.
- Silero VAD, from the `silero-vad` 6.3 package (`silero_vad.jit`, copied to `models/`): MIT, commercial use
  allowed (keep the copyright notice).
