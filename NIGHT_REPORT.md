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

## Licences

- faster-whisper `medium` and `large-v3` (Hugging Face `Systran/faster-whisper-medium` @ `08e178d4`,
  `Systran/faster-whisper-large-v3` @ `edaa852e`, conversions of OpenAI Whisper): MIT per the model cards,
  commercial use allowed.
- Silero VAD, from the `silero-vad` 6.3 package (`silero_vad.jit`, copied to `models/`): MIT, commercial use
  allowed (keep the copyright notice).
