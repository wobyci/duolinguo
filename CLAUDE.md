# CLAUDE.md — Korean dub + lip-sync prototype (AceStudioML sidecar)

## Goal

Add a Korean version of **scripted live-selling streams** to AceStudioML. The broadcaster speaks English.
Viewers on a second stream hear Korean in the broadcaster's cloned voice, with the broadcaster's lips
re-synced to the Korean audio.

- AceStudioML: Electron + React node-graph app, C/D3D11/CUDA engine, publishes over Millicast WebRTC.
- This repo is a **standalone Python GPU sidecar prototype**. It does not touch the AceStudioML app yet.
  Everything is proven **offline on recorded samples** first.
- Plan board (phases + architecture): https://claude.ai/artifact/6sd7BjXbaRHiLPYJNuMgSF

## Key decisions (already made)

1. **The content is scripted, so most of the work happens before the broadcast.** Translate the script once
   (a human reviews it), then pre-generate the Korean audio for every line in the cloned voice. At runtime, ASR
   only has to find **which script line** is being spoken. That makes it much more accurate, and the extra delay
   is about 1–2 s instead of 3–5 s.
2. **Ad-libs / off-script:** low match confidence → keep the original English audio (or show subtitles only).
3. **Heavy ML never runs in the Electron renderer.** The existing renderer ML nodes (TF.js/WebGL/ONNX
   background removal and YOLO) already drop FPS. All ASR/TTS/lip sync runs in a **separate GPU
   sidecar process**, started by Electron main and connected over IPC. AceStudioML nodes are thin clients.
4. **Frame transport:** local socket (WebSocket on 127.0.0.1:8765) first; shared GPU memory later.
5. **Alignment:** reuse AceStudioML's existing SEI UTC timestamps + NTP offset to line up the dub with
   the delayed video and to measure end-to-end delay.
6. **Lip-sync model:** MuseTalk (designed for real-time use). Not diffusion models (e.g. LatentSync), which are too slow for live.
7. **Per broadcaster:** a small profile (voice clone + optional LoRA adapter for MuseTalk + crop config),
   not a separate full model. About 15 minutes of recording per person.
8. **Compliance:** Korea's AI Basic Act requires a visible "AI-generated" label on this kind of content.
   Written consent from every broadcaster whose face or voice is used. Check every model licence for commercial use.

## Pipeline being proven

```
sample clip ─► VAD (Silero) ─► ASR (faster-whisper, CUDA fp16) ─► script_follower (rapidfuzz match to script line)
script_en.txt ─► script_ko.json (human-reviewed) ─► Korean TTS, CosyVoice 2 voice clone ─► time-stretch (0.80–1.25)
sample clip ─► face track + mouth crop (InsightFace/MediaPipe) ─► MuseTalk ─► feathered GPU blend ─► preview mp4
```

## Phases

| Phase | What | Rough time |
|---|---|---|
| 0 | Set the quality bar: run a recorded clip through a commercial service (BytePlus MediaLive / HeyGen), get Korean viewers to judge it | ~1 week |
| 1 | **Korean voice only** (ship first): `filter.av_delay`, `ml.script_follower`, `audio.dub_player`, 2nd Millicast stream + AI label | weeks |
| 2 | Generic lip sync: face crop → MuseTalk → blend. Budget 1× RTX 4090-class GPU per stream at 720p/25fps | ~2 months |
| 3 | Per-person tuning: voice + MuseTalk adapters per main broadcaster | after 2 |
| Later | Per-person digital human for scripted parts + real product footage, only if lip-sync quality falls short | optional |

## Files in this repo

- `TASKS.md`: 14 night tasks (T1–T14). Each has a **Check** command with a fixed threshold.
  Rules: one task per run; mark `[x]` + commit only when the check passes; never edit checks or thresholds to
  pass; mark `[!]` after 3 failures; never touch `samples/`; pin deps; record model licences.
- `night-run.ps1`: overnight runner for headless `claude -p`. Handles the 5-hour usage limit (parses the reset
  time, sleeps, resumes; ends if the reset is after the stop time), marks a task `[!] STUCK` after 4 runs without
  progress, keeps Windows awake while it runs, and logs to `logs/`. Usage: `.\night-run.ps1 -StopAt "07:00" -Model sonnet`
- `platforms/`: one entry per machine in `machines.json` (GPU name → PyTorch profile + VRAM budget) and one pinned
  PyTorch build per profile (`torch-cu124.txt` for RTX 30/40, `torch-cu128.txt` for RTX 50 / Blackwell). Machines so far:
  `laptop-3060` (RTX 3060 Laptop 6 GB) and `laptop-5090` (RTX 5090 Laptop 24 GB). `requirements.txt` holds the shared packages
  only; `tools/setup_env.py` detects the machine and installs both in one pip call (`--check` verifies, `--show` prints the machine).
- `prepare_samples.ps1`: converts a phone recording into `samples/host_10min.mp4` (720x1280 portrait by default, `-Orientation landscape` for 1280x720; 25 fps),
  copies `samples/script_en.txt`, and cuts `samples/voice_ref_30s.wav` (24 kHz mono).
  Usage: `.\prepare_samples.ps1 -Recording <video> -Script .\script_en.txt -VoiceStart 45`
- `script_en.txt`: 68-line sample selling script for a made-up product (BrewMate coffee grinder) with prices,
  numbers and Q&A lines (needed by the T5/T6 tests).
- Outputs: `out/` (git-ignored), models in `models/` (git-ignored), reports in `NIGHT_REPORT.md`.

## Before the first night run

1. Record about 10 minutes of Jun reading `script_en.txt` to camera: landscape, eye level, front light, quiet room.
   Read it once through, then repeat parts, skip a few lines, and add 2–3 ad-libs.
2. Run `prepare_samples.ps1` and listen to the voice reference once.
3. Environment: on a new machine, add it to `platforms/machines.json`, then run `py -3.11 tools/setup_env.py`
   (Python 3.11 `.venv` with the PyTorch build for its GPU; night-run.ps1 activates it and re-checks it),
   then `tools/setup_cosyvoice.py` and `tools/setup_musetalk.py`. ffmpeg on PATH, branch `night/lipsync` (never push from night runs).
4. Start `night-run.ps1`.

## Morning review

- Read the `## Summary` at the top of `NIGHT_REPORT.md` and the last line of `logs/runner-*.log`.
- Review `out/script_ko.json` (human Korean review needed, especially prices and product names),
  `out/dub_preview.mp4` and `out/lipsync_preview.mp4`.
- Check the Licences section before any commercial use (MuseTalk especially).

## Working conventions

- Deliver complete replacement files, never patches or diffs.
- Prefer GPU (CUDA, fp16) everywhere; every benchmark prints the GPU name.
- Later integration into AceStudioML follows its node pattern: `useXxxLogic.ts` / `XxxNode.tsx` / `XxxProperties.tsx` /
  `index.ts` under `src/nodes/<category>/<NodeName>/`, registered in `registry.ts` (an unregistered node silently
  falls back to the legacy `CustomNode` stub).
