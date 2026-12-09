"""Offline preview of the dub (voice only), Korean or Mandarin.

Run:  python tools/render_dub_preview.py                       (Korean, fitted lines, out/tts_ko_fit/)
      python tools/render_dub_preview.py --audio-dir out/tts_ko (the first draft, as in T9)
      python tools/render_dub_preview.py --lang zh             (Mandarin, out/tts_zh_fit/)
Needs out/transcript.json, the dubbed wavs and samples/host_10min.mp4.
out/tts_ko_fit/ comes from python tools/make_script_ko_fit.py (Mandarin:
tools/make_script_zh_fit.py).

Each script line the follower finds gets its dubbed wav, stretched towards the
duration of the English line and placed at the English start time. Two dubbed
lines never play at once: if one is still playing when the next is due, the next
waits. The original audio is at -20 dB under the dub; unmatched (ad-lib) speech
stays at full level, even where the end of a dubbed line runs into it.

The video is re-encoded with NVENC so every frame carries the same "AI-generated"
label as tools/render_lipsync_preview.py (sidecar/label.py); 25 fps and the frame
count are kept.

Writes out/dub_preview.mp4, out/dub_voice_ko.wav (the Korean voice alone, on the
clip's timeline), out/dub_mix.wav and out/dub_placements.json. With --lang zh:
out/dub_preview_zh.mp4, out/dub_voice_zh.wav, out/dub_mix_zh.wav and
out/dub_placements_zh.json, whose start/end keys are mandarin_start/mandarin_end
(korean_start/korean_end for Korean).

Prints, besides the T9 figures:
  audio_dir       which dubbed wavs were used
  out_of_range    placements whose stretch ratio was clamped to 0.80-1.25 (as bench/fit_bench.py)
  late_over_0.5s  dubbed lines starting more than 0.5 s after the English one (as bench/fit_bench.py)
  adlib_dubbed    placements whose English span overlaps ADLIB_SPANS of bench/follower_latency.py
"""

import argparse
import json
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "bench"))

import numpy as np  # noqa: E402
import soundfile  # noqa: E402
import soxr  # noqa: E402

from follower_latency import ADLIB_SPANS  # noqa: E402
from sidecar import languages  # noqa: E402
from sidecar.label import add_label  # noqa: E402
from sidecar.script_follower import follow, load_script  # noqa: E402
from sidecar.stretch import stretch  # noqa: E402

VIDEO = ROOT / "samples" / "host_10min.mp4"
OUT_DIR = ROOT / "out"
DEFAULT_AUDIO_DIR = OUT_DIR / "tts_ko_fit"     # Korean; each language's is languages.get(code).paths.tts_fit
SAMPLE_RATE = 48000  # the sample clip's own rate
FPS = 25

DUCK_GAIN = 10 ** (-20 / 20)
# Fade into and out of the ducked level. It lies inside the ducked stretch, so
# unmatched speech is never touched.
RAMP_S = 0.04
# Pause kept between two dubbed lines when the second one has to wait.
MIN_GAP_S = 0.10
MAX_PEAK = 0.98
MAX_DURATION_DIFF_S = 1.0
LATE_S = 0.5


def probe_durations(path: Path) -> dict[str, float]:
    """Return {"video": seconds, "audio": seconds} as ffprobe reports them."""
    output = subprocess.run(
        ["ffprobe", "-v", "error", "-show_entries", "stream=codec_type,duration", "-of", "json", str(path)],
        check=True, capture_output=True, text=True,
    ).stdout
    return {s["codec_type"]: float(s["duration"]) for s in json.loads(output)["streams"]}


def video_info(path: Path) -> tuple[int, int, str]:
    """(width, height, avg_frame_rate) of the first video stream."""
    out = subprocess.run(
        ["ffprobe", "-v", "error", "-select_streams", "v:0",
         "-show_entries", "stream=width,height,avg_frame_rate", "-of", "json", str(path)],
        check=True, capture_output=True, text=True).stdout
    stream = json.loads(out)["streams"][0]
    return stream["width"], stream["height"], stream["avg_frame_rate"]


def frame_count(path: Path) -> int:
    """Video packets in the file (one per frame for these clips)."""
    out = subprocess.run(
        ["ffprobe", "-v", "error", "-select_streams", "v:0", "-count_packets",
         "-show_entries", "stream=nb_read_packets", "-of", "csv=p=0", str(path)],
        check=True, capture_output=True, text=True).stdout
    return int(out.strip().strip(","))


def read_original(video: Path, wav: Path, length: int) -> np.ndarray:
    """The clip's audio as mono float32, sample 0 at video time 0, `length` samples long."""
    subprocess.run(
        ["ffmpeg", "-nostdin", "-v", "error", "-y", "-i", str(video), "-map", "0:a:0",
         "-af", "aresample=async=1:first_pts=0", "-ac", "1", "-ar", str(SAMPLE_RATE),
         "-c:a", "pcm_s16le", str(wav)],
        check=True,
    )
    samples, _ = soundfile.read(wav, dtype="float32")
    return np.pad(samples[:length], (0, max(0, length - len(samples))))


def speech_level(samples: np.ndarray) -> float:
    """RMS of the 20 ms frames that hold speech, so pauses do not lower it."""
    frame = SAMPLE_RATE // 50
    count = len(samples) // frame
    if not count:
        return 0.0
    rms = np.sqrt(np.mean(samples[:count * frame].reshape(count, frame) ** 2, axis=1))
    active = rms[rms > 0.1 * rms.max()]  # within 20 dB of the loudest frame
    return float(np.sqrt(np.mean(active ** 2))) if len(active) else 0.0


def place_lines(matched: list[dict], total: int, level: float,
                tts_dir: Path = OUT_DIR / "tts_ko", key: str = "korean") -> tuple[np.ndarray, list[dict]]:
    """Build the dubbed voice track and say where each line went.

    `key` names the dubbed line's start and end in each placement (korean_start, ...)."""
    voice = np.zeros(total, dtype=np.float32)
    placements = []
    free_from = 0  # first sample at which the next line may start
    for result in matched:
        samples, rate = soundfile.read(tts_dir / f"{result['line_id']}.wav", dtype="float32")
        stretched = stretch(samples, rate, result["end"] - result["start"])
        line = soxr.resample(stretched.samples, rate, SAMPLE_RATE).astype(np.float32)

        # Bring the cloned voice to the level of the broadcaster's own speech.
        own = speech_level(line)
        peak = float(np.abs(line).max())
        if own > 0 and peak > 0:
            line *= min(level / own, MAX_PEAK / peak)

        due = round(result["start"] * SAMPLE_RATE)
        first = max(due, free_from)
        kept = line[:max(0, total - first)]
        voice[first:first + len(kept)] = kept
        free_from = first + len(line) + round(MIN_GAP_S * SAMPLE_RATE)

        placements.append({
            "line_id": result["line_id"],
            "confidence": result["confidence"],
            "english_start": result["start"],
            "english_end": result["end"],
            f"{key}_start": round(first / SAMPLE_RATE, 3),
            f"{key}_end": round((first + len(kept)) / SAMPLE_RATE, 3),
            "delay": round((first - due) / SAMPLE_RATE, 3),
            "ratio": round(stretched.ratio, 3),
            "clamped": stretched.clamped,
            "cut_off": round((len(line) - len(kept)) / SAMPLE_RATE, 3),
        })
    return voice, placements


def span_mask(spans: list[tuple[float, float]], total: int) -> np.ndarray:
    mask = np.zeros(total, dtype=bool)
    for start, end in spans:
        mask[round(start * SAMPLE_RATE):round(end * SAMPLE_RATE)] = True
    return mask


def duck_gain(ducked: np.ndarray) -> np.ndarray:
    """Gain for the original audio: DUCK_GAIN where `ducked`, 1 elsewhere, with ramps."""
    gain = np.ones(len(ducked), dtype=np.float32)
    ramp = round(RAMP_S * SAMPLE_RATE)
    edges = np.flatnonzero(np.diff(np.concatenate(([False], ducked, [False])).astype(np.int8)))
    for first, last in zip(edges[::2], edges[1::2]):
        position = np.arange(last - first, dtype=np.float32)
        depth = np.minimum(1.0, np.minimum(position + 1, position[::-1] + 1) / ramp)
        gain[first:last] = 1.0 - (1.0 - DUCK_GAIN) * depth
    return gain


def adlib_dubbed(placements: list[dict]) -> int:
    """Placements whose English span overlaps one of the two known ad-libs."""
    return sum(any(min(p["english_end"], end) - max(p["english_start"], start) > 0
                   for start, end in ADLIB_SPANS)
               for p in placements)


def encode_labelled(video: Path, mix_wav: Path, target: Path) -> int:
    """Decode every frame, burn the label, re-encode with NVENC at FPS; mux the dub mix. Returns frames."""
    width, height, rate = video_info(video)
    if rate != f"{FPS}/1":
        raise SystemExit(f"expected a {FPS} fps clip, got {rate}")
    frame_bytes = width * height * 3
    decoder = subprocess.Popen(
        ["ffmpeg", "-nostdin", "-v", "error", "-i", str(video), "-map", "0:v:0", "-fps_mode", "passthrough",
         "-vf", "scale=in_color_matrix=bt709:flags=accurate_rnd+full_chroma_int,format=bgr24",
         "-f", "rawvideo", "-"],
        stdout=subprocess.PIPE)
    encoder = subprocess.Popen(
        ["ffmpeg", "-v", "error", "-y",
         "-f", "rawvideo", "-pix_fmt", "bgr24", "-s", f"{width}x{height}", "-r", str(FPS), "-i", "-",
         "-i", str(mix_wav), "-map", "0:v:0", "-map", "1:a:0",
         "-vf", "scale=out_color_matrix=bt709:out_range=tv:flags=accurate_rnd+full_chroma_int,format=yuv420p",
         "-c:v", "h264_nvenc", "-preset", "p5", "-rc", "vbr", "-cq", "19", "-b:v", "0",
         "-colorspace", "bt709", "-color_primaries", "bt709", "-color_trc", "bt709", "-color_range", "tv",
         "-c:a", "aac", "-b:a", "192k", "-movflags", "+faststart", str(target)],
        stdin=subprocess.PIPE)
    frames = 0
    try:
        while True:
            data = decoder.stdout.read(frame_bytes)
            if not data:
                break
            if len(data) != frame_bytes:
                raise SystemExit(f"short frame from the decoder at frame {frames}")
            frame = np.frombuffer(data, np.uint8).reshape(height, width, 3).copy()
            add_label(frame)
            encoder.stdin.write(frame.tobytes())
            frames += 1
        encoder.stdin.close()
        if encoder.wait() != 0:
            raise SystemExit("ffmpeg encoder failed")
        if decoder.wait() != 0:
            raise SystemExit("ffmpeg decoder failed")
    finally:
        for process in (decoder, encoder):
            if process.poll() is None:
                process.kill()
    return frames


def gpu_name() -> str:
    try:
        return subprocess.run(["nvidia-smi", "--query-gpu=name", "--format=csv,noheader"],
                              check=True, capture_output=True, text=True).stdout.splitlines()[0].strip()
    except (OSError, subprocess.CalledProcessError, IndexError):
        return "unknown"


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    languages.add_argument(parser)
    parser.add_argument("--audio-dir", type=Path, default=None,
                        help="dubbed wavs, one <line_id>.wav per script line "
                             "(default out/tts_<lang>_fit: out/tts_ko_fit, out/tts_zh_fit)")
    args = parser.parse_args()
    lang = languages.get(args.lang)
    paths = lang.paths
    if args.audio_dir is None:
        audio_dir = paths.tts_fit
    else:
        audio_dir = args.audio_dir if args.audio_dir.is_absolute() else (ROOT / args.audio_dir)
    try:
        shown = audio_dir.resolve().relative_to(ROOT).as_posix()
    except ValueError:
        shown = str(audio_dir)
    print(f"GPU={gpu_name()} (NVENC encode; placement and stretching on the CPU)")
    if lang.code != languages.DEFAULT:
        print(f"lang={lang.code} ({lang.name})")
    print(f"audio_dir={shown}")

    transcript = json.loads((OUT_DIR / "transcript.json").read_text(encoding="utf-8"))
    words = [word for segment in transcript["segments"] for word in segment["words"]]
    script = load_script()
    results = follow(words, script)
    matched = [r for r in results if r["line_id"] is not None]
    unmatched = [r for r in results if r["line_id"] is None]
    if not matched:
        print("the follower matched no script line")
        return 1

    missing = sorted({r["line_id"] for r in matched if not (audio_dir / f"{r['line_id']}.wav").exists()})
    if missing:
        print(f"missing {lang.name} wavs in {shown} for lines {missing}")
        return 1
    stale = languages.stale_fit_audio(lang, audio_dir)
    if stale is None:
        print(f"{paths.script_fit} not found, so the wavs in {shown} cannot be checked (run python {lang.fit_tool})")
        return 1
    if stale:
        print(f"audio out of date for lines {stale} (run python {lang.fit_tool})")
        return 1

    video_s = probe_durations(VIDEO)["video"]
    total = round(video_s * SAMPLE_RATE)
    original = read_original(VIDEO, OUT_DIR / "audio_48k.wav", total)

    english = span_mask([(r["start"], r["end"]) for r in matched], total)
    voice, placements = place_lines(matched, total, speech_level(original[english]), tts_dir=audio_dir,
                                    key=lang.dub_key)

    dubbed = span_mask([(p[f"{lang.dub_key}_start"], p[f"{lang.dub_key}_end"]) for p in placements], total)
    adlib = span_mask([(r["start"], r["end"]) for r in unmatched], total)
    gain = duck_gain((english | dubbed) & ~adlib)
    mix = original * gain + voice
    clipped = int(np.count_nonzero(np.abs(mix) > 1.0))
    mix = np.clip(mix, -1.0, 1.0).astype(np.float32)

    voice_wav = paths.dub_voice
    mix_wav = paths.dub_mix
    soundfile.write(voice_wav, voice, SAMPLE_RATE, subtype="PCM_16")
    soundfile.write(mix_wav, mix, SAMPLE_RATE, subtype="PCM_16")
    paths.dub_placements.write_text(
        json.dumps(placements, indent=1, ensure_ascii=False), encoding="utf-8")

    # Write beside the target and move it into place, so a failed run leaves no half file behind.
    preview = paths.dub_preview
    partial = preview.with_name(f"{preview.stem}.partial.mp4")
    started = time.perf_counter()
    encoded = encode_labelled(VIDEO, mix_wav, partial)
    encode_s = time.perf_counter() - started
    partial.replace(preview)

    delays = [p["delay"] for p in placements if p["delay"] > 0]
    out_of_range = sum(p["clamped"] for p in placements)
    late = sum(p["delay"] > LATE_S for p in placements)
    dubbed_adlibs = adlib_dubbed(placements)
    print(f"lines matched={len(matched)} distinct={len({r['line_id'] for r in matched})}/{len(script)} "
          f"unmatched_stretches={len(unmatched)}")
    print(f"stretch clamped: too_long={sum(p['clamped'] and p['ratio'] < 1 for p in placements)} "
          f"too_short={sum(p['clamped'] and p['ratio'] > 1 for p in placements)}")
    print(f"delayed={len(delays)} max_delay={max(delays, default=0):.2f}s "
          f"cut_at_clip_end={sum(p['cut_off'] for p in placements):.2f}s")
    print(f"{lang.dub_key}={dubbed.sum() / SAMPLE_RATE:.1f}s adlib={adlib.sum() / SAMPLE_RATE:.1f}s "
          f"{lang.dub_key}_over_adlib={(dubbed & adlib).sum() / SAMPLE_RATE:.1f}s clipped_samples={clipped}")
    untouched = adlib & ~dubbed
    changed = float(np.abs(mix[untouched] - original[untouched]).max()) if untouched.any() else 0.0
    print(f"adlib audio without dub: max_change={changed:.6f}")
    print(f"placements={len(placements)}")
    print(f"out_of_range={out_of_range}")
    print(f"late_over_0.5s={late}")
    print(f"adlib_dubbed={dubbed_adlibs}")

    source_frames = frame_count(VIDEO)
    output_frames = frame_count(preview)
    _, _, output_rate = video_info(preview)
    durations = probe_durations(preview)
    difference = abs(durations["video"] - durations["audio"])
    print(f"wrote {preview} (label burned in, h264_nvenc, {encoded} frames in {encode_s:.1f}s)")
    print(f"source_frames={source_frames} output_frames={output_frames} output_fps={output_rate}")
    print(f"video={durations['video']:.3f}s audio={durations['audio']:.3f}s difference={difference:.3f}s")
    passed = (difference <= MAX_DURATION_DIFF_S and output_frames == source_frames == encoded
              and output_rate == f"{FPS}/1")
    print("PASS" if passed else "FAIL")
    return 0 if passed else 1


if __name__ == "__main__":
    sys.exit(main())
