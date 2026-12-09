"""Offline preview of the Korean dub (voice only).

Run:  python tools/render_dub_preview.py
Needs out/transcript.json, out/tts_ko/ and samples/host_10min.mp4.

Each script line the follower finds gets its Korean wav, stretched towards the
duration of the English line and placed at the English start time. Two Korean
lines never play at once: if one is still playing when the next is due, the next
waits. The original audio is at -20 dB under the dub; unmatched (ad-lib) speech
stays at full level, even where the end of a Korean line runs into it.

Writes out/dub_preview.mp4 (video stream copied), out/dub_voice_ko.wav (the
Korean voice alone, on the clip's timeline) and out/dub_placements.json.
"""

import json
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import numpy as np  # noqa: E402
import soundfile  # noqa: E402
import soxr  # noqa: E402

from sidecar.script_follower import follow, load_script  # noqa: E402
from sidecar.stretch import stretch  # noqa: E402

VIDEO = ROOT / "samples" / "host_10min.mp4"
OUT_DIR = ROOT / "out"
SAMPLE_RATE = 48000  # the sample clip's own rate

DUCK_GAIN = 10 ** (-20 / 20)
# Fade into and out of the ducked level. It lies inside the ducked stretch, so
# unmatched speech is never touched.
RAMP_S = 0.04
# Pause kept between two Korean lines when the second one has to wait.
MIN_GAP_S = 0.10
MAX_PEAK = 0.98
MAX_DURATION_DIFF_S = 1.0


def probe_durations(path: Path) -> dict[str, float]:
    """Return {"video": seconds, "audio": seconds} as ffprobe reports them."""
    output = subprocess.run(
        ["ffprobe", "-v", "error", "-show_entries", "stream=codec_type,duration", "-of", "json", str(path)],
        check=True, capture_output=True, text=True,
    ).stdout
    return {s["codec_type"]: float(s["duration"]) for s in json.loads(output)["streams"]}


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
                tts_dir: Path = OUT_DIR / "tts_ko") -> tuple[np.ndarray, list[dict]]:
    """Build the Korean voice track and say where each line went."""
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
            "korean_start": round(first / SAMPLE_RATE, 3),
            "korean_end": round((first + len(kept)) / SAMPLE_RATE, 3),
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


def main() -> int:
    transcript = json.loads((OUT_DIR / "transcript.json").read_text(encoding="utf-8"))
    words = [word for segment in transcript["segments"] for word in segment["words"]]
    script = load_script()
    results = follow(words, script)
    matched = [r for r in results if r["line_id"] is not None]
    unmatched = [r for r in results if r["line_id"] is None]
    if not matched:
        print("the follower matched no script line")
        return 1

    missing = sorted({r["line_id"] for r in matched
                      if not (OUT_DIR / "tts_ko" / f"{r['line_id']}.wav").exists()})
    if missing:
        print(f"missing Korean wavs for lines {missing} (run python bench/tts_bench.py)")
        return 1

    video_s = probe_durations(VIDEO)["video"]
    total = round(video_s * SAMPLE_RATE)
    original = read_original(VIDEO, OUT_DIR / "audio_48k.wav", total)

    english = span_mask([(r["start"], r["end"]) for r in matched], total)
    voice, placements = place_lines(matched, total, speech_level(original[english]))

    korean = span_mask([(p["korean_start"], p["korean_end"]) for p in placements], total)
    adlib = span_mask([(r["start"], r["end"]) for r in unmatched], total)
    gain = duck_gain((english | korean) & ~adlib)
    mix = original * gain + voice
    clipped = int(np.count_nonzero(np.abs(mix) > 1.0))
    mix = np.clip(mix, -1.0, 1.0).astype(np.float32)

    voice_wav = OUT_DIR / "dub_voice_ko.wav"
    mix_wav = OUT_DIR / "dub_mix.wav"
    soundfile.write(voice_wav, voice, SAMPLE_RATE, subtype="PCM_16")
    soundfile.write(mix_wav, mix, SAMPLE_RATE, subtype="PCM_16")
    (OUT_DIR / "dub_placements.json").write_text(
        json.dumps(placements, indent=1, ensure_ascii=False), encoding="utf-8")

    preview = OUT_DIR / "dub_preview.mp4"
    subprocess.run(
        ["ffmpeg", "-nostdin", "-v", "error", "-y", "-i", str(VIDEO), "-i", str(mix_wav),
         "-map", "0:v:0", "-map", "1:a:0", "-c:v", "copy", "-c:a", "aac", "-b:a", "192k",
         "-movflags", "+faststart", str(preview)],
        check=True,
    )

    delays = [p["delay"] for p in placements if p["delay"] > 0]
    print(f"lines matched={len(matched)} distinct={len({r['line_id'] for r in matched})}/{len(script)} "
          f"unmatched_stretches={len(unmatched)}")
    print(f"stretch clamped: too_long={sum(p['clamped'] and p['ratio'] < 1 for p in placements)} "
          f"too_short={sum(p['clamped'] and p['ratio'] > 1 for p in placements)}")
    print(f"delayed={len(delays)} max_delay={max(delays, default=0):.2f}s "
          f"over_0.5s={sum(d > 0.5 for d in delays)} "
          f"cut_at_clip_end={sum(p['cut_off'] for p in placements):.2f}s")
    print(f"korean={korean.sum() / SAMPLE_RATE:.1f}s adlib={adlib.sum() / SAMPLE_RATE:.1f}s "
          f"korean_over_adlib={(korean & adlib).sum() / SAMPLE_RATE:.1f}s clipped_samples={clipped}")
    untouched = adlib & ~korean
    changed = float(np.abs(mix[untouched] - original[untouched]).max()) if untouched.any() else 0.0
    print(f"adlib audio without dub: max_change={changed:.6f}")

    durations = probe_durations(preview)
    difference = abs(durations["video"] - durations["audio"])
    print(f"wrote {preview}")
    print(f"video={durations['video']:.3f}s audio={durations['audio']:.3f}s difference={difference:.3f}s")
    return 0 if difference <= MAX_DURATION_DIFF_S else 1


if __name__ == "__main__":
    sys.exit(main())
