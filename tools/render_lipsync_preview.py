"""Offline preview of the Korean dub with lip sync: the first 2 minutes of the sample clip.

Run:  python tools/render_lipsync_preview.py
Needs the outputs of tools/render_dub_preview.py (out/dub_voice_ko.wav,
out/dub_mix.wav, out/dub_placements.json), out/transcript.json and the MuseTalk
weights (python tools/setup_musetalk.py).

Per frame: decode, face track and crop, look for a hand over the mouth, MuseTalk
driven by the Korean voice track, blend into the frame, encode. Where the Korean
voice is silent MuseTalk gets silence, so the mouth does not keep following the
ducked English. Where unmatched (ad-lib) speech plays in English with no dub
over it, the camera picture is kept, fading over a few frames. The same happens
where a hand covers the mouth (sidecar/occlusion.py); that looks a few frames
ahead, so generated frames wait in a short queue. Every frame carries an
"AI-generated" label.

Writes out/lipsync_preview.mp4 with the dubbed audio (out/dub_mix.wav).

Stage times are what this process waits for. Decode and encode run in their own
ffmpeg processes alongside it, so their figures are time blocked on the pipe,
not the full cost of the codec. Model load and CUDA graph recording are printed
separately and are not part of the pipeline fps.
"""

import json
import subprocess
import sys
import time
from collections import defaultdict, deque
from contextlib import contextmanager
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import cv2  # noqa: E402
import numpy as np  # noqa: E402
import soundfile  # noqa: E402
import soxr  # noqa: E402
import torch  # noqa: E402

from sidecar import face_track, lipsync, machine, occlusion  # noqa: E402
from sidecar.blend import Blender  # noqa: E402
from sidecar.script_follower import follow, load_script  # noqa: E402

VIDEO = ROOT / "samples" / "host_10min.mp4"
OUT_DIR = ROOT / "out"
VOICE = OUT_DIR / "dub_voice_ko.wav"
MIX = OUT_DIR / "dub_mix.wav"
PLACEMENTS = OUT_DIR / "dub_placements.json"
TRANSCRIPT = OUT_DIR / "transcript.json"
PREVIEW = OUT_DIR / "lipsync_preview.mp4"

SECONDS = 120
FPS = 25
FADE_FRAMES = 3     # into and out of the kept camera picture
LABEL = "AI-generated"
STAGES = ("decode", "face_track", "occlusion", "audio_features", "musetalk", "blend", "encode")


class Timer:
    def __init__(self):
        self.seconds = defaultdict(float)

    @contextmanager
    def __call__(self, stage: str, gpu: bool = False):
        started = time.perf_counter()
        yield
        if gpu:
            torch.cuda.synchronize()
        self.seconds[stage] += time.perf_counter() - started


def gpu_name() -> str:
    out = subprocess.run(["nvidia-smi", "--query-gpu=name", "--format=csv,noheader"],
                         check=True, capture_output=True, text=True).stdout
    return out.splitlines()[0].strip()


def video_size() -> tuple[int, int]:
    """(width, height) of the sample clip, which must be at FPS."""
    out = subprocess.run(
        ["ffprobe", "-v", "error", "-select_streams", "v:0",
         "-show_entries", "stream=width,height,avg_frame_rate", "-of", "json", str(VIDEO)],
        check=True, capture_output=True, text=True).stdout
    stream = json.loads(out)["streams"][0]
    if stream["avg_frame_rate"] != f"{FPS}/1":
        raise SystemExit(f"expected a {FPS} fps clip, got {stream['avg_frame_rate']}")
    return stream["width"], stream["height"]


def source_frame_count() -> int:
    """Frames of the source whose timestamp falls in the first SECONDS."""
    out = subprocess.run(
        ["ffprobe", "-v", "error", "-select_streams", "v:0", "-read_intervals", f"%+{SECONDS + 2}",
         "-show_entries", "packet=pts_time", "-of", "csv=p=0", str(VIDEO)],
        check=True, capture_output=True, text=True).stdout
    return sum(float(line.strip(",")) < SECONDS for line in out.split())


def decoded_frame_count(path: Path) -> int:
    out = subprocess.run(
        ["ffprobe", "-v", "error", "-select_streams", "v:0", "-count_frames",
         "-show_entries", "stream=nb_read_frames", "-of", "csv=p=0", str(path)],
        check=True, capture_output=True, text=True).stdout
    return int(out.strip().strip(","))


def dub_weights(frames: int) -> np.ndarray:
    """How much of the generated mouth each frame takes: 0 keeps the camera picture."""
    transcript = json.loads(TRANSCRIPT.read_text(encoding="utf-8"))
    words = [word for segment in transcript["segments"] for word in segment["words"]]
    results = follow(words, load_script())
    placements = json.loads(PLACEMENTS.read_text(encoding="utf-8"))

    times = (np.arange(frames) + 0.5) / FPS
    adlib = np.zeros(frames, dtype=bool)
    for result in results:
        if result["line_id"] is None:
            adlib |= (times >= result["start"]) & (times < result["end"])
    for placement in placements:    # where the dub runs into an ad-lib, the lips follow the dub
        adlib &= ~((times >= placement["korean_start"]) & (times < placement["korean_end"]))

    kept = np.flatnonzero(adlib)
    if not len(kept):
        return np.ones(frames, dtype=np.float32)
    distance = np.abs(np.arange(frames)[:, None] - kept[None, :]).min(axis=1)
    return np.minimum(1.0, distance / (FADE_FRAMES + 1)).astype(np.float32)


def voice_samples() -> np.ndarray:
    """The Korean voice at the model's rate, with a second extra as context for the last frames."""
    rate = soundfile.info(VOICE).samplerate
    samples, _ = soundfile.read(VOICE, dtype="float32", frames=(SECONDS + 1) * rate)
    return soxr.resample(samples, rate, lipsync.SAMPLE_RATE).astype(np.float32)


def open_decoder(frames: int) -> subprocess.Popen:
    return subprocess.Popen(
        ["ffmpeg", "-nostdin", "-v", "error", "-i", str(VIDEO), "-map", "0:v:0",
         "-frames:v", str(frames), "-vf", "scale=in_color_matrix=bt709:flags=accurate_rnd+full_chroma_int,"
         "format=bgr24", "-f", "rawvideo", "-"],
        stdout=subprocess.PIPE)


def open_encoder(width: int, height: int, target: Path) -> subprocess.Popen:
    return subprocess.Popen(
        ["ffmpeg", "-v", "error", "-y",
         "-f", "rawvideo", "-pix_fmt", "bgr24", "-s", f"{width}x{height}", "-r", str(FPS), "-i", "-",
         "-t", str(SECONDS), "-i", str(MIX), "-map", "0:v:0", "-map", "1:a:0",
         "-vf", "scale=out_color_matrix=bt709:out_range=tv:flags=accurate_rnd+full_chroma_int,format=yuv420p",
         "-c:v", "h264_nvenc", "-preset", "p5", "-rc", "vbr", "-cq", "19", "-b:v", "0",
         "-colorspace", "bt709", "-color_primaries", "bt709", "-color_trc", "bt709", "-color_range", "tv",
         "-c:a", "aac", "-b:a", "192k", "-movflags", "+faststart", str(target)],
        stdin=subprocess.PIPE)


def add_label(frame: np.ndarray) -> None:
    scale = frame.shape[1] / 720
    origin = (round(20 * scale), round(48 * scale))
    for colour, thickness in (((0, 0, 0), 6), ((255, 255, 255), 2)):
        cv2.putText(frame, LABEL, origin, cv2.FONT_HERSHEY_SIMPLEX, scale, colour,
                    max(1, round(thickness * scale)), cv2.LINE_AA)


def render(model: lipsync.MuseTalk, width: int, height: int, wanted: int,
           target: Path, timer: Timer) -> dict:
    batch = model.batch_size
    tracker = face_track.FaceTracker()
    blender = Blender()
    detector = occlusion.OcclusionDetector()
    switch = occlusion.CameraSwitch()
    pending = deque()   # generated, waiting for the switch: (frame, box, mouth, dub weight)
    camera = deque()    # the switch's weights, for the oldest of those frames
    frame_bytes = width * height * 3
    counts = {"frames": 0, "detected": 0, "dubbed": 0, "kept": 0, "covered": 0}

    with timer("audio_features", gpu=True):
        audio = model.audio_features(voice_samples(), fps=FPS)[:wanted]
    if len(audio) != wanted:
        raise SystemExit(f"audio covers {len(audio)} frames, need {wanted}")
    weights = dub_weights(wanted)

    decoder = open_decoder(wanted)
    encoder = open_encoder(width, height, target)

    def emit() -> None:
        """Blend and encode every frame whose camera weight is known."""
        while pending and camera:
            frame, box, mouth, dub = pending.popleft()
            weight = min(dub, camera.popleft())
            with timer("blend", gpu=True):
                if box is None or weight == 0:
                    out = frame
                    counts["kept"] += 1
                else:
                    out = blender.blend(frame, mouth, box)
                    if weight < 1:
                        out = cv2.addWeighted(out, weight, frame, 1 - weight, 0)
                    counts["dubbed"] += 1
                add_label(out)
            with timer("encode"):
                encoder.stdin.write(out.tobytes())

    try:
        while counts["frames"] < wanted:
            first = counts["frames"]
            frames, boxes, crops = [], [], []
            for index in range(first, min(first + batch, wanted)):
                with timer("decode"):
                    data = decoder.stdout.read(frame_bytes)
                if len(data) != frame_bytes:
                    raise SystemExit(f"the clip ended early, at frame {index}")
                with timer("face_track"):
                    frame = np.frombuffer(data, np.uint8).reshape(height, width, 3).copy()
                    result = tracker.update(frame, index / FPS)
                    crop = (np.zeros((lipsync.SIZE, lipsync.SIZE, 3), np.uint8) if result.box is None
                            else face_track.crop_face(frame, result.box))
                with timer("occlusion"):
                    covered = result.box is not None and detector.covered(frame, result.box)
                    camera.extend(switch.push(covered))
                counts["detected"] += result.detected
                counts["covered"] += covered
                frames.append(frame)
                boxes.append(result.box)
                crops.append(crop)

            with timer("musetalk", gpu=True):
                generated = model.generate(np.stack(crops), audio[first:first + len(frames)])

            for offset, (frame, box) in enumerate(zip(frames, boxes)):
                pending.append((frame, box, generated[offset], float(weights[first + offset])))
            counts["frames"] += len(frames)
            emit()

        camera.extend(switch.flush())
        emit()
        with timer("encode"):   # the encoder finishes its queue
            encoder.stdin.close()
            if encoder.wait() != 0:
                raise SystemExit("ffmpeg encoder failed")
        if decoder.wait() != 0:
            raise SystemExit("ffmpeg decoder failed")
    finally:
        for process in (decoder, encoder):
            if process.poll() is None:
                process.kill()
    return counts


def main() -> int:
    missing = [p for p in (VIDEO, VOICE, MIX, PLACEMENTS, TRANSCRIPT) if not p.exists()]
    if missing:
        print(f"missing {[str(p) for p in missing]} (run python tools/render_dub_preview.py)")
        return 1
    print(f"GPU={gpu_name()}")
    width, height = video_size()
    source = source_frame_count()
    print(f"source={width}x{height} @ {FPS}fps first {SECONDS}s = {source} frames")

    # The batch comes from the machine's VRAM budget: 8 on laptop-3060 (6 GB), 16 on laptop-5090.
    host = machine.detect()
    batch = lipsync.render_batch_size(host.vram_budget_mib)
    print(f"machine={host.id} vram_budget_mib={host.vram_budget_mib}")

    started = time.perf_counter()
    model = lipsync.MuseTalk()
    model.optimise(batch)
    torch.cuda.synchronize()
    load_s = time.perf_counter() - started
    print(f"model=MuseTalk-1.5 vae=full precision=fp16 batch={batch} load+graphs={load_s:.1f}s")

    # Write beside the target and move it into place, so a failed run leaves no half file behind.
    partial = PREVIEW.with_name(f"{PREVIEW.stem}.partial.mp4")
    timer = Timer()
    started = time.perf_counter()
    counts = render(model, width, height, source, partial, timer)
    total_s = time.perf_counter() - started
    partial.replace(PREVIEW)

    frames = counts["frames"]
    output = decoded_frame_count(PREVIEW)
    print(f"face_detected={counts['detected']}/{frames} dubbed_frames={counts['dubbed']} "
          f"camera_kept={counts['kept']} mouth_covered={counts['covered']}")
    print(f"vram_peak_torch={torch.cuda.max_memory_reserved() / 2**20:.0f}MiB")
    print("per-stage ms/frame:")
    for stage in STAGES:
        print(f"  {stage:15s}{1000 * timer.seconds[stage] / frames:8.2f}")
    other = total_s - sum(timer.seconds[stage] for stage in STAGES)
    print(f"  {'other':15s}{1000 * other / frames:8.2f}")
    print(f"  {'total':15s}{1000 * total_s / frames:8.2f}")
    print(f"pipeline_fps={frames / total_s:.1f} ({frames} frames in {total_s:.1f}s)")
    print(f"wrote {PREVIEW}")
    print(f"source_frames={source} output_frames={output}")
    passed = output == source == SECONDS * FPS
    print("PASS" if passed else "FAIL")
    return 0 if passed else 1


if __name__ == "__main__":
    sys.exit(main())
