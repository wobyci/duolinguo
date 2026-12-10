"""Offline preview of the dub with lip sync: the first 2 minutes of the sample clip.

Run:  python tools/render_lipsync_preview.py              (Korean)
      python tools/render_lipsync_preview.py --lang zh    (Mandarin)
Needs the outputs of tools/render_dub_preview.py (Korean: out/dub_voice_ko.wav,
out/dub_mix.wav, out/dub_placements.json; Mandarin: out/dub_voice_zh.wav,
out/dub_mix_zh.wav, out/dub_placements_zh.json), out/transcript.json and the
MuseTalk weights (python tools/setup_musetalk.py).

Per frame: decode, face track and crop, look for a hand over the mouth, MuseTalk
driven by the dubbed voice track, blend into the frame, encode. Where the dubbed
voice is silent MuseTalk gets silence, so the mouth does not keep following the
ducked English. Where unmatched (ad-lib) speech plays in English with no dub
over it, the camera picture is kept, fading over a few frames. The same happens
where a hand covers the mouth (sidecar/occlusion.py); that looks a few frames
ahead, so generated frames wait in a short queue. Every frame carries an
"AI-generated" label.

The stages run side by side, each on its own thread (sidecar/stages.py):

    decode -> face_track -+-> musetalk (GPU) --+-> blend (GPU) + label -> encode
                          +-> occlusion -------+

While the GPU runs MuseTalk on one batch, the CPU decodes and tracks the next
one and blends and encodes the one before. Decode and encode are ffmpeg
processes; their threads feed and drain the pipes. MuseTalk and the blend use
separate CUDA streams, so a blend does not wait for a whole MuseTalk batch, and
the MuseTalk thread sleeps while the GPU works instead of spinning a CPU core.
The batch size comes from the machine's VRAM budget (lipsync.render_batch_size:
16 on laptop-5090, 8 on laptop-3060). Models and settings are those of T20.

MuseTalk skips the frames that are already known to keep the camera picture
when their batch is put together: ad-libs, and frames the switch has already
settled to the camera because of a hand. Their generated mouth would not be
used, so the output is the same. A frame whose switch weight is not settled
yet is generated anyway; here the occlusion stage runs ahead of the GPU, so
nearly all are known in time. Live, the newest frames of a batch are not, and
fewer frames would be skipped.

Why face tracking was slower inside the old loop than on its own (T13: 33.8 ms
against 8 ms on laptop-3060; T20: 9.8 ms on laptop-5090), measured on
laptop-5090 with bench/face_track_pauses.py:
  - The loop did one thing at a time, so the CPU sat idle during each MuseTalk
    batch (0.6 s) and then tracked the next 16 frames. After such a pause a core
    runs about 2x slower for at least 0.15 s (fixed busy loop), and tracking took
    9.4 ms per frame against 7.9 ms back to back (1 thread: 15.5 against 10.2,
    on the same performance cores, so it is the clock, not the kind of core).
  - The occlusion model ran between frames, and onnxruntime's worker threads
    keep spinning on CPU cores after each call: tracking took 9.5 ms (1 thread:
    18.1, partly moved to efficiency cores). With spinning off, 7.9 ms.
Here the stages overlap the GPU instead of adding to it, and the occlusion
model runs with spinning off. OpenCV gets CV_THREADS threads, not one per core:
YuNet was fastest with 8 on its own, and the other stages need cores too.

Writes out/lipsync_preview.mp4 with the dubbed audio (out/dub_mix.wav), and
out/lipsync_hands_t20.jpg: camera above, preview below, four frames around 0:22.
With --lang zh: out/lipsync_preview_zh.mp4 (audio out/dub_mix_zh.wav) and
out/lipsync_hands_zh.jpg; the Korean files are not touched.

covered_frames counts the frames where the switch kept the camera picture whole
because of a hand (switch weight 0); frames fading into or out of it are counted
separately as covered_fade_frames. covered_0:21-0:23 is the same count for the
50 frames from 0:21.00 to 0:23.00.

Stage times are the time each stage's thread spent working, not waiting for the
stage before or after it. The stages overlap, so the times do not add up to the
total: the slowest stage sets the pace. Decode and encode are the time blocked
on the ffmpeg pipes; musetalk is from handing a batch to the GPU to having its
result on the CPU. gpu_starved is how long MuseTalk waited for crops, including
the wait for its first batch. Model load and CUDA graph recording are printed
separately and are not part of the pipeline fps.

Mouth detail (T30, bench/mouth_restore.py tries these): --vae tiny swaps MuseTalk's VAE for TAESD,
--size 384 runs MuseTalk on larger crops (pasted from at that size), --restore sr super-resolves the
mouth band of each generated crop with Real-ESRGAN compact (sidecar/restore.py) before it is
pasted, and --out writes the preview somewhere else (the hands sheet is then not written). The
defaults are in DEFAULT_MOUTH.

psnr_vs_t20 compares the frames at 0:10, 0:30, 1:00 and 1:30 with
out/lipsync_preview_t20.mp4 (the T20 render, made one stage at a time) and
prints the lowest of the four; inf means the pixels are identical. The T20
render is Korean, so for other languages it prints n/a.
"""

import argparse
import json
import math
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import cv2  # noqa: E402
import numpy as np  # noqa: E402
import soundfile  # noqa: E402
import soxr  # noqa: E402
import torch  # noqa: E402
import torch.nn.functional as F  # noqa: E402

from sidecar import face_track, languages, lipsync, machine, occlusion, restore  # noqa: E402
from sidecar.blend import SHARPEN_PER_X, Blender, MouthShaper, masks_path, save_masks  # noqa: E402
from sidecar.label import LABEL, add_label  # noqa: E402,F401
from sidecar.script_follower import follow, load_script  # noqa: E402
from sidecar.stages import Stages  # noqa: E402

VIDEO = ROOT / "samples" / "host_10min.mp4"
OUT_DIR = ROOT / "out"
TRANSCRIPT = OUT_DIR / "transcript.json"
REFERENCE = OUT_DIR / "lipsync_preview_t20.mp4"    # Korean
# The files that depend on the language; Korean unless main() is given --lang (see use_language).
LANG = languages.KOREAN
VOICE = LANG.paths.dub_voice            # out/dub_voice_ko.wav
MIX = LANG.paths.dub_mix                # out/dub_mix.wav
PLACEMENTS = LANG.paths.dub_placements  # out/dub_placements.json
PREVIEW = LANG.paths.lipsync_preview    # out/lipsync_preview.mp4
HANDS_SHEET = LANG.paths.lipsync_hands  # out/lipsync_hands_t20.jpg
LABELS = ROOT / "tests" / "occlusion_labels.json"

SECONDS = 120
FPS = 25
FADE_FRAMES = 3     # into and out of the kept camera picture
WINDOW = (21 * FPS, 23 * FPS)           # frames 0:21.00 to 0:23.00, end excluded
SHEET_FRAMES = (530, 545, 560, 570)     # around 0:22: hand away, then over the mouth
SHEET_TILE = (360, 400)                 # half size, top part of the portrait frame
CHECK_SECONDS = (10, 30, 60, 90)        # frames compared with the T20 render
CV_THREADS = 8      # OpenCV threads, shared by the face tracker, the crops and the blend thread
QUEUE_BATCHES = 2   # batches of frames that may wait between two stages
STAGES = ("decode", "face_track", "occlusion", "audio_features", "dub_weights",
          "musetalk", "blend", "encode")
# How the mouth is made (T30): MuseTalk's VAE, its crop side, and the restoration of the generated crop.
# T30 adopted none of its candidates, so these stay the T29 settings.
DEFAULT_MOUTH = {"vae": "full", "size": lipsync.SIZE, "restore": "none"}
RESTORERS = ("none", "sr")


def use_language(code: str) -> None:
    """Point the language-dependent file names at `code`."""
    global LANG, VOICE, MIX, PLACEMENTS, PREVIEW, HANDS_SHEET
    LANG = languages.get(code)
    paths = LANG.paths
    VOICE, MIX, PLACEMENTS = paths.dub_voice, paths.dub_mix, paths.dub_placements
    PREVIEW, HANDS_SHEET = paths.lipsync_preview, paths.lipsync_hands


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
    start, end = f"{LANG.dub_key}_start", f"{LANG.dub_key}_end"
    for placement in placements:    # where the dub runs into an ad-lib, the lips follow the dub
        adlib &= ~((times >= placement[start]) & (times < placement[end]))

    kept = np.flatnonzero(adlib)
    if not len(kept):
        return np.ones(frames, dtype=np.float32)
    distance = np.abs(np.arange(frames)[:, None] - kept[None, :]).min(axis=1)
    return np.minimum(1.0, distance / (FADE_FRAMES + 1)).astype(np.float32)


def voice_samples() -> np.ndarray:
    """The dubbed voice at the model's rate, with a second extra as context for the last frames."""
    rate = soundfile.info(VOICE).samplerate
    samples, _ = soundfile.read(VOICE, dtype="float32", frames=(SECONDS + 1) * rate)
    return soxr.resample(samples, rate, lipsync.SAMPLE_RATE).astype(np.float32)


def to_bgr_filter() -> str:
    return "scale=in_color_matrix=bt709:flags=accurate_rnd+full_chroma_int,format=bgr24"


def open_decoder(frames: int) -> subprocess.Popen:
    return subprocess.Popen(
        ["ffmpeg", "-nostdin", "-v", "error", "-i", str(VIDEO), "-map", "0:v:0",
         "-frames:v", str(frames), "-vf", to_bgr_filter(), "-f", "rawvideo", "-"],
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


def read_frame(stream, frame: np.ndarray) -> bool:
    """Fill frame from the pipe; False if the pipe ends first."""
    view = memoryview(frame).cast("B")
    got = 0
    while got < len(view):
        count = stream.readinto(view[got:])
        if not count:
            return False
        got += count
    return True


def render(model: lipsync.MuseTalk, width: int, height: int, wanted: int,
           target: Path, stages: Stages, restorer=None) -> dict:
    """restorer: None, or a callable from a batch of generated 256 crops on the GPU to larger
    detail crops (sidecar.restore.MouthSR), which the blend pastes from."""
    batch = model.batch_size
    size = model.size   # MuseTalk's crop; the mouth mask and the colour match use 256 crops
    tracker = face_track.FaceTracker()
    blender = Blender()
    shaper = MouthShaper()
    detector = occlusion.OcclusionDetector(spinning=False)
    switch = occlusion.CameraSwitch()
    blank = np.zeros((lipsync.SIZE, lipsync.SIZE, 3), np.uint8)
    big_blank = np.zeros((size, size, 3), np.uint8)
    counts = {"frames": 0, "generated": 0, "detected": 0, "dubbed": 0, "kept": 0, "covered": 0,
              "covered_kept": 0, "covered_fade": 0, "covered_window": 0}
    sheet = {}          # frame index -> (camera, preview), for SHEET_FRAMES
    camera = np.full(wanted, np.nan, np.float32)   # the switch's weight per frame once settled
    batch_log = []      # (frames generated, seconds) per MuseTalk batch
    shown = np.ones(wanted, np.float32)     # share of the generated picture in each output frame
    switched = np.ones(wanted, np.float32)  # the same, from the hand switch alone
    boxes = [None] * wanted                 # the box and mouth mask each blended frame used
    shapes = [None] * wanted

    # Between the stages. Frames are passed on, not copied. The pipes into the
    # occlusion stage and out of it are unbounded, so the two branches cannot
    # block each other; the bounded ones limit how many frames are in flight.
    # `marks` are YuNet's landmarks in this frame (None if it found no face and the box is held).
    frames = stages.pipe(QUEUE_BATCHES * batch)     # decode -> face_track: (index, frame)
    to_gpu = stages.pipe(QUEUE_BATCHES * batch)     # face_track -> musetalk: (index, frame, box, crop, marks, model crop)
    to_hands = stages.pipe()                        # face_track -> occlusion: (frame, box)
    hands = stages.pipe()                           # occlusion -> blend: camera switch weights in order
    mouths = stages.pipe(QUEUE_BATCHES * batch)     # musetalk -> blend: (index, frame, box, crop, marks, mouth, detail)

    decoder = open_decoder(wanted)
    encoder = open_encoder(width, height, target)

    def decode():
        for index in range(wanted):
            frame = np.empty((height, width, 3), np.uint8)
            with stages.timer("decode"):
                if not read_frame(decoder.stdout, frame):
                    raise RuntimeError(f"the clip ended early, at frame {index}")
            frames.put((index, frame))

    def track():
        for _ in range(wanted):
            index, frame = frames.get()
            with stages.timer("face_track"):
                result = tracker.update(frame, index / FPS)
                crop = blank if result.box is None else face_track.crop_face(frame, result.box)
                if size == lipsync.SIZE:
                    model_crop = crop
                else:
                    model_crop = big_blank if result.box is None else face_track.crop_face(frame, result.box, size)
            counts["detected"] += result.detected
            marks = None if result.face is None else result.face.landmarks
            to_hands.put((frame, result.box))
            to_gpu.put((index, frame, result.box, crop, marks, model_crop))

    def find_hands():
        settled_count = 0
        for _ in range(wanted):
            frame, box = to_hands.get()
            with stages.timer("occlusion"):
                covered = box is not None and detector.covered(frame, box)
                settled = switch.push(covered)
            counts["covered"] += covered
            for weight in settled:
                camera[settled_count] = weight
                settled_count += 1
                hands.put(weight)
        for weight in switch.flush():
            camera[settled_count] = weight
            settled_count += 1
            hands.put(weight)

    def generate(audio: torch.Tensor, dub: np.ndarray, stream: torch.cuda.Stream):
        """MuseTalk in batches, skipping frames already known to keep the camera picture."""
        done = torch.cuda.Event(blocking=True)  # the thread sleeps while the GPU works
        restore_start, restore_end = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        taken = 0
        with torch.cuda.stream(stream):
            while taken < wanted:
                items, todo = [], []    # all frames in order; the ones that need a mouth
                while len(todo) < batch and taken < wanted:
                    index, frame, box, crop, marks, model_crop = to_gpu.get()
                    taken += 1
                    items.append([index, frame, box, crop, marks, None, None])
                    # camera[index] is NaN until the switch has settled it, so unknown frames are generated.
                    if not (box is None or dub[index] == 0 or camera[index] == 0):
                        todo.append((len(items) - 1, model_crop))
                if todo:
                    rows = torch.tensor([items[position][0] for position, _ in todo], device=audio.device)
                    started = time.perf_counter()
                    with stages.timer("musetalk"):
                        generated = model.generate(np.stack([crop for _, crop in todo]), audio[rows])
                        details = None
                        if restorer is not None:    # timed on the GPU: part of the musetalk stage's time
                            restore_start.record(stream)
                            details = restorer(generated)
                            restore_end.record(stream)
                        elif size != lipsync.SIZE:  # paste from the large crop, shape and colour from 256
                            details = generated
                            generated = F.interpolate(generated.permute(0, 3, 1, 2).float(),
                                                      size=(lipsync.SIZE, lipsync.SIZE), mode="bilinear",
                                                      antialias=True, align_corners=False)
                            generated = generated.round().clamp(0, 255).to(torch.uint8).permute(0, 2, 3, 1)
                        done.record(stream)
                        done.synchronize()
                        if restorer is not None:
                            stages.seconds["restore"] += restore_start.elapsed_time(restore_end) / 1000
                        generated = generated.cpu().numpy()
                    batch_log.append((len(todo), time.perf_counter() - started))
                    # Detail crops stay on the GPU (the blend reads them there); they are complete here.
                    for number, ((position, _), mouth) in enumerate(zip(todo, generated)):
                        items[position][5] = mouth
                        items[position][6] = None if details is None else details[number]
                counts["frames"] += len(items)
                counts["generated"] += len(todo)
                for item in items:
                    mouths.put(tuple(item))

    def blend_and_encode(dub: np.ndarray, stream: torch.cuda.Stream):
        pipe = encoder.stdin
        shape = None    # the last mouth mask: held over a frame where YuNet found no face
        with torch.cuda.stream(stream):
            for expected in range(wanted):
                index, frame, box, crop, marks, mouth, detail = mouths.get()
                hand = hands.get()
                if index != expected:
                    raise RuntimeError(f"frame {index} arrived in place of {expected}")
                weight = min(float(dub[index]), hand)
                switched[index] = hand
                shown[index] = 0.0 if box is None else weight
                if mouth is None and not (box is None or weight == 0):
                    raise RuntimeError(f"frame {index} was skipped but needs a mouth (weight {weight})")
                if box is not None and hand == 0:
                    counts["covered_kept"] += 1
                    counts["covered_window"] += WINDOW[0] <= index < WINDOW[1]
                elif box is not None and hand < 1:
                    counts["covered_fade"] += 1
                if index in SHEET_FRAMES:
                    sheet[index] = [frame.copy()]
                with stages.timer("blend"):
                    if box is None or weight == 0:
                        out = frame.copy()
                        counts["kept"] += 1
                    else:
                        if marks is not None:
                            with stages.timer("mouth_shape"):
                                shape = shaper.update(index / FPS, crop, mouth, marks, box)
                        boxes[index], shapes[index] = box, shape
                        out = blender.blend(frame, mouth, box, shape=shape, detail=detail)
                        if weight < 1:
                            out = cv2.addWeighted(out, weight, frame, 1 - weight, 0)
                        counts["dubbed"] += 1
                    add_label(out)
                if index in sheet:
                    sheet[index].append(out.copy())
                with stages.timer("encode"):
                    pipe.write(memoryview(out).cast("B"))

    def kill_processes():
        for process in (decoder, encoder):
            if process.poll() is None:
                process.kill()

    try:
        stages.start("decode", decode)
        stages.start("face_track", track)
        stages.start("occlusion", find_hands)

        # Meanwhile on this thread, before MuseTalk and the blend can start:
        with stages.timer("audio_features"):
            audio = model.audio_features(voice_samples(), fps=FPS)[:wanted]
            torch.cuda.synchronize()    # done before other CUDA streams read it (and the blender's tables)
        if len(audio) != wanted:
            raise SystemExit(f"audio covers {len(audio)} frames, need {wanted}")
        with stages.timer("dub_weights"):
            dub = dub_weights(wanted)

        stages.start("musetalk", generate, audio, dub, torch.cuda.Stream())
        stages.start("blend", blend_and_encode, dub, torch.cuda.Stream())
        stages.join(on_failure=kill_processes)

        with stages.timer("encode"):   # the encoder finishes its queue
            encoder.stdin.close()
            if encoder.wait() != 0:
                raise SystemExit("ffmpeg encoder failed")
        if decoder.wait() != 0:
            raise SystemExit("ffmpeg decoder failed")
    finally:
        stages.stop.set()
        kill_processes()
    write_sheet(sheet)
    counts["gpu_starved_s"] = to_gpu.waited
    counts["batches"] = batch_log
    counts["shown"] = shown
    counts["switched"] = switched
    counts["boxes"] = boxes
    counts["shapes"] = shapes
    return counts


def labelled_ranges(kind: str) -> np.ndarray:
    """Frame numbers inside the labelled ranges of tests/occlusion_labels.json (first and last included)."""
    labels = json.loads(LABELS.read_text(encoding="utf-8"))
    return np.array([n for first, last in labels[kind] for n in range(first, last + 1)], int)


def score_labels(weights: np.ndarray) -> tuple[float, float]:
    """(share of `covered` frames showing the camera picture, whole or fading,
    share of `clear` frames showing it whole). weights: generated-picture share per frame."""
    covered, clear = labelled_ranges("covered"), labelled_ranges("clear")
    covered, clear = covered[covered < len(weights)], clear[clear < len(weights)]
    return float(np.mean(weights[covered] < 1)), float(np.mean(weights[clear] == 0))


def write_sheet(sheet: dict) -> None:
    """Camera above, preview below, one column per frame of SHEET_FRAMES."""
    if HANDS_SHEET is None:
        return
    columns = []
    for index in SHEET_FRAMES:
        if index not in sheet:
            continue
        tiles = []
        for image in sheet[index]:
            half = cv2.resize(image, (image.shape[1] // 2, image.shape[0] // 2),
                              interpolation=cv2.INTER_AREA)
            tiles.append(half[:SHEET_TILE[1], :SHEET_TILE[0]])
        columns.append(np.vstack(tiles))
    if columns:
        cv2.imwrite(str(HANDS_SHEET), np.hstack(columns), [cv2.IMWRITE_JPEG_QUALITY, 90])


def frames_at(path: Path, indices: list[int], width: int, height: int) -> np.ndarray:
    """The decoded frames with these numbers (counted from 0), as BGR."""
    pick = "+".join(f"eq(n\\,{index})" for index in indices)
    out = subprocess.run(
        ["ffmpeg", "-nostdin", "-v", "error", "-i", str(path), "-map", "0:v:0",
         "-vf", f"select={pick},{to_bgr_filter()}", "-fps_mode", "passthrough",
         "-frames:v", str(len(indices)), "-f", "rawvideo", "-"],
        check=True, capture_output=True).stdout
    if len(out) != len(indices) * height * width * 3:
        raise RuntimeError(f"{path.name}: got {len(out)} bytes for frames {indices}")
    return np.frombuffer(out, np.uint8).reshape(len(indices), height, width, 3)


def psnr(a: np.ndarray, b: np.ndarray) -> float:
    mse = np.mean((a.astype(np.float64) - b.astype(np.float64)) ** 2)
    return math.inf if mse == 0 else 10 * math.log10(255 ** 2 / mse)


def compare_with_reference(width: int, height: int) -> None:
    if LANG is not languages.KOREAN:
        print(f"psnr_vs_t20=n/a ({REFERENCE.relative_to(ROOT)} is the Korean render)")
        return
    if not REFERENCE.exists():
        print(f"psnr_vs_t20=n/a ({REFERENCE.relative_to(ROOT)} not found)")
        return
    indices = [seconds * FPS for seconds in CHECK_SECONDS]
    ours = frames_at(PREVIEW, indices, width, height)
    theirs = frames_at(REFERENCE, indices, width, height)
    values = [psnr(a, b) for a, b in zip(ours, theirs)]
    each = ", ".join(f"{seconds // 60}:{seconds % 60:02d} {value:.2f}"
                     for seconds, value in zip(CHECK_SECONDS, values))
    print(f"psnr_vs_t20={min(values):.2f} (dB, lowest of {each})")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    languages.add_argument(parser)
    parser.add_argument("--vae", choices=("full", "tiny"), default=DEFAULT_MOUTH["vae"],
                        help="MuseTalk's VAE (default %(default)s)")
    parser.add_argument("--size", type=int, default=DEFAULT_MOUTH["size"],
                        help="MuseTalk's crop side, a multiple of 64 (default %(default)s)")
    parser.add_argument("--restore", choices=RESTORERS, default=DEFAULT_MOUTH["restore"],
                        help="restoration of the generated crop: sr = Real-ESRGAN compact x4 (default %(default)s)")
    parser.add_argument("--out", type=Path, help="write the preview here instead (no hands sheet)")
    args = parser.parse_args()
    use_language(args.lang)
    if args.restore == "sr" and args.size != lipsync.SIZE:
        parser.error("--restore sr needs --size 256")
    global PREVIEW, HANDS_SHEET
    if args.out is not None:
        PREVIEW = args.out if args.out.is_absolute() else ROOT / args.out
        HANDS_SHEET = None
    missing = [p for p in (VIDEO, VOICE, MIX, PLACEMENTS, TRANSCRIPT) if not p.exists()]
    if missing:
        rerun = "" if LANG is languages.KOREAN else f" --lang {LANG.code}"
        print(f"missing {[str(p) for p in missing]} (run python tools/render_dub_preview.py{rerun})")
        return 1
    print(f"GPU={gpu_name()}")
    if LANG is not languages.KOREAN:
        print(f"lang={LANG.code} ({LANG.name})")
    width, height = video_size()
    source = source_frame_count()
    print(f"source={width}x{height} @ {FPS}fps first {SECONDS}s = {source} frames")

    # The batch comes from the machine's VRAM budget: 8 on laptop-3060 (6 GB), 16 on laptop-5090.
    host = machine.detect()
    budget = host.vram_budget_mib
    if args.restore == "sr":    # its outputs and activations, at the largest batch the render uses
        budget -= restore.VRAM_PER_FRAME_MIB * lipsync.RENDER_MAX_BATCH
    batch = lipsync.render_batch_size(budget, args.vae, args.size)
    print(f"machine={host.id} vram_budget_mib={host.vram_budget_mib}")
    cv2.setNumThreads(CV_THREADS)

    started = time.perf_counter()
    model = lipsync.MuseTalk(vae=args.vae, size=args.size)
    model.optimise(batch)
    restorer = None
    if args.restore == "sr":
        restorer = restore.MouthSR()
        restorer.optimise(batch)
    torch.cuda.synchronize()
    load_s = time.perf_counter() - started
    print(f"model=MuseTalk-1.5 vae={args.vae} size={args.size} precision=fp16 batch={batch} "
          f"restore={args.restore if restorer is None else restorer.name} load+graphs={load_s:.1f}s "
          f"cv_threads={CV_THREADS} occlusion_threads={occlusion.THREADS} (no spinning)")

    # Write beside the target and move it into place, so a failed run leaves no half file behind.
    partial = PREVIEW.with_name(f"{PREVIEW.stem}.partial.mp4")
    stages = Stages()
    started = time.perf_counter()
    counts = render(model, width, height, source, partial, stages, restorer)
    total_s = time.perf_counter() - started
    partial.replace(PREVIEW)
    masks = masks_path(PREVIEW)
    partial_masks = masks.with_name(f"{masks.stem}.partial.json")
    save_masks(partial_masks, counts["boxes"], counts["shapes"])
    partial_masks.replace(masks)

    frames = counts["frames"]
    output = decoded_frame_count(PREVIEW)
    print(f"face_detected={counts['detected']}/{frames} dubbed_frames={counts['dubbed']} "
          f"camera_kept={counts['kept']} mouth_covered={counts['covered']}")
    print(f"covered_frames={counts['covered_kept']} covered_fade_frames={counts['covered_fade']}")
    print(f"covered_0:21-0:23={counts['covered_window']} (of {WINDOW[1] - WINDOW[0]} frames)")
    covered_kept, clear_kept = score_labels(counts["shown"])
    print(f"labelled_covered_kept={covered_kept:.3f} labelled_clear_kept={clear_kept:.3f} "
          f"(output frames against {LABELS.name}; ad-lib frames and frames with no face count as camera)")
    switch_covered, switch_clear = score_labels(counts["switched"])
    print(f"labelled_covered_kept_switch_only={switch_covered:.3f} "
          f"labelled_clear_kept_switch_only={switch_clear:.3f} (the hand switch alone)")
    if HANDS_SHEET is not None:
        print(f"wrote {HANDS_SHEET} (frames {', '.join(map(str, SHEET_FRAMES))})")
    print(f"vram_peak_torch={torch.cuda.max_memory_reserved() / 2**20:.0f}MiB")
    print("per-stage ms/frame (each stage's own thread, working time; the stages overlap):")
    for stage in STAGES + (("restore",) if restorer is not None else ()):
        busy = stages.seconds[stage]
        print(f"  {stage:15s}{1000 * busy / frames:8.2f}   busy {100 * busy / total_s:5.1f} %")
    print(f"  {'total':15s}{1000 * total_s / frames:8.2f}   (wall clock)")
    dubbed = max(1, counts["dubbed"])
    print(f"mouth_shape={1000 * stages.seconds['mouth_shape'] / dubbed:.2f} ms per blended frame (part of blend: "
          f"fitting the mouth mask, CPU); sharpening by enlargement: amount {SHARPEN_PER_X} per 1x above 1x")
    print(f"wrote {masks} (the mouth mask of each blended frame, for bench/lipsync_quality.py)")
    print(f"gpu_starved={counts['gpu_starved_s']:.2f}s (MuseTalk waiting for crops, "
          f"including the first batch)")
    generated, batches = counts["generated"], counts["batches"]
    print(f"musetalk_frames={generated} (skipped {frames - generated} known to keep the camera picture) "
          f"in {len(batches)} batches, {1000 * stages.seconds['musetalk'] / max(1, generated):.2f} ms "
          f"per generated frame")
    if len(batches) > 40:   # the last batch may be part empty, so it is left out
        def per_frame(part: list) -> float:
            return 1000 * sum(seconds for _, seconds in part) / sum(count for count, _ in part)
        print(f"musetalk ms per generated frame: first 20 batches {per_frame(batches[:20]):.2f}, "
              f"last 20 {per_frame(batches[-21:-1]):.2f}")
    print(f"pipeline_fps={frames / total_s:.1f} ({frames} frames in {total_s:.1f}s)")
    print(f"wrote {PREVIEW}")
    compare_with_reference(width, height)
    print(f"source_frames={source} output_frames={output}")
    passed = (output == source == SECONDS * FPS and covered_kept >= 0.95 and clear_kept <= 0.05)
    print("PASS" if passed else "FAIL")
    return 0 if passed else 1


if __name__ == "__main__":
    sys.exit(main())
