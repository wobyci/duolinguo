"""Mouth restoration experiment (T30): ways to give the generated mouth more detail on top of T29, scored by T28's bench.

    python bench/mouth_restore.py                    # every candidate, Korean, first 2 min
    python bench/mouth_restore.py --only sr,tiny     # some of them (t29, the reference, is always run)
    python bench/mouth_restore.py --reuse            # use renders and scores already made by an earlier run

For each candidate, tools/render_lipsync_preview.py renders the first 2 min with the candidate's settings to
out/restore_<name>_ko.mp4 (and its masks file), then bench/lipsync_quality.py scores that video. Each run's output is
kept in out/restore_<name>_ko.render.log and .quality.log. One line per candidate:

    name= sharpness_near= sharpness_all= LSE-C= LSE-D= seam= pipeline_fps= licence= commercial= frames=

then `adopted=<name>` or `adopted=none`. The reference `t29` is the T29 setting rendered the same way in the same run
(MuseTalk 1.5 as published, full VAE, 256x256 crop, no restoration), so the speed and the scores are measured under the
same conditions. The candidates:

    sr            Real-ESRGAN compact x4 (realesr-general-x4v3) on the mouth band of each 256 crop; the blend pastes
                  from the 1024 px result (sidecar/restore.py). Full VAE.
    sr_tiny       the same with MuseTalk's VAE swapped for TAESD (--vae tiny), to make room on the GPU.
    tiny          TAESD alone: shows what the tiny VAE costs, so sr_tiny can be read.
    size384       MuseTalk run on 384x384 crops (the model was trained at 256); pasted from the 384 crop.
    size384_tiny  the same with TAESD.

A candidate is adopted only if (TASKS.md T30) its licence allows commercial use, sharpness_near is at least 20 % above
t29's, LSE-C is no more than 0.3 below and LSE-D no more than 0.3 above t29's, pipeline_fps >= 25, the render keeps all
3000 frames, and seam <= 1.5 (T29's limit). The best sharpness_near among those wins. Adopting it is left to a person
or the task run: put its settings in DEFAULT_MOUTH in tools/render_lipsync_preview.py and render both languages again.

Also writes out/restore_sheet_ko.jpg: the mouth at 1:1 frame pixels on the 6 largest-face frames t29 scored (at least
2 s apart), camera on top, then t29, then every candidate. Prints the GPU name and the machine id.
"""
from __future__ import annotations

import argparse
import json
import re
import subprocess
import sys
from dataclasses import dataclass, field
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "tools"))
from sidecar import machine  # noqa: E402
from sidecar.face_track import CROP_SIZE, FaceTracker  # noqa: E402

import make_before_after_sheet as sheets  # noqa: E402

OUT = ROOT / "out"
SOURCE = ROOT / "samples" / "host_10min.mp4"
SHEET = OUT / "restore_sheet_ko.jpg"
FRAMES = 3000

# The adoption rule (TASKS.md T30).
NEAR_GAIN = 1.20
LSE_SLACK = 0.3
MIN_FPS = 25.0
MAX_SEAM = 1.5

MUSETALK = "MuseTalk-1.5:MIT(HDTF-flag)+sd-vae-ft-mse:MIT"


@dataclass
class Candidate:
    name: str
    flags: list
    licence: str            # the models this candidate adds to the pipeline (no spaces: printed as key=value)
    commercial: bool        # every licence in it allows commercial use
    note: str
    values: dict = field(default_factory=dict)

    @property
    def video(self) -> Path:
        return OUT / f"restore_{self.name}_ko.mp4"


CANDIDATES = [
    Candidate("t29", ["--vae", "full", "--size", "256", "--restore", "none"], MUSETALK, True,
              "reference: T29 as committed"),
    Candidate("sr", ["--vae", "full", "--size", "256", "--restore", "sr"],
              "Real-ESRGAN-realesr-general-x4v3:BSD-3-Clause", True,
              "Real-ESRGAN compact x4 on the mouth band, full VAE"),
    Candidate("sr_tiny", ["--vae", "tiny", "--size", "256", "--restore", "sr"],
              "Real-ESRGAN-realesr-general-x4v3:BSD-3-Clause+TAESD:MIT", True,
              "Real-ESRGAN compact x4 on the mouth band, TAESD"),
    Candidate("tiny", ["--vae", "tiny", "--size", "256", "--restore", "none"], "TAESD:MIT", True,
              "TAESD alone (to read sr_tiny)"),
    Candidate("size384", ["--vae", "full", "--size", "384", "--restore", "none"], MUSETALK, True,
              "MuseTalk at 384x384 (trained at 256), full VAE"),
    Candidate("size384_tiny", ["--vae", "tiny", "--size", "384", "--restore", "none"], "TAESD:MIT", True,
              "MuseTalk at 384x384 (trained at 256), TAESD"),
]


def gpu_name() -> str:
    out = subprocess.run(["nvidia-smi", "--query-gpu=name", "--format=csv,noheader"], capture_output=True, text=True)
    return out.stdout.strip().splitlines()[0] if out.returncode == 0 and out.stdout.strip() else "unknown"


def run_logged(command: list, log: Path, reuse: bool) -> str:
    """Run a command (or, with reuse, read the log of an earlier run that ended well); its output."""
    if reuse and log.exists():
        text = log.read_text(encoding="utf-8", errors="replace")
        if text.rstrip().endswith(("PASS", "OK")):
            return text
    result = subprocess.run([sys.executable, *command], cwd=ROOT, capture_output=True, text=True,
                            encoding="utf-8", errors="replace")
    text = result.stdout + result.stderr
    log.write_text(text, encoding="utf-8")
    if result.returncode != 0:
        tail = "\n".join(text.strip().splitlines()[-15:])
        raise RuntimeError(f"{' '.join(command)} exited {result.returncode} (log {log.relative_to(ROOT)}):\n{tail}")
    return text


def number(pattern: str, text: str) -> float:
    found = re.findall(pattern, text, re.M)
    if not found:
        raise RuntimeError(f"no {pattern!r} in the output")
    return float(found[-1])


def measure(candidate: Candidate, reuse: bool) -> None:
    render_log = candidate.video.with_suffix(".render.log")
    quality_log = candidate.video.with_suffix(".quality.log")
    rel = candidate.video.relative_to(ROOT).as_posix()
    print(f"[{candidate.name}] {candidate.note}: rendering {rel} ...", flush=True)
    text = run_logged(["tools/render_lipsync_preview.py", *candidate.flags, "--out", rel], render_log, reuse)
    frames = re.findall(r"source_frames=(\d+) output_frames=(\d+)", text)
    restore_ms = re.findall(r"^\s+restore\s+([\d.]+)", text, re.M)
    candidate.values.update(
        pipeline_fps=number(r"pipeline_fps=([\d.]+)", text),
        musetalk_ms=number(r"^\s+musetalk\s+([\d.]+)", text),
        restore_ms=float(restore_ms[-1]) if restore_ms else 0.0,
        batch=int(number(r"batch=(\d+)", text)),
        vram_mib=number(r"vram_peak_torch=(\d+)MiB", text),
        frames_ok=bool(frames) and frames[-1] == (str(FRAMES), str(FRAMES)))
    print(f"[{candidate.name}] scoring ...", flush=True)
    run_logged(["bench/lipsync_quality.py", "--video", rel], quality_log, reuse)
    scores = json.loads((OUT / f"lipsync_quality_ko_{candidate.video.stem}.json").read_text(encoding="utf-8"))
    candidate.values.update({key: scores["values"][key] for key in
                             ("sharpness_near", "sharpness_all", "sharpness_far", "sharpness_mid", "seam",
                              "lse_c", "lse_d")})
    candidate.values["rows"] = scores["frames"]


def verdict(candidate: Candidate, reference: Candidate) -> list[str]:
    """Reasons the candidate cannot be adopted (empty: it can)."""
    v, r = candidate.values, reference.values
    reasons = []
    if not candidate.commercial:
        reasons.append("licence not commercial")
    if v["sharpness_near"] < NEAR_GAIN * r["sharpness_near"]:
        reasons.append(f"sharpness_near {100 * (v['sharpness_near'] / r['sharpness_near'] - 1):+.0f}% < "
                       f"+{100 * (NEAR_GAIN - 1):.0f}%")
    if v["lse_c"] < r["lse_c"] - LSE_SLACK:
        reasons.append(f"LSE-C {v['lse_c'] - r['lse_c']:+.3f}")
    if v["lse_d"] > r["lse_d"] + LSE_SLACK:
        reasons.append(f"LSE-D {v['lse_d'] - r['lse_d']:+.3f}")
    if v["pipeline_fps"] < MIN_FPS:
        reasons.append(f"pipeline_fps {v['pipeline_fps']:.1f} < {MIN_FPS:.0f}")
    if v["seam"] > MAX_SEAM:
        reasons.append(f"seam {v['seam']:.3f} > {MAX_SEAM}")
    if not v["frames_ok"]:
        reasons.append("frame count")
    return reasons


def write_sheet(reference: Candidate, others: list[Candidate]) -> None:
    rows = reference.values["rows"]
    picks = []
    for row in sorted(rows, key=lambda r: r["side"], reverse=True):
        if all(abs(row["frame"] - p["frame"]) >= sheets.MIN_GAP for p in picks):
            picks.append(row)
        if len(picks) == sheets.COUNT:
            break
    picks.sort(key=lambda r: r["frame"])
    wanted = {p["frame"] for p in picks}
    camera = sheets.read_frames(SOURCE, wanted)
    videos = [(c, sheets.read_frames(c.video, wanted),
               {r["frame"]: r["sharpness"] for r in c.values["rows"]}) for c in [reference, *others]]
    detector = FaceTracker()
    columns = []
    for pick in picks:
        index, side = pick["frame"], pick["side"]
        faces = detector.detect(camera[index])
        if not faces:
            raise RuntimeError(f"no face in camera frame {index}")
        marks = max(faces, key=lambda f: f.w * f.h).landmarks
        cx, cy = (marks[3] + marks[4]) / 2
        cy += 0.15 * sheets.TILE_HEIGHT
        tiles = [sheets.tile(camera[index], cx, cy, f"camera {index / 25:.1f}s box {side:.0f}px x{side / CROP_SIZE:.2f}")]
        for candidate, frames, sharp in videos:
            score = f"{sharp[index]:.2f}" if index in sharp else "n/a"
            tiles.append(sheets.tile(frames[index], cx, cy, f"{candidate.name} sharpness {score}"))
        columns.append(np.vstack(tiles))
    sheet = np.hstack(columns)
    cv2.imwrite(str(SHEET), sheet, [cv2.IMWRITE_JPEG_QUALITY, 92])
    print(f"wrote {SHEET.relative_to(ROOT)} ({sheet.shape[1]}x{sheet.shape[0]}; frames "
          f"{', '.join(str(p['frame']) for p in picks)}; rows: camera, {', '.join(c.name for c, _, _ in videos)}; "
          f"1:1 frame pixels)")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--only", help="comma-separated candidate names (t29 is always run)")
    parser.add_argument("--reuse", action="store_true",
                        help="use the logs and videos of an earlier run where they ended well")
    args = parser.parse_args()
    chosen = CANDIDATES
    if args.only:
        names = set(args.only.split(","))
        unknown = names - {c.name for c in CANDIDATES}
        if unknown:
            parser.error(f"unknown candidates {sorted(unknown)}")
        chosen = [c for c in CANDIDATES if c.name == "t29" or c.name in names]
    host = machine.detect()
    print(f"GPU={gpu_name()} machine={host.id} vram_budget_mib={host.vram_budget_mib}")

    for candidate in chosen:
        measure(candidate, args.reuse)
    reference, others = chosen[0], chosen[1:]

    print(f"results (machine={host.id}, Korean, first 2 min; adoption against t29: sharpness_near x{NEAR_GAIN}, "
          f"LSE within {LSE_SLACK}, pipeline_fps >= {MIN_FPS:.0f}, seam <= {MAX_SEAM}):")
    adoptable = []
    for candidate in chosen:
        v = candidate.values
        print(f"name={candidate.name} sharpness_near={v['sharpness_near']:.3f} sharpness_all={v['sharpness_all']:.3f} "
              f"LSE-C={v['lse_c']:.3f} LSE-D={v['lse_d']:.3f} seam={v['seam']:.3f} "
              f"pipeline_fps={v['pipeline_fps']:.1f} licence={candidate.licence} "
              f"commercial={'yes' if candidate.commercial else 'no'} frames={'ok' if v['frames_ok'] else 'WRONG'}")
        extra = f"  sharpness_far={v['sharpness_far']:.3f} sharpness_mid={v['sharpness_mid']:.3f} " \
                f"batch={v['batch']} musetalk_ms={v['musetalk_ms']:.2f}"
        if v["restore_ms"]:
            extra += f" restore_ms={v['restore_ms']:.2f} (GPU, inside musetalk_ms)"
        extra += f" vram_peak_torch={v['vram_mib']:.0f}MiB"
        if candidate is not reference:
            reasons = verdict(candidate, reference)
            extra += f" near_vs_t29={100 * (v['sharpness_near'] / reference.values['sharpness_near'] - 1):+.0f}% "
            extra += "-> adoptable" if not reasons else f"-> not adopted: {'; '.join(reasons)}"
            if not reasons:
                adoptable.append(candidate)
        print(extra)
    if others:
        write_sheet(reference, others)
    best = max(adoptable, key=lambda c: c.values["sharpness_near"], default=None)
    print(f"adopted={'none' if best is None else best.name}")
    if best is not None:
        print(f"to adopt: DEFAULT_MOUTH in tools/render_lipsync_preview.py <- {' '.join(best.flags)}, "
              f"then render --lang ko and --lang zh")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
