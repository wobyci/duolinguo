"""Compare MuseTalk output with the full VAE and the tiny one (TAESD).

Run:  python tools/compare_musetalk_vae.py

Generates the frames of one Korean line four ways (full or tiny encoder x full or
tiny decoder) and compares each with the full/full result, which is MuseTalk as
published. Writes out/vae_compare.jpg: one row per sampled frame, columns are the
input crop, full/full, tiny/tiny, full-encoder/tiny-decoder, tiny-encoder/full-decoder.
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import cv2  # noqa: E402
import librosa  # noqa: E402
import numpy as np  # noqa: E402
import torch  # noqa: E402

from bench.musetalk_fps import FPS, LINE_ID, TTS_DIR, line_start, read_crops  # noqa: E402
from sidecar import lipsync  # noqa: E402

SHEET = lipsync.ROOT / "out" / "vae_compare.jpg"
COMBOS = [("full", "full"), ("tiny", "tiny"), ("full", "tiny"), ("tiny", "full")]
MOUTH = (slice(140, 236), slice(64, 192))   # rows, columns of the crop


def sharpness(frames: np.ndarray) -> float:
    """Mean variance of the Laplacian over the mouth area: higher means more detail."""
    return float(np.mean([cv2.Laplacian(cv2.cvtColor(f[MOUTH], cv2.COLOR_BGR2GRAY), cv2.CV_64F).var()
                          for f in frames]))


def psnr(a: np.ndarray, b: np.ndarray) -> float:
    error = np.mean((a.astype(np.float64) - b.astype(np.float64)) ** 2)
    return float(10 * np.log10(255 ** 2 / max(error, 1e-9)))


def motion(frames: np.ndarray) -> np.ndarray:
    return np.abs(np.diff(frames[(slice(None), *MOUTH)].astype(np.float32), axis=0))


def main() -> int:
    samples = librosa.load(TTS_DIR / f"{LINE_ID}.wav", sr=lipsync.SAMPLE_RATE)[0]
    crops = read_crops(line_start(), len(samples) * FPS // lipsync.SAMPLE_RATE)

    model = lipsync.MuseTalk(vae="full")
    tiny = lipsync.load_tiny_vae(model.device, model.dtype)
    full = model.vae
    audio = model.audio_features(samples, fps=FPS)

    outputs = {}
    for encoder, decoder in COMBOS:
        parts = []
        with torch.no_grad():
            for start in range(0, len(crops), 8):
                images = torch.from_numpy(crops[start:start + 8]).to(model.device)
                model.vae = full if encoder == "full" else tiny
                latents = model._encode(images)
                predicted = model._predict(latents, audio[start:start + len(images)])
                model.vae = full if decoder == "full" else tiny
                parts.append(model._decode(predicted).cpu().numpy())
        outputs[encoder, decoder] = np.concatenate(parts)

    reference = outputs["full", "full"]
    print(f"input crops: mouth sharpness={sharpness(crops):.0f}")
    for key, frames in outputs.items():
        top = (slice(None), slice(0, 128))
        mouth = (slice(None), *MOUTH)
        agreement = float(np.corrcoef(motion(frames).mean(axis=(1, 2, 3)),
                                      motion(reference).mean(axis=(1, 2, 3)))[0, 1])
        print(f"encoder={key[0]} decoder={key[1]}: "
              f"mouth_psnr_vs_full={psnr(frames[mouth], reference[mouth]):.1f}dB "
              f"upper_half_psnr_vs_input={psnr(frames[top], crops[top]):.1f}dB "
              f"mouth_sharpness={sharpness(frames):.0f} "
              f"mouth_motion={motion(frames).mean():.2f} motion_corr_vs_full={agreement:.2f}")

    picks = np.linspace(8, len(crops) - 9, 8).astype(int)
    columns = [crops] + [outputs[key] for key in COMBOS]
    sheet = np.vstack([np.hstack([column[i] for column in columns]) for i in picks])
    cv2.imwrite(str(SHEET), sheet)
    print(f"wrote {SHEET}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
