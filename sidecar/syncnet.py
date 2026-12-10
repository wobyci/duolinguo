"""SyncNet lip-sync scores: LSE-D (lip-sync error, distance) and LSE-C (confidence).

SyncNet (Chung & Zisserman, "Out of time", 2016) embeds 5 video frames of a face and the
0.2 s of audio under them; in-sync pairs land close together. The scores as used by
Wav2Lip and most lip-sync papers since:
  - for each audio-video offset in -15..+15 frames, the mean distance over all frames;
  - LSE-D = the smallest of those means (lower is better),
  - LSE-C = median of the means minus the smallest (higher is better),
  - offset = the offset with the smallest mean (0 = in sync; positive = audio ahead).

The network and the scoring follow joonson/syncnet_python (MIT, pinned in
tools/setup_syncnet.py; SyncNetModel.py and SyncNetInstance.evaluate), rebuilt here so the
sidecar does not import that repo. Differences from its pipeline, on purpose:
  - Face boxes come from YuNet (sidecar/face_track.py) instead of S3FD; the crop geometry
    (face_crop) is that of its run_pipeline.crop_video: crop_scale 0.4, padding value 110,
    box size and centre median-filtered over 13 frames, resized to 224x224.
  - Crops go straight to the network, without its round trip through an XVID .avi and jpgs.
Values are therefore close to, not identical with, numbers from the original scripts.

An evaluation tool only, not part of the broadcast pipeline. See NIGHT_REPORT.md
"Licences" for the weights.

    net = SyncNet()
    crops = np.stack([face_crop(frame, box) for frame, box in zip(frames, smooth_boxes(boxes))])
    result = net.score(crops, audio_16k)    # audio starting at the first frame
    result.lse_d, result.lse_c, result.offset
"""

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from scipy import signal

ROOT = Path(__file__).resolve().parents[1]
CODE_DIR = ROOT / "third_party" / "syncnet_python"
WEIGHTS = ROOT / "models" / "syncnet" / "syncnet_v2.model"
WEIGHTS_URL = "http://www.robots.ox.ac.uk/~vgg/software/lipsync/data/syncnet_v2.model"
WEIGHTS_SHA256 = "961e8696f888fce4f3f3a6c3d5b3267cf5b343100b238e79b2659bff2c605442"

FPS = 25
SAMPLE_RATE = 16000
SAMPLES_PER_FRAME = SAMPLE_RATE // FPS     # 640
MFCC_PER_FRAME = 4                         # MFCC frames are 10 ms apart
WINDOW = 5                                 # video frames per embedding
VSHIFT = 15                                # offsets tried: -15..+15 frames
CROP = 224
CROP_SCALE = 0.4
PAD_VALUE = 110
SMOOTH = 13                                # median filter over this many frames
BATCH = 64


class _S(nn.Module):
    """syncnet_python's SyncNetModel.S (num_layers_in_fc_layers=1024), same parameter names."""

    def __init__(self, fc: int = 1024):
        super().__init__()
        self.netcnnaud = nn.Sequential(
            nn.Conv2d(1, 64, kernel_size=(3, 3), stride=(1, 1), padding=(1, 1)),
            nn.BatchNorm2d(64), nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=(1, 1), stride=(1, 1)),
            nn.Conv2d(64, 192, kernel_size=(3, 3), stride=(1, 1), padding=(1, 1)),
            nn.BatchNorm2d(192), nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=(3, 3), stride=(1, 2)),
            nn.Conv2d(192, 384, kernel_size=(3, 3), padding=(1, 1)),
            nn.BatchNorm2d(384), nn.ReLU(inplace=True),
            nn.Conv2d(384, 256, kernel_size=(3, 3), padding=(1, 1)),
            nn.BatchNorm2d(256), nn.ReLU(inplace=True),
            nn.Conv2d(256, 256, kernel_size=(3, 3), padding=(1, 1)),
            nn.BatchNorm2d(256), nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=(3, 3), stride=(2, 2)),
            nn.Conv2d(256, 512, kernel_size=(5, 4), padding=(0, 0)),
            nn.BatchNorm2d(512), nn.ReLU(),
        )
        self.netfcaud = nn.Sequential(
            nn.Linear(512, 512), nn.BatchNorm1d(512), nn.ReLU(), nn.Linear(512, fc))
        self.netfclip = nn.Sequential(
            nn.Linear(512, 512), nn.BatchNorm1d(512), nn.ReLU(), nn.Linear(512, fc))
        self.netcnnlip = nn.Sequential(
            nn.Conv3d(3, 96, kernel_size=(5, 7, 7), stride=(1, 2, 2), padding=0),
            nn.BatchNorm3d(96), nn.ReLU(inplace=True),
            nn.MaxPool3d(kernel_size=(1, 3, 3), stride=(1, 2, 2)),
            nn.Conv3d(96, 256, kernel_size=(1, 5, 5), stride=(1, 2, 2), padding=(0, 1, 1)),
            nn.BatchNorm3d(256), nn.ReLU(inplace=True),
            nn.MaxPool3d(kernel_size=(1, 3, 3), stride=(1, 2, 2), padding=(0, 1, 1)),
            nn.Conv3d(256, 256, kernel_size=(1, 3, 3), padding=(0, 1, 1)),
            nn.BatchNorm3d(256), nn.ReLU(inplace=True),
            nn.Conv3d(256, 256, kernel_size=(1, 3, 3), padding=(0, 1, 1)),
            nn.BatchNorm3d(256), nn.ReLU(inplace=True),
            nn.Conv3d(256, 256, kernel_size=(1, 3, 3), padding=(0, 1, 1)),
            nn.BatchNorm3d(256), nn.ReLU(inplace=True),
            nn.MaxPool3d(kernel_size=(1, 3, 3), stride=(1, 2, 2)),
            nn.Conv3d(256, 512, kernel_size=(1, 6, 6), padding=0),
            nn.BatchNorm3d(512), nn.ReLU(inplace=True),
        )

    def forward_aud(self, x: torch.Tensor) -> torch.Tensor:
        return self.netfcaud(self.netcnnaud(x).flatten(1))

    def forward_lip(self, x: torch.Tensor) -> torch.Tensor:
        return self.netfclip(self.netcnnlip(x).flatten(1))


@dataclass(frozen=True)
class SyncScore:
    lse_d: float        # smallest mean distance over the offsets (lower is better)
    lse_c: float        # median mean distance minus the smallest (higher is better)
    offset: int         # frames; 0 = in sync
    frames: int         # embeddings compared


def smooth_boxes(boxes: np.ndarray) -> np.ndarray:
    """(N, 4) face boxes x, y, w, h -> (N, 3) centre x, centre y, half size, median-filtered
    over SMOOTH frames like run_pipeline.crop_video (half size = the larger side / 2)."""
    boxes = np.asarray(boxes, np.float64)
    half = np.maximum(boxes[:, 2], boxes[:, 3]) / 2
    cx = boxes[:, 0] + boxes[:, 2] / 2
    cy = boxes[:, 1] + boxes[:, 3] / 2
    if len(boxes) >= SMOOTH:
        half, cx, cy = (signal.medfilt(v, kernel_size=SMOOTH) for v in (half, cx, cy))
    return np.stack([cx, cy, half], axis=1)


def face_crop(frame: np.ndarray, centre_half: np.ndarray) -> np.ndarray:
    """224x224 BGR crop of run_pipeline.crop_video: from the box top to 1.8 half sizes below the
    centre, 1.4 half sizes either side. Outside the frame is PAD_VALUE grey."""
    import cv2

    cx, cy, bs = (float(v) for v in centre_half)
    pad = int(bs * (1 + 2 * CROP_SCALE))
    padded = cv2.copyMakeBorder(frame, pad, pad, pad, pad, cv2.BORDER_CONSTANT,
                                value=(PAD_VALUE, PAD_VALUE, PAD_VALUE))
    my, mx = cy + pad, cx + pad
    face = padded[int(my - bs):int(my + bs * (1 + 2 * CROP_SCALE)),
                  int(mx - bs * (1 + CROP_SCALE)):int(mx + bs * (1 + CROP_SCALE))]
    return cv2.resize(face, (CROP, CROP))


def mfcc(audio: np.ndarray) -> np.ndarray:
    """(13, T) MFCCs of 16 kHz mono audio, at the int16 scale syncnet_python reads its wav at."""
    import python_speech_features

    samples = np.asarray(audio, np.float64)
    if np.issubdtype(np.asarray(audio).dtype, np.floating):
        samples = samples * 32768.0
    return python_speech_features.mfcc(samples, SAMPLE_RATE).T


class SyncNet:
    def __init__(self, device: str = "cuda"):
        if not WEIGHTS.exists():
            raise FileNotFoundError(f"{WEIGHTS} not found: run python tools/setup_syncnet.py")
        self.device = torch.device(device)
        self.net = _S().to(self.device).eval()
        state = torch.load(WEIGHTS, map_location="cpu", weights_only=True)
        own = self.net.state_dict()
        for name, value in state.items():
            own[name].copy_(value)

    @torch.no_grad()
    def score(self, crops: np.ndarray, audio: np.ndarray) -> SyncScore:
        """crops: (T, 224, 224, 3) uint8 BGR from face_crop, consecutive frames at 25 fps.
        audio: 16 kHz mono starting at the first crop (float in -1..1, or int16)."""
        cc = mfcc(audio)
        length = min(len(crops), len(audio) // SAMPLES_PER_FRAME)
        last = length - WINDOW
        if last <= 0:
            raise ValueError(f"need more than {WINDOW} frames, got {length}")
        video = torch.from_numpy(np.ascontiguousarray(crops[:length])).to(self.device)
        video = video.permute(3, 0, 1, 2).float()[None]      # (1, 3, T, 224, 224), BGR 0..255
        mel = torch.from_numpy(cc).float().to(self.device)[None, None]  # (1, 1, 13, T')
        lips, sounds = [], []
        for start in range(0, last, BATCH):
            frames = range(start, min(last, start + BATCH))
            lips.append(self.net.forward_lip(torch.cat([video[:, :, f:f + WINDOW] for f in frames])))
            sounds.append(self.net.forward_aud(torch.cat(
                [mel[..., f * MFCC_PER_FRAME:f * MFCC_PER_FRAME + WINDOW * MFCC_PER_FRAME]
                 for f in frames])))
        lip, sound = torch.cat(lips).cpu(), torch.cat(sounds).cpu()

        # calc_pdist: each video embedding against the audio embeddings -VSHIFT..+VSHIFT around it
        padded = F.pad(sound, (0, 0, VSHIFT, VSHIFT))
        span = 2 * VSHIFT + 1
        dists = torch.stack([F.pairwise_distance(lip[[i]].repeat(span, 1), padded[i:i + span])
                             for i in range(len(lip))], 1)
        mean = dists.mean(1)
        smallest, at = torch.min(mean, 0)
        return SyncScore(lse_d=float(smallest), lse_c=float(torch.median(mean) - smallest),
                         offset=int(VSHIFT - at), frames=len(lip))
