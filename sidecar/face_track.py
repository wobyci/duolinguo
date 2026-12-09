"""Track the broadcaster's face and cut a stable square crop for lip sync.

Detector: YuNet (OpenCV Zoo, MIT) through OpenCV, which gives a face box and five
landmarks (eyes, nose tip, mouth corners). It runs on CPU: the pip builds of
OpenCV have no CUDA backend.

The crop follows the framing MuseTalk expects: the centre sits on the nose
bridge and the bottom edge just below the chin, so the lower half of the crop is
the lower face. The centre and size are smoothed with One-Euro filters, which are
causal and so also work live.

    tracker = FaceTracker()
    result = tracker.update(frame_bgr, seconds)
    if result.box is not None:
        crop = crop_face(frame_bgr, result.box)
"""

import math
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np

MODELS_DIR = Path(__file__).resolve().parents[1] / "models"
MODEL_REPO = "opencv/face_detection_yunet"
MODEL_FILE = "face_detection_yunet_2023mar.onnx"
MODEL_REVISION = "3cc26e7f1014a5ee5d74a42acee58bafc9d0a310"

DETECT_SHORT_SIDE = 288# frames are shrunk to this before detection
SCORE_THRESHOLD = 0.7
CROP_SIZE = 256             # what MuseTalk takes

NOSE_BRIDGE = 0.7           # crop centre: this far from the eye midpoint to the nose tip
CHIN_MARGIN = 1.08          # half side = (box bottom - centre) times this


@dataclass(frozen=True)
class CropBox:
    """A square in frame pixels. It may reach past the frame edges."""

    cx: float
    cy: float
    side: float

    @property
    def x0(self) -> float:
        return self.cx - self.side / 2

    @property
    def y0(self) -> float:
        return self.cy - self.side / 2

    def matrix(self, size: int = CROP_SIZE) -> np.ndarray:
        """2x3 affine from frame pixel coordinates to crop pixel coordinates."""
        s = size / self.side
        return np.array([[s, 0.0, (0.5 - self.x0) * s - 0.5],
                         [0.0, s, (0.5 - self.y0) * s - 0.5]])


@dataclass(frozen=True)
class Face:
    """One detection, in frame pixels."""

    x: float
    y: float
    w: float
    h: float
    landmarks: np.ndarray   # (5, 2): right eye, left eye, nose tip, right and left mouth corner
    score: float


@dataclass(frozen=True)
class TrackResult:
    detected: bool          # a face was found in this frame
    face: Face | None
    raw: CropBox | None     # unsmoothed box from this frame's detection
    box: CropBox | None     # smoothed; held over missed frames, None before the first face


def box_from_face(face: Face) -> CropBox:
    eyes = (face.landmarks[0] + face.landmarks[1]) / 2
    centre = eyes + NOSE_BRIDGE * (face.landmarks[2] - eyes)
    half = (face.y + face.h - centre[1]) * CHIN_MARGIN
    return CropBox(float(centre[0]), float(centre[1]), float(2 * half))


class OneEuro:
    """One-Euro filter (Casiez et al., 2012): smooths hard when still, follows when moving."""

    def __init__(self, min_cutoff: float, beta: float, d_cutoff: float = 1.0):
        self.min_cutoff = min_cutoff
        self.beta = beta
        self.d_cutoff = d_cutoff
        self._t = None
        self._x = 0.0
        self._dx = 0.0

    @staticmethod
    def _alpha(cutoff: float, dt: float) -> float:
        return 1.0 / (1.0 + 1.0 / (2 * math.pi * cutoff * dt))

    def __call__(self, x: float, t: float) -> float:
        if self._t is None:
            self._t, self._x = t, x
            return x
        dt = t - self._t
        if dt <= 0:
            raise ValueError("timestamps must increase")
        self._dx += self._alpha(self.d_cutoff, dt) * ((x - self._x) / dt - self._dx)
        cutoff = self.min_cutoff + self.beta * abs(self._dx)
        self._x += self._alpha(cutoff, dt) * (x - self._x)
        self._t = t
        return self._x


class BoxSmoother:
    def __init__(self):
        self._cx = OneEuro(min_cutoff=1.0, beta=0.05)
        self._cy = OneEuro(min_cutoff=1.0, beta=0.05)
        self._side = OneEuro(min_cutoff=0.3, beta=0.01)  # size changes slowly, or the crop "breathes"

    def __call__(self, box: CropBox, t: float) -> CropBox:
        return CropBox(self._cx(box.cx, t), self._cy(box.cy, t), self._side(box.side, t))


def model_path() -> Path:
    """Path of the YuNet weights in models/, downloading them on first use."""
    from huggingface_hub import hf_hub_download

    args = {"repo_id": MODEL_REPO, "filename": MODEL_FILE,
            "revision": MODEL_REVISION, "cache_dir": MODELS_DIR}
    try:
        return Path(hf_hub_download(local_files_only=True, **args))
    except FileNotFoundError:
        return Path(hf_hub_download(**args))


class FaceTracker:
    """Follow one face through a video. Feed frames in order with their times in seconds."""

    def __init__(self):
        self._detector = cv2.FaceDetectorYN.create(
            str(model_path()), "", (DETECT_SHORT_SIDE, DETECT_SHORT_SIDE), SCORE_THRESHOLD)
        self._smoother = BoxSmoother()
        self._box = None

    def detect(self, frame: np.ndarray) -> list[Face]:
        height, width = frame.shape[:2]
        scale = min(1.0, DETECT_SHORT_SIDE / min(height, width))
        size = (round(width * scale), round(height * scale))
        small = frame if scale == 1.0 else cv2.resize(frame, size, interpolation=cv2.INTER_LINEAR)
        self._detector.setInputSize(size)
        _, rows = self._detector.detect(small)
        if rows is None:
            return []
        back = np.array([width / size[0], height / size[1]])
        faces = []
        for row in rows:
            x, y = row[0:2] * back
            w, h = row[2:4] * back
            faces.append(Face(float(x), float(y), float(w), float(h),
                              row[4:14].reshape(5, 2) * back, float(row[14])))
        return faces

    def _choose(self, faces: list[Face]) -> Face:
        """The largest face at the start, then the one nearest to where it was."""
        if self._box is None:
            return max(faces, key=lambda f: f.w * f.h)
        last = self._box
        return min(faces, key=lambda f: math.dist((box_from_face(f).cx, box_from_face(f).cy),
                                                  (last.cx, last.cy)))

    def update(self, frame: np.ndarray, t: float) -> TrackResult:
        faces = self.detect(frame)
        if not faces:
            return TrackResult(False, None, None, self._box)
        face = self._choose(faces)
        raw = box_from_face(face)
        self._box = self._smoother(raw, t)
        return TrackResult(True, face, raw, self._box)


def crop_face(frame: np.ndarray, box: CropBox, size: int = CROP_SIZE) -> np.ndarray:
    """Cut the box out of the frame at size x size, repeating edge pixels outside the frame."""
    return cv2.warpAffine(frame, box.matrix(size), (size, size),
                          flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
