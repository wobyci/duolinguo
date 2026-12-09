"""Find frames where a hand covers the mouth, and switch to the camera picture there.

Models: the MediaPipe palm detector and hand landmarks, as converted to ONNX by
the OpenCV Zoo (Apache-2.0). They run in onnxruntime on CPU with its telemetry
events turned off; the mediapipe package itself is not used.

A frame is "covered" when a hand skeleton, drawn thick, overlaps the part of the
face the blend repaints (sidecar/blend.py). The search is a square around the
tracked face, so a hand is found when it comes near, whatever else is in the
picture. Only hands are found: a product or cup held in front of the mouth is not.

CameraSwitch turns the per-frame answers into the weight of the generated mouth,
so the picture crossfades instead of jumping. It looks a few frames ahead, so its
weights come out LOOKAHEAD frames late.

    detector = OcclusionDetector()
    switch = CameraSwitch()
    weights = switch.push(detector.covered(frame_bgr, box))  # for older frames
    weights += switch.flush()                                # at the end

0 keeps the camera picture, 1 takes the generated mouth.
"""

import math
from pathlib import Path

import cv2
import numpy as np

from sidecar import blend
from sidecar.face_track import CROP_SIZE, MODELS_DIR, CropBox

PALM = ("opencv/palm_detection_mediapipe", "palm_detection_mediapipe_2023feb.onnx",
        "233e619dcea1759bf6de707b9b904fe30881ea55")
HAND = ("opencv/handpose_estimation_mediapipe", "handpose_estimation_mediapipe_2023feb.onnx",
        "4b2a0b446e5cf2f11fb6b2c7251091c035d2c1f7")
THREADS = 4

SEARCH_SCALE = 2.4      # side of the searched square, in face box sides
SEARCH_DOWN = 0.2       # and its centre this far below the face box's: hands come from below
PALM_SIZE = 192         # model inputs
HAND_SIZE = 224
PALM_SCORE = 0.5
HAND_SCORE = 0.5
MAX_HANDS = 2

THICKNESS = 12          # of the drawn hand skeleton, in 256x256 crop pixels
MASK_RADIUS = 0.85      # of the blend mask's outline; its faint outer rim does not count
MIN_PIXELS = 150        # of hand inside that, in 256x256 crop pixels

FADE_FRAMES = 3         # crossfade into and out of the camera picture
HOLD_FRAMES = 6         # shorter clear gaps between covered frames stay on the camera
LOOKAHEAD = FADE_FRAMES + HOLD_FRAMES

# Landmarks joined into the fingers, and the ones around the palm.
FINGERS = ((0, 1, 2, 3, 4), (0, 5, 6, 7, 8), (9, 10, 11, 12), (13, 14, 15, 16),
           (0, 17, 18, 19, 20), (5, 9, 13, 17))
PALM_OUTLINE = (0, 1, 5, 9, 13, 17)


def model_path(repo: str, filename: str, revision: str) -> Path:
    """Path of the weights in models/, downloading them on first use."""
    from huggingface_hub import hf_hub_download

    args = {"repo_id": repo, "filename": filename, "revision": revision, "cache_dir": MODELS_DIR}
    try:
        return Path(hf_hub_download(local_files_only=True, **args))
    except FileNotFoundError:
        return Path(hf_hub_download(**args))


def _session(model: tuple, spinning: bool = True):
    import onnxruntime

    onnxruntime.disable_telemetry_events()  # the Windows build has them on by default
    options = onnxruntime.SessionOptions()
    options.intra_op_num_threads = THREADS
    if not spinning:
        options.add_session_config_entry("session.intra_op.allow_spinning", "0")
    return onnxruntime.InferenceSession(str(model_path(*model)), options,
                                        providers=["CPUExecutionProvider"])


def _anchors() -> np.ndarray:
    """Centres of the palm detector's 2016 anchors, as fractions of its input."""
    centres = []
    for cells, per_cell in ((24, 2), (12, 6)):
        for y in range(cells):
            for x in range(cells):
                centres += [((x + 0.5) / cells, (y + 0.5) / cells)] * per_cell
    return np.array(centres)


def _rgb_input(image: np.ndarray) -> np.ndarray:
    return cv2.cvtColor(image, cv2.COLOR_BGR2RGB).astype(np.float32)[None] / 255


class OcclusionDetector:
    def __init__(self, spinning: bool = True):
        """spinning=False stops onnxruntime's worker threads from busy-waiting between calls.
        They then hold no CPU cores between frames, which other threads running at the same
        time need (see tools/render_lipsync_preview.py); a call can take a little longer."""
        self._palm = _session(PALM, spinning)
        self._hand = _session(HAND, spinning)
        self._anchors = _anchors()
        y, x = np.mgrid[0:CROP_SIZE, 0:CROP_SIZE] + 0.5
        radius = (np.abs((x - blend.CENTRE_X) / blend.RADIUS_X) ** blend.POWER
                  + np.abs((y - blend.CENTRE_Y) / blend.RADIUS_Y) ** blend.POWER) ** (1 / blend.POWER)
        self._area = radius < MASK_RADIUS

    def _palms(self, frame: np.ndarray, box: CropBox) -> list[tuple[np.ndarray, float, np.ndarray]]:
        """(centre, size, fingers direction) of palms near the face, in frame pixels."""
        search = CropBox(box.cx, box.cy + SEARCH_DOWN * box.side, box.side * SEARCH_SCALE)
        image = cv2.warpAffine(frame, search.matrix(PALM_SIZE), (PALM_SIZE, PALM_SIZE),
                               flags=cv2.INTER_LINEAR)
        outputs = self._palm.run(None, {self._palm.get_inputs()[0].name: _rgb_input(image)})
        values = next(o for o in outputs if o.shape[-1] == 18)[0]
        logits = next(o for o in outputs if o.shape[-1] == 1)[0, :, 0]
        scores = 1 / (1 + np.exp(-np.clip(logits, -50, 50)))

        origin = np.array([search.x0, search.y0])

        def in_frame(point: np.ndarray, anchor: np.ndarray) -> np.ndarray:
            return origin + (point / PALM_SIZE + anchor) * search.side

        palms = []
        for index in np.argsort(-scores):
            if scores[index] <= PALM_SCORE or len(palms) == MAX_HANDS:
                break
            anchor = self._anchors[index]
            centre = in_frame(values[index, :2], anchor)
            size = float(values[index, 2:4].max()) / PALM_SIZE * search.side
            if size <= 0 or any(math.dist(centre, other) < 0.5 * max(size, s)
                                for other, s, _ in palms):
                continue    # the same hand again
            wrist = in_frame(values[index, 4:6], anchor)
            middle = in_frame(values[index, 8:10], anchor)     # base of the middle finger
            palms.append((centre, size, middle - wrist))
        return palms

    def _landmarks(self, frame: np.ndarray, centre: np.ndarray, size: float,
                   direction: np.ndarray) -> np.ndarray | None:
        """The 21 hand points in frame pixels, or None if the model sees no hand there."""
        angle = math.atan2(direction[0], -direction[1])
        up = np.array([math.sin(angle), -math.cos(angle)])
        right = np.array([math.cos(angle), math.sin(angle)])
        middle = centre + up * 0.5 * size       # MediaPipe's palm-to-hand rectangle
        half = 1.3 * size
        corners = [middle + (up - right) * half, middle + (up + right) * half,
                   middle - (up + right) * half]
        matrix = cv2.getAffineTransform(
            np.float32(corners), np.float32([[0, 0], [HAND_SIZE, 0], [0, HAND_SIZE]]))
        image = cv2.warpAffine(frame, matrix, (HAND_SIZE, HAND_SIZE))
        outputs = self._hand.run(None, {self._hand.get_inputs()[0].name: _rgb_input(image)})
        if float(outputs[1].ravel()[0]) < HAND_SCORE:
            return None
        inverse = cv2.invertAffineTransform(matrix)
        return outputs[0].reshape(21, 3)[:, :2] @ inverse[:, :2].T + inverse[:, 2]

    def _pixels_in_mask(self, landmarks: np.ndarray, box: CropBox) -> int:
        points = (landmarks - [box.x0, box.y0]) * (CROP_SIZE / box.side)
        points = np.round(points).astype(np.int32)
        canvas = np.zeros((CROP_SIZE, CROP_SIZE), np.uint8)
        cv2.polylines(canvas, [points[list(chain)] for chain in FINGERS], False, 1, THICKNESS)
        cv2.fillConvexPoly(canvas, points[list(PALM_OUTLINE)], 1)
        return int(np.count_nonzero(canvas[self._area]))

    def covered(self, frame: np.ndarray, box: CropBox) -> bool:
        """Is a hand in front of the part of the face that the blend would repaint?"""
        for palm in self._palms(frame, box):
            landmarks = self._landmarks(frame, *palm)
            if landmarks is not None and self._pixels_in_mask(landmarks, box) >= MIN_PIXELS:
                return True
        return False


class CameraSwitch:
    """Per-frame weight of the generated mouth, from covered flags fed in frame order."""

    def __init__(self):
        self._flags: list[bool] = []
        self._done = 0      # frames whose weight has been returned

    def _blocked(self, index: int) -> bool:
        """On the camera: covered, or in a short gap between covered frames."""
        if self._flags[index]:
            return True
        before = next((i for i in range(index - 1, max(-1, index - HOLD_FRAMES - 1), -1)
                       if self._flags[i]), None)
        if before is None:
            return False
        return any(self._flags[index + 1:before + HOLD_FRAMES + 2])

    def _weight(self, index: int) -> float:
        for distance in range(FADE_FRAMES + 1):
            for other in (index - distance, index + distance):
                if 0 <= other < len(self._flags) and self._blocked(other):
                    return distance / (FADE_FRAMES + 1)
        return 1.0

    def _release(self, upto: int) -> list[float]:
        weights = [self._weight(i) for i in range(self._done, upto)]
        self._done = max(self._done, upto)
        return weights

    def push(self, covered: bool) -> list[float]:
        """Add the next frame; returns the weights that are now settled, oldest first."""
        self._flags.append(bool(covered))
        return self._release(len(self._flags) - LOOKAHEAD)

    def flush(self) -> list[float]:
        """The weights of the last frames, at the end of the clip."""
        return self._release(len(self._flags))
