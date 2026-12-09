"""The visible "AI-generated" label (Korea's AI Basic Act) burned into every preview frame.

Used by tools/render_lipsync_preview.py and tools/render_dub_preview.py, so both
previews carry the same label in the same place.
"""

import cv2
import numpy as np

LABEL = "AI-generated"


def add_label(frame: np.ndarray) -> None:
    """Draw the label in the top-left corner of a BGR frame, in place (scaled to the frame width)."""
    scale = frame.shape[1] / 720
    origin = (round(20 * scale), round(48 * scale))
    for colour, thickness in (((0, 0, 0), 6), ((255, 255, 255), 2)):
        cv2.putText(frame, LABEL, origin, cv2.FONT_HERSHEY_SIMPLEX, scale, colour,
                    max(1, round(thickness * scale)), cv2.LINE_AA)
