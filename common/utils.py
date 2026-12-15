"""Small helpers shared by all members (numpy only, no extra dependencies)."""
import numpy as np

from common.interface import BOX_MARGIN, Box


def crop_with_margin(frame: np.ndarray, box: Box, margin: float = BOX_MARGIN) -> np.ndarray:
    """Expand the box by `margin` on every side, clip it to the frame and crop.

    The crop keeps its own size. Resizing to CLASSIFIER_INPUT_SIZE is done
    by the classifier, after any enhancement.
    """
    h, w = frame.shape[:2]
    dx, dy = int(box.w * margin), int(box.h * margin)
    x0, y0 = max(0, box.x - dx), max(0, box.y - dy)
    x1, y1 = min(w, box.x + box.w + dx), min(h, box.y + box.h + dy)
    return frame[y0:y1, x0:x1]
