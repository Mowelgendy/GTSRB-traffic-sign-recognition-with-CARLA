"""Dummy versions of the three interface functions.

Same signatures as common/interface.py, with fake results. Use them until
the real models exist, so nobody waits for anybody else.
"""
import random

import numpy as np

from common.interface import (
    CLASSIFICATION_THRESHOLD,
    NUM_CLASSES,
    Box,
    Detection,
)
from common.utils import crop_with_margin

_rng = random.Random(42)


def classify(crop: np.ndarray) -> tuple[int, float]:
    """Random class with a random confidence between 0.5 and 1.0."""
    return _rng.randrange(NUM_CLASSES), round(_rng.uniform(0.5, 1.0), 3)


def detect(frame: np.ndarray) -> list[Box]:
    """One fixed box in the middle of the frame."""
    h, w = frame.shape[:2]
    size = max(16, min(h, w) // 4)
    return [Box(x=(w - size) // 2, y=(h - size) // 2, w=size, h=size, score=0.9)]


def run_pipeline(frame: np.ndarray) -> list[Detection]:
    """detect -> crop -> classify, using the dummies above."""
    detections = []
    for box in detect(frame):
        class_id, confidence = classify(crop_with_margin(frame, box))
        if confidence >= CLASSIFICATION_THRESHOLD:
            detections.append(Detection(box=box, class_id=class_id, confidence=confidence))
    return detections
