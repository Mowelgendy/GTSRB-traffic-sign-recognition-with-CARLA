"""Shared interface for the whole project.

Nobody changes this file without telling the group first.
All images are RGB, 8-bit numpy arrays (H, W, 3). Convert from BGR (OpenCV)
or BGRA (CARLA) when loading.
"""
from dataclasses import dataclass

import numpy as np

NUM_CLASSES = 43                 # GTSRB class ids 0..42
CLASSIFIER_INPUT_SIZE = 64       # crops are resized to 64 x 64 before classify()
BOX_MARGIN = 0.10                # box expanded by 10% before cropping
DETECTION_THRESHOLD = 0.10       # minimum detector score (was 0.40; changed after M2-06, see detector/README.md)
CLASSIFICATION_THRESHOLD = 0.50  # minimum classifier confidence


@dataclass
class Box:
    x: int        # left, pixels, origin at top-left of the frame
    y: int        # top
    w: int        # width
    h: int        # height
    score: float  # detector confidence, 0..1


@dataclass
class Detection:
    box: Box
    class_id: int      # 0..42, GTSRB id
    confidence: float  # classifier confidence, 0..1


def classify(crop: np.ndarray) -> tuple[int, float]:
    """crop: uint8 array (H, W, 3), RGB, any size. Returns (class_id, confidence)."""


def detect(frame: np.ndarray) -> list[Box]:
    """frame: uint8 array (H, W, 3), RGB. Returns sign boxes sorted by score, highest first."""


def run_pipeline(frame: np.ndarray) -> list[Detection]:
    """detect, crop, classify. Returns detections above both thresholds."""
