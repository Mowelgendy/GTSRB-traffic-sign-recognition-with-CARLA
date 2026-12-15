"""Training augmentation (issue M1-02), numpy only (OpenCV).

Works on uint8 RGB arrays (H, W, 3) and returns the same. No flips: a mirrored
turn-left sign is a turn-right sign, which is a different class.
Applied to the training set only, never to validation or test.
"""
from __future__ import annotations

import cv2
import numpy as np


class Augment:
    def __init__(self, seed: int | None = None, strength: float = 1.0):
        self.rng = np.random.RandomState(seed)
        self.s = strength

    def __call__(self, img: np.ndarray) -> np.ndarray:
        rng, s = self.rng, self.s
        h, w = img.shape[:2]

        # geometry: small rotation, zoom and shift
        angle = rng.uniform(-10, 10) * s
        scale = 1.0 + rng.uniform(-0.12, 0.12) * s
        tx, ty = rng.uniform(-0.08, 0.08, 2) * w * s
        m = cv2.getRotationMatrix2D((w / 2, h / 2), angle, scale)
        m[:, 2] += (tx, ty)
        img = cv2.warpAffine(img, m, (w, h), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT)

        # light: brightness and contrast (GTSRB has many dark images)
        out = img.astype(np.float32)
        out = (out - 127.5) * (1.0 + rng.uniform(-0.3, 0.3) * s) + 127.5 + rng.uniform(-35, 35) * s
        # sometimes a strong darkening, like a night image
        if rng.rand() < 0.15 * s:
            out *= rng.uniform(0.25, 0.6)

        # quality: blur and noise, like a bad camera
        out = np.clip(out, 0, 255).astype(np.uint8)
        if rng.rand() < 0.25 * s:
            k = int(rng.choice([3, 5]))
            out = cv2.GaussianBlur(out, (k, k), 0)
        if rng.rand() < 0.25 * s:
            noise = rng.normal(0, rng.uniform(3, 12), out.shape)
            out = np.clip(out.astype(np.float32) + noise, 0, 255).astype(np.uint8)
        return out
