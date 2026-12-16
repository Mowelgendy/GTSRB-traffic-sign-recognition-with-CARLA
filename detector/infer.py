"""Sign detector inference: detect(frame) from common/interface.py (issue M2-03).

    from detector.infer import detect
    boxes = detect(frame)          # frame: uint8 RGB array (H, W, 3); list[Box], best first

The weights are loaded once, on the first call. Call load_model() at start-up if the
first frame should not pay for it.

Assumptions (also in detector/README.md):
1. Weights: detector/weights/best.pt (download from the shared Drive, folder Detector/).
   The environment variable DETECTOR_WEIGHTS can point to another file (e.g. best_carla.pt).
2. ultralytics treats a numpy image as BGR, so the RGB frame is flipped to BGR first.
3. Inference runs at the image size the model was trained with (960 for yolo11n_960).
4. Boxes are clipped to the frame and turned into integers: x, y = floor of the top-left
   corner, w, h = rounded size, at least 1 pixel.
5. A frame with no pixels returns []; a frame that is not (H, W, 3) or (H, W, 4) raises
   ValueError. A 4th (alpha) channel is dropped, a grayscale frame is stacked to 3 channels.
"""
from __future__ import annotations

import math
import os
from pathlib import Path

import numpy as np

from common.interface import DETECTION_THRESHOLD, Box

WEIGHTS_PATH = Path(os.environ.get(
    "DETECTOR_WEIGHTS", Path(__file__).resolve().parent / "weights" / "best.pt"))
DEFAULT_IMGSZ = 960

_model = None
_device = None
_imgsz = DEFAULT_IMGSZ


def load_model() -> None:
    """Load the YOLO weights once. Uses the first GPU if there is one, otherwise the CPU."""
    global _model, _device, _imgsz
    if _model is not None:
        return
    if not WEIGHTS_PATH.exists():
        raise FileNotFoundError(
            f"Detector weights not found: {WEIGHTS_PATH}\n"
            "Download best.pt from the shared Drive (link in detector/README.md, folder "
            "'Detector') and put it in detector/weights/best.pt."
        )
    import torch
    from ultralytics import YOLO

    _device = 0 if torch.cuda.is_available() else "cpu"
    _model = YOLO(str(WEIGHTS_PATH))
    train_args = (getattr(_model, "ckpt", None) or {}).get("train_args", {}) or {}
    _imgsz = int(train_args.get("imgsz", DEFAULT_IMGSZ))


def _to_bgr(frame: np.ndarray) -> np.ndarray | None:
    """RGB(A) or grayscale uint8 frame -> contiguous BGR uint8, or None if it has no pixels."""
    a = np.asarray(frame)
    if a.ndim == 2:
        a = np.stack([a] * 3, axis=-1)
    if a.ndim != 3 or a.shape[2] not in (3, 4):
        raise ValueError(f"frame must be an RGB image of shape (H, W, 3), got {a.shape}")
    if a.shape[0] == 0 or a.shape[1] == 0:
        return None
    if a.dtype != np.uint8:
        a = np.clip(a, 0, 255).astype(np.uint8)
    return np.ascontiguousarray(a[:, :, 2::-1])  # RGB -> BGR, drops alpha


def detect(frame: np.ndarray) -> list[Box]:
    """frame: uint8 array (H, W, 3), RGB. Returns sign boxes sorted by score, highest first."""
    bgr = _to_bgr(frame)
    if bgr is None:
        return []
    load_model()
    h, w = bgr.shape[:2]
    result = _model.predict(bgr, imgsz=_imgsz, conf=DETECTION_THRESHOLD,
                            device=_device, verbose=False)[0]
    if result.boxes is None or len(result.boxes) == 0:
        return []

    xyxy = result.boxes.xyxy.cpu().numpy()
    scores = result.boxes.conf.cpu().numpy()
    boxes = []
    for (x0, y0, x1, y1), score in zip(xyxy, scores):
        if score < DETECTION_THRESHOLD:
            continue
        x0, x1 = min(max(float(x0), 0.0), w), min(max(float(x1), 0.0), w)
        y0, y1 = min(max(float(y0), 0.0), h), min(max(float(y1), 0.0), h)
        x, y = math.floor(x0), math.floor(y0)
        bw = max(1, min(round(x1 - x0), w - x))
        bh = max(1, min(round(y1 - y0), h - y))
        if x >= w or y >= h:
            continue
        boxes.append(Box(x=int(x), y=int(y), w=int(bw), h=int(bh), score=float(score)))
    boxes.sort(key=lambda b: b.score, reverse=True)
    return boxes
