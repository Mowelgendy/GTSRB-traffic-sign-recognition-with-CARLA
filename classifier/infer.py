"""Classifier inference: the function Member 2 and Member 3 call (issue M1-03).

    from classifier.infer import classify
    class_id, confidence = classify(crop)      # crop: uint8 RGB array (H, W, 3), any size

The weights are loaded once, on the first call (not when the module is imported).
Call load_model() at start-up if you do not want the first frame to pay for it.
Preprocessing is exactly the training one: resize to 64 x 64 and scale to 0..1.
The mean and std normalization lives inside the model, so nothing else is needed.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import torch
from PIL import Image

from classifier.model import build_model
from common.interface import CLASSIFIER_INPUT_SIZE

WEIGHTS_PATH = Path(__file__).resolve().parent / "weights" / "best.pt"
BATCH_SIZE = 256

_model = None
_device = None


def load_model() -> None:
    """Load the weights once. Uses the GPU if there is one, otherwise the CPU."""
    global _model, _device
    if _model is not None:
        return
    if not WEIGHTS_PATH.exists():
        raise FileNotFoundError(
            f"Classifier weights not found: {WEIGHTS_PATH}\n"
            "Download best.pt from the shared Drive folder (link in classifier/README.md, "
            "folder 'Classifier') and put it in classifier/weights/best.pt."
        )
    _device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    ckpt = torch.load(WEIGHTS_PATH, map_location=_device)
    model = build_model(ckpt["model_name"], dropout=ckpt.get("dropout", 0.3), pretrained=False)
    model.load_state_dict(ckpt["state_dict"])
    _model = model.to(_device).eval()


def _prepare(crop: np.ndarray) -> torch.Tensor:
    """uint8 RGB crop of any size -> float tensor (3, 64, 64) in [0, 1]."""
    a = np.asarray(crop)
    if a.ndim == 2:                       # grayscale
        a = np.stack([a] * 3, axis=-1)
    if a.ndim != 3 or a.shape[2] not in (3, 4) or a.shape[0] < 1 or a.shape[1] < 1:
        raise ValueError(f"crop must be an RGB image of shape (H, W, 3), got {a.shape}")
    a = a[:, :, :3]                       # drop an alpha channel if present
    if a.dtype != np.uint8:
        a = np.clip(a, 0, 255).astype(np.uint8)
    img = Image.fromarray(a).resize((CLASSIFIER_INPUT_SIZE, CLASSIFIER_INPUT_SIZE), Image.BICUBIC)
    return torch.from_numpy(np.array(img)).permute(2, 0, 1).float() / 255.0


def classify_batch(crops: list[np.ndarray]) -> list[tuple[int, float]]:
    """Classify a list of crops. Returns one (class_id, confidence) per crop."""
    if len(crops) == 0:
        return []
    load_model()
    results: list[tuple[int, float]] = []
    with torch.inference_mode():
        for start in range(0, len(crops), BATCH_SIZE):
            batch = torch.stack([_prepare(c) for c in crops[start:start + BATCH_SIZE]]).to(_device)
            probs = torch.softmax(_model(batch), dim=1)
            conf, cls = probs.max(dim=1)
            results += [(int(i), float(c)) for i, c in zip(cls.tolist(), conf.tolist())]
    return results


def classify(crop: np.ndarray) -> tuple[int, float]:
    """One crop (uint8 RGB, any size) -> (class_id 0..42, confidence 0..1)."""
    return classify_batch([crop])[0]
