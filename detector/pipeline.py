"""Full pipeline: detect -> crop -> classify (issue M2-03).

    from detector.pipeline import run_pipeline
    detections = run_pipeline(frame)   # frame: uint8 RGB (H, W, 3); list[Detection]

Check it on one GTSDB image from the repository root:

    python -m detector.pipeline --image data/gtsdb_yolo/images/val/00785.jpg
    python -m detector.pipeline --classifier dummy      # force the dummy classifier
    python -m detector.pipeline --help

Assumptions (also in detector/README.md):
1. Classifier: classifier.infer when classifier/weights/best.pt exists, otherwise
   common.dummies. The choice is made on the first call. Force it with set_classifier()
   or the environment variable PIPELINE_CLASSIFIER = auto | real | dummy.
2. Each crop is passed to classify at its own size, cut with crop_with_margin (10% margin,
   clipped to the frame). common/utils.py says the classifier resizes to 64 x 64 itself,
   after any enhancement, and enhancement works best on the full-resolution crop.
3. All crops of a frame are classified in one batch when the classifier has
   classify_batch (the real one does); otherwise one by one.
4. Detections keep the detector's box and score, and are returned in the detector's
   order (highest detector score first).
"""
from __future__ import annotations

import argparse
import csv
import os
from pathlib import Path
from typing import Callable

import numpy as np

from common.interface import CLASSIFICATION_THRESHOLD, Detection
from common.utils import crop_with_margin
from detector.infer import detect

CLASSIFIER_WEIGHTS = Path(__file__).resolve().parents[1] / "classifier" / "weights" / "best.pt"
CLASS_MAP = Path(__file__).resolve().parents[1] / "common" / "class_map.csv"

_classifier_mode = os.environ.get("PIPELINE_CLASSIFIER", "auto")
_classify_batch: Callable[[list[np.ndarray]], list[tuple[int, float]]] | None = None
classifier_name = ""


def set_classifier(mode: str = "auto") -> None:
    """Choose the classifier: 'auto' (real if its weights exist), 'real' or 'dummy'."""
    global _classifier_mode, _classify_batch, classifier_name
    if mode not in ("auto", "real", "dummy"):
        raise ValueError(f"classifier mode must be auto, real or dummy, got {mode!r}")
    _classifier_mode, _classify_batch, classifier_name = mode, None, ""


def _load_classifier() -> None:
    global _classify_batch, classifier_name
    if _classify_batch is not None:
        return
    use_real = _classifier_mode == "real" or (
        _classifier_mode == "auto" and CLASSIFIER_WEIGHTS.exists())
    if use_real:
        from classifier import infer as clf
        _classify_batch = clf.classify_batch
        classifier_name = "classifier.infer"
    else:
        from common import dummies
        _classify_batch = lambda crops: [dummies.classify(c) for c in crops]
        classifier_name = "common.dummies"


def run_pipeline(frame: np.ndarray) -> list[Detection]:
    """detect, crop, classify. Returns detections above both thresholds."""
    boxes = detect(frame)
    if not boxes:
        return []
    _load_classifier()
    frame = np.asarray(frame)
    kept, crops = [], []
    for box in boxes:
        crop = crop_with_margin(frame, box)
        if crop.size == 0:
            continue
        kept.append(box)
        crops.append(crop)
    if not crops:
        return []
    results = _classify_batch(crops)
    return [Detection(box=box, class_id=int(cls), confidence=float(conf))
            for box, (cls, conf) in zip(kept, results)
            if conf >= CLASSIFICATION_THRESHOLD]


# ---------------------------------------------------------------- check on one image

def class_names() -> dict[int, str]:
    names = {}
    if CLASS_MAP.exists():
        with open(CLASS_MAP, newline="", encoding="utf-8") as f:
            for row in csv.DictReader(f):
                names[int(row["gtsrb_id"])] = row["name"]
    return names


def _read_rgb(path: Path) -> np.ndarray:
    import cv2
    bgr = cv2.imdecode(np.fromfile(str(path), dtype=np.uint8), cv2.IMREAD_COLOR)
    if bgr is None:
        raise SystemExit(f"Could not read image {path}")
    return cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)


def _ground_truth(image: Path, w: int, h: int) -> list[tuple[int, int, int, int]]:
    """Boxes from the YOLO label next to a prepared GTSDB image, if there is one."""
    label = image.parent.parent.parent / "labels" / image.parent.name / (image.stem + ".txt")
    if not label.exists():
        return []
    out = []
    for line in label.read_text().splitlines():
        if line.strip():
            _, cx, cy, bw, bh = (float(v) for v in line.split())
            out.append((int((cx - bw / 2) * w), int((cy - bh / 2) * h), int(bw * w), int(bh * h)))
    return out


def main(argv: list[str] | None = None) -> None:
    data_root = Path(os.environ.get("DATA_ROOT", "./data"))
    parser = argparse.ArgumentParser(
        description="Run detect -> crop -> classify on one image and save an annotated figure.")
    parser.add_argument("--image", type=Path,
                        default=data_root / "gtsdb_yolo" / "images" / "val" / "00785.jpg",
                        help="RGB image to test (default: GTSDB val image 00785, 4 signs)")
    parser.add_argument("--classifier", choices=["auto", "real", "dummy"], default="auto",
                        help="auto: real classifier if classifier/weights/best.pt exists")
    parser.add_argument("--out", type=Path, default=Path("report/figures/m2_pipeline_check.png"),
                        help="annotated output (default: report/figures/m2_pipeline_check.png)")
    parser.add_argument("--seed", type=int, default=42, help="random seed (default: 42)")
    args = parser.parse_args(argv)

    import random
    random.seed(args.seed)
    np.random.seed(args.seed)
    import cv2

    set_classifier(args.classifier)
    frame = _read_rgb(args.image)
    h, w = frame.shape[:2]

    empty = run_pipeline(np.zeros((h, w, 3), np.uint8))
    print(f"Black frame -> {len(empty)} detections (expected 0)")

    boxes = detect(frame)
    detections = run_pipeline(frame)
    names = class_names()
    gt = _ground_truth(args.image, w, h)
    print(f"\n{args.image}: {w}x{h}, classifier = {classifier_name}")
    print(f"detect(): {len(boxes)} boxes with score >= threshold; "
          f"run_pipeline(): {len(detections)} detections; ground truth: {len(gt)} signs")
    for d in detections:
        b = d.box
        print(f"  box=({b.x}, {b.y}, {b.w}, {b.h}) det={b.score:.2f}  "
              f"class {d.class_id:>2} {names.get(d.class_id, '?'):<40} conf={d.confidence:.2f}")

    out = frame.copy()
    thick = max(2, w // 400)
    for x, y, bw, bh in gt:
        cv2.rectangle(out, (x, y), (x + bw, y + bh), (0, 200, 0), thick)
    for d in detections:
        b = d.box
        cv2.rectangle(out, (b.x, b.y), (b.x + b.w, b.y + b.h), (255, 0, 0), thick)
        text = f"{names.get(d.class_id, d.class_id)} {d.confidence:.0%}"
        (tw, th), _ = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, 0.6, 2)
        ty = max(th + 4, b.y - 6)
        cv2.rectangle(out, (b.x, ty - th - 4), (b.x + tw + 4, ty + 2), (255, 0, 0), -1)
        cv2.putText(out, text, (b.x + 2, ty - 2), cv2.FONT_HERSHEY_SIMPLEX, 0.6,
                    (255, 255, 255), 2, cv2.LINE_AA)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    ok, buf = cv2.imencode(".png", cv2.cvtColor(out, cv2.COLOR_RGB2BGR))
    buf.tofile(str(args.out))
    print(f"\nSaved {args.out}  (red: run_pipeline, green: ground truth)")


if __name__ == "__main__":
    main()
