"""Frame check and enhancement, the first step of the pipeline (Member 1).

    from preprocess.enhance import enhance_frame
    frame, info = enhance_frame(frame)     # uint8 RGB (H, W, 3) in, same shape out

1. diagnose() measures two things on the grey image: exposure (mean brightness, 0..255)
   and contrast (the 95th minus the 5th percentile of the grey histogram).
2. If the frame is fine, it is returned UNCHANGED (the same array, nothing copied).
3. If it is too dark, a gamma curve brings the mean brightness to about TARGET_EXPOSURE.
   If its contrast is still low, a 1%..99% percentile stretch widens the range.
4. A frame that is almost black (mean below BLACK_EXPOSURE) is left alone: nothing
   can be recovered from it and enhancing it would only amplify noise.

Not handled: over-exposed pixels (clipped white has no detail left), blur and noise.
The thresholds are starting values (from the image-enhancement mini-project, now in
enhance_config.json) and must be checked on real frames:

    python -m preprocess.enhance --check data/gtsdb_yolo/images/val --n 40
    python -m preprocess.enhance --help
"""
from __future__ import annotations

import argparse
import json
import os
import random
from pathlib import Path

import cv2
import numpy as np

# The thresholds live in preprocess/enhance_config.json (or the file named by the environment
# variable ENHANCE_CONFIG), so that they can be changed and tested without editing the code.
# These are the starting values, used for any key the file does not contain.
_DEFAULTS = {
    "dark_exposure": 60.0,     # mean grey below this: the frame is dark
    "low_contrast": 80.0,      # P95 - P5 below this: the frame is flat
    "black_exposure": 5.0,     # mean grey below this: too dark to recover, leave it alone
    "target_exposure": 100.0,  # the gamma step aims for this mean grey
    "min_gamma": 0.35,         # never brighten more strongly than this
    "min_range": 20,           # the stretch needs at least this many grey levels in the frame
    "max_gain": 3.0,           # the stretch never multiplies contrast by more than this
    "stretch_top": 240,        # the stretch maps the 99th percentile to this, keeping highlights safe
    "stretch_floor": 15,       # and the 1st percentile to this, so a flat background does not turn pure black
    "sample_step": 2,          # measure on every 2nd pixel (4x faster, same result in practice)
}
CONFIG_PATH = Path(os.environ.get("ENHANCE_CONFIG", Path(__file__).with_name("enhance_config.json")))


def _load_config() -> dict:
    cfg = dict(_DEFAULTS)
    if CONFIG_PATH.exists():
        loaded = json.loads(CONFIG_PATH.read_text(encoding="utf-8"))
        unknown = set(loaded) - set(_DEFAULTS)
        if unknown:
            raise ValueError(f"unknown keys in {CONFIG_PATH}: {sorted(unknown)}")
        cfg.update(loaded)
    return cfg


CONFIG = _load_config()
DARK_EXPOSURE = CONFIG["dark_exposure"]
LOW_CONTRAST = CONFIG["low_contrast"]
BLACK_EXPOSURE = CONFIG["black_exposure"]
TARGET_EXPOSURE = CONFIG["target_exposure"]
MIN_GAMMA = CONFIG["min_gamma"]
MIN_RANGE = CONFIG["min_range"]
MAX_GAIN = CONFIG["max_gain"]
STRETCH_TOP = CONFIG["stretch_top"]
STRETCH_FLOOR = CONFIG["stretch_floor"]
SAMPLE_STEP = CONFIG["sample_step"]


def _grey(frame: np.ndarray) -> np.ndarray:
    return cv2.cvtColor(np.ascontiguousarray(frame), cv2.COLOR_RGB2GRAY)


def _percentile(hist: np.ndarray, q: float) -> int:
    cdf = np.cumsum(hist)
    return int(np.searchsorted(cdf, q / 100.0 * cdf[-1]))


def diagnose(frame: np.ndarray) -> dict:
    """Measure exposure and contrast and decide if the frame needs enhancement."""
    grey = _grey(frame)[::SAMPLE_STEP, ::SAMPLE_STEP]
    hist = np.bincount(grey.ravel(), minlength=256)
    exposure = float(grey.mean())
    contrast = float(_percentile(hist, 95) - _percentile(hist, 5))
    dark = exposure < DARK_EXPOSURE
    flat = contrast < LOW_CONTRAST
    too_black = exposure < BLACK_EXPOSURE
    return dict(exposure=round(exposure, 1), contrast=contrast, dark=dark, low_contrast=flat,
                too_black=too_black, needs=(dark or flat) and not too_black)


def _apply_lut(frame: np.ndarray, lut: np.ndarray) -> np.ndarray:
    return cv2.LUT(frame, lut)


def enhance_frame(frame: np.ndarray) -> tuple[np.ndarray, dict]:
    """Return (frame, info). A good frame comes back as the same array, untouched.

    info holds the measurements, the decision and `applied`, the list of steps used
    (empty when the frame was left alone).
    """
    frame = np.asarray(frame)
    info = diagnose(frame)
    info["applied"] = []
    if not info["needs"]:
        return frame, info

    out, after = frame, info
    if info["dark"]:
        gamma = np.log(TARGET_EXPOSURE / 255.0) / np.log(max(info["exposure"], 1.0) / 255.0)
        gamma = float(min(1.0, max(MIN_GAMMA, gamma)))
        lut = np.clip(((np.arange(256) / 255.0) ** gamma) * 255.0 + 0.5, 0, 255).astype(np.uint8)
        out = _apply_lut(out, lut)
        info["applied"].append(f"gamma {gamma:.2f}")
        after = diagnose(out)
    if after["low_contrast"]:
        hist = np.bincount(_grey(out)[::SAMPLE_STEP, ::SAMPLE_STEP].ravel(), minlength=256)
        lo, hi = _percentile(hist, 1), _percentile(hist, 99)
        if hi - lo >= MIN_RANGE:
            gain = min(MAX_GAIN, (STRETCH_TOP - STRETCH_FLOOR) / (hi - lo))
            lut = np.clip(STRETCH_FLOOR + (np.arange(256) - lo) * gain + 0.5, 0, 255).astype(np.uint8)
            out = _apply_lut(out, lut)
            info["applied"].append(f"stretch {lo}-{hi}")
    return out, info


# ------------------------------------------------------------------ check on real images

def _read_rgb(path: Path) -> np.ndarray:
    bgr = cv2.imdecode(np.fromfile(str(path), dtype=np.uint8), cv2.IMREAD_COLOR)
    if bgr is None:
        raise SystemExit(f"Could not read image {path}")
    return cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)


def main() -> None:
    p = argparse.ArgumentParser(description="Check which images the enhancement step would change.")
    p.add_argument("--check", type=Path, required=True, help="an image or a folder of images")
    p.add_argument("--n", type=int, default=40, help="images to sample from a folder")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--out", type=Path, default=Path("report/figures/m1_enhance_check.png"),
                   help="before/after picture of the images that were changed")
    args = p.parse_args()

    if args.check.is_dir():
        files = sorted(f for f in args.check.rglob("*") if f.suffix.lower() in (".png", ".jpg", ".jpeg", ".ppm"))
        if not files:
            raise SystemExit(f"No images in {args.check}")
        random.Random(args.seed).shuffle(files)
        files = files[: args.n]
    else:
        files = [args.check]

    changed = []
    print(f"{'image':<34}{'exposure':>9}{'contrast':>9}  decision")
    for f in files:
        img = _read_rgb(f)
        out, info = enhance_frame(img)
        decision = ", ".join(info["applied"]) if info["applied"] else (
            "too dark to recover" if info["too_black"] else "ok, untouched")
        print(f"{f.name[:33]:<34}{info['exposure']:>9}{info['contrast']:>9.0f}  {decision}")
        if info["applied"]:
            changed.append((f.name, img, out))
    print(f"\n{len(changed)} of {len(files)} images enhanced")

    if changed:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        show = changed[:6]
        fig, axes = plt.subplots(len(show), 2, figsize=(8, 3 * len(show)), squeeze=False)
        for row, (name, before, after) in zip(axes, show):
            row[0].imshow(before); row[0].set_title(f"{name} before", fontsize=8)
            row[1].imshow(after); row[1].set_title("after", fontsize=8)
            row[0].axis("off"); row[1].axis("off")
        fig.tight_layout()
        args.out.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(args.out, dpi=110)
        print("saved", args.out)


if __name__ == "__main__":
    main()
