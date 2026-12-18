"""Synthetic US-style rectangular speed limit plates (white plate, "SPEED LIMIT", big number) for TRAINING ONLY.

Why: in CARLA the rectangular plates only carry 30 and 60 in train/val, so the classifier learned
"white SPEED LIMIT plate = 30 or 60" and reads a rectangular 50 as 60 or 30. These plates show every
digit combination on the same plate style, so the number has to be read.

Rules (same as the rest of the project):
  * training only. Never use these images for validation or testing.
  * deterministic: same --seed gives the same file (the font ships with matplotlib).
  * the output is an .npz (x: N x 64 x 64 x 3 uint8, y: GTSRB ids). It is not committed to git.

  python -m dataprep.synth_plates --out ../datasets/synth/plates_seed42.npz
  python -m dataprep.synth_plates --preview ../datasets/synth/plates_preview.png   # picture only
"""
from __future__ import annotations

import argparse
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

SIZE = 64
# number printed on the plate -> GTSRB class id (40 and 90 have no GTSRB class, so they are left out)
NUMBER_TO_ID = {20: 0, 30: 1, 50: 2, 60: 3, 70: 4, 80: 5, 100: 7, 120: 8}
# images per number. 30 and 60 exist as real CARLA crops, so fewer here; 50 is the class CARLA never trains on.
DEFAULT_COUNTS = {20: 150, 30: 200, 50: 450, 60: 200, 70: 150, 80: 150, 100: 150, 120: 150}


def _font(size: int) -> ImageFont.FreeTypeFont:
    import matplotlib
    path = Path(matplotlib.get_data_path()) / "fonts" / "ttf" / "DejaVuSans-Bold.ttf"
    return ImageFont.truetype(str(path), size)


def _text(draw_img: Image.Image, txt: str, box, size: int, squeeze: float, fill) -> None:
    """Draw txt centred in box (x0, y0, x1, y1), squeezed horizontally to look like a narrow highway font."""
    x0, y0, x1, y1 = box
    f = _font(size)
    tmp = Image.new("L", (size * (len(txt) + 1), int(size * 1.6)), 0)
    ImageDraw.Draw(tmp).text((size // 4, 0), txt, font=f, fill=255)
    bb = tmp.getbbox()
    tmp = tmp.crop(bb)
    w = max(1, int(tmp.width * squeeze)); h = tmp.height
    tmp = tmp.resize((w, h), Image.BILINEAR)
    # fit into the box
    s = min((x1 - x0) / w, (y1 - y0) / h)
    tmp = tmp.resize((max(1, int(w * s)), max(1, int(h * s))), Image.BILINEAR)
    px = int(x0 + (x1 - x0 - tmp.width) / 2); py = int(y0 + (y1 - y0 - tmp.height) / 2)
    draw_img.paste(Image.new("RGB", tmp.size, fill), (px, py), tmp)


def plate(number: int, rng: np.random.RandomState) -> np.ndarray:
    """One clean plate, 200 wide x 250 high, RGB uint8, white/gray/cream with black text."""
    W, H = 200, 250
    tint = rng.choice(["white", "gray", "cream", "dark"], p=[0.40, 0.30, 0.20, 0.10])
    base = {"white": (245, 245, 245), "gray": tuple(int(v) for v in rng.randint(130, 205, 3).clip(0, 255)),
            "cream": (240, 228, 200), "dark": (95, 95, 98)}[tint]
    if tint == "gray":
        g = int(rng.randint(130, 205)); base = (g, g, g)
    ink = (20, 20, 20) if tint != "dark" else (15, 15, 15)
    im = Image.new("RGB", (W, H), base)
    d = ImageDraw.Draw(im)
    d.rounded_rectangle((7, 7, W - 8, H - 8), radius=14, outline=ink, width=int(rng.randint(5, 9)))
    sq = float(rng.uniform(0.70, 0.85))
    _text(im, "SPEED", (30, 22, W - 30, 64), 60, sq, ink)
    _text(im, "LIMIT", (30, 72, W - 30, 114), 60, sq, ink)
    digits = str(number)
    _text(im, digits, (26 if len(digits) == 2 else 18, 128, W - (26 if len(digits) == 2 else 18), 228), 120, sq + 0.1, ink)
    return np.asarray(im)


def render(number: int, rng: np.random.RandomState) -> np.ndarray:
    """A degraded crop like the ones the detector gives: margin, perspective, blur, low contrast, small size."""
    p = plate(number, rng).astype(np.float32)
    # contrast loss (rain / dusk / night wash-out): pull the plate toward its own mean
    k = float(rng.choice([1.0, rng.uniform(0.35, 0.9), rng.uniform(0.15, 0.4)], p=[0.45, 0.45, 0.10]))
    p = p.mean() + (p - p.mean()) * k
    # background (grass, road, brown, sky) with a 10 percent margin around the plate
    h, w = p.shape[:2]
    mx, my = int(0.10 * w), int(0.10 * h)
    bg_col = np.array([[70, 95, 60], [120, 120, 118], [110, 85, 65], [170, 180, 190], [60, 60, 60]][int(rng.randint(5))], np.float32)
    canvas = np.empty((h + 2 * my, w + 2 * mx, 3), np.float32); canvas[:] = bg_col
    canvas[my:my + h, mx:mx + w] = p
    # small rotation and perspective
    H, W = canvas.shape[:2]
    j = lambda m: float(rng.uniform(-m, m))
    src = np.float32([[0, 0], [W, 0], [W, H], [0, H]])
    dst = src + np.float32([[j(.06 * W), j(.05 * H)], [j(.06 * W), j(.05 * H)], [j(.06 * W), j(.05 * H)], [j(.06 * W), j(.05 * H)]])
    canvas = cv2.warpPerspective(canvas, cv2.getPerspectiveTransform(src, dst), (W, H), borderMode=cv2.BORDER_REPLICATE)
    canvas = np.clip(canvas, 0, 255).astype(np.uint8)
    # real crops are portrait boxes of 16 to 80 px; make one of that size, then the pipeline resizes to 64 x 64
    w_out = int(rng.choice([16, 20, 24, 28, 32, 40, 52, 70]))
    h_out = max(14, int(w_out * rng.uniform(1.05, 1.35)))
    img = cv2.resize(canvas, (w_out, h_out), interpolation=cv2.INTER_AREA)
    if rng.rand() < 0.75:
        img = cv2.GaussianBlur(img, (0, 0), float(rng.uniform(0.4, 1.6)))
    img = img.astype(np.float32)
    img = img * float(rng.uniform(0.75, 1.15)) + float(rng.uniform(-15, 15))
    img += rng.normal(0, float(rng.uniform(0, 6)), img.shape)
    img = np.clip(img, 0, 255).astype(np.uint8)
    return np.asarray(Image.fromarray(img).resize((SIZE, SIZE), Image.BICUBIC))


def make(counts: dict[int, int], seed: int):
    rng = np.random.RandomState(seed)
    xs, ys = [], []
    for num, n in counts.items():
        for _ in range(n):
            xs.append(render(num, rng)); ys.append(NUMBER_TO_ID[num])
    x = np.stack(xs); y = np.asarray(ys, dtype=np.int64)
    order = rng.permutation(len(y))
    return x[order], y[order]


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--out", type=Path, default=None, help="write the .npz here")
    p.add_argument("--preview", type=Path, default=None, help="write a picture with 3 examples per number")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--scale", type=float, default=1.0, help="multiply the image counts")
    a = p.parse_args()
    counts = {k: max(1, int(round(v * a.scale))) for k, v in DEFAULT_COUNTS.items()}
    if a.preview:
        rng = np.random.RandomState(a.seed)
        rows = [np.hstack([render(n, rng) for _ in range(12)]) for n in NUMBER_TO_ID]
        Image.fromarray(np.vstack(rows)).save(a.preview); print("preview", a.preview)
    if a.out:
        x, y = make(counts, a.seed)
        a.out.parent.mkdir(parents=True, exist_ok=True)
        np.savez(a.out, x=x, y=y)
        print(f"{len(y)} plates -> {a.out}; per class id: {dict(zip(*np.unique(y, return_counts=True)))}")


if __name__ == "__main__":
    main()
