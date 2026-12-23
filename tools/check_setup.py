"""Is this computer ready to run the pipeline? One command, no dataset needed (issue L-07).

Run from the repository root, after downloading the two weight files:

    python -m tools.check_setup                       # packages, GPU, weights, a test run
    python -m tools.check_setup --image street.jpg    # also reads the signs in your own picture

The pipeline loads whatever file is called best.pt, and older models had the same name. So this script
compares the md5 of both files with the final models. It also runs the pipeline and the tracker on an
empty picture. It changes nothing and writes nothing.
"""
from __future__ import annotations

import argparse
import hashlib
import importlib
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
WEIGHTS = [  # path in the repository, md5, name on the Drive, link
    ("detector/weights/best.pt", "2e3609a303cd8010901f325a0d818cc9", "Detector/best_carla_r1.pt",
     "https://drive.google.com/file/d/1QknWniaR9dduPTYlE4If1w0PTGkrhVI6/view"),
    ("classifier/weights/best.pt", "6e317ca80ae05ce30b6fd11365a3cf73", "Classifier/best_carla_v2.pt",
     "https://drive.google.com/file/d/17Zoj8auwN_X6AS5GhGvJKjvMmmWoruHi/view"),
]
PACKAGES = ["torch", "torchvision", "ultralytics", "cv2", "numpy", "pandas", "sklearn", "matplotlib"]


def main(argv: list[str] | None = None) -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--image", type=Path, default=None, help="a picture to read signs in (optional)")
    a = p.parse_args(argv)
    problems = []

    for name in PACKAGES:
        try:
            module = importlib.import_module(name)
            print(f"[ok]   {name} {getattr(module, '__version__', '')}")
        except ImportError:
            problems.append(f"package {name} is missing: pip install -r requirements.txt")
            print(f"[MISS] {name}")
    for path, want, drive, link in WEIGHTS:
        file = ROOT / path
        if not file.exists():
            problems.append(f"{path} is missing: download {drive} and save it under this name\n    {link}")
            print(f"[MISS] {path}")
        elif (got := hashlib.md5(file.read_bytes()).hexdigest()) != want:
            problems.append(f"{path} is not the final model (md5 {got}): replace it with {drive}\n    {link}")
            print(f"[BAD]  {path}")
        else:
            print(f"[ok]   {path} is {drive}")
    if problems:
        sys.exit("\nNOT READY:\n- " + "\n- ".join(problems))

    import cv2
    import numpy as np
    import torch

    from detector.pipeline import class_names, run_pipeline
    from detector.track import Tracker

    print(f"[ok]   runs on {torch.cuda.get_device_name(0)}" if torch.cuda.is_available()
          else "[note] no NVIDIA GPU found: everything works, but slowly")
    tracker = Tracker()
    empty = run_pipeline(np.zeros((720, 1280, 3), np.uint8))
    tracker.update(empty)
    print(f"[ok]   pipeline and tracker run; signs in an empty picture: {len(empty)} (0 is right)")
    if empty:
        sys.exit("\nNOT READY: the pipeline sees signs in an empty picture.")
    if a.image:
        bgr = cv2.imdecode(np.fromfile(str(a.image), np.uint8), cv2.IMREAD_COLOR) if a.image.exists() else None
        if bgr is None:
            sys.exit(f"\nCould not read {a.image}")
        names = class_names()
        signs = run_pipeline(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB))
        print(f"\n{a.image}: {len(signs)} sign(s)")
        for s in signs:
            b = s.box
            print(f"  {names.get(s.class_id, s.class_id)}  confidence {s.confidence:.2f}  "
                  f"at x {b.x}, y {b.y}, {b.w} x {b.h} px")
    print("\nREADY")


if __name__ == "__main__":
    main()
