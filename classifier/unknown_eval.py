r"""M1-08: does the classifier stay silent on speed limits 40 and 90, and still read the real signs?

Run from the repository root (the paths are examples):

    python -m classifier.unknown_eval --baseline classifier\runs\ft_carla_cure_synth\best.pt ^
        --new classifier\runs\ft_unknown\best.pt --run classifier\runs\ft_unknown ^
        --extra ..\datasets\carla_extra\carla_extra --full ..\datasets\carla_full

The rule is in report/m1_unknown_decision_rule.md (committed before any training). This script
measures the current classifier (--baseline) and the new one (--new) on the SAME crops and prints
whether each point of the rule holds. Crops are cut from the frames at the label boxes with the
shared 10% margin, like the pipeline does. Only these are read:
  * carla_extra extra_val (Town02, Town03, Town10HD)         boxes of 16 px or more
  * carla_extra extra_train, the held-out town (Town05)      speed limits 40 and 90 only
  * carla_full val                                           signs with a GTSRB class, all sizes
extra_test (Town01), carla_full test (Town15) and the GTSRB test set are never opened.

Definitions: "pass" = confidence 0.50 or more with any class (the pipeline would announce a sign), for
speed limits 40 and 90 that is a wrong announcement. "read" = right class and confidence 0.50 or more.

Output: report/results/m1_unknown_eval<tag>.csv (md5 of both weights in the header).
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
from collections import defaultdict
from pathlib import Path

import cv2
import numpy as np

from common.interface import CLASSIFICATION_THRESHOLD, Box
from common.utils import crop_with_margin

MIN_WIDTH = 16
UNKNOWN_TYPES = {"traffic.speed_limit.40", "traffic.speed_limit.90"}
RESULTS = Path("report/results")


def md5(path: Path) -> str:
    return hashlib.md5(Path(path).read_bytes()).hexdigest()


def read_rgb(path: Path) -> np.ndarray:
    bgr = cv2.imdecode(np.fromfile(str(path), dtype=np.uint8), cv2.IMREAD_COLOR)
    if bgr is None:
        raise SystemExit(f"Could not read image {path}")
    return cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)


def collect(root: Path, split: str, kind: str, town: str | None, min_width: int) -> list[dict]:
    """Crops of the label boxes. kind = 'unknown' (speed limits 40 and 90) or 'known' (a GTSRB class)."""
    path = root / "boxes.csv"
    if not path.exists():
        raise SystemExit(f"{path} not found (carla_full: run python -m carla_sim.dataset_report first)")
    with open(path, newline="") as f:
        rows = [r for r in csv.DictReader(f) if r["split"] == split]
    if town:
        rows = [r for r in rows if r["map"] == town]
    if kind == "unknown":
        rows = [r for r in rows if r.get("type_id") in UNKNOWN_TYPES]
    else:
        rows = [r for r in rows if r["in_gtsrb"] == "1" and r["class_id"] != ""]
    rows = [r for r in rows if int(r["box_w"]) >= min_width]
    by_image = defaultdict(list)
    for r in rows:
        by_image[r["image"]].append(r)
    items = []
    for image, group in sorted(by_image.items()):
        frame = read_rgb(root / image)
        for r in group:
            box = Box(int(r["box_x"]), int(r["box_y"]), int(r["box_w"]), int(r["box_h"]), 1.0)
            items.append({"crop": crop_with_margin(frame, box), "weather": r["weather"],
                          "class_id": int(r["class_id"]) if r["class_id"] != "" else -1,
                          "shape": r.get("shape", ""), "number": r.get("printed_number", "")})
    return items


def classify_with(weights: Path, crops: list[np.ndarray]) -> list[tuple[int, float]]:
    import classifier.infer as clf
    clf._model = None
    clf.WEIGHTS_PATH = weights.resolve()
    clf.load_model()
    return clf.classify_batch(crops)


def rates(items: list[dict], results: list[tuple[int, float]], kind: str) -> dict[str, tuple[int, float]]:
    """group -> (n, rate). pass rate for unknown crops, read rate for known crops."""
    acc = defaultdict(lambda: [0, 0])
    for it, (cls, conf) in zip(items, results):
        if kind == "unknown":
            hit = conf >= CLASSIFICATION_THRESHOLD
            groups = ["all", f"weather {it['weather']}", f"printed {it['number']}"]
        else:
            hit = cls == it["class_id"] and conf >= CLASSIFICATION_THRESHOLD
            groups = ["all", f"class {it['class_id']} {it['shape']}"]
        for g in groups:
            acc[g][0] += 1
            acc[g][1] += int(hit)
    return {g: (n, h / n) for g, (n, h) in acc.items()}


def main() -> None:
    p = argparse.ArgumentParser(description="M1-08: speed limits 40 and 90 must not be announced; real signs must still be read.")
    p.add_argument("--baseline", type=Path, required=True, help="the current classifier (best_carla.pt)")
    p.add_argument("--new", type=Path, required=True, help="the new classifier")
    p.add_argument("--extra", type=Path, required=True, help="carla_extra folder (the one with boxes.csv)")
    p.add_argument("--full", type=Path, default=None, help="carla_full folder (for point 4 of the rule)")
    p.add_argument("--run", type=Path, default=None, help="training run folder with metrics.json (for point 5)")
    p.add_argument("--holdout", default="Town05", help="the town that was held out of training (default Town05)")
    p.add_argument("--tag", default="", help="added to the output file name")
    a = p.parse_args()
    for w in (a.baseline, a.new):
        if not w.exists():
            raise SystemExit(f"{w} not found")

    sets = {
        "extra_val unknown 40/90": ("unknown", collect(a.extra, "extra_val", "unknown", None, MIN_WIDTH)),
        f"held-out {a.holdout} unknown 40/90": ("unknown", collect(a.extra, "extra_train", "unknown", a.holdout, MIN_WIDTH)),
        "extra_val known 30/60/stop": ("known", collect(a.extra, "extra_val", "known", None, MIN_WIDTH)),
    }
    if a.full:
        sets["carla_full val known"] = ("known", collect(a.full, "val", "known", None, 0))
    for name, (_, items) in sets.items():
        print(f"{name}: {len(items)} crops")

    # every crop goes through each classifier once (the model is loaded once per weights file)
    all_items = [it for _, (_, items) in sets.items() for it in items]
    crops = [it["crop"] for it in all_items]
    res_base = classify_with(a.baseline, crops)
    res_new = classify_with(a.new, crops)
    table = []  # set, group, n, baseline, new
    values = {}
    pos = 0
    for name, (kind, items) in sets.items():
        sl = slice(pos, pos + len(items))
        pos += len(items)
        base = rates(items, res_base[sl], kind)
        new = rates(items, res_new[sl], kind)
        values[name] = (base, new)
        for g in base:
            table.append([name, g, base[g][0], round(base[g][1], 4), round(new[g][1], 4), "pass" if kind == "unknown" else "read"])

    RESULTS.mkdir(parents=True, exist_ok=True)
    out = RESULTS / f"m1_unknown_eval{a.tag}.csv"
    with open(out, "w", newline="", encoding="utf-8") as f:
        f.write(f"# baseline {a.baseline.name} md5 {md5(a.baseline)}; new {a.new.name} md5 {md5(a.new)}; "
                f"pass = confidence >= {CLASSIFICATION_THRESHOLD} (any class); read = right class and confidence >= {CLASSIFICATION_THRESHOLD}\n")
        w = csv.writer(f)
        w.writerow(["set", "group", "n", "baseline", "new", "metric"])
        w.writerows(table)

    print(f"\n{'set':<36}{'group':<22}{'n':>5}{'baseline':>10}{'new':>8}")
    for row in table:
        print(f"{row[0]:<36}{row[1]:<22}{row[2]:>5}{row[3]:>10.3f}{row[4]:>8.3f}   ({row[5]})")

    # the rule, point by point
    print("\nRule (report/m1_unknown_decision_rule.md):")
    verdict, skipped = [], []

    def check(label: str, ok: bool, detail: str) -> None:
        verdict.append(ok)
        print(f"  [{'PASS' if ok else 'FAIL'}] {label}: {detail}")

    b1, w1 = values["extra_val unknown 40/90"]
    check("1. extra_val 40/90 read as a sign (limit under 0.05)", w1["all"][1] < 0.05,
          f"{w1['all'][1]:.3f} on {w1['all'][0]} crops (current {b1['all'][1]:.3f})")
    b2, w2 = values[f"held-out {a.holdout} unknown 40/90"]
    check(f"2. held-out {a.holdout} 40/90 (limit under 0.10)", w2["all"][1] < 0.10,
          f"{w2['all'][1]:.3f} on {w2['all'][0]} crops (current {b2['all'][1]:.3f}); 40 only: "
          f"{w2.get('printed 40', (0, float('nan')))[1]:.3f} on {w2.get('printed 40', (0, 0))[0]}")
    b3, w3 = values["extra_val known 30/60/stop"]
    worst = min(((w3[g][1] - b3[g][1]), g) for g in b3 if g.startswith("class "))
    check("3. extra_val real signs (overall within 0.01, each class within 0.03)",
          w3["all"][1] >= b3["all"][1] - 0.01 and worst[0] >= -0.03,
          f"read {w3['all'][1]:.3f} against {b3['all'][1]:.3f}; largest class change {worst[0]:+.3f} ({worst[1]})")
    if a.full:
        b4, w4 = values["carla_full val known"]
        check("4. carla_full val (within 0.01 of the current)", w4["all"][1] >= b4["all"][1] - 0.01,
              f"read {w4['all'][1]:.3f} against {b4['all'][1]:.3f} on {w4['all'][0]} signs")
    else:
        skipped.append(4)
        print("  [skip] 4. carla_full val: --full not given")
    if a.run:
        m = json.loads((a.run / "metrics.json").read_text())
        be = m.get("best_epoch", 0)
        g = m["history"][be - 1]["val"]["gtsrb"] if be else float("nan")
        check("5. GTSRB val at 0.99 or more", be > 0 and g >= 0.99, f"{g:.4f} at epoch {be}")
    else:
        skipped.append(5)
        print("  [skip] 5. GTSRB val: --run not given")
    if not all(verdict):
        print("\nNOT accepted by the rule")
    elif skipped:
        print(f"\nAll checked points hold, but point(s) {skipped} were skipped: the rule is not fully checked")
    else:
        print("\nACCEPTED by the rule")
    print("wrote", out)


if __name__ == "__main__":
    main()
