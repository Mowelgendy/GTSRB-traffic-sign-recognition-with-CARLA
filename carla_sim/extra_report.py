"""Count tables for the supplementary CARLA set (issue M3-11). No server, no extra packages needed.

Run from the repository root after collect_extra.py:

    python -m carla_sim.extra_report
    python -m carla_sim.extra_report --data data/carla_extra_pilot --out report/results/pilot

Reads data/carla_extra/boxes.csv and frames.csv and carla_sim/sign_visibility.csv, and writes to
report/results/:
- m3_extra_by_class.csv     per split, sign type and shape: physical signs of that type in the split's towns
                            (all shapes together; from sign_visibility.csv), boxes,
                            crops, readable crops (at least 16 px wide), crops over 30 m, boxes too small
- m3_extra_by_weather.csv   per split and weather: frames, frames without a sign, boxes, crops, readable
- m3_extra_by_distance.csv  per split and distance bin: boxes, crops, readable crops
- m3_extra_targets.csv      the targets agreed with Member 1, the real value and whether it is met, and the
                            gaps (sign types or shapes with no crops in a split)

A crop is a box of a typed sign (GTSRB class or not, e.g. speed limits 40 and 90); signs without a CARLA type
get a detector box but no crop.
"""
from __future__ import annotations

import argparse
import csv
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
READABLE = 16       # px: crops at least this wide count as readable
FAR = 30.0          # m: crops further away count as far
SPLIT_TOWNS = {"extra_train": ["Town04", "Town05", "Town06", "Town07"],
               "extra_val": ["Town02", "Town03", "Town10HD"],
               "extra_test": ["Town01"]}
SPLITS = list(SPLIT_TOWNS)
# Member 1, 19 December 2026: at least 100 readable crops in extra_train for these; 40 reported as it is
TRAIN_TARGETS = ["speed_limit.30", "speed_limit.60", "speed_limit.90", "stop", "yield"]
# issue M3-11 step 9: every speed limit CARLA has (sign_visibility.csv), crops per split
SPEED_LIMITS = ["speed_limit.30", "speed_limit.40", "speed_limit.50", "speed_limit.60", "speed_limit.90",
                "speed_limit.120"]
ISSUE_CROPS = {"extra_train": 150, "extra_val": 100, "extra_test": 100}
NOTES = {
    "speed_limit.50": "only in Town15 (carla_full test, not used) and Town13 (large map, failed to load)",
    "speed_limit.120": "only in Town13 (large map, failed to load; US mph plate)",
    ("extra_val", "speed_limit.40"): "40 signs only in Town04 to Town07 (extra_train)",
    ("extra_test", "speed_limit.40"): "40 signs only in Town04 to Town07 (extra_train)",
    ("extra_val", "speed_limit.60"): "Town02, Town03: 9 physical signs",
    ("extra_val", "speed_limit.90"): "Town02, Town03: 4 physical signs",
    ("extra_test", "speed_limit.60"): "Town01: 5 physical signs",
    ("extra_test", "speed_limit.90"): "Town01: 5 physical signs",
    ("extra_val", "yield"): "Town10HD's one yield sign was never reached",
    ("extra_val", "stop"): "3 physical signs (Town10HD); Town03's stop actors have no plate",
    ("extra_test", "stop"): "Town01 has no stop signs",
    ("extra_test", "yield"): "Town01 has no yield signs",
    ("extra_test", "rectangle"): "Town01 has round signs only; rectangles: extra_val (Town03), carla_full test",
}
SPEED_SHAPES = ["round", "rectangle"]
DISTANCE_ORDER = ["5-10 m", "10-20 m", "20-30 m", "over 30 m"]


def read(path: Path) -> list[dict]:
    with open(path, newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def write(path: Path, columns: list[str], rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=columns, lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    print(f"Wrote {path} ({len(rows)} rows)")


def short(type_id: str) -> str:
    return type_id.replace("traffic.", "")


def physical_signs() -> dict:
    """(split, type) -> signs with a plate in the split's towns, from sign_visibility.csv."""
    towns = {town: split for split, names in SPLIT_TOWNS.items() for town in names}
    signs = defaultdict(int)
    for row in read(ROOT / "carla_sim" / "sign_visibility.csv"):
        if row["map"] in towns:
            signs[towns[row["map"]], short(row["type_id"])] += int(row["visible"])
    return signs


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", type=Path, default=ROOT / "data" / "carla_extra", help="the set (default: data/carla_extra)")
    ap.add_argument("--out", type=Path, default=ROOT / "report" / "results", help="where the tables go")
    args = ap.parse_args()

    boxes, frames = read(args.data / "boxes.csv"), read(args.data / "frames.csv")
    signs = physical_signs()

    by_class = defaultdict(lambda: defaultdict(int))
    by_weather = defaultdict(lambda: defaultdict(int))
    by_distance = defaultdict(lambda: defaultdict(int))
    for box in boxes:
        crop = bool(box["crop_path"])
        readable = crop and int(box["box_w"]) >= READABLE
        key = (box["split"], short(box["type_id"]), box["shape"])
        for table, k in ((by_class, key), (by_weather, (box["split"], box["weather"])),
                         (by_distance, (box["split"], box["distance_bin"]))):
            table[k]["boxes"] += 1
            table[k]["crops"] += crop
            table[k]["readable"] += readable
        by_class[key]["in_gtsrb"] = box["in_gtsrb"]
        by_class[key]["over_30m"] += crop and float(box["distance_m"]) > FAR
        by_class[key]["too_small"] += box["too_small"] == "1"
    for frame in frames:
        by_weather[frame["split"], frame["weather"]]["frames"] += 1
    with_sign = {box["image"] for box in boxes}
    for frame in frames:
        by_weather[frame["split"], frame["weather"]]["without_sign"] += frame["image"] not in with_sign

    order = {s: i for i, s in enumerate(SPLITS)}
    rows = [{"split": s, "type": t, "shape": sh, "in_gtsrb": v["in_gtsrb"],
             "signs_in_towns_all_shapes": signs.get((s, t), "") if t != "untyped" else "", "boxes": v["boxes"],
             "crops": v["crops"], f"readable_{READABLE}px": v["readable"], "over_30m": v["over_30m"],
             "too_small": v["too_small"]}
            for (s, t, sh), v in sorted(by_class.items(), key=lambda kv: (order.get(kv[0][0], 9), kv[0][1:]))]
    write(args.out / "m3_extra_by_class.csv",
          ["split", "type", "shape", "in_gtsrb", "signs_in_towns_all_shapes", "boxes", "crops", f"readable_{READABLE}px",
           "over_30m", "too_small"], rows)

    weathers = ["clear", "cloudy", "rain", "dusk", "night"]
    write(args.out / "m3_extra_by_weather.csv",
          ["split", "weather", "frames", "without_sign", "boxes", "crops", f"readable_{READABLE}px"],
          [{"split": s, "weather": w, "frames": v["frames"], "without_sign": v["without_sign"], "boxes": v["boxes"],
            "crops": v["crops"], f"readable_{READABLE}px": v["readable"]}
           for (s, w), v in sorted(by_weather.items(),
                                   key=lambda kv: (order.get(kv[0][0], 9), weathers.index(kv[0][1])
                                                   if kv[0][1] in weathers else 9))])
    write(args.out / "m3_extra_by_distance.csv",
          ["split", "distance_bin", "boxes", "crops", f"readable_{READABLE}px"],
          [{"split": s, "distance_bin": d, "boxes": v["boxes"], "crops": v["crops"],
            f"readable_{READABLE}px": v["readable"]}
           for (s, d), v in sorted(by_distance.items(), key=lambda kv: (order.get(kv[0][0], 9),
                                                                         DISTANCE_ORDER.index(kv[0][1])
                                                                         if kv[0][1] in DISTANCE_ORDER else 9))])

    readable, crops = defaultdict(int), defaultdict(int)
    for (s, t, _), v in by_class.items():
        readable[s, t] += v["readable"]
        crops[s, t] += v["crops"]
    targets = []

    def add(target, wanted, value, ok=None, note=""):
        met = "" if ok is None else ("yes" if ok else "no")
        targets.append({"target": target, "wanted": wanted, "value": value, "met": met, "note": note})

    # issue M3-11 step 9: every speed limit CARLA has, crops per split and at least 5 physical signs per split
    for t in SPEED_LIMITS:
        for s in SPLITS:
            n = crops[s, t]
            add(f"{s} crops of {t}", f">= {ISSUE_CROPS[s]}", n, n >= ISSUE_CROPS[s], NOTES.get((s, t), NOTES.get(t, "")))
            n = signs.get((s, t), 0)
            add(f"{s} physical signs of {t}", ">= 5", n, n >= 5, NOTES.get((s, t), NOTES.get(t, "")))
    far = sum(v["over_30m"] for v in by_class.values())
    add("crops over 30 m (all splits)", ">= 300", far, far >= 300)
    add("physical signs of extra_val and extra_test differ from extra_train", "yes", "yes", True,
        "every town is in one split only")
    # Member 1, 19 December 2026: readable crops in extra_train
    for t in TRAIN_TARGETS:
        add(f"extra_train readable crops of {t}", ">= 100", readable["extra_train", t], readable["extra_train", t] >= 100)
    add("extra_train readable crops of speed_limit.40", "report only", readable["extra_train", "speed_limit.40"])
    for s in SPLITS:
        for t in ("stop", "yield"):
            add(f"{s} crops of {t}", "report", crops[s, t], None, NOTES.get((s, t), ""))
    shapes = {(s, sh) for (s, t, sh) in by_class if t.startswith("speed_limit")}
    for s in SPLITS:
        for sh in SPEED_SHAPES:
            if (s, sh) not in shapes:
                add(f"gap: {s} has no {sh} speed limits", "report", 0, None, NOTES.get((s, sh), ""))
    write(args.out / "m3_extra_targets.csv", ["target", "wanted", "value", "met", "note"], targets)


if __name__ == "__main__":
    main()
