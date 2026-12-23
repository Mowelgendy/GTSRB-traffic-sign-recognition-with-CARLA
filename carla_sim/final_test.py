"""The final test of the pipeline, once, on Town15 and Town01 (issue M3-12). No CARLA server needed.

Plan: report/m3_final_test_plan.md, committed before the test (this script checks that). From the
repository root:

    python -m carla_sim.final_test --rehearsal   # the same code on extra_val, writes to a temporary folder
    python -m carla_sim.final_test --dummy       # the same with common/dummies.py, no weights needed
    python -m carla_sim.final_test               # THE TEST: runs A to D on Town15 and Town01, A and B on GTSDB

Runs: A = round 1 + best_carla_v2 (the final result), B = best_n1280 + best_gtsrb (before any CARLA
training), C = round 1 + best_carla, D = round 2 + best_carla_v2 (comparison only). Weights are
recognised by their md5. Thresholds: the deployed 0.10 and 0.50, enhancement off.

Each run is made once per set. The outputs are saved in data/final_test/ (not in git) and logged in
m3_final_test_runs.csv; starting the script again reads them and only rebuilds the tables. If GTSDB
(data/gtsdb_yolo) is missing, the towns are tested and GTSDB is added by a later start.

Counting rules: as carla_sim/blind_eval.py (M3-08). GTSDB val as detector/pipeline_eval.py (M2-06).

Writes to report/results/ (with the md5 of the weights):
    m3_final_test_summary.csv       one row per run and set
    m3_final_test_results.csv       per class, shape, weather and distance, signs of 16 px or more
    m3_final_test_own_lines.csv     speed limit 50, 40 and 90 read as a sign, plates without a type, under 16 px
    m3_final_test_false_alarms.csv  every false alarm of run A, checked by eye (final_test_review.csv)
    m3_final_test_runs.csv          when each run was made, with which weights and which plan commit
and report/figures/m3_final_test.png (runs A and B on GTSDB, Town15 and Town01).
"""
from __future__ import annotations

import argparse
import json
import subprocess
import sys
import tempfile
from collections import Counter, defaultdict
from datetime import datetime
from pathlib import Path
from types import SimpleNamespace

from carla_sim import blind_eval as be
from carla_sim import experiments as ex
from carla_sim.collect import read_csv

ROOT = ex.REPO_ROOT
PLAN = "report/m3_final_test_plan.md"
REVIEW = ROOT / "carla_sim" / "final_test_review.csv"
DETECTORS = {**be.DETECTORS,
             "round2": ("2d7ea7b8acbb53cebb5f6faf61d0d61a", ["detector/weights/best_carla_r2.pt"])}
RUNS = {"A": ("round1", "best_carla_v2", "final result"),
        "B": ("baseline", "best_gtsrb", "before any CARLA training"),
        "C": ("round1", "best_carla", "effect of M1-08"),
        "D": ("round2", "best_carla_v2", "comparison only")}
TOWNS = {"Town15": ("carla_full", "test"), "Town01": ("carla_extra", "extra_test")}
SETS = {"Town15": "ABCD", "Town01": "ABCD", "GTSDB val": "AB"}
BIG, SMALL = be.SIZES
ALARMS = ("background", "wrong class", "not in GTSRB")
RESULT_COLUMNS = ["run", "set", "detector", "classifier", "group_type", "group", "signs_in_town", "times_driven_to",
                  "signs", "found", "correct", "missed_by_detector", "rejected_by_classifier", "wrong_class",
                  "detector_recall", "classifier_accuracy_on_found", "end_to_end_rate", "frames",
                  "false_alarms_background", "false_alarms_wrong_class", "false_alarms_not_in_gtsrb",
                  "false_alarms_per_image", "det_threshold", "cls_threshold", "detector_md5", "classifier_md5"]


def parse_args(argv=None) -> argparse.Namespace:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--rehearsal", action="store_true", help="test the code on extra_val, never on the test towns")
    ap.add_argument("--dummy", action="store_true", help="rehearsal with the dummy models")
    ap.add_argument("--data", type=Path, default=ROOT / "data", help="folder with carla_full, carla_extra, gtsdb_yolo")
    ap.add_argument("--limit", type=int, default=None, help="rehearsal: only the first N frames")
    args = ap.parse_args(argv)
    args.rehearsal = args.rehearsal or args.dummy
    if args.limit and not args.rehearsal:
        ap.error("--limit is only for --rehearsal")
    return args


# ---------------------------------------------------------------- data
def load_town(data: Path, split: str, limit: int | None):
    """Frames and label boxes with class, type, shape, size, distance and weather. Reads both formats:
    carla_extra (type_id) and carla_full (group)."""
    frames = [f for f in read_csv(data / "frames.csv") if f["split"] == split][:limit]
    if not frames:
        sys.exit(f"No {split} frames in {data / 'frames.csv'}.")
    keep = {f["image"] for f in frames}
    gt = defaultdict(list)
    for b in read_csv(data / "boxes.csv"):
        if b["image"] not in keep:
            continue
        x, y, w, h = (int(float(b[k])) for k in ("box_x", "box_y", "box_w", "box_h"))
        cls = int(b["class_id"]) if b["in_gtsrb"] == "1" and b["class_id"] else -1
        if "type_id" in b:
            kind = be.short_type(b["type_id"])
        else:
            kind = {1: "30", 2: "50", 3: "60", 13: "yield", 14: "stop"}.get(cls, "untyped")
        gt[b["image"]].append({"cls": cls, "type": kind, "shape": b["shape"] or "unknown", "width": w,
                               "distance_bin": b["distance_bin"], "distance_m": float(b["distance_m"] or 0),
                               "size": BIG if w >= be.HEADLINE_PX else SMALL, "box": (x, y, x + w, y + h)})
    return frames, gt


def load_gtsdb(folder: Path):
    """The 235 GTSDB val images with signs, all sizes in the headline (as M2-06)."""
    gt = defaultdict(list)
    for r in read_csv(folder / "boxes_gtsrb.csv"):
        if r["split"] == "val":
            x, y, w, h = (float(r[k]) for k in ("x", "y", "w", "h"))
            gt[f"images/val/{r['image']}"].append({"cls": int(r["gtsrb_class_id"]), "type": "", "shape": "", "width": w,
                                                   "distance_bin": "", "distance_m": 0.0, "size": BIG,
                                                   "box": (x, y, x + w, y + h)})
    return [{"image": name, "weather": ""} for name in sorted(gt)], gt


def times_driven_to(frames, gt) -> Counter:
    """How often the car drove towards a sign of each class: a new approach starts when the class was not in
    the frame before, or when its nearest sign is further away than in the frame before."""
    passes, last = Counter(), {}
    for frame in frames:
        near = {}
        for s in gt.get(frame["image"], []):
            if s["size"] == BIG:
                key = (s["type"], s["shape"])
                near[key] = min(near.get(key, 1e9), s["distance_m"])
        run = frame.get("run_id", "")
        for key, d in near.items():
            if key not in last or last[key][0] != run or d > last[key][1]:
                passes[key] += 1
        last = {key: (run, d) for key, d in near.items()}
    return passes


# ---------------------------------------------------------------- the runs
def plan_commit() -> str:
    """The commit of the plan; stops if the plan is not committed or was changed afterwards."""
    git = lambda *a: subprocess.run(["git", *a], cwd=ROOT, capture_output=True, text=True).stdout.strip()
    commit = git("log", "-1", "--format=%h", "--", PLAN)
    if not commit or git("status", "--porcelain", "--", PLAN):
        sys.exit(f"{PLAN} is not committed. Commit it alone first, then start the test.")
    return commit


def outputs_of(args, store: Path, name: str, data: Path, frames, det, det_file, classifiers) -> dict:
    """Detections and classifier outputs of one detector on one set: from the saved file, or made now."""
    path, digest = det_file
    saved = store / f"{name.replace(' ', '_')}_{det}.json"
    if saved.exists():
        cache = json.loads(saved.read_text())
        if cache["detector_md5"] != digest or len(cache["boxes"]) != len(frames) or any(
                cache["cls"].get(c, {}).get("md5") != m for c, (_, m) in classifiers.items()):
            sys.exit(f"{saved} was made with other weights or frames. Do not delete it: ask first.")
        print(f"{name}, {det}: reading the saved outputs")
        return cache
    print(f"\n== {name}: detector {det} ({path.name}), {len(frames)} images", flush=True)
    ex.DETECTOR_WEIGHTS, ex.MODELS = path, {c: p for c, (p, _) in classifiers.items()}
    run_args = SimpleNamespace(dummy=args.dummy)
    boxes, crops = ex.detect_all(run_args, data, frames, be.T_DET)
    cache = {"detector_md5": digest, "low": be.T_DET, "boxes": boxes, "cls": {}}
    for c, (_, m) in classifiers.items():
        cache["cls"][c] = {"md5": m, "out": ex.classify_all(run_args, c, crops)}
    part = saved.with_suffix(".part")
    part.write_text(json.dumps(cache))
    part.replace(saved)
    return cache


# ---------------------------------------------------------------- tables
def alarm_columns(outputs, n: int) -> dict:
    return be.false_alarm_counts(outputs, n)


def result_rows(frames, signs, outputs, names, town_signs, passes) -> list[dict]:
    """Signs of 16 px or more with a GTSRB class: all, class, shape, weather, distance."""
    sel = [s for s in signs if s["size"] == BIG and s["cls"] >= 0]
    rows = [{"group_type": "all", "group": "all", **be.pipeline_summary(sel), **alarm_columns(outputs, len(frames))}]
    label = lambda s: be.class_label(s, names) if s["shape"] else f"{s['cls']} {names.get(s['cls'], '')}"
    for g in sorted({label(s) for s in sel}, key=lambda g: (int(g.split()[0]), g)):
        part = [s for s in sel if label(s) == g]
        rows.append({"group_type": "class", "group": g, **be.pipeline_summary(part),
                     "signs_in_town": town_signs.get(part[0]["type"], ""),
                     "times_driven_to": passes.get((part[0]["type"], part[0]["shape"]), "")})
    for group_type, key, values in (("shape", "shape", be.SHAPES), ("weather", "weather", ex.WEATHERS),
                                    ("distance", "distance_bin", be.DISTANCES)):
        for v in values:
            part = [s for s in sel if s[key] == v]
            if part:
                row = {"group_type": group_type, "group": v, **be.pipeline_summary(part)}
                if group_type == "weather":
                    row.update(alarm_columns([o for o in outputs if o["weather"] == v],
                                             sum(f["weather"] == v for f in frames)))
                rows.append(row)
    return rows


def own_lines(signs) -> list[dict]:
    lines = []

    def add(line, sel, what):
        if not sel:
            lines.append({"line": line, "label_boxes": 0, "note": "none in this set"})
            return
        found = [s for s in sel if s["found"]]
        read = [s for s in found if s["conf"] is not None and s["conf"] >= be.T_CLS]
        correct = [s for s in read if s["pred_cls"] == s["cls"]]
        lines.append({"line": line, "label_boxes": len(sel), "found": len(found),
                      "detector_recall": be.ratio(len(found), len(sel)),
                      "read_as_a_sign": len(read), "read_as_a_sign_share_of_found": be.ratio(len(read), len(found)),
                      "correct": len(correct) if what == "class" else "",
                      "end_to_end_rate": be.ratio(len(correct), len(sel)) if what == "class" else "",
                      "note": "" if what == "class" else "no GTSRB class: every reading is wrong"})

    big = [s for s in signs if s["size"] == BIG]
    add("speed limit 50", [s for s in big if s["type"] == "50"], "class")
    add("speed limits 40 and 90", [s for s in big if s["type"] in be.UNKNOWN_TYPES], "unknown")
    add("plates without a type", [s for s in big if s["type"] == "untyped"], "unknown")
    add("8-15 px, signs with a GTSRB class", [s for s in signs if s["size"] == SMALL and s["cls"] >= 0], "class")
    add("8-15 px, speed limits 40 and 90", [s for s in signs if s["size"] == SMALL and s["type"] in be.UNKNOWN_TYPES],
        "unknown")
    return lines


def draw_figure(summary: list[dict], path: Path, note: str = "") -> None:
    """Runs A and B on the three sets: detector recall and end-to-end rate."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    ink, soft, colors = "#0b0b0b", "#52514e", {"B": "#eb6834", "A": "#2a78d6"}
    text = {"B": "B: before any CARLA training", "A": "A: final pipeline"}
    sets = [s for s in ("GTSDB val", "Town15", "Town01") if any(r["set"] == s and r["run"] == "A" for r in summary)]
    get = {(r["run"], r["set"]): r for r in summary}
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.7), facecolor="#fcfcfb")
    for ax, key, title, top in ((axes[0], "detector_recall", "Signs found by the detector", 1.0),
                                (axes[1], "end_to_end_rate", "Signs found and read correctly", 1.0)):
        ax.set_facecolor("#fcfcfb")
        for i, s in enumerate(sets):
            for run, dx in (("B", -0.17), ("A", 0.17)):
                v = float(get[run, s][key] or 0)
                ax.bar(i + dx, v, width=0.31, color=colors[run], label=text[run] if i == 0 else None, zorder=3)
                ax.text(i + dx, v + 0.015, f"{100 * v:.1f}%", ha="center", va="bottom", fontsize=10, color=ink,
                        zorder=4, bbox={"facecolor": "#fcfcfb", "edgecolor": "none", "pad": 1})
        ax.set_xticks(range(len(sets)), [f"{s}\n{get['A', s]['signs']} signs" + (
            ", real photos" if s.startswith("GTSDB") else ", simulator") for s in sets], fontsize=10, color=ink)
        ax.set_ylim(0, top * 1.12)
        ax.set_yticks([0, 0.25, 0.5, 0.75, 1.0], ["0", "25%", "50%", "75%", "100%"], fontsize=9, color=soft)
        ax.grid(axis="y", color="#e1e0d9", linewidth=0.8, zorder=0)
        ax.tick_params(length=0)
        for side in ("top", "right", "left"):
            ax.spines[side].set_visible(False)
        ax.spines["bottom"].set_color("#c3c2b7")
        ax.set_title(title, fontsize=12, color=ink, loc="left", pad=10)
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", bbox_to_anchor=(0.5, 0.055 if note else 0), ncol=2, frameon=False,
               fontsize=10, labelcolor=ink)
    if note:
        fig.text(0.5, 0.03, note, ha="center", va="center", fontsize=9.5, color=soft)
    fig.tight_layout(rect=(0, 0.13 if note else 0.07, 1, 1), w_pad=3)
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=160, facecolor=fig.get_facecolor())
    plt.close(fig)


# ---------------------------------------------------------------- main
def main(argv=None) -> None:
    args = parse_args(argv)
    results, figures, store = ROOT / "report" / "results", ROOT / "report" / "figures", args.data / "final_test"
    towns, commit = TOWNS, ""
    if args.rehearsal:
        tmp = Path(tempfile.mkdtemp(prefix="m3_final_rehearsal_"))
        results, figures, store = tmp / "results", tmp / "figures", tmp / "outputs"
        towns = {"extra_val": ("carla_extra", "extra_val")}
        print(f"REHEARSAL on extra_val: the test towns are not opened. Results in {tmp}")
    else:
        commit = plan_commit()
        print(f"Final test. Plan committed in {commit}.")
    store.mkdir(parents=True, exist_ok=True)
    det_files = be.find_weights(DETECTORS, args.dummy)
    cls_files = be.find_weights(be.CLASSIFIERS, args.dummy)
    names = {int(r["gtsrb_id"]): r["name"] for r in read_csv(ROOT / "common" / "class_map.csv")}
    review = {}
    if REVIEW.exists() and not args.rehearsal:
        review = {(r["image"], int(r["box_x"]), int(r["box_y"]), int(r["class"])): (r["verdict"], r["what_it_is"])
                  for r in read_csv(REVIEW)}

    sets = {name: (args.data / folder, *load_town(args.data / folder, split, args.limit), "ABCD")
            for name, (folder, split) in towns.items()}
    gtsdb = args.data / "gtsdb_yolo"
    if (gtsdb / "boxes_gtsrb.csv").exists():
        sets["GTSDB val"] = (gtsdb, *load_gtsdb(gtsdb), SETS["GTSDB val"])
    else:
        print(f"NOTE: {gtsdb} not found. The towns are tested now; start the script again when GTSDB is there.")

    log_path = results / "m3_final_test_runs.csv"
    log = read_csv(log_path) if log_path.exists() else []
    summary, all_rows, own, alarms = [], [], [], []
    for name, (data, frames, gt, letters) in sets.items():
        signs_in_town = {be.short_type(r["type_id"]): int(r["visible"]) for r in
                         read_csv(ROOT / "carla_sim" / "sign_visibility.csv") if r["map"] == name}
        passes = times_driven_to(frames, gt) if name in towns else {}
        by_detector = defaultdict(list)
        for letter in letters:
            by_detector[RUNS[letter][0]].append(letter)
        parts = {}
        for det, group in by_detector.items():
            saved = store / f"{name.replace(' ', '_')}_{det}.json"
            logged = [r for r in log if r["set"] == name and r["run"] in group]
            if logged and not saved.exists():
                sys.exit(f"{name} was already tested with {det} ({logged[0]['date']}), but {saved} is missing. "
                         "The test is run once: do not repeat it, ask first.")
            cache = outputs_of(args, store, name, data, frames, det, det_files[det],
                               {RUNS[x][1]: cls_files[RUNS[x][1]] for x in group})
            for letter in group:
                parts[letter] = cache
                if not any(r["set"] == name and r["run"] == letter for r in log):
                    log.append({"date": datetime.now().strftime("%Y-%m-%d %H:%M"), "run": letter, "set": name,
                                "detector": det, "classifier": RUNS[letter][1], "frames": len(frames),
                                "det_threshold": be.T_DET, "cls_threshold": be.T_CLS, "plan_commit": commit,
                                "detector_md5": det_files[det][1], "classifier_md5": cls_files[RUNS[letter][1]][1]})
            ex.write_csv(log_path, log, list(log[0]))  # after every detector, so a crash loses nothing
        for letter in letters:
            det, clf, role = RUNS[letter]
            ids = {"run": letter, "set": name, "detector": det, "classifier": clf, "det_threshold": be.T_DET,
                   "cls_threshold": be.T_CLS, "detector_md5": det_files[det][1], "classifier_md5": cls_files[clf][1]}
            signs, outputs = ex.evaluate(frames, gt, parts[letter], clf, be.T_DET, be.T_CLS)
            if name == "GTSDB val":  # the one box with a broken label is left out, as in M2-06
                outputs = [o for o in outputs if o["kind"] != "not in GTSRB"]
            rows = result_rows(frames, signs, outputs, names, signs_in_town, passes)
            for r in rows:
                r.update(ids)
            all_rows += rows
            head = {**rows[0], "role": role, "false_alarms": sum(o["kind"] in ALARMS for o in outputs)}
            if letter == "A" and name != "GTSDB val":
                found = be.false_alarm_rows(det, clf, (ids["detector_md5"], ids["classifier_md5"]), gt, outputs, names,
                                            review, top=None)
                alarms += [{"run": "A", "set": name, **a} for a in found]
                if review:
                    correct = sum(a["checked_by_eye"] == be.CORRECT for a in found)
                    unchecked = sum(not a["checked_by_eye"] for a in found)
                    head.update(real_signs_read_correctly=correct, not_checked=unchecked,
                                real_mistakes=len(found) - correct - unchecked)
            summary.append(head)
            if name != "GTSDB val":
                own += [{**ids, **line} for line in own_lines(signs)]
            else:
                found = sum(s["found"] for s in signs)
                own.append({**ids, "line": "all val signs, detector only", "label_boxes": len(signs), "found": found,
                            "detector_recall": be.ratio(found, len(signs)),
                            "note": "with the one broken label, which is left out everywhere else; GTSDB val helped "
                                    "to choose the detector and the threshold, so it is not a blind test"})

    ids = ["det_threshold", "cls_threshold", "detector_md5", "classifier_md5"]
    ex.write_csv(results / "m3_final_test_summary.csv", summary,
                 ["run", "role", "set", "detector", "classifier", "frames", "signs", "found", "correct",
                  "detector_recall", "classifier_accuracy_on_found", "end_to_end_rate", "false_alarms",
                  "false_alarms_per_image", "real_signs_read_correctly", "real_mistakes", "not_checked", *ids])
    ex.write_csv(results / "m3_final_test_results.csv", all_rows, RESULT_COLUMNS)
    ex.write_csv(results / "m3_final_test_own_lines.csv", own,
                 ["run", "set", "detector", "classifier", "line", "label_boxes", "found", "detector_recall",
                  "read_as_a_sign", "read_as_a_sign_share_of_found", "correct", "end_to_end_rate", "note", *ids])
    ex.write_csv(results / "m3_final_test_false_alarms.csv", alarms, list(alarms[0]) if alarms else ["run"])
    fifty = next((r for r in own if r["run"] == "A" and r["set"] == "Town15" and r["line"] == "speed limit 50"), None)
    note = ""
    if fifty and fifty["label_boxes"]:
        note = (f"Town15: {fifty['label_boxes']} of its signs are speed limit 50 plates in US style. The final pipeline "
                f"finds {fifty['found']} of them and reads {fifty['correct']}.")
    draw_figure(summary, figures / "m3_final_test.png", note)

    print(f"\nSigns of 16 px or more, thresholds {be.T_DET} / {be.T_CLS}. A is the final result.")
    print(f"  {'set':10} {'run':4} {'signs':>5} {'recall':>7} {'cls acc':>8} {'end-to-end':>11} {'false alarms':>13}")
    for r in summary:
        print(f"  {r['set']:10} {r['run']:4} {r['signs']:>5} {r['detector_recall']!s:>7} "
              f"{r['classifier_accuracy_on_found']!s:>8} {r['end_to_end_rate']!s:>11} {r['false_alarms']:>6} "
              f"({r['false_alarms_per_image']})")
    print("\nOn their own lines:")
    for r in own:
        if r["label_boxes"]:
            tail = (f"end-to-end {r['end_to_end_rate']}" if r.get("end_to_end_rate", "") != ""
                    else f"read as a sign {r['read_as_a_sign']}" if "read_as_a_sign" in r
                    else f"recall {r['detector_recall']}")
            print(f"  {r['set']:10} {r['run']}  {r['line']:36} found {r['found']} of {r['label_boxes']}, {tail}")
    print(f"\nResults in {results}. DONE.")


if __name__ == "__main__":
    main()
