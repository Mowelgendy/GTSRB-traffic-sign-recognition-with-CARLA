"""Run the CURRENT classifier on CARLA crops, split by shape, class, distance and size.

No training. Only reads the crops, so it is safe to run at any time.

  python -m dataprep.eval_carla --carla data/carla
Outputs: report/results/m1_carla_<tag>.json and m1_carla_<tag>_rows.csv
"""
import argparse, json
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image

from classifier import infer
from classifier.data import class_names
from common.interface import CLASSIFICATION_THRESHOLD

DIST_BINS = [0, 10, 20, 30, 1000]
DIST_LABELS = ["<10 m", "10-20 m", "20-30 m", ">30 m"]
SIZE_BINS = [0, 12, 24, 1000]
SIZE_LABELS = ["<12 px (too small)", "12-24 px", ">24 px"]


def acc_table(df, by):
    g = df.groupby(by, observed=True)
    t = g.agg(n=("correct", "size"), accuracy=("correct", "mean"), mean_conf=("conf", "mean"),
              coverage=("accepted", "mean")).reset_index()
    return t


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--carla", required=True, help="folder with crops/, crops_index.csv, crops_extra.csv")
    ap.add_argument("--weights", default=None)
    ap.add_argument("--tag", default=None, help="default: sample, or sample_<run folder> when --weights is given")
    ap.add_argument("--results-dir", default="report/results")
    a = ap.parse_args()
    if a.weights:
        infer.WEIGHTS_PATH = Path(a.weights)
    if a.tag is None:
        a.tag = "sample" + (("_" + Path(a.weights).parent.name) if a.weights else "")
    root = Path(a.carla)
    idx = pd.read_csv(root / "crops_index.csv")
    ext = pd.read_csv(root / "crops_extra.csv")
    df = idx.merge(ext, on="crop_path")
    df["split"] = df.image.str.split("/").str[1]
    imgs = [np.array(Image.open(root / p).convert("RGB")) for p in df.crop_path]
    res = infer.classify_batch(imgs)
    df["pred"] = [r[0] for r in res]; df["conf"] = [r[1] for r in res]
    df["correct"] = df.pred == df.class_id
    df["accepted"] = df.conf >= CLASSIFICATION_THRESHOLD
    df["size_px"] = df[["box_w", "box_h"]].min(axis=1)
    df["dist_bin"] = pd.cut(df.distance_m, DIST_BINS, labels=DIST_LABELS, right=False)
    df["size_bin"] = pd.cut(df.size_px, SIZE_BINS, labels=SIZE_LABELS, right=False)
    names = class_names()
    df["true_name"] = df.class_id.map(lambda i: names[i]); df["pred_name"] = df.pred.map(lambda i: names[i])

    print(f"{len(df)} crops, overall accuracy {df.correct.mean():.3f}, mean conf {df.conf.mean():.2f}, "
          f"accepted (conf >= {CLASSIFICATION_THRESHOLD}) {df.accepted.mean():.2f}")
    out = {"crops": len(df), "accuracy": float(df.correct.mean())}
    for key in (["class_id", "shape"], ["shape"], ["split"], ["dist_bin"], ["size_bin"], ["weather"]):
        t = acc_table(df, key)
        print("\nby", "/".join(key)); print(t.to_string(index=False, float_format=lambda x: f"{x:.3f}"))
        out["by_" + "_".join(key)] = t.round(4).to_dict("records")
    wrong = df[~df.correct].groupby(["true_name", "shape", "pred_name"]).size().sort_values(ascending=False).head(10)
    print("\ntop mistakes (true, shape -> predicted):"); print(wrong.to_string())
    od = Path(a.results_dir); od.mkdir(parents=True, exist_ok=True)
    json.dump(out, open(od / f"m1_carla_{a.tag}.json", "w"), indent=2, default=str)
    df.drop(columns=["true_name", "pred_name"]).to_csv(od / f"m1_carla_{a.tag}_rows.csv", index=False, float_format="%.4f")


if __name__ == "__main__":
    main()
