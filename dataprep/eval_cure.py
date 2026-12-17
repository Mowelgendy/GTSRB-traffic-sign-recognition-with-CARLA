"""Run the CURRENT classifier on CURE-TSR with NO training (robustness test).

Reads the manifest, keeps the rows whose sign maps to a GTSRB id, classifies every
image and reports accuracy per challenge type and level. Nothing is trained or tuned
here, and the GTSRB test set is not touched.

  python -m dataprep.eval_cure --raw ../datasets/CURE-TSR_raw
  python -m dataprep.eval_cure --raw ../datasets/CURE-TSR_raw --source cure_unreal

Outputs (tag = <source>_<split>):
  report/results/m1_cure_<tag>.json, m1_cure_<tag>_by_challenge.csv, m1_cure_<tag>_by_class.csv
  report/figures/m1_cure_<tag>.png
"""
import argparse, json, time
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from PIL import Image

from classifier import infer
from classifier.data import class_names
from common.interface import CLASSIFICATION_THRESHOLD

CHUNK = 1024


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--raw", required=True, help="folder with Real_Train, Real_Test, ...")
    ap.add_argument("--manifest", default="data/manifests/cure_tsr_manifest.csv")
    ap.add_argument("--weights", default=None, help="default: classifier/weights/best.pt")
    ap.add_argument("--source", default="cure_real", choices=["cure_real", "cure_unreal"])
    ap.add_argument("--split", default="test", choices=["train", "val", "test"])
    ap.add_argument("--limit", type=int, default=None, help="random subset of N images (quick test)")
    ap.add_argument("--results-dir", default="report/results")
    ap.add_argument("--figures-dir", default="report/figures")
    a = ap.parse_args()

    if a.weights:
        infer.WEIGHTS_PATH = Path(a.weights)
    raw = Path(a.raw)
    df = pd.read_csv(a.manifest, dtype={"sign_code": str, "challenge_code": str}, keep_default_na=False)  # "None" is a real value
    df = df[(df.source == a.source) & (df.split == a.split) & (df.class_id >= 0)].copy()
    if a.limit and a.limit < len(df):
        df = df.sample(a.limit, random_state=42)
    df = df.reset_index(drop=True)
    names = class_names()
    tag = f"{a.source}_{a.split}" + (f"_n{a.limit}" if a.limit else "")
    if a.weights:  # keep results of different models apart (baseline is never overwritten)
        tag += "_" + Path(a.weights).parent.name
    print(f"{len(df)} images, {df.group.nunique()} base images ({a.source}, {a.split})")

    preds, confs = [], []
    t0 = time.time()
    for s in range(0, len(df), CHUNK):
        paths = df.path.iloc[s:s + CHUNK]
        imgs = [np.array(Image.open(raw / p).convert("RGB")) for p in paths]
        for c, p in infer.classify_batch(imgs):
            preds.append(c); confs.append(p)
        print(f"  {min(s + CHUNK, len(df))}/{len(df)}  {time.time() - t0:.0f}s", flush=True)
    df["pred"], df["conf"] = preds, confs
    df["correct"] = df.pred == df.class_id
    df["accepted"] = df.conf >= CLASSIFICATION_THRESHOLD

    free = df[df.challenge == "None"]
    overall = float(df.correct.mean())
    base_acc = float(free.correct.mean()) if len(free) else float("nan")
    print(f"\naccuracy: all images {overall:.4f}   no challenge {base_acc:.4f}")

    by_ch = (df.groupby(["challenge", "level"])
               .agg(n=("correct", "size"), accuracy=("correct", "mean"), mean_conf=("conf", "mean"),
                    coverage=("accepted", "mean")).reset_index())
    by_cls = (df.groupby(["class_id", "sign_name"]).agg(images=("correct", "size"), bases=("group", "nunique"),
                                                         accuracy=("correct", "mean")).reset_index())
    if len(free):
        by_cls["accuracy_no_challenge"] = by_cls.class_id.map(free.groupby("class_id").correct.mean())
    by_cls["class_name"] = by_cls.class_id.map(lambda i: names[i])
    out = Path(a.results_dir); out.mkdir(parents=True, exist_ok=True)
    by_ch.to_csv(out / f"m1_cure_{tag}_by_challenge.csv", index=False, float_format="%.4f")
    by_cls.to_csv(out / f"m1_cure_{tag}_by_class.csv", index=False, float_format="%.4f")
    conf = (df[~df.correct].groupby(["class_id", "pred"]).size().sort_values(ascending=False).head(8))
    top_conf = [{"true": names[t], "pred": names[p], "count": int(n)} for (t, p), n in conf.items()]
    json.dump({"source": a.source, "split": a.split, "weights": str(infer.WEIGHTS_PATH), "images": len(df),
               "base_images": int(df.group.nunique()), "accuracy_all": overall, "accuracy_no_challenge": base_acc,
               "mean_conf_correct": float(df[df.correct].conf.mean()),
               "mean_conf_wrong": float(df[~df.correct].conf.mean()) if (~df.correct).any() else None,
               "top_confusions": top_conf}, open(out / f"m1_cure_{tag}.json", "w"), indent=2)

    # heatmap: rows = challenge type, columns = level (0 = no challenge)
    chal = by_ch[by_ch.challenge != "None"]
    pv = chal.pivot(index="challenge", columns="level", values="accuracy")
    if len(free):
        pv.insert(0, 0, base_acc)
    pv = pv.loc[pv[pv.columns[-1]].sort_values().index] * 100
    fig, (ax, bx) = plt.subplots(1, 2, figsize=(13, 0.45 * len(pv) + 3), gridspec_kw={"width_ratios": [1.4, 1]})
    im = ax.imshow(pv.values, cmap="Blues", vmin=0, vmax=100, aspect="auto")
    ax.set_xticks(range(pv.shape[1])); ax.set_xticklabels(["none"] + [str(c) for c in pv.columns[1:]])
    ax.set_yticks(range(len(pv))); ax.set_yticklabels(pv.index)
    for i in range(pv.shape[0]):
        for j in range(pv.shape[1]):
            v = pv.values[i, j]
            ax.text(j, i, f"{v:.0f}", ha="center", va="center", fontsize=8, color="white" if v > 60 else "black")
    ax.set_xlabel("challenge level"); ax.set_title(f"Accuracy % by challenge ({a.source}, {a.split}, no training)")
    fig.colorbar(im, ax=ax, fraction=0.04)
    c = by_cls.sort_values("accuracy")
    y = np.arange(len(c))
    bx.barh(y + 0.2, c.accuracy * 100, 0.4, label="all challenges", color="#2a6fb0")
    if "accuracy_no_challenge" in c:
        bx.barh(y - 0.2, c.accuracy_no_challenge * 100, 0.4, label="no challenge", color="#9bc1e6")
    bx.set_yticks(y); bx.set_yticklabels([f"{n} ({b} base)" for n, b in zip(c.sign_name, c.bases)])
    bx.set_xlim(0, 100); bx.set_xlabel("accuracy %"); bx.legend(loc="lower right"); bx.set_title("Per class")
    fig.tight_layout()
    fd = Path(a.figures_dir); fd.mkdir(parents=True, exist_ok=True)
    fig.savefig(fd / f"m1_cure_{tag}.png", dpi=140)
    print(by_cls[["sign_name", "class_name", "bases", "accuracy", "accuracy_no_challenge"]].to_string(index=False))
    print("worst challenges at level 5:", list(pv.index[:3]))
    print(f"saved {out / f'm1_cure_{tag}.json'} and {fd / f'm1_cure_{tag}.png'}")


if __name__ == "__main__":
    main()
