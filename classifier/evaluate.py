"""Evaluate the classifier on a split: accuracy, per-class scores, confusion matrix, errors (M1-06).

Default split is `val`, so the script can be tried safely. The test split is
only allowed with --final, because it must be used ONCE, after the model is chosen.

  python -m classifier.evaluate                      # dry run on validation
  python -m classifier.evaluate --split test --final # the one final test run
  python -m classifier.evaluate --enhance            # with the frame check + enhancement first

With --enhance every image goes through preprocess.enhance before it is cropped, like
the pipeline does. Images it changes are classified twice (raw and enhanced), so the
run shows how many it fixed and how many it broke. Files then end in _<split>_enh.

Writes (<split> is val or test, with _enh added when --enhance is used):
  report/results/m1_<split>.json            overall numbers, confidence, top confusions
  report/results/m1_per_class_<split>.csv   precision, recall, F1 per class
  report/figures/m1_confusion_<split>.png   confusion matrix
  report/figures/m1_per_class_<split>.png   accuracy per class, worst first
  report/figures/m1_errors_<split>.png      16 confident mistakes
"""
import argparse
import csv
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from classifier import infer
from classifier.data import DEFAULT_ROOT, class_names, load_crop, load_splits
import preprocess.enhance as enh
from preprocess.enhance import enhance_frame
from common.interface import CLASSIFICATION_THRESHOLD

ROOT = Path(__file__).resolve().parent.parent
NUM_CLASSES = 43
CHUNK = 1024


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--weights", type=Path, default=infer.WEIGHTS_PATH)
    p.add_argument("--root", type=Path, default=DEFAULT_ROOT, help="GTSRB folder (default data/gtsrb)")
    p.add_argument("--split", choices=["val", "test"], default="val")
    p.add_argument("--final", action="store_true", help="required for the test split: confirms the model is final")
    p.add_argument("--enhance", action="store_true", help="check and enhance each image first (preprocess.enhance)")
    p.add_argument("--dark", type=float, default=None, help="with --enhance: dark threshold (mean grey below this), default %s" % enh.DARK_EXPOSURE)
    p.add_argument("--flat", type=float, default=None, help="with --enhance: flat threshold (P95-P5 below this), default %s" % enh.LOW_CONTRAST)
    p.add_argument("--limit", type=int, default=0, help="debug: use only the first N rows")
    p.add_argument("--results-dir", type=Path, default=ROOT / "report" / "results")
    p.add_argument("--figures-dir", type=Path, default=ROOT / "report" / "figures")
    args = p.parse_args()
    if args.split == "test" and not args.final:
        raise SystemExit("The test split must be used once, with the final model. Add --final to confirm.")
    args.results_dir.mkdir(parents=True, exist_ok=True)
    args.figures_dir.mkdir(parents=True, exist_ok=True)

    infer.WEIGHTS_PATH = args.weights
    split = args.split
    if args.dark is not None:
        enh.DARK_EXPOSURE = args.dark
    if args.flat is not None:
        enh.LOW_CONTRAST = args.flat
    tag = split + ("_enh" if args.enhance else "")
    if args.enhance and (args.dark is not None or args.flat is not None):
        tag += f"_d{enh.DARK_EXPOSURE:g}_f{enh.LOW_CONTRAST:g}"
    df = load_splits()[1 if split == "val" else 2]
    if args.limit:
        df = df.iloc[: args.limit]
    names = class_names()
    n = len(df)
    print(f"{split}: {n} images, weights {args.weights}")

    y_true = df["class_id"].to_numpy()
    y_pred = np.zeros(n, dtype=int)
    conf = np.zeros(n)
    changed = np.zeros(n, dtype=bool)   # images the enhancement actually modified
    raw_pred = np.zeros(n, dtype=int)   # prediction without enhancement (only differs where changed)
    for start in range(0, n, CHUNK):
        rows = df.iloc[start:start + CHUNK]
        if args.enhance:
            flags = []

            def pre(img):
                out, info = enhance_frame(img)
                flags.append(bool(info["applied"]))
                return out

            crops = [load_crop(args.root, r, preprocess=pre) for _, r in rows.iterrows()]
        else:
            crops = [load_crop(args.root, r) for _, r in rows.iterrows()]
        for i, (c, s) in enumerate(infer.classify_batch(crops)):
            y_pred[start + i], conf[start + i] = c, s
        raw_pred[start:start + len(rows)] = y_pred[start:start + len(rows)]
        if args.enhance:
            idx = [i for i, f in enumerate(flags) if f]
            changed[[start + i for i in idx]] = True
            raw = infer.classify_batch([load_crop(args.root, rows.iloc[i]) for i in idx])
            for i, (c, _) in zip(idx, raw):
                raw_pred[start + i] = c
        print(f"  {min(start + CHUNK, n)}/{n}", flush=True)

    correct = y_pred == y_true
    acc = float(correct.mean())
    cm = np.zeros((NUM_CLASSES, NUM_CLASSES), dtype=int)
    np.add.at(cm, (y_true, y_pred), 1)
    support = cm.sum(axis=1)
    tp = np.diag(cm)
    pred_count = cm.sum(axis=0)
    recall = np.divide(tp, support, out=np.zeros(NUM_CLASSES), where=support > 0)
    precision = np.divide(tp, pred_count, out=np.zeros(NUM_CLASSES), where=pred_count > 0)
    f1 = np.divide(2 * precision * recall, precision + recall, out=np.zeros(NUM_CLASSES), where=(precision + recall) > 0)

    with open(args.results_dir / f"m1_per_class_{tag}.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["class_id", "name", "support", "precision", "recall", "f1"])
        for k in range(NUM_CLASSES):
            w.writerow([k, names[k], int(support[k]), round(precision[k], 4), round(recall[k], 4), round(f1[k], 4)])

    off = cm.copy()
    np.fill_diagonal(off, 0)
    order = np.argsort(off, axis=None)[::-1][:10]
    top_pairs = [dict(true=int(i // NUM_CLASSES), true_name=names[i // NUM_CLASSES],
                      predicted=int(i % NUM_CLASSES), predicted_name=names[i % NUM_CLASSES],
                      count=int(off.flat[i])) for i in order if off.flat[i] > 0]

    accepted = conf >= CLASSIFICATION_THRESHOLD
    result = dict(
        split=split, images=int(n), weights=str(args.weights), accuracy=acc, errors=int((~correct).sum()),
        macro_f1=float(f1[support > 0].mean()),
        mean_confidence_correct=float(conf[correct].mean()) if correct.any() else None,
        mean_confidence_wrong=float(conf[~correct].mean()) if (~correct).any() else None,
        threshold=CLASSIFICATION_THRESHOLD,
        share_below_threshold=float((~accepted).mean()),
        accuracy_above_threshold=float(correct[accepted].mean()) if accepted.any() else None,
        wrong_above_threshold=int((accepted & ~correct).sum()),
        worst_classes=[dict(id=int(k), name=names[k], recall=round(float(recall[k]), 4), support=int(support[k]))
                       for k in np.argsort(recall + (support == 0))[:5]],
        top_confused_pairs=top_pairs)
    if args.enhance:
        was_ok, now_ok = raw_pred == y_true, y_pred == y_true
        result["enhancement"] = dict(
            dark_threshold=enh.DARK_EXPOSURE, flat_threshold=enh.LOW_CONTRAST,
            images_changed=int(changed.sum()), accuracy_without=float(was_ok.mean()), accuracy_with=acc,
            fixed=int((~was_ok & now_ok).sum()), broken=int((was_ok & ~now_ok).sum()),
            accuracy_changed_subset_without=float(was_ok[changed].mean()) if changed.any() else None,
            accuracy_changed_subset_with=float(now_ok[changed].mean()) if changed.any() else None)
    (args.results_dir / f"m1_{tag}.json").write_text(json.dumps(result, indent=2), encoding="utf-8")

    print(f"\naccuracy {100 * acc:.2f}%  ({result['errors']} errors of {n}),  macro F1 {result['macro_f1']:.4f}")
    print(f"mean confidence: right {result['mean_confidence_correct']:.3f}, wrong {result['mean_confidence_wrong']}")
    print(f"below threshold {CLASSIFICATION_THRESHOLD}: {100 * result['share_below_threshold']:.1f}% of images; "
          f"wrong predictions above it: {result['wrong_above_threshold']}")
    print("worst classes:", ", ".join(f"{w['id']} {w['name']} ({100 * w['recall']:.1f}%)" for w in result["worst_classes"]))
    if args.enhance:
        e = result["enhancement"]
        print(f"\nenhancement: changed {e['images_changed']} of {n} images; accuracy without {100 * e['accuracy_without']:.2f}% "
              f"-> with {100 * e['accuracy_with']:.2f}%; fixed {e['fixed']}, broken {e['broken']}")
        if e["images_changed"]:
            print(f"  on the changed images only: {100 * e['accuracy_changed_subset_without']:.1f}% -> "
                  f"{100 * e['accuracy_changed_subset_with']:.1f}%")
    print("top confusions:")
    for t in top_pairs[:5]:
        print(f"  {t['count']:>3} x  true {t['true']} {t['true_name']}  ->  {t['predicted']} {t['predicted_name']}")

    # confusion matrix (each row = true class, normalized)
    norm = cm / np.maximum(support[:, None], 1)
    fig, ax = plt.subplots(figsize=(9, 8))
    im = ax.imshow(norm, cmap="viridis", vmin=0, vmax=1)
    ax.set_xlabel("predicted class"); ax.set_ylabel("true class")
    ax.set_title(f"Confusion matrix, {split} ({100 * acc:.2f}% accuracy)")
    ax.set_xticks(range(0, NUM_CLASSES, 2)); ax.set_yticks(range(0, NUM_CLASSES, 2))
    ax.tick_params(labelsize=7)
    fig.colorbar(im, ax=ax, fraction=0.046, label="share of the true class")
    fig.tight_layout(); fig.savefig(args.figures_dir / f"m1_confusion_{tag}.png", dpi=150); plt.close(fig)

    # accuracy per class, worst first
    idx = [k for k in np.argsort(recall) if support[k] > 0]
    fig, ax = plt.subplots(figsize=(8, 9))
    ax.barh(range(len(idx)), [100 * recall[k] for k in idx])
    ax.set_yticks(range(len(idx)))
    ax.set_yticklabels([f"{k} {names[k]} ({support[k]})" for k in idx], fontsize=6)
    ax.invert_yaxis(); ax.set_xlabel("accuracy (%)"); ax.set_xlim(max(0, 100 * recall[idx].min() - 3), 100.5)
    ax.set_title(f"Accuracy per class, {split} (number of images in brackets)")
    ax.grid(axis="x", alpha=0.3)
    fig.tight_layout(); fig.savefig(args.figures_dir / f"m1_per_class_{tag}.png", dpi=150); plt.close(fig)

    # the 16 most confident mistakes
    wrong = np.where(~correct)[0]
    pick = wrong[np.argsort(-conf[wrong])][:16]
    if len(pick):
        cols = 4
        rows_n = (len(pick) + cols - 1) // cols
        fig, axes = plt.subplots(rows_n, cols, figsize=(10, 2.7 * rows_n))
        axes = np.atleast_1d(axes).ravel()
        for ax in axes:
            ax.axis("off")
        for ax, i in zip(axes, pick):
            ax.imshow(load_crop(args.root, df.iloc[i]))
            ax.set_title(f"true {y_true[i]}, pred {y_pred[i]}\nconf {conf[i]:.2f}", fontsize=8)
        fig.suptitle(f"Most confident mistakes, {split}", fontsize=10)
        fig.tight_layout(); fig.savefig(args.figures_dir / f"m1_errors_{tag}.png", dpi=150); plt.close(fig)
    print("\nsaved results and figures for", tag)


if __name__ == "__main__":
    main()
