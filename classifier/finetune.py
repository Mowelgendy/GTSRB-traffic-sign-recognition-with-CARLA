"""Fine-tune the finished classifier on GTSRB + CURE-TSR + CARLA crops (extra work, Phase 3 prep).

Starts from classifier/weights/best.pt (the `opt_adam` model), NOT from scratch, with a low
learning rate, so it learns blur, rain, darkness and CARLA-style signs without forgetting GTSRB.

  python -m classifier.finetune --name ft_cure --cure-raw ../datasets/CURE-TSR_raw
  python -m classifier.finetune --name ft_all --cure-raw ../datasets/CURE-TSR_raw --carla ../datasets/carla_sample_200/carla

Rules (same as the rest of the project):
  * only the train and val splits are used. The GTSRB test set, CURE *_Test and the CARLA test
    split are never read here. Use dataprep.eval_cure / dataprep.eval_carla for those.
  * a checkpoint is saved only if GTSRB validation stays >= --min-gtsrb, so a model that forgot
    GTSRB can never become best.pt.
  * the best epoch is chosen by the mean accuracy over the validation sources that have at least
    --min-val images (the tiny CARLA sample is reported but does not decide).
Outputs: classifier/runs/<name>/best.pt, metrics.json, curves.png (best.pt is never copied to
classifier/weights/ by this script).
"""
from __future__ import annotations

import argparse
import hashlib
import json
import time
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import torch
from PIL import Image
from torch import nn
from torch.utils.data import ConcatDataset, DataLoader

from classifier.augment import Augment
from classifier.data import DEFAULT_ROOT, SPLIT_DIR, build_splits, load_splits
from classifier.model import build_model, count_parameters
from classifier.train import ArrayDataset, RUNS_DIR, load_arrays, make_optimizer, plot_curves, run_epoch
from common.interface import CLASSIFIER_INPUT_SIZE

SIZE = CLASSIFIER_INPUT_SIZE


class Degrade:
    """Augment (existing) + extra low-quality effects: stronger blur and 'small sign' downscaling."""

    def __init__(self, seed: int, strength: float, p_blur: float, p_small: float):
        self.base = Augment(seed, strength)
        self.rng = np.random.RandomState(seed + 1)
        self.p_blur, self.p_small = p_blur, p_small

    def __call__(self, img: np.ndarray) -> np.ndarray:
        img = self.base(img)
        r = self.rng
        if r.rand() < self.p_small:  # a far / tiny sign: shrink to 10-32 px, then back up
            s = int(r.randint(10, 33))
            img = cv2.resize(cv2.resize(img, (s, s), interpolation=cv2.INTER_AREA), (SIZE, SIZE),
                             interpolation=cv2.INTER_LINEAR)
        if r.rand() < self.p_blur:  # strong Gaussian blur (CURE level 2-5 is far stronger than 3x3)
            img = cv2.GaussianBlur(img, (0, 0), r.uniform(1.0, 3.0))
        return img


def _resize(a: np.ndarray) -> np.ndarray:
    return np.asarray(Image.fromarray(a).resize((SIZE, SIZE), Image.BICUBIC))


def _cached(key_paths, root_tag: str, loader, cache_dir: Path, name: str):
    key = hashlib.md5("".join(key_paths).encode()).hexdigest()[:10]
    f = cache_dir / f"ft_{name}_{key}.npz"
    if f.exists():
        z = np.load(f); return z["x"], z["y"]
    x, y = loader()
    cache_dir.mkdir(parents=True, exist_ok=True)
    np.savez(f, x=x, y=y)
    return x, y


def load_cure(raw: Path, manifest: Path, split: str, sources, per_base: int, per_class: int,
              seed: int, cache_dir: Path, exclude=()):
    """CURE crops of one split. Per base image keep the clean version + (per_base-1) random challenge
    versions, then cap each class at per_class images (deterministic, by seed)."""
    df = pd.read_csv(manifest, keep_default_na=False, dtype={"sign_code": str})
    df = df[(df.split == split) & (df.class_id.astype(int) >= 0) & (df.source.isin(sources))].copy()
    df["class_id"] = df.class_id.astype(int)
    if exclude:  # hide whole challenge types (any level) so they can be used as a clean generalization test
        df = df[~df.challenge.isin(exclude)]
    rng = np.random.RandomState(seed)
    keep = []
    for _, g in df.groupby("group", sort=True):
        clean = g[g.challenge == "None"]
        rest = g[g.challenge != "None"]
        pick = list(clean.index[:1])
        n = max(0, per_base - len(pick))
        if n and len(rest):
            pick += list(rng.choice(rest.index.to_numpy(), size=min(n, len(rest)), replace=False))
        keep += pick
    df = df.loc[keep]
    if per_class > 0:
        df = df.sample(frac=1.0, random_state=seed).groupby(["source", "class_id"]).head(per_class)
    df = df.sort_values("path").reset_index(drop=True)
    paths = list(df.path)
    def loader():
        x = np.stack([_resize(np.asarray(Image.open(raw / p).convert("RGB"))) for p in paths])
        return x, df.class_id.to_numpy(dtype=np.int64)
    x, y = _cached(paths, str(raw), loader, cache_dir, f"cure_{split}_{'-'.join(sorted(sources))}_{per_base}_{per_class}_x{'-'.join(sorted(exclude))}")
    return x, y, df.source.to_numpy()


def load_carla(root: Path, split: str, cache_dir: Path):
    idx = pd.read_csv(root / "crops_index.csv")
    idx["split"] = idx.image.str.split("/").str[1]
    df = idx[idx.split == split].sort_values("crop_path").reset_index(drop=True)
    paths = list(df.crop_path)
    def loader():
        x = np.stack([_resize(np.asarray(Image.open(root / p).convert("RGB"))) for p in paths])
        return x, df.class_id.to_numpy(dtype=np.int64)
    x, y = _cached(paths, str(root), loader, cache_dir, f"carla_{split}")
    return x, y


def load_gtsrb(root: Path):
    if not (SPLIT_DIR / "train.csv").exists():
        build_splits(root)
    train_df, val_df, _ = load_splits()  # the test split is never loaded here
    return load_arrays(train_df, root, "train") + load_arrays(val_df, root, "val")


@torch.no_grad()
def eval_acc(model, x, y, device, use_amp):
    loader = DataLoader(ArrayDataset(x, y), 512)
    _, acc = run_epoch(model, loader, nn.CrossEntropyLoss(), device, use_amp=use_amp)
    return acc


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--name", required=True)
    p.add_argument("--init", type=Path, default=Path(__file__).resolve().parent / "weights" / "best.pt")
    p.add_argument("--root", type=Path, default=DEFAULT_ROOT, help="GTSRB folder")
    p.add_argument("--cure-raw", type=Path, default=None, help="CURE-TSR_raw folder (omit: no CURE)")
    p.add_argument("--cure-manifest", type=Path, default=Path("data/manifests/cure_tsr_manifest.csv"))
    p.add_argument("--cure-sources", nargs="+", default=["cure_real", "cure_unreal"])
    p.add_argument("--cure-per-base", type=int, default=3, help="versions kept per base image (clean + random challenges)")
    p.add_argument("--cure-per-class", type=int, default=1500, help="max CURE images per source and class (0 = no cap)")
    p.add_argument("--cure-exclude", nargs="+", default=[], metavar="CHALLENGE",
                   help="challenge types to hide from training AND validation, e.g. Rain GaussianBlur LensBlur")
    p.add_argument("--carla", type=Path, default=None, help="carla folder with crops_index.csv (omit: no CARLA)")
    p.add_argument("--carla-repeat", type=int, default=3, help="repeat CARLA train crops this many times")
    p.add_argument("--epochs", type=int, default=10)
    p.add_argument("--lr", type=float, default=1e-4)
    p.add_argument("--batch-size", type=int, default=128)
    p.add_argument("--aug-strength", type=float, default=0.5)
    p.add_argument("--p-blur", type=float, default=0.3)
    p.add_argument("--p-small", type=float, default=0.3)
    p.add_argument("--label-smoothing", type=float, default=0.1)
    p.add_argument("--patience", type=int, default=5)
    p.add_argument("--min-gtsrb", type=float, default=0.99, help="only save a checkpoint if GTSRB val >= this")
    p.add_argument("--min-val", type=int, default=100, help="a val source needs this many images to decide the best epoch")
    p.add_argument("--seed", type=int, default=42)
    a = p.parse_args()

    torch.manual_seed(a.seed); np.random.seed(a.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    use_amp = device.type == "cuda"
    out_dir = RUNS_DIR / a.name; out_dir.mkdir(parents=True, exist_ok=True)
    cache = Path(a.root) / "cache"
    print(f"run '{a.name}' on {device}; init {a.init}")

    xg, yg, xgv, ygv = load_gtsrb(a.root)
    train_sets = [(xg, yg)]
    val_sets = {"gtsrb": (xgv, ygv)}
    counts = {"gtsrb_train": len(xg)}
    if a.cure_raw:
        xc, yc, sc = load_cure(a.cure_raw, a.cure_manifest, "train", a.cure_sources, a.cure_per_base, a.cure_per_class, a.seed, cache, a.cure_exclude)
        xcv, ycv, scv = load_cure(a.cure_raw, a.cure_manifest, "val", a.cure_sources, a.cure_per_base, a.cure_per_class, a.seed, cache, a.cure_exclude)
        train_sets.append((xc, yc)); counts["cure_train"] = len(xc)
        for s in sorted(set(scv)):
            m = scv == s; val_sets[s] = (xcv[m], ycv[m])
    if a.carla:
        xa, ya = load_carla(a.carla, "train", cache)
        xav, yav = load_carla(a.carla, "val", cache)
        train_sets += [(xa, ya)] * a.carla_repeat; counts["carla_train"] = len(xa)
        val_sets["carla"] = (xav, yav)
    counts.update({f"val_{k}": len(v[1]) for k, v in val_sets.items()})
    print("sizes:", counts, flush=True)

    aug = Degrade(a.seed, a.aug_strength, a.p_blur, a.p_small)
    train_ds = ConcatDataset([ArrayDataset(x, y, aug) for x, y in train_sets])
    gen = torch.Generator().manual_seed(a.seed)
    loader = DataLoader(train_ds, a.batch_size, shuffle=True, generator=gen, pin_memory=use_amp)

    ckpt = torch.load(a.init, map_location=device)
    model = build_model(ckpt["model_name"], dropout=ckpt.get("dropout", 0.3), pretrained=False)
    model.load_state_dict(ckpt["state_dict"]); model.to(device)
    criterion = nn.CrossEntropyLoss(label_smoothing=a.label_smoothing)
    opt = make_optimizer("adam", model.parameters(), a.lr, None)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=a.epochs)
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)
    print(f"{ckpt['model_name']}: {count_parameters(model):,} parameters | train {len(train_ds)}")

    def val_all():
        return {k: eval_acc(model, x, y, device, use_amp) for k, (x, y) in val_sets.items()}

    def score(v):
        ks = [k for k in v if len(val_sets[k][1]) >= a.min_val]
        return float(np.mean([v[k] for k in ks]))

    start_val = val_all()
    print("before fine-tuning:", {k: round(v, 4) for k, v in start_val.items()}, f"score {score(start_val):.4f}", flush=True)
    history, best, best_epoch, bad = [], -1.0, 0, 0
    t_start = time.time()
    for epoch in range(1, a.epochs + 1):
        t0 = time.time()
        tr_loss, tr_acc = run_epoch(model, loader, criterion, device, opt, scaler, use_amp)
        v = val_all(); sc = score(v); lr = opt.param_groups[0]["lr"]; sched.step()
        eligible = v["gtsrb"] >= a.min_gtsrb
        improved = eligible and sc > best
        history.append(dict(epoch=epoch, train_loss=tr_loss, train_acc=tr_acc, val=v, score=sc, lr=lr,
                            eligible=eligible, seconds=time.time() - t0,
                            val_loss=0.0, val_acc=sc))  # val_* keys feed plot_curves
        if improved:
            best, best_epoch, bad = sc, epoch, 0
            torch.save({"model_name": ckpt["model_name"], "dropout": ckpt.get("dropout", 0.3),
                        "state_dict": model.state_dict(), "epoch": epoch, "val_acc": sc, "val_loss": 0.0,
                        "val_sources": v, "init": str(a.init)}, out_dir / "best.pt")
        else:
            bad += 1
        print(f"epoch {epoch:2d}/{a.epochs} | train loss {tr_loss:.4f} | val " +
              " ".join(f"{k} {x:.4f}" for k, x in v.items()) + f" | score {sc:.4f}" +
              ("" if eligible else f" | GTSRB below {a.min_gtsrb}: not saved") + (" *best*" if improved else ""), flush=True)
        if bad >= a.patience:
            print(f"early stop: no improvement for {a.patience} epochs"); break

    result = dict(name=a.name, config={k: str(x) if isinstance(x, Path) else x for k, x in vars(a).items()},
                  device=str(device), sizes=counts, before=start_val, best_epoch=best_epoch, best_score=best,
                  saved=bool(best_epoch), train_seconds=time.time() - t_start, history=history)
    (out_dir / "metrics.json").write_text(json.dumps(result, indent=2))
    if history:
        plot_curves(history, best_epoch, out_dir / "curves.png", f"{a.name} (fine-tune, Adam lr {a.lr})")
    if not best_epoch:
        print("WARNING: no checkpoint saved (GTSRB validation never reached --min-gtsrb).")
    print(f"best score {best:.4f} at epoch {best_epoch} | saved in {out_dir}")


if __name__ == "__main__":
    main()
