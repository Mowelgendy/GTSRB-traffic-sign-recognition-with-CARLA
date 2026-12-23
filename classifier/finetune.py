"""Fine-tune the finished classifier on GTSRB + CURE-TSR + CARLA crops (extra work, Phase 3 prep).

Starts from classifier/weights/best_gtsrb.pt (the `opt_adam` model, GTSRB only), NOT from scratch, with a low
learning rate, so it learns blur, rain, darkness and CARLA-style signs without forgetting GTSRB.

  python -m classifier.finetune --name ft_cure --cure-raw ../datasets/CURE-TSR_raw
  python -m classifier.finetune --name ft_all --cure-raw ../datasets/CURE-TSR_raw --carla ../datasets/carla_sample_200/carla

Rules (same as the rest of the project):
  * only the train and val splits are used. The GTSRB test set, CURE *_Test and the CARLA test
    split are never read here. Use dataprep.eval_cure / dataprep.eval_carla for those.
  * synthetic plates (--synth) are added to the training set only; validation sets are always real images.
  * a checkpoint is saved only if GTSRB validation stays >= --min-gtsrb, so a model that forgot
    GTSRB can never become best.pt.
  * the best epoch is chosen by the mean accuracy over the validation sources that have at least
    --min-val images (the tiny CARLA sample is reported but does not decide).
  * --unknown (M1-08): crops of speed limits 40 and 90, which are not GTSRB classes, are trained with a
    uniform target over all classes, so the model stays unsure and the pipeline stays silent on them.
    The crops of one town (--unknown-holdout) are never trained on; each epoch prints how many of them
    still get a confidence of 0.50 or more (for the log only, it does not choose the epoch).
    Rule and acceptance: report/m1_unknown_decision_rule.md.
Outputs: classifier/runs/<name>/best.pt, metrics.json, curves.png (training loss + validation loss and
accuracy for every validation source) (best.pt is never copied to
classifier/weights/ by this script).
"""
from __future__ import annotations

import argparse
import hashlib
import json
import shutil
import time
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import torch
from PIL import Image
import torch.nn.functional as F
from torch import nn
from torch.utils.data import ConcatDataset, DataLoader

from classifier.augment import Augment
from classifier.data import DEFAULT_ROOT, SPLIT_DIR, build_splits, load_splits
from classifier.model import build_model, count_parameters
from classifier.train import ArrayDataset, RUNS_DIR, load_arrays, make_optimizer, run_epoch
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


def load_carla_town(root: Path, holdout: str, cache_dir: Path):
    """Town-held-out CARLA crops. Train = every crop of the train and val splits that is NOT in the
    held-out town; val = every crop of that town (train + val splits). The CARLA test split is never
    read. Val then measures 'a new town with new physical signs', which the normal val split does not
    (it shares towns, so the same sign plates appear in train and val)."""
    idx = pd.read_csv(root / "crops_index.csv")
    fr = pd.read_csv(root / "frames.csv")[["image", "map"]]
    idx = idx.merge(fr, on="image", how="left")
    idx["split"] = idx.image.str.split("/").str[1]
    idx = idx[idx.split != "test"]  # the test split is never loaded
    if idx["map"].isna().any():
        raise SystemExit("some crops have no frame in frames.csv")
    if holdout not in set(idx["map"]):
        raise SystemExit(f"town {holdout} not found; towns: {sorted(set(idx['map']))}")
    out = []
    for name, d in (("train", idx[idx["map"] != holdout]), ("val", idx[idx["map"] == holdout])):
        d = d.sort_values("crop_path").reset_index(drop=True)
        paths = list(d.crop_path)
        def loader(paths=paths, d=d):
            x = np.stack([_resize(np.asarray(Image.open(root / p).convert("RGB"))) for p in paths])
            return x, d.class_id.to_numpy(dtype=np.int64)
        out += list(_cached(paths, str(root), loader, cache_dir, f"carla_hold{holdout}_{name}"))
    return out


def load_unknown(root: Path, holdout: str, cache_dir: Path, min_width: int):
    """Crops of speed limits 40 and 90 of carla_extra extra_train (not GTSRB classes), min_width px or more.
    Returns (train crops, held-out crops, held-out town). The held-out town is never trained on.
    extra_val and extra_test are never read here."""
    b = pd.read_csv(root / "boxes.csv")
    b = b[(b.split == "extra_train") & b.type_id.isin(["traffic.speed_limit.40", "traffic.speed_limit.90"])
          & (b.box_w >= min_width) & b.crop_path.fillna("").str.startswith("crops/not_in_gtsrb/")]
    if holdout not in set(b["map"]):
        raise SystemExit(f"town {holdout} has no 40/90 crops; towns: {sorted(set(b['map']))}")
    out = []
    for name, d in (("train", b[b["map"] != holdout]), ("hold", b[b["map"] == holdout])):
        d = d.sort_values("crop_path").reset_index(drop=True)
        paths = list(d.crop_path)
        def loader(paths=paths):
            x = np.stack([_resize(np.asarray(Image.open(root / p).convert("RGB"))) for p in paths])
            return x, np.full(len(paths), -1, dtype=np.int64)
        x, _ = _cached(paths, str(root), loader, cache_dir, f"unknown_{holdout}_{name}_w{min_width}")
        out.append(x)
    return out[0], out[1]


class UnknownAwareLoss(nn.Module):
    """Cross-entropy with label smoothing for the known crops (label >= 0). Crops with label -1 (speed
    limits 40 and 90) get a uniform target over all classes, scaled by `weight`: the model learns to be
    unsure on them. Without any -1 label this is the same as nn.CrossEntropyLoss(label_smoothing)."""

    def __init__(self, label_smoothing: float, weight: float):
        super().__init__()
        self.ls, self.w = label_smoothing, weight

    def forward(self, logits, y):
        logits = logits.float()
        unk = y < 0
        known = ~unk
        total = logits.sum() * 0.0
        if known.any():
            total = total + F.cross_entropy(logits[known], y[known], label_smoothing=self.ls, reduction="sum")
        if unk.any():
            total = total + self.w * (-torch.log_softmax(logits[unk], dim=1).mean(dim=1)).sum()
        return total / len(y)


@torch.no_grad()
def unknown_pass(model, x, device, use_amp):
    """Held-out 40/90 crops: (share with a confidence of 0.50 or more, mean confidence). Lower is better."""
    model.eval()
    conf = []
    for i in range(0, len(x), 256):
        t = torch.from_numpy(x[i:i + 256]).permute(0, 3, 1, 2).float().div(255.0).to(device)
        with torch.autocast(device_type=device.type, dtype=torch.float16, enabled=use_amp):
            p = torch.softmax(model(t).float(), dim=1)
        conf.append(p.max(dim=1).values.cpu())
    c = torch.cat(conf).numpy()
    return float((c >= 0.5).mean()), float(c.mean())


def load_gtsrb(root: Path):
    if not (SPLIT_DIR / "train.csv").exists():
        build_splits(root)
    train_df, val_df, _ = load_splits()  # the test split is never loaded here
    return load_arrays(train_df, root, "train") + load_arrays(val_df, root, "val")


@torch.no_grad()
def eval_loss_acc(model, x, y, device, use_amp):
    """(loss, accuracy) on one validation source. Plain cross-entropy (no label smoothing)."""
    loader = DataLoader(ArrayDataset(x, y), 512)
    return run_epoch(model, loader, nn.CrossEntropyLoss(), device, use_amp=use_amp)


def plot_sources(history, start, best_epoch, path: Path, title: str, unknown_start=None) -> None:
    """Left: training loss + validation loss of every source. Right: validation accuracy of every source.
    Epoch 0 = the model before fine-tuning. Training loss uses label smoothing, so it sits above the
    validation losses; compare the shapes, not the heights. With --unknown a third panel shows how many
    held-out speed limit 40 and 90 crops still get a confidence of 0.50 or more (lower is better)."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    sources = list(start["acc"])
    ep = [0] + [h["epoch"] for h in history]
    has_unk = any(h.get("unknown_holdout") for h in history)
    fig, axes = plt.subplots(1, 3 if has_unk else 2, figsize=(18.5 if has_unk else 12.5, 4.6))
    a1, a2 = axes[0], axes[1]
    a1.plot([h["epoch"] for h in history], [h["train_loss"] for h in history], "k--", marker="o",
            label="train (label smoothing)")
    for i, k in enumerate(sources):
        c = f"C{i}"
        a1.plot(ep, [start["loss"][k]] + [h["val_loss_by_source"][k] for h in history], marker="o", color=c, label=f"val {k}")
        a2.plot(ep, [100 * start["acc"][k]] + [100 * h["val"][k] for h in history], marker="o", color=c, label=f"val {k}")
    for ax, yl, t in ((a1, "loss", "Loss"), (a2, "accuracy %", "Validation accuracy")):
        if best_epoch:
            ax.axvline(best_epoch, color="gray", ls=":", label=f"best epoch ({best_epoch})")
        ax.set_xlabel("epoch (0 = before fine-tuning)"); ax.set_ylabel(yl); ax.set_title(t); ax.grid(alpha=.25)
        ax.legend(fontsize=8)
    if has_unk:
        a3 = axes[2]
        pts = ([(0, 100 * unknown_start[0])] if unknown_start else []) + [(h["epoch"], 100 * h["unknown_holdout"][0]) for h in history]
        a3.plot([x for x, _ in pts], [y for _, y in pts], marker="o", color="C3", label="held-out 40/90 with confidence >= 0.50")
        a3.axhline(10, color="k", ls="--", lw=1, label="limit of the rule (10%)")
        if best_epoch:
            a3.axvline(best_epoch, color="gray", ls=":", label=f"best epoch ({best_epoch})")
        a3.set_xlabel("epoch (0 = before fine-tuning)"); a3.set_ylabel("% of held-out 40/90 crops")
        a3.set_title("Speed limits 40 and 90 (held-out town)"); a3.grid(alpha=.25); a3.legend(fontsize=8)
    fig.suptitle(title); fig.tight_layout(); fig.savefig(path, dpi=130); plt.close(fig)


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--name", required=True)
    p.add_argument("--init", type=Path, default=Path(__file__).resolve().parent / "weights" / "best_gtsrb.pt",
                   help="start weights (default: classifier/weights/best_gtsrb.pt, called Classifier/best.pt on the Drive)")
    p.add_argument("--root", type=Path, default=DEFAULT_ROOT, help="GTSRB folder")
    p.add_argument("--cure-raw", type=Path, default=None, help="CURE-TSR_raw folder (omit: no CURE)")
    p.add_argument("--cure-manifest", type=Path, default=Path("data/manifests/cure_tsr_manifest.csv"))
    p.add_argument("--cure-sources", nargs="+", default=["cure_real", "cure_unreal"])
    p.add_argument("--cure-per-base", type=int, default=3, help="versions kept per base image (clean + random challenges)")
    p.add_argument("--cure-per-class", type=int, default=1500, help="max CURE images per source and class (0 = no cap)")
    p.add_argument("--cure-exclude", nargs="+", default=[], metavar="CHALLENGE",
                   help="challenge types to hide from training AND validation, e.g. Rain GaussianBlur LensBlur")
    p.add_argument("--carla", type=Path, default=None, help="carla folder with crops_index.csv (omit: no CARLA)")
    p.add_argument("--carla-holdout", default=None, metavar="TOWN",
                   help="hold out one CARLA town (e.g. Town04): train on the other towns, validate on this one")
    p.add_argument("--synth", type=Path, default=None,
                   help="synthetic plates .npz from dataprep.synth_plates (TRAINING only, never used for validation)")
    p.add_argument("--synth-repeat", type=int, default=1, help="repeat the synthetic plates this many times")
    p.add_argument("--carla-repeat", type=int, default=3, help="repeat CARLA train crops this many times (also the unknown crops)")
    p.add_argument("--unknown", type=Path, default=None, metavar="CARLA_EXTRA",
                   help="carla_extra folder: train its speed limit 40 and 90 crops (not GTSRB classes) with a uniform target (M1-08)")
    p.add_argument("--unknown-holdout", default="Town05", metavar="TOWN", help="town whose 40/90 crops are never trained on (default Town05)")
    p.add_argument("--unknown-weight", type=float, default=1.0, help="weight of the unknown part of the loss (default 1.0)")
    p.add_argument("--unknown-min-width", type=int, default=16, help="only unknown crops this wide or wider (default 16)")
    p.add_argument("--figure", type=Path, default=None, metavar="PNG",
                   help="also save the training graph here, e.g. report/figures/m1_unknown_training.png")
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
        if a.carla_holdout:
            xa, ya, xav, yav = load_carla_town(a.carla, a.carla_holdout, cache)
            print(f"CARLA held out: {a.carla_holdout}. train classes {np.bincount(ya, minlength=15)[[1,2,3,13,14]].tolist()} "
                  f"val classes {np.bincount(yav, minlength=15)[[1,2,3,13,14]].tolist()} (order 1,2,3,13,14)")
        else:
            xa, ya = load_carla(a.carla, "train", cache)
            xav, yav = load_carla(a.carla, "val", cache)
        train_sets += [(xa, ya)] * a.carla_repeat; counts["carla_train"] = len(xa)
        val_sets["carla"] = (xav, yav)
    if a.synth:
        zs = np.load(a.synth)
        train_sets += [(zs["x"], zs["y"])] * a.synth_repeat; counts["synth_train"] = len(zs["y"])
    hold_x = None
    if a.unknown:
        xu, hold_x = load_unknown(a.unknown, a.unknown_holdout, cache, a.unknown_min_width)
        train_sets += [(xu, np.full(len(xu), -1, dtype=np.int64))] * a.carla_repeat
        counts["unknown_train"] = len(xu); counts["unknown_holdout"] = len(hold_x)
        print(f"unknown crops (speed limits 40 and 90, {a.unknown_min_width} px or more): train {len(xu)}, "
              f"held out ({a.unknown_holdout}) {len(hold_x)}")
    counts.update({f"val_{k}": len(v[1]) for k, v in val_sets.items()})
    print("sizes:", counts, flush=True)

    aug = Degrade(a.seed, a.aug_strength, a.p_blur, a.p_small)
    train_ds = ConcatDataset([ArrayDataset(x, y, aug) for x, y in train_sets])
    gen = torch.Generator().manual_seed(a.seed)
    loader = DataLoader(train_ds, a.batch_size, shuffle=True, generator=gen, pin_memory=use_amp)

    ckpt = torch.load(a.init, map_location=device)
    model = build_model(ckpt["model_name"], dropout=ckpt.get("dropout", 0.3), pretrained=False)
    model.load_state_dict(ckpt["state_dict"]); model.to(device)
    criterion = (UnknownAwareLoss(a.label_smoothing, a.unknown_weight) if a.unknown
                 else nn.CrossEntropyLoss(label_smoothing=a.label_smoothing))
    opt = make_optimizer("adam", model.parameters(), a.lr, None)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=a.epochs)
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)
    print(f"{ckpt['model_name']}: {count_parameters(model):,} parameters | train {len(train_ds)}")

    def val_all():
        """-> (accuracy per source, loss per source)"""
        r = {k: eval_loss_acc(model, x, y, device, use_amp) for k, (x, y) in val_sets.items()}
        return {k: v[1] for k, v in r.items()}, {k: v[0] for k, v in r.items()}

    def score(v):
        ks = [k for k in v if len(val_sets[k][1]) >= a.min_val]
        return float(np.mean([v[k] for k in ks]))

    start_val, start_loss = val_all()
    print("before fine-tuning: acc", {k: round(v, 4) for k, v in start_val.items()},
          "loss", {k: round(v, 4) for k, v in start_loss.items()}, f"score {score(start_val):.4f}", flush=True)
    if hold_x is not None:
        up0 = unknown_pass(model, hold_x, device, use_amp)
        print(f"before fine-tuning: held-out 40/90 with confidence >= 0.50: {up0[0]:.3f} (mean confidence {up0[1]:.3f})", flush=True)
    history, best, best_epoch, bad = [], -1.0, 0, 0
    t_start = time.time()
    for epoch in range(1, a.epochs + 1):
        t0 = time.time()
        tr_loss, tr_acc = run_epoch(model, loader, criterion, device, opt, scaler, use_amp)
        v, vl = val_all(); sc = score(v); lr = opt.param_groups[0]["lr"]; sched.step()
        up = unknown_pass(model, hold_x, device, use_amp) if hold_x is not None else None
        eligible = v["gtsrb"] >= a.min_gtsrb
        improved = eligible and sc > best
        history.append(dict(epoch=epoch, train_loss=tr_loss, train_acc=tr_acc, val=v, val_loss_by_source=vl,
                            score=sc, lr=lr, eligible=eligible, unknown_holdout=up, seconds=time.time() - t0))
        if improved:
            best, best_epoch, bad = sc, epoch, 0
            torch.save({"model_name": ckpt["model_name"], "dropout": ckpt.get("dropout", 0.3),
                        "state_dict": model.state_dict(), "epoch": epoch, "val_acc": sc, "val_loss": float(np.mean([vl[k] for k in vl if len(val_sets[k][1]) >= a.min_val])),
                        "val_sources": v, "init": str(a.init)}, out_dir / "best.pt")
        else:
            bad += 1
        print(f"epoch {epoch:2d}/{a.epochs} | train loss {tr_loss:.4f} | val " +
              " ".join(f"{k} {x:.4f}" for k, x in v.items()) + " | val loss " +
              " ".join(f"{k} {x:.3f}" for k, x in vl.items()) + f" | score {sc:.4f}" +
              (f" | held-out 40/90 conf>=0.5: {up[0]:.3f}" if up else "") +
              ("" if eligible else f" | GTSRB below {a.min_gtsrb}: not saved") + (" *best*" if improved else ""), flush=True)
        if bad >= a.patience:
            print(f"early stop: no improvement for {a.patience} epochs"); break

    result = dict(name=a.name, config={k: str(x) if isinstance(x, Path) else x for k, x in vars(a).items()},
                  device=str(device), sizes=counts, before=start_val, before_loss=start_loss, best_epoch=best_epoch, best_score=best,
                  unknown_before=(list(up0) if hold_x is not None else None),
                  saved=bool(best_epoch), train_seconds=time.time() - t_start, history=history)
    (out_dir / "metrics.json").write_text(json.dumps(result, indent=2))
    if history:
        plot_sources(history, {"acc": start_val, "loss": start_loss}, best_epoch, out_dir / "curves.png",
                     f"{a.name} (fine-tune, Adam lr {a.lr})", up0 if hold_x is not None else None)
        if a.figure:
            a.figure.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(out_dir / "curves.png", a.figure)
            print("graph also saved in", a.figure)
    if not best_epoch:
        print("WARNING: no checkpoint saved (GTSRB validation never reached --min-gtsrb).")
    print(f"best score {best:.4f} at epoch {best_epoch} | saved in {out_dir}")


if __name__ == "__main__":
    main()
