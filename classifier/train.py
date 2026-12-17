"""Train the GTSRB classifier (issue M1-02).

Example (from the repo root):
    python -m classifier.train                                   # defaults: smallcnn, adamw, 20 epochs
    python -m classifier.train --optimizer adam --name smallcnn_adam
    python -m classifier.train --optimizer rmsprop --name smallcnn_rmsprop

Outputs go to classifier/runs/<name>/: best.pt, metrics.json, curves.png.
best.pt is the epoch with the best VALIDATION accuracy. The test set is only
touched with --eval-test, once, at the very end of the project.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch import nn
from torch.utils.data import DataLoader, Dataset

from classifier.augment import Augment
from classifier.data import DEFAULT_ROOT, SPLIT_DIR, build_splits, load_crop, load_splits
from classifier.model import build_model, count_parameters
from common.interface import CLASSIFIER_INPUT_SIZE, NUM_CLASSES

RUNS_DIR = Path(__file__).resolve().parent / "runs"


# ----------------------------------------------------------------------- data
def load_arrays(df: pd.DataFrame, root: Path, split_name: str) -> tuple[np.ndarray, np.ndarray]:
    """All crops of a split as one uint8 array (N, 64, 64, 3), cached on disk.

    The first run reads every image once (about a minute); later runs load the
    cache in a second. The cache lives in data/ and is never committed.
    """
    key = hashlib.md5("".join(df["path"]).encode()).hexdigest()[:10]
    cache = Path(root) / "cache" / f"{split_name}_{CLASSIFIER_INPUT_SIZE}_{key}.npz"
    if cache.exists():
        z = np.load(cache)
        return z["x"], z["y"]
    print(f"building cache for {split_name} ({len(df)} images) ...", flush=True)
    x = np.stack([load_crop(root, row) for _, row in df.iterrows()])
    y = df["class_id"].to_numpy(dtype=np.int64)
    cache.parent.mkdir(parents=True, exist_ok=True)
    np.savez(cache, x=x, y=y)
    return x, y


class ArrayDataset(Dataset):
    def __init__(self, x: np.ndarray, y: np.ndarray, transform=None):
        self.x, self.y, self.transform = x, y, transform

    def __len__(self) -> int:
        return len(self.x)

    def __getitem__(self, i: int):
        img = self.x[i]
        if self.transform is not None:
            img = self.transform(img)
        tensor = torch.from_numpy(np.array(img)).permute(2, 0, 1).float() / 255.0
        return tensor, int(self.y[i])


# ------------------------------------------------------------------- training
def make_optimizer(name: str, params, lr: float, weight_decay: float | None):
    if name == "adam":
        return torch.optim.Adam(params, lr=lr, weight_decay=weight_decay if weight_decay is not None else 1e-4)
    if name == "adamw":
        return torch.optim.AdamW(params, lr=lr, weight_decay=weight_decay if weight_decay is not None else 1e-2)
    if name == "rmsprop":
        return torch.optim.RMSprop(params, lr=lr, weight_decay=weight_decay if weight_decay is not None else 1e-4)
    if name == "sgd":
        return torch.optim.SGD(params, lr=lr, momentum=0.9, nesterov=True,
                               weight_decay=weight_decay if weight_decay is not None else 1e-4)
    raise ValueError(f"unknown optimizer '{name}' (adam, adamw, rmsprop, sgd)")


def run_epoch(model, loader, criterion, device, optimizer=None, scaler=None, use_amp=False):
    """One pass over the loader. Trains if an optimizer is given, otherwise evaluates."""
    training = optimizer is not None
    model.train(training)
    total_loss, correct, seen = 0.0, 0, 0
    with torch.set_grad_enabled(training):
        for x, y in loader:
            x, y = x.to(device, non_blocking=True), y.to(device, non_blocking=True)
            with torch.autocast(device_type=device.type, dtype=torch.float16, enabled=use_amp):
                logits = model(x)
                loss = criterion(logits, y)
            if training:
                optimizer.zero_grad(set_to_none=True)
                scaler.scale(loss).backward()
                scaler.step(optimizer)
                scaler.update()
            total_loss += loss.item() * len(y)
            correct += (logits.argmax(1) == y).sum().item()
            seen += len(y)
    return total_loss / seen, correct / seen


def plot_curves(history: list[dict], best_epoch: int, path: Path, title: str) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    epochs = [h["epoch"] for h in history]
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11, 4))
    ax1.plot(epochs, [h["train_loss"] for h in history], label="train")
    ax1.plot(epochs, [h["val_loss"] for h in history], label="validation")
    ax1.set_xlabel("epoch"); ax1.set_ylabel("loss"); ax1.set_title("Loss"); ax1.legend()
    ax2.plot(epochs, [h["train_acc"] for h in history], label="train")
    ax2.plot(epochs, [h["val_acc"] for h in history], label="validation")
    ax2.axvline(best_epoch, color="gray", linestyle="--", label=f"best epoch ({best_epoch})")
    ax2.set_xlabel("epoch"); ax2.set_ylabel("accuracy"); ax2.set_title("Accuracy"); ax2.legend()
    fig.suptitle(title)
    fig.tight_layout()
    fig.savefig(path, dpi=110)
    plt.close(fig)


def main() -> None:
    p = argparse.ArgumentParser(description="Train the GTSRB classifier.")
    p.add_argument("--root", type=Path, default=DEFAULT_ROOT)
    p.add_argument("--model", default="smallcnn", choices=["smallcnn", "resnet18"])
    p.add_argument("--optimizer", default="adamw", choices=["adam", "adamw", "rmsprop", "sgd"])
    p.add_argument("--epochs", type=int, default=20)
    p.add_argument("--lr", type=float, default=1e-3)
    p.add_argument("--batch-size", type=int, default=128)
    p.add_argument("--weight-decay", type=float, default=None, help="default: 1e-2 for adamw, 1e-4 otherwise")
    p.add_argument("--dropout", type=float, default=0.3)
    p.add_argument("--label-smoothing", type=float, default=0.1)
    p.add_argument("--patience", type=int, default=5, help="stop after this many epochs without improvement")
    p.add_argument("--weighted-loss", action="store_true", help="weight classes by inverse frequency")
    p.add_argument("--no-augment", action="store_true")
    p.add_argument("--aug-strength", type=float, default=1.0, help="scale of the augmentation, 0 = none, 1 = full")
    p.add_argument("--no-pretrained", action="store_true", help="resnet18 only: start from random weights, not ImageNet")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--workers", type=int, default=0)
    p.add_argument("--limit-per-class", type=int, default=0, help="debug: use only N images per class")
    p.add_argument("--eval-test", action="store_true", help="evaluate best.pt on the test set (once, at the end)")
    p.add_argument("--name", default=None, help="run name, default <model>_<optimizer>")
    args = p.parse_args()

    name = args.name or f"{args.model}_{args.optimizer}"
    out_dir = RUNS_DIR / name
    out_dir.mkdir(parents=True, exist_ok=True)
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    use_amp = device.type == "cuda"
    print(f"run '{name}' on {device}" + (f" ({torch.cuda.get_device_name(0)})" if use_amp else ""))

    # data
    if not (SPLIT_DIR / "train.csv").exists():
        build_splits(args.root)
    train_df, val_df, test_df = load_splits()
    if args.limit_per_class:
        train_df = train_df.groupby("class_id").head(args.limit_per_class)
        val_df = val_df.groupby("class_id").head(max(1, args.limit_per_class // 4))
    x_train, y_train = load_arrays(train_df, args.root, "train" if not args.limit_per_class else f"train{args.limit_per_class}")
    x_val, y_val = load_arrays(val_df, args.root, "val" if not args.limit_per_class else f"val{args.limit_per_class}")
    train_ds = ArrayDataset(x_train, y_train, None if args.no_augment else Augment(args.seed, args.aug_strength))
    val_ds = ArrayDataset(x_val, y_val)
    gen = torch.Generator().manual_seed(args.seed)
    train_loader = DataLoader(train_ds, args.batch_size, shuffle=True, generator=gen,
                              num_workers=args.workers, pin_memory=use_amp)
    val_loader = DataLoader(val_ds, 512, num_workers=args.workers, pin_memory=use_amp)

    # model, loss, optimizer, schedule
    model = build_model(args.model, dropout=args.dropout, pretrained=not args.no_pretrained).to(device)
    weight = None
    if args.weighted_loss:
        counts = np.bincount(y_train, minlength=NUM_CLASSES).clip(min=1)
        weight = torch.tensor(counts.sum() / (NUM_CLASSES * counts), dtype=torch.float32, device=device)
    criterion = nn.CrossEntropyLoss(weight=weight, label_smoothing=args.label_smoothing)
    optimizer = make_optimizer(args.optimizer, model.parameters(), args.lr, args.weight_decay)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs)
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)
    print(f"{args.model}: {count_parameters(model):,} parameters | train {len(train_ds)} | val {len(val_ds)}")

    history, best, best_epoch, bad = [], (-1.0, 0.0), 0, 0
    start = time.time()
    for epoch in range(1, args.epochs + 1):
        t0 = time.time()
        tr_loss, tr_acc = run_epoch(model, train_loader, criterion, device, optimizer, scaler, use_amp)
        va_loss, va_acc = run_epoch(model, val_loader, criterion, device, use_amp=use_amp)
        lr = optimizer.param_groups[0]["lr"]
        scheduler.step()
        history.append(dict(epoch=epoch, train_loss=tr_loss, train_acc=tr_acc,
                            val_loss=va_loss, val_acc=va_acc, lr=lr, seconds=time.time() - t0))
        improved = va_acc > best[0] or (va_acc == best[0] and va_loss < best[1])
        if improved:
            best, best_epoch, bad = (va_acc, va_loss), epoch, 0
            torch.save({"model_name": args.model, "dropout": args.dropout, "state_dict": model.state_dict(),
                        "epoch": epoch, "val_acc": va_acc, "val_loss": va_loss}, out_dir / "best.pt")
        else:
            bad += 1
        print(f"epoch {epoch:2d}/{args.epochs} | train loss {tr_loss:.4f} acc {tr_acc:.4f} | "
              f"val loss {va_loss:.4f} acc {va_acc:.4f} | lr {lr:.2e} | {time.time() - t0:.0f}s"
              + (" *best*" if improved else ""), flush=True)
        if bad >= args.patience:
            print(f"early stop: no improvement for {args.patience} epochs")
            break

    result = dict(name=name, config={k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items()},
                  device=str(device), parameters=count_parameters(model), best_epoch=best_epoch,
                  best_val_acc=best[0], best_val_loss=best[1], epochs_run=len(history),
                  train_seconds=time.time() - start, history=history)

    if args.eval_test:
        ckpt = torch.load(out_dir / "best.pt", map_location=device)
        model.load_state_dict(ckpt["state_dict"])
        x_test, y_test = load_arrays(test_df, args.root, "test")
        test_loader = DataLoader(ArrayDataset(x_test, y_test), 512, num_workers=args.workers)
        te_loss, te_acc = run_epoch(model, test_loader, criterion, device, use_amp=use_amp)
        result.update(test_acc=te_acc, test_loss=te_loss)
        print(f"TEST accuracy (best epoch {best_epoch}): {te_acc:.4f}")

    (out_dir / "metrics.json").write_text(json.dumps(result, indent=2))
    plot_curves(history, best_epoch, out_dir / "curves.png", f"{name} ({args.optimizer}, lr {args.lr})")
    print(f"best val acc {best[0]:.4f} at epoch {best_epoch} | saved in {out_dir}")


if __name__ == "__main__":
    main()
