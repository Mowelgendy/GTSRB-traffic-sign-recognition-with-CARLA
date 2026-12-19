"""GTSRB data loading and the train/validation split (issue M1-01).

Usage (from the repo root):
    python -m classifier.data                    # make splits + figure, print a report
    python -m classifier.data --root D:/data/gtsrb

In code:
    from classifier.data import get_datasets
    train_ds, val_ds, test_ds = get_datasets()

Each sample is the sign cropped with the shared 10% margin (the same crop the
pipeline makes from a detector box), resized to 64 x 64, RGB.
The split is by TRACK: a track is one physical sign photographed about 30
times while the car approaches, so all its frames look alike. Frames of one
track never appear in both train and validation.
"""
from __future__ import annotations

import argparse
import os
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image

from common.interface import CLASSIFIER_INPUT_SIZE, NUM_CLASSES, Box
from common.utils import crop_with_margin

try:  # torch is only needed to build the Dataset objects for training
    from torch.utils.data import Dataset
except ImportError:  # lets the split and report tools run without torch
    Dataset = object

REPO_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_ROOT = Path(os.environ.get("DATA_ROOT", REPO_ROOT / "data")) / "gtsrb"
SPLIT_DIR = Path(__file__).resolve().parent / "splits"
FIGURE_PATH = REPO_ROOT / "report" / "figures" / "m1_dataset.png"
CLASS_MAP = REPO_ROOT / "common" / "class_map.csv"

SEED = 42
VAL_FRACTION = 0.20
COLUMNS = ["path", "class_id", "track", "x1", "y1", "x2", "y2"]


def class_names() -> list[str]:
    """The 43 class names, index = GTSRB class id."""
    table = pd.read_csv(CLASS_MAP).sort_values("gtsrb_id")
    names = table["name"].tolist()
    assert len(names) == NUM_CLASSES, f"class_map.csv has {len(names)} rows, expected {NUM_CLASSES}"
    return names


# ---------------------------------------------------------------- index files
def _read_csv(root: Path, name: str) -> pd.DataFrame:
    csv_path = Path(root) / name
    if not csv_path.exists():
        raise FileNotFoundError(
            f"{csv_path} not found. Download GTSRB from Kaggle and unzip it into "
            f"{Path(root)} (it must contain Train/, Test/, Train.csv, Test.csv)."
        )
    df = pd.read_csv(csv_path)
    return df.rename(columns={"Path": "path", "ClassId": "class_id", "Roi.X1": "x1",
                              "Roi.Y1": "y1", "Roi.X2": "x2", "Roi.Y2": "y2"})


def read_train_index(root: Path = DEFAULT_ROOT) -> pd.DataFrame:
    """One row per training image, with the track id taken from the file name.

    File names look like 00020_00000_00001.png = class, track, frame. The
    track id is 'class_track' so two classes never share a track id.
    """
    df = _read_csv(root, "Train.csv")
    stems = df["path"].str.extract(r"(\d+)_(\d+)_(\d+)\.\w+$")
    if stems.isna().any().any():
        raise ValueError("Some Train.csv paths do not look like 00000_00000_00000.png")
    df["track"] = stems[0] + "_" + stems[1]
    return df[COLUMNS]


def read_test_index(root: Path = DEFAULT_ROOT) -> pd.DataFrame:
    df = _read_csv(root, "Test.csv")
    df["track"] = ""  # the test set has no track information
    return df[COLUMNS]


# ---------------------------------------------------------------------- split
def make_split(train_df: pd.DataFrame, val_fraction: float = VAL_FRACTION,
               seed: int = SEED) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Split by track, class by class, so every class appears in both parts.

    For each class: shuffle its tracks with the seed, send about val_fraction
    of the tracks (at least 1) to validation, the rest to train.
    """
    rng = np.random.RandomState(seed)
    val_tracks: set[str] = set()
    for _, group in train_df.groupby("class_id"):
        tracks = np.array(sorted(group["track"].unique()))
        rng.shuffle(tracks)
        n_val = max(1, int(round(len(tracks) * val_fraction)))
        val_tracks.update(tracks[:n_val])
    is_val = train_df["track"].isin(val_tracks)
    return train_df[~is_val].reset_index(drop=True), train_df[is_val].reset_index(drop=True)


def check_split(train_df: pd.DataFrame, val_df: pd.DataFrame) -> None:
    """Fail loudly if the split leaks or misses a class."""
    overlap = set(train_df["track"]) & set(val_df["track"])
    assert not overlap, f"{len(overlap)} tracks appear in both train and val"
    assert set(train_df["class_id"]) == set(range(NUM_CLASSES)), "a class is missing from train"
    assert set(val_df["class_id"]) == set(range(NUM_CLASSES)), "a class is missing from val"


def save_splits(train_df, val_df, test_df, out_dir: Path = SPLIT_DIR) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    train_df.to_csv(out_dir / "train.csv", index=False)
    val_df.to_csv(out_dir / "val.csv", index=False)
    test_df.to_csv(out_dir / "test.csv", index=False)


def load_splits(out_dir: Path = SPLIT_DIR) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    dfs = [pd.read_csv(out_dir / f"{n}.csv", dtype={"track": str}).fillna({"track": ""})
           for n in ("train", "val", "test")]
    return dfs[0], dfs[1], dfs[2]


# -------------------------------------------------------------------- loading
def load_crop(root: Path, row, size: int = CLASSIFIER_INPUT_SIZE, preprocess=None) -> np.ndarray:
    """Load one image as an RGB uint8 array (size, size, 3).

    The sign box from the CSV is cropped with the shared 10% margin, exactly
    like the pipeline crops a detector box, then resized.
    `preprocess`, if given, is applied to the whole image first (like the pipeline's
    frame enhancement, which also runs before the crop).
    """
    img = np.asarray(Image.open(Path(root) / row["path"]).convert("RGB"))
    if preprocess is not None:
        img = preprocess(img)
    box = Box(int(row["x1"]), int(row["y1"]),
              int(row["x2"]) - int(row["x1"]) + 1, int(row["y2"]) - int(row["y1"]) + 1, 1.0)
    crop = crop_with_margin(img, box)
    if crop.size == 0:  # a bad ROI: fall back to the whole image
        crop = img
    return np.asarray(Image.fromarray(crop).resize((size, size), Image.BICUBIC))


class GTSRBDataset(Dataset):
    """Returns (image, class_id).

    image is a float32 tensor (3, 64, 64) in [0, 1]. `transform`, if given, is
    applied first to the uint8 numpy array (H, W, 3); this is where M1-02
    puts the augmentation.
    """

    def __init__(self, df: pd.DataFrame, root: Path = DEFAULT_ROOT, transform=None,
                 size: int = CLASSIFIER_INPUT_SIZE):
        self.df = df.reset_index(drop=True)
        self.root = Path(root)
        self.transform = transform
        self.size = size

    def __len__(self) -> int:
        return len(self.df)

    def get_image(self, index: int) -> np.ndarray:
        return load_crop(self.root, self.df.iloc[index], self.size)

    def __getitem__(self, index: int):
        import torch

        img = self.get_image(index)
        if self.transform is not None:
            img = self.transform(img)
        tensor = torch.from_numpy(np.array(img)).permute(2, 0, 1).float() / 255.0
        return tensor, int(self.df.iloc[index]["class_id"])


def get_datasets(root: Path = DEFAULT_ROOT, train_transform=None):
    """(train, val, test) datasets. Builds and saves the split on first use."""
    if not (SPLIT_DIR / "train.csv").exists():
        build_splits(root)
    train_df, val_df, test_df = load_splits()
    return (GTSRBDataset(train_df, root, train_transform),
            GTSRBDataset(val_df, root),
            GTSRBDataset(test_df, root))


def build_splits(root: Path = DEFAULT_ROOT):
    train_df, val_df = make_split(read_train_index(root))
    check_split(train_df, val_df)
    test_df = read_test_index(root)
    save_splits(train_df, val_df, test_df)
    return train_df, val_df, test_df


# --------------------------------------------------------------------- figure
def make_figure(root: Path, train_df, val_df, out_path: Path = FIGURE_PATH) -> None:
    """Sample grid (one image per class) and the per-class counts of train and val."""
    import textwrap

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    names = class_names()
    rng = np.random.RandomState(SEED)
    fig = plt.figure(figsize=(16, 14))
    outer = fig.add_gridspec(2, 1, height_ratios=[3, 1.2], hspace=0.12)
    grid = outer[0].subgridspec(6, 8, hspace=0.75, wspace=0.1)
    for class_id in range(48):
        ax = fig.add_subplot(grid[class_id // 8, class_id % 8])
        ax.axis("off")
        if class_id >= NUM_CLASSES:
            continue
        rows = train_df[train_df["class_id"] == class_id]
        ax.imshow(load_crop(root, rows.iloc[rng.randint(len(rows))]))
        ax.set_title(f"{class_id}: " + "\n".join(textwrap.wrap(names[class_id], 18)), fontsize=7)
    ax = fig.add_subplot(outer[1])
    counts_train = train_df["class_id"].value_counts().reindex(range(NUM_CLASSES), fill_value=0)
    counts_val = val_df["class_id"].value_counts().reindex(range(NUM_CLASSES), fill_value=0)
    ax.bar(range(NUM_CLASSES), counts_train.values, label=f"train ({len(train_df)})")
    ax.bar(range(NUM_CLASSES), counts_val.values, bottom=counts_train.values,
           label=f"validation ({len(val_df)})")
    ax.set_xticks(range(NUM_CLASSES))
    ax.set_xticklabels(range(NUM_CLASSES), fontsize=7)
    ax.set_xlabel("class id")
    ax.set_ylabel("images")
    ax.set_title("Images per class: GTSRB is imbalanced (about 210 to 2250 per class)")
    ax.legend()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=110, bbox_inches="tight")
    plt.close(fig)


# ------------------------------------------------------------------------ CLI
def main() -> None:
    parser = argparse.ArgumentParser(description="Build the GTSRB splits and the dataset figure.")
    parser.add_argument("--root", type=Path, default=DEFAULT_ROOT, help="folder with Train/, Test/, *.csv")
    parser.add_argument("--no-figure", action="store_true")
    args = parser.parse_args()

    train_df, val_df, test_df = build_splits(args.root)
    n_tracks_train, n_tracks_val = train_df["track"].nunique(), val_df["track"].nunique()
    print(f"train: {len(train_df):6d} images, {n_tracks_train:4d} tracks")
    print(f"val:   {len(val_df):6d} images, {n_tracks_val:4d} tracks")
    print(f"test:  {len(test_df):6d} images")
    print("track overlap between train and val: 0 (checked)")
    print(f"smallest class in train: {train_df['class_id'].value_counts().min()} images, "
          f"largest: {train_df['class_id'].value_counts().max()}")
    sample = load_crop(args.root, train_df.iloc[0])
    print(f"sample crop: shape {sample.shape}, dtype {sample.dtype}")
    print(f"splits saved in {SPLIT_DIR}")
    if not args.no_figure:
        make_figure(args.root, train_df, val_df)
        print(f"figure saved to {FIGURE_PATH}")


if __name__ == "__main__":
    main()
