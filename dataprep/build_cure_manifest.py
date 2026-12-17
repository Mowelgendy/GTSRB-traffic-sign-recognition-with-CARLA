"""Build the CURE-TSR manifest (one row per image file) with a reproducible split.

Images are NOT copied or renamed: the manifest points at them. Rules:
  * group = base image (part + sign + index; the index restarts in every part). All challenge/level versions of one
    base image stay in the same split, so nothing leaks between train/val/test.
  * the official *_Test parts are the test split. The *_Train parts are split into
    train/val by a hash of (seed, group), so the split is reproducible and adding
    data later does not move existing groups.
  * only signs listed in mapping_cure_tsr.csv as mapped or detector_only are kept.

  python -m dataprep.build_cure_manifest --raw ../datasets/CURE-TSR_raw --ratios 80 20
"""
import argparse, csv, hashlib, os, re, sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
PAT = re.compile(r"^(\d\d)_(\d\d)_(\d\d)_(\d\d)_(\d+)\.bmp$")
PARTS = {  # part folder -> (source, official split)
    "Real_Train": ("cure_real", "trainval"), "Real_Test": ("cure_real", "test"),
    "Unreal_Train": ("cure_unreal", "trainval"), "Unreal_Test": ("cure_unreal", "test"),
}


def load_mapping(path):
    m = {}
    with open(path, newline="") as f:
        for r in csv.DictReader(f):
            m[r["cure_code"]] = r
    return m


def group_value(seed, group):
    h = hashlib.md5(f"{seed}:{group}".encode()).hexdigest()
    return int(h[:12], 16) / float(16 ** 12)


def split_of(official, value, train_frac):
    if official == "test":
        return "test"
    return "train" if value < train_frac else "val"


def split_folder(name):
    if name == "ChallengeFree":
        return "None", 0
    m = re.match(r"^(.*)-(\d)$", name)
    return (m[1], int(m[2])) if m else (name, -1)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--raw", required=True, help="folder holding Real_Train, Real_Test, Unreal_Train, Unreal_Test")
    ap.add_argument("--out", default="data/manifests/cure_tsr_manifest.csv")
    ap.add_argument("--mapping", default=str(HERE / "mapping_cure_tsr.csv"))
    ap.add_argument("--ratios", nargs=2, type=float, default=[80, 20], metavar=("TRAIN", "VAL"),
                    help="train/val ratio inside the *_Train parts (the official test stays test)")
    ap.add_argument("--seed", type=int, default=42)
    a = ap.parse_args()
    train_frac = a.ratios[0] / (a.ratios[0] + a.ratios[1])
    mapping = load_mapping(a.mapping)
    keep = {c: r for c, r in mapping.items() if r["role"] in ("mapped", "detector_only")}
    raw = Path(a.raw)
    rows = []
    for part, (source, official) in PARTS.items():
        pdir = raw / part
        if not pdir.is_dir():
            print(f"skip {part}: not found", file=sys.stderr); continue
        for dirpath, _, files in os.walk(pdir):
            rel = Path(dirpath).relative_to(pdir).parts
            if len(rel) != 1:  # only <part>/<challenge folder>/<file>; ignore nested or stray folders
                continue
            folder = rel[0]
            challenge, level = split_folder(folder)
            for fn in files:
                m = PAT.match(fn)
                if not m: continue
                seq, sign, chal_code, lvl_code, idx = m.groups()
                if sign not in keep: continue
                r = keep[sign]
                group = f"{part}_{sign}_{idx}"  # index restarts in every part
                split = split_of(official, group_value(a.seed, group), train_frac)
                rows.append({
                    "source": source, "part": part,
                    "path": f"{part}/{folder}/{fn}", "sign_code": sign, "sign_name": r["cure_name"],
                    "class_id": r["gtsrb_id"] if r["gtsrb_id"] else -1, "role": r["role"],
                    "challenge": challenge, "level": level, "challenge_code": chal_code,
                    "group": group, "split": split,
                })
    rows.sort(key=lambda x: (x["source"], x["group"], x["challenge_code"], x["level"]))
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    with open(a.out, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader(); w.writerows(rows)
    print(f"{len(rows)} rows -> {a.out} (seed {a.seed}, ratios {a.ratios[0]:g}/{a.ratios[1]:g})")


if __name__ == "__main__":
    main()
