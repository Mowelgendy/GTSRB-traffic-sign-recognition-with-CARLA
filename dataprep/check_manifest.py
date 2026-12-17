"""Check a manifest: no group in two splits, files exist, ids valid; print a summary.

  python -m dataprep.check_manifest --raw ../datasets/CURE-TSR_raw
Exits with status 1 if any check fails.
"""
import argparse, collections, csv, os, sys
from pathlib import Path


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--raw", required=True)
    ap.add_argument("--manifest", default="data/manifests/cure_tsr_manifest.csv")
    ap.add_argument("--summary", default="data/manifests/cure_tsr_summary.csv")
    a = ap.parse_args()
    rows = list(csv.DictReader(open(a.manifest, newline="")))
    errs = []
    gsplits = collections.defaultdict(set)
    for r in rows: gsplits[r["group"]].add(r["split"])
    leaks = [g for g, s in gsplits.items() if len(s) > 1]
    if leaks: errs.append(f"{len(leaks)} groups appear in more than one split, e.g. {leaks[:3]}")
    paths = [r["path"] for r in rows]
    if len(paths) != len(set(paths)): errs.append("duplicate paths in manifest")
    have = set()  # list each folder once; far faster than one stat per file
    for d in {os.path.dirname(p) for p in paths}:
        with os.scandir(os.path.join(a.raw, d)) as it:
            have.update(d + "/" + e.name for e in it)
    missing = [p for p in paths if p not in have]
    if missing: errs.append(f"{len(missing)} files missing, e.g. {missing[:3]}")
    bad_id = [r for r in rows if not (r["class_id"] == "-1" or 0 <= int(r["class_id"]) <= 42)]
    if bad_id: errs.append(f"{len(bad_id)} rows with class_id outside 0-42 and not -1")
    per = collections.defaultdict(set); files = collections.Counter()
    for r in rows:
        k = (r["source"], r["split"], r["sign_name"], r["class_id"])
        per[k].add(r["group"]); files[k] += 1
    os.makedirs(os.path.dirname(a.summary), exist_ok=True)
    with open(a.summary, "w", newline="") as f:
        w = csv.writer(f); w.writerow(["source", "split", "sign", "class_id", "base_images", "files"])
        for k in sorted(per): w.writerow([*k, len(per[k]), files[k]])
    print(f"{len(rows)} rows, {len(gsplits)} groups")
    tot = collections.defaultdict(lambda: [set(), 0])
    for (src, sp, *_), g in per.items():
        tot[(src, sp)][0] |= g
    for k in sorted(tot): print(f"  {k[0]:11s} {k[1]:5s} base images {len(tot[k][0]):5d}")
    print(f"summary -> {a.summary}")
    if errs:
        print("FAILED:"); [print(" -", e) for e in errs]; sys.exit(1)
    print("OK: no group in two splits, all files exist, ids valid")


if __name__ == "__main__":
    main()
