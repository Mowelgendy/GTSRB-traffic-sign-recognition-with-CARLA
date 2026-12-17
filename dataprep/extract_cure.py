"""Extract only the wanted files from CURE-TSR.zip (zip inside zip, no temp copy).

Filters use the CURE-TSR file name  seq_sign_challenge_level_index.bmp
  --signs       sign types to keep (default: 01 02 03 06 08 12 13)
  --challenges  challenge types to keep, or 'all' (00 = no challenge)
  --parts       which inner zips (default: Real_Train Real_Test)
Existing files are skipped, so the script can be stopped and run again.
Add --dry-run to only count.
"""
import argparse, os, re, struct, time, zipfile

ap = argparse.ArgumentParser()
ap.add_argument("--zip", required=True)
ap.add_argument("--out", required=True)
ap.add_argument("--signs", nargs="+", default=["01", "02", "03", "06", "08", "12", "13"])
ap.add_argument("--challenges", nargs="+", default=["all"])
ap.add_argument("--parts", nargs="+", default=["Real_Train", "Real_Test"])
ap.add_argument("--dry-run", action="store_true")
a = ap.parse_args()
pat = re.compile(r"(\d\d)_(\d\d)_(\d\d)_(\d\d)_(\d+)\.bmp$")


class Slice:  # read-only window on the outer zip, so the inner zip needs no copy
    def __init__(s, f, off, size): s.f, s.off, s.size, s.pos = f, off, size, 0
    def seekable(s): return True
    def tell(s): return s.pos
    def seek(s, p, w=0):
        s.pos = p if w == 0 else (s.pos + p if w == 1 else s.size + p)
        return s.pos
    def read(s, n=-1):
        if n < 0 or s.pos + n > s.size: n = s.size - s.pos
        s.f.seek(s.off + s.pos); b = s.f.read(n); s.pos += len(b); return b


fp = open(a.zip, "rb")
outer = zipfile.ZipFile(fp)
t0 = time.time(); total = 0
for zi in outer.infolist():
    part = zi.filename[:-4]
    if part not in a.parts: continue
    assert zi.compress_type == 0, "inner zip is compressed; script expects stored"
    fp.seek(zi.header_offset); h = fp.read(30)
    nl, el = struct.unpack("<HH", h[26:30])
    z = zipfile.ZipFile(Slice(fp, zi.header_offset + 30 + nl + el, zi.file_size))
    want = []
    for i in z.infolist():
        if i.is_dir(): continue
        m = pat.search(i.filename)
        if not m or m[2] not in a.signs: continue
        if a.challenges != ["all"] and m[3] not in a.challenges: continue
        want.append(i)
    print(part, "files to extract:", len(want), flush=True)
    if a.dry_run: total += len(want); continue
    for k, i in enumerate(want, 1):
        p = os.path.join(a.out, part, *i.filename.split("/")[1:])
        if os.path.exists(p) and os.path.getsize(p) == i.file_size: continue
        os.makedirs(os.path.dirname(p), exist_ok=True)
        with z.open(i) as src, open(p, "wb") as dst: dst.write(src.read())
        if k % 5000 == 0: print(f"  {part} {k}/{len(want)}  {time.time()-t0:.0f}s", flush=True)
    total += len(want)
print("DONE", total, "files,", f"{time.time()-t0:.0f}s")
