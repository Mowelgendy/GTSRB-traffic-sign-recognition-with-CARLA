"""The picture of the demo: overlay, side panel, pauses, captions and the end screen (issue M3-09).

live_demo.py records the plain camera picture (data/videos/raw/<name>.avi) and what the pipeline said in
every frame (<name>.json). This script makes the finished video from them, without CARLA and without the
models, so captions can be changed without driving again. From the repository root:

    python -m carla_sim.demo_video --raw data/videos/raw/live_real_Town15_clear_s42.avi   # one drive
    python -m carla_sim.demo_video --script carla_sim/demo_script.json                    # the whole demo

Layout, 1920 x 1080: the camera picture with the tracker's signs, a line with town, weather and speed on top,
the last 6 announced signs on the right, captions below. When a sign is announced the video stands still for
1.5 s and says "slowed down".

The script file lists the drives (raw file, title, part to show, captions) and the counts of the end screen.
The counts are made by eye.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
SIZE = (1920, 1080)
PICTURE = (0, 64, 1504, 846)   # x, y, width, height of the camera picture
SCALE = PICTURE[2] / 1280.0    # the pipeline's boxes are in the 1280 x 720 picture
PANEL_X = PICTURE[2]
LAST_SIGNS = 6
SAME_SIGN = 2.0                # seconds: a sign lost by the tracker and announced again within this time is shown once
PAUSE = 1.5                    # seconds the video stands still for a new sign
BACK, CARD, WHITE, GREY = (27, 24, 24), (46, 42, 40), (255, 255, 255), (190, 186, 182)
ACCENT, WARN = (80, 200, 90), (60, 180, 250)   # BGR: green box, orange for "slowed down" and captions
WEATHER = {"clear": "clear day", "cloudy": "cloudy", "rain": "rain", "fog": "fog", "dusk": "dusk", "night": "night"}


# ---------------------------------------------------------------- drawing
def put(img, text: str, x: int, y: int, size: float, color=WHITE, bold: int = 1) -> None:
    import cv2
    cv2.putText(img, text, (int(x), int(y)), cv2.FONT_HERSHEY_DUPLEX, size, color, bold, cv2.LINE_AA)


def width(text: str, size: float, bold: int = 1) -> int:
    import cv2
    return cv2.getTextSize(text, cv2.FONT_HERSHEY_DUPLEX, size, bold)[0][0]


def wrap(text: str, size: float, room: int) -> list[str]:
    lines, line = [], ""
    for word in text.split():
        longer = f"{line} {word}".strip()
        if line and width(longer, size) > room:
            lines.append(line)
            line = word
        else:
            line = longer
    return lines + [line] if line else lines


def clock(seconds: float) -> str:
    return f"{int(seconds) // 60}:{int(seconds) % 60:02d}"


def thumbnail(bgr: np.ndarray, box: list) -> np.ndarray:
    """The sign cut out of the full camera picture, on a square."""
    import cv2
    k = bgr.shape[1] / 1280.0
    x, y, w, h = (v * k for v in box)
    half = 0.62 * max(w, h)
    cx, cy = x + w / 2, y + h / 2
    x0, y0 = max(0, int(cx - half)), max(0, int(cy - half))
    part = bgr[y0:max(y0 + 1, int(cy + half)), x0:max(x0 + 1, int(cx + half))]
    return cv2.resize(part, (92, 92), interpolation=cv2.INTER_CUBIC)


def draw_labels(img: np.ndarray, tracks: list[dict], names: dict) -> None:
    """A box around every announced sign, and its name and confidence in large letters on a dark background."""
    import cv2
    px, py, pw, ph = PICTURE
    boxes = [[int(round(v * SCALE)) for v in t["box"]] for t in tracks]
    taken = [(px + x - 6, py + y - 6, w + 12, h + 12) for x, y, w, h in boxes]  # a label covers no sign and no label
    for t, (x, y, w, h) in sorted(zip(tracks, boxes), key=lambda q: -q[1][2]):
        x, y = x + px, y + py
        cv2.rectangle(img, (x - 3, y - 3), (min(px + pw - 1, x + w + 3), min(py + ph - 1, y + h + 3)), ACCENT, 3)
        text = f"{names.get(t['cls'], t['cls'])}  {t['conf']:.0%}"
        tw, th = width(text, 1.05, 2) + 24, 46
        lx = min(max(px + 4, x + w // 2 - tw // 2), px + pw - tw - 4)
        above, below = y - th - 10, y + h + 10
        places = [v for k in range(6) for v in (above - k * (th + 6), below + k * (th + 6))
                  if py + 4 <= v <= py + ph - th - 4]
        free = [v for v in places if not any(lx < a + c and a < lx + tw and v < b + d and b < v + th
                                             for a, b, c, d in taken)]
        ly = min(free or places, key=lambda v: abs(v + th / 2 - y - h / 2))
        taken.append((lx, ly, tw, th))
        cv2.rectangle(img, (lx, ly), (lx + tw, ly + th), BACK, -1)
        cv2.rectangle(img, (lx, ly), (lx + tw, ly + th), ACCENT, 2)
        put(img, text, lx + 12, ly + 34, 1.05, WHITE, 2)


def update_panel(panel: list[dict], bgr: np.ndarray, record: dict) -> None:
    """Adds the signs announced in this frame (record["new"] gets their panel entries) and keeps the largest
    picture of every sign. A sign that the tracker lost and announced again within SAME_SIGN keeps its entry."""
    by_id = {t["id"]: t for t in record["tracks"]}
    record["new"] = []
    for track in record["announced"]:
        if track not in by_id:
            continue
        cls = by_id[track]["cls"]
        old = next((p for p in panel if track in p["ids"] and p["cls"] != cls), None)
        if old:  # the tracker corrected the class of a sign it had announced
            panel.remove(old)
        again = next((p for p in reversed(panel) if p["cls"] == cls and record["t"] - p["seen"] <= SAME_SIGN
                      and not any(k in by_id for k in p["ids"])), None)
        if again:
            again["ids"].append(track)
        else:
            entry = {"ids": [track], "cls": cls, "t": record["t"], "seen": record["t"], "size": 0, "picture": None}
            panel.append(entry)
            record["new"].append(track)
    for p in panel[-LAST_SIGNS:]:
        t = next((by_id[k] for k in p["ids"] if k in by_id), None)
        if t:
            p["seen"] = record["t"]
            if t["box"][2] > p["size"] and t["box"][3] > 0:
                p["size"], p["picture"] = t["box"][2], thumbnail(bgr, t["box"])


def draw_panel(img: np.ndarray, panel: list[dict], names: dict, new: set) -> None:
    import cv2
    x = PANEL_X + 20
    put(img, "Last announced signs", x, 112, 0.95)
    if not panel:
        put(img, "none yet", x, 160, 0.8, GREY)
    for k, p in enumerate(reversed(panel[-LAST_SIGNS:])):
        y = 134 + k * 126
        cv2.rectangle(img, (x, y), (SIZE[0] - 20, y + 114), CARD, -1)
        if new & set(p["ids"]):
            cv2.rectangle(img, (x, y), (SIZE[0] - 20, y + 114), WARN, 3)
        if p["picture"] is not None:
            img[y + 11:y + 103, x + 11:x + 103] = p["picture"]
        for i, line in enumerate(wrap(str(names.get(p["cls"], p["cls"])), 0.8, SIZE[0] - 20 - x - 125)[:2]):
            put(img, line, x + 116, y + 36 + 30 * i, 0.8)
        put(img, f"at {clock(p['t'])}", x + 116, y + 100, 0.68, GREY)


def compose(bgr: np.ndarray, record: dict, panel: list[dict], info: dict, names: dict, caption: str = "",
            slowed: bool = False, marks: list | None = None) -> np.ndarray:
    """One finished picture. panel is the list of announced signs and is updated here."""
    import cv2
    if not slowed:
        update_panel(panel, bgr, record)
    img = np.empty((SIZE[1], SIZE[0], 3), np.uint8)
    img[:] = BACK
    x, y, w, h = PICTURE
    img[y:y + h, x:x + w] = cv2.resize(bgr, (w, h), interpolation=cv2.INTER_AREA)
    for box in marks or []:  # a sign the pipeline did not read, marked by hand in the script file
        a, b, c, d = (int(round(v * SCALE)) for v in box)
        cv2.rectangle(img, (x + a - 6, y + b - 6), (x + a + c + 6, y + b + d + 6), WARN, 3)
    draw_labels(img, record["tracks"], names)
    line = (f"{info['map']}  |  {WEATHER.get(info['weather'], info['weather'])}  |  {clock(record['t'])}  |  "
            f"pipeline {record['pipeline_fps']} FPS")
    if info.get("models") == "dummy":
        line = "DUMMY MODELS  |  " + line
    put(img, line, 20, 43, 0.9)
    draw_panel(img, panel, names, set(record["new"]) if slowed else set())
    if slowed:
        cv2.rectangle(img, (x + 20, y + 20), (x + 262, y + 72), BACK, -1)
        put(img, "slowed down", x + 34, y + 56, 1.0, WARN, 2)
    for i, text in enumerate(wrap(caption, 1.05, SIZE[0] - 60)[:3]):
        put(img, text, 30, 962 + 44 * i, 1.05)
    return img


def card(title: str, lines: list[str]) -> np.ndarray:
    """A text screen: big title and lines below it."""
    img = np.empty((SIZE[1], SIZE[0], 3), np.uint8)
    img[:] = BACK
    rows = [part for line in lines for part in (wrap(line, 1.25, 1600) or [""])]
    y = max(200, (SIZE[1] - 90 - 62 * len(rows)) // 2)
    put(img, title, 160, y, 2.0, WHITE, 3)
    for i, line in enumerate(rows):
        put(img, line, 160, y + 100 + 62 * i, 1.25, GREY if line else WHITE)
    return img


def end_screen(counts: list[dict], lines: list[str]) -> np.ndarray:
    """The table of the counts by eye: one row per drive and the total."""
    import cv2
    img = np.empty((SIZE[1], SIZE[0], 3), np.uint8)
    img[:] = BACK
    put(img, "What the pipeline did with the signs of these drives", 120, 170, 1.6, WHITE, 2)
    columns = [("signs passed", 640), ("read correctly", 930), ("missed", 1250), ("wrong", 1500)]
    for name, x in columns:
        put(img, name, x, 280, 1.0, GREY)
    total = {"drive": "All drives", **{k: sum(int(c[k]) for c in counts) for k in ("passed", "read", "missed", "wrong")}}
    for i, c in enumerate(counts + [total]):
        y = 370 + 92 * i
        if c is total:
            cv2.line(img, (120, y - 58), (1800, y - 58), GREY, 2)
        put(img, c["drive"], 120, y, 1.25, WHITE, 2 if c is total else 1)
        for key, (_, x) in zip(("passed", "read", "missed", "wrong"), columns):
            put(img, str(c[key]), x, y, 1.25, WHITE, 2 if c is total else 1)
    rows = [part for line in lines for part in wrap(line, 0.95, 1680)]
    for i, line in enumerate(rows):
        put(img, line, 120, 1010 - 46 * (len(rows) - 1 - i), 0.95, GREY)
    return img


# ---------------------------------------------------------------- videos
def load_raw(raw: Path) -> dict:
    data = json.loads(raw.with_suffix(".json").read_text(encoding="utf-8"))
    data["names"] = {int(k): v for k, v in data["names"].items()}
    return data


def open_video(path: Path, fps: float):
    import cv2
    path.parent.mkdir(parents=True, exist_ok=True)
    video = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), fps, SIZE)
    if not video.isOpened():
        raise RuntimeError(f"cannot write the video {path}")
    return video


def add_drive(video, raw: Path, first: float = 0.0, last: float = 1e9, captions: list | None = None) -> float:
    """Writes one drive into an open video. captions: [{"from": s, "to": s, "text": "...", "pause": s, "box": [...]}],
    with the times of the drive. Returns the seconds written."""
    import cv2
    data, panel, written = load_raw(raw), [], 0
    fps, source = data["info"]["fps"], cv2.VideoCapture(str(raw))
    paused = set()
    for record in data["frames"]:
        ok, bgr = source.read()
        if not ok:
            break
        if not first <= record["t"] <= last:
            if record["t"] < first:
                update_panel(panel, bgr, record)
            continue
        now = [(i, c) for i, c in enumerate(captions or []) if c["from"] <= record["t"] <= c["to"]]
        text = " ".join(c["text"] for _, c in now)
        video.write(compose(bgr, record, panel, data["info"], data["names"], text))
        written += 1
        pause, marks = (PAUSE if record["new"] else 0.0), []
        for i, c in now:
            if c.get("pause") and i not in paused and record["t"] >= c.get("pause_at", c["from"]):
                paused.add(i)
                pause, marks = max(pause, float(c["pause"])), marks + ([c["box"]] if c.get("box") else [])
        if pause:
            still = compose(bgr, record, panel, data["info"], data["names"], text, slowed=True, marks=marks)
            for _ in range(round(pause * fps)):
                video.write(still)
            written += round(pause * fps)
    source.release()
    return written / fps


def render(raw: Path, out: Path) -> None:
    """The finished video of one drive, without captions."""
    video = open_video(out, load_raw(raw)["info"]["fps"])
    seconds = add_drive(video, raw)
    video.release()
    print(f"{out.name}: {clock(seconds)} min")


def render_script(script: Path, out: Path) -> None:
    """The whole demo: title, drives with captions, end screen."""
    plan = json.loads(script.read_text(encoding="utf-8"))
    fps, total = 20, 0.0
    video = open_video(out, fps)

    def show(img, seconds: float) -> None:
        nonlocal total
        for _ in range(round(seconds * fps)):
            video.write(img)
        total += seconds

    show(card(plan["title"], plan.get("lines", [])), plan.get("title_seconds", 6))
    for drive in plan["drives"]:
        show(card(drive["title"], drive.get("lines", [])), drive.get("title_seconds", 4))
        total += add_drive(video, ROOT / drive["raw"], drive.get("from", 0.0), drive.get("to", 1e9), drive.get("captions"))
    if plan.get("counts"):
        show(end_screen(plan["counts"], plan.get("end_lines", [])), plan.get("end_seconds", 9))
    video.release()
    print(f"{out}: {clock(total)} min")


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    what = ap.add_mutually_exclusive_group(required=True)
    what.add_argument("--raw", type=Path, help="one recorded drive: data/videos/raw/<name>.avi")
    what.add_argument("--script", type=Path, help="the file that describes the whole demo")
    ap.add_argument("--out", type=Path, default=None, help="the video to write (default: in data/videos/)")
    args = ap.parse_args(argv)
    videos = ROOT / "data" / "videos"
    if args.raw:
        render(args.raw, args.out or videos / f"{args.raw.stem}.mp4")
    else:
        render_script(args.script, args.out or videos / "m3_demo.mp4")


if __name__ == "__main__":
    main()
