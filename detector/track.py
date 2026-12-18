"""Tracker and voting across frames (issue M2-08).

Turns the per-frame output of run_pipeline into stable signs: each sign is followed as a
track over frames, its class is voted over the last N frames, and it is announced once.

    from detector.pipeline import run_pipeline
    from detector.track import Tracker

    tracker = Tracker()                        # defaults: iou 0.3, max_missed 5, window 11, min_hits 3
    for frame in frames:
        out = tracker.update(run_pipeline(frame))
        for a in out.announcements:            # new confirmed signs (and clear class changes)
            print(a.message)
        for t in out.tracks:                   # active tracks with their voted class
            draw(t.box, t.class_id)

    python -m detector.track --demo            # short scripted drive, prints the announcements
    python -m detector.track --help

How it works (all settings are constructor arguments):
1. Matching: detections and tracks are paired greedily by IoU, highest first, if IoU >=
   iou_threshold. The track's box is first moved on at its last speed (centre and size,
   smoothed), so a sign that moves fast near the edge of the image, or was missed for a
   frame, still overlaps its track (predict_motion=False turns this off). What IoU cannot
   pair is then paired by the nearest centre, if it is closer than center_gate times the
   box size (small far boxes that move before the track has a speed). An unmatched
   detection starts a new track. A track that gets no detection is kept for up to
   max_missed frames, then dropped.
2. Voting: every matched detection adds its classifier confidence to its class. Only the
   last `window` frames of the track count. The voted class is the one with the highest
   sum; `vote_share` is its share of all votes in the window.
3. Announcing: a track is announced once it has been seen in at least min_hits frames
   (the original live test plan asked for 3 consecutive frames; here they do not have to
   be consecutive, a missed frame in between is allowed).
4. Class changes: if the voted class of an announced track changes, it is written to
   Tracker.log. It is announced again only if the new class wins clearly: its vote sum is
   at least switch_ratio times the sum of the announced class, over at least min_hits
   frames in the window.

Nothing here calls the classifier again or changes common/: the tracker only reads the
Detection objects (box, class_id, confidence) that run_pipeline returns.
"""
from __future__ import annotations

import argparse
from collections import deque
from dataclasses import dataclass, field

from common.interface import Box, Detection


def iou(a: Box, b: Box) -> float:
    ix = max(0, min(a.x + a.w, b.x + b.w) - max(a.x, b.x))
    iy = max(0, min(a.y + a.h, b.y + b.h) - max(a.y, b.y))
    inter = ix * iy
    union = a.w * a.h + b.w * b.h - inter
    return inter / union if union > 0 else 0.0


@dataclass
class TrackState:
    """One active track as returned by Tracker.update."""
    track_id: int
    box: Box               # last matched box (kept while the track is missed)
    class_id: int          # voted class over the window
    vote_share: float      # share of the window's votes that the voted class has, 0..1
    hits: int              # frames with a detection, whole life of the track
    missed: int            # frames in a row without a detection (0 = seen this frame)
    announced_class: int | None   # class last announced, None if not announced yet


@dataclass
class Announcement:
    track_id: int
    class_id: int
    frame: int
    kind: str              # "new" or "changed"
    previous_class: int | None
    message: str


@dataclass
class TrackerOutput:
    frame: int
    tracks: list[TrackState]
    announcements: list[Announcement]
    assignments: dict[int, int]   # index in the detections list -> track id


@dataclass
class _Track:
    track_id: int
    box: Box
    first_frame: int
    votes: deque = field(default_factory=deque)   # (frame, class_id, confidence)
    hits: int = 0
    missed: int = 0
    announced_class: int | None = None
    last_frame: int = -1
    vel: tuple = (0.0, 0.0, 0.0, 0.0)   # per-frame change of (cx, cy, w, h)

    def predicted(self, frame: int) -> Box:
        """Box moved on at the last speed (used for matching, so a sign that moves fast
        or is missed for a frame or two still finds its track)."""
        k = frame - self.last_frame
        b = self.box
        cx, cy = b.x + b.w / 2 + self.vel[0] * k, b.y + b.h / 2 + self.vel[1] * k
        w, h = max(1.0, b.w + self.vel[2] * k), max(1.0, b.h + self.vel[3] * k)
        return Box(int(round(cx - w / 2)), int(round(cy - h / 2)), int(round(w)), int(round(h)), b.score)


class Tracker:
    def __init__(self, iou_threshold: float = 0.3, max_missed: int = 5, window: int = 11,
                 min_hits: int = 3, switch_ratio: float = 2.0, class_names: dict[int, str] | None = None,
                 predict_motion: bool = True, center_gate: float = 0.75):
        if window < 1 or min_hits < 1 or max_missed < 0:
            raise ValueError("window and min_hits must be >= 1, max_missed >= 0")
        self.iou_threshold = iou_threshold
        self.max_missed = max_missed
        self.window = window
        self.min_hits = min_hits
        self.switch_ratio = switch_ratio
        self.class_names = class_names or {}
        self.predict_motion = predict_motion
        self.center_gate = center_gate
        self.frame = -1
        self.log: list[str] = []
        self._tracks: list[_Track] = []
        self._next_id = 1

    # ---------------------------------------------------------------- helpers
    def _name(self, c: int | None) -> str:
        return f"{c} {self.class_names[c]}" if c in self.class_names else str(c)

    def _sums(self, t: _Track) -> dict[int, float]:
        sums: dict[int, float] = {}
        for _, c, conf in t.votes:
            sums[c] = sums.get(c, 0.0) + conf
        return sums

    def _count(self, t: _Track, c: int) -> int:
        return sum(1 for _, k, _ in t.votes if k == c)

    def _voted(self, t: _Track) -> tuple[int, float]:
        sums = self._sums(t)
        if not sums:
            return (t.announced_class if t.announced_class is not None else -1), 0.0
        c = max(sums, key=lambda k: (sums[k], self._count(t, k)))
        return c, sums[c] / sum(sums.values())

    # ---------------------------------------------------------------- main step
    def update(self, detections: list[Detection]) -> TrackerOutput:
        """Feed one frame's run_pipeline output. Returns tracks, announcements, assignments."""
        self.frame += 1
        f = self.frame
        pred = [t.predicted(f) if self.predict_motion else t.box for t in self._tracks]
        pairs = sorted(((iou(pred[ti], d.box), ti, di) for ti in range(len(self._tracks))
                        for di, d in enumerate(detections)), reverse=True)
        used_t, used_d, assignments = set(), set(), {}
        for v, ti, di in pairs:
            if v < self.iou_threshold:
                break
            if ti in used_t or di in used_d:
                continue
            used_t.add(ti)
            used_d.add(di)
            self._observe(self._tracks[ti], detections[di], f)
            assignments[di] = self._tracks[ti].track_id
        if self.center_gate > 0:
            # second pass for what IoU could not pair (small, fast boxes before the track has a
            # speed): nearest centres, if closer than center_gate x the track's box size
            near = []
            for ti, t in enumerate(self._tracks):
                if ti in used_t:
                    continue
                pb = pred[ti]
                for di, d in enumerate(detections):
                    if di in used_d:
                        continue
                    dist = ((pb.x + pb.w / 2 - d.box.x - d.box.w / 2) ** 2 +
                            (pb.y + pb.h / 2 - d.box.y - d.box.h / 2) ** 2) ** 0.5
                    if dist <= self.center_gate * max(pb.w, pb.h, d.box.w, d.box.h):
                        near.append((dist, ti, di))
            for _, ti, di in sorted(near):
                if ti in used_t or di in used_d:
                    continue
                used_t.add(ti)
                used_d.add(di)
                self._observe(self._tracks[ti], detections[di], f)
                assignments[di] = self._tracks[ti].track_id
        for ti, t in enumerate(self._tracks):
            if ti not in used_t:
                t.missed += 1
        for di, d in enumerate(detections):
            if di not in used_d:
                t = _Track(track_id=self._next_id, box=d.box, first_frame=f)
                self._next_id += 1
                self._observe(t, d, f)
                self._tracks.append(t)
                assignments[di] = t.track_id
        dropped = [t for t in self._tracks if t.missed > self.max_missed]
        for t in dropped:
            if t.announced_class is not None:
                self.log.append(f"frame {f}: track {t.track_id} ({self._name(t.announced_class)}) lost")
        self._tracks = [t for t in self._tracks if t.missed <= self.max_missed]

        announcements = []
        for t in self._tracks:
            if t.missed:
                continue
            c, share = self._voted(t)
            if t.announced_class is None:
                if t.hits >= self.min_hits:
                    t.announced_class = c
                    msg = f"frame {f}: track {t.track_id}: {self._name(c)} (vote share {share:.2f})"
                    announcements.append(Announcement(t.track_id, c, f, "new", None, msg))
                    self.log.append(msg)
            elif c != t.announced_class:
                sums = self._sums(t)
                old = sums.get(t.announced_class, 0.0)
                clear = sums[c] >= self.switch_ratio * old and self._count(t, c) >= self.min_hits
                if clear:
                    prev = t.announced_class
                    t.announced_class = c
                    msg = (f"frame {f}: track {t.track_id} changed: {self._name(prev)} -> "
                           f"{self._name(c)} (votes {sums[c]:.2f} vs {old:.2f})")
                    announcements.append(Announcement(t.track_id, c, f, "changed", prev, msg))
                    self.log.append(msg)
                else:
                    self.log.append(f"frame {f}: track {t.track_id} vote leans to {self._name(c)} "
                                    f"({sums[c]:.2f} vs {old:.2f}), keeps {self._name(t.announced_class)}")
        return TrackerOutput(frame=f, tracks=self.tracks(), announcements=announcements,
                             assignments=assignments)

    def _observe(self, t: _Track, d: Detection, f: int) -> None:
        if t.hits and f > t.last_frame:
            k = f - t.last_frame
            o, n = t.box, d.box
            new = ((n.x + n.w / 2 - o.x - o.w / 2) / k, (n.y + n.h / 2 - o.y - o.h / 2) / k,
                   (n.w - o.w) / k, (n.h - o.h) / k)
            t.vel = tuple(0.5 * a + 0.5 * b for a, b in zip(t.vel, new)) if t.hits > 1 else new
        t.last_frame = f
        t.box = d.box
        t.hits += 1
        t.missed = 0
        t.votes.append((f, int(d.class_id), float(d.confidence)))
        while t.votes and t.votes[0][0] <= f - self.window:
            t.votes.popleft()

    def tracks(self) -> list[TrackState]:
        out = []
        for t in self._tracks:
            c, share = self._voted(t)
            out.append(TrackState(t.track_id, t.box, c, share, t.hits, t.missed, t.announced_class))
        return out

    def reset(self) -> None:
        self.__init__(self.iou_threshold, self.max_missed, self.window, self.min_hits,
                      self.switch_ratio, self.class_names, self.predict_motion, self.center_gate)


# ---------------------------------------------------------------- demo

def _demo_frames() -> list[list[Detection]]:
    """A short scripted drive: a speed limit 50 (class 2) that flickers to 30 (class 1) and
    is missed once, then a stop sign (14) appears next to it."""
    frames = []
    script50 = [(2, .55), (1, .52), (2, .61), None, (2, .70), (1, .51), (2, .80), (2, .86),
                (2, .90), (2, .93), (2, .95), (2, .97)]
    for i, obs in enumerate(script50):
        dets = []
        if obs is not None:
            s = 20 + 3 * i
            dets.append(Detection(Box(800 + 6 * i, 360 - 2 * i, s, s, 0.6), obs[0], obs[1]))
        if i >= 5:
            j = i - 5
            s = 24 + 4 * j
            dets.append(Detection(Box(400 - 8 * j, 350 - 2 * j, s, s, 0.7), 14, [.6, .7, .8, .9, .9, .95, .97][j]))
        frames.append(dets)
    return frames


def main(argv: list[str] | None = None) -> None:
    p = argparse.ArgumentParser(description="Tracker and voting across frames for the sign pipeline. "
                                "Use --demo for a short scripted example. Run from the repo root.")
    p.add_argument("--demo", action="store_true", help="run a short scripted drive and print announcements")
    p.add_argument("--iou", type=float, default=0.3)
    p.add_argument("--max-missed", type=int, default=5)
    p.add_argument("--window", type=int, default=11)
    p.add_argument("--min-hits", type=int, default=3)
    p.add_argument("--switch-ratio", type=float, default=2.0)
    args = p.parse_args(argv)
    if not args.demo:
        p.print_help()
        return
    import csv
    from pathlib import Path
    names = {}
    cm = Path("common/class_map.csv")
    if cm.exists():
        with open(cm, newline="", encoding="utf-8") as f:
            names = {int(r["gtsrb_id"]): r["name"] for r in csv.DictReader(f)}
    tr = Tracker(args.iou, args.max_missed, args.window, args.min_hits, args.switch_ratio, names)
    print("Scripted drive: speed limit 50 that flickers to 30 and is missed once; a stop sign joins at frame 5.\n")
    for dets in _demo_frames():
        out = tr.update(dets)
        seen = ", ".join(f"{names.get(d.class_id, d.class_id)} {d.confidence:.2f}" for d in dets) or "(nothing)"
        print(f"frame {out.frame:>2}  per-frame: {seen}")
        for a in out.announcements:
            print(f"          ANNOUNCE {a.message}")
    print("\nTracks at the end:")
    for t in tr.tracks():
        print(f"  track {t.track_id}: {names.get(t.class_id, t.class_id)} (vote share {t.vote_share:.2f}, "
              f"{t.hits} hits)")
    print("\nLog:")
    for line in tr.log:
        print("  " + line)


if __name__ == "__main__":
    main()
