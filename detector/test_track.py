"""Unit tests for detector/track.py (issue M2-08).

    python -m detector.test_track          # plain Python, no pytest needed
    python -m pytest detector/test_track.py   # also works if pytest is installed
"""
from __future__ import annotations

import sys

from common.interface import Box, Detection
from detector.track import Tracker, iou


def det(x, y, s, cls, conf, score=0.8):
    return Detection(Box(x, y, s, s, score), cls, conf)


def run(tracker, frames):
    return [tracker.update(f) for f in frames]


def test_iou():
    assert iou(Box(0, 0, 10, 10, 1), Box(0, 0, 10, 10, 1)) == 1.0
    assert iou(Box(0, 0, 10, 10, 1), Box(20, 20, 10, 10, 1)) == 0.0
    assert abs(iou(Box(0, 0, 10, 10, 1), Box(5, 0, 10, 10, 1)) - 50 / 150) < 1e-9


def test_announced_once_after_min_hits():
    tr = Tracker(min_hits=3)
    outs = run(tr, [[det(100 + i, 100, 30, 14, 0.9)] for i in range(10)])
    anns = [a for o in outs for a in o.announcements]
    assert len(anns) == 1 and anns[0].class_id == 14 and anns[0].kind == "new"
    assert anns[0].frame == 2          # third frame (0-based)
    assert len(tr.tracks()) == 1


def test_flicker_is_voted_away():
    # 50 (class 2) with single-frame flickers to 30 (class 1): announce 50, never switch
    seq = [2, 1, 2, 2, 1, 2, 2, 1, 2, 2]
    tr = Tracker(window=7, min_hits=3)
    outs = run(tr, [[det(200 + 2 * i, 100, 30, c, 0.6)] for i, c in enumerate(seq)])
    anns = [a for o in outs for a in o.announcements]
    assert [a.class_id for a in anns] == [2], anns
    assert all(t.class_id == 2 for t in outs[-1].tracks)


def test_flicker_first_frame_does_not_decide():
    # the very first frame is wrong but the vote at announcement time is right
    tr = Tracker(window=7, min_hits=3)
    outs = run(tr, [[det(300, 100, 30, c, conf)] for c, conf in [(1, 0.55), (2, 0.7), (2, 0.8)]])
    anns = [a for o in outs for a in o.announcements]
    assert len(anns) == 1 and anns[0].class_id == 2


def test_missed_frame_keeps_track():
    frames = [[det(400, 100, 30, 13, 0.9)], [det(402, 100, 30, 13, 0.9)], [],
              [det(406, 100, 30, 13, 0.9)], [det(408, 100, 30, 13, 0.9)]]
    tr = Tracker(max_missed=2, min_hits=3)
    outs = run(tr, frames)
    ids = {tid for o in outs for tid in o.assignments.values()}
    assert ids == {1}, ids                   # same track before and after the gap
    anns = [a for o in outs for a in o.announcements]
    assert len(anns) == 1 and anns[0].frame == 3


def test_fast_sign_with_gap_keeps_one_track():
    # a sign near the edge that moves and grows fast, missed for one frame: still one track
    frames = []
    for i in range(10):
        s = 20 + 4 * i
        frames.append([] if i == 4 else [det(800 + 12 * i, 360 - 3 * i, s, 2, 0.8)])
    tr = Tracker(min_hits=3)
    outs = run(tr, frames)
    assert {tid for o in outs for tid in o.assignments.values()} == {1}
    assert len([a for o in outs for a in o.announcements]) == 1


def test_track_dropped_after_max_missed():
    tr = Tracker(max_missed=2, min_hits=1)
    run(tr, [[det(10, 10, 30, 5, 0.9)], [], [], []])
    assert tr.tracks() == []
    out = tr.update([det(10, 10, 30, 5, 0.9)])
    assert out.assignments[0] == 2           # a new track, the old one is gone
    assert len(out.announcements) == 1


def test_two_signs_two_tracks():
    frames = [[det(100 + 3 * i, 100, 30, 14, 0.9), det(600 - 3 * i, 120, 30, 13, 0.8)] for i in range(5)]
    tr = Tracker(min_hits=3)
    outs = run(tr, frames)
    anns = sorted((a.class_id for o in outs for a in o.announcements))
    assert anns == [13, 14]
    assert len(tr.tracks()) == 2
    assert len({tid for o in outs for tid in o.assignments.values()}) == 2


def test_stacked_signs_stay_apart():
    # two signs on one pole, one above the other (common in GTSDB): two tracks, no swap
    frames = [[det(700 + 2 * i, 300, 30 + i, 12, 0.9), det(700 + 2 * i, 332 + i, 30 + i, 4, 0.9)]
              for i in range(8)]
    tr = Tracker(min_hits=3)
    outs = run(tr, frames)
    assert sorted(a.class_id for o in outs for a in o.announcements) == [4, 12]
    for o in outs:
        assert o.assignments == {0: 1, 1: 2}, o.assignments


def test_class_flip_reannounced_only_when_clear():
    # announced as 1, then the classifier settles on 2 (the sign came closer)
    seq = [(1, 0.6)] * 3 + [(2, 0.9)] * 8
    tr = Tracker(window=5, min_hits=3, switch_ratio=2.0)
    outs = run(tr, [[det(500 + i, 100, 30 + i, c, p)] for i, (c, p) in enumerate(seq)])
    anns = [a for o in outs for a in o.announcements]
    assert [(a.kind, a.class_id) for a in anns] == [("new", 1), ("changed", 2)], anns
    assert anns[1].previous_class == 1
    # not on the first frame of class 2, only once it wins clearly
    assert anns[1].frame > 3
    assert any("leans to" in line for line in tr.log)


def test_no_flip_when_close():
    # alternating 1 and 2 with equal weight: announced once, never switched
    seq = [1, 1, 1, 2, 1, 2, 1, 2, 1, 2]
    tr = Tracker(window=7, min_hits=3, switch_ratio=2.0)
    outs = run(tr, [[det(50, 50, 30, c, 0.7)] for c in seq])
    anns = [a for o in outs for a in o.announcements]
    assert len(anns) == 1 and anns[0].class_id == 1


def test_empty_frames():
    tr = Tracker()
    out = tr.update([])
    assert out.tracks == [] and out.announcements == [] and out.assignments == {}


TESTS = [v for k, v in sorted(globals().items()) if k.startswith("test_")]


def main() -> int:
    failed = 0
    for t in TESTS:
        try:
            t()
            print(f"PASS {t.__name__}")
        except AssertionError as e:
            failed += 1
            print(f"FAIL {t.__name__}: {e}")
    print(f"\n{len(TESTS) - failed}/{len(TESTS)} tests passed")
    return 1 if failed else 0


if __name__ == "__main__":
    if "--help" in sys.argv or "-h" in sys.argv:
        print(__doc__)
        sys.exit(0)
    sys.exit(main())
