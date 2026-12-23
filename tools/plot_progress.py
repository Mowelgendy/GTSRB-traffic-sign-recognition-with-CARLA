"""The main README figure: what each improvement changed (before and after).

    python -m tools.plot_progress      # writes report/figures/progress.png

Every number is copied from a result table; the source is named next to it.
"""
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

BEFORE, AFTER, INK, MUTED, GRID, SURFACE = "#eb6834", "#2a78d6", "#0b0b0b", "#52514e", "#e1e0d9", "#fcfcfb"
PAD = {"facecolor": SURFACE, "edgecolor": "none", "pad": 1}
# label, detail, before %, after %
BETTER_HIGH = [
    ("Signs found and read on real roads", "360 signs, GTSDB, lower detection threshold", 72.5, 93.1),       # m2_pipeline_eval.csv
    ("White rectangular plates found", "68 plates, CARLA validation, detector", 0.0, 100.0),                 # m2_carla_round1_breakdown.csv
    ("Signs named in Town04", "337 crops, town left out of the training", 53.4, 97.9),                       # classifier/README.md, held-out towns
    ("Signs named in Town05", "381 crops, town left out of the training", 43.6, 99.7),
]
BETTER_LOW = [
    ("Speed limit 90 announced as another sign", "82 crops, three unseen towns", 17.1, 0.0),                 # m1_unknown_eval.csv
    ("Speed limits 40 and 90 announced", "58 crops, Town05 left out", 44.8, 0.0),
]


def panel(ax, rows, title):
    for i, (label, detail, before, after) in enumerate(rows):
        y = -i * 1.0
        ax.text(0, y + 0.40, label, color=INK, fontsize=11, fontweight="bold", va="bottom", bbox=PAD)
        ax.text(0, y + 0.27, detail, color=MUTED, fontsize=9, va="center", bbox=PAD)
        for value, dy, color in ((before, 0.08, BEFORE), (after, -0.14, AFTER)):
            ax.barh(y + dy, value, height=0.18, color=color, zorder=3)
            ax.text(value + 1.2, y + dy, f"{value:.1f}%".replace(".0%", "%"), color=INK, fontsize=10, va="center")
    ax.set_xlim(0, 114)
    ax.set_ylim(-len(rows) + 0.65, 0.68)
    ax.set_yticks([])
    ax.set_xticks([0, 25, 50, 75, 100], ["0", "25%", "50%", "75%", "100%"], color=MUTED, fontsize=9)
    ax.tick_params(length=0)
    ax.grid(axis="x", color=GRID, lw=0.8, zorder=0)
    ax.set_axisbelow(True)
    for s in ax.spines.values():
        s.set_visible(False)
    ax.set_title(title, loc="left", fontsize=12.5, color=INK, pad=14)


def main() -> None:
    fig = plt.figure(figsize=(12.6, 5.6), facecolor=SURFACE)
    unit = 0.175                                   # same bar thickness in both panels
    left = fig.add_axes([0.03, 0.17, 0.45, unit * len(BETTER_HIGH)], facecolor=SURFACE)
    right = fig.add_axes([0.53, 0.17 + unit * 2, 0.45, unit * len(BETTER_LOW)], facecolor=SURFACE)
    panel(left, BETTER_HIGH, "Higher is better")
    panel(right, BETTER_LOW, "Lower is better: wrong announcements")
    handles = [plt.Rectangle((0, 0), 1, 1, color=c) for c in (BEFORE, AFTER)]
    fig.legend(handles, ["before the improvement", "after the improvement"], loc="lower center", ncol=2, frameon=False,
               fontsize=10.5, labelcolor=INK, bbox_to_anchor=(0.5, 0.015))
    out = Path("report/figures/progress.png")
    fig.savefig(out, dpi=150, facecolor=SURFACE)
    print("wrote", out)


if __name__ == "__main__":
    main()
