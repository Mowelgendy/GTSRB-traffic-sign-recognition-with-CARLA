"""Two figures of the report chapter report/chapters/m3_carla.md (M3-10).

    python -m carla_sim.report_figures

Needs no CARLA server and no models, only the files on this computer:

- report/figures/m3_signs.png       signs of CARLA, cut from data/carla_full and data/carla_extra
- report/figures/m3_demo_frame.png  one frame of data/videos/m3_demo_final.mp4 (M3-09)

A figure whose input is missing is skipped with a message.
"""
import argparse
from pathlib import Path

import cv2
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

FIGURES = Path("report/figures")
VIDEO = Path("data/videos/m3_demo_final.mp4")
DEMO_SECOND = 57.5      # Town15, clear day, 0:37 of the drive

# (caption, dataset, image, box x, y, w, h). The boxes are the labels in boxes.csv.
ROWS = [
    ("Nearly the same\ndesign as GTSRB", [
        ("Speed limit 30\nTown04", "carla_extra", "images/extra_train/Town04_cloudy_s5001_00030.png", (939, 286, 74, 71)),
        ("Speed limit 60\nTown02", "carla_extra", "images/extra_val/Town02_clear_s6000_00034.png", (841, 278, 68, 66)),
        ("Stop\nTown07", "carla_full", "images/train/Town07_cloudy_s1031_00026.png", (1029, 226, 107, 103)),
        ("Yield\nTown07", "carla_full", "images/val/Town07_cloudy_s2021_00015.png", (1129, 238, 91, 79)),
    ]),
    ("GTSRB class,\nbut a US design", [
        ("Speed limit 30\nTown06", "carla_full", "images/train/Town06_clear_s1020_00007.png", (990, 214, 83, 95)),
        ("Speed limit 50\nTown15", "carla_full", "images/test/Town15_clear_s3000_00008.png", (1074, 219, 74, 88)),
        ("Speed limit 60\nTown05", "carla_extra", "images/extra_train/Town05_cloudy_s5011_00058.png", (895, 233, 74, 96)),
    ]),
    ("No GTSRB class", [
        ("Speed limit 40\nTown05", "carla_extra", "images/extra_train/Town05_clear_s5010_00005.png", (1004, 255, 71, 85)),
        ("Speed limit 90\nTown02", "carla_extra", "images/extra_val/Town02_clear_s6000_00005.png", (811, 292, 58, 57)),
        ("Speed limit 90\nTown06", "carla_extra", "images/extra_train/Town06_clear_s5020_00049.png", (1172, 231, 65, 78)),
        ("Plate without a type\nTown06", "carla_full", "images/train/Town06_clear_s1020_00006.png", (1142, 252, 128, 40)),
    ]),
]


def cut(dataset, image, box):
    """A square around the label box, with a margin of 15%."""
    picture = cv2.imread(str(Path("data") / dataset / image))
    if picture is None:
        return None
    x, y, w, h = box
    half = int(max(w, h) * 0.65)
    border = 2 * half
    picture = cv2.copyMakeBorder(picture, border, border, border, border, cv2.BORDER_REPLICATE)
    cx, cy = x + w // 2 + border, y + h // 2 + border
    return cv2.cvtColor(picture[cy - half:cy + half, cx - half:cx + half], cv2.COLOR_BGR2RGB)


def signs_figure():
    figure, axes = plt.subplots(3, 5, figsize=(9.6, 7.4), gridspec_kw={"width_ratios": [1.15, 1, 1, 1, 1]})
    for ax in axes.flat:
        ax.axis("off")
    for row, (title, signs) in zip(axes, ROWS):
        row[0].text(0, 0.5, title, fontsize=12, fontweight="bold", va="center", transform=row[0].transAxes)
        for ax, (caption, dataset, image, box) in zip(row[1:], signs):
            crop = cut(dataset, image, box)
            if crop is None:
                print(f"skipped m3_signs.png: data/{dataset}/{image} is missing")
                plt.close(figure)
                return
            ax.imshow(crop, interpolation="bicubic")
            ax.set_title(caption, fontsize=10.5, y=-0.31)
    figure.subplots_adjust(left=0.02, right=0.99, top=0.99, bottom=0.08, wspace=0.08, hspace=0.36)
    figure.savefig(FIGURES / "m3_signs.png", dpi=130)
    plt.close(figure)
    print("saved", FIGURES / "m3_signs.png")


def demo_figure():
    video = cv2.VideoCapture(str(VIDEO))
    video.set(cv2.CAP_PROP_POS_MSEC, DEMO_SECOND * 1000)
    ok, frame = video.read()
    video.release()
    if not ok:
        print(f"skipped m3_demo_frame.png: {VIDEO} is missing")
        return
    frame = cv2.resize(frame, (1280, 720), interpolation=cv2.INTER_AREA)
    cv2.imwrite(str(FIGURES / "m3_demo_frame.png"), frame)
    print("saved", FIGURES / "m3_demo_frame.png")


if __name__ == "__main__":
    argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter).parse_args()
    signs_figure()
    demo_figure()
