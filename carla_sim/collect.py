"""Drive a car in CARLA and save labeled camera frames (issue M3-03).

Start the CARLA server first, then run from the repository root:

    python -m carla_sim.collect --map Town04 --frames 120 --split train --seed 42
    python -m carla_sim.collect --map Town05 --frames 40 --split test --seed 44

One call is one driving run, called <map>_<weather>_s<seed>. If a run was stopped early,
the same command continues it until it has --frames frames. Nothing is ever deleted.

Output under --out (never committed):

    images/<split>/*.png    RGB frames, 1280 x 720
    labels/<split>/*.txt    YOLO labels, one line per sign: 0 cx cy w h (0..1)
    crops/<gtsrb_id>/*.png  sign crops with the shared 10% margin
    frames.csv, crops_index.csv, crops_extra.csv, data_carla.yaml, README.md

How a sign is labeled: every sign actor that has a plate (a traffic-sign box of the map, see
inspect_signs.py) and lies 5 to 60 m ahead is projected into the image. It is kept if it faces
the camera, is at least 16 pixels wide, lies inside the frame and is visible in the segmentation
image.

Assumptions:
- Signs without a GTSRB class (speed limits 40 and 90) get a detector label but no crop.
- The car drives on autopilot, but it is put down before one sign after the other, so that
  most frames show a sign and every sign type gets its turn. It ignores traffic lights.
- Only a few frames without a sign are kept (--max-empty).
- A sign that is cut by the frame edge is kept if at least 75% of its box is inside.

Options added for the full dataset (M3-04). They are all off by default, so that a plain run
gives the same frames as commit dd1b54e, which made the 200-frame sample:
--balance (each type AND shape gets its own turn, random first type), --headlights,
--high-beams, --exposure (brighter camera, for night) and --label-untyped (signs of the map
without a CARLA type get a detector label but no crop).

Options added for the supplementary set (M3-11), also off by default:
--min-width (label signs from this width in pixels; boxes under 12 px are marked too_small),
--far (start 50 to 75 m before a sign instead of 22 to 45 m), --far-every (with --far: of each sign type
only every K-th sign starts far, the others start 32 to 38 m before the sign, for near and medium frames), --all-types (drive to every typed
sign and crop every typed sign, also those without a GTSRB class: crops/not_in_gtsrb/),
--mph-plates (Town12/13: the speed limit type id does not match the plate, so speed limits get
no class and the printed number is written instead), --large-map (Town11/12/13 are loaded piece by
piece around the car: at every new place the car waits, without physics, until the ground is loaded)
and --boxes-csv (boxes.csv: one row per box).
"""
from __future__ import annotations

import argparse
import csv
import faulthandler
import itertools
import math
import os
import queue
import random
import sys
import time
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

from carla_sim.inspect_signs import CLASS_MAP_PATH, FRONT_YAW, find_signs, match_plates
from carla_sim.test_connection import FIXED_DELTA, connect, load_map
from common.interface import Box
from common.utils import crop_with_margin

REPO_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_OUT = Path(os.environ.get("DATA_ROOT", REPO_ROOT / "data")) / "carla"

FRAME_COLUMNS = ["image", "run_id", "map", "weather", "split"]
CROP_COLUMNS = ["crop_path", "image", "class_id", "distance_m", "weather", "box_x", "box_y", "box_w", "box_h"]
EXTRA_COLUMNS = ["crop_path", "type_id", "shape", "visible_fraction"]

WIDTH, HEIGHT, FOV = 1280, 720, 90.0
FOCAL = WIDTH / (2.0 * math.tan(math.radians(FOV / 2.0)))
CAMERA_X, CAMERA_Z = 2.0, 1.5     # metres: front of the car, windscreen height
SAVE_EVERY = 10                   # ticks between two frames
MIN_AHEAD, MAX_AHEAD = 5.0, 60.0  # metres in front of the camera
MIN_WIDTH = 16                    # pixels
TOO_SMALL = 12                    # pixels: boxes narrower than this are marked too_small in boxes.csv
# Town12 and Town13 use US mph plates named by the km/h value: type id -> number printed on the plate
MPH_PRINTED = {"traffic.speed_limit.30": 20, "traffic.speed_limit.50": 30, "traffic.speed_limit.60": 60,
               "traffic.speed_limit.90": 55, "traffic.speed_limit.120": 75}
BOX_COLUMNS = ["image", "split", "weather", "map", "type_id", "class_id", "in_gtsrb", "shape", "printed_number",
               "distance_m", "distance_bin", "box_x", "box_y", "box_w", "box_h", "too_small", "visible_fraction",
               "crop_path"]
DISTANCE_BINS = [(0, 5, "under 5 m"), (5, 10, "5-10 m"), (10, 20, "10-20 m"), (20, 30, "20-30 m"),
                 (30, 1e9, "over 30 m")]
SPLITS = ["train", "val", "test", "extra_train", "extra_val", "extra_test"]
MIN_INSIDE = 0.75                 # part of the box that must be inside the frame
MIN_VISIBLE = 0.30                # part of the box covered by traffic-sign pixels (a full triangle has 0.5)
MIN_FACING = 0.20                 # cosine between the plate's front and the direction to the camera
UNTYPED = "traffic.untyped"       # written in the summary only: such signs get no crop
SAME_PLACE = 0.5                  # metres: two equal signs closer than this are one sign placed twice
MIN_MOVED = 1.0                   # metres between two saved frames, so a waiting car adds no copies
EGO_SPEED = 30.0                  # km/h
SETTLE_TICKS = 10                 # ticks without saving after the car was put somewhere else
MAX_LEG_TICKS = 400               # 20 simulated seconds per sign
LARGE_MAP_WAIT_TICKS = 600        # --large-map: wait at most 30 s (real time) for the road at a new place
LARGE_MAP_MIN_TICKS = 40          # and at least 2 s, so that signs and roads around it are loaded too
TICKS_PER_FRAME_LIMIT = 300       # gives up if it needs more ticks than this per wanted frame


def weather_presets(carla) -> dict:
    """The short names written in the CSVs, and the CARLA weather behind them."""
    fog = carla.WeatherParameters(cloudiness=60.0, sun_altitude_angle=45.0, fog_density=60.0, fog_distance=10.0)
    return {"clear": carla.WeatherParameters.ClearNoon, "cloudy": carla.WeatherParameters.CloudyNoon,
            "rain": carla.WeatherParameters.HardRainNoon, "fog": fog,
            "dusk": carla.WeatherParameters.ClearSunset, "night": carla.WeatherParameters.ClearNight}


def parse_args() -> argparse.Namespace:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--map", default="Town04", help="map to drive in (default: Town04)")
    ap.add_argument("--frames", type=int, default=200, help="frames in this run (default: 200)")
    ap.add_argument("--weather", choices=["clear", "cloudy", "rain", "fog", "dusk", "night"], default="clear")
    ap.add_argument("--out", type=Path, default=DEFAULT_OUT, help="output folder (default: data/carla)")
    ap.add_argument("--seed", type=int, default=42, help="use another seed for every run (default: 42)")
    ap.add_argument("--split", choices=SPLITS, default="train",
                    help="split of the whole run (default: train)")
    ap.add_argument("--traffic", type=int, default=20, help="other cars on the road (default: 20)")
    ap.add_argument("--max-empty", type=float, default=0.10,
                    help="largest share of frames without a sign (default: 0.10)")
    new = ap.add_argument_group("options for the full dataset, off by default")
    new.add_argument("--balance", action="store_true",
                     help="give every sign type and shape its own turn, starting with a random one")
    new.add_argument("--headlights", action="store_true", help="switch the car lights on (for dusk and night)")
    new.add_argument("--high-beams", action="store_true", help="high beams on the recording car")
    new.add_argument("--exposure", type=float, default=None, metavar="EV",
                     help="exposure compensation of the RGB camera, for example 2 makes it 4 times brighter")
    new.add_argument("--label-untyped", action="store_true",
                     help="label signs of the map that have no CARLA type, for the detector only")
    extra = ap.add_argument_group("options for the supplementary set (M3-11), off by default")
    extra.add_argument("--min-width", type=int, default=MIN_WIDTH,
                       help=f"label signs from this width in pixels (default: {MIN_WIDTH})")
    extra.add_argument("--far", action="store_true", help="start 50 to 75 m before a sign, for far signs")
    extra.add_argument("--far-every", type=int, default=0, metavar="K",
                       help="with --far: per sign type only every K-th sign starts far, the others start "
                            "32 to 38 m before it")
    extra.add_argument("--all-types", action="store_true",
                       help="drive to and crop every typed sign, also those without a GTSRB class")
    extra.add_argument("--mph-plates", action="store_true",
                       help="Town12/13: speed limits get no class, the printed number is written instead")
    extra.add_argument("--large-map", action="store_true",
                       help="Town11/12/13: wait at every new place until CARLA has loaded the ground (use --traffic 0)")
    extra.add_argument("--boxes-csv", action="store_true", help="write boxes.csv, one row per labeled box")
    ap.add_argument("--host", default="localhost", help="server address (default: localhost)")
    ap.add_argument("--port", type=int, default=2000, help="server port (default: 2000)")
    ap.add_argument("--timeout", type=float, default=240.0,
                    help="longest wait in seconds for the server, and for the map to load (default: 240)")
    args = ap.parse_args()
    if args.frames < 1:
        ap.error("--frames must be at least 1")
    return args


# ---------------------------------------------------------------- geometry
def direction(yaw_degrees: float) -> np.ndarray:
    return np.array([math.cos(math.radians(yaw_degrees)), math.sin(math.radians(yaw_degrees))])


class Sign:
    """A sign with a plate: what it is, where it is and which way it faces."""

    def __init__(self, carla, actor, box, class_ids: dict[str, int], mph: bool = False):
        """actor None: a sign of the map without a CARLA type. Its front is not known.

        mph: the speed limit type id does not match the plate (Town12/13), so no class.
        """
        self.type_id = actor.type_id if actor is not None else UNTYPED
        self.class_id = class_ids.get(self.type_id)  # None: no GTSRB class
        self.printed = ""
        if self.type_id.startswith("traffic.speed_limit."):
            self.printed = MPH_PRINTED.get(self.type_id, "") if mph else int(self.type_id.split(".")[-1])
            if mph:
                self.class_id = None
        self.center = np.array([box.location.x, box.location.y, box.location.z])
        self.corners = np.array([[v.x, v.y, v.z] for v in box.get_world_vertices(carla.Transform())])
        e = box.extent
        self.two_sided = actor is None
        self.front = direction(actor.get_transform().rotation.yaw + FRONT_YAW if actor else box.rotation.yaw)
        if min(e.x, e.y) < 0.5 * max(e.x, e.y):  # a thin box shows the exact angle of the plate
            normal = direction(box.rotation.yaw + (0.0 if e.x < e.y else 90.0))
            self.front = normal if normal @ self.front >= 0 else -normal
        self.shape = self._shape(e.z / max(e.x, e.y, 1e-6))

    def _shape(self, height_to_width: float) -> str:
        if self.type_id == "traffic.stop":
            return "octagon"
        if self.type_id == "traffic.yield":
            return "triangle"
        if self.type_id == UNTYPED:
            return "unknown"
        return "rectangle" if height_to_width > 1.12 else "round"


def without_doubles(signs: list[Sign]) -> list[Sign]:
    """Town04 has signs that were placed twice on the same spot. Keep one, or they get two labels."""
    kept: list[Sign] = []
    for sign in signs:
        if not any(sign.type_id == k.type_id and np.linalg.norm(sign.center - k.center) < SAME_PLACE for k in kept):
            kept.append(sign)
    return kept


def untyped_signs(carla, actors: list, plates: dict, boxes: list, class_ids: dict) -> list[Sign]:
    """Traffic-sign boxes of the map that belong to no typed sign actor (traffic.unknown counts as untyped)."""
    typed = [plates[a.id][0] for a in actors if a.id in plates and a.type_id != "traffic.unknown"]
    taken = np.array([[b.location.x, b.location.y, b.location.z] for b in typed]).reshape(-1, 3)
    found = []
    for box in boxes:
        center = np.array([box.location.x, box.location.y, box.location.z])
        if len(taken) == 0 or np.linalg.norm(taken - center, axis=1).min() >= SAME_PLACE:
            found.append(Sign(carla, None, box, class_ids))
    return found


def project(points: np.ndarray, world_to_camera: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """World points (N, 3) -> pixels (N, 2) and the distance ahead (N,). CARLA: x ahead, y right, z up."""
    cam = (world_to_camera @ np.c_[points, np.ones(len(points))].T).T
    ahead = cam[:, 0]
    safe = np.where(ahead > 0.1, ahead, np.nan)
    return np.c_[WIDTH / 2 + FOCAL * cam[:, 1] / safe, HEIGHT / 2 - FOCAL * cam[:, 2] / safe], ahead


def label_sign(sign: Sign, world_to_camera: np.ndarray, camera_xyz: np.ndarray, sign_mask: np.ndarray,
               min_width: int = MIN_WIDTH):
    """Returns (Box, distance in metres, visible part) or None if the sign must not be labeled."""
    _, ahead = project(sign.center[None], world_to_camera)
    if not MIN_AHEAD <= ahead[0] <= MAX_AHEAD:
        return None
    to_camera = camera_xyz - sign.center
    facing = sign.front @ to_camera[:2]
    if sign.two_sided:  # front unknown: either side may be the front
        facing = abs(facing)
    if facing < MIN_FACING * np.linalg.norm(to_camera[:2]):
        return None
    pixels, _ = project(sign.corners, world_to_camera)
    if np.isnan(pixels).any():
        return None
    (left, top), (right, bottom) = pixels.min(axis=0), pixels.max(axis=0)
    x0, y0 = max(0, round(left)), max(0, round(top))
    x1, y1 = min(WIDTH, round(right)), min(HEIGHT, round(bottom))
    if x1 - x0 < min_width or y1 <= y0:
        return None
    if (x1 - x0) * (y1 - y0) < MIN_INSIDE * (right - left) * (bottom - top):
        return None
    visible = float(sign_mask[y0:y1, x0:x1].mean())
    if visible < MIN_VISIBLE:
        return None
    return Box(x=x0, y=y0, w=x1 - x0, h=y1 - y0, score=1.0), float(np.linalg.norm(to_camera)), visible


# ---------------------------------------------------------------- files
def read_csv(path: Path) -> list[dict]:
    if not path.exists():
        return []
    with open(path, newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def append_rows(path: Path, columns: list[str], rows: list[dict]) -> None:
    is_new = not path.exists()
    with open(path, "a", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=columns, lineterminator="\n")
        if is_new:
            writer.writeheader()
        writer.writerows(rows)


def write_png(path: Path, rgb: np.ndarray) -> None:
    import cv2

    path.parent.mkdir(parents=True, exist_ok=True)
    if not cv2.imwrite(str(path), cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)):
        raise OSError(f"could not write {path}")


class Writer:
    """Writes one frame with everything that belongs to it."""

    def __init__(self, args: argparse.Namespace):
        self.args, self.out = args, args.out
        self.run_id = f"{args.map}_{args.weather}_s{args.seed}"
        earlier = [r for r in read_csv(self.out / "frames.csv") if r["run_id"] == self.run_id]
        if any(r["split"] != args.split for r in earlier):
            sys.exit(f"Run {self.run_id} is already in split '{earlier[0]['split']}'. Use another --seed.")
        self.saved = len(earlier)
        self.empty = sum(1 for r in earlier if not self._label_path(r["image"]).read_text().strip())
        self.counts: Counter = Counter()

    def _label_path(self, image: str) -> Path:
        return (self.out / image.replace("images/", "labels/", 1)).with_suffix(".txt")

    def _box_row(self, image: str, sign: Sign, box, distance: float, visible: float, crop_path: str) -> dict:
        return {"image": image, "split": self.args.split, "weather": self.args.weather, "map": self.args.map,
                "type_id": sign.type_id, "class_id": "" if sign.class_id is None else sign.class_id,
                "in_gtsrb": int(sign.class_id is not None), "shape": sign.shape, "printed_number": sign.printed,
                "distance_m": f"{distance:.1f}",
                "distance_bin": next(n for lo, hi, n in DISTANCE_BINS if lo <= distance < hi),
                "box_x": box.x, "box_y": box.y, "box_w": box.w, "box_h": box.h,
                "too_small": int(box.w < TOO_SMALL), "visible_fraction": f"{visible:.2f}", "crop_path": crop_path}

    def wants_empty(self) -> bool:
        return self.empty < int(self.args.max_empty * self.args.frames)

    def save(self, rgb: np.ndarray, labels: list) -> None:
        """labels: list of (Sign, Box, distance, visible part)."""
        stem = f"{self.run_id}_{self.saved:05d}"
        image = f"images/{self.args.split}/{stem}.png"
        write_png(self.out / image, rgb)

        lines, crops, extra, boxes = [], [], [], []
        for number, (sign, box, distance, visible) in enumerate(labels):
            lines.append(f"0 {(box.x + box.w / 2) / WIDTH:.6f} {(box.y + box.h / 2) / HEIGHT:.6f} "
                         f"{box.w / WIDTH:.6f} {box.h / HEIGHT:.6f}\n")
            self.counts[sign.type_id] += 1
            crop_path = ""
            if sign.class_id is None:
                if self.args.all_types and sign.type_id != UNTYPED:
                    crop_path = f"crops/not_in_gtsrb/{stem}_{number}.png"
                    write_png(self.out / crop_path, crop_with_margin(rgb, box))
                if self.args.boxes_csv:
                    boxes.append(self._box_row(image, sign, box, distance, visible, crop_path))
                continue
            crop_path = f"crops/{sign.class_id}/{stem}_{number}.png"
            write_png(self.out / crop_path, crop_with_margin(rgb, box))
            if self.args.boxes_csv:
                boxes.append(self._box_row(image, sign, box, distance, visible, crop_path))
            crops.append({"crop_path": crop_path, "image": image, "class_id": sign.class_id,
                          "distance_m": f"{distance:.1f}", "weather": self.args.weather,
                          "box_x": box.x, "box_y": box.y, "box_w": box.w, "box_h": box.h})
            extra.append({"crop_path": crop_path, "type_id": sign.type_id, "shape": sign.shape,
                          "visible_fraction": f"{visible:.2f}"})
        label_path = self._label_path(image)
        label_path.parent.mkdir(parents=True, exist_ok=True)
        label_path.write_text("".join(lines), newline="\n")
        append_rows(self.out / "crops_index.csv", CROP_COLUMNS, crops)
        append_rows(self.out / "crops_extra.csv", EXTRA_COLUMNS, extra)
        if self.args.boxes_csv:
            append_rows(self.out / "boxes.csv", BOX_COLUMNS, boxes)
        # Last, so that a frame listed here is always complete.
        append_rows(self.out / "frames.csv", FRAME_COLUMNS,
                    [{"image": image, "run_id": self.run_id, "map": self.args.map,
                      "weather": self.args.weather, "split": self.args.split}])
        self.saved += 1
        self.empty += not labels


DATASET_README = """# CARLA traffic sign dataset

Collected with `carla_sim/collect.py` in CARLA 0.9.16 (simulated images, automatic labels).
Unzip it into `data/`, so that this file is `data/carla/README.md` in the repository.

| Path | Content |
|---|---|
| `images/<split>/*.png` | RGB frames, 1280 x 720, camera at the front of the car, 90 degree field of view |
| `labels/<split>/*.txt` | YOLO labels, same name as the image. One line per sign: `0 cx cy w h`, divided by image width and height. Empty file: no sign |
| `crops/<gtsrb_id>/*.png` | Sign crops with 10% margin. The folder name is the GTSRB class id |
| `frames.csv` | `image,run_id,map,weather,split` |
| `crops_index.csv` | `crop_path,image,class_id,distance_m,weather,box_x,box_y,box_w,box_h`. Box in pixels, without margin, origin top-left |
| `crops_extra.csv` | `crop_path,type_id,shape,visible_fraction`. `shape` is round, rectangle, octagon or triangle |
| `data_carla.yaml` | For YOLO training: `data=data/carla/data_carla.yaml` |

All paths in the CSV files start from this folder.

Good to know:

- The detector has one class, `sign` (id 0). Speed limits 40 and 90 are labeled for the detector but have no crop, because GTSRB has no such class.
- `shape` = rectangle marks US speed limit signs (white rectangle with the text SPEED LIMIT). They carry the same class id as the round German-style ones. Stop and yield are US signs too.
- A sign is labeled if it is 5 to 60 m ahead, faces the camera, is at least 16 pixels wide and is not hidden. Smaller signs and backs of signs are visible in some frames without a label.
- Splits are made by driving run (`run_id`), never by frame. Train only on `train`.
- `crops/` holds the crops of all splits. The split of a crop is in its `image` path in `crops_index.csv`, for example `images/train/...`.
"""


def write_dataset_files(out: Path) -> None:
    (out / "README.md").write_text(DATASET_README, encoding="utf-8", newline="\n")
    splits = {row["split"] for row in read_csv(out / "frames.csv")}
    lines = ["# No 'path' on purpose: YOLO then starts from the folder of this file.\n"]
    for key in ("train", "val", "test"):  # the supplementary set uses extra_train, extra_val, extra_test
        name = key if key in splits else f"extra_{key}" if f"extra_{key}" in splits else None
        if name:
            lines.append(f"{key}: images/{name}\n")
    (out / "data_carla.yaml").write_text("".join(lines) + "names:\n  0: sign\n", encoding="utf-8", newline="\n")


# ---------------------------------------------------------------- driving
def load_class_ids() -> dict[str, int]:
    """CARLA type id -> GTSRB id, from common/class_map.csv."""
    return {r["carla_blueprint"]: int(r["gtsrb_id"]) for r in read_csv(CLASS_MAP_PATH) if r["carla_blueprint"]}


def sign_order(signs: list[Sign], rng: random.Random, balance: bool = False, all_types: bool = False):
    """Endless order of signs to drive to: each GTSRB type in turn, then one sign of another type."""
    groups = defaultdict(list)
    for sign in signs:
        groups[(sign.type_id, sign.shape) if balance else sign.type_id].append(sign)
    for group in groups.values():
        rng.shuffle(group)
    wanted = [itertools.cycle(g) for _, g in sorted(groups.items()) if g[0].class_id is not None or all_types]
    if balance:  # with --balance: the few US rectangles get as many turns as the round signs
        rng.shuffle(wanted)
    others = itertools.cycle([s for s in signs if s.class_id is None and not all_types] or [None])
    while True:
        for group in wanted:
            yield next(group)
        other = next(others)
        if other is not None:
            yield other


def start_before(carla, world_map, sign: Sign, rng: random.Random, far: bool = False, near: bool = False):
    """A place on the road 20 to 45 m (with far: 22 to 75 m, with near: 22 to 38 m) before the sign, driving
    towards it, or None."""
    side = np.array([-sign.front[1], sign.front[0]])
    if far:
        backs = (rng.uniform(55.0, 75.0), 50.0, 40.0, 30.0, 22.0)
    elif near:
        backs = (rng.uniform(32.0, 38.0), 30.0, 25.0, 22.0)  # small plates are readable from about 30 m
    else:
        backs = (rng.uniform(30.0, 45.0), 28.0, 22.0)
    for back in backs:
        for offset in (0.0, 4.0, -4.0, 8.0, -8.0):
            x, y = sign.center[:2] + sign.front * back + side * offset
            waypoint = world_map.get_waypoint(carla.Location(x=float(x), y=float(y), z=float(sign.center[2] - 2.0)))
            if waypoint is None or waypoint.is_junction:
                continue
            spot = waypoint.transform
            ahead = direction(spot.rotation.yaw)
            to_sign = sign.center[:2] - np.array([spot.location.x, spot.location.y])
            if (ahead @ sign.front < -0.7 and ahead @ to_sign > 15.0
                    and abs(spot.location.z - sign.center[2]) < 6.0):
                return carla.Transform(carla.Location(x=spot.location.x, y=spot.location.y, z=spot.location.z + 0.5),
                                       spot.rotation)
    return None


def wait_for_ground(world, ego, start):
    """--large-map: CARLA loads a large map piece by piece around the car, in real time. Hold the car still (no
    physics) at the new place until the ROAD under it is loaded (the grass landscape is always there), then put
    it on the road and switch physics on again. Stops the run if the road does not appear."""
    import carla
    road = int(carla.CityObjectLabel.Roads)
    ego.set_simulate_physics(False)
    point = start.location
    above = type(point)(x=point.x, y=point.y, z=point.z + 3.0)  # held above the point: the ray must not hit the car
    ego.set_transform(type(start)(above, start.rotation))
    ground = None
    for waited in range(LARGE_MAP_WAIT_TICKS):
        world.tick()
        time.sleep(0.05)  # loading runs in real time, not in simulated time
        ground = world.ground_projection(start.location, 20.0)
        if ground is not None and int(ground.label) == road and waited >= LARGE_MAP_MIN_TICKS:
            break
    else:
        ego.set_simulate_physics(True)
        raise RuntimeError("the large map did not load the road around the car "
                           f"(after {LARGE_MAP_WAIT_TICKS * 0.05:.0f} s)")
    start.location.z = ground.location.z + 0.5
    ego.set_simulate_physics(True)
    return start


def spawn_camera(carla, world, blueprint_id: str, ego, exposure: float | None = None):
    blueprint = world.get_blueprint_library().find(blueprint_id)
    for key, value in (("image_size_x", WIDTH), ("image_size_y", HEIGHT), ("fov", FOV)):
        blueprint.set_attribute(key, str(value))
    if exposure is not None:
        if not blueprint.has_attribute("exposure_compensation"):
            raise RuntimeError("this CARLA camera has no exposure_compensation setting")
        blueprint.set_attribute("exposure_compensation", str(exposure))
    camera = world.spawn_actor(blueprint, carla.Transform(carla.Location(x=CAMERA_X, z=CAMERA_Z)), attach_to=ego)
    images: queue.Queue = queue.Queue()
    camera.listen(images.put)
    return camera, images


def image_of(images: queue.Queue, frame: int):
    while True:
        image = images.get(timeout=30.0)
        if image.frame >= frame:
            return image


def spawn_traffic(world, traffic_manager, count: int, rng: random.Random) -> list:
    blueprints = [b for b in sorted(world.get_blueprint_library().filter("vehicle.*"), key=lambda b: b.id)
                  if b.has_attribute("number_of_wheels") and int(b.get_attribute("number_of_wheels")) == 4]
    spawn_points = world.get_map().get_spawn_points()
    rng.shuffle(spawn_points)
    cars = []
    for spawn_point in spawn_points:
        if len(cars) >= count:
            break
        car = world.try_spawn_actor(rng.choice(blueprints), spawn_point)
        if car is not None:
            car.set_autopilot(True, traffic_manager.get_port())
            cars.append(car)
    return cars


def drive(carla, world, args, writer: Writer, signs: list[Sign], ego, cars: list, rgb_images, seg_images, rng,
          untyped: list[Sign] = ()) -> None:
    """The main loop: go to a sign, drive past it, save every 10th tick, go to the next sign."""
    world_map, spectator = world.get_map(), world.get_spectator()
    sign_tag = int(carla.CityObjectLabel.TrafficSigns)
    order = sign_order(signs, rng, args.balance, args.all_types)
    target, leg_ticks, last_saved, unreachable = None, 0, None, set()
    legs = defaultdict(int)  # signs driven to so far per type and shape; with --far-every every K-th starts far,
    # the first ones near, so that short runs get near frames of every type

    for tick in range(1, args.frames * TICKS_PER_FRAME_LIMIT + 1):
        if writer.saved >= args.frames:
            return
        if target is None:
            for sign in itertools.islice(order, 10 * len(signs)):
                far = args.far and (not args.far_every or legs[sign.type_id, sign.shape] % args.far_every == args.far_every - 1)
                near = args.far and bool(args.far_every) and not far
                start = start_before(carla, world_map, sign, rng, far, near)
                if start is None:
                    unreachable.add(id(sign))
                elif all(car.get_location().distance(start.location) > 10.0 for car in cars):
                    target, leg_ticks, last_saved = sign, 0, None
                    legs[sign.type_id, sign.shape] += 1
                    if args.large_map:
                        start = wait_for_ground(world, ego, start)
                    ego.set_transform(start)
                    forward = start.get_forward_vector()
                    speed = EGO_SPEED / 3.6
                    ego.set_target_velocity(carla.Vector3D(forward.x * speed, forward.y * speed, 0.0))
                    break
            else:
                raise RuntimeError("no sign of this map can be reached by road")

        frame = world.tick()
        rgb_image, seg_image = image_of(rgb_images, frame), image_of(seg_images, frame)
        leg_ticks += 1
        camera = rgb_image.transform
        position = np.array([camera.location.x, camera.location.y, camera.location.z])
        passed = direction(camera.rotation.yaw) @ (target.center - position)[:2] < -5.0
        if leg_ticks % SAVE_EVERY == 0:
            spectator.set_transform(camera)

        if leg_ticks > SETTLE_TICKS and leg_ticks % SAVE_EVERY == 0:
            moved = last_saved is None or np.linalg.norm(position - last_saved) >= MIN_MOVED
            if moved:
                # raw_data is BGRA. The segmentation camera keeps the class tag in the red channel.
                tags = np.frombuffer(seg_image.raw_data, np.uint8).reshape(HEIGHT, WIDTH, 4)[:, :, 2]
                mask = tags == sign_tag
                world_to_camera = np.array(camera.get_inverse_matrix())
                found = [(s, label_sign(s, world_to_camera, position, mask, args.min_width))
                         for s in signs + list(untyped)]
                labels = [(s, *label) for s, label in found if label is not None]
                if labels or writer.wants_empty():
                    bgra = np.frombuffer(rgb_image.raw_data, np.uint8).reshape(HEIGHT, WIDTH, 4)
                    writer.save(bgra[:, :, 2::-1].copy(), labels)
                    last_saved = position
                    if writer.saved % 10 == 0 or writer.saved == args.frames:
                        print(f"  {writer.saved}/{args.frames} frames, signs so far: {sum(writer.counts.values())}")
        if passed or leg_ticks >= MAX_LEG_TICKS:
            target = None
    raise RuntimeError(f"only {writer.saved} of {args.frames} frames after {tick} ticks "
                       f"({len(unreachable)} signs could not be reached by road)")


def run(args: argparse.Namespace) -> None:
    import carla  # imported here so that --help works without CARLA installed

    writer = Writer(args)
    print(f"Run {writer.run_id}, split {args.split}, output {args.out}")
    if writer.saved >= args.frames:
        print(f"This run already has {writer.saved} frames. Use another --seed for a new run.")
        return
    if writer.saved:
        print(f"Continuing: {writer.saved} frames exist.")
    # The frames already saved change the seed, so a continued run does not repeat its first frames.
    rng = random.Random(args.seed + 1000 * writer.saved)

    client, world = load_map(carla, connect(carla, args), args)
    settings = world.get_settings()
    if settings.synchronous_mode:  # left over from a script that was killed
        settings.synchronous_mode = False
        world.apply_settings(settings)
    world.wait_for_tick(30.0)
    leftovers = [a for a in world.get_actors() if a.type_id.startswith(("vehicle.", "sensor."))]
    for actor in leftovers:  # from a script that was killed
        actor.destroy()

    actors = find_signs(world)
    boxes = list(world.get_level_bbs(carla.CityObjectLabel.TrafficSigns))
    plates = match_plates(actors, boxes)
    class_ids = load_class_ids()
    if not class_ids:
        sys.exit("The carla_blueprint column of common/class_map.csv is empty. Pull the latest version.")
    signs = [Sign(carla, a, plates[a.id][0], class_ids, args.mph_plates) for a in actors
             if a.id in plates and a.type_id != "traffic.unknown"]
    found, signs = len(signs), without_doubles(signs)
    print(f"Signs with a plate: {len(signs)} ({found - len(signs)} doubles left out)")
    if not signs:
        sys.exit(f"{args.map} has no visible signs.")
    untyped = untyped_signs(carla, actors, plates, boxes, class_ids) if args.label_untyped else []
    if args.label_untyped:
        print(f"Signs without a CARLA type (detector label only): {len(untyped)}")

    traffic_manager = client.get_trafficmanager()
    spawned, sensors = [], []
    try:
        settings = world.get_settings()
        settings.synchronous_mode = True
        settings.fixed_delta_seconds = FIXED_DELTA
        world.apply_settings(settings)
        traffic_manager.set_synchronous_mode(True)
        traffic_manager.set_random_device_seed(args.seed)
        world.set_weather(weather_presets(carla)[args.weather])

        ego_blueprint = world.get_blueprint_library().find("vehicle.tesla.model3")
        ego_blueprint.set_attribute("role_name", "hero")
        for spawn_point in world.get_map().get_spawn_points():
            ego = world.try_spawn_actor(ego_blueprint, spawn_point)
            if ego is not None:
                break
        else:
            raise RuntimeError("could not spawn the car")
        spawned.append(ego)
        ego.set_autopilot(True, traffic_manager.get_port())
        traffic_manager.ignore_lights_percentage(ego, 100.0)
        traffic_manager.ignore_signs_percentage(ego, 100.0)
        traffic_manager.auto_lane_change(ego, False)
        traffic_manager.set_desired_speed(ego, EGO_SPEED)
        cars = spawn_traffic(world, traffic_manager, args.traffic, rng)
        spawned += cars
        if args.headlights:
            for car in cars + ([] if args.high_beams else [ego]):
                traffic_manager.update_vehicle_lights(car, True)
        if args.high_beams:
            light = carla.VehicleLightState
            ego.set_light_state(light(light.Position | light.LowBeam | light.HighBeam))
        print(f"Cars in traffic: {len(cars)}")

        rgb_camera, rgb_images = spawn_camera(carla, world, "sensor.camera.rgb", ego, args.exposure)
        sensors.append(rgb_camera)
        seg_camera, seg_images = spawn_camera(carla, world, "sensor.camera.semantic_segmentation", ego)
        sensors.append(seg_camera)
        drive(carla, world, args, writer, signs, ego, cars, rgb_images, seg_images, rng, untyped)
        print_summary(writer, class_ids, args.mph_plates)
    finally:
        if writer.saved:
            write_dataset_files(args.out)
        print("Cleaning up the simulator...", flush=True)
        clean_up(carla, client, world, traffic_manager, sensors, spawned)


def print_summary(writer: Writer, class_ids: dict[str, int], mph: bool = False) -> None:
    print("\nSigns labeled in this call:")
    for type_id, count in sorted(writer.counts.items()):
        note = f"GTSRB {class_ids[type_id]}" if type_id in class_ids else "detector only"
        if mph and type_id.startswith("traffic.speed_limit."):
            note = f"mph plate showing {MPH_PRINTED.get(type_id, '?')}, no class"
        print(f"  {type_id:28} {count:5d}   {note}")
    print(f"Frames in this run: {writer.saved}, without a sign: {writer.empty}", flush=True)


def clean_up(carla, client, world, traffic_manager, sensors: list, cars: list) -> None:
    """Remove everything this script added and give the server its own clock back.

    The order matters: destroying cars that the traffic manager still drives can end the whole
    Python process without a message. So the cars leave the autopilot first.
    """
    client.set_timeout(20.0)  # do not wait for minutes if the server is gone
    try:
        for sensor in sensors:
            sensor.stop()
        for car in cars:
            car.set_autopilot(False, traffic_manager.get_port())
        if world.get_settings().synchronous_mode:
            for _ in range(5):
                world.tick()
        traffic_manager.set_synchronous_mode(False)
        settings = world.get_settings()
        settings.synchronous_mode = False
        settings.fixed_delta_seconds = None
        world.apply_settings(settings)
        client.apply_batch_sync([carla.command.DestroyActor(a.id) for a in sensors + cars], False)
    except RuntimeError as err:
        print(f"WARNING: clean-up failed ({err}). Restart CARLA before the next run.")


def main() -> None:
    args = parse_args()
    faulthandler.enable()  # shows where the process died if the CARLA library crashes
    try:
        import cv2  # noqa: F401  (checked before driving, not after the first frame)

        run(args)
    except ImportError as err:
        sys.exit(f"Missing package ({err}).\nActivate the CARLA environment, then: "
                 "python -m pip install -r carla_sim/requirements.txt")
    except KeyboardInterrupt:
        sys.exit("Stopped by the user. Run the same command again to continue.")
    except queue.Empty:
        sys.exit("STOPPED: no camera image arrived for 30 s.\nThe saved frames are complete. Restart CARLA and "
                 "run the same command again to continue.")
    except RuntimeError as err:
        sys.exit(f"STOPPED: {err}\nThe saved frames are complete. Restart CARLA and run the same command "
                 "again to continue.")
    print("DONE: the run is complete.")


if __name__ == "__main__":
    main()
