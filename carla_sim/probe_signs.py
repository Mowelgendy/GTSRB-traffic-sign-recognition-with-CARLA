"""Which speed limit signs does CARLA have, and can we place them ourselves? (issue M3-11, first comment)

Start the CARLA server first, then run from the repository root:

    python -m carla_sim.probe_signs                 # Town01, all sign blueprints
    python -m carla_sim.probe_signs --map Town04

1. Lists every blueprint whose id looks like a sign (contains "speed", "limit", "sign", "stop",
   "yield" or starts with "traffic."), with its attributes: carla_sim/sign_blueprints.csv.
2. For every speed limit, stop and yield blueprint: places one next to the road with spawn_actor,
   photographs it from four sides with an RGB and a segmentation camera, counts the traffic-sign
   pixels and destroys it again. Result: carla_sim/sign_spawn_test.csv and photos in
   DATA_ROOT/carla/probe/ (never committed).
   "visible" = at least MIN_SIGN_PIXELS traffic-sign pixels in the best of the four photos.

Assumption: the sign is placed 2 m to the right of the right lane edge, facing the traffic.
If a blueprint cannot be spawned, the error is written and the next one is tried.
"""
from __future__ import annotations

import argparse
import csv
import math
import os
import queue
import sys
from pathlib import Path

import numpy as np

from carla_sim.test_connection import FIXED_DELTA, connect, load_map

REPO_ROOT = Path(__file__).resolve().parent.parent
BLUEPRINTS_CSV = Path(__file__).resolve().parent / "sign_blueprints.csv"
SPAWN_CSV = Path(__file__).resolve().parent / "sign_spawn_test.csv"
PHOTO_DIR = Path(os.environ.get("DATA_ROOT", REPO_ROOT / "data")) / "carla" / "probe"
WORDS = ("speed", "limit", "sign", "stop", "yield")
WIDTH, HEIGHT, FOV = 640, 480, 60
MIN_SIGN_PIXELS = 50
CAMERA_DISTANCE = 6.0


def parse_args() -> argparse.Namespace:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--map", default="Town01", help="map to test in (default: Town01)")
    ap.add_argument("--host", default="localhost", help="server address (default: localhost)")
    ap.add_argument("--port", type=int, default=2000, help="server port (default: 2000)")
    ap.add_argument("--timeout", type=float, default=240.0, help="longest wait in seconds (default: 240)")
    return ap.parse_args()


def is_sign(blueprint_id: str) -> bool:
    return blueprint_id.startswith("traffic.") or any(w in blueprint_id.lower() for w in WORDS)


def to_test(blueprint_id: str) -> bool:
    low = blueprint_id.lower()
    return ("speed" in low or "limit" in low or "stop" in low or "yield" in low) and "light" not in low


def place(carla, world_map, spawn_point):
    """A transform 2 m right of the right lane edge, facing the oncoming traffic."""
    wp = world_map.get_waypoint(spawn_point.location)
    right = wp.transform.get_right_vector()
    offset = wp.lane_width / 2 + 2.0
    loc = carla.Location(x=wp.transform.location.x + right.x * offset, y=wp.transform.location.y + right.y * offset,
                         z=wp.transform.location.z)
    return carla.Transform(loc, carla.Rotation(yaw=wp.transform.rotation.yaw + 180.0)), wp


def photograph(carla, world, rgb, seg, rgb_q, seg_q, target, tag: int, name: str) -> int:
    """Four photos around target; returns the largest number of traffic-sign pixels."""
    best = 0
    for side in (0, 90, 180, 270):
        a = math.radians(target.rotation.yaw + side)
        loc = carla.Location(x=target.location.x + CAMERA_DISTANCE * math.cos(a),
                             y=target.location.y + CAMERA_DISTANCE * math.sin(a), z=target.location.z + 2.0)
        pose = carla.Transform(loc, carla.Rotation(pitch=-5.0, yaw=target.rotation.yaw + side + 180.0))
        rgb.set_transform(pose)
        seg.set_transform(pose)
        for _ in range(5):
            frame = world.tick()
        images = []
        for q in (rgb_q, seg_q):
            image = q.get(timeout=20.0)
            while image.frame < frame:
                image = q.get(timeout=20.0)
            images.append(image)
        tags = np.frombuffer(images[1].raw_data, np.uint8).reshape(HEIGHT, WIDTH, 4)[:, :, 2]
        best = max(best, int((tags == tag).sum()))
        images[0].save_to_disk(str(PHOTO_DIR / f"{name}_side{side:03d}.png"))
    return best


def run(args) -> None:
    import carla

    client, world = load_map(carla, connect(carla, args), args)
    library = world.get_blueprint_library()
    signs = sorted((b for b in library if is_sign(b.id)), key=lambda b: b.id)
    with open(BLUEPRINTS_CSV, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f, lineterminator="\n")
        w.writerow(["blueprint", "attributes"])
        for b in signs:
            w.writerow([b.id, ";".join(f"{a.id}={a}" for a in b)])
    print(f"Blueprints in the library: {len(list(library))}, sign-like: {len(signs)}")
    for b in signs:
        print(f"  {b.id}")

    PHOTO_DIR.mkdir(parents=True, exist_ok=True)
    tag = int(carla.CityObjectLabel.TrafficSigns)
    spawn_points = world.get_map().get_spawn_points()
    original = world.get_settings()
    original.synchronous_mode, original.fixed_delta_seconds = False, None
    rows, cameras = [], []
    try:
        settings = world.get_settings()
        settings.synchronous_mode, settings.fixed_delta_seconds = True, FIXED_DELTA
        world.apply_settings(settings)
        world.set_weather(carla.WeatherParameters.ClearNoon)
        queues = []
        for kind in ("sensor.camera.rgb", "sensor.camera.semantic_segmentation"):
            bp = library.find(kind)
            for key, value in (("image_size_x", WIDTH), ("image_size_y", HEIGHT), ("fov", FOV)):
                bp.set_attribute(key, str(value))
            camera = world.spawn_actor(bp, spawn_points[0])
            q: queue.Queue = queue.Queue()
            camera.listen(q.put)
            cameras.append(camera)
            queues.append(q)

        tested = [b for b in signs if to_test(b.id)]
        for number, b in enumerate(tested):
            target, wp = place(carla, world.get_map(), spawn_points[(7 * number) % len(spawn_points)])
            row = {"blueprint": b.id, "spawned": 0, "max_sign_pixels": 0, "visible": 0, "error": ""}
            actor = None
            try:
                actor = world.try_spawn_actor(b, target)
                if actor is None:
                    row["error"] = "try_spawn_actor returned None (place occupied or not spawnable)"
                else:
                    row["spawned"] = 1
                    world.tick()
                    row["max_sign_pixels"] = photograph(carla, world, *cameras, *queues, target, tag,
                                                        b.id.replace("/", "_"))
                    row["visible"] = int(row["max_sign_pixels"] >= MIN_SIGN_PIXELS)
            except RuntimeError as err:
                row["error"] = str(err)
            finally:
                if actor is not None:
                    actor.destroy()
            rows.append(row)
            print(f"  {b.id:40} spawned {row['spawned']}  sign pixels {row['max_sign_pixels']:6d}  "
                  f"visible {row['visible']}  {row['error']}")
    finally:
        try:
            world.apply_settings(original)
        finally:
            for camera in cameras:
                camera.stop()
                camera.destroy()
    with open(SPAWN_CSV, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=["blueprint", "spawned", "max_sign_pixels", "visible", "error"],
                           lineterminator="\n")
        w.writeheader()
        w.writerows(rows)
    print(f"\nBlueprints: {BLUEPRINTS_CSV}\nSpawn test: {SPAWN_CSV}\nPhotos:     {PHOTO_DIR}")


def main() -> None:
    args = parse_args()
    try:
        run(args)
    except ImportError as err:
        sys.exit(f"Cannot import carla ({err}). Activate carla_env.")
    except (RuntimeError, queue.Empty) as err:
        sys.exit(f"STOPPED: {err or 'no camera image arrived'}\nRestart CARLA and run again.")
    print("DONE.")


if __name__ == "__main__":
    main()
