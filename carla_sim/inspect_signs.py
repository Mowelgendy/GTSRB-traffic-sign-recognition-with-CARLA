"""List the traffic signs of every CARLA map (issue M3-02).

Start the CARLA server first, then run from the repository root:

    python -m carla_sim.inspect_signs                       # every installed town, with photos
    python -m carla_sim.inspect_signs --resume              # continue after a crash
    python -m carla_sim.inspect_signs --maps Town01 Town03 --photos 0

Writes carla_sim/sign_inventory.csv (columns: map,type_id,count). It lists every actor
whose type id starts with "traffic.", without the traffic lights. A map without signs gets
one row with the type "none" and the count 0.

Many CARLA "stop", "yield" and "unknown" actors are only invisible markers on the road,
without a sign plate. A camera cannot see those. So the script also writes
carla_sim/sign_visibility.csv (columns: map,type_id,count,visible), where "visible" is the
number of actors that have a traffic-sign box (a real plate) next to them.

The photos go to DATA_ROOT/carla/sign_samples/ (never committed). They show the front of the
visible signs, because a CARLA sign can have the right name and still look different from the
German signs in GTSRB.

Assumption: "X" and "X_Opt" are the same map (the second one has layers that can be
switched off), so only "X" is counted. Only the levels called "Town..." are driving maps.
"""
from __future__ import annotations

import argparse
import csv
import math
import os
import queue
import sys
from collections import Counter
from pathlib import Path

from carla_sim.test_connection import FIXED_DELTA, connect, load_map

REPO_ROOT = Path(__file__).resolve().parent.parent
INVENTORY_PATH = Path(__file__).resolve().parent / "sign_inventory.csv"
VISIBILITY_PATH = Path(__file__).resolve().parent / "sign_visibility.csv"
CLASS_MAP_PATH = REPO_ROOT / "common" / "class_map.csv"
PHOTO_DIR = Path(os.environ.get("DATA_ROOT", REPO_ROOT / "data")) / "carla" / "sign_samples"

COLUMNS = ["map", "type_id", "count"]
VISIBILITY_COLUMNS = COLUMNS + ["visible"]
NO_SIGNS = "none"
PHOTO_DISTANCE = 4.0    # metres between the camera and the sign
PHOTO_TICKS = 6         # ticks after each camera move, so light and textures settle
FRONT_YAW = 90.0        # the plate faces this many degrees away from the actor's own yaw
MAX_PLATE_DISTANCE = 6.0  # metres between an actor and its plate; some are about 4 m apart


def parse_args() -> argparse.Namespace:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--host", default="localhost", help="server address (default: localhost)")
    ap.add_argument("--port", type=int, default=2000, help="server port (default: 2000)")
    ap.add_argument("--timeout", type=float, default=240.0,
                    help="longest wait in seconds for the server, and for each map to load (default: 240)")
    ap.add_argument("--maps", nargs="+", metavar="MAP", help="only these maps (default: every installed town)")
    ap.add_argument("--photos", type=int, default=8, metavar="N",
                    help="visible signs to photograph per type and map, 0 for none (default: 8)")
    ap.add_argument("--resume", action="store_true", help="keep the CSVs and skip the maps already in them")
    return ap.parse_args()


# ---------------------------------------------------------------- the CSV and the class map
def read_rows() -> list[dict]:
    if not VISIBILITY_PATH.exists():
        return []
    with open(VISIBILITY_PATH, newline="", encoding="utf-8") as f:
        return [{**row, "count": int(row["count"]), "visible": int(row["visible"])} for row in csv.DictReader(f)]


def write_rows(rows: list[dict]) -> None:
    ordered = sorted(rows, key=lambda r: (r["map"], r["type_id"]))
    for path, columns in ((INVENTORY_PATH, COLUMNS), (VISIBILITY_PATH, VISIBILITY_COLUMNS)):
        with open(path, "w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=columns, extrasaction="ignore", lineterminator="\n")
            writer.writeheader()
            writer.writerows(ordered)


def gtsrb_name(type_id: str) -> str:
    """The GTSRB name a CARLA type id should match, for example "Speed limit 30"."""
    if type_id.startswith("traffic.speed_limit."):
        return f"Speed limit {type_id.split('.')[-1]}"
    return {"traffic.stop": "Stop", "traffic.yield": "Yield"}.get(type_id, "")


def print_summary(rows: list[dict]) -> None:
    with open(CLASS_MAP_PATH, newline="", encoding="utf-8") as f:
        ids = {row["name"]: int(row["gtsrb_id"]) for row in csv.DictReader(f)}
    print("\nType ids found, all maps together:")
    totals, visible = Counter(), Counter()
    for row in rows:
        if row["type_id"] != NO_SIGNS:
            totals[row["type_id"]] += row["count"]
            visible[row["type_id"]] += row["visible"]
    for type_id, count in sorted(totals.items()):
        class_id = ids.get(gtsrb_name(type_id))
        match = f"GTSRB {class_id} ({gtsrb_name(type_id)})" if class_id is not None else "no GTSRB class"
        print(f"  {type_id:28} {count:5d} ({visible[type_id]:3d} visible)   {match}")

    print("\nVISIBLE signs that overlap GTSRB, per map:")
    for name in sorted({row["map"] for row in rows}):
        overlap = [r for r in rows if r["map"] == name and r["visible"] and gtsrb_name(r["type_id"]) in ids]
        detail = ", ".join(f"{gtsrb_name(r['type_id'])}: {r['visible']}" for r in overlap) or "none"
        print(f"  {name:10} {sum(r['visible'] for r in overlap):4d}   {detail}")


# ---------------------------------------------------------------- inspecting one map
def maps_to_inspect(client, wanted: list[str] | None) -> list[str]:
    available = sorted({path.split("/")[-1] for path in client.get_available_maps()})
    print(f"Installed maps: {', '.join(available)}")
    if wanted:
        missing = [name for name in wanted if name not in available]
        if missing:
            sys.exit(f"Not installed: {', '.join(missing)}")
        return list(dict.fromkeys(wanted))
    # Other levels, such as AnnotationColorLandscape, have no roads and cannot be loaded.
    towns = [m for m in available if m.startswith("Town")]
    return [m for m in towns if not (m.endswith("_Opt") and m[:-len("_Opt")] in towns)]


def find_signs(world) -> list:
    """All traffic sign actors, in a fixed order."""
    signs = [a for a in world.get_actors() if a.type_id.startswith("traffic.")
             and not a.type_id.startswith("traffic.traffic_light")]
    return sorted(signs, key=lambda a: (a.type_id, a.id))


def match_plates(signs: list, boxes: list) -> dict:
    """Pair sign actors with traffic-sign boxes, closest pairs first, one box per actor.

    Returns {actor id: (box, distance in metres)}. Actors that are missing have no plate.
    """
    pairs = []
    for sign in signs:
        base = sign.get_location()
        for i, box in enumerate(boxes):
            distance = math.hypot(box.location.x - base.x, box.location.y - base.y)
            if distance <= MAX_PLATE_DISTANCE:
                pairs.append((distance, sign.id, i))
    plates, used = {}, set()
    for distance, sign_id, i in sorted(pairs):
        if sign_id not in plates and i not in used:
            plates[sign_id] = (boxes[i], distance)
            used.add(i)
    return plates


def take_photos(carla, world, map_name: str, signs: list, plates: dict, per_type: int) -> int:
    """Photograph the front of the first `per_type` visible signs of each type. Returns the photo count."""
    chosen, seen = [], Counter()
    for sign in signs:
        if sign.id in plates and seen[sign.type_id] < per_type:
            seen[sign.type_id] += 1
            chosen.append((sign, seen[sign.type_id]))
    if not chosen:
        return 0

    PHOTO_DIR.mkdir(parents=True, exist_ok=True)
    images: queue.Queue = queue.Queue()
    camera, saved = None, 0
    try:
        settings = world.get_settings()
        settings.synchronous_mode = True
        settings.fixed_delta_seconds = FIXED_DELTA
        world.apply_settings(settings)
        world.set_weather(carla.WeatherParameters.ClearNoon)

        blueprint = world.get_blueprint_library().find("sensor.camera.rgb")
        for key, value in (("image_size_x", "640"), ("image_size_y", "480"), ("fov", "60"),
                           ("motion_blur_intensity", "0.0")):
            blueprint.set_attribute(key, value)
        camera = world.spawn_actor(blueprint, carla.Transform(chosen[0][0].get_location()))
        camera.listen(images.put)

        for sign, number in chosen:
            center = plates[sign.id][0].location
            yaw = sign.get_transform().rotation.yaw + FRONT_YAW
            location = carla.Location(x=center.x + PHOTO_DISTANCE * math.cos(math.radians(yaw)),
                                      y=center.y + PHOTO_DISTANCE * math.sin(math.radians(yaw)), z=center.z)
            camera.set_transform(carla.Transform(location, carla.Rotation(yaw=yaw + 180.0)))
            for _ in range(PHOTO_TICKS):
                frame = world.tick()
            image = images.get(timeout=20.0)
            while image.frame < frame:
                image = images.get(timeout=20.0)
            image.save_to_disk(str(PHOTO_DIR / f"{map_name}_{sign.type_id}_front{number:02d}.png"))
            saved += 1
    finally:
        # Settings first: if they are not restored, the server stays frozen.
        try:
            settings = world.get_settings()
            settings.synchronous_mode = False
            settings.fixed_delta_seconds = None
            world.apply_settings(settings)
        finally:
            if camera is not None:
                camera.stop()
                camera.destroy()
    return saved


def inspect_map(carla, client, args: argparse.Namespace, name: str):
    """Returns (client, world, signs, boxes) for one map."""
    client, world = load_map(carla, client, argparse.Namespace(**{**vars(args), "map": name}))
    world.wait_for_tick(30.0)  # the actor list is complete after the first tick
    signs = find_signs(world)
    boxes = list(world.get_level_bbs(carla.CityObjectLabel.TrafficSigns))
    return client, world, signs, boxes


# ---------------------------------------------------------------- main
def run(args: argparse.Namespace) -> None:
    import carla  # imported here so that --help works without CARLA installed

    client = connect(carla, args)
    names = maps_to_inspect(client, args.maps)
    rows = read_rows() if args.resume else []
    done = {row["map"] for row in rows}
    print(f"Maps to inspect: {', '.join(n for n in names if n not in done) or 'none, all done'}")

    for position, name in enumerate(names, start=1):
        if name in done:
            continue
        print(f"\n[{position}/{len(names)}] {name}")
        client, world, signs, boxes = inspect_map(carla, client, args, name)
        plates = match_plates(signs, boxes)
        counts = Counter(sign.type_id for sign in signs)
        visible = Counter(sign.type_id for sign in signs if sign.id in plates)
        rows += [{"map": name, "type_id": t, "count": c, "visible": visible[t]}
                 for t, c in (counts or {NO_SIGNS: 0}).items()]
        write_rows(rows)  # after every map, so a crash loses nothing
        for type_id, count in sorted(counts.items()):
            far = max((plates[a.id][1] for a in signs if a.id in plates and a.type_id == type_id), default=0.0)
            print(f"  {type_id:28} {count:5d} ({visible[type_id]:3d} visible, plate at most {far:.1f} m away)")
        print(f"  traffic-sign boxes in the map: {len(boxes)}, not matched to an actor: {len(boxes) - len(plates)}")
        if args.photos > 0:
            try:
                print(f"  photos saved: {take_photos(carla, world, name, signs, plates, args.photos)}")
            except (RuntimeError, queue.Empty) as err:
                print(f"  WARNING: photos of {name} failed ({err or 'no image arrived'}); the counts are saved.")

    print_summary(rows)
    print(f"\nInventory: {INVENTORY_PATH}\nVisible:   {VISIBILITY_PATH}")
    if args.photos > 0:
        print(f"Photos:    {PHOTO_DIR}")


def main() -> None:
    args = parse_args()
    try:
        run(args)
    except ImportError as err:
        sys.exit(f"Cannot import carla ({err}).\nActivate the CARLA environment, then: "
                 "python -m pip install -r carla_sim/requirements.txt")
    except KeyboardInterrupt:
        sys.exit("Stopped by the user. Run again with --resume to continue.")
    except RuntimeError as err:
        sys.exit(f"STOPPED: {err}\nThe finished maps are saved. Restart CARLA and run the same command "
                 "with --resume to continue.")
    print("DONE: every map was inspected.")


if __name__ == "__main__":
    main()
