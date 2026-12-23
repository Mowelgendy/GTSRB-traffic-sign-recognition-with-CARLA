"""Live demo: drive in CARLA, run the sign pipeline on every camera frame, show and record it
(issue M3-06; tracker, new overlay, chosen routes and 1080p: issue M3-09).

Start the CARLA server first, then run from the repository root:

    python -m carla_sim.live_demo                                  # dummy models, Town15, clear, 60 s
    python -m carla_sim.live_demo --models real --route signs --seconds 50 --weather rain --map Town01
    python -m carla_sim.live_demo --models real --route signs --plan-only    # only print the route

--models dummy uses common.dummies.run_pipeline (fake results, no weights needed).
--models real uses detector.pipeline.run_pipeline (Member 2) with the real classifier (Member 1).
Run python -m tools.check_setup first: it must say READY. Nothing in common/ is changed.

The car drives on the traffic manager's autopilot and shares the road with other cars.
--route random  starts at a random place and lets the autopilot choose the way (default).
--route signs   tries many ways through the town on the map and takes one that passes many different
                signs. A red light turns green when the car stops at it, so the video does not wait.
The simulation runs in synchronous mode at 20 steps per simulated second, so the recorded video
plays at real speed whatever the speed of the computer.

The camera records 1920 x 1080; the models get the same picture as 1280 x 720. The tracker
(detector/track.py) follows each sign and announces it once; the overlay draws its tracks
(carla_sim/demo_video.py). When a sign is announced, the finished video stops for 1.5 s.

Outputs:
    data/videos/live_<models>_<map>_<weather>_s<seed>.mp4     the finished video (never committed)
    data/videos/raw/<the same name>.avi and .json             the plain picture and everything the pipeline
                                                              said, to make the video again without driving
    report/results/m3_live_<models>_<map>_<weather>_s<seed>.csv   one row per frame
    report/results/m3_live_fps.csv                           one row per run (appended)

Two speeds are reported: pipeline FPS (run_pipeline and tracker) and loop FPS (everything: waiting
for CARLA, the pipeline, drawing, showing and writing the video).
"""
from __future__ import annotations

import argparse
import csv
import faulthandler
import json
import platform
import queue
import random
import sys
import time
from datetime import datetime
from pathlib import Path

import numpy as np

from carla_sim import demo_video
from carla_sim.collect import (CAMERA_X, CAMERA_Z, FOV, HEIGHT, WIDTH, Sign, append_rows, clean_up, direction,
                               image_of, load_class_ids, project, read_csv, spawn_traffic, weather_presets,
                               without_doubles)
from carla_sim.inspect_signs import CLASS_MAP_PATH, find_signs, match_plates
from carla_sim.test_connection import FIXED_DELTA, connect, load_map

REPO_ROOT = Path(__file__).resolve().parent.parent
RESULTS = REPO_ROOT / "report" / "results"
VIDEOS = REPO_ROOT / "data" / "videos"
TARGET_FPS = 10.0
FRAME_COLUMNS = ["frame", "sim_time_s", "wall_time_s", "detections", "classes_and_confidence", "pipeline_ms",
                 "loop_ms"]
FPS_COLUMNS = ["date", "models", "map", "weather", "seed", "frames", "mean_pipeline_ms", "pipeline_fps",
               "loop_fps", "target_fps", "machine"]
CAMERA_SIZE = (1920, 1080)  # recorded; the models get it as 1280 x 720
ROUTE_SPEED = 35.0          # km/h on a chosen route
PLANNED_SPEED = 25.0        # km/h, what the car really does on average with curves and other cars
ROUTE_STEP = 3.0            # metres between two points of a planned route
ROUTE_TRIES = 3000          # ways through the town that are compared
NIGHT_EXPOSURE = 4.0  # the night setting chosen in M3-04 (headlights, high beams, exposure +4)


def parse_args() -> argparse.Namespace:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--models", choices=["dummy", "real"], default="dummy", help="which pipeline (default: dummy)")
    ap.add_argument("--map", default="Town15", help="map to drive in (default: Town15, the test town)")
    ap.add_argument("--weather", choices=["clear", "cloudy", "rain", "fog", "dusk", "night"], default="clear")
    ap.add_argument("--seconds", type=float, default=60.0, help="simulated seconds to drive (default: 60)")
    ap.add_argument("--seed", type=int, default=42, help="start place and traffic (default: 42)")
    ap.add_argument("--traffic", type=int, default=20, help="other cars on the road (default: 20)")
    ap.add_argument("--route", choices=["random", "signs"], default="random",
                    help="signs: a way through the town that passes many different signs (default: random)")
    ap.add_argument("--want", nargs="+", default=[], metavar="SIGN",
                    help='with --route signs: look for these signs first, for example --want stop "speed limit 50"')
    ap.add_argument("--plan-only", action="store_true", help="with --route signs: print the route, do not drive")
    ap.add_argument("--no-show", action="store_true", help="do not open the window (still records the video)")
    ap.add_argument("--no-video", action="store_true", help="do not record the video")
    ap.add_argument("--host", default="localhost", help="server address (default: localhost)")
    ap.add_argument("--port", type=int, default=2000, help="server port (default: 2000)")
    ap.add_argument("--timeout", type=float, default=240.0,
                    help="longest wait in seconds for the server, and for the map to load (default: 240)")
    args = ap.parse_args()
    if args.seconds <= 0:
        ap.error("--seconds must be positive")
    return args


# ---------------------------------------------------------------- models
def load_pipeline(models: str):
    """Returns run_pipeline. For real models, check everything first and fail with a clear message."""
    if models == "dummy":
        from common.dummies import run_pipeline
        return run_pipeline

    missing = []
    for module in ("torch", "ultralytics"):
        try:
            __import__(module)
        except ImportError:
            missing.append(f"the Python package '{module}' (python -m pip install {module})")
    for path, owner in ((REPO_ROOT / "detector" / "weights" / "best.pt", "Detector"),
                        (REPO_ROOT / "classifier" / "weights" / "best.pt", "Classifier")):
        if not path.exists():
            missing.append(f"{path.relative_to(REPO_ROOT)} (Drive folder '{owner}', link in "
                           f"{owner.lower()}/README.md)")
    if missing:
        sys.exit("--models real needs:\n  - " + "\n  - ".join(missing) + "\nOr run with --models dummy.")
    from detector import pipeline
    pipeline.set_classifier("real")
    return pipeline.run_pipeline


def class_names() -> dict[int, str]:
    return {int(r["gtsrb_id"]): r["name"] for r in read_csv(CLASS_MAP_PATH)}


# ---------------------------------------------------------------- route and signs
def load_signs(carla, world) -> list[Sign]:
    """The typed signs of the map that have a plate (as collect.py)."""
    actors = find_signs(world)
    plates = match_plates(actors, list(world.get_level_bbs(carla.CityObjectLabel.TrafficSigns)))
    class_ids = load_class_ids()
    return without_doubles([Sign(carla, a, plates[a.id][0], class_ids) for a in actors
                            if a.id in plates and a.type_id != "traffic.unknown"])


def sign_name(sign: Sign) -> str:
    kind = sign.type_id.replace("traffic.", "").replace("speed_limit.", "speed limit ")
    return f"{kind} ({sign.shape})" if kind.startswith("speed") else kind


def passed_signs(points: np.ndarray, ahead: np.ndarray, centers: np.ndarray, fronts: np.ndarray) -> list[int]:
    """Indices of the signs that a car on these points sees from the front, in driving order."""
    to_sign = centers[None, :, :] - points[:, None, :]
    forward = (to_sign[:, :, :2] * ahead[:, None, :]).sum(axis=2)
    aside = np.abs(to_sign[:, :, 0] * ahead[:, None, 1] - to_sign[:, :, 1] * ahead[:, None, 0])
    facing = ahead @ fronts.T < -0.8
    seen = (forward > 8.0) & (forward < 22.0) & (aside < 9.0) & facing & (np.abs(to_sign[:, :, 2]) < 8.0)
    often = seen.sum(axis=0) >= 3
    return sorted(np.flatnonzero(often), key=lambda i: int(np.argmax(seen[:, i])))


def plan_route(world_map, signs: list[Sign], seconds: float, rng: random.Random, want: list[str]):
    """Compares many random ways through the town; signs named in want count more. Returns (start, points for the autopilot, signs on the way)."""
    centers, fronts = np.array([s.center for s in signs]), np.array([s.front for s in signs])
    starts, steps = world_map.get_spawn_points(), int(seconds * PLANNED_SPEED / 3.6 / ROUTE_STEP)
    best = None
    print(f"Comparing {ROUTE_TRIES} ways through the town...", flush=True)
    for _ in range(ROUTE_TRIES):
        start = rng.choice(starts)
        way = [world_map.get_waypoint(start.location)]
        while len(way) < steps:
            following = way[-1].next(ROUTE_STEP)
            if not following:
                break
            way.append(rng.choice(following))
        if len(way) < steps:
            continue
        spots = [w.transform for w in way]
        points = np.array([[t.location.x, t.location.y, t.location.z] for t in spots])
        found = passed_signs(points, np.array([direction(t.rotation.yaw) for t in spots]), centers, fronts)
        score, seen = 0.0, {}
        for i in found:  # the first sign of a kind counts most, so the route shows different signs
            kind = (signs[i].type_id, signs[i].shape)
            wanted = any(w in sign_name(signs[i]) for w in want)
            score += (3.0, 1.5, 1.0, 0.5)[min(seen.get(kind, 0), 3)] + (10.0 if wanted and kind not in seen else 0.0)
            seen[kind] = seen.get(kind, 0) + 1
        if best is None or score > best[0]:
            best = (score, start, way, found)
    if best is None:
        raise RuntimeError("no route of this length found, try fewer --seconds")
    _, start, way, found = best
    targets, inside = [], False  # the autopilot needs one point on every road it leaves a junction by
    for k, waypoint in enumerate(way):
        if inside and not waypoint.is_junction:
            later = way[min(k + 2, len(way) - 1)]
            targets.append((waypoint if later.is_junction else later).transform.location)
        inside = waypoint.is_junction
    targets.append(way[-1].transform.location)
    return start, targets, [signs[i] for i in found]


def signs_in_view(signs: list[Sign], centers: np.ndarray, camera) -> list[dict]:
    """Typed signs in front of the camera, for the count by eye. A sign behind a tree or a car is listed too."""
    position = np.array([camera.location.x, camera.location.y, camera.location.z])
    ahead = direction(camera.rotation.yaw)
    offset = centers - position
    forward, out, matrix = offset[:, :2] @ ahead, [], None
    for i in np.flatnonzero((forward > 3.0) & (forward < 45.0)):
        sign, distance = signs[i], float(np.linalg.norm(offset[i]))
        if sign.front @ -offset[i][:2] < 0.4 * distance:
            continue
        matrix = np.array(camera.get_inverse_matrix()) if matrix is None else matrix
        pixels, _ = project(sign.corners, matrix)
        if np.isnan(pixels).any():
            continue
        (x0, y0), (x1, y1) = pixels.min(axis=0), pixels.max(axis=0)
        if x0 >= 0 and y0 >= 0 and x1 <= WIDTH and y1 <= HEIGHT and x1 - x0 >= 8:
            out.append({"sign": int(i), "name": sign_name(sign), "gtsrb": sign.class_id, "distance": round(distance, 1),
                        "box": [round(float(v)) for v in (x0, y0, x1 - x0, y1 - y0)]})
    return out


def spawn_big_camera(carla, world, ego, exposure: float | None):
    """The camera of collect.py, with 1920 x 1080 pixels."""
    blueprint = world.get_blueprint_library().find("sensor.camera.rgb")
    for key, value in (("image_size_x", CAMERA_SIZE[0]), ("image_size_y", CAMERA_SIZE[1]), ("fov", FOV)):
        blueprint.set_attribute(key, str(value))
    if exposure is not None:
        blueprint.set_attribute("exposure_compensation", str(exposure))
    camera = world.spawn_actor(blueprint, carla.Transform(carla.Location(x=CAMERA_X, z=CAMERA_Z)), attach_to=ego)
    images: queue.Queue = queue.Queue()
    camera.listen(images.put)
    return camera, images


def machine_name() -> str:
    try:
        import torch
        if torch.cuda.is_available():
            return f"{platform.node()} {torch.cuda.get_device_name(0)}"
    except ImportError:
        pass
    return f"{platform.node()} {platform.processor() or platform.machine()}"


# ---------------------------------------------------------------- run
def run(args: argparse.Namespace) -> None:
    import carla  # imported here so that --help works without CARLA installed
    import cv2

    from detector.track import Tracker

    run_pipeline = load_pipeline(args.models)
    names = class_names()
    name = f"{args.models}_{args.map}_{args.weather}_s{args.seed}"
    log_path = RESULTS / f"m3_live_{name}.csv"
    video_path = VIDEOS / f"live_{name}.mp4"
    raw_path = VIDEOS / "raw" / f"live_{name}.avi"
    tracker = Tracker(class_names=names)
    frames_wanted = round(args.seconds / FIXED_DELTA)
    rng = random.Random(args.seed)

    client, world = load_map(carla, connect(carla, args), args)
    settings = world.get_settings()
    if settings.synchronous_mode:  # left over from a script that was killed
        settings.synchronous_mode = False
        world.apply_settings(settings)
    world.wait_for_tick(30.0)
    for actor in world.get_actors():
        if actor.type_id.startswith(("vehicle.", "sensor.")):
            actor.destroy()
    signs = load_signs(carla, world)
    centers = np.array([s.center for s in signs]).reshape(-1, 3)
    start_point, targets, planned = None, [], []
    if args.route == "signs":
        if not signs:
            sys.exit(f"{args.map} has no visible signs. Use --route random.")
        start_point, targets, planned = plan_route(world.get_map(), signs, args.seconds, rng, args.want)
        print(f"Chosen route: {len(planned)} signs on the way, in this order:")
        print("  " + ", ".join(sign_name(s) for s in planned))
        if args.plan_only:
            return

    traffic_manager = client.get_trafficmanager()
    spawned, sensors, video = [], [], None
    rows, pipeline_ms, loop_ms, records, panel = [], [], [], [], []
    try:
        settings = world.get_settings()
        settings.synchronous_mode = True
        settings.fixed_delta_seconds = FIXED_DELTA
        world.apply_settings(settings)
        traffic_manager.set_synchronous_mode(True)
        traffic_manager.set_random_device_seed(args.seed)
        world.set_weather(weather_presets(carla)[args.weather])

        blueprint = world.get_blueprint_library().find("vehicle.tesla.model3")
        blueprint.set_attribute("role_name", "hero")
        spawn_points = world.get_map().get_spawn_points()
        rng.shuffle(spawn_points)
        if start_point is not None:
            spawn_points = [start_point]
        ego = next((v for v in (world.try_spawn_actor(blueprint, p) for p in spawn_points) if v is not None), None)
        if ego is None:
            raise RuntimeError("could not spawn the car")
        spawned.append(ego)
        ego.set_autopilot(True, traffic_manager.get_port())
        if args.route == "signs":
            traffic_manager.auto_lane_change(ego, False)
            traffic_manager.set_desired_speed(ego, ROUTE_SPEED)
            traffic_manager.set_path(ego, targets)
        cars = spawn_traffic(world, traffic_manager, args.traffic, rng)
        spawned += cars
        if args.weather in ("dusk", "night"):
            for car in [ego] + cars:
                traffic_manager.update_vehicle_lights(car, True)
        if args.weather == "night":
            light = carla.VehicleLightState
            traffic_manager.update_vehicle_lights(ego, False)
            ego.set_light_state(light(light.Position | light.LowBeam | light.HighBeam))
        exposure = NIGHT_EXPOSURE if args.weather == "night" else None
        camera, images = spawn_big_camera(carla, world, ego, exposure)
        sensors.append(camera)

        if not args.no_video:
            raw_path.parent.mkdir(parents=True, exist_ok=True)
            video = cv2.VideoWriter(str(raw_path), cv2.VideoWriter_fourcc(*"MJPG"), 1.0 / FIXED_DELTA, CAMERA_SIZE)
            if not video.isOpened():
                raise RuntimeError(f"cannot write the video {raw_path}")
            video.set(cv2.VIDEOWRITER_PROP_QUALITY, 92)
        print(f"Driving {args.seconds:.0f} simulated seconds ({frames_wanted} frames) with the {args.models} models."
              + ("" if args.no_show else " Press q in the video window to stop early."), flush=True)

        info = {"map": args.map, "weather": args.weather, "models": args.models, "route": args.route,
                "seed": args.seed, "fps": round(1.0 / FIXED_DELTA), "planned": [sign_name(p) for p in planned]}
        run_pipeline(np.zeros((HEIGHT, WIDTH, 3), np.uint8))  # loads the models, so the first frame is not slow
        start = time.perf_counter()
        for number in range(frames_wanted):
            loop_start = time.perf_counter()
            frame_id = world.tick()
            image = image_of(images, frame_id)
            bgr = np.frombuffer(image.raw_data, np.uint8).reshape(CAMERA_SIZE[1], CAMERA_SIZE[0], 4)[:, :, :3]
            bgr = np.ascontiguousarray(bgr)
            rgb = cv2.cvtColor(cv2.resize(bgr, (WIDTH, HEIGHT), interpolation=cv2.INTER_AREA), cv2.COLOR_BGR2RGB)

            t0 = time.perf_counter()
            detections = run_pipeline(rgb)
            out = tracker.update(detections)
            spent = (time.perf_counter() - t0) * 1000.0
            pipeline_ms.append(spent)

            confidence = {track: detections[d].confidence for d, track in out.assignments.items()}
            record = {
                "t": round(number * FIXED_DELTA, 2), "pipeline_fps": round(1000.0 / max(np.mean(pipeline_ms[-20:]), 1e-3)),
                "tracks": [{"id": t.track_id, "box": [t.box.x, t.box.y, t.box.w, t.box.h], "cls": t.announced_class,
                            "conf": round(confidence.get(t.track_id, 0.0), 3)}
                           for t in out.tracks if t.missed == 0 and t.announced_class is not None],
                "announced": [a.track_id for a in out.announcements],
                "signs": signs_in_view(signs, centers, image.transform) if signs else []}
            records.append(record)
            if video is not None:
                video.write(bgr)
            if not args.no_show:
                shown = demo_video.compose(bgr, record, panel, info, names)
                cv2.imshow("CARLA live demo", cv2.resize(shown, (WIDTH, HEIGHT), interpolation=cv2.INTER_AREA))
                if cv2.waitKey(1) & 0xFF == ord("q"):
                    print("Stopped with q.")
                    break
            if args.route == "signs" and ego.is_at_traffic_light():
                light = ego.get_traffic_light()
                if light is not None and light.get_state() == carla.TrafficLightState.Red:
                    light.set_state(carla.TrafficLightState.Green)
            world.get_spectator().set_transform(image.transform)

            loop_ms.append((time.perf_counter() - loop_start) * 1000.0)
            rows.append({"frame": number, "sim_time_s": f"{number * FIXED_DELTA:.2f}",
                         "wall_time_s": f"{time.perf_counter() - start:.3f}", "detections": len(detections),
                         "classes_and_confidence": ";".join(f"{d.class_id}:{d.confidence:.3f}" for d in detections),
                         "pipeline_ms": f"{spent:.2f}", "loop_ms": f"{loop_ms[-1]:.2f}"})
            if (number + 1) % 200 == 0:
                print(f"  {number + 1}/{frames_wanted} frames, loop {1000.0 / np.mean(loop_ms):.1f} FPS", flush=True)
    finally:
        if video is not None:
            video.release()
        if not args.no_show:
            cv2.destroyAllWindows()
        if rows:
            RESULTS.mkdir(parents=True, exist_ok=True)
            with open(log_path, "w", newline="", encoding="utf-8") as f:
                writer = csv.DictWriter(f, fieldnames=FRAME_COLUMNS, lineterminator="\n")
                writer.writeheader()
                writer.writerows(rows)
            if video is not None:
                raw_path.with_suffix(".json").write_text(json.dumps({"info": info, "names": names, "frames": records}),
                                                         encoding="utf-8")
        print("Cleaning up the simulator...", flush=True)
        clean_up(carla, client, world, traffic_manager, sensors, spawned)

    if not rows:
        return
    mean_pipeline = float(np.mean(pipeline_ms))
    pipeline_fps = 1000.0 / mean_pipeline if mean_pipeline > 0 else float("inf")
    loop_fps = 1000.0 / float(np.mean(loop_ms))
    append_rows(RESULTS / "m3_live_fps.csv", FPS_COLUMNS, [{
        "date": datetime.now().strftime("%Y-%m-%d %H:%M"), "models": args.models, "map": args.map,
        "weather": args.weather, "seed": args.seed, "frames": len(rows), "mean_pipeline_ms": f"{mean_pipeline:.2f}",
        "pipeline_fps": f"{pipeline_fps:.1f}", "loop_fps": f"{loop_fps:.1f}", "target_fps": TARGET_FPS,
        "machine": machine_name()}])
    seen = sum(int(r["detections"]) for r in rows)
    print(f"\nFrames: {len(rows)}, detections: {seen}")
    print(f"Pipeline: {mean_pipeline:.1f} ms per frame = {pipeline_fps:.1f} FPS")
    print(f"Loop (CARLA + pipeline + drawing + video): {loop_fps:.1f} FPS (target {TARGET_FPS:.0f})")
    if loop_fps < TARGET_FPS:
        share = mean_pipeline / float(np.mean(loop_ms))
        print(f"Below the target. The pipeline takes {share:.0%} of each loop; the rest is CARLA rendering, "
              "drawing and video writing.")
    print(f"Log: {log_path}")
    print(f"Signs announced: {sum(len(r['announced']) for r in records)}")
    if video is not None:
        print("Making the finished video...", flush=True)
        demo_video.render(raw_path, video_path)
        print(f"Video: {video_path}")


def main() -> None:
    args = parse_args()
    faulthandler.enable()
    try:
        import cv2  # noqa: F401  (checked before driving)

        run(args)
    except ImportError as err:
        sys.exit(f"Missing package ({err}).\nActivate the CARLA environment, then: "
                 "python -m pip install -r carla_sim/requirements.txt")
    except KeyboardInterrupt:
        sys.exit("Stopped by the user.")
    except queue.Empty:
        sys.exit("STOPPED: no camera image arrived for 30 s. Restart CARLA and run again.")
    except RuntimeError as err:
        sys.exit(f"STOPPED: {err}\nRestart CARLA and run again.")
    print("DONE.")


if __name__ == "__main__":
    main()
