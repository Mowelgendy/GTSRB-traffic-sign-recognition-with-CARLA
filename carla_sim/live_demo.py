"""Live test: drive in CARLA, run the sign pipeline on every camera frame, show and record it (issue M3-06).

Start the CARLA server first, then run from the repository root:

    python -m carla_sim.live_demo                          # dummy models, Town15, clear, 60 s
    python -m carla_sim.live_demo --weather night --seconds 30
    python -m carla_sim.live_demo --models real            # phase 3: the real detector and classifier

--models dummy uses common.dummies.run_pipeline (fake results, no weights needed).
--models real uses detector.pipeline.run_pipeline (Member 2) with the real classifier (Member 1).
It needs torch, ultralytics, detector/weights/best.pt and classifier/weights/best.pt, and stops
with a clear message if one is missing. Nothing in common/ is changed; only the interface is called.

The car drives on the traffic manager's autopilot, obeys traffic lights and shares the road with
other cars. The simulation runs in synchronous mode at 20 steps per simulated second, so the
recorded video plays at real speed whatever the speed of the computer.

Outputs:
    data/videos/live_<models>_<map>_<weather>_s<seed>.mp4     the video (never committed)
    report/results/m3_live_<models>_<map>_<weather>_s<seed>.csv   one row per frame
    report/results/m3_live_fps.csv                           one row per run (appended)

Two speeds are reported: pipeline FPS (run_pipeline alone) and loop FPS (everything: waiting
for CARLA, the pipeline, drawing, showing and writing the video).
"""
from __future__ import annotations

import argparse
import csv
import faulthandler
import platform
import queue
import random
import sys
import time
from datetime import datetime
from pathlib import Path

import numpy as np

from carla_sim.collect import (HEIGHT, WIDTH, append_rows, clean_up, image_of, read_csv, spawn_camera,
                               spawn_traffic, weather_presets)
from carla_sim.inspect_signs import CLASS_MAP_PATH
from carla_sim.test_connection import FIXED_DELTA, connect, load_map

REPO_ROOT = Path(__file__).resolve().parent.parent
RESULTS = REPO_ROOT / "report" / "results"
VIDEOS = REPO_ROOT / "data" / "videos"
TARGET_FPS = 10.0
FRAME_COLUMNS = ["frame", "sim_time_s", "wall_time_s", "detections", "classes_and_confidence", "pipeline_ms",
                 "loop_ms"]
FPS_COLUMNS = ["date", "models", "map", "weather", "seed", "frames", "mean_pipeline_ms", "pipeline_fps",
               "loop_fps", "target_fps", "machine"]
NIGHT_EXPOSURE = 4.0  # the night setting chosen in M3-04 (headlights, high beams, exposure +4)


def parse_args() -> argparse.Namespace:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--models", choices=["dummy", "real"], default="dummy", help="which pipeline (default: dummy)")
    ap.add_argument("--map", default="Town15", help="map to drive in (default: Town15, the test town)")
    ap.add_argument("--weather", choices=["clear", "cloudy", "rain", "fog", "dusk", "night"], default="clear")
    ap.add_argument("--seconds", type=float, default=60.0, help="simulated seconds to drive (default: 60)")
    ap.add_argument("--seed", type=int, default=42, help="start place and traffic (default: 42)")
    ap.add_argument("--traffic", type=int, default=20, help="other cars on the road (default: 20)")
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


# ---------------------------------------------------------------- drawing
def draw(cv2, bgr: np.ndarray, detections, names: dict[int, str], info: str) -> np.ndarray:
    for d in detections:
        b = d.box
        cv2.rectangle(bgr, (b.x, b.y), (b.x + b.w, b.y + b.h), (0, 0, 255), 2)
        text = f"{names.get(d.class_id, d.class_id)} {d.confidence:.0%}"
        (tw, th), _ = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, 0.6, 2)
        ty = max(th + 6, b.y - 6)
        cv2.rectangle(bgr, (b.x, ty - th - 5), (b.x + tw + 6, ty + 3), (0, 0, 255), -1)
        cv2.putText(bgr, text, (b.x + 3, ty - 1), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2, cv2.LINE_AA)
    cv2.rectangle(bgr, (0, 0), (WIDTH, 30), (0, 0, 0), -1)
    cv2.putText(bgr, info, (8, 21), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 1, cv2.LINE_AA)
    return bgr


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

    run_pipeline = load_pipeline(args.models)
    names = class_names()
    name = f"{args.models}_{args.map}_{args.weather}_s{args.seed}"
    log_path = RESULTS / f"m3_live_{name}.csv"
    video_path = VIDEOS / f"live_{name}.mp4"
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

    traffic_manager = client.get_trafficmanager()
    spawned, sensors, video = [], [], None
    rows, pipeline_ms, loop_ms = [], [], []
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
        ego = next((v for v in (world.try_spawn_actor(blueprint, p) for p in spawn_points) if v is not None), None)
        if ego is None:
            raise RuntimeError("could not spawn the car")
        spawned.append(ego)
        ego.set_autopilot(True, traffic_manager.get_port())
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
        camera, images = spawn_camera(carla, world, "sensor.camera.rgb", ego, exposure)
        sensors.append(camera)

        if not args.no_video:
            VIDEOS.mkdir(parents=True, exist_ok=True)
            video = cv2.VideoWriter(str(video_path), cv2.VideoWriter_fourcc(*"mp4v"), 1.0 / FIXED_DELTA,
                                    (WIDTH, HEIGHT))
            if not video.isOpened():
                raise RuntimeError(f"cannot write the video {video_path}")
        print(f"Driving {args.seconds:.0f} simulated seconds ({frames_wanted} frames) with the {args.models} models."
              + ("" if args.no_show else " Press q in the video window to stop early."), flush=True)

        start = time.perf_counter()
        for number in range(frames_wanted):
            loop_start = time.perf_counter()
            frame_id = world.tick()
            image = image_of(images, frame_id)
            bgra = np.frombuffer(image.raw_data, np.uint8).reshape(HEIGHT, WIDTH, 4)
            rgb = np.ascontiguousarray(bgra[:, :, 2::-1])

            t0 = time.perf_counter()
            detections = run_pipeline(rgb)
            spent = (time.perf_counter() - t0) * 1000.0
            pipeline_ms.append(spent)

            if video is not None or not args.no_show:
                fps_now = 1000.0 / np.mean(loop_ms[-20:]) if loop_ms else 0.0
                info = (f"{args.models} models | {args.map} {args.weather} | t={number * FIXED_DELTA:5.1f} s | "
                        f"{len(detections)} signs | pipeline {spent:5.1f} ms | loop {fps_now:4.1f} FPS")
                shown = draw(cv2, np.ascontiguousarray(bgra[:, :, :3]), detections, names, info)
                if video is not None:
                    video.write(shown)
                if not args.no_show:
                    cv2.imshow("CARLA live demo", shown)
                    if cv2.waitKey(1) & 0xFF == ord("q"):
                        print("Stopped with q.")
                        break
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
    if video is not None:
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
