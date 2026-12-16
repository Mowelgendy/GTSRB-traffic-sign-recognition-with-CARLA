"""Check that CARLA works: connect, load a map, spawn a car, tick, clean up (issue M3-01).

Start the CARLA server first, then run from the repository root:

    python -m carla_sim.test_connection
    python -m carla_sim.test_connection --map Town03 --ticks 400

The car is always destroyed and the simulator settings are always restored at the
end, so the script can be run again and again on the same server.
"""
from __future__ import annotations

import argparse
import random
import sys
import time

FIXED_DELTA = 0.05  # seconds of simulated time per tick (20 ticks per second)
POLL_TIMEOUT = 10.0  # seconds one "are you ready?" request may take
LOAD_REQUEST_TIMEOUT = 60.0  # seconds the load request itself may take before polling starts


def parse_args() -> argparse.Namespace:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--host", default="localhost", help="server address (default: localhost)")
    ap.add_argument("--port", type=int, default=2000, help="server port (default: 2000)")
    ap.add_argument("--timeout", type=float, default=240.0,
                    help="longest wait in seconds for the server, and for the map to load (default: 240)")
    ap.add_argument("--map", default="Town01", help="map to load (default: Town01)")
    ap.add_argument("--vehicle", default="vehicle.tesla.model3", help="vehicle blueprint to spawn")
    ap.add_argument("--ticks", type=int, default=200,
                    help="simulation steps to run, 20 per second (default: 200, about 10 seconds)")
    ap.add_argument("--seed", type=int, default=42, help="seed for the choice of spawn point (default: 42)")
    args = ap.parse_args()
    if args.ticks < 1:
        ap.error("--ticks must be at least 1")
    return args


def map_name(world) -> str:
    """Short name of the loaded map, for example Town01."""
    return world.get_map().name.split("/")[-1]


def connect(carla, args: argparse.Namespace):
    """Return a client as soon as the server answers, waiting up to --timeout seconds."""
    start = time.time()
    while True:
        client = carla.Client(args.host, args.port)
        client.set_timeout(POLL_TIMEOUT)
        try:
            client.get_server_version()
            print(f"Connected after {time.time() - start:.0f} s.")
            return client
        except RuntimeError:
            waited = time.time() - start
            if waited >= args.timeout:
                raise
            print(f"Waiting for the CARLA server... {waited:.0f} s")
            time.sleep(1.0)


def load_map(carla, client, args: argparse.Namespace):
    """Make sure the map --map is loaded. Returns (client, world).

    Loading can take longer than one request is allowed to. The server keeps loading
    after such a time-out, so ask again until the map is there or --timeout is over.
    """
    client.set_timeout(args.timeout)
    current = map_name(client.get_world())
    print(f"Current map: {current}")
    if current == args.map:
        print("This map is already loaded.")
        return client, client.get_world()

    available = sorted({path.split("/")[-1] for path in client.get_available_maps()})
    if args.map not in available:
        sys.exit(f"Map '{args.map}' is not installed. Available maps: {', '.join(available)}")

    print(f"Loading map {args.map} (this can take a few minutes, do not close CARLA)...")
    start = time.time()
    client.set_timeout(min(LOAD_REQUEST_TIMEOUT, args.timeout))
    try:
        world = client.load_world(args.map)
    except RuntimeError:
        world = None
    while world is None:
        waited = time.time() - start
        if waited >= args.timeout:
            raise RuntimeError(f"map {args.map} was not loaded after {waited:.0f} s")
        print(f"Still loading... {waited:.0f} s")
        time.sleep(1.0)
        client = carla.Client(args.host, args.port)
        client.set_timeout(POLL_TIMEOUT)
        try:
            candidate = client.get_world()
            if map_name(candidate) == args.map:
                world = candidate
        except RuntimeError:
            pass
    client.set_timeout(args.timeout)
    print(f"Map loaded: {map_name(world)} after {time.time() - start:.0f} s")
    return client, world


def spawn_vehicle(world, blueprint_id: str, seed: int):
    """Spawn one vehicle at the first free spawn point, in a seeded random order."""
    blueprint = world.get_blueprint_library().find(blueprint_id)
    spawn_points = world.get_map().get_spawn_points()
    print(f"Spawn points in this map: {len(spawn_points)}")
    random.Random(seed).shuffle(spawn_points)
    for spawn_point in spawn_points:
        vehicle = world.try_spawn_actor(blueprint, spawn_point)
        if vehicle is not None:
            return vehicle, spawn_point
    raise RuntimeError("could not spawn the vehicle: every spawn point is occupied")


def look_at(carla, world, transform) -> None:
    """Put the simulator window's view behind and above `transform`, looking down at it."""
    back = transform.get_forward_vector()
    location = carla.Location(x=transform.location.x - 8.0 * back.x,
                              y=transform.location.y - 8.0 * back.y,
                              z=transform.location.z + 4.0)
    rotation = carla.Rotation(pitch=-20.0, yaw=transform.rotation.yaw)
    world.get_spectator().set_transform(carla.Transform(location, rotation))


def run(args: argparse.Namespace) -> None:
    import carla  # imported here so that --help works without CARLA installed

    client = connect(carla, args)
    server_version, client_version = client.get_server_version(), client.get_client_version()
    print(f"Server version: {server_version}")
    print(f"Client version: {client_version}")
    if server_version != client_version:
        sys.exit("The versions differ. Install the Python package with the server's version.")

    client, world = load_map(carla, client, args)

    # Restored at the end. Asynchronous on purpose: a script killed earlier may have
    # left the server in synchronous mode, where it stays frozen.
    original_settings = world.get_settings()
    original_settings.synchronous_mode = False
    original_settings.fixed_delta_seconds = None
    vehicle = None
    try:
        # Synchronous mode: the server only moves forward when this script calls tick().
        settings = world.get_settings()
        settings.synchronous_mode = True
        settings.fixed_delta_seconds = FIXED_DELTA
        world.apply_settings(settings)

        vehicle, spawn_point = spawn_vehicle(world, args.vehicle, args.seed)
        look_at(carla, world, spawn_point)
        print(f"Vehicle spawned: {vehicle.type_id} (id {vehicle.id})")

        print(f"Ticking {args.ticks} times. Look at the CARLA window now.")
        for i in range(1, args.ticks + 1):
            frame = world.tick()
            if i == 1 or i == args.ticks:
                loc = vehicle.get_location()
                print(f"  tick {i:4d} (frame {frame}): x={loc.x:.2f} y={loc.y:.2f} z={loc.z:.2f}")
            time.sleep(FIXED_DELTA)  # about real time, so the car can be seen
    finally:
        # Settings first: if they are not restored, the server stays frozen.
        try:
            world.apply_settings(original_settings)
        finally:
            if vehicle is not None:
                destroyed = vehicle.destroy()
                print("Vehicle destroyed." if destroyed else "WARNING: the vehicle was not destroyed.")


def main() -> None:
    args = parse_args()
    try:
        run(args)
    except ImportError as err:
        sys.exit(f"Cannot import carla ({err}).\nActivate the CARLA environment, then: "
                 "python -m pip install -r carla_sim/requirements.txt")
    except KeyboardInterrupt:
        sys.exit("Stopped by the user.")
    except (RuntimeError, IndexError) as err:
        sys.exit(f"TEST FAILED: {err}\nIs the CARLA server running on {args.host}:{args.port}?")
    print("TEST PASSED: connected, loaded a map, spawned a car, ticked and cleaned up.")


if __name__ == "__main__":
    main()
