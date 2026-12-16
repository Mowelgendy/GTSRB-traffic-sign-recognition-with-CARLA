# CARLA simulation (Member 3)

Runs the CARLA simulator for the project: sign inventory, labeled dataset, live test and the sim-to-real experiments.

## Versions

| What | Version |
|---|---|
| CARLA server | 0.9.16 (Windows package) |
| CARLA Python package | 0.9.16 (must equal the server version) |
| Python | 3.12.10 |
| Tested on | Windows 11, NVIDIA RTX 4060 Laptop GPU (8 GB), 32 GB RAM |

CARLA has its own Python environment and its own `requirements.txt`, separate from the root one used by Members 1 and 2.

## Files

| File | What it does |
|---|---|
| `requirements.txt` | Python packages for the CARLA environment. |
| `test_connection.py` | Connects to the server, loads a map, spawns a car, ticks, prints its location and destroys it. |

## Install

1. Download the Windows package of CARLA 0.9.16 from https://github.com/carla-simulator/carla/releases/tag/0.9.16 and extract it to `C:\CARLA`, so that `C:\CARLA\CarlaUE4.exe` exists.
2. Install Python 3.12.
3. Create the environment **outside** the repository (PowerShell):

   ```powershell
   mkdir $HOME\CARLA_Project
   py -3.12 -m venv $HOME\CARLA_Project\carla_env
   ```

4. Activate it and install the packages, from the repository root:

   ```powershell
   & "$HOME\CARLA_Project\carla_env\Scripts\Activate.ps1"
   python -m pip install -r carla_sim/requirements.txt
   ```

## Start the server

Double-click `C:\CARLA\CarlaUE4.exe`, or in PowerShell:

```powershell
& "C:\CARLA\CarlaUE4.exe"
```

Wait until the city is visible. The server listens on `localhost:2000`. On a weak GPU, start it in low quality:

```powershell
& "C:\CARLA\CarlaUE4.exe" -quality-level=Low
```

## Test the installation

With the server running and the environment activated, from the repository root:

```powershell
python -m carla_sim.test_connection
```

A Tesla Model 3 is visible in the CARLA window for about 10 seconds, and the last line printed is `TEST PASSED`. Options: `--map`, `--vehicle`, `--ticks`, `--seed`, `--host`, `--port`, `--timeout`.

## Known problems

- **The simulator stopped answering.** Once, loading Town01 did not finish within 60 seconds and the script stopped with `time-out of 60000ms while waiting for the simulator`. The next run could not connect at all. The cause was not found. What worked: close CARLA completely (end every `CarlaUE4` process in Task Manager), start it again, wait until the city is visible and rerun the script. Town01 then loaded in 11 seconds. `test_connection.py` now also waits longer, up to `--timeout` seconds (default 240) for the server and again for the map.

Good to know:

- Start the server before running any script, otherwise the script stops with a time-out error.
- If a script is killed while it runs, the CARLA window can stay frozen, because the server is still waiting for the next tick. Restart the server.

## Data

The CARLA dataset is not in git. It goes in the `Carla data/` folder of the shared Drive: https://drive.google.com/drive/folders/1KQEfQ0OXF5Id-ErJ451UJvRxITddxqTJ?usp=drive_link
