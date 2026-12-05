# NARP: dual Kinova Gen3 lite console, digital twin and fleet telemetry

Hackathon project (Alloy Robotics x OpenAI Physical AI Hackathon, 5 Dec 2026). This repo contains:

- A web console that drives two **Kinova Gen3 lite** arms from one place.
- A **Luxonis OAK-D Lite** depth camera with on-device object detection.
- A **MuJoCo digital twin** of the workspace, driven by the real arms' joint angles.
- Telemetry and fleet-registry export to **Alloy**.

The team's problem framing is in `PLAN.md` and `test.md`.

```
 Browser (http://127.0.0.1:8000)
   │  WebSocket: state @30 Hz, commands
   ▼
 webui/server.py  (FastAPI, Python 3.14 venv ~/kvenv)
   ├─ Arm A  192.168.1.10 ─┐  Kortex API: TCP 10000 commands, UDP 10001 feedback @100 Hz
   ├─ Arm B  192.168.1.11 ─┘  (B reached through a NAT alias, see "Two arms over micro-USB")
   ├─ registry, safety checks, waypoints/sequences, recorder (JSONL)
   └─ spawns ▼
 narp/camera_server.py  (port 8001, Python 3.12 venv ~/narp312, owns the OAK-D)
   RGB + aligned stereo depth, MJPEG streams, point cloud, YOLO detections, objects on the table
 narp/mujoco_twin.py    (port 8002, Python 3.12, MuJoCo + EGL, started automatically)
   two Gen3 lite URDFs posed from the console's live state, point cloud, objects, goal; MJPEG view
 narp/alloy_export.py, narp/alloy_registry.py  → Alloy (MCAP upload, SQL-queryable)
```

## Hardware

| Device | Notes |
|---|---|
| 2 × Kinova Gen3 lite (6-DoF, 2-finger gripper) | Reach 0.76 m, shoulder 0.243 m above the base. Each is connected by micro-USB (RNDIS), and each one's address is fixed at 192.168.1.10 on its own link. |
| Luxonis OAK-D Lite | USB 3. RGB IMX214 plus OV7251 stereo pair (7.5 cm baseline). |

## Setup

### 1. Python environments

Kortex needs the pure-Python protobuf 3.20.3. DepthAI and MediaPipe need Python ≤ 3.12. So there are two virtual environments:

```bash
# console (any recent Python; tested on 3.14)
python -m venv ~/kvenv
~/kvenv/bin/pip install fastapi uvicorn websockets numpy protobuf==3.20.3
~/kvenv/bin/pip install --no-deps kortex_api-2.6.0.post3-py3-none-any.whl   # from Kinova's artifactory

# camera / capture / Alloy (Python 3.12)
python3.12 -m venv ~/narp312
~/narp312/bin/pip install depthai opencv-python numpy fastapi uvicorn websockets mediapipe mcap alloy-sdk mujoco
```

`webui/registry.py` finds the 3.12 interpreter through `NARP_PY` (default `~/narp312/bin/python`).

### 2. Two arms over micro-USB (same IP)

Every Gen3 lite answers at `192.168.1.10` over micro-USB, and that address can't be changed. The script gives the second arm an alias on the laptop side (policy routing plus nftables DNAT/SNAT):

```bash
sudo scripts/kinova_usb_alias.sh up      # Arm B becomes reachable at 192.168.1.11
sudo scripts/kinova_usb_alias.sh down
```

The script selects the arm by MAC address. Re-run it after re-plugging. `scripts/kinova_set_ip.py` changes the *ethernet* IP and has no effect on USB.

### 3. Alloy credentials

Put these in `.env` (gitignored):

```
ALLOY_API_KEY=...
ALLOY_DATA_URL=https://data.usealloy.ai
```

### 4. Detector model

The first camera start downloads `yolov6-nano` (COCO) from the Luxonis model zoo into `models/depthai/`. After that it works offline. If the download fails, the camera still runs and the object list falls back to depth and colour segmentation.

## Run

```bash
cd NARP-ALLOY-HACKATON
~/kvenv/bin/python -m uvicorn webui.server:app --host 127.0.0.1 --port 8000
# open http://127.0.0.1:8000, then press "Start camera" in the Live camera panel
```

Environment variables: `ARM_A_IP` (default `.10`), `ARM_B_IP` (default `.11`), `CAM_PORT` (default `8001`).

## Using the console

**Header:** link status, live tool-to-tool clearance, **Record**, **STOP ALL** (Space key) and **E-STOP**.

1. **Discover & Register:**
   - Scans for Kortex controllers and OAK cameras.
   - Records identity, firmware, joints, sensors and limits in `webui/registry.json`.
   - Each robot's `base_pose` `[x, y, z, yaw°]` is in the shared world frame: origin on the table between the arms, z up, x from Arm A towards Arm B.
   - **Push registry to Alloy** uploads `/fleet/robots` and `/fleet/sensors`.
2. **Digital twin (MuJoCo):**
   - A MuJoCo scene with two copies of the Gen3 lite URDF (`kortex_description/`, from the team fork's MuJoCo demo). Each arm is posed from its live joint angles and gripper position, at its registered base pose.
   - The MuJoCo model matches the arms' own kinematics to 0.003 mm.
   - Shows the OAK-D point cloud, detected objects (boxes) and the camera, all placed using the camera calibration.
   - Overlays: clearance spheres around the tools (red when violated), optional reach domes, pending targets.
   - **Arm mesh gap:** MuJoCo computes the true mesh-to-mesh distance between the two arms and names the closest pair of links.
   - **Views:** Iso, Front, Side, Top or Camera POV. Drag to orbit, shift-drag to pan, scroll to zoom.
   - **Which arm?** Click in the twin, or type x y z. The arbiter (from the fork's `cli.py`, using the real Gen3 lite reach) lists the arms that can reach the goal and picks the nearer one. The goal sphere takes that arm's colour, or red if neither can reach it.
   - The twin renders on the server, headless with EGL, only while someone is watching. Set `NARP_TWIN=0` to stop it starting automatically; its log is `webui/twin.log`.
3. **Coordinate:**
   - Press-to-step moves (not hold-to-jog). Presses during a motion add to the current target.
   - You can choose the step size (presets, or custom mm and °), the speed, mirror mode, gripper, Home, and copy joints A↔B.
4. **Live camera:**
   - RGB, depth or blend MJPEG at 30 fps.
   - Click a pixel to read its depth and 3D position.
5. **Waypoints and sequences:** save both arms' joints together and replay them in sync.
6. **Record:** writes `webui/recordings/run_*.jsonl` at 100 Hz per arm. Upload it with:
   ```bash
   ~/narp312/bin/python -m narp.alloy_export webui/recordings/run_XXXX.jsonl
   ```

### Safety model

Every motion command is checked before it is sent:
- The predicted tool position must be above the floor limit (`z_min`, 3 cm).
- It must be within reach of the shoulder.
- The tool-to-tool distance in the world frame must stay ≥ `min_clearance` (0.20 m). Moves that increase the distance are always allowed.

Limits are per robot in the registry. These checks use the registered **base poses**, so keep those correct: measure them, or calibrate (below).

### Camera ↔ arm calibration

Nothing about the camera position is hard-coded. The defaults in `registry.py` are placeholders, marked "not measured".

- **Click calibration (UI, available now):**
  1. Tick *calibration click mode* and pick an arm.
  2. Choose *Shoulder*, *Elbow*, *Wrist* or *Fingertips*, then click that joint in the camera image. Each click pairs a depth point with that joint's position from the arm's kinematics, so no arm motion is needed.
  3. Collect 6 or more points per arm, then **Solve & save**. This writes `T_world_cam` and the measured base poses into the registry.
- **Automatic calibration (`webui/autocal.py`, not yet wired into the UI, see Status):**
  - Takes one depth frame plus the arms' live joint angles.
  - Finds the table plane with RANSAC, then fits both arm meshes to the depth image over position and yaw.
  - It then refines and checks A/B identity by scoring the swapped assignment.
  - Tested on the real rig: about 98% fit, 15 mm rms, about 6–9 s. It returns camera pose, base poses and base separation.

### Object detection

`GET http://127.0.0.1:8001/objects` (about 4 Hz, computed only while someone is polling) returns objects on the table:

- **Named objects:** on-device YOLO (COCO classes), mapped into the 640×360 view and given 3D positions from depth. It finds the transparent water bottle that stereo depth misses.
- **Unnamed objects:** depth + colour segmentation. This finds anything standing above the table plane, or flat patches whose colour differs from the table. Arms are masked out using capsules from the console when the camera is calibrated. Otherwise tall blobs at the table edge (arm bases) are dropped.
- Each object has: label, confidence, bbox, height above the table, and its centre in camera and (when calibrated) world coordinates.

### Sample bimanual demos (`webui/demos.py`)

Four demos parameterised by the **distance between the bases**:
- `mirror_wave`
- `handover` (contact-free)
- `box_hold` (two-handed carry)
- `alternate_reach` (one arm in the shared zone at a time)

How a plan is built and checked:
- Keyframes are defined relative to the two bases and clamped so each tool stays on its own side of the midplane.
- They are solved with a local IK (exact Gen3 lite kinematics, joint limits, solution closest to the previous pose) and executed as joint moves.
- Before anything moves, each plan is checked along every segment. Both arms are modelled as link capsules, and every sample of A's segment is compared with every sample of B's, so the check doesn't depend on timing.
- The checks: link-to-link gap ≥ 6 cm, tool gap ≥ clearance, links above the table, targets reachable.

`separated_poses(current, d)` moves the two bases to distance `d` along their current axis.

```python
from webui import demos
from webui.registry import DEFAULT_LIMITS
d = 1.0
plan = demos.plan("handover", {"A": [-d/2, 0, 0, 0], "B": [d/2, 0, 0, 180]},
                  {"A": DEFAULT_LIMITS, "B": DEFAULT_LIMITS})
print(plan["ok"], plan["issues"], plan["min_arm_gap_m"])
```

Before the last keyframe/IK revision, `mirror_wave`, `handover` and `alternate_reach` validated at d = 1.0 m. Close separations (≤ 0.8 m) mostly failed: no IK solution, or arms swinging into each other. The current revision (more IK seeds, 45°/down fallbacks) **has not been re-validated yet**. The planner refuses unsafe plans rather than running them.

## Collection tasks: allocate, rehearse, commit

The **Collection task** panel moves an object from a pick point P to a drop point D. Whichever arm can do the task best does it, or both arms do it together.

**1 · Plan** (`webui/tasks.py`):
- **Reachability.** Each point is classed as *A only*, *B only*, *overlap* or *neither*. The check uses real IK for a top-down grasp (exact Gen3 lite kinematics, joint limits) plus the registry reach envelope.
- **Rules:**

  | Pick / drop | Result |
  |---|---|
  | Only Arm A reaches them | Arm A |
  | Only Arm B reaches them | Arm B |
  | Different exclusive zones (cross-zone) | Handover: the holder picks, positions and holds the object at a boundary point both arms reach; the other arm grasps it, the holder releases and parks, the receiver places it |
  | Both in the shared zone | Every feasible strategy (solo A, solo B, A→B, B→A) is costed by estimated execution time from the arms' current joints; the fastest wins |
  | Either outside both arms' reach | Refused |

- **Mutual exclusion.** Exactly one arm moves at a time, and the idle arm parks out of the shared zone first.
- **Collision checks.** Every move is checked as a swept path: link capsules of the moving arm against the stationary one, plus table clearance. Handover approach and retreat are the only steps where the grippers may be close; they run at half speed.
- **Assumption for handovers.** The receiver grips the object 10 cm from where the holder grips it, so a handover needs an object at least about 14 cm long, such as a bottle.

**2 · Simulate** (`narp/sandbox_sim.py`, port 8003, started on demand):
- A separate MuJoCo scene, not the live twin. It never follows or moves the robots.
- It replays the plan step by step from the plan's start joints, carrying a simulated object.
- It checks, independently of the planner's capsule model:
  - arm-to-arm **mesh** contact at every frame
  - arm-to-table contact
  - that every grasp finds the object and the handover passes it
  - that the object ends within 3 cm of D
- Tested: solo and handover plans pass with the object placed within 1 mm. A deliberately broken plan (Arm B left in the shared zone) was caught: 41 contacts, Arm A's gripper against Arm B's forearm.

**3 · Commit.** The console sends a plan to the arms only if all of these hold:
- the sandbox passed *that exact plan* (matching plan id)
- both arms are connected and still within 3° of the plan's start joints
- the base poses haven't changed
- no other motion is running

Otherwise it says what to redo. **Stop** and **E-stop** abort a running task and stop both arms.

**🎲 Random task** is for demos. Choose a scenario (*Arm A only*, *Arm B only*, *cross-zone handover*, *shared zone* or *any*). It samples pick and drop points on the table that fit the scenario, keeps only ones whose plan is safe and whose zones match, fills in the fields, and runs the sandbox straight away. Top-down grasps at table height reach 0.52 m from the base (measured), so a *shared zone* exists only when the bases are less than about 1.04 m apart; otherwise the button explains why.

If an arm is offline, the plan assumes it starts parked. You can simulate such a plan, but you can't commit it.

## Simulation campaign → Alloy analysis

The **Simulation campaign → Alloy** panel (or the `campaign_run` command) rehearses N random collection tasks in the sandbox simulation. It mixes every scenario that's possible at the current base separation with joint speeds from 15 to 35 °/s. The robots never move. It then:

1. **Logs everything as MCAP** (`narp/alloy_campaign.py`). Topics:
   - `/sim/trial`: one per trial.
   - `/sim/candidate`: every strategy the allocator costed.
   - `/sim/step`: one per step, with its phase, duration, and the planner's capsule gap next to the sandbox's mesh gap.
   - `/sim/frame`: both arms' joints and tool points, mesh gap and the object, every 0.1 s of task time.
   - `/sim/attempt`: every random task sample.
2. **Uploads** to Alloy at `narp/sim/<campaign_id>/`. Storage v1 accepts only `.mcap` files plus `.json`/`.yaml` sidecars.
3. **Analyses it with SQL in Alloy** (`alloy.mesh.messages`, `get_field(data, …)`, filtered to the campaign's file). It writes `report.md` (ranked improvements with the evidence) and `analysis.json` (results and the exact SQL), and uploads the report next to the data.

The report opens from the panel (`/campaign/report`). Local copies are in `data/alloy/sim_<stamp>/`, including `trials.jsonl` and the full traces. To re-run only the analysis: `~/narp312/bin/python -m narp.alloy_campaign data/alloy/sim_<stamp> --analyse-only`.

The sandbox checks collisions every 0.1 s of task time whatever the playback speed. Arm-to-arm mesh distances are exact up to 1 m.

## Troubleshooting: commands refused or timing out

- **After replugging or power-cycling an arm, re-run `sudo scripts/kinova_usb_alias.sh up`.** Otherwise the alias can keep pointing `192.168.1.11` at the *same* arm as `192.168.1.10`. Then both console slots drive one robot: one gets `SESSION_NOT_IN_CONTROL`, the other times out. Both arms' USB links must have an IPv4 address first (`ip -br addr`); bring a link up with `nmcli device connect <if>` or by replugging.
- **The console checks identity.** On connect it reads each arm's serial number. It refuses a slot whose arm isn't the one registered for that slot, or that is the same physical arm as the other slot, and shows why in the arm panel and the event log.
- **Control.** Only one client can control an arm. If the Kinova Web App or the gamepad takes control, the console asks for it back once (it re-asserts servoing, then reconnects if needed). If that fails it says so: close the Web App or release the gamepad.
- **Commit preflight.** Before any motion, *Commit to robots* sends both grippers a command to the position they're already at. If either arm refuses or doesn't answer, nothing moves.

## Performance notes

- **Camera service: about 380% → about 75% CPU.** OpenBLAS and OpenCV were spinning one worker per core. Thread counts are now capped, the queue is drained to the newest frame (no lag), and the depth preset is `FAST_DENSITY`. That preset is denser on low-texture wood and leaves room on the camera for YOLO. A host-side median filter removes streaks.
- **Console:** each Kortex TCP request takes about 25 ms (arm side). UDP feedback takes about 1.4 ms. Feedback polling at 2 × 100 Hz costs about 35% of one core in pure-Python protobuf.
- **Remaining easy wins (not done yet):**
  - Redraw the 2D views only when new state arrives.
- Joint steps now use the local FK (`webui/kinematics.py`) for their safety check instead of a request to the arm, which saves one round trip per step.

## Repository map

| Path | What |
|---|---|
| `webui/server.py` | FastAPI console: arm threads, safety, commands, snapshot broadcast, camera and twin process manager, arbiter, calibration |
| `webui/arm.py` | One Kortex connection: feedback poll, moves, steps, gripper, arm-side FK/IK |
| `webui/kinematics.py` | Exact Gen3 lite FK, link frames, mesh sampling, collision capsules |
| `webui/registry.py` | Discovery, registry entries, default poses and limits |
| `webui/calib.py` | Click calibration (Kabsch) and world-frame construction |
| `webui/autocal.py` | Automatic depth-model calibration |
| `webui/demos.py` | Collision-checked bimanual demo planner; shared IK |
| `webui/tasks.py` | Collection-task allocator (zones, solo/handover strategies, cost, collision checks) |
| `narp/sandbox_sim.py` | Sandbox MuJoCo rehearsal of a plan before it is committed; `/trace` sampled state |
| `webui/campaign.py` | Runs N random tasks through the sandbox and collects results |
| `narp/alloy_campaign.py` | Campaign → MCAP → Alloy upload → SQL analysis → improvement report |
| `webui/static/index.html` | The console UI |
| `narp/mujoco_twin.py` | MuJoCo twin service: scene, live state, overlays, arm mesh gap, views, picking |
| `kortex_description/` | Gen3 lite + 2-finger gripper URDF and meshes (Kinova ros2_kortex, via the team fork) |
| `narp/camera_server.py` | OAK-D service: streams, depth, cloud, depth.bin, objects |
| `narp/capture.py` | OAK pipeline (+YOLO); human-demo recorder with MediaPipe pose/hands |
| `narp/scene.py` | Shared numpy geometry: planes, RANSAC, segment distances |
| `narp/alloy_export.py` / `alloy_registry.py` | Recording → MCAP → Alloy; fleet registry → Alloy |
| `scripts/` | Micro-USB alias for the second arm, ethernet IP setter |

## Status

**Done and verified on hardware:**
- Both arms stream; each is reachable at its own IP.
- Registry and Alloy push and query.
- Safety refusals.
- The MuJoCo twin renders both arms from live data; its model matches the arms' kinematics to 0.003 mm.
- Camera at 30 fps.
- YOLO detection and the objects endpoint.
- Auto-calibration on a real frame.

**Written but not yet connected to the server/UI:**
- Auto-calibration command and a "camera moved" button.
- An editable 6-DoF camera pose.
- Pushing the arm-capsule context to the camera.
- Showing objects on the camera image (they already appear in the twin).
- A demo planner panel with a base-separation input, preview in the twin, and run/stop.
- Also: re-registering the camera currently drops its stored `T_world_cam`. `camera_entry` should keep the previous calibration fields.

**Never tested on hardware:**
- Executing the demos, and step moves.
- Which way the twin's gripper fingers open.

**Blocked:** Antioch simulation, because the org activation was denied.

## Credits

The MuJoCo twin started from the `Mujo Demo` in the team fork (github.com/Prajiet103/NARP-ALLOY-HACKATON): its Gen3 lite URDF, the two-arm `MjSpec` scene and the arbiter rule. That demo used simulated joint streams, a fixed Arm B pose and an approximate reach envelope. Here it is driven by the real arms and the registry.
