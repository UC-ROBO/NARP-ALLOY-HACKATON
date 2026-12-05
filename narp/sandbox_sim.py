"""Sandbox simulation: rehearse a task plan in MuJoCo before it is committed to the real arms.

Separate from the live twin (narp/mujoco_twin.py): it never follows the real robots. It loads the same
Gen3 lite scene, places the bases where the plan says, starts both arms at the plan's start joints, then
replays every step (one arm moving at a time, joint-space interpolation like the Kinova joint moves) at a
chosen speed-up, carrying a simulated object between the grippers.

It checks, independently of the planner's capsule model, using the real meshes:
  * arm-to-arm mesh distance at every frame (penetration = collision; the two grippers are exempt only during
    the flagged handover steps, where they meet by design);
  * arm-to-table contact;
  * that every grasp finds the object, the handover passes it, and it ends at the drop point.

  ~/narp312/bin/python -m narp.sandbox_sim --port 8003

Endpoints: POST /run {"plan": ..., "rate": 4}, POST /stop, GET /status, GET /stream.mjpg, GET /snapshot.jpg,
POST /view {"preset": ...}, GET /health
"""
from __future__ import annotations

import os

os.environ.setdefault("MUJOCO_GL", "egl")
for _v in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS"):
    os.environ.setdefault(_v, "1")

import argparse
import asyncio
import math
import threading
import time

import cv2
import mujoco
import numpy as np
import uvicorn
from fastapi import FastAPI, Request, Response
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import StreamingResponse

from .mujoco_twin import ARM_RGBA, JOINTS, PRESETS, build_model, yaw_quat

W, H = 960, 540
OBJ_HALF = [0.02, 0.02, 0.04]   # simulated object: 4 x 4 x 8 cm block
GRASP_TOL = 0.045               # tool point must be this close to the object centre to grasp it
DROP_TOL = 0.03
HANDOVER_GAP = 0.10            # must match webui/tasks.py
FPS = 30
GAP_MAX = 1.0                   # arm-arm distances are measured exactly up to this (m)
SAMPLE_DT = 0.1                 # task-time spacing of collision checks / trace samples (s), independent of playback rate

app = FastAPI(title="NARP sandbox simulation")
app.add_middleware(CORSMiddleware, allow_origins=["*"], allow_methods=["GET", "POST"], allow_headers=["*"])


class Sandbox:
    def __init__(self) -> None:
        self.m = build_model()
        self.d = mujoco.MjData(self.m)
        m = self.m
        sides = (("A", "a_"), ("B", "b_"))
        self.qadr = {s: [m.jnt_qposadr[m.joint(f"{p}{j}").id] for j in JOINTS] for s, p in sides}
        self.fingers = {s: [m.jnt_qposadr[m.joint(f"{p}{n}").id] for n in
                            ("right_finger_bottom_joint", "left_finger_bottom_joint")] for s, p in sides}
        self.tips = {s: [m.jnt_qposadr[m.joint(f"{p}{n}").id] for n in
                         ("right_finger_tip_joint", "left_finger_tip_joint")] for s, p in sides}
        self.base = {s: m.body(f"{p}base_link").id for s, p in sides}
        self.ee = {s: m.body(f"{p}end_effector_link").id for s, p in sides}
        gripper_bodies = ("gripper_base_link", "end_effector_link", "right_finger_prox_link", "right_finger_dist_link",
                          "left_finger_prox_link", "left_finger_dist_link")
        self.geoms = {s: [g for g in range(m.ngeom) if m.body(m.geom_bodyid[g]).name.startswith(p)
                          and m.geom_bodyid[g] != self.base[s]] for s, p in sides}
        self.gripper = {s: {g for g in self.geoms[s] if m.body(m.geom_bodyid[g]).name[2:] in gripper_bodies}
                        for s, _ in sides}
        self.table = m.geom("table").id
        self.obj_mocap = m.body_mocapid[m.body("obj0").id]
        self.obj_geom = next(g for g in range(m.ngeom) if m.geom_bodyid[g] == m.body("obj0").id)
        m.geom_size[self.obj_geom] = OBJ_HALF
        m.geom_rgba[self.obj_geom] = [1.0, 0.82, 0.2, 1.0]
        self.drop_mocap = m.body_mocapid[m.body("goal").id]
        self.drop_geom = next(g for g in range(m.ngeom) if m.geom_bodyid[g] == m.body("goal").id)
        m.geom_rgba[self.drop_geom] = [0.3, 0.95, 0.5, 0.5]
        for s in ("A", "B"):
            for g in range(m.ngeom):
                if m.geom_bodyid[g] == self.base[s]:
                    m.geom_rgba[g] = ARM_RGBA[s]
        self.cam = mujoco.MjvCamera()
        self.set_preset("iso")
        self.renderer = None
        self.lock = threading.Lock()
        self.jpeg: bytes | None = None
        self.frame_id = 0
        self.dirty = True
        self.run_thread: threading.Thread | None = None
        self.abort = threading.Event()
        self.status: dict = {"state": "idle", "plan_id": None, "progress": 0.0, "step": None, "result": None}
        self.last_trace: dict = {"plan_id": None, "frames": [], "steps": []}

    def set_preset(self, name: str) -> None:
        az, el, dist, look = PRESETS.get(name, PRESETS["iso"])
        self.cam.azimuth, self.cam.elevation, self.cam.distance = az, el, dist * 0.9
        self.cam.lookat[:] = look
        self.dirty = True

    # ----- simulation -----
    def tool(self, s):
        return self.d.xpos[self.ee[s]] + self.d.xmat[self.ee[s]].reshape(3, 3) @ np.array([0, 0, 0.13])

    def tool_R(self, s):
        return self.d.xmat[self.ee[s]].reshape(3, 3)

    def set_grip(self, s, g):
        for a in self.fingers[s]:
            self.d.qpos[a] = 0.85 * g
        for a in self.tips[s]:
            self.d.qpos[a] = min(0.21, max(-0.5, -0.676 * 0.85 * g + 0.149))

    def measure(self, contact: bool) -> tuple[float, float, list, list | None]:
        """(min arm-arm mesh distance, min arm-table distance, collisions) at the current configuration."""
        fromto = np.zeros(6)
        best, low, hits, pair = 9.0, 9.0, [], None
        for ga in self.geoms["A"]:
            for gb in self.geoms["B"]:
                if contact and ga in self.gripper["A"] and gb in self.gripper["B"]:
                    continue  # grippers meet by design during a handover
                dist = mujoco.mj_geomDistance(self.m, self.d, ga, gb, GAP_MAX, fromto)
                if dist < best:
                    best, pair = dist, (ga, gb)
                if dist < 0:
                    hits.append(f"{self.m.body(self.m.geom_bodyid[ga]).name} ↔ {self.m.body(self.m.geom_bodyid[gb]).name}")
        for s in ("A", "B"):
            for g in self.geoms[s]:
                dist = mujoco.mj_geomDistance(self.m, self.d, g, self.table, 0.2, fromto)
                low = min(low, dist)
                if dist < -0.002:
                    hits.append(f"{self.m.body(self.m.geom_bodyid[g]).name} ↔ table")
        names = None
        if pair is not None and best < GAP_MAX:
            names = [self.m.body(self.m.geom_bodyid[g]).name for g in pair]
        return best, low, hits, names

    def _sample(self, t, i, arm, gap, low, obj, carrier, grip) -> dict:
        r = lambda v: [round(float(x), 4) for x in v]
        return {"t": round(t, 3), "step": i, "moving": arm,
                "qA": [round(math.degrees(self.d.qpos[a]), 2) for a in self.qadr["A"]],
                "qB": [round(math.degrees(self.d.qpos[a]), 2) for a in self.qadr["B"]],
                "toolA": r(self.tool("A")), "toolB": r(self.tool("B")),
                "gap": round(float(gap), 4), "table_gap": round(float(low), 4), "obj": r(obj),
                "carrier": carrier, "gripA": grip["A"], "gripB": grip["B"]}

    def run(self, plan: dict, rate: float) -> None:
        m, d = self.m, self.d
        steps = plan["steps"]
        total = sum(s["dur_s"] for s in steps) or 1.0
        events, collisions = [], []
        min_gap, min_table = 9.0, 9.0
        trace, step_stats = [], []
        self.last_trace = {"plan_id": plan.get("id"), "frames": trace, "steps": step_stats}
        try:
            with self.lock:
                for s in ("A", "B"):
                    x, y, z, yaw = plan["base_poses"][s]
                    m.body_pos[self.base[s]] = [x, y, z]
                    m.body_quat[self.base[s]] = yaw_quat(yaw)
                    for a, v in zip(self.qadr[s], plan["start"][s]):
                        d.qpos[a] = math.radians(v)
                    self.set_grip(s, 0.0)
                pick, drop = np.array(plan["task"]["pick"]), np.array(plan["task"]["drop"])
                obj = pick.copy()
                d.mocap_pos[self.obj_mocap] = obj
                d.mocap_pos[self.drop_mocap] = drop
                mujoco.mj_forward(m, d)
            holding: set[str] = set()   # arms whose closed gripper is on the object
            carrier: str | None = None  # the arm the object moves with
            grip = {"A": 0.0, "B": 0.0}
            t_sim = 0.0
            for i, step in enumerate(steps):
                if self.abort.is_set():
                    events.append("stopped by the operator")
                    break
                self.status.update(step=i, label=step["label"])
                arm = step["arm"]
                if step["kind"] == "grip":
                    g0, g1 = grip[arm], float(step["value"])
                    frames = max(1, math.ceil(step["dur_s"] / (2 * SAMPLE_DT)))
                    for k in range(frames):
                        with self.lock:
                            self.set_grip(arm, g0 + (g1 - g0) * (k + 1) / frames)
                            mujoco.mj_forward(m, d)
                        self.dirty = True
                        time.sleep(step["dur_s"] / rate / frames)
                    grip[arm] = g1
                    with self.lock:
                        trace.append(self._sample(t_sim + step["dur_s"], i, arm, trace[-1]["gap"] if trace else 9.0,
                                                  trace[-1]["table_gap"] if trace else 9.0, obj, carrier, grip))
                    step_stats.append({"step": i, "kind": "grip", "arm": arm, "label": step["label"],
                                       "dur_s": step["dur_s"], "t0": round(t_sim, 3), "min_gap": None, "pair": None})
                    with self.lock:
                        dist = float(np.linalg.norm(self.tool(arm) - obj))
                    if g1 > 0.5:
                        receiving = carrier is not None and carrier != arm
                        # a receiver grips the far end of the object, HANDOVER_GAP from where the holder grips it
                        if (abs(dist - HANDOVER_GAP) <= 0.03) if receiving else (dist <= GRASP_TOL):
                            holding.add(arm)
                            carrier = carrier or arm
                            events.append(f"{step['label']}: object grasped ({dist * 100:.1f} cm from the tool point)")
                        else:
                            events.append(f"{step['label']}: MISSED the object ({dist * 100:.1f} cm away)")
                    else:
                        holding.discard(arm)
                        if carrier == arm:
                            carrier = next(iter(holding), None)
                            if carrier:
                                events.append(f"{step['label']}: object passed to Arm {carrier}")
                            else:
                                rest_z = plan["base_poses"]["A"][2] + OBJ_HALF[2]
                                if obj[2] - rest_z > 0.03:
                                    events.append(f"{step['label']}: DROPPED from {(obj[2] - rest_z) * 100:.0f} cm")
                                obj = np.array([obj[0], obj[1], rest_z])
                                with self.lock:
                                    d.mocap_pos[self.obj_mocap] = obj
                                    mujoco.mj_forward(m, d)
                                events.append(f"{step['label']}: object released")
                    t_sim += step["dur_s"]
                    self.status["progress"] = t_sim / total
                    continue
                q0, q1 = np.array(step["from"]), np.array(step["q"])
                dq = (q1 - q0 + 180.0) % 360.0 - 180.0
                frames = max(2, math.ceil(step["dur_s"] / SAMPLE_DT))
                offset = None
                st_gap, st_pair = 9.0, None
                if carrier:
                    with self.lock:  # object rigidly attached to the gripper: offset in the tool frame
                        offset = self.tool_R(carrier).T @ (obj - self.tool(carrier))
                for k in range(frames + 1):
                    if self.abort.is_set():
                        break
                    q = q0 + dq * k / frames
                    with self.lock:
                        for a, v in zip(self.qadr[arm], q):
                            d.qpos[a] = math.radians(v)
                        mujoco.mj_forward(m, d)
                        if carrier:
                            obj = self.tool(carrier) + self.tool_R(carrier) @ offset
                            d.mocap_pos[self.obj_mocap] = obj
                            mujoco.mj_forward(m, d)
                        gap, low, hits, pair = self.measure(step.get("contact", False))
                        trace.append(self._sample(t_sim + step["dur_s"] * k / frames, i, arm, gap, low, obj, carrier, grip))
                    if gap < st_gap:
                        st_gap, st_pair = gap, pair
                    min_gap, min_table = min(min_gap, gap), min(min_table, low)
                    for h in hits:
                        msg = f"{step['label']}: {h}"
                        if msg not in collisions:
                            collisions.append(msg)
                    self.dirty = True
                    time.sleep(step["dur_s"] / rate / frames)
                step_stats.append({"step": i, "kind": "move", "arm": arm, "label": step["label"],
                                   "dur_s": step["dur_s"], "t0": round(t_sim, 3), "contact": bool(step.get("contact")),
                                   "min_gap": round(float(st_gap), 4), "pair": st_pair,
                                   "planner_gap": step.get("min_link_gap_m")})
                t_sim += step["dur_s"]
                self.status["progress"] = t_sim / total
            placed = float(np.linalg.norm(obj[:2] - drop[:2]))
            on_table = carrier is None
            missed = [e for e in events if "MISSED" in e or "DROPPED" in e]
            ok = (not collisions and not missed and on_table and placed <= DROP_TOL and not self.abort.is_set())
            reasons = []
            if collisions:
                reasons.append(f"{len(collisions)} collision(s)")
            if missed:
                reasons.append(missed[0])
            if not on_table:
                reasons.append("object not released on the table")
            elif placed > DROP_TOL:
                reasons.append(f"object landed {placed * 100:.1f} cm from the drop point")
            self.status.update(state="done", progress=1.0, result={
                "plan_id": plan.get("id"), "passed": ok, "reasons": reasons or ["all checks passed"],
                "collisions": collisions[:12], "events": events,
                "min_arm_mesh_gap_m": round(min_gap, 4), "min_table_gap_m": round(min_table, 4),
                "object_error_m": round(placed, 4), "object_final": [round(float(v), 4) for v in obj],
                "sim_task_time_s": round(t_sim, 1), "rate": rate, "strategy": plan.get("chosen"),
                "n_samples": len(trace)})
        except Exception as e:  # report instead of dying silently
            self.status.update(state="error", result={"plan_id": plan.get("id"), "passed": False,
                                                       "reasons": [f"{type(e).__name__}: {e}"]})

    def start_run(self, plan: dict, rate: float) -> None:
        if self.run_thread and self.run_thread.is_alive():
            raise RuntimeError("a simulation is already running")
        self.abort.clear()
        self.status = {"state": "running", "plan_id": plan.get("id"), "progress": 0.0, "step": 0, "result": None,
                       "label": None, "started": time.time()}
        self.run_thread = threading.Thread(target=self.run, args=(plan, rate), daemon=True)
        self.run_thread.start()

    def render_loop(self) -> None:
        self.renderer = mujoco.Renderer(self.m, H, W)
        while True:
            if self.dirty or self.jpeg is None:
                self.dirty = False
                with self.lock:
                    self.renderer.update_scene(self.d, camera=self.cam)
                    px = self.renderer.render()
                ok, buf = cv2.imencode(".jpg", cv2.cvtColor(px, cv2.COLOR_RGB2BGR), [cv2.IMWRITE_JPEG_QUALITY, 80])
                self.jpeg, self.frame_id = buf.tobytes(), self.frame_id + 1
            time.sleep(1 / FPS)


sb: Sandbox | None = None


@app.on_event("startup")
async def _startup() -> None:
    global sb
    sb = Sandbox()
    threading.Thread(target=sb.render_loop, daemon=True).start()


@app.get("/health")
async def health() -> dict:
    return {"ok": sb.jpeg is not None, "fps": FPS, **{k: sb.status.get(k) for k in ("state", "plan_id", "progress", "label")},
            "result": sb.status.get("result")}


@app.get("/status")
async def status() -> dict:
    return sb.status


@app.post("/run")
async def run(request: Request) -> dict:
    body = await request.json()
    plan = body["plan"]
    if not plan.get("steps"):
        return {"ok": False, "error": "plan has no steps"}
    try:
        sb.start_run(plan, max(0.5, min(50.0, float(body.get("rate", 4.0)))))
    except RuntimeError as e:
        return {"ok": False, "error": str(e)}
    return {"ok": True}


@app.get("/trace")
async def trace() -> dict:
    """Sampled state of the last (or running) rehearsal: every SAMPLE_DT of task time."""
    return sb.last_trace


@app.post("/stop")
async def stop() -> dict:
    sb.abort.set()
    return {"ok": True}


@app.post("/view")
async def view(request: Request) -> dict:
    v = await request.json()
    sb.set_preset(v.get("preset", "iso"))
    return {"ok": True}


@app.get("/snapshot.jpg")
async def snapshot() -> Response:
    if not sb.jpeg:
        return Response(status_code=503)
    return Response(content=sb.jpeg, media_type="image/jpeg", headers={"Cache-Control": "no-store"})


@app.get("/stream.mjpg")
async def stream() -> StreamingResponse:
    async def gen():
        last = -1
        while True:
            if sb.jpeg and sb.frame_id != last:
                last = sb.frame_id
                yield (b"--frame\r\nContent-Type: image/jpeg\r\nContent-Length: " + str(len(sb.jpeg)).encode()
                       + b"\r\n\r\n" + sb.jpeg + b"\r\n")
            await asyncio.sleep(1 / 50)
    return StreamingResponse(gen(), media_type="multipart/x-mixed-replace; boundary=frame",
                             headers={"Cache-Control": "no-store"})


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=8003)
    a = ap.parse_args()
    uvicorn.run(app, host=a.host, port=a.port, log_level="warning")


if __name__ == "__main__":
    main()
