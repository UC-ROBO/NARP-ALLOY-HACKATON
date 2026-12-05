"""MuJoCo digital twin of the two-arm cell (runs in the Python 3.12 env, renders headless with EGL).

Built on the MuJoCo demo from the team fork (Prajiet103/NARP-ALLOY-HACKATON, twin.py): same Gen3 lite URDF
(kortex_description/robots/gen3_lite_local.urdf, two copies attached with prefixes a_/b_). Differences:
  * driven by the console's live state (real joint angles + gripper of both arms) instead of simulated bridges;
  * base poses come from the registry (measured / calibrated / separation input) and update live, no restart;
  * OAK-D point cloud and detected objects are drawn in the scene (camera pose from calibration);
  * MuJoCo computes the true mesh-to-mesh distance between the two arms (shown in the console);
  * the console's arbiter decides which arm takes a goal; the twin shows the goal coloured by the decision.

  ~/narp312/bin/python -m narp.mujoco_twin --port 8002

Endpoints
  GET  /stream.mjpg          rendered view (MJPEG, ~25 fps while someone watches)
  GET  /snapshot.jpg
  GET  /health               fps, console link, calibration, min arm-to-arm mesh distance
  POST /view                 {"preset": "iso|top|front|side|camera"} or {"daz","del","zoom","pan":[dx,dy]}
  POST /options              {"cloud","objects","reach","clearance"} booleans
  GET  /pick?x=..&y=..       world point under a normalised image position (0..1, origin top-left)
"""
from __future__ import annotations

import os

os.environ.setdefault("MUJOCO_GL", "egl")
for _v in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS"):
    os.environ.setdefault(_v, "1")

import argparse
import asyncio
import json
import math
import threading
import time
import urllib.request
from pathlib import Path

import cv2
import mujoco
import numpy as np
import uvicorn
from fastapi import FastAPI, Request, Response
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import StreamingResponse

ROOT = Path(__file__).resolve().parent.parent
URDF = ROOT / "kortex_description" / "robots" / "gen3_lite_local.urdf"
CONSOLE_WS = os.environ.get("NARP_CONSOLE_WS", "ws://127.0.0.1:8000/ws")
CAM_HTTP = os.environ.get("NARP_CAM_HTTP", "http://127.0.0.1:8001")
W, H = 960, 540
JOINTS = [f"joint_{i}" for i in range(1, 7)]
ARM_RGBA = {"A": [0.55, 0.32, 0.82, 1.0], "B": [0.96, 0.49, 0.13, 1.0]}   # UI palette: purple A, orange B
VERDICT_RGBA = {"A": [0.55, 0.32, 0.82, 0.9], "B": [0.96, 0.49, 0.13, 0.9], None: [0.84, 0.16, 0.16, 0.9]}
N_OBJ = 10
PRESETS = {  # azimuth (direction the view looks, deg), elevation, distance, lookat. x (A -> B) runs left to right.
    "iso": (60.0, -28.0, 2.2, [0.0, 0.0, 0.25]),
    "front": (90.0, -12.0, 2.0, [0.0, 0.0, 0.3]),
    "side": (180.0, -12.0, 2.0, [0.0, 0.0, 0.3]),
    "top": (90.0, -89.0, 2.2, [0.0, 0.0, 0.0]),
}

app = FastAPI(title="NARP MuJoCo twin")
app.add_middleware(CORSMiddleware, allow_origins=["*"], allow_methods=["GET", "POST"], allow_headers=["*"])


# ---------------- scene ----------------
def build_model() -> mujoco.MjModel:
    spec = mujoco.MjSpec()
    spec.visual.global_.offwidth, spec.visual.global_.offheight = W, H
    spec.visual.headlight.ambient = [0.35, 0.35, 0.38]
    for pos in ([0.6, 0.8, 2.2], [-0.6, -0.8, 2.2]):
        lt = spec.worldbody.add_light()
        lt.pos, lt.dir, lt.diffuse = pos, [0, 0, -1], [0.55, 0.55, 0.55]
    try:
        tex = spec.add_texture(name="grid", type=mujoco.mjtTexture.mjTEXTURE_2D,
                               builtin=mujoco.mjtBuiltin.mjBUILTIN_CHECKER, width=512, height=512,
                               rgb1=[0.16, 0.19, 0.23], rgb2=[0.12, 0.14, 0.17])
        mat = spec.add_material(name="grid", texrepeat=[16, 16])
        mat.textures[mujoco.mjtTextureRole.mjTEXROLE_RGB] = tex.name
        material = "grid"
    except Exception:
        material = ""
    floor = spec.worldbody.add_geom(name="table", type=mujoco.mjtGeom.mjGEOM_PLANE, size=[2, 2, 0.05],
                                    rgba=[0.18, 0.2, 0.24, 1])
    if material:
        floor.material = material
    os.chdir(URDF.parent)  # mesh paths in the URDF are relative
    for prefix in ("a_", "b_"):
        arm = mujoco.MjSpec.from_file(URDF.name)
        spec.attach(arm, prefix=prefix, frame=spec.worldbody.add_frame())
    goal = spec.worldbody.add_body(name="goal", mocap=True, pos=[0, 0, -5])
    goal.add_geom(type=mujoco.mjtGeom.mjGEOM_SPHERE, size=[0.03, 0, 0], rgba=[1, 1, 1, 0.9], contype=0, conaffinity=0)
    for i in range(N_OBJ):
        b = spec.worldbody.add_body(name=f"obj{i}", mocap=True, pos=[0, 0, -5])
        b.add_geom(type=mujoco.mjtGeom.mjGEOM_BOX, size=[0.03, 0.03, 0.03], rgba=[0.6, 0.9, 0.6, 0.55],
                   contype=0, conaffinity=0)
    return spec.compile()


def yaw_quat(yaw_deg: float) -> list[float]:
    h = math.radians(yaw_deg) / 2
    return [math.cos(h), 0.0, 0.0, math.sin(h)]


class Twin:
    def __init__(self) -> None:
        self.m = build_model()
        self.d = mujoco.MjData(self.m)
        m = self.m
        self.qadr = {s: [m.jnt_qposadr[m.joint(f"{p}{j}").id] for j in JOINTS] for s, p in (("A", "a_"), ("B", "b_"))}
        self.finger = {s: {n: m.jnt_qposadr[m.joint(f"{p}{n}").id] for n in
                           ("right_finger_bottom_joint", "right_finger_tip_joint", "left_finger_bottom_joint",
                            "left_finger_tip_joint")} for s, p in (("A", "a_"), ("B", "b_"))}
        self.base = {s: m.body(f"{p}base_link").id for s, p in (("A", "a_"), ("B", "b_"))}
        self.ee = {s: m.body(f"{p}end_effector_link").id for s, p in (("A", "a_"), ("B", "b_"))}
        self.goal_mocap = m.body_mocapid[m.body("goal").id]
        self.goal_geom = next(g for g in range(m.ngeom) if m.geom_bodyid[g] == m.body("goal").id)
        self.obj = [(m.body_mocapid[m.body(f"obj{i}").id],
                     next(g for g in range(m.ngeom) if m.geom_bodyid[g] == m.body(f"obj{i}").id)) for i in range(N_OBJ)]
        # arm geoms by side (moving links only: skip the bases, which never move)
        self.arm_geoms = {s: [g for g in range(m.ngeom) if m.body(m.geom_bodyid[g]).name.startswith(p)
                              and m.geom_bodyid[g] != self.base[s]] for s, p in (("A", "a_"), ("B", "b_"))}
        for s, p in (("A", "a_"), ("B", "b_")):  # tint each base in its arm colour
            for g in range(m.ngeom):
                if m.geom_bodyid[g] == self.base[s]:
                    m.geom_rgba[g] = ARM_RGBA[s]
        self.renderer = None  # created on the render thread (an EGL context belongs to one thread)
        self.pick_requests: list = []
        self.opt = mujoco.MjvOption()
        self.cam = mujoco.MjvCamera()
        self.set_preset("iso")
        self.lock = threading.Lock()
        self.options = {"cloud": True, "objects": True, "reach": False, "clearance": True}
        self.console: dict = {"state": None, "registry": None, "connected": False, "t": 0.0}
        self.cloud = np.zeros((0, 3), np.float32), np.zeros((0, 3), np.uint8)
        self.objects: list[dict] = []
        self.jpeg: bytes | None = None
        self.frame_id = 0
        self.fps = 0.0
        self.viewers = 0
        self.last_view_request = 0.0
        self.gap = {"min_arm_gap_m": None, "pair": None}

    # ----- view -----
    def set_preset(self, name: str) -> None:
        if name == "camera":
            T = self.T_world_cam()[0]
            fwd, pos = T[:3, 2], T[:3, 3]
            self.cam.azimuth = math.degrees(math.atan2(fwd[1], fwd[0]))
            self.cam.elevation = math.degrees(math.asin(max(-1, min(1, fwd[2]))))
            self.cam.distance = 1.0
            self.cam.lookat[:] = pos + fwd * 1.0
            return
        az, el, dist, look = PRESETS.get(name, PRESETS["iso"])
        self.cam.azimuth, self.cam.elevation, self.cam.distance = az, el, dist
        self.cam.lookat[:] = look

    def move(self, daz=0.0, del_=0.0, zoom=0.0, pan=(0.0, 0.0)) -> None:
        self.cam.azimuth += daz
        self.cam.elevation = max(-89.5, min(89.5, self.cam.elevation + del_))
        self.cam.distance = max(0.3, min(8.0, self.cam.distance * math.exp(zoom)))
        if pan[0] or pan[1]:
            az = math.radians(self.cam.azimuth)
            right = np.array([math.sin(az), -math.cos(az), 0.0])
            fwd = np.array([math.cos(az), math.sin(az), 0.0])
            s = self.cam.distance
            self.cam.lookat[:] = self.cam.lookat + (-pan[0] * right + pan[1] * fwd) * s

    # ----- inputs from the console / camera -----
    def T_world_cam(self) -> tuple[np.ndarray, bool]:
        reg = (self.console.get("registry") or {}).get("registry") or {}
        sensors = list((reg.get("sensors") or {}).values())
        s = next((x for x in sensors if x.get("status") != "offline"), sensors[0] if sensors else None)
        if s and s.get("T_world_cam"):
            return np.array(s["T_world_cam"], float), True
        x, y, z, yaw = (s or {}).get("base_pose") or [0.0, -0.45, 0.55, 90.0]  # unmeasured guess, 25° down
        yaw, pitch = math.radians(yaw), math.radians(-25)
        fwd = np.array([math.cos(pitch) * math.cos(yaw), math.cos(pitch) * math.sin(yaw), math.sin(pitch)])
        right = np.cross(fwd, [0, 0, 1.0])
        right /= np.linalg.norm(right)
        T = np.eye(4)
        T[:3, :3] = np.column_stack([right, np.cross(fwd, right), fwd])
        T[:3, 3] = [x, y, z]
        return T, False

    def apply_state(self) -> dict | None:
        st = self.console.get("state")
        if not st:
            return None
        m, d = self.m, self.d
        for s in ("A", "B"):
            a = st["arms"].get(s) or {}
            x, y, z, yaw = a.get("base_pose") or [0, 0, 0, 0]
            m.body_pos[self.base[s]] = [x, y, z]
            m.body_quat[self.base[s]] = yaw_quat(yaw)
            fb = a.get("fb")
            if fb:
                for adr, j in zip(self.qadr[s], fb["joints"]):
                    ang = (j["pos"] + 180.0) % 360.0 - 180.0
                    d.qpos[adr] = math.radians(ang)
                g = max(0.0, min(1.0, (fb.get("gripper") or 0.0) / 100.0))
                f = self.finger[s]
                bottom = 0.85 * g  # 0 = open, 0.85 rad = closed (direction not yet checked on hardware)
                tip = min(0.21, max(-0.5, -0.676 * bottom + 0.149))
                d.qpos[f["right_finger_bottom_joint"]] = d.qpos[f["left_finger_bottom_joint"]] = bottom
                d.qpos[f["right_finger_tip_joint"]] = d.qpos[f["left_finger_tip_joint"]] = tip
        goal = st.get("goal")
        if goal and goal.get("xyz"):
            d.mocap_pos[self.goal_mocap] = goal["xyz"]
            m.geom_rgba[self.goal_geom] = VERDICT_RGBA.get(goal.get("winner"), VERDICT_RGBA[None])
        else:
            d.mocap_pos[self.goal_mocap] = [0, 0, -5]
        objs = self.objects if self.options["objects"] else []
        for i, (mid, gid) in enumerate(self.obj):
            if i < len(objs):
                o = objs[i]
                size = o.get("size") or [0.05, 0.05, 0.05]
                m.geom_size[gid] = [max(0.01, v / 2) for v in size]
                d.mocap_pos[mid] = [o["xyz"][0], o["xyz"][1], o["xyz"][2] + m.geom_size[gid][2]]
                m.geom_rgba[gid] = o["rgba"]
            else:
                d.mocap_pos[mid] = [0, 0, -5]
        mujoco.mj_forward(m, d)
        return st

    def tool(self, s: str) -> np.ndarray:
        return self.d.xpos[self.ee[s]] + self.d.xmat[self.ee[s]].reshape(3, 3) @ np.array([0, 0, 0.13])

    def arm_gap(self) -> None:
        best, pair = None, None
        fromto = np.zeros(6)
        for ga in self.arm_geoms["A"]:
            for gb in self.arm_geoms["B"]:
                dist = mujoco.mj_geomDistance(self.m, self.d, ga, gb, 0.5, fromto)
                if best is None or dist < best:
                    best = dist
                    pair = (self.m.body(self.m.geom_bodyid[ga]).name, self.m.body(self.m.geom_bodyid[gb]).name)
        self.gap = {"min_arm_gap_m": None if best is None or best >= 0.5 else round(float(best), 4),
                    "pair": pair if best is not None and best < 0.5 else None}

    # ----- overlays drawn straight into the render scene -----
    def _add(self, scn, typ, size, pos, rgba, mat=None) -> bool:
        if scn.ngeom >= scn.maxgeom:
            return False
        mujoco.mjv_initGeom(scn.geoms[scn.ngeom], typ, np.asarray(size, float), np.asarray(pos, float),
                            (np.eye(3) if mat is None else mat).flatten(), np.asarray(rgba, np.float32))
        scn.ngeom += 1
        return True

    def overlays(self, st: dict) -> None:
        scn = self.renderer.scene
        if self.options["cloud"]:
            pts, col = self.cloud
            for p, c in zip(pts, col):
                if not self._add(scn, mujoco.mjtGeom.mjGEOM_BOX, [0.003] * 3, p, [c[0] / 255, c[1] / 255, c[2] / 255, 1]):
                    break
        safety = st.get("safety") or {}
        clear = safety.get("min_clearance") or 0.2
        dist = safety.get("tool_distance")
        bad = dist is not None and dist < clear
        for s in ("A", "B"):
            a = st["arms"].get(s) or {}
            if self.options["reach"]:
                x, y, z, _ = a.get("base_pose") or [0, 0, 0, 0]
                lim = a.get("limits") or {}
                r = lim.get("max_reach_m", 0.76)
                c = ARM_RGBA[s][:3] + [0.08]
                self._add(scn, mujoco.mjtGeom.mjGEOM_SPHERE, [r] * 3, [x, y, z + lim.get("shoulder_height_m", 0.243)], c)
            if self.options["clearance"] and a.get("fb"):
                c = ([0.95, 0.3, 0.3, 0.3] if bad else ARM_RGBA[s][:3] + [0.13])
                self._add(scn, mujoco.mjtGeom.mjGEOM_SPHERE, [clear / 2] * 3, self.tool(s), c)
            if a.get("pending_world"):
                self._add(scn, mujoco.mjtGeom.mjGEOM_SPHERE, [0.012] * 3, a["pending_world"], ARM_RGBA[s][:3] + [0.9])
        # camera body: a small box + its viewing axis
        T, _ = self.T_world_cam()
        self._add(scn, mujoco.mjtGeom.mjGEOM_BOX, [0.045, 0.012, 0.012], T[:3, 3], [0.72, 0.55, 1.0, 1.0], T[:3, :3])
        self._add(scn, mujoco.mjtGeom.mjGEOM_ARROW, [0.006, 0.006, 0.12], T[:3, 3], [0.72, 0.55, 1.0, 0.8], T[:3, :3])

    # ----- loops -----
    def render_loop(self) -> None:
        self.renderer = mujoco.Renderer(self.m, H, W, max_geom=12000)
        t_fps, n, last_gap = time.monotonic(), 0, 0.0
        while True:
            t0 = time.monotonic()
            while self.pick_requests:
                x, y, box, done = self.pick_requests.pop(0)
                with self.lock:
                    box.update(self._pick(x, y))
                done.set()
            active = self.viewers > 0 or time.time() - self.last_view_request < 2.0
            with self.lock:
                st = self.apply_state()
                if st is not None and t0 - last_gap > 0.1:
                    self.arm_gap()
                    last_gap = t0
                if active:
                    self.renderer.update_scene(self.d, camera=self.cam, scene_option=self.opt)
                    if st is not None:
                        self.overlays(st)
                    px = self.renderer.render()
            if active:
                ok, buf = cv2.imencode(".jpg", cv2.cvtColor(px, cv2.COLOR_RGB2BGR), [cv2.IMWRITE_JPEG_QUALITY, 80])
                self.jpeg, self.frame_id = buf.tobytes(), self.frame_id + 1
                n += 1
            if time.monotonic() - t_fps >= 1.0:
                self.fps, t_fps, n = n / (time.monotonic() - t_fps), time.monotonic(), 0
            time.sleep(max(0.0, (1 / 25 if active else 0.1) - (time.monotonic() - t0)))

    def console_loop(self) -> None:
        import websockets

        async def run():
            while True:
                try:
                    async with websockets.connect(CONSOLE_WS, max_size=None) as ws:
                        self.console["connected"] = True
                        async for raw in ws:
                            msg = json.loads(raw)
                            if msg.get("type") == "state":
                                self.console["state"], self.console["t"] = msg, time.time()
                            elif msg.get("type") == "registry":
                                self.console["registry"] = msg
                except Exception:
                    self.console["connected"] = False
                    await asyncio.sleep(1.0)
        asyncio.run(run())

    def camera_loop(self) -> None:
        """Point cloud (~5 Hz) and objects (~3 Hz) from the camera service, moved into the world frame."""
        last_obj = 0.0
        while True:
            cam_ok = bool(((self.console.get("state") or {}).get("camera") or {}).get("ok"))
            active = self.viewers > 0 or time.time() - self.last_view_request < 2.0
            if not (cam_ok and active):
                self.cloud = np.zeros((0, 3), np.float32), np.zeros((0, 3), np.uint8)
                self.objects = []
                time.sleep(0.5)
                continue
            T, _ = self.T_world_cam()
            try:
                if self.options["cloud"]:
                    b = urllib.request.urlopen(f"{CAM_HTTP}/cloud.bin?step=6", timeout=1).read()
                    n = int(np.frombuffer(b[:4], np.uint32)[0])
                    xyz = np.frombuffer(b[4:4 + n * 12], np.float32).reshape(-1, 3)
                    rgb = np.frombuffer(b[4 + n * 12:4 + n * 15], np.uint8).reshape(-1, 3)
                    if n > 6000:
                        keep = np.linspace(0, n - 1, 6000).astype(int)
                        xyz, rgb = xyz[keep], rgb[keep]
                    self.cloud = (xyz @ T[:3, :3].T + T[:3, 3]).astype(np.float32), rgb
                if self.options["objects"] and time.time() - last_obj > 0.3:
                    r = json.loads(urllib.request.urlopen(f"{CAM_HTTP}/objects", timeout=1).read())
                    objs = []
                    for o in r.get("objects", []):
                        if o.get("center_world"):
                            p = list(o["center_world"])
                        elif o.get("center_cam"):
                            p = list(T[:3, :3] @ np.array(o["center_cam"]) + T[:3, 3])
                        else:
                            continue
                        h = o.get("height_m") or 0.05
                        size = o.get("size_m") or [0.06, 0.06, max(0.03, 2 * h)]
                        if not o.get("center_world"):
                            p[2] = max(0.0, p[2] - size[2] / 2)
                        col = [c / 255 for c in o.get("color_rgb", [150, 230, 150])] + [0.55]
                        if o.get("source") == "yolo":
                            col = [0.55, 1.0, 0.6, 0.6]
                        objs.append({"xyz": p, "size": size, "rgba": col, "label": o.get("label")})
                    self.objects = objs[:N_OBJ]
                    last_obj = time.time()
            except Exception:
                pass
            time.sleep(0.2)

    def pick(self, x: float, y: float) -> dict:
        box, done = {}, threading.Event()
        self.pick_requests.append((x, y, box, done))
        done.wait(2.0)
        return box or {"ok": False, "error": "renderer busy"}

    def _pick(self, x: float, y: float) -> dict:
        sel = np.zeros(3)
        geomid, flexid, skinid = np.array([-1], np.int32), np.array([-1], np.int32), np.array([-1], np.int32)
        self.renderer.update_scene(self.d, camera=self.cam, scene_option=self.opt)
        body = mujoco.mjv_select(self.m, self.d, self.opt, W / H, x, 1.0 - y, self.renderer.scene,
                                 sel, geomid, flexid, skinid)
        if body < 0:
            return {"ok": False, "error": "nothing under the cursor"}
        name = self.m.body(body).name or "table"
        return {"ok": True, "xyz": [round(float(v), 4) for v in sel], "on": "table" if body == 0 else name}


twin: Twin | None = None


@app.on_event("startup")
async def _startup() -> None:
    global twin
    twin = Twin()
    for fn in (twin.render_loop, twin.console_loop, twin.camera_loop):
        threading.Thread(target=fn, daemon=True).start()


@app.get("/health")
async def health() -> dict:
    t = twin
    _, calibrated = t.T_world_cam()
    return {"ok": t.jpeg is not None or t.console["connected"], "fps": round(t.fps, 1), "viewers": t.viewers,
            "console": t.console["connected"], "calibrated": calibrated, **t.gap,
            "cloud_points": int(len(t.cloud[0])), "objects": len(t.objects), "options": t.options,
            "nbody": t.m.nbody, "ngeom": t.m.ngeom, "source": "MuJoCo " + mujoco.__version__}


@app.get("/snapshot.jpg")
async def snapshot() -> Response:
    twin.last_view_request = time.time()
    for _ in range(40):
        if twin.jpeg:
            break
        await asyncio.sleep(0.05)
    if not twin.jpeg:
        return Response(status_code=503)
    return Response(content=twin.jpeg, media_type="image/jpeg", headers={"Cache-Control": "no-store"})


@app.get("/stream.mjpg")
async def stream() -> StreamingResponse:
    async def gen():
        twin.viewers += 1
        last = -1
        try:
            while True:
                if twin.jpeg and twin.frame_id != last:
                    last = twin.frame_id
                    yield (b"--frame\r\nContent-Type: image/jpeg\r\nContent-Length: " + str(len(twin.jpeg)).encode()
                           + b"\r\n\r\n" + twin.jpeg + b"\r\n")
                await asyncio.sleep(1 / 50)
        finally:
            twin.viewers -= 1
    return StreamingResponse(gen(), media_type="multipart/x-mixed-replace; boundary=frame",
                             headers={"Cache-Control": "no-store"})


@app.post("/view")
async def view(request: Request) -> dict:
    v = await request.json()
    with twin.lock:
        if v.get("preset"):
            twin.set_preset(v["preset"])
        else:
            twin.move(float(v.get("daz", 0)), float(v.get("del", 0)), float(v.get("zoom", 0)),
                      tuple(v.get("pan", (0, 0))))
    return {"ok": True, "azimuth": twin.cam.azimuth, "elevation": twin.cam.elevation, "distance": twin.cam.distance}


@app.post("/options")
async def options(request: Request) -> dict:
    v = await request.json()
    for k in twin.options:
        if k in v:
            twin.options[k] = bool(v[k])
    return twin.options


@app.get("/pick")
async def pick(x: float, y: float) -> dict:
    return await asyncio.to_thread(twin.pick, x, y)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=8002)
    a = ap.parse_args()
    uvicorn.run(app, host=a.host, port=a.port, log_level="warning")


if __name__ == "__main__":
    main()
