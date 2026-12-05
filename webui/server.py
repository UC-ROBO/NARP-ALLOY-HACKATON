"""Dual Kinova Gen3 web console.

Run:  ~/kvenv/bin/python -m uvicorn webui.server:app --host 127.0.0.1 --port 8000
Env:  ARM_A_IP (default 192.168.1.10), ARM_B_IP (default 192.168.1.11)
"""
from __future__ import annotations

import asyncio
import json
import math
import os
import subprocess
import threading
import time
import urllib.request
from collections import deque
from pathlib import Path

from fastapi import FastAPI, Request, WebSocket, WebSocketDisconnect
from fastapi.responses import FileResponse, Response
from fastapi.staticfiles import StaticFiles

from . import calib as calibmod
from . import campaign as campaignmod
from . import kinematics, tasks
from .arm import Arm
from .registry import DEFAULT_LIMITS, DEFAULT_POSES, NARP_PY, ROOT, Registry

HERE = Path(__file__).parent
WAYPOINTS_FILE = HERE / "waypoints.json"
RECORD_DIR = HERE / "recordings"
POLL_HZ = 100
BROADCAST_HZ = 30
CAM_PORT = int(os.environ.get("CAM_PORT", "8001"))
SIM_PORT = int(os.environ.get("SIM_PORT", "8002"))
SANDBOX_PORT = int(os.environ.get("SANDBOX_PORT", "8003"))
START_TOL_DEG = 3.0   # arms must still be where the plan started (per joint) to commit it
MAX_STEP_M = 0.20     # largest single Cartesian step the console accepts
MAX_STEP_DEG = 45.0   # largest single rotation / joint step

ARMS: dict[str, Arm] = {
    "A": Arm("Arm A", os.environ.get("ARM_A_IP", "192.168.1.10")),
    "B": Arm("Arm B", os.environ.get("ARM_B_IP", "192.168.1.11")),
}

app = FastAPI(title="Kinova Dual Console")
app.mount("/static", StaticFiles(directory=HERE / "static"), name="static")
clients: set[WebSocket] = set()
events: deque = deque(maxlen=60)
stop_threads = threading.Event()
registry = Registry()
registry_version = 0
pending: dict[str, list[float]] = {}  # slot -> predicted tool xyz (arm base frame) of the running move


# ---------------- managed services in the Python 3.12 env (camera, MuJoCo twin) ----------------
class ServiceProc:
    def __init__(self, name: str, module: str, port: int, log_name: str) -> None:
        self.name, self.module, self.port, self.log_name = name, module, port, log_name
        self.proc: subprocess.Popen | None = None
        self.health: dict = {}
        self.lock = threading.Lock()
        threading.Thread(target=self._watch, daemon=True).start()

    def url(self, path: str) -> str:
        return f"http://127.0.0.1:{self.port}{path}"

    def get(self, path: str, timeout: float = 0.5) -> dict | None:
        try:
            with urllib.request.urlopen(self.url(path), timeout=timeout) as r:
                return json.loads(r.read())
        except Exception:
            return None

    def post(self, path: str, body: dict, timeout: float = 5.0) -> dict:
        req = urllib.request.Request(self.url(path), data=json.dumps(body).encode(), method="POST",
                                     headers={"Content-Type": "application/json"})
        with urllib.request.urlopen(req, timeout=timeout) as r:
            return json.loads(r.read())

    def running(self) -> bool:
        return self.proc is not None and self.proc.poll() is None

    def start(self) -> None:
        with self.lock:
            if self.running() or self.get("/health"):
                return
            logf = open(HERE / self.log_name, "w")
            self.proc = subprocess.Popen([NARP_PY, "-m", self.module, "--port", str(self.port)],
                                         cwd=ROOT, stdout=logf, stderr=subprocess.STDOUT)

    def stop(self) -> None:
        with self.lock:
            if not self.running():
                return
            self.proc.terminate()
            try:
                self.proc.wait(5)
            except subprocess.TimeoutExpired:
                self.proc.kill()
            self.proc = None
            self.health = {}

    def _watch(self) -> None:
        while True:
            self.health = self.get("/health") or {}
            time.sleep(0.5)

    def status(self) -> dict:
        h = self.health
        return {"port": self.port, "managed": self.running(), "up": bool(h), "ok": bool(h.get("ok")),
                "fps": h.get("fps"), "error": h.get("error")}


camera = ServiceProc("camera", "narp.camera_server", CAM_PORT, "camera.log")
twin = ServiceProc("twin", "narp.mujoco_twin", SIM_PORT, "twin.log")
sandbox = ServiceProc("sandbox", "narp.sandbox_sim", SANDBOX_PORT, "sandbox.log")
goal: dict | None = None  # last goal sent to the arbiter

# camera <-> arm calibration samples: slot -> [{"cam": xyz, "base": xyz, "uv": [u, v], "t": ...}]
calib_pairs: dict[str, list[dict]] = {"A": [], "B": []}
calib_result: dict | None = None


def log(msg: str, level: str = "info") -> None:
    events.appendleft({"t": time.time(), "msg": msg, "level": level})


def bump_registry() -> None:
    global registry_version
    registry_version += 1


# ---------------- shared frame + safety ----------------
def base_pose(slot: str) -> list[float]:
    r = registry.robot_for_slot(slot)
    return r["base_pose"] if r else DEFAULT_POSES[slot]


def limits(slot: str) -> dict:
    r = registry.robot_for_slot(slot)
    return {**DEFAULT_LIMITS, **(r["reach_limits"] if r else {})}


def to_world(slot: str, p: list[float]) -> list[float]:
    x, y, z, yaw = base_pose(slot)
    c, s = math.cos(math.radians(yaw)), math.sin(math.radians(yaw))
    return [x + c * p[0] - s * p[1], y + s * p[0] + c * p[1], z + p[2]]


def tool_xyz(slot: str) -> list[float] | None:
    a = ARMS[slot]
    return a.last_feedback["tool"][:3] if a.connected and a.last_feedback else None


def tool_distance() -> float | None:
    pa, pb = tool_xyz("A"), tool_xyz("B")
    if pa is None or pb is None:
        return None
    return math.dist(to_world("A", pa), to_world("B", pb))


def check_targets(targets: dict[str, list[float]]) -> None:
    """targets: slot -> predicted tool xyz in that arm's base frame. Raises ValueError if unsafe."""
    for slot, p in targets.items():
        lim = limits(slot)
        if p[2] < lim["z_min_m"]:
            raise ValueError(f"{ARMS[slot].name}: target z {p[2]:.3f} m is below the floor limit {lim['z_min_m']:.2f} m")
        if math.hypot(p[0], p[1], p[2] - lim.get("shoulder_height_m", 0.243)) > lim["max_reach_m"]:
            raise ValueError(f"{ARMS[slot].name}: target is beyond reach ({lim['max_reach_m']:.2f} m)")
    # tool-to-tool clearance in the shared frame (needs both arms online)
    if not all(ARMS[s].connected and ARMS[s].last_feedback for s in ARMS):
        return
    clear = max(limits(s)["min_clearance_m"] for s in ARMS)
    now = {s: to_world(s, tool_xyz(s)) for s in ARMS}
    d_now = math.dist(now["A"], now["B"])

    def candidates(s: str) -> list[list[float]]:
        if s in targets:
            return [to_world(s, targets[s])]
        out = [now[s]]
        if ARMS[s].action_running and s in pending:
            out.append(to_world(s, pending[s]))
        return out

    for pa in candidates("A"):
        for pb in candidates("B"):
            d = math.dist(pa, pb)
            if d < clear and d < d_now - 1e-4:
                raise ValueError(f"blocked: tools would come within {d:.2f} m (min clearance {clear:.2f} m)")


def arbitrate(xyz: list[float]) -> dict:
    """Which arm should take a goal? Candidates = arms whose envelope contains it (reach from the shoulder,
    above the floor limit); winner = the nearer base (rule from the MuJoCo demo's arbiter)."""
    cands, dists = [], {}
    for slot in ARMS:
        bx, by, bz, _ = base_pose(slot)
        lim = limits(slot)
        r = math.dist(xyz, [bx, by, bz + lim.get("shoulder_height_m", 0.243)])
        dists[slot] = math.hypot(xyz[0] - bx, xyz[1] - by)
        if r <= lim["max_reach_m"] and xyz[2] >= bz + lim["z_min_m"]:
            cands.append(slot)
    if not cands:
        winner, reason = None, "outside both arms' reach"
    elif len(cands) == 1:
        winner, reason = cands[0], f"only Arm {cands[0]} can reach it"
    else:
        winner = min(cands, key=lambda k: dists[k])
        other = next(k for k in cands if k != winner)
        reason = f"both can reach; Arm {winner} is nearer ({dists[winner]:.2f} m vs {dists[other]:.2f} m)"
    return {"xyz": [round(float(v), 4) for v in xyz], "winner": winner, "candidates": cands, "reason": reason,
            "t": time.time()}


def commit_pending(targets: dict[str, list[float]]) -> None:
    pending.update(targets)


# ---------------- waypoints ----------------
def load_waypoints() -> list[dict]:
    try:
        return json.loads(WAYPOINTS_FILE.read_text())
    except Exception:
        return []


def save_waypoints(wps: list[dict]) -> None:
    WAYPOINTS_FILE.write_text(json.dumps(wps, indent=2))


waypoints = load_waypoints()


# ---------------- recorder ----------------
class Recorder:
    def __init__(self) -> None:
        self.fh = None
        self.path: Path | None = None
        self.rows = 0
        self.lock = threading.Lock()

    def start(self) -> str:
        with self.lock:
            self._close()
            RECORD_DIR.mkdir(exist_ok=True)
            self.path = RECORD_DIR / time.strftime("run_%Y%m%d_%H%M%S.jsonl")
            self.fh = self.path.open("w")
            self.rows = 0
            return self.path.name

    def write(self, arm_id: str, fb: dict) -> None:
        if self.fh is None:
            return
        with self.lock:
            if self.fh:
                row = {"arm": arm_id, "ip": ARMS[arm_id].ip, **fb}
                if arm_id in pending and ARMS[arm_id].action_running:
                    row["cmd_tool"] = pending[arm_id]
                self.fh.write(json.dumps(row) + "\n")
                self.rows += 1

    def _close(self) -> None:
        if self.fh:
            self.fh.close()
            self.fh = None

    def stop(self) -> None:
        with self.lock:
            self._close()

    def status(self) -> dict:
        return {"active": self.fh is not None, "file": self.path.name if self.path else None, "rows": self.rows}


recorder = Recorder()


# ---------------- fan-out helpers ----------------
def connected_arms(ids) -> list[tuple[str, Arm]]:
    out = []
    for i in ids:
        arm = ARMS.get(i)
        if arm is None:
            raise ValueError(f"unknown arm {i}")
        if not arm.connected:
            raise RuntimeError(f"{arm.name} is not connected")
        out.append((i, arm))
    return out


def fan_out(fn, ids) -> None:
    """Run fn(arm_id, arm) on every target arm at the same time."""
    targets = connected_arms(ids)
    if len(targets) == 1:
        fn(*targets[0])
        return
    errs: list[str] = []
    threads = []
    for i, a in targets:
        def work(i=i, a=a):
            try:
                fn(i, a)
            except Exception as e:
                errs.append(str(e) if str(e).startswith(a.name) else f"{a.name}: {e}")
        t = threading.Thread(target=work)
        t.start()
        threads.append(t)
    for t in threads:
        t.join()
    if errs:
        raise RuntimeError("; ".join(errs))


def joint_targets(plans: dict[str, list[float]], speed: float) -> None:
    """Safety-check joint-space targets with the (exact, verified) local Gen3 lite FK, then execute together."""
    connected_arms(list(plans))
    xyz = {i: kinematics.frames(plans[i])["tool"][:3, 3].tolist() for i in plans}
    check_targets(xyz)
    fan_out(lambda i, a: a.move_joints(plans[i], speed), list(plans))
    commit_pending(xyz)


# ---------------- sequence runner ----------------
class Sequencer:
    def __init__(self) -> None:
        self.thread: threading.Thread | None = None
        self.abort = threading.Event()
        self.status = {"running": False, "step": None, "total": 0, "loop": False}

    def run(self, names: list[str], loop: bool, speed: float) -> None:
        if self.thread and self.thread.is_alive():
            raise RuntimeError("sequence already running")
        self.abort.clear()
        self.thread = threading.Thread(target=self._run, args=(names, loop, speed), daemon=True)
        self.thread.start()

    def _run(self, names: list[str], loop: bool, speed: float) -> None:
        self.status = {"running": True, "step": None, "total": len(names), "loop": loop}
        log(f"Sequence started ({len(names)} steps{', looping' if loop else ''})")
        try:
            while True:
                for i, name in enumerate(names):
                    if self.abort.is_set():
                        return
                    self.status["step"] = i
                    goto_waypoint(name, speed, wait=True, abort=self.abort)
                if not loop:
                    break
            log("Sequence finished")
        except Exception as e:
            log(f"Sequence error: {e}", "error")
        finally:
            self.status = {"running": False, "step": None, "total": 0, "loop": False}

    def stop(self) -> None:
        self.abort.set()


sequencer = Sequencer()


def goto_waypoint(name: str, speed: float, wait: bool, abort: threading.Event | None = None) -> None:
    wp = next((w for w in waypoints if w["name"] == name), None)
    if wp is None:
        raise ValueError(f"no waypoint {name}")
    ids = [i for i in wp["joints"] if i in ARMS]
    joint_targets({i: wp["joints"][i] for i in ids}, speed)
    if wait:
        for i in ids:
            while not ARMS[i].wait_action(0.2):
                if abort is not None and abort.is_set():
                    return
                if not ARMS[i].action_running:
                    break
    grip = wp.get("gripper") or {}
    gids = [i for i in grip if i in ARMS and grip[i] is not None]
    if gids:
        fan_out(lambda i, a: a.gripper(grip[i]), gids)
        if wait:
            time.sleep(0.8)


# ---------------- collection tasks: allocate -> rehearse in the sandbox -> commit ----------------
def live_joints(slot: str) -> list[float] | None:
    a = ARMS[slot]
    if not a.connected or not a.last_feedback:
        return None
    return [j["pos"] for j in a.last_feedback["joints"]]


class TaskRunner:
    """One collection task at a time. A plan can only be sent to the robots after the sandbox simulation passed
    for that exact plan (same id), and only while both arms are still at the plan's start joints."""

    def __init__(self) -> None:
        self.plan: dict | None = None
        self.sim: dict | None = None          # sandbox status for self.plan
        self.exec = {"running": False, "step": None, "total": 0, "label": None, "done": None}
        self.abort = threading.Event()
        self.thread: threading.Thread | None = None
        self.planning = False

    def make_plan(self, pick, drop, speed: float) -> dict:
        if self.exec["running"]:
            raise RuntimeError("a task is executing")
        start = {s: live_joints(s) for s in ARMS}
        self.planning = True
        try:
            plan = tasks.allocate(pick, drop, {s: base_pose(s) for s in ARMS}, {s: limits(s) for s in ARMS},
                                  start, speed)
        finally:
            self.planning = False
        plan["live_start"] = {s: start[s] is not None for s in ARMS}
        self.plan, self.sim = plan, None
        return plan

    def make_random(self, kind: str, speed: float) -> dict:
        if self.exec["running"]:
            raise RuntimeError("a task is executing")
        start = {s: live_joints(s) for s in ARMS}
        self.planning = True
        try:
            plan = tasks.random_task({s: base_pose(s) for s in ARMS}, {s: limits(s) for s in ARMS}, start,
                                     kind, speed)
        finally:
            self.planning = False
        plan["live_start"] = {s: start[s] is not None for s in ARMS}
        self.plan, self.sim = plan, None
        return plan

    def simulate(self, rate: float) -> None:
        if not self.plan or not self.plan["ok"]:
            raise RuntimeError("no feasible plan to simulate")
        if not sandbox.get("/health"):
            sandbox.start()
            for _ in range(60):
                if (sandbox.get("/health") or {}).get("ok"):
                    break
                time.sleep(0.5)
            else:
                raise RuntimeError("sandbox simulation did not start (see webui/sandbox.log)")
        r = sandbox.post("/run", {"plan": self.plan, "rate": rate})
        if not r.get("ok"):
            raise RuntimeError(r.get("error", "sandbox refused the plan"))
        self.sim = {"state": "running", "plan_id": self.plan["id"], "progress": 0.0, "result": None}
        threading.Thread(target=self._watch_sim, args=(self.plan["id"],), daemon=True).start()

    def _watch_sim(self, plan_id: str) -> None:
        while True:
            st = sandbox.get("/status", timeout=1.0)
            if not self.plan or self.plan["id"] != plan_id:
                return
            if st:
                self.sim = st
                if st.get("state") in ("done", "error"):
                    res = st.get("result") or {}
                    log(f"Sandbox: {self.plan['chosen']} {'PASSED' if res.get('passed') else 'FAILED'} - "
                        f"{'; '.join(res.get('reasons', []))}", "info" if res.get("passed") else "error")
                    return
            time.sleep(0.3)

    def gate(self) -> None:
        p, sim = self.plan, self.sim
        if not p or not p["ok"]:
            raise RuntimeError("no feasible plan")
        res = (sim or {}).get("result") or {}
        if not (sim and sim.get("state") == "done" and res.get("passed") and res.get("plan_id") == p["id"]):
            raise RuntimeError("this plan has not passed the sandbox simulation - simulate it first")
        if self.exec["running"] or (sequencer.thread and sequencer.thread.is_alive()):
            raise RuntimeError("another motion is running")
        for s in ARMS:
            q = live_joints(s)
            if q is None:
                raise RuntimeError(f"{ARMS[s].name} is not connected")
            if not ARMS[s].verified:
                raise RuntimeError(f"{ARMS[s].name}'s identity (serial) is not verified")
            if not p["live_start"][s]:
                raise RuntimeError("plan was made without live joints - re-plan with both arms connected")
            if max(abs((a - b + 180) % 360 - 180) for a, b in zip(q, p["start"][s])) > START_TOL_DEG:
                raise RuntimeError(f"{ARMS[s].name} has moved since planning - re-plan and re-simulate")
            if base_pose(s) != p["base_poses"][s]:
                raise RuntimeError("base poses changed since planning - re-plan and re-simulate")

    def commit(self) -> None:
        self.gate()
        # preflight: both arms must accept commands (we have control, link answers) BEFORE any motion starts,
        # so a handover can't begin with one arm and fail with the other
        errs = []
        for s in ARMS:
            try:
                ARMS[s].check_control()
            except Exception as e:
                errs.append(str(e))
        if errs:
            raise RuntimeError("not committed, nothing moved - " + " | ".join(errs))
        self.abort.clear()
        self.thread = threading.Thread(target=self._run, args=(self.plan,), daemon=True)
        self.thread.start()

    def _run(self, plan: dict) -> None:
        steps = plan["steps"]
        self.exec = {"running": True, "step": 0, "total": len(steps), "label": None, "done": None,
                     "plan_id": plan["id"]}
        log(f"Task committed: {plan['chosen']} ({len(steps)} steps, ~{plan['est_s']} s)")
        try:
            for i, st in enumerate(steps):
                if self.abort.is_set():
                    raise RuntimeError("stopped")
                self.exec.update(step=i, label=st["label"])
                a = ARMS[st["arm"]]
                if not a.connected:
                    raise RuntimeError(f"{a.name} disconnected")
                if st["kind"] == "grip":
                    a.gripper(st["value"])
                    if self.abort.wait(st["dur_s"]):
                        raise RuntimeError("stopped")
                    continue
                pending[st["arm"]] = kinematics.frames(st["q"])["tool"][:3, 3].tolist()
                # handover approach/retreat run slower: the grippers are close by design
                a.move_joints(st["q"], plan["speed_deg_s"] * (0.5 if st.get("contact") else 1.0))
                t0 = time.time()
                while not a.wait_action(0.2):
                    if self.abort.is_set():
                        raise RuntimeError("stopped")
                    if not a.action_running:
                        break
                    if time.time() - t0 > st["dur_s"] * 4 + 10:
                        raise RuntimeError(f"step timed out: {st['label']}")
                if a.last_feedback and a.last_feedback["faults"]:
                    raise RuntimeError(f"{a.name} fault during: {st['label']}")
            self.exec["done"] = "completed"
            log(f"Task completed: {plan['chosen']}")
        except Exception as e:
            why = str(e).strip() or type(e).__name__
            self.exec["done"] = f"aborted at step {self.exec['step'] + 1} ({self.exec.get('label')}): {why}"
            log(f"Task aborted at step {self.exec['step'] + 1} ({self.exec.get('label')}): {why}", "error")
            for a in ARMS.values():
                if a.connected:
                    try:
                        a.stop()
                    except Exception:
                        pass
        finally:
            self.exec["running"] = False

    def stop(self) -> None:
        self.abort.set()
        if self.sim and self.sim.get("state") == "running":
            try:
                sandbox.post("/stop", {})
            except Exception:
                pass

    def status(self) -> dict:
        p = self.plan
        lite = None
        if p:
            lite = {k: p.get(k) for k in ("id", "task", "zones", "rule", "candidates", "chosen", "summary", "est_s", "random",
                                          "handover_point", "ok", "live_start", "speed_deg_s")}
            lite["steps"] = [{k: s.get(k) for k in ("kind", "arm", "label", "dur_s", "contact", "min_link_gap_m")}
                             for s in p["steps"]]
        sim = self.sim
        try:
            self.gate()
            can_commit, why = True, None
        except Exception as e:
            can_commit, why = False, str(e)
        return {"plan": lite, "planning": self.planning, "sim": sim, "exec": self.exec,
                "can_commit": can_commit, "commit_blocker": why, "sandbox": sandbox.status()}


task_runner = TaskRunner()


class CampaignRunner:
    """N sandbox rehearsals of random tasks -> MCAP -> Alloy upload -> SQL analysis -> report (never moves the arms)."""

    def __init__(self) -> None:
        self.thread: threading.Thread | None = None
        self.c: campaignmod.Campaign | None = None
        self.status: dict = {"running": False, "phase": None, "trial": 0, "n": 0, "passed": 0, "failed": 0,
                             "summary": None, "findings": None, "error": None, "report": None, "campaign_id": None}

    def start(self, n: int, rate: float) -> None:
        if self.thread and self.thread.is_alive():
            raise RuntimeError("a campaign is already running")
        if task_runner.exec["running"]:
            raise RuntimeError("a task is executing on the robots")
        if not sandbox.get("/health"):
            sandbox.start()
            for _ in range(60):
                if (sandbox.get("/health") or {}).get("ok"):
                    break
                time.sleep(0.5)
            else:
                raise RuntimeError("sandbox simulation did not start (see webui/sandbox.log)")
        self.c = campaignmod.Campaign(sandbox, {s: base_pose(s) for s in ARMS}, {s: limits(s) for s in ARMS},
                                      log=lambda m: log(m, "error" if "FAILED" in m else "info"))
        self.status = {**self.status, "running": True, "phase": "starting", "summary": None, "findings": None,
                       "error": None, "report": None}
        self.thread = threading.Thread(target=self._run, args=(n, rate), daemon=True)
        self.thread.start()

    def _run(self, n: int, rate: float) -> None:
        log(f"Simulation campaign started: {n} trials in the sandbox")
        try:
            folder = self.c.run(n, rate)
            if self.c.abort:
                raise RuntimeError("stopped")
            self.status["phase"] = "writing MCAP and uploading to Alloy"
            proc = subprocess.Popen([NARP_PY, "-m", "narp.alloy_campaign", str(folder)], cwd=ROOT,
                                    stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
            tail = []
            for line in proc.stdout:
                tail = (tail + [line.rstrip()])[-15:]
                try:
                    ev = json.loads(line)
                except ValueError:
                    continue
                self.status["phase"] = {"mcap": f"MCAP written ({sum(ev.get('counts', {}).values())} messages); uploading",
                                        "uploaded": f"uploaded to Alloy {ev.get('path')}; waiting for ingestion",
                                        "ingested": "running SQL analysis in Alloy",
                                        "done": "done"}.get(ev.get("phase"), self.status["phase"])
            if proc.wait() != 0:
                raise RuntimeError("Alloy step failed: " + " | ".join(tail[-4:]))
            an = json.loads((folder / "analysis.json").read_text())
            ov = (an["results"].get("overall") or [{}])[0]
            self.status.update(phase="done", report=str(folder / "report.md"), alloy_path=an["alloy_path"],
                               summary=ov, findings=[{k: f[k] for k in ("title", "impact")} for f in an["findings"]],
                               query_errors=list(an["errors"]))
            log(f"Campaign done: {ov.get('passed')}/{ov.get('trials')} passed; report uploaded to {an['alloy_path']}/report")
        except Exception as e:
            self.status.update(error=str(e), phase="failed")
            log(f"Campaign failed: {e}", "error")
        finally:
            self.status["running"] = False

    def snapshot(self) -> dict:
        st = dict(self.status)
        if self.c:
            st.update({k: self.c.status.get(k) for k in ("trial", "n", "passed", "failed", "campaign_id")})
            if st["running"] and self.c.status.get("phase") not in (None, "simulated"):
                st["phase"] = self.c.status["phase"]
        return st

    def stop(self) -> None:
        if self.c:
            self.c.abort = True


campaign_runner = CampaignRunner()


# ---------------- arm threads ----------------
def identity_problem(arm_id: str, arm: Arm) -> str | None:
    """The micro-USB alias can silently point both slots at the same physical arm (e.g. after a replug).
    Refuse a slot whose arm is not the one registered for it, or is the same arm as the other slot."""
    reg = next((r for r in registry.data["robots"].values() if r.get("slot") == arm_id), None)
    want = ((reg or {}).get("identity") or {}).get("serial")
    if not arm.serial:
        return (f"could not read the serial number at {arm.ip}, so can't confirm it is {want} (slot {arm_id})"
                if want else None)
    if want and arm.serial != want:
        return (f"{arm.ip} answered as arm {arm.serial}, but slot {arm_id} is registered to {want}. The USB links "
                f"or the alias are crossed or stale (after a replug run: sudo scripts/kinova_usb_alias.sh up).")
    for oid, other in ARMS.items():
        if oid != arm_id and other.connected and other.verified and other.serial == arm.serial:
            return (f"{arm.ip} and {other.ip} are the same physical arm ({arm.serial}). The alias is stale: re-run "
                    f"sudo scripts/kinova_usb_alias.sh up after both arms' USB links are up.")
    return None


def arm_loop(arm_id: str, arm: Arm) -> None:
    period = 1.0 / POLL_HZ
    last_bad = None
    while not stop_threads.is_set():
        if not arm.connected:
            try:
                arm.connect()
                bad = identity_problem(arm_id, arm)
                if bad:
                    arm.close()
                    if last_bad != bad:
                        log(f"{arm.name} NOT connected: {bad}", "error")
                    arm.error = last_bad = bad
                    stop_threads.wait(5.0)
                    continue
                arm.verified, last_bad = True, None
                log(f"{arm.name} connected at {arm.ip} ({arm.n_joints} joints, serial {arm.serial})")
            except Exception as e:
                arm.error = f"connect failed: {e}"
                arm.close()
                stop_threads.wait(2.0)
                continue
        t0 = time.monotonic()
        try:
            fb = arm.poll()
            recorder.write(arm_id, fb)
            if not arm.action_running:
                pending.pop(arm_id, None)
        except Exception as e:
            log(f"{arm.name} lost: {e}", "error")
            arm.error = str(e)
            arm.close()
            continue
        stop_threads.wait(max(0.0, period - (time.monotonic() - t0)))


@app.on_event("startup")
async def startup() -> None:
    for i, a in ARMS.items():
        threading.Thread(target=arm_loop, args=(i, a), daemon=True).start()
    asyncio.create_task(broadcaster())
    if os.environ.get("NARP_TWIN", "1") != "0":
        threading.Thread(target=twin.start, daemon=True).start()  # MuJoCo twin renders only while watched


@app.on_event("shutdown")
async def shutdown() -> None:
    # Kortex router threads are non-daemon and can keep the process alive; force exit after cleanup.
    threading.Timer(3.0, lambda: os._exit(0)).start()
    stop_threads.set()
    recorder.stop()
    camera.stop()
    twin.stop()
    sandbox.stop()
    for a in ARMS.values():
        try:
            if a.connected:
                a.stop()
        except Exception:
            pass
        a.close()


def snapshot() -> dict:
    d = tool_distance()
    return {
        "type": "state",
        "arms": {
            i: {"name": a.name, "ip": a.ip, "connected": a.connected, "error": a.error,
                "n_joints": a.n_joints, "fb": a.last_feedback if a.connected else None,
                "world_tool": to_world(i, a.last_feedback["tool"][:3]) if a.connected and a.last_feedback else None,
                "pending_world": to_world(i, pending[i]) if i in pending else None,
                "base_pose": base_pose(i), "limits": limits(i)}
            for i, a in ARMS.items()
        },
        "safety": {"tool_distance": d, "min_clearance": max(limits(s)["min_clearance_m"] for s in ARMS)},
        "events": list(events)[:25],
        "waypoints": waypoints,
        "sequence": sequencer.status,
        "recording": recorder.status(),
        "registry_version": registry_version,
        "discovering": registry.discovering,
        "camera": camera.status(),
        "twin": {**twin.status(), **{k: twin.health.get(k) for k in
                 ("min_arm_gap_m", "pair", "calibrated", "cloud_points", "objects", "options", "console")}},
        "goal": goal,
        "task": task_runner.status(),
        "campaign": campaign_runner.snapshot(),
        "calib": {"counts": {k: len(v) for k, v in calib_pairs.items()},
                  "points": {k: [p["uv"] + [p.get("point", "tool")] for p in v] for k, v in calib_pairs.items()},
                  "result": calib_result},
    }


def registry_msg() -> dict:
    return {"type": "registry", "version": registry_version, "registry": registry.data,
            "discovery": registry.discovery}


async def broadcaster() -> None:
    sent_version = -1
    while True:
        if clients:
            msgs = [json.dumps(snapshot())]
            if sent_version != registry_version:
                msgs.insert(0, json.dumps(registry_msg()))
                sent_version = registry_version
            dead = []
            for ws in list(clients):
                try:
                    for m in msgs:
                        await ws.send_text(m)
                except Exception:
                    dead.append(ws)
            for ws in dead:
                clients.discard(ws)
        await asyncio.sleep(1.0 / BROADCAST_HZ)


# ---------------- commands ----------------
MIRROR = {"lin": (1, -1, 1), "ang": (-1, 1, -1)}  # reflect across the arm's XZ plane


def handle(cmd: dict) -> str | None:
    c = cmd.get("cmd")
    ids = cmd.get("targets") or list(ARMS)

    if c == "stop":
        sequencer.stop()
        task_runner.stop()
        fan_out(lambda i, a: a.stop(), [i for i in ids if ARMS[i].connected])
        return None
    if c == "estop":
        sequencer.stop()
        task_runner.stop()
        fan_out(lambda i, a: a.estop(), [i for i in ids if ARMS[i].connected])
        log("EMERGENCY STOP applied", "error")
        return None
    if c == "clear_faults":
        fan_out(lambda i, a: a.clear_faults(), ids)
        return "faults cleared"
    if c == "home":
        fan_out(lambda i, a: a.home(), ids)
        return "homing"
    if c == "gripper":
        fan_out(lambda i, a: a.gripper(cmd["value"]), ids)
        return None

    # ---- press-to-step moves (safety-checked) ----
    if c == "step_pose":
        mirror = cmd.get("mirror") and len(ids) > 1
        dlin = [float(v) for v in cmd.get("lin", [0, 0, 0])]
        dang = [float(v) for v in cmd.get("ang", [0, 0, 0])]
        if math.hypot(*dlin) > MAX_STEP_M + 1e-9:
            raise ValueError(f"step {math.hypot(*dlin) * 100:.1f} cm exceeds the {MAX_STEP_M * 100:.0f} cm limit")
        if max(abs(v) for v in dang) > MAX_STEP_DEG + 1e-9:
            raise ValueError(f"rotation step exceeds the {MAX_STEP_DEG:.0f}° limit")
        frame = cmd.get("frame", "base")
        plans = {}
        for i, a in connected_arms(ids):
            if mirror and i == ids[-1]:
                dl = [v * m for v, m in zip(dlin, MIRROR["lin"])]
                da = [v * m for v, m in zip(dang, MIRROR["ang"])]
            else:
                dl, da = dlin, dang
            plans[i] = a.plan_step_pose(dl, da, frame)
        check_targets({i: p[:3] for i, p in plans.items()})
        lin_speed, ang_speed = float(cmd.get("lin_speed", 0.1)), float(cmd.get("ang_speed", 20))
        fan_out(lambda i, a: a.move_pose(plans[i], lin_speed, ang_speed), list(plans))
        commit_pending({i: p[:3] for i, p in plans.items()})
        return None
    if c == "step_joint":
        j, delta = int(cmd["joint"]), float(cmd["delta"])
        if abs(delta) > MAX_STEP_DEG + 1e-9:
            raise ValueError(f"joint step exceeds the {MAX_STEP_DEG:.0f}° limit")
        plans = {i: a.plan_step_joint(j, delta) for i, a in connected_arms(ids)}
        joint_targets(plans, float(cmd.get("speed", 20)))
        return None

    if c == "move_joints":
        joint_targets({i: cmd["angles"] for i, _ in connected_arms(ids)}, cmd.get("speed", 20))
        return "moving joints"
    if c == "move_pose":
        check_targets({i: cmd["pose"][:3] for i, _ in connected_arms(ids)})
        fan_out(lambda i, a: a.move_pose(cmd["pose"], cmd.get("lin_speed", 0.1)), ids)
        commit_pending({i: cmd["pose"][:3] for i in ids})
        return "moving to pose"
    if c == "copy_joints":
        src, dst = ARMS[cmd["src"]], cmd["dst"]
        joint_targets({dst: [j["pos"] for j in src.last_feedback["joints"]]}, cmd.get("speed", 20))
        return f"{ARMS[dst].name} copying {src.name}"

    # ---- waypoints / sequences ----
    if c == "waypoint_save":
        name = (cmd.get("name") or "").strip() or f"WP{len(waypoints) + 1}"
        wp = {"name": name, "joints": {}, "gripper": {}}
        for i, a in connected_arms(ids):
            wp["joints"][i] = [round(j["pos"], 3) for j in a.last_feedback["joints"]]
            g = a.last_feedback.get("gripper")
            wp["gripper"][i] = None if g is None else round(g / 100.0, 3)
        waypoints[:] = [w for w in waypoints if w["name"] != name] + [wp]
        save_waypoints(waypoints)
        return f"saved {name}"
    if c == "waypoint_delete":
        waypoints[:] = [w for w in waypoints if w["name"] != cmd["name"]]
        save_waypoints(waypoints)
        return None
    if c == "waypoint_move":
        idx = next(k for k, w in enumerate(waypoints) if w["name"] == cmd["name"])
        j = idx + int(cmd["delta"])
        if 0 <= j < len(waypoints):
            waypoints[idx], waypoints[j] = waypoints[j], waypoints[idx]
            save_waypoints(waypoints)
        return None
    if c == "waypoint_goto":
        goto_waypoint(cmd["name"], cmd.get("speed", 20), wait=False)
        return f"going to {cmd['name']}"
    if c == "sequence_run":
        names = cmd.get("names") or [w["name"] for w in waypoints]
        if not names:
            raise ValueError("no waypoints saved")
        sequencer.run(names, bool(cmd.get("loop")), cmd.get("speed", 20))
        return None
    if c == "sequence_stop":
        sequencer.stop()
        fan_out(lambda i, a: a.stop(), [i for i in ARMS if ARMS[i].connected])
        return "sequence stopped"

    # ---- recording ----
    if c == "record_start":
        log(f"Recording to {recorder.start()}")
        return None
    if c == "record_stop":
        recorder.stop()
        log(f"Recording stopped ({recorder.rows} rows)")
        return None

    # ---- live camera ----
    if c == "twin_start":
        twin.start()
        return "MuJoCo twin starting"
    if c == "twin_stop":
        twin.stop()
        return "MuJoCo twin stopped"
    if c == "goal":
        global goal
        if cmd.get("clear"):
            goal = None
            return None
        xyz = [float(v) for v in cmd["xyz"]]
        if len(xyz) != 3:
            raise ValueError("goal needs x, y, z")
        goal = arbitrate(xyz)
        return f"goal [{', '.join(f'{v:.2f}' for v in xyz)}] → {('Arm ' + goal['winner']) if goal['winner'] else 'no arm'}: {goal['reason']}"
    if c == "camera_start":
        camera.start()
        return "camera service starting"
    if c == "camera_stop":
        camera.stop()
        return "camera service stopped"

    # ---- camera <-> arm calibration ----
    if c == "calib_add":
        slot = cmd["arm"]
        a = ARMS[slot]
        if not a.connected or not a.last_feedback:
            raise RuntimeError(f"{a.name} is not connected")
        if a.action_running or any(abs(j["vel"]) > 0.5 for j in a.last_feedback["joints"]):
            raise RuntimeError(f"{a.name} is moving — wait until it stops, then click")
        u, v = float(cmd["u"]), float(cmd["v"])
        d = camera.get(f"/depth?u={u:.1f}&v={v:.1f}", timeout=1.0)
        if not d or not d.get("ok"):
            raise RuntimeError((d or {}).get("error", "camera not running"))
        point = cmd.get("point", "tool")
        if point not in kinematics.LANDMARKS:
            raise ValueError(f"unknown calibration landmark {point}")
        base_xyz = kinematics.landmark([j["pos"] for j in a.last_feedback["joints"]], point)
        calib_pairs[slot].append({"cam": d["xyz_cam"], "base": base_xyz, "uv": [u, v], "point": point,
                                  "t": time.time()})
        return f"calibration point {len(calib_pairs[slot])} for {a.name} ({point}): depth {d['z']:.3f} m"
    if c == "calib_undo":
        if calib_pairs[cmd["arm"]]:
            calib_pairs[cmd["arm"]].pop()
        return None
    if c == "calib_clear":
        for k in ([cmd["arm"]] if cmd.get("arm") else list(calib_pairs)):
            calib_pairs[k].clear()
        return "calibration points cleared"
    if c == "calib_solve":
        global calib_result
        res = calibmod.solve(calib_pairs, {k: base_pose(k) for k in ARMS})
        calib_result = {k: v for k, v in res.items() if k != "T_world_cam"}
        stamp = time.strftime("%Y-%m-%dT%H:%M:%S")
        cam = registry.camera()
        if cam:
            registry.set_entry_fields(cam["sensor_id"], {
                "T_world_cam": res["T_world_cam"],
                "base_pose": res["camera"]["position"] + [res["camera"]["yaw_deg"]],
                "base_pose_source": f"camera calibration {stamp}",
                "calibration": {"mode": res["mode"], "camera": res["camera"], "arms": res["arms"], "at": stamp},
            })
        for slot, r in res["arms"].items():
            rob = registry.robot_for_slot(slot)
            if rob:
                registry.set_entry_fields(rob["robot_id"], {
                    "base_pose": r["base_pose"],
                    "base_pose_source": f"camera calibration {stamp} (rms {r['rms_m'] * 1000:.0f} mm, n={r['n']})",
                    "base_tilt_deg": r["tilt_deg"],
                })
        bump_registry()
        summary = ", ".join(f"Arm {k}: rms {v['rms_m'] * 1000:.0f} mm (n={v['n']})" for k, v in res["arms"].items())
        return f"calibrated — {summary}" + ("" if cam else " (register the camera to store the result)")

    # ---- Step 1: discover & register ----
    if c == "discover":
        if registry.discovering:
            raise RuntimeError("discovery already running")
        log("Discovery started (Kortex scan + depth cameras)")
        bump_registry()
        try:
            d = registry.discover({i: a.ip for i, a in ARMS.items()}, scan=cmd.get("scan", True))
        finally:
            bump_registry()
        for e in d["errors"]:
            log(e, "error")
        return f"discovered {len(d['robots'])} robot(s), {len(d['sensors'])} sensor(s)"
    if c == "register":
        done = registry.register(cmd.get("ids"))
        bump_registry()
        return f"registered {', '.join(done) or 'nothing'}"
    if c == "unregister":
        registry.unregister(cmd["id"])
        bump_registry()
        return f"unregistered {cmd['id']}"
    if c == "set_pose":
        registry.set_pose(cmd["id"], cmd["pose"])
        bump_registry()
        return f"{cmd['id']} base pose set to {cmd['pose']}"
    if c == "set_limits":
        registry.set_limits(cmd["id"], cmd["limits"])
        bump_registry()
        return f"{cmd['id']} limits updated"
    if c == "task_plan":
        pick, drop = [float(v) for v in cmd["pick"]], [float(v) for v in cmd["drop"]]
        p = task_runner.make_plan(pick, drop, float(cmd.get("speed", 25)))
        return f"Task plan: {p['chosen'] or 'no safe plan'} - {p['rule']}"
    if c == "campaign_run":
        campaign_runner.start(int(cmd.get("n", 20)), float(cmd.get("rate", 12)))
        return None
    if c == "campaign_stop":
        campaign_runner.stop()
        return "Campaign stopping after the current trial"
    if c == "task_random":
        p = task_runner.make_random(cmd.get("kind", "any"), float(cmd.get("speed", 25)))
        if cmd.get("simulate", True) and task_runner.sim is None:
            task_runner.simulate(float(cmd.get("rate", 4)))
        return f"Random {p['random']} task: {p['chosen']} - pick {p['task']['pick']} drop {p['task']['drop']}"
    if c == "task_simulate":
        task_runner.simulate(float(cmd.get("rate", 4)))
        return "Sandbox simulation started"
    if c == "task_commit":
        task_runner.commit()
        return None
    if c == "task_stop":
        task_runner.stop()
        return "Task stopped"
    if c == "sandbox_view":
        sandbox.post("/view", {"preset": cmd.get("preset", "iso")})
        return None
    if c == "registry_to_alloy":
        if not registry.data["robots"] and not registry.data["sensors"]:
            raise RuntimeError("registry is empty — discover and register first")
        p = subprocess.run([NARP_PY, "-m", "narp.alloy_registry"], cwd=ROOT, capture_output=True,
                           text=True, timeout=120)
        if p.returncode != 0:
            raise RuntimeError((p.stderr or p.stdout).strip().splitlines()[-1])
        return f"registry uploaded to Alloy: {json.loads(p.stdout.strip().splitlines()[-1])['path']}"
    raise ValueError(f"unknown command {c}")


QUIET = {"gripper", "stop", "step_pose", "step_joint", "sandbox_view"}


@app.websocket("/ws")
async def ws_endpoint(ws: WebSocket) -> None:
    await ws.accept()
    clients.add(ws)
    await ws.send_text(json.dumps(registry_msg()))
    await ws.send_text(json.dumps(snapshot()))
    try:
        while True:
            cmd = json.loads(await ws.receive_text())
            try:
                msg = await asyncio.to_thread(handle, cmd)
                if msg and cmd.get("cmd") not in QUIET:
                    log(msg)
            except Exception as e:
                log(f"{cmd.get('cmd')}: {e}", "error")
                await ws.send_text(json.dumps({"type": "error", "msg": str(e)}))
    except WebSocketDisconnect:
        pass
    finally:
        clients.discard(ws)


@app.get("/campaign/report")
async def campaign_report() -> Response:
    """The last campaign's report.md, rendered as a simple page."""
    path = campaign_runner.status.get("report")
    if not path or not Path(path).exists():
        return Response("No campaign report yet.", media_type="text/plain", status_code=404)
    return Response(md_page(Path(path).read_text()), media_type="text/html")


def md_page(md: str) -> str:
    import html
    import re
    out, in_table, in_list = [], False, False
    def inline(t: str) -> str:
        t = html.escape(t)
        t = re.sub(r"\*\*(.+?)\*\*", r"<b>\1</b>", t)
        t = re.sub(r"`(.+?)`", r"<code>\1</code>", t)
        return re.sub(r"(?<!\w)_(.+?)_(?!\w)", r"<i>\1</i>", t)
    for line in md.splitlines():
        if line.startswith("|"):
            if in_list:
                out.append("</ul>"); in_list = False
            cells = [c.strip() for c in line.strip("|").split("|")]
            if all(set(c) <= {"-"} for c in cells):
                continue
            if not in_table:
                out.append("<table><tr>" + "".join(f"<th>{inline(c)}</th>" for c in cells) + "</tr>")
                in_table = True
            else:
                out.append("<tr>" + "".join(f"<td>{inline(c)}</td>" for c in cells) + "</tr>")
            continue
        if in_table:
            out.append("</table>"); in_table = False
        if line.startswith("- "):
            if not in_list:
                out.append("<ul>"); in_list = True
            out.append(f"<li>{inline(line[2:])}</li>")
            continue
        if in_list:
            out.append("</ul>"); in_list = False
        m = re.match(r"(#+) (.*)", line)
        if m:
            out.append(f"<h{len(m.group(1))}>{inline(m.group(2))}</h{len(m.group(1))}>")
        elif line.strip():
            out.append(f"<p>{inline(line)}</p>")
    if in_table:
        out.append("</table>")
    if in_list:
        out.append("</ul>")
    css = ("body{font:15px/1.5 Arial,sans-serif;background:#f7f2ea;color:#121212;max-width:1100px;margin:30px auto;padding:0 20px}"
           "h1{font-size:2.4rem;text-transform:uppercase;letter-spacing:-.04em}h2{text-transform:uppercase;border-top:3px solid #121212;padding-top:14px}"
           "h3{color:#6f2dbd}table{border-collapse:collapse;background:#fffaf2;border:3px solid #121212;box-shadow:5px 5px 0 #121212;margin:8px 0 18px;font:12px ui-monospace,monospace}"
           "th{background:#121212;color:#fffaf2;padding:5px 8px;text-align:left}td{padding:4px 8px;border-bottom:1px solid #cfc2b3}"
           "code{background:#e6dbf7;padding:0 4px}li{margin:3px 0}")
    return f"<!doctype html><meta charset=utf-8><title>NARP campaign report</title><style>{css}</style>" + "\n".join(out)


@app.get("/")
async def index() -> FileResponse:
    return FileResponse(HERE / "static" / "index.html")
