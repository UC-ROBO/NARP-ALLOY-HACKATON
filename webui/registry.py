"""Step 1 — Discover & Register.

Every robot (whatever its controller) and the centre depth camera end up as one registry entry:
  robot_id, type, control_arch, base_pose, reach_limits, joints, sensors  (+ identity details)

Robots are found by probing Kortex (TCP 10000) on the arm subnet; cameras by asking depthai
(in the Python 3.12 env, via narp.discover_cameras). The registry is persisted to registry.json.
base_pose is [x, y, z, yaw_deg] of the device in the shared workspace frame and is operator-set.
"""
from __future__ import annotations

import copy
import json
import os
import socket
import subprocess
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from kortex_api.RouterClient import RouterClient
from kortex_api.SessionManager import SessionManager
from kortex_api.TCPTransport import TCPTransport
from kortex_api.autogen.client_stubs.BaseClientRpc import BaseClient
from kortex_api.autogen.client_stubs.ControlConfigClientRpc import ControlConfigClient
from kortex_api.autogen.client_stubs.DeviceConfigClientRpc import DeviceConfigClient
from kortex_api.autogen.client_stubs.DeviceManagerClientRpc import DeviceManagerClient
from kortex_api.autogen.messages import Common_pb2, Session_pb2

HERE = Path(__file__).parent
ROOT = HERE.parent
REG_FILE = HERE / "registry.json"
NARP_PY = os.environ.get("NARP_PY", str(Path.home() / "narp312" / "bin" / "python"))
SCAN_SUBNET = os.environ.get("ARM_SCAN_SUBNET", "192.168.1.")
SCAN_RANGE = range(2, 41)

# Shared workspace frame: origin on the table between the arms, z up. Operator edits these.
DEFAULT_POSES = {          # keyed by console slot
    "A": [-0.40, 0.0, 0.0, 0.0],
    "B": [0.40, 0.0, 0.0, 180.0],
    "camera": [0.0, -0.45, 0.55, 90.0],
}
DEFAULT_LIMITS = {
    "max_reach_m": 0.76,       # Gen3 lite datasheet reach
    "shoulder_height_m": 0.243,  # base -> joint 2 axis (URDF: 0.12825 + 0.115)
    "z_min_m": 0.03,           # keep the tool this far above the mounting surface (base frame)
    "min_clearance_m": 0.20,   # tool-to-tool distance the console refuses to go below
}
FAMILIES = {
    # family: (robot_id stem, human type, reach m, shoulder height m, URDF/mesh source)
    "gen3lite": ("kinova-gen3lite", "Kinova Gen3 lite 6-DoF manipulator", 0.76, 0.243,
                 "ros2_kortex kortex_description/arms/gen3_lite/6dof"),
    "gen3": ("kinova-gen3", "Kinova Gen3 manipulator", 0.891, 0.2848,
             "ros2_kortex kortex_description/arms/gen3"),
}


def family_of(info: dict) -> str:
    """Gen3 lite uses medium actuators and model numbers starting with L31; Gen3 does not."""
    if str(info.get("model_number", "")).startswith("L") or any(d["kind"] == "MEDIUM_ACTUATOR" for d in info["devices"]):
        return "gen3lite"
    return "gen3"


def robot_id_for(slot: str | None, info: dict) -> str:
    stem = FAMILIES[family_of(info)][0]
    return f"{stem}-{slot}" if slot else f"{stem}-{info['serial']}"


def _now() -> str:
    return time.strftime("%Y-%m-%dT%H:%M:%S")


def _fw(v: int) -> str:
    return f"{v >> 24}.{(v >> 16) & 0xFF}.{(v >> 8) & 0xFF}"


def _link(ip: str) -> dict:
    """How this laptop reaches the IP (USB-RNDIS vs ethernet, NAT alias or native)."""
    try:
        r = json.loads(subprocess.run(["ip", "-j", "route", "get", ip], capture_output=True,
                                      text=True, timeout=2).stdout)[0]
        dev = r.get("dev", "?")
        drv = Path(f"/sys/class/net/{dev}/device/driver").resolve().name
        kind = "usb-rndis (micro-USB)" if drv == "rndis_host" else drv
        return {"interface": dev, "medium": kind, "local_ip": r.get("prefsrc"),
                "nat_alias": kind.startswith("usb-rndis") and ip != "192.168.1.10"}
    except Exception:
        return {"interface": None, "medium": "unknown"}


def port_open(ip: str, port: int = 10000, timeout: float = 0.3) -> bool:
    try:
        with socket.create_connection((ip, port), timeout=timeout):
            return True
    except OSError:
        return False


def probe_kortex(ip: str, user: str = "admin", password: str = "admin") -> dict:
    """Open a short session and read identity, hardware, limits."""
    t = TCPTransport()
    r = RouterClient(t, lambda e: None)
    t.connect(ip, 10000)
    s = SessionManager(r)
    s.CreateSession(Session_pb2.CreateSessionInfo(username=user, password=password,
                                                  session_inactivity_timeout=10000,
                                                  connection_inactivity_timeout=2000))
    try:
        dc, dm, cc, base = DeviceConfigClient(r), DeviceManagerClient(r), ControlConfigClient(r), BaseClient(r)
        devices = []
        for d in dm.ReadAllDevices().device_handle:
            entry = {"device_id": d.device_identifier, "order": d.order,
                     "kind": Common_pb2.DeviceTypes.Name(d.device_type)}
            try:
                entry["serial"] = dc.GetSerialNumber(deviceId=d.device_identifier).serial_number
            except Exception:
                pass
            devices.append(entry)
        devices.sort(key=lambda x: x["order"])
        hard = cc.GetKinematicHardLimits()
        tool = cc.GetToolConfiguration().tool_transform
        actuators = [d for d in devices if d["kind"].endswith("ACTUATOR")]
        return {
            "ip": ip,
            "serial": dc.GetSerialNumber().serial_number,
            "mac": dc.GetMACAddress().mac_address.hex(":"),
            "model_number": dc.GetModelNumber().model_number,
            "part_number": dc.GetPartNumber().part_number,
            "firmware": _fw(dc.GetFirmwareVersion().firmware_version),
            "n_joints": base.GetActuatorCount().count,
            "devices": devices,
            "actuators": actuators,
            "has_gripper": any(d["kind"] == "GRIPPER" for d in devices),
            "has_vision_module": any(d["kind"] == "VISION" for d in devices),
            "hard_limits": {
                "twist_linear_mps": round(hard.twist_linear, 3),
                "twist_angular_dps": round(hard.twist_angular, 2),
                "joint_speed_dps": [round(v, 2) for v in hard.joint_speed_limits],
                "joint_accel_dps2": [round(v, 2) for v in hard.joint_acceleration_limits],
            },
            "tool_transform": {"x": tool.x, "y": tool.y, "z": tool.z,
                               "theta_x": tool.theta_x, "theta_y": tool.theta_y, "theta_z": tool.theta_z},
            "link": _link(ip),
        }
    finally:
        try:
            s.CloseSession()
        finally:
            t.disconnect()


def discover_cameras(timeout: float = 40.0) -> list[dict]:
    # if the live camera service owns the camera, ask it instead of trying to open the device
    import urllib.request
    try:
        with urllib.request.urlopen(f"http://127.0.0.1:{os.environ.get('CAM_PORT', '8001')}/info", timeout=1) as r:
            info = json.loads(r.read())
        if info.get("device_id"):
            return [info]
    except Exception:
        pass
    try:
        p = subprocess.run([NARP_PY, "-m", "narp.discover_cameras"], cwd=ROOT, capture_output=True,
                           text=True, timeout=timeout)
        return json.loads(p.stdout or "[]")
    except Exception as e:
        return [{"error": f"camera discovery failed: {e}"}]


# ---------------- registry entries ----------------
def robot_entry(slot: str | None, info: dict, prev: dict | None) -> dict:
    rid = robot_id_for(slot, info)
    fam = family_of(info)
    _, type_name, reach, shoulder, urdf = FAMILIES[fam]
    prev = prev or {}
    joints = []
    for i, a in enumerate(info["actuators"]):
        joints.append({
            "index": i + 1, "actuator": a["kind"].replace("_ACTUATOR", "").lower(), "serial": a.get("serial"),
            "type": "revolute", "torque_sensing": True,
            "max_speed_dps": info["hard_limits"]["joint_speed_dps"][i] if i < len(info["hard_limits"]["joint_speed_dps"]) else None,
            "max_accel_dps2": info["hard_limits"]["joint_accel_dps2"][i] if i < len(info["hard_limits"]["joint_accel_dps2"]) else None,
            "position_limits": "enforced by controller",
        })
    sensors = [{"kind": "joint_torque", "count": len(joints)},
               {"kind": "joint_encoders", "count": len(joints)},
               {"kind": "base_imu"},
               {"kind": "tool_wrench_estimate"}]
    if info["has_gripper"]:
        g = next(d for d in info["devices"] if d["kind"] == "GRIPPER")
        sensors.append({"kind": "gripper", "serial": g.get("serial"), "feedback": "position 0-100%"})
    if info["has_vision_module"]:
        sensors.append({"kind": "wrist_vision_module"})
    return {
        "robot_id": rid,
        "slot": slot,
        "type": type_name,
        "family": fam,
        "kinematic_model": urdf,
        "vendor": "Kinova",
        "identity": {k: info[k] for k in ("serial", "mac", "model_number", "part_number", "firmware", "ip")},
        "control_arch": {
            "adapter": "narp.kortex",
            "api": "Kinova Kortex API v2 (protobuf RPC)",
            "command_channel": f"TCP {info['ip']}:10000",
            "feedback_channel": f"UDP {info['ip']}:10001 (BaseCyclic, polled 100 Hz)",
            "servoing": "single-level (high-level actions, twist, joint speed)",
            "link": info["link"],
        },
        "base_pose": prev.get("base_pose") or DEFAULT_POSES.get(slot or "", [0.0, 0.0, 0.0, 0.0]),
        "base_pose_source": prev.get("base_pose_source", "default (not measured)"),
        "reach_limits": {**DEFAULT_LIMITS, **{k: v for k, v in (prev.get("reach_limits") or {}).items()
                                              if k in ("z_min_m", "min_clearance_m")},
                         "max_reach_m": reach, "shoulder_height_m": shoulder,
                         "max_twist_linear_mps": info["hard_limits"]["twist_linear_mps"],
                         "max_twist_angular_dps": info["hard_limits"]["twist_angular_dps"]},
        "tool_transform": info["tool_transform"],
        "joints": joints,
        "sensors": sensors,
        "devices": info["devices"],
        "status": "online",
        "registered_at": prev.get("registered_at") or _now(),
        "last_seen": _now(),
    }


def camera_entry(cam: dict, prev: dict | None) -> dict:
    prev = prev or {}
    sid = f"oak-{cam['device_id']}"
    return {
        "sensor_id": sid,
        "type": "stereo depth camera" if cam.get("depth") else "camera",
        "vendor": cam.get("vendor", "Luxonis"),
        "model": cam.get("product") or cam.get("model"),
        "identity": {"device_id": cam["device_id"], "board": cam.get("board"), "protocol": cam.get("protocol")},
        "control_arch": {"adapter": "narp.depthai", "api": "DepthAI v3", "link": f"USB ({cam.get('usb_speed', '?')})"},
        "role": "centre workspace camera",
        "base_pose": prev.get("base_pose") or DEFAULT_POSES["camera"],
        "base_pose_source": prev.get("base_pose_source", "default (not measured)"),
        "streams": cam.get("cameras", []),
        "stereo_baseline_m": cam.get("stereo_baseline_m"),
        "imu": cam.get("imu"),
        "status": "online" if cam.get("available", True) else f"busy ({cam.get('error', '')[:60]})",
        "registered_at": prev.get("registered_at") or _now(),
        "last_seen": _now(),
    }


class Registry:
    def __init__(self) -> None:
        self.lock = threading.Lock()
        self.data = {"robots": {}, "sensors": {}, "frame": "workspace: origin on table between arms, z up, metres",
                     "updated": None}
        self.discovery: dict | None = None
        self.discovering = False
        try:
            self.data.update(json.loads(REG_FILE.read_text()))
        except Exception:
            pass

    def save(self) -> None:
        self.data["updated"] = _now()
        REG_FILE.write_text(json.dumps(self.data, indent=2))

    def discover(self, slots: dict[str, str], scan: bool = True) -> dict:
        """slots: {"A": ip, "B": ip} for arms attached to the console."""
        self.discovering = True
        try:
            ips = set(slots.values()) | {r["identity"]["ip"] for r in self.data["robots"].values()}
            if scan:
                cand = [f"{SCAN_SUBNET}{i}" for i in SCAN_RANGE]
                with ThreadPoolExecutor(32) as ex:
                    ips |= {ip for ip, ok in zip(cand, ex.map(port_open, cand)) if ok}
            by_ip = {v: k for k, v in slots.items()}
            robots, errors = [], []
            with ThreadPoolExecutor(8) as ex:
                futs = {ip: ex.submit(probe_kortex, ip) for ip in sorted(ips) if port_open(ip)}
            for ip, f in futs.items():
                try:
                    info = f.result()
                    slot = by_ip.get(ip)
                    rid = robot_id_for(slot, info)
                    robots.append(robot_entry(slot, info, self.data["robots"].get(rid)))
                except Exception as e:
                    errors.append(f"{ip}: {e}")
            # the same arm reachable on two IPs would be a routing mistake: flag it
            seen: dict[str, str] = {}
            for r in robots:
                s = r["identity"]["serial"]
                if s in seen:
                    errors.append(f"{r['robot_id']} and {seen[s]} are the same arm ({s}) — check USB/NAT routing")
                seen[s] = r["robot_id"]
            cams = discover_cameras()
            sensors = [camera_entry(c, self.data["sensors"].get(f"oak-{c['device_id']}"))
                       for c in cams if "device_id" in c]
            errors += [c["error"] for c in cams if "device_id" not in c and "error" in c]
            self.discovery = {"t": _now(), "robots": robots, "sensors": sensors, "errors": errors,
                              "scanned": sorted(ips)}
            return self.discovery
        finally:
            self.discovering = False

    def register(self, ids: list[str] | None = None) -> list[str]:
        if not self.discovery:
            raise RuntimeError("run discovery first")
        done = []
        with self.lock:
            for r in self.discovery["robots"]:
                if ids is None or r["robot_id"] in ids:
                    self.data["robots"][r["robot_id"]] = copy.deepcopy(r)
                    done.append(r["robot_id"])
            for s in self.discovery["sensors"]:
                if ids is None or s["sensor_id"] in ids:
                    self.data["sensors"][s["sensor_id"]] = copy.deepcopy(s)
                    done.append(s["sensor_id"])
            # anything registered but not found now is marked offline (kept, not deleted)
            found = {r["robot_id"] for r in self.discovery["robots"]} | {s["sensor_id"] for s in self.discovery["sensors"]}
            for coll in (self.data["robots"], self.data["sensors"]):
                for k, v in coll.items():
                    if k not in found:
                        v["status"] = "offline"
            self.save()
        return done

    def set_pose(self, entity_id: str, pose: list[float]) -> None:
        with self.lock:
            for coll in (self.data["robots"], self.data["sensors"]):
                if entity_id in coll:
                    coll[entity_id]["base_pose"] = [float(v) for v in pose]
                    coll[entity_id]["base_pose_source"] = f"operator {_now()}"
                    self.save()
                    return
        raise KeyError(entity_id)

    def set_limits(self, robot_id: str, limits: dict) -> None:
        with self.lock:
            r = self.data["robots"][robot_id]
            for k in ("z_min_m", "min_clearance_m", "max_reach_m"):
                if k in limits:
                    r["reach_limits"][k] = float(limits[k])
            self.save()

    def unregister(self, entity_id: str) -> None:
        with self.lock:
            self.data["robots"].pop(entity_id, None)
            self.data["sensors"].pop(entity_id, None)
            self.save()

    def robot_for_slot(self, slot: str) -> dict | None:
        for r in self.data["robots"].values():
            if r.get("slot") == slot and r.get("status") != "offline":
                return r
        return None

    def camera(self) -> dict | None:
        cams = [s for s in self.data["sensors"].values() if s.get("status") != "offline"]
        return cams[0] if cams else None

    def set_entry_fields(self, entity_id: str, fields: dict) -> None:
        with self.lock:
            for coll in (self.data["robots"], self.data["sensors"]):
                if entity_id in coll:
                    coll[entity_id].update(fields)
                    self.save()
                    return
        raise KeyError(entity_id)
