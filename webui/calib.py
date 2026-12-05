"""Camera <-> arm extrinsic calibration from clicked gripper points.

For each arm we collect pairs (p_cam, p_base):
  p_cam  = 3D point under the clicked pixel, from the OAK depth (camera optical frame)
  p_base = the arm's tool position at that moment (its own base frame, from the arm controller)
A rigid fit (Kabsch) gives T_cam<-base for that arm.

World frame (when both arms are calibrated): origin midway between the two bases, z = mean of the
two base z-axes (arms stand on the same table), x from Arm A's base towards Arm B's.
With one arm calibrated, that arm keeps its registered base pose and the camera is placed relative to it.
"""
from __future__ import annotations

import math

import numpy as np


def kabsch(src: np.ndarray, dst: np.ndarray) -> tuple[np.ndarray, float]:
    """Rigid T (4x4) with dst ≈ T @ src. Returns (T, rms metres)."""
    cs, cd = src.mean(0), dst.mean(0)
    H = (src - cs).T @ (dst - cd)
    U, _, Vt = np.linalg.svd(H)
    d = np.sign(np.linalg.det(Vt.T @ U.T))
    R = Vt.T @ np.diag([1, 1, d]) @ U.T
    t = cd - R @ cs
    T = np.eye(4)
    T[:3, :3], T[:3, 3] = R, t
    res = (src @ R.T + t) - dst
    return T, float(np.sqrt((res ** 2).sum(1).mean()))


def pose_to_T(pose: list[float]) -> np.ndarray:
    x, y, z, yaw = pose
    c, s = math.cos(math.radians(yaw)), math.sin(math.radians(yaw))
    T = np.eye(4)
    T[:3, :3] = [[c, -s, 0], [s, c, 0], [0, 0, 1]]
    T[:3, 3] = [x, y, z]
    return T


def T_to_pose(T: np.ndarray) -> tuple[list[float], float]:
    """Project a base transform to [x, y, z, yaw]; also return its tilt from vertical (deg)."""
    yaw = math.degrees(math.atan2(T[1, 0], T[0, 0]))
    tilt = math.degrees(math.acos(max(-1.0, min(1.0, T[2, 2]))))
    return [float(T[0, 3]), float(T[1, 3]), float(T[2, 3]), yaw], tilt


def check_spread(base_pts: np.ndarray) -> str | None:
    if len(base_pts) < 3:
        return "need at least 3 points"
    c = base_pts - base_pts.mean(0)
    sv = np.linalg.svd(c, compute_uv=False)
    if sv[1] < 0.05:
        return "points are too close to a line — move the gripper to more varied positions"
    return None


def solve(pairs: dict[str, list[dict]], registered_poses: dict[str, list[float]]) -> dict:
    fits = {}
    for slot, pts in pairs.items():
        if len(pts) < 3:
            continue
        cam = np.array([p["cam"] for p in pts], float)
        base = np.array([p["base"] for p in pts], float)
        problem = check_spread(base)
        if problem:
            raise ValueError(f"Arm {slot}: {problem}")
        T, rms = kabsch(base, cam)  # cam ≈ T_cam_base @ base
        res = np.linalg.norm((base @ T[:3, :3].T + T[:3, 3]) - cam, axis=1)
        fits[slot] = {"T_cam_base": T, "rms": rms, "max_err": float(res.max()), "n": len(pts)}
    if not fits:
        raise ValueError("need at least 3 clicked points on one arm")

    if len(fits) >= 2 and {"A", "B"} <= set(fits):
        TA, TB = fits["A"]["T_cam_base"], fits["B"]["T_cam_base"]
        z = TA[:3, 2] + TB[:3, 2]
        z /= np.linalg.norm(z)
        o = (TA[:3, 3] + TB[:3, 3]) / 2
        ab = TB[:3, 3] - TA[:3, 3]
        x = ab - ab.dot(z) * z
        x /= np.linalg.norm(x)
        y = np.cross(z, x)
        T_cam_world = np.eye(4)
        T_cam_world[:3, :3] = np.column_stack([x, y, z])
        T_cam_world[:3, 3] = o
        T_world_cam = np.linalg.inv(T_cam_world)
        mode = "both arms (world = midpoint of bases, z up, x from A to B)"
    else:
        slot = next(iter(fits))
        T_world_base = pose_to_T(registered_poses[slot])
        T_world_cam = T_world_base @ np.linalg.inv(fits[slot]["T_cam_base"])
        mode = f"Arm {slot} only (its registered base pose is kept as the anchor)"

    out = {"mode": mode, "T_world_cam": T_world_cam.round(6).tolist(), "arms": {}}
    for slot, f in fits.items():
        T_world_base = T_world_cam @ f["T_cam_base"]
        pose, tilt = T_to_pose(T_world_base)
        out["arms"][slot] = {"base_pose": [round(v, 4) for v in pose[:3]] + [round(pose[3], 2)],
                             "tilt_deg": round(tilt, 2), "rms_m": round(f["rms"], 4),
                             "max_err_m": round(f["max_err"], 4), "n": f["n"]}
    cam_pos = T_world_cam[:3, 3]
    fwd = T_world_cam[:3, 2]  # optical axis in world
    out["camera"] = {
        "position": [round(float(v), 4) for v in cam_pos],
        "yaw_deg": round(math.degrees(math.atan2(fwd[1], fwd[0])), 2),
        "pitch_deg": round(math.degrees(math.asin(max(-1, min(1, fwd[2])))), 2),
    }
    return out
