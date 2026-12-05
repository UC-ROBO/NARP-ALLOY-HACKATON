"""Automatic camera <-> arms calibration from one depth frame. No clicks, no arm motion.

1. RANSAC finds the table plane in the depth image  -> camera height, pitch and roll relative to the table.
2. Each arm's surface (Gen3 lite meshes posed with its live joint angles) is searched over position + yaw on
   that plane; a pose scores well when the model's points land on measured depth (inliers) and badly when the
   camera sees *through* where the model claims solid arm (free-space violations).
3. The best non-overlapping pair (A, B) is refined locally (x, y, yaw, height, small tilt).
4. World frame = midpoint of the two bases, z = table normal, x from Arm A towards Arm B (same as calib.solve).
"""
from __future__ import annotations

import math
import time

import numpy as np

from narp import scene

from . import kinematics

INLIER_M = 0.03     # |measured - predicted| depth for a model point to count as seen
VIOLATION_M = 0.06  # measured depth this far *behind* a model point = camera sees through the "arm"


def _Tz(x: float, y: float, yaw: float, dz: float = 0.0, rx: float = 0.0, ry: float = 0.0) -> np.ndarray:
    c, s = math.cos(yaw), math.sin(yaw)
    T = np.eye(4)
    T[:3, :3] = [[c, -s, 0], [s, c, 0], [0, 0, 1]]
    if rx or ry:
        cx, sx, cy, sy = math.cos(rx), math.sin(rx), math.cos(ry), math.sin(ry)
        T[:3, :3] = np.array([[1, 0, 0], [0, cx, -sx], [0, sx, cx]]) @ np.array([[cy, 0, sy], [0, 1, 0], [-sy, 0, cy]]) @ T[:3, :3]
    T[:3, 3] = [x, y, dz]
    return T


class DepthScorer:
    def __init__(self, depth: np.ndarray, K: np.ndarray) -> None:
        self.D, self.K = depth, K
        self.h, self.w = depth.shape

    def score(self, Pc: np.ndarray, soft: bool = False) -> np.ndarray:
        """Pc (..., N, 3) camera-frame model points -> score per leading index."""
        z = Pc[..., 2]
        zs = np.where(z > 0.1, z, 1.0)
        u = np.rint(self.K[0, 0] * Pc[..., 0] / zs + self.K[0, 2]).astype(np.int32)
        v = np.rint(self.K[1, 1] * Pc[..., 1] / zs + self.K[1, 2]).astype(np.int32)
        ok = (z > 0.1) & (u >= 0) & (u < self.w) & (v >= 0) & (v < self.h)
        dm = self.D[np.clip(v, 0, self.h - 1), np.clip(u, 0, self.w - 1)]
        has = ok & (dm > 0)
        r = dm - z
        viol = has & (r > VIOLATION_M)
        if soft:
            inl = np.where(has, np.exp(-(r / 0.02) ** 2), 0.0)
        else:
            inl = has & (np.abs(r) < INLIER_M)
        return inl.sum(-1) - 1.5 * viol.sum(-1)

    def stats(self, Pc: np.ndarray) -> dict:
        z = Pc[:, 2]
        zs = np.where(z > 0.1, z, 1.0)
        u = np.rint(self.K[0, 0] * Pc[:, 0] / zs + self.K[0, 2]).astype(int)
        v = np.rint(self.K[1, 1] * Pc[:, 1] / zs + self.K[1, 2]).astype(int)
        ok = (z > 0.1) & (u >= 0) & (u < self.w) & (v >= 0) & (v < self.h)
        dm = self.D[np.clip(v, 0, self.h - 1), np.clip(u, 0, self.w - 1)]
        has = ok & (dm > 0)
        r = dm - z
        inl = has & (np.abs(r) < INLIER_M)
        viol = has & (r > VIOLATION_M)
        return {"in_view": int(ok.sum()), "with_depth": int(has.sum()), "inliers": int(inl.sum()),
                "violations": int(viol.sum()),
                "inlier_rms_mm": round(float(np.sqrt((r[inl] ** 2).mean())) * 1000, 1) if inl.any() else None,
                "fit": round(float(inl.sum() / max(1, inl.sum() + viol.sum())), 3)}


def _search(scorer: DepthScorer, T_cp: np.ndarray, P: np.ndarray, xs: np.ndarray, ys: np.ndarray,
            yaws: np.ndarray) -> np.ndarray:
    """Coarse grid over base (x, y, yaw) on the table plane. Returns array (n_yaw, n_x*n_y) of scores."""
    R, t = T_cp[:3, :3], T_cp[:3, 3]
    G = np.stack(np.meshgrid(xs, ys, indexing="ij"), -1).reshape(-1, 2)
    G3 = np.column_stack([G, np.zeros(len(G))])
    Gc = G3 @ R.T + t  # candidate base origins in camera frame
    out = np.empty((len(yaws), len(G)))
    for i, yaw in enumerate(yaws):
        c, s = math.cos(yaw), math.sin(yaw)
        Py = P @ np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]]).T
        Pc_rel = Py @ R.T  # rotated model in camera axes
        for j in range(0, len(G), 512):  # chunk to bound memory
            out[i, j:j + 512] = scorer.score(Gc[j:j + 512, None, :] + Pc_rel[None])
    return out


def _peaks(scores: np.ndarray, xs, ys, yaws, k: int = 4, sep: float = 0.25) -> list[tuple]:
    """Top-k (score, x, y, yaw) peaks at least `sep` apart."""
    nx, ny = len(xs), len(ys)
    best_yaw = scores.argmax(0)
    best = scores.max(0)
    order = np.argsort(-best)
    out = []
    for idx in order:
        x, y = xs[idx // ny], ys[idx % ny]
        if all(math.hypot(x - p[1], y - p[2]) > sep for p in out):
            out.append((float(best[idx]), float(x), float(y), float(yaws[best_yaw[idx]])))
            if len(out) >= k:
                break
    return out


def _refine(scorer: DepthScorer, T_cp: np.ndarray, P: np.ndarray, x0: tuple) -> tuple[np.ndarray, float]:
    """Coordinate descent over (x, y, yaw, dz, rx, ry) on the soft score."""
    p = np.array([x0[0], x0[1], x0[2], 0.0, 0.0, 0.0])
    steps = np.array([0.02, 0.02, math.radians(5), 0.02, math.radians(2), math.radians(2)])
    lim = np.array([9, 9, 9, 0.08, math.radians(6), math.radians(6)])

    def f(q):
        T = T_cp @ _Tz(*q)
        return float(scorer.score(P @ T[:3, :3].T + T[:3, 3], soft=True))

    best = f(p)
    for _ in range(6):
        improved = True
        while improved:
            improved = False
            for i in range(6):
                for sgn in (1, -1):
                    q = p.copy()
                    q[i] += sgn * steps[i]
                    if i >= 3 and abs(q[i]) > lim[i]:
                        continue
                    v = f(q)
                    if v > best:
                        p, best, improved = q, v, True
        steps /= 2
    return T_cp @ _Tz(*p), best


def _place(scorer: DepthScorer, T_cp: np.ndarray, Pc: np.ndarray, Pf: np.ndarray, xy) -> float:
    """Best soft score of a model placed near plane position xy (any yaw)."""
    xs = np.arange(xy[0] - 0.06, xy[0] + 0.061, 0.02)
    ys = np.arange(xy[1] - 0.06, xy[1] + 0.061, 0.02)
    yaws = np.radians(np.arange(0, 360, 10))
    pk = _peaks(_search(scorer, T_cp, Pc, xs, ys, yaws), xs, ys, yaws, k=1)[0]
    return _refine(scorer, T_cp, Pf, pk[1:])[1]


def calibrate(depth: np.ndarray, K: np.ndarray, joints: dict[str, list[float]]) -> dict:
    t0 = time.time()
    pts, _ = scene.depth_to_points(depth, K, step=1, zmax=3.5)
    if len(pts) < 2000:
        raise ValueError("too little valid depth — is the camera covered or too close?")
    table = scene.pick_table(scene.ransac_planes(pts, n_planes=4, iters=400))
    if table is None:
        raise ValueError("could not find the table plane in the depth image")
    n, d = table["n"], table["d"]
    T_cp = scene.plane_frame(n, d)  # camera <- plane frame
    inl = np.abs(pts @ n + d) < 0.015
    Pp = (pts[inl] - T_cp[:3, 3]) @ T_cp[:3, :3]  # table points in plane coords
    lo, hi = np.percentile(Pp[:, :2], 1, 0) - 0.35, np.percentile(Pp[:, :2], 99, 0) + 0.35
    xs, ys = np.arange(lo[0], hi[0], 0.04), np.arange(lo[1], hi[1], 0.04)
    yaws = np.radians(np.arange(0, 360, 10))
    scorer = DepthScorer(depth, K)

    models_coarse = {s: kinematics.arm_points(q, per_link=60) for s, q in joints.items()}
    models_fine = {s: kinematics.arm_points(q, per_link=220) for s, q in joints.items()}
    peaks = {s: _peaks(_search(scorer, T_cp, models_coarse[s], xs, ys, yaws), xs, ys, yaws) for s in joints}

    # refine each arm's top peaks, then choose the best non-overlapping assignment
    refined = {s: [(_refine(scorer, T_cp, models_fine[s], pk[1:]), pk) for pk in peaks[s][:3]] for s in joints}
    slots = list(joints)
    if len(slots) == 2:
        a, b = slots
        best = None
        for (Ta, sa), _ in refined[a]:
            for (Tb, sb), _ in refined[b]:
                if np.linalg.norm(Ta[:3, 3] - Tb[:3, 3]) < 0.25:
                    continue
                if best is None or sa + sb > best[0]:
                    best = (sa + sb, {a: (Ta, sa), b: (Tb, sb)})
        if best is None:
            raise ValueError("could not place both arms separately — are both visible to the camera?")
        chosen = best[1]
        # identity check: how much worse is the same geometry with A and B swapped?
        Tinv = np.linalg.inv(T_cp)
        xy = {k: (Tinv @ chosen[k][0][:, 3])[:2] for k in (a, b)}
        swap = (_place(scorer, T_cp, models_coarse[a], models_fine[a], xy[b])
                + _place(scorer, T_cp, models_coarse[b], models_fine[b], xy[a]))
        margin = (best[0] - swap) / best[0] if best[0] > 0 else 0.0
    else:
        s = slots[0]
        (T, sc), _ = max(refined[s], key=lambda r: r[0][1])
        chosen, margin = {s: (T, sc)}, 1.0

    fits = {s: {"T_cam_base": T, **scorer.stats(models_fine[s] @ T[:3, :3].T + T[:3, 3])} for s, (T, _) in chosen.items()}
    return {"fits": fits, "table": {"n_cam": n.round(5).tolist(), "camera_height_m": round(d, 4)},
            "identity_margin": round(float(margin), 3), "seconds": round(time.time() - t0, 2)}


def to_world(res: dict, registered: dict[str, list[float]]) -> dict:
    """Same world convention as calib.solve. With one arm, that arm's registered pose anchors the world."""
    from .calib import T_to_pose, pose_to_T
    fits = res["fits"]
    if {"A", "B"} <= set(fits):
        TA, TB = fits["A"]["T_cam_base"], fits["B"]["T_cam_base"]
        z = TA[:3, 2] + TB[:3, 2]
        z /= np.linalg.norm(z)
        o = (TA[:3, 3] + TB[:3, 3]) / 2
        ab = TB[:3, 3] - TA[:3, 3]
        x = ab - ab.dot(z) * z
        x /= np.linalg.norm(x)
        T_cam_world = np.eye(4)
        T_cam_world[:3, :3] = np.column_stack([x, y := np.cross(z, x), z])
        T_cam_world[:3, 3] = o
        T_world_cam = np.linalg.inv(T_cam_world)
        mode = "auto (depth model fit, both arms)"
    else:
        s = next(iter(fits))
        T_world_cam = pose_to_T(registered[s]) @ np.linalg.inv(fits[s]["T_cam_base"])
        mode = f"auto (depth model fit, Arm {s} anchors the world)"
    arms = {}
    for s, f in fits.items():
        pose, tilt = T_to_pose(T_world_cam @ f["T_cam_base"])
        arms[s] = {"base_pose": [round(v, 4) for v in pose[:3]] + [round(pose[3], 2)], "tilt_deg": round(tilt, 2),
                   **{k: v for k, v in f.items() if k != "T_cam_base"}}
    out = {"mode": mode, "T_world_cam": T_world_cam.round(6).tolist(), "arms": arms,
           "identity_margin": res["identity_margin"], "seconds": res["seconds"], "table": res["table"]}
    if len(arms) == 2:
        out["separation_m"] = round(math.dist(arms["A"]["base_pose"][:2], arms["B"]["base_pose"][:2]), 4)
    return out
