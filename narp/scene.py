"""Scene geometry shared by the camera service (py3.12) and the console (py3.14). numpy only.

Frames: camera optical (x right, y down, z forward), world (z up, origin on the table between the arms).
"""
from __future__ import annotations

import numpy as np


def depth_to_points(depth: np.ndarray, K: np.ndarray, step: int = 1, zmin: float = 0.2, zmax: float = 4.0):
    """-> (points (n,3) camera frame, (v, u) pixel indices of each point)."""
    d = depth[::step, ::step]
    vs, us = np.mgrid[0:depth.shape[0]:step, 0:depth.shape[1]:step]
    m = (d > zmin) & (d < zmax)
    z, u, v = d[m], us[m].astype(np.float32), vs[m].astype(np.float32)
    pts = np.stack([(u - K[0, 2]) * z / K[0, 0], (v - K[1, 2]) * z / K[1, 1], z], 1)
    return pts, (vs[m], us[m])


def fit_plane(pts: np.ndarray) -> tuple[np.ndarray, float]:
    c = pts.mean(0)
    n = np.linalg.svd(pts - c, full_matrices=False)[2][2]
    return n, -float(n @ c)


def ransac_planes(pts: np.ndarray, n_planes: int = 3, iters: int = 300, tol: float = 0.015,
                  min_frac: float = 0.03, seed: int = 0) -> list[dict]:
    """Sequential RANSAC. Normals are oriented towards the camera (origin). Returns [{n, d, count}]."""
    rng = np.random.default_rng(seed)
    rest = pts
    out = []
    for _ in range(n_planes):
        if len(rest) < 50:
            break
        best, best_cnt = None, 0
        idx = rng.integers(0, len(rest), size=(iters, 3))
        a, b, c = rest[idx[:, 0]], rest[idx[:, 1]], rest[idx[:, 2]]
        ns = np.cross(b - a, c - a)
        norm = np.linalg.norm(ns, axis=1)
        ok = norm > 1e-9
        ns, a = ns[ok] / norm[ok, None], a[ok]
        ds = -(ns * a).sum(1)
        sub = rest[rng.integers(0, len(rest), size=min(len(rest), 4000))]
        cnt = (np.abs(sub @ ns.T + ds) < tol).sum(0)
        k = int(cnt.argmax())
        best = (ns[k], ds[k])
        inl = np.abs(rest @ best[0] + best[1]) < tol
        best_cnt = int(inl.sum())
        if best_cnt < max(50, min_frac * len(pts)):
            break
        n, d = fit_plane(rest[inl])
        if d < 0:  # orient normal towards the camera: n·0 + d > 0
            n, d = -n, -d
        inl = np.abs(rest @ n + d) < tol
        out.append({"n": n, "d": float(d), "count": int(inl.sum())})
        rest = rest[~inl]
    return out


def pick_table(planes: list[dict], up_hint: np.ndarray | None = None) -> dict | None:
    """The table: a roughly horizontal plane (normal near the 'up' hint, default image-up = -y),
    and among those the closest to the camera (a table sits above the floor)."""
    up = np.array([0.0, -1.0, 0.0]) if up_hint is None else up_hint / np.linalg.norm(up_hint)
    cands = [p for p in planes if p["n"] @ up > 0.5]
    if not cands:
        return None
    big = max(c["count"] for c in cands)
    cands = [c for c in cands if c["count"] > 0.15 * big]
    return min(cands, key=lambda p: p["d"])


def plane_frame(n: np.ndarray, d: float) -> np.ndarray:
    """T_cam_plane: origin = foot of the camera on the plane, z = normal (up), x = camera's right projected."""
    z = n / np.linalg.norm(n)
    x = np.array([1.0, 0.0, 0.0]) - z[0] * z
    x /= np.linalg.norm(x)
    y = np.cross(z, x)
    T = np.eye(4)
    T[:3, :3] = np.column_stack([x, y, z])
    T[:3, 3] = -d * z
    return T


def seg_dist(p: np.ndarray, a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Distance of points p (n,3) to segment ab."""
    ab = b - a
    t = np.clip(((p - a) @ ab) / max(ab @ ab, 1e-12), 0, 1)
    return np.linalg.norm(p - (a + t[:, None] * ab), axis=1)


def seg_seg_dist(p1, q1, p2, q2) -> float:
    """Minimum distance between segments p1q1 and p2q2 (closed form, Ericson)."""
    p1, q1, p2, q2 = (np.asarray(v, float) for v in (p1, q1, p2, q2))
    d1, d2, r = q1 - p1, q2 - p2, p1 - p2
    a, e, f = d1 @ d1, d2 @ d2, d2 @ r
    if a < 1e-12 and e < 1e-12:
        return float(np.linalg.norm(r))
    if a < 1e-12:
        s, t = 0.0, np.clip(f / e, 0, 1)
    else:
        c = d1 @ r
        if e < 1e-12:
            t, s = 0.0, np.clip(-c / a, 0, 1)
        else:
            b = d1 @ d2
            den = a * e - b * b
            s = np.clip((b * f - c * e) / den, 0, 1) if den > 1e-12 else 0.0
            t = (b * s + f) / e
            if t < 0:
                t, s = 0.0, np.clip(-c / a, 0, 1)
            elif t > 1:
                t, s = 1.0, np.clip((b - c) / a, 0, 1)
    return float(np.linalg.norm((p1 + d1 * s) - (p2 + d2 * t)))
