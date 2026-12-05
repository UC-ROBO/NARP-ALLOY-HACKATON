"""Kinova Gen3 lite forward kinematics (ros2_kortex gen3_lite_macro.xacro).

Verified against the arm controller's ComputeForwardKinematics: < 0.1 mm / 0.001° over random poses.
Used for calibration: positions of visible joints in the arm's base frame.
"""
from __future__ import annotations

import math

import numpy as np

PI = math.pi
# (origin xyz, origin rpy) of joints 1..6
CHAIN = [((0, 0, 0.12825), (0, 0, 0)), ((0, -0.03, 0.115), (PI / 2, 0, 0)), ((0, 0.28, 0), (-PI, 0, 0)),
         ((0, -0.14, 0.02), (PI / 2, 0, 0)), ((0.0285, 0, 0.105), (0, PI / 2, 0)), ((-0.105, 0, 0.0285), (0, -PI / 2, 0))]
TOOL = ((0, 0, 0.130), (0, 0, PI / 2))

# calibration landmarks: name -> (joint frame index after which to read the origin, extra offset in that frame)
LANDMARKS = {
    "tool": ("tool", None),        # between the fingertips
    "wrist": (5, None),            # joint 5 axis (between lower and upper wrist)
    "elbow": (3, None),            # joint 3 axis (arm_link / forearm)
    "shoulder": (2, None),         # joint 2 axis (top of the shoulder)
}


def _rot(rpy) -> np.ndarray:
    r, p, y = rpy
    cr, sr, cp, sp, cy, sy = math.cos(r), math.sin(r), math.cos(p), math.sin(p), math.cos(y), math.sin(y)
    Rx = np.array([[1, 0, 0], [0, cr, -sr], [0, sr, cr]])
    Ry = np.array([[cp, 0, sp], [0, 1, 0], [-sp, 0, cp]])
    Rz = np.array([[cy, -sy, 0], [sy, cy, 0], [0, 0, 1]])
    return Rz @ Ry @ Rx


def _T(xyz, rpy) -> np.ndarray:
    T = np.eye(4)
    T[:3, :3], T[:3, 3] = _rot(rpy), xyz
    return T


def _Rz(q: float) -> np.ndarray:
    T = np.eye(4)
    c, s = math.cos(q), math.sin(q)
    T[:2, :2] = [[c, -s], [s, c]]
    return T


_CHAIN_T = None
_TOOL_T = None


def frames(q_deg: list[float]) -> dict:
    """Base-frame transforms: {1..6: joint frame (at its axis), 'tool': tool frame}."""
    global _CHAIN_T, _TOOL_T
    if _CHAIN_T is None:  # constant joint-origin transforms, built once
        _CHAIN_T = [_T(xyz, rpy) for xyz, rpy in CHAIN]
        _TOOL_T = _T(*TOOL)
    out = {}
    T = np.eye(4)
    Rz = np.eye(4)
    for i, (C, q) in enumerate(zip(_CHAIN_T, q_deg), start=1):
        T = T @ C
        out[i] = T                 # origin of joint i (on its rotation axis)
        c, sn = math.cos(math.radians(q)), math.sin(math.radians(q))
        Rz[0, 0], Rz[0, 1], Rz[1, 0], Rz[1, 1] = c, -sn, sn, c
        T = T @ Rz
    out["tool"] = T @ _TOOL_T
    return out


def landmark(q_deg: list[float], name: str) -> list[float]:
    key, _ = LANDMARKS[name]
    return frames(q_deg)[key][:3, 3].tolist()


# ---------------- link geometry (for model-vs-depth fitting and collision capsules) ----------------
_KD = __import__("pathlib").Path(__file__).resolve().parent.parent / "kortex_description"
MESH_DIR = _KD / "arms" / "gen3_lite" / "6dof" / "meshes"
GRIPPER_MESH_DIR = _KD / "grippers" / "gen3_lite_2f" / "meshes"
LINK_MESHES = ["base_link", "shoulder_link", "arm_link", "forearm_link", "lower_wrist_link", "upper_wrist_link",
               "gripper_base_link"]
_samples: dict[str, np.ndarray] = {}


def link_frames(q_deg: list[float]) -> dict[str, np.ndarray]:
    """Base-frame transform of each link mesh (same tree as the twin)."""
    f = frames(q_deg)
    out = {"base_link": np.eye(4)}
    for i, name in enumerate(LINK_MESHES[1:6], start=1):
        out[name] = f[i] @ _Rz(math.radians(q_deg[i - 1]))
    out["gripper_base_link"] = f[6] @ _Rz(math.radians(q_deg[5]))
    return out


def _load_stl(path) -> np.ndarray:
    """Triangles (n, 3, 3) from a binary or ASCII STL."""
    data = path.read_bytes()
    if data[:5] == b"solid" and b"facet" in data[:400]:
        v = [list(map(float, l.split()[1:4])) for l in data.decode(errors="ignore").splitlines()
             if l.strip().startswith("vertex")]
        return np.array(v, float).reshape(-1, 3, 3)
    n = int(np.frombuffer(data[80:84], np.uint32)[0])
    rec = np.frombuffer(data[84:84 + n * 50], dtype=np.dtype([("n", "<f4", 3), ("v", "<f4", (3, 3)), ("a", "<u2")]))
    return rec["v"].astype(float)


def link_samples(name: str, n: int = 400, seed: int = 0) -> np.ndarray:
    """Area-uniform surface samples of a link mesh, in the link frame (m)."""
    if name not in _samples:
        tri = _load_stl((GRIPPER_MESH_DIR if name.startswith("gripper") else MESH_DIR) / f"{name}.STL")
        area = 0.5 * np.linalg.norm(np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0]), axis=1)
        rng = np.random.default_rng(seed)
        idx = rng.choice(len(tri), size=4000, p=area / area.sum())
        r1, r2 = rng.random((2, 4000))
        s = np.sqrt(r1)
        t = tri[idx]
        _samples[name] = (1 - s)[:, None] * t[:, 0] + (s * (1 - r2))[:, None] * t[:, 1] + (s * r2)[:, None] * t[:, 2]
    pts = _samples[name]
    return pts[np.linspace(0, len(pts) - 1, min(n, len(pts))).astype(int)]


def arm_points(q_deg: list[float], per_link: int = 300) -> np.ndarray:
    """Surface samples of the whole arm in its base frame."""
    out = []
    for name, T in link_frames(q_deg).items():
        p = link_samples(name, per_link)
        out.append(p @ T[:3, :3].T + T[:3, 3])
    return np.vstack(out)


def capsules(q_deg: list[float]) -> list[tuple[list[float], list[float], float]]:
    """Coarse collision capsules (p0, p1, radius) in the arm's base frame."""
    f = frames(q_deg)
    pts = [np.zeros(3), f[1][:3, 3], f[2][:3, 3], f[3][:3, 3], f[4][:3, 3], f[5][:3, 3], f[6][:3, 3],
           f["tool"][:3, 3]]
    radii = [0.06, 0.055, 0.05, 0.045, 0.045, 0.045, 0.05]
    return [(pts[i].tolist(), pts[i + 1].tolist(), radii[i]) for i in range(len(radii))]
