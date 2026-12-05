"""Sample bimanual demonstrations that cannot collide, for any distance between the two bases.

Each demo is a list of keyframes in the *pair frame*: for every arm, a tool target given as
  s   distance from its own base towards the other arm (m), clamped so the tool stays on its own side
  l   lateral offset (m, same world side for both arms -> mirror-symmetric motion)
  z   height above the table (m)
  dir tool pointing direction: "in" (towards the partner, horizontal) or "down"
plus optional gripper commands. Keyframes are solved with a local IK (exact Gen3 lite kinematics, joint
limits), executed as joint moves, and validated *before* anything moves:
  * every link of both arms is modelled as capsules; the minimum arm-to-arm distance is checked at every
    pair of path samples (A at any point of its segment vs B at any point of its segment), so the check holds
    whatever the relative timing of the two arms;
  * tool-to-tool distance >= the console's min clearance, links above the table, targets reachable.
"""
from __future__ import annotations

import math

import numpy as np

from narp import scene

from . import kinematics

# Gen3 lite joint limits (deg), from the Kinova user guide
JOINT_LIMITS = np.array([154.1, 150.1, 150.1, 148.98, 144.97, 148.98])
READY = [0.0, -20.0, 100.0, -90.0, -60.0, 90.0]  # elbow-up seed posture
LINK_CLEARANCE = 0.06   # min gap between any two links of different arms (m), after capsule radii
SAMPLES = 12            # path samples per segment per arm

IN = ("in", "in45", "down")    # face the partner; fall back to 45° down, then straight down, if unreachable
IN45 = ("in45", "down")
DOWN = ("down",)
C = 9.0  # "as close to the centre as the clearance allows"

DEMOS = {
    "mirror_wave": {
        "title": "Mirror wave",
        "about": "Both arms trace the same figure mirrored across the centre line; tools never cross the midplane.",
        "keys": [
            {"A": (0.30, 0.00, 0.36, IN45), "B": (0.30, 0.00, 0.36, IN45), "label": "ready"},
            {"A": (0.30, 0.15, 0.42, IN45), "B": (0.30, 0.15, 0.42, IN45), "label": "up-left"},
            {"A": (0.30, -0.15, 0.30, IN45), "B": (0.30, -0.15, 0.30, IN45), "label": "down-right"},
            {"A": (0.30, 0.15, 0.30, IN45), "B": (0.30, 0.15, 0.30, IN45), "label": "down-left"},
            {"A": (0.30, -0.15, 0.42, IN45), "B": (0.30, -0.15, 0.42, IN45), "label": "up-right"},
            {"A": (0.30, 0.00, 0.36, IN45), "B": (0.30, 0.00, 0.36, IN45), "label": "ready"},
        ],
    },
    "handover": {
        "title": "Handover (contact-free)",
        "about": "A brings the 'object' to the centre, B meets it at the clearance distance, grippers swap, both retract.",
        "keys": [
            {"A": (0.28, 0.00, 0.38, IN45), "B": (0.28, 0.00, 0.38, IN45), "label": "ready",
             "grip": {"A": 1.0, "B": 0.0}},
            {"A": (C, 0.00, 0.30, IN), "B": (0.28, 0.00, 0.38, IN45), "label": "A offers"},
            {"A": (C, 0.00, 0.30, IN), "B": (C, 0.00, 0.30, IN), "label": "B meets", "grip": {"B": 1.0}},
            {"A": (C, 0.00, 0.30, IN), "B": (C, 0.00, 0.30, IN), "label": "A releases", "grip": {"A": 0.0}},
            {"A": (0.28, 0.00, 0.38, IN45), "B": (C, 0.00, 0.30, IN), "label": "A retracts"},
            {"A": (0.28, 0.00, 0.38, IN45), "B": (0.28, 0.00, 0.38, IN45), "label": "B retracts",
             "grip": {"B": 0.0}},
        ],
    },
    "box_hold": {
        "title": "Two-handed box carry",
        "about": "Both grippers face a virtual box between them, lift it together, carry it sideways and set it down.",
        "keys": [
            {"A": (0.28, 0.00, 0.36, IN45), "B": (0.28, 0.00, 0.36, IN45), "label": "approach high"},
            {"A": (C, 0.00, 0.18, IN), "B": (C, 0.00, 0.18, IN), "label": "grasp"},
            {"A": (C, 0.00, 0.32, IN), "B": (C, 0.00, 0.32, IN), "label": "lift"},
            {"A": (C, 0.12, 0.32, IN), "B": (C, 0.12, 0.32, IN), "label": "carry left"},
            {"A": (C, 0.12, 0.18, IN), "B": (C, 0.12, 0.18, IN), "label": "set down"},
            {"A": (0.28, 0.12, 0.36, IN45), "B": (0.28, 0.12, 0.36, IN45), "label": "release & back off"},
        ],
    },
    "alternate_reach": {
        "title": "Alternating reach",
        "about": "Only one arm works in the shared zone at a time; the other waits retracted.",
        "keys": [
            {"A": (0.25, 0.00, 0.30, DOWN), "B": (0.25, 0.00, 0.30, DOWN), "label": "both retracted"},
            {"A": (C, 0.15, 0.15, DOWN), "B": (0.25, 0.00, 0.30, DOWN), "label": "A reaches"},
            {"A": (0.25, 0.00, 0.30, DOWN), "B": (0.25, 0.00, 0.30, DOWN), "label": "A retracts"},
            {"A": (0.25, 0.00, 0.30, DOWN), "B": (C, -0.15, 0.15, DOWN), "label": "B reaches"},
            {"A": (0.25, 0.00, 0.30, DOWN), "B": (0.25, 0.00, 0.30, DOWN), "label": "B retracts"},
        ],
    },
}


# ---------------- geometry helpers ----------------
def base_T(pose: list[float]) -> np.ndarray:
    x, y, z, yaw = pose
    c, s = math.cos(math.radians(yaw)), math.sin(math.radians(yaw))
    T = np.eye(4)
    T[:3, :3] = [[c, -s, 0], [s, c, 0], [0, 0, 1]]
    T[:3, 3] = [x, y, z]
    return T


def wrap(q):
    return (np.asarray(q, float) + 180.0) % 360.0 - 180.0


def tool_fk(q_deg) -> np.ndarray:
    return kinematics.frames(list(q_deg))["tool"]


_RNG_SEEDS = [list(v) for v in np.random.default_rng(7).uniform(-1, 1, (8, 6)) * JOINT_LIMITS * 0.8]
EXTRA_SEEDS = [READY, [0, 30, 120, -90, -45, 90], [0, -45, 60, 90, 60, -90], [0, 15, 130, 0, 55, 90]]


def _ik_once(pos, direction, seed, iters: int = 150):
    """Damped least squares with the analytic Jacobian (one FK per iteration)."""
    lim = np.radians(JOINT_LIMITS) - 0.02
    q = np.clip(np.radians(wrap(seed)), -lim, lim)
    J = np.empty((6, 6))
    best_err, stall = 1e9, 0
    for _ in range(iters):
        f = kinematics.frames(list(np.degrees(q)))
        T = f["tool"]
        p, z = T[:3, 3], T[:3, 2]
        ep = pos - p
        eo = np.cross(z, direction)
        if np.linalg.norm(ep) < 1e-3 and np.linalg.norm(eo) < 0.01 and z @ direction > 0:
            return np.degrees(q)
        for j in range(6):
            axis, o = f[j + 1][:3, 2], f[j + 1][:3, 3]
            J[:3, j] = np.cross(axis, p - o)
            J[3:, j] = -0.25 * np.cross(np.cross(axis, z), direction)
        e = np.concatenate([ep, 0.25 * eo])
        err = float(np.linalg.norm(e))
        if err < best_err - 1e-4:
            best_err, stall = err, 0
        else:
            stall += 1
            if stall > 20:  # stuck at a joint limit or out of reach from this seed
                return None
        step = J.T @ np.linalg.solve(J @ J.T + 1e-3 * np.eye(6), e)
        n = np.linalg.norm(step)
        if n > 0.2:
            step *= 0.2 / n
        q = np.clip(q + step, -lim, lim)
    return None


def ik(pos: np.ndarray, direction: np.ndarray, seeds: list) -> np.ndarray | None:
    """Local damped-least-squares IK on position + tool z-axis direction, within joint limits.
    Tries several seeds and returns the solution closest to seeds[0] (keeps motions on one IK branch)."""
    ref = wrap(seeds[0])
    best, best_d, n_found = None, 1e9, 0
    for seed in list(seeds) + EXTRA_SEEDS + _RNG_SEEDS:
        q = _ik_once(pos, direction, seed)
        if q is None:
            continue
        n_found += 1
        dist = float(np.abs(wrap(q - ref)).max())
        if dist < best_d:
            best, best_d = q, dist
        if best_d < 25 or n_found >= 3:
            break  # same branch as the previous pose, or a few alternatives to choose from
    return best


def capsules_world(q_deg, pose) -> list[tuple[np.ndarray, np.ndarray, float]]:
    T = base_T(pose)
    out = []
    for a, b, r in kinematics.capsules(list(q_deg)):
        out.append((T[:3, :3] @ np.array(a) + T[:3, 3], T[:3, :3] @ np.array(b) + T[:3, 3], r))
    return out


def arm_gap(qa, pa, qb, pb) -> float:
    """Minimum surface gap between the two arms' capsules (m)."""
    best = 9.0
    ca, cb = capsules_world(qa, pa), capsules_world(qb, pb)
    for a0, a1, ra in ca[1:]:  # skip the fixed base capsules (they never move)
        for b0, b1, rb in cb[1:]:
            best = min(best, scene.seg_seg_dist(a0, a1, b0, b1) - ra - rb)
    return best


# ---------------- planning ----------------
def plan(name: str, base_poses: dict[str, list[float]], limits: dict[str, dict], start: dict[str, list] | None = None,
         clearance: float = 0.20) -> dict:
    """Solve + validate a demo for the given base poses. `start`: current joint angles per arm (optional)."""
    if name not in DEMOS:
        raise ValueError(f"unknown demo {name}")
    demo = DEMOS[name]
    pA, pB = np.array(base_poses["A"][:3]), np.array(base_poses["B"][:3])
    axis = (pB - pA)
    axis[2] = 0
    sep = float(np.linalg.norm(axis))
    if sep < 0.30:
        raise ValueError(f"bases are only {sep:.2f} m apart — the demos need at least 0.30 m")
    e = axis / sep
    lat = np.cross([0, 0, 1.0], e)
    mid = (pA + pB) / 2
    s_max = sep / 2 - max(clearance / 2 + 0.02, 0.12)  # tools stay this far from the midplane
    issues: list[str] = []
    notes: list[str] = []
    if s_max < 0.18:
        notes.append(f"bases are close ({sep:.2f} m): centre keyframes pulled back to {s_max:.2f} m from each base")

    keys, joints = [], {"A": [], "B": []}
    prev = {k: (wrap(start[k]) if start and start.get(k) is not None else np.array(READY)) for k in ("A", "B")}
    for ki, key in enumerate(demo["keys"]):
        kf = {"label": key["label"], "grip": key.get("grip", {}), "tool_world": {}, "tool_base": {}}
        for arm in ("A", "B"):
            s, l, z, dirs = key[arm]
            s = min(s, s_max)
            toward = e if arm == "A" else -e
            base_xy = pA if arm == "A" else pB
            p_world = base_xy + s * toward + l * lat
            p_world[2] = (pA[2] + pB[2]) / 2 + z
            Tb = np.linalg.inv(base_T(base_poses[arm]))
            p_base = Tb[:3, :3] @ p_world + Tb[:3, 3]
            lim = limits[arm]
            if p_base[2] < lim["z_min_m"]:
                issues.append(f"{key['label']}: Arm {arm} target below the floor limit")
            if math.hypot(p_base[0], p_base[1], p_base[2] - lim.get("shoulder_height_m", 0.243)) > lim["max_reach_m"]:
                issues.append(f"{key['label']}: Arm {arm} target beyond reach at this separation")
            q, used = None, None
            for dname in dirs:
                dir_world = {"in": toward, "in45": (toward + np.array([0, 0, -1.0])) / math.sqrt(2),
                             "down": np.array([0, 0, -1.0])}[dname]
                q = ik(p_base, Tb[:3, :3] @ dir_world, [prev[arm]])
                if q is not None:
                    used = dname
                    break
            if q is None:
                issues.append(f"{key['label']}: no IK solution for Arm {arm} at [{s:.2f} m from base, lateral {l:+.2f}, z {z:.2f}]")
                q = prev[arm]
            elif used != dirs[0]:
                notes.append(f"{key['label']}: Arm {arm} points '{used}' (could not reach '{dirs[0]}' here)")
            kf.setdefault("pointing", {})[arm] = used
            kf["tool_world"][arm] = [round(float(v), 4) for v in p_world]
            kf["tool_base"][arm] = [round(float(v), 4) for v in p_base]
            joints[arm].append(q)
            prev[arm] = q
        tw = kf["tool_world"]
        kf["tool_gap"] = round(float(np.linalg.norm(np.array(tw["A"]) - np.array(tw["B"]))), 3)
        keys.append(kf)

    # ---- validate every segment (start -> k0 -> k1 ...) with timing-independent sampling ----
    min_gap, min_tool, min_z = 9.0, 9.0, 9.0
    segs = []
    seq = {a: ([wrap(start[a])] if start and start.get(a) is not None else []) + joints[a] for a in ("A", "B")}
    n_seg = len(seq["A"]) - 1
    offset = 1 if start else 0
    for i in range(n_seg):
        samp = {}
        for a in ("A", "B"):
            q0, q1 = seq[a][i], seq[a][i + 1]
            samp[a] = [q0 + (q1 - q0) * t for t in np.linspace(0, 1, SAMPLES)]
        seg_gap, seg_tool = 9.0, 9.0
        tools = {a: [base_T(base_poses[a]) @ tool_fk(q)[:, 3] for q in samp[a]] for a in ("A", "B")}
        moving = {a: np.abs(seq[a][i + 1] - seq[a][i]).max() > 0.5 for a in ("A", "B")}
        sa = samp["A"] if moving["A"] else samp["A"][:1]
        sb = samp["B"] if moving["B"] else samp["B"][:1]
        for qa in sa:
            for qb in sb:
                seg_gap = min(seg_gap, arm_gap(qa, base_poses["A"], qb, base_poses["B"]))
        for ta in (tools["A"] if moving["A"] else tools["A"][:1]):
            for tb in (tools["B"] if moving["B"] else tools["B"][:1]):
                seg_tool = min(seg_tool, float(np.linalg.norm(ta[:3] - tb[:3])))
        for a in ("A", "B"):
            for q in samp[a]:
                f = kinematics.frames(list(q))
                T = base_T(base_poses[a])
                for key_ in (3, 4, 5, 6, "tool"):
                    min_z = min(min_z, float((T @ f[key_])[2, 3] - base_poses[a][2]))
        label = ("start" if start and i == 0 else keys[i - offset]["label"]) + " → " + keys[i + 1 - offset]["label"]
        segs.append({"label": label, "arm_gap": round(seg_gap, 3), "tool_gap": round(seg_tool, 3)})
        if seg_gap < LINK_CLEARANCE:
            issues.append(f"{label}: arms come within {seg_gap * 100:.0f} cm of each other (need {LINK_CLEARANCE * 100:.0f} cm)")
        if seg_tool < clearance - 1e-3:
            issues.append(f"{label}: tools come within {seg_tool:.2f} m (min clearance {clearance:.2f} m)")
        min_gap, min_tool = min(min_gap, seg_gap), min(min_tool, seg_tool)
    if min_z < min(l["z_min_m"] for l in limits.values()):
        issues.append(f"a link dips to {min_z:.3f} m above the table (floor limit)")

    return {
        "name": name, "title": demo["title"], "about": demo["about"], "separation_m": round(sep, 4),
        "ok": not issues, "issues": issues, "notes": notes,
        "keys": keys, "joints": {a: [[round(float(v), 2) for v in q] for q in joints[a]] for a in joints},
        "segments": segs, "min_arm_gap_m": round(min_gap, 3), "min_tool_gap_m": round(min_tool, 3),
        "checked_from_current_pose": bool(start),
        "paths": {a: [k["tool_world"][a] for k in keys] for a in ("A", "B")},
    }


def separated_poses(current: dict[str, list[float]], d: float) -> dict[str, list[float]]:
    """Move the two bases to distance d along their current A->B axis, about their midpoint (yaws kept)."""
    pA, pB = np.array(current["A"][:3], float), np.array(current["B"][:3], float)
    axis = pB - pA
    axis[2] = 0
    n = np.linalg.norm(axis)
    e = axis / n if n > 1e-6 else np.array([1.0, 0, 0])
    mid = (pA + pB) / 2
    a, b = mid - e * d / 2, mid + e * d / 2
    return {"A": [round(float(a[0]), 4), round(float(a[1]), 4), float(current["A"][2]), float(current["A"][3])],
            "B": [round(float(b[0]), 4), round(float(b[1]), 4), float(current["B"][2]), float(current["B"][3])]}
