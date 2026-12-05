"""Task allocation for a simple collection task: pick an object at P, place it at D.

Principle: whichever robot (or pair of robots) can complete the task most efficiently does so.

1. Reachability per point and arm, with the real kinematics: IK (exact Gen3 lite model, joint limits) for a
   top-down grasp, plus the registry envelope (reach from shoulder, floor limit). Each point is classed as
   "A only", "B only", "overlap" or "neither".
2. Candidate strategies:
     solo A / solo B          one arm picks and places; the other parks out of the shared zone
     handover A->B / B->A     the holder picks, positions the object at a boundary point both arms reach
                              and holds it; the receiver grasps, the holder releases and parks, the receiver places
3. Rules: only A reaches everything -> A; only B -> B; pick and place in different exclusive zones
   (cross-zone) -> a handover is the only option; everything in the overlap -> all feasible strategies are
   costed and the cheapest wins.
4. Cost = estimated execution time (joint moves at the commanded speed + gripper actions), from the arms'
   current joint angles.
5. Mutual exclusion: exactly one arm moves at a time, and the idle arm parks before the other enters the
   shared zone. Every step is collision-checked: the moving arm's whole path (link capsules) against the
   stationary arm, links above the table. Handover steps are the only place the grippers may come close,
   and they are flagged so the executor can run them slowly.
"""
from __future__ import annotations

import hashlib
import json
import math

import numpy as np

from narp import scene

from . import demos, kinematics

PRE = 0.10            # approach / retreat height above pick and place (m)
HANDOVER_GAP = 0.10   # tool-point distance when both grippers hold the object (its graspable length)
RECEIVE_OFFSET = 0.15  # receiver's pre-grasp stand-off from the handover point
LINK_GAP = 0.06       # min link-to-link gap (m) in normal steps
CONTACT_LINK_GAP = 0.03  # min gap between non-gripper links during handover steps
MOVE_OVERHEAD_S = 0.6  # accel/decel overhead per joint move
GRIP_S = 1.2
DOWN = np.array([0.0, 0.0, -1.0])


class Planner:
    def __init__(self, base_poses: dict, limits: dict, start: dict, speed: float = 25.0) -> None:
        self.poses, self.limits, self.speed = base_poses, limits, max(5.0, min(40.0, speed))
        self.start = {a: np.asarray(demos.wrap(start[a]) if start.get(a) is not None else demos.READY, float)
                      for a in ("A", "B")}
        self.T_inv = {a: np.linalg.inv(demos.base_T(base_poses[a])) for a in ("A", "B")}
        pA, pB = np.array(base_poses["A"][:3], float), np.array(base_poses["B"][:3], float)
        ax = pB - pA
        ax[2] = 0
        self.sep = float(np.linalg.norm(ax))
        self.e = ax / max(self.sep, 1e-6)  # unit A -> B
        self.mid = (pA + pB) / 2
        self.table_z = float((pA[2] + pB[2]) / 2)
        self._park = {}
        self._ik: dict = {}

    # ---------- geometry ----------
    def to_base(self, arm, p):
        T = self.T_inv[arm]
        return T[:3, :3] @ np.asarray(p, float) + T[:3, 3]

    def dir_base(self, arm, d):
        return self.T_inv[arm][:3, :3] @ np.asarray(d, float)

    def in_envelope(self, arm, p) -> bool:
        b = self.poses[arm]
        lim = self.limits[arm]
        r = math.dist(p, [b[0], b[1], b[2] + lim.get("shoulder_height_m", 0.243)])
        return r <= lim["max_reach_m"] and p[2] >= b[2] + lim["z_min_m"]

    def solve(self, arm, p_world, d_world, seed) -> np.ndarray | None:
        if not self.in_envelope(arm, p_world):
            return None
        key = (arm, *np.round(p_world, 3), *np.round(d_world, 3), *np.round(np.asarray(seed, float), 0))
        if key not in self._ik:
            self._ik[key] = demos.ik(self.to_base(arm, p_world), self.dir_base(arm, d_world), [seed])
        return self._ik[key]

    def tool_world(self, arm, q):
        return (demos.base_T(self.poses[arm]) @ demos.tool_fk(q))[:3, 3]

    def park(self, arm) -> np.ndarray:
        """Retracted pose close to the base, tool down, pulled away from the partner (outside the shared zone)."""
        if arm not in self._park:
            away = -self.e if arm == "A" else self.e
            base = np.array(self.poses[arm][:3], float)
            q = None
            for s, z in ((0.20, 0.38), (0.15, 0.42), (0.25, 0.35), (0.10, 0.45)):
                p = base + away * s
                p[2] = self.table_z + z
                q = demos.ik(self.to_base(arm, p), self.dir_base(arm, DOWN), [self.start[arm], demos.READY])
                if q is not None:
                    break
            self._park[arm] = q if q is not None else np.array(demos.READY, float)
        return self._park[arm]

    def zone(self, p) -> tuple[str, dict]:
        ok = {a: self.solve(a, p, DOWN, self.start[a]) is not None for a in ("A", "B")}
        return ({(True, True): "overlap", (True, False): "A only", (False, True): "B only",
                 (False, False): "neither"}[(ok["A"], ok["B"])], ok)

    # ---------- plan building ----------
    def _seq(self):
        return {"q": {a: self.start[a].copy() for a in ("A", "B")}, "steps": [], "issues": [], "carry": None}

    def _move(self, st, arm, q, label, contact=False):
        if q is None:
            st["issues"].append(f"{label}: Arm {arm} cannot reach")
            return False
        q0 = st["q"][arm]
        dq = float(np.abs(demos.wrap(q - q0)).max())
        dur = 0.0 if dq < 0.3 else dq / self.speed + MOVE_OVERHEAD_S
        if dur:
            st["steps"].append({"kind": "move", "arm": arm, "label": label, "q": [round(float(v), 3) for v in q],
                                "from": [round(float(v), 3) for v in q0], "dur_s": round(dur, 2),
                                "contact": contact, "carry": st["carry"],
                                "tool_world": [round(float(v), 4) for v in self.tool_world(arm, q)]})
        st["q"][arm] = np.asarray(q, float)
        return True

    def _grip(self, st, arm, value, label):
        st["steps"].append({"kind": "grip", "arm": arm, "label": label, "value": value, "dur_s": GRIP_S,
                            "carry": st["carry"]})

    def _pick_place_poses(self, arm, pick, drop, seed):
        up = np.array([0, 0, PRE])
        q_pre = self.solve(arm, pick + up, DOWN, seed)
        q_pick = self.solve(arm, pick, DOWN, q_pre if q_pre is not None else seed)
        q_dpre = self.solve(arm, drop + up, DOWN, q_pick if q_pick is not None else seed) if drop is not None else None
        q_drop = self.solve(arm, drop, DOWN, q_dpre if q_dpre is not None else seed) if drop is not None else None
        return q_pre, q_pick, q_dpre, q_drop

    def plan_solo(self, arm, pick, drop) -> dict:
        other = "B" if arm == "A" else "A"
        st = self._seq()
        self._move(st, other, self.park(other), f"Arm {other} parks (clears the shared zone)")
        q_pre, q_pick, q_dpre, q_drop = self._pick_place_poses(arm, pick, drop, st["q"][arm])
        self._grip(st, arm, 0.0, f"Arm {arm} opens")
        self._move(st, arm, q_pre, f"Arm {arm} above the object")
        self._move(st, arm, q_pick, f"Arm {arm} descends to the object")
        self._grip(st, arm, 1.0, f"Arm {arm} grasps")
        st["carry"] = arm
        self._move(st, arm, q_pre, f"Arm {arm} lifts")
        self._move(st, arm, q_dpre, f"Arm {arm} carries above the drop point")
        self._move(st, arm, q_drop, f"Arm {arm} lowers")
        self._grip(st, arm, 0.0, f"Arm {arm} releases")
        st["carry"] = None
        self._move(st, arm, q_dpre, f"Arm {arm} retreats")
        self._move(st, arm, self.park(arm), f"Arm {arm} parks")
        return self._finish(st, f"solo {arm}", f"Arm {arm} picks and places; Arm {other} parked")

    def handover_points(self):
        """Boundary candidates in the shared zone: along the A-B axis around the midpoint, a few heights."""
        lat = np.cross([0, 0, 1.0], self.e)
        for off in (0.0, -0.06, 0.06):
            for z in (0.30, 0.25, 0.35):
                for l in (0.0, 0.10):
                    p = self.mid + self.e * off + lat * l
                    p[2] = self.table_z + z
                    yield p

    def plan_handover(self, holder, pick, drop) -> dict:
        recv = "B" if holder == "A" else "A"
        toward = self.e if holder == "A" else -self.e  # holder -> receiver
        best, tried, last_issue = None, 0, None
        for H in self.handover_points():
            if tried >= 6:
                break
            hold_pt, recv_pt = H - toward * HANDOVER_GAP / 2, H + toward * HANDOVER_GAP / 2
            q_hold = self.solve(holder, hold_pt, toward, self.start[holder])
            if q_hold is None:
                continue
            q_recv = self.solve(recv, recv_pt, -toward, self.start[recv])
            if q_recv is None:
                continue
            q_rpre = self.solve(recv, recv_pt + toward * RECEIVE_OFFSET, -toward, q_recv)
            q_hpre = self.solve(holder, hold_pt - toward * RECEIVE_OFFSET, toward, q_hold)
            if q_rpre is None or q_hpre is None:
                continue
            tried += 1
            st = self._build_handover(holder, recv, pick, drop, H, q_hpre, q_hold, q_rpre, q_recv)
            if st["ok"] and (best is None or st["cost_s"] < best["cost_s"]):
                best = st
            elif not st["ok"]:
                last_issue = st["issues"][0]
            if best is not None and best["cost_s"] < 1e9:
                break  # first collision-free boundary point (they are ordered by preference)
        if best is None:
            why = last_issue or "no boundary point that both arms can reach"
            return {"strategy": f"handover {holder}→{recv}", "ok": False, "cost_s": None,
                    "issues": [why], "steps": []}
        return best

    def _build_handover(self, holder, recv, pick, drop, H, q_hpre, q_hold, q_rpre, q_recv) -> dict:
        st = self._seq()
        self._move(st, recv, self.park(recv), f"Arm {recv} parks (clears the shared zone)")
        q_pre, q_pick, _, _ = self._pick_place_poses(holder, pick, None, st["q"][holder])
        self._grip(st, holder, 0.0, f"Arm {holder} opens")
        self._move(st, holder, q_pre, f"Arm {holder} above the object")
        self._move(st, holder, q_pick, f"Arm {holder} descends to the object")
        self._grip(st, holder, 1.0, f"Arm {holder} grasps")
        st["carry"] = holder
        self._move(st, holder, q_pre, f"Arm {holder} lifts")
        self._move(st, holder, q_hpre, f"Arm {holder} approaches the boundary")
        self._move(st, holder, q_hold, f"Arm {holder} positions and holds at the boundary")
        self._grip(st, recv, 0.0, f"Arm {recv} opens")
        self._move(st, recv, q_rpre, f"Arm {recv} approaches the handover")
        self._move(st, recv, q_recv, f"Arm {recv} reaches the object", contact=True)
        self._grip(st, recv, 1.0, f"Arm {recv} grasps")
        self._grip(st, holder, 0.0, f"Arm {holder} releases")
        st["carry"] = recv
        self._move(st, holder, q_hpre, f"Arm {holder} backs off", contact=True)
        self._move(st, holder, self.park(holder), f"Arm {holder} parks")
        # the receiver holds the object HANDOVER_GAP ahead of its tool point (along the tool axis), so with the
        # tool pointing down the tool must stop that much higher for the object to land on the drop point
        drop_tool = drop + np.array([0.0, 0.0, HANDOVER_GAP])
        _, _, q_dpre, q_drop = self._pick_place_poses(recv, drop_tool, drop_tool, st["q"][recv])
        self._move(st, recv, q_rpre, f"Arm {recv} withdraws with the object")
        self._move(st, recv, q_dpre, f"Arm {recv} carries above the drop point")
        self._move(st, recv, q_drop, f"Arm {recv} lowers")
        self._grip(st, recv, 0.0, f"Arm {recv} releases")
        st["carry"] = None
        self._move(st, recv, q_dpre, f"Arm {recv} retreats")
        self._move(st, recv, self.park(recv), f"Arm {recv} parks")
        res = self._finish(st, f"handover {holder}→{recv}",
                           f"Arm {holder} picks and holds at the boundary; Arm {recv} completes")
        res["handover_point"] = [round(float(v), 4) for v in H]
        return res

    # ---------- validation ----------
    def check_step(self, step, q_other, other) -> tuple[float, float]:
        """(min link gap, min table clearance) over the moving arm's path against the stationary arm."""
        arm = step["arm"]
        q0, q1 = np.array(step["from"]), np.array(step["q"])
        gap, low, gap0 = 9.0, 9.0, None
        Tm, To = demos.base_T(self.poses[arm]), demos.base_T(self.poses[other])
        co = [(To[:3, :3] @ np.array(a) + To[:3, 3], To[:3, :3] @ np.array(b) + To[:3, 3], r)
              for a, b, r in kinematics.capsules(list(q_other))][1:]
        if step["contact"]:
            co = co[:-1]  # the stationary gripper is part of the handover
        for t in np.linspace(0, 1, demos.SAMPLES):
            q = q0 + demos.wrap(q1 - q0) * t
            cm = [(Tm[:3, :3] @ np.array(a) + Tm[:3, 3], Tm[:3, :3] @ np.array(b) + Tm[:3, 3], r)
                  for a, b, r in kinematics.capsules(list(q))][1:]
            if step["contact"]:
                cm = cm[:-1]
            g_t = 9.0
            for a0, a1, ra in cm:
                low = min(low, min(a0[2], a1[2]) - self.table_z - ra * 0.5)
                for b0, b1, rb in co:
                    g_t = min(g_t, scene.seg_seg_dist(a0, a1, b0, b1) - ra - rb)
            gap0 = g_t if gap0 is None else gap0
            gap = min(gap, g_t)
        return gap, low, gap0

    def _finish(self, st, strategy, summary) -> dict:
        issues = list(st["issues"])
        q = {a: self.start[a].copy() for a in ("A", "B")}
        min_gap, min_low = 9.0, 9.0
        for step in st["steps"]:
            if step["kind"] != "move":
                continue
            other = "B" if step["arm"] == "A" else "A"
            g, low, g0 = self.check_step(step, q[other], other)
            step["min_link_gap_m"] = round(g, 3)
            need = CONTACT_LINK_GAP if step["contact"] else LINK_GAP
            if g < need and g < g0 - 0.005:  # below clearance AND getting closer (backing off is always allowed)
                issues.append(f"{step['label']}: links come within {g * 100:.0f} cm (need {need * 100:.0f} cm)")
            if low < 0.0:
                issues.append(f"{step['label']}: a link would touch the table")
            min_gap, min_low = min(min_gap, g), min(min_low, low)
            q[step["arm"]] = np.array(step["q"])
        cost = sum(s["dur_s"] for s in st["steps"])
        return {"strategy": strategy, "summary": summary, "ok": not issues, "issues": issues,
                "cost_s": round(cost, 1) if not issues else None, "est_s": round(cost, 1),
                "steps": st["steps"], "min_link_gap_m": round(min_gap, 3), "n_moves": sum(s["kind"] == "move" for s in st["steps"])}


def allocate(pick, drop, base_poses, limits, start, speed=25.0) -> dict:
    pick, drop = np.asarray(pick, float), np.asarray(drop, float)
    P = Planner(base_poses, limits, start, speed)
    for a in ("A", "B"):
        if start.get(a) is None:  # no live joints (arm offline): assume it starts parked
            P.start[a] = P.park(a).copy()
    zp, okp = P.zone(pick)
    zd, okd = P.zone(drop)
    cands = []
    rule = ""
    if zp == "neither" or zd == "neither":
        rule = f"{'pick' if zp == 'neither' else 'drop'} point is outside both arms' reach"
    else:
        a_all, b_all = okp["A"] and okd["A"], okp["B"] and okd["B"]
        if a_all:
            cands.append(P.plan_solo("A", pick, drop))
        if b_all:
            cands.append(P.plan_solo("B", pick, drop))
        if okp["A"] and okd["B"]:
            cands.append(P.plan_handover("A", pick, drop))
        if okp["B"] and okd["A"]:
            cands.append(P.plan_handover("B", pick, drop))
        if a_all and not b_all and not okp["B"] and not okd["B"]:
            rule = "only Arm A can reach the pick and drop points → assigned to Arm A"
        elif b_all and not a_all and not okp["A"] and not okd["A"]:
            rule = "only Arm B can reach the pick and drop points → assigned to Arm B"
        elif not a_all and not b_all:
            rule = "cross-zone: no single arm reaches both points → collaborative handover at the boundary"
        else:
            rule = "points in the shared zone → every feasible strategy costed; the fastest wins"
    feasible = [c for c in cands if c["ok"]]
    chosen = min(feasible, key=lambda c: c["cost_s"]) if feasible else None
    plan = {
        "task": {"type": "collect", "pick": [round(float(v), 4) for v in pick], "drop": [round(float(v), 4) for v in drop]},
        "zones": {"pick": zp, "drop": zd}, "rule": rule, "speed_deg_s": P.speed,
        "base_poses": base_poses, "start": {a: [round(float(v), 3) for v in P.start[a]] for a in ("A", "B")},
        "candidates": [{k: c.get(k) for k in ("strategy", "ok", "cost_s", "est_s", "issues", "summary", "min_link_gap_m",
                                              "n_moves", "handover_point")} for c in cands],
        "chosen": chosen["strategy"] if chosen else None,
        "summary": chosen["summary"] if chosen else ("no safe plan: " + ("; ".join(
            sum((c["issues"][:1] for c in cands), [])) or rule)),
        "steps": chosen["steps"] if chosen else [], "est_s": chosen["est_s"] if chosen else None,
        "handover_point": chosen.get("handover_point") if chosen else None,
        "ok": chosen is not None,
    }
    plan["id"] = hashlib.sha1(json.dumps([plan["task"], plan["start"], plan["base_poses"], plan["steps"]],
                                         sort_keys=True).encode()).hexdigest()[:10]
    return plan


# ---------- random permissible tasks (for showcasing the allocator and the sandbox) ----------
KINDS = ("A only", "B only", "cross", "shared")
OBJ_Z = 0.04       # object centre height above the table (matches the sandbox's 8 cm block)
# measured: a top-down grasp at table height reaches 0.52 m horizontally from the base (0.54 m fails)
TOPDOWN_REACH = 0.52
SURE_MIN, SURE_MAX = 0.22, 0.48   # horizontal distance from a base that is reliably reachable top-down
OUT_OF_REACH = 0.58               # horizontal distance from a base that is certainly beyond a top-down grasp


def _sample_point(rng, P: Planner, want: str, rmax: float = SURE_MAX) -> np.ndarray | None:
    """Rejection-sample a table point whose zone is `want` ("A", "B" or "AB") with safety margins."""
    pA, pB = np.array(P.poses["A"][:3], float), np.array(P.poses["B"][:3], float)
    lat = np.cross([0, 0, 1.0], P.e)
    for _ in range(4000):
        p = P.mid + P.e * rng.uniform(-P.sep / 2 - 0.6, P.sep / 2 + 0.6) + lat * rng.uniform(-0.45, 0.45)
        p[2] = P.table_z + OBJ_Z
        dA, dB = np.linalg.norm((p - pA)[:2]), np.linalg.norm((p - pB)[:2])
        inA, inB = SURE_MIN <= dA <= rmax, SURE_MIN <= dB <= rmax
        if want == "A" and inA and dB > OUT_OF_REACH or want == "B" and inB and dA > OUT_OF_REACH \
                or want == "AB" and inA and inB:
            return p
    return None


def random_task(base_poses, limits, start, kind: str = "any", speed: float = 25.0, seed=None,
                attempts: int = 5, log: list | None = None) -> dict:
    """Random pick/drop pair of the requested kind whose plan is feasible; returns the plan (with plan['random'])."""
    rng = np.random.default_rng(seed)
    P = Planner(base_poses, limits, {"A": None, "B": None}, speed)
    kinds = [k for k in KINDS if k == kind] if kind != "any" else list(rng.permutation(KINDS))
    if not kinds:
        raise ValueError(f"unknown kind {kind!r}; use one of {', '.join(KINDS)} or any")
    tried = []
    for k in kinds:
        zones = {"A only": ("A", "A"), "B only": ("B", "B"), "shared": ("AB", "AB"),
                 "cross": ("A", "B") if rng.random() < 0.5 else ("B", "A")}[k]
        want_zone = {"A": "A only", "B": "B only", "AB": "overlap"}
        for n in range(attempts):
            # widen the "reliably reachable" ring on later attempts (needed for the shared zone at wide separations);
            # the real IK in allocate() decides
            rmax = min(TOPDOWN_REACH, SURE_MAX + 0.01 * n)
            pick = drop = None
            for _ in range(60):  # pairs that are too close don't use up an attempt (the shared zone is narrow)
                pick, drop = _sample_point(rng, P, zones[0], rmax), _sample_point(rng, P, zones[1], rmax)
                if pick is None or drop is None or np.linalg.norm(pick - drop) >= 0.15:
                    break
            if pick is None or drop is None:
                why = (f"the arms share no table area {P.sep:.2f} m apart (top-down reach {TOPDOWN_REACH} m, "
                       f"so bases must be < {2 * TOPDOWN_REACH:.2f} m apart)" if k == "shared"
                       else f"impossible at this base separation ({P.sep:.2f} m)")
                tried.append(f"{k}: {why}")
                break
            if np.linalg.norm(pick - drop) < 0.15:
                continue
            plan = allocate(np.round(pick, 3), np.round(drop, 3), base_poses, limits, start, speed)
            if log is not None:
                log.append({"kind": k, "pick": plan["task"]["pick"], "drop": plan["task"]["drop"],
                            "zones": plan["zones"], "ok": plan["ok"], "chosen": plan["chosen"],
                            "reason": None if plan["ok"] else plan["summary"][:160]})
            if plan["ok"] and (plan["zones"]["pick"], plan["zones"]["drop"]) == (want_zone[zones[0]], want_zone[zones[1]]):
                plan["random"] = k
                return plan
            tried.append(f"{k}: {plan['summary'][:80]}")
    raise RuntimeError("no permissible random task found - " + "; ".join(tried[-3:]))
