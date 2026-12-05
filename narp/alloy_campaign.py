"""Simulation campaign -> MCAP -> Alloy -> SQL analysis -> improvement report.

  ~/narp312/bin/python -m narp.alloy_campaign data/alloy/sim_<stamp> [--no-upload]

Topics written to campaign.mcap (all JSON with a JSON schema, so Alloy exposes every field to SQL):
  /sim/trial      one per trial: scenario, speed, strategy, zones, times, pass/fail, gaps, placement error
  /sim/candidate  one per strategy the allocator costed in a trial (feasible?, est. time, why not)
  /sim/step       one per plan step: phase, arm, duration, planner capsule gap vs sandbox mesh gap, closest links
  /sim/frame      sandbox state every 0.1 s of task time: both arms' joints and tool points, mesh gap, object
  /sim/attempt    every random task sample the generator tried, accepted or rejected (and why)
Uploaded: campaign.mcap + metadata.json (Alloy storage v1 accepts only .mcap and .json/.yaml sidecars).
The analysis runs as SQL in Alloy (alloy.mesh.messages, filtered to this campaign's file) and the report
(report.md + analysis.json) is uploaded next to the data.
"""
from __future__ import annotations

import argparse
import json
import math
import sys
import time
from collections import Counter
from pathlib import Path

from mcap.writer import Writer

from .alloy_export import load_env
from .alloy_registry import schema_for


def num(v, default=None):
    """float(v) unless missing - never `v or x`, which turns a legitimate 0.0 into the default."""
    return default if v is None else float(v)

PHASES = [  # (phase, label substrings) - first match wins
    ("park_idle", ("clears the shared zone",)),   # the idle arm gets out of the way before the other works
    ("park_return", ("parks",)),                  # the working arm returns to its park pose at the end
    ("gripper", ("opens", "grasps", "releases")),
    ("handover_present", ("approaches the boundary", "positions and holds")),
    ("handover_receive", ("approaches the handover", "reaches the object")),
    ("handover_exit", ("backs off", "withdraws")),
    ("approach_pick", ("above the object", "descends")),
    ("lift", ("lifts",)),
    ("place", ("carries above", "lowers")),
    ("retreat", ("retreats",)),
]


def phase_of(label: str) -> str:
    low = label.lower()
    for ph, keys in PHASES:
        if any(k in low for k in keys):
            return ph
    return "other"


# ---------------------------------------------------------------- MCAP
def build_rows(folder: Path) -> tuple[dict, dict[str, list[dict]]]:
    meta = json.loads((folder / "campaign.json").read_text())
    cid = meta["campaign_id"]
    trials = [json.loads(l) for l in (folder / "trials.jsonl").read_text().splitlines() if l.strip()]
    rows: dict[str, list[dict]] = {k: [] for k in ("trial", "candidate", "step", "frame", "attempt")}
    for tr in trials:
        i = tr["trial"]
        for a in tr.get("attempts", []):
            rows["attempt"].append({"campaign_id": cid, "trial": i, "scenario": tr["scenario"],
                                    "accepted": bool(a["ok"] and a["chosen"]), "feasible": bool(a["ok"]),
                                    "zone_pick": a["zones"]["pick"], "zone_drop": a["zones"]["drop"],
                                    "strategy": a["chosen"] or "", "reject_reason": a["reason"] or ""})
        if not tr.get("planned"):
            rows["trial"].append({"campaign_id": cid, "trial": i, "scenario": tr["scenario"], "speed": tr["speed"],
                                  "planned": False, "passed": False, "strategy": "", "fail_reason": tr["error"],
                                  "planning_s": tr["planning_s"], "n_attempts": len(tr.get("attempts", []))})
            continue
        p, sim, steps = tr["plan"], tr["sim"], tr["steps"]
        trace = json.loads((folder / "traces" / f"{i:02d}.json").read_text())
        sim_steps = {s["step"]: s for s in trace.get("steps", [])}
        dur = {"A": 0.0, "B": 0.0}
        park_s = sum(s["dur_s"] for s in steps if phase_of(s["label"]).startswith("park"))
        park_return_s = sum(s["dur_s"] for s in steps if phase_of(s["label"]) == "park_return")
        for s in steps:
            dur[s["arm"]] += s["dur_s"]
        cands = p["candidates"]
        feas = [c for c in cands if c["ok"]]
        alts = sorted([c for c in feas if c["strategy"] != p["chosen"]], key=lambda c: c["est_s"])
        hp = p.get("handover_point") or [None] * 3
        rows["trial"].append({
            "campaign_id": cid, "trial": i, "scenario": tr["scenario"], "speed": float(tr["speed"]),
            "planned": True, "passed": bool(sim.get("passed")), "strategy": p["chosen"],
            "fail_reason": "" if sim.get("passed") else "; ".join(sim.get("reasons", [])),
            "zone_pick": p["zones"]["pick"], "zone_drop": p["zones"]["drop"],
            "pick_x": p["task"]["pick"][0], "pick_y": p["task"]["pick"][1],
            "drop_x": p["task"]["drop"][0], "drop_y": p["task"]["drop"][1],
            "task_dist_m": round(math.dist(p["task"]["pick"][:2], p["task"]["drop"][:2]), 4),
            "est_s": float(p["est_s"]), "sim_task_s": num(sim.get("sim_task_time_s")),
            "planning_s": float(tr["planning_s"]), "n_attempts": len(tr.get("attempts", [])),
            "n_candidates": len(cands), "n_feasible": len(feas),
            "best_alt_strategy": alts[0]["strategy"] if alts else "", "best_alt_s": float(alts[0]["est_s"]) if alts else -1.0,
            "n_steps": len(steps), "n_moves": sum(s["kind"] == "move" for s in steps),
            "n_contact_steps": sum(bool(s.get("contact")) for s in steps),
            "arm_a_busy_s": round(dur["A"], 2), "arm_b_busy_s": round(dur["B"], 2), "park_s": round(park_s, 2), "park_return_s": round(park_return_s, 2),
            "min_arm_gap_m": num(sim.get("min_arm_mesh_gap_m")), "min_table_gap_m": num(sim.get("min_table_gap_m")),
            "object_error_m": num(sim.get("object_error_m")),
            "handover_x": hp[0] if hp[0] is not None else 0.0, "handover_z": hp[2] if hp[2] is not None else 0.0,
            "n_samples": int(sim.get("n_samples") or 0),
        })
        for c in cands:
            rows["candidate"].append({"campaign_id": cid, "trial": i, "scenario": tr["scenario"],
                                      "strategy": c["strategy"], "feasible": bool(c["ok"]),
                                      "chosen": c["strategy"] == p["chosen"],
                                      "cand_est_s": float(c["est_s"]) if c.get("est_s") is not None else -1.0,
                                      "cand_gap_m": float(c["min_link_gap_m"]) if c.get("min_link_gap_m") is not None else -1.0,
                                      "why_not": (c.get("issues") or [""])[0][:200]})
        for k, s in enumerate(steps):
            ss = sim_steps.get(k, {})
            pair = ss.get("pair") or []
            rows["step"].append({"campaign_id": cid, "trial": i, "scenario": tr["scenario"], "strategy": p["chosen"],
                                 "step": k, "kind": s["kind"], "arm": s["arm"], "label": s["label"],
                                 "phase": phase_of(s["label"]), "dur_s": float(s["dur_s"]),
                                 "contact": bool(s.get("contact")),
                                 "planner_gap_m": float(s["min_link_gap_m"]) if s.get("min_link_gap_m") is not None else -1.0,
                                 "sim_gap_m": float(ss["min_gap"]) if ss.get("min_gap") is not None else -1.0,
                                 "closest_pair": " <-> ".join(x[2:] for x in pair) if pair else "",
                                 "t0": float(ss.get("t0", 0.0))})
        for fr in trace.get("frames", []):
            r = {"campaign_id": cid, "trial": i, "t": fr["t"], "step": fr["step"], "moving": fr["moving"],
                 "gap_m": fr["gap"], "table_gap_m": fr["table_gap"], "carrier": fr["carrier"] or "",
                 "obj_x": fr["obj"][0], "obj_y": fr["obj"][1], "obj_z": fr["obj"][2]}
            for s in ("A", "B"):
                for j, v in enumerate(fr[f"q{s}"], 1):
                    r[f"q{s.lower()}{j}"] = v
                for ax, v in zip("xyz", fr[f"tool{s}"]):
                    r[f"tool_{s.lower()}_{ax}"] = v
            rows["frame"].append(r)
    return meta, rows


def write_mcap(path: Path, rows: dict[str, list[dict]], t0_ns: int) -> dict[str, int]:
    counts = {}
    with path.open("wb") as f:
        w = Writer(f)
        w.start(profile="", library="narp")
        for topic, rs in rows.items():
            if not rs:
                continue
            sid = w.register_schema(f"narp.Sim{topic.capitalize()}", "jsonschema", schema_for(rs))
            ch = w.register_channel(f"/sim/{topic}", "json", sid)
            for seq, r in enumerate(rs):
                # one minute of log time per trial; frames at their task time inside it
                ns = t0_ns + int(r.get("trial", 0) * 60e9) + int(float(r.get("t", r.get("step", 0) * 0.001)) * 1e9) + seq
                w.add_message(ch, log_time=ns, publish_time=ns, sequence=seq, data=json.dumps(r).encode())
            counts[topic] = len(rs)
        w.finish()
    return counts


# ---------------------------------------------------------------- Alloy
def g(field: str, typ: str = "DOUBLE") -> str:
    return f"CAST(get_field(data, '{field}') AS {typ})"


def s(field: str) -> str:
    return f"get_field(data, '{field}')"


def make_queries(cid: str) -> dict[str, str]:
    src = f"_source_file LIKE '%{cid}%'"
    T = f"FROM alloy.mesh.messages WHERE topic = '/sim/trial' AND {src}"
    S = f"FROM alloy.mesh.messages WHERE topic = '/sim/step' AND {src}"
    C = f"FROM alloy.mesh.messages WHERE topic = '/sim/candidate' AND {src}"
    A = f"FROM alloy.mesh.messages WHERE topic = '/sim/attempt' AND {src}"
    F = f"FROM alloy.mesh.messages WHERE topic = '/sim/frame' AND {src}"
    passed = f"CASE WHEN {s('passed')} THEN 1 ELSE 0 END"
    return {
        "overall": f"SELECT count(*) AS trials, sum({passed}) AS passed, "
                   f"sum(CASE WHEN {s('planned')} THEN 1 ELSE 0 END) AS simulated, avg({g('sim_task_s')}) AS avg_task_s, "
                   f"avg({g('planning_s')}) AS avg_planning_s, min({g('min_arm_gap_m')}) AS min_arm_gap_m, "
                   f"max({g('object_error_m')}) AS max_object_error_m, avg({g('object_error_m')}) AS avg_object_error_m {T}",
        "by_scenario": f"SELECT {s('scenario')} AS scenario, {s('strategy')} AS strategy, count(*) AS n, sum({passed}) AS passed, "
                       f"avg({g('sim_task_s')}) AS avg_task_s, avg({g('park_s')}) AS avg_park_s, "
                       f"avg({g('park_return_s')}) AS avg_park_return_s, avg({g('arm_a_busy_s')}) AS a_busy_s, avg({g('arm_b_busy_s')}) AS b_busy_s, "
                       f"avg({g('planning_s')}) AS planning_s, avg({g('n_attempts')}) AS attempts {T} "
                       f"GROUP BY {s('scenario')}, {s('strategy')} ORDER BY scenario",
        "by_speed": f"SELECT {g('speed')} AS speed, count(*) AS n, avg({g('sim_task_s')}) AS avg_task_s, "
                    f"avg({g('sim_task_s')} / {g('n_moves')}) AS s_per_move {T} GROUP BY {g('speed')} ORDER BY speed",
        "phase_time": f"SELECT {s('strategy')} AS strategy, {s('phase')} AS phase, sum({g('dur_s')}) AS total_s, "
                      f"count(*) AS n {S} GROUP BY {s('strategy')}, {s('phase')} ORDER BY strategy, total_s DESC",
        "phase_total": f"SELECT {s('phase')} AS phase, sum({g('dur_s')}) AS total_s, count(*) AS n {S} "
                       f"GROUP BY {s('phase')} ORDER BY total_s DESC",
        "clearance_by_phase": f"SELECT {s('phase')} AS phase, min({g('sim_gap_m')}) AS min_sim_gap_m, "
                              f"avg({g('sim_gap_m')}) AS avg_sim_gap_m, avg({g('planner_gap_m')}) AS avg_planner_gap_m, "
                              f"avg({g('sim_gap_m')} - {g('planner_gap_m')}) AS capsule_margin_m {S} "
                              f"AND {s('kind')} = 'move' AND {g('sim_gap_m')} >= 0 AND {g('sim_gap_m')} < 0.99 "
                              f"AND {g('planner_gap_m')} >= 0 AND {g('planner_gap_m')} < 0.99 "
                              f"GROUP BY {s('phase')} ORDER BY min_sim_gap_m",
        "closest_pairs": f"SELECT {s('closest_pair')} AS pair, count(*) AS n, min({g('sim_gap_m')}) AS min_gap_m {S} "
                         f"AND {s('closest_pair')} <> '' AND {g('sim_gap_m')} < 0.25 GROUP BY {s('closest_pair')} "
                         f"ORDER BY min_gap_m LIMIT 8",
        "candidates": f"SELECT {s('scenario')} AS scenario, {s('strategy')} AS strategy, count(*) AS n, "
                      f"sum(CASE WHEN {s('feasible')} THEN 1 ELSE 0 END) AS feasible, "
                      f"sum(CASE WHEN {s('chosen')} THEN 1 ELSE 0 END) AS chosen, "
                      f"avg(CASE WHEN {g('cand_est_s')} > 0 THEN {g('cand_est_s')} END) AS avg_est_s {C} "
                      f"GROUP BY {s('scenario')}, {s('strategy')} ORDER BY scenario, avg_est_s",
        "infeasible_reasons": f"SELECT {s('why_not')} AS why_not, count(*) AS n {C} AND NOT {s('feasible')} "
                              f"GROUP BY {s('why_not')} ORDER BY n DESC LIMIT 6",
        "attempts": f"SELECT {s('scenario')} AS scenario, count(*) AS samples, "
                    f"sum(CASE WHEN {s('accepted')} THEN 1 ELSE 0 END) AS accepted {A} GROUP BY {s('scenario')}",
        "reject_reasons": f"SELECT {s('reject_reason')} AS reason, count(*) AS n {A} AND NOT {s('accepted')} "
                          f"GROUP BY {s('reject_reason')} ORDER BY n DESC LIMIT 6",
        "frames": f"SELECT count(*) AS samples, min({g('gap_m')}) AS min_gap_m, "
                  f"sum(CASE WHEN {g('gap_m')} < 0.10 THEN 1 ELSE 0 END) AS samples_under_10cm, "
                  f"min({g('table_gap_m')}) AS min_table_gap_m {F}",
        "steps_raw": f"SELECT {g('trial', 'BIGINT')} AS trial, {g('step', 'BIGINT')} AS step, {s('arm')} AS arm, "
                     f"{s('kind')} AS kind, {s('phase')} AS phase, {g('dur_s')} AS dur_s, {g('sim_gap_m')} AS sim_gap_m, "
                     f"{s('strategy')} AS strategy {S} ORDER BY trial, step",
    }


def run_sql(queries: dict[str, str]) -> tuple[dict[str, list[dict]], dict[str, str]]:
    from alloy import sql
    out, errs = {}, {}
    for name, q in queries.items():
        try:
            r = sql.query(q)
            out[name] = r.named_rows()
        except Exception as e:
            errs[name] = f"{type(e).__name__}: {str(e)[:300]}"
    return out, errs


def wait_ingested(cid: str, expected: int, timeout_s: float = 300) -> int:
    from alloy import sql
    q = f"SELECT count(*) FROM alloy.mesh.messages WHERE topic = '/sim/trial' AND _source_file LIKE '%{cid}%'"
    t0, n = time.time(), 0
    while time.time() - t0 < timeout_s:
        try:
            n = int(sql.query(q).scalar() or 0)
        except Exception:
            n = 0
        if n >= expected:
            return n
        time.sleep(5)
    return n


# ---------------------------------------------------------------- findings
def parallel_savings(steps: list[dict], gap_ok: float = 0.20) -> tuple[float, float]:
    """Estimate time saved by overlapping consecutive moves of *different* arms when both moves stay
    >= gap_ok apart from the other arm (sandbox mesh gap). Returns (saved_s, total_s) over the campaign."""
    saved = total = 0.0
    by_trial: dict[int, list[dict]] = {}
    for st in steps:
        by_trial.setdefault(st["trial"], []).append(st)
    for ss in by_trial.values():
        ss.sort(key=lambda r: r["step"])
        total += sum(r["dur_s"] for r in ss)
        moves = [r for r in ss if r["kind"] == "move"]
        used = set()
        for a, b in zip(moves, moves[1:]):
            if a["arm"] != b["arm"] and a["step"] not in used and b["step"] not in used \
                    and a["sim_gap_m"] >= gap_ok and b["sim_gap_m"] >= gap_ok:
                saved += min(a["dur_s"], b["dur_s"])
                used |= {a["step"], b["step"]}
    return saved, total


def findings(res: dict, meta: dict) -> list[dict]:
    out = []
    ov = (res.get("overall") or [{}])[0]
    pt = res.get("phase_total") or []
    total = sum(r["total_s"] or 0 for r in pt) or 1.0
    ph = {r["phase"]: r["total_s"] or 0 for r in pt}
    # 1. parallelism
    saved, tot = parallel_savings(res.get("steps_raw") or [])
    if tot and saved > 0:
        out.append({"title": "Let the arms move at the same time when they are far apart",
                    "evidence": f"Every plan moves one arm at a time. In {saved:.0f} s of the {tot:.0f} s total, the next "
                                f"move belonged to the other arm and both moves stayed ≥ 20 cm from it in the sandbox "
                                f"(mesh gap).",
                    "change": "In tasks.py, overlap consecutive moves of different arms when their swept volumes are "
                              "≥ 20 cm apart (the capsule sweep already computes this). Keep strict one-at-a-time only "
                              "for steps that enter the shared zone and for handover contact steps.",
                    "impact": f"≈ {100 * saved / tot:.0f}% shorter tasks ({saved / max(1, ov.get('trials') or 1):.1f} s per task)"})
    # 2. parking
    p_ret, p_idle = ph.get("park_return", 0), ph.get("park_idle", 0)
    if p_ret + p_idle:
        out.append({"title": "Park lazily: only when the next task needs the space",
                    "evidence": f"Parking takes {p_ret + p_idle:.0f} s ({100 * (p_ret + p_idle) / total:.0f}% of all task "
                                f"time). {p_ret:.0f} s is the working arm returning to park at the end of every task, "
                                f"and {p_idle:.0f} s is the idle arm clearing the shared zone first. Trials always "
                                f"start parked, so the end-of-task return is pure overhead when the next task "
                                f"starts near where the last one ended.",
                    "change": "Drop the end-of-task park. At the start of a task, run the capsule sweep against the "
                              "idle arm where it actually is, and park it only if that check fails.",
                    "impact": f"up to {100 * p_ret / total:.0f}% of task time from the end-of-task return alone "
                              f"({p_ret / max(1, ov.get('trials') or 1):.1f} s per task)"})
    # 3. handover
    sc = {(r["scenario"], r["strategy"]): r for r in res.get("by_scenario") or []}
    ho = [r for k, r in sc.items() if k[1] and k[1].startswith("handover")]
    so = [r for k, r in sc.items() if k[1] and k[1].startswith("solo")]
    if ho and so:
        ho_t = sum(r["avg_task_s"] * r["n"] for r in ho) / sum(r["n"] for r in ho)
        so_t = sum(r["avg_task_s"] * r["n"] for r in so) / sum(r["n"] for r in so)
        hp: dict = {}
        for r in res.get("phase_time") or []:
            if (r["strategy"] or "").startswith("handover"):
                k = "park" if (r["phase"] or "").startswith("park") else r["phase"]
                hp[k] = hp.get(k, 0) + (r["total_s"] or 0)
        h_total = sum(hp.values()) or 1
        h_part = sum(hp.get(k, 0) for k in ("handover_present", "handover_receive", "handover_exit"))
        out.append({"title": "Make the handover cheaper",
                    "evidence": f"Handover tasks average {ho_t:.0f} s against {so_t:.0f} s for single-arm tasks "
                                f"({ho_t / so_t:.1f}×). The handover itself (present, receive, back off) is "
                                f"{100 * h_part / h_total:.0f}% of handover task time; park moves are "
                                f"{100 * hp.get('park', 0) / h_total:.0f}%.",
                    "change": "Pick the handover point by total cost (holder carry + receiver approach + receiver carry "
                              "to the drop) instead of the first collision-free point. Start the receiver's approach "
                              "while the holder is still carrying (see the first change). The receiver doesn't need to "
                              "park first if it waits outside the holder's sweep.",
                    "impact": "fewer and shorter moves in every cross-zone task"})
    # 4. speed
    sp = sorted(res.get("by_speed") or [], key=lambda r: r["speed"])
    raw = res.get("steps_raw") or []
    n_moves = sum(r["kind"] == "move" for r in raw)
    grip_s = sum(r["dur_s"] for r in raw if r["kind"] == "grip")
    ovh_s = n_moves * meta["planner"]["MOVE_OVERHEAD_S"] + grip_s
    if len(sp) >= 2:
        lo, hi = sp[0], sp[-1]
        out.append({"title": "Higher joint speed has diminishing returns; per-move overhead takes over",
                    "evidence": f"From {lo['speed']:.0f} to {hi['speed']:.0f} °/s, the average time per move drops from "
                                f"{lo['s_per_move']:.1f} s to {hi['s_per_move']:.1f} s, but each move still carries "
                                f"{meta['planner']['MOVE_OVERHEAD_S']} s of start/stop overhead, plus "
                                f"{meta['planner']['GRIP_S']} s per gripper action.",
                    "change": "Merge approach/descend and lift/carry into single waypoint trajectories (Kortex "
                              "ExecuteWaypointTrajectory with blending) so short moves don't each pay the overhead. Run "
                              "the gripper open during the approach instead of as a separate step.",
                    "impact": f"start/stop overhead and gripper steps are {ovh_s:.0f} s of {total:.0f} s "
                              f"({100 * ovh_s / total:.0f}% of task time) no matter how fast the joints move"})
    # 5. clearance / model
    cl = res.get("clearance_by_phase") or []
    fr = (res.get("frames") or [{}])[0]
    if cl and fr.get("min_gap_m") is not None:
        tight = cl[0]
        optimistic = [r for r in cl if (r["capsule_margin_m"] or 0) < 0]
        cons = [r for r in cl if (r["capsule_margin_m"] or 0) >= 0]
        worst = min(cl, key=lambda r: r["capsule_margin_m"] or 0)
        if optimistic:
            out.append({"title": "Keep the 6 cm link clearance: the capsule model is optimistic in handover steps",
                        "evidence": f"Compared with the real meshes in the sandbox, the planner's capsules overestimate "
                                    f"clearance by up to {-100 * (worst['capsule_margin_m'] or 0):.1f} cm on average in "
                                    f"'{worst['phase']}' (optimistic in: {', '.join(r['phase'] for r in optimistic)}), and "
                                    f"are only {100 * min((r['capsule_margin_m'] or 0) for r in cons) if cons else 0:.1f}–"
                                    f"{100 * max((r['capsule_margin_m'] or 0) for r in cons) if cons else 0:.1f} cm "
                                    f"conservative elsewhere. Closest approach over {fr.get('samples')} samples: "
                                    f"{100 * (fr.get('min_gap_m') or 0):.1f} cm (in '{tight['phase']}').",
                        "change": "Don't lower LINK_GAP. Fatten the wrist and finger capsules (the closest pairs below are "
                                  "wrist and finger links) so the planner errs on the safe side. Keep the sandbox "
                                  "replay as the final gate before commit.",
                        "impact": "safety: the planner's margin becomes a real margin"})
        else:
            out.append({"title": "Collision model: capsules are conservative everywhere",
                        "evidence": f"Real-mesh gaps are {100 * min((r['capsule_margin_m'] or 0) for r in cl):.1f}–"
                                    f"{100 * max((r['capsule_margin_m'] or 0) for r in cl):.1f} cm larger than the capsule "
                                    f"estimates. Closest approach {100 * (fr.get('min_gap_m') or 0):.1f} cm.",
                        "change": "The clearance could be reviewed after a hardware check; the sandbox gate stays.",
                        "impact": "more feasible plans"})
    # 6. reach / sampling
    at = res.get("attempts") or []
    if at:
        samp = sum(r["samples"] for r in at)
        acc = sum(r["accepted"] for r in at)
        rr = res.get("reject_reasons") or []
        top = rr[0]["reason"] if rr else ""
        if acc < samp:
          out.append({"title": "Top-down-only grasps shrink each arm's usable table area",
                    "evidence": f"{acc} of {samp} random task samples were usable ({100 * acc / max(1, samp):.0f}%). "
                                f"Most common rejection: '{top[:120]}'. A top-down grasp reaches only "
                                f"{meta['planner']['TOPDOWN_REACH']} m from the base, versus 0.76 m total reach.",
                    "change": "Allow tilted grasps (45° approach, already used by the demo planner) when a top-down "
                              "grasp is out of reach; this enlarges the shared zone and turns some handovers into "
                              "single-arm tasks.",
                    "impact": "larger shared zone; fewer forced handovers"})
    order = ["Park lazily", "Make the handover", "Higher joint speed", "Let the arms", "Keep the 6 cm", "Collision model",
             "Top-down"]
    out.sort(key=lambda f: next((i for i, k in enumerate(order) if f["title"].startswith(k)), 99))
    sim_fail = (ov.get("simulated") or 0) - (ov.get("passed") or 0)
    gen_fail = (ov.get("trials") or 0) - (ov.get("simulated") or 0)
    if sim_fail > 0 or gen_fail > 0:
        out.insert(0, {"title": "Fix the failing trials first",
                       "evidence": f"{sim_fail} of {ov.get('simulated')} simulated trials failed in the sandbox; "
                                   f"{gen_fail} task(s) could not be generated. See trials.jsonl for reasons.",
                       "change": "Reproduce from trials.jsonl (each trial's plan is stored) and fix the planner check "
                                 "that let it through.", "impact": "correctness"})
    return out


def fmt_table(rows: list[dict], cols: list[str] | None = None, nd: int = 2) -> str:
    if not rows:
        return "_(no rows)_\n"
    cols = cols or list(rows[0])
    def f(v):
        return f"{v:.{nd}f}" if isinstance(v, float) else ("" if v is None else str(v))
    return ("| " + " | ".join(cols) + " |\n| " + " | ".join("---" for _ in cols) + " |\n" +
            "".join("| " + " | ".join(f(r.get(c)) for c in cols) + " |\n" for r in rows))


def report_md(meta: dict, res: dict, errs: dict, finds: list[dict], counts: dict, alloy_path: str) -> str:
    ov = (res.get("overall") or [{}])[0]
    L = [f"# NARP simulation campaign `{meta['campaign_id']}`\n",
         f"{meta['n_trials']} collection tasks were rehearsed in the MuJoCo sandbox, logged to MCAP, uploaded to Alloy "
         f"(`{alloy_path}`) and analysed with SQL in Alloy (`alloy.mesh.messages`).\n",
         f"Bases: A {meta['base_poses']['A']}, B {meta['base_poses']['B']} · scenarios {', '.join(meta['scenarios'])} · "
         f"speeds {', '.join(str(int(v)) for v in meta['speeds'])} °/s · logged messages: "
         + ", ".join(f"{k} {v}" for k, v in counts.items()) + "\n",
         "## Results\n",
         f"- **{ov.get('passed')}/{ov.get('simulated')} simulated trials passed** ({ov.get('trials')} requested) the sandbox checks (no arm-arm or arm-table contact, "
         f"every grasp and handover succeeded, object within 3 cm of the drop point).\n"
         f"- Average task time {ov.get('avg_task_s') or 0:.1f} s; average planning time {ov.get('avg_planning_s') or 0:.1f} s.\n"
         f"- Closest arm-to-arm approach (real meshes): {100 * (ov.get('min_arm_gap_m') or 0):.1f} cm. "
         f"Placement error: average {1000 * (ov.get('avg_object_error_m') or 0):.1f} mm, worst {1000 * (ov.get('max_object_error_m') or 0):.1f} mm.\n",
         "## Improvements, ranked\n"]
    for k, fd in enumerate(finds, 1):
        L.append(f"### {k}. {fd['title']}\n- **Evidence:** {fd['evidence']}\n- **Change:** {fd['change']}\n"
                 f"- **Expected impact:** {fd['impact']}\n")
    L += ["## Data (Alloy SQL results)\n",
          "### By scenario and chosen strategy\n",
          fmt_table(res.get("by_scenario") or [], ["scenario", "strategy", "n", "passed", "avg_task_s", "avg_park_s", "avg_park_return_s",
                                                    "a_busy_s", "b_busy_s", "planning_s", "attempts"], 1),
          "### Where the time goes (all trials)\n", fmt_table(res.get("phase_total") or [], ["phase", "total_s", "n"], 1),
          "### Task time by joint speed\n", fmt_table(res.get("by_speed") or [], ["speed", "n", "avg_task_s", "s_per_move"], 1),
          "### Strategies the allocator costed\n",
          fmt_table(res.get("candidates") or [], ["scenario", "strategy", "n", "feasible", "chosen", "avg_est_s"], 1),
          "### Clearance by phase (sandbox mesh gap vs planner capsule gap, m)\n",
          fmt_table(res.get("clearance_by_phase") or [], ["phase", "min_sim_gap_m", "avg_sim_gap_m",
                                                           "avg_planner_gap_m", "capsule_margin_m"], 3),
          "### Closest link pairs (< 25 cm)\n", fmt_table(res.get("closest_pairs") or [], ["pair", "n", "min_gap_m"], 3),
          "### Random task samples\n", fmt_table(res.get("attempts") or [], ["scenario", "samples", "accepted"]),
          fmt_table(res.get("reject_reasons") or [], ["reason", "n"]),
          "### Why strategies were infeasible\n", fmt_table(res.get("infeasible_reasons") or [], ["why_not", "n"]),
          ]
    if errs:
        L.append("### Query errors\n" + "".join(f"- `{k}`: {v}\n" for k, v in errs.items()))
    L.append("\n_How to reproduce:_ every trial's plan, sandbox result and 0.1 s trace are in `trials.jsonl` and "
             "`traces/`; the SQL used is in `analysis.json`.\n")
    return "\n".join(L)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("folder", type=Path)
    ap.add_argument("--no-upload", action="store_true")
    ap.add_argument("--analyse-only", action="store_true", help="data already in Alloy: just query, report, upload report")
    a = ap.parse_args()
    folder = a.folder.resolve()
    meta, rows = build_rows(folder)
    cid = meta["campaign_id"]
    counts = write_mcap(folder / "campaign.mcap", rows, time.time_ns())
    (folder / "metadata.json").write_text(json.dumps({**meta, "messages": counts, "kind": "sim_campaign"}, indent=2))
    alloy_path = f"narp/sim/{cid}"
    print(json.dumps({"phase": "mcap", "counts": counts}), flush=True)
    if a.no_upload:
        return
    load_env()
    from alloy import storage
    if not a.analyse_only:
        up = folder / "upload"
        up.mkdir(exist_ok=True)
        for n in ("campaign.mcap", "metadata.json"):  # Alloy storage v1 takes .mcap + .json/.yaml sidecars only
            (up / n).write_bytes((folder / n).read_bytes())
        with storage.connect() as store:
            store.upload_folder(str(up), path=alloy_path, overwrite=False)
        print(json.dumps({"phase": "uploaded", "path": alloy_path}), flush=True)
    n = wait_ingested(cid, counts.get("trial", 0))
    print(json.dumps({"phase": "ingested", "trials_visible": n}), flush=True)
    queries = make_queries(cid)
    res, errs = run_sql(queries)
    finds = findings(res, meta)
    md = report_md(meta, res, errs, finds, counts, alloy_path)
    (folder / "report.md").write_text(md)
    analysis = {"campaign_id": cid, "alloy_path": alloy_path, "results": res, "errors": errs, "findings": finds,
                "queries": queries, "messages": counts, "trials_visible_in_alloy": n}
    (folder / "analysis.json").write_text(json.dumps(analysis, indent=2, default=str))
    rep = folder / "report_upload"
    if rep.exists():
        for x in rep.iterdir():
            x.unlink()
    rep.mkdir(exist_ok=True)
    (rep / "metadata.json").write_text(json.dumps({**analysis, "report_markdown": md}, indent=2, default=str))
    with storage.connect() as store:
        store.upload_folder(str(rep), path=f"{alloy_path}/report_{time.strftime('%H%M%S')}", overwrite=False)
    print(json.dumps({"phase": "done", "report": str(folder / "report.md"), "errors": list(errs)}), flush=True)
    sys.exit(0)


if __name__ == "__main__":
    main()
