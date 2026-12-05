"""Simulation campaign: run N collection tasks through the sandbox simulation, collect everything, hand off to
the Alloy export/analysis (narp/alloy_campaign.py, Python 3.12 env with the alloy SDK).

Each trial: pick a scenario (balanced over the scenarios possible at the current base separation) and a joint
speed, generate a random permissible task (logging every rejected sample), rehearse it in the sandbox at a
fast playback rate (collision checks stay at a fixed 0.1 s of task time), then pull the sandbox trace.

Output folder data/alloy/sim_<stamp>/:
  trials.jsonl   one record per trial (plan summary, candidates, sandbox result, rejected samples, timing)
  traces/<n>.json   sampled state of both arms + object every 0.1 s of task time, and per-step stats
"""
from __future__ import annotations

import json
import random
import time
from pathlib import Path

import numpy as np

from . import tasks

ROOT = Path(__file__).resolve().parent.parent
SPEEDS = (15.0, 20.0, 25.0, 30.0, 35.0)


def scenarios_for(base_poses: dict) -> list[str]:
    sep = float(np.linalg.norm(np.array(base_poses["B"][:2]) - np.array(base_poses["A"][:2])))
    ks = ["A only", "B only", "cross"]
    if sep < 2 * tasks.TOPDOWN_REACH - 0.06:
        ks.append("shared")
    return ks


class Campaign:
    def __init__(self, sandbox, base_poses: dict, limits: dict, log=print) -> None:
        self.sandbox, self.poses, self.limits, self.log = sandbox, base_poses, limits, log
        self.status = {"running": False, "trial": 0, "n": 0, "phase": None, "folder": None, "passed": 0,
                       "failed": 0, "analysis": None, "error": None}
        self.abort = False

    def run(self, n: int = 20, rate: float = 12.0, seed: int | None = None) -> Path:
        rng = random.Random(seed)
        stamp = time.strftime("%Y%m%d_%H%M%S")
        out = ROOT / "data" / "alloy" / f"sim_{stamp}"
        (out / "traces").mkdir(parents=True, exist_ok=True)
        kinds = scenarios_for(self.poses)
        order = [kinds[i % len(kinds)] for i in range(n)]
        rng.shuffle(order)
        self.status.update(running=True, trial=0, n=n, phase="simulating", folder=str(out), passed=0, failed=0,
                           analysis=None, error=None, campaign_id=f"sim_{stamp}")
        meta = {"campaign_id": f"sim_{stamp}", "n_trials": n, "rate": rate, "seed": seed, "scenarios": kinds,
                "base_poses": self.poses, "limits": self.limits, "speeds": SPEEDS,
                "planner": {k: getattr(tasks, k) for k in ("PRE", "HANDOVER_GAP", "RECEIVE_OFFSET", "LINK_GAP",
                                                           "CONTACT_LINK_GAP", "MOVE_OVERHEAD_S", "GRIP_S",
                                                           "TOPDOWN_REACH")},
                "created": time.strftime("%Y-%m-%dT%H:%M:%S")}
        (out / "campaign.json").write_text(json.dumps(meta, indent=2))
        with (out / "trials.jsonl").open("w") as f:
            for i, kind in enumerate(order, 1):
                if self.abort:
                    break
                self.status.update(trial=i, phase=f"trial {i}/{n}: planning a random {kind} task")
                speed = rng.choice(SPEEDS)
                attempts: list = []
                t0 = time.time()
                try:
                    plan = tasks.random_task(self.poses, self.limits, {"A": None, "B": None}, kind, speed,
                                             seed=rng.randrange(1 << 30), log=attempts)
                except Exception as e:
                    rec = {"trial": i, "scenario": kind, "speed": speed, "planned": False, "error": str(e),
                           "planning_s": round(time.time() - t0, 2), "attempts": attempts}
                    f.write(json.dumps(rec) + "\n"); f.flush()
                    self.status["failed"] += 1
                    continue
                planning_s = time.time() - t0
                self.status["phase"] = f"trial {i}/{n}: {plan['chosen']} in the sandbox"
                res = self._simulate(plan, rate)
                tr = self.sandbox.get("/trace", timeout=10) or {}
                (out / "traces" / f"{i:02d}.json").write_text(json.dumps(tr))
                ok = bool(res.get("passed"))
                self.status["passed" if ok else "failed"] += 1
                rec = {"trial": i, "scenario": kind, "speed": speed, "planned": True,
                       "planning_s": round(planning_s, 2), "attempts": attempts,
                       "plan": {k: plan.get(k) for k in ("id", "task", "zones", "rule", "chosen", "est_s",
                                                         "handover_point", "candidates", "speed_deg_s")},
                       "steps": [{k: s.get(k) for k in ("kind", "arm", "label", "dur_s", "contact",
                                                         "min_link_gap_m")} for s in plan["steps"]],
                       "sim": res}
                f.write(json.dumps(rec) + "\n"); f.flush()
                self.log(f"Campaign trial {i}/{n}: {kind} → {plan['chosen']} "
                         f"{'PASSED' if ok else 'FAILED'} ({'; '.join(res.get('reasons', []))})")
        self.status["phase"] = "simulated"
        return out

    def _simulate(self, plan: dict, rate: float) -> dict:
        r = self.sandbox.post("/run", {"plan": plan, "rate": rate})
        if not r.get("ok"):
            return {"passed": False, "reasons": [r.get("error", "sandbox refused")]}
        time.sleep(0.2)
        while True:
            st = self.sandbox.get("/status", timeout=2) or {}
            if st.get("plan_id") == plan["id"] and st.get("state") in ("done", "error"):
                return st.get("result") or {"passed": False, "reasons": ["no result"]}
            if self.abort:
                self.sandbox.post("/stop", {})
            time.sleep(0.25)
