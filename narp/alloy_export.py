"""Convert a web-console telemetry recording (JSONL) into per-arm MCAP files and upload to Alloy.

  ~/narp312/bin/python -m narp.alloy_export webui/recordings/run_XXXX.jsonl \
      --run-id pour_v1 --param speed_scale=0.6 --param smoothing=0.2 [--upload]

Layout (one folder per robot, as Alloy recommends):
  data/alloy/<run_id>/metadata.json
  data/alloy/<run_id>/arm-A/telemetry.mcap
  data/alloy/<run_id>/arm-B/telemetry.mcap
Upload needs ALLOY_API_KEY (and optionally ALLOY_DATA_URL) in the environment or .env.
"""
from __future__ import annotations

import argparse
import json
import os
import time
from collections import defaultdict
from pathlib import Path

from mcap.writer import Writer

ROOT = Path(__file__).resolve().parent.parent

STATE_SCHEMA = {
    "type": "object",
    "properties": {
        "timestamp": {"type": "number"}, "robot_id": {"type": "string"}, "ip": {"type": "string"},
        "state": {"type": "string"}, "faults": {"type": "integer"}, "warnings": {"type": "integer"},
        "voltage": {"type": "number"}, "current": {"type": "number"}, "temp_cpu": {"type": "number"},
        "tool_x": {"type": "number"}, "tool_y": {"type": "number"}, "tool_z": {"type": "number"},
        "tool_rx": {"type": "number"}, "tool_ry": {"type": "number"}, "tool_rz": {"type": "number"},
        "cmd_x": {"type": "number"}, "cmd_y": {"type": "number"}, "cmd_z": {"type": "number"},
        "track_err": {"type": "number"}, "gripper": {"type": "number"},
        "force_x": {"type": "number"}, "force_y": {"type": "number"}, "force_z": {"type": "number"},
    },
}
JOINT_SCHEMA = {
    "type": "object",
    "properties": {
        "timestamp": {"type": "number"}, "robot_id": {"type": "string"},
        **{f"j{i}_{k}": {"type": "number"} for i in range(1, 8) for k in ("pos", "vel", "torque", "temp", "current")},
    },
}


def load_env() -> None:
    env = ROOT / ".env"
    if env.exists():
        for line in env.read_text().splitlines():
            if "=" in line and not line.strip().startswith("#"):
                k, v = line.split("=", 1)
                os.environ.setdefault(k.strip(), v.strip().strip('"'))


def write_mcap(path: Path, robot_id: str, rows: list[dict]) -> int:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("wb") as f:
        w = Writer(f)
        w.start(profile="", library="narp")
        s_state = w.register_schema("narp.ArmState", "jsonschema", json.dumps(STATE_SCHEMA).encode())
        s_joint = w.register_schema("narp.ArmJoints", "jsonschema", json.dumps(JOINT_SCHEMA).encode())
        c_state = w.register_channel("/arm/state", "json", s_state, {"robot_id": robot_id})
        c_joint = w.register_channel("/arm/joints", "json", s_joint, {"robot_id": robot_id})
        for seq, r in enumerate(rows):
            ns = int(r["t"] * 1e9)
            tool = r.get("tool") or [0] * 6
            cmd = r.get("cmd_tool")  # optional: commanded target from the playback controller
            st = {"timestamp": r["t"], "robot_id": robot_id, "ip": r.get("ip", ""), "state": r.get("state", ""),
                  "faults": int(r.get("faults", 0)), "warnings": int(r.get("warnings", 0)),
                  "voltage": r.get("voltage", 0.0), "current": r.get("current", 0.0),
                  "temp_cpu": r.get("temp_cpu", 0.0),
                  "tool_x": tool[0], "tool_y": tool[1], "tool_z": tool[2],
                  "tool_rx": tool[3], "tool_ry": tool[4], "tool_rz": tool[5],
                  "gripper": r.get("gripper") if r.get("gripper") is not None else -1.0}
            wr = r.get("wrench") or [0, 0, 0]
            st.update(force_x=wr[0], force_y=wr[1], force_z=wr[2])
            if cmd:
                st.update(cmd_x=cmd[0], cmd_y=cmd[1], cmd_z=cmd[2],
                          track_err=sum((a - b) ** 2 for a, b in zip(cmd[:3], tool[:3])) ** 0.5)
            w.add_message(c_state, log_time=ns, publish_time=ns, sequence=seq, data=json.dumps(st).encode())
            jt = {"timestamp": r["t"], "robot_id": robot_id}
            for i, j in enumerate(r.get("joints", []), 1):
                jt.update({f"j{i}_pos": j["pos"], f"j{i}_vel": j["vel"], f"j{i}_torque": j["torque"],
                           f"j{i}_temp": j["temp"], f"j{i}_current": j["current"]})
            w.add_message(c_joint, log_time=ns, publish_time=ns, sequence=seq, data=json.dumps(jt).encode())
        w.finish()
    return len(rows)


def export(jsonl: Path, run_id: str, params: dict, extra_meta: dict | None = None) -> Path:
    by_arm: dict[str, list[dict]] = defaultdict(list)
    for line in jsonl.read_text().splitlines():
        if line.strip():
            r = json.loads(line)
            by_arm[r["arm"]].append(r)
    out = ROOT / "data" / "alloy" / run_id
    meta = {"run_id": run_id, "project": "narp", "created": time.strftime("%Y-%m-%dT%H:%M:%S"),
            "source_recording": jsonl.name, "params": params, "robots": {}, **(extra_meta or {})}
    for arm, rows in sorted(by_arm.items()):
        rid = f"kinova-gen3lite-{arm}"
        n = write_mcap(out / f"arm-{arm}" / "telemetry.mcap", rid, rows)
        meta["robots"][rid] = {"ip": rows[0].get("ip"), "messages": n,
                               "duration_s": rows[-1]["t"] - rows[0]["t"]}
    (out / "metadata.json").write_text(json.dumps(meta, indent=2))
    return out


def upload(folder: Path, run_id: str) -> None:
    load_env()
    if not os.environ.get("ALLOY_API_KEY"):
        raise SystemExit("ALLOY_API_KEY not set (put it in .env or the environment)")
    from alloy import storage
    with storage.connect() as store:
        res = store.upload_folder(str(folder), path=f"narp/{run_id}", overwrite=False)
    for f in res.files:
        print("uploaded", f.key)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("recording", type=Path)
    ap.add_argument("--run-id", default=time.strftime("run_%Y%m%d_%H%M%S"))
    ap.add_argument("--param", action="append", default=[], help="key=value controller params for this run")
    ap.add_argument("--upload", action="store_true")
    a = ap.parse_args()
    params = {}
    for p in a.param:
        k, v = p.split("=", 1)
        try:
            v = float(v)
        except ValueError:
            pass
        params[k] = v
    out = export(a.recording, a.run_id, params)
    print("wrote", out)
    if a.upload:
        upload(out, a.run_id)


if __name__ == "__main__":
    main()
