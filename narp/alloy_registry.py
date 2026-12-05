"""Upload the fleet registry (Step 1 output) to Alloy as an MCAP + metadata sidecar.

  ~/narp312/bin/python -m narp.alloy_registry [webui/registry.json]

Topics:
  /fleet/robots   one message per registered robot   (robot_id, type, control_arch, base_pose, ...)
  /fleet/sensors  one message per registered sensor  (sensor_id, type, model, base_pose, ...)
Alloy path: narp/registry/<timestamp>/
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

from mcap.writer import Writer

from .alloy_export import ROOT, load_env


def flat_robot(r: dict) -> dict:
    lim = r.get("reach_limits", {})
    bp = r.get("base_pose", [0, 0, 0, 0])
    return {
        "robot_id": r["robot_id"], "type": r["type"], "vendor": r.get("vendor"), "status": r.get("status"),
        "serial": r["identity"].get("serial"), "ip": r["identity"].get("ip"),
        "firmware": r["identity"].get("firmware"), "model_number": r["identity"].get("model_number"),
        "adapter": r["control_arch"].get("adapter"), "api": r["control_arch"].get("api"),
        "link": (r["control_arch"].get("link") or {}).get("medium"),
        "base_x": bp[0], "base_y": bp[1], "base_z": bp[2], "base_yaw_deg": bp[3],
        "base_pose_source": r.get("base_pose_source"),
        "max_reach_m": lim.get("max_reach_m"), "z_min_m": lim.get("z_min_m"),
        "min_clearance_m": lim.get("min_clearance_m"),
        "n_joints": len(r.get("joints", [])),
        "sensors": ",".join(s["kind"] for s in r.get("sensors", [])),
        "spec_json": json.dumps(r),
    }


def flat_sensor(s: dict) -> dict:
    bp = s.get("base_pose", [0, 0, 0, 0])
    return {
        "sensor_id": s["sensor_id"], "type": s["type"], "model": s.get("model"), "status": s.get("status"),
        "role": s.get("role"), "base_x": bp[0], "base_y": bp[1], "base_z": bp[2], "base_yaw_deg": bp[3],
        "stereo_baseline_m": s.get("stereo_baseline_m"), "imu": s.get("imu"),
        "streams": ",".join(f"{c['socket']}:{c.get('sensor')}" for c in s.get("streams", [])),
        "spec_json": json.dumps(s),
    }


def schema_for(rows: list[dict]) -> bytes:
    """Alloy derives SQL columns from the JSON schema's properties, so list every field with its type."""
    props: dict[str, dict] = {}
    for r in rows:
        for k, v in r.items():
            if k in props or v is None:
                continue
            props[k] = {"type": "boolean" if isinstance(v, bool) else "integer" if isinstance(v, int)
                        else "number" if isinstance(v, float) else "string"}
    for r in rows:
        for k in r:
            props.setdefault(k, {"type": "string"})
    return json.dumps({"type": "object", "properties": props}).encode()


def main() -> None:
    reg_path = Path(sys.argv[1]) if len(sys.argv) > 1 else ROOT / "webui" / "registry.json"
    reg = json.loads(reg_path.read_text())
    stamp = time.strftime("%Y%m%d_%H%M%S")
    out = ROOT / "data" / "alloy" / f"registry_{stamp}"
    out.mkdir(parents=True, exist_ok=True)
    ns = time.time_ns()
    with (out / "registry.mcap").open("wb") as f:
        w = Writer(f)
        w.start(profile="", library="narp")
        robots = [flat_robot(r) for r in reg.get("robots", {}).values()]
        sensors = [flat_sensor(s) for s in reg.get("sensors", {}).values()]
        sr = w.register_schema("narp.FleetRobot", "jsonschema", schema_for(robots))
        ss = w.register_schema("narp.FleetSensor", "jsonschema", schema_for(sensors))
        cr = w.register_channel("/fleet/robots", "json", sr)
        cs = w.register_channel("/fleet/sensors", "json", ss)
        for i, r in enumerate(robots):
            w.add_message(cr, log_time=ns + i, publish_time=ns + i, sequence=i, data=json.dumps(r).encode())
        for i, s in enumerate(sensors):
            w.add_message(cs, log_time=ns + i, publish_time=ns + i, sequence=i, data=json.dumps(s).encode())
        w.finish()
    meta = {"project": "narp", "kind": "fleet_registry", "created": time.strftime("%Y-%m-%dT%H:%M:%S"),
            "n_robots": len(reg.get("robots", {})), "n_sensors": len(reg.get("sensors", {})),
            "frame": reg.get("frame"),
            "robot_ids": list(reg.get("robots", {})), "sensor_ids": list(reg.get("sensors", {}))}
    (out / "metadata.json").write_text(json.dumps(meta, indent=2))

    load_env()
    from alloy import storage
    with storage.connect() as store:
        res = store.upload_folder(str(out), path=f"narp/registry/{stamp}", overwrite=False)
    print(json.dumps({"path": f"narp/registry/{stamp}", "files": [x.key for x in res.files]}))


if __name__ == "__main__":
    main()
