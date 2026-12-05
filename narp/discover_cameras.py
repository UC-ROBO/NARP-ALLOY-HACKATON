"""Print JSON describing every Luxonis OAK device on this machine (used by the web console).

  ~/narp312/bin/python -m narp.discover_cameras
"""
from __future__ import annotations

import json
import sys


def main() -> None:
    import depthai as dai

    out = []
    for info in dai.Device.getAllAvailableDevices():
        dev = {"device_id": info.deviceId, "state": str(info.state).split(".")[-1],
               "protocol": str(info.protocol).split(".")[-1], "vendor": "Luxonis"}
        try:
            with dai.Device(info) as d:
                calib = d.readCalibration()
                eeprom = calib.getEepromData()
                cams = d.getConnectedCameraFeatures()
                dev.update({
                    "model": d.getDeviceName(),
                    "product": eeprom.productName or d.getDeviceName(),
                    "board": eeprom.boardName,
                    "usb_speed": str(d.getUsbSpeed()).split(".")[-1],
                    "imu": d.getConnectedIMU() or None,
                    "stereo_baseline_m": round(calib.getBaselineDistance() / 100.0, 4),
                    "cameras": [],
                })
                for c in cams:
                    entry = {"socket": str(c.socket).split(".")[-1], "sensor": c.sensorName,
                             "resolution": [c.width, c.height]}
                    try:
                        K = calib.getCameraIntrinsics(c.socket, 640, 360 if c.socket == dai.CameraBoardSocket.CAM_A else 400)
                        entry["intrinsics_640"] = [[round(v, 3) for v in row] for row in K]
                        entry["hfov_deg"] = round(calib.getFov(c.socket), 2)
                    except Exception:
                        pass
                    dev["cameras"].append(entry)
                dev["depth"] = sum(1 for c in cams if c.socket != dai.CameraBoardSocket.CAM_A) >= 2
                dev["available"] = True
        except Exception as e:  # typically: already in use by the capture script
            dev["available"] = False
            dev["error"] = str(e)[:200]
        out.append(dev)
    json.dump(out, sys.stdout)


if __name__ == "__main__":
    main()
