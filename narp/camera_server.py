"""Live OAK-D Lite stream for the web console (runs in the Python 3.12 env, owns the camera).

  ~/narp312/bin/python -m narp.camera_server --port 8001

Endpoints
  GET /stream.mjpg?view=rgb|depth|blend   MJPEG stream (multipart/x-mixed-replace)
  GET /snapshot.jpg?view=...               single JPEG
  GET /depth?u=..&v=..                     depth (m) + camera-frame XYZ at pixel (u, v) of the 640x360 image
  GET /health                              fps, frame count, resolution
  GET /info                                device description (same shape as narp.discover_cameras)
  GET /cloud.bin?step=N                    coloured point cloud (camera frame)
  GET /depth.bin?step=N                    raw depth for model fitting: u16 w, u16 h, 9 f32 K, w*h u16 mm
  POST /context                            scene context from the console (T_world_cam, arm capsules in world)
  GET /objects                             objects on the table (depth + colour segmentation), ~4 Hz
"""
from __future__ import annotations

import os

# numpy/OpenBLAS and OpenCV otherwise start one busy-waiting worker per core for tiny 640x360 ops
for _v in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_v, "1")

import argparse
import asyncio
import threading
import time

import cv2
import numpy as np

cv2.setNumThreads(2)
import uvicorn
from fastapi import FastAPI, Query, Request, Response
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import StreamingResponse

from .capture import H, W, OakSource, deproject
from . import scene

app = FastAPI(title="NARP camera")
app.add_middleware(CORSMiddleware, allow_origins=["*"], allow_methods=["GET", "POST"], allow_headers=["*"])


class Camera:
    def __init__(self) -> None:
        self.src: OakSource | None = None
        self.rgb = None
        self.depth = None
        self.dets: list[dict] = []
        self.dets_t = 0.0
        self.frame_id = 0
        self.fps = 0.0
        self.error: str | None = None
        self.info: dict = {}
        self.lock = threading.Lock()
        self._jpeg_cache: dict[str, tuple[int, bytes]] = {}
        self.stop = threading.Event()

    def start(self) -> None:
        threading.Thread(target=self._run, daemon=True).start()

    def _describe(self) -> None:
        import depthai as dai
        d = self.src.p.getDefaultDevice()
        calib = d.readCalibration()
        eeprom = calib.getEepromData()
        cams = d.getConnectedCameraFeatures()
        self.info = {
            "device_id": d.getDeviceId() if hasattr(d, "getDeviceId") else d.getMxId(),
            "state": "STREAMING", "protocol": "X_LINK_USB_VSC", "vendor": "Luxonis",
            "model": d.getDeviceName(), "product": eeprom.productName or d.getDeviceName(),
            "board": eeprom.boardName, "usb_speed": str(d.getUsbSpeed()).split(".")[-1],
            "imu": d.getConnectedIMU() or None,
            "stereo_baseline_m": round(calib.getBaselineDistance() / 100.0, 4),
            "cameras": [], "depth": True, "available": True,
        }
        for c in cams:
            e = {"socket": str(c.socket).split(".")[-1], "sensor": c.sensorName, "resolution": [c.width, c.height]}
            try:
                K = calib.getCameraIntrinsics(c.socket, 640, 360 if c.socket == dai.CameraBoardSocket.CAM_A else 400)
                e["intrinsics_640"] = [[round(v, 3) for v in row] for row in K]
                e["hfov_deg"] = round(calib.getFov(c.socket), 2)
            except Exception:
                pass
            self.info["cameras"].append(e)

    def _run(self) -> None:
        while not self.stop.is_set():
            try:
                self.src = OakSource()
                try:
                    self._describe()
                except Exception as e:
                    self.info = {"error": f"describe failed: {e}"}
                self.error = None
                t0, n = time.monotonic(), 0
                while not self.stop.is_set():
                    rgb, depth = self.src.read()
                    dets = self.src.detections()
                    with self.lock:
                        self.rgb, self.depth = rgb, depth
                        self.frame_id += 1
                        if dets is not None:
                            self.dets, self.dets_t = dets, time.time()
                    n += 1
                    if time.monotonic() - t0 >= 1.0:
                        self.fps, t0, n = n / (time.monotonic() - t0), time.monotonic(), 0
            except Exception as e:
                self.error = str(e)[:300]
                try:
                    if self.src:
                        self.src.close()
                except Exception:
                    pass
                self.src = None
                time.sleep(2.0)

    def render(self, view: str) -> tuple[int, np.ndarray | None]:
        with self.lock:
            rgb, depth, fid = self.rgb, self.depth, self.frame_id
        if rgb is None:
            return fid, None
        if view == "rgb" or depth is None:
            return fid, rgb
        d = np.clip((depth - 0.3) / (3.0 - 0.3), 0, 1)
        cm = cv2.applyColorMap((255 - d * 255).astype(np.uint8), cv2.COLORMAP_TURBO)
        cm[depth <= 0] = 0
        if view == "depth":
            return fid, cm
        return fid, cv2.addWeighted(rgb, 0.6, cm, 0.4, 0)

    def jpeg(self, view: str) -> tuple[int, bytes | None]:
        fid, img = self.render(view)
        if img is None:
            return fid, None
        cached = self._jpeg_cache.get(view)
        if cached and cached[0] == fid:
            return cached
        ok, buf = cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, 75])
        out = (fid, buf.tobytes())
        self._jpeg_cache[view] = out
        return out


cam = Camera()


# ---------------- object detection ----------------
class Objects:
    """Finds things on the table: points that stand above the table plane, or flat patches whose colour
    differs from the table. Arms are masked out with the capsules the console sends (needs calibration);
    without calibration the table plane comes from RANSAC and tall clusters (>0.30 m, i.e. arms) are dropped."""

    def __init__(self) -> None:
        self.ctx: dict = {}
        self.result: dict = {"ok": False, "objects": [], "error": "not started"}
        self.last_request = 0.0
        self.lock = threading.Lock()

    def start(self) -> None:
        threading.Thread(target=self._run, daemon=True).start()

    def _run(self) -> None:
        last_fid = -1
        while not cam.stop.is_set():
            if time.time() - self.last_request > 5 or cam.frame_id == last_fid:
                time.sleep(0.1)
                continue
            t0 = time.monotonic()
            last_fid = cam.frame_id
            try:
                res = self.detect()
            except Exception as e:  # keep the service alive; report the problem
                res = {"ok": False, "objects": [], "error": f"{type(e).__name__}: {e}"[:300]}
            res["ms"] = round((time.monotonic() - t0) * 1000, 1)
            res["t"] = time.time()
            self.result = res
            time.sleep(max(0.0, 0.25 - (time.monotonic() - t0)))

    def detect(self) -> dict:
        with cam.lock:
            rgb, depth = cam.rgb, cam.depth
        if rgb is None or depth is None or cam.src is None:
            return {"ok": False, "objects": [], "error": "no frames yet"}
        ctx = dict(self.ctx)
        step = 2
        K = cam.src.K
        pts, (vi, ui) = scene.depth_to_points(depth, K, step=step, zmax=3.5)
        if len(pts) < 500:
            return {"ok": False, "objects": [], "error": "too little depth"}
        Twc = np.array(ctx["T_world_cam"]) if ctx.get("T_world_cam") else None
        source = "ransac"
        n = d = None
        if Twc is not None:  # table = world z = table_z, refined on nearby points
            up = Twc[:3, :3].T @ np.array([0, 0, 1.0])
            p0 = np.linalg.inv(Twc) @ np.array([0, 0, ctx.get("table_z", 0.0), 1.0])
            n, d = up, -float(up @ p0[:3])
            near = np.abs(pts @ n + d) < 0.04
            if near.sum() > 300:
                n2, d2 = scene.fit_plane(pts[near])
                if n2 @ n < 0:
                    n2, d2 = -n2, -d2
                if n2 @ n > 0.97:
                    n, d = n2, d2
            source = "calibration"
        else:
            planes = scene.ransac_planes(pts, n_planes=3)
            t = scene.pick_table(planes)
            if t is None:
                return {"ok": False, "objects": [], "error": "no table plane found"}
            n, d = t["n"], t["d"]
        h = pts @ n + d  # height above table (m)
        gh, gw = depth[::step, ::step].shape
        H_img = np.full((gh, gw), np.nan, np.float32)
        H_img[vi // step, ui // step] = h
        P_img = np.zeros((gh, gw, 3), np.float32)
        P_img[vi // step, ui // step] = pts
        valid = ~np.isnan(H_img)

        table = valid & (np.abs(np.nan_to_num(H_img, nan=9)) < 0.015)
        nlab, lab, stats, _ = cv2.connectedComponentsWithStats(table.astype(np.uint8), connectivity=8)
        if nlab < 2:
            return {"ok": False, "objects": [], "error": "table not visible"}
        big = 1 + int(stats[1:, cv2.CC_STAT_AREA].argmax())
        tmask = lab == big
        ys, xs = np.nonzero(tmask)
        hull = cv2.convexHull(np.stack([xs, ys], 1).astype(np.int32))
        foot = np.zeros((gh, gw), np.uint8)
        cv2.fillConvexPoly(foot, hull, 1)
        foot = cv2.erode(foot, np.ones((9, 9), np.uint8)).astype(bool)  # ignore the table rim

        small = rgb[::step, ::step][:gh, :gw]
        lab_img = cv2.cvtColor(small, cv2.COLOR_BGR2LAB).astype(np.float32)
        tcol = np.median(lab_img[tmask], axis=0)
        cdist = np.linalg.norm(lab_img - tcol, axis=2)
        mad = np.median(np.abs(cdist[tmask] - np.median(cdist[tmask]))) + 1e-3
        cthr = max(22.0, float(np.median(cdist[tmask]) + 6 * mad))

        Hn = np.nan_to_num(H_img, nan=-9)
        raised = (Hn > 0.018) & (Hn < 0.6)
        flat = valid & (np.abs(Hn) <= 0.018) & (cdist > cthr)
        cand = foot & (raised | flat)

        arm = np.zeros_like(cand)
        if Twc is not None and ctx.get("capsules"):
            W_img = P_img @ Twc[:3, :3].T + Twc[:3, 3]
            flatW = W_img.reshape(-1, 3)
            near = np.zeros(len(flatW), bool)
            for a, b, r in ctx["capsules"]:
                near |= scene.seg_dist(flatW, np.array(a), np.array(b)) < r + 0.035
            arm = near.reshape(gh, gw) & valid
            cand &= ~arm
        cand = cv2.morphologyEx(cand.astype(np.uint8), cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
        cand = cv2.morphologyEx(cand, cv2.MORPH_CLOSE, np.ones((5, 5), np.uint8))
        nlab, lab, stats, _ = cv2.connectedComponentsWithStats(cand, connectivity=8)
        objs = []
        for k in range(1, nlab):
            x, y, w, hh, area = stats[k]
            if area < 40:
                continue
            m = (lab == k) & valid
            if m.sum() < 25:
                continue
            P = P_img[m]
            hk = Hn[m]
            height = float(np.percentile(hk, 95))
            if Twc is None and height > 0.12 and (~foot[max(0, y - 3):y + hh + 3, max(0, x - 3):x + w + 3]).any():
                continue  # tall and running off the table edge: an arm base/body, not an object
            if Twc is None and height > 0.30:
                continue  # an arm (or a person) — not an object
            if Twc is not None and arm[max(0, y - 2):y + hh + 2, max(0, x - 2):x + w + 2].sum() > 0.5 * area:
                continue  # mostly hugging an arm: leftover arm surface
            col = small[lab == k].mean(0)[::-1]  # BGR -> RGB
            o = {"id": len(objs), "bbox": [int(x * step), int(y * step), int(w * step), int(hh * step)],
                 "pixels": int(area * step * step), "height_m": round(max(0.0, height), 3),
                 "kind": "raised" if height > 0.025 else "flat (colour)",
                 "color_rgb": [int(c) for c in col], "color": color_name(col),
                 "center_cam": [round(float(v), 4) for v in np.median(P, 0)]}
            if Twc is not None:
                Wp = P @ Twc[:3, :3].T + Twc[:3, 3]
                lo, hi = np.percentile(Wp, 5, 0), np.percentile(Wp, 95, 0)
                o["center_world"] = [round(float(v), 4) for v in (lo + hi) / 2]
                o["center_world"][2] = round(float(lo[2]), 4)  # resting point: bottom centre
                o["size_m"] = [round(float(v), 3) for v in hi - lo]
                o["top_world"] = [o["center_world"][0], o["center_world"][1], round(float(hi[2]), 4)]
            objs.append(o)
        # ---- on-device YOLO detections: named objects (incl. transparent ones depth misses) ----
        with cam.lock:
            dets = list(cam.dets) if time.time() - cam.dets_t < 1.0 else []
        named = []
        for dt in dets:
            x, y, w, hh = dt["bbox"]
            cx, cy = x + w / 2, y + hh / 2
            gx0, gy0 = int(max(0, x) / step), int(max(0, y) / step)
            gx1, gy1 = int(min(W - 1, x + w) / step) + 1, int(min(H - 1, y + hh) / step) + 1
            if Twc is not None and gy1 > gy0 and gx1 > gx0 and arm[gy0:gy1, gx0:gx1].mean() > 0.5:
                continue  # the detector calling an arm something
            if dt["label"] == "person" and dt["confidence"] < 0.6:
                continue
            xyz = dt["xyz_cam"] or deproject(cx, cy, depth, K, win=4)
            o = {"label": dt["label"], "confidence": dt["confidence"], "source": "yolo",
                 "bbox": [int(x), int(y), int(w), int(hh)], "pixels": int(w * hh),
                 "center_cam": [round(float(v), 4) for v in xyz] if xyz else None}
            if xyz is not None:
                o["height_m"] = round(float(np.dot(n, xyz) + d), 3)
                if Twc is not None:
                    wp = Twc[:3, :3] @ np.array(xyz) + Twc[:3, 3]
                    o["center_world"] = [round(float(v), 4) for v in wp]
                # metric size from the box and the depth
                o["size_px_m"] = [round(w * xyz[2] / K[0, 0], 3), round(hh * xyz[2] / K[1, 1], 3)]
            named.append(o)

        def overlap(a, b):  # fraction of box a covered by box b
            ax, ay, aw, ah = a; bx, by, bw, bh = b
            ix = max(0, min(ax + aw, bx + bw) - max(ax, bx)); iy = max(0, min(ay + ah, by + bh) - max(ay, by))
            return ix * iy / max(1, aw * ah)
        for o in objs:
            o["label"], o["source"] = f"{o['color']} object", "depth+colour"
        objs = named + [o for o in objs if not any(overlap(o["bbox"], nb["bbox"]) > 0.3 for nb in named)]
        objs.sort(key=lambda o: (o["source"] != "yolo", -o["pixels"]))
        for i, o in enumerate(objs):
            o["id"] = i
        cam_h = float(d)  # camera height above the table plane
        tilt = float(np.degrees(np.arccos(np.clip(-n[1], -1, 1))))
        return {"ok": True, "objects": objs[:12], "table": {"source": source, "n_cam": [round(float(v), 5) for v in n],
                "d": round(cam_h, 4), "camera_height_m": round(cam_h, 3), "tilt_from_level_deg": round(tilt, 1),
                "colour_threshold": round(cthr, 1)}, "frame": cam.frame_id, "calibrated": Twc is not None,
                "detector": cam.src.detector_error or f"{len(dets)} detection(s) from on-device YOLO"}


def color_name(rgb) -> str:
    hsv = cv2.cvtColor(np.uint8([[rgb[::-1]]]), cv2.COLOR_BGR2HSV)[0, 0]
    hue, sat, val = int(hsv[0]) * 2, int(hsv[1]), int(hsv[2])
    if val < 50:
        return "black"
    if sat < 40:
        return "white" if val > 170 else "grey"
    for lim, name in ((15, "red"), (40, "orange"), (70, "yellow"), (170, "green"), (200, "cyan"), (260, "blue"),
                      (320, "purple"), (345, "pink"), (360, "red")):
        if hue < lim:
            return name
    return "red"


objects = Objects()


@app.on_event("startup")
async def _startup() -> None:
    cam.start()
    objects.start()


@app.on_event("shutdown")
async def _shutdown() -> None:
    cam.stop.set()
    if cam.src:
        try:
            cam.src.close()
        except Exception:
            pass


@app.get("/health")
async def health() -> dict:
    return {"ok": cam.rgb is not None and cam.error is None, "fps": round(cam.fps, 1), "frames": cam.frame_id,
            "error": cam.error, "width": W, "height": H}


@app.get("/info")
async def info() -> dict:
    return cam.info


@app.get("/snapshot.jpg")
async def snapshot(view: str = "rgb") -> Response:
    _, data = await asyncio.to_thread(cam.jpeg, view)
    if data is None:
        return Response(status_code=503)
    return Response(content=data, media_type="image/jpeg", headers={"Cache-Control": "no-store"})


@app.get("/stream.mjpg")
async def stream(view: str = Query("rgb", pattern="^(rgb|depth|blend)$")) -> StreamingResponse:
    async def gen():
        last = -1
        while True:
            fid, data = await asyncio.to_thread(cam.jpeg, view)
            if data is not None and fid != last:
                last = fid
                yield (b"--frame\r\nContent-Type: image/jpeg\r\nContent-Length: " + str(len(data)).encode()
                       + b"\r\n\r\n" + data + b"\r\n")
            await asyncio.sleep(1 / 60)
    return StreamingResponse(gen(), media_type="multipart/x-mixed-replace; boundary=frame",
                             headers={"Cache-Control": "no-store"})


@app.get("/cloud.bin")
async def cloud(step: int = 4, zmax: float = 3.5) -> Response:
    """Downsampled coloured point cloud in the camera optical frame.
    Binary: uint32 N | N*3 float32 xyz (m) | N*3 uint8 rgb."""
    with cam.lock:
        d, rgb = cam.depth, cam.rgb
    if d is None or rgb is None or cam.src is None:
        return Response(status_code=503)
    step = max(2, min(16, step))
    K = cam.src.K
    z = d[::step, ::step]
    vs, us = np.mgrid[0:d.shape[0]:step, 0:d.shape[1]:step]
    m = (z > 0.2) & (z < zmax)
    z, us, vs = z[m], us[m].astype(np.float32), vs[m].astype(np.float32)
    xyz = np.stack([(us - K[0, 2]) * z / K[0, 0], (vs - K[1, 2]) * z / K[1, 1], z], 1).astype(np.float32)
    col = rgb[::step, ::step][m][:, ::-1].astype(np.uint8)  # BGR -> RGB
    body = np.array([len(xyz)], np.uint32).tobytes() + xyz.tobytes() + col.tobytes()
    return Response(content=body, media_type="application/octet-stream", headers={"Cache-Control": "no-store"})


@app.get("/depth.bin")
async def depth_bin(step: int = 2) -> Response:
    with cam.lock:
        d = cam.depth
    if d is None or cam.src is None:
        return Response(status_code=503)
    step = max(1, min(8, step))
    dd = np.clip(d[::step, ::step] * 1000.0, 0, 65535).astype(np.uint16)
    K = cam.src.K.astype(np.float32).copy()
    K[:2] /= step  # intrinsics of the subsampled grid (pixel centres at multiples of step)
    body = np.array([dd.shape[1], dd.shape[0]], np.uint16).tobytes() + K.tobytes() + dd.tobytes()
    return Response(content=body, media_type="application/octet-stream", headers={"Cache-Control": "no-store"})


@app.post("/context")
async def set_context(request: Request) -> dict:
    objects.ctx = await request.json()
    return {"ok": True}


@app.get("/objects")
async def get_objects() -> dict:
    objects.last_request = time.time()
    return objects.result


@app.get("/depth")
async def depth(u: float, v: float) -> dict:
    with cam.lock:
        d = cam.depth
    if d is None or cam.src is None:
        return {"ok": False, "error": "no depth yet"}
    xyz = deproject(u, v, d, cam.src.K, win=3)
    if xyz is None:
        return {"ok": False, "error": "no valid depth at that pixel"}
    return {"ok": True, "u": u, "v": v, "z": round(xyz[2], 4), "xyz_cam": [round(c, 4) for c in xyz],
            "frame": "camera optical: x right, y down, z forward (m)"}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=8001)
    a = ap.parse_args()
    uvicorn.run(app, host=a.host, port=a.port, log_level="warning")


if __name__ == "__main__":
    main()
