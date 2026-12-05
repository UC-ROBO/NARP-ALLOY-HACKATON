"""Record a human bimanual demonstration with a Luxonis OAK-D Lite.

Per frame we store:
  * MediaPipe pose world landmarks (33x3, metres, hip-centred)  -> robust relative arm motion
  * camera-frame 3D of shoulders/elbows/wrists from OAK stereo depth (metres) -> absolute placement
  * hand openness for left/right hand (0 = open, 1 = closed)      -> gripper command

Usage:
  ~/narp312/bin/python -m narp.capture --name pour_demo
Keys in the preview window:  r = start/stop recording (3 s countdown),  q = quit.
Output: data/demos/<name>/{demo.npz, preview.mp4, meta.json}
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
MODELS = ROOT / "models"
W, H = 640, 360

# MediaPipe pose indices (subject's own left/right)
L_SH, R_SH, L_EL, R_EL, L_WR, R_WR = 11, 12, 13, 14, 15, 16
L_HIP, R_HIP = 23, 24
ARM_IDX = [L_SH, L_EL, L_WR, R_SH, R_EL, R_WR]
POSE_EDGES = [(11, 12), (11, 13), (13, 15), (12, 14), (14, 16), (11, 23), (12, 24), (23, 24)]


def make_landmarkers():
    import mediapipe as mp
    from mediapipe.tasks.python import BaseOptions, vision

    pose = vision.PoseLandmarker.create_from_options(vision.PoseLandmarkerOptions(
        base_options=BaseOptions(model_asset_path=str(MODELS / "pose_landmarker_full.task")),
        running_mode=vision.RunningMode.VIDEO, num_poses=1,
        min_pose_detection_confidence=0.5, min_tracking_confidence=0.5))
    hands = vision.HandLandmarker.create_from_options(vision.HandLandmarkerOptions(
        base_options=BaseOptions(model_asset_path=str(MODELS / "hand_landmarker.task")),
        running_mode=vision.RunningMode.VIDEO, num_hands=2,
        min_hand_detection_confidence=0.4, min_tracking_confidence=0.4))
    return mp, pose, hands


def hand_closure(lm) -> float:
    """0 = open hand, 1 = fist. Fingertip-to-wrist distance normalised by palm size."""
    p = np.array([[l.x, l.y, l.z] for l in lm])
    palm = np.linalg.norm(p[9] - p[0]) + 1e-6
    tips = np.linalg.norm(p[[8, 12, 16, 20]] - p[0], axis=1).mean() / palm
    # ~1.9 open, ~0.9 fist
    return float(np.clip((1.9 - tips) / 1.0, 0.0, 1.0))


def deproject(u: float, v: float, depth_m: np.ndarray, K: np.ndarray, win: int = 4):
    """Median depth in a small window -> camera-frame XYZ (x right, y down, z forward)."""
    ui, vi = int(round(u)), int(round(v))
    if not (0 <= ui < depth_m.shape[1] and 0 <= vi < depth_m.shape[0]):
        return None
    patch = depth_m[max(0, vi - win):vi + win + 1, max(0, ui - win):ui + win + 1]
    vals = patch[(patch > 0.2) & (patch < 4.0)]
    if vals.size < 4:
        return None
    z = float(np.median(vals))
    return [(u - K[0, 2]) * z / K[0, 0], (v - K[1, 2]) * z / K[1, 1], z]


DETECTOR_MODEL = "yolov6-nano"  # COCO, 512x384, runs on the OAK itself (Luxonis model zoo, cached in models/depthai)
IGNORE_CLASSES = {"dining table"}  # the table itself


class OakSource:
    """RGB + depth aligned to RGB, from an OAK-D (depthai v3), plus optional on-device YOLO detections."""

    def __init__(self, detector: bool = True) -> None:
        import os
        import depthai as dai
        self.dai = dai
        p = dai.Pipeline()
        rgb = p.create(dai.node.Camera).build(dai.CameraBoardSocket.CAM_A)
        left = p.create(dai.node.Camera).build(dai.CameraBoardSocket.CAM_B)
        right = p.create(dai.node.Camera).build(dai.CameraBoardSocket.CAM_C)
        stereo = p.create(dai.node.StereoDepth)
        # FAST_DENSITY: densest depth on low-texture tables, and leaves enough SHAVEs free for the detector
        stereo.setDefaultProfilePreset(dai.node.StereoDepth.PresetMode.FAST_DENSITY)
        self.detector_error = None
        self.labels: list[str] = []
        self.qn = None
        self.nn_aspect = 4 / 3
        if detector:
            try:
                os.environ.setdefault("DEPTHAI_ZOO_CACHE_PATH", str(MODELS / "depthai"))
                os.environ.setdefault("DEPTHAI_ZOO_INTERNET_CHECK_TIMEOUT", "10000")
                desc = dai.NNModelDescription(DETECTOR_MODEL, platform="RVC2")
                nn = p.create(dai.node.DetectionNetwork).build(rgb, desc, fps=30)  # same fps as the RGB stream: mixed fps on one camera stalls it
                nn.setConfidenceThreshold(0.4)
                nn.input.setBlocking(False)  # never stall the RGB/depth stream
                nn.input.setMaxSize(1)
                self.labels = list(nn.getClasses() or [])
                self.qn = nn.out.createOutputQueue(maxSize=2, blocking=False)
                self.nn_aspect = 512 / 384  # yolov6-nano input
            except Exception as e:
                self.detector_error = f"detector unavailable: {e}"[:300]
        left.requestOutput((640, 480)).link(stereo.left)
        right.requestOutput((640, 480)).link(stereo.right)
        stereo.setDepthAlign(dai.CameraBoardSocket.CAM_A)
        stereo.setOutputSize(W, H)
        stereo.setLeftRightCheck(True)
        stereo.setSubpixel(True)
        rgb_out = rgb.requestOutput((W, H), dai.ImgFrame.Type.BGR888i, fps=30)
        sync = p.create(dai.node.Sync)
        sync.setSyncThreshold(__import__("datetime").timedelta(milliseconds=30))
        rgb_out.link(sync.inputs["rgb"])
        stereo.depth.link(sync.inputs["depth"])
        self.q = sync.out.createOutputQueue(maxSize=2, blocking=False)
        self.p = p
        p.start()
        calib = p.getDefaultDevice().readCalibration()
        self.K = np.array(calib.getCameraIntrinsics(dai.CameraBoardSocket.CAM_A, W, H))
        self.has_depth = True

    def read(self):
        msg = self.q.get()
        while self.q.has():  # always hand out the newest frame (no queue lag)
            msg = self.q.get()
        rgb = msg["rgb"].getCvFrame()
        depth = cv2.medianBlur(msg["depth"].getFrame(), 5).astype(np.float32) / 1000.0  # de-streak FAST_DENSITY
        if depth.shape[:2] != rgb.shape[:2]:
            depth = cv2.resize(depth, (rgb.shape[1], rgb.shape[0]), interpolation=cv2.INTER_NEAREST)
        return rgb, depth

    def detections(self) -> list[dict] | None:
        """Newest detections (None if no new message). bbox in the 640x360 view (pixels), xyz camera frame (m)."""
        if self.qn is None:
            return None
        msg = None
        while self.qn.has():
            msg = self.qn.get()
        if msg is None:
            return None
        f = self.nn_aspect / (W / H)  # NN sees the full 4:3 sensor; the view is its central 16:9 band
        out = []
        for d in msg.detections:
            name = self.labels[d.label] if d.label < len(self.labels) else str(d.label)
            if name in IGNORE_CLASSES:
                continue
            y0 = (d.ymin - (1 - f) / 2) / f
            y1 = (d.ymax - (1 - f) / 2) / f
            out.append({"label": name, "confidence": round(float(d.confidence), 3),
                        "bbox": [round(d.xmin * W, 1), round(y0 * H, 1), round((d.xmax - d.xmin) * W, 1),
                                 round((y1 - y0) * H, 1)], "xyz_cam": None})
        return out

    def close(self) -> None:
        self.p.stop()


class WebcamSource:
    """Fallback without depth (world landmarks only)."""

    def __init__(self, index: int) -> None:
        self.cap = cv2.VideoCapture(index)
        self.cap.set(cv2.CAP_PROP_FRAME_WIDTH, W)
        self.cap.set(cv2.CAP_PROP_FRAME_HEIGHT, H)
        f = W
        self.K = np.array([[f, 0, W / 2], [0, f, H / 2], [0, 0, 1]], float)
        self.has_depth = False

    def read(self):
        ok, rgb = self.cap.read()
        if not ok:
            raise RuntimeError("webcam read failed")
        rgb = cv2.resize(rgb, (W, H))
        return rgb, None

    def close(self) -> None:
        self.cap.release()


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--name", default=time.strftime("demo_%H%M%S"))
    ap.add_argument("--webcam", type=int, default=None, help="use a webcam index instead of the OAK")
    ap.add_argument("--duration", type=float, default=0, help="auto-stop after N seconds of recording")
    ap.add_argument("--headless", action="store_true", help="no window; record immediately")
    args = ap.parse_args()

    src = WebcamSource(args.webcam) if args.webcam is not None else OakSource()
    mp, pose, hands = make_landmarkers()
    out_dir = ROOT / "data" / "demos" / args.name

    rec = None
    countdown_until = 0.0
    t0_ms = int(time.monotonic() * 1000)
    fps_t, fps_n, fps = time.monotonic(), 0, 0.0
    if args.headless:
        countdown_until = time.monotonic() + 3

    try:
        while True:
            rgb, depth = src.read()
            ts_ms = int(time.monotonic() * 1000) - t0_ms
            image = mp.Image(image_format=mp.ImageFormat.SRGB, data=cv2.cvtColor(rgb, cv2.COLOR_BGR2RGB))
            pr = pose.detect_for_video(image, ts_ms)
            hr = hands.detect_for_video(image, ts_ms)

            world = np.full((33, 3), np.nan, np.float32)
            img_lm = np.full((33, 3), np.nan, np.float32)  # u, v, visibility
            cam = np.full((6, 3), np.nan, np.float32)
            grip = [np.nan, np.nan]  # subject's left, right
            if pr.pose_landmarks:
                for i, (lm, wl) in enumerate(zip(pr.pose_landmarks[0], pr.pose_world_landmarks[0])):
                    img_lm[i] = (lm.x * W, lm.y * H, lm.visibility)
                    world[i] = (wl.x, wl.y, wl.z)
                if depth is not None:
                    for k, idx in enumerate(ARM_IDX):
                        if img_lm[idx, 2] > 0.5:
                            xyz = deproject(img_lm[idx, 0], img_lm[idx, 1], depth, src.K)
                            if xyz:
                                cam[k] = xyz
                # assign detected hands to the nearest pose wrist (robust to handedness mirroring)
                for hlm in hr.hand_landmarks or []:
                    hx, hy = hlm[0].x * W, hlm[0].y * H
                    dl = np.hypot(hx - img_lm[L_WR, 0], hy - img_lm[L_WR, 1])
                    dr = np.hypot(hx - img_lm[R_WR, 0], hy - img_lm[R_WR, 1])
                    side = 0 if dl < dr else 1
                    if min(dl, dr) < 80:
                        grip[side] = hand_closure(hlm)

            now = time.monotonic()
            if countdown_until and now >= countdown_until:
                countdown_until = 0.0
                rec = {"t": [], "world": [], "img": [], "cam": [], "grip": [], "start": now}
                out_dir.mkdir(parents=True, exist_ok=True)
                vw = cv2.VideoWriter(str(out_dir / "preview.mp4"), cv2.VideoWriter_fourcc(*"mp4v"), 30, (W, H))
                rec["vw"] = vw
                print("● recording")
            if rec is not None:
                rec["t"].append(now - rec["start"])
                rec["world"].append(world)
                rec["img"].append(img_lm)
                rec["cam"].append(cam)
                rec["grip"].append(grip)

            # ---- overlay ----
            vis = rgb.copy()
            for a, b in POSE_EDGES:
                if img_lm[a, 2] > 0.5 and img_lm[b, 2] > 0.5:
                    cv2.line(vis, tuple(img_lm[a, :2].astype(int)), tuple(img_lm[b, :2].astype(int)), (80, 200, 255), 2)
            for k, idx in enumerate(ARM_IDX):
                if img_lm[idx, 2] > 0.5:
                    c = (0, 220, 0) if not np.isnan(cam[k, 0]) else (0, 140, 255)
                    cv2.circle(vis, tuple(img_lm[idx, :2].astype(int)), 5, c, -1)
                    if not np.isnan(cam[k, 2]):
                        cv2.putText(vis, f"{cam[k, 2]:.2f}m", tuple((img_lm[idx, :2] + 6).astype(int)),
                                    cv2.FONT_HERSHEY_SIMPLEX, 0.4, c, 1)
            for side, idx in ((0, L_WR), (1, R_WR)):
                if not np.isnan(grip[side]) and img_lm[idx, 2] > 0.5:
                    cv2.putText(vis, f"grip {grip[side]:.2f}", tuple((img_lm[idx, :2] + (6, 16)).astype(int)),
                                cv2.FONT_HERSHEY_SIMPLEX, 0.45, (255, 255, 0), 1)
            fps_n += 1
            if now - fps_t > 1:
                fps, fps_n, fps_t = fps_n / (now - fps_t), 0, now
            status = f"{fps:4.1f} fps  depth:{'on' if src.has_depth else 'off'}"
            if countdown_until:
                status += f"   starting in {countdown_until - now:.1f}s"
            elif rec is not None:
                status += f"   REC {now - rec['start']:.1f}s"
                cv2.circle(vis, (W - 20, 20), 8, (0, 0, 255), -1)
                rec["vw"].write(vis)
            cv2.putText(vis, status, (8, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)

            stop = rec is not None and args.duration and now - rec["start"] >= args.duration
            key = -1
            if not args.headless:
                cv2.imshow("NARP capture  [r] record  [q] quit", vis)
                key = cv2.waitKey(1) & 0xFF
            if key == ord("r") and rec is None and not countdown_until:
                countdown_until = now + 3
            elif (key == ord("r") and rec is not None) or stop or key == ord("q"):
                if rec is not None:
                    save(rec, out_dir, src, args)
                    rec = None
                if key == ord("q") or stop:
                    break
    finally:
        if rec is not None:
            save(rec, out_dir, src, args)
        src.close()
        cv2.destroyAllWindows()


def save(rec: dict, out_dir: Path, src, args) -> None:
    rec["vw"].release()
    np.savez_compressed(
        out_dir / "demo.npz",
        t=np.array(rec["t"], np.float64),
        world=np.array(rec["world"]),
        img=np.array(rec["img"]),
        cam=np.array(rec["cam"]),
        grip=np.array(rec["grip"], np.float32),
        K=src.K,
        arm_idx=np.array(ARM_IDX),
    )
    meta = {"name": args.name, "frames": len(rec["t"]), "duration_s": rec["t"][-1] if rec["t"] else 0,
            "source": "webcam" if args.webcam is not None else "oak-d-lite", "depth": src.has_depth,
            "created": time.strftime("%Y-%m-%dT%H:%M:%S"),
            "cam_joints": ["L_shoulder", "L_elbow", "L_wrist", "R_shoulder", "R_elbow", "R_wrist"]}
    (out_dir / "meta.json").write_text(json.dumps(meta, indent=2))
    print(f"saved {meta['frames']} frames ({meta['duration_s']:.1f}s) -> {out_dir}")


if __name__ == "__main__":
    main()
