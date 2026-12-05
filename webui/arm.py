"""One Kinova Gen3 connection: fast UDP feedback + TCP command channel."""
from __future__ import annotations

import os

os.environ.setdefault("PROTOCOL_BUFFERS_PYTHON_IMPLEMENTATION", "python")

import math
import threading
import time
from dataclasses import dataclass, field

from kortex_api.RouterClient import RouterClient
from kortex_api.SessionManager import SessionManager
from kortex_api.TCPTransport import TCPTransport
from kortex_api.UDPTransport import UDPTransport
from kortex_api.autogen.client_stubs.BaseClientRpc import BaseClient
from kortex_api.autogen.client_stubs.BaseCyclicClientRpc import BaseCyclicClient
from kortex_api.autogen.client_stubs.DeviceConfigClientRpc import DeviceConfigClient
from kortex_api.Exceptions.KServerException import KServerException
from kortex_api.autogen.messages import Base_pb2, Errors_pb2, Session_pb2

JOG_WATCHDOG_S = 0.35  # stop a jog if the UI stops refreshing it
MAX_JOINT_SPEED = 40.0  # deg/s cap for any joint motion we command
MAX_LIN_SPEED = 0.15  # m/s cap for Cartesian jog
MAX_ANG_SPEED = 30.0  # deg/s cap for Cartesian rotation jog


CMD_TIMEOUT_S = 10.0   # Kortex default RPC timeout (its TimeoutError carries no message)


class ArmCommandError(RuntimeError):
    """A command the arm refused or never answered, with a readable reason."""


def explain(name: str, what: str, e: Exception) -> str:
    if isinstance(e, KServerException):
        sub = Errors_pb2.SubErrorCodes.Name(e.get_error_sub_code()) if e.get_error_sub_code() in \
            Errors_pb2.SubErrorCodes.values() else str(e.get_error_sub_code())
        if e.get_error_sub_code() == Errors_pb2.SESSION_NOT_IN_CONTROL:
            return (f"{name} refused {what}: another client has control of the arm (the Kinova Web App or the "
                    f"gamepad). Close the Web App / release the gamepad, then retry.")
        detail = (getattr(e, "description", "") or "").strip()
        return f"{name} refused {what}: {sub}" + (f" ({detail})" if detail else "")
    if isinstance(e, TimeoutError):
        return (f"{name} did not answer {what} within {CMD_TIMEOUT_S:.0f} s: the command link is busy or stalled "
                f"(feedback may still stream). Check the USB link / power, or reconnect the arm.")
    return f"{name}: {what} failed: {type(e).__name__}: {e}".rstrip(": ")


def _clamp(v: float, lim: float) -> float:
    return max(-lim, min(lim, float(v)))


# ---- rotation helpers (Kortex: theta_x/y/z in degrees, R = Rz @ Ry @ Rx) ----
def rot_from_euler(tx: float, ty: float, tz: float) -> list[list[float]]:
    x, y, z = map(math.radians, (tx, ty, tz))
    cx, sx, cy, sy, cz, sz = math.cos(x), math.sin(x), math.cos(y), math.sin(y), math.cos(z), math.sin(z)
    return [[cz * cy, cz * sy * sx - sz * cx, cz * sy * cx + sz * sx],
            [sz * cy, sz * sy * sx + cz * cx, sz * sy * cx - cz * sx],
            [-sy, cy * sx, cy * cx]]


def euler_from_rot(R: list[list[float]]) -> list[float]:
    ty = math.asin(max(-1.0, min(1.0, -R[2][0])))
    tx = math.atan2(R[2][1], R[2][2])
    tz = math.atan2(R[1][0], R[0][0])
    return [math.degrees(tx), math.degrees(ty), math.degrees(tz)]


def matmul(A, B):
    return [[sum(A[i][k] * B[k][j] for k in range(3)) for j in range(3)] for i in range(3)]


def matvec(A, v):
    return [sum(A[i][k] * v[k] for k in range(3)) for i in range(3)]


def wrap180(a: float) -> float:
    return (a + 180.0) % 360.0 - 180.0


@dataclass
class Arm:
    name: str
    ip: str
    user: str = "admin"
    password: str = "admin"

    connected: bool = False
    error: str | None = None
    last_feedback: dict = field(default_factory=dict)
    n_joints: int = 0
    action_running: bool = False
    serial: str | None = None   # which physical arm actually answered at this IP
    verified: bool = False      # serial checked against the registry by the server

    def __post_init__(self) -> None:
        self._lock = threading.RLock()
        self._jog_deadline = 0.0
        self._action_done = threading.Event()
        self._action_ok = True
        self._notif_handle = None
        self._tcp = self._udp = None
        self._sessions: list[SessionManager] = []
        self.tcp_router = None
        # last commanded target, so rapid presses accumulate instead of restarting from "now"
        self._target_kind: str | None = None
        self._target_pose: list[float] | None = None
        self._target_joints: list[float] | None = None

    # ---------- connection ----------
    def connect(self) -> None:
        with self._lock:
            self.close()
            info = Session_pb2.CreateSessionInfo(
                username=self.user,
                password=self.password,
                session_inactivity_timeout=60000,
                connection_inactivity_timeout=2000,
            )
            self._tcp = TCPTransport()
            tcp_router = RouterClient(self._tcp, self._on_router_error)
            self._tcp.connect(self.ip, 10000)
            self._udp = UDPTransport()
            udp_router = RouterClient(self._udp, self._on_router_error)
            self._udp.connect(self.ip, 10001)
            for r in (tcp_router, udp_router):
                s = SessionManager(r)
                s.CreateSession(info)
                self._sessions.append(s)
            self.tcp_router = tcp_router
            self.base = BaseClient(tcp_router)
            self.cyclic = BaseCyclicClient(udp_router)
            mode = Base_pb2.ServoingModeInformation(servoing_mode=Base_pb2.SINGLE_LEVEL_SERVOING)
            self.base.SetServoingMode(mode)
            self._notif_handle = self.base.OnNotificationActionTopic(
                self._on_action, Base_pb2.NotificationOptions()
            )
            self.n_joints = self.base.GetActuatorCount().count
            self.serial = None
            for _ in range(3):
                try:
                    self.serial = DeviceConfigClient(tcp_router).GetSerialNumber().serial_number
                    break
                except Exception:
                    time.sleep(0.3)
            self.connected, self.error = True, None

    def close(self) -> None:
        with self._lock:
            try:
                if self._notif_handle is not None:
                    self.base.Unsubscribe(self._notif_handle)
            except Exception:
                pass
            for s in self._sessions:
                try:
                    s.CloseSession()
                except Exception:
                    pass
            self._sessions = []
            for t in (self._tcp, self._udp):
                try:
                    if t:
                        t.disconnect()
                except Exception:
                    pass
            self._tcp = self._udp = None
            self._notif_handle = None
            self.connected = False
            self.verified = False

    def _on_router_error(self, e) -> None:
        self.error = f"router: {e}"

    def _on_action(self, n) -> None:
        ev = n.action_event
        if ev == Base_pb2.ACTION_START:
            self.action_running = True
        elif ev in (Base_pb2.ACTION_END, Base_pb2.ACTION_ABORT):
            self.action_running = False
            self._action_ok = ev == Base_pb2.ACTION_END
            self._action_done.set()

    # ---------- feedback ----------
    def poll(self) -> dict:
        fb = self.cyclic.RefreshFeedback()
        b = fb.base
        grip = [m.position for m in fb.interconnect.gripper_feedback.motor]
        self.last_feedback = {
            "t": time.time(),
            "state": Base_pb2.ArmState.Name(b.active_state).replace("ARMSTATE_", ""),
            "voltage": b.arm_voltage,
            "current": b.arm_current,
            "temp_cpu": b.temperature_cpu,
            "faults": b.fault_bank_a | b.fault_bank_b,
            "warnings": b.warning_bank_a | b.warning_bank_b,
            "tool": [b.tool_pose_x, b.tool_pose_y, b.tool_pose_z,
                     b.tool_pose_theta_x, b.tool_pose_theta_y, b.tool_pose_theta_z],
            "twist": [b.tool_twist_linear_x, b.tool_twist_linear_y, b.tool_twist_linear_z],
            "wrench": [b.tool_external_wrench_force_x, b.tool_external_wrench_force_y,
                       b.tool_external_wrench_force_z],
            "joints": [
                {
                    "pos": a.position,
                    "vel": a.velocity,
                    "torque": a.torque,
                    "current": a.current_motor,
                    "temp": a.temperature_motor,
                    "fault": bool(a.fault_bank_a or a.fault_bank_b),
                }
                for a in fb.actuators
            ],
            "gripper": grip[0] if grip else None,
            "action_running": self.action_running,
        }
        if self._jog_deadline and time.monotonic() > self._jog_deadline:
            self._jog_deadline = 0.0
            self.stop()
        return self.last_feedback

    # ---------- control ownership ----------
    def reclaim_control(self) -> None:
        """Ask for control again after another client (Web App, gamepad) took it: re-assert single-level
        servoing on our session; if that is refused, open fresh sessions."""
        with self._lock:
            try:
                self.base.SetServoingMode(Base_pb2.ServoingModeInformation(servoing_mode=Base_pb2.SINGLE_LEVEL_SERVOING))
                return
            except Exception:
                pass
            self.connect()

    def _cmd(self, what: str, fn):
        """Run fn() (which must use self.base at call time) under the lock. On SESSION_NOT_IN_CONTROL, reclaim
        control and retry once; turn every failure into an ArmCommandError with a readable message."""
        for attempt in (0, 1):
            try:
                with self._lock:
                    return fn()
            except KServerException as e:
                if e.get_error_sub_code() == Errors_pb2.SESSION_NOT_IN_CONTROL and attempt == 0:
                    try:
                        self.reclaim_control()
                    except Exception as e2:
                        raise ArmCommandError(explain(self.name, what, e2)) from e2
                    continue
                raise ArmCommandError(explain(self.name, what, e)) from e
            except ArmCommandError:
                raise
            except Exception as e:
                raise ArmCommandError(explain(self.name, what, e)) from e

    def check_control(self) -> None:
        """No-motion probe: command the gripper to where it already is. Raises ArmCommandError if the arm
        refuses (another client in control) or does not answer."""
        g = (self.last_feedback or {}).get("gripper")
        if g is None:
            raise ArmCommandError(f"{self.name}: no gripper feedback yet")
        self.gripper(g / 100.0)

    # ---------- commands ----------
    def stop(self) -> None:
        self._jog_deadline = 0.0
        self._cmd("stop", lambda: self.base.Stop())

    def estop(self) -> None:
        self._jog_deadline = 0.0
        with self._lock:  # never retried or reclaimed: an E-stop must go out immediately
            self.base.ApplyEmergencyStop()

    def clear_faults(self) -> None:
        self._cmd("clear faults", lambda: self.base.ClearFaults())

    def _execute(self, action: Base_pb2.Action) -> None:
        self._jog_deadline = 0.0
        self._action_done.clear()
        self.action_running = True
        try:
            self._cmd(f"the move '{action.name}'", lambda: self.base.ExecuteAction(action))
        except Exception:
            self.action_running = False   # the move never started
            self._action_ok = False
            self._action_done.set()
            raise

    def wait_action(self, timeout: float = 60.0) -> bool:
        done = self._action_done.wait(timeout)
        return done and self._action_ok

    def home(self) -> None:
        req = Base_pb2.RequestedActionType(action_type=Base_pb2.REACH_JOINT_ANGLES)
        acts = self._cmd("reading actions", lambda: self.base.ReadAllActions(req)).action_list
        h = next((a for a in acts if a.name == "Home"), None)
        if h is None:
            raise RuntimeError("No 'Home' action on arm")
        self._action_done.clear()
        self.action_running = True
        try:
            self._cmd("Home", lambda: self.base.ExecuteActionFromReference(h.handle))
        except Exception:
            self.action_running = False
            raise

    def move_joints(self, angles: list[float], speed: float = 20.0) -> None:
        if len(angles) != self.n_joints:
            raise ValueError(f"expected {self.n_joints} angles")
        a = Base_pb2.Action(name="webui_joints")
        for i, v in enumerate(angles):
            ja = a.reach_joint_angles.joint_angles.joint_angles.add()
            ja.joint_identifier, ja.value = i, float(v) % 360.0
        c = a.reach_joint_angles.constraint
        c.type = Base_pb2.JOINT_CONSTRAINT_SPEED
        c.value = min(abs(speed), MAX_JOINT_SPEED)
        with self._lock:
            self._execute(a)
            self._target_kind, self._target_joints = "joints", [float(v) for v in angles]

    def move_pose(self, pose: list[float], lin_speed: float = 0.1, ang_speed: float = 20.0) -> None:
        a = Base_pb2.Action(name="webui_pose")
        p = a.reach_pose.target_pose
        p.x, p.y, p.z, p.theta_x, p.theta_y, p.theta_z = map(float, pose)
        s = a.reach_pose.constraint.speed
        s.translation = min(abs(lin_speed), MAX_LIN_SPEED)
        s.orientation = min(abs(ang_speed), MAX_ANG_SPEED)
        with self._lock:
            self._execute(a)
            self._target_kind, self._target_pose = "pose", [float(v) for v in pose]

    def jog_twist(self, lin: list[float], ang: list[float], frame: str = "base") -> None:
        cmd = Base_pb2.TwistCommand(
            reference_frame=Base_pb2.CARTESIAN_REFERENCE_FRAME_TOOL
            if frame == "tool" else Base_pb2.CARTESIAN_REFERENCE_FRAME_BASE,
            duration=0,
        )
        t = cmd.twist
        t.linear_x, t.linear_y, t.linear_z = (_clamp(v, MAX_LIN_SPEED) for v in lin)
        t.angular_x, t.angular_y, t.angular_z = (_clamp(v, MAX_ANG_SPEED) for v in ang)
        self._cmd("a jog", lambda: self.base.SendTwistCommand(cmd))
        self._jog_deadline = time.monotonic() + JOG_WATCHDOG_S

    def jog_joint(self, joint: int, speed: float) -> None:
        js = Base_pb2.JointSpeeds()
        for i in range(self.n_joints):
            s = js.joint_speeds.add()
            s.joint_identifier, s.value, s.duration = i, (_clamp(speed, MAX_JOINT_SPEED) if i == joint else 0.0), 0
        self._cmd("a joint jog", lambda: self.base.SendJointSpeedsCommand(js))
        self._jog_deadline = time.monotonic() + JOG_WATCHDOG_S

    def gripper(self, position: float) -> None:
        """position: 0 = open, 1 = closed."""
        cmd = Base_pb2.GripperCommand(mode=Base_pb2.GRIPPER_POSITION)
        f = cmd.gripper.finger.add()
        f.finger_identifier, f.value = 1, max(0.0, min(1.0, float(position)))
        self._cmd("a gripper command", lambda: self.base.SendGripperCommand(cmd))

    # ---------- kinematics (computed on the arm controller) ----------
    def fk(self, angles: list[float]) -> list[float]:
        ja = Base_pb2.JointAngles()
        for i, v in enumerate(angles):
            j = ja.joint_angles.add()
            j.joint_identifier, j.value = i, float(v) % 360.0
        with self._lock:
            p = self.base.ComputeForwardKinematics(ja)
        return [p.x, p.y, p.z, p.theta_x, p.theta_y, p.theta_z]

    def ik(self, pose: list[float], guess: list[float] | None = None) -> list[float]:
        """Joint solution for a tool pose; raises if the pose is unreachable."""
        d = Base_pb2.IKData()
        p = d.cartesian_pose
        p.x, p.y, p.z, p.theta_x, p.theta_y, p.theta_z = map(float, pose)
        for i, v in enumerate(guess or [j["pos"] for j in self.last_feedback["joints"]]):
            g = d.guess.joint_angles.add()
            g.joint_identifier, g.value = i, float(v) % 360.0
        with self._lock:
            ja = self.base.ComputeInverseKinematics(d)
        return [j.value for j in ja.joint_angles]

    # ---------- discrete step moves ("press", not "hold") ----------
    def step_base_pose(self) -> list[float]:
        if self.action_running and self._target_kind == "pose" and self._target_pose:
            return list(self._target_pose)
        return list(self.last_feedback["tool"])

    def step_base_joints(self) -> list[float]:
        if self.action_running and self._target_kind == "joints" and self._target_joints:
            return list(self._target_joints)
        return [j["pos"] for j in self.last_feedback["joints"]]

    def plan_step_pose(self, dlin: list[float], dang: list[float], frame: str = "base") -> list[float]:
        cur = self.step_base_pose()
        R = rot_from_euler(*cur[3:])
        d = matvec(R, dlin) if frame == "tool" else list(dlin)
        Rd = rot_from_euler(*dang)
        Rn = matmul(R, Rd) if frame == "tool" else matmul(Rd, R)
        return [cur[0] + d[0], cur[1] + d[1], cur[2] + d[2], *euler_from_rot(Rn)]

    def plan_step_joint(self, joint: int, delta: float) -> list[float]:
        q = self.step_base_joints()
        q[joint] = q[joint] + delta
        return q
