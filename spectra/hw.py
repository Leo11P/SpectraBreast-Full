"""Hardware check of the robot cell: network, Fairino robot, GC1020C / RealSense.

    python -m spectra.hw                  # human-readable report
    python -m spectra.hw --json           # one JSON line at the end (used by the TUI)
    python -m spectra.hw snapshot OUT.png # one camera frame
    python -m spectra.hw jog [--joint N]  # small, slow joint move (2 deg and back, J6 default)
    python -m spectra.hw robot status     # enable / mode / drag / errors / tool / pose
    python -m spectra.hw serve            # persistent IK jog server, stdin/stdout
    python -m spectra.hw agent            # robot agent of the TUI: status stream + commands
    python -m spectra.hw robot ACTION     # enable | disable | auto | manual | drag-on |
                                          # drag-off | reset | stop | speed N |
                                          # jog FRAME AXIS DIR STEP [VEL]

Everything reads `acquisition` from configs/default.yaml (robot IP, camera).
Read-only except `jog` and the `robot` actions. The Fairino SDK prints a lot and starts threads, so
the TUI runs this module as a subprocess and parses the last JSON line.
"""
from __future__ import annotations

import errno
import json
import math
import os
import socket
import sys
import time
from pathlib import Path

import yaml

REPO = Path(__file__).resolve().parent.parent
ACQ_DIR = REPO / "spectra" / "acquisition"
DEFAULT_CFG = REPO / "configs" / "default.yaml"

LAN_HINT = ("macOS refused the connection (EHOSTUNREACH) although the network is up: give "
            "the terminal app Local Network access (System Settings > Privacy & Security > "
            "Local Network) and restart it (for herdr: `herdr server stop`, then start it again "
            "from that terminal).")


def load_acq(cfg_path=DEFAULT_CFG) -> dict:
    with open(cfg_path, "r", encoding="utf-8") as f:
        return (yaml.safe_load(f) or {}).get("acquisition") or {}


def _acq_import():
    if str(ACQ_DIR) not in sys.path:
        sys.path.insert(0, str(ACQ_DIR))
    if str(ACQ_DIR / "fairino") not in sys.path:
        sys.path.insert(0, str(ACQ_DIR / "fairino"))


def tcp_probe(ip: str, port: int, timeout=1.5) -> tuple[bool, str]:
    s = socket.socket()
    s.settimeout(timeout)
    try:
        rc = s.connect_ex((ip, port))
    except OSError as e:
        rc = e.errno
    finally:
        s.close()
    if rc == 0:
        return True, "open"
    if rc == errno.EHOSTUNREACH:
        from .oscompat import MACOS, no_route_hint
        return False, "no route to host — " + (LAN_HINT if MACOS else no_route_hint())
    if rc in (errno.EAGAIN, errno.ETIMEDOUT, errno.EWOULDBLOCK):
        return False, "no answer (device off, booting or cable unplugged)"
    if rc == errno.ECONNREFUSED:
        return False, "connection refused (controller still booting?)"
    return False, os.strerror(rc) if isinstance(rc, int) else str(rc)


_IFCONFIG: tuple[float, dict] = (0.0, {})   # (time, {addr: iface name}); TUI resets it


def local_iface_for(ip: str) -> tuple[str | None, str | None]:
    """(interface, local address on the same /24) or (None, None). The address
    comes from the OS routing table (macOS / Linux / Windows alike); the
    interface name is only for messages and is cached (slow on Windows)."""
    global _IFCONFIG
    from .oscompat import iface_of_addr, local_addr_for
    addr = local_addr_for(ip)
    if not addr:
        return None, None
    t, names = _IFCONFIG
    if time.time() - t > 30.0:
        t, names = time.time(), {}
    if addr not in names:
        names[addr] = iface_of_addr(addr) or "adapter"
    _IFCONFIG = (t, names)
    return names[addr], addr


# --------------------------------------------------------------------- checks
def check_network(acq: dict) -> dict:
    rip = (acq.get("robot") or {}).get("ip", "192.168.58.2")
    cam_ip = ((acq.get("camera") or {}).get("gc1020c") or {}).get("id") or "192.168.1.121"
    res = {}
    from .oscompat import net_fix_hint
    for name, ip, fix in (("robot", rip, net_fix_hint()), ("camera", cam_ip, net_fix_hint())):
        iface, addr = local_iface_for(ip)
        res[name] = {"ip": ip, "iface": iface, "local": addr, "ok": bool(addr),
                     "msg": f"{addr} on {iface}" if addr else f"no local address on {ip}/24 — {fix}"}
    return res


def check_robot(acq: dict) -> dict:
    ip = (acq.get("robot") or {}).get("ip", "192.168.58.2")
    ok, why = tcp_probe(ip, 20003)
    if not ok:
        return {"ok": False, "ip": ip, "msg": f"port 20003: {why}"}
    _acq_import()
    import Robot  # Fairino SDK
    t0 = time.time()
    from . import robot_link
    rpc = robot_link.connect(ip, need_state=False)
    try:
        sdk = rpc.GetSDKVersion()
        safety = rpc.GetSafetyCode()
        t1 = time.time()
        while robot_link.state_age(rpc) > 0.5 and time.time() - t1 < 2.5:
            time.sleep(0.02)
        state_live = robot_link.state_age(rpc) <= 0.5
        st = rpc.robot_state_pkg            # state stream: readable even with a fault latched
        main, sub = int(st.main_code), int(st.sub_code)
        joints = [float(v) for v in st.jt_cur_pos][:6]
        tcp = [float(v) for v in st.tl_cur_pos][:6]
        e1 = 0 if main == 0 else main
    finally:
        try:
            rpc.CloseRPC()
        except Exception:
            pass
    versions = sdk[1] if isinstance(sdk, (list, tuple)) and len(sdk) > 1 else sdk
    web, _ = tcp_probe(ip, 80)
    fault = f", CONTROLLER ERROR {main}/{sub} (Reset err in the Robot tab)" if main else ""
    if not state_live:
        joints, tcp = [], []
    return {"ok": e1 == 0 and safety == 0 and state_live, "ip": ip, "versions": versions,
            "state": "live" if state_live else "NONE (another client holds port 20005?)",
            "error": [main, sub],
            "joints": [round(float(j), 2) for j in joints],
            "tcp": [round(float(v), 1) for v in tcp], "safety": safety,
            "web_ui": f"http://{ip}" if web else None,
            "msg": f"connected in {time.time() - t0:.1f}s, safety code {safety}{fault}"
                   + ("" if state_live else ", NO STATE STREAM")}


def check_camera(acq: dict, snapshot: str | None = None) -> dict:
    _acq_import()
    import cameras
    cfg = cameras.resolve_camera_cfg(acq.get("camera"))
    info = {"type": cfg["type"]}
    if cfg["type"] == "gc1020c":
        info["driver"] = cameras.gc1020c_driver(cfg)
    cfg = dict(cfg, reconnect_timeout_s=0)        # a check must not wait 10 min
    try:
        cam = cameras.open_camera(cfg, depth=False)
    except SystemExit as e:
        return dict(info, ok=False, msg=str(e))
    try:
        t0, n = time.time(), 0
        while time.time() - t0 < 2.0:
            if cam.latest() is not None:
                n += 1
        img = cam.grab(1)
        info.update(ok=img is not None, fps=round(n / 2.0, 1), size=[cam.w, cam.h],
                    incomplete=int(getattr(cam, "_n_bad", 0)),
                    mean_bgr=[round(float(v), 1) for v in img.mean(axis=(0, 1))] if img is not None else None)
        if snapshot and img is not None:
            import cv2
            cv2.imwrite(snapshot, img)
            info["snapshot"] = snapshot
        info["msg"] = f"{info['fps']} fps, {info['incomplete']} incomplete frames"
    finally:
        cam.stop()
    return info


def jog(acq: dict, deg: float = 2.0, vel: float = 5.0, joint: int = 6) -> dict:
    """Moves one joint (1-6) by deg and back, at vel %, AWAY from its nearer
    limit (parked at +175° a +2° move is refused). Both moves go through
    CartesianJog.movej: the swept path is checked against the URDF collision
    model (camera box included) before anything moves. The arm must be clear."""
    if not 1 <= int(joint) <= 6:
        raise ValueError("joint must be 1-6")
    k = int(joint) - 1
    rpc = _rpc(acq)
    try:
        rpc.Mode(0)                           # SDK motions need auto (as RobotIO did)
        time.sleep(0.3)
        cj = CartesianJog(rpc, acq)
        q0 = cj.joints()
        lo, hi = JOINT_LIMITS_DEG[k]
        d = abs(deg) if hi - q0[k] >= q0[k] - lo else -abs(deg)
        q1 = list(q0)
        q1[k] += d
        T0 = cj.flange_T()
        r1 = cj.movej(q1, vel)
        qa = cj.joints()
        sweep = float(cj.np.linalg.norm(cj.flange_T()[:3, 3] - T0[:3, 3]))
        r2 = cj.movej(q0, vel) if r1["ok"] or abs(qa[k] - q0[k]) > 0.05 else \
            {"ok": False, "msg": "not needed (did not move)"}
        qb = cj.joints()
    finally:
        rpc.CloseRPC()
    J = f"J{k + 1}"
    ok = r1["ok"] and r2["ok"] and abs(qa[k] - q1[k]) < 0.2 and abs(qb[k] - q0[k]) < 0.2
    msg = (f"{J} {q0[k]:.2f} -> {qa[k]:.2f} -> {qb[k]:.2f} deg, flange swept {sweep:.1f} mm"
           if ok else f"{J} {q0[k]:.2f} -> {qa[k]:.2f} -> {qb[k]:.2f} deg: "
           f"out: {r1['msg']}; back: {r2['msg']}" + near_limit_note(q0))
    return {"ok": ok, "joint": k + 1, "deg": [round(q0[k], 2), round(qa[k], 2), round(qb[k], 2)],
            "sweep_mm": round(sweep, 1), "msg": msg}


# FR5 joint limits (deg), from fairino5_v6.urdf
JOINT_LIMITS_DEG = ((-175.0, 175.0), (-265.0, 85.0), (-162.0, 162.0),
                    (-265.0, 85.0), (-175.0, 175.0), (-175.0, 175.0))


def near_limit_note(q, margin: float = 5.0) -> str:
    """'' or ' — J6 at 174.9° (limit +175°): ...' for joints within margin of a limit."""
    hits = []
    for i, (v, (lo, hi)) in enumerate(zip(q, JOINT_LIMITS_DEG)):
        if v > hi - margin:
            hits.append(f"J{i + 1} at {v:.1f}° (limit +{hi:g}°)")
        elif v < lo + margin:
            hits.append(f"J{i + 1} at {v:.1f}° (limit {lo:g}°)")
    if not hits:
        return ""
    return (" — " + ", ".join(hits) + ": moves that need it further are refused; "
            "turn it back toward 0 (joint jog / drag)")


def motion_block(rpc) -> str:
    """Why the controller would refuse a motion now ('' = none)."""
    p = rpc.robot_state_pkg
    try:
        e, drag = rpc.IsInDragTeach()
    except Exception:
        e, drag = -1, 0
    if (e == 0 and drag) or int(p.robot_state) == 4:
        return "drag mode is ON: turn it off first (Drag off)"
    if int(p.EmergencyStop):
        return "E-STOP pressed"
    if not int(p.rbtEnableState):
        return "robot disabled: Enable it first"
    if int(p.main_code):
        return f"controller error {int(p.main_code)}/{int(p.sub_code)}: Reset err first"
    return ""


# ------------------------------------------------------------ robot control
ROBOT_STATE = {1: "stopped", 2: "running", 3: "paused", 4: "drag"}
JOG_FRAME = {"joint": 0, "base": 2, "tool": 4, "wobj": 8}


def _rpc(acq: dict, need_state: bool = True):
    """Robot connection with a LIVE state stream (own, or shared by the process
    that holds it: the controller serves it to one client only — see
    spectra/robot_link.py). need_state=False only for STOP / plain commands."""
    ip = (acq.get("robot") or {}).get("ip", "192.168.58.2")
    ok, why = tcp_probe(ip, 20003)
    if not ok:
        raise SystemExit(f"robot {ip} port 20003: {why}")
    _acq_import()
    from . import robot_link
    try:
        return robot_link.connect(ip, need_state=need_state)
    except robot_link.NoRobotState as e:
        raise SystemExit(str(e)) from None


def _status(rpc) -> dict:
    p = rpc.robot_state_pkg
    e, drag = rpc.IsInDragTeach()
    return {"enabled": bool(p.rbtEnableState), "mode": "manual" if p.robot_mode == 1 else "auto",
            "state": ROBOT_STATE.get(p.robot_state, str(p.robot_state)),
            "drag": bool(drag) if e == 0 else None,
            "estop": bool(p.EmergencyStop), "collision": bool(p.collisionState),
            "error": [int(p.main_code), int(p.sub_code)], "safety": rpc.GetSafetyCode(),
            "tool": int(p.tool), "wobj": int(p.user),
            "joints": [round(float(v), 2) for v in p.jt_cur_pos],
            "tcp": [round(float(v), 1) for v in p.tl_cur_pos],
            # global speed override of the CURRENT mode (state stream, %)
            # the state stream gives the global speed as a FRACTION (0.2 = 20 %)
            "speed": _num(_pct(getattr(p, "speedScaleManual" if p.robot_mode == 1
                                       else "speedScaleAuto", None))),
            "tcp_speed": _num((getattr(p, "actual_TCP_CmpSpeed", None) or [None])[0])}


def _pct(v):
    try:
        return float(v) * 100.0
    except (TypeError, ValueError):
        return None


def _num(v, nd=1):
    try:
        return None if v is None else round(float(v), nd)
    except (TypeError, ValueError):
        return None


ROBOT_ACTIONS = ("status", "enable", "disable", "auto", "manual", "drag-on", "drag-off",
                 "reset", "stop", "speed", "jog")


def _do_action(rpc, action: str, args: list[str]) -> list:
    """Runs one robot action on an open RPC; returns the SDK return codes."""
    codes = []
    if action == "status":
        pass
    elif action in ("enable", "disable"):
        codes.append(rpc.RobotEnable(1 if action == "enable" else 0))
    elif action in ("auto", "manual"):
        codes.append(rpc.Mode(0 if action == "auto" else 1))
    elif action == "drag-on":               # drag teach needs manual mode + enabled
        codes += [rpc.Mode(1), rpc.RobotEnable(1)]
        time.sleep(0.5)
        codes.append(rpc.DragTeachSwitch(1))
    elif action == "drag-off":              # drag-on left it in manual: SDK moves need auto
        codes.append(rpc.DragTeachSwitch(0))
        time.sleep(0.3)
        codes.append(rpc.Mode(0))
    elif action == "reset":
        codes.append(rpc.ResetAllError())
    elif action == "stop":
        codes += [rpc.StopMotion(), rpc.ImmStopJOG()]
    elif action == "speed":
        v = int(float(args[0]))
        if not 1 <= v <= 100:
            raise ValueError("speed must be 1-100 %")
        codes.append(rpc.SetSpeed(v))
    elif action == "jog":
        frame, axis, direction, step = args[0], int(args[1]), args[2], float(args[3])
        vel = float(args[4]) if len(args) > 4 else 10.0
        if not 0 < vel <= MAX_JOG_VEL:
            raise ValueError(f"jog speed must be (0, {MAX_JOG_VEL:g}] %")
        ref = JOG_FRAME[frame]
        codes.append(rpc.StartJOG(ref, axis, 1 if direction in ("+", "1", "pos") else 0,
                                  step, vel=vel))
        t0 = time.time()
        time.sleep(0.3)
        while time.time() - t0 < 15 and rpc.robot_state_pkg.robot_state == 2:
            time.sleep(0.05)
    else:
        raise ValueError(f"unknown robot action {action!r}")
    return [c[0] if isinstance(c, (list, tuple)) else c for c in codes]


def robot_cmd(acq: dict, action: str, args: list[str]) -> dict:
    """One robot action (see the module docstring), then the fresh status."""
    rpc = _rpc(acq)
    try:
        try:
            codes = _do_action(rpc, action, args)
        except ValueError as e:
            raise SystemExit(str(e))
        time.sleep(0.8)                  # the CNDE state lags the command a little
        st = _status(rpc)
    finally:
        try:
            rpc.CloseRPC()
        except Exception:
            pass
    ok = all(c == 0 for c in codes)
    return dict(st, ok=ok, action=action, codes=codes,
                msg=f"{action} {' '.join(args)}: " + ("ok" if ok else f"error codes {codes}"))


# --------------------------------------------------------- live connectivity
# green  = the device answers
# yellow = network path OK but the device is silent (off, booting, cable)
# red    = no network path (adapter unplugged, net_up not run, or the macOS
#          Local Network permission missing)
def ping_robot(ip: str, timeout=0.8) -> tuple[str, str]:
    if not local_iface_for(ip)[1]:
        from .oscompat import net_fix_hint
        return "red", f"no address on its subnet: {net_fix_hint()}"
    s = socket.socket()
    s.settimeout(timeout)
    try:
        rc = s.connect_ex((ip, 20003))
    except OSError as e:
        rc = e.errno
    finally:
        s.close()
    if rc == 0:
        return "green", "answering"
    if rc == errno.EHOSTUNREACH:
        from .oscompat import no_route_hint
        return "red", no_route_hint()
    return "yellow", "not answering (off / booting / cable)"


def ping_camera(ip: str, timeout=0.6) -> tuple[str, str]:
    """GigE Vision READREG (reads are allowed while another app streams)."""
    import struct
    if not local_iface_for(ip)[1]:
        from .oscompat import net_fix_hint
        return "red", f"no address on its subnet: {net_fix_hint()}"
    s = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    s.settimeout(timeout)
    try:
        s.sendto(struct.pack(">BBHHHI", 0x42, 0x01, 0x0080, 4, 0x4242, 0x0934), (ip, 3956))
        data, _ = s.recvfrom(64)
        return ("green", "answering") if len(data) >= 8 else ("yellow", "bad reply")
    except socket.timeout:
        return "yellow", "not answering (off / cable)"
    except OSError as e:
        if e.errno == errno.EHOSTUNREACH:
            from .oscompat import no_route_hint
            return "red", no_route_hint()
        return "yellow", os.strerror(e.errno) if e.errno else str(e)
    finally:
        s.close()


def device_ips(acq: dict) -> tuple[str, str]:
    rip = (acq.get("robot") or {}).get("ip", "192.168.58.2")
    cid = ((acq.get("camera") or {}).get("gc1020c") or {}).get("id")
    cip = cid if cid and cid.count(".") == 3 else "192.168.1.121"
    return rip, cip


# ------------------------------------------------------- IK jog server (TUI)
# One persistent robot connection: one command per stdin line, one __JSON__
# line per answer. Commands:
#   move FRAME AXIS SIGN STEP VEL   FRAME base|tool|camera, AXIS x|y|z|rx|ry|rz,
#                                   SIGN + or -, STEP mm or deg, VEL %
#   plan  FRAME AXIS SIGN STEP VEL  same checks as move, but nothing moves
#   status                          pose + robot status
# Every move is planned before it is sent: target pose -> IK nearest to the
# current joints -> joint jump < MAX_JOG_DQ_DEG -> URDF collision check (camera
# box included) -> MoveL. Unsafe targets are refused, nothing moves.
MAX_JOG_STEP = {"mm": 50.0, "deg": 15.0}
MAX_JOG_DQ_DEG = 25.0
MAX_JOG_VEL = 30.0
AXES = ("x", "y", "z", "rx", "ry", "rz")


def _hand_eye_mm(acq: dict):
    _acq_import()
    import cameras
    cam = cameras.resolve_camera_cfg(acq.get("camera"))
    T = cam.get("T_cam2gripper")
    if T is None:
        p = REPO / "DATA" / cameras.calibration_dir_name(cam["type"]) / "output" / "calibration" / "cam2gripper.txt"
        if not p.exists():
            return None
        import numpy as np
        T = np.loadtxt(p)
    import numpy as np
    return np.asarray(T, float)


class CartesianJog:
    """Plans and runs one Cartesian step of the flange / camera on an open RPC:
    target pose -> IK nearest to the current joints -> joint jump check ->
    URDF collision check (camera box included) -> MoveL. Also MoveJ to saved
    joint targets, with the joint-space path collision-checked."""

    def __init__(self, rpc, acq: dict, out=None):
        import numpy as np
        _acq_import()
        import acquire
        import collision_fr5 as col
        from collision_fr5 import FR5CollisionModel
        self.np, self.acquire, self.rpc = np, acquire, rpc
        acquire._EULER = str((acq.get("robot") or {}).get("euler_order") or "ZYX").upper()
        self.tool = int((acq.get("robot") or {}).get("tool", 0))
        self.user = int((acq.get("robot") or {}).get("user", 0))
        self.T_cam = _hand_eye_mm(acq)                     # camera in flange, mm (or None)
        self.motion = acquire.motion_cfg(acq)              # MoveJ smoothing (acquisition.motion)
        if self.T_cam is not None:
            col.T_CAM2GRIPPER_MM = self.T_cam.copy()
        # floor (lowest allowed z of every link and of the end effector, base
        # frame): acquisition.collision.jog_floor_mm (120 mm) for the keyboard
        # steps and the moves to saved poses; controller_floor_mm (just above the
        # surface the cassette lies on) only for the controller's continuous jog,
        # which has to bring the probe tip onto the sample (VelocityJog, vel_session)
        cc = acq.get("collision") or {}
        self.floor_mm = float(cc.get("jog_floor_mm", 120.0))
        self.pad_floor_mm = float(cc.get("controller_floor_mm", self.floor_mm))
        col.MIN_Z_MM = self.floor_mm
        # the shoulder / upper-arm housings are always low (collision_fr5 defaults):
        # the config's floor_per_link_mm adds to them
        if not hasattr(col, "_FLOOR_PER_LINK_DEFAULT"):
            col._FLOOR_PER_LINK_DEFAULT = dict(col.FLOOR_PER_LINK_MM)
        col.FLOOR_PER_LINK_MM = {**col._FLOOR_PER_LINK_DEFAULT,
                                 **{k: float(v) for k, v in (cc.get("floor_per_link_mm") or {}).items()}}
        col.FLOOR_IGNORE_LINKS = {"base_link"}
        self.col = col
        # the mounted end effector (probe, camera body...) in the collision check,
        # as in the acquisition; the probe tip frame only from its calibration
        self.T_tip, ee_note = probe_tip_T(acq), ""
        self.ee_spec, self._T_cadtip = None, False      # cadtip: computed on first use
        try:
            import end_effector as ee
            spec = ee.resolve(acq, (acq.get("camera") or {}).get("type"), str(REPO / "DATA"))
            self.ee_spec = spec
            ee.apply_to_collision_module(col, spec)
        except (Exception, SystemExit) as e:
            ee_note = f" (end effector not in the collision check: {e})"
        self.model = FR5CollisionModel(verbose=False)
        self.warning = ("" if self.T_cam is not None else " (no hand-eye: camera frame = flange)") \
            + ee_note
        # wrist3_link (URDF) -> flange offset, so the collision check puts the
        # camera box where it really is (same as collision_guard.validate)
        try:
            q0 = self.joints()
            e, p = acquire._pair(rpc.GetForwardKin(q0))
            if e == 0:
                Tc = acquire.pose_to_T(p); Tc[:3, 3] /= 1000.0
                self.model.T_flange2tcp = np.linalg.inv(
                    self.model.fk(np.deg2rad(q0))["wrist3_link"]) @ Tc
        except Exception as e:
            self.warning += f" (flange offset not measured: {e}; collision check approximate)"

    def joints(self):
        return [float(v) for v in self.rpc.robot_state_pkg.jt_cur_pos]

    def frame_in_flange(self, frame: str):
        """4x4 (mm) of a jog frame in the flange; None = not available (probe
        without calibration). base: None as well (base axes, flange point)."""
        np = self.np
        if frame == "tool":
            return np.eye(4)
        if frame == "camera":
            return self.T_cam if self.T_cam is not None else np.eye(4)
        if frame == "probe":
            return self.T_tip
        if frame == "cadtip":
            return self.cadtip_T()
        return None

    def cadtip_T(self):
        """4x4 (mm) in the flange of the pivot of the flat face in the conical seat,
        from Probe.stl (NOT measured): the face centre moved back along the axis
        by r*tan(alpha) (calibration.probe, see spectra/calibration/probe.py).
        For jogging DURING the probe tip calibration, before tcp.json exists.
        None without a probe / when the STL tip cannot be computed."""
        if self._T_cadtip is False:
            np = self.np
            T = None
            try:
                import end_effector as ee
                Tm = ee.stl_tip_T_m(self.ee_spec)
                if Tm is not None:
                    T = np.array(Tm, float)
                    T[:3, 3] *= 1000.0
                    pc = _probe_cal_cfg()
                    back = float(pc.get("tip_radius_mm") or 0.0) * math.tan(
                        math.radians(float(pc.get("cone_half_angle_deg") or 45.0)))
                    T[:3, 3] -= back * T[:3, 2]          # +Z: body -> tip
            except (Exception, SystemExit):
                T = None
            self._T_cadtip = T
        return self._T_cadtip

    # queued, blended steps: a held key gives one continuous motion
    _goal = None                              # (T flange mm, q deg, time) of the last MoveL sent
    _stopped = False                          # set by STOP (other thread): forget _goal

    def stopped(self) -> None:
        self._stopped = True
    MAX_QUEUE = 2                             # steps ahead: release the key -> stops within ~1

    def moving(self) -> bool:
        p = self.rpc.robot_state_pkg
        return int(p.robot_state) == 2 or int(p.mc_queue_len) > 0

    def _to_goal(self):
        """(mm, deg) from the actual flange pose to the last target sent."""
        np = self.np
        T, Tg = self.flange_T(), self._goal[0]
        dp = float(np.linalg.norm(T[:3, 3] - Tg[:3, 3]))
        c = (np.trace(T[:3, :3].T @ Tg[:3, :3]) - 1.0) / 2.0
        return dp, float(np.degrees(np.arccos(np.clip(c, -1.0, 1.0))))

    def en_route(self) -> bool:
        """A step sent and not reached yet. Right after a queued MoveL the
        controller does not report "moving" yet: going by the state alone, the
        next step would start from the old pose and a step would be lost."""
        if self._goal is None:
            return False
        if self.moving():
            return True
        dp, dr = self._to_goal()
        if dp < 0.3 and dr < 0.2:
            return False                      # reached
        return time.time() - self._goal[2] < 1.0   # just sent; else stopped (STOP)

    def wait_still(self, timeout: float = 30.0) -> bool:
        t0 = time.time()
        time.sleep(0.1)
        while time.time() - t0 < timeout:
            if not self.en_route() and not self.moving():
                return True
            time.sleep(0.02)
        return False

    def flange_T(self):
        e, p = self.acquire._pair(self.rpc.GetActualToolFlangePose(0))
        if e != 0:
            raise RuntimeError(f"flange pose unavailable (code {e})")
        return self.acquire.pose_to_T(p)

    def _refused(self, q) -> str:
        chk = self.model.check_config(list(q))
        if chk.get("is_safe", False):
            return ""
        from collision_fr5 import format_report
        return "refused: " + format_report(chk).replace("\n", " ")

    def step(self, verb: str, frame: str, axis: str, sign: str, step: float,
             vel: float) -> dict:
        """verb move|plan. Returns {ok, msg, ...}; nothing moves when not ok."""
        np, acquire = self.np, self.acquire
        k = AXES.index(axis)
        unit = "mm" if k < 3 else "deg"
        if not (0 < step <= MAX_JOG_STEP[unit]) or not (0 < vel <= MAX_JOG_VEL):
            return {"ok": False, "msg": f"step must be (0, {MAX_JOG_STEP[unit]:g}] {unit}, "
                                        f"speed (0, {MAX_JOG_VEL:g}] %"}
        if self._stopped:                      # STOP since the last step: start afresh
            self._stopped, self._goal = False, None
        if verb == "move":
            why = motion_block(self.rpc)
            if why:
                return {"ok": False, "msg": why}
        d = step if sign == "+" else -step
        D = np.eye(4)
        if k < 3:
            D[k, 3] = d
        else:
            D[:3, :3] = acquire._euler_to_R(*(d if i == k - 3 else 0.0 for i in range(3)), "ZYX")
        chained = verb == "move" and self.en_route()
        if chained:                            # still moving: continue from the last target
            dp, dr = self._to_goal()
            ahead = dp / step if k < 3 else dr / step       # steps not travelled yet
            if (int(self.rpc.robot_state_pkg.mc_queue_len) >= self.MAX_QUEUE
                    or ahead > self.MAX_QUEUE + 0.5):
                return {"ok": False, "busy": True, "msg": "queue full (still moving)"}
            T, q_ref = self._goal[0].copy(), list(self._goal[1])
        else:
            T, q_ref = self.flange_T(), None
        if frame == "base":                    # base axes, about the flange point
            Tn = T.copy()
            Tn[:3, 3] += D[:3, 3]
            Tn[:3, :3] = D[:3, :3] @ T[:3, :3]
        elif frame == "tool":
            Tn = T @ D
        elif frame.startswith("base@"):        # base axes, about the pivot (probe tip...)
            pivot = frame[5:]
            Tc = self.frame_in_flange(pivot) if pivot in PIVOTS else None
            if Tc is None:
                return {"ok": False, "msg": PROBE_MISSING if pivot == "probe" else
                        CADTIP_MISSING if pivot == "cadtip" else f"unknown frame {frame!r}"}
            p = (T @ Tc)[:3, 3]
            R = D[:3, :3]
            Tn = T.copy()
            Tn[:3, :3] = R @ T[:3, :3]
            Tn[:3, 3] = p + R @ (T[:3, 3] - p) + D[:3, 3]
        elif frame in ("camera", "probe", "cadtip"):   # axes of that frame, about its origin
            Tc = self.frame_in_flange(frame)
            if Tc is None:
                return {"ok": False, "msg": PROBE_MISSING if frame == "probe" else CADTIP_MISSING}
            Tn = T @ Tc @ D @ np.linalg.inv(Tc)
        else:
            return {"ok": False, "msg": f"unknown frame {frame!r}"}
        target = acquire.T_to_pose(Tn)
        q_now = q_ref if q_ref is not None else self.joints()
        e, q = acquire._pair(self.rpc.GetInverseKinRef(0, [float(v) for v in target], q_now))
        if e != 0 or q is None:
            return {"ok": False, "msg": f"unreachable (IK code {e})"
                    + near_limit_note(q_now)}
        dq = float(np.max(np.abs(np.subtract(q, q_now))))
        if dq > MAX_JOG_DQ_DEG:
            return {"ok": False, "msg": f"refused: joint jump {dq:.0f} deg "
                                        "(singularity / posture flip)"}
        why = self._refused(q)
        if why:
            return {"ok": False, "msg": why}
        if verb == "plan":
            return {"ok": True, "msg": f"plan ok, max dq {dq:.2f} deg",
                    "target": [round(v, 3) for v in target], "q": [round(v, 3) for v in q],
                    "flange_now": [round(v, 3) for v in acquire.T_to_pose(T)], "dq": dq}
        # the CHECKED joint solution goes with the pose (else the SDK re-solves the IK
        # and may pick another branch); a blend radius makes it non-blocking, so the
        # next step joins this one without stopping
        blend = min(step * 0.5, 5.0) if unit == "mm" else 2.0
        rc = self.rpc.MoveL([float(v) for v in target], self.tool, self.user,
                            joint_pos=[float(v) for v in q], vel=vel, blendR=blend)
        rc = rc[0] if isinstance(rc, (list, tuple)) else rc
        if rc == 0:
            self._goal = (Tn.copy(), [float(v) for v in q], time.time())
        else:
            self._goal = None
        return {"ok": rc == 0, "chained": chained,
                "msg": f"{frame} {axis}{sign}{step:g}{unit}"
                       + ("" if rc == 0 else f": MoveL code {rc}" + self._mode_hint())}

    def _mode_hint(self) -> str:
        """Program motions are refused in manual mode (drag-on switches to it)."""
        try:
            return "" if int(self.rpc.robot_state_pkg.robot_mode) == 0 else \
                " (robot not in Auto mode: press Auto, or Drag off)"
        except Exception:
            return ""

    def movej(self, q, vel: float, plan_only: bool = False, motion: dict | None = None) -> dict:
        """MoveJ to joint target q (deg), path sampled and collision-checked.
        motion: smoothing (acquire.motion_cfg keys) for this move; default the
        config's acquisition.motion, the same profile as the acquisition."""
        np = self.np
        m = self.acquire.motion_cfg({"motion": {**self.motion, **(motion or {})}})
        if len(q) != 6 or not (0 < vel <= MAX_JOG_VEL):
            return {"ok": False, "msg": f"movej needs 6 joints and speed (0, {MAX_JOG_VEL:g}] %"}
        if self.moving():
            return {"ok": False, "msg": "the arm is still moving: wait for it to stop"}
        self._goal = None
        q0 = np.array(self.joints())
        q1 = np.array(q, float)
        for t in np.linspace(0.0, 1.0, 13)[1:]:
            why = self._refused(q0 + t * (q1 - q0))
            if why:
                return {"ok": False, "msg": f"path {t:.0%}: {why}"}
        dq = float(np.max(np.abs(q1 - q0)))
        if plan_only:
            return {"ok": True, "msg": f"movej plan ok, max dq {dq:.1f} deg", "dq": dq}
        why = motion_block(self.rpc)
        if why:
            return {"ok": False, "msg": f"movej: {why}"}
        smooth = self.acquire.smoothing_on(self.rpc, m, waypoints=False)
        try:
            rc = self.rpc.MoveJ([float(v) for v in q1], self.tool, self.user, vel=vel)
            rc = rc[0] if isinstance(rc, (list, tuple)) else rc
            if rc != 0:
                return {"ok": False, "msg": f"movej max dq {dq:.1f} deg: MoveJ code {rc}"
                        + self._mode_hint()}
            self.wait_still(60.0)
        finally:
            self.acquire.smoothing_off(self.rpc, m)
        miss = float(np.max(np.abs(np.array(self.joints()) - q1)))
        return {"ok": miss < 0.2, "miss_deg": round(miss, 3), "smoothing": smooth,
                "msg": f"movej max dq {dq:.1f} deg, arrived within {miss:.2f} deg"
                + ("" if miss < 0.2 else " — NOT at the target") + f" · {smooth}"}


#: jog frames with their own origin; "base@<one of these>" = base axes, rotations
#: about that origin (the TUI's view frames: left / front / right / top)
PIVOTS = ("tool", "camera", "probe", "cadtip")
#: allowed range of the jog floors set live (verb floor), base z, mm
FLOOR_RANGE_MM = (-50.0, 800.0)
PROBE_MISSING = ("no probe tip calibration (DATA/probe_calibration/output/tcp.json): "
                 "run `spectra calibrate` (probe tip) first")
CADTIP_MISSING = ("no CAD probe tip: the mount (acquisition.end_effector) has no probe, "
                  "or Probe.stl could not be read")


def _probe_cal_cfg(cfg_path=DEFAULT_CFG) -> dict:
    """calibration.probe of the config (tip radius, seat half-angle)."""
    try:
        with open(cfg_path, "r", encoding="utf-8") as f:
            return ((yaml.safe_load(f) or {}).get("calibration") or {}).get("probe") or {}
    except Exception:
        return {}


def probe_tip_T(acq: dict):
    """4x4 (mm) of the CALIBRATED probe tip in the flange (tcp.json), or None.
    The CAD estimate is not used to jog about: the tip must be measured."""
    _acq_import()
    import numpy as np
    import end_effector as ee
    cal = ee.calibrated_tip(str(REPO / "DATA"))
    if cal is None:
        return None
    T = np.eye(4)
    T[:3, 3] = cal[0]
    if cal[1] is not None:
        T[:3, :3] = cal[1]
    return T


# ------------------------------------------------- velocity jog (controller)
# A held stick moves the arm CONTINUOUSLY: Cartesian velocity -> joint rates
# (damped least squares on the URDF Jacobian of the flange) integrated every
# VJ_PERIOD and streamed with ServoJ, like the acquisition's servo transfers.
# Every cycle the pose VJ_LOOKAHEAD_S ahead along the current motion is
# collision-checked (URDF + end effector + floor + joint limits): unsafe -> the
# arm holds where it is. The TUI re-sends the command every ~0.1 s while the
# stick is held; nothing new for VJ_DEADMAN_S -> it ramps down and stops.
VJ_PERIOD = 0.016
VJ_MAX_LIN = 60.0          # mm/s
VJ_MAX_ANG = 30.0          # deg/s
VJ_ACC_LIN = 150.0         # mm/s² (start / stop ramps)
VJ_ACC_ANG = 90.0          # deg/s²
VJ_MAX_QD = 40.0           # deg/s, any joint
VJ_LOOKAHEAD_S = 0.4
VJ_DEADMAN_S = 0.35
VJ_IDLE_END_S = 0.25       # stopped this long with nothing held -> servo mode ends
VJ_TRACK_TOL = 3.0         # deg: commanded vs actual joints
VJ_EPS = 1e-4
VJ_PIVOT_GAIN = 5.0         # 1/s: a rotation's pivot is held where it began
VJ_SING, VJ_DAMP = 0.3, 0.3  # damped least squares: from σ_min < VJ_SING, up to λ = VJ_DAMP


class VelocityJog:
    """One continuous jog session (ServoMoveStart ... ServoMoveEnd) on the
    agent's main RPC. Driven by `update()` / `tick()` from the agent loop."""

    def __init__(self, cj: CartesianJog):
        import numpy as np
        self.np, self.cj, self.rpc, self.model = np, cj, cj.rpc, cj.model
        self.q = np.array(cj.joints(), float)          # commanded joints, deg
        self.v = np.zeros(6)                           # flange twist: mm/s, deg/s (base)
        self.target = None                             # (frame, axis, sign, speed)
        self.t_cmd = 0.0
        self.latched = ""                              # refused: wait for a release
        self.t_still = None
        self.anchor = None                             # ((frame, axis), pivot mm): rotations

    # -- kinematics (URDF, metres inside) ---------------------------------
    def flange_T(self, q_deg):
        np = self.np
        T = self.model.fk(np.deg2rad(q_deg))["wrist3_link"] @ self.model.T_flange2tcp
        return T

    def jacobian(self, q_deg):
        """6x6: d[p (mm), w (deg)] / dq (deg) of the flange, base frame."""
        np = self.np
        h = 1e-3                                           # deg
        T0 = self.flange_T(q_deg)
        J = np.zeros((6, 6))
        for i in range(6):
            dq = np.array(q_deg, float)
            dq[i] += h
            T1 = self.flange_T(dq)
            J[:3, i] = (T1[:3, 3] - T0[:3, 3]) * 1000.0 / h
            dR = T1[:3, :3] @ T0[:3, :3].T
            w = np.array([dR[2, 1] - dR[1, 2], dR[0, 2] - dR[2, 0], dR[1, 0] - dR[0, 1]]) / 2.0
            J[3:, i] = np.degrees(w) / h
        return J, T0

    def desired_twist(self, T0):
        """Flange twist (mm/s, deg/s, base) for the held target at flange pose T0 (m)."""
        np = self.np
        out = np.zeros(6)
        if self.target is None or self.latched:
            return out
        frame, axis, sign, speed = self.target
        k = AXES.index(axis)
        s = 1.0 if sign == "+" else -1.0
        if frame == "base":                   # base axes, about the flange point
            u, p_F = np.eye(3)[k % 3], T0[:3, 3]
        else:
            Tf = self.cj.frame_in_flange(frame.partition("@")[2] or frame)
            TF = T0.copy()
            TF[:3, 3] *= 1000.0                         # mm
            TF = TF @ Tf
            u, p_F = TF[:3, k % 3], TF[:3, 3] / 1000.0
            if frame.startswith("base@"):               # base axes, about the pivot
                u = np.eye(3)[k % 3]
        if k < 3:
            self.anchor = None
            out[:3] = u * s * min(speed, VJ_MAX_LIN)
        else:
            # the pivot (probe tip, camera centre, flange) stays where the rotation
            # began: integration drift is pulled back (VJ_PIVOT_GAIN, 1/s)
            key = (frame, axis)
            if self.anchor is None or self.anchor[0] != key:
                self.anchor = (key, p_F * 1000.0)
            w = u * s * min(speed, VJ_MAX_ANG)          # deg/s
            r = (T0[:3, 3] - p_F) * 1000.0              # mm, frame origin -> flange
            v_pivot = (self.anchor[1] - p_F * 1000.0) * VJ_PIVOT_GAIN
            out[:3] = v_pivot + np.cross(np.radians(w), r)   # mm/s
            out[3:] = w
        return out

    # -- commands ------------------------------------------------------------
    def update(self, args) -> str:
        """vel FRAME AXIS SIGN SPEED | vel stop. Returns an error or ''."""
        self.t_cmd = time.time()
        if not args or args[0] in ("stop", "0"):
            self.target, self.latched, self.anchor = None, "", None
            return ""
        if len(args) != 4 or args[1] not in AXES or args[2] not in "+-":
            return "vel FRAME AXIS SIGN SPEED"
        frame = args[0]
        pivot = frame[5:] if frame.startswith("base@") else frame
        if frame != "base" and pivot not in PIVOTS:
            return f"unknown frame {frame!r}"
        if pivot == "probe" and self.cj.T_tip is None:
            return PROBE_MISSING
        if pivot == "cadtip" and self.cj.cadtip_T() is None:
            return CADTIP_MISSING
        self.target = (frame, args[1], args[2], max(0.0, float(args[3])))
        return ""

    # -- one servo cycle -----------------------------------------------------
    def tick(self):
        """Next joint command (deg) and an event message ('' = none), or
        raises RuntimeError to abort the session."""
        np = self.np
        p = self.rpc.robot_state_pkg
        if int(p.main_code):
            raise RuntimeError(f"controller error {int(p.main_code)}/{int(p.sub_code)}")
        if int(p.EmergencyStop):
            raise RuntimeError("E-STOP pressed")
        actual = np.array([float(v) for v in p.jt_cur_pos])
        lag = float(np.max(np.abs(actual - self.q)))
        if lag > VJ_TRACK_TOL:
            raise RuntimeError(f"the arm does not follow ({lag:.1f}° behind)")
        if self.target is not None and time.time() - self.t_cmd > VJ_DEADMAN_S:
            self.target = None                          # TUI silent: ramp down
        J, T0 = self.jacobian(self.q)
        v_des = self.desired_twist(T0)
        # one factor for the whole twist: a rotation about the probe tip needs its
        # linear and angular parts to grow together, or the tip slides on the ramp
        dv = v_des - self.v
        f = 1.0
        for sl, acc in ((slice(0, 3), VJ_ACC_LIN), (slice(3, 6), VJ_ACC_ANG)):
            n = float(np.linalg.norm(dv[sl]))
            if n > acc * VJ_PERIOD:
                f = min(f, acc * VJ_PERIOD / n)
        self.v = self.v + dv * f
        if float(np.max(np.abs(self.v))) < VJ_EPS:
            self.v[:] = 0.0
            return self.q.copy(), ""
        # damped least squares: slows down near singularities instead of flipping
        sig = np.linalg.svd(J, compute_uv=False)
        # σ_min ≈ 0.7-0.8 in normal poses, → 0.005-0.05 at the wrist / elbow singularities
        lam2 = 0.0 if sig[-1] > VJ_SING else (1.0 - (sig[-1] / VJ_SING) ** 2) * VJ_DAMP ** 2
        qd = J.T @ np.linalg.solve(J @ J.T + lam2 * np.eye(6), self.v)     # deg/s
        m = float(np.max(np.abs(qd)))
        if m > VJ_MAX_QD:
            qd *= VJ_MAX_QD / m
            self.v *= VJ_MAX_QD / m
        q_next = self.q + qd * VJ_PERIOD
        look = self.q + qd * max(VJ_LOOKAHEAD_S, float(np.max(np.abs(self.v[:3]))) / VJ_ACC_LIN)
        chk = self.model.check_config(list(look))
        if not chk.get("is_safe", False):
            from collision_fr5 import format_report
            self.v[:] = 0.0
            self.latched = "refused: " + format_report(chk).replace("\n", " ")
            return self.q.copy(), self.latched
        return q_next, ""

    def idle(self) -> bool:
        """Nothing held and stopped long enough -> the session can end."""
        if self.target is not None or float(self.np.max(self.np.abs(self.v))) > 0:
            self.t_still = None
            return False
        self.t_still = self.t_still or time.time()
        return time.time() - self.t_still > VJ_IDLE_END_S


RECORD_MAX_N = 200


def record_states(cj: CartesianJog, n: int = 1, period: float = 0.1,
                  settle_s: float = 3.0) -> dict:
    """N robot states while the arm is still (probe touches, spectra/validation/
    touches.py): joints, controller flange pose (tool 0) and TCP pose, tool /
    user ids. Waits up to ``settle_s`` for a jog to come to rest; refuses if the
    arm is still moving then."""
    acquire, rpc = cj.acquire, cj.rpc
    n = max(1, min(RECORD_MAX_N, int(n)))
    period = max(0.02, min(2.0, float(period)))
    t_end = time.time() + settle_s
    while cj.moving() and time.time() < t_end:
        time.sleep(0.02)
    if cj.moving():
        return {"ok": False, "msg": "the arm is moving: release the controller first"}
    time.sleep(0.15)                          # past the servo filter's last packets
    states, t0 = [], time.time()
    for i in range(n):
        p = rpc.robot_state_pkg
        q = [float(v) for v in p.jt_cur_pos]
        e, fp = acquire._pair(rpc.GetActualToolFlangePose(0))
        if e != 0 or fp is None:
            return {"ok": False, "msg": f"flange pose unavailable (code {e})"}
        e2, tcp = acquire._pair(rpc.GetActualTCPPose(0))
        states.append({"i": i, "t": round(time.time() - t0, 4),
                       "time": time.strftime("%Y-%m-%d %H:%M:%S"),
                       "joints": [round(v, 5) for v in q],
                       "flange_pose": [round(float(v), 5) for v in fp],
                       "tcp_pose": [round(float(v), 5) for v in tcp] if e2 == 0 and tcp else None,
                       "tool": int(p.tool), "user": int(p.user),
                       "robot_state": int(p.robot_state), "moving": bool(cj.moving())})
        if i + 1 < n:
            time.sleep(period)
    spread = max(max(s["joints"][j] for s in states) - min(s["joints"][j] for s in states)
                 for j in range(6))
    return {"ok": True, "states": states, "joints_spread_deg": round(spread, 4),
            "msg": f"recorded {n} robot state(s)"
                   + (f", joints moved {spread:.3f}° meanwhile" if spread > 0.05 else "")}


def serve(acq: dict) -> int:
    """Old IK-only jog server (kept for the CLI): one command per stdin line."""
    def out(d):
        print("__JSON__" + json.dumps(d), flush=True)

    try:
        rpc = _rpc(acq)
    except SystemExit as e:
        out({"ok": False, "msg": str(e), "fatal": True})
        return 1
    cj = CartesianJog(rpc, acq)
    out(dict(_status(rpc), ok=True, msg="jog server ready" + cj.warning))
    for line in sys.stdin:
        parts = line.split()
        if not parts:
            continue
        try:
            if parts[0] == "status":
                out(dict(_status(rpc), ok=True, msg="status"))
                continue
            if parts[0] == "quit":
                break
            if parts[0] not in ("move", "plan") or len(parts) != 6:
                out({"ok": False, "msg": f"bad command: {line.strip()}"})
                continue
            r = cj.step(parts[0], parts[1], parts[2], parts[3], float(parts[4]), float(parts[5]))
            out(dict(_status(rpc), **r))
        except Exception as e:
            out({"ok": False, "msg": f"{type(e).__name__}: {e}"})
    try:
        rpc.CloseRPC()
    except Exception:
        pass
    return 0


# ------------------------------------------------------- robot agent (TUI)
# The TUI keeps ONE of these running: a persistent robot connection that
#   - streams  __JSON__{"type":"status", connected, enabled, mode, speed, ...}
#     every AGENT_STATUS_S (also when the robot is unreachable: connected=false
#     + the reason), reconnecting by itself every AGENT_RETRY_S;
#   - answers  "[ID] VERB ARGS" lines on stdin with
#     __JSON__{"type":"reply","id":ID,"cmd":VERB,"ok":..,"msg":..}
# VERB: status | enable | disable | auto | manual | drag-on | drag-off | reset
#       | stop | speed N | jog FRAME AXIS DIR STEP [VEL]
#       | move|plan FRAME AXIS SIGN STEP VEL      (Cartesian, see CartesianJog)
#       | movej|planj J1..J6 VEL [SMOOTH ACC JERK] (saved poses; smoothing as
#                                                 acquisition.motion if omitted)
#       | quit
# "stop" is executed at once by the stdin thread on its own RPC connection,
# so it works while a move is running in the main thread.
AGENT_STATUS_S = 0.5
AGENT_RETRY_S = 3.0


def agent(acq: dict) -> int:
    import queue
    import threading
    ip = (acq.get("robot") or {}).get("ip", "192.168.58.2")
    lock = threading.Lock()
    cmds: "queue.Queue[tuple[str, list[str]]]" = queue.Queue()
    st = {"rpc": None, "rpc_stop": None, "cj": None, "quit": False, "vel_abort": False,
          "last_status": {}, "floor": None}

    def new_cj(rpc):
        """CartesianJog with the floors set from the TUI (verb floor) if any:
        they outlive a reconnect, until the agent restarts (then the config)."""
        cj = CartesianJog(rpc, acq)
        if st["floor"] is not None:
            cj.floor_mm, cj.pad_floor_mm = st["floor"]
            cj.col.MIN_Z_MM = cj.floor_mm
        return cj

    def out(d):
        line = "__JSON__" + json.dumps(d, default=str)
        with lock:
            sys.stdout.write(line + "\n")
            sys.stdout.flush()

    def reply(cid, cmd, ok, msg, **kw):
        out(dict(kw, type="reply", id=cid, cmd=cmd, ok=bool(ok), msg=msg))

    def stop_now(cid):
        st["vel_abort"] = True                # a velocity jog ends at once
        if st["cj"] is not None:              # the next jog step starts from the real pose
            st["cj"].stopped()
        r = st["rpc_stop"] or st["rpc"]
        if r is None:
            reply(cid, "stop", False, "robot not connected")
            return
        try:
            codes = [c[0] if isinstance(c, (list, tuple)) else c
                     for c in (r.StopMotion(), r.ImmStopJOG())]
            reply(cid, "stop", all(c == 0 for c in codes),
                  "STOP sent" + ("" if all(c == 0 for c in codes) else f" (codes {codes})"))
        except Exception as e:
            reply(cid, "stop", False, f"STOP failed: {e}")

    def reader():
        for line in sys.stdin:
            parts = line.split()
            if not parts:
                continue
            cid = parts.pop(0) if parts[0].isdigit() else ""
            if not parts:
                continue
            if parts[0] == "quit":
                break
            if parts[0] == "stop":
                stop_now(cid)
                continue
            cmds.put((cid, parts))
        st["quit"] = True

    threading.Thread(target=reader, daemon=True, name="stdin").start()

    def close():
        for k in ("rpc", "rpc_stop"):
            r, st[k] = st[k], None
            if r is not None:
                try:
                    r.CloseRPC()
                except Exception:
                    pass
        st["cj"] = None

    def connect():
        if not local_iface_for(ip)[1]:
            from .oscompat import net_fix_hint
            return f"no address on {ip}/24 — {net_fix_hint()}"
        ok, why = tcp_probe(ip, 20003, timeout=1.0)
        if not ok:
            return why
        try:
            st["rpc"] = _rpc(acq)
            try:
                st["rpc_stop"] = _rpc(acq, need_state=False)   # dedicated: STOP never waits
            except BaseException:
                st["rpc_stop"] = None
            return ""
        except BaseException as e:
            close()
            return str(e)

    def light_status(rpc):
        """Status from the state stream only (no RPC call): during a servo stream."""
        p = rpc.robot_state_pkg
        return dict(st["last_status"], type="status", connected=True, ip=ip,
                    state=ROBOT_STATE.get(p.robot_state, str(p.robot_state)),
                    estop=bool(p.EmergencyStop), error=[int(p.main_code), int(p.sub_code)],
                    joints=[round(float(v), 2) for v in p.jt_cur_pos],
                    tcp=[round(float(v), 1) for v in p.tl_cur_pos], jogging=True)

    def vel_session(cid, args):
        """Controller jog: with the controller floor (CartesianJog.pad_floor_mm),
        the strict one again afterwards, however the session ends."""
        if st["cj"] is None:
            st["cj"] = new_cj(st["rpc"])
        cj = st["cj"]
        cj.col.MIN_Z_MM = cj.pad_floor_mm
        try:
            _vel_session(cid, args)
        finally:
            cj.col.MIN_Z_MM = cj.floor_mm

    def _vel_session(cid, args):
        """Continuous jog (VelocityJog) until released / STOP / refused. Runs in
        the main loop; other commands wait (or are refused) meanwhile."""
        rpc = st["rpc"]
        if not args or args[0] in ("stop", "0"):
            reply(cid, "vel", True, "not jogging")
            return
        if st["cj"] is None:
            st["cj"] = new_cj(rpc)
        cj = st["cj"]
        t_wait = time.time() + 1.5                  # right after a jog the controller still
        while cj.moving() and time.time() < t_wait:  # reports motion for a moment
            time.sleep(0.02)
        why = motion_block(rpc) or ("the arm is still moving" if cj.moving() else "")
        if why:
            reply(cid, "vel", False, why)
            return
        vj = VelocityJog(cj)
        err = vj.update(args)
        if err:
            reply(cid, "vel", False, err)
            return
        rc = rpc.ServoMoveStart()
        rc = rc[0] if isinstance(rc, (list, tuple)) else rc
        if rc != 0:
            reply(cid, "vel", False, f"ServoMoveStart code {rc}" + cj._mode_hint())
            return
        st["vel_abort"] = False
        reply(cid, "vel", True, f"continuous jog {' '.join(args[:3])}" + cj.warning)
        end, ok, t_stat = "released", True, 0.0
        deadline = time.perf_counter()
        try:
            while True:
                while not cmds.empty():                  # updates from the TUI
                    c_id, parts = cmds.get_nowait()
                    if parts[0] == "vel":
                        e = vj.update(parts[1:])
                        if c_id:                           # a (re)start while still running:
                            reply(c_id, "vel", not e, e or "continuous jog continues")
                    elif c_id:
                        reply(c_id, parts[0], False, "continuous jog running: release first")
                if st["vel_abort"]:
                    end, ok = "STOP", False
                    break
                if st["quit"]:
                    end = "agent quitting"
                    break
                if vj.idle():
                    break
                q_next, msg = vj.tick()
                if msg:
                    out({"type": "vel", "state": "refused", "msg": msg})
                deadline += VJ_PERIOD
                now = time.perf_counter()
                if deadline > now:
                    time.sleep(deadline - now)
                elif now - deadline > VJ_PERIOD:          # late: resync, no catch-up burst
                    deadline = now
                rc = rpc.ServoJ([float(v) for v in q_next], [0.0, 0.0, 0.0, 0.0], cmdT=VJ_PERIOD)
                rc = rc[0] if isinstance(rc, (list, tuple)) else rc
                if rc != 0:
                    raise RuntimeError(f"ServoJ code {rc}")
                vj.q = vj.np.asarray(q_next, float)
                if time.time() - t_stat > AGENT_STATUS_S:
                    t_stat = time.time()
                    out(light_status(rpc))
        except Exception as e:
            end, ok = f"{e}", False
            try:
                rpc.StopMotion()
            except Exception:
                pass
        finally:
            try:
                rpc.ServoMoveEnd()
            except Exception:
                pass
            cj._goal = None
        out({"type": "vel", "state": "end", "ok": ok, "msg": f"continuous jog ended: {end}"})
        if not ok:
            out({"type": "event", "msg": f"continuous jog stopped: {end}"})

    def run_cmd(cid, parts):
        verb, args = parts[0], parts[1:]
        rpc = st["rpc"]
        if rpc is None:
            if cid:
                reply(cid, verb, False, "robot not connected")
            return
        if verb == "vel":
            if cid:                            # id-less = update of an ended session: dropped
                try:
                    vel_session(cid, args)
                except Exception as e:
                    reply(cid, verb, False, f"{type(e).__name__}: {e}")
            return
        try:
            if verb in ("move", "plan", "movej", "planj"):
                if st["cj"] is None:
                    st["cj"] = new_cj(rpc)
                if verb in ("move", "plan"):
                    if len(args) != 5:
                        raise ValueError("move|plan FRAME AXIS SIGN STEP VEL")
                    r = st["cj"].step(verb, args[0], args[1], args[2], float(args[3]),
                                      float(args[4]))
                else:
                    if len(args) not in (7, 10):
                        raise ValueError("movej|planj J1 J2 J3 J4 J5 J6 VEL "
                                         "[SMOOTH(0|1) ACC_DEG_S2 JERK_DEG_S3]")
                    motion = None
                    if len(args) == 10:
                        motion = {"smooth": args[7] not in ("0", "false", "off"),
                                  "max_acc_deg_s2": float(args[8]),
                                  "max_jerk_deg_s3": float(args[9])}
                    r = st["cj"].movej([float(v) for v in args[:6]], float(args[6]),
                                       plan_only=verb == "planj", motion=motion)
                reply(cid, verb, r.pop("ok"), r.pop("msg") + st["cj"].warning, **r)
            elif verb == "floor":              # floor [STEPS_MM [CONTROLLER_MM]]
                if st["cj"] is None:
                    st["cj"] = new_cj(rpc)
                cj = st["cj"]
                if args:
                    jog = float(args[0])
                    pad = float(args[1]) if len(args) > 1 else cj.pad_floor_mm
                    if not all(FLOOR_RANGE_MM[0] <= v <= FLOOR_RANGE_MM[1] for v in (jog, pad)):
                        raise ValueError(f"floor must be in [{FLOOR_RANGE_MM[0]:g}, "
                                         f"{FLOOR_RANGE_MM[1]:g}] mm")
                    st["floor"] = (jog, pad)
                    cj.floor_mm, cj.pad_floor_mm = jog, pad
                    cj.col.MIN_Z_MM = jog
                reply(cid, verb, True, f"height floor: steps / Go to {cj.floor_mm:g} mm · "
                      f"controller {cj.pad_floor_mm:g} mm", jog_floor_mm=cj.floor_mm,
                      controller_floor_mm=cj.pad_floor_mm)
            elif verb == "record":
                if st["cj"] is None:
                    st["cj"] = new_cj(rpc)
                r = record_states(st["cj"], int(args[0]) if args else 1,
                                  float(args[1]) if len(args) > 1 else 0.1)
                reply(cid, verb, r.pop("ok"), r.pop("msg"), **r)
            elif verb in ROBOT_ACTIONS:
                codes = _do_action(rpc, verb, args)
                ok = all(c == 0 for c in codes)
                reply(cid, verb, ok, f"{verb} {' '.join(args)}".strip() + ": "
                      + ("ok" if ok else f"error codes {codes}"), codes=codes)
            else:
                reply(cid, verb, False, f"unknown command {verb!r}")
        except Exception as e:
            reply(cid, verb, False, f"{type(e).__name__}: {e}")

    last_status, last_probe, why = 0.0, 0.0, "starting"
    while not st["quit"]:
        now = time.time()
        if st["rpc"] is None:
            if now - last_probe >= AGENT_RETRY_S:
                last_probe = now
                why = connect()
                if st["rpc"] is not None:
                    out({"type": "event", "msg": f"robot {ip} connected"})
            if st["rpc"] is None:
                if now - last_status >= AGENT_STATUS_S * 2:
                    last_status = now
                    out({"type": "status", "connected": False, "ip": ip, "msg": why})
                while not cmds.empty():
                    cid, parts = cmds.get_nowait()
                    if cid:
                        reply(cid, parts[0], False, f"robot not connected ({why})")
                time.sleep(0.1)
                continue
        try:
            cid, parts = cmds.get(timeout=0.05)
            run_cmd(cid, parts)
            last_status = 0.0                  # fresh status right after a command
        except queue.Empty:
            pass
        if time.time() - last_status >= AGENT_STATUS_S:
            last_status = time.time()
            try:
                t0 = time.time()
                s_ = _status(st["rpc"])
                s_["probe_frame"] = st["cj"].T_tip is not None if st["cj"] else None
                st["last_status"] = s_
                out(dict(s_, type="status", connected=True, ip=ip,
                         rtt_ms=round((time.time() - t0) * 1000, 1)))
            except Exception as e:
                out({"type": "event", "msg": f"robot connection lost ({e})"})
                close()
                why = f"connection lost: {e}"
                continue
            if time.time() - last_probe >= 2.0:    # cable pulled: the SDK may not notice
                last_probe = time.time()
                if not tcp_probe(ip, 20003, timeout=0.8)[0]:
                    out({"type": "event", "msg": "robot stopped answering"})
                    close()
                    why = "robot stopped answering"
    close()
    return 0


def run_all(acq: dict, snapshot=None) -> dict:
    out = {"network": check_network(acq)}
    for key, fn in (("robot", lambda: check_robot(acq)),
                    ("camera", lambda: check_camera(acq, snapshot))):
        try:
            out[key] = fn()
        except BaseException as e:            # SystemExit from the SDKs included
            out[key] = {"ok": False, "msg": f"{type(e).__name__}: {e}"}
    return out


def _report(res: dict) -> None:
    mark = lambda ok: "\033[32mOK  \033[0m" if ok else "\033[31mFAIL\033[0m"
    for name, r in res["network"].items():
        print(f"{mark(r['ok'])} network/{name:6s} {r['ip']:15s} {r['msg']}")
    r = res["robot"]
    print(f"{mark(r['ok'])} robot          {r.get('msg')}")
    if "joints" in r:
        print(f"       versions {r['versions']}\n       joints   {r['joints']}\n"
              f"       tcp      {r['tcp']}\n       web UI   {r['web_ui']}")
    r = res["camera"]
    print(f"{mark(r['ok'])} camera         {r.get('type')}/{r.get('driver', '-')}: {r.get('msg')}")


def main(argv=None) -> int:
    import argparse
    ap = argparse.ArgumentParser(prog="python -m spectra.hw")
    ap.add_argument("what", nargs="?", default="all",
                    choices=["all", "snapshot", "jog", "robot", "serve", "agent"])
    ap.add_argument("rest", nargs="*", help="snapshot: output PNG; robot: ACTION [ARGS]")
    ap.add_argument("--json", action="store_true")
    ap.add_argument("--config", default=str(DEFAULT_CFG))
    ap.add_argument("--deg", type=float, default=2.0)
    ap.add_argument("--vel", type=float, default=5.0)
    ap.add_argument("--joint", type=int, default=6, help="jog: joint 1-6")
    a = ap.parse_args(argv)
    acq = load_acq(a.config)
    if a.what == "serve":
        return serve(acq)
    if a.what == "agent":
        return agent(acq)
    if a.what == "snapshot":
        res = check_camera(acq, a.rest[0] if a.rest else str(REPO / "gc1020c_snapshot.png"))
    elif a.what == "robot":
        try:
            res = robot_cmd(acq, (a.rest or ["status"])[0], a.rest[1:])
        except SystemExit as e:
            res = {"ok": False, "msg": str(e)}
    elif a.what == "jog":
        res = jog(acq, a.deg, a.vel, a.joint)
    else:
        res = run_all(acq)
    if a.json:
        print("\n__JSON__" + json.dumps(res))
    elif a.what == "all":
        _report(res)
    else:
        print(res.get("msg"), res.get("snapshot", ""))
    if a.what == "all":
        ok = all(r["ok"] for r in res["network"].values()) and res["robot"]["ok"] and res["camera"]["ok"]
    else:
        ok = res.get("ok")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
