"""Self-tests of the cell:  `uv run spectra selftest [IDS] [--group G] [--json]`
(TUI: tab "4 Tests").

Small, repeatable checks to run when something looks wrong, after moving the
cell, or before a long acquisition. Groups:

    offline       no hardware: config, calibration files, URDF, collision
                  model, Rerun, Python deps, Mufasa key, disk
    connectivity  network path and latency to robot and camera
    camera        open, frame rate, frame age, brightness, ArUco in view, snapshot
    robot         read-only: status, FK controller vs URDF, IK plans (no motion)
    motion        MOVE the robot a little (asks; `--yes` from the CLI)
    viz           the live Rerun viewer end to end
    pipeline      dry runs of the pipelines (no motion, nothing written)

`safe` = every group except motion; `all` = everything. A test whose device
is unreachable is SKIPPED with the reason, not failed.

With a Rerun viewer open (the TUI keeps one) or --viz, the run is also recorded
in Rerun: robot, camera frames, latency / motion plots, live checklist
(spectra/selftest_viz.py; --no-viz to skip).

With --json every test prints `__TEST__{"id", "status": "run"}` when it starts
and `__TEST__{"id", "status": pass|fail|skip|error, "msg", "metrics", "s"}`
when it ends (the TUI table reads them); a summary is saved to
DATA/logs/selftest_<date>.json.
"""
from __future__ import annotations

import json
import os
import re
import shutil
import socket
import statistics
import struct
import subprocess
import sys
import time
import traceback
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable

from .oscompat import child_env
from .selftest_viz import VIZ

REPO = Path(__file__).resolve().parent.parent
CFG = REPO / "configs" / "default.yaml"
GROUPS = ("offline", "connectivity", "camera", "robot", "motion", "viz", "pipeline")


class Skip(Exception):
    """The test cannot run here (device unreachable, nothing to check)."""


@dataclass
class Test:
    id: str
    group: str
    title: str
    fn: Callable
    needs: tuple = ()            # "robot" | "camera" | "motion" | "viewer" | "network"
    help: str = ""


TESTS: list[Test] = []


def test(id, group, title, needs=(), help=""):
    def deco(fn):
        TESTS.append(Test(id, group, title, fn, tuple(needs), help or (fn.__doc__ or "").strip()))
        return fn
    return deco


# ------------------------------------------------------------------ context
@dataclass
class Ctx:
    raw: dict = field(default_factory=dict)
    _probe: dict = field(default_factory=dict)

    @property
    def acq(self) -> dict:
        return self.raw.get("acquisition") or {}

    def ips(self):
        from . import hw
        return hw.device_ips(self.acq)

    def robot_up(self):
        if "robot" not in self._probe:
            from . import hw
            rip, _ = self.ips()
            lvl, msg = hw.ping_robot(rip)
            self._probe["robot"] = (lvl == "green", f"robot {rip}: {msg}")
        ok, msg = self._probe["robot"]
        if not ok:
            raise Skip(msg)

    def motion_ready(self) -> None:
        """Before any motion: robot enabled, not in drag mode, no E-stop / alarm."""
        from . import hw
        rpc = hw._rpc(self.acq)
        try:
            st = hw._status(rpc)
        finally:
            rpc.CloseRPC()
        why = ("E-STOP pressed" if st["estop"] else
               "drag mode is ON: turn it off (Robot tab / pendant)" if st["drag"]
               or st["state"] == "drag" else
               "robot disabled: Enable it first" if not st["enabled"] else
               f"controller error {st['error'][0]}/{st['error'][1]}: Reset err first"
               if any(st["error"]) else "")
        if why:
            raise Skip(f"not moving: {why}")
        VIZ.watch_robot(self.acq)            # Rerun: joints / TCP speed / flange path

    def camera_up(self):
        if "camera" not in self._probe:
            from . import hw
            _, cip = self.ips()
            lvl, msg = hw.ping_camera(cip)
            self._probe["camera"] = (lvl == "green", f"camera {cip}: {msg}")
        ok, msg = self._probe["camera"]
        if not ok:
            raise Skip(msg)
        if not os.environ.get("SPECTRA_TUI") and not self._probe.get("cam_lent"):
            # run by hand while the TUI's live viewer has the camera: borrow it
            from . import live_viewer
            import atexit
            why = live_viewer.borrow_camera(timeout=3.0 if not _viewer_port_open() else 12.0)
            if why:
                raise AssertionError(f"camera busy: {why}")
            atexit.register(live_viewer.return_camera)
            self._probe["cam_lent"] = True


def _viewer_port_open() -> bool:
    """Is a live viewer lending its camera on this PC (port bound)?"""
    import socket
    from .live_viewer import CAM_PORT
    t = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    try:
        t.bind(("127.0.0.1", CAM_PORT))
        return False
    except OSError:
        return True
    finally:
        t.close()


def _stats(xs_ms):
    xs = sorted(xs_ms)
    return {"median_ms": round(statistics.median(xs), 2),
            "p95_ms": round(xs[min(len(xs) - 1, int(0.95 * len(xs)))], 2),
            "max_ms": round(xs[-1], 2)}


def _acq_mod(name):
    from . import hw
    hw._acq_import()
    return __import__(name)


# ================================================================== offline
@test("config", "offline", "configs/default.yaml is valid")
def t_config(ctx):
    """The unified config loads and validates (the same check every command does)."""
    from .config import load_unified_config
    from .orchestrator import run_model
    cfg = load_unified_config(CFG)
    where = ("simba" if (cfg.simba is not None and cfg.simba.enabled) else
             "Mufasa" if (cfg.mufasa is not None and cfg.mufasa.enabled) else "this PC")
    return f"sample {cfg.sample_name}, model {run_model(cfg)}, stages {'→'.join(cfg.stages)}, " \
           f"compute on {where}", {"stages": list(cfg.stages)}


@test("acq-config", "offline", "acquisition section is sane")
def t_acq_config(ctx):
    """Layers, view count, camera type, speeds, hand-eye / collision box of the camera."""
    acq = ctx.acq
    if not acq:
        raise AssertionError("no acquisition: section")
    layers = acq.get("layers") or []
    n = sum(int(l.get("n_poses", 0)) for l in layers)
    problems = []
    for l in layers:
        if not 50 <= float(l.get("distance_mm", 0)) <= 600:
            problems.append(f"{l.get('name')}: distance_mm {l.get('distance_mm')}")
        if not 0 <= float(l.get("tilt_deg", 0)) <= 90:
            problems.append(f"{l.get('name')}: tilt_deg {l.get('tilt_deg')}")
    cam = (acq.get("camera") or {}).get("type")
    if cam not in ("realsense", "gc1020c"):
        problems.append(f"camera.type {cam!r}")
    vel = float((acq.get("robot") or {}).get("vel", 0))
    if not 0 < vel <= 100:
        problems.append(f"robot.vel {vel} % (must be in (0, 100])")
    for k, (lo, hi) in (("max_acc_deg_s2", (10, 1000)), ("max_jerk_deg_s3", (10, 5000)),
                        ("blend_ms", (0, 500))):
        v = (acq.get("motion") or {}).get(k)
        if v is not None and not lo <= float(v) <= hi:
            problems.append(f"motion.{k} {v} (must be in [{lo}, {hi}])")
    if n < 2:
        problems.append(f"only {n} views")
    if problems:
        raise AssertionError("; ".join(problems))
    mo = acq.get("motion") or {}
    smooth = ("smooth" if mo.get("smooth", True) else "NOT smoothed")
    return f"{len(layers)} layers, {n} views, camera {cam}, robot.vel {vel:g} %" \
           + (" (fast)" if vel > 30 else "") + f", joints {smooth}", \
           {"views": n, "layers": len(layers)}


@test("calibration", "offline", "camera calibration files present")
def t_calibration(ctx):
    """Intrinsics + hand-eye of the selected camera exist and look plausible."""
    import numpy as np
    cams = _acq_mod("cameras")
    cfg = cams.resolve_camera_cfg(ctx.acq.get("camera"))
    kind = cfg["type"]
    base = REPO / str(ctx.raw.get("data_root") or "DATA") / cams.calibration_dir_name(kind) / "output"
    he = base / "calibration" / "cam2gripper.txt"
    if not he.exists() and cfg.get("T_cam2gripper") is None:
        raise AssertionError(f"no hand-eye: {he.relative_to(REPO)} (run Camera calibration)")
    T = np.asarray(cfg.get("T_cam2gripper") if cfg.get("T_cam2gripper") is not None
                   else np.loadtxt(he), float)
    R = T[:3, :3]
    orth = float(np.abs(R @ R.T - np.eye(3)).max())
    dist = float(np.linalg.norm(T[:3, 3]))
    if orth > 1e-3:
        raise AssertionError(f"hand-eye rotation not orthonormal ({orth:.1e})")
    if not 10 <= dist <= 400:
        raise AssertionError(f"hand-eye translation {dist:.0f} mm looks wrong")
    msg = f"{kind}: hand-eye |t| = {dist:.1f} mm"
    intr = base / "intrinsics" / "intrinsics_opencv.json"
    if intr.exists():
        d = json.loads(intr.read_text(encoding="utf-8"))
        K = np.asarray(d.get("K") or d.get("camera_matrix"), float).reshape(3, 3)
        w, h = int(cfg.get("width", 0)), int(cfg.get("height", 0))
        if w and not (0 < K[0, 2] < w and 0 < K[1, 2] < h):
            raise AssertionError(f"principal point {K[0, 2]:.0f},{K[1, 2]:.0f} outside {w}x{h}")
        msg += f", fx {K[0, 0]:.0f} fy {K[1, 1]:.0f}"
    elif kind != "realsense":
        raise AssertionError(f"no intrinsics: {intr.relative_to(REPO)}")
    return msg, {"handeye_t_mm": round(dist, 1)}


@test("urdf", "offline", "FR5 URDF + meshes load")
def t_urdf(ctx):
    """The URDF used for the 3D view and the collision checks, with every mesh file."""
    acq = REPO / "spectra" / "acquisition"
    urdf = acq / "fairino_description" / "urdf" / "fairino5_v6.urdf"
    if not urdf.exists():
        raise AssertionError("URDF missing: spectra/scripts/get_fairino_urdf.sh")
    import re
    text = urdf.read_text(encoding="utf-8")
    meshes = re.findall(r'filename="package://([^"]+)"', text)
    missing = [m for m in meshes if not (acq / m).exists()]
    if missing:
        raise AssertionError(f"{len(missing)} meshes missing, e.g. {missing[0]}")
    painted = urdf.with_name("fairino5_v6_painted.urdf")
    if not painted.exists():
        return (f"{len(meshes)} meshes OK (no painted URDF: plain grey 3D view; "
                "uv run python spectra/scripts/paint_fr5_urdf.py)"), {"meshes": len(meshes)}
    pm = re.findall(r'filename="package://([^"]+)"', painted.read_text(encoding="utf-8"))
    missing = [m for m in pm if not (acq / m).exists()]
    if missing:
        raise AssertionError(f"painted URDF: {len(missing)} meshes missing, e.g. {missing[0]} "
                             "(uv run python spectra/scripts/paint_fr5_urdf.py)")
    return f"{len(meshes)} meshes OK, painted view {len(pm)} meshes", \
        {"meshes": len(meshes), "painted_meshes": len(pm)}


@test("collision", "offline", "collision model: home pose is safe")
def t_collision(ctx):
    """Loads the FR5 collision model (camera box included) and checks a known-safe
    pose. Offline the wrist3→flange offset cannot be measured on the controller,
    so the nominal FR5 v6 value (99.6 mm along the wrist axis) is applied."""
    import numpy as np
    col = _acq_mod("collision_fr5")
    t0 = time.time()
    m = col.FR5CollisionModel(verbose=False)
    t_load = time.time() - t0
    T = np.eye(4)
    T[2, 3] = 0.0996
    m.T_flange2tcp = T
    q = [0, -90, 90, -90, -90, 0]
    t0 = time.time()
    r = m.check_config(q)
    t_chk = (time.time() - t0) * 1000
    if not r.get("is_safe", False):
        raise AssertionError("pose [0,-90,90,-90,-90,0] reported unsafe: "
                             + col.format_report(r).replace("\n", " ")[:200])
    return f"model in {t_load:.1f}s, one check {t_chk:.0f} ms", \
           {"load_s": round(t_load, 2), "check_ms": round(t_chk, 1)}


@test("deps", "offline", "Python packages of the cell")
def t_deps(ctx):
    """cv2 with ArUco, rerun, the Fairino SDK and the camera driver of the config."""
    import importlib
    out, bad = [], []
    for mod in ("cv2", "rerun", "numpy", "yaml", "textual"):
        try:
            m = importlib.import_module(mod)
            out.append(f"{mod} {getattr(m, '__version__', '')}".strip())
        except Exception as e:
            bad.append(f"{mod}: {e}")
    try:
        import cv2
        cv2.aruco.ArucoDetector
    except Exception:
        bad.append("cv2.aruco missing (opencv-contrib)")
    if not (REPO / "spectra" / "acquisition" / "fairino" / "Robot.py").exists():
        bad.append("Fairino SDK (spectra/acquisition/fairino/Robot.py)")
    cam = ((ctx.acq.get("camera") or {}).get("type")) or "realsense"
    if cam == "gc1020c":
        try:
            cams = _acq_mod("cameras")
            drv = cams.gc1020c_driver(cams.resolve_camera_cfg(ctx.acq.get("camera")))
            out.append(f"gc1020c driver {drv}")
        except BaseException as e:
            bad.append(f"gc1020c driver: {e}")
    if bad:
        raise AssertionError("; ".join(bad))
    return ", ".join(out), {}


@test("disk", "offline", "free disk space for DATA/")
def t_disk(ctx):
    """An acquisition needs ~0.1 GB, a local vision run a few GB."""
    root = REPO / str(ctx.raw.get("data_root") or "DATA")
    free = shutil.disk_usage(root if root.exists() else REPO).free / 1e9
    if free < 5:
        raise AssertionError(f"only {free:.1f} GB free")
    return f"{free:.0f} GB free", {"free_gb": round(free, 1)}


@test("mufasa", "offline", "Mufasa: SSH key + host reachable", needs=("network",))
def t_mufasa(ctx):
    """Only when mufasa.enabled: the key file exists here and port 22 answers (VPN / LAN)."""
    mu = ctx.raw.get("mufasa") or {}
    if not mu.get("enabled"):
        raise Skip("mufasa.enabled is false (deprecated, replaced by simba)")
    key = mu.get("ssh_key_path")
    problems = []
    if key and not Path(os.path.expanduser(str(key))).exists():
        problems.append(f"ssh_key_path {key} does not exist on this PC")
    host, port = mu.get("host"), int(mu.get("port") or 22)
    t0 = time.time()
    try:
        with socket.create_connection((host, port), timeout=3):
            rtt = (time.time() - t0) * 1000
    except OSError as e:
        problems.append(f"{host}:{port} unreachable ({e}) — Polimi LAN / VPN?")
        rtt = None
    if problems:
        raise AssertionError("; ".join(problems))
    return f"{host}:{port} answers in {rtt:.0f} ms", {"rtt_ms": round(rtt, 1)}


@test("yaml-edit", "offline", "TUI config editor round-trip")
def t_yaml_edit(ctx):
    """Every field the Setup tab edits can be rewritten in default.yaml without
    changing anything else (dry: the file is not written)."""
    import yaml
    from .tui import yaml_edit as ye
    from .tui.schema import FIELDS
    text = CFG.read_text(encoding="utf-8")
    data = yaml.safe_load(text)
    n = 0
    for f in FIELDS:
        try:
            v = ye.get_path(data, f.path)
        except KeyError:
            continue
        new = ye.set_value(text, f.path, v)
        if yaml.safe_load(new) != data:
            raise AssertionError(f"rewriting {f.path} changed the parsed YAML")
        n += 1
    return f"{n} fields rewritten in memory, YAML unchanged", {"fields": n}


@test("rerun-viewer", "offline", "Rerun viewer: start / connect latency", needs=("viewer",))
def t_rerun_viewer(ctx):
    """Starts (or reuses) the shared cell viewer and logs one message to a test recording."""
    from .acquisition import rerun_hub as hub
    import rerun as rr
    was = hub.viewer_running()
    t0 = time.time()
    if not hub.spawn_detached(wait_s=10):
        raise AssertionError(f"viewer did not start on port {hub.PORT}")
    t_up = time.time() - t0
    rec = rr.RecordingStream(hub.APP_SELFTEST, recording_id=VIZ.rid or "selftest")
    if not VIZ.on:
        rec.send_recording_name("Self-test · Rerun (safe to close)")
    t0 = time.time()
    rec.connect_grpc(hub.proxy_url())
    rec.log("log", rr.TextLog("rerun-viewer: viewer reachable"))
    rec.flush()
    t_con = (time.time() - t0) * 1000
    rec.disconnect()
    return (f"{'already running' if was else f'started in {t_up:.1f}s'}, connect+log "
            f"{t_con:.0f} ms"), {"start_s": round(t_up, 2), "connect_ms": round(t_con, 1)}


@test("rerun-throughput", "offline", "Rerun live-image encode rate")
def t_rerun_throughput(ctx):
    """Encodes 40 half-resolution JPEG frames like the live view does (nothing is
    sent to the viewer); must sustain well above the 10 Hz live rate."""
    import numpy as np
    from .acquisition import rerun_hub as hub
    rng = np.random.default_rng(0)
    img = (rng.random((768, 1024, 3)) * 255).astype(np.uint8)
    n, t0 = 40, time.time()
    for i in range(n):
        img[:, :, i % 3] = (img[:, :, i % 3] + 7) % 255
        hub.live_image(img)
    dt = time.time() - t0
    fps = n / dt
    if fps < 15:
        raise AssertionError(f"only {fps:.1f} frames/s (live view needs 10)")
    return f"{fps:.0f} frames/s ({dt / n * 1000:.1f} ms per frame)", {"fps": round(fps, 1)}


# ============================================================= connectivity
@test("net-robot", "connectivity", "robot: TCP latency (20 connects)", needs=("robot",))
def t_net_robot(ctx):
    """Opens and closes 20 TCP connections to the controller (port 20003)."""
    ctx.robot_up()
    rip, _ = ctx.ips()
    xs, lost = [], 0
    for _ in range(20):
        t0 = time.time()
        try:
            with socket.create_connection((rip, 20003), timeout=1.0):
                xs.append((time.time() - t0) * 1000)
                VIZ.scalar("latency/robot_tcp", xs[-1])
        except OSError:
            lost += 1
        time.sleep(0.05)
    if not xs:
        raise AssertionError("no connection succeeded")
    st = dict(_stats(xs), lost=lost)
    if lost or st["p95_ms"] > 50:
        raise AssertionError(f"lost {lost}/20, p95 {st['p95_ms']} ms")
    return f"median {st['median_ms']} ms, p95 {st['p95_ms']} ms, 0 lost", st


@test("net-camera", "connectivity", "camera: GigE register read latency (20)", needs=("camera",))
def t_net_camera(ctx):
    """20 GVCP READREG round trips (allowed while another program streams)."""
    ctx.camera_up()
    _, cip = ctx.ips()
    xs, lost = [], 0
    s = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    s.settimeout(0.5)
    try:
        for i in range(20):
            t0 = time.time()
            s.sendto(struct.pack(">BBHHHI", 0x42, 0x01, 0x0080, 4, 0x4242 + i, 0x0934),
                     (cip, 3956))
            try:
                s.recvfrom(64)
                xs.append((time.time() - t0) * 1000)
                VIZ.scalar("latency/camera_gvcp", xs[-1])
            except socket.timeout:
                lost += 1
    finally:
        s.close()
    if not xs:
        raise AssertionError("no reply")
    st = dict(_stats(xs), lost=lost)
    if lost > 1 or st["p95_ms"] > 20:
        raise AssertionError(f"lost {lost}/20, p95 {st['p95_ms']} ms")
    return f"median {st['median_ms']} ms, p95 {st['p95_ms']} ms, lost {lost}", st


@test("rpc", "connectivity", "robot: RPC round trip + state stream rate", needs=("robot",))
def t_rpc(ctx):
    """20 real XML-RPC round trips (GetControllerIP) and the real-time state:
    who provides it (this process or the one that holds port 20005) and how
    often it updates."""
    ctx.robot_up()
    from . import hw, robot_link
    t0 = time.time()
    rpc = hw._rpc(ctx.acq)
    t_conn = time.time() - t0
    try:
        xs = []
        for _ in range(20):
            t0 = time.time()
            rpc.robot.GetControllerIP()          # goes to the controller (GetSafetyCode does not)
            xs.append((time.time() - t0) * 1000)
            VIZ.scalar("latency/robot_rpc", xs[-1])
        n, last, t0 = 0, None, time.time()
        while time.time() - t0 < 1.0:
            key = bytes(rpc.robot_state_pkg)
            if key != last:
                n, last = n + 1, key
            time.sleep(0.001)
        src = "own" if robot_link.role(rpc) == "owner" else "shared"
        age = robot_link.state_age(rpc)
    finally:
        rpc.CloseRPC()
    st = dict(_stats(xs), connect_s=round(t_conn, 2), state_hz=n, state_source=src)
    if st["p95_ms"] > 100:
        raise AssertionError(f"RPC p95 {st['p95_ms']} ms")
    if n < 20:
        raise AssertionError(f"state updates only ~{n} Hz ({src}, age {age:.2f}s)")
    return (f"connect {t_conn:.1f}s, RPC median {st['median_ms']} ms / p95 {st['p95_ms']} ms, "
            f"state ~{n} Hz ({src})"), st


# =================================================================== camera
def _open_cam(ctx):
    ctx.camera_up()
    cams = _acq_mod("cameras")
    cfg = dict(cams.resolve_camera_cfg(ctx.acq.get("camera")), reconnect_timeout_s=0,
               live_view=False)
    try:
        return cams.open_camera(cfg, depth=False)
    except SystemExit as e:
        raise AssertionError(f"cannot open the camera: {e}") from None


@test("cam-stream", "camera", "camera: frame rate, frame age, brightness", needs=("camera",))
def t_cam_stream(ctx):
    """Streams 3 s: frames/s, incomplete frames, age of the newest frame, mean brightness."""
    import numpy as np
    cam = _open_cam(ctx)
    try:
        # count NEW frames by the driver's frame index (the age changes at every poll)
        t0, n, last, ages = time.time(), 0, None, []
        idx0 = getattr(cam, "_idx", None)
        while time.time() - t0 < 3.0:
            peek = getattr(cam, "peek", None)
            img, age = peek() if peek else (cam.latest(), None)
            key = getattr(cam, "_idx", None)
            if key is None:                      # driver without an index: by identity
                key = id(img)
            if img is not None and key != last:
                n += 1
                last = key
                if age is not None:
                    ages.append(age * 1000)
                VIZ.frame(img, None if age is None else age * 1000)
            time.sleep(0.002)
        if idx0 is not None:
            n = getattr(cam, "_idx") - idx0     # exact, even if polling missed some
        img = cam.grab(1)
        bad = int(getattr(cam, "_n_bad", 0))
        mean = float(np.mean(img)) if img is not None else None
    finally:
        cam.stop()
    fps = n / 3.0
    if img is not None:
        VIZ.image(img, f"cam-stream last frame: {fps:.1f} fps, brightness {mean:.0f}/255")
    m = {"fps": round(fps, 1), "incomplete": bad, "brightness": None if mean is None else round(mean, 1)}
    if ages:
        m["age_ms_median"] = round(statistics.median(ages), 1)
    problems = []
    if fps < 5:
        problems.append(f"{fps:.1f} fps")
    if bad:
        problems.append(f"{bad} incomplete frames (MTU / cable?)")
    if mean is not None and not 25 <= mean <= 230:
        problems.append(f"brightness {mean:.0f}/255 (exposure?)")
    if problems:
        raise AssertionError("; ".join(problems))
    return f"{fps:.1f} fps, {bad} incomplete, brightness {mean:.0f}/255" + (
        f", frame age {m['age_ms_median']} ms" if ages else ""), m


@test("cam-aruco", "camera", "camera: ArUco markers in view", needs=("camera",))
def t_cam_aruco(ctx):
    """Detects the markers of vision.aruco on one frame (point the camera at the sample)."""
    import cv2
    v = (ctx.raw.get("vision") or {}).get("aruco") or {}
    name = str(v.get("dictionary", "4x4_50"))
    dname = name if name.startswith("DICT_") else "DICT_" + name.upper()
    cam = _open_cam(ctx)
    try:
        time.sleep(0.5)
        img = cam.grab(1)
    finally:
        cam.stop()
    if img is None:
        raise AssertionError("no frame")
    det = cv2.aruco.ArucoDetector(cv2.aruco.getPredefinedDictionary(getattr(cv2.aruco, dname)),
                                  cv2.aruco.DetectorParameters())
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY) if img.ndim == 3 else img
    corners, ids, _ = det.detectMarkers(gray)
    n = 0 if ids is None else len(ids)
    VIZ.image(img, f"cam-aruco: {n} {dname} markers")
    VIZ.aruco(corners, ids)
    if n == 0:
        raise AssertionError(f"no {dname} marker in view")
    return f"{n} markers: {sorted(int(i) for i in ids.ravel())[:12]}", {"markers": n}


@test("cam-snapshot", "camera", "camera: snapshot to DATA/snapshots/", needs=("camera",))
def t_cam_snapshot(ctx):
    """Saves one full-resolution frame (open it to check focus and exposure)."""
    import cv2
    cam = _open_cam(ctx)
    try:
        img = cam.grab(1)
    finally:
        cam.stop()
    if img is None:
        raise AssertionError("no frame")
    out = REPO / "DATA" / "snapshots" / time.strftime("selftest_%Y%m%d_%H%M%S.png")
    out.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(out), img)
    lap = float(cv2.Laplacian(cv2.cvtColor(img, cv2.COLOR_BGR2GRAY), cv2.CV_64F).var())
    VIZ.image(img, f"cam-snapshot: sharpness {lap:.0f} (Laplacian variance), {out.name}")
    return f"saved {out.relative_to(REPO)} (sharpness {lap:.0f})", \
           {"path": str(out), "sharpness": round(lap, 1)}


# ==================================================================== robot
@test("robot-status", "robot", "robot: status and alarms", needs=("robot",))
def t_robot_status(ctx):
    """Enabled, mode, errors, E-stop, collision flag, global speed."""
    ctx.robot_up()
    from . import hw
    rpc = hw._rpc(ctx.acq)
    try:
        st = hw._status(rpc)
    finally:
        rpc.CloseRPC()
    VIZ.robot(st["joints"])
    m = {k: st[k] for k in ("enabled", "mode", "state", "estop", "collision", "error", "speed")}
    alarms = [a for a, on in (("E-STOP", st["estop"]), ("COLLISION", st["collision"]),
                              (f"error {st['error']}", any(st["error"]))) if on]
    if alarms:
        raise AssertionError(", ".join(alarms) + " (Robot tab → Reset err)")
    return (f"{'enabled' if st['enabled'] else 'DISABLED'}, {st['mode']}, {st['state']}, "
            f"speed {st['speed']} %, no alarms"), m


@test("robot-fk", "robot", "robot: controller FK vs URDF FK", needs=("robot",))
def t_robot_fk(ctx):
    """The URDF used by the 3D view and the collision checks matches the controller
    (flange position ≤ 2 mm after the measured wrist3→flange offset)."""
    ctx.robot_up()
    import numpy as np
    from . import hw
    acquire = _acq_mod("acquire")
    col = _acq_mod("collision_fr5")
    rpc = hw._rpc(ctx.acq)
    try:
        q = [float(v) for v in rpc.robot_state_pkg.jt_cur_pos]
        e, p = acquire._pair(rpc.GetForwardKin(q))
        if e != 0:
            raise AssertionError(f"GetForwardKin code {e}")
        e2, p2 = acquire._pair(rpc.GetActualToolFlangePose(0))
    finally:
        rpc.CloseRPC()
    m = col.FR5CollisionModel(verbose=False)
    W = m.fk(np.deg2rad(q))["wrist3_link"]
    VIZ.robot(q)
    VIZ.points("fk", [p[:3], W[:3, 3] * 1000],
               colors=[[60, 230, 90], [255, 140, 40]],
               labels=["controller flange", "URDF wrist3 (−99.6 mm)"])
    # position only: the Euler convention is detected by the acquisition at start-up
    d_raw = float(np.linalg.norm(W[:3, 3] * 1000 - np.asarray(p[:3], float)))
    off = 99.6                                   # wrist3 -> flange along its axis (see notes)
    d = abs(d_raw - off)
    if e2 == 0:
        d_ctrl = float(np.linalg.norm(np.asarray(p[:3]) - np.asarray(p2[:3])))
    else:
        d_ctrl = None
    if d > 2.0:
        raise AssertionError(f"URDF wrist3 vs controller flange {d_raw:.1f} mm "
                             f"(expected ~{off} mm offset, off by {d:.1f} mm)")
    return f"URDF vs controller: {d:.2f} mm after the {off} mm offset", \
           {"err_mm": round(d, 2), "fk_vs_actual_mm": None if d_ctrl is None else round(d_ctrl, 2)}


@test("robot-ik", "robot", "robot: IK plans on every camera axis (no motion)", needs=("robot",))
def t_robot_ik(ctx):
    """Plans ±5 mm and ±2° on each camera axis from the current pose with the
    same checks as the IK pad (reachability, joint jump, collision). Nothing moves."""
    ctx.robot_up()
    from . import hw
    rpc = hw._rpc(ctx.acq)
    try:
        cj = hw.CartesianJog(rpc, ctx.acq)
        q_start = cj.joints()
        VIZ.robot(q_start)
        res, worst, targets, labels = [], 0.0, [], []
        for ax in hw.AXES:
            step = 5.0 if ax in ("x", "y", "z") else 2.0
            for sg in "+-":
                r = cj.step("plan", "camera", ax, sg, step, 5)
                res.append((f"{ax}{sg}", r["ok"], r["msg"]))
                if r["ok"] and ax in ("x", "y", "z"):
                    targets.append(r["target"][:3])
                    labels.append(f"{ax}{sg}")
                worst = max(worst, r.get("dq", 0.0))
    finally:
        rpc.CloseRPC()
    if targets:                                  # the ±5 mm targets around the flange
        VIZ.points("ik", targets, colors=[[90, 150, 255]], labels=labels, radius=0.002)
    bad = [f"{a}: {m}" for a, ok, m in res if not ok]
    if bad and len(bad) == len(res) and all("height" in m for _, _, m in res):
        z = re.search(r"z=([\d.]+) mm \(< ([\d.]+) mm\)", res[0][2])
        where = f" (camera at z={z.group(1)} mm, limit {z.group(2)} mm)" if z else ""
        raise Skip("the arm is parked below the safety height" + where + ": every plan is "
                   "refused, as it should. Raise the arm (pendant / drag) and run it again")
    lim = hw.near_limit_note(q_start)
    if bad and lim and all("unreachable" in m for _, ok, m in res if not ok):
        raise Skip(f"{len(bad)}/12 refused because the arm is parked at a joint limit{lim}")
    if bad:
        raise AssertionError(f"{len(bad)}/12 refused: " + "; ".join(bad)[:300])
    return f"12/12 plans OK, worst joint step {worst:.2f}°{cj.warning}", {"max_dq_deg": round(worst, 3)}


# =================================================================== motion
# one test per joint, J6 (smallest motion) first. J1-J3 move the whole arm
# (≈ 1 cm of flange travel per degree at full reach): 1° there, 2° on the wrist.
JOINT_JOG_DEG = {6: 2.0, 5: 2.0, 4: 2.0, 3: 1.0, 2: 1.0, 1: 1.0}


def _make_move_joint(j: int, deg: float):
    def t_move_joint(ctx):
        ctx.robot_up()
        ctx.motion_ready()
        from . import hw
        r = hw.jog(ctx.acq, deg, 5.0, joint=j)
        if not r["ok"]:
            if "refused" in r["msg"] and "path" in r["msg"]:
                raise Skip(f"J{j}: would collide, nothing moved: {r['msg']}")
            raise AssertionError(r["msg"])
        return r["msg"], {f"j{j}": r["deg"], "sweep_mm": r["sweep_mm"]}
    t_move_joint.__doc__ = (f"Joint {j} {deg:g}° away from its nearer limit and back at 5 %, "
                            "path collision-checked first. Checks both arrive within 0.2°.")
    return t_move_joint


for _j, _deg in JOINT_JOG_DEG.items():
    test(f"move-j{_j}", "motion", f"MOVES: joint {_j} ±{_deg:g}° (away from its limit) and back",
         needs=("robot", "motion"))(_make_move_joint(_j, _deg))


@test("move-square", "motion", "MOVES: 5 mm square in the camera frame",
      needs=("robot", "motion"))
def t_move_square(ctx):
    """Camera x+5, y+5, x−5, y−5 mm at 5 %: each step planned like the IK pad;
    reports how far the flange ends from where it started."""
    ctx.robot_up()
    ctx.motion_ready()
    import numpy as np
    from . import hw
    rpc = hw._rpc(ctx.acq)
    try:
        cj = hw.CartesianJog(rpc, ctx.acq)
        for ax, sg in (("x", "+"), ("y", "+"), ("x", "-"), ("y", "-")):
            r = cj.step("plan", "camera", ax, sg, 5.0, 5)
            if not r["ok"]:
                lim = hw.near_limit_note(cj.joints())
                if lim:
                    raise Skip(f"{ax}{sg} not plannable{lim}")
                raise AssertionError(f"{ax}{sg}: {r['msg']} (nothing moved)")
        p0 = cj.flange_T()[:3, 3].copy()
        t0 = time.time()
        for ax, sg in (("x", "+"), ("y", "+"), ("x", "-"), ("y", "-")):
            r = cj.step("move", "camera", ax, sg, 5.0, 5)
            if not r["ok"]:
                raise AssertionError(f"{ax}{sg}: {r['msg']}")
        cj.wait_still(30.0)                  # steps are queued + blended now
        dt = time.time() - t0
        time.sleep(0.3)
        err = float(np.linalg.norm(cj.flange_T()[:3, 3] - p0))
    finally:
        rpc.CloseRPC()
    if err > 0.5:
        raise AssertionError(f"returned {err:.2f} mm away from the start")
    return f"square done in {dt:.1f}s, back within {err:.2f} mm", \
           {"return_err_mm": round(err, 3), "s": round(dt, 1)}


@test("move-jog-smooth", "motion", "MOVES: held-key jog 6×2 mm and back (blended)",
      needs=("robot", "motion"))
def t_move_jog_smooth(ctx):
    """Sends camera x+2 mm six times at key-repeat rate, like a held key in the
    IK pad, then six times back. Samples the TCP speed at 100 Hz and counts the
    stops in between (0 = one continuous motion); checks it returns to the start."""
    ctx.robot_up()
    ctx.motion_ready()
    import threading
    import numpy as np
    from . import hw
    rpc = hw._rpc(ctx.acq)
    samples, done = [], threading.Event()

    def sample():
        while not done.is_set():
            samples.append((time.time(), float(rpc.robot_state_pkg.actual_TCP_CmpSpeed[0])))
            time.sleep(0.01)
    try:
        cj = hw.CartesianJog(rpc, ctx.acq)
        p0 = cj.flange_T()[:3, 3].copy()
        threading.Thread(target=sample, daemon=True).start()
        stops, t_runs = [], []
        for sign in "+-":
            i0, sent, chained, t_end = len(samples), 0, 0, time.time() + 30
            t0 = time.time()
            while sent < 6 and time.time() < t_end:
                r = cj.step("move", "camera", "x", sign, 2.0, 10)
                if r.get("busy"):
                    pass
                elif not r["ok"]:
                    raise AssertionError(f"x{sign}: {r['msg']}")
                else:
                    sent += 1
                    chained += bool(r.get("chained"))
                time.sleep(0.05)                  # ~ terminal key repeat
            cj.wait_still(30.0)
            t_runs.append(time.time() - t0)
            sp = [v for _, v in samples[i0:]]
            moving = [k for k, v in enumerate(sp) if v > 0.5]
            n_stop = 0
            if moving:
                seg = sp[moving[0]:moving[-1] + 1]
                low = False
                for v in seg:                     # count dips to standstill mid-motion
                    if v < 0.2 and not low:
                        n_stop, low = n_stop + 1, True
                    elif v > 0.5:
                        low = False
            stops.append(n_stop)
        done.set()
        time.sleep(0.3)
        err = float(np.linalg.norm(cj.flange_T()[:3, 3] - p0))
    finally:
        done.set()
        rpc.CloseRPC()
    m = {"stops_out": stops[0], "stops_back": stops[1], "return_err_mm": round(err, 3),
         "s_out": round(t_runs[0], 1), "s_back": round(t_runs[1], 1)}
    if err > 0.5:
        raise AssertionError(f"returned {err:.2f} mm away from the start")
    if max(stops) > 0:
        raise AssertionError(f"not continuous: {stops[0]} / {stops[1]} stops mid-motion")
    return (f"12 mm out and back in {t_runs[0]:.1f}+{t_runs[1]:.1f}s, no stops, "
            f"back within {err:.2f} mm"), m


@test("move-stop", "motion", "MOVES: STOP latency (slow jog, then STOP)",
      needs=("robot", "motion"))
def t_move_stop(ctx):
    """Starts a slow J6 jog (5 %, up to 10°), sends STOP after 0.6 s and times
    how long the arm takes to stand still; then moves J6 back."""
    ctx.robot_up()
    ctx.motion_ready()
    from . import hw
    rpc = hw._rpc(ctx.acq)
    stop_rpc = hw._rpc(ctx.acq)
    try:
        from . import robot_link
        q0 = [float(v) for v in rpc.robot_state_pkg.jt_cur_pos]
        if robot_link.state_age(rpc) > 0.3 or not any(abs(v) > 1e-3 for v in q0):
            raise AssertionError("robot state not live: refusing to move")
        lo, hi = hw.JOINT_LIMITS_DEG[5]       # away from the nearer limit
        rpc.StartJOG(0, 6, 1 if hi - q0[5] >= q0[5] - lo else 0, 10.0, vel=5.0)
        time.sleep(0.6)
        t_stop = time.time()
        stop_rpc.StopMotion()
        stop_rpc.ImmStopJOG()
        last, still_since = None, None
        while time.time() - t_stop < 5.0:
            q = round(float(rpc.robot_state_pkg.jt_cur_pos[5]), 3)
            if q == last:
                still_since = still_since or time.time()
                if time.time() - still_since > 0.15:
                    break
            else:
                last, still_since = q, None
            time.sleep(0.005)
        latency = (still_since or time.time()) - t_stop
        moved = float(rpc.robot_state_pkg.jt_cur_pos[5]) - q0[5]
        rc = (ctx.acq.get("robot") or {})
        rpc.MoveJ(q0, int(rc.get("tool", 0)), int(rc.get("user", 0)), vel=5.0)
    finally:
        rpc.CloseRPC()
        stop_rpc.CloseRPC()
    if latency > 0.5:
        raise AssertionError(f"the arm needed {latency * 1000:.0f} ms to stop")
    return f"stopped {latency * 1000:.0f} ms after STOP (J6 moved {moved:.2f}°), back to start", \
           {"stop_ms": round(latency * 1000), "moved_deg": round(moved, 3)}


# ====================================================================== viz
@test("viz-live", "viz", "live viewer: robot + camera reach Rerun", needs=("viewer",))
def t_viz_live(ctx):
    """Runs the live viewer for 6 s (camera included unless the TUI's viewer
    already streams it) and checks the robot and camera rates it reports."""
    if not os.environ.get("SPECTRA_TUI") and _viewer_port_open():
        from . import live_viewer             # the TUI's viewer has the camera: borrow it
        if not live_viewer.borrow_camera(12.0):
            import atexit
            atexit.register(live_viewer.return_camera)
    p = subprocess.Popen([sys.executable, "-m", "spectra.live_viewer", "--control"]
                         + (["--camera-paused"] if os.environ.get("SPECTRA_TUI") else []),
                         cwd=str(REPO), stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                         stderr=subprocess.STDOUT, text=True, encoding="utf-8",
                         errors="replace", env=child_env())
    stats = []
    t0 = time.time()
    try:
        while time.time() - t0 < 9.0:
            line = p.stdout.readline()
            if not line:
                break
            if line.startswith("__JSON__"):
                d = json.loads(line[8:])
                if d.get("type") == "stats":
                    stats.append(d)
                    if len(stats) >= 6:
                        break
    finally:
        try:
            p.stdin.write("quit\n")
            p.stdin.flush()
        except Exception:
            pass
        try:
            p.wait(timeout=8)
        except subprocess.TimeoutExpired:
            p.kill()
    if not stats:
        raise AssertionError("the viewer printed no stats")
    s = stats[-1]
    m = {"robot": s["robot"], "robot_hz": s["robot_hz"], "camera": s["camera"],
         "cam_fps": s["cam_fps"]}
    msg = (f"robot {s['robot']} {s['robot_hz']} Hz, camera {s['camera']} {s['cam_fps']} fps")
    if s["robot"] != "streaming" and s["camera"] not in ("streaming", "paused"):
        raise Skip("neither robot nor camera reachable: " + msg)
    if s["robot"] == "streaming" and s["robot_hz"] < 5:
        raise AssertionError("robot stream too slow: " + msg)
    if s["camera"] == "streaming" and s["cam_fps"] < 5:
        raise AssertionError("camera stream too slow: " + msg)
    return msg, m


@test("simba", "offline", "simba: GPU workstation reachable (LAN / mDNS / tailscale)",
      needs=("network",))
def t_simba(ctx):
    """The route the jobs will use (spectra/simba.py) and the SSH login."""
    sb = ctx.raw.get("simba") or {}
    if not sb:
        raise Skip("no simba: section in the config")
    from . import simba
    t0 = time.time()
    r = simba.probe(sb)
    if not r.host:
        if not sb.get("enabled"):
            raise Skip(f"simba.enabled is false and simba does not answer ({r.msg})")
        raise AssertionError(r.msg)
    rtt = (time.time() - t0) * 1000
    login = subprocess.run(simba.ssh_target(sb, r) + ["nvidia-smi --query-gpu=name,memory.total "
                                                      "--format=csv,noheader"],
                           capture_output=True, text=True, timeout=20)
    if login.returncode != 0:
        raise AssertionError(f"{r.host} answers but ssh login fails: "
                             f"{(login.stderr or login.stdout).strip()[:200]}")
    return (f"{r.via} {r.host} ({rtt:.0f} ms) · {login.stdout.strip().splitlines()[-1]}",
            {"via": r.via, "host": r.host, "rtt_ms": round(rtt, 1)})


# ================================================================ pipelines
_ANSI = re.compile(r"\x1b\[[0-9;?]*[A-Za-z]")


def _mufasa_blocker(ctx, stage: str) -> str:
    """Why a dry run of a Mufasa stage cannot work here ('' = it can). A Mufasa
    dry run logs in over SSH to compare files, so it needs the key + the host."""
    sb = ctx.raw.get("simba") or {}
    mu = ctx.raw.get("mufasa") or {}
    if not (mu.get("enabled") or sb.get("enabled")):
        return ""
    if stage == "full" and not {"vision", "registration", "validation"} & set(
            ctx.raw.get("stages") or []):
        return ""
    if sb.get("enabled"):
        from . import simba
        r = simba.probe(sb)
        return "" if r.host else f"runs on simba but {r.msg}"
    key = mu.get("ssh_key_path")
    if key and not Path(os.path.expanduser(str(key))).exists():
        return f"runs on Mufasa but ssh_key_path {key} is not on this PC"
    try:
        with socket.create_connection((mu.get("host"), int(mu.get("port") or 22)), timeout=3):
            pass
    except OSError:
        return f"runs on Mufasa but {mu.get('host')} is unreachable (Polimi LAN / VPN?)"
    return ""


def _spectra(args, timeout=240, ctx=None):
    note = ""
    if ctx is not None:
        why = _mufasa_blocker(ctx, args[0])
        if why:
            # still check the local plan; the Mufasa part is reported as untested
            args = [*args, "--set", "mufasa.enabled=false", "--set", "simba.enabled=false"]
            note = f" (local plan only: {why})"
    t0 = time.time()
    r = subprocess.run([sys.executable, "-m", "spectra", *args], cwd=str(REPO),
                       capture_output=True, text=True, encoding="utf-8", errors="replace",
                       timeout=timeout, env=child_env(NO_COLOR="1", TERM="dumb",
                                                      COLUMNS="200", SPECTRA_PHASES=""))
    out = _ANSI.sub("", r.stdout + r.stderr)
    tail = " | ".join(" ".join(l.split()) for l in out.strip().splitlines()[-3:])
    if r.returncode != 0:
        lines = [" ".join(l.split()) for l in out.splitlines()]
        missing = [l.split("MISSING", 1)[1].strip(" —-") for l in lines if "MISSING" in l and "│" not in l and "{" not in l]
        if missing:
            raise Skip("inputs not there yet: " + "; ".join(missing)[:300])
        gone = [l for l in lines if "neither on this PC nor on" in l]
        if gone:
            raise Skip("inputs not there yet: " + gone[-1].replace("[remote] ", "")[:300])
        errs = [l for l in lines if re.match(r"^\w*(Error|Exit)\b|^\w+Error:", l)]
        raise AssertionError(f"exit {r.returncode}: {(errs[-1] if errs else tail)[:300]}")
    return f"ok in {time.time() - t0:.0f}s{note}", {"s": round(time.time() - t0, 1),
                                                     "mufasa_tested": not note}


@test("dry-vision", "pipeline", "vision --dry-run")
def t_dry_vision(ctx):
    """Config + inputs of the vision stage, nothing is run or uploaded."""
    return _spectra(["vision", "--dry-run"], ctx=ctx)


@test("dry-registration", "pipeline", "registration --dry-run")
def t_dry_reg(ctx):
    """Config + inputs of the registration stage, nothing is run."""
    return _spectra(["registration", "--dry-run"], ctx=ctx)


@test("dry-full", "pipeline", "full --dry-run")
def t_dry_full(ctx):
    """The stages of the YAML, checked end to end without running them."""
    return _spectra(["full", "--dry-run"], ctx=ctx)


@test("acq-preview", "pipeline", "acquire preview (robot does NOT move)",
      needs=("robot", "camera"))
def t_acq_preview(ctx):
    """Bootstrap + planning of every pose, shown in Rerun. Needs the markers in view."""
    ctx.robot_up()
    ctx.camera_up()
    return _spectra(["acquire", "preview"], timeout=600)


# =================================================================== runner
def select(ids, group) -> list[Test]:
    if ids:
        by = {t.id: t for t in TESTS}
        unknown = [i for i in ids if i not in by]
        if unknown:
            raise SystemExit(f"unknown test(s): {', '.join(unknown)} (see --list)")
        return [by[i] for i in ids]
    g = group or "offline"
    if g == "all":
        return list(TESTS)
    if g == "safe":
        return [t for t in TESTS if t.group != "motion"]
    if g not in GROUPS:
        raise SystemExit(f"unknown group {g!r}: {', '.join(GROUPS + ('safe', 'all'))}")
    return [t for t in TESTS if t.group == g]


def run_one(t: Test, ctx: Ctx) -> dict:
    t0 = time.time()
    trace = ""
    try:
        out = t.fn(ctx)
        msg, metrics = (out if isinstance(out, tuple) else (str(out or "ok"), {}))
        status = "pass"
    except Skip as e:
        status, msg, metrics = "skip", str(e), {}
    except AssertionError as e:
        status, msg, metrics = "fail", str(e) or "assertion failed", {}
    except BaseException as e:            # SystemExit from the SDKs included
        if isinstance(e, KeyboardInterrupt):
            raise
        status, msg, metrics = "error", f"{type(e).__name__}: {e}", {}
        traceback.print_exc()
        trace = "\n".join(traceback.format_exc().rstrip().splitlines()[-30:])
    r = {"id": t.id, "group": t.group, "title": t.title, "status": status, "msg": msg,
         "metrics": metrics, "s": round(time.time() - t0, 2)}
    if trace:
        r["trace"] = trace                   # shown (and copied) in the Tests tab details
    return r


def main(ids: list[str], group: str | None = None, list_only: bool = False,
         as_json: bool = False, allow_motion: bool = False, viz: bool | None = None) -> int:
    """viz: Rerun recording of the run (spectra/selftest_viz.py). None = only if
    a Rerun viewer is already open, True = open one, False = never."""
    import yaml
    chosen = select(ids, group)
    if list_only:
        for t in TESTS:
            print(f"{t.id:18s} {t.group:13s} {t.title}")
        return 0
    os.chdir(REPO)
    ctx = Ctx(raw=yaml.safe_load(CFG.read_text(encoding="utf-8")) or {})
    results = []
    mark = {"pass": "\033[32mPASS\033[0m", "fail": "\033[31mFAIL\033[0m",
            "skip": "\033[33mSKIP\033[0m", "error": "\033[31mERR \033[0m"}
    label = (", ".join(ids) if len(ids) <= 3 else f"{len(ids)} tests") if ids else (group or "offline")
    note = VIZ.start(chosen, label, viz)
    if note:
        print(note, file=sys.stderr, flush=True)
    for i, t in enumerate(chosen, 1):
        if as_json:
            print("__TEST__" + json.dumps({"id": t.id, "status": "run"}), flush=True)
        VIZ.begin(t, i, len(chosen))
        if "motion" in t.needs and not allow_motion:
            r = {"id": t.id, "group": t.group, "title": t.title, "status": "skip",
                 "msg": "moves the robot: run it with --yes (TUI: confirm)", "metrics": {}, "s": 0}
        else:
            try:
                r = run_one(t, ctx)
            finally:
                VIZ.unwatch()                # also on Ctrl-C
        VIZ.end(r)
        results.append(r)
        if as_json:
            print("__TEST__" + json.dumps(r, default=str), flush=True)
        else:
            print(f"{mark[r['status']]} {t.id:18s} {r['msg']}  ({r['s']:.1f}s)", flush=True)
    out = REPO / "DATA" / "logs" / time.strftime("selftest_%Y%m%d_%H%M%S.json")
    try:
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(json.dumps({"time": time.strftime("%Y-%m-%d %H:%M:%S"),
                                   "results": results}, indent=2, default=str), encoding="utf-8")
    except OSError:
        pass
    n = {s: sum(r["status"] == s for r in results) for s in ("pass", "fail", "skip", "error")}
    VIZ.finish(n, str(out.relative_to(REPO)))
    if not as_json:
        print(f"\n{n['pass']} passed, {n['fail']} failed, {n['error']} errors, "
              f"{n['skip']} skipped  →  {out.relative_to(REPO)}")
    return 0 if n["fail"] == 0 and n["error"] == 0 else 1


if __name__ == "__main__":
    import argparse
    ap = argparse.ArgumentParser(prog="python -m spectra.selftest")
    ap.add_argument("tests", nargs="*")
    ap.add_argument("--group", "-g")
    ap.add_argument("--list", action="store_true")
    ap.add_argument("--json", action="store_true")
    ap.add_argument("--yes", action="store_true")
    ap.add_argument("--viz", action=argparse.BooleanOptionalAction, default=None)
    a = ap.parse_args()
    sys.exit(main(a.tests, a.group, a.list, a.json, a.yes, a.viz))
