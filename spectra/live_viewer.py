"""Live Rerun viewer of the cell:  `python -m spectra.live_viewer`  (TUI: "Viewer").

3D: the FR5 URDF following the real joints, an aqua-green plane at the robot
base, the flange camera (hand-eye) with its frustum and the live image inside
it, the end-effector CAD (acquisition.end_effector: probe + flange + camera
STL) with the probe tip. 2D: the live camera feed. Read-only: it never moves the robot.

Robot and camera are optional and reconnect by themselves: the viewer starts
with whatever is reachable and picks up the rest when it comes back. It holds
the camera while running (one program at a time can stream from it).

Uses the shared cell viewer (spectra/acquisition/rerun_hub.py): if a Rerun
window is already open it is reused and only the layout changes.

Under the TUI it runs all the time and is driven through stdin, one command
per line (each answered by a `__JSON__{"type":"reply",...}` line):

    camera pause        release the camera (a command that needs it is about
                        to start); the robot keeps streaming
    camera resume       take the camera back
    snapshot PATH       save the next camera frame to PATH (PNG)
    layout              send the cell layout again (after another activity)
    quit

and every second it prints `__JSON__{"type":"stats", robot, robot_hz, camera,
cam_fps, cam_age_s, aruco_n, ...}` for the TUI status bar.
"""
from __future__ import annotations

import json
import os
import sys
import threading
import time
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parent.parent
ACQ = REPO / "spectra" / "acquisition"
for p in (ACQ, ACQ / "fairino"):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

URDF = ACQ / "fairino_description" / "urdf" / "fairino5_v6.urdf"
# 3D view only: same robot with the orange joint rings as separate meshes
# (spectra/scripts/paint_fr5_urdf.py); falls back to the plain URDF. Collision: URDF.
URDF_VIEW = URDF.with_name("fairino5_v6_painted.urdf")
URDF_VIEW = URDF_VIEW if URDF_VIEW.exists() else URDF
W = "world"
ROBOT_HZ, CAMERA_HZ = 20, 10


_OUT = threading.Lock()


def log(msg: str) -> None:
    with _OUT:
        print(f"[viewer] {msg}", flush=True)


def emit(d: dict) -> None:
    """One machine line for the TUI."""
    with _OUT:
        print("__JSON__" + json.dumps(d, default=str), flush=True)


CAM_PORT = 47251          # camera lending port (see lend_loop)



def borrow_camera(timeout: float = 10.0) -> str:
    """Ask a running live viewer (the TUI's) to lend the camera to this process.
    '' = lent (or no viewer running: the camera is free anyway), else why not.
    It comes back with return_camera() or when this process ends."""
    import socket
    s = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    s.settimeout(timeout)
    try:
        s.sendto(f"borrow {os.getpid()}".encode(), ("127.0.0.1", CAM_PORT))
        return "" if s.recv(16) == b"ok" else "the live viewer did not release the camera"
    except ConnectionRefusedError:
        return ""
    except socket.timeout:
        return ""                                   # no viewer listening
    except OSError as e:
        return str(e)
    finally:
        s.close()


def return_camera() -> None:
    import socket
    s = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    try:
        s.sendto(f"return {os.getpid()}".encode(), ("127.0.0.1", CAM_PORT))
    except OSError:
        pass
    finally:
        s.close()


class LiveViewer:
    def __init__(self, cfg_path: Path, control: bool = False, camera_paused: bool = False):
        import acquire
        import rerun.blueprint as rrb
        import rerun_hub
        import rerun_viz
        self.hub = rerun_hub

        self.cfg = acquire.load_config(str(cfg_path))
        self.rip = (self.cfg.get("robot") or {}).get("ip", "192.168.58.2")
        self.stop = threading.Event()
        # camera handoff (TUI): set = the camera must be released
        self.cam_pause = threading.Event()
        self.cam_released = threading.Event()
        self.cam_released.set()
        self.control = control
        self.holders: set[str] = set()   # who has the camera: "tui" and/or "pid:<n>"
        self._hold_lock = threading.Lock()
        if camera_paused:
            self.holders.add("tui")
            self.cam_pause.set()
        self.snap_req: list[tuple[str, str]] = []          # (reply id, path)
        self.st = {"robot": "connecting", "robot_msg": "", "camera": "connecting",
                   "camera_msg": "", "n_robot": 0, "n_cam": 0, "cam_age_s": None,
                   "aruco_n": 0, "cam_size": None}

        # camera geometry: hand-eye (mm -> m) and intrinsics, both optional
        try:
            T = acquire.load_T_cam2gripper(self.cfg)
            T[:3, 3] /= 1000.0
            self.T_cam = T
        except SystemExit as e:
            log(f"no hand-eye ({e}): camera drawn at the flange")
            self.T_cam = np.eye(4)
        cam = self.cfg["camera"]
        self.wh = (int(cam["width"]), int(cam["height"]))

        class _NoFactory:                 # resolve_intrinsics wants a camera object
            w, h = self.wh
            kind = cam["type"]
            def factory_intrinsics(self):
                return None
        self.D = None
        try:
            K, D = acquire.resolve_intrinsics(self.cfg, _NoFactory())
            self.K = np.asarray(K, float)
            self.D = D
        except (SystemExit, Exception) as e:
            log(f"no intrinsics ({e}): generic frustum")
            w, h = self.wh
            self.K = np.array([[0.9 * w, 0, w / 2], [0, 0.9 * w, h / 2], [0, 0, 1]])

        # Rerun: viewer, URDF, base plane, layout
        os.environ["ROS_PACKAGE_PATH"] = os.pathsep.join(
            [str(ACQ)] + [p for p in os.environ.get("ROS_PACKAGE_PATH", "").split(os.pathsep) if p])
        rerun_viz._check_urdf_meshes(str(URDF_VIEW))
        reuse = rerun_hub.viewer_running()
        rr = rerun_hub.connect(rerun_hub.cell_blueprint())
        self.rr = rr
        log("reusing the open Rerun viewer (layout switched)" if reuse else "Rerun viewer opened")
        # static; painted variant if generated; stale/collision meshes blanked
        self.upright = rerun_hub.UprightView()
        self.R_cam = None                         # camera orientation in the base (robot loop)
        rr.log(f"{W}/camera/image/aruco", rr.Clear(recursive=False))   # old 2D overlay place
        self.tree = rerun_hub.log_robot(rr, URDF, prefix=W)
        self.joints = {j.name: j for j in self.tree.joints()
                       if j.joint_type in ("revolute", "continuous")}
        rerun_hub.log_floor(rr, W)
        aruco = self.cfg.get("aruco") or {}
        try:
            self.aruco = rerun_hub.ArucoOverlay(aruco["dictionary"], aruco["marker_length_mm"],
                                                self.K, self.D)
        except Exception as e:
            log(f"ArUco overlay off ({e})")
            self.aruco = None
        self.T_off = None                 # wrist3_link -> flange (measured on the controller)
        self._log_camera_frame()
        self.viz = rerun_viz
        self.tool = self._load_tool()     # end-effector STL + probe tip, always drawn
        self._log_tool()

    # ------------------------------------------------------------------ util
    def status(self, msg: str, level="INFO") -> None:
        log(msg)
        self.rr.log("status", self.rr.TextLog(msg, level=level))

    def layout(self) -> None:
        self.rr.send_blueprint(self.hub.cell_blueprint(), make_active=True, make_default=True)

    def _log_camera_frame(self) -> None:
        """Camera pose in wrist3_link (flange offset @ hand-eye) + pinhole."""
        rr = self.rr
        T = (self.T_off if self.T_off is not None else np.eye(4)) @ self.T_cam
        sc = self.hub.LIVE_SCALE
        rr.log(f"{W}/camera",
               rr.Transform3D(translation=T[:3, 3], mat3x3=T[:3, :3],
                              parent_frame="wrist3_link", child_frame="camera_optical"),
               rr.Pinhole(image_from_camera=self.hub.scaled_K(self.K, sc),
                          resolution=[round(self.wh[0] * sc), round(self.wh[1] * sc)],
                          camera_xyz=rr.ViewCoordinates.RDF, image_plane_distance=self.hub.CAM_FRUSTUM_M,
                          color=[255, 60, 60, 255], parent_frame="camera_optical",
                          child_frame="camera_image"))

    def _load_tool(self):
        """(meshes, tip, tip_R, stl_tip_T) of acquisition.end_effector in the flange frame (m),
        None when the section is missing or the STL cannot be read."""
        try:
            import end_effector
            spec = end_effector.from_cfg(self.cfg)
            if spec is None:
                return None
            if "_loaded" not in spec:
                spec["_loaded"] = end_effector.load_bodies(spec)
            meshes = [(b["name"], b["vertices_m"], b["faces"]) for b in spec["_loaded"]
                      if b["kind"] == "mesh"]
            tip = spec.get("probe_tip_flange_mm")
            tip = None if tip is None else np.asarray(tip, float) / 1000.0
            log(end_effector.describe(spec))
            return meshes, tip, spec.get("probe_tip_flange_R"), end_effector.stl_tip_T_m(spec)
        except (SystemExit, Exception) as e:
            log(f"end effector not drawn ({e})")
            return None

    def _log_tool(self) -> None:
        """End-effector meshes + probe tip on the flange (world/tool, static)."""
        if self.tool is None:
            return
        try:
            self.viz.log_tool(self.T_off if self.T_off is not None else np.eye(4), *self.tool)
        except Exception as e:
            log(f"end effector not drawn ({e})")

    # ----------------------------------------------------------------- robot
    def robot_loop(self) -> None:
        import Robot
        from collision_fr5 import FR5CollisionModel, _euler_deg_to_R
        from spectra.hw import tcp_probe
        model = FR5CollisionModel(urdf_path=str(URDF), verbose=False)
        rr = self.rr
        while not self.stop.is_set():
            ok, why = tcp_probe(self.rip, 20003, timeout=1.0)
            if not ok:
                if self.st["robot_msg"] != why:
                    self.status(f"robot {self.rip}: {why}; retrying", "WARN")
                self.st.update(robot="offline", robot_msg=why)
                self.stop.wait(3.0)
                continue
            rpc = None
            try:
                from spectra import robot_link
                rpc = robot_link.connect(self.rip, need_state=True, robot_module=Robot)
                q0 = [float(v) for v in rpc.robot_state_pkg.jt_cur_pos]
                e, p = rpc.GetForwardKin(q0)
                if e == 0:
                    Tc = np.eye(4)
                    Tc[:3, :3] = _euler_deg_to_R(*p[3:6])
                    Tc[:3, 3] = np.asarray(p[:3], float) / 1000.0
                    self.T_off = np.linalg.inv(model.fk(np.deg2rad(q0))["wrist3_link"]) @ Tc
                    self._log_camera_frame()
                    self._log_tool()
                self.status(f"robot {self.rip} connected")
                self.st.update(robot="streaming", robot_msg="")
                last_q, t_change, t_sent = None, time.time(), 0.0
                while not self.stop.is_set():
                    t0 = time.time()
                    q = [float(v) for v in rpc.robot_state_pkg.jt_cur_pos]
                    self.st["n_robot"] += 1
                    try:                          # for the upright 2D view
                        self.R_cam = self.hub.camera_R_world(
                            list(rpc.robot_state_pkg.flange_cur_pos), self.T_cam[:3, :3])
                    except Exception:
                        pass
                    if q != last_q or t0 - t_sent > 1.0:   # also re-send while still:
                        if q != last_q:                       # another process may have
                            last_q, t_change = q, t0          # re-logged the home pose
                        t_sent = t0
                        for name, deg in zip(("j1", "j2", "j3", "j4", "j5", "j6"), q):
                            j = self.joints.get(name)
                            if j is not None:     # the controller reports up to its limit
                                a = float(np.deg2rad(deg))  # (+ noise): clamp, no warning
                                if j.joint_type == "revolute":
                                    a = min(max(a, j.limit_lower), j.limit_upper)
                                rr.log(f"{W}/transforms", j.compute_transform(a))
                    if robot_link.state_age(rpc) > 2.0:
                        raise ConnectionError("robot state stream lost")
                    elif t0 - t_change > 5.0 and not tcp_probe(self.rip, 20003, 0.8)[0]:
                        raise ConnectionError("robot stopped answering")
                    self.stop.wait(max(0.0, 1.0 / ROBOT_HZ - (time.time() - t0)))
            except Exception as e:
                self.status(f"robot: {e}; reconnecting", "WARN")
                self.st.update(robot="offline", robot_msg=str(e))
                self.stop.wait(2.0)
            finally:
                if rpc is not None:
                    try:
                        rpc.CloseRPC()
                    except Exception:
                        pass

    # ---------------------------------------------------------------- camera
    def camera_loop(self) -> None:
        import cameras
        rr = self.rr
        cfg = dict(self.cfg["camera"], reconnect_timeout_s=0, live_view=False)
        last_err = None
        while not self.stop.is_set():
            if self.cam_pause.is_set():                 # handed over to a command
                self.st.update(camera="paused", camera_msg="in use by the running command")
                self.cam_released.set()
                self.stop.wait(0.2)
                continue
            self.cam_released.clear()
            try:
                cam = cameras.open_camera(cfg, depth=False)
            except (SystemExit, Exception) as e:
                msg = " ".join(str(e).split())[:220] or type(e).__name__
                if msg != last_err:
                    self.status(f"camera: {msg}; retrying", "WARN")
                    last_err = msg
                self.st.update(camera="offline", camera_msg=msg)
                self.cam_released.set()
                for _ in range(30):                     # 3 s, but react to a pause at once
                    if self.stop.is_set() or self.cam_pause.is_set():
                        break
                    time.sleep(0.1)
                continue
            last_err = None
            self.status(f"camera streaming {cam.w}x{cam.h}")
            self.st.update(camera="streaming", camera_msg="", cam_size=[cam.w, cam.h])
            try:
                last_t = None
                while not self.stop.is_set() and not self.cam_pause.is_set():
                    t0 = time.time()
                    peek = getattr(cam, "peek", None)
                    img, age = peek() if peek else (cam.latest(), 0.0)
                    if img is None or (age is not None and age > 5.0):
                        raise ConnectionError("no frames for 5 s")
                    self.st["cam_age_s"] = age
                    if age != last_t:
                        last_t = age
                        self.st["n_cam"] += 1
                        self._serve_snapshots(img)
                        up = self.upright
                        was = up.flip
                        if up.update(self.R_cam if self.st["robot"] == "streaming" else None) != was:
                            self.status("camera upside down: 2D view rotated 180° (red R)"
                                        if up.flip else "camera upright: 2D view as it is")
                        U = self.hub.UPRIGHT_ORIGIN
                        if self.aruco is not None:
                            self.st["aruco_n"] = self.aruco.log(
                                img, f"{U}/image/aruco", f"{W}/aruco", upright=up)
                        rr.log(f"{W}/camera/image", rr.CoordinateFrame("camera_image"),
                               self.hub.live_image(img))          # 3D frustum: as captured
                        rr.log(f"{U}/image", up.image(img))       # 2D view: upright
                    self.stop.wait(max(0.0, 1.0 / CAMERA_HZ - (time.time() - t0)))
            except Exception as e:
                self.status(f"camera: {e}; reopening", "WARN")
                self.st.update(camera="offline", camera_msg=str(e))
            finally:
                cam.stop()
                if self.cam_pause.is_set():
                    self.status("camera released (in use by the running command)")
            if not self.cam_pause.is_set():
                self.stop.wait(1.0)
        self.cam_released.set()

    def _serve_snapshots(self, img) -> None:
        while self.snap_req:
            cid, path = self.snap_req.pop(0)
            try:
                import cv2
                Path(path).parent.mkdir(parents=True, exist_ok=True)
                ok = bool(cv2.imwrite(path, img))
                emit({"type": "reply", "id": cid, "cmd": "snapshot", "ok": ok, "path": path,
                      "msg": f"saved {path}" if ok else f"could not write {path}"})
            except Exception as e:
                emit({"type": "reply", "id": cid, "cmd": "snapshot", "ok": False, "msg": str(e)})

    # ------------------------------------------------------------- control
    def control_loop(self) -> None:
        """stdin commands from the TUI (see the module docstring)."""
        for line in sys.stdin:
            parts = line.split()
            if not parts:
                continue
            cid = parts.pop(0) if parts[0].isdigit() else ""
            cmd = " ".join(parts[:2])
            rep = lambda ok, msg, **kw: emit({"type": "reply", "id": cid, "cmd": cmd,
                                              **kw, "ok": ok, "msg": msg})
            try:
                if parts[0] == "quit":
                    break
                if cmd == "camera pause":
                    ok = self.hold("tui")
                    rep(ok, "camera released" if ok else "camera not released within 8 s")
                elif cmd == "camera resume":
                    self.release("tui")
                    rep(True, "camera resumed")
                elif parts[0] == "snapshot" and len(parts) == 2:
                    if self.st["camera"] != "streaming":
                        rep(False, f"camera not streaming ({self.st['camera']}: "
                                   f"{self.st['camera_msg']})", cmd="snapshot")
                    else:
                        self.snap_req.append((cid, parts[1]))
                elif parts[0] == "layout":
                    self.layout()
                    rep(True, "cell layout sent")
                else:
                    rep(False, f"unknown command {line.strip()!r}")
            except Exception as e:
                rep(False, f"{type(e).__name__}: {e}")
        self.stop.set()

    # ------------------------------------------- camera lending (local port)
    def hold(self, who: str) -> bool:
        with self._hold_lock:
            self.holders.add(who)
            self.cam_pause.set()
        return self.cam_released.wait(8.0)

    def release(self, who: str) -> None:
        with self._hold_lock:
            self.holders.discard(who)
            if not self.holders:
                self.cam_pause.clear()

    def lend_loop(self) -> None:
        """127.0.0.1:CAM_PORT — another program on this PC (a CLI self-test,
        an acquisition started by hand) borrows the camera: "borrow <pid>" ->
        "ok"/"fail", "return <pid>". A borrower that dies gives it back by itself."""
        import socket
        srv = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        try:
            srv.bind(("127.0.0.1", CAM_PORT))
        except OSError:
            return
        srv.settimeout(1.0)
        while not self.stop.is_set():
            try:
                msg, addr = srv.recvfrom(64)
                parts = msg.decode(errors="replace").split()
                if len(parts) == 2 and parts[1].isdigit():
                    who = f"pid:{parts[1]}"
                    if parts[0] == "borrow":
                        ok = self.hold(who)
                        self.status(f"camera lent to process {parts[1]}")
                        srv.sendto(b"ok" if ok else b"fail", addr)
                    elif parts[0] == "return":
                        self.release(who)
                        self.status(f"camera back from process {parts[1]}")
                        srv.sendto(b"ok", addr)
            except (socket.timeout, OSError, UnicodeError):
                pass
            for who in [h for h in self.holders if h.startswith("pid:")]:
                try:
                    os.kill(int(who[4:]), 0)
                except ProcessLookupError:
                    self.release(who)
                    self.status(f"camera back (process {who[4:]} ended)")
                except OSError:
                    pass
        srv.close()

    def stats_loop(self) -> None:
        last_r, last_c, t_last = 0, 0, time.time()
        while not self.stop.wait(1.0):
            now = time.time()
            dt = max(1e-3, now - t_last)
            st = self.st
            emit({"type": "stats", "robot": st["robot"], "robot_msg": st["robot_msg"],
                  "robot_hz": round((st["n_robot"] - last_r) / dt, 1),
                  "camera": st["camera"], "camera_msg": st["camera_msg"],
                  "cam_fps": round((st["n_cam"] - last_c) / dt, 1),
                  "cam_age_s": None if st["cam_age_s"] is None else round(float(st["cam_age_s"]), 3),
                  "aruco_n": st["aruco_n"], "cam_size": st["cam_size"]})
            last_r, last_c, t_last = st["n_robot"], st["n_cam"], now

    def run(self) -> None:
        threads = [threading.Thread(target=self.robot_loop, daemon=True, name="robot"),
                   threading.Thread(target=self.camera_loop, daemon=True, name="camera"),
                   threading.Thread(target=self.lend_loop, daemon=True, name="lend"),
                   threading.Thread(target=self.stats_loop, daemon=True, name="stats")]
        if self.control:
            threading.Thread(target=self.control_loop, daemon=True, name="control").start()
        for t in threads:
            t.start()
        log("running — Ctrl-C (or Stop in the TUI) to quit; the Rerun window stays open")
        import signal
        for sig in (signal.SIGINT, signal.SIGTERM,    # explicit: also when started
                    *([signal.SIGBREAK] if hasattr(signal, "SIGBREAK") else [])):
            signal.signal(sig, lambda *_: self.stop.set())   # with SIGINT ignored
        try:
            while not self.stop.wait(0.5):
                pass
        finally:
            self.stop.set()
            for t in threads:
                t.join(timeout=3.0)
            log("stopped")


def main(argv=None) -> int:
    import argparse
    ap = argparse.ArgumentParser(prog="python -m spectra.live_viewer")
    ap.add_argument("--config", default=str(REPO / "configs" / "default.yaml"))
    ap.add_argument("--control", action="store_true",
                    help="read commands from stdin (TUI): camera pause|resume, snapshot, quit")
    ap.add_argument("--camera-paused", action="store_true",
                    help="start without the camera (a command is using it)")
    a = ap.parse_args(argv)
    os.chdir(REPO)                         # data_root etc. are relative to the repo root
    LiveViewer(Path(a.config), control=a.control, camera_paused=a.camera_paused).run()
    return 0


if __name__ == "__main__":
    sys.exit(main())
