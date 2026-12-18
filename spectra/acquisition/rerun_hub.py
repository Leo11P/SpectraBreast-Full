"""One Rerun viewer for the whole cell.

Every SpectraBreast process that draws live (the TUI viewer, acquisition,
pose preview) calls `connect(blueprint)`:

- the viewer window is spawned once (port 9876) and reused afterwards:
  later processes just connect to it, nothing is reopened;
- all of them log into the SAME application + recording, so the URDF meshes
  and the scene are stored once, and switching activity only sends a new
  blueprint (layout + what is shown);
- memory: the viewer drops the oldest data past `memory_limit`; the gRPC
  server inside it keeps only a small replay buffer.

Entity layout shared by everyone (all under /world, metres, base_link frame):
  world/<robot>        URDF (static)         world/base_plane   aqua plane (static)
  world/transforms     joint angles          world/camera       hand-eye + pinhole
  world/camera/image   live image (scaled)   world/camera/image/aruco  detections
  world/aruco          markers in 3D         world/acq/...      acquisition only
  world/tool/...       end-effector STL + probe tip (always shown; world/collision = boxes, acq only)
  captures/last        last saved photo      status             text log
"""
from __future__ import annotations

import os
import socket
import sys

CAM_FRUSTUM_M = 0.075        # image-plane distance of the 3D camera frustum (m)
UPRIGHT_ORIGIN = "camera2d"  # the 2D view's own copy of the live image (shown upright)
# ---- names in Rerun's recordings list (left panel). One APPLICATION per kind
# of source: Rerun keeps one layout per application, so a result opening must
# never share the live cell's (it used to replace its layout).
APP_ID = "SpectraBreast · live cell"            # robot + camera, always on
RECORDING_ID = "spectrabreast-cell"
CELL_NAME = "Live cell · robot + camera"
APP_VISION = "SpectraBreast · 3D reconstruction"
APP_HF = "SpectraBreast · HF Space"
APP_REGISTRATION = "SpectraBreast · registration"
APP_VALIDATION = "SpectraBreast · validation"
APP_SELFTEST = "SpectraBreast · self-test"
_KINDS = [("vggt_omega-space", APP_HF, "HF Space"), ("registration", APP_REGISTRATION, "Registration"),
          ("validation", APP_VALIDATION, "Validation"), ("vision", APP_VISION, "3D reconstruction")]


def result_names(path) -> tuple[str, str]:
    """(application, recording name) of a result file from its place in
    RESULTS/<date>/<sample>/<model>/<stage>/..., e.g.
    ("SpectraBreast · 3D reconstruction", "3D reconstruction · T3_P1_R2 · mast3r-sfm · 03-12-2026")."""
    from pathlib import Path as _P
    parts = _P(os.fspath(path)).resolve().parts
    low = [p.lower() for p in parts]
    app, kind = "SpectraBreast · results", "Result"
    for key, a, k in _KINDS:
        if any(key in p for p in low):
            app, kind = a, k
            break
    if "RESULTS" in parts:
        i = parts.index("RESULTS")
        bits = [b for b in parts[i + 2:i + 4] if b] + ([parts[i + 1]] if len(parts) > i + 1 else [])
        bits = [b for b in bits if b not in ("vggt_omega-space",)]
        return app, " · ".join([kind] + bits)
    return app, f"{kind} · {_P(os.fspath(path)).stem}"
PORT = 9876
MEMORY_LIMIT = "1GB"            # viewer: oldest data dropped past this
SERVER_MEMORY_LIMIT = "64MiB"   # replay buffer of the viewer's gRPC server
LIVE_SCALE = 0.5                # live images are logged at half resolution
LIVE_JPEG_QUALITY = 70

# activity-specific subtrees: hidden by the other blueprints
ACQ_ONLY = ["/world/acq/**", "/world/collision/**"]
#: set by the TUI when its always-on live viewer streams the robot joints and
#: the camera frame: other processes then do not log them again
VIEWER_OWNS_ROBOT_ENV = "SPECTRA_VIEWER_OWNS_ROBOT"
ROBOT_EYE = dict(position=[1.6, 1.6, 1.1], look_target=[0.0, 0.0, 0.35])

#: the floor of every cell view (live, acquisition, preview, self-test): one
#: aqua plate at the robot base (z = 0), 75 % opaque
FLOOR_ENTITY = "base_plane"
FLOOR_RGBA = [0, 210, 210, 191]
FLOOR_HALF_M = 1.5               # 3 m x 3 m
FLOOR_THICK_M = 0.004


def log_floor(rr, prefix: str = "world") -> None:
    """The aqua floor plate (static), top face at z = 0 in base_link. Also
    blanks the old grey grid (`<prefix>/floor`) kept by older recordings."""
    rr.log(f"{prefix}/floor", rr.Clear(recursive=True), static=True)
    h = FLOOR_THICK_M / 2
    rr.log(f"{prefix}/{FLOOR_ENTITY}", rr.CoordinateFrame("base_link"),
           rr.Boxes3D(centers=[[0, 0, -h]], half_sizes=[[FLOOR_HALF_M, FLOOR_HALF_M, h]],
                      colors=[FLOOR_RGBA], fill_mode=rr.components.FillMode.Solid),
           static=True)


#: the 3D view draws only the robot's visual meshes: the collision ones (the
#: plain STLs, uncoloured = white) would sit on the same surfaces and z-fight
ROBOT_HIDDEN = ["/world/fairino5_v6_robot/collision_geometries/**"]
PAINTED_URDF_NAME = "fairino5_v6_painted.urdf"   # spectra/scripts/paint_fr5_urdf.py
#: visual names used by the plain URDF and by spectra/scripts/paint_fr5_urdf.py
KNOWN_VISUAL_PARTS = ("visual_0", "body", "ring", "chamfer", "sticker")


def robot_view_urdf(plain_urdf) -> str:
    """The URDF to draw: the painted one (orange joint rings, silver flange)
    next to `plain_urdf` if it was generated, else `plain_urdf` itself.
    Collision checks keep using the plain URDF."""
    painted = os.path.join(os.path.dirname(os.path.abspath(plain_urdf)), PAINTED_URDF_NAME)
    return painted if os.path.isfile(painted) else str(plain_urdf)


def log_robot(rr, plain_urdf, prefix: str = "world"):
    """Logs the FR5 (static) into the shared recording and returns its UrdfTree.

    The recording outlives every process (same viewer, same recording id) and
    static data stays, so after logging this model the entities that would
    still draw on top of it are overwritten with empty Asset3D components:
    the visuals of the other variant (plain `visual_0` <-> painted body/ring)
    and the collision meshes. ROS_PACKAGE_PATH must already resolve the meshes."""
    import rerun.urdf as rr_urdf
    view = robot_view_urdf(plain_urdf)
    tree = rr_urdf.UrdfTree.from_file_path(view, entity_path_prefix=prefix)
    tree.log_urdf_to_recording()

    def links(t):
        return [t.root_link().name] + [j.child_link for j in t.joints()]

    mine = {p for link in links(tree) for p in tree.get_visual_geometry_paths(link)}
    stale = {p for link in links(tree) for p in tree.get_collision_geometry_paths(link)}
    for other in {os.path.abspath(str(plain_urdf)), robot_view_urdf(plain_urdf)} - {view}:
        try:
            t = rr_urdf.UrdfTree.from_file_path(other, entity_path_prefix=prefix)
            stale |= {p for link in links(t) for p in t.get_visual_geometry_paths(link)} - mine
        except Exception as exc:        # missing meshes etc.: nothing to blank
            print(f"[rerun_hub] other robot model not blanked ({exc})")
    # parts an earlier run may have drawn (paint_fr5_urdf.py names) that this
    # model does not have on that link, e.g. the sticker moved to another link
    base = f"/{prefix}/{tree.name}/visual_geometries"
    stale |= {f"{base}/{link}/{part}" for link in links(tree) for part in KNOWN_VISUAL_PARTS} - mine
    for p in stale:
        rr.log(p, rr.Asset3D.cleared(), static=True)
    return tree


def viewer_owns_robot() -> bool:
    return bool(os.environ.get(VIEWER_OWNS_ROBOT_ENV))


#: hidden from the 3D view while a reconstructed point cloud is shown in the cell
SCAN_HIDES = ["/world/acq/**", "/world/aruco/**", "/world/collision/**"]


def cell_blueprint(acquisition: bool = False, scan: bool = False):
    """THE layout of the cell, shared by every process that draws live:

    left  : 3D "Cell" — robot (URDF), camera frustum + live image, ArUco
    right : "Live camera + ArUco" (2D), [acquisition: "Last capture"],
            Console (the TUI's messages) | Status tabs

    acquisition=False (live viewer, idle): acquisition-only entities hidden.
    acquisition=True: target cube, planned/acquired poses and collision boxes
    shown. The robot, the camera and the aqua floor are never hidden.
    """
    import rerun.blueprint as rrb
    if acquisition:
        contents = ["+ /world/**"]
    else:
        contents = ["+ /world/**"] + [f"- {p}" for p in ACQ_ONLY]
    contents += [f"- {p}" for p in ROBOT_HIDDEN]
    if scan:                     # point cloud placed: no targets / ArUco / boxes on top of it
        contents += [f"- {p}" for p in SCAN_HIDES if f"- {p}" not in contents]
    view3d = rrb.Spatial3DView(origin="/world", name="Cell", contents=contents,
                               eye_controls=rrb.EyeControls3D(**ROBOT_EYE))
    side = [rrb.Spatial2DView(origin=f"/{UPRIGHT_ORIGIN}", name="Live camera + ArUco")]
    shares = [4]
    if acquisition:
        side.append(rrb.Spatial2DView(origin="/captures/last", name="Last capture"))
        shares.append(3)
    # messages: the TUI console (every line of its Activity / Logs, by source)
    # and the status lines of the live viewer / acquisition, as two tabs
    side.append(rrb.Tabs(rrb.TextLogView(origin="/console", name="Console"),
                         rrb.TextLogView(origin="/status", name="Status"),
                         active_tab=0))
    shares.append(2)
    return rrb.Blueprint(rrb.Horizontal(view3d, rrb.Vertical(*side, row_shares=shares),
                                        column_shares=[3, 2]),
                         rrb.BlueprintPanel(state="expanded"),        # recordings + entities
                         rrb.SelectionPanel(state="collapsed"),
                         rrb.TimePanel(state="hidden", timeline="log_time", play_state="following"),
                         auto_views=False)


def results_blueprint(title: str = "Result"):
    """Layout of a result recording (vision / HF Space / registration): one
    3D view of everything + the text log, whatever entity paths it uses."""
    import rerun.blueprint as rrb
    return rrb.Blueprint(rrb.Horizontal(rrb.Spatial3DView(origin="/", name=title),
                                        rrb.TextLogView(origin="/", name="Log"),
                                        column_shares=[4, 1]),
                         rrb.BlueprintPanel(state="expanded"),
                         rrb.SelectionPanel(state="collapsed"),
                         rrb.TimePanel(state="collapsed"))


def proxy_url(port: int = PORT) -> str:
    return f"rerun+http://127.0.0.1:{port}/proxy"


def open_rrd(paths, wait_s: float = 10.0) -> list[str]:
    """Loads saved .rrd recordings (vision, registration, validation, HF
    Space, also the ones downloaded from Mufasa) into the open cell viewer,
    starting it if needed. Each file keeps its own application / recording
    id, so the live cell recording stays clean: pick it in the viewer's
    recording list. Returns the files sent."""
    import rerun as rr
    from rerun.recording import load_recording
    if not spawn_detached(wait_s=wait_s):
        raise RuntimeError(f"the Rerun viewer did not start on port {PORT}")
    sent = []
    for p in paths:
        p = os.fspath(p)
        if not os.path.exists(p):
            continue
        rec_file = load_recording(p)
        app, name = result_names(p)
        rid = _call(rec_file, "recording_id") or f"file-{os.path.basename(p)}"
        stream = rr.RecordingStream(app, recording_id=rid)
        stream.connect_grpc(proxy_url())
        rr.send_recording(rec_file, recording=stream)
        rr.send_recording_name(name, recording=stream)       # readable in the list
        stream.flush()
        try:
            stream.disconnect()
        except Exception:
            pass
        sent.append(p)
    return sent


def _call(obj, name):
    try:
        v = getattr(obj, name)
        return v() if callable(v) else v
    except Exception:
        return None


def viewer_running(port: int = PORT) -> bool:
    try:
        with socket.create_connection(("127.0.0.1", port), timeout=0.3):
            return True
    except OSError:
        return False


def rerun_executable():
    """The viewer bundled with rerun-sdk (rerun_cli/rerun): `rerun` is not on
    PATH when the venv's python is started directly (TUI, IDE)."""
    names = ("rerun.exe", "rerun") if os.name == "nt" else ("rerun",)
    dirs = [os.path.dirname(sys.executable)]          # venv bin/ or Scripts/
    try:
        import rerun_cli
        dirs.insert(0, os.path.dirname(rerun_cli.__file__))
    except ImportError:
        pass
    for d in dirs:
        for n in names:
            exe = os.path.join(d, n)
            if os.path.isfile(exe):
                return exe
    return None


def spawn_detached(memory_limit: str = MEMORY_LIMIT, wait_s: float = 5.0) -> bool:
    """Starts the viewer as a fully detached process (own session, no stdio
    shared with us). rr.spawn() lets the viewer inherit our stdout: a parent
    reading our output (the TUI) would then wait until the window is closed.
    Returns True once the viewer listens on PORT."""
    import time
    if viewer_running():
        return True
    exe = rerun_executable() or "rerun"
    from spectra.oscompat import popen_detached
    popen_detached([exe, "--port", str(PORT), "--memory-limit", memory_limit,
                    "--server-memory-limit", SERVER_MEMORY_LIMIT, "--hide-welcome-screen"])
    t0 = time.time()
    while time.time() - t0 < wait_s:
        if viewer_running():
            return True
        time.sleep(0.1)
    return False


def connect(blueprint=None, memory_limit: str = MEMORY_LIMIT):
    """Init the shared recording, reuse (or open) the viewer, show `blueprint`.
    Returns the rerun module."""
    import rerun as rr
    rr.init(APP_ID, recording_id=RECORDING_ID, spawn=False)
    rr.send_recording_name(CELL_NAME)
    if viewer_running() or spawn_detached(memory_limit):
        rr.connect_grpc(proxy_url())
    else:                                   # fallback: the SDK's own spawn
        rr.spawn(port=PORT, memory_limit=memory_limit,
                 server_memory_limit=SERVER_MEMORY_LIMIT, hide_welcome_screen=True,
                 executable_path=rerun_executable())
    if blueprint is not None:
        rr.send_blueprint(blueprint, make_active=True, make_default=True)
    return rr


def scaled_K(K, scale: float = LIVE_SCALE):
    import numpy as np
    K = np.asarray(K, float).copy()
    K[:2, :] *= scale
    return K


def live_image(img, scale: float = LIVE_SCALE):
    """BGR frame -> half-resolution JPEG rr.Image (≈4x less memory than full)."""
    import cv2
    import rerun as rr
    if scale != 1.0:
        img = cv2.resize(img, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
    return rr.Image(img, color_model="BGR").compress(jpeg_quality=LIVE_JPEG_QUALITY)


def camera_R_world(flange_pose, R_cam2flange):
    """Camera orientation in the robot base from the controller flange pose
    [x, y, z, rx, ry, rz] (mm, deg, controller Euler) and the hand-eye rotation."""
    import numpy as np
    from collision_fr5 import _euler_deg_to_R
    return _euler_deg_to_R(*[float(v) for v in flange_pose[3:6]]) @ np.asarray(R_cam2flange, float)


class UprightView:
    """The 2D camera view shown upright: when the robot holds the camera upside
    down (its image "down" axis, camera +y, points UP in the world) the image is
    rotated 180° and a red "R" is drawn in its top-left corner. Hysteresis
    (|z| > THRESH) so a camera looking straight down does not flicker."""
    THRESH = 0.15

    def __init__(self):
        self.flip = False

    def update(self, R_cam_world) -> bool:
        if R_cam_world is not None:
            d = float(R_cam_world[2, 1])          # world-z of the image-down axis
            if not self.flip and d > self.THRESH:
                self.flip = True
            elif self.flip and d < -self.THRESH:
                self.flip = False
        return self.flip

    def points(self, xy, w: float, h: float):
        import numpy as np
        xy = np.asarray(xy, float)
        return np.column_stack([w - xy[:, 0], h - xy[:, 1]]) if self.flip else xy

    def image(self, img, scale: float = LIVE_SCALE):
        import cv2
        import rerun as rr
        if scale != 1.0:
            img = cv2.resize(img, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
        if self.flip:
            img = cv2.rotate(img, cv2.ROTATE_180)
            if img.ndim == 2:
                img = cv2.cvtColor(img, cv2.COLOR_GRAY2BGR)
            s = max(1.0, img.shape[0] / 300.0)
            org = (int(10 * s), int(40 * s))
            cv2.putText(img, "R", org, cv2.FONT_HERSHEY_SIMPLEX, 1.4 * s, (0, 0, 0),
                        int(7 * s), cv2.LINE_AA)                     # dark outline
            cv2.putText(img, "R", org, cv2.FONT_HERSHEY_SIMPLEX, 1.4 * s, (0, 0, 255),
                        int(3 * s), cv2.LINE_AA)                     # red (BGR)
        return rr.Image(img, color_model="BGR").compress(jpeg_quality=LIVE_JPEG_QUALITY)


# one colour per marker id (stable across frames, runs and processes)
ARUCO_PALETTE = [
    (230, 25, 75), (60, 180, 75), (255, 225, 25), (0, 130, 200), (245, 130, 48),
    (145, 30, 180), (70, 240, 240), (240, 50, 230), (210, 245, 60), (250, 190, 212),
    (0, 128, 128), (170, 110, 40),
]


def aruco_color(marker_id: int):
    return ARUCO_PALETTE[int(marker_id) % len(ARUCO_PALETTE)]


class ArucoOverlay:
    """Detects ArUco markers on a frame and logs them: outlines + ids on the
    live image (2D, in the scaled image frame) and squares in 3D (camera
    frame, so they land where the camera sees them)."""

    def __init__(self, dictionary: str, marker_mm: float, K, D, scale: float = LIVE_SCALE):
        import cv2
        import numpy as np
        d = cv2.aruco.getPredefinedDictionary(getattr(cv2.aruco, dictionary))
        self.det = cv2.aruco.ArucoDetector(d, cv2.aruco.DetectorParameters())
        self.L = float(marker_mm) / 1000.0
        self.K = np.asarray(K, float)
        self.D = np.zeros(5) if D is None else np.asarray(D, float).ravel()
        self.scale = scale
        h = self.L / 2
        self.obj = np.array([[-h, h, 0], [h, h, 0], [h, -h, 0], [-h, -h, 0]], np.float32)
        self.n = 0

    def log(self, img, entity_2d: str, entity_3d: str, upright=None) -> int:
        """upright: an UprightView; if it shows the image rotated, the 2D outlines
        are rotated with it (entity_2d is then under UPRIGHT_ORIGIN)."""
        import cv2
        import numpy as np
        import rerun as rr
        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY) if img.ndim == 3 else img
        corners, ids, _ = self.det.detectMarkers(gray)
        if ids is None or len(ids) == 0:
            if self.n:
                rr.log(entity_2d, rr.Clear(recursive=False))
                rr.log(entity_3d, rr.Clear(recursive=False))
            self.n = 0
            return 0
        ids = ids.ravel().tolist()
        strips, pts3, ids3 = [], [], []
        for mid, c in zip(ids, corners):
            q = c.reshape(4, 2) * self.scale
            if upright is not None:
                q = upright.points(q, img.shape[1] * self.scale, img.shape[0] * self.scale)
            strips.append(np.vstack([q, q[:1]]))
            ok, rvec, tvec = cv2.solvePnP(self.obj, c.reshape(4, 2), self.K, self.D,
                                          flags=cv2.SOLVEPNP_IPPE_SQUARE)
            if ok:
                R, _ = cv2.Rodrigues(rvec)
                sq = (R @ self.obj.T).T + tvec.ravel()
                pts3.append(np.vstack([sq, sq[:1]]))
                ids3.append(mid)
        rr.log(entity_2d, *(() if upright is not None else (rr.CoordinateFrame("camera_image"),)),
               rr.LineStrips2D(strips, colors=[aruco_color(i) for i in ids], radii=2.0,
                               labels=[f"#{i}" for i in ids]))
        if pts3:
            rr.log(entity_3d, rr.CoordinateFrame("camera_optical"),
                   rr.LineStrips3D(pts3, colors=[aruco_color(i) for i in ids3], radii=0.0008))   # no labels in 3D: in the 2D view only
        self.n = len(ids)
        return self.n
