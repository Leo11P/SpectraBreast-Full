"""Rerun recording of a self-test run (application "SpectraBreast · self-test").

One NEW recording per run ("Self-test · <tests> · <date time>") in the shared
cell viewer, so runs can be compared side by side in the recordings list:

  left   3D "Robot"   the FR5 at its real joints (robot / motion tests), FK
                      flange points, IK plan targets, flange path while moving
         2D "Camera"  the frames the camera tests grab, ArUco outlines
  right  "Progress"   live checklist: every test, its result, message, time
         plots        Latency (ms) | Camera | Joints Δ (°) | TCP speed (mm/s),
                      the tab follows the group of the running test
         "Log"        results by severity, error traces

Off unless asked: `auto` (default) = only when a Rerun viewer is already open
(the TUI keeps one), so CI and plain terminal runs stay headless. Every method
is a no-op when off and never raises: a visualisation problem must not fail a
test.
"""
from __future__ import annotations

import functools
import os
import sys
import threading
import time

from .acquisition import rerun_hub as hub

ICON = {"queued": "·", "run": "▶", "pass": "✅", "fail": "❌", "error": "💥", "skip": "⏭"}
LEVEL = {"pass": "INFO", "skip": "WARN", "fail": "ERROR", "error": "CRITICAL"}
#: plot tab shown while a test of that group runs
TABS = ("Latency (ms)", "Camera", "Joints Δ (°)", "TCP speed (mm/s)")
GROUP_TAB = {"connectivity": 0, "camera": 1, "robot": 2, "motion": 2}
#: series name + colour of the plotted entities (plots/<path>)
SERIES = {
    "latency/robot_tcp": ("robot TCP connect", (90, 150, 255)),
    "latency/robot_rpc": ("robot XML-RPC", (60, 200, 200)),
    "latency/camera_gvcp": ("camera GVCP read", (240, 150, 50)),
    "camera/frame_age": ("frame age (ms)", (240, 150, 50)),
    "camera/brightness": ("brightness (0-255)", (200, 200, 200)),
    "tcp/speed": ("TCP speed", (90, 200, 110)),
    **{f"joints/dJ{k}": (f"J{k}", c) for k, c in zip(
        range(1, 7), ((230, 80, 80), (240, 160, 50), (220, 220, 60),
                      (90, 200, 110), (90, 150, 255), (190, 110, 230)))},
}
W = "world"
ROBOT_HZ = 20


def _safe(fn):
    @functools.wraps(fn)
    def wrap(self, *a, **k):
        if not self.on:
            return None
        try:
            return fn(self, *a, **k)
        except Exception as e:              # never let the viewer break a test
            print(f"[selftest viz] {fn.__name__}: {e}", file=sys.stderr)
            return None
    return wrap


def blueprint(tab: int = 0):
    import rerun.blueprint as rrb
    robot = rrb.Spatial3DView(origin=f"/{W}", name="Robot",
                              contents=["+ /world/**"] + [f"- {p}" for p in hub.ROBOT_HIDDEN],
                              eye_controls=rrb.EyeControls3D(**hub.ROBOT_EYE))
    camera = rrb.Spatial2DView(origin="/camera", name="Camera")
    plots = rrb.Tabs(rrb.TimeSeriesView(origin="/plots/latency", name=TABS[0]),
                     rrb.TimeSeriesView(origin="/plots/camera", name=TABS[1]),
                     rrb.TimeSeriesView(origin="/plots/joints", name=TABS[2]),
                     rrb.TimeSeriesView(origin="/plots/tcp", name=TABS[3]),
                     active_tab=tab)
    return rrb.Blueprint(
        rrb.Horizontal(rrb.Vertical(robot, camera, row_shares=[3, 2]),
                       rrb.Vertical(rrb.TextDocumentView(origin="/progress", name="Progress"),
                                    plots, rrb.TextLogView(origin="/log", name="Log"),
                                    row_shares=[3, 3, 2]),
                       column_shares=[3, 2]),
        rrb.BlueprintPanel(state="collapsed"),
        rrb.SelectionPanel(state="collapsed"),
        rrb.TimePanel(state="collapsed", timeline="log_time", play_state="following"),
        auto_views=False)


class SelftestViz:
    def __init__(self):
        self.on = False
        self.rr = None
        self.rid = None
        self.rows: dict[str, dict] = {}
        self.order: list = []
        self.label = ""
        self.tab = None
        self._series: set[str] = set()
        self._lock = threading.Lock()
        self._joints = None                 # name -> URDF joint, once the robot is logged
        self._robot_failed = False
        self._watch = None                  # (stop event, thread) of the joint sampler
        self._t_frame = 0.0

    # ------------------------------------------------------------ session
    def start(self, tests, label: str, mode: bool | None = None) -> str:
        """mode None = auto (only if a viewer is open), True = open one, False = off.
        Returns a note for the console ('' = nothing to say)."""
        if mode is False or (mode is None and not hub.viewer_running()):
            return ""
        try:
            import rerun as rr
            if not hub.spawn_detached(wait_s=10):
                return f"Rerun viewer did not start on port {hub.PORT}: no recording"
            self.rid = time.strftime("selftest-%Y%m%d-%H%M%S")
            rr.init(hub.APP_SELFTEST, recording_id=self.rid, spawn=False)
            rr.connect_grpc(hub.proxy_url())
            self.label = label
            rr.send_recording_name(f"Self-test · {label} · {time.strftime('%d-%m-%Y %H:%M')}")
            self.rr, self.on = rr, True
            self.order = [(t.id, t.group, t.title) for t in tests]
            self.rows = {t.id: {"status": "queued", "msg": "", "s": None} for t in tests}
            self._show_tab(0)
            self._progress()
            return f"Rerun: recording '{self.rid}' (application {hub.APP_SELFTEST})"
        except Exception as e:
            self.on = False
            return f"Rerun recording off ({e})"

    @_safe
    def _show_tab(self, tab: int) -> None:
        if tab != self.tab:
            self.tab = tab
            self.rr.send_blueprint(blueprint(tab), make_active=True, make_default=True)

    @_safe
    def begin(self, t, i: int, n: int) -> None:
        self.rows[t.id]["status"] = "run"
        if t.group in GROUP_TAB:
            self._show_tab(GROUP_TAB[t.group])
        self._progress()
        self.rr.log("log", self.rr.TextLog(f"▶ {i}/{n} {t.id}: {t.title}", level="DEBUG"))

    @_safe
    def end(self, r: dict) -> None:
        self.unwatch()
        self.rows[r["id"]].update(status=r["status"], msg=r["msg"], s=r["s"])
        self._progress()
        rr = self.rr
        rr.log("log", rr.TextLog(f"{ICON[r['status']]} {r['status'].upper()} {r['id']}: "
                                 f"{r['msg']} ({r['s']:.1f}s)", level=LEVEL[r["status"]]))
        if r.get("trace"):
            rr.log("log", rr.TextLog(r["trace"], level="CRITICAL"))

    @_safe
    def finish(self, counts: dict, out_path: str) -> None:
        self.unwatch()
        self._progress(done=True)
        bad = counts["fail"] + counts["error"]
        self.rr.log("log", self.rr.TextLog(
            f"done: {counts['pass']} passed, {counts['fail']} failed, {counts['error']} errors, "
            f"{counts['skip']} skipped → {out_path}", level="ERROR" if bad else "INFO"))
        rec = self.rr.get_global_data_recording()
        if rec is not None:
            rec.flush()

    def _progress(self, done: bool = False) -> None:
        n = {s: sum(r["status"] == s for r in self.rows.values())
             for s in ("pass", "fail", "error", "skip")}
        fin = sum(n.values())
        head = (f"## Self-test · {self.label}\n\n**{fin}/{len(self.rows)}** "
                + ("done" if done else "run") + f" · ✅ {n['pass']} · ❌ {n['fail']} · "
                f"💥 {n['error']} · ⏭ {n['skip']}\n\n")
        lines = ["| | test | group | result | s |", "|---|---|---|---|---|"]
        for tid, group, title in self.order:
            r = self.rows[tid]
            msg = (r["msg"] or (title if r["status"] in ("queued", "run") else "")).replace("|", "/")
            msg = msg if len(msg) <= 110 else msg[:107] + "…"
            s = "" if r["s"] is None else f"{r['s']:.1f}"
            name = f"**{tid}**" if r["status"] == "run" else tid
            lines.append(f"| {ICON[r['status']]} | {name} | {group} | {msg} | {s} |")
        self.rr.log("progress", self.rr.TextDocument(head + "\n".join(lines),
                                                     media_type="text/markdown"))

    # -------------------------------------------------------------- plots
    @_safe
    def scalar(self, path: str, value) -> None:
        """plots/<path>, e.g. scalar("latency/robot_tcp", 1.3)."""
        rr = self.rr
        if path not in self._series:
            self._series.add(path)
            name, color = SERIES.get(path, (path.rsplit("/", 1)[-1], None))
            rr.log(f"plots/{path}", rr.SeriesLines(names=[name], widths=[2.0],
                                                   **({"colors": [color]} if color else {})),
                   static=True)
        rr.log(f"plots/{path}", rr.Scalars(float(value)))

    # ------------------------------------------------------------- camera
    @_safe
    def image(self, img, caption: str = "") -> None:
        """A camera frame in the 2D view (half resolution, overlays cleared)."""
        rr = self.rr
        rr.log("camera/image", hub.live_image(img))
        rr.log("camera/aruco", rr.Clear(recursive=False))
        if caption:
            rr.log("log", rr.TextLog(f"camera: {caption}", level="INFO"))

    @_safe
    def frame(self, img, age_ms=None, hz: float = 4.0) -> None:
        """Streamed frames: the image at most `hz` times a second + brightness."""
        if age_ms is not None:
            self.scalar("camera/frame_age", age_ms)
        now = time.time()
        if img is None or now - self._t_frame < 1.0 / hz:
            return
        self._t_frame = now
        import numpy as np
        self.image(img)
        self.scalar("camera/brightness", float(np.mean(img[::4, ::4])))

    @_safe
    def aruco(self, corners, ids) -> None:
        import numpy as np
        rr = self.rr
        if ids is None or not len(ids):
            return
        sc = hub.LIVE_SCALE
        strips = [np.vstack([c.reshape(4, 2), c.reshape(4, 2)[:1]]) * sc for c in corners]
        rr.log("camera/aruco", rr.LineStrips2D(strips, colors=[[60, 230, 90]], radii=1.5,
                                               labels=[str(int(i)) for i in np.ravel(ids)],
                                               show_labels=True))

    # -------------------------------------------------------------- robot
    def _ensure_robot(self) -> bool:
        with self._lock:
            if self._joints is not None or self._robot_failed:
                return self._joints is not None
            try:
                acq = hub.__file__.rsplit(os.sep, 1)[0]
                os.environ["ROS_PACKAGE_PATH"] = os.pathsep.join(
                    [acq] + [p for p in os.environ.get("ROS_PACKAGE_PATH", "").split(os.pathsep) if p])
                urdf = os.path.join(acq, "fairino_description", "urdf", "fairino5_v6.urdf")
                tree = hub.log_robot(self.rr, urdf, prefix=W)
                hub.log_floor(self.rr, W)
                self._joints = {j.name: j for j in tree.joints()
                                if j.joint_type in ("revolute", "continuous")}
            except Exception as e:
                self._robot_failed = True
                print(f"[selftest viz] robot model not shown: {e}", file=sys.stderr)
            return self._joints is not None

    @_safe
    def robot(self, q_deg) -> None:
        """The FR5 at these joint angles (deg)."""
        import math
        if not self._ensure_robot():
            return
        for name, deg in zip(("j1", "j2", "j3", "j4", "j5", "j6"), q_deg):
            j = self._joints.get(name)
            if j is not None:
                a = math.radians(float(deg))
                if j.joint_type == "revolute":
                    a = min(max(a, j.limit_lower), j.limit_upper)
                self.rr.log(f"{W}/transforms", j.compute_transform(a))

    @_safe
    def points(self, name: str, xyz_mm, colors=None, labels=None, radius: float = 0.006) -> None:
        """Points in the robot base (mm) under world/selftest/<name>."""
        rr = self.rr
        pts = [[float(v) / 1000.0 for v in p[:3]] for p in xyz_mm]
        rr.log(f"{W}/selftest/{name}", rr.CoordinateFrame("base_link"),
               rr.Points3D(pts, colors=colors, labels=labels, radii=radius,
                           show_labels=labels is not None))

    @_safe
    def path(self, name: str, xyz_mm, color=(255, 200, 40)) -> None:
        rr = self.rr
        pts = [[float(v) / 1000.0 for v in p[:3]] for p in xyz_mm]
        rr.log(f"{W}/selftest/{name}", rr.CoordinateFrame("base_link"),
               rr.LineStrips3D([pts], colors=[color], radii=0.0015))

    @_safe
    def clear(self, name: str) -> None:
        self.rr.log(f"{W}/selftest/{name}", self.rr.Clear(recursive=True))

    @_safe
    def watch_robot(self, acq: dict) -> None:
        """While a motion test runs: joints (3D + Δ plot), TCP speed and the
        flange path, read from a second, read-only robot connection."""
        if self._watch is not None:
            return
        stop = threading.Event()

        def loop():
            from . import hw
            try:
                rpc = hw._rpc(acq)
            except BaseException as e:      # SystemExit when unreachable
                print(f"[selftest viz] robot not watched: {e}", file=sys.stderr)
                return
            try:
                q0, trail, k = None, [], 0
                self.clear("path")
                while not stop.is_set():
                    p = rpc.robot_state_pkg
                    q = [float(v) for v in p.jt_cur_pos]
                    q0 = q0 or q
                    self.robot(q)
                    for j in range(6):
                        self.scalar(f"joints/dJ{j + 1}", q[j] - q0[j])
                    self.scalar("tcp/speed", float(p.actual_TCP_CmpSpeed[0]))
                    f = [float(v) for v in list(p.flange_cur_pos)[:3]]
                    if not trail or sum((a - b) ** 2 for a, b in zip(f, trail[-1])) > 0.04:
                        trail.append(f)             # new point every ≥ 0.2 mm
                    k += 1
                    if len(trail) > 1 and k % 4 == 0:
                        self.path("path", trail)
                    stop.wait(1.0 / ROBOT_HZ)
                if len(trail) > 1:
                    self.path("path", trail)
            except Exception as e:
                print(f"[selftest viz] robot watch stopped: {e}", file=sys.stderr)
            finally:
                try:
                    rpc.CloseRPC()
                except Exception:
                    pass

        th = threading.Thread(target=loop, daemon=True, name="selftest-viz-robot")
        th.start()
        self._watch = (stop, th)

    def unwatch(self) -> None:
        if self._watch is not None:
            stop, th = self._watch
            self._watch = None
            stop.set()
            th.join(timeout=2.0)


VIZ = SelftestViz()
