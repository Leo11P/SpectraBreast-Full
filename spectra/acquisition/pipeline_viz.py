# -*- coding: utf-8 -*-
"""
pipeline_viz.py
===============
Rerun visualisation orchestration for the acquisition pipeline (acquire.py).

GOAL
    The SAME Rerun window as the live viewer (rerun_hub: one app, one
    recording, layout from `rerun_hub.cell_blueprint(acquisition=True)`).
    The robot and the live camera stay visible the whole time; on top of them,
    during a real acquisition:

      Phase 1 (prelude, VIZ_PRELUDE_S seconds, configurable):
        the generated camera poses (frustums) + the target cube with its
        tolerances.

      Phase 2 (execution):
        the prelude poses disappear; the robot moves (URDF driven by the
        joints read live). Every time it stops at a FINAL pose (where it takes
        the photo), that frustum is logged and STAYS visible.

      Phase 3 (end):
        ALL acquired poses + the target cube remain visible; the robot keeps
        streaming. The viewer stays open.

    When SPECTRA_VIEWER_OWNS_ROBOT=1 (set by the TUI, whose live viewer already
    streams the joints and the camera) this module does not log the joints or
    the camera frame itself: it only adds the acquisition content.

DESIGN PRINCIPLES
    - rerun_viz.py only holds the logging helpers used here
      (`_log_joint_transforms`, `_log_camera_frame`, `_log_collision_boxes`,
      `_check_urdf_meshes`); this module drives them. The floor is
      rerun_hub.log_floor, the same plate as the live viewer.
    - The support modules (`collision_fr5`, the URDF + meshes) live in this
      same folder (spectra/acquisition/, see DEFAULT_VIZ_REPO). All numeric
      parameters (hand-eye, camera box) come from default.yaml[acquisition].
    - The pipeline geometry (centroid, poses) is in mm in the CONTROLLER base
      frame; the URDF robot lives in metres in the `base_link` frame. Like the
      rest of the pipeline, we assume the two base frames coincide:
      we convert mm->m and declare `rr.CoordinateFrame("base_link")` (the same
      trick rerun_viz uses for aruco/collision boxes), so everything
      is consistent in the same scene as the robot.
    - Any viz error is NOT fatal for the acquisition: a warning is printed
      and the pipeline continues without the viewer.
"""

import os
import sys
import time
import threading

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))          # .../spectra/acquisition

# Dependencies (collision_fr5.py, fairino_description/ with URDF + meshes) now
# live in this same folder. Can be overridden with
# acquisition.viz.repo_dir in the unified config if they are ever moved.
DEFAULT_VIZ_REPO = HERE

# Defaults (overridden by default.yaml[acquisition] -> 'viz' section)
DEFAULT_PRELUDE_S = 5.0
DEFAULT_TARGET_TOL_MM = [45.0, 45.0, 30.0]   # half-sides of the target cube (tolerances)
DEFAULT_POLL_HZ = 20
DEFAULT_MEMORY_LIMIT = "512MB"
DEFAULT_FRUSTUM_LEN_M = 0.0015                 # length of the drawn frustums (m)

# colours (RGB / RGBA)
COLOR_PREVIEW = [80, 160, 240]               # safe generated poses (phase 1)
COLOR_PREVIEW_UNSAFE = [230, 30, 30]         # UNSAFE generated poses (collision guard)
COLOR_PHOTO = [40, 200, 90]                  # final acquired poses (phase 2/3)
COLOR_CUBE = [255, 60, 60, 60]               # target cube (semi-transparent)
COLOR_CUBE_EDGE = [255, 60, 60]
COLOR_CENTROID = [255, 60, 60]
COLOR_PHANTOM = [235, 200, 60, 170]          # validation phantom (STL, semi-transparent)

FRUSTUM_RADIUS_M = 0.0015
POINT_RADIUS_M = 0.004


def _frustum_strips_m(T_cam2base_mm, K, w, h, length_m):
    """Camera frustum lines (apex + far rectangle) in METRES, in the base
    frame. `T_cam2base_mm` is 4x4 with translation in mm; K are the px intrinsics.
    Returns a list of strips (each a list of [x,y,z] in metres)."""
    Kinv = np.linalg.inv(np.asarray(K, float))
    cam_pos = np.asarray(T_cam2base_mm, float)[:3, 3] / 1000.0
    R = np.asarray(T_cam2base_mm, float)[:3, :3]
    corners = []
    for (uu, vv) in ((0, 0), (w, 0), (w, h), (0, h)):
        d = Kinv @ np.array([uu, vv, 1.0])
        d = d / (np.linalg.norm(d) + 1e-12) * length_m
        corners.append((cam_pos + R @ d).tolist())
    strips = [[cam_pos.tolist(), c] for c in corners]        # apex -> 4 corners
    strips.append([corners[0], corners[1], corners[2], corners[3], corners[0]])
    return strips, cam_pos.tolist()


# Live camera overlay: border colour per acquisition phase (RGBA). On "shot"
# the border flashes white for SHOT_FLASH_S so the capture is visible even if
# the grab itself takes a fraction of a second.
PHASE_COLORS = {
    "moving": (255, 200, 0, 255),
    "centring (servo)": (0, 170, 255, 255),
    "settling": (255, 120, 0, 255),
    "shot": (255, 255, 255, 255),
    "saved": (0, 220, 120, 255),
}
SHOT_FLASH_S = 0.8
LIVE_CAMERA_HZ = 10


class PipelineViz:
    """Handles the whole Rerun visualisation of the pipeline. Main methods:
    start() -> show_pose_preview() -> wait_prelude() -> begin_robot_phase()
    -> log_photo_pose() [for every shot] -> finalize().

    All methods are defensive: if the viz is not ready they become no-ops."""

    def __init__(self, cfg, K, T_c2g=None, euler_order="ZYX"):
        self.K = np.asarray(K, float)
        # PIPELINE hand-eye (default.yaml[acquisition], referred to the controller
        # flange/tool0) and detected Euler convention: used to draw the
        # live camera with the SAME calibration that drives the robot (otherwise the
        # viz would use the hand-eye of the rerun-viz config.yaml, which is a
        # DIFFERENT calibration -> camera rotated with respect to the real photos).
        self.pipeline_handeye = None if T_c2g is None else np.asarray(T_c2g, float)
        self.euler_order = str(euler_order or "ZYX")
        vcfg = (cfg.get("viz") or {}) if isinstance(cfg, dict) else {}
        self.enabled = bool(vcfg.get("enable", True))
        self.prelude_s = float(vcfg.get("prelude_s", DEFAULT_PRELUDE_S))
        tol = vcfg.get("target_tol_mm", DEFAULT_TARGET_TOL_MM)
        self.target_tol_mm = np.asarray(tol, float).ravel()[:3]
        self.poll_hz = int(vcfg.get("poll_hz", DEFAULT_POLL_HZ))
        self.memory_limit = str(vcfg.get("memory_limit", DEFAULT_MEMORY_LIMIT))
        self.frustum_len_m = float(vcfg.get("frustum_len_m", DEFAULT_FRUSTUM_LEN_M))
        self.viz_repo = os.path.normpath(vcfg.get("repo_dir", DEFAULT_VIZ_REPO))
        self.show_camera_frame = bool(vcfg.get("show_camera_frame", True))
        self.show_collision_boxes = bool(vcfg.get("show_collision_boxes", True))
        from rerun_hub import CAM_FRUSTUM_M          # same frustum as the live viewer
        self.cam_pinhole_distance_m = float(vcfg.get("camera_pinhole_distance_m", CAM_FRUSTUM_M))

        # camera+adapter box (physical dimensions) and floor height: SINGLE
        # source of truth = default.yaml[acquisition] (camera_box: / collision.floor_margin_mm),
        # NOT the rerun-viz project config.yaml (a different calibration/
        # geometry, used only for URDF/mesh/code).
        self.camera_box_cfg = cfg.get("camera_box") if isinstance(cfg, dict) else None
        self.cfg = cfg if isinstance(cfg, dict) else {}
        ccfg = (cfg.get("collision") or {}) if isinstance(cfg, dict) else {}
        self.floor_margin_mm = float(ccfg.get("floor_margin_mm", 15.0))

        cam = cfg.get("camera", {}) if isinstance(cfg, dict) else {}
        self.img_w = int(cam.get("width", 1280))
        self.img_h = int(cam.get("height", 800))

        # runtime state
        self.ready = False
        self.rr = None
        self.viz = None                 # rerun_viz module (local)
        self.col = None                 # collision_fr5 module (local)
        self.urdf_tree = None
        self.col_model = None
        self.robot_name = None          # e.g. "fairino5_v6_robot"
        self.robot_viz = None           # second robot connection (read-only)
        self._stop = threading.Event()
        self._thread = None
        self._n_photo = 0
        self._revealed = False
        self._cam = None                # live camera stream (attach_camera)
        self._cam_thread = None
        self._state = {}
        self._state_lock = threading.Lock()
        self._t_shot = 0.0
        self._aruco = None
        self._upright = None             # rerun_hub.UprightView (set with the hub)
        self.hub = None

    # ------------------------------------------------------------------ setup
    def _configure_viz_globals(self, viz, col, urdf_path):
        """Sets the collision_fr5/rerun_viz parameters. ALL parameters
        (hand-eye, camera box dimensions, floor height, display toggles)
        come from default.yaml[acquisition]: the rerun-viz/ project config.yaml provides
        ONLY assets/code (URDF, meshes, collision_fr5.py), never numeric values —
        if default.yaml[acquisition] does not specify 'camera_box:' that config.yaml remains a
        convenience fallback (backward compatibility), but it is no longer the expected source."""
        # hand-eye: prefer the PIPELINE one (default.yaml[acquisition]) so the live camera
        # matches the real photo poses.
        if self.pipeline_handeye is not None:
            T_c2g = self.pipeline_handeye
            print("[viz] live camera: using the default.yaml[acquisition] hand-eye "
                  f"(euler {self.euler_order}); wrist3->flange offset calibrated at runtime")
        else:
            T_c2g = self._fallback_camera_box()["T_cam2gripper"]

        # what is on the flange (acquisition.end_effector; None = camera box only)
        import end_effector
        ee = end_effector.from_cfg(self.cfg)
        end_effector.apply_to_collision_module(col, ee)
        CB = self.camera_box_cfg
        if CB is None and end_effector.uses_camera_box(ee):
            CB = self._fallback_camera_box()

        # collision_fr5: camera FK + end-effector geometry of the live robot
        col.URDF_PATH = urdf_path
        col.MIN_Z_MM = self.floor_margin_mm
        col.EULER_ORDER = self.euler_order
        col.T_CAM2GRIPPER_MM = T_c2g.copy()
        if CB is not None:
            col.CAM_BOX_L_MM = float(CB["length_mm"])
            col.CAM_BOX_W_MM = float(CB["width_mm"])
            col.CAM_BOX_H_MM = float(CB["height_mm"])
            col.SUPPORT_EXTENSION_MM = float(CB["support_extension_mm"])
            col.CAM_BOX_MARGIN_MM = float(CB.get("collision_margin_mm",
                                                  CB.get("margin_mm", 10.0)))
        tip = None if ee is None else ee.get("probe_tip_flange_mm")
        viz.PROBE_TIP_FLANGE_M = None if tip is None else np.asarray(tip, float) / 1000.0
        viz.PROBE_TIP_FLANGE_R = None if ee is None else ee.get("probe_tip_flange_R")
        viz.PROBE_STL_TIP_FLANGE_T = end_effector.stl_tip_T_m(ee)
        if ee is not None:
            print(f"[viz] end effector: {end_effector.describe(ee)}")

        # rerun_viz: only what _log_camera_frame needs
        viz.URDF_PATH = urdf_path
        viz.MIN_Z_MM = self.floor_margin_mm
        viz.T_CAM2GRIPPER = T_c2g.copy()
        viz.POLL_HZ = self.poll_hz
        # no camera frustum when the mount carries no camera (probe only)
        viz.SHOW_CAMERA_FRAME = self.show_camera_frame and (ee is None or ee.get("camera") is not None)
        viz.SHOW_COLLISION_BOXES = self.show_collision_boxes
        viz.CAM_PINHOLE_DISTANCE_M = self.cam_pinhole_distance_m
        # pinhole panel intrinsics: use the REAL pipeline ones if available
        import rerun_hub
        sc = rerun_hub.LIVE_SCALE                 # live images are logged scaled
        viz.PINHOLE_K = rerun_hub.scaled_K(self.K, sc)
        viz.PREF_W = int(round(self.img_w * sc))
        viz.PREF_H = int(round(self.img_h * sc))

    def _fallback_camera_box(self):
        """Fallback ONLY if default.yaml[acquisition] does not define 'camera_box:' (backward compat):
        reads the box dimensions (and the hand-eye, if pipeline_handeye is missing) from
        the rerun-viz/ project config.yaml."""
        import yaml
        cfg_path = os.path.join(self.viz_repo, "config.yaml")
        with open(cfg_path, encoding="utf-8") as f:
            vc = yaml.safe_load(f) or {}
        CB = dict(vc.get("camera_box", {}))
        CB["T_cam2gripper"] = np.array(CB["T_cam2gripper"], dtype=float)
        print("[viz] warning: 'camera_box:' missing in default.yaml "
              f"(acquisition.camera.<type>.camera_box), using {cfg_path} (add it to "
              "remove this dependency)")
        return CB

    def start(self, centroid_mm):
        """Initialises Rerun, opens the viewer, prepares the URDF (robot hidden) and
        logs the target cube. Idempotent-safe: on error -> self.ready=False."""
        if not self.enabled:
            print("[viz] disabled (viz.enable=false)")
            return
        try:
            if self.viz_repo not in ("", None):
                src = os.path.join(self.viz_repo, "src")
                if os.path.isdir(src) and src not in sys.path:
                    sys.path.append(src)          # APPENDED: the local rerun_viz takes priority
            import rerun as rr
            import rerun.blueprint as bp
            import rerun_viz as viz             # local (spectra/acquisition/rerun_viz.py)
            import collision_fr5 as col         # local (spectra/acquisition/collision_fr5.py)
            self._bp = bp

            urdf_path = os.path.join(self.viz_repo, "fairino_description",
                                     "urdf", "fairino5_v6.urdf")
            self._configure_viz_globals(viz, col, urdf_path)

            # URDF meshes resolved via ROS_PACKAGE_PATH -> folder containing fairino_description/
            cur = os.environ.get("ROS_PACKAGE_PATH", "")
            parts = [p for p in cur.split(os.pathsep) if p]
            if self.viz_repo not in parts:
                os.environ["ROS_PACKAGE_PATH"] = os.pathsep.join([self.viz_repo] + parts)

            viz._check_urdf_meshes(urdf_path)     # SystemExit if the STL files are missing
            import rerun_hub as _hub
            viz._check_urdf_meshes(_hub.robot_view_urdf(urdf_path))

            self.rr, self.viz, self.col = rr, viz, col
            # initial blueprint already WITHOUT the robot (phase 1): no robot flash
            # at startup. robot_name deterministic from the URDF (<robot name=...>).
            self.robot_name = "fairino5_v6_robot"
            import rerun_hub
            self.hub = rerun_hub
            self._upright = rerun_hub.UprightView()
            reuse = rerun_hub.viewer_running()
            rerun_hub.connect(self._blueprint(), memory_limit=self.memory_limit)
            # previous acquisition / preview in the shared recording: cleared
            for ent in (f"{viz.WORLD_ROOT}/acq", "captures", f"{viz.WORLD_ROOT}/aruco",
                        f"{viz.WORLD_ROOT}/camera/image"):
                rr.log(ent, rr.Clear(recursive=True))
            print(f"[viz] {'reusing the open Rerun viewer' if reuse else 'viewer opened'} "
                  f"(RAM cap {self.memory_limit}); acquisition layout")
            if self.cfg.get("_dry_run"):
                rr.set_time("plan", sequence=0)

            # drawn: painted URDF if generated (stale / collision meshes
            # blanked); urdf_path (plain) stays the collision model's
            self.urdf_tree = rerun_hub.log_robot(rr, urdf_path, prefix=viz.WORLD_ROOT)
            self.robot_name = self.urdf_tree.name

            try:
                self.col_model = col.FR5CollisionModel(
                    urdf_path=urdf_path,
                    mesh_root=os.path.join(self.viz_repo, "fairino_description"),
                    verbose=False)
            except Exception as exc:
                print(f"[viz] warning: collision model not loaded ({exc}); "
                      "robot camera/collision box disabled")
                self.col_model = None

            rerun_hub.log_floor(rr, viz.WORLD_ROOT)     # same plate as the live viewer

            self._log_target_cube(centroid_mm)    # cube + tolerances (persistent)
            self.ready = True
            print(f"[viz] scene ready: prelude phase {self.prelude_s:.1f}s "
                  "(generated poses + target cube)")
        except SystemExit as exc:
            print(f"[viz] warning: viz disabled ({exc}); acquiring without viewer")
            self.ready = False
        except Exception as exc:
            print(f"[viz] warning: viz init failed ({exc}); acquiring without viewer")
            self.ready = False

    # ---------------------------------------------------------------- helpers
    def _base_frame(self):
        return self.rr.CoordinateFrame("base_link")

    def _blueprint(self, show_robot=True, timeline=None):
        """The shared cell layout (rerun_hub.cell_blueprint) in its acquisition
        flavour. The robot and the live camera are ALWAYS visible."""
        return self.hub.cell_blueprint(acquisition=True)

    def _hide_robot(self):
        """No-op: the robot stays visible in every phase (kept for callers)."""

    def _show_robot(self):
        """No-op: the robot is always shown (kept for callers)."""

    def _log_target_cube(self, centroid_mm):
        """Target cube at the centroid with half-sides = tolerances (mm->m)."""
        try:
            c = np.asarray(centroid_mm, float).ravel()[:3] / 1000.0
            half = self.target_tol_mm / 1000.0
            base = f"{self.viz.WORLD_ROOT}/acq/target"
            self.rr.log(
                f"{base}/cube",
                self._base_frame(),
                self.rr.Boxes3D(
                    centers=[c.tolist()],
                    half_sizes=[half.tolist()],
                    colors=[COLOR_CUBE],
                    fill_mode=self.rr.components.FillMode.Solid,
                    radii=0.0015,
                    labels=["target +/- tolerances"],
                ),
                static=False,
            )
            self.rr.log(
                f"{base}/centroid",
                self._base_frame(),
                self.rr.Points3D([c.tolist()], colors=[COLOR_CENTROID],
                                 radii=POINT_RADIUS_M),
                static=False,
            )
        except Exception as exc:
            print(f"[viz] warning: target cube not logged ({exc})")

    def show_phantom(self, phantom):
        """Validation phantom (cassette + target STL) where the bootstrap markers
        place it, in the base frame (mm -> m). From
        acquire.validation_phantom_in_base."""
        if not self.ready:
            return
        try:
            v = np.asarray(phantom["vertices_mm"], float) / 1000.0
            self.rr.log(
                f"{self.viz.WORLD_ROOT}/acq/phantom/{phantom['name']}",
                self._base_frame(),
                self.rr.Mesh3D(vertex_positions=v,
                               triangle_indices=np.asarray(phantom["faces"]),
                               albedo_factor=COLOR_PHANTOM),
                static=False,
            )
            # the phantom replaces the red target cube + centroid
            self.rr.log(f"{self.viz.WORLD_ROOT}/acq/target", self.rr.Clear(recursive=True),
                        static=False)
            print(f"[viz] phantom {phantom['name']} shown ({phantom['file']}, "
                  f"corner RMS {phantom['rms_mm']:.1f} mm)")
        except Exception as exc:
            print(f"[viz] warning: phantom not logged ({exc})")

    def _log_frustum(self, entity, T_cam2base_mm, color, static=False, label=None):
        try:
            strips, cam_pos = _frustum_strips_m(
                T_cam2base_mm, self.K, self.img_w, self.img_h, self.frustum_len_m)
            self.rr.log(
                f"{entity}/frustum",
                self._base_frame(),
                self.rr.LineStrips3D(strips, colors=[color] * len(strips),
                                     radii=FRUSTUM_RADIUS_M),
                static=static,
            )
            kwargs = dict(colors=[color], radii=POINT_RADIUS_M)
            if label is not None:
                kwargs["labels"] = [label]
            self.rr.log(f"{entity}/pos", self._base_frame(),
                        self.rr.Points3D([cam_pos], **kwargs), static=static)
        except Exception:
            pass

    # -------------------------------------------------------------- phase 1
    def show_pose_preview(self, poses, safe_mask=None):
        """Logs the frustums of ALL generated poses (phase 1).

        safe_mask: optional list of bools, same order/length as 'poses'
        (e.g. from the collision guard: config_safe() for each pose). False poses
        are drawn in RED instead of the default blue -> at a glance,
        before even moving the robot, you see which poses would be
        discarded/skipped during execution."""
        if not self.ready:
            return
        try:
            base = f"{self.viz.WORLD_ROOT}/acq/preview"
            strips_all, pts_all, strip_colors, pt_colors = [], [], [], []
            n_unsafe = 0
            for i, wp in enumerate(poses):
                T = wp.get("cam_T_base")
                if T is None:
                    continue
                safe = True if safe_mask is None else bool(safe_mask[i])
                color = COLOR_PREVIEW if safe else COLOR_PREVIEW_UNSAFE
                if not safe:
                    n_unsafe += 1
                strips, cam_pos = _frustum_strips_m(
                    T, self.K, self.img_w, self.img_h, self.frustum_len_m)
                strips_all.extend(strips)
                strip_colors.extend([color] * len(strips))
                pts_all.append(cam_pos)
                pt_colors.append(color)
            if strips_all:
                self.rr.log(f"{base}/frustums", self._base_frame(),
                            self.rr.LineStrips3D(strips_all, colors=strip_colors,
                                                 radii=FRUSTUM_RADIUS_M))
                self.rr.log(f"{base}/positions", self._base_frame(),
                            self.rr.Points3D(pts_all, colors=pt_colors,
                                             radii=POINT_RADIUS_M))
            msg = f"[viz] phase 1: showing {len(pts_all)} generated poses"
            if safe_mask is not None:
                msg += f" ({n_unsafe} unsafe, in red)"
            print(msg)
        except Exception as exc:
            print(f"[viz] warning: pose preview not logged ({exc})")

    def show_plan_playback(self, q_start, poses, forward_kin, check=None, steps=10):
        """Preview only (the robot does not move): the robot with its end effector
        goes through the planned sequence on the `plan` timeline - start pose ->
        [pose above the sample] -> pose 1 -> ..., joint-space interpolation like
        MoveJ, `steps` frames per move. Scrub the timeline to look at the end
        effector against the arm, the floor and the sample. check(q) -> (ok,
        reasons) (CollisionGuard.config_safe): the frames that fail get a red
        point with the reasons at the flange."""
        if not self.ready or self.urdf_tree is None or not poses:
            return
        try:
            rr, viz = self.rr, self.viz
            if self.col_model is not None:
                # wrist3 -> flange offset, as in begin_robot_phase (here from the FK)
                self.col_model.verbose = False
                self.col_model.validate_tcp(q_start, forward_kin(q_start), set_tool=True)
            seq = [(list(map(float, q_start)), "start")]
            for i, wp in enumerate(poses, 1):
                for q in wp.get("via") or []:
                    seq.append((list(map(float, q)), f"above the sample -> {i}"))
                seq.append((list(map(float, wp["joints"])),
                            f"{i}: {wp['layer']} az={wp['azim_deg']:.0f}"))
            frames = [(np.asarray(seq[0][0]), seq[0][1])]
            for (q0, _), (q1, label) in zip(seq[:-1], seq[1:]):
                q0, q1 = np.asarray(q0), np.asarray(q1)
                frames += [(q0 + (q1 - q0) * s / steps, label if s == steps else None)
                           for s in range(1, steps + 1)]
            w = viz.WORLD_ROOT
            n_bad = 0
            for k, (q, label) in enumerate(frames):
                rr.set_time("plan", sequence=k)
                viz._log_joint_transforms(self.urdf_tree, q)
                if self.col_model is not None and viz.SHOW_CAMERA_FRAME:
                    viz._log_camera_frame(self.col_model, q)
                if self.col_model is not None:
                    viz._log_tool(self.col_model)
                if self.col_model is not None and viz.SHOW_COLLISION_BOXES:
                    viz._log_collision_boxes(self.col_model, q)
                fk = forward_kin(q)
                p = (np.asarray(fk[:3], float) / 1000.0).tolist() if fk else None
                if label is not None and p is not None:
                    rr.log(f"{w}/plan/pose", self._base_frame(),
                           rr.Points3D([p], colors=[COLOR_PHOTO], radii=POINT_RADIUS_M,
                                       labels=[label]))
                ok, reasons = check(list(q)) if check is not None else (True, [])
                if not ok and p is not None:
                    n_bad += 1
                    rr.log(f"{w}/plan/collision", self._base_frame(),
                           rr.Points3D([p], colors=[COLOR_PREVIEW_UNSAFE],
                                       radii=3 * POINT_RADIUS_M, labels=["; ".join(reasons)]))
                else:
                    rr.log(f"{w}/plan/collision", rr.Clear(recursive=False))
            self.rr.send_blueprint(self._blueprint(show_robot=True, timeline="plan"),
                                   make_active=True)
            print(f"[viz] planned sequence on the `plan` timeline: {len(seq)} configurations, "
                  f"{len(frames)} frames" + (f", {n_bad} in collision (red point)"
                                             if check is not None else ""))
        except Exception as exc:
            print(f"[viz] warning: planned sequence not shown ({exc})")

    def wait_prelude(self):
        """Waits VIZ_PRELUDE_S seconds (robot still idle)."""
        if not self.ready:
            return
        t0 = time.time()
        while time.time() - t0 < self.prelude_s:
            time.sleep(0.05)

    # -------------------------------------------------------------- phase 2
    def begin_robot_phase(self, ip):
        """Phase 2 SETUP (without showing the robot yet): opens the second
        read-only robot connection, calibrates the camera offset and starts the
        thread that animates the URDF from the live joints. The robot stays HIDDEN
        (the generated poses stay visible) until reveal_robot() is called -> so the
        robot appears ONLY when it really starts moving."""
        if not self.ready:
            return
        # second robot connection (the SDK XML-RPC ServerProxy objects are not thread-safe:
        # motion and joint reads must use separate sockets).
        try:
            from fairino import Robot
            from spectra import robot_link
            self.robot_viz = robot_link.connect(ip, need_state=True, robot_module=Robot)
            ok, joints0 = self._read_joints(self.robot_viz)
            if not ok:
                print("[viz] warning: the second robot connection cannot read the joints; "
                      "URDF not animated (acquisition ok)")
                self.robot_viz = None
        except Exception as exc:
            print(f"[viz] warning: second robot connection failed ({exc}); static URDF")
            self.robot_viz = None

        # Calibrate the wrist3(URDF)->flange(controller) offset ONCE: this way the
        # live camera = wrist3 @ offset @ hand_eye = TCP_controller @ hand_eye,
        # i.e. the SAME camera pose the pipeline uses for the photos (green
        # frustums). Uses collision_fr5's validate_tcp(set_tool=True).
        if (self.robot_viz is not None and self.col_model is not None
                and self.pipeline_handeye is not None):
            try:
                r = self.robot_viz.GetActualTCPPose(1)
                tcp = list(r[1]) if isinstance(r, (list, tuple)) and len(r) >= 2 else None
                if tcp is not None:
                    res = self.col_model.validate_tcp(joints0, tcp, set_tool=True)
                    off = res["T_offset"][:3, 3] * 1000.0
                    print(f"[viz] live camera calibrated: wrist3->flange offset "
                          f"[{off[0]:.1f}, {off[1]:.1f}, {off[2]:.1f}] mm "
                          f"(residual {res['d_trans_mm']:.1f}mm/{res['d_rot_deg']:.1f}deg)")
            except Exception as exc:
                print(f"[viz] warning: camera offset calibration failed ({exc}); "
                      "live camera placed on wrist3 (correct orientation, "
                      "position off by the tool offset)")

        self._stop.clear()
        self._thread = threading.Thread(target=self._viz_loop, daemon=True)
        self._thread.start()
        print("[viz] phase 2 ready (robot still hidden): it will appear at the first motion")

    def reveal_robot(self):
        """Shows the robot and hides the prelude poses. Call it at the instant
        the robot REALLY starts moving (idempotent)."""
        if not self.ready or self._revealed:
            return
        self._revealed = True
        try:
            self.rr.log(f"{self.viz.WORLD_ROOT}/acq/preview", self.rr.Clear(recursive=True))
            self._show_robot()
            print("[viz] robot shown (motion started); prelude poses hidden")
        except Exception:
            pass

    @staticmethod
    def _read_joints(robot):
        try:
            res = robot.GetActualJointPosDegree(1)
        except Exception:
            return False, None
        if isinstance(res, int):
            return False, None
        err, joints = res
        if err == 0 and joints is not None and len(joints) >= 6:
            return True, [float(x) for x in joints[:6]]
        return False, None

    def _viz_loop(self):
        """Joint angles when they change (|dq| > 0.01 deg): a still robot costs
        nothing. Camera and collision box are fixed to wrist3_link (TF tree):
        logged once."""
        period = 1.0 / max(1, self.poll_hz)
        last, fixed_logged = None, False
        # under the TUI the always-on live viewer already streams the joints and
        # the camera frame from t=0: logging them here too would only fight it
        viewer_owns = self.hub.viewer_owns_robot()
        while not self._stop.is_set():
            t0 = time.time()
            if self.robot_viz is not None:
                ok, joints = self._read_joints(self.robot_viz)
                if ok:
                    try:
                        if not viewer_owns and (last is None or max(
                                abs(a - b) for a, b in zip(joints, last)) > 0.01):
                            self.viz._log_joint_transforms(self.urdf_tree, joints)
                            last = joints
                        if not fixed_logged:
                            if (self.col_model is not None and self.viz.SHOW_CAMERA_FRAME
                                    and not viewer_owns):
                                self.viz._log_camera_frame(self.col_model, joints)
                            if self.col_model is not None:
                                self.viz._log_tool(self.col_model)
                            if self.col_model is not None and self.viz.SHOW_COLLISION_BOXES:
                                self.viz._log_collision_boxes(self.col_model, joints)
                            fixed_logged = True
                    except Exception:
                        pass
            dt = time.time() - t0
            if dt < period:
                time.sleep(period - dt)

    # ------------------------------------------------------- live camera
    def attach_camera(self, cam, aruco=None, D=None):
        """aruco: cfg['aruco'] dict (dictionary, marker_length_mm) -> detected
        markers drawn on the live image and in 3D."""
        if aruco and self.ready and self._aruco is None:
            try:
                self._aruco = self.hub.ArucoOverlay(aruco["dictionary"],
                                                    aruco["marker_length_mm"], self.K, D)
            except Exception as exc:
                print(f"[viz] ArUco overlay off ({exc})")
        self._attach_camera(cam)

    def _attach_camera(self, cam):
        """Streams the camera into the frustum + the "Live camera" view, with a
        border coloured by phase (set_state) and a white flash at each shot.
        Only for cameras with a non-consuming peek() (GC1020C): it never takes
        frames from the acquisition."""
        if not self.ready or not hasattr(cam, "peek") or self._cam_thread is not None:
            return
        self._cam = cam
        self._cam_thread = threading.Thread(target=self._cam_loop, daemon=True,
                                            name="viz-camera")
        self._cam_thread.start()

    def set_state(self, **state):
        """Same keys as the live window: pose, total, layer, azim, phase, saved."""
        if not self.ready:
            return
        with self._state_lock:
            self._state.update(state)
            phase = self._state.get("phase")
        if state.get("phase") == "shot":
            self._t_shot = time.time()
        if "phase" in state:
            try:
                st = self._state
                self.rr.log("status", self.rr.TextLog(
                    f"pose {st.get('pose', '?')}/{st.get('total', '?')}: {phase}"
                    + (f" (saved {st['saved']})" if "saved" in st else ""),
                    level="WARN" if phase == "shot" else "INFO"))
            except Exception:
                pass

    def log_capture(self, img, tag):
        """The image just saved, in the "Last capture" view."""
        if not self.ready or img is None:
            return
        try:
            rr = self.rr
            rr.log("captures/last", self.hub.live_image(img))
            h, w = [int(round(v * self.hub.LIVE_SCALE)) for v in img.shape[:2]]
            rr.log("captures/last/label", rr.Boxes2D(
                array=[0, 0, w, h], array_format=rr.Box2DFormat.XYWH,
                colors=[PHASE_COLORS["saved"]], radii=4, labels=[f"saved img_{tag}"]))
        except Exception:
            pass

    def _cam_loop(self):
        rr, w = self.rr, self.viz.WORLD_ROOT
        period = 1.0 / LIVE_CAMERA_HZ
        last_age = None
        while not self._stop.is_set():
            t0 = time.time()
            try:
                img, age = self._cam.peek()
                if img is not None and age != last_age:
                    last_age = age
                    with self._state_lock:
                        st = dict(self._state)
                    flash = (t0 - self._t_shot) < SHOT_FLASH_S
                    phase = "shot" if flash else st.get("phase", "")
                    color = PHASE_COLORS.get(phase, (200, 200, 200, 255))
                    label = (f"CAPTURE {st.get('pose', '')}/{st.get('total', '')}" if flash
                             else f"{phase}  pose {st.get('pose', '?')}/{st.get('total', '?')}"
                                  f"  saved {st.get('saved', 0)}")
                    sc = self.hub.LIVE_SCALE
                    h, wd = img.shape[:2]
                    n = 0
                    up, U = self._upright, self.hub.UPRIGHT_ORIGIN
                    R = None
                    if self.robot_viz is not None:
                        try:
                            R = self.hub.camera_R_world(
                                list(self.robot_viz.robot_state_pkg.flange_cur_pos),
                                np.asarray(self.viz.T_CAM2GRIPPER, float)[:3, :3])
                        except Exception:
                            R = None
                    up.update(R)
                    if self._aruco is not None:
                        n = self._aruco.log(img, f"{U}/image/aruco", f"{w}/aruco", upright=up)
                        label += f"  ArUco {n}"
                    rr.log(f"{w}/camera/image", rr.CoordinateFrame("camera_image"),
                           self.hub.live_image(img))
                    rr.log(f"{U}/image", up.image(img))
                    rr.log(f"{U}/image/phase",
                           rr.Boxes2D(array=[0, 0, wd * sc, h * sc],
                                      array_format=rr.Box2DFormat.XYWH,
                                      colors=[color], radii=7 if flash else 2.5,
                                      labels=[label]))
            except Exception:
                pass
            dt = time.time() - t0
            self._stop.wait(max(0.0, period - dt))

    def log_photo_pose(self, T_cam2base_mm, tag):
        """Pins the frustum of the FINAL pose (where the photo is about to be taken):
        it stays visible for the rest of the session."""
        if not self.ready:
            return
        self._n_photo += 1
        entity = f"{self.viz.WORLD_ROOT}/acq/photo_poses/p{tag}"
        self._log_frustum(entity, T_cam2base_mm, COLOR_PHOTO,
                          static=False, label=str(tag))

    # -------------------------------------------------------------- phase 3
    def finalize(self):
        """Stops the thread, hides the robot; all acquired poses
        + the target cube remain. The viewer stays open."""
        if not self.ready:
            return
        self._stop.set()
        if self._thread is not None:
            self._thread.join(timeout=2.0)
        if self._cam_thread is not None:
            self._cam_thread.join(timeout=2.0)
            self._cam_thread = None
        if self.robot_viz is not None:
            try:
                self.robot_viz.CloseRPC()
            except Exception:
                pass
            self.robot_viz = None
        print(f"[viz] done: {self._n_photo} acquired poses + target cube stay in the "
              "viewer (robot still shown). Viewer still open.")
