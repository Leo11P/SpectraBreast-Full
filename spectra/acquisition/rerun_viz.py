# -*- coding: utf-8 -*-
"""
rerun_viz.py
=============
Rerun logging helpers for the FR5 robot, used by pipeline_viz.py during an
acquisition: URDF joint transforms, flange camera frame + pinhole, the
end-effector geometry of the collision checks (camera box and/or the CAD meshes
of acquisition.end_effector and the probe tip frame, under world/tool), URDF mesh check (the floor is
rerun_hub.log_floor).

Module-level values below are defaults; pipeline_viz.py overwrites them from
default.yaml[acquisition] before logging. Does NOT import rerun at module
level (lazy imports inside the functions).
"""

import math
import os
import xml.etree.ElementTree as ET

import numpy as np

# ============ defaults (overwritten by pipeline_viz from default.yaml[acquisition]) ============
URDF_PATH = None
POLL_HZ = 15
SHOW_CAMERA_FRAME = True
SHOW_COLLISION_BOXES = True
MIN_Z_MM = 120.0
T_CAM2GRIPPER = np.eye(4)
PINHOLE_K = None                  # 3x3 intrinsics for the live pinhole (None = generic guess)
CAM_PINHOLE_DISTANCE_M = 0.075
COLLISION_EDGE_RADIUS_M = 0.0015  # collision box border (Boxes3D)
PREF_W, PREF_H, PREF_FPS = 1280, 800, 15
PROBE_TIP_FLANGE_M = None         # probe tip in the flange frame (m), None = no probe mounted
PROBE_TIP_FLANGE_R = None         # its orientation (3x3, tcp.json), None = the flange axes
PROBE_STL_TIP_FLANGE_T = None     # the tip from Probe.stl in the flange (4x4, m), None = not drawn
TOOL_MESH_COLOR = [255, 165, 0, 90]   # end-effector CAD meshes (semi-transparent)
PROBE_TIP_AXIS_M = 0.02           # length of the probe tip axes

PACKAGE_PREFIX = "package://fairino_description/"
JOINT_NAMES = ("j1", "j2", "j3", "j4", "j5", "j6")
WORLD_ROOT = "world"  # root of the 3D entities in the Rerun viewer
TOOL_ROOT = f"{WORLD_ROOT}/tool"   # end-effector CAD + probe tip: shown in every cell layout


def rerun_executable():
    """Path of the Rerun viewer bundled with rerun-sdk (rerun_cli/rerun), or None.
    rr.spawn() looks for `rerun` on PATH, which is missing when the venv's
    python is started directly (TUI, IDE): pass this as executable_path."""
    try:
        import rerun_cli
        exe = os.path.join(os.path.dirname(rerun_cli.__file__), "rerun")
        return exe if os.path.exists(exe) else None
    except ImportError:
        return None


def _resolve_mesh_paths(urdf_path):
    """Returns a unique list of absolute paths to the meshes referenced in the URDF."""
    root = ET.parse(urdf_path).getroot()
    mesh_root = os.path.dirname(os.path.dirname(os.path.abspath(urdf_path)))
    seen = set()
    paths = []
    for mesh in root.iter("mesh"):
        fn = mesh.get("filename")
        if not fn:
            continue
        rel = fn.replace(PACKAGE_PREFIX, "")
        full = os.path.normpath(os.path.join(mesh_root, rel))
        if full not in seen:
            seen.add(full)
            paths.append(full)
    return paths


def _check_urdf_meshes(urdf_path):
    """Checks that the URDF and its STL meshes exist; otherwise exits with a clear message."""
    if not os.path.isfile(urdf_path):
        readme = os.path.join(os.path.dirname(urdf_path), "..", "README.md")
        raise SystemExit(
            f"Missing robot URDF (needed by the Rerun visualisation, not in git):\n  - {urdf_path}"
            f"\n\nCopy fairino_description/urdf/ and meshes/ as described in:\n"
            f"  {os.path.normpath(readme)}"
        )
    missing = [p for p in _resolve_mesh_paths(urdf_path) if not os.path.isfile(p)]
    if missing:
        readme = os.path.join(os.path.dirname(urdf_path), "..", "README.md")
        raise SystemExit(
            "Missing URDF meshes (needed by the Rerun visualisation):\n"
            + "\n".join(f"  - {p}" for p in missing[:5])
            + (f"\n  ... and {len(missing) - 5} more" if len(missing) > 5 else "")
            + f"\n\nCopy the STL files into fairino_description/meshes/ as described in:\n"
            f"  {os.path.normpath(readme)}"
        )


def _log_joint_transforms(urdf_tree, joints_deg):
    import rerun as rr

    joint_map = {
        j.name: j
        for j in urdf_tree.joints()
        if j.joint_type in ("revolute", "continuous", "prismatic")
    }
    for name, angle_deg in zip(JOINT_NAMES, joints_deg):
        joint = joint_map.get(name)
        if joint is None:
            continue
        if joint.joint_type == "prismatic":
            value = float(angle_deg) / 1000.0
        else:
            value = math.radians(float(angle_deg))
        # Temporal (non static): /tf_static from log_urdf_to_recording() already
        # holds the zero-pose tree; logging static joint updates conflicts with it.
        rr.log(f"{WORLD_ROOT}/transforms", joint.compute_transform(value), static=False)


def _load_pinhole_intrinsics():
    """fx, fy, cx, cy, width, height (px) for rr.Pinhole."""
    w, h = float(PREF_W), float(PREF_H)
    fx = fy = 0.9 * w
    cx, cy = w / 2.0, h / 2.0
    if PINHOLE_K is not None:
        K = np.asarray(PINHOLE_K, dtype=float)
        fx, fy = float(K[0, 0]), float(K[1, 1])
        cx, cy = float(K[0, 2]), float(K[1, 2])
    return fx, fy, cx, cy, w, h


_LOGGED_MESHES = set()


def _frame_name(name):
    return "ee_" + "".join(c if c.isalnum() else "_" for c in name.lower())


def log_tool(T_flange, meshes, tip_flange_m=None, tip_flange_R=None, stl_tip_T=None):
    """The end-effector as it is mounted (acquisition.end_effector): the CAD
    meshes (probe + flange connector + camera, ...) and the probe tip frame,
    under world/tool. Never hidden by a cell layout (unlike world/collision),
    so the live viewer and the acquisition draw them on the same entities.

    T_flange: the flange (controller tool 0) in wrist3_link (4x4, m).
    meshes: [(name, vertices_m [N,3], faces [M,3])] in the flange frame.
    tip_flange_m: probe tip in the flange (m), None = no probe.
    tip_flange_R: its orientation in the flange (3x3, tcp.json), None = the flange axes.
    stl_tip_T: the tip from Probe.stl in the flange (4x4, m): world/tool/probe_stl_tip.
    Meshes are logged once (static); only the transforms are re-logged."""
    import rerun as rr

    T_flange = np.asarray(T_flange, float)
    for name, V, F in meshes:
        frame = _frame_name(name)
        entity = f"{TOOL_ROOT}/{frame[3:]}"
        rr.log(entity, rr.Transform3D(translation=T_flange[:3, 3], mat3x3=T_flange[:3, :3],
                                      parent_frame="wrist3_link", child_frame=frame),
               static=True)
        if frame not in _LOGGED_MESHES:
            # older runs drew it under world/collision (hidden in the live cell)
            rr.log(f"{WORLD_ROOT}/collision/{frame[3:]}", rr.Clear(recursive=True), static=True)
            rr.log(f"{entity}/mesh", rr.CoordinateFrame(frame),
                   rr.Mesh3D(vertex_positions=np.asarray(V, np.float32),
                             triangle_indices=np.asarray(F, np.uint32),
                             albedo_factor=TOOL_MESH_COLOR),
                   static=True)
            _LOGGED_MESHES.add(frame)
    if tip_flange_m is not None:
        R_tip = np.eye(3) if tip_flange_R is None else np.asarray(tip_flange_R, float)
        T_tip = T_flange @ np.block([[R_tip, np.asarray(tip_flange_m, float).reshape(3, 1)],
                                     [np.zeros((1, 3)), np.ones((1, 1))]])
        entity = f"{TOOL_ROOT}/probe_tip"
        rr.log(entity, rr.Transform3D(translation=T_tip[:3, 3], mat3x3=T_tip[:3, :3],
                                      parent_frame="wrist3_link", child_frame="probe_tip"),
               static=True)
        if "probe_tip" not in _LOGGED_MESHES:
            rr.log(f"{WORLD_ROOT}/collision/probe_tip", rr.Clear(recursive=True), static=True)
            L = PROBE_TIP_AXIS_M
            rr.log(f"{entity}/axes", rr.CoordinateFrame("probe_tip"),
                   rr.Arrows3D(origins=[[0, 0, 0]] * 3, vectors=[[L, 0, 0], [0, L, 0], [0, 0, L]],
                               colors=[[255, 0, 0], [0, 255, 0], [0, 0, 255]],
                               labels=["", "", "probe tip"]),
                   static=True)
            _LOGGED_MESHES.add("probe_tip")
    if stl_tip_T is not None:
        T_s = T_flange @ np.asarray(stl_tip_T, float)
        entity = f"{TOOL_ROOT}/probe_stl_tip"
        rr.log(entity, rr.Transform3D(translation=T_s[:3, 3], mat3x3=T_s[:3, :3],
                                      parent_frame="wrist3_link", child_frame="probe_stl_tip"),
               static=True)
        if "probe_stl_tip" not in _LOGGED_MESHES:
            L = PROBE_TIP_AXIS_M
            rr.log(f"{entity}/axes", rr.CoordinateFrame("probe_stl_tip"),
                   rr.Arrows3D(origins=[[0, 0, 0]] * 3, vectors=[[L, 0, 0], [0, L, 0], [0, 0, L]],
                               colors=[[255, 120, 120], [120, 255, 120], [120, 120, 255]],
                               labels=["", "", "probe stl tip"]),
                   static=True)
            _LOGGED_MESHES.add("probe_stl_tip")


def _log_tool(col_model):
    """log_tool() for the collision model's end effector (mesh bodies, placed
    on the flange with its T_flange2tcp) + PROBE_TIP_FLANGE_M."""
    if not hasattr(col_model, "tool_bodies_in_flange"):
        return
    meshes = [(name, *geom) for name, kind, _T, geom in col_model.tool_bodies_in_flange()
              if kind == "mesh"]
    if meshes or PROBE_TIP_FLANGE_M is not None:
        log_tool(col_model.T_flange2tcp, meshes, PROBE_TIP_FLANGE_M, PROBE_TIP_FLANGE_R,
                 PROBE_STL_TIP_FLANGE_T)


def _log_collision_boxes(col_model, joints_deg):
    """The camera collision box used by the collision checker (FCL), attached
    to wrist3_link (the CAD meshes and the probe tip: _log_tool / log_tool)."""
    import rerun as rr

    del joints_deg  # pose follows wrist3_link via the URDF TF tree
    if hasattr(col_model, "tool_bodies_in_flange"):
        bodies = col_model.tool_bodies_in_flange()
    else:
        T_center, half = col_model.camera_box_in_flange()
        bodies = [("camera_box", "box", T_center, half)]
    for name, kind, T, geom in bodies:
        if kind != "box":
            continue
        frame = _frame_name(name)
        entity = f"{WORLD_ROOT}/collision/{frame[3:]}"
        rr.log(
            entity,
            rr.Transform3D(
                translation=T[:3, 3],
                mat3x3=T[:3, :3],
                # T is the body pose expressed IN wrist3_link (child-in-parent),
                # i.e. the default ParentFromChild relation. NOT from_parent=True,
                # which would invert it (same convention as the URDF joint transforms).
                parent_frame="wrist3_link",
                child_frame=frame,
            ),
        )
        rr.log(
            entity,
            # The box lives in the frame defined by the Transform3D above.
            # Declare it so Rerun resolves the box to base_link; without
            # CoordinateFrame the Boxes3D falls into an implicit frame,
            # which is disconnected -> "No transform path ... to base_link".
            rr.CoordinateFrame(frame),
            rr.Boxes3D(
                half_sizes=np.asarray(geom).tolist(),
                colors=[255, 165, 0, 55],
                fill_mode=rr.components.FillMode.Solid,
                radii=COLLISION_EDGE_RADIUS_M,
                labels=["camera collision"],
            ),
        )


def _log_camera_frame(col_model, joints_deg):
    """Flange-mounted camera: optical frame + red pinhole frustum."""
    import rerun as rr

    del joints_deg  # pose follows wrist3_link via the URDF TF tree
    T_cam = col_model.camera_pose_in_flange()
    fx, fy, cx, cy, w, h = _load_pinhole_intrinsics()
    entity = f"{WORLD_ROOT}/camera"

    rr.log(
        entity,
        rr.Transform3D(
            translation=T_cam[:3, 3],
            mat3x3=T_cam[:3, :3],
            # T_cam is the camera pose expressed IN wrist3_link (child-in-parent),
            # which is exactly the default ParentFromChild relation used by the
            # URDF joint transforms. from_parent=True would invert it and place
            # the frame ~10 cm off (and inconsistent with the point cloud).
            parent_frame="wrist3_link",
            child_frame="camera_optical",
        ),
    )
    rr.log(
        entity,
        rr.Pinhole(
            focal_length=[fx, fy],
            principal_point=[cx, cy],
            width=w,
            height=h,
            camera_xyz=rr.ViewCoordinates.RDF,  # OpenCV / RealSense: +X right, +Y down, +Z fwd
            image_plane_distance=CAM_PINHOLE_DISTANCE_M,
            color=[255, 0, 0, 255],
            # the pinhole projects the image plane (camera_image) into the
            # camera frame; the live image is logged in camera_image
            parent_frame="camera_optical",
            child_frame="camera_image",
        ),
    )
