# -*- coding: utf-8 -*-
"""
end_effector.py
===============
What is mounted on the robot flange, for the collision checks (collision_fr5 /
collision_guard) and for Rerun (rerun_viz / pipeline_viz):
``acquisition.end_effector`` in configs/default.yaml.

    end_effector:
      mount: gc1020c            # gc1020c | probe | gc1020c+probe | realsense | realsense+probe
      stl_dir: STLcomponenti    # relative to data_root (DATA/)
      cad_to_flange: {origin_mm, z_axis, x_axis}   # CAD assembly frame -> flange
      margin_mm: 3.0            # safety distance around the meshes
      ignore_links: [wrist3_link]
      probe_tip_cad_mm: [x, y, z]
      gc1020c_lens_axis_cad_mm: [x, y, z]   # a point on the lens axis (CAD +Z): hand-eye check
      mounts:
        <name>: {camera: gc1020c|realsense|null, probe: bool,
                 meshes: [<stl>, ...], camera_box: bool}

A mount is one or more STL files in the CAD assembly frame (mm), all placed
on the flange with the same ``cad_to_flange`` transform, plus optionally the
camera box of acquisition.camera.<type>.camera_box (placed with the camera
hand-eye: cameras without a CAD model, e.g. the RealSense D456).

Flange frame = the controller's tool 0 (the frame of GetForwardKin / of the
camera hand-eye): origin at the centre of the flange face, Z out of the robot.
``cad_to_flange`` gives, in CAD coordinates, that origin and the directions of
the flange Z and X axes.

No ``end_effector`` section -> None: the callers fall back to the camera box
alone (previous behaviour).

Probe tip: <data_root>/probe_calibration/output/tcp.json (``spectra calibrate
probe``: face centre and frame, z = probe axis) when it exists, else
``probe_tip_cad_mm`` (flange orientation).
"""

import json
import os

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))          # .../spectra/acquisition
REPO_ROOT = os.path.dirname(os.path.dirname(HERE))
CAMERA_TYPES = ("gc1020c", "realsense")
TCP_JSON = os.path.join("probe_calibration", "output", "tcp.json")   # relative to data_root


def calibrated_tip(data_root):
    """(p_face mm, R 3x3) of the probe tip in the flange frame from tcp.json,
    or None when there is no (readable) calibration."""
    path = os.path.join(data_root, TCP_JSON)
    if not os.path.isfile(path):
        return None
    try:
        with open(path, encoding="utf-8") as f:
            d = json.load(f)
        T = np.asarray(d["T_flange_tip"], float)
        return np.asarray(d["p_face_flange_mm"], float).ravel()[:3], T[:3, :3]
    except (OSError, ValueError, KeyError) as e:
        print(f"[end_effector] {path} unreadable ({e}): probe tip from probe_tip_cad_mm")
        return None


def _unit(v, what):
    v = np.asarray(v, float).ravel()[:3]
    n = np.linalg.norm(v)
    if n < 1e-9:
        raise SystemExit(f"[end_effector] {what} is a zero vector")
    return v / n


def cad_to_flange_matrix(c2f):
    """4x4 (mm) taking CAD assembly coordinates to flange coordinates, from
    {origin_mm, z_axis, x_axis} given in CAD coordinates."""
    o = np.asarray(c2f.get("origin_mm", [0, 0, 0]), float).ravel()[:3]
    z = _unit(c2f.get("z_axis", [0, 0, 1]), "cad_to_flange.z_axis")
    x = np.asarray(c2f.get("x_axis", [1, 0, 0]), float).ravel()[:3]
    x = x - z * float(x @ z)                    # orthogonalised on z
    x = _unit(x, "cad_to_flange.x_axis (parallel to z_axis?)")
    y = np.cross(z, x)
    R_flange_in_cad = np.stack([x, y, z], 1)     # columns = flange axes in CAD
    T = np.eye(4)
    T[:3, :3] = R_flange_in_cad.T
    T[:3, 3] = -R_flange_in_cad.T @ o
    return T


def resolve(acq_cfg, camera_type=None, data_root=None):
    """The mount of ``acq_cfg['end_effector']`` (the acquisition section) as a
    plain dict, or None when the section is missing. ``camera_type`` =
    acquisition.camera.type: a mount with another camera is refused."""
    ee = (acq_cfg or {}).get("end_effector") if isinstance(acq_cfg, dict) else None
    if not ee:
        return None
    mount = str(ee.get("mount", "")).strip().lower()
    mounts = {str(k).strip().lower(): (v or {}) for k, v in (ee.get("mounts") or {}).items()}
    if mount not in mounts:
        raise SystemExit(f"[end_effector] mount {mount!r} is not one of {sorted(mounts)} "
                         "(acquisition.end_effector.mounts)")
    m = mounts[mount]
    cam = m.get("camera")
    cam = str(cam).strip().lower() if cam else None
    if cam is not None and cam not in CAMERA_TYPES:
        raise SystemExit(f"[end_effector] mounts.{mount}.camera {cam!r}: use one of {CAMERA_TYPES} or null")
    if cam is not None and camera_type is not None and cam != str(camera_type).lower():
        raise SystemExit(f"[end_effector] mount {mount!r} carries the {cam} camera but "
                         f"acquisition.camera.type is {camera_type!r}: make them agree.")
    root = data_root or os.path.join(REPO_ROOT, "DATA")
    stl_dir = str(ee.get("stl_dir", "STLcomponenti"))
    stl_dir = stl_dir if os.path.isabs(stl_dir) else os.path.join(root, stl_dir)
    T_c2f = cad_to_flange_matrix(ee.get("cad_to_flange") or {})
    bodies = []
    for f in m.get("meshes") or []:
        path = os.path.join(stl_dir, str(f))
        bodies.append({"name": os.path.splitext(os.path.basename(str(f)))[0],
                       "kind": "mesh", "path": path})
    if m.get("camera_box"):
        bodies.append({"name": "camera_box", "kind": "camera_box"})
    if not bodies:
        raise SystemExit(f"[end_effector] mount {mount!r} has no meshes and no camera_box")
    tip, tip_R, tip_src = None, None, None
    if m.get("probe"):
        cal = calibrated_tip(root)
        if cal is not None:
            tip, tip_R = cal
            tip_src = "tcp.json"
        elif ee.get("probe_tip_cad_mm") is not None:
            p = np.append(np.asarray(ee["probe_tip_cad_mm"], float).ravel()[:3], 1.0)
            tip, tip_src = (T_c2f @ p)[:3], "CAD"
    lens = None
    if cam is not None and ee.get(f"{cam}_lens_axis_cad_mm") is not None:
        q = np.append(np.asarray(ee[f"{cam}_lens_axis_cad_mm"], float).ravel()[:3], 1.0)
        lens = (T_c2f @ q)[:3]
    return {
        "mount": mount,
        "lens_point_flange_mm": lens,
        "camera": cam,
        "probe": bool(m.get("probe", False)),
        "bodies": bodies,
        "T_cad2flange_mm": T_c2f,
        "margin_mm": float(ee.get("margin_mm", 3.0)),
        "ignore_links": [str(x) for x in (ee.get("ignore_links") or ["wrist3_link"])],
        "probe_tip_flange_mm": tip,
        "probe_tip_flange_R": tip_R,          # None = flange orientation
        "probe_tip_source": tip_src,          # tcp.json | CAD | None
        "stl_dir": stl_dir,
        "_ee_cfg": ee,
        "_data_root": root,
    }


def stl_tip_T_m(spec):
    """The probe tip from Probe.stl (spectra/calibration/probe.py stl_tip_frame)
    in the flange, 4x4 in metres; None without a probe or when it cannot be
    computed. Cached in ``spec``."""
    if not spec or not spec.get("probe"):
        return None
    if "_stl_tip_T_m" not in spec:
        T = None
        try:
            from spectra.calibration.probe import stl_tip_frame
            T, _ = stl_tip_frame(spec.get("_ee_cfg") or {}, spec.get("_data_root"))
            T = np.array(T, float)
            T[:3, 3] /= 1000.0
        except (Exception, SystemExit) as e:
            print(f"[end_effector] probe STL tip not available ({e})")
            T = None
        spec["_stl_tip_T_m"] = T
    return spec["_stl_tip_T_m"]


def load_bodies(spec):
    """Mesh bodies of a resolved mount, loaded: each mesh body gets
    ``vertices_m`` [N,3] (flange frame, metres) and ``faces`` [M,3]. The
    camera_box body is left as it is (built by collision_fr5 from the hand-eye)."""
    import trimesh

    out = []
    T = np.asarray(spec["T_cad2flange_mm"], float)
    for b in spec["bodies"]:
        b = dict(b)
        if b["kind"] == "mesh":
            if not os.path.isfile(b["path"]):
                raise SystemExit(f"[end_effector] {b['path']} not found "
                                 f"(mount {spec['mount']!r}, acquisition.end_effector.stl_dir)")
            mesh = trimesh.load(b["path"], force="mesh")
            V = np.asarray(mesh.vertices, float) @ T[:3, :3].T + T[:3, 3]
            b["vertices_m"] = V / 1000.0
            b["faces"] = np.asarray(mesh.faces, np.int64)
        out.append(b)
    return out


def from_cfg(cfg):
    """The resolved mount of an acquisition cfg dict: the one acquire.load_config
    stored in cfg['_end_effector'] (None = no end_effector section), else
    resolved here from cfg['end_effector'] (scripts with their own loader)."""
    if not isinstance(cfg, dict):
        return None
    if "_end_effector" in cfg:
        return cfg["_end_effector"]
    cam = cfg.get("camera") if isinstance(cfg.get("camera"), dict) else {}
    return resolve(cfg, cam.get("type"), cfg.get("_data_root"))


def apply_to_collision_module(col, spec):
    """Sets collision_fr5's end-effector globals (before FR5CollisionModel is
    built): the mount's bodies (STL loaded once, cached in ``spec``), margin and
    ignored links; spec None -> camera box only (previous behaviour)."""
    if spec is None:
        col.TOOL_BODIES = None
        return
    if "_loaded" not in spec:
        spec["_loaded"] = load_bodies(spec)
    col.TOOL_BODIES = spec["_loaded"]
    col.TOOL_MARGIN_MM = float(spec["margin_mm"])
    col.TOOL_IGNORE_LINKS = set(spec["ignore_links"])


def uses_camera_box(spec):
    """True when the camera box (acquisition.camera.<type>.camera_box) is needed."""
    return spec is None or any(b["kind"] == "camera_box" for b in spec["bodies"])


def check_camera_vs_hand_eye(spec, T_c2g_mm):
    """Compares the camera of the CAD (lens axis, ``camera_lens_axis_cad_mm``:
    a point on it, the axis along CAD +Z) with the camera hand-eye (camera in
    the flange, mm). Prints the angle between the two optical axes, the
    distance of the hand-eye camera centre from the CAD lens axis and the
    rotation about the flange Z that would make the two agree (a wrong
    ``cad_to_flange.x_axis``). Returns the dict, None when not applicable."""
    if spec is None or spec.get("camera") is None or spec.get("lens_point_flange_mm") is None \
            or T_c2g_mm is None:
        return None
    T = np.asarray(T_c2g_mm, float)
    R = np.asarray(spec["T_cad2flange_mm"], float)[:3, :3]
    axis = R @ np.array([0.0, 0.0, 1.0])                 # CAD lens axis in the flange
    p = np.asarray(spec["lens_point_flange_mm"], float)
    c, zc = T[:3, 3], T[:3, 2]
    ang = float(np.degrees(np.arccos(np.clip(zc @ axis, -1.0, 1.0))))
    v = c - p
    lateral = float(np.linalg.norm(v - axis * (v @ axis)))
    yaw = float(np.degrees(np.arctan2(c[1], c[0]) - np.arctan2(p[1], p[0])))
    yaw = (yaw + 180.0) % 360.0 - 180.0
    out = {"axis_angle_deg": ang, "centre_from_lens_axis_mm": lateral, "yaw_deg": yaw}
    ok = ang < 5.0 and lateral < 10.0
    hint = (f" (about {yaw:+.0f} deg about the flange Z would align them)"
            if min(np.hypot(*c[:2]), np.hypot(*p[:2])) > 10.0 else "")
    print(f"[end_effector] camera CAD vs hand-eye: optical axes {ang:.1f} deg apart, hand-eye "
          f"centre {lateral:.1f} mm from the CAD lens axis -> "
          + ("consistent" if ok else "CHECK acquisition.end_effector.cad_to_flange" + hint))
    return out


def describe(spec):
    parts = [f"{b['name']} ({'STL' if b['kind'] == 'mesh' else 'box from camera_box'})"
             for b in spec["bodies"]]
    tip = spec.get("probe_tip_flange_mm")
    tip_s = "" if tip is None else (f", probe tip [{tip[0]:.1f}, {tip[1]:.1f}, {tip[2]:.1f}] mm "
                                    f"in the flange ({spec.get('probe_tip_source') or 'CAD'})")
    return f"mount {spec['mount']}: " + " + ".join(parts) + tip_s
