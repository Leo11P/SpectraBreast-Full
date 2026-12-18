# -*- coding: utf-8 -*-
"""Marker frame {M} -> robot base frame {B}: the last link of the pipeline.

{M} is the output frame of vision (markers at z = 0, +Z towards the cameras).
Every view kept by vision after the metric alignment gives one estimate

    B_T_M,i = B_T_F,i . F_T_C . inv(M_T_C,i)

    B_T_F,i  flange pose READ at the shot (poses/pose_XXXX.txt of the acquisition:
             native FK on the actual joints, metres + radians, R = Rz Ry Rx; the
             manifest's flange_cmd is the COMMANDED pose, only reported)
    F_T_C    hand-eye, cam2gripper.txt (mm) of the camera of acquisition.camera.type
             (acquisition.camera.<type>.T_cam2gripper when set; without the file,
             camera_parameters/camera2ee.npy saved with the acquisition)
    M_T_C,i  camera_poses_output_frame.npy (camera -> {M}, metres -> mm)

Views rejected by vision (marker reprojection RMSE above
vision.aruco.max_view_alignment_reproj_rmse_px, 15 px) or with no marker
detected are excluded. Mean: translations averaged, rotations by projecting the
mean matrix on SO(3) (R = U diag(1, 1, det(U V^T)) V^T). Dispersion per view:
displacement of the marker centroid and rotation angle from the mean.

Output (pipeline): <vision run>/T_base_marker.json, and, after registration, the
spectral cloud in {B}: spectral_pointcloud_<sample>_base_xyz.bin (float32 mm,
same rows as the {M} _xyz.bin / _spectra.bin, which are kept):

    p^B = B_T_M . p^M
"""

from __future__ import annotations

import json
import math
import os
import time
from pathlib import Path
from typing import Any, Optional

import numpy as np

T_BASE_MARKER_JSON = "T_base_marker.json"
HE_DIFF_MM, HE_DIFF_DEG = 0.5, 0.2      # hand-eye vs the one of the acquisition: warned above


# ------------------------------------------------------------------ maths ---
def rpy_to_R(roll: float, pitch: float, yaw: float) -> np.ndarray:
    """R = Rz(yaw) Ry(pitch) Rx(roll), radians: the pose_XXXX.txt convention
    (vision ROLLPITCHYAW, acquire._cam_pose_xyzrpy_m_rad)."""
    cr, sr, cp, sp, cy, sy = (math.cos(roll), math.sin(roll), math.cos(pitch),
                              math.sin(pitch), math.cos(yaw), math.sin(yaw))
    Rx = np.array([[1, 0, 0], [0, cr, -sr], [0, sr, cr]])
    Ry = np.array([[cp, 0, sp], [0, 1, 0], [-sp, 0, cp]])
    Rz = np.array([[cy, -sy, 0], [sy, cy, 0], [0, 0, 1]])
    return Rz @ Ry @ Rx


def pose_txt_to_T(path) -> np.ndarray:
    """4x4 (mm) of a pose_XXXX.txt (x y z metres, roll pitch yaw radians)."""
    v = [float(x) for x in Path(path).read_text(encoding="utf-8").split()]
    if len(v) < 6:
        raise ValueError(f"{path}: expected 6 values, got {len(v)}")
    T = np.eye(4)
    T[:3, :3] = rpy_to_R(*v[3:6])
    T[:3, 3] = np.array(v[:3]) * 1000.0
    return T


def project_so3(M: np.ndarray) -> np.ndarray:
    """Rotation closest to M: U diag(1, 1, det(U V^T)) V^T."""
    U, _, Vt = np.linalg.svd(np.asarray(M, float))
    return U @ np.diag([1.0, 1.0, np.sign(np.linalg.det(U @ Vt)) or 1.0]) @ Vt


def rot_angle_deg(R: np.ndarray) -> float:
    return math.degrees(math.acos(max(-1.0, min(1.0, (np.trace(R[:3, :3]) - 1.0) / 2.0))))


def mean_transform(Ts) -> np.ndarray:
    """Mean of rigid transforms: arithmetic mean of the translations, rotation =
    the mean of the matrices projected on SO(3)."""
    Ts = np.asarray(Ts, float)
    T = np.eye(4)
    T[:3, :3] = project_so3(Ts[:, :3, :3].mean(axis=0))
    T[:3, 3] = Ts[:, :3, 3].mean(axis=0)
    return T


def _stats(x) -> dict:
    x = np.asarray(x, float)
    return {"rms": float(np.sqrt(np.mean(x ** 2))), "max": float(x.max()),
            "mean": float(x.mean())} if x.size else {}


def dispersion(Ts, T_mean: np.ndarray, centroid_M: np.ndarray) -> tuple[list, list, dict]:
    """Per view: displacement (mm) of the marker centroid and rotation angle
    (deg) from the mean; with RMS and max."""
    c = np.append(np.asarray(centroid_M, float), 1.0)
    ref = T_mean @ c
    d = [float(np.linalg.norm((T @ c - ref)[:3])) for T in Ts]
    a = [rot_angle_deg(T[:3, :3] @ T_mean[:3, :3].T) for T in Ts]
    return d, a, {"centroid_mm": _stats(d), "rotation_deg": _stats(a)}


def chain(T_base_flange: np.ndarray, T_flange_cam: np.ndarray, T_marker_cam: np.ndarray) -> np.ndarray:
    """B_T_M = B_T_F . F_T_C . inv(M_T_C)."""
    return T_base_flange @ T_flange_cam @ np.linalg.inv(T_marker_cam)


# ----------------------------------------------------------------- inputs ---
def _repo_root() -> Path:
    return Path(__file__).resolve().parents[1]


def _existing(p, roots) -> Optional[Path]:
    if not p:
        return None
    p = Path(p)
    for c in ([p] if p.is_absolute() else [Path.cwd() / p] + [Path(r) / p for r in roots]):
        if c.exists():
            return c
    return None


def acquisition_dirs(vision_dir: Path, data_root=None, sample: Optional[str] = None) -> dict:
    """pose_dir / rgb_dir / camera_params_dir / manifest the vision run used
    (run.json input), else <data_root>/input_vision/<sample>/."""
    roots = [_repo_root()] + ([Path(data_root).parent] if data_root else [])
    inp = {}
    rj = Path(vision_dir) / "run.json"
    if rj.is_file():
        inp = (json.loads(rj.read_text(encoding="utf-8")).get("input") or {})
    pose_dir = _existing(inp.get("pose_dir"), roots)
    if pose_dir is None and data_root and inp.get("pose_dir"):
        parts = Path(str(inp["pose_dir"]).replace("\\", "/")).parts   # run made on another machine
        if "input_vision" in parts:
            cand = Path(data_root).joinpath(*parts[parts.index("input_vision"):])
            pose_dir = cand if cand.is_dir() else None
    if pose_dir is None and data_root and sample:
        cand = Path(data_root) / "input_vision" / sample / "poses"
        pose_dir = cand if cand.is_dir() else None
    if pose_dir is None:
        raise SystemExit(f"[base frame] no pose folder for {vision_dir} (run.json input.pose_dir "
                         f"{inp.get('pose_dir')!r} not found): B_T_F of the views is needed.")
    root = pose_dir.parent
    cam_dir = _existing(inp.get("camera_params_dir"), roots) or root / "camera_parameters"
    man = root / "manifest.json"
    return {"pose_dir": pose_dir, "root": root,
            "camera_params_dir": cam_dir if Path(cam_dir).is_dir() else None,
            "manifest": man if man.is_file() else None}


def hand_eye(acq_cfg: Optional[dict], data_root, cam_params_dir: Optional[Path]) -> dict:
    """F_T_C (mm): acquisition.camera.<type>.T_cam2gripper when set, else
    cam2gripper.txt of that camera's calibration folder, else camera2ee.npy
    of the acquisition. Reports the difference from camera2ee.npy (the hand-eye
    in effect when the sample was acquired)."""
    T, src = None, None
    try:
        from .calibration.common import cameras_module

        cameras = cameras_module()
        cam = cameras.resolve_camera_cfg((acq_cfg or {}).get("camera"))
        if cam.get("T_cam2gripper") is not None:
            T, src = np.asarray(cam["T_cam2gripper"], float), \
                f"acquisition.camera.{cam['type']}.T_cam2gripper"
        else:
            p = Path(data_root) / cameras.calibration_dir_name(cam["type"]) / "output" / \
                "calibration" / "cam2gripper.txt"
            if p.is_file():
                T, src = np.loadtxt(p, dtype=float).reshape(4, 4), str(p)
    except (Exception, SystemExit) as exc:        # no camera section / module: fall back
        print(f"[base frame] hand-eye from the config not available ({exc})")
    at_acq = None
    if cam_params_dir is not None and (Path(cam_params_dir) / "camera2ee.npy").is_file():
        at_acq = np.asarray(np.load(Path(cam_params_dir) / "camera2ee.npy"), float).reshape(4, 4).copy()
        at_acq[:3, 3] *= 1000.0
    if T is None:
        if at_acq is None:
            raise SystemExit("[base frame] no hand-eye: cam2gripper.txt not found and no "
                             "camera_parameters/camera2ee.npy in the acquisition.")
        T, src = at_acq, str(Path(cam_params_dir) / "camera2ee.npy")
    out = {"T_flange_cam_mm": T.tolist(), "source": src}
    if at_acq is not None:
        out["T_flange_cam_acquisition_mm"] = at_acq.tolist()
        out["vs_acquisition_camera2ee"] = {
            "dt_mm": float(np.linalg.norm(T[:3, 3] - at_acq[:3, 3])),
            "drot_deg": rot_angle_deg(T[:3, :3] @ at_acq[:3, :3].T)}
    return out


def _view_has_markers(vision_dir: Path, image_name: str) -> Optional[bool]:
    j = Path(vision_dir) / "aruco_detections" / "json" / (Path(image_name).stem + ".json")
    if not j.is_file():
        return None
    d = json.loads(j.read_text(encoding="utf-8"))
    return int(d.get("num_detections", len(d.get("detections") or []))) > 0


# ---------------------------------------------------------------- compute ---
def compute(vision_dir, acq_cfg: Optional[dict], data_root, sample: Optional[str] = None) -> dict:
    """B_T_M of a vision run, its per-view estimates and their dispersion."""
    vision_dir = Path(vision_dir)
    need = ("reconstruction_metadata.json", "camera_poses_output_frame.npy", "aruco_markers_3d.json")
    missing = [n for n in need if not (vision_dir / n).is_file()]
    if missing:
        raise SystemExit(f"[base frame] {vision_dir}: missing {missing}")
    meta = json.loads((vision_dir / "reconstruction_metadata.json").read_text(encoding="utf-8"))
    if not meta.get("frame"):
        raise SystemExit(f"[base frame] {vision_dir} was made before the output frame was fixed: "
                         "re-run vision on this sample.")
    cams = np.load(vision_dir / "camera_poses_output_frame.npy").astype(np.float64)
    cams[:, :3, 3] *= 1000.0
    aruco = json.loads((vision_dir / "aruco_markers_3d.json").read_text(encoding="utf-8"))
    centers = {int(k): np.asarray(v["center_3d"], float) * 1000.0
               for k, v in aruco["markers"].items() if v.get("center_3d") is not None}
    if not centers:
        raise SystemExit(f"[base frame] {vision_dir}: no marker centre in aruco_markers_3d.json")
    centroid = np.mean(list(centers.values()), axis=0)

    dirs = acquisition_dirs(vision_dir, data_root, sample)
    poses = sorted(dirs["pose_dir"].glob("pose_*.txt"))         # vision pairs them by sorted order
    rej = meta.get("view_rejection") or {}
    kept = rej.get("kept_original_indices")
    if kept is None:
        kept = list(range(len(cams)))
    if len(kept) != len(cams):
        raise SystemExit(f"[base frame] {vision_dir}: {len(cams)} camera poses but "
                         f"{len(kept)} kept views in reconstruction_metadata.json")
    n_all = int(meta.get("num_images") or len(poses))
    if len(poses) != n_all:
        raise SystemExit(f"[base frame] {len(poses)} pose files in {dirs['pose_dir']} but vision "
                         f"had {n_all} images: cannot pair the views")
    canon = sorted(p.name for p in (vision_dir / "inputs_exif_canonical").glob("*")
                   if p.suffix.lower() in (".png", ".jpg", ".jpeg", ".tif", ".tiff")) \
        if (vision_dir / "inputs_exif_canonical").is_dir() else []
    names = canon if len(canon) == n_all else [p.name.replace("pose_", "img_").replace(".txt", ".png")
                                               for p in poses]
    cmd = {}
    if dirs["manifest"] is not None:
        for e in json.loads(dirs["manifest"].read_text(encoding="utf-8")):
            if e.get("pose_txt") and e.get("flange_cmd") is not None:
                cmd[Path(e["pose_txt"]).name] = e["flange_cmd"]

    he = hand_eye(acq_cfg, data_root, dirs["camera_params_dir"])
    T_fc = np.asarray(he["T_flange_cam_mm"], float)
    per_err = rej.get("per_view_reproj_rmse_px") or {}
    thr = rej.get("max_view_alignment_reproj_rmse_px")

    views, excluded, Ts = [], [], []
    for i in range(n_all):
        if i not in kept:
            e = per_err.get(str(i))
            why = (f"rejected by vision: marker RMSE {e:.1f} px > {thr} px" if e is not None
                   else "rejected by vision (no marker / alignment)")
            excluded.append({"original_index": i, "image": names[i], "pose_txt": poses[i].name,
                             "reason": why})
    for k, i in enumerate(kept):
        i = int(i)
        if _view_has_markers(vision_dir, names[i]) is False:
            excluded.append({"original_index": i, "image": names[i], "pose_txt": poses[i].name,
                             "reason": "no marker detected"})
            continue
        T_bf = pose_txt_to_T(poses[i])
        T = chain(T_bf, T_fc, cams[k])
        v = {"view": k, "original_index": i, "image": names[i], "pose_txt": poses[i].name,
             "T_base_marker_mm": T.tolist()}
        if per_err.get(str(i)) is not None:
            v["marker_reproj_rmse_px"] = float(per_err[str(i)])
        if poses[i].name in cmd:                      # read vs commanded flange pose
            from .calibration.common import pose_to_T
            Tc = pose_to_T(cmd[poses[i].name], "ZYX")
            v["read_vs_commanded"] = {"dt_mm": float(np.linalg.norm(T_bf[:3, 3] - Tc[:3, 3])),
                                      "drot_deg": rot_angle_deg(T_bf[:3, :3] @ Tc[:3, :3].T)}
        views.append(v)
        Ts.append(T)
    if not Ts:
        raise SystemExit(f"[base frame] {vision_dir}: no usable view")
    excluded.sort(key=lambda e: e["original_index"])
    T_mean = mean_transform(Ts)
    d, a, disp = dispersion(Ts, T_mean, centroid)
    for v, dv, av in zip(views, d, a):
        v["d_centroid_mm"], v["d_rot_deg"] = dv, av
    diff = he.get("vs_acquisition_camera2ee")
    if diff and (diff["dt_mm"] > HE_DIFF_MM or diff["drot_deg"] > HE_DIFF_DEG):
        # the hand-eye changed after the acquisition: the same chain with the one in
        # effect when the poses were taken, to tell which one fits the views
        T_acq = np.asarray(he["T_flange_cam_acquisition_mm"], float)
        Ts_acq = [chain(pose_txt_to_T(poses[v["original_index"]]), T_acq,
                        cams[v["view"]]) for v in views]
        Tm = mean_transform(Ts_acq)
        he["with_acquisition_camera2ee"] = {"T_base_marker": Tm.tolist(),
                                            "dispersion": dispersion(Ts_acq, Tm, centroid)[2]}
        print(f"[base frame] WARNING: {Path(he['source']).name} differs from the hand-eye of the "
              f"acquisition (camera2ee.npy) by {diff['dt_mm']:.2f} mm / {diff['drot_deg']:.2f} deg "
              "(recalibrated after the acquisition?); dispersion with each one in T_base_marker.json")
    return {
        "T_base_marker": T_mean.tolist(),
        "convention": "p_B = T_base_marker . p_M (mm); {M} = vision output frame (markers at "
                      "z = 0), {B} = robot base",
        "formula": "B_T_M,i = B_T_F,i . F_T_C . inv(M_T_C,i); mean: translations averaged, "
                   "rotation = SO(3) projection of the mean matrix",
        "vision_dir": str(vision_dir),
        "pose_dir": str(dirs["pose_dir"]),
        "flange_pose": "read at the shot (poses/pose_XXXX.txt, FK of the actual joints); "
                       "manifest flange_cmd = commanded, only compared",
        "hand_eye": he,
        "marker_centers_M_mm": {str(k): v.tolist() for k, v in sorted(centers.items())},
        "marker_centroid_M_mm": centroid.tolist(),
        "n_views": len(views), "n_excluded": len(excluded),
        "dispersion": disp,
        "views": views,
        "excluded": excluded,
        "created": time.strftime("%Y-%m-%d %H:%M:%S"),
    }


def write(vision_dir, result: dict) -> Path:
    p = Path(vision_dir) / T_BASE_MARKER_JSON
    p.write_text(json.dumps(result, indent=2), encoding="utf-8")
    return p


def describe(r: dict) -> str:
    d = r["dispersion"]
    return (f"{r['n_views']} views ({r['n_excluded']} excluded); dispersion: marker centroid "
            f"RMS {d['centroid_mm']['rms']:.2f} / max {d['centroid_mm']['max']:.2f} mm, "
            f"rotation RMS {d['rotation_deg']['rms']:.3f} / max {d['rotation_deg']['max']:.3f} deg")


def load(vision_dir) -> Optional[dict]:
    p = Path(vision_dir) / T_BASE_MARKER_JSON
    return json.loads(p.read_text(encoding="utf-8")) if p.is_file() else None


def ensure(cfg, vision_dir, *, recompute: bool = True) -> dict:
    """T_base_marker.json of the vision run (computed and written; with
    recompute=False an existing file is read as it is)."""
    if not recompute:
        r = load(vision_dir)
        if r is not None:
            return r
    r = compute(vision_dir, cfg.acquisition, cfg.data_root, cfg.sample_name)
    p = write(vision_dir, r)
    print(f"[base frame] {p}: {describe(r)}")
    return r


# ------------------------------------------------------- spectral cloud ---
def transform_spectral_cloud(reg_dir, sample: str, T_base_marker, chunk: int = 1_000_000) -> Optional[Path]:
    """spectral_pointcloud_<sample>_xyz.bin ({M}, mm) -> ..._base_xyz.bin ({B}, mm),
    same rows (the spectra stay in _spectra.bin). None when there is no cloud."""
    base = Path(reg_dir) / f"spectral_pointcloud_{sample}"
    src, meta = Path(f"{base}_xyz.bin"), Path(f"{base}_meta.npy")
    if not (src.is_file() and meta.is_file()):
        return None
    n = int(np.load(meta)[0])
    T = np.asarray(T_base_marker, float)
    R, t = T[:3, :3].astype(np.float64), T[:3, 3]
    dst = Path(f"{base}_base_xyz.bin")
    x = np.memmap(src, dtype=np.float32, mode="r", shape=(n, 3))
    y = np.memmap(dst, dtype=np.float32, mode="w+", shape=(n, 3))
    for s in range(0, n, chunk):
        y[s:s + chunk] = (x[s:s + chunk].astype(np.float64) @ R.T + t).astype(np.float32)
    y.flush()
    del x, y
    (Path(f"{base}_base_frame.json")).write_text(json.dumps({
        "xyz_base": dst.name, "xyz_marker": src.name, "rows": n, "units": "mm",
        "T_base_marker": T.tolist(), "equation": "p^B = B_T_M . p^M"}, indent=2), encoding="utf-8")
    return dst


def export_after_registration(cfg, vision_dir, reg_dir, sample: str) -> dict[str, Any]:
    """Pipeline hook (after registration): T_base_marker.json in the vision
    run and the spectral cloud in {B}. Never fatal: a sample without robot
    poses / hand-eye is only reported."""
    try:
        r = ensure(cfg, vision_dir)
    except SystemExit as exc:
        print(f"[base frame] not computed: {exc}")
        return {"skipped": str(exc)}
    except Exception as exc:
        print(f"[base frame] not computed: {type(exc).__name__}: {exc}")
        return {"skipped": f"{type(exc).__name__}: {exc}"}
    out = {"T_base_marker_json": str(Path(vision_dir) / T_BASE_MARKER_JSON),
           "dispersion": r["dispersion"]}
    if reg_dir and os.path.isdir(reg_dir):
        p = transform_spectral_cloud(reg_dir, sample, r["T_base_marker"])
        if p is not None:
            print(f"[base frame] spectral cloud in the robot base: {p}")
            out["spectral_cloud_base"] = str(p)
    return out
