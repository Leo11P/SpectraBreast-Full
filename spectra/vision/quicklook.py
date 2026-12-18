"""Quick look of a vision run in Rerun, the same way as the HF Space one
(spectra/vision/hf_space.py): the run's point cloud, cameras and images in
their own recording ("3D reconstruction" application), and the cloud placed in
the live cell next to the arm, in the robot base frame.

Used when a simba / Mufasa job comes back (spectra/acquisition/remote.py
downloads QUICKLOOK_FILES with the results), and by hand:

    uv run python -m spectra.vision.quicklook RESULTS/<date>/<sample>/<model>/vision \
        [--sample-dir DATA/input_vision/<sample>] [--no-live]

The vision output frame is the ArUco frame (metres). The robot frame comes
from a Sim3 fit of the run's camera centres to the robot camera centres
(flange pose @ camera2ee), as for the HF Space: its scale should be ≈ 1 and
its residual is a check of the camera poses against the robot.
"""
from __future__ import annotations

import json
import time
from pathlib import Path

import numpy as np

#: light copy of cloud.npz written by the vision stage (≈ 15 MB instead of ~200 MB)
PREVIEW_NAME = "cloud_preview.npz"
PREVIEW_MAX_POINTS = 1_000_000
#: what the quick look reads, relative to <model>/vision/ (pulled from simba)
QUICKLOOK_FILES = (PREVIEW_NAME, "camera_poses_output_frame.npy",
                   "intrinsics_original_frame.npy", "reconstruction_metadata.json")
RECORDING_MAX_POINTS = 2_000_000
CELL_ENTITY = "world/scan/vision"


def cloud_file(vision_dir: Path) -> Path | None:
    """The preview cloud, else the full one (runs made before the preview existed)."""
    for name in (PREVIEW_NAME, "cloud.npz"):
        if (Path(vision_dir) / name).exists():
            return Path(vision_dir) / name
    return None


def available(vision_dir: Path) -> bool:
    return (cloud_file(vision_dir) is not None
            and (Path(vision_dir) / "camera_poses_output_frame.npy").exists())


def load(vision_dir: Path, sample_dir: Path):
    """(SpaceScene in the ArUco frame, image paths of its views, K [V,3,3] or
    None, kept original view indices or None, metadata)."""
    from .hf_space import SpaceScene, list_images
    vision_dir = Path(vision_dir)
    d = np.load(cloud_file(vision_dir))
    pts = np.asarray(d["points"], np.float32)
    cols = np.asarray(d["colors"], np.uint8) if "colors" in d else None
    if len(pts) > RECORDING_MAX_POINTS:
        idx = np.random.default_rng(0).choice(len(pts), RECORDING_MAX_POINTS, replace=False)
        pts, cols = pts[idx], (cols[idx] if cols is not None else None)
    poses = np.load(vision_dir / "camera_poses_output_frame.npy").astype(np.float64)
    kp = vision_dir / "intrinsics_original_frame.npy"
    K = np.load(kp).astype(np.float64) if kp.exists() else None
    mp = vision_dir / "reconstruction_metadata.json"
    meta = json.loads(mp.read_text(encoding="utf-8")) if mp.exists() else {}
    images = list_images(Path(sample_dir)) if Path(sample_dir).is_dir() else []
    keep = ((meta.get("view_rejection") or {}).get("kept_original_indices")
            if meta.get("view_rejection") else None)
    if keep is None and len(images) == len(poses):
        keep = list(range(len(images)))
    if keep is not None and (len(keep) != len(poses) or max(keep, default=-1) >= len(images)):
        keep = None                                  # cannot tell which image is which view
    views = [images[i] for i in keep] if keep is not None else []
    sc = SpaceScene(pts, cols, poses, np.zeros(len(poses)))
    return sc, views, K, keep, meta


def run(vision_dir: Path, sample_dir: Path, *, title: str = "", label: str = "3D reconstruction",
        live: bool = True, log=print) -> dict:
    """Logs the quick look; returns a summary (also the Sim3 fit, if any)."""
    from ..acquisition import rerun_hub as hub
    from .hf_space import align_to_robot, log_rerun, log_to_cell, robot_cameras
    vision_dir, sample_dir = Path(vision_dir), Path(sample_dir)
    sc, views, K, keep, meta = load(vision_dir, sample_dir)
    title = title or sample_dir.name
    out = {"points": int(len(sc.points)), "views": int(len(sc.T_scene_cam)),
           "frame": "ArUco (metres)"}
    robot = None
    n_poses = len(list((sample_dir / "poses").glob("pose_*.txt"))) if (sample_dir / "poses").is_dir() else 0
    if keep is not None and n_poses:
        allT = robot_cameras(sample_dir, n_poses)
        if allT is not None and len(allT) > max(keep):
            robot = allT[keep]
            fit = align_to_robot(sc, robot)
            out.update(frame="robot base (metres)", alignment=fit)
            log(f"aligned to the robot poses: Sim3 scale {fit['sim3_scale']:.4f}, camera centres "
                f"{fit['center_err_mm']['median']:.1f} mm median / {fit['center_err_mm']['max']:.1f} "
                f"max, rotations {fit['rotation_err_deg']['median']:.2f}° median")
    if robot is None:
        log("no robot poses matching the views: shown in the ArUco frame, not placed in the cell")
    rrd = vision_dir / "rerun" / "quicklook.rrd"
    rrd.parent.mkdir(parents=True, exist_ok=True)
    model = meta.get("model") or vision_dir.parent.name
    log_rerun(sc, views, K if (K is not None and len(views)) else None, rrd, robot=robot,
              title=f"{title} · {model}", live=live, app=hub.APP_VISION, label=label,
              metric=True)
    out["rrd"] = str(rrd)
    if live and robot is not None:
        try:
            out["in_cell"] = log_to_cell(sc, title, log=log, entity=CELL_ENTITY, label=label)
        except Exception as e:
            log(f"could not place the point cloud in the robot view: {e}")
    return out


def main(argv=None) -> int:
    import argparse
    ap = argparse.ArgumentParser(description="Quick look of a vision run in Rerun")
    ap.add_argument("vision_dir", type=Path, help="RESULTS/<date>/<sample>/<model>/vision")
    ap.add_argument("--sample-dir", type=Path, default=None,
                    help="DATA/input_vision/<sample> (default: from the results path)")
    ap.add_argument("--no-live", action="store_true", help="only write vision/rerun/quicklook.rrd")
    a = ap.parse_args(argv)
    sd = a.sample_dir
    if sd is None:                      # RESULTS/<date>/<sample>/<model>/vision
        sd = Path("DATA") / "input_vision" / a.vision_dir.resolve().parents[1].name
    t0 = time.time()
    r = run(a.vision_dir, sd, live=not a.no_live)
    print(f"quick look done in {time.time() - t0:.1f}s: {r.get('points'):,} points, "
          f"{r.get('views')} views, {r.get('frame')} -> {r.get('rrd')}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
