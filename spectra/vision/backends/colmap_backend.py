"""COLMAP back-end (``vision.backend: colmap``): classic SfM + MVS.

COLMAP (Schoenberger & Frahm, CVPR 2016; Schoenberger et al., ECCV 2016;
BSD-3-Clause) through its Python bindings pycolmap (wheel ``pycolmap-cuda12``,
CUDA build: GPU SIFT and PatchMatch stereo). The steps are the standard ones:

1. SIFT features, one shared PINHOLE camera (the images reach the back-ends
   already undistorted);
2. exhaustive matching + geometric verification;
3. ``conditioning: none`` / ``k``: incremental mapping (intrinsics estimated /
   fixed to the calibrated ones); ``kpose``: the robot poses and the
   calibrated intrinsics are given and the points are only triangulated
   (COLMAP point_triangulator);
4. image undistortion (identity for PINHOLE) + PatchMatch stereo with
   geometric consistency: one filtered depth map per view.

The per-view point maps are those depth maps (the "network" grid is the image,
or its ``max_image_size`` version), fused as the other back-ends do (voxel
relative to the median depth). COLMAP gives no per-pixel confidence: 1 on
every kept pixel. The scale is COLMAP's (arbitrary; the robot's with
``kpose``): the ArUco markers set it.

Pixel convention: COLMAP puts the centre of the top-left pixel at (0.5, 0.5),
the pipeline (OpenCV) at (0, 0): principal points are shifted by 0.5 px in
and out.

Every image must be registered: the pipeline needs a camera per view, so an
image COLMAP leaves out stops the run (the log names it).
"""

from __future__ import annotations

import os
import shutil
from pathlib import Path

import numpy as np

from ..config import ColmapConfig, ReconstructionConfig
from .common import ImageGeometry, assemble_feedforward, gt_conditioning, invert_rigid
from .types import BackendInputs, RawReconstruction

CACHE_DIR = ".colmap_cache"


def _import_pycolmap():
    try:
        import pycolmap
    except ModuleNotFoundError as exc:
        raise RuntimeError(f"pycolmap is not installed ({exc}): bash Setup_env.sh colmap "
                           "(or uv sync --extra processing --extra colmap in .venv-colmap).") from exc
    return pycolmap


def read_colmap_array(path: Path) -> np.ndarray:
    """COLMAP dense array (.bin of depth_maps / normal_maps): text header
    'width&height&channels&' then float32 in column-major order."""
    with open(path, "rb") as f:
        header, amps = b"", 0
        while amps < 3:
            c = f.read(1)
            if not c:
                raise ValueError(f"{path}: truncated header")
            header += c
            amps += c == b"&"
        w, h, ch = (int(x) for x in header.decode().split("&")[:3])
        data = np.fromfile(f, np.float32)
    arr = data.reshape((w, h, ch), order="F").transpose(1, 0, 2)
    return arr[..., 0] if ch == 1 else arr


def _link_images(image_paths, out_dir: Path) -> list[str]:
    """The images under unique names in one folder (COLMAP reads a folder):
    '<index>_<name>', so the database order is the views' order."""
    out_dir.mkdir(parents=True, exist_ok=True)
    names = []
    for i, src in enumerate(image_paths):
        name = f"{i:04d}_{Path(src).name}"
        dst = out_dir / name
        try:
            os.symlink(Path(src).resolve(), dst)
        except OSError:
            shutil.copy2(src, dst)
        names.append(name)
    return names


def _pinhole_params(K: np.ndarray) -> str:
    """COLMAP PINHOLE 'fx,fy,cx,cy' of an OpenCV K (+0.5 px on the principal point)."""
    return ",".join(repr(float(x)) for x in (K[0, 0], K[1, 1], K[0, 2] + 0.5, K[1, 2] + 0.5))


def _opencv_K(camera) -> np.ndarray:
    """OpenCV K of a COLMAP PINHOLE / SIMPLE_PINHOLE camera."""
    K = np.asarray(camera.calibration_matrix(), dtype=np.float64).copy()
    K[0, 2] -= 0.5
    K[1, 2] -= 0.5
    return K


def _known_pose_reconstruction(pycolmap, db_path: Path, names, T_world_cam):
    """Reconstruction with the database cameras / images and the robot poses
    (the input of COLMAP's point triangulator)."""
    db = pycolmap.Database.open(str(db_path))
    try:
        rec = pycolmap.Reconstruction()
        for cam in db.read_all_cameras():
            rec.add_camera(cam)
        for rig in db.read_all_rigs():
            rec.add_rig(rig)
        frames = {f.frame_id: f for f in db.read_all_frames()}
        images = {im.name: im for im in db.read_all_images()}
        for i, name in enumerate(names):
            im = images[name]
            frame = frames[im.frame_id]
            w2c = invert_rigid(np.asarray(T_world_cam[i], dtype=np.float64))
            frame.rig_from_world = pycolmap.Rigid3d(pycolmap.Rotation3d(w2c[:3, :3]), w2c[:3, 3])
            rec.add_frame(frame)
            rec.add_image(im)
        for fid in frames:
            rec.register_frame(fid)
    finally:
        db.close()
    return rec


def run_colmap(cfg: ReconstructionConfig, inputs: BackendInputs) -> RawReconstruction:
    ccfg: ColmapConfig = cfg.colmap
    pycolmap = _import_pycolmap()
    if not getattr(pycolmap, "has_cuda", False):
        raise RuntimeError("This pycolmap has no CUDA: PatchMatch stereo needs it. Install the "
                           "colmap extra (pycolmap-cuda12) with bash Setup_env.sh colmap.")
    num_views = len(inputs.image_paths)
    if num_views < 2:
        raise RuntimeError("COLMAP back-end needs at least two images.")
    K_gt, T_gt = gt_conditioning(ccfg.conditioning, inputs, "colmap")

    root = Path(inputs.work_dir) if inputs.work_dir is not None else Path.cwd()
    ws = root / CACHE_DIR
    if ws.exists():
        shutil.rmtree(ws)
    img_dir, db_path, sparse_dir, mvs_dir = ws / "images", ws / "database.db", ws / "sparse", ws / "mvs"
    names = _link_images(inputs.image_paths, img_dir)
    sparse_dir.mkdir(parents=True)
    device = pycolmap.Device.auto
    threads = int(ccfg.num_threads)

    # 1. features: one shared PINHOLE camera
    reader = pycolmap.ImageReaderOptions()
    reader.camera_model = "PINHOLE"
    if K_gt is not None:
        reader.camera_params = _pinhole_params(K_gt)
    extraction = pycolmap.FeatureExtractionOptions()
    extraction.max_image_size = int(ccfg.max_image_size) if ccfg.max_image_size > 0 else extraction.max_image_size
    extraction.num_threads = threads
    extraction.sift.max_num_features = int(ccfg.max_num_features)
    print(f"COLMAP ({ccfg.conditioning}): {num_views} images, SIFT ...")
    pycolmap.extract_features(str(db_path), str(img_dir), image_names=names,
                              camera_mode=pycolmap.CameraMode.SINGLE, reader_options=reader,
                              extraction_options=extraction, device=device)
    # 2. exhaustive matching
    matching = pycolmap.FeatureMatchingOptions()
    matching.guided_matching = bool(ccfg.guided_matching)
    matching.num_threads = threads
    print("COLMAP: exhaustive matching ...")
    pycolmap.match_exhaustive(str(db_path), matching_options=matching, device=device)

    # 3. sparse model
    mapper = pycolmap.IncrementalPipelineOptions()
    mapper.num_threads = threads
    mapper.ba_refine_extra_params = False
    if K_gt is not None:
        mapper.ba_refine_focal_length = False
        mapper.ba_refine_principal_point = False
    if T_gt is None:
        print("COLMAP: incremental mapping ...")
        models = pycolmap.incremental_mapping(str(db_path), str(img_dir), str(sparse_dir), options=mapper)
        if not models:
            raise RuntimeError("COLMAP incremental mapping reconstructed nothing.")
        rec = max(models.values(), key=lambda r: r.num_reg_images())
    else:
        print("COLMAP: triangulation on the robot poses ...")
        rec = _known_pose_reconstruction(pycolmap, db_path, names, T_gt)
        (sparse_dir / "0").mkdir()
        rec = pycolmap.triangulate_points(rec, str(db_path), str(img_dir), str(sparse_dir / "0"),
                                          options=mapper, refine_intrinsics=False)
    registered = {im.name for im in rec.images.values() if im.has_pose}
    missing = [n for n in names if n not in registered]
    if missing:
        raise RuntimeError(f"COLMAP registered {num_views - len(missing)}/{num_views} images; "
                           f"not registered: {missing}. The pipeline needs a camera per view.")
    model_dir = sparse_dir / "model"
    model_dir.mkdir()
    rec.write(str(model_dir))
    sparse_info = {"num_points3D": int(rec.num_points3D()),
                   "mean_reprojection_error_px": float(rec.compute_mean_reprojection_error())}
    print(f"COLMAP sparse: {sparse_info['num_points3D']} points, "
          f"reprojection {sparse_info['mean_reprojection_error_px']:.3f} px")

    # 4. dense: undistortion (identity for PINHOLE) + PatchMatch stereo
    undistort = pycolmap.UndistortCameraOptions()
    if ccfg.max_image_size > 0:
        undistort.max_image_size = int(ccfg.max_image_size)
    pycolmap.undistort_images(str(mvs_dir), str(model_dir), str(img_dir), undistort_options=undistort)
    pm = pycolmap.PatchMatchOptions()
    pm.max_image_size = int(ccfg.max_image_size)
    pm.window_radius = int(ccfg.patch_match_window_radius)
    pm.num_iterations = int(ccfg.patch_match_num_iterations)
    pm.geom_consistency = True
    pm.filter = True
    pm.filter_min_num_consistent = int(ccfg.min_consistent_views)
    print("COLMAP: PatchMatch stereo ...")
    pycolmap.patch_match_stereo(str(mvs_dir), options=pm)

    return _assemble(ccfg, inputs, mvs_dir, names, K_gt, T_gt, ws, sparse_info)


def _assemble(ccfg, inputs, mvs_dir: Path, names, K_gt, T_gt, ws: Path, sparse_info: dict) -> RawReconstruction:
    """Depth maps of the undistorted model -> per-view world point maps."""
    import pycolmap
    from PIL import Image

    rec = pycolmap.Reconstruction(str(mvs_dir / "sparse"))
    by_name = {im.name: im for im in rec.images.values()}
    depth, Ks, T_world_cam, geometries, originals = [], [], [], [], []
    for name, path in zip(names, inputs.image_paths):
        im = by_name[name]
        cam = rec.cameras[im.camera_id]
        with Image.open(path) as pil:
            rgb = np.asarray(pil.convert("RGB"), dtype=np.uint8)
        H0, W0 = rgb.shape[:2]
        Wn, Hn = int(cam.width), int(cam.height)
        dpath = mvs_dir / "stereo" / "depth_maps" / f"{name}.geometric.bin"
        d = read_colmap_array(dpath) if dpath.is_file() else np.zeros((Hn, Wn), np.float32)
        if d.shape != (Hn, Wn):
            raise RuntimeError(f"{dpath}: depth map {d.shape[::-1]} != camera {Wn}x{Hn}")
        depth.append(d)
        Ks.append(_opencv_K(cam))
        T_world_cam.append(invert_rigid(np.vstack([np.asarray(im.cam_from_world().matrix()), [0, 0, 0, 1]])))
        sx, sy = Wn / float(W0), Hn / float(H0)
        geometries.append(ImageGeometry(
            original_height=H0, original_width=W0, resized_height=Hn, resized_width=Wn,
            network_height=Hn, network_width=Wn, scale_x=sx, scale_y=sy, crop_left=0.0, crop_top=0.0))
        originals.append(rgb)
    from .common import unproject_depth

    depth = np.stack(depth)
    K_net = np.stack(Ks)
    T_world_cam = np.stack(T_world_cam)
    valid = np.isfinite(depth) & (depth > 0)
    points = unproject_depth(depth, K_net, T_world_cam)
    print(f"COLMAP dense: {int(valid.sum()):,} depth pixels over {len(names)} views")
    raw = assemble_feedforward(
        backend_name="colmap",
        variant=None if ccfg.conditioning == "none" else ccfg.conditioning,
        point_maps=points, valid=valid, confidence=valid.astype(np.float32),
        T_world_cam=T_world_cam, K_network=K_net,
        geometries=geometries, originals=originals,
        voxel_size_rel=ccfg.voxel_size_rel, max_points=ccfg.max_points,
        confidence_percentile=ccfg.confidence_percentile,
        metric_frame=False,
        K_orig=None if K_gt is None else np.repeat(K_gt[None], len(names), 0),
        frame_description="known-poses" if T_gt is not None else "sfm",
        alignment_info={
            "pipeline_variant": "sfm+mvs",
            "conditioning": ccfg.conditioning,
            "gt_poses_used": T_gt is not None,
            "gt_intrinsics_used": K_gt is not None,
            "sparse": sparse_info,
            "dense_valid_pixels": int(valid.sum()),
        },
    )
    raw.cache_dirs = [ws]
    return raw


#: entry point used by the registry (backends/registry.py)
run = run_colmap

__all__ = ["read_colmap_array", "run", "run_colmap"]
