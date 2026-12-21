"""VGGT-Omega on the public Hugging Face Space (facebook/vggt-omega), for a
quick look only:  `uv run spectra space [--sample S]`.

The Space runs the same checkpoint as ``vision.backend: vggt_omega``
(vggt_omega_1b_512.pt) on a shared ZeroGPU, but returns only a GLB made for
its web viewer: a confidence-filtered, sub-sampled coloured point cloud plus
one cone mesh per camera, the whole scene expressed in the first camera's
frame (OpenGL axes). This module

1. uploads ``DATA/input_vision/<sample>/rgb/*`` to the Space (two API calls:
   upload, reconstruct) and downloads the GLB;
2. recovers each camera pose from its cone (the cone is a fixed template,
   scaled and placed by the camera-to-world matrix: a similarity fit of the
   template to the mesh gives the pose back exactly);
3. optionally puts everything in the robot base frame, in metres: a Sim3 fit
   of the recovered camera centres to the robot camera centres
   (flange pose @ camera2ee), which also gives a rough pose-quality check;
4. logs points, cameras (calibrated K, only to draw the frustums) and the
   images to Rerun, live and to ``scene.rrd``.

What the GLB does NOT contain: per-view depth / point maps, confidence,
predicted intrinsics. So this is NOT a substitute for the vision stage (no
ArUco scale, no surface, no registration): it is a visual check that runs
anywhere, with no GPU and no Mufasa.

Privacy: the images are uploaded to a public Space owned by Meta and stay on
its disk (the demo never deletes them). Send only data that may leave the
institution.
"""
from __future__ import annotations

import json
import os
import time
from dataclasses import dataclass
from pathlib import Path

import numpy as np

SPACE = "facebook/vggt-omega"
IMAGE_EXT = {".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff"}
#: set by the TUI: progress also goes out as `__PHASE__{json}` lines it parses
PHASES = ("connect", "upload", "process", "parse", "align", "visualize", "done")


def phase(log, key: str, text: str, **info) -> None:
    """One progress step: a line for people, plus a machine line for the TUI."""
    from ..progress import phase as _phase
    _phase(key, text, log=log, **info)


def list_images(sample_dir: Path) -> list[Path]:
    rgb = sample_dir / "rgb"
    return sorted(p for p in rgb.iterdir() if p.suffix.lower() in IMAGE_EXT) if rgb.is_dir() else []


# --------------------------------------------------------------------- Space
def reconstruct(image_paths: list[Path], out_glb: Path, *, space: str = SPACE,
                conf_thres: float = 50.0, max_points_k: float = 1000.0,
                token: str | None = None, log=print) -> Path:
    """Uploads the images, runs the Space, saves its GLB to ``out_glb``."""
    try:
        from gradio_client import Client, handle_file
    except ImportError as exc:
        raise RuntimeError("gradio_client is missing: uv sync --extra space") from exc
    import shutil

    conf_thres = float(min(max(conf_thres, 2.0), 100.0))          # the Space's slider limits
    max_points_k = float(min(max(max_points_k, 500.0), 10000.0))
    phase(log, "connect", f"connecting to Hugging Face Space {space} …", space=space)
    client = Client(space, token=token, verbose=False)
    t0 = time.time()
    mb = sum(p.stat().st_size for p in image_paths) / 1e6
    phase(log, "upload", f"sending {len(image_paths)} images ({mb:.1f} MB) to Hugging Face …",
          n=len(image_paths), mb=round(mb, 1))
    _, target_dir, _, msg = client.predict(
        None, [handle_file(str(p)) for p in image_paths], 1.0,
        api_name="/update_gallery_on_upload")
    if not target_dir or target_dir == "None":
        raise RuntimeError(f"upload refused by the Space: {msg}")
    phase(log, "process", f"uploaded in {time.time() - t0:.0f}s; reconstructing on Hugging Face "
          "(shared GPU, may queue), then downloading the result …")
    t1 = time.time()
    glb, msg = client.predict(target_dir, conf_thres, False, False, True, False,
                              max_points_k, api_name="/gradio_demo")
    if not glb:
        raise RuntimeError(f"the Space returned no model: {msg}")
    out_glb.parent.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(glb, out_glb)
    log(f"reconstructed in {time.time() - t1:.0f}s: {msg}")
    return out_glb


# ------------------------------------------------------------- GLB -> poses
def _camera_faces(cone) -> np.ndarray:
    """visual_util.compute_camera_faces of the Space (same faces, same order)."""
    n = len(cone.vertices)
    faces = []
    for face in cone.faces:
        if 0 in face:
            continue
        v1, v2, v3 = face
        a1, a2, a3 = face + n
        b1, b2, b3 = face + 2 * n
        faces += [(v1, v2, a2), (v1, a1, v3), (a3, v2, v3),
                  (v1, v2, b2), (v1, b1, v3), (b3, v2, v3)]
    faces += [(v3, v2, v1) for v1, v2, v3 in faces]
    return np.array(faces)


_TEMPLATE: np.ndarray | None = None


def _cone_template() -> np.ndarray:
    """Vertices of the Space's camera mesh at scene_scale 1, in the camera
    frame (OpenCV axes), as they come out of a GLB: the mesh of
    visual_util.integrate_camera_into_scene with transform = identity, built
    and exported the same way (trimesh merges / drops unused vertices, so
    the order is reproduced rather than assumed)."""
    global _TEMPLATE
    if _TEMPLATE is not None:
        return _TEMPLATE
    import io

    import trimesh
    from scipy.spatial.transform import Rotation

    w, h = 0.05, 0.1
    cone = trimesh.creation.cone(w, h, sections=4)
    rot45 = np.eye(4)
    rot45[:3, :3] = Rotation.from_euler("z", 45, degrees=True).as_matrix()
    rot45[2, 3] = -h
    slight = Rotation.from_euler("z", 2, degrees=True).as_matrix()
    T = np.diag([1.0, -1.0, -1.0, 1.0]) @ rot45
    v = np.concatenate([cone.vertices, 0.95 * cone.vertices, cone.vertices @ slight.T])
    v = v @ T[:3, :3].T + T[:3, 3]
    mesh = trimesh.Trimesh(vertices=v, faces=_camera_faces(cone))
    mesh.visual.face_colors[:, :3] = (255, 0, 0)
    sc = trimesh.Scene()
    sc.add_geometry(trimesh.PointCloud(vertices=np.zeros((1, 3))))
    sc.add_geometry(mesh)
    buf = io.BytesIO(sc.export(file_type="glb"))
    back = trimesh.load(buf, file_type="glb", force="scene")
    meshes = [g for g in back.geometry.values() if isinstance(g, trimesh.Trimesh)]
    _TEMPLATE = np.asarray(meshes[0].vertices, float)
    return _TEMPLATE


def umeyama(src: np.ndarray, dst: np.ndarray, with_scale: bool = True):
    """s, R, t minimising ||dst - (s R src + t)||  (src, dst: [N, 3])."""
    mu_s, mu_d = src.mean(0), dst.mean(0)
    xs, xd = src - mu_s, dst - mu_d
    U, S, Vt = np.linalg.svd(xd.T @ xs / len(src))
    D = np.eye(3)
    if np.linalg.det(U) * np.linalg.det(Vt) < 0:
        D[2, 2] = -1
    R = U @ D @ Vt
    s = float(np.trace(np.diag(S) @ D) / xs.var(0).sum()) if with_scale else 1.0
    return s, R, mu_d - s * R @ mu_s


@dataclass
class SpaceScene:
    points: np.ndarray        # [N, 3] float32, scene frame
    colors: np.ndarray        # [N, 3] uint8
    T_scene_cam: np.ndarray   # [V, 4, 4] camera-to-scene, OpenCV camera axes
    fit_rms: np.ndarray       # [V] residual of the cone fit / camera size (≈0 = exact)


def parse_glb(path: Path) -> SpaceScene:
    """Points + camera poses from the Space's GLB."""
    import trimesh

    scene = trimesh.load(str(path), force="scene")
    template = _cone_template()
    clouds, cams = [], []
    # nodes in creation order: the cloud first, then camera 0, 1, ...
    for node in sorted(scene.graph.nodes_geometry,
                       key=lambda n: (len(n), n)):
        T, gname = scene.graph[node]
        g = scene.geometry[gname]
        v = np.asarray(g.vertices, float) @ T[:3, :3].T + T[:3, 3]
        if isinstance(g, trimesh.PointCloud):
            c = np.asarray(g.colors)[:, :3] if len(getattr(g, "colors", [])) else \
                np.full((len(v), 3), 200, np.uint8)
            clouds.append((v.astype(np.float32), c.astype(np.uint8)))
        else:
            cams.append(v)
    if not clouds:
        raise ValueError(f"{path}: no point cloud in the GLB")
    poses, rms = [], []
    for v in cams:
        if len(v) != len(template):
            raise ValueError(f"{path}: camera mesh with {len(v)} vertices, "
                             f"expected {len(template)} (the Space's GLB format changed?)")
        s, R, t = umeyama(template, v)
        T = np.eye(4)
        T[:3, :3], T[:3, 3] = R, t
        poses.append(T)
        rms.append(np.sqrt(((s * template @ R.T + t - v) ** 2).sum(1).mean()) / max(s * 0.1, 1e-12))
    pts = np.concatenate([c[0] for c in clouds])
    col = np.concatenate([c[1] for c in clouds])
    return SpaceScene(pts, col, np.asarray(poses), np.asarray(rms))


# ------------------------------------------------------------ robot frame
def robot_cameras(sample_dir: Path, n: int):
    """[V, 4, 4] camera-to-base (metres) from poses/ + camera2ee.npy, or None."""
    from scipy.spatial.transform import Rotation

    files = sorted((sample_dir / "poses").glob("pose_*.txt"))
    if len(files) != n:
        return None
    p6 = np.array([np.loadtxt(f) for f in files], float)      # x y z roll pitch yaw
    T = np.tile(np.eye(4), (n, 1, 1))
    T[:, :3, :3] = Rotation.from_euler("ZYX", p6[:, [5, 4, 3]]).as_matrix()
    T[:, :3, 3] = p6[:, :3]
    c2e = sample_dir / "camera_parameters" / "camera2ee.npy"
    if c2e.exists():
        X = np.load(c2e)
        X4 = np.eye(4)
        X4[:X.shape[0], :4] = X
        T = T @ X4
    return T


def align_to_robot(sc: SpaceScene, T_base_cam: np.ndarray) -> dict:
    """Sim3 scene -> robot base from the camera centres; applies it to ``sc``
    in place and returns the fit (scale, centre / rotation errors)."""
    s, R, t = umeyama(sc.T_scene_cam[:, :3, 3], T_base_cam[:, :3, 3])
    S = np.eye(4)
    S[:3, :3], S[:3, 3] = s * R, t
    sc.points = (sc.points @ (s * R).T + t).astype(np.float32)
    T = sc.T_scene_cam.copy()
    T[:, :3, :3] = R @ T[:, :3, :3]
    T[:, :3, 3] = sc.T_scene_cam[:, :3, 3] @ (s * R).T + t
    sc.T_scene_cam = T
    pos_err = np.linalg.norm(T[:, :3, 3] - T_base_cam[:, :3, 3], axis=1)
    rel = np.einsum("nij,nik->njk", T[:, :3, :3], T_base_cam[:, :3, :3])
    rot_err = np.degrees(np.arccos(np.clip((np.trace(rel, axis1=1, axis2=2) - 1) / 2, -1, 1)))
    return {"sim3_scale": s, "sim3": S.tolist(),
            "center_err_mm": {"median": float(np.median(pos_err) * 1e3),
                              "max": float(pos_err.max() * 1e3)},
            "rotation_err_deg": {"median": float(np.median(rot_err)), "max": float(rot_err.max())},
            "per_view_center_err_mm": (pos_err * 1e3).round(2).tolist(),
            "per_view_rotation_err_deg": rot_err.round(3).tolist()}


# ------------------------------------------------------------------ Rerun
CELL_ENTITY = "world/scan/hf_space"
#: every scan source placed in the cell: a new one blanks the others (static
#: data cannot be cleared, it is overwritten with an empty cloud)
CELL_SCAN_ENTITIES = ("world/scan/hf_space", "world/scan/vision")
CELL_MAX_POINTS = 500_000


def log_to_cell(sc: SpaceScene, title: str, log=print, *, entity: str = CELL_ENTITY,
                label: str = "HF Space") -> bool:
    """The robot-aligned point cloud into the CELL recording (the live robot
    view), in the robot base frame: it appears next to the arm. Static and
    replaced by the next result (of any source); hide it from Rerun's entity list."""
    import rerun as rr
    from ..acquisition import rerun_hub as hub
    if not hub.viewer_running():
        return False
    pts, cols = sc.points, sc.colors
    if len(pts) > CELL_MAX_POINTS:                     # keep the live recording light
        idx = np.random.default_rng(0).choice(len(pts), CELL_MAX_POINTS, replace=False)
        pts, cols = pts[idx], (cols[idx] if cols is not None else None)
    rec = rr.RecordingStream(hub.APP_ID, recording_id=hub.RECORDING_ID, send_properties=False)
    rec.connect_grpc(hub.proxy_url())
    for other in CELL_SCAN_ENTITIES:
        if other != entity:
            rec.log(other, rr.Points3D(np.zeros((0, 3), np.float32)), static=True)
    rec.log(entity, rr.CoordinateFrame("base_link"),
            rr.Points3D(pts, colors=cols, radii=0.0012), static=True)
    # only the robot + the cloud: the old acquisition targets / target box go,
    # and the layout leaves out the live 3D ArUco squares (re-drawn every frame).
    # "Cell layout" in the TUI (or the next acquisition) brings them back.
    rec.log("world/acq", rr.Clear(recursive=True))
    rec.send_blueprint(hub.cell_blueprint(scan=True), make_active=True, make_default=False)
    rec.log("status", rr.TextLog(f"{label} point cloud of {title} placed in the cell "
                                 f"({len(pts):,} points, robot base frame)"))
    rec.flush()
    rec.disconnect()
    log(f"point cloud also placed in the robot view ({len(pts):,} points, entity /{entity})")
    return True


def log_rerun(sc: SpaceScene, image_paths: list[Path], K: np.ndarray | None, rrd: Path,
              *, robot: np.ndarray | None = None, title: str = "", live: bool = True,
              image_scale: float = 0.5, app: str | None = None, label: str = "HF Space",
              metric: bool | None = None) -> None:
    """Logs to a new recording in the shared viewer (if ``live``) and to ``rrd``.
    ``K``: one 3x3 for every view, or one per view [V, 3, 3]. ``metric``: the
    scene is in metres with Z up (default: when aligned to the ``robot``)."""
    import cv2
    import rerun as rr

    slug = "".join(c if c.isalnum() else "-" for c in label.lower()).strip("-")
    rec_id = f"{slug}-{title or rrd.parent.name}-{time.strftime('%H%M%S')}"
    from ..acquisition import rerun_hub as _names
    rr.init(app or _names.APP_HF, recording_id=rec_id, spawn=False)
    rr.send_recording_name(f"{label} · {title or rrd.parent.parent.name} · {time.strftime('%d-%m %H:%M')}")
    sinks = [rr.FileSink(str(rrd))]
    if live:
        from ..acquisition import rerun_hub as hub
        if not hub.spawn_detached(wait_s=10.0):
            raise RuntimeError(f"the Rerun viewer did not start on port {hub.PORT}")
        sinks.append(rr.GrpcSink(f"rerun+http://127.0.0.1:{hub.PORT}/proxy"))
    rr.set_sinks(*sinks)
    try:  # its own layout: everything of this recording in one 3D view
        from ..acquisition import rerun_hub as _hub
        rr.send_blueprint(_hub.results_blueprint(f"{label} · {title or rrd.parent.name}"),
                          make_active=True)
    except Exception:
        pass
    metric = robot is not None if metric is None else metric
    # robot base: Z up; the Space's own frame: first camera, OpenGL axes (x right, y up, z back)
    rr.log("world", rr.ViewCoordinates.RIGHT_HAND_Z_UP if metric else rr.ViewCoordinates.RUB,
           static=True)
    rr.log("world/points", rr.Points3D(sc.points, colors=sc.colors,
                                       radii=0.0004 if metric else None), static=True)
    centers = sc.T_scene_cam[:, :3, 3]
    rr.log("world/trajectory", rr.LineStrips3D([centers], colors=[(255, 200, 0)]), static=True)
    if robot is not None:
        rr.log("world/robot_cameras", rr.Points3D(robot[:, :3, 3], colors=(0, 200, 255),
                                                  radii=0.002), static=True)
    for i, (T, p) in enumerate(zip(sc.T_scene_cam, image_paths)):
        img = cv2.imread(str(p), cv2.IMREAD_COLOR)
        if img is None:
            continue
        h, w = img.shape[:2]
        if K is None:
            Ki = np.array([[0.9 * w, 0, w / 2], [0, 0.9 * w, h / 2], [0, 0, 1]])
        else:
            Ki = np.array(K[i] if np.ndim(K) == 3 else K, float)
        if image_scale != 1.0:
            img = cv2.resize(img, None, fx=image_scale, fy=image_scale, interpolation=cv2.INTER_AREA)
            Ki = Ki.copy()
            Ki[:2] *= image_scale
        base = f"world/cameras/{i:03d}"
        rr.log(base, rr.Transform3D(translation=T[:3, 3], mat3x3=T[:3, :3]), static=True)
        rr.log(f"{base}/pinhole", rr.Pinhole(image_from_camera=Ki, width=img.shape[1],
                                             height=img.shape[0], camera_xyz=rr.ViewCoordinates.RDF,
                                             image_plane_distance=0.03 if metric else None),
               static=True)
        rr.log(f"{base}/pinhole/image", rr.Image(img, color_model="BGR").compress(jpeg_quality=80),
               static=True)
    rec = rr.get_global_data_recording()
    if rec is not None:
        rec.flush()                       # everything reaches the viewer before we exit
    rr.disconnect()


# ---------------------------------------------------------------- driver
def run(sample_dir: Path, out_dir: Path, *, space: str = SPACE, conf_thres: float = 50.0,
        max_points_k: float = 1000.0, max_views: int = 0, align: bool = True,
        live: bool = True, glb: Path | None = None, token: str | None = None, log=print) -> dict:
    """Whole flow; returns the summary also written to ``out_dir/summary.json``."""
    images = list_images(sample_dir)
    n_all = len(images)
    if len(images) < 2:
        raise RuntimeError(f"{sample_dir / 'rgb'}: need at least 2 images, found {len(images)}")
    keep = np.arange(len(images))
    if max_views and len(images) > max_views:
        keep = np.unique(np.linspace(0, len(images) - 1, max_views).round().astype(int))
        images = [images[i] for i in keep]
        log(f"using {len(images)} of the views (--max-views {max_views})")
    out_dir.mkdir(parents=True, exist_ok=True)
    glb_out = out_dir / "scene.glb"
    if glb is None:
        reconstruct(images, glb_out, space=space, conf_thres=conf_thres,
                    max_points_k=max_points_k, token=token, log=log)
    elif glb.resolve() != glb_out.resolve():
        import shutil
        shutil.copyfile(glb, glb_out)
    phase(log, "parse", f"reading the result ({glb_out.stat().st_size / 1e6:.1f} MB GLB) …")
    sc = parse_glb(glb_out)
    if len(sc.T_scene_cam) != len(images):
        raise RuntimeError(f"{len(sc.T_scene_cam)} cameras in the GLB for {len(images)} images")
    log(f"GLB: {len(sc.points):,} points, {len(sc.T_scene_cam)} cameras "
        f"(cone fit residual max {sc.fit_rms.max():.1e})")
    summary = {"space": space, "sample": sample_dir.name, "images": [p.name for p in images],
               "conf_thres": conf_thres, "max_points_k": max_points_k,
               "points": int(len(sc.points)), "frame": "scene (first camera, model units)"}
    robot = None
    if align:
        allT = robot_cameras(sample_dir, len(list((sample_dir / "poses").glob("pose_*.txt")))) \
            if (sample_dir / "poses").is_dir() else None
        if allT is not None and len(allT) == n_all:
            robot = allT[keep]
            phase(log, "align", "aligning to the robot poses …")
            fit = align_to_robot(sc, robot)
            summary.update(frame="robot base (metres, Sim3 on the camera centres)", alignment=fit)
            log(f"aligned to the robot poses: camera centres {fit['center_err_mm']['median']:.1f} mm "
                f"median / {fit['center_err_mm']['max']:.1f} max, rotations "
                f"{fit['rotation_err_deg']['median']:.2f}° median / "
                f"{fit['rotation_err_deg']['max']:.2f}° max")
        else:
            log("no robot poses matching the images: scene left in the model frame")
    K_path = sample_dir / "camera_parameters" / "intrinsics.npy"
    K = np.load(K_path) if K_path.exists() else None
    np.savez(out_dir / "cameras.npz", T_cam_to_world=sc.T_scene_cam,
             images=np.array([p.name for p in images]),
             **({"T_cam_to_base_robot": robot} if robot is not None else {}))
    rrd = out_dir / "scene.rrd"
    phase(log, "visualize", "sending the scene to Rerun …" if live else "writing scene.rrd …")
    log_rerun(sc, images, K, rrd, robot=robot, title=sample_dir.name, live=live)
    if live and robot is not None:                     # metric + robot base frame only
        try:
            summary["in_cell"] = log_to_cell(sc, sample_dir.name, log=log)
        except Exception as e:
            log(f"could not place the point cloud in the robot view: {e}")
    elif live:
        log("not placed in the robot view: no robot poses to align the scene to")
    summary["outputs"] = {"glb": str(glb_out), "cameras": str(out_dir / "cameras.npz"),
                          "rrd": str(rrd)}
    (out_dir / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    phase(log, "done", f"saved {out_dir}  (Rerun: {rrd.name})", out_dir=str(out_dir),
          points=summary["points"], cameras=len(images),
          **({"center_err_mm": summary["alignment"]["center_err_mm"]["median"],
              "rotation_err_deg": summary["alignment"]["rotation_err_deg"]["median"]}
             if "alignment" in summary else {}))
    return summary
