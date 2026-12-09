"""Hole filling of MVS depth maps with the surface of another model's run.

Classic MVS (COLMAP PatchMatch, ACMM/ACMMP, OpenMVS) is accurate where the
images have texture and leaves holes where they have none (the black phantom).
A learned model (VGGT, Pi3, MASt3R, ...) is complete but noisier. Here the
finished run of such a model (its ``surface_mesh.ply``, the denoised height
field) fills the MVS holes, per view:

1. Sim3 from the prior run's output frame to the MVS frame, fitted on the
   camera centres of the views both runs kept (the prior may have rejected
   views: ``view_rejection.kept_original_indices``);
2. the prior surface rendered as a z-depth map in every MVS view (ray casting);
3. residual r = d_mvs - d_prior where both exist (outliers above
   ``max_residual_rel`` x depth dropped), smoothed by normalised Gaussian
   convolution (sigma in pixels) -> a correction field defined around the MVS
   depths; far from any of them, the view's median residual;
4. hole pixels (no MVS depth, a prior surface) get d_prior + r.

Only numpy, SciPy and Open3D (ray casting): it runs in the MVS back-end's
environment, the prior model is not needed.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np


def resolve_prior_dir(template: str, work_dir: Path | None, image_paths) -> Path:
    """The prior run's vision folder: ``template`` with ``{sample}`` replaced by
    this run's sample (the run folder is RESULTS/<date>/<sample>/<model>/vision;
    fallback: the input folder DATA/input_vision/<sample>/rgb)."""
    sample = None
    if work_dir is not None and len(Path(work_dir).parents) >= 2:
        sample = Path(work_dir).parents[1].name
    if not sample and image_paths:
        sample = Path(image_paths[0]).parent.parent.name
    path = Path(str(template).format(sample=sample)).expanduser()
    if not path.is_absolute():
        path = Path.cwd() / path
    if not (path / "surface_mesh.ply").is_file():
        raise RuntimeError(f"prior run {path}: no surface_mesh.ply (run that model on this sample first)")
    return path


def load_prior(prior_dir: Path):
    """(vertices [N,3] float64 m, faces [M,3] int32, camera-to-world [V_kept,4,4]
    in the prior's output frame, kept original view indices, vertex normals [N,3])."""
    import open3d as o3d

    mesh = o3d.io.read_triangle_mesh(str(prior_dir / "surface_mesh.ply"))
    mesh.compute_vertex_normals()
    v = np.asarray(mesh.vertices, dtype=np.float64)
    nrm = np.asarray(mesh.vertex_normals, dtype=np.float64)
    f = np.asarray(mesh.triangles, dtype=np.int32)
    if len(f) == 0:
        raise RuntimeError(f"{prior_dir}/surface_mesh.ply has no triangles")
    cams = np.load(prior_dir / "camera_poses_output_frame.npy").astype(np.float64)
    meta = json.loads((prior_dir / "reconstruction_metadata.json").read_text(encoding="utf-8"))
    kept = (meta.get("view_rejection") or {}).get("kept_original_indices")
    if kept is None:
        kept = list(range(len(cams)))
    if len(kept) != len(cams):
        raise RuntimeError(f"{prior_dir}: {len(cams)} cameras but {len(kept)} kept views")
    return v, f, cams, [int(k) for k in kept], nrm


def umeyama(src: np.ndarray, dst: np.ndarray):
    """s, R, t minimising |s R src + t - dst|^2 (Umeyama 1991)."""
    mu_s, mu_d = src.mean(0), dst.mean(0)
    xs, xd = src - mu_s, dst - mu_d
    cov = xd.T @ xs / len(src)
    U, D, Vt = np.linalg.svd(cov)
    S = np.eye(3)
    if np.linalg.det(U) * np.linalg.det(Vt) < 0:
        S[2, 2] = -1.0
    R = U @ S @ Vt
    var_s = (xs ** 2).sum() / len(src)
    s = float(np.trace(np.diag(D) @ S) / var_s)
    t = mu_d - s * R @ mu_s
    return s, R, t


def render_depth(scene, K: np.ndarray, T_world_cam: np.ndarray, H: int, W: int) -> np.ndarray:
    """z-depth [H, W] of the mesh in ``scene`` seen by a pinhole camera (inf = no hit).
    Rays with unit camera-z: Open3D's t_hit is then the z-depth."""
    import open3d as o3d

    v, u = np.meshgrid(np.arange(H, dtype=np.float64), np.arange(W, dtype=np.float64), indexing="ij")
    d_cam = np.stack([(u - K[0, 2]) / K[0, 0], (v - K[1, 2]) / K[1, 1], np.ones_like(u)], -1)
    R, C = T_world_cam[:3, :3], T_world_cam[:3, 3]
    d_world = d_cam.reshape(-1, 3) @ R.T
    rays = np.concatenate([np.broadcast_to(C, d_world.shape), d_world], 1).astype(np.float32)
    t = scene.cast_rays(o3d.core.Tensor(rays))["t_hit"].numpy().reshape(H, W)
    return t.astype(np.float32)


def _mvs_points(depth, valid, K, T_world_cam, max_points: int, seed: int = 0) -> np.ndarray:
    """World points of the valid MVS depths, random subset of at most max_points."""
    rng = np.random.default_rng(seed)
    V = depth.shape[0]
    per_view = max(1, max_points // max(V, 1))
    out = []
    for i in range(V):
        vv, uu = np.nonzero(valid[i])
        if len(vv) == 0:
            continue
        pick = rng.choice(len(vv), min(per_view, len(vv)), replace=False)
        vv, uu = vv[pick], uu[pick]
        d = depth[i][vv, uu].astype(np.float64)
        Xc = np.stack([(uu - K[i, 0, 2]) / K[i, 0, 0] * d, (vv - K[i, 1, 2]) / K[i, 1, 1] * d, d], -1)
        out.append(Xc @ T_world_cam[i, :3, :3].T.astype(np.float64) + T_world_cam[i, :3, 3])
    return np.concatenate(out) if out else np.zeros((0, 3))


def _small_rotation(w: np.ndarray) -> np.ndarray:
    """Rotation matrix of the rotation vector w (Rodrigues)."""
    th = float(np.linalg.norm(w))
    if th < 1e-12:
        return np.eye(3)
    k = w / th
    Kx = np.array([[0, -k[2], k[1]], [k[2], 0, -k[0]], [-k[1], k[0], 0]])
    return np.eye(3) + np.sin(th) * Kx + (1 - np.cos(th)) * Kx @ Kx


def icp_point_to_plane(src_verts: np.ndarray, src_normals: np.ndarray, target: np.ndarray,
                       iters: int = 30, trim: float = 2.5):
    """Rigid point-to-plane ICP moving ``src_verts`` (prior surface, with its
    vertex normals) onto ``target`` (MVS points): every target point pairs with
    its nearest prior vertex, pairs beyond ``trim`` x the median distance are
    dropped, then the linearised 6-dof step minimising ((R p + t - q) . n)^2.
    The scale is left to the camera Sim3 (point-to-plane does not fix it)."""
    from scipy.spatial import cKDTree

    info = {"iters": 0, "median_dist_before": None, "median_dist_after": None,
            "rotation_deg": 0.0, "translation": 0.0}
    if iters <= 0 or len(target) < 100:
        return src_verts, info
    v, n = src_verts.copy(), src_normals.copy()
    R_tot, t_tot = np.eye(3), np.zeros(3)
    for it in range(iters):
        dist, idx = cKDTree(v).query(target, k=1)
        if it == 0:
            info["median_dist_before"] = float(np.median(dist))
        keep = dist <= trim * np.median(dist)
        p, q, nn = v[idx[keep]], target[keep], n[idx[keep]]
        A = np.concatenate([np.cross(p, nn), nn], 1)          # d/d(w, t) of (p - q) . n
        b = -np.einsum("ij,ij->i", p - q, nn)
        x, *_ = np.linalg.lstsq(A, b, rcond=None)
        R = _small_rotation(x[:3])
        v = v @ R.T + x[3:]
        n = n @ R.T
        R_tot, t_tot = R @ R_tot, R @ t_tot + x[3:]
        info["iters"] = it + 1
        if np.linalg.norm(x[:3]) < 1e-7 and np.linalg.norm(x[3:]) < 1e-7 * max(1.0, np.abs(v).max()):
            break
    dist, _ = cKDTree(v).query(target, k=1)
    info.update(median_dist_after=float(np.median(dist)), translation=float(np.linalg.norm(t_tot)),
                rotation_deg=float(np.degrees(np.arccos(np.clip((np.trace(R_tot) - 1) / 2, -1, 1)))))
    return v, info


def triangulate_markers(detections, K_orig: np.ndarray, T_world_cam: np.ndarray,
                        max_reproj_px: float = 3.0) -> dict:
    """{marker id: [4, 3] corners} in the frame of ``T_world_cam`` [V,4,4]
    (camera-to-world), by linear triangulation (DLT) of the 2D ArUco corners
    (``detections[v]`` = list of MarkerDetection, original pixels, K_orig [V,3,3]).
    A marker is kept when seen in >= 2 views and every corner reprojects
    within ``max_reproj_px`` (RMS)."""
    obs: dict = {}
    for v, dets in enumerate(detections or []):
        if v >= len(T_world_cam):
            break
        for d in dets or []:
            obs.setdefault(int(d.id), []).append((v, np.asarray(d.corners_xy, dtype=np.float64)))
    Ps = []
    for v in range(len(T_world_cam)):
        w2c = np.linalg.inv(T_world_cam[v].astype(np.float64))
        Ps.append(K_orig[v].astype(np.float64) @ w2c[:3])
    out = {}
    for mid, views in obs.items():
        if len(views) < 2:
            continue
        corners, errs = [], []
        for c in range(4):
            A = []
            for v, xy in views:
                P = Ps[v]
                A.append(xy[c, 0] * P[2] - P[0])
                A.append(xy[c, 1] * P[2] - P[1])
            X = np.linalg.svd(np.asarray(A))[2][-1]
            X = X[:3] / X[3]
            corners.append(X)
            for v, xy in views:
                x = Ps[v] @ np.append(X, 1.0)
                errs.append(np.linalg.norm(x[:2] / x[2] - xy[c]))
        if np.sqrt(np.mean(np.square(errs))) <= max_reproj_px:
            out[mid] = np.asarray(corners)
    return out


def fill_with_prior(depth: np.ndarray, valid: np.ndarray, K: np.ndarray, T_world_cam: np.ndarray,
                    prior_dir: Path, *, sigma_px: float, max_residual_rel: float,
                    min_weight: float, max_hole_dist_px: float, icp_iters: int = 0,
                    aruco_detections=None, K_orig: np.ndarray | None = None):
    """depth [V,H,W] / valid [V,H,W] of the MVS run (its frame, K [V,3,3] on that
    grid, T_world_cam [V,4,4] camera-to-world). Returns (depth, valid, filled
    mask [V,H,W], info dict).

    Prior -> MVS frame: Sim3 on the ArUco corners (the prior run's
    aruco_markers_3d.json vs the same corners triangulated here from
    ``aruco_detections`` with K_orig [V,3,3], original pixels) when >= 3 markers
    are shared, else on the camera centres of the shared views. ``icp_iters`` >
    0 then refines it by rigid point-to-plane ICP on the surfaces (ill-posed
    sideways on a mostly flat scene: off by default)."""
    import open3d as o3d
    from scipy.ndimage import distance_transform_edt, gaussian_filter

    V, H, W = depth.shape
    pv, pf, pcams, kept, pn = load_prior(prior_dir)
    anchor = "cameras"
    src = dst = None
    if aruco_detections is not None and K_orig is not None:
        mvs_corners = triangulate_markers(aruco_detections, K_orig, T_world_cam)
        aru = json.loads((prior_dir / "aruco_markers_3d.json").read_text(encoding="utf-8"))
        prior_corners = {int(k): np.asarray(m["corners_3d"], dtype=np.float64).reshape(4, 3)
                         for k, m in aru["markers"].items()}
        common = sorted(set(mvs_corners) & set(prior_corners))
        if len(common) >= 3:
            src = np.concatenate([prior_corners[i] for i in common])
            dst = np.concatenate([mvs_corners[i] for i in common])
            anchor = f"aruco ({len(common)} markers)"
    if src is None:
        shared = [k for k in kept if k < V]
        if len(shared) < 3:
            raise RuntimeError(f"prior {prior_dir}: only {len(shared)} views shared with this run")
        src = np.stack([pcams[kept.index(k)][:3, 3] for k in shared])
        dst = np.stack([T_world_cam[k][:3, 3] for k in shared]).astype(np.float64)
    s, R, t = umeyama(src, dst)
    res = np.linalg.norm((s * src @ R.T + t) - dst, axis=1)
    spread = float(np.linalg.norm(dst - dst.mean(0), axis=1).mean())
    verts = (s * pv @ R.T + t).astype(np.float64)
    if icp_iters > 0:
        mvs_pts = _mvs_points(depth, valid, K, T_world_cam, max_points=200_000)
        verts, icp_info = icp_point_to_plane(verts, pn @ R.T, mvs_pts, iters=icp_iters)
    else:
        icp_info = {"iters": 0}
    verts = verts.astype(np.float32)

    scene = o3d.t.geometry.RaycastingScene()
    tm = o3d.t.geometry.TriangleMesh()
    tm.vertex.positions = o3d.core.Tensor(verts)
    tm.triangle.indices = o3d.core.Tensor(pf)
    scene.add_triangles(tm)

    out_d, out_v = depth.copy(), valid.copy()
    filled = np.zeros_like(valid)
    per_view = []
    for i in range(V):
        dp = render_depth(scene, K[i], T_world_cam[i].astype(np.float64), H, W)
        has_p = np.isfinite(dp) & (dp > 0)
        dc, vc = depth[i], valid[i]
        both = vc & has_p
        r = np.zeros((H, W), np.float32)
        r[both] = dc[both] - dp[both]
        ok = both & (np.abs(r) <= max_residual_rel * np.where(has_p, dp, 1.0))
        med = float(np.median(r[ok])) if ok.any() else 0.0
        w = ok.astype(np.float32)
        num = gaussian_filter(r * w, sigma_px, mode="constant")
        den = gaussian_filter(w, sigma_px, mode="constant")
        corr = np.where(den > min_weight, num / np.maximum(den, 1e-12), med).astype(np.float32)
        hole = ~vc & has_p
        if max_hole_dist_px > 0:
            hole &= distance_transform_edt(~vc) <= max_hole_dist_px
        d_new = dp + corr
        hole &= d_new > 0
        out_d[i][hole] = d_new[hole]
        out_v[i] |= hole
        filled[i] = hole
        per_view.append({
            "view": i, "mvs_px": int(vc.sum()), "prior_px": int(has_p.sum()),
            "overlap_px": int(ok.sum()), "filled_px": int(hole.sum()),
            "median_residual_rel": float(np.median(np.abs(r[ok]) / dp[ok])) if ok.any() else None,
        })
    info = {
        "prior_dir": str(prior_dir),
        "sim3": {"anchor": anchor, "scale": s, "n_points": int(len(src)),
                 "rms": float(np.sqrt(np.mean(res ** 2))),
                 "rms_rel": float(np.sqrt(np.mean(res ** 2)) / max(spread, 1e-12))},
        "icp": icp_info,
        "sigma_px": sigma_px, "max_residual_rel": max_residual_rel,
        "min_weight": min_weight, "max_hole_dist_px": max_hole_dist_px,
        "filled_px": int(filled.sum()), "mvs_px": int(valid.sum()),
        "per_view": per_view,
    }
    print(f"prior fill: {info['filled_px']:,} px filled over {V} views "
          f"(MVS {info['mvs_px']:,} px); Sim3 on {anchor}, RMS "
          f"{info['sim3']['rms_rel'] * 100:.2f}% of their spread; ICP {icp_info}")
    return out_d, out_v, filled, info


__all__ = ["fill_with_prior", "icp_point_to_plane", "load_prior", "triangulate_markers", "render_depth", "resolve_prior_dir", "umeyama"]
