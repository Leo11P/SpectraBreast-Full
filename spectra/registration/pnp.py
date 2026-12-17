# -*- coding: utf-8 -*-
"""HSI -> mesh registration with a PERSPECTIVE camera model (PnP), computed
alongside the homography of pipeline.py.

The homography maps the HSI image onto the orthographic top-view render: exact
only for a planar scene, every point off the marker plane moves by
height x tan(viewing angle). Here the HSI camera is a pinhole with the
intrinsics of ``spectra calibrate hsi`` (K, D):

  1. pose      : solvePnP(ArUco 3D corners of the JSON, ArUco 2D corners in
                 the HSI frame) -> R, t of the HSI camera in the mesh frame
                 (RANSAC with >= 2 markers, then Levenberg-Marquardt refinement)
  2. 3D error  : ray from the camera through each DETECTED corner, intersected
                 with the surface (height field of the render) vs the JSON
                 corner: same definition as the homography's 3D error
  3. cloud     : every surface point of the render is projected into the
                 frame (with distortion); kept if in front of the camera, not
                 occluded (z-buffer in the frame) and not seen at grazing angle

Frame = the image the ArUco markers are detected on and K belongs to: the HSI
cube itself (single mode) or the LiveView PNG (roi mode, then frame pixels are
mapped to the ROI cube with T_png_to_roi).

Outputs (next to the homography ones, nothing of those is changed):
  <sample>_pnp.json                       pose, errors, comparison
  sheet "PnP" in <sample>_registration_errors.xlsx
  <sample>_pnp_reprojection.png           detected (green) vs projected (red)
  spectral_pointcloud_<sample>_pnp.ply/.bin   same format as the homography's
"""

from __future__ import annotations

import json
import os

import cv2
import numpy as np


class PnPUnavailable(RuntimeError):
    """PnP cannot run (no intrinsics, resolution mismatch, too few markers)."""


# =============================================================================
# Intrinsics
# =============================================================================

def load_intrinsics(path, frame_size):
    """K, D, info from an intrinsics_opencv.json, for a frame of size (W, H).

    A frame with the same aspect ratio but another resolution (binning) gets
    K scaled; any other mismatch raises PnPUnavailable."""
    if not path or not os.path.exists(str(path)):
        raise PnPUnavailable(f"HSI intrinsics not found: {path} "
                             "(run `spectra calibrate hsi` or set registration.pnp.intrinsics)")
    with open(path, encoding="utf-8") as f:
        d = json.load(f)
    K = np.array(d["K"], dtype=np.float64)
    D = np.array(d["D"], dtype=np.float64).ravel()
    W, H = frame_size
    size = d.get("img_size")
    info = {"path": str(path), "img_size": size, "frame_size": [W, H], "scaled": False,
            "source": d.get("source"), "rms_px": d.get("rms_px")}
    if size and (int(size[0]), int(size[1])) != (W, H):
        sx, sy = W / float(size[0]), H / float(size[1])
        if abs(sx - sy) > 1e-3:
            raise PnPUnavailable(f"intrinsics are for {size[0]}x{size[1]}, the frame is "
                                 f"{W}x{H} (different aspect ratio)")
        K = K.copy()
        K[0, 0] *= sx
        K[1, 1] *= sy
        K[0, 1] *= sx
        K[0, 2] = (K[0, 2] + 0.5) * sx - 0.5
        K[1, 2] = (K[1, 2] + 0.5) * sy - 0.5
        info["scaled"] = True
        print(f"[PnP] WARNING: intrinsics for {size[0]}x{size[1]} scaled to the "
              f"{W}x{H} frame (x{sx:.3f}).")
    return K, D, info


# =============================================================================
# Pose
# =============================================================================

def estimate_pose(aruco_3d, data_2d, K, D, ransac_reproj_px=3.0, refine=True):
    """Pose of the camera from the ArUco corners common to the JSON and the frame.

    Returns dict: rvec, tvec, R, C (camera centre, mesh mm), common_ids,
    obj (N,3), img (N,2), inliers (N,) bool, err2d_px (N,).
    """
    common = sorted(set(aruco_3d) & set(data_2d))
    if not common:
        raise PnPUnavailable(f"no marker in common (JSON {sorted(aruco_3d)}, "
                             f"frame {sorted(data_2d)})")
    obj = np.vstack([np.asarray(aruco_3d[m], np.float64).reshape(4, 3) for m in common])
    img = np.vstack([np.asarray(data_2d[m], np.float64).reshape(4, 2) for m in common])
    ok_rows = np.isfinite(obj).all(1) & np.isfinite(img).all(1)
    if ok_rows.sum() < 4:
        raise PnPUnavailable("fewer than 4 valid corner pairs")

    inliers = np.zeros(len(obj), bool)
    o, i = obj[ok_rows], img[ok_rows]
    sel = np.ones(len(o), bool)
    if len(o) >= 8:
        # outliers only: AP3P is the minimal solver that also copes with all
        # corners on one plane (the usual case: markers around the sample)
        try:
            ok, _, _, inl = cv2.solvePnPRansac(
                o, i, K, D, reprojectionError=float(ransac_reproj_px),
                iterationsCount=2000, confidence=0.999, flags=cv2.SOLVEPNP_AP3P)
        except cv2.error:
            ok, inl = False, None
        if ok and inl is not None and len(inl) >= 4:
            sel = np.zeros(len(o), bool)
            sel[inl.ravel()] = True
        else:
            print("[PnP] RANSAC found no consensus: all corners used.")

    # final pose on the inliers: the better of SQPnP (any layout) and IPPE
    # (coplanar points)
    best = None
    for flag in (cv2.SOLVEPNP_SQPNP, cv2.SOLVEPNP_IPPE, cv2.SOLVEPNP_ITERATIVE):
        try:
            ok, rv, tv = cv2.solvePnP(o[sel], i[sel], K, D, flags=flag)
        except cv2.error:
            continue
        if not ok:
            continue
        pr, _ = cv2.projectPoints(o[sel], rv, tv, K, D)
        rms = float(np.sqrt(np.mean(np.sum((pr.reshape(-1, 2) - i[sel]) ** 2, 1))))
        if best is None or rms < best[0]:
            best = (rms, rv, tv)
    if best is None:
        raise PnPUnavailable("solvePnP failed")
    _, rvec, tvec = best
    if refine:
        rvec, tvec = cv2.solvePnPRefineLM(o[sel], i[sel], K, D, rvec, tvec)
    inliers[np.flatnonzero(ok_rows)[sel]] = True

    R, _ = cv2.Rodrigues(rvec)
    proj, _ = cv2.projectPoints(obj, rvec, tvec, K, D)
    err2d = np.linalg.norm(proj.reshape(-1, 2) - img, axis=1)
    C = (-R.T @ tvec.reshape(3)).astype(np.float64)
    if np.any((obj[ok_rows] @ R.T + tvec.reshape(1, 3))[:, 2] <= 0):
        raise PnPUnavailable("PnP put markers behind the camera")
    return {"rvec": rvec.reshape(3), "tvec": tvec.reshape(3), "R": R, "C": C,
            "common_ids": common, "obj": obj, "img": img, "inliers": inliers,
            "err2d_px": err2d}


# =============================================================================
# Rays <-> surface (height field of the orthographic render)
# =============================================================================

def _bilinear_z(x, y, depth_map, origin_xy, res):
    """Surface Z at (x, y) mm; NaN outside the surface or next to a hole."""
    Hr, Wr = depth_map.shape
    c = (x - origin_xy[0]) / res
    r = (y - origin_xy[1]) / res
    c0, r0 = np.floor(c).astype(np.int64), np.floor(r).astype(np.int64)
    inside = (c0 >= 0) & (r0 >= 0) & (c0 < Wr - 1) & (r0 < Hr - 1)
    out = np.full(np.shape(x), np.nan, np.float64)
    if not inside.any():
        return out
    c0i, r0i = c0[inside], r0[inside]
    fc, fr = c[inside] - c0i, r[inside] - r0i
    z00 = depth_map[r0i, c0i]
    z01 = depth_map[r0i, c0i + 1]
    z10 = depth_map[r0i + 1, c0i]
    z11 = depth_map[r0i + 1, c0i + 1]
    out[inside] = ((1 - fr) * ((1 - fc) * z00 + fc * z01) +
                   fr * ((1 - fc) * z10 + fc * z11))
    return out


def pixel_rays(pts_px, K, D, R, C):
    """Unit world directions of the rays through frame pixels (distorted)."""
    pts = np.asarray(pts_px, np.float64).reshape(-1, 1, 2)
    n = cv2.undistortPoints(pts, K, D).reshape(-1, 2)
    d_cam = np.column_stack([n, np.ones(len(n))])
    d = d_cam @ R            # = (R.T @ d_cam.T).T
    return d / np.linalg.norm(d, axis=1, keepdims=True)


def intersect_rays_heightfield(C, dirs, depth_map, origin_xy, res, step_mm=None,
                               max_steps=20000):
    """First intersection of rays C + t*d (t > 0) with the height field.

    Marches each ray through the Z range of the surface with a step of half a
    render pixel, then bisects the sign change. Returns (N, 3) mm, NaN = no hit.
    """
    dirs = np.asarray(dirs, np.float64).reshape(-1, 3)
    out = np.full((len(dirs), 3), np.nan)
    zs = depth_map[np.isfinite(depth_map)]
    if zs.size == 0 or len(dirs) == 0:
        return out
    zlo, zhi = float(zs.min()) - 1.0, float(zs.max()) + 1.0
    step = float(step_mm or 0.5 * res)

    for k, d in enumerate(dirs):
        if abs(d[2]) < 1e-9:
            continue
        ta, tb = (zhi - C[2]) / d[2], (zlo - C[2]) / d[2]
        t0, t1 = max(0.0, min(ta, tb)), max(ta, tb)
        if t1 <= t0:
            continue
        n = int(min(max_steps, np.ceil((t1 - t0) / step) + 1))
        t = np.linspace(t0, t1, n)
        P = C[None, :] + t[:, None] * d[None, :]
        f = P[:, 2] - _bilinear_z(P[:, 0], P[:, 1], depth_map, origin_xy, res)
        # the camera side of the surface is the sign of the first finite sample
        fin = np.isfinite(f)
        if not fin.any():
            continue
        s0 = np.sign(f[np.flatnonzero(fin)[0]])
        cross = np.flatnonzero(fin[:-1] & fin[1:] & (np.sign(f[:-1]) == s0) &
                               (np.sign(f[1:]) != s0))
        if cross.size == 0:
            continue
        a, b = t[cross[0]], t[cross[0] + 1]
        fa = f[cross[0]]
        for _ in range(40):
            m = 0.5 * (a + b)
            pm = C + m * d
            fm = pm[2] - _bilinear_z(np.array([pm[0]]), np.array([pm[1]]),
                                     depth_map, origin_xy, res)[0]
            if not np.isfinite(fm):
                break
            if np.sign(fm) == np.sign(fa):
                a, fa = m, fm
            else:
                b = m
        out[k] = C + 0.5 * (a + b) * d
    return out


def corner_errors_3d(pose, aruco_3d, data_2d, K, D, depth_map, origin_xy, res):
    """3D error (mm) of the DETECTED corners lifted on the surface along the
    PnP rays vs the JSON corners. Same corner order as pose['obj']."""
    dirs = pixel_rays(pose["img"], K, D, pose["R"], pose["C"])
    hits = intersect_rays_heightfield(pose["C"], dirs, depth_map, origin_xy, res)
    err = np.linalg.norm(hits - pose["obj"], axis=1)
    return err.astype(np.float64), hits


# =============================================================================
# Surface -> frame (point cloud)
# =============================================================================

def _normals(xyz_map):
    """Unit normals of the height field, oriented to +Z (the render looks down)."""
    X, Y, Z = (xyz_map[..., i].astype(np.float64) for i in range(3))
    dXr, dXc = np.gradient(X)
    dYr, dYc = np.gradient(Y)
    dZr, dZc = np.gradient(Z)
    tc = np.stack([dXc, dYc, dZc], -1)
    tr = np.stack([dXr, dYr, dZr], -1)
    n = np.cross(tc, tr)
    n /= np.linalg.norm(n, axis=-1, keepdims=True) + 1e-12
    n[n[..., 2] < 0] *= -1
    return n


def origin_xy_of(xyz_map):
    """(xmin, ymin) of the render grid from its first valid samples."""
    X, Y = xyz_map[..., 0], xyz_map[..., 1]
    Hr, Wr = X.shape
    cols = np.arange(Wr)[None, :].repeat(Hr, 0)
    rows = np.arange(Hr)[:, None].repeat(Wr, 1)
    ok = np.isfinite(X)
    if not ok.any():
        return (0.0, 0.0)
    # X = xmin + col*res, Y = ymin + row*res
    i = np.flatnonzero(ok.ravel())
    c, r = cols.ravel()[i], rows.ravel()[i]
    x, y = X.ravel()[i].astype(np.float64), Y.ravel()[i].astype(np.float64)
    if c.max() > c.min():
        res = (x[c.argmax()] - x[c.argmin()]) / (c.max() - c.min())
    else:
        res = (y[r.argmax()] - y[r.argmin()]) / max(1, r.max() - r.min())
    return (float(np.median(x - c * res)), float(np.median(y - r * res)))


def visible_from(P, C, zmap, origin_xy, res, tol_mm=1.0, max_elems=20_000_000):
    """True where the segment point -> camera C stays above the height field
    (surface Z higher than the ray by more than tol_mm = occluded). Samples
    every half grid step in XY, starting one step away from the point."""
    P = np.asarray(P, np.float64)
    n = len(P)
    vis = np.ones(n, bool)
    if n == 0:
        return vis
    zmax = float(np.nanmax(zmap))
    d = C[None, :] - P
    hor = np.hypot(d[:, 0], d[:, 1])
    with np.errstate(divide="ignore", invalid="ignore"):
        # the ray can only be blocked until it climbs above the highest surface
        t_end = np.where(d[:, 2] > 1e-9,
                         np.clip((zmax + tol_mm - P[:, 2]) / d[:, 2], 0.0, 1.0), 1.0)
    L = t_end * hor
    step = 0.5 * res
    nsteps = np.ceil(L / step).astype(np.int64)
    nsteps = np.minimum(nsteps, 4000)
    todo = np.flatnonzero(nsteps >= 2)
    todo = todo[np.argsort(nsteps[todo])]
    i = 0
    while i < todo.size:
        m = int(nsteps[todo[min(todo.size - 1, i + 1023)]])
        size = max(1, min(todo.size - i, max_elems // max(m, 1)))
        part = todo[i:i + size]
        m = int(nsteps[part].max())
        k = np.arange(2, m + 1, dtype=np.float64)[None, :]          # skip the own cell
        frac = k / nsteps[part][:, None].astype(np.float64)
        valid = frac <= 1.0
        t = frac * t_end[part][:, None]
        Q = P[part][:, None, :] + t[..., None] * d[part][:, None, :]
        zs = _bilinear_z(Q[..., 0], Q[..., 1], zmap, origin_xy, res)
        with np.errstate(invalid="ignore"):
            blocked = valid & (zs > Q[..., 2] + tol_mm)
        vis[part] = ~blocked.any(axis=1)
        i += size
    return vis


def _frame_normalized_box(K, D, frame_size, margin=0.05):
    """Bounding box of the frame in normalized (undistorted) coordinates: points
    outside it are not projected (a strong distortion folds back there)."""
    W, H = frame_size
    xs, ys = np.linspace(0, W - 1, 33), np.linspace(0, H - 1, 33)
    border = np.vstack([np.column_stack([xs, np.zeros_like(xs)]),
                        np.column_stack([xs, np.full_like(xs, H - 1)]),
                        np.column_stack([np.zeros_like(ys), ys]),
                        np.column_stack([np.full_like(ys, W - 1), ys])])
    n = cv2.undistortPoints(border.reshape(-1, 1, 2), K, D).reshape(-1, 2)
    lo, hi = n.min(0), n.max(0)
    pad = (hi - lo) * margin
    return lo - pad, hi + pad


def project_surface(xyz_map, pose, K, D, frame_size, cube_size, frame_to_cube=None,
                    border_px=2, occlusion_tol_mm=1.0, max_view_angle_deg=85.0,
                    res_mm=None, origin_xy=None):
    """Cube pixel (col, row) of every render pixel seen by the camera.

    Returns col_map, row_map (H_r, W_r) float32, NaN where the surface point is
    outside the frame / cube, behind the camera, occluded or seen at more than
    max_view_angle_deg; angle_map (deg, NaN off-surface); stats dict.
    """
    Hr, Wr = xyz_map.shape[:2]
    W, H = frame_size
    Wc, Hc = cube_size
    col_map = np.full((Hr, Wr), np.nan, np.float32)
    row_map = np.full((Hr, Wr), np.nan, np.float32)
    angle_map = np.full((Hr, Wr), np.nan, np.float32)

    flat = xyz_map.reshape(-1, 3)
    idx = np.flatnonzero(np.isfinite(flat[:, 0]))
    stats = {"surface": int(idx.size)}
    if idx.size == 0:
        stats.update(front=0, in_frame=0, occluded=0, grazing=0, valid=0)
        return col_map, row_map, angle_map, stats

    R, t, C = pose["R"], pose["tvec"], pose["C"]
    P = flat[idx].astype(np.float64)
    Pc = P @ R.T + t
    depth = np.linalg.norm(Pc, axis=1)

    # viewing angle between the surface normal and the direction to the camera
    nrm = _normals(xyz_map).reshape(-1, 3)[idx]
    v = C[None, :] - P
    v /= np.linalg.norm(v, axis=1, keepdims=True)
    cosang = np.clip(np.sum(nrm * v, axis=1), -1.0, 1.0)
    ang = np.degrees(np.arccos(cosang))
    angle_map.reshape(-1)[idx] = ang.astype(np.float32)

    front = Pc[:, 2] > 1e-6
    lo, hi = _frame_normalized_box(K, D, frame_size)
    with np.errstate(divide="ignore", invalid="ignore"):
        nx, ny = Pc[:, 0] / Pc[:, 2], Pc[:, 1] / Pc[:, 2]
    in_box = front & (nx >= lo[0]) & (nx <= hi[0]) & (ny >= lo[1]) & (ny <= hi[1])
    stats["front"] = int(front.sum())

    uv = np.full((len(P), 2), np.nan)
    sel = np.flatnonzero(in_box)
    for s in range(0, sel.size, 1_000_000):
        part = sel[s:s + 1_000_000]
        pr, _ = cv2.projectPoints(Pc[part].reshape(-1, 1, 3), np.zeros(3), np.zeros(3), K, D)
        uv[part] = pr.reshape(-1, 2)
    u, w = uv[:, 0], uv[:, 1]
    in_frame = in_box & (u >= -0.5) & (u <= W - 0.5) & (w >= -0.5) & (w <= H - 0.5)
    stats["in_frame"] = int(in_frame.sum())

    # occlusion: exact for the height field the render is (walls included,
    # where a z-buffer of the grid points has gaps)
    cand = np.flatnonzero(in_frame)
    res = float(res_mm) if res_mm else float(np.nanmedian(np.abs(np.diff(xyz_map[0, :, 0]))))
    visible = np.zeros(len(P), bool)
    visible[cand] = visible_from(P[cand], C, xyz_map[..., 2],
                                 origin_xy if origin_xy is not None else origin_xy_of(xyz_map), res,
                                 float(occlusion_tol_mm))
    stats["occluded"] = int(in_frame.sum() - visible.sum())

    not_grazing = ang <= float(max_view_angle_deg)
    stats["grazing"] = int((visible & ~not_grazing).sum())
    keep = visible & not_grazing

    cu, cw = u[keep], w[keep]
    if frame_to_cube is not None and keep.any():
        m = cv2.perspectiveTransform(np.column_stack([cu, cw]).reshape(-1, 1, 2)
                                     .astype(np.float64), np.asarray(frame_to_cube, np.float64))
        cu, cw = m[:, 0, 0], m[:, 0, 1]
    in_cube = ((cu >= border_px) & (cu <= Wc - 1 - border_px) &
               (cw >= border_px) & (cw <= Hc - 1 - border_px))
    kidx = idx[np.flatnonzero(keep)[in_cube]]
    col_map.reshape(-1)[kidx] = cu[in_cube].astype(np.float32)
    row_map.reshape(-1)[kidx] = cw[in_cube].astype(np.float32)
    stats["valid"] = int(kidx.size)
    return col_map, row_map, angle_map, stats


# =============================================================================
# Reports
# =============================================================================

def _stats(a):
    a = np.asarray(a, np.float64)
    a = a[np.isfinite(a)]
    if not a.size:
        return {"mean": None, "median": None, "max": None, "n": 0}
    return {"mean": float(a.mean()), "median": float(np.median(a)),
            "max": float(a.max()), "n": int(a.size)}


def _homography_corner_errors(result, common_ids):
    """Homography 3D error per corner (best lookup, PC grid when available),
    keyed by (marker_id, corner_j)."""
    d = result.get("err3d_dict_pc") or result.get("err3d_dict")
    if d is None:
        return {}, None
    method = result.get("best_method") or "bilinear"
    errs = d[method]
    return ({(int(m), int(j)): float(e) for m, j, e in
             zip(d["corner_ids"], d["corner_j"], errs)}, method)


def save_overlay(frame_2d, pose, K, D, col_map, frame_to_cube, out_path, max_dots=40000):
    """Frame with the detected corners (green), the PnP-projected JSON corners
    (red) and the surface points seen by the camera (blue tint)."""
    img = cv2.cvtColor(np.asarray(frame_2d, np.uint8), cv2.COLOR_GRAY2BGR) \
        if np.ndim(frame_2d) == 2 else np.asarray(frame_2d, np.uint8).copy()
    proj, _ = cv2.projectPoints(pose["obj"], pose["rvec"], pose["tvec"], K, D)
    proj = proj.reshape(-1, 2)
    for p, q, inl in zip(pose["img"], proj, pose["inliers"]):
        cv2.circle(img, tuple(np.int32(np.round(p))), 5, (0, 255, 0), 1, cv2.LINE_AA)
        cv2.drawMarker(img, tuple(np.int32(np.round(q))), (0, 0, 255) if inl else (0, 165, 255),
                       cv2.MARKER_CROSS, 9, 1, cv2.LINE_AA)
    cv2.putText(img, "green: detected   red: PnP projection of the JSON corners",
                (10, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 1, cv2.LINE_AA)
    cv2.imwrite(out_path, img)


def save_excel_sheet(xlsx_path, pose, err3d, hom_errs, hom_method, summary):
    """Sheet "PnP" in the registration Excel: per corner PnP 2D/3D and
    homography 3D, then the summary."""
    try:
        from openpyxl import Workbook, load_workbook
        from openpyxl.styles import Font
    except ImportError:
        return
    wb = load_workbook(xlsx_path) if os.path.exists(xlsx_path) else Workbook()
    if "PnP" in wb.sheetnames:
        del wb["PnP"]
    ws = wb.create_sheet("PnP")
    bold = Font(bold=True)
    hdr = ["marker_id", "corner", "PnP inlier", "PnP 2D err (px)", "PnP 3D err (mm)",
           f"Homography 3D err (mm, {hom_method or '-'})"]
    ws.append(hdr)
    for c in ws[1]:
        c.font = bold
    k = 0
    for m in pose["common_ids"]:
        for j in range(4):
            h = hom_errs.get((int(m), j))
            ws.append([int(m), j, bool(pose["inliers"][k]), round(float(pose["err2d_px"][k]), 4),
                       None if not np.isfinite(err3d[k]) else round(float(err3d[k]), 4),
                       None if h is None or not np.isfinite(h) else round(h, 4)])
            k += 1
    ws.append([])
    ws.append(["summary"])
    ws.cell(ws.max_row, 1).font = bold
    for key, val in summary:
        ws.append([key, val])
    for col, w in zip("ABCDEF", (12, 8, 11, 16, 16, 28)):
        ws.column_dimensions[col].width = w
    wb.save(xlsx_path)


# =============================================================================
# Entry point (called by pipeline_roi.run_full_pipeline_roi)
# =============================================================================

def run_pnp(result, aruco_3d, pnp_cfg, output_dir, sample_name, *, border_px=2,
            reflectance_norm=True, pc_chunk_size=100_000, export_ply_file=True,
            export_npy_file=True, save_pointcloud=True, save_images=True):
    """PnP registration on a finished homography result (single or roi mode).

    Never raises for a missing prerequisite: returns {"skipped": reason} so the
    homography outputs stay valid. Adds nothing to the homography files except
    the "PnP" sheet of the Excel report.
    """
    from .pipeline import build_and_export_pointcloud_streaming

    cfg = dict(pnp_cfg or {})
    print("\n" + "=" * 68 + "\nPnP REGISTRATION (perspective HSI camera, alongside the "
          "homography)\n" + "=" * 68)
    try:
        roi = bool(result.get("is_roi_mode"))
        frame = result["png_2d"] if roi else result["hsi_2d"]
        frame_size = (frame.shape[1], frame.shape[0])
        cube = result["cube"]
        cube_size = (cube.shape[1], cube.shape[0])
        frame_to_cube = (np.linalg.inv(result["T_roi_to_png"])
                         if roi and result.get("T_roi_to_png") is not None else None)
        K, D, kinfo = load_intrinsics(cfg.get("intrinsics"), frame_size)
        print(f"[PnP] Intrinsics: {kinfo['path']}")
        print(f"      fx={K[0,0]:.1f} fy={K[1,1]:.1f} cx={K[0,2]:.1f} cy={K[1,2]:.1f}  "
              f"D={np.round(D, 4).tolist()}")
        pose = estimate_pose(aruco_3d, result["data_hsi"], K, D,
                             ransac_reproj_px=cfg.get("ransac_reproj_px", 3.0),
                             refine=cfg.get("refine", True))
    except PnPUnavailable as exc:
        print(f"[PnP] SKIPPED: {exc}")
        return {"skipped": str(exc)}

    e2 = _stats(pose["err2d_px"][pose["inliers"]])
    dist = float(np.linalg.norm(pose["C"] - pose["obj"].mean(0)))
    print(f"[PnP] Markers {pose['common_ids']}  inliers {int(pose['inliers'].sum())}/"
          f"{len(pose['inliers'])}")
    print(f"[PnP] Camera centre (mesh mm): {np.round(pose['C'], 2).tolist()}  "
          f"distance to the markers {dist:.1f} mm")
    print(f"[PnP] 2D reprojection (inliers): mean {e2['mean']:.4f} px  "
          f"max {e2['max']:.4f} px")

    xyz_map, depth_map = result["xyz_map"], result["depth_map"]
    origin_xy, res = result["origin_xy"], float(result["res_pc"])
    err3d, hits = corner_errors_3d(pose, aruco_3d, result["data_hsi"], K, D,
                                   depth_map, origin_xy, res)
    e3 = _stats(err3d)
    hom_errs, hom_method = _homography_corner_errors(result, pose["common_ids"])
    h3 = _stats([hom_errs.get((int(m), j), np.nan)
                 for m in pose["common_ids"] for j in range(4)])
    print(f"[PnP] 3D error (rays on the surface, {res} mm/px grid): "
          + (f"mean {e3['mean']:.4f} mm  median {e3['median']:.4f} mm  ({e3['n']} corners)"
             if e3["n"] else "no corner ray hit the surface"))
    if h3["n"]:
        print(f"[PnP] Homography 3D error, same corners ({hom_method}): "
              f"mean {h3['mean']:.4f} mm  median {h3['median']:.4f} mm")
    better = None
    if e3["n"] and h3["n"]:
        better = "pnp" if e3["mean"] < h3["mean"] else "homography"
        print(f"[PnP] Lower 3D error: {better.upper()}")

    col_map, row_map, angle_map, pstats = project_surface(
        xyz_map, pose, K, D, frame_size, cube_size, frame_to_cube,
        border_px=border_px, occlusion_tol_mm=cfg.get("occlusion_tol_mm", 1.0),
        max_view_angle_deg=cfg.get("max_view_angle_deg", 85.0), res_mm=res,
        origin_xy=origin_xy)
    print(f"[PnP] Surface points: {pstats['surface']:,}  in frame {pstats['in_frame']:,}  "
          f"occluded {pstats['occluded']:,}  grazing {pstats['grazing']:,}  "
          f"-> {pstats['valid']:,} with a spectrum")

    n_valid = pstats["valid"]
    if save_pointcloud and cfg.get("save_pointcloud", True) and n_valid and \
            (export_ply_file or export_npy_file):
        base = os.path.join(output_dir, f"spectral_pointcloud_{sample_name}_pnp")
        _, n_valid = build_and_export_pointcloud_streaming(
            cube=cube, xyz_map=xyz_map, H_inv=None, hsi_maps=(col_map, row_map),
            output_ply_path=(base + ".ply") if export_ply_file else None,
            output_npz_prefix=base if export_npy_file else None,
            wavelengths=result.get("wavelengths"), border_px=border_px,
            reflectance_norm=reflectance_norm, chunk_size=pc_chunk_size)

    if save_images:
        save_overlay(frame, pose, K, D, col_map, frame_to_cube,
                     os.path.join(output_dir, f"{sample_name}_pnp_reprojection.png"))
        a = np.nan_to_num(angle_map, nan=90.0)
        vis = cv2.applyColorMap(np.uint8(np.clip(a / 90.0 * 255, 0, 255)), cv2.COLORMAP_TURBO)
        vis[~np.isfinite(col_map)] //= 3
        cv2.imwrite(os.path.join(output_dir, f"{sample_name}_pnp_view_angle.png"), vis)

    report = {
        "intrinsics": {**kinfo, "K": K.tolist(), "D": D.tolist()},
        "frame": "liveview_png" if roi else "hsi_cube",
        "pose": {"rvec": pose["rvec"].tolist(), "tvec_mm": pose["tvec"].tolist(),
                 "R": pose["R"].tolist(), "camera_centre_mm": pose["C"].tolist(),
                 "distance_to_markers_mm": dist},
        "markers": [int(m) for m in pose["common_ids"]],
        "inliers": int(pose["inliers"].sum()), "corners": int(len(pose["inliers"])),
        "err2d_px": {**e2, "per_corner": [float(x) for x in pose["err2d_px"]]},
        "err3d_mm": {**e3, "per_corner": [None if not np.isfinite(x) else float(x)
                                          for x in err3d]},
        "homography_err3d_mm": {**h3, "lookup": hom_method},
        "lower_3d_error": better,
        "grid_mm_per_px": res,
        "pointcloud": {**pstats, "exported": int(n_valid)},
        "settings": {k: (str(v) if k == "intrinsics" else v) for k, v in cfg.items()},
    }
    with open(os.path.join(output_dir, f"{sample_name}_pnp.json"), "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2)

    xlsx = os.path.join(output_dir, f"{sample_name}_registration_errors.xlsx")
    try:
        save_excel_sheet(xlsx, pose, err3d, hom_errs, hom_method, [
            ("intrinsics", kinfo["path"]),
            ("camera distance to markers (mm)", round(dist, 2)),
            ("PnP 2D mean (px, inliers)", e2["mean"]),
            ("PnP 3D mean (mm)", e3["mean"]), ("PnP 3D median (mm)", e3["median"]),
            ("Homography 3D mean (mm)", h3["mean"]),
            ("Homography 3D median (mm)", h3["median"]),
            ("lower 3D error", better),
            ("PnP point cloud points", int(n_valid)),
        ])
    except Exception as exc:          # the report must not break the run
        print(f"[PnP] Excel sheet not written: {exc}")
    print(f"[PnP] Report: {os.path.join(output_dir, f'{sample_name}_pnp.json')}")

    return {"skipped": None, "pose": pose, "K": K, "D": D, "err2d_px": pose["err2d_px"],
            "err3d_mm": err3d, "err3d_stats": e3, "err2d_stats": e2,
            "homography_err3d_stats": h3, "lower_3d_error": better,
            "col_map": col_map, "row_map": row_map, "n_valid": int(n_valid),
            "stats": pstats}


def pnp_settings(cfg):
    """registration.pnp of a RegistrationConfig as the dict run_pnp reads."""
    d = cfg.pnp.model_dump()
    d["intrinsics"] = str(d["intrinsics"]) if d.get("intrinsics") else None
    return d


def summary_columns(result):
    """Flat PnP metrics for the batch / sweep summaries (NaN when skipped)."""
    nan = float("nan")
    p = (result or {}).get("pnp") or {}
    if p.get("skipped") is not None or "err3d_stats" not in p:
        return {"PnP_2D_mean_px": nan, "PnP_3D_mean_mm": nan, "PnP_3D_median_mm": nan,
                "PnP_lower_3D": "skipped" if p else ""}
    e2, e3 = p["err2d_stats"], p["err3d_stats"]
    f = (lambda v: nan if v is None else float(v))
    return {"PnP_2D_mean_px": f(e2["mean"]), "PnP_3D_mean_mm": f(e3["mean"]),
            "PnP_3D_median_mm": f(e3["median"]), "PnP_lower_3D": p.get("lower_3d_error") or ""}
