# -*- coding: utf-8 -*-
"""Phase 2 — the bersagli in the HSI image: the registration error ABOVE the
marker plane (parallax), on one sample.

The homography HSI -> render is exact only on the marker plane (z = 0). A
point at height h is seen by the HSI camera along its ray, and the homography
puts it where that ray crosses z = 0: shifted by about h * tan(view angle)
from where it is. The markers cannot measure this (they all lie at z = 0);
the bersagli of the phantom can, since their 3D position is known (the hole
mouths of the STL, fixture.find_holes) at different heights.

1. Ground truth: the hole mouths moved to the output frame of vision by the
   rigid fit of the CAD marker corners (fixture table) on the reconstructed
   ones (aruco_markers_3d.json): the same reference as the marker TRE.
   Only the holes in the phantom region and facing up (axis within
   ``max_axis_tilt_deg`` of Z) are used: the HSI camera looks from above
   (the spot is expected foreshortened by axis . Z).
2. Each bersaglio is looked for in the HSI image (or LiveView PNG) around its
   predicted pixel (fiducials.detect_spot). Pass 1 predicts with the plane
   homography only (H^-1 of the bersaglio XY); pass 2, once >= 2 are found,
   predicts with the fitted HSI camera (below), so that tall bersagli are
   searched where the parallax put them.
3. For each bersaglio found, with the homography fitted on ALL markers (what
   the registration stage uses; the bersagli are not in the fit, so this is a
   true target error):
     plane point  X0 = H(uv) on z = 0
     registered   X0 -> 3D lookup on the vision surface (what registration does)
     errors       registered - truth: 3D, in plane (xy), in depth (z);
                  parallax = |X0 - truth| in xy (independent of the surface)
4. Parallax model: the lines X0 -> truth all go through the HSI camera centre.
   Their least-squares intersection is the camera centre C (perspective), or,
   when they are almost parallel (camera far / few bersagli), one direction
   (orthographic: xy shift = s * h). Reported: C (or s), the error-vs-height
   fit (slope = tan of the mean view angle).
5. Parallax correction, leave-one-bersaglio-out: the model is fitted on the
   OTHER bersagli, then the ray C -> X0 (or along s) is cast on the
   reconstructed mesh instead of the vertical lookup: the residual error
   says how much of the error the parallax model removes.

6. PnP (perspective HSI camera, registration.pnp): with the camera pose of
   PnP on the markers (intrinsics of `spectra calibrate hsi`; the bersagli
   are not in the fit), the ray through the SAME detected pixel is
   intersected with the surface (height field of the render, what the PnP
   registration does): errors vs truth like the homography's, side by side
   on the same bersagli, plus the reprojection of the truth into the image
   (px), a check of the camera model that does not depend on the surface.

PRIMARY reference (block ``rgb``): where the vision validation of the same
run measured each bersaglio in the RGB views (measured_output_frame_mm of
validation/vision/metrics.json): the registration error alone, the
reconstruction error excluded. Error = registered (pipeline homography on
all markers + 3D lookup) - RGB reference: 3D, |xy|, |z| (mean, std, max) and
the regression |e_xy| = a + b h (h = height of the reference). Without that
file (or from another vision run) the bersagli are NOT validated: no silent
fallback on the CAD. The CAD-referenced numbers (top-level err*, height_fit,
parallax, camera model, PnP) stay as secondary blocks.
Units: mm, px; output frame of vision (markers at z = 0, Z up).
"""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any, Dict, List, Optional

import numpy as np

from . import geometry as G


def _stats(x) -> dict:
    x = np.asarray(x, dtype=float)
    x = x[np.isfinite(x)]
    if x.size == 0:
        return {"n": 0}
    return {"n": int(x.size), "mean": float(x.mean()), "median": float(np.median(x)),
            "rmse": float(np.sqrt(np.mean(x ** 2))), "std": float(x.std()),
            "min": float(x.min()), "max": float(x.max())}


def _to_u8(img: np.ndarray) -> np.ndarray:
    """Grey uint8 for the spot detection (HSI bands are float)."""
    import cv2

    if img.ndim == 3:
        img = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    if img.dtype == np.uint8:
        return img
    x = img.astype(np.float64)
    lo, hi = np.nanpercentile(x, [0.5, 99.5])
    return np.clip((np.nan_to_num(x, nan=lo) - lo) / max(hi - lo, 1e-12) * 255.0, 0, 255).astype(np.uint8)


def _persp(H: np.ndarray, pts: np.ndarray) -> np.ndarray:
    p = np.c_[np.asarray(pts, dtype=np.float64), np.ones(len(pts))] @ H.T
    return p[:, :2] / p[:, 2:3]


def _px_per_mm(H_inv: np.ndarray, ren_px: np.ndarray, res_reg: float) -> float:
    """Local scale of the HSI image at a render pixel (render: res_reg mm/px)."""
    p = np.array([ren_px, ren_px + (1.0, 0.0), ren_px + (0.0, 1.0)])
    q = _persp(H_inv, p)
    J = np.c_[q[1] - q[0], q[2] - q[0]]
    return math.sqrt(abs(np.linalg.det(J))) / res_reg


class _Render:
    def __init__(self, origin, res):
        self.x0, self.y0 = float(origin[0]), float(origin[1])
        self.res = float(res)

    def px(self, xy: np.ndarray) -> np.ndarray:
        xy = np.atleast_2d(xy)
        return np.c_[(xy[:, 0] - self.x0) / self.res, (xy[:, 1] - self.y0) / self.res]

    def mm(self, px: np.ndarray) -> np.ndarray:
        px = np.atleast_2d(px)
        return np.c_[px[:, 0] * self.res + self.x0, px[:, 1] * self.res + self.y0]


# ------------------------------------------------------------ the model ---
def fit_camera(X0: np.ndarray, T: np.ndarray, *, min_shift_mm: float = 0.05,
               max_cond: float = 1e4, min_perspective: int = 4) -> Optional[dict]:
    """The HSI camera seen through the parallax of the bersagli: X0 (on z = 0,
    from the homography) and T (truth) of every bersaglio lie on a ray of the
    camera. Perspective: the point nearest to all the lines X0 -> T, with at
    least ``min_perspective`` lines (with fewer the centre is mostly noise),
    well conditioned and above the bersagli; else orthographic: xy shift per mm of
    height s, least squares of (X0 - T)_xy = s * h. None if no bersaglio is above the plane."""
    X0, T = np.asarray(X0, float), np.asarray(T, float)
    d = T - X0
    L = np.linalg.norm(d, axis=1)
    use = (L > min_shift_mm) & (T[:, 2] > 1.0)
    if not use.any():
        return None
    if use.sum() >= max(min_perspective, 2):
        u = d[use] / L[use, None]
        P = np.eye(3)[None] - u[:, :, None] * u[:, None, :]
        A, b = P.sum(axis=0), np.einsum("nij,nj->i", P, X0[use])
        cond = float(np.linalg.cond(A))
        if cond < max_cond:
            C = np.linalg.solve(A, b)
            if C[2] > T[:, 2].max() + 50.0:
                r = [float(np.linalg.norm(Pi @ (C - x))) for Pi, x in zip(P, X0[use])]
                return {"kind": "perspective", "centre_mm": C, "cond": cond,
                        "line_rms_mm": float(np.sqrt(np.mean(np.square(r)))), "n": int(use.sum())}
    # least squares of (X0 - T)_xy = s * h: the low bersagli, whose shift is
    # mostly the homography / detection noise, weigh little
    h = T[use, 2:3]
    s = (h * (X0[use, :2] - T[use, :2])).sum(axis=0) / float((h ** 2).sum())
    return {"kind": "orthographic", "shift_per_mm": s, "n": int(use.sum())}


def plane_point(model: dict, T: np.ndarray) -> np.ndarray:
    """Where the model's camera ray through T crosses z = 0."""
    T = np.atleast_2d(T).astype(float)
    if model["kind"] == "perspective":
        C = model["centre_mm"]
        k = C[2] / (C[2] - T[:, 2])
        return C + (T - C) * k[:, None]
    return np.c_[T[:, :2] + T[:, 2:3] * model["shift_per_mm"], np.zeros(len(T))]


def ray_hit(model: dict, X0: np.ndarray, tri: np.ndarray) -> Optional[np.ndarray]:
    """The camera ray through the plane point X0, cast on the mesh ``tri``:
    the parallax-corrected position (first hit coming from the camera)."""
    if model["kind"] == "perspective":
        o = model["centre_mm"]
    else:
        up = np.r_[-model["shift_per_mm"], 1.0]
        o = X0 + 1000.0 * up / np.linalg.norm(up)
    d = X0 - o
    d = d / np.linalg.norm(d)
    t = G.ray_first_hit(o, d, tri)
    return None if t is None else o + t * d


def _model_json(m: Optional[dict]) -> Optional[dict]:
    if m is None:
        return None
    out = {k: (v.tolist() if isinstance(v, np.ndarray) else v) for k, v in m.items()}
    if m["kind"] == "orthographic":
        s = float(np.linalg.norm(m["shift_per_mm"]))
        out["view_angle_deg"] = math.degrees(math.atan(s))
    return out


# ------------------------------------------------------- RGB reference ---
def load_rgb_reference(vision_metrics: Optional[Path], vision_dir: Path) -> dict:
    """measured_output_frame_mm of every bersaglio from the vision validation
    of THIS vision run. SystemExit (clear message) when it is missing or comes
    from another run: the bersagli are not validated against the CAD instead."""
    p = Path(vision_metrics) if vision_metrics is not None else None
    hint = ("run `spectra validate --modality vision` on this run first; the bersagli of the "
            "registration are referenced to the RGB measurement, never silently to the CAD")
    if p is None or not p.is_file():
        raise SystemExit(f"[validation] bersagli: no vision validation of this run ({p}): {hint}")
    vm = json.loads(p.read_text(encoding="utf-8"))
    vd = vm.get("vision_dir")
    if vd and Path(vd).resolve() != Path(vision_dir).resolve() and \
            Path(vd).as_posix().rstrip("/").split("RESULTS/")[-1] != \
            Path(vision_dir).as_posix().rstrip("/").split("RESULTS/")[-1]:
        raise SystemExit(f"[validation] bersagli: {p} validates another vision run ({vd}, "
                         f"not {vision_dir}): {hint}")
    items = {}
    for it in (vm.get("fiducials") or {}).get("items", []):
        if it.get("measured_output_frame_mm") is not None:
            items[int(it["id"])] = it["measured_output_frame_mm"]
    if not items:
        raise SystemExit(f"[validation] bersagli: no bersaglio measured in the RGB views in {p} "
                         "(vision validation: fiducials found 0)")
    return {"path": str(p), "items": items}


def height_regression(h: np.ndarray, e_xy: np.ndarray) -> Optional[dict]:
    """|e_xy| = a + b h by least squares: a, b, Pearson r (None below 3 points
    or with less than 1 mm of height range)."""
    h, e = np.asarray(h, float), np.asarray(e_xy, float)
    g = np.isfinite(h) & np.isfinite(e)
    if g.sum() < 3 or np.ptp(h[g]) <= 1.0:
        return None
    b, a = np.polyfit(h[g], e[g], 1)
    r = float(np.corrcoef(h[g], e[g])[0, 1]) if np.std(e[g]) > 0 else 0.0
    return {"a_mm": float(a), "b_mm_per_mm": float(b), "r": r, "n": int(g.sum()),
            "height_range_mm": [float(h[g].min()), float(h[g].max())]}


def rgb_block(reg: np.ndarray, meas: np.ndarray, ok: np.ndarray, path: str):
    """Primary block: registered - RGB reference, on the bersagli found both in
    the HSI image and in the RGB views. Returns (block, e per bersaglio)."""
    e = np.full_like(reg, np.nan)
    sel = ok & np.isfinite(meas[:, 0]) & np.isfinite(reg[:, 0])
    e[sel] = reg[sel] - meas[sel]
    n3, nxy, nz = (np.linalg.norm(e[sel], axis=1), np.linalg.norm(e[sel, :2], axis=1),
                   np.abs(e[sel, 2]))
    block = {
        "reference": "bersagli measured in the RGB views by the vision validation of the same "
                     "run (measured_output_frame_mm)",
        "source": path,
        "n": int(sel.sum()), "n_found_hsi": int(ok.sum()),
        "err3d_mm": _stats(n3), "err_xy_mm": _stats(nxy), "err_z_abs_mm": _stats(nz),
        "err_z_signed_mean_mm": float(e[sel, 2].mean()) if sel.any() else None,
        "height_mm": _stats(meas[sel, 2]),
        "err_xy_vs_height": height_regression(meas[sel, 2], nxy),
    }
    return block, e


# ------------------------------------------------------------ PnP --------
def _pnp_targets(pnp: Optional[dict], uv: np.ndarray, ok: np.ndarray, truth: np.ndarray,
                 reg_h: np.ndarray, xyz_pc: np.ndarray, origin, res: float):
    """PnP block of the bersagli: (json block, per-bersaglio arrays or None).

    uv: found pixels of the bersagli ``ok`` (same detections as the homography);
    reg_h: what the homography + lookup registered (for the side-by-side)."""
    if pnp is None:
        return {"skipped": "not computed"}, None
    if pnp.get("skipped"):
        return {"skipped": pnp["skipped"]}, None
    import cv2

    from ..registration.pnp import intersect_rays_heightfield, pixel_rays

    pose, K, D = pnp["pose"], pnp["K"], pnp["D"]
    n = len(truth)
    reg = np.full((n, 3), np.nan)
    dirs = pixel_rays(uv, K, D, pose["R"], pose["C"])
    reg[ok] = intersect_rays_heightfield(pose["C"], dirs, xyz_pc[..., 2], origin, res)
    reproj = np.full(n, np.nan)
    proj, _ = cv2.projectPoints(truth[ok].astype(np.float64), pose["rvec"], pose["tvec"], K, D)
    reproj[ok] = np.linalg.norm(proj.reshape(-1, 2) - uv, axis=1)
    e = reg - truth
    eh = reg_h - truth
    both = ok & np.isfinite(reg[:, 0]) & np.isfinite(reg_h[:, 0])

    def errs(d, sel):
        return {"err3d_mm": _stats(np.linalg.norm(d[sel], axis=1)),
                "err_xy_mm": _stats(np.linalg.norm(d[sel, :2], axis=1)),
                "err_z_abs_mm": _stats(np.abs(d[sel, 2]))}

    cmp = None
    if both.any():
        h3 = float(np.mean(np.linalg.norm(eh[both], axis=1)))
        p3 = float(np.mean(np.linalg.norm(e[both], axis=1)))
        hxy = float(np.mean(np.linalg.norm(eh[both, :2], axis=1)))
        pxy = float(np.mean(np.linalg.norm(e[both, :2], axis=1)))
        cmp = {"n": int(both.sum()), "homography": errs(eh, both), "pnp": errs(e, both),
               "lower_err3d": "pnp" if p3 < h3 else "homography",
               "lower_err_xy": "pnp" if pxy < hxy else "homography"}
    mk = pose["err2d_px"][pose["inliers"]]
    block = {
        "what": "ray of the PnP camera (pose on the markers, HSI intrinsics) through the "
                "detected pixel, intersected with the render height field (what the PnP "
                "registration does); same detections as the homography",
        "intrinsics": pnp.get("intrinsics"),
        "camera_centre_mm": [float(x) for x in pose["C"]],
        "camera_height_mm": float(pose["C"][2]),
        "markers": [int(m) for m in pose["common_ids"]],
        "marker_inliers": f"{int(pose['inliers'].sum())}/{len(pose['inliers'])}",
        "marker_reproj_px": _stats(mk),
        **errs(e, ok & np.isfinite(reg[:, 0])),
        "err_z_signed_mean_mm": (float(np.nanmean(e[ok, 2])) if np.isfinite(e[ok, 2]).any()
                                 else None),
        "truth_reproj_px": _stats(reproj[ok]),
        "vs_homography": cmp,
    }
    return block, {"reg": reg, "reproj": reproj}


def pnp_pose(rcfg, img: np.ndarray, data_img: dict, aruco_3d: dict) -> dict:
    """PnP pose of the HSI camera for the validation (same function and
    settings as the registration's PnP), or {"skipped": reason}."""
    from ..registration import pnp as PNP

    cfg = rcfg.pnp
    try:
        K, D, info = PNP.load_intrinsics(str(cfg.intrinsics) if cfg.intrinsics else None,
                                         (img.shape[1], img.shape[0]))
        pose = PNP.estimate_pose(aruco_3d, data_img, K, D,
                                 ransac_reproj_px=cfg.ransac_reproj_px, refine=cfg.refine)
    except PNP.PnPUnavailable as exc:
        return {"skipped": str(exc)}
    return {"pose": pose, "K": K, "D": D, "intrinsics": info["path"]}


# ------------------------------------------------------------ main -------
def validate_targets(cfg, vision_dir: Path, *, img: np.ndarray, H: np.ndarray, S: np.ndarray,
                     origin_reg, res_reg: float, xyz_pc: np.ndarray, aruco_3d: dict,
                     lookup: str, vision_metrics: Optional[Path] = None,
                     pnp: Optional[dict] = None, res_pc: Optional[float] = None) -> Dict[str, Any]:
    """Section ``targets`` of the registration metrics (see the module
    docstring) + ``draw``: what overlay.png shows (removed before saving)."""
    from ..registration.pipeline import lookup_3d
    from . import data_dir
    from .fiducials import detect_spot, search_radius
    from .fixture import find_holes, load_mesh, read_fixture
    from .vision import _roi_box, in_xy

    vcfg = cfg.validation
    opt = vcfg.registration.targets
    from .registration import _case_info

    rgb_ref = load_rgb_reference(vision_metrics, vision_dir)

    phantom = _case_info(vcfg, cfg.sample_name)["phantom"]
    if phantom not in vcfg.phantoms:
        return {"skipped": f"phantom {phantom!r} of sample {cfg.sample_name!r} not in validation.phantoms"}
    pcfg = vcfg.phantoms[phantom]
    ddir = data_dir(cfg)
    fixture = read_fixture(ddir / vcfg.fixture_table)
    v_cad, f_cad = load_mesh(ddir / pcfg.stl)
    holes = find_holes(v_cad, f_cad)
    if len(holes) == 0:
        return {"skipped": f"no bersagli (blind holes) found in {pcfg.stl}"}
    marker_z = float(np.mean([c[:, 2].mean() for c in fixture.corners_mm.values()]))
    box = _roi_box(pcfg, v_cad, marker_z, vcfg.vision.roi_margin_mm)
    holes = holes.subset(in_xy(holes.mouth, box))   # same ids as the vision validation

    common = sorted(set(fixture.corners_mm) & set(aruco_3d))
    if len(common) < 2:
        return {"skipped": f"only markers {common} both in the table and in aruco_markers_3d.json"}
    A = np.concatenate([fixture.corners_mm[i] for i in common])
    B = np.concatenate([np.asarray(aruco_3d[i], dtype=np.float64) for i in common])
    T_k = G.kabsch(A, B)
    kabsch_rms = float(np.sqrt(np.mean(np.sum((G.apply(T_k, A) - B) ** 2, axis=1))))
    truth = G.apply(T_k, holes.mouth)
    axis = G.rotate(T_k, holes.axis)
    facing = axis[:, 2] >= math.cos(math.radians(opt.max_axis_tilt_deg))

    ren = _Render(origin_reg, res_reg)
    H_inv = np.linalg.inv(H)
    import cv2

    gray0 = _to_u8(img)
    # padded by replicating the edge, so that bersagli near the image border (the
    # search window crossing it) are still looked for with the local background
    # (a constant grey would inflate the noise estimate); the spot must be inside
    pad = max(gray0.shape) // 4
    gray = cv2.copyMakeBorder(gray0, pad, pad, pad, pad, cv2.BORDER_REPLICATE)
    r_mm = search_radius(holes, opt)

    def detect(pred_plane: np.ndarray) -> List[dict]:
        """pred_plane: [N, 3] predicted plane points (z = 0) of the bersagli."""
        rp = ren.px(pred_plane[:, :2])
        uvs = _persp(H_inv, rp)
        ks = np.array([_px_per_mm(H_inv, p, res_reg) for p in rp])
        # search radius also capped at 45% of the distance, IN THE IMAGE, to the
        # nearest other bersaglio: on steep faces they look much closer than in 3D
        cand = np.flatnonzero(facing)
        out = []
        for i in range(len(holes)):
            rec = {"id": i + 1}
            if not facing[i]:
                rec["status"] = f"axis tilted more than {opt.max_axis_tilt_deg:g} deg from Z"
                out.append(rec)
                continue
            uv, k = uvs[i], float(ks[i])
            r_px = r_mm * k
            others = cand[cand != i]
            if len(others):
                r_px = min(r_px, 0.45 * float(np.linalg.norm(uvs[others] - uv, axis=1).min()))
            # camera assumed roughly above: the disc is foreshortened by axis . Z
            det = detect_spot(gray, uv + pad, r_px, 0.5 * float(holes.diameter[i]) * k,
                              float(axis[i, 2]), opt.polarity, opt.min_contrast)
            rec.update(expected_px=[round(float(x), 2) for x in uv], px_per_mm=round(k, 4),
                       search_radius_px=round(r_px, 1), status=det["status"])
            if det["status"] == "found":
                f_uv = np.asarray(det["uv"], dtype=float) - pad
                if not (0 <= f_uv[0] < gray0.shape[1] and 0 <= f_uv[1] < gray0.shape[0]):
                    rec["status"] = "spot outside the image"
                else:
                    rec["found_px"] = [float(x) for x in f_uv]
            out.append(rec)
        # one spot, one bersaglio: when two took the same spot, the farther one drops it
        found = [i for i, r in enumerate(out) if "found_px" in r]
        for a in found:
            for b in found:
                if a >= b or "found_px" not in out[a] or "found_px" not in out[b]:
                    continue
                if np.linalg.norm(np.subtract(out[a]["found_px"], out[b]["found_px"])) < \
                        0.5 * float(max(holes.diameter[a], holes.diameter[b])) * float(ks[a]):
                    da = np.linalg.norm(np.subtract(out[a]["found_px"], uvs[a]))
                    db = np.linalg.norm(np.subtract(out[b]["found_px"], uvs[b]))
                    lose, win = (a, b) if da > db else (b, a)
                    del out[lose]["found_px"]
                    out[lose]["status"] = f"spot taken by bersaglio #{win + 1}"
        return out

    def plane_of(recs) -> np.ndarray:
        X0 = np.full((len(holes), 3), np.nan)
        for i, r in enumerate(recs):
            if "found_px" in r:
                X0[i] = np.r_[ren.mm(_persp(H, np.array([r["found_px"]])))[0], 0.0]
        return X0

    # pass 1: plane homography only; pass 2: with the camera fitted on pass 1
    pred1 = np.c_[truth[:, :2], np.zeros(len(holes))]
    recs = detect(pred1)
    X0 = plane_of(recs)
    ok = np.isfinite(X0[:, 0])
    pass2 = False
    model = fit_camera(X0[ok], truth[ok]) if ok.sum() >= 2 else None
    if model is not None:
        recs2 = detect(plane_point(model, truth))
        for i, r2 in enumerate(recs2):
            if "found_px" in r2 or "found_px" not in recs[i]:
                recs[i] = {**r2, "pass": 2}
        X0 = plane_of(recs)
        ok = np.isfinite(X0[:, 0])
        pass2 = True

    n_found = int(ok.sum())
    result: Dict[str, Any] = {
        "what": "bersagli of the phantom STL (hole mouths), found in the HSI image; truth = "
                "CAD moved to the output frame by kabsch on the reconstructed marker corners",
        "phantom": phantom, "n": len(holes), "n_facing_up": int(facing.sum()), "n_found": n_found,
        "kabsch_corner_rms_mm": kabsch_rms, "search_radius_mm": r_mm, "second_pass": pass2,
    }
    draw = [(r.get("expected_px"), r.get("found_px")) for r in recs if "expected_px" in r]
    if n_found == 0:
        result["rgb"] = {"n": 0, "note": "no bersaglio found in the HSI image"}
        result["note"] = "no bersaglio found in the HSI image (check polarity / min_contrast)"
        result["items"] = recs
        result["draw"] = draw
        return result

    # ----------------------------------------------------- what registration does --
    uv = np.array([recs[i]["found_px"] for i in np.flatnonzero(ok)])
    pc = _persp(S @ H, uv)
    reg = np.full((len(holes), 3), np.nan)
    reg[ok] = np.asarray(lookup_3d(pc, xyz_pc, mode=lookup, verbose=False), dtype=np.float64)
    e = reg - truth
    par = np.linalg.norm(X0[:, :2] - truth[:, :2], axis=1)
    h = truth[:, 2]

    # ------------------------------------------------------ model + correction --
    model = fit_camera(X0[ok], truth[ok])
    corr = np.full((len(holes), 3), np.nan)
    tri, no_mesh = None, None
    mesh_path = Path(vision_dir) / "surface_mesh.ply"
    if not mesh_path.is_file():
        no_mesh = f"{mesh_path} missing"
    else:
        v, f = load_mesh(mesh_path)
        f = np.asarray(f)
        if f.ndim != 2 or len(f) == 0:
            no_mesh = f"{mesh_path} has no faces"
        else:
            tri = (np.asarray(v, dtype=np.float64) * 1000.0)[f]
            cen = tri.mean(axis=1)
    idx = np.flatnonzero(ok)
    for i in idx:
        others = idx[idx != i]
        m_i = fit_camera(X0[others], truth[others]) if len(others) >= 2 else None
        if m_i is None or tri is None:
            continue
        near = np.linalg.norm(cen[:, :2] - X0[i, :2], axis=1) < 3.0 * r_mm + 0.5 * abs(h[i]) + 10.0
        hit = ray_hit(m_i, X0[i], tri[near]) if near.any() else None
        if hit is not None:
            corr[i] = hit
    ec = corr - truth

    # ---------------------------------------------------------------- PnP ------
    pnp_block, pn = _pnp_targets(pnp, uv, ok, truth, reg, xyz_pc, origin_reg,
                                 res_pc if res_pc else res_reg)

    # ------------------------------- PRIMARY: against the RGB measurement ------
    meas = np.full((len(holes), 3), np.nan)
    for i in range(len(holes)):
        m = rgb_ref["items"].get(i + 1)
        if m is not None:
            meas[i] = m
    rgb, e_rgb = rgb_block(reg, meas, ok, rgb_ref["path"])

    # ----------------------------------------------------------- height fit -----
    fit = None
    hh, ee = h[ok], np.linalg.norm(e[ok, :2], axis=1)
    good = np.isfinite(ee)
    if good.sum() >= 3 and np.ptp(hh[good]) > 1.0:
        slope, icpt = np.polyfit(hh[good], ee[good], 1)
        r = float(np.corrcoef(hh[good], ee[good])[0, 1])
        fit = {"err_xy_vs_height": {"slope_mm_per_mm": float(slope), "intercept_mm": float(icpt),
                                    "r": r, "view_angle_deg": math.degrees(math.atan(abs(slope)))}}
    pp = par[ok]
    if ok.sum() >= 3 and np.ptp(hh) > 1.0:
        slope, icpt = np.polyfit(hh, pp, 1)
        fit = (fit or {}) | {"parallax_vs_height": {"slope_mm_per_mm": float(slope),
                                                    "intercept_mm": float(icpt),
                                                    "view_angle_deg": math.degrees(math.atan(abs(slope)))}}

    items = []
    for i, r in enumerate(recs):
        it = {"id": i + 1, "truth_mm": [round(float(x), 4) for x in truth[i]],
              "height_mm": round(float(h[i]), 3), "diameter_mm": round(float(holes.diameter[i]), 3), **r}
        if ok[i]:
            if np.isfinite(e_rgb[i, 0]):
                it.update(rgb_reference_mm=[round(float(x), 4) for x in meas[i]],
                          rgb_d_mm=[round(float(x), 4) for x in e_rgb[i]],
                          rgb_err3d_mm=float(np.linalg.norm(e_rgb[i])),
                          rgb_err_xy_mm=float(np.linalg.norm(e_rgb[i, :2])),
                          rgb_dz_mm=float(e_rgb[i, 2]))
            it.update(plane_point_mm=[round(float(x), 4) for x in X0[i]],
                      registered_mm=[round(float(x), 4) for x in reg[i]],
                      d_mm=[round(float(x), 4) for x in e[i]],
                      err3d_mm=float(np.linalg.norm(e[i])), err_xy_mm=float(np.linalg.norm(e[i, :2])),
                      dz_mm=float(e[i, 2]), parallax_xy_mm=float(par[i]))
            if pn is not None and np.isfinite(pn["reg"][i, 0]):
                d = pn["reg"][i] - truth[i]
                it.update(pnp_registered_mm=[round(float(x), 4) for x in pn["reg"][i]],
                          pnp_err3d_mm=float(np.linalg.norm(d)),
                          pnp_err_xy_mm=float(np.linalg.norm(d[:2])), pnp_dz_mm=float(d[2]))
            if pn is not None and np.isfinite(pn["reproj"][i]):
                it["pnp_reproj_px"] = float(pn["reproj"][i])
            if np.isfinite(corr[i, 0]):
                it.update(corrected_mm=[round(float(x), 4) for x in corr[i]],
                          corrected_err3d_mm=float(np.linalg.norm(ec[i])),
                          corrected_err_xy_mm=float(np.linalg.norm(ec[i, :2])))
        items.append(it)

    result.update({
        "primary_reference": "rgb",
        "rgb": rgb,
        "cad_reference": "secondary: the blocks below (err*, height_fit, parallax, camera_model, "
                         "corrected_loo, pnp) use the CAD (hole mouths moved by kabsch on the "
                         "markers) as truth",
        "height_mm": _stats(h[ok]),
        "parallax_xy_mm": _stats(par[ok]),
        "err3d_mm": _stats(np.linalg.norm(e[ok], axis=1)),
        "err_xy_mm": _stats(np.linalg.norm(e[ok, :2], axis=1)),
        "err_z_abs_mm": _stats(np.abs(e[ok, 2])),
        "err_z_signed_mean_mm": float(np.nanmean(e[ok, 2])) if np.isfinite(e[ok, 2]).any() else None,
        "camera_model": _model_json(model),
        "height_fit": fit,
        "corrected_loo": {
            "what": "ray of the HSI camera (model fitted on the OTHER bersagli) cast on "
                    "surface_mesh.ply instead of the vertical lookup",
            "err3d_mm": _stats(np.linalg.norm(ec[ok], axis=1)),
            "err_xy_mm": _stats(np.linalg.norm(ec[ok, :2], axis=1)),
            "err_z_abs_mm": _stats(np.abs(ec[ok, 2])),
        } if tri is not None else {"skipped": no_mesh},
        "pnp": pnp_block,
        "items": items, "draw": draw,
    })
    return result
