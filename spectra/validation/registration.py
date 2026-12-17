# -*- coding: utf-8 -*-
"""Phase 2 — the HSI -> 3D registration, on one sample (Protocollo, Fase 2).

Separated from the reconstruction (phase 1): the reference is the marker
corners as VISION reconstructed them (aruco_markers_3d.json, output frame),
not the CAD, so the reconstruction error does not enter these numbers.

1. Same inputs and steps as the registration stage: the HSI image (or the
   LiveView PNG in roi mode), the vision surface (registration.source: mesh |
   cloud), the orthographic top-view render at resolution_reg (homography) and
   at resolution (3D lookup), ArUco on the HSI image, homography HSI -> render.
2. Leave-one-marker-out (hold-out, the protocol's TRE): for every marker seen
   in both, the homography is fitted on the corners of the OTHER markers and
   evaluated on the 4 corners of the one left out:
     2D   reprojection error in HSI pixels (render corners mapped back by H^-1
          vs the detected ones) and in mm (HSI corners mapped by H vs the
          render corners: the render is metric, mm = px x resolution_reg)
     3D   HSI corner -> H -> render -> (X, Y, Z) on the surface vs the JSON
          corner: norm, in plane (xy) and in depth (z)
   FRE: the same errors with the homography fitted on ALL markers (what the
   registration stage reports), for comparison.
3. Outputs in RESULTS/<date>/<sample>/<model>/validation/registration/: metrics.json,
   overlay.png (detected corners vs the hold-out predictions), and a copy of
   the registration stage's Excel reports (<sample>_registration_errors.xlsx,
   <sample>_sweep_resolution_summary.xlsx) from RESULTS/<date>/<sample>/<model>/registration/.

4. Bersagli (targets.py, validation.registration.targets): every marker lies
   on the marker plane (z = 0), so the marker TRE cannot see the error above
   it. The bersagli of the phantom are at known heights (hole mouths of the
   STL, moved to the output frame by the markers): found in the HSI image,
   mapped by the same homography + 3D lookup, they give the error above the
   plane (parallax): per bersaglio, vs height, the HSI camera centre implied
   by it, and the error left after a parallax correction (leave-one-out).
"""

from __future__ import annotations

import json
import re
import time
from pathlib import Path
from typing import Any, Dict, List, Optional

import numpy as np


def _stats(x) -> dict:
    x = np.asarray(x, dtype=float)
    x = x[np.isfinite(x)]
    if x.size == 0:
        return {"n": 0}
    return {"n": int(x.size), "mean": float(x.mean()), "median": float(np.median(x)),
            "std": float(x.std()), "p95": float(np.percentile(x, 95)), "max": float(x.max())}


def _case_info(vcfg, sample: str) -> dict:
    m = re.match(vcfg.sample_pattern, sample)
    g = m.groupdict() if m else {}
    return {"phantom": vcfg.cases.get(sample) or g.get("phantom"),
            "pose": g.get("pose"), "rep": g.get("rep")}


def resolved_paths(cfg, vision_dir: Path):
    """registration.paths filled as the registration stage would, on this vision run."""
    from ..orchestrator import resolve_unified_paths

    return resolve_unified_paths(cfg, vision_dir=vision_dir).registration


def is_roi(rcfg) -> bool:
    return rcfg.mode == "roi" or (rcfg.mode == "sweep" and rcfg.sweep.roi_mode)


def missing_inputs(cfg, vision_dir: Path) -> List[str]:
    """Inputs of the registration validation that are not on disk."""
    r = resolved_paths(cfg, vision_dir)
    need = [r.paths.mesh, r.paths.aruco_json] + ([r.paths.liveview_png] if is_roi(r)
                                                 else [r.paths.hsi_hdr])
    return [str(p) for p in need if p is None or not Path(p).is_file()]


def _render(surface, res: float, margin: float):
    try:
        from ..registration.render_gpu import render_orthographic_topview_gpu as fn
    except Exception:                       # no torch / cupy: CPU ray casting
        from ..registration.pipeline import render_orthographic_topview as fn
    return fn(surface, resolution_mm_per_px=res, margin_mm=margin)


def _errors(H, H_pc, ids, data_img, data_reg, aruco_3d, xyz_pc, res_reg, lookup) -> dict:
    """Per-corner errors of the markers ``ids`` for one homography (HSI -> render_reg)."""
    import cv2
    from ..registration.pipeline import lookup_3d

    img = np.vstack([data_img[m] for m in ids]).astype(np.float32)
    ren = np.vstack([data_reg[m] for m in ids]).astype(np.float32)
    gt = np.vstack([aruco_3d[m] for m in ids]).astype(np.float64)
    fwd = cv2.perspectiveTransform(img.reshape(-1, 1, 2), H).reshape(-1, 2)
    back = cv2.perspectiveTransform(ren.reshape(-1, 1, 2), np.linalg.inv(H)).reshape(-1, 2)
    pc = cv2.perspectiveTransform(img.reshape(-1, 1, 2), H_pc).reshape(-1, 2)
    xyz = np.asarray(lookup_3d(pc, xyz_pc, mode=lookup, verbose=False), dtype=np.float64)
    d = xyz - gt
    return {"marker": np.repeat(ids, 4), "corner": np.tile(np.arange(4), len(ids)),
            "px": np.linalg.norm(back - img, axis=1),
            "mm2d": np.linalg.norm(fwd - ren, axis=1) * res_reg,
            "d3": d, "pred_img": back}


REPORTS = ("{s}_registration_errors.xlsx", "{s}_sweep_resolution_summary.xlsx")


def copy_registration_reports(reg_dir, sample: str, out_dir: Path) -> dict:
    """Copies the Excel reports of the registration stage (error report, sweep
    summary) next to the validation outputs; the originals stay in registration/."""
    import shutil

    files = {}
    if reg_dir is None:
        return files
    for name in (n.format(s=sample) for n in REPORTS):
        src = Path(reg_dir) / name
        if src.is_file():
            out_dir.mkdir(parents=True, exist_ok=True)
            shutil.copy2(src, out_dir / name)
            files[name.split(f"{sample}_", 1)[1].rsplit(".", 1)[0]] = name
    if not files:
        print(f"[validation] no registration Excel report in {reg_dir} to copy")
    return files


def _summary(e: dict) -> dict:
    d = e["d3"]
    return {"reproj_px": _stats(e["px"]), "reproj_mm": _stats(e["mm2d"]),
            "err3d_mm": _stats(np.linalg.norm(d, axis=1)),
            "err_xy_mm": _stats(np.linalg.norm(d[:, :2], axis=1)),
            "err_z_abs_mm": _stats(np.abs(d[:, 2])),
            "err_z_signed_mean_mm": float(np.nanmean(d[:, 2])) if np.isfinite(d[:, 2]).any() else None,
            "n_no_surface": int((~np.isfinite(d[:, 0])).sum())}


def _rows(e: dict, which: str) -> List[dict]:
    return [{"set": which, "marker": int(m), "corner": int(c), "reproj_px": float(p),
             "reproj_mm": float(q), "dx_mm": float(v[0]), "dy_mm": float(v[1]), "dz_mm": float(v[2]),
             "err3d_mm": float(np.linalg.norm(v)), "err_xy_mm": float(np.linalg.norm(v[:2]))}
            for m, c, p, q, v in zip(e["marker"], e["corner"], e["px"], e["mm2d"], e["d3"])]


def _overlay(path: Path, img, data_img, pred: Dict[int, np.ndarray], targets=()) -> Optional[str]:
    """Markers: detected corners (green) vs hold-out predictions (red cross).
    Bersagli: predicted pixel (cyan cross), spot found (yellow circle)."""
    import cv2

    from .targets import _to_u8

    img = _to_u8(img) if img.dtype != np.uint8 else img
    vis = cv2.cvtColor(img, cv2.COLOR_GRAY2BGR) if img.ndim == 2 else img.copy()
    for mid, c in data_img.items():
        cv2.polylines(vis, [np.round(c).astype(np.int32).reshape(-1, 1, 2)], True, (0, 255, 0), 1)
        cv2.putText(vis, str(mid), tuple(int(v) for v in c.mean(0)), cv2.FONT_HERSHEY_SIMPLEX,
                    0.4, (0, 255, 0), 1)
    for c in pred.values():
        for p in c:
            cv2.drawMarker(vis, (int(round(p[0])), int(round(p[1]))), (0, 0, 255),
                           cv2.MARKER_CROSS, 6, 1)
    for exp, found in targets:
        if exp is not None:
            cv2.drawMarker(vis, (int(round(exp[0])), int(round(exp[1]))), (255, 255, 0),
                           cv2.MARKER_TILTED_CROSS, 6, 1)
        if found is not None:
            cv2.circle(vis, (int(round(found[0])), int(round(found[1]))), 5, (0, 255, 255), 1)
    cv2.imwrite(str(path), vis)
    return path.name


def validate_registration(cfg, vision_dir: Path, out_dir: Path) -> Dict[str, Any]:
    from ..registration import pipeline as P
    from ..registration.runner import _ARUCO_DICT_MAP

    t0 = time.time()
    vcfg = cfg.validation
    opt = vcfg.registration
    sample = cfg.sample_name
    rcfg = resolved_paths(cfg, vision_dir)
    det = rcfg.detection
    missing = missing_inputs(cfg, vision_dir)
    if missing:
        raise SystemExit(f"[validation] registration of {sample}: missing {missing}")
    roi = is_roi(rcfg)
    res_reg = float(rcfg.render.resolution_reg_mm_per_px)
    res_pc = float(rcfg.render.resolution_mm_per_px)
    print(f"[validation] registration — sample {sample}, surface {rcfg.paths.mesh} "
          f"(source {rcfg.source}), {'LiveView PNG' if roi else 'HSI'} "
          f"{rcfg.paths.liveview_png if roi else rcfg.paths.hsi_hdr}")

    # ------------------------------------------------- image + ArUco (2D) --
    if roi:
        from ..registration.roi_align import load_liveview_png

        img = load_liveview_png(str(rcfg.paths.liveview_png))
    else:
        cube, meta = P.load_envi(str(rcfg.paths.hsi_hdr))
        img = P.extract_2d_from_hsi(cube, meta, method=det.hsi_extraction_method,
                                    equalize_method=det.equalize_method)
        del cube
    dict_cv = _ARUCO_DICT_MAP.get((det.aruco_dict or "4x4_50").upper())
    data_img, _ = P.detect_aruco(img, aruco_dict_type=dict_cv, use_subpix=det.use_subpix,
                                 subpix_winsize=det.subpix_winsize, tune_detector=det.tune_detector)

    # -------------------------------------------------- surface + renders --
    aruco_3d, _ = P.load_aruco_3d_json(str(rcfg.paths.aruco_json), scale_m_to_mm=True)
    surface = P.load_mesh(str(rcfg.paths.mesh), scale_m_to_mm=True)
    _, _, xyz_reg, origin_reg, res_reg = _render(surface, res_reg, rcfg.render.margin_mm)
    if abs(res_pc - res_reg) > 1e-6:
        _, _, xyz_pc, origin_pc, res_pc = _render(surface, res_pc, rcfg.render.margin_mm)
    else:
        xyz_pc, origin_pc, res_pc = xyz_reg, origin_reg, res_reg
    del xyz_reg
    if np.abs(np.subtract(origin_reg, origin_pc)).max() > 1e-6:
        raise SystemExit("[validation] the two renders have different origins")
    data_reg = P.project_aruco3d_to_render(aruco_3d, origin_reg, res_reg)
    S = np.diag([res_reg / res_pc, res_reg / res_pc, 1.0])

    ids = sorted(set(data_img) & set(data_reg) & set(aruco_3d))
    print(f"[validation] markers: HSI {sorted(data_img)}, JSON {sorted(aruco_3d)}, common {ids}")
    if len(ids) < opt.min_fit_markers + 1:
        raise SystemExit(f"[validation] {len(ids)} markers in both the HSI and the JSON: the "
                         f"hold-out needs at least min_fit_markers + 1 = {opt.min_fit_markers + 1}")

    def fit(use):
        src = np.vstack([data_img[m] for m in use]).astype(np.float32)
        dst = np.vstack([data_reg[m] for m in use]).astype(np.float32)
        H, mask = P.compute_homography(src, dst, tag=f" fit {use}")
        return H, int(mask.ravel().sum()), len(src)

    # ------------------------------------------------- hold-out + all-fit --
    loo, per_marker, pred = [], {}, {}
    for m in ids:
        H, inl, n = fit([i for i in ids if i != m])
        e = _errors(H, S @ H, [m], data_img, data_reg, aruco_3d, xyz_pc, res_reg, opt.lookup)
        loo.append(e)
        pred[m] = e["pred_img"]
        per_marker[str(m)] = {"fit_inliers": f"{inl}/{n}", **{
            k: v.get("mean") if isinstance(v, dict) else v for k, v in _summary(e).items()}}
    tre = {k: np.concatenate([e[k] for e in loo]) for k in ("marker", "corner", "px", "mm2d", "d3")}
    H, inl, n = fit(ids)
    fre = _errors(H, S @ H, ids, data_img, data_reg, aruco_3d, xyz_pc, res_reg, opt.lookup)

    s_tre, s_fre = _summary(tre), _summary(fre)
    thr = opt.thresholds
    # Acceptance: mean 3D error only (the reprojection in px stays in tre /
    # fre as information, it is not a criterion).
    checks = {
        f"tre_mm_mean < {thr.tre_mm:g}": bool(s_tre["err3d_mm"].get("mean", np.inf) < thr.tre_mm),
    }

    # ---------------------------------------------- bersagli (parallax) --
    targets: Dict[str, Any] = {"skipped": "disabled (validation.registration.targets.enabled)"}
    if opt.targets.enabled:
        from .targets import pnp_pose, validate_targets

        pnp = pnp_pose(rcfg, img, data_img, aruco_3d)
        if pnp.get("skipped"):
            print(f"[validation] PnP: {pnp['skipped']}")
        try:
            targets = validate_targets(cfg, vision_dir, img=img, H=H, S=S, origin_reg=origin_reg,
                                       res_reg=res_reg, xyz_pc=xyz_pc, aruco_3d=aruco_3d,
                                       lookup=opt.lookup,
                                       vision_metrics=Path(out_dir).parent / "vision" / "metrics.json",
                                       pnp=pnp, res_pc=res_pc)
        except SystemExit as exc:           # e.g. no phantom / STL, no RGB reference
            targets = {"skipped": str(exc)}
            if "bersagli:" in str(exc):      # no RGB reference: not validated, no CAD fallback
                targets["not_validated"] = True
        except Exception as exc:            # the marker TRE is still valid
            targets = {"skipped": f"{type(exc).__name__}: {exc}"}
    draw = targets.pop("draw", ())

    rgb_t = targets.get("rgb") or {}
    if rgb_t.get("n"):
        checks[f"targets_rgb_err3d_mm_mean < {thr.tre_mm:g}"] = bool(
            rgb_t["err3d_mm"].get("mean", np.inf) < thr.tre_mm)
    elif targets.get("not_validated"):
        checks[f"targets_rgb_err3d_mm_mean < {thr.tre_mm:g}"] = False

    # ------------------------------------------------------------ outputs --
    out_dir.mkdir(parents=True, exist_ok=True)
    files = {"metrics": "metrics.json"}
    if opt.save_overlay:
        files["overlay"] = _overlay(out_dir / "overlay.png", img, data_img, pred, draw)
    files.update(copy_registration_reports(rcfg.paths.output_dir, sample, out_dir))
    result = {
        "sample": sample, **_case_info(vcfg, sample),
        # out_dir = RESULTS/<date>/<sample>/<model>/validation/registration
        "date": Path(out_dir).parents[3].name if len(Path(out_dir).parents) > 3 else None,
        "model": Path(out_dir).parents[1].name if len(Path(out_dir).parents) > 1 else None,
        "vision_dir": str(vision_dir), "surface": str(rcfg.paths.mesh), "source": rcfg.source,
        "image": str(rcfg.paths.liveview_png if roi else rcfg.paths.hsi_hdr),
        "mode": "roi (LiveView PNG)" if roi else "single (HSI)",
        "reference": "marker corners reconstructed by vision (aruco_markers_3d.json): phase 1 excluded",
        "units": "mm, px", "resolution_reg_mm_per_px": res_reg, "resolution_mm_per_px": res_pc,
        "lookup": opt.lookup,
        "markers": {"hsi": sorted(int(i) for i in data_img), "json": sorted(int(i) for i in aruco_3d),
                    "used": [int(i) for i in ids]},
        "tre": s_tre, "fre": {**s_fre, "fit_inliers": f"{inl}/{n}"},
        "per_marker_tre": per_marker, "checks": checks, "targets": targets,
        "corners": _rows(tre, "tre") + _rows(fre, "fre"),
        "note": "TRE = leave-one-marker-out (homography fitted on the other markers); "
                "FRE = fitted on all of them. Markers lie at z = 0: the error above the "
                "marker plane (parallax) is in 'targets' (bersagli of the phantom, fitted "
                "homography on all markers; primary truth = targets.rgb, the bersagli "
                "measured in the RGB views by the vision validation; the other blocks "
                "use the CAD via the markers). Checks: mean 3D error only; reproj_px is "
                "information.",
        "files": files, "elapsed_s": round(time.time() - t0, 2),
    }
    (out_dir / "metrics.json").write_text(json.dumps(result, indent=2), encoding="utf-8")

    t = s_tre
    print(f"[validation] TRE (leave-one-marker-out, {len(ids)} markers): 3D mean "
          f"{t['err3d_mm'].get('mean', float('nan')):.3f} mm (xy {t['err_xy_mm'].get('mean', float('nan')):.3f}, "
          f"|z| {t['err_z_abs_mm'].get('mean', float('nan')):.3f}), reprojection "
          f"{t['reproj_px'].get('mean', float('nan')):.2f} px / {t['reproj_mm'].get('mean', float('nan')):.3f} mm; "
          f"FRE 3D {s_fre['err3d_mm'].get('mean', float('nan')):.3f} mm")
    tg = targets
    rg = tg.get("rgb") or {}
    if rg.get("n"):
        reg_ = rg.get("err_xy_vs_height") or {}
        print(f"[validation] bersagli vs RGB reference ({rg['n']}): 3D "
              f"{rg['err3d_mm']['mean']:.3f}+-{rg['err3d_mm']['std']:.3f} mm (max {rg['err3d_mm']['max']:.3f}), "
              f"|xy| {rg['err_xy_mm']['mean']:.3f}+-{rg['err_xy_mm']['std']:.3f}, "
              f"|z| {rg['err_z_abs_mm']['mean']:.3f}+-{rg['err_z_abs_mm']['std']:.3f} mm"
              + (f"; |e_xy| = {reg_['a_mm']:.3f} + {reg_['b_mm_per_mm']:.4f} h (r {reg_['r']:.2f})"
                 if reg_ else ""))
    elif tg.get("not_validated"):
        print(f"[validation] ERROR bersagli NOT validated: {tg['skipped']}")
    if tg.get("n_found"):
        cm = tg.get("camera_model") or {}
        cam = (f"HSI camera centre {np.round(cm['centre_mm'], 1).tolist()} mm"
               if cm.get("kind") == "perspective" else
               f"view angle {cm['view_angle_deg']:.1f} deg (orthographic)" if cm else "no camera model")
        co = (tg.get("corrected_loo") or {}).get("err_xy_mm", {})
        print(f"[validation] bersagli vs CAD (secondary): {tg['n_found']}/{tg['n_facing_up']} found in the image, height "
              f"{tg['height_mm']['min']:.1f}-{tg['height_mm']['max']:.1f} mm; error 3D mean {tg['err3d_mm']['mean']:.3f} mm (xy {tg['err_xy_mm']['mean']:.3f}, "
              f"|z| {tg['err_z_abs_mm']['mean']:.3f}), parallax xy mean {tg['parallax_xy_mm']['mean']:.3f} mm; "
              f"{cam}" + (f"; corrected (LOO) xy mean {co['mean']:.3f} mm" if co.get('n') else ""))
        pb = tg.get("pnp") or {}
        vs = pb.get("vs_homography") or {}
        if vs:
            h, p = vs["homography"], vs["pnp"]
            print(f"[validation] bersagli PnP vs homography ({vs['n']} bersagli): 3D "
                  f"{p['err3d_mm']['mean']:.3f} vs {h['err3d_mm']['mean']:.3f} mm, xy "
                  f"{p['err_xy_mm']['mean']:.3f} vs {h['err_xy_mm']['mean']:.3f}, |z| "
                  f"{p['err_z_abs_mm']['mean']:.3f} vs {h['err_z_abs_mm']['mean']:.3f}; PnP camera "
                  f"z {pb['camera_height_mm']:.1f} mm, truth reprojection "
                  f"{pb['truth_reproj_px'].get('mean', float('nan')):.2f} px -> lower 3D: "
                  f"{vs['lower_err3d'].upper()}")
        elif pb.get("skipped"):
            print(f"[validation] bersagli PnP: {pb['skipped']}")
    elif "skipped" in tg or "note" in tg:
        print(f"[validation] bersagli: {tg.get('skipped') or tg.get('note')}")
    print(f"[validation] checks: " + ", ".join(f"{k} {'OK' if v else 'NO'}" for k, v in checks.items()))
    print(f"[validation] outputs in {out_dir} ({result['elapsed_s']} s)")
    return result


#: (block, metric): mean / std / max in the summary. TRE = leave-one-marker-out.
SUMMARY_KEYS = [("tre", "err3d_mm"), ("tre", "err_xy_mm"), ("tre", "err_z_abs_mm"),
                ("fre", "err3d_mm"), ("tre", "reproj_px"), ("tre", "reproj_mm")]
#: Bersagli, primary reference = RGB measurement (targets.rgb).
TARGET_KEYS = ["err3d_mm", "err_xy_mm", "err_z_abs_mm"]
#: Bersagli, secondary reference = CAD (top level of targets).
TARGET_CAD_KEYS = ["err3d_mm", "err_xy_mm", "err_z_abs_mm", "parallax_xy_mm", "height_mm"]


def summarize(cfg) -> Path:
    """Every validation/registration/metrics.json under results_root (every
    sample, every model) ->
    RESULTS/_validation/registration_summary.xlsx (+ .json)."""
    rows = []
    # RESULTS/<date>/<sample>/<model>/validation/registration/metrics.json
    for p in sorted(Path(cfg.results_root).glob("*/*/*/validation/registration/metrics.json")):
        r = json.loads(p.read_text(encoding="utf-8"))
        row = {"date": p.parents[4].name, "sample": r["sample"], "model": p.parents[2].name,
               "phantom": r.get("phantom"),
               "pose": r.get("pose"), "rep": r.get("rep"), "source": r.get("source"),
               "n_markers": len(r["markers"]["used"])}
        for s, k in SUMMARY_KEYS:
            for st in ("mean", "std", "max"):
                row[f"{s}.{k}.{st}"] = r[s][k].get(st)
        tg = r.get("targets") or {}
        rg = tg.get("rgb") or {}
        row["targets.rgb.n"] = rg.get("n")
        for k in TARGET_KEYS:
            for st in ("mean", "std", "max"):
                row[f"targets.rgb.{k}.{st}"] = (rg.get(k) or {}).get(st)
        hr = rg.get("err_xy_vs_height") or {}
        row["targets.rgb.err_xy_vs_height.a_mm"] = hr.get("a_mm")
        row["targets.rgb.err_xy_vs_height.b_mm_per_mm"] = hr.get("b_mm_per_mm")
        row["targets.rgb.err_xy_vs_height.r"] = hr.get("r")
        row["targets.skipped"] = tg.get("skipped")
        row["targets.n_found"] = tg.get("n_found")
        for k in TARGET_CAD_KEYS:
            row[f"targets.cad.{k}.mean"] = (tg.get(k) or {}).get("mean")
            row[f"targets.cad.{k}.max"] = (tg.get(k) or {}).get("max")
        cm = tg.get("camera_model") or {}
        row["targets.camera_model"] = cm.get("kind")
        row["targets.camera_height_mm"] = cm["centre_mm"][2] if cm.get("kind") == "perspective" else None
        row["targets.view_angle_deg"] = ((tg.get("height_fit") or {}).get("parallax_vs_height") or {}).get(
            "view_angle_deg", cm.get("view_angle_deg"))
        row["targets.corrected_loo.err_xy_mm.mean"] = (
            (tg.get("corrected_loo") or {}).get("err_xy_mm") or {}).get("mean")
        pb = tg.get("pnp") or {}
        vs = pb.get("vs_homography") or {}
        row["targets.pnp.camera_height_mm"] = pb.get("camera_height_mm")
        row["targets.pnp.truth_reproj_px.mean"] = (pb.get("truth_reproj_px") or {}).get("mean")
        for k in ("err3d_mm", "err_xy_mm", "err_z_abs_mm"):
            row[f"targets.pnp.{k}.mean"] = (pb.get(k) or {}).get("mean")
            row[f"targets.vs.homography.{k}.mean"] = ((vs.get("homography") or {}).get(k) or {}).get("mean")
            row[f"targets.vs.pnp.{k}.mean"] = ((vs.get("pnp") or {}).get(k) or {}).get("mean")
        row["targets.vs.n"] = vs.get("n")
        row["targets.vs.lower_err3d"] = vs.get("lower_err3d")
        row.update({f"check: {k}": v for k, v in r["checks"].items()})
        rows.append(row)
    if not rows:
        raise SystemExit(f"[validation] no registration validation under {cfg.results_root}"
                         "/*/*/*/validation/registration/: run `spectra validate -m registration` first")
    out_dir = Path(cfg.results_root) / "_validation"
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "registration_summary.json").write_text(json.dumps(rows, indent=2), encoding="utf-8")
    xlsx = out_dir / "registration_summary.xlsx"
    from openpyxl import Workbook

    wb = Workbook()
    ws = wb.active
    ws.title = "Cases"
    keys = list(dict.fromkeys(k for r in rows for k in r))
    ws.append(keys)
    for r in rows:
        ws.append([r.get(k) for k in keys])
    wb.save(xlsx)
    print(f"[validation] {len(rows)} samples -> {xlsx}")
    return xlsx
