# -*- coding: utf-8 -*-
"""Phase 3 — the coordinates in the robot base frame {B} (``spectra validate
--modality robot``). Step ``targets`` (the robot does not move): the points the
probe will touch, brought from the marker frame {M} of vision to {B} with the
B_T_M of the pipeline (spectra/base_frame.py, T_base_marker.json of the vision
run).

Points:
    markers        the marker centres (aruco_markers_3d.json, {M}); normal = +Z of {M}
    bersagli (a)   where the vision validation measured them in the RGB views
                   (validation/vision/metrics.json, measured_output_frame_mm)
    bersagli (b)   where the HSI registration put them (validation/registration/
                   metrics.json, targets.items[].registered_mm: pixel -> homography
                   on all markers -> 3D lookup on the surface, mode in ``lookup``)
Each bersaglio also gets the surface normal at the point, from the reconstructed
mesh (surface_mesh.ply): area-weighted mean of the face normals within
NORMAL_RADIUS_MM, towards the cameras (+Z of {M}); in {M} and in {B}.

Output: RESULTS/<date>/<sample>/<model>/validation/robot/targets_base.json, with
timestamp, B_T_M and its dispersion over the views. It is FROZEN before the
touches: the next steps read it and never rewrite it (re-running ``targets``
is refused once touches.json exists).
Units: mm.
"""

from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any, Optional

import numpy as np

STEPS = ("targets",)
TARGETS_JSON = "targets_base.json"
TOUCHES_JSON = "touches.json"
NORMAL_RADIUS_MM = 3.0       # faces of surface_mesh.ply averaged for the normal at a point
NORMAL_MIN_FACES = 20        # fewer within the radius: the nearest ones are used


# ----------------------------------------------------------------- helpers ---
def _same_run(a, b) -> bool:
    """Same vision run: same path, or same RESULTS/... tail (run copied from Mufasa)."""
    if not a or not b:
        return True
    pa, pb = Path(a), Path(b)
    try:
        if pa.resolve() == pb.resolve():
            return True
    except OSError:
        pass
    tail = lambda p: p.as_posix().rstrip("/").split("RESULTS/")[-1]   # noqa: E731
    return tail(pa) == tail(pb)


def find_metrics(cfg, vision_dir: Path, modality: str) -> tuple[Optional[Path], Optional[dict], str]:
    """validation/<modality>/metrics.json of THIS vision run: in this date's
    validation folder, else next to the vision run. (path, data, note)."""
    from . import output_dir

    cands = [output_dir(cfg, modality) / "metrics.json",
             Path(vision_dir).parent / "validation" / modality / "metrics.json"]
    other = None
    for p in dict.fromkeys(cands):
        if not p.is_file():
            continue
        d = json.loads(p.read_text(encoding="utf-8"))
        if _same_run(d.get("vision_dir"), vision_dir):
            return p, d, ""
        other = f"{p} validates another vision run ({d.get('vision_dir')})"
    return None, None, other or f"no {modality} validation ({' or '.join(map(str, dict.fromkeys(cands)))})"


def surface_normals(vertices_mm: np.ndarray, faces: np.ndarray, points_mm: np.ndarray,
                    radius: float = NORMAL_RADIUS_MM, up=(0.0, 0.0, 1.0)) -> tuple[np.ndarray, np.ndarray]:
    """Unit normal of the surface at each point (area-weighted face normals
    within `radius`, else the NORMAL_MIN_FACES nearest), oriented along `up`.
    Returns (normals, faces used)."""
    from scipy.spatial import cKDTree

    tri = vertices_mm[faces]
    cr = np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0])     # 2 * area * normal
    tree = cKDTree(tri.mean(axis=1))
    up = np.asarray(up, float)
    N, used = np.full((len(points_mm), 3), np.nan), np.zeros(len(points_mm), int)
    for i, p in enumerate(np.asarray(points_mm, float)):
        if not np.isfinite(p).all():
            continue
        idx = tree.query_ball_point(p, radius)
        if len(idx) < NORMAL_MIN_FACES:
            idx = tree.query(p, k=min(NORMAL_MIN_FACES, len(tri)))[1]
        n = cr[np.atleast_1d(idx)].sum(axis=0)
        n *= 1 if n @ up >= 0 else -1
        N[i], used[i] = n / np.linalg.norm(n), len(np.atleast_1d(idx))
    return N, used


def _pt(T: np.ndarray, p) -> list:
    return [round(float(x), 4) for x in (T[:3, :3] @ np.asarray(p, float) + T[:3, 3])]


def _vec(T: np.ndarray, v) -> list:
    return [round(float(x), 6) for x in (T[:3, :3] @ np.asarray(v, float))]


def _r(v, nd=4) -> list:
    return [round(float(x), nd) for x in v]


# ----------------------------------------------------------------- targets ---
def build_targets(cfg, vision_dir: Path) -> dict[str, Any]:
    """targets_base.json content (nothing written)."""
    from .. import base_frame
    from .fixture import load_mesh

    vision_dir = Path(vision_dir)
    bf = base_frame.ensure(cfg, vision_dir)           # T_base_marker.json of the pipeline
    T = np.asarray(bf["T_base_marker"], float)
    warnings = []
    he = bf.get("hand_eye") or {}
    if he.get("with_acquisition_camera2ee"):
        d = he["vs_acquisition_camera2ee"]
        warnings.append(f"hand-eye {Path(he['source']).name} differs from the one of the "
                        f"acquisition by {d['dt_mm']:.2f} mm / {d['drot_deg']:.2f} deg")

    # ---- markers: centres in {M}, normal = +Z of {M}
    z_M = np.array([0.0, 0.0, 1.0])
    markers = [{"id": int(k), "p_M": _r(p), "p_B": _pt(T, p),
                "normal_M": _r(z_M, 6), "normal_B": _vec(T, z_M)}
               for k, p in sorted(((int(k), v) for k, v in bf["marker_centers_M_mm"].items()))]

    # ---- bersagli (a): RGB measurement of the vision validation of this run
    pv, vm, why = find_metrics(cfg, vision_dir, "vision")
    if vm is None:
        raise SystemExit(f"[validation] robot targets: {why}. Run `spectra validate --modality "
                         "vision` on this run first: the bersagli (a) come from it.")
    items = (vm.get("fiducials") or {}).get("items") or []
    if not items:
        raise SystemExit(f"[validation] robot targets: no bersaglio in {pv}")
    a = {int(it["id"]): it.get("measured_output_frame_mm") for it in items}
    cad_axis = {int(it["id"]): it.get("axis_output_frame") for it in items}

    # ---- bersagli (b): HSI registration of this run (optional: needs the HSI cube)
    pr, rm, why_b = find_metrics(cfg, vision_dir, "registration")
    b, lookup = {}, None
    if rm is None:
        warnings.append(f"bersagli (b) missing: {why_b}")
    else:
        lookup = rm.get("lookup")
        t = rm.get("targets") or {}
        if t.get("skipped"):
            warnings.append(f"bersagli (b) missing: registration targets skipped ({t['skipped']})")
        b = {int(it["id"]): it.get("registered_mm") for it in (t.get("items") or [])}

    # ---- normals from the reconstructed surface
    mesh = vision_dir / "surface_mesh.ply"
    V, F = load_mesh(mesh)
    V = V * 1000.0                                   # vision writes metres
    ids = sorted(a)
    pts_a = np.array([a[i] if a[i] is not None else [np.nan] * 3 for i in ids], float)
    pts_b = np.array([b[i] if b.get(i) is not None else [np.nan] * 3 for i in ids], float)
    Na, ua = surface_normals(V, F, pts_a)
    Nb, ub = surface_normals(V, F, pts_b)

    def entry(p, n, used, i):
        if not np.isfinite(p).all():
            return None
        e = {"p_M": _r(p), "p_B": _pt(T, p), "normal_M": _r(n, 6), "normal_B": _vec(T, n),
             "normal_faces": int(used)}
        if cad_axis.get(i) is not None:          # check: CAD hole axis in {M} vs mesh normal
            ax = np.asarray(cad_axis[i], float)
            e["normal_vs_cad_axis_deg"] = round(float(np.degrees(np.arccos(np.clip(
                ax @ n / np.linalg.norm(ax), -1, 1)))), 2)
        return e

    targets = []
    for k, i in enumerate(ids):
        ta, tb = entry(pts_a[k], Na[k], ua[k], i), entry(pts_b[k], Nb[k], ub[k], i)
        targets.append({"id": i, "a": ta, "b": tb,
                        **({"cad_axis_M": _r(cad_axis[i], 6), "cad_axis_B": _vec(T, cad_axis[i])}
                           if cad_axis.get(i) is not None else {})})
    na = sum(t["a"] is not None for t in targets)
    nb = sum(t["b"] is not None for t in targets)
    if na < len(targets):
        warnings.append(f"bersagli (a): {len(targets) - na} of {len(targets)} not measured in "
                        "the RGB views")
    if rm is not None and nb < len(targets):
        warnings.append(f"bersagli (b): {len(targets) - nb} of {len(targets)} not registered")

    return {
        "what": "points to touch in the robot base frame {B}, from the marker frame {M} of "
                "vision with the B_T_M of the pipeline. FROZEN before the touches: read, never "
                "rewritten, by the next steps",
        "sample": cfg.sample_name,
        "phantom": vm.get("phantom"),
        "model": vm.get("model"),
        "vision_dir": str(vision_dir),
        "created": time.strftime("%Y-%m-%d %H:%M:%S"),
        "units": "mm",
        "frames": {"M": "vision output frame: markers at z = 0, +Z towards the cameras",
                   "B": "robot base (controller tool 0 / flange poses)"},
        "T_base_marker": T.tolist(),
        "T_base_marker_json": str(vision_dir / base_frame.T_BASE_MARKER_JSON),
        "dispersion": bf["dispersion"],
        "n_views": bf["n_views"], "n_excluded_views": bf["n_excluded"],
        "hand_eye": {k: he[k] for k in ("source", "vs_acquisition_camera2ee",
                                        "with_acquisition_camera2ee") if k in he},
        "markers": markers,
        "targets": targets,
        "normals": {"source": str(mesh), "radius_mm": NORMAL_RADIUS_MM,
                    "orientation": "towards the cameras (+Z of {M})"},
        "sources": {"a": {"metrics": str(pv), "field": "fiducials.items[].measured_output_frame_mm"},
                    "b": {"metrics": str(pr) if pr else None,
                          "field": "targets.items[].registered_mm", "lookup": lookup}},
        "warnings": warnings,
    }


def run_targets(cfg, vision_dir: Optional[Path] = None) -> dict[str, Any]:
    """Step `targets`: write targets_base.json (refused once touches exist)."""
    from . import output_dir

    if vision_dir is None:
        from ..orchestrator import find_vision_dir, run_model

        vision_dir, fallback = find_vision_dir(cfg.results_root, cfg.sample_name,
                                               cfg.results_date, model=run_model(cfg))
        if fallback:
            print(f"[validation] no vision run for this date: using {vision_dir}")
    out = output_dir(cfg, "robot")
    path = out / TARGETS_JSON
    touches = out / TOUCHES_JSON
    blind = False
    if touches.is_file():                 # touches made BEFORE any prediction do not freeze it
        try:
            blind = json.loads(touches.read_text(encoding="utf-8")).get("targets_sha256") is None
        except ValueError:
            blind = False
    if touches.is_file() and (path.is_file() or not blind):
        raise SystemExit(f"[validation] {path} is frozen: {out / TOUCHES_JSON} exists (touches "
                         "made against it). Move that folder away to start the robot validation "
                         "of this sample again.")
    res = build_targets(cfg, Path(vision_dir))
    out.mkdir(parents=True, exist_ok=True)
    if path.is_file():
        print(f"[validation] {path} replaced (no touch made yet)")
    path.write_text(json.dumps(res, indent=2), encoding="utf-8")
    d = res["dispersion"]
    print(f"[validation] robot targets of {cfg.sample_name}: {len(res['markers'])} markers, "
          f"{sum(t['a'] is not None for t in res['targets'])} bersagli (a), "
          f"{sum(t['b'] is not None for t in res['targets'])} bersagli (b)")
    print(f"[validation] B_T_M over {res['n_views']} views: marker centroid RMS "
          f"{d['centroid_mm']['rms']:.2f} / max {d['centroid_mm']['max']:.2f} mm, rotation RMS "
          f"{d['rotation_deg']['rms']:.3f} / max {d['rotation_deg']['max']:.3f} deg")
    for w in res["warnings"]:
        print(f"[validation] WARNING: {w}")
    print(f"[validation] written {path}")
    return {"targets_base": str(path), "dispersion": d, "warnings": res["warnings"]}
