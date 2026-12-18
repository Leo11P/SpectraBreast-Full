# -*- coding: utf-8 -*-
"""OpenCV intrinsic calibration of the hyperspectral camera from still images
(no robot, no poses): ``spectra calibrate hsi``.

Two image sets under calibration.hsi.data_dir (default <data_root>/HSI_calibration):

    <chessboard.folder>/   photos of a plain chessboard
    <charuco.folder>/      photos of a ChArUco board

Each enabled set with enough views is calibrated on its own; the one with the
LOWER RMS reprojection error is written to <output_dir>/intrinsics_opencv.json,
in the same format as the robot camera's intrinsics (K, D, img_size, source,
rms_px, mean_reproj_px, n_views), plus the board used and both candidates.
"""

from __future__ import annotations

import glob
import json
import os
import re

import cv2 as cv
import numpy as np

from . import common

IMG_EXT = (".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff")


# ----------------------------------------------------------------- paths ---
def paths(cfg):
    """(data_dir, output_dir) from calibration.hsi."""
    H = cfg["hsi"]
    data = H["data_dir"] or os.path.join(cfg["_paths"]["data_root"], "HSI_calibration")
    data = os.path.abspath(os.path.expanduser(data))
    out = H["output_dir"] or os.path.join(data, "output", "intrinsics")
    return data, os.path.abspath(os.path.expanduser(out))


def _natural_key(path):
    return [int(t) if t.isdigit() else t.lower()
            for t in re.split(r"(\d+)", os.path.basename(path))]


def list_images(folder):
    if not os.path.isdir(folder):
        return []
    return sorted((p for p in glob.glob(os.path.join(folder, "*"))
                   if p.lower().endswith(IMG_EXT)), key=_natural_key)


def read_gray(path):
    """8-bit grayscale from any PNG/TIFF (gray, BGR, BGRA, 16-bit)."""
    img = cv.imread(path, cv.IMREAD_UNCHANGED)
    if img is None:
        return None
    if img.ndim == 3:
        img = cv.cvtColor(img, cv.COLOR_BGRA2GRAY if img.shape[2] == 4 else cv.COLOR_BGR2GRAY)
    if img.dtype != np.uint8:
        img = cv.normalize(img, None, 0, 255, cv.NORM_MINMAX).astype(np.uint8)
    return img


def calib_flags(names):
    flags = 0
    for n in names:
        key = n.upper()
        key = key if key.startswith("CALIB_") else "CALIB_" + key
        if not hasattr(cv, key):
            raise SystemExit(f"calibration.hsi.flags: unknown OpenCV flag {n!r}")
        flags |= getattr(cv, key)
    return flags


# -------------------------------------------------------------- detection ---
def _detect_chessboard(B, imgs):
    size = tuple(B["inner_corners"])
    cols, rows = size
    objp = np.zeros((cols * rows, 3), np.float32)
    objp[:, :2] = np.mgrid[0:cols, 0:rows].T.reshape(-1, 2)
    objp *= float(B["square_size_mm"])
    flags = common.CB_FLAGS
    for p in imgs:
        g = read_gray(p)
        if g is None:
            yield p, None, None, None
            continue
        corners = None
        if hasattr(cv, "findChessboardCornersSB"):      # more accurate, more robust
            ok, c = cv.findChessboardCornersSB(g, size, cv.CALIB_CB_NORMALIZE_IMAGE |
                                               cv.CALIB_CB_EXHAUSTIVE | cv.CALIB_CB_ACCURACY)
            corners = c if ok else None
        if corners is None:
            ok, c = cv.findChessboardCorners(g, size, flags)
            if ok:
                corners = cv.cornerSubPix(g, c, (11, 11), (-1, -1), common.SUBPIX)
        if corners is None:
            yield p, g.shape, None, None
        else:
            yield p, g.shape, objp.copy(), corners.reshape(-1, 1, 2).astype(np.float32)


def _charuco_board(B):
    A = cv.aruco
    name = B["dictionary"].upper()
    if not hasattr(A, name):
        raise SystemExit(f"calibration.hsi.charuco.dictionary: unknown {B['dictionary']!r}")
    board = A.CharucoBoard(tuple(B["squares"]), float(B["square_size_mm"]),
                           float(B["marker_size_mm"]),
                           A.getPredefinedDictionary(getattr(A, name)))
    if B["legacy_pattern"]:
        board.setLegacyPattern(True)
    return board


def _detect_charuco(B, imgs):
    board = _charuco_board(B)
    det = cv.aruco.CharucoDetector(board)
    for p in imgs:
        g = read_gray(p)
        if g is None:
            yield p, None, None, None
            continue
        cc, ci, _, _ = det.detectBoard(g)
        if cc is None or len(cc) < int(B["min_corners"]):
            yield p, g.shape, None, None
            continue
        obj, img = board.matchImagePoints(cc, ci)
        yield p, g.shape, obj.astype(np.float32), img.astype(np.float32)


# ------------------------------------------------------------ calibration ---
def calibrate_set(name, B, folder, detector, flags, min_views_warn, max_focal_std_pct=2.0):
    """dict with K, D, errors, ... or None if the set cannot be calibrated."""
    print("\n" + "-" * 64 + f"\n  {name}: {folder}")
    imgs = list_images(folder)
    if not imgs:
        print("  no images: skipped")
        return None
    objpoints, imgpoints, used, img_size = [], [], [], None
    for p, shape, obj, pts in detector(B, imgs):
        base = os.path.basename(p)
        if shape is None:
            print(f"  [skip] {base}: unreadable")
            continue
        size = (shape[1], shape[0])
        if img_size is None:
            img_size = size
        elif size != img_size:
            print(f"  [skip] {base}: {size[0]}x{size[1]}, expected {img_size[0]}x{img_size[1]}")
            continue
        if obj is None:
            print(f"  [skip] {base}: board not detected")
            continue
        objpoints.append(obj)
        imgpoints.append(pts)
        used.append(base)
    print(f"  board detected in {len(used)}/{len(imgs)} images "
          f"({sum(len(o) for o in objpoints)} corners, resolution {img_size})")
    if len(used) < 3:
        print("  too few views (< 3): skipped")
        return None
    if len(used) < min_views_warn:
        print(f"  WARNING: fewer than {min_views_warn} views, the intrinsics may be "
              "unreliable. Prefer 15+ views, tilted up to ~45 deg, covering the image corners.")

    rms, K, D, rvecs, tvecs, std_in, _, _ = cv.calibrateCameraExtended(
        objpoints, imgpoints, img_size, None, None, flags=flags)

    sq_err, n_pts, per_img = 0.0, 0, []
    for i, obj in enumerate(objpoints):
        proj, _ = cv.projectPoints(obj, rvecs[i], tvecs[i], K, D)
        d2 = np.sum((imgpoints[i].reshape(-1, 2) - proj.reshape(-1, 2)) ** 2, axis=1)
        per_img.append((used[i], float(np.sqrt(d2.mean()))))
        sq_err += float(d2.sum())
        n_pts += len(d2)
    mean_reproj = float(np.sqrt(sq_err / n_pts))
    std_in = std_in.ravel()

    print(f"  RMS (OpenCV): {rms:.4f} px   RMS (recomputed): {mean_reproj:.4f} px")
    print(f"  fx={K[0,0]:.3f} (+-{std_in[0]:.1f})  fy={K[1,1]:.3f} (+-{std_in[1]:.1f})  "
          f"cx={K[0,2]:.3f} (+-{std_in[2]:.1f})  cy={K[1,2]:.3f} (+-{std_in[3]:.1f})")
    print(f"  distortion [k1 k2 p1 p2 k3]: {np.round(D.ravel(), 5)}")
    worst = sorted(per_img, key=lambda r: r[1], reverse=True)[:3]
    print("  highest error views: " + ", ".join(f"{n} {e:.3f}px" for n, e in worst))
    rel = max(std_in[0] / K[0, 0], std_in[1] / K[1, 1])
    focal_ok = bool(np.isfinite(rel) and 100 * rel <= max_focal_std_pct)
    if not focal_ok:
        print(f"  WARNING: focal length poorly constrained (std {100*rel:.1f}% of f): "
              "add views with the board tilted and at different distances.")
        print(f"  -> {name} REJECTED: it will not be saved "
              f"(calibration.hsi.max_focal_std_pct = {max_focal_std_pct}%)")

    return {"K": K, "D": D, "img_size": list(img_size), "rms_px": float(rms),
            "mean_reproj_px": mean_reproj, "n_views": len(used), "views": used,
            "std_intrinsics": [float(s) for s in std_in[:4]],
            "focal_std_pct": float(100 * rel), "focal_ok": focal_ok,
            "per_view_px": dict(per_img)}


def run(cfg):
    H = cfg["hsi"]
    data, out_dir = paths(cfg)
    flags = calib_flags(H["flags"])
    print(f"\nHSI calibration data: {data}")
    if H["flags"]:
        print(f"calibrateCamera flags: {H['flags']}")

    sets = {}
    for name, detector in (("chessboard", _detect_chessboard), ("charuco", _detect_charuco)):
        B = H[name]
        if not B["enabled"]:
            print(f"\n  {name}: disabled (calibration.hsi.{name}.enabled)")
            continue
        r = calibrate_set(name, B, os.path.join(data, B["folder"]), detector, flags,
                          int(H["min_views_warn"]), float(H["max_focal_std_pct"]))
        if r is not None:
            sets[name] = r

    if not sets:
        raise SystemExit(f"No HSI board could be calibrated: check the images in {data} "
                         "and calibration.hsi.chessboard / charuco.")
    sizes = {tuple(r["img_size"]) for r in sets.values()}
    if len(sizes) > 1:
        print(f"\nWARNING: the two sets have different resolutions {sorted(sizes)}: "
              "the comparison only makes sense for the same camera mode.")

    # only sets with a well-constrained focal length can be saved; among them
    # the lower RMS wins
    good = [k for k in sets if sets[k]["focal_ok"]]
    best = min(good, key=lambda k: sets[k]["rms_px"]) if good else None
    print("\n" + "=" * 64)
    for k, v in sets.items():
        mark = ("  <== chosen" if k == best else
                "" if v["focal_ok"] else f"  REJECTED (focal std {v['focal_std_pct']:.1f}%)")
        print(f"  {k:<11} RMS {v['rms_px']:.4f} px  views {v['n_views']}{mark}")
    path = os.path.join(out_dir, "intrinsics_opencv.json")
    if best is None:
        old = (f" The existing {path} was left untouched: delete it if it came from "
               "unreliable views (registration PnP would use it)."
               if os.path.exists(path) else "")
        raise SystemExit("HSI intrinsics NOT saved: the focal length is poorly constrained "
                         f"for every board (> {H['max_focal_std_pct']}% of f). Add views "
                         "with the board tilted (30-45 deg) and at different distances, "
                         "or relax calibration.hsi.max_focal_std_pct." + old)
    r = sets[best]

    board = {k: v for k, v in H[best].items() if k not in ("enabled",)}
    board["type"] = best
    out = {"K": r["K"].tolist(), "D": r["D"].tolist(), "img_size": r["img_size"],
           "source": f"opencv calibrateCamera (hsi, {best})", "rms_px": r["rms_px"],
           "mean_reproj_px": r["mean_reproj_px"], "n_views": r["n_views"],
           "board": board, "flags": list(H["flags"]),
           "std_intrinsics_px": dict(zip(("fx", "fy", "cx", "cy"), r["std_intrinsics"])),
           "focal_std_pct": r["focal_std_pct"],
           "views": r["views"],
           "candidates": {k: {"rms_px": v["rms_px"], "mean_reproj_px": v["mean_reproj_px"],
                              "n_views": v["n_views"], "focal_std_pct": v["focal_std_pct"],
                              "rejected": not v["focal_ok"], "K": v["K"].tolist(),
                              "D": v["D"].tolist()} for k, v in sets.items()}}
    os.makedirs(out_dir, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(out, f, indent=2)
    print(f"\n[Output] {path}")
    return r["K"], r["D"], r["rms_px"]
