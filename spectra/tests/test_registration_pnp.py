# -*- coding: utf-8 -*-
"""PnP registration (spectra/registration/pnp.py) on a synthetic scene: a dome
on a plane with ArUco markers, seen by a known tilted pinhole camera."""

from __future__ import annotations

import json

import cv2
import numpy as np
import pytest

from spectra.registration import pnp

RES = 0.5                                  # mm/px of the render grid
ORIGIN = (-60.0, -60.0)
K = np.array([[1500.0, 0, 640], [0, 1500.0, 512], [0, 0, 1]])
D = np.array([-0.05, 0.02, 0, 0, 0], float)
FRAME = (1280, 1024)


def _scene(pillar=False):
    xs = ORIGIN[0] + RES * np.arange(240)
    ys = ORIGIN[1] + RES * np.arange(240)
    X, Y = np.meshgrid(xs, ys)
    Z = np.clip(25.0 - (X ** 2 + Y ** 2) / 60.0, 0.0, None)        # dome, flat at z=0
    if pillar:
        Z[(np.abs(X + 20) < 4) & (np.abs(Y) < 4)] = 60.0
    xyz = np.stack([X, Y, Z], -1).astype(np.float32)
    return xyz, Z.astype(np.float32)


def _markers():
    """4 markers (10 mm) on the plane z=0 around the dome."""
    out = {}
    for mid, (cx, cy) in enumerate([(-45, -45), (45, -45), (45, 45), (-45, 45)]):
        h = 5.0
        out[mid] = np.array([[cx - h, cy - h, 0], [cx + h, cy - h, 0],
                             [cx + h, cy + h, 0], [cx - h, cy + h, 0]], np.float32)
    return out


def _camera():
    """Camera 300 mm above, tilted 20 deg, looking at the origin."""
    C = np.array([0.0, -100.0, 280.0])
    z = -C / np.linalg.norm(C)
    x = np.cross([0, 1.0, 0], z); x /= np.linalg.norm(x)
    y = np.cross(z, x)
    R = np.stack([x, y, z])                 # world -> camera
    t = -R @ C
    return R, t, C


def _detect(markers, R, t):
    rvec, _ = cv2.Rodrigues(R)
    return {m: cv2.projectPoints(c.astype(np.float64), rvec, t, K, D)[0].reshape(4, 2)
            .astype(np.float32) for m, c in markers.items()}


def test_pose_and_3d_error():
    xyz, depth = _scene()
    markers = _markers()
    R, t, C = _camera()
    pose = pnp.estimate_pose(markers, _detect(markers, R, t), K, D)
    assert np.allclose(pose["C"], C, atol=1e-3)
    assert pose["inliers"].all() and pose["err2d_px"].max() < 1e-3
    err, _ = pnp.corner_errors_3d(pose, markers, None, K, D, depth, ORIGIN, RES)
    assert np.nanmax(err) < 0.05


def test_single_marker_ippe():
    markers = {0: _markers()[0]}
    R, t, C = _camera()
    pose = pnp.estimate_pose(markers, _detect(markers, R, t), K, D)
    assert np.allclose(pose["C"], C, atol=0.5)


def test_project_surface_matches_projection_and_occludes():
    xyz, depth = _scene(pillar=True)
    markers = _markers()
    R, t, C = _camera()
    pose = pnp.estimate_pose(markers, _detect(markers, R, t), K, D)
    col, row, ang, st = pnp.project_surface(xyz, pose, K, D, FRAME, FRAME, None,
                                            border_px=2, occlusion_tol_mm=1.0, res_mm=RES,
                                            origin_xy=ORIGIN)
    ok = np.isfinite(col)
    assert st["valid"] == ok.sum() > 0.5 * st["surface"]
    rvec, _ = cv2.Rodrigues(R)
    P = xyz[ok].astype(np.float64)
    uv = cv2.projectPoints(P, rvec, t, K, D)[0].reshape(-1, 2)
    assert np.abs(uv[:, 0] - col[ok]).max() < 1e-2
    assert np.abs(uv[:, 1] - row[ok]).max() < 1e-2
    assert st["occluded"] > 0
    # the ground right behind the pillar (seen from the camera) is hidden
    hidden = (np.abs(xyz[..., 0] + 20) < 2) & (xyz[..., 1] > 8) & (xyz[..., 1] < 10) & \
             (xyz[..., 2] < 30)
    assert not np.isfinite(col[hidden]).any()


def test_intrinsics_scaled_for_binned_frame(tmp_path):
    p = tmp_path / "k.json"
    p.write_text(json.dumps({"K": K.tolist(), "D": [D.tolist()], "img_size": [1280, 1024]}),
                 encoding="utf-8")
    K2, _, info = pnp.load_intrinsics(p, (640, 512))
    assert info["scaled"] and K2[0, 0] == pytest.approx(750.0)
    with pytest.raises(pnp.PnPUnavailable):
        pnp.load_intrinsics(p, (640, 640))
    with pytest.raises(pnp.PnPUnavailable):
        pnp.load_intrinsics(tmp_path / "missing.json", (640, 512))


def test_run_pnp_end_to_end(tmp_path):
    xyz, depth = _scene()
    markers = _markers()
    R, t, C = _camera()
    data = _detect(markers, R, t)
    kpath = tmp_path / "intrinsics_opencv.json"
    kpath.write_text(json.dumps({"K": K.tolist(), "D": [D.tolist()],
                                 "img_size": list(FRAME)}), encoding="utf-8")
    cube = np.random.default_rng(0).random((FRAME[1], FRAME[0], 6)).astype(np.float32)
    result = {"is_roi_mode": False, "hsi_2d": np.zeros((FRAME[1], FRAME[0]), np.uint8),
              "cube": cube, "data_hsi": data, "xyz_map": xyz, "depth_map": depth,
              "origin_xy": ORIGIN, "res_pc": RES, "wavelengths": [500, 550, 600, 650, 700, 750],
              "err3d_dict": {"bilinear": np.full(16, 2.0), "bicubic": np.full(16, 2.5),
                             "corner_ids": np.repeat(np.arange(4), 4),
                             "corner_j": np.tile(np.arange(4), 4)},
              "best_method": "bilinear"}
    cfg = {"intrinsics": str(kpath), "ransac_reproj_px": 3.0, "refine": True,
           "occlusion_tol_mm": 1.0, "max_view_angle_deg": 85.0, "save_pointcloud": True}
    out = pnp.run_pnp(result, markers, cfg, str(tmp_path), "S")
    assert out["skipped"] is None and out["lower_3d_error"] == "pnp"
    rep = json.loads((tmp_path / "S_pnp.json").read_text(encoding="utf-8"))
    assert rep["err3d_mm"]["mean"] < 0.05 and rep["homography_err3d_mm"]["mean"] == 2.0
    assert (tmp_path / "spectral_pointcloud_S_pnp.ply").exists()
    assert (tmp_path / "S_pnp_reprojection.png").exists()
    # spectra come from the projected pixel
    n = out["n_valid"]
    sp = np.memmap(tmp_path / "spectral_pointcloud_S_pnp_spectra.bin", np.float32, "r",
                   shape=(n, 6))
    xyz_out = np.memmap(tmp_path / "spectral_pointcloud_S_pnp_xyz.bin", np.float32, "r",
                        shape=(n, 3))
    rvec, _ = cv2.Rodrigues(R)
    uv = cv2.projectPoints(np.asarray(xyz_out[:50], np.float64), rvec, t, K, D)[0].reshape(-1, 2)
    raw = cube[np.rint(uv[:, 1]).astype(int), np.rint(uv[:, 0]).astype(int)]
    mn, mx = raw.min(1, keepdims=True), raw.max(1, keepdims=True)
    assert np.allclose((raw - mn) / (mx - mn), sp[:50], atol=1e-5)
    # summary columns for batch / sweep
    cols = pnp.summary_columns({"pnp": out})
    assert cols["PnP_lower_3D"] == "pnp"


def test_run_pnp_skips_without_intrinsics(tmp_path):
    result = {"is_roi_mode": False, "hsi_2d": np.zeros((10, 10), np.uint8),
              "cube": np.zeros((10, 10, 2), np.float32)}
    out = pnp.run_pnp(result, {}, {"intrinsics": str(tmp_path / "none.json")},
                      str(tmp_path), "S")
    assert out["skipped"]
    assert np.isnan(pnp.summary_columns({"pnp": out})["PnP_3D_mean_mm"])


def test_validation_targets_pnp_vs_homography():
    """Bersagli ON the dome (above the marker plane): PnP rays land on them,
    a plane-only registration (here: the plane point) does not."""
    from spectra.validation.targets import _pnp_targets

    xyz, depth = _scene()
    markers = _markers()
    R, t, C = _camera()
    pose = pnp.estimate_pose(markers, _detect(markers, R, t), K, D)
    xs = np.array([[-10.0, 5.0], [8.0, -6.0], [0.0, 0.0], [15.0, 12.0]])
    truth = np.c_[xs, 25.0 - (xs ** 2).sum(1) / 60.0]           # on the dome
    rvec, _ = cv2.Rodrigues(R)
    uv = cv2.projectPoints(truth, rvec, t, K, D)[0].reshape(-1, 2)
    ok = np.ones(len(truth), bool)
    # what a plane registration gives: the ray crossing z = 0, then lifted vertically
    k = C[2] / (C[2] - truth[:, 2])
    plane = C + (truth - C) * k[:, None]
    reg_h = np.c_[plane[:, :2], 25.0 - (plane[:, :2] ** 2).sum(1) / 60.0]
    block, arr = _pnp_targets({"pose": pose, "K": K, "D": D, "intrinsics": "x"}, uv, ok,
                              truth, reg_h, xyz, ORIGIN, RES)
    assert block["err3d_mm"]["mean"] < 0.05
    assert block["truth_reproj_px"]["mean"] < 1e-3
    assert block["vs_homography"]["lower_err3d"] == "pnp"
    assert block["vs_homography"]["homography"]["err_xy_mm"]["mean"] > 1.0
    assert _pnp_targets({"skipped": "no intrinsics"}, uv, ok, truth, reg_h, xyz,
                        ORIGIN, RES)[0] == {"skipped": "no intrinsics"}
