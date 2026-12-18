# -*- coding: utf-8 -*-
"""`spectra calibrate hsi`: both boards rendered through a known pinhole camera,
calibrated, the lower-RMS one written in the intrinsics_opencv.json format."""

from __future__ import annotations

import json

import cv2 as cv
import numpy as np
import pytest

from spectra import calibration
from spectra.calibration import hsi_intrinsics
from spectra.config import CalibrationHsi

W, H = 1280, 1024
K_TRUE = np.array([[1400.0, 0, 640], [0, 1400.0, 512], [0, 0, 1]])
PX_PER_MM = 20


def _views():
    """(rvec, tvec) of the board seen from different tilts, board centre ~ on axis."""
    out = []
    for rx, ry in [(0, 0), (25, 0), (-25, 0), (0, 25), (0, -25), (20, 20), (-20, 15), (15, -20)]:
        out.append((np.deg2rad([rx, ry, 5.0]), np.array([0.0, 0.0, 300.0])))
    return out


def _render(board_img, size_mm, rvec, tvec):
    """Warp a flat board image (PX_PER_MM) into the camera with K_TRUE."""
    w_mm, h_mm = size_mm
    corners_mm = np.array([[0, 0, 0], [w_mm, 0, 0], [w_mm, h_mm, 0], [0, h_mm, 0]], float)
    corners_mm[:, :2] -= [w_mm / 2, h_mm / 2]
    img_pts, _ = cv.projectPoints(corners_mm, rvec, tvec, K_TRUE, None)
    src = np.float32([[0, 0], [board_img.shape[1], 0],
                      [board_img.shape[1], board_img.shape[0]], [0, board_img.shape[0]]])
    Hm = cv.getPerspectiveTransform(src, img_pts.reshape(4, 2).astype(np.float32))
    return cv.warpPerspective(board_img, Hm, (W, H), flags=cv.INTER_AREA, borderValue=200)


def _chessboard_img(inner, sq_mm):
    cols, rows = inner[0] + 1, inner[1] + 1
    s = sq_mm * PX_PER_MM
    img = np.full((rows * s, cols * s), 255, np.uint8)
    for r in range(rows):
        for c in range(cols):
            if (r + c) % 2 == 0:
                img[r * s:(r + 1) * s, c * s:(c + 1) * s] = 0
    m = s  # white margin
    return cv.copyMakeBorder(img, m, m, m, m, cv.BORDER_CONSTANT, value=255), \
        ((cols + 2) * sq_mm, (rows + 2) * sq_mm)


def _charuco_img(squares, sq_mm, mk_mm, dictionary):
    board = cv.aruco.CharucoBoard(tuple(squares), float(sq_mm), float(mk_mm),
                                  cv.aruco.getPredefinedDictionary(getattr(cv.aruco, dictionary)))
    # outSize INCLUDES the margin (one square on each side)
    size = ((squares[0] + 2) * sq_mm * PX_PER_MM, (squares[1] + 2) * sq_mm * PX_PER_MM)
    img = board.generateImage(size, marginSize=sq_mm * PX_PER_MM)
    return img, ((squares[0] + 2) * sq_mm, (squares[1] + 2) * sq_mm)


@pytest.fixture()
def hsi_cfg(tmp_path):
    H_cfg = CalibrationHsi(data_dir=str(tmp_path), flags=["FIX_K3"]).model_dump()
    H_cfg["chessboard"].update(inner_corners=[9, 6], square_size_mm=10.0)
    H_cfg["charuco"].update(squares=[8, 5], square_size_mm=12.0, marker_size_mm=9.0)
    sets = {
        "chessboard": _chessboard_img([9, 6], 10),
        "charuco": _charuco_img([8, 5], 12, 9, "DICT_4X4_50"),
    }
    for name, (img, size_mm) in sets.items():
        d = tmp_path / H_cfg[name]["folder"]
        d.mkdir()
        for i, (rv, tv) in enumerate(_views(), 1):
            cv.imwrite(str(d / f"{name} {i}.png"), _render(img, size_mm, rv, tv))
    return {"hsi": H_cfg, "_paths": {"data_root": str(tmp_path)}}


def test_plan_hsi():
    assert calibration.plan("hsi") == [("hsi", None)]
    with pytest.raises(ValueError):
        calibration.plan("hsi", "acquire")
    assert ("hsi", None) not in calibration.SEQUENCE      # not part of the robot procedure


def test_both_boards_calibrated_and_best_written(hsi_cfg, tmp_path):
    K, D, rms = hsi_intrinsics.run(hsi_cfg)
    out = json.loads((tmp_path / "output" / "intrinsics" / "intrinsics_opencv.json")
                     .read_text(encoding="utf-8"))
    assert set(out["candidates"]) == {"chessboard", "charuco"}
    best = min(out["candidates"], key=lambda k: out["candidates"][k]["rms_px"])
    assert out["board"]["type"] == best
    assert out["rms_px"] == pytest.approx(rms)
    for key in ("K", "D", "img_size", "source", "rms_px", "mean_reproj_px", "n_views"):
        assert key in out
    assert out["img_size"] == [W, H]
    for cand in out["candidates"].values():
        Kc = np.array(cand["K"])
        assert cand["n_views"] == len(_views())
        assert Kc[0, 0] == pytest.approx(K_TRUE[0, 0], rel=0.03)
        assert Kc[1, 1] == pytest.approx(K_TRUE[1, 1], rel=0.03)


def test_missing_set_is_skipped(hsi_cfg):
    hsi_cfg["hsi"]["chessboard"]["folder"] = "does_not_exist"
    hsi_intrinsics.run(hsi_cfg)          # charuco alone is enough
    hsi_cfg["hsi"]["charuco"]["enabled"] = False
    with pytest.raises(SystemExit):
        hsi_intrinsics.run(hsi_cfg)


def test_poorly_constrained_focal_is_not_saved(hsi_cfg, tmp_path):
    out = tmp_path / "output" / "intrinsics" / "intrinsics_opencv.json"
    hsi_cfg["hsi"]["max_focal_std_pct"] = 1e-6      # every board fails the check
    with pytest.raises(SystemExit, match="NOT saved"):
        hsi_intrinsics.run(hsi_cfg)
    assert not out.exists()
    # only the board that passes can be chosen, even with a higher RMS
    hsi_cfg["hsi"]["max_focal_std_pct"] = 2.0
    hsi_intrinsics.run(hsi_cfg)
    saved = json.loads(out.read_text(encoding="utf-8"))
    assert not saved["candidates"][saved["board"]["type"]]["rejected"]
