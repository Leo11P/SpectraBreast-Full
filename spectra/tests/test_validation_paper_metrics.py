# -*- coding: utf-8 -*-
"""Paper metrics of the validation: inter-fiducial distances (known scale)
and the regression of the registration error against height."""

import json

import numpy as np
import pytest

from spectra.validation.fiducials import distances
from spectra.validation.targets import height_regression, load_rgb_reference, rgb_block


def _bersagli(n=7, seed=0):
    rng = np.random.default_rng(seed)
    return np.c_[rng.uniform(-40, 40, (n, 2)), rng.uniform(5, 45, n)]


def test_distances_known_scale_independent_of_alignment():
    q = _bersagli()
    kappa = 1.0035
    # any rigid motion + uniform scale: the distances see only the scale
    a = np.radians(27.0)
    R = np.array([[np.cos(a), -np.sin(a), 0], [np.sin(a), np.cos(a), 0], [0, 0, 1]])
    p = kappa * q @ R.T + [12.0, -7.0, 3.0]
    d = distances(p, q, ids=[3, 4, 5, 6, 7, 8, 9])
    assert d["n_pairs"] == 21 and d["n_fiducials"] == 7
    assert d["kappa"] == pytest.approx(kappa, abs=1e-9)
    assert d["scale_error_pct"] == pytest.approx(0.35, abs=1e-6)
    dq = np.linalg.norm(q[:, None] - q[None], axis=2)[np.triu_indices(7, 1)]
    assert d["delta_mean_mm"] == pytest.approx((kappa - 1) * dq.mean(), rel=1e-6)
    assert d["delta_max_mm"] == pytest.approx((kappa - 1) * dq.max(), rel=1e-6)
    # exact scale: every leave-one-out kappa is the same
    assert set(d["kappa_loo"]) == {str(i) for i in range(3, 10)}
    assert d["kappa_loo_std"] == pytest.approx(0.0, abs=1e-9)


def test_distances_noise_and_loo():
    q = _bersagli(6, seed=1)
    p = q.copy()
    p[2] += [0.3, 0.0, 0.0]                      # one bersaglio measured off
    d = distances(p, q)
    assert d["n_pairs"] == 15
    assert d["delta_max_mm"] <= 0.3 + 1e-9
    # without bersaglio 3 the remaining pairs are exact
    assert d["kappa_loo"]["3"] == pytest.approx(1.0, abs=1e-12)
    assert d["kappa_loo_std"] > 0
    assert distances(p[:1], q[:1])["n_pairs"] == 0


def test_height_regression_recovers_line():
    h = np.linspace(2.0, 40.0, 9)
    e = 0.05 + 0.012 * h
    f = height_regression(h, e)
    assert f["a_mm"] == pytest.approx(0.05, abs=1e-9)
    assert f["b_mm_per_mm"] == pytest.approx(0.012, abs=1e-9)
    assert f["r"] == pytest.approx(1.0, abs=1e-9) and f["n"] == 9
    noisy = e + np.random.default_rng(2).normal(0, 0.01, h.size)
    g = height_regression(h, noisy)
    assert 0.9 < g["r"] < 1.0 and g["b_mm_per_mm"] == pytest.approx(0.012, abs=0.002)
    assert height_regression(h[:2], e[:2]) is None          # < 3 points
    assert height_regression(np.full(5, 10.0), e[:5]) is None  # no height range


def test_rgb_block_uses_measured_reference():
    meas = _bersagli(5, seed=3)
    off = np.array([0.2, -0.1, 0.05])
    reg = meas + off + np.c_[0.01 * meas[:, 2], np.zeros((5, 2))]   # xy grows with h
    meas[4] = np.nan                                            # not seen in the RGB views
    ok = np.array([True, True, True, False, True])              # 4th not found in HSI
    b, e = rgb_block(reg, meas, ok, "x")
    assert b["n"] == 2 + 1 and np.isnan(e[3]).all() and np.isnan(e[4]).all()
    assert b["err_z_abs_mm"]["mean"] == pytest.approx(0.05)
    assert b["err_xy_vs_height"]["b_mm_per_mm"] > 0


def test_rgb_reference_required(tmp_path):
    with pytest.raises(SystemExit, match="no vision validation"):
        load_rgb_reference(tmp_path / "missing.json", tmp_path)
    m = tmp_path / "metrics.json"
    m.write_text(json.dumps({"vision_dir": str(tmp_path / "other"),
                             "fiducials": {"items": [{"id": 1, "measured_output_frame_mm": [0, 0, 1]}]}}), encoding="utf-8")
    with pytest.raises(SystemExit, match="another vision run"):
        load_rgb_reference(m, tmp_path)
    m.write_text(json.dumps({"vision_dir": str(tmp_path),
                             "fiducials": {"items": [{"id": 1, "measured_output_frame_mm": None}]}}), encoding="utf-8")
    with pytest.raises(SystemExit, match="no bersaglio measured"):
        load_rgb_reference(m, tmp_path)
