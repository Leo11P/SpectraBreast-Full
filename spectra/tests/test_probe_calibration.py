"""`spectra calibrate probe`: pivot solve on synthetic flange poses (no robot)."""
import json
import math
import os
from pathlib import Path

import numpy as np
import pytest

from spectra import calibration
from spectra.calibration import common, probe

REPO = Path(__file__).resolve().parents[2]


def _rot(axis, deg):
    axis = np.asarray(axis, float) / np.linalg.norm(axis)
    K = np.array([[0, -axis[2], axis[1]], [axis[2], 0, -axis[0]], [-axis[1], axis[0], 0]])
    t = math.radians(deg)
    return np.eye(3) + math.sin(t) * K + (1 - math.cos(t)) * K @ K


def _zyx(R):
    """Fairino ZYX Euler (deg) of R = Rz Ry Rx."""
    return [math.degrees(math.atan2(R[2, 1], R[2, 2])), math.degrees(-math.asin(R[2, 0])),
            math.degrees(math.atan2(R[1, 0], R[0, 0]))]


def _poses(pF, pB, n=20, tilt=18.0, noise=0.0, seed=0):
    """Flange poses pivoting about pB with the flange point pF fixed."""
    rng = np.random.default_rng(seed)
    R0 = np.diag([1.0, -1.0, -1.0])               # flange Z pointing down
    Rs, ts = [], []
    for k in range(n):
        az = 360.0 * k / n
        R = _rot([math.cos(math.radians(az)), math.sin(math.radians(az)), 0], tilt * rng.uniform(0.3, 1))
        R = R @ R0 @ _rot([0, 0, 1], rng.uniform(-40, 40))
        Rs.append(R)
        ts.append(pB - R @ pF + rng.normal(0, noise, 3))
    return Rs, ts


def test_offset_and_expected_residual():
    assert probe.pivot_offset_mm(2.0, 45) == pytest.approx(-2.0)
    assert probe.pivot_offset_mm(1.0, 30) == pytest.approx(-math.tan(math.radians(30)))
    assert probe.expected_residual_mm(2.0, 45, 0) == 0
    assert probe.expected_residual_mm(2.0, 45, 20) == pytest.approx(2 * 2 * (1 - math.cos(math.radians(20))))


def test_pivot_exact_and_outliers():
    pF, pB = np.array([79.0, 6.0, 182.0]), np.array([400.0, -150.0, 60.0])
    Rs, ts = _poses(pF, pB, noise=0.02)
    ts[3] = ts[3] + np.array([3.0, 0, 0])          # one slipped pose
    sid = ["a"] * len(Rs)
    F, B, res, mask = probe.solve_with_rejection(Rs, ts, sid, 2.5)
    assert not mask[3] and mask.sum() >= len(Rs) - 2
    assert np.linalg.norm(F - pF) < 0.1 and np.linalg.norm(B["a"] - pB) < 0.1


def test_two_sessions_share_the_flange_point():
    pF = np.array([79.0, 6.0, 182.0])
    R1, t1 = _poses(pF, np.array([400.0, -150.0, 60.0]), seed=1)
    R2, t2 = _poses(pF, np.array([350.0, 120.0, 80.0]), seed=2)
    F, B, res = probe.solve_pivot(R1 + R2, t1 + t2, ["s1"] * len(R1) + ["s2"] * len(R2))
    assert np.allclose(F, pF, atol=1e-6) and res.max() < 1e-6
    assert np.allclose(B["s2"], [350.0, 120.0, 80.0], atol=1e-6)


def test_coverage_and_tip_frame():
    Rs = [_rot([1, 0, 0], a) for a in (-10, 0, 10)] + [_rot([0, 1, 0], a) for a in (-5, 5)]
    cov = probe.coverage(Rs, [0, 0, 1], _rot([1, 0, 0], 30))
    assert cov["span_x"] == pytest.approx(20, abs=0.5) and cov["span_y"] == pytest.approx(10, abs=0.5)
    assert cov["cur_tilt"] == pytest.approx(30, abs=0.5)
    T = probe.tip_frame([1, 2, 3], [0, 0.1, 1])
    R = T[:3, :3]
    assert np.allclose(R.T @ R, np.eye(3)) and np.linalg.det(R) == pytest.approx(1)
    assert R[1, 0] == pytest.approx(0) and R[0, 0] > 0.99      # x = flange x projected


def test_plan():
    assert calibration.plan("probe") == [("probe", "acquire"), ("probe", "calibrate")]
    assert calibration.plan("probe", "calibrate") == [("probe", "calibrate")]
    assert ("probe", "acquire") not in calibration.plan()
    with pytest.raises(ValueError):
        calibration.plan("probe", "validate")


def _ee():
    import yaml
    with open(REPO / "configs" / "default.yaml", encoding="utf-8") as f:
        return yaml.safe_load(f)["acquisition"]["end_effector"]


@pytest.mark.skipif(not (REPO / "DATA" / "STLcomponenti" / "Probe.stl").is_file(),
                    reason="no CAD meshes")
def test_calibrate_end_to_end(tmp_path):
    pytest.importorskip("trimesh")
    ee = _ee()
    axis, tip_cad, _ = probe.cad_axis(ee, str(REPO / "DATA"))
    assert abs(np.linalg.norm(axis) - 1) < 1e-9 and axis[2] > 0.99   # along the flange Z
    r, alpha = 2.0, 45.0
    face = tip_cad + np.array([0.5, -0.3, 0.8])
    pF = face + probe.pivot_offset_mm(r, alpha) * axis               # pivot behind the face
    paths = {"probe_in": str(tmp_path / "in"), "probe_out": str(tmp_path / "out"),
             "data_root": str(REPO / "DATA")}
    for s, pB, seed in (("20260101_100000", [400.0, -150.0, 60.0], 3),
                        ("20260102_100000", [380.0, 100.0, 70.0], 4)):
        d = tmp_path / "in" / s
        d.mkdir(parents=True)
        for k, (R, t) in enumerate(zip(*_poses(pF, np.array(pB), seed=seed, noise=0.01)), 1):
            (d / f"posa{k:04d}.txt").write_text(",".join(f"{v:.6f}" for v in list(t) + _zyx(R)),
                                                encoding="utf-8")
    os.makedirs(paths["probe_out"])
    cfg = {"probe": {"tip_radius_mm": r, "cone_half_angle_deg": alpha, "max_tilt_deg": 20,
                     "min_tilt_span_deg": 10, "n_poses": 20, "outlier_sigma": 2.5,
                     "max_cad_diff_mm": 3, "sessions": []},
           "hand_eye": {"euler_order": "ZYX"}, "_end_effector": ee, "_paths": paths}
    out = probe.calibrate(cfg)
    assert np.linalg.norm(np.array(out["p_face_flange_mm"]) - face) < 0.05
    assert out["dispersion"] is not None and len(out["sessions"]) == 2
    saved = json.loads((tmp_path / "out" / "tcp.json").read_text(encoding="utf-8"))
    assert saved["offset_mm"] == pytest.approx(-2.0)

    # Rerun: the tip frame comes from tcp.json when it exists
    from spectra.acquisition import end_effector
    (tmp_path / "probe_calibration" / "output").mkdir(parents=True)
    (tmp_path / "probe_calibration" / "output" / "tcp.json").write_text(json.dumps(saved), encoding="utf-8")
    ee_probe = dict(ee, mount="probe", stl_dir=str(REPO / "DATA" / "STLcomponenti"))
    spec = end_effector.resolve({"end_effector": ee_probe}, None, str(tmp_path))
    assert spec["probe_tip_source"] == "tcp.json"
    assert np.allclose(spec["probe_tip_flange_mm"], saved["p_face_flange_mm"])
    spec = end_effector.resolve({"end_effector": ee_probe}, None, str(tmp_path / "none"))
    assert spec["probe_tip_source"] == "CAD" and spec["probe_tip_flange_R"] is None


def test_euler_roundtrip():
    R = _rot([1, 2, 3], 37)
    assert np.allclose(common.euler_deg_to_R(*_zyx(R), order="ZYX"), R)
