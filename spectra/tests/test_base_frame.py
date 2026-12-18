"""Marker frame -> robot base (spectra/base_frame.py) and `validate --modality robot`
planning: synthetic chain B <- F <- C <- M with known transforms."""
import json
import math

import numpy as np
import pytest

from spectra import base_frame as bf
from spectra import validation


def _rot(axis, deg):
    axis = np.asarray(axis, float) / np.linalg.norm(axis)
    K = np.array([[0, -axis[2], axis[1]], [axis[2], 0, -axis[0]], [-axis[1], axis[0], 0]])
    t = math.radians(deg)
    return np.eye(3) + math.sin(t) * K + (1 - math.cos(t)) * K @ K


def _T(R, t):
    T = np.eye(4)
    T[:3, :3], T[:3, 3] = R, t
    return T


def _rpy(R):
    """roll, pitch, yaw (rad) of R = Rz Ry Rx."""
    return math.atan2(R[2, 1], R[2, 2]), -math.asin(R[2, 0]), math.atan2(R[1, 0], R[0, 0])


def test_pose_txt_convention_matches_vision(tmp_path):
    torch = pytest.importorskip("torch")
    from spectra.vision.transforms import xyzeuler_to_hmat

    v = [0.1, -0.5, 0.3, 2.9, -0.15, 2.37]
    p = tmp_path / "pose_0001.txt"
    p.write_text(" ".join(map(str, v)), encoding="utf-8")
    ref = xyzeuler_to_hmat(torch.tensor([v], dtype=torch.float64), convention="ROLLPITCHYAW",
                           translation_scale=1.0)[0].numpy()
    T = bf.pose_txt_to_T(p)
    assert np.allclose(T[:3, :3], ref[:3, :3]) and np.allclose(T[:3, 3], ref[:3, 3] * 1000)


def test_so3_mean_and_projection():
    R0 = _rot([1, 2, 3], 40)
    Rs = [R0 @ _rot(a, 2) for a in ([1, 0, 0], [-1, 0, 0], [0, 1, 0], [0, -1, 0])]
    T = bf.mean_transform([_T(R, [1, 2, 3]) for R in Rs])
    assert bf.rot_angle_deg(T[:3, :3] @ R0.T) < 1e-3 and np.allclose(T[:3, 3], [1, 2, 3])
    R = bf.project_so3(R0 + 0.01 * np.random.default_rng(0).normal(size=(3, 3)))
    assert np.allclose(R.T @ R, np.eye(3)) and np.linalg.det(R) == pytest.approx(1)


def test_kabsch_recovers_transform():
    from spectra.validation.geometry import kabsch

    P = np.random.default_rng(1).normal(size=(6, 3)) * 30
    T = _T(_rot([0, 1, 1], 70), [400, -200, 50])
    assert np.allclose(kabsch(P, P @ T[:3, :3].T + T[:3, 3]), T)


def _vision_run(tmp_path, B_T_M, F_T_C, n=5, rejected=(1,), noise_deg=0.0):
    """Vision run + acquisition giving B_T_M exactly (noise: rotation on M_T_C)."""
    rng = np.random.default_rng(2)
    vdir, acq = tmp_path / "vision", tmp_path / "input_vision" / "S1"
    (vdir / "aruco_detections" / "json").mkdir(parents=True)
    (acq / "poses").mkdir(parents=True)
    (acq / "camera_parameters").mkdir()
    cams, kept = [], [i for i in range(n) if i not in rejected]
    for i in range(n):
        B_T_F = _T(_rot([1, 0.2, 0], 170 + 3 * i) @ _rot([0, 0, 1], 20 * i), [-50 + 10 * i, -500, 300])
        r = _rpy(B_T_F[:3, :3])
        (acq / "poses" / f"pose_{i + 1:04d}.txt").write_text(
            " ".join(f"{x:.9f}" for x in [*(B_T_F[:3, 3] / 1000), *r]), encoding="utf-8")
        M_T_C = np.linalg.inv(B_T_M) @ B_T_F @ F_T_C          # exact
        M_T_C[:3, :3] = M_T_C[:3, :3] @ _rot(rng.normal(size=3), noise_deg)
        if i in kept:
            Mm = M_T_C.copy()
            Mm[:3, 3] /= 1000
            cams.append(Mm)
        (vdir / "aruco_detections" / "json" / f"img_{i + 1:04d}.json").write_text(
            json.dumps({"num_detections": 4}), encoding="utf-8")
    np.save(vdir / "camera_poses_output_frame.npy", np.array(cams, np.float32))
    he = F_T_C.copy()
    he[:3, 3] /= 1000
    np.save(acq / "camera_parameters" / "camera2ee.npy", he)
    (vdir / "reconstruction_metadata.json").write_text(json.dumps({
        "num_images": n, "frame": {"convention": "test"},
        "view_rejection": {"kept_original_indices": kept, "rejected_original_indices": list(rejected),
                           "max_view_alignment_reproj_rmse_px": 15.0,
                           "per_view_reproj_rmse_px": {str(i): 40.0 for i in rejected}}}), encoding="utf-8")
    (vdir / "aruco_markers_3d.json").write_text(json.dumps({"markers": {
        str(k): {"center_3d": [0.01 * k, 0.005 * k, 0.0]} for k in range(6)}}), encoding="utf-8")
    (vdir / "run.json").write_text(json.dumps({"input": {"pose_dir": str(acq / "poses")}}),
                                   encoding="utf-8")
    return vdir


def test_chain_recovers_base_marker(tmp_path):
    B_T_M = _T(_rot([0, 0, 1], -60), [-25.0, -530.0, 22.0])
    F_T_C = _T(_rot([0, 0, 1], 90) @ _rot([1, 0, 0], 1), [-62.0, 0.3, 52.6])
    vdir = _vision_run(tmp_path, B_T_M, F_T_C)
    r = bf.compute(vdir, None, tmp_path, "S1")          # hand-eye: camera2ee.npy of the acquisition
    assert np.allclose(r["T_base_marker"], B_T_M, atol=1e-3)
    assert r["n_views"] == 4 and [e["original_index"] for e in r["excluded"]] == [1]
    assert "40.0 px" in r["excluded"][0]["reason"]
    assert r["dispersion"]["centroid_mm"]["max"] < 1e-3


def test_dispersion_and_cloud(tmp_path):
    B_T_M = _T(_rot([0, 0, 1], 30), [10.0, -500.0, 20.0])
    F_T_C = _T(_rot([0, 0, 1], 90), [-60.0, 0.0, 50.0])
    vdir = _vision_run(tmp_path, B_T_M, F_T_C, rejected=(), noise_deg=0.5)
    r = bf.compute(vdir, None, tmp_path, "S1")
    d = r["dispersion"]
    assert 0 < d["rotation_deg"]["rms"] <= d["rotation_deg"]["max"] < 1.0
    assert bf.rot_angle_deg(np.asarray(r["T_base_marker"])[:3, :3] @ B_T_M[:3, :3].T) < 0.5

    reg = tmp_path / "reg"
    reg.mkdir()
    pts = np.random.default_rng(3).normal(size=(10, 3)).astype(np.float32) * 20
    pts.tofile(reg / "spectral_pointcloud_S1_xyz.bin")
    np.save(reg / "spectral_pointcloud_S1_meta.npy", np.array([10, 3, 10, 5]))
    out = bf.transform_spectral_cloud(reg, "S1", B_T_M)
    got = np.fromfile(out, dtype=np.float32).reshape(-1, 3)
    assert np.allclose(got, pts @ B_T_M[:3, :3].T + B_T_M[:3, 3], atol=1e-3)
    assert (reg / "spectral_pointcloud_S1_xyz.bin").is_file()        # {M} cloud kept


def test_robot_plan():
    assert validation.plan("robot") == [("robot", "targets")]
    assert validation.plan("robot", "targets") == [("robot", "targets")]
    assert ("robot", "run") not in validation.plan()
    with pytest.raises(ValueError):
        validation.plan("robot", "run")
    with pytest.raises(ValueError):
        validation.plan("vision", "targets")


def test_surface_normals_plane():
    from spectra.validation.robot import surface_normals

    g = np.stack(np.meshgrid(np.arange(-10, 11.0), np.arange(-10, 11.0)), -1).reshape(-1, 2)
    V = np.c_[g, 0.5 * g[:, 0]]                                  # plane z = 0.5 x
    idx = np.arange(21 * 21).reshape(21, 21)
    F = np.concatenate([np.c_[idx[:-1, :-1].ravel(), idx[1:, :-1].ravel(), idx[:-1, 1:].ravel()],
                        np.c_[idx[1:, :-1].ravel(), idx[1:, 1:].ravel(), idx[:-1, 1:].ravel()]])
    N, used = surface_normals(V, F, np.array([[0.0, 0.0, 0.0]]))
    assert np.allclose(N[0], np.array([-0.5, 0, 1]) / math.sqrt(1.25), atol=1e-6) and used[0] > 0
