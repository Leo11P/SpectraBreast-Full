# -*- coding: utf-8 -*-
"""Parallax model of the registration validation (validation/targets.py)."""

import numpy as np

from spectra.validation.targets import fit_camera, plane_point, ray_hit


def _targets():
    rng = np.random.default_rng(0)
    xy = rng.uniform(-40, 40, size=(12, 2))
    h = rng.uniform(2, 35, size=12)
    return np.c_[xy, h]


def _box_mesh(T, half=1.5):
    """A small flat square at the height of every target (triangles, mm)."""
    tri = []
    for x, y, z in T + [0.37, -0.21, 0.0]:            # target off the quad diagonal
        a, b, c, d = ([x - half, y - half, z], [x + half, y - half, z],
                      [x + half, y + half, z], [x - half, y + half, z])
        tri += [[a, b, c], [a, c, d]]
    return np.asarray(tri, dtype=float)


def test_perspective_camera_recovered():
    C = np.array([30.0, -20.0, 450.0])
    T = _targets()
    model = {"kind": "perspective", "centre_mm": C}
    X0 = plane_point(model, T)
    assert np.allclose(X0[:, 2], 0.0)
    fit = fit_camera(X0, T)
    assert fit["kind"] == "perspective"
    assert np.allclose(fit["centre_mm"], C, atol=1e-6)
    tri = _box_mesh(T)
    for x0, t in zip(X0, T):
        assert np.allclose(ray_hit(fit, x0, tri), t, atol=1e-6)


def test_orthographic_when_rays_parallel():
    s = np.array([0.08, -0.03])                       # xy shift per mm of height
    T = _targets()
    X0 = np.c_[T[:, :2] + T[:, 2:3] * s, np.zeros(len(T))]
    fit = fit_camera(X0, T)
    assert fit["kind"] == "orthographic"
    assert np.allclose(fit["shift_per_mm"], s)
    assert np.allclose(plane_point(fit, T), X0)
    tri = _box_mesh(T)
    assert np.allclose(ray_hit(fit, X0[0], tri), T[0], atol=1e-6)


def test_no_parallax_no_model():
    T = _targets()
    T[:, 2] = 0.0
    assert fit_camera(np.c_[T[:, :2], np.zeros(len(T))], T) is None
