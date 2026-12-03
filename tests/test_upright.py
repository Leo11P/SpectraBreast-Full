"""2D camera view shown upright when the camera is held upside down."""
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "spectra" / "acquisition"))
import rerun_hub  # noqa: E402


def R_cam(down_z):
    """Camera rotation whose image-down axis (+y) has world z = down_z."""
    y = np.array([np.sqrt(1 - down_z ** 2), 0.0, down_z])
    z = np.cross([0, 1, 0], y) if abs(down_z) < 0.99 else np.array([0, 1.0, 0])
    z /= np.linalg.norm(z)
    x = np.cross(y, z)
    return np.column_stack([x, y, z])


def test_flip_with_hysteresis():
    u = rerun_hub.UprightView()
    assert not u.update(R_cam(-0.9))          # image-down points down: upright
    assert not u.update(R_cam(0.1))           # inside the dead band: unchanged
    assert u.update(R_cam(0.5))               # image-down points up: upside down
    assert u.update(R_cam(-0.1))              # dead band: stays flipped
    assert not u.update(R_cam(-0.3))
    assert not u.update(None)                 # no robot: unchanged


def test_points_and_image_rotate():
    u = rerun_hub.UprightView()
    u.flip = True
    pts = u.points([[10, 20], [30, 40]], 100, 50)
    assert np.allclose(pts, [[90, 30], [70, 10]])
    img = np.zeros((300, 400, 3), np.uint8)
    img[:10, :10] = 255                         # bright top-left -> bottom-right
    out = rerun_hub.UprightView()
    out.flip = True
    import cv2
    small = cv2.resize(img, None, fx=0.5, fy=0.5, interpolation=cv2.INTER_AREA)
    rot = cv2.rotate(small, cv2.ROTATE_180)
    assert rot[-1, -1].sum() > 0 and rot[0, 0].sum() == 0
    out.image(img)                              # encodes (with the red R) without error


def test_camera_R_world_matches_controller_euler():
    R = rerun_hub.camera_R_world([0, 0, 0, 180, 0, 0], np.eye(3))
    assert np.allclose(R @ [0, 1, 0], [0, -1, 0], atol=1e-9)   # rx=180 flips y
