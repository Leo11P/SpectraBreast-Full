"""VimbaCamera._find picks the real GC1020C even when Vimba X's Camera Simulator
transport layer adds virtual cameras (Vimba X 2026 installs it by default)."""
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "spectra" / "acquisition"))
import cameras  # noqa: E402


class _Itf:
    def __init__(self, name):
        self._n = name

    def get_name(self):
        return self._n


class _Cam:
    def __init__(self, cid, model, itf):
        self._id, self._model, self._itf = cid, model, _Itf(itf)

    def get_id(self):
        return self._id

    def get_model(self):
        return self._model

    def get_name(self):
        return f"Allied Vision {self._model} ({self._id})"

    def get_interface(self):
        return self._itf


class _Vmb:
    def __init__(self, cams):
        self.cams = cams

    def get_all_cameras(self):
        return self.cams


def _finder(cams):
    obj = cameras.VimbaCamera.__new__(cameras.VimbaCamera)   # no Vimba X needed
    obj._vmb = _Vmb(cams)
    return obj


REAL = _Cam("DEV_000F3100A0CA", "GC1020C (02-2166A)", "Ethernet 4")
SIMS = [_Cam(f"DEV_Cam{i}", "Camera Simulator", "Camera Simulator Interface") for i in (1, 2, 3)]


def test_simulated_cameras_are_ignored():
    assert _finder(SIMS + [REAL])._find(None) is REAL


def test_only_simulated_cameras_means_no_camera():
    with pytest.raises(SystemExit, match="no camera found"):
        _finder(SIMS)._find(None)


def test_two_real_cameras_still_need_an_id():
    other = _Cam("DEV_000F3100FFFF", "GC1020C (02-2166A)", "Ethernet 4")
    with pytest.raises(SystemExit, match="more than one camera"):
        _finder(SIMS + [REAL, other])._find(None)
