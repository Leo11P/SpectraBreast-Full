"""OpenMVS back-end (``vision.backend: openmvs``): COLMAP sparse model + OpenMVS dense
stereo (external program). The code is in ``external_mvs.py``."""

from .external_mvs import run_openmvs as run

__all__ = ["run"]
