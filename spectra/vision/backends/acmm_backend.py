"""ACMM back-end (``vision.backend: acmm``): COLMAP sparse model + ACMM dense
stereo (external program). The code is in ``external_mvs.py``."""

from .external_mvs import run_acmm as run

__all__ = ["run"]
