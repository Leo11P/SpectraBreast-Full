"""ACMMP back-end (``vision.backend: acmmp``): COLMAP sparse model + ACMMP dense
stereo (external program). The code is in ``external_mvs.py``."""

from .external_mvs import run_acmmp as run

__all__ = ["run"]
