"""What exists for a sample on this PC: acquired images, results per run date
and model, saved Rerun recordings. Read-only helpers for the TUI and
`spectra show-results`.

Layout (see cli.py):  DATA/input_vision/<sample>/rgb/*.png
                      RESULTS/<dd-mm-yyyy>/<sample>/<model>/<stage>/...
"""
from __future__ import annotations

import datetime as _dt
from pathlib import Path

DATE_FMT = "%d-%m-%Y"
IMAGE_EXT = {".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff"}


def _date_key(name: str):
    try:
        return _dt.datetime.strptime(name, DATE_FMT)
    except ValueError:
        return _dt.datetime.min


def run_dates(results_root: Path, sample: str) -> list[str]:
    """Run dates with a folder for `sample`, newest first."""
    root = Path(results_root)
    if not root.is_dir():
        return []
    dates = [d.name for d in root.iterdir() if d.is_dir() and (d / sample).is_dir()]
    return sorted(dates, key=_date_key, reverse=True)


def find_rrds(results_root: Path, sample: str, date: str | None = None) -> list[Path]:
    """The .rrd recordings of the newest run date of `sample` (or of `date`):
    vision (vision/rerun/), registration, validation, HF Space; newest first
    per folder."""
    dates = [date] if date else run_dates(results_root, sample)[:1]
    out: list[Path] = []
    for d in dates:
        base = Path(results_root) / d / sample
        if base.is_dir():
            out += sorted(base.rglob("*.rrd"), key=lambda p: p.stat().st_mtime, reverse=True)
    return out


def sample_images(data_root: Path, sample: str) -> int:
    rgb = Path(data_root) / "input_vision" / sample / "rgb"
    if not rgb.is_dir():
        return 0
    return sum(1 for p in rgb.iterdir() if p.suffix.lower() in IMAGE_EXT)


def list_samples(data_root: Path) -> list[tuple[str, int, float]]:
    """(sample, n images, mtime) of every acquired sample, newest first."""
    root = Path(data_root) / "input_vision"
    if not root.is_dir():
        return []
    rows = []
    for d in root.iterdir():
        if d.is_dir() and not d.name.startswith((".", "_")):
            n = sample_images(Path(data_root), d.name)
            rows.append((d.name, n, d.stat().st_mtime))
    return sorted(rows, key=lambda r: r[2], reverse=True)


def vision_done(results_root: Path, sample: str, model: str) -> str | None:
    """Newest run date with a complete vision output of `model`, or None."""
    for d in run_dates(results_root, sample):
        v = Path(results_root) / d / sample / model / "vision"
        if (v / "surface_mesh.ply").is_file() or (v / "aruco_markers_3d.json").is_file():
            return d
    return None


def newest_result_dir(results_root: Path, sample: str) -> Path | None:
    dates = run_dates(results_root, sample)
    return Path(results_root) / dates[0] / sample if dates else None
