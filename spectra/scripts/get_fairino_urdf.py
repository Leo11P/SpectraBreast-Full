"""Puts the Fairino FR5 (v6) URDF + meshes in spectra/acquisition/fairino_description/
(collision checks, Rerun robot view), then builds the painted copy of the 3D view.
They are not versioned as loose files (.gitignore). They are downloaded from
Fairino's official ROS 2 repository (github.com/FAIR-INNOVATION/frcobot_ros2)
at the commit PINNED below: the files the cell was validated with (robot-fk
self-test: URDF vs controller FK 0.02 mm). Offline, --zip takes them from the
OLDER fairino_description.zip in the repo (same geometry and limits, different
inertial values: fine for the 3D view and collisions).

Same on macOS, Ubuntu and Windows:
    uv run python spectra/scripts/get_fairino_urdf.py [--zip] [--no-paint]
"""
from __future__ import annotations

import argparse
import subprocess
import sys
import urllib.request
import zipfile
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]   # spectra/scripts/ -> repo root
ACQ = REPO / "spectra" / "acquisition"
DST = ACQ / "fairino_description"
ZIP = ACQ / "fairino_description.zip"
LINKS = ("base_link", "shoulder_link", "upperarm_link", "forearm_link",
         "wrist1_link", "wrist2_link", "wrist3_link")
PINNED = "eea6fb85abd4f3d6beb5913eaab37bf2161a220b"     # frcobot_ros2 main, 2026-12-03
SRC = "https://raw.githubusercontent.com/FAIR-INNOVATION/frcobot_ros2/{ref}/fairino_description"


def from_zip() -> None:
    with zipfile.ZipFile(ZIP) as z:
        names = [n for n in z.namelist() if n.startswith("fairino_description/")
                 and (n.startswith("fairino_description/urdf/")
                      or n.startswith("fairino_description/meshes/fairino5_v6/"))
                 and not n.endswith("/")]
        for n in names:
            out = ACQ / n
            out.parent.mkdir(parents=True, exist_ok=True)
            out.write_bytes(z.read(n))
    print(f"{len(names)} files from {ZIP.name} -> {DST}")


def download(ref: str) -> None:
    base = SRC.format(ref=ref)
    files = [("urdf/fairino5_v6.urdf", "urdf/fairino5_v6.urdf")] + \
            [(f"meshes/fairino5_v6/{m}.STL", f"meshes/fairino5_v6/{m}.STL") for m in LINKS]
    for src, dst in files:
        out = DST / dst
        out.parent.mkdir(parents=True, exist_ok=True)
        with urllib.request.urlopen(f"{base}/{src}", timeout=60) as r:
            out.write_bytes(r.read())
    print(f"FR5 v6 URDF + {len(LINKS)} meshes downloaded -> {DST}")


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--zip", action="store_true", help="offline: from the repo's (older) zip")
    ap.add_argument("--ref", default=PINNED, help="frcobot_ros2 git ref (default: the pinned one)")
    ap.add_argument("--no-paint", action="store_true", help="skip the painted 3D view")
    a = ap.parse_args()
    if a.zip:
        from_zip()
    else:
        try:
            download(a.ref)
        except OSError as e:
            if not ZIP.exists():
                raise
            print(f"download failed ({e}): using the older {ZIP.name} (inertials differ)")
            from_zip()
    missing = [m for m in LINKS if not (DST / "meshes" / "fairino5_v6" / f"{m}.STL").exists()]
    if missing or not (DST / "urdf" / "fairino5_v6.urdf").exists():
        print(f"incomplete: missing {missing or 'the URDF'}")
        return 1
    if not a.no_paint:
        r = subprocess.run([sys.executable, str(REPO / "spectra" / "scripts" / "paint_fr5_urdf.py")], cwd=REPO)
        if r.returncode != 0:
            print("painted URDF skipped: the 3D view stays grey (collision checks are fine)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
