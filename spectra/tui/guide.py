"""Tab 6 · Guide: docs/CELL_GUIDE.md with a live readiness check of this PC."""
from __future__ import annotations

import os
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
GUIDE = REPO / "docs" / "CELL_GUIDE.md"


def readiness(raw: dict) -> str:
    from .. import hw, results
    rows = []

    def add(ok, what, fix=""):
        rows.append(f"| {'**OK**' if ok else '**NO**'} | {what} | {'' if ok else fix} |")
    acq = raw.get("acquisition") or {}
    for name, r in hw.check_network(acq).items():
        add(r["ok"], f"network to {name} ({r['ip']})", r["msg"])
    acq_dir = REPO / "spectra" / "acquisition"
    add((acq_dir / "fairino" / "Robot.py").exists(), "Fairino SDK (Robot.py)", "README §1.7")
    add((acq_dir / "fairino_description" / "urdf" / "fairino5_v6.urdf").exists(),
        "FR5 URDF + meshes (collision checks, 3D view)",
        "uv run python spectra/scripts/get_fairino_urdf.py")
    kind = str((acq.get("camera") or {}).get("type") or "realsense")
    if kind == "gc1020c":
        import importlib.util
        drv = str(((acq.get("camera") or {}).get("gc1020c") or {}).get("driver") or "auto")
        has_vmb = importlib.util.find_spec("vmbpy") is not None
        has_gi = importlib.util.find_spec("gi") is not None
        ok = has_vmb if drv == "vimba" else has_gi if drv == "aravis" else (has_vmb or has_gi)
        add(ok, f"GC1020C driver ({drv}: vmbpy {'yes' if has_vmb else 'no'}, "
                f"Aravis/gi {'yes' if has_gi else 'no'})",
            "Windows / Ubuntu: Vimba X + `uv sync --extra acquisition` "
            "(docs/SETUP_NEW_PC.md §3)")
    data = REPO / str(raw.get("data_root") or "DATA")
    cal = data / ("camera_calibration" if kind == "realsense" else f"camera_calibration_{kind}") / "output"
    add((cal / "intrinsics" / "intrinsics_opencv.json").exists() or kind == "realsense",
        f"{kind} intrinsics", "Run → Camera calibration")
    add((cal / "calibration" / "cam2gripper.txt").exists(), f"{kind} hand-eye (cam2gripper)",
        "Run → Camera calibration")
    hsi = ((raw.get("calibration") or {}).get("hsi") or {})
    hsi_out = (Path(os.path.expanduser(str(hsi["output_dir"]))) if hsi.get("output_dir") else
               (Path(os.path.expanduser(str(hsi["data_dir"]))) if hsi.get("data_dir")
                else data / "HSI_calibration") / "output" / "intrinsics")
    if not hsi_out.is_absolute():
        hsi_out = REPO / hsi_out
    add((hsi_out / "intrinsics_opencv.json").exists(), "HSI camera intrinsics",
        "Run → Camera calibration → HSI camera intrinsics")
    sample = str(raw.get("sample_name") or "?")
    n = results.sample_images(data, sample)
    add(n > 0, f"sample `{sample}` acquired ({n} images)", "Run → Acquisition")
    mu = raw.get("mufasa") or {}
    if (raw.get("simba") or {}).get("enabled"):
        from .. import simba
        r = simba.probe(raw.get("simba"), timeout=0.8)
        add(bool(r.host), f"simba reachable ({r.via or r.msg})",
            "NetSet (laptop alias 192.168.50.2) · simba powered on · cable")
    elif mu.get("enabled"):
        key = mu.get("ssh_key_path")
        add(bool(key) and Path(os.path.expanduser(str(key))).exists(),
            f"Mufasa SSH key `{key}`", "Setup → set mufasa.ssh_key_path (YAML) to a key on THIS laptop")
    else:
        add(False, "vision / registration on this PC need a CUDA GPU", "Setup → Run on simba")
    return ("## 0. Readiness of this PC (live)\n\n| | check | fix |\n|---|---|---|\n"
            + "\n".join(rows) + "\n\nRun **4 Tests → Offline** for the full list.\n\n---\n\n")


def guide_markdown(raw: dict) -> str:
    try:
        text = GUIDE.read_text(encoding="utf-8")
    except OSError as e:
        return f"# Guide missing\n\n{e}"
    head, _, rest = text.partition("\n---\n")
    try:
        ready = readiness(raw)
    except Exception as e:
        ready = f"_readiness check failed: {e}_\n\n---\n\n"
    return head + "\n\n" + ready + rest
