# -*- coding: utf-8 -*-
"""Camera calibration for the robot acquisition (Fairino FR5 + RealSense or
Prosilica GC1020C): hand-eye (camera -> flange) and intrinsics from chessboard
views acquired in drag mode, plus out-of-sample validation. CLI: ``spectra calibrate``.

Settings: ``calibration:`` in the unified config (robot and camera from
``acquisition.robot`` / ``acquisition.camera``). Data, fixed layout, one folder
per camera (``camera_calibration_gc1020c/`` for the GC1020C):

    <data_root>/camera_calibration/
        input/calibration/    imgXXXX.png + posaXXXX.txt (+ intrinsics_realsense.json)
        input/validation/     imgXXXX.png + posaXXXX.txt
        output/calibration/   cam2gripper.txt, matrici_4x4.txt, gripper2base.txt,
                              kept_images.txt, intrinsics_used.json
        output/intrinsics/    intrinsics_opencv.json
        output/validation/    validation_report.csv, overlay_X/, overlay_Y/

``spectra calibrate hsi``: intrinsics of the hyperspectral camera from still
chessboard + ChArUco images (no robot), see hsi_intrinsics.py and
``calibration.hsi``. Not part of the robot procedure (SEQUENCE).

``spectra calibrate probe [acquire | calibrate | full]``: probe tip (TCP) by
pivoting the flat face in a conical seat, see probe.py and ``calibration.probe``.
Data in <data_root>/probe_calibration/{input,output}. Not part of SEQUENCE either.
"""

from __future__ import annotations

#: `spectra calibrate` without --modality: the whole procedure, in this order.
#: Intrinsics come before the hand-eye, which uses them when
#: calibration.intrinsics.source is `opencv`.
SEQUENCE = (
    ("calibration", "acquire"),
    ("intrinsics", None),
    ("calibration", "calibrate"),
    ("validation", "acquire"),
    ("validation", "validate"),
)
#: Steps accepted after --modality (``full`` = its steps of SEQUENCE).
STEPS = {
    "calibration": ("acquire", "calibrate", "full"),
    "validation": ("acquire", "validate", "full"),
    "intrinsics": (),
    "hsi": (),          # hyperspectral camera intrinsics, standalone
    "probe": ("acquire", "calibrate", "full"),   # probe tip by pivoting, standalone
}
#: `full` of the modalities that are not in SEQUENCE.
FULL = {"probe": (("probe", "acquire"), ("probe", "calibrate"))}
#: Modalities that take no step and run alone.
NO_STEP = tuple(m for m, s in STEPS.items() if not s)


def plan(modality=None, step=None):
    """[(modality, step)] to run. Raises ValueError on a wrong combination."""
    if modality is None:
        if step:
            raise ValueError(f"step {step!r} needs --modality (calibration | validation)")
        return list(SEQUENCE)
    if modality not in STEPS:
        raise ValueError(f"--modality must be one of {list(STEPS)}, got {modality!r}")
    if modality in NO_STEP:
        if step:
            raise ValueError(f"--modality {modality} takes no step")
        return [(modality, None)]
    step = step or "full"
    if step not in STEPS[modality]:
        raise ValueError(f"--modality {modality} takes one of {list(STEPS[modality])}, "
                         f"got {step!r}")
    if step != "full":
        return [(modality, step)]
    return list(FULL.get(modality) or [s for s in SEQUENCE if s[0] == modality])


def run(cfg, steps):
    """Run the planned steps on the settings dict of common.settings()."""
    if ("probe", "calibrate") in steps:      # fail before acquiring, not after
        from . import probe
        probe.check_settings(cfg)
    for modality, step in steps:
        title = f"{modality.upper()}" + (f" - {step}" if step else "")
        print("\n" + "=" * 64 + f"\n  {title}\n" + "=" * 64)
        if modality == "probe":
            from . import probe
            probe.acquire(cfg) if step == "acquire" else probe.calibrate(cfg)
        elif step == "acquire":
            from . import acquisition
            acquisition.run(cfg, modality)
        elif modality == "intrinsics":
            from . import intrinsics
            intrinsics.run(cfg)
        elif modality == "hsi":
            from . import hsi_intrinsics
            hsi_intrinsics.run(cfg)
        elif step == "calibrate":
            from . import hand_eye
            hand_eye.run(cfg)
        else:
            from . import validation
            validation.run(cfg)
