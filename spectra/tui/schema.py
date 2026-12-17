"""The parameters the TUI Setup tab edits, with their allowed values.

Allowed values come from the code (pydantic ``Literal`` fields of
spectra/config.py and spectra/vision/config.py, the backend registry), so a
new backend or mode shows up here by itself.
"""
from __future__ import annotations

import typing
from dataclasses import dataclass, field


@dataclass
class Field:
    path: str                     # dotted path in default.yaml
    label: str
    kind: str                     # str | int | float | bool | choice | stages | date
    group: str
    options: tuple = ()
    help: str = ""
    lo: float | None = None
    hi: float | None = None
    width: int = 0
    tags: tuple = field(default_factory=tuple)
    nullable: bool = False        # empty input = null (the code's default)


def _literal(model, name) -> tuple:
    try:
        ann = model.model_fields[name].annotation
    except Exception:
        return ()
    args = []
    for a in (typing.get_args(ann) or ()):
        if typing.get_origin(a) is typing.Literal:
            args += list(typing.get_args(a))
    if typing.get_origin(ann) is typing.Literal:
        args = list(typing.get_args(ann))
    return tuple(str(a) for a in args)


def stage_names() -> tuple:
    from ..config import UnifiedConfig
    ann = UnifiedConfig.model_fields["stages"].annotation
    inner = typing.get_args(ann)[0]
    return tuple(typing.get_args(inner))


def backends() -> tuple:
    from ..vision.backends.registry import BACKENDS
    return tuple(BACKENDS)


def backend_fields(backend: str) -> list[Field]:
    """The variant keys of one backend (``vision.<backend>.<key>``) with their options."""
    from ..config import UnifiedConfig
    from ..vision.backends.registry import BACKENDS
    spec = BACKENDS.get(backend)
    if spec is None or not spec.variant_key:
        return []
    keys = (spec.variant_key,) if isinstance(spec.variant_key, str) else spec.variant_key
    V = UnifiedConfig.model_fields["vision"].annotation
    try:
        model = V.model_fields[backend].annotation
        model = next((a for a in (typing.get_args(model) or (model,)) if hasattr(a, "model_fields")),
                     model)
    except Exception:
        model = None
    out = []
    for k in keys:
        opts = _literal(model, k) if model is not None else ()
        out.append(Field(f"vision.{backend}.{k}", k.replace("_", " "), "choice" if opts else "str",
                         "Vision", opts, help=f"vision.{backend}.{k}"))
    return out


def _reg_literal(name) -> tuple:
    from ..config import UnifiedConfig
    return _literal(UnifiedConfig.model_fields["registration"].annotation, name)


def _aruco_dicts() -> tuple:
    try:
        from ..vision.aruco import ARUCO_DICTIONARIES
        return tuple(ARUCO_DICTIONARIES)
    except Exception:
        return ()


# Fixed fields (backend variants are added at run time, see backend_fields).
FIELDS: list[Field] = [
    Field("sample_name", "Sample name", "str", "Sample", width=24,
          help="folder name under DATA/input_vision/ (spell it exactly)"),
    Field("results_date", "Results date", "date", "Sample", width=12,
          help="dd-mm-yyyy, empty = today (pin a day to re-run registration on it)"),
    Field("stages", "Stages of `full`", "stages", "Pipeline",
          help="what `spectra full` runs, in this order"),
    Field("simba.enabled", "Run on simba", "bool", "Pipeline",
          help="GPU workstation on the cell switch; off = on this PC (needs a CUDA GPU)"),
    Field("mufasa.enabled", "Run on Mufasa (deprecated)", "bool", "Pipeline",
          help="SLURM cluster, replaced by simba; not together with simba.enabled"),
    Field("vision.backend", "Reconstruction model", "choice", "Vision",
          help="vision.backend — its own variant settings appear below"),
    Field("vision.aruco.dictionary", "ArUco dictionary", "choice", "Vision",
          help="vision.aruco.dictionary"),
    Field("vision.rerun.enabled", "Record vision to Rerun", "bool", "Vision",
          help="vision.rerun.enabled (.rrd saved; streamed live when run from the TUI)"),
    Field("registration.mode", "Registration mode", "choice", "Registration",
          help="single | roi | batch | sweep"),
    Field("registration.source", "Registration surface", "choice", "Registration",
          help="mesh | cloud"),
    Field("acquisition.camera.type", "Camera", "choice", "Acquisition",
          ("gc1020c", "realsense"), help="acquisition.camera.type"),
    Field("acquisition.robot.vel", "Robot speed (%)", "int", "Acquisition", lo=1, hi=100, width=6,
          help="acquisition.robot.vel — moves between poses, keep it low"),
    Field("acquisition.robot.dwell_s", "Dwell before shot (s)", "float", "Acquisition", lo=0,
          hi=30, width=6, help="acquisition.robot.dwell_s — after the servo, before the photo"),
    Field("acquisition.motion.smooth", "Smooth joint trajectories", "bool", "Acquisition",
          help="acquisition.motion.smooth — jerk-limited MoveJ profile (also Robot tab Go to)"),
    Field("acquisition.motion.max_acc_deg_s2", "Max joint accel (°/s²)", "float", "Acquisition",
          lo=10, hi=1000, width=7,
          help="acquisition.motion.max_acc_deg_s2 — lower = gentler starts / stops"),
    Field("acquisition.motion.max_jerk_deg_s3", "Max joint jerk (°/s³)", "float", "Acquisition",
          lo=10, hi=5000, width=7,
          help="acquisition.motion.max_jerk_deg_s3 — lower = smoother"),
    Field("acquisition.motion.blend_ms", "Waypoint blending (ms)", "int", "Acquisition",
          lo=0, hi=500, width=6,
          help="acquisition.motion.blend_ms — no stop at the pose above the sample "
               "(0 = stop; photo poses always stop)"),
    Field("acquisition.servo.enable", "Closed-loop re-centring", "bool", "Acquisition",
          help="acquisition.servo.enable"),
    Field("acquisition.servo.vel", "Servo speed (%)", "int", "Acquisition", lo=1, hi=100, width=6,
          help="acquisition.servo.vel"),
    Field("acquisition.collision.enable", "Collision checks", "bool", "Acquisition",
          help="acquisition.collision.enable — leave ON"),
    Field("acquisition.planning.roll_range_deg", "Camera roll range (±°)", "int", "Acquisition",
          lo=0, hi=180, width=6, help="acquisition.planning.roll_range_deg"),
    Field("acquisition.viz.enable", "Rerun during acquisition", "bool", "Acquisition",
          help="acquisition.viz.enable"),
]

LAYER_KEYS = [  # (key, label, kind, lo, hi)
    ("name", "name", "str", None, None),
    ("distance_mm", "dist mm", "float", 50, 600),
    ("tilt_deg", "tilt °", "float", 0, 90),
    ("n_poses", "poses", "int", 0, 72),
    ("azimuth_span_deg", "span °", "float", 0, 360),
    ("azimuth_start_deg", "start °", "float", -360, 360),
    ("roll_deg", "roll °", "float", -180, 180),
    ("depth", "depth", "bool", None, None),
]


def resolve_options() -> None:
    """Fills the options that come from the code (lazy: imports pydantic models)."""
    for f in FIELDS:
        if f.path == "vision.backend":
            f.options = backends()
        elif f.path == "registration.mode":
            f.options = _reg_literal("mode")
        elif f.path == "registration.source":
            f.options = _reg_literal("source")
        elif f.path == "vision.aruco.dictionary":
            f.options = _aruco_dicts()
        elif f.path == "stages":
            f.options = stage_names()
    for f in EXTRA:
        if f.kind == "choice" and not f.options:
            parent, _, name = f.path.rpartition(".")
            f.options = _literal(_model_at(parent), name) if _model_at(parent) else ()


def coerce(f_kind: str, text: str, lo=None, hi=None):
    """Text of an input -> typed value; ValueError with a short reason."""
    t = text.strip()
    if f_kind == "int":
        v = int(float(t))
    elif f_kind == "float":
        v = float(t)
    elif f_kind == "date":
        if not t or t.lower() in ("null", "none", "today"):
            return None
        import datetime as dt
        dt.datetime.strptime(t, "%d-%m-%Y")
        return t
    elif f_kind == "str":
        if not t:
            raise ValueError("empty")
        return t
    else:
        return t
    if lo is not None and v < lo or hi is not None and v > hi:
        raise ValueError(f"must be in [{lo:g}, {hi:g}]")
    return v


# ====================================================== Run-tab parameters
# Extra fixed fields shown in the Run tab (labels + help a person can read).
EXTRA: list[Field] = [
    Field("vision.aruco.marker_edge_length_mm", "ArUco marker edge (mm)", "float", "Vision",
          lo=0.5, hi=200, help="sets the SCALE of the reconstruction: measure it"),
    Field("vision.aruco.scale_from", "Scale from", "choice", "Vision",
          help="vision.aruco.scale_from"),
    Field("vision.aruco.align_to_aruco", "Align to the ArUco frame", "bool", "Vision",
          help="vision.aruco.align_to_aruco"),
    Field("vision.aruco.bundle_adjustment", "ArUco bundle adjustment", "bool", "Vision",
          help="vision.aruco.bundle_adjustment"),
    Field("vision.surface.grid_step", "Surface grid step (m, 0 = auto)", "float", "Vision",
          lo=0, hi=0.1, help="vision.surface.grid_step"),
    Field("vision.surface.max_resolution", "Surface max resolution", "int", "Vision",
          lo=64, hi=16384, help="vision.surface.max_resolution"),
    Field("calibration.board.square_size_mm", "Chessboard square (mm)", "float", "Calibration",
          lo=1, hi=200, help="calibration.board.square_size_mm"),
    Field("calibration.acquisition.n_calib_target", "Calibration views", "int", "Calibration",
          lo=3, hi=200, help="calibration.acquisition.n_calib_target"),
    Field("calibration.acquisition.n_val_target", "Validation views", "int", "Calibration",
          lo=1, hi=200, help="calibration.acquisition.n_val_target"),
    Field("calibration.hand_eye.method", "Hand-eye method", "choice", "Calibration",
          help="calibration.hand_eye.method"),
    Field("calibration.probe.tip_radius_mm", "Tip face radius (mm)", "float", "Probe",
          lo=0.01, hi=50, nullable=True,
          help="MEASURE IT: radius of the flat face of the probe tip (needed to solve)"),
    Field("calibration.probe.cone_half_angle_deg", "Seat half-angle (deg)", "float", "Probe",
          lo=1, hi=89, help="45 = a 90 deg countersink"),
    Field("calibration.probe.n_poses", "Poses per session", "int", "Probe", lo=6, hi=200,
          help="target number of pivot poses per acquisition"),
    Field("calibration.probe.max_tilt_deg", "Max tilt (deg)", "float", "Probe", lo=1, hi=60,
          help="from the mean pose: beyond it the probe shoulder may touch the seat"),
    Field("calibration.probe.min_tilt_span_deg", "Min excursion (deg)", "float", "Probe",
          lo=0, hi=120, help="about each horizontal axis; warning below it"),
    Field("acquisition.end_effector.mount", "Mounted on the flange", "choice", "Probe",
          ("gc1020c", "probe", "gc1020c+probe", "realsense", "realsense+probe"),
          help="collision model of the IK / jog: include the probe when it is fitted"),
    Field("calibration.hsi.chessboard.square_size_mm", "HSI chessboard square (mm)", "float",
          "Calibration", lo=0.1, hi=200, help="calibration.hsi.chessboard.square_size_mm"),
    Field("calibration.hsi.charuco.square_size_mm", "HSI ChArUco square (mm)", "float",
          "Calibration", lo=0.1, hi=200, help="calibration.hsi.charuco.square_size_mm"),
    Field("calibration.hsi.charuco.marker_size_mm", "HSI ChArUco marker (mm)", "float",
          "Calibration", lo=0.1, hi=200,
          help="smaller than the square; the marker/square RATIO must be exact"),
]

VARIANT = "@variant"          # the selected model's variant / conditioning keys

#: per pipeline: the main parameters (paths) and the config sections listed
#: under "Advanced" (every scalar key of them, read from the pydantic models)
PIPELINE_PARAMS: dict[str, dict] = {
    "acquire": {"main": ["sample_name", "acquisition.camera.type", "acquisition.robot.vel",
                         "acquisition.robot.dwell_s", "acquisition.motion.smooth",
                         "acquisition.motion.max_acc_deg_s2",
                         "acquisition.motion.max_jerk_deg_s3", "acquisition.motion.blend_ms",
                         "acquisition.servo.enable",
                         "acquisition.servo.vel", "acquisition.collision.enable",
                         "acquisition.planning.roll_range_deg", "acquisition.viz.enable"],
                "advanced": [],
                "note": "the layers of poses are edited in 3 Setup"},
    "vision": {"main": ["sample_name", "results_date", "simba.enabled", "vision.backend",
                        VARIANT, "vision.aruco.dictionary", "vision.aruco.marker_edge_length_mm",
                        "vision.aruco.scale_from", "vision.aruco.align_to_aruco",
                        "vision.aruco.bundle_adjustment", "vision.surface.grid_step",
                        "vision.surface.max_resolution", "vision.rerun.enabled"],
               "advanced": ["vision.@backend", "vision.aruco", "vision.surface",
                            "vision.input", "vision.rerun"]},
    "registration": {"main": ["sample_name", "results_date", "simba.enabled", "vision.backend",
                              VARIANT, "registration.source", "registration.rerun.enabled"],
                     "advanced": ["registration.detection", "registration.roi",
                                  "registration.render", "registration.pointcloud",
                                  "registration.export", "registration.rerun"],
                     "note": "vision.backend + variant pick WHICH vision result is used"},
    "full": {"main": ["sample_name", "results_date", "stages", "simba.enabled",
                      "vision.backend", VARIANT, "vision.aruco.marker_edge_length_mm",
                      "registration.source"],
             "advanced": [],
             "note": "fine settings of each stage: select Vision / Registration (they are "
                     "shared with this pipeline)"},
    "validate": {"main": ["sample_name", "results_date", "simba.enabled", "vision.backend",
                          VARIANT, "validation.vision.source", "validation.vision.primary"],
                 "advanced": ["validation.vision", "validation.registration"]},
    "calibrate": {"main": ["calibration.board.square_size_mm",
                           "calibration.acquisition.n_calib_target",
                           "calibration.acquisition.n_val_target", "calibration.hand_eye.method",
                           "calibration.hsi.chessboard.square_size_mm",
                           "calibration.hsi.charuco.square_size_mm",
                           "calibration.hsi.charuco.marker_size_mm"],
                  "advanced": ["calibration.intrinsics", "calibration.hand_eye",
                               "calibration.acquisition", "calibration.camera",
                               "calibration.hsi"],
                  "note": "HSI intrinsics: board corners / squares / flags are lists, "
                          "edit them in the YAML (calibration.hsi)"},
    "probe": {"main": ["calibration.probe.tip_radius_mm",
                       "calibration.probe.cone_half_angle_deg", "calibration.probe.n_poses",
                       "calibration.probe.max_tilt_deg", "calibration.probe.min_tilt_span_deg",
                       "acquisition.end_effector.mount"],
              "advanced": ["calibration.probe"],
              "note": "the arm is moved by hand (drag mode); ENTER in the OpenCV window saves "
                      "a pose. Several sessions = several seat placements, all used"},
    "space": {"main": [], "advanced": []},
}

#: pipelines whose command takes `--set` (the others read the YAML file only)
TAKES_SET = {"vision", "registration", "full", "validate"}


def needs_save(path: str, pid: str) -> bool:
    """True when a change of ``path`` must be written to default.yaml before
    ``pid`` runs: acquisition.* is read from the file by the acquisition, the
    marker edge length is refused by --set on purpose (it sets the scale), and
    some commands take no --set at all."""
    return (pid not in TAKES_SET or path.startswith("acquisition.")
            or path.endswith("marker_edge_length_mm"))


def _unwrap(ann):
    import types
    o = typing.get_origin(ann)
    if o in (typing.Union, getattr(types, "UnionType", None)):
        args = [a for a in typing.get_args(ann) if a is not type(None)]
        return (args[0] if len(args) == 1 else ann), len(args) < len(typing.get_args(ann))
    return ann, False


def _model_at(prefix: str):
    """The pydantic model at a dotted path of UnifiedConfig, or None."""
    from ..config import UnifiedConfig
    m = UnifiedConfig
    for part in prefix.split("."):
        f = getattr(m, "model_fields", {}).get(part)
        if f is None:
            return None
        a, _ = _unwrap(f.annotation)
        a = next((x for x in (typing.get_args(a) or (a,)) if hasattr(x, "model_fields")), a)
        m = a
    return m if hasattr(m, "model_fields") else None


def _leaf_field(path: str, name: str, ann, group: str, description: str = "") -> Field | None:
    a, nullable = _unwrap(ann)
    if typing.get_origin(a) is typing.Literal:
        return Field(path, name.replace("_", " "), "choice", group,
                     tuple(str(x) for x in typing.get_args(a)), help=description or path,
                     nullable=nullable)
    kind = {bool: "bool", int: "int", float: "float", str: "str"}.get(a)
    if kind is None and getattr(a, "__name__", "") in ("Path", "PosixPath", "WindowsPath"):
        kind = "str"
    if kind is None:
        return None                     # lists / dicts: edit the YAML
    return Field(path, name.replace("_", " "), kind, group, help=description or path,
                 nullable=nullable or kind == "str")


def auto_fields(prefix: str) -> list[Field]:
    """Every scalar key under ``prefix`` (recursively), from the pydantic model."""
    model = _model_at(prefix)
    out: list[Field] = []
    if model is None:
        return out

    def walk(m, p):
        for name, f in m.model_fields.items():
            a, _ = _unwrap(f.annotation)
            sub = next((x for x in (typing.get_args(a) or (a,)) if hasattr(x, "model_fields")),
                       None)
            path = f"{p}.{name}"
            if sub is not None:
                walk(sub, path)
                continue
            lf = _leaf_field(path, path[len(prefix) + 1:], f.annotation, prefix,
                             (f.description or "").split(".")[0][:70])
            if lf is not None:
                out.append(lf)
    walk(model, prefix)
    return out


_BY_PATH: dict[str, Field] = {}


def field_for(path: str) -> Field | None:
    """The Field of a path: the fixed lists first, else derived from the model."""
    if not _BY_PATH:
        resolve_options()
        for f in FIELDS + EXTRA:
            _BY_PATH[f.path] = f
    if path in _BY_PATH:
        return _BY_PATH[path]
    parent, _, name = path.rpartition(".")
    m = _model_at(parent) if parent else None
    if m is None or name not in m.model_fields:
        return None
    f = _leaf_field(path, name, m.model_fields[name].annotation, parent.split(".")[0])
    if f is not None:
        _BY_PATH[path] = f
    return f


def params_for(pid: str, backend: str) -> tuple[list[Field], list[tuple[str, list[Field]]]]:
    """(main fields, [(section, advanced fields)]) of a pipeline for a backend."""
    spec = PIPELINE_PARAMS.get(pid, {})
    main: list[Field] = []
    for p in spec.get("main", []):
        if p == VARIANT:
            for f in backend_fields(backend):
                main.append(Field(f.path, f"↳ {backend} {f.label}", f.kind, f.group, f.options,
                                  f.help))
        else:
            f = field_for(p)
            if f is not None:
                main.append(f)
    shown = {f.path for f in main}
    adv = []
    for sec in spec.get("advanced", []):
        sec = sec.replace("@backend", backend)
        fs = [f for f in auto_fields(sec) if f.path not in shown]
        if fs:
            adv.append((sec, fs))
    return main, adv


def relevant(path: str, pid: str, backend: str) -> bool:
    """Does an override of ``path`` concern pipeline ``pid``?"""
    spec = PIPELINE_PARAMS.get(pid, {})
    if pid == "full":
        return path in ("sample_name", "results_date", "stages") or path.startswith(
            ("mufasa.", "vision.", "registration.", "validation.", "acquisition."))
    roots = [p for p in spec.get("main", []) if p != VARIANT]
    roots += [s.replace("@backend", backend) for s in spec.get("advanced", [])]
    if VARIANT in spec.get("main", []) and path in {f.path for f in backend_fields(backend)}:
        return True
    return any(path == r or path.startswith(r + ".") for r in roots)
