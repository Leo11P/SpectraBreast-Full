"""Typer CLI for the unified Spectra pipeline.

Every setting is in configs/default.yaml (the default of `--config`), so the
everyday commands need no option::

    uv run spectra                 # numbered menu (no arguments)
    uv run spectra acquire         # robotic acquisition [run|verify|preview|live|reset]
    uv run spectra full            # the `stages:` of the YAML on one sample
    uv run spectra vision          # 3D reconstruction (vision.backend) + ArUco (legacy `recon`)
    uv run spectra registration    # HSI→mesh registration (single/roi/batch/sweep)
    uv run spectra validate        # validation against ground-truth phantoms [run|summary]
    uv run spectra calibrate       # camera intrinsics + hand-eye [calibration|validation|intrinsics [step]]
    uv run spectra detect          # standalone 2D ArUco detection
    uv run spectra viewer          # local 3D viewer

All the `--` options stay available for expert use (`--config`, `--sample`,
`--date`, `--set`, ...).

Where vision / registration run is decided in the YAML: `simba.enabled: true`
→ they run on the GPU workstation simba (cell LAN), `mufasa.enabled: true`
(deprecated) → they are submitted to Mufasa (SLURM); both through
`spectra/acquisition/remote.py`, with RESULTS/ downloaded back. Neither → they
run on this PC. The acquisition
always runs on this PC.

`vision` and `recon` are aliases. Vision-only YAML configs from the legacy
repo (top-level fields without a `vision:` wrapper) are still accepted by
the `vision` and `recon` commands; the unified loader is only used when the
YAML has a `vision:` sub-section (which is the new default).

Outputs are grouped by run date, sample and reconstruction model:
`RESULTS/<dd-mm-yyyy>/<sample>/<model>/<stage>/` (model = `<backend>[-<variant>]`,
e.g. `mast3r-sfm`).
`--date dd-mm-yyyy` targets a different day (useful to run registration
against an earlier vision run); re-running on the same day overwrites that
day's stage folder rather than creating a sibling.
"""

from __future__ import annotations

import difflib
import json
import os
import sys
from pathlib import Path
from typing import List, Optional

import typer
import yaml
from rich import print
from rich.markup import escape
from typer.core import TyperGroup

from .config import (
    UnifiedConfig,
    load_unified_config,
)
from .vision.aruco import ARUCO_DICTIONARIES, detect_folder
from .vision.config import DEFAULT_CONFIG_PATH, load_config as load_vision_only_config

#: Commands shown first by `spectra --help`, in this order.
MAIN_COMMANDS = ("acquire", "full", "vision", "registration", "validate", "calibrate")
_MAIN, _OTHER = "Main commands", "Other commands"
#: Words people type for a command, with the command they mean.
_COMMAND_HINTS = {
    "acquisition": "acquire", "acquisizione": "acquire", "acquisire": "acquire",
    "calibration": "calibrate", "calibrazione": "calibrate", "calibra": "calibrate",
    "validation": "validate", "validazione": "validate", "valida": "validate",
    "reconstruction": "vision", "ricostruzione": "vision", "visione": "vision",
    "register": "registration", "registrazione": "registration", "reg": "registration",
    "pipeline": "full", "all": "full", "tutto": "full", "completa": "full",
    "live": "acquire live", "preview": "acquire preview", "verify": "acquire verify",
    "reset": "acquire reset", "summary": "validate summary", "intrinsics": "calibrate intrinsics",
}


def _suggest(word: str, choices) -> Optional[str]:
    """Closest of `choices` to a mistyped `word` (None if nothing is close)."""
    match = difflib.get_close_matches(word.lower(), list(choices), n=1, cutoff=0.6)
    return match[0] if match else None


def _fail(message: str, try_cmd: Optional[str] = None) -> None:
    """Print a plain error (+ the command to type instead) and exit with code 2."""
    print(f"[red]{escape(message)}[/red]")
    if try_cmd:
        print(f"Try:  [bold]{escape(try_cmd)}[/bold]")
    raise typer.Exit(code=2)


class _SpectraGroup(TyperGroup):
    """Main commands first in --help; a mistyped command says what to type."""

    def list_commands(self, ctx):
        names = list(self.commands)
        return sorted(names, key=lambda n: MAIN_COMMANDS.index(n) if n in MAIN_COMMANDS
                      else len(MAIN_COMMANDS))

    def resolve_command(self, ctx, args):
        name = args[0] if args else None
        if name and not name.startswith("-") and self.get_command(ctx, name) is None:
            visible = [n for n, c in self.commands.items() if not c.hidden]
            meant = _COMMAND_HINTS.get(name.lower()) or _suggest(name, visible)
            _fail(f"`{name}` is not a spectra command.",
                  f"uv run spectra {meant}" if meant else "uv run spectra --help")
        return super().resolve_command(ctx, args)


app = typer.Typer(
    cls=_SpectraGroup,
    add_completion=False,
    no_args_is_help=True,
    help="SpectraBreast pipeline: robotic acquisition, 3D reconstruction (vision), "
         "HSI registration, validation. Settings: configs/default.yaml.",
    epilog="`uv run spectra` with no arguments opens a numbered menu. "
           "`uv run spectra <command> --help` lists the options of a command.",
)

#: --config of every command: configs/default.yaml of this repository (any cwd).
_CONFIG_SHOWN = "configs/default.yaml"


# =============================================================================
# Shared helpers
# =============================================================================

def _parse_override(value: str) -> tuple[str, object]:
    """Parse 'a.b.c=value' overrides. Value is JSON-parsed when possible; a
    list / mapping without quotes (`stages=[vision,registration]`, which is
    also what Windows PowerShell passes for '["vision","registration"]') is
    read as YAML."""
    if "=" not in value:
        raise typer.BadParameter(f"Override {value!r} must be 'key.path=VALUE'")
    dotted_key, raw_value = value.split("=", 1)
    dotted_key = dotted_key.strip()
    raw_value = raw_value.strip()
    try:
        parsed: object = json.loads(raw_value)
    except json.JSONDecodeError:
        parsed = raw_value
        if raw_value[:1] in "[{":
            try:
                parsed = yaml.safe_load(raw_value)
            except yaml.YAMLError:
                raise typer.BadParameter(f"--set {dotted_key}: cannot parse {raw_value!r}") from None
    return dotted_key, parsed


def _looks_unified(yaml_data: dict) -> bool:
    """Heuristic: a 'vision:' top-level field means the YAML is unified."""
    return isinstance(yaml_data, dict) and "vision" in yaml_data


def _read_yaml(path: Path) -> dict:
    with Path(path).open("r", encoding="utf-8") as f:
        data = yaml.safe_load(f) or {}
    if not isinstance(data, dict):
        raise typer.BadParameter(f"YAML at {path} must be a mapping.")
    return data


def _load_for_vision_command(config: Path) -> UnifiedConfig:
    """Accept both legacy vision-only YAML and unified YAML for `vision` / `recon`."""
    data = _read_yaml(config)
    if _looks_unified(data):
        return load_unified_config(config)
    # Legacy: wrap a vision-only config in a UnifiedConfig with default extras.
    vcfg = load_vision_only_config(config)
    return UnifiedConfig.model_validate({
        "sample_name": vcfg.output.run_name or "SAMPLE1",
        "vision": vcfg.model_dump(mode="python"),
    })


def _cli_overrides(
    sample: Optional[str],
    date: Optional[str],
    overrides: List[str],
    extra: Optional[dict[str, object]] = None,
) -> dict[str, object]:
    """--sample / --date / command options / --set as one dotted-key dict.

    The same dict is applied to the local config and, when the run goes to
    Mufasa, to the run config sent with the job.
    """
    merged: dict[str, object] = {}
    if sample:
        merged["sample_name"] = sample
    if date:
        merged["results_date"] = date
    merged.update(extra or {})
    for ov in overrides:
        key, value = _parse_override(ov)
        if key.endswith("marker_edge_length_mm"):
            raise typer.BadParameter(
                f"--set {key} is not allowed: the marker edge length is set only in "
                f"{DEFAULT_CONFIG_PATH} (vision.aruco.marker_edge_length_mm)."
            )
        if key == "acquisition" or key.startswith("acquisition."):
            raise typer.BadParameter(
                f"--set {key} is not allowed: the acquisition reads its section "
                "from the YAML file, edit it there."
            )
        merged[key] = value
    return merged


def _in_slurm_job() -> bool:
    return bool(os.environ.get("SLURM_JOB_ID"))


def _target(cfg: UnifiedConfig) -> Optional[str]:
    """"simba" / "Mufasa" when vision / registration run there, else None."""
    if cfg.simba is not None and cfg.simba.enabled:
        return "simba"
    if cfg.mufasa is not None and cfg.mufasa.enabled:
        return "Mufasa"
    return None


def _mufasa_on(cfg: UnifiedConfig) -> bool:
    """True when vision / registration must be sent to simba or Mufasa (name
    kept from the Mufasa-only days). Inside a SLURM job we already are on the
    cluster: always run here (the job's run config has neither section)."""
    if _target(cfg) is None:
        return False
    if _in_slurm_job():
        print("[yellow]mufasa.enabled is true but this is a SLURM job: running here.[/yellow]")
        return False
    return True


def _load_script(name: str):
    """Load a standalone script of spectra/acquisition/ by path (flat sibling
    imports, robot SDK in that folder)."""
    import importlib.util

    script = Path(__file__).resolve().parent / "acquisition" / f"{name}.py"
    spec = importlib.util.spec_from_file_location(f"spectra_{name}_script", script)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)  # type: ignore[union-attr]
    return module, script


def _run_on_mufasa(
    config: Path,
    overrides: dict[str, object],
    stages: List[str],
    *,
    dry_run: bool = False,
    force_cpu: bool = False,
    validate_all: bool = False,
    new_timing: bool = True,
) -> None:
    """Submit `stages` to Mufasa (mufasa.enabled is true) and wait for them.
    ``validate_all``: one job running `spectra validate --all` on every case there.
    ``new_timing``: start a new timing record (False: `spectra full` did it)."""
    remote, _ = _load_script("remote")
    try:
        where = _target(load_unified_config(config).with_overrides(overrides)) or "Mufasa"
    except Exception:
        where = "remote"
    print(f"[bold]{'validate --all' if validate_all else ' + '.join(stages)} → {where}[/bold] "
          f"({where.lower()}.enabled: true)")
    try:
        jobid, state = remote.submit(
            str(config), stages=stages, overrides=overrides, dry_run=dry_run,
            extra_args=["--cpu"] if force_cpu else [], validate_all=validate_all,
            new_timing=new_timing,
        )
    except SystemExit as exc:          # remote.py reports errors as SystemExit(msg)
        print(f"[red]{escape(str(exc))}[/red]")
        raise typer.Exit(code=1) from None
    if state not in ("COMPLETED", "SUBMITTED", "DRY-RUN"):
        print(f"[red]{where} job {jobid} ended in state {state}: see the job log above.[/red]")
        raise typer.Exit(code=1)


#: Packages each stage imports when it runs on THIS machine (pyproject extras).
_STAGE_PACKAGES = {
    "vision": ("torch", "PIL"),
    "registration": ("trimesh", "openpyxl"),
    "validation": ("trimesh", "scipy", "openpyxl"),
}


def _missing(packages) -> list[str]:
    import importlib.util

    return [p for p in packages if importlib.util.find_spec(p) is None]


def _require_local_processing(stages: List[str], backend: Optional[str] = None) -> None:
    """mufasa.enabled is false: vision / registration run on this PC. Check,
    before anything runs, that it has the `processing` extra (+ what the
    reconstruction model `backend` needs) and, for vision, a CUDA GPU."""
    missing = sorted({p for s in stages for p in _missing(_STAGE_PACKAGES.get(s, ()))})
    hint = "uv sync --extra acquisition --extra processing"
    if "vision" in stages:
        from .vision.backends.registry import DEFAULT_BACKEND, backend_spec, missing_requirements

        spec = backend_spec(backend or DEFAULT_BACKEND)
        missing += [m for m in missing_requirements(spec.name) if m not in missing]
        hint += f"  (model {spec.name}: {spec.install_hint})"
    if missing:
        print(f"[red]mufasa.enabled is false, so {' + '.join(stages)} must run on this PC, "
              f"but it lacks {missing}.[/red]\n"
              f"Either install them:  {hint}\n"
              "or set `simba.enabled: true` to run them on simba.")
        raise typer.Exit(code=1)
    if "vision" in stages:
        import torch

        if not torch.cuda.is_available():
            print("[red]Vision needs a CUDA GPU and this PC has none.[/red] "
                  "Set `simba.enabled: true` in the config to run it on simba.")
            raise typer.Exit(code=1)


def _camera_sdk(acquisition: Optional[dict]) -> tuple[str, str]:
    """(camera type, Python module it needs) of `acquisition.camera` (cameras.py)."""
    cameras, _ = _load_script("cameras")
    cam_cfg = cameras.resolve_camera_cfg((acquisition or {}).get("camera"))
    return cam_cfg["type"], cameras.sdk_module(cam_cfg)


def _require_acquisition_packages(acquisition: Optional[dict], camera: bool = True) -> None:
    """camera=False (offline preview): no camera SDK needed."""
    kind, sdk = _camera_sdk(acquisition)
    missing = _missing(((sdk,) if camera else ()) + ("fcl", "trimesh"))
    if missing:
        print(f"[red]The acquisition with the {kind} camera needs {missing}.[/red] "
              "Install them on the robot PC:  uv sync --extra acquisition"
              + ("  (+ Vimba X for the GigE camera, README §1.7)" if sdk == "vmbpy" else "")
              + ("  (macOS: brew install aravis; uv pip install 'pygobject<3.52')" if sdk == "gi" else ""))
        raise typer.Exit(code=1)


# =============================================================================
# vision (= recon)
# =============================================================================

def _execute_vision(
    config: Path,
    sample: Optional[str],
    date: Optional[str],
    overrides: List[str],
    dry_run: bool,
) -> None:
    cfg = _load_for_vision_command(config)
    ovr = _cli_overrides(sample, date, overrides)
    if ovr:
        cfg = cfg.with_overrides(ovr)
    if _mufasa_on(cfg):
        _run_on_mufasa(config, ovr, ["vision"], dry_run=dry_run)
        return

    from .orchestrator import run_vision_stage, resolve_unified_paths

    cfg = resolve_unified_paths(cfg, resolve_vision_handoff=False)
    if dry_run:
        print("[bold]Dry-run — vision config resolved:[/bold]")
        print(cfg.vision.model_dump(mode="python"))
        return
    _require_local_processing(["vision"], cfg.vision.backend)
    result = run_vision_stage(cfg)
    print(f"[green]Vision finished:[/green] {result['run_dir']}")


@app.command("vision", rich_help_panel=_MAIN,
             short_help="3D reconstruction of the sample (model: vision.backend).")
def vision_cmd(
    config: Path = typer.Option(DEFAULT_CONFIG_PATH, "--config", "-c", exists=True, readable=True,
                                show_default=_CONFIG_SHOWN,
                                help="YAML config (unified or vision-only)."),
    sample: Optional[str] = typer.Option(None, "--sample",
                                          help="Override sample_name for this run."),
    date: Optional[str] = typer.Option(None, "--date",
                                        help="Run-date folder dd-mm-yyyy under results_root (default: today)."),
    set_override: List[str] = typer.Option([], "--set", "-s",
                                            help="Dotted override: --set vision.aruco.min_views_per_marker=3"),
    dry_run: bool = typer.Option(False, "--dry-run",
                                  help="Resolve paths and print the config without running."),
) -> None:
    """Run only the vision stage: 3D reconstruction with vision.backend + ArUco (on simba / Mufasa if enabled)."""
    _execute_vision(config, sample, date, set_override, dry_run)


@app.command("recon", hidden=True)
def recon_cmd(
    config: Path = typer.Option(DEFAULT_CONFIG_PATH, "--config", "-c", exists=True, readable=True,
                                show_default=_CONFIG_SHOWN),
    sample: Optional[str] = typer.Option(None, "--sample"),
    date: Optional[str] = typer.Option(None, "--date"),
    set_override: List[str] = typer.Option([], "--set", "-s"),
    dry_run: bool = typer.Option(False, "--dry-run"),
) -> None:
    """Deprecated alias for `spectra vision`."""
    _execute_vision(config, sample, date, set_override, dry_run)


# =============================================================================
# registration
# =============================================================================

@app.command("registration", rich_help_panel=_MAIN,
             short_help="HSI → 3D registration of the sample (mode: registration.mode).")
def registration_cmd(
    config: Path = typer.Option(DEFAULT_CONFIG_PATH, "--config", "-c", exists=True, readable=True,
                                show_default=_CONFIG_SHOWN,
                                help="Unified YAML config (must have a `registration:` section)."),
    sample: Optional[str] = typer.Option(None, "--sample",
                                          help="Override sample_name (also used as output filename prefix)."),
    date: Optional[str] = typer.Option(None, "--date",
                                        help="Run-date folder dd-mm-yyyy under results_root (default: today)."),
    mode: Optional[str] = typer.Option(None, "--mode",
                                        help="Override registration.mode (single|roi|batch|sweep)."),
    set_override: List[str] = typer.Option([], "--set", "-s",
                                            help="Dotted override: --set registration.render.resolution_mm_per_px=1.0"),
    force_cpu: bool = typer.Option(False, "--cpu",
                                    help="Force CPU raycasting even if a GPU is available."),
    dry_run: bool = typer.Option(False, "--dry-run",
                                  help="Validate paths and print the resolved config, no execution."),
) -> None:
    """Run only the registration stage (on simba / Mufasa if enabled; mode from YAML or `--mode`)."""
    if mode and mode not in ("single", "roi", "batch", "sweep"):
        meant = _suggest(mode, ("single", "roi", "batch", "sweep"))
        _fail(f"--mode {mode!r} is not a registration mode (single | roi | batch | sweep).",
              f"uv run spectra registration --mode {meant}" if meant else None)
    ovr = _cli_overrides(sample, date, set_override,
                         {"registration.mode": mode} if mode else None)
    cfg = load_unified_config(config).with_overrides(ovr)
    if _mufasa_on(cfg):
        _run_on_mufasa(config, ovr, ["registration"], dry_run=dry_run, force_cpu=force_cpu)
        return

    _require_local_processing(["registration"])
    from .orchestrator import run_registration_stage

    run_registration_stage(cfg, force_cpu=force_cpu, dry_run=dry_run)


# =============================================================================
# full
# =============================================================================

@app.command("full", rich_help_panel=_MAIN,
             short_help="Run the `stages:` of the YAML (acquisition → vision → registration).")
def full_cmd(
    config: Path = typer.Option(DEFAULT_CONFIG_PATH, "--config", "-c", exists=True, readable=True,
                                show_default=_CONFIG_SHOWN,
                                help="Unified YAML config with both `vision:` and `registration:`."),
    sample: Optional[str] = typer.Option(None, "--sample",
                                          help="Override sample_name. Required if YAML uses placeholder."),
    date: Optional[str] = typer.Option(None, "--date",
                                        help="Run-date folder dd-mm-yyyy under results_root (default: today)."),
    set_override: List[str] = typer.Option([], "--set", "-s",
                                            help="Dotted override (e.g. --set registration.mode=roi)"),
    force_cpu: bool = typer.Option(False, "--cpu", help="Force CPU raycasting in registration."),
    force_vision: bool = typer.Option(False, "--force-vision",
                                       help="Re-run vision even if its outputs already exist "
                                            "(this PC only; on Mufasa vision always runs)."),
    overwrite: bool = typer.Option(False, "--overwrite",
                                    help="Acquisition: replace an existing acquisition for the same sample."),
    no_viz: bool = typer.Option(False, "--no-viz", help="Acquisition: disable the Rerun viewer."),
    dry_run: bool = typer.Option(False, "--dry-run",
                                  help="Print the plan (and the Mufasa run config), "
                                       "no robot, no upload, no execution."),
    preview: bool = typer.Option(False, "--preview",
                                  help="Acquisition preview: the camera and the robot are read, but the "
                                       "robot does NOT move. Shows the bootstrap and ALL the planned poses "
                                       "in Rerun (same as `spectra acquire preview`), saves nothing "
                                       "and starts no vision / registration. Then run `spectra full` "
                                       "without it."),
) -> None:
    """Run the `stages:` of the YAML on one sample: acquisition (this PC) →
    vision → registration (this PC, or simba / Mufasa when enabled)."""
    ovr = _cli_overrides(sample, date, set_override)
    cfg = load_unified_config(config).with_overrides(ovr)
    acquire = "acquisition" in cfg.stages
    if acquire and _in_slurm_job():
        print("[yellow]stages contains 'acquisition' but this is a SLURM job (no robot "
              "here): skipping the acquisition.[/yellow]")
        acquire = False
    compute = [s for s in ("vision", "registration", "validation") if s in cfg.stages]
    on_mufasa = _mufasa_on(cfg)
    if acquire and not cfg.acquisition:
        raise typer.BadParameter("stages contains 'acquisition' but the config has no "
                                 "`acquisition:` section.")

    where = {"simba": "simba (GPU workstation)", "Mufasa": "Mufasa (SLURM)"}.get(
        _target(cfg) or "", "this PC") if on_mufasa else "this PC"
    print(f"[bold]spectra full[/bold] — sample {cfg.sample_name!r}")
    if acquire:
        print(f"  acquisition  : this PC (robot + {_camera_sdk(cfg.acquisition)[0]})")
    for s in compute:
        print(f"  {s:<13}: {where}")

    if preview:
        if not acquire:
            raise typer.BadParameter("--preview needs 'acquisition' in `stages:` (and a PC with "
                                     "the robot, not a SLURM job).")
        print("\\[preview] bootstrap + planned poses, robot NOT moved; nothing is saved.")
        _run_acquire(config, "preview", sample=cfg.sample_name, no_viz=no_viz)
        print("\\[preview] done. `spectra full` without --preview runs the real acquisition.")
        return

    if dry_run:
        if acquire:
            print("\\[dry-run] the acquisition would run here (robot not moved).")
        if compute and on_mufasa and acquire:
            # the photos do not exist yet: only check that Mufasa is reachable,
            # as the real run does before the robot moves.
            remote, _ = _load_script("remote")
            try:
                remote.preflight(str(config), ovr)
            except SystemExit as exc:
                print(f"[red]{escape(str(exc))}[/red]")
                raise typer.Exit(code=1) from None
            print(f"\\[dry-run] then {' + '.join(compute)} on {_target(cfg)} with the photos of the "
                  "acquisition. To see the planned poses: spectra full --preview")
        elif compute and on_mufasa:
            _run_on_mufasa(config, ovr, compute, dry_run=True, force_cpu=force_cpu)
        elif compute:
            from .orchestrator import run_full
            run_full(cfg, force_cpu=force_cpu, force_vision=force_vision, dry_run=True)
        return

    # Timing of the whole run (spectra/timing.py): this PC's part here, the
    # stages where they run, all merged in validation/timing/timing.xlsx.
    import time as _time

    from . import timing
    from .orchestrator import run_model, today_folder

    t_full0 = _time.time()
    tdir = timing.timing_dir(cfg.results_root, cfg.results_date or today_folder(),
                             cfg.sample_name, run_model(cfg))
    timing.reset(tdir / timing.LOCAL, sample=cfg.sample_name, stages=list(cfg.stages))

    # Everything that can fail is checked BEFORE the robot moves.
    if compute and on_mufasa:
        remote, _ = _load_script("remote")
        try:
            remote.preflight(str(config), ovr)
        except SystemExit as exc:
            print(f"[red]{escape(str(exc))}[/red]")
            raise typer.Exit(code=1) from None
        timing.add(tdir / timing.LOCAL, f"check {_target(cfg)} (before the robot moves)", t_full0,
                   _time.time(), where="this PC")
    elif compute:
        _require_local_processing(compute, cfg.vision.backend)

    if acquire:
        t_acq0 = _time.time()
        n_saved = _run_acquire(config, "run", sample=cfg.sample_name,
                               overwrite=overwrite, no_viz=no_viz)
        _record_acquisition(tdir / timing.LOCAL, cfg, t_acq0, _time.time())
        if not n_saved:
            print("[red]Nothing acquired: vision / registration not started.[/red]")
            raise typer.Exit(code=1)

    if not compute:
        timing.write_xlsx(tdir, sample=cfg.sample_name, date=cfg.results_date or today_folder())
        return
    if on_mufasa:
        # the download (and timing.xlsx) is finished by a background process
        _run_on_mufasa(config, ovr, compute, force_cpu=force_cpu, new_timing=False)
    else:
        from .orchestrator import run_full
        # A fresh acquisition makes today's vision outputs (if any) stale.
        run_full(cfg, force_cpu=force_cpu, force_vision=force_vision or acquire)


def _record_acquisition(tfile: Path, cfg, t0: float, t1: float) -> None:
    """Acquisition phase of the timing, with the sub-phases acquire.py wrote in
    DATA/input_vision/<sample>/acquisition_timing.json."""
    from . import timing

    subs = []
    try:
        p = Path(cfg.data_root) / "input_vision" / cfg.sample_name / "acquisition_timing.json"
        subs = json.loads(p.read_text(encoding="utf-8")).get("subphases", [])
    except Exception:
        pass
    timing.add(tfile, "acquisition (robot + camera)", t0, t1, where="this PC", subphases=subs)


# =============================================================================
# acquire — calls run() of spectra/acquisition/acquire.py (a library)
# =============================================================================

#: `spectra acquire <mode>` (= acquire.MODES) and the old names still accepted.
ACQUIRE_MODES = ("run", "verify", "preview", "live", "reset")
_ACQUIRE_ALIASES = {"dry-run": "preview", "dryrun": "preview", "acquire": "run",
                    "acquisition": "run", "focus": "live", "camera": "live"}


@app.command("acquire", rich_help_panel=_MAIN,
             short_help="Robotic acquisition: run | verify | preview | live | reset.")
def acquire_cmd(
    what: Optional[str] = typer.Argument(
        None, metavar="[MODE]", show_default=False,
        help="run (default): acquisition, the robot moves | verify: check the transformation "
             "chain, robot still | preview: all the planned poses in Rerun, robot still, "
             "nothing saved | live: camera view only (focus) | reset: reset the robot errors."),
    config: Path = typer.Option(DEFAULT_CONFIG_PATH, "--config", "-c", exists=True,
                                readable=True, show_default=_CONFIG_SHOWN,
                                help="Unified YAML (needs an `acquisition:` section)."),
    mode: Optional[str] = typer.Option(None, "--mode", "-m",
                                       help="Same as MODE (dry-run = preview)."),
    sample: Optional[str] = typer.Option(None, "--sample",
                                          help="Override sample_name: output in DATA/input_vision/<sample>/."),
    ip: Optional[str] = typer.Option(None, "--ip", help="Robot controller IP (default: acquisition.robot.ip)."),
    no_viz: bool = typer.Option(False, "--no-viz", help="Disable the Rerun viewer."),
    overwrite: bool = typer.Option(False, "--overwrite",
                                    help="Replace an existing acquisition for the same sample."),
    offline: bool = typer.Option(False, "--offline",
                                 help="preview only: no robot and no camera (URDF kinematics, "
                                      "sample placed by acquisition.offline)."),
) -> None:
    """Robotic acquisition only, on this PC (nothing is sent to Mufasa).
    `uv run spectra full` chains vision + registration after it."""
    words = [w for w in (what, mode) if w]
    names = [_ACQUIRE_ALIASES.get(w.lower(), w.lower()) for w in words]
    for w, n in zip(words, names):
        if n not in ACQUIRE_MODES:
            meant = _suggest(n, ACQUIRE_MODES)
            _fail(f"`{w}` is not an acquisition mode ({' | '.join(ACQUIRE_MODES)}).",
                  f"uv run spectra acquire {meant}" if meant else "uv run spectra acquire --help")
    if len(set(names)) > 1:
        _fail(f"Two different modes: `{what}` and --mode {mode}. Give only one.",
              f"uv run spectra acquire {names[0]}")
    if offline and (names[0] if names else "run") != "preview":
        _fail("--offline works only with preview.", "uv run spectra acquire preview --offline")
    _run_acquire(config, names[0] if names else "run", sample=sample, ip=ip,
                 no_viz=no_viz, overwrite=overwrite, offline=offline)


def _run_acquire(
    config: Path,
    mode: str,
    *,
    sample: Optional[str] = None,
    ip: Optional[str] = None,
    no_viz: bool = False,
    overwrite: bool = False,
    offline: bool = False,
):
    """acquire.run(): returns the number of saved image/pose pairs of a real
    acquisition. The module is loaded by path (flat sibling imports, robot SDK
    in that folder); it imports no torch / reconstruction model."""
    with open(config, encoding="utf-8") as f:
        _require_acquisition_packages((yaml.safe_load(f) or {}).get("acquisition"),
                                      camera=not offline)
    module, _ = _load_script("acquire")
    try:
        return module.run(config, mode, sample=sample, ip=ip, no_viz=no_viz,
                          overwrite=overwrite, offline=offline)
    except SystemExit as exc:            # acquire.py reports errors as SystemExit(msg)
        if exc.code not in (None, 0):
            print(f"[red]{escape(str(exc))}[/red]")
            raise typer.Exit(code=1) from None
        raise


@app.command("space", rich_help_panel=_OTHER,
             help="Quick look: VGGT-Omega on the public Hugging Face Space, shown in Rerun.")
def space_cmd(
    config: Path = typer.Option(DEFAULT_CONFIG_PATH, "--config", "-c"),
    sample: Optional[str] = typer.Option(None, "--sample", "-s",
                                         help="Sample in DATA/input_vision/ (default: the YAML's)."),
    space: str = typer.Option("facebook/vggt-omega", "--space",
                              help="Hugging Face Space (owner/name), e.g. your private duplicate."),
    conf: float = typer.Option(50.0, "--conf", help="Confidence percentile the Space drops (2-100)."),
    max_points_k: float = typer.Option(1000.0, "--max-points-k", help="Point cap, thousands (500-10000)."),
    max_views: int = typer.Option(0, "--max-views", help="Send at most N evenly spaced views (0 = all)."),
    glb: Optional[Path] = typer.Option(None, "--glb", exists=True, dir_okay=False,
                                       help="Skip the upload: use a GLB already downloaded."),
    no_align: bool = typer.Option(False, "--no-align",
                                  help="Keep the model frame (no Sim3 to the robot poses)."),
    no_viewer: bool = typer.Option(False, "--no-viewer", help="Only write scene.rrd."),
    yes: bool = typer.Option(False, "--yes", "-y", help="Do not ask before uploading."),
) -> None:
    """Uploads DATA/input_vision/<sample>/rgb to the Space, downloads its GLB,
    recovers the cameras, aligns them to the robot poses and logs everything to
    Rerun. Visual check only: no ArUco scale, no surface, no registration.
    Output: RESULTS/<dd-mm-yyyy>/<sample>/vggt_omega-space/."""
    from .orchestrator import today_folder
    from .vision import hf_space

    cfg = load_unified_config(config)
    # a GLB inside a previous result folder: re-show it there (same sample, same folder)
    prev = glb.resolve().parent if glb is not None and glb.resolve().parent.name == "vggt_omega-space" \
        else None
    name = sample or (prev.parent.name if prev is not None else cfg.sample_name)
    sample_dir = Path(cfg.data_root) / "input_vision" / name
    if not (sample_dir / "rgb").is_dir():
        _fail(f"{sample_dir / 'rgb'} not found.", "spectra acquire  (or --sample <name>)")
    out_dir = prev or (Path(cfg.results_root) / (cfg.results_date or today_folder()) / name
                       / "vggt_omega-space")
    if glb is None and not yes:
        n = sum(1 for p in (sample_dir / "rgb").iterdir() if p.suffix.lower() in hf_space.IMAGE_EXT)
        print(f"[yellow]{n} images of {escape(name)} will be uploaded to the PUBLIC Space "
              f"{escape(space)}[/yellow] (stored on its disk, not deleted).")
        if not typer.confirm("Upload?"):
            raise typer.Exit(code=1)
    try:
        hf_space.run(sample_dir, out_dir, space=space, conf_thres=conf, max_points_k=max_points_k,
                     max_views=max_views, align=not no_align, live=not no_viewer, glb=glb,
                     token=os.environ.get("HF_TOKEN"), log=lambda m: print(escape(str(m))))
    except Exception as exc:
        _fail(f"Space reconstruction failed: {type(exc).__name__}: {exc}")


# =============================================================================
# detect / viewer / calibrate — kept as-is from Vision
# =============================================================================

@app.command("detect", rich_help_panel=_OTHER)
def detect_cmd(
    input_folder: Path = typer.Argument(..., exists=True, file_okay=False,
                                          help="Folder of RGB images."),
    output_folder: Path = typer.Argument(...,
                                          help="Receives json/ and annotated/."),
    dictionary: str = typer.Option("4x4_50", "--dict",
                                    help=f"ArUco dictionary. One of: {sorted(ARUCO_DICTIONARIES.keys())}"),
    draw_scale: float = typer.Option(2.0, "--draw-scale"),
) -> None:
    """Detect ArUco markers in images (2D only)."""
    results = detect_folder(
        rgb_dir=input_folder,
        out_dir=output_folder,
        dictionary=dictionary,
        draw_scale=max(0.1, draw_scale),
    )
    if not results:
        print(f"[yellow]No images found in:[/yellow] {input_folder}")
        return
    for stem, detections in results.items():
        print(f"{stem}: [green]{len(detections)}[/green] marker(s)")
    print(f"JSON: [green]{output_folder / 'json'}[/green]")
    print(f"Annotated: [green]{output_folder / 'annotated'}[/green]")


@app.command("viewer", rich_help_panel=_OTHER)
def viewer_cmd(
    results_dir: Path = typer.Option(Path("RESULTS"), "--results-dir", "-r"),
    host: str = typer.Option("127.0.0.1", "--host"),
    port: int = typer.Option(7860, "--port"),
    share: bool = typer.Option(False, "--share/--no-share"),
    no_browser: bool = typer.Option(False, "--no-browser"),
) -> None:
    """Local 3D viewer for runs under `results_dir`."""
    try:
        from .vision.viewer import run_viewer
    except ImportError as exc:
        print(f"[red]Viewer import failed:[/red] {exc}")
        print("[yellow]Install gradio and trimesh.[/yellow]")
        raise typer.Exit(code=1) from None
    run_viewer(
        results_dir=results_dir, host=host, port=port,
        share=share, inbrowser=not no_browser,
    )


# =============================================================================
# calibrate — hand-eye + intrinsics of the robot camera (spectra/calibration)
# =============================================================================

def _calibrate_words(what: Optional[str], step: Optional[str],
                     modality: Optional[str]) -> tuple[Optional[str], Optional[str]]:
    """(modality, step) from `spectra calibrate [MODALITY] [STEP]` and/or
    --modality (then the first word may be the step, as before)."""
    from .calibration import STEPS

    modalities = tuple(STEPS)
    steps = tuple(dict.fromkeys(x for v in STEPS.values() for x in v))
    cmd = "uv run spectra calibrate"

    def bad_modality(word: str, rest: Optional[str]) -> None:
        tail = f" {rest}" if rest else ""
        if word.lower() in ("calibrate", "calibrazione", "calib", "hand-eye", "handeye"):
            _fail(f"The modality is `calibration`, not `{word}`.", f"{cmd} calibration{tail}")
        if word in steps:
            which = "validation" if word == "validate" else "calibration"
            _fail(f"`{word}` is a step: write the modality before it "
                  f"({' | '.join(modalities)}).", f"{cmd} {which} {word}")
        meant = _suggest(word, modalities)
        _fail(f"`{word}` is not a calibration modality ({' | '.join(modalities)}).",
              f"{cmd} {meant}{tail}" if meant else f"{cmd} --help")

    if modality is not None:
        if modality not in modalities:
            bad_modality(modality, what if what in steps else step)
        if what is not None and what in modalities:
            if what != modality:
                _fail(f"Two different modalities: `{what}` and --modality {modality}.",
                      f"{cmd} {what}" + (f" {step}" if step else ""))
        elif what is not None:
            if step is not None:
                _fail(f"Too many words: `{what} {step}`.", f"{cmd} {modality} {what}")
            step = what               # old form: --modality calibration acquire
        mod = modality
    elif what is None:
        return None, None             # the whole procedure
    elif what in modalities:
        mod = what
    else:
        bad_modality(what, step)
    if step is not None:
        if not STEPS[mod]:
            _fail(f"`{mod}` has no steps.", f"{cmd} {mod}")
        if step not in STEPS[mod]:
            meant = _suggest(step, STEPS[mod])
            _fail(f"`{step}` is not a step of {mod} ({' | '.join(STEPS[mod])}).",
                  f"{cmd} {mod} {meant or 'full'}")
    return mod, step


@app.command("calibrate", rich_help_panel=_MAIN,
             short_help="Calibration: calibration | validation | intrinsics | hsi | probe, then STEP.")
def calibrate_cmd(
    what: Optional[str] = typer.Argument(
        None, metavar="[MODALITY]", show_default=False,
        help="calibration | validation | intrinsics | hsi (hyperspectral camera "
             "intrinsics from DATA/HSI_calibration) | probe (probe tip by pivoting in a "
             "conical seat, DATA/probe_calibration). Omitted: the whole robot camera procedure."),
    step: Optional[str] = typer.Argument(
        None, metavar="[STEP]", show_default=False,
        help="calibration, probe: acquire | calibrate | full; validation: acquire | validate | full "
             "(default full); intrinsics, hsi: none."),
    modality: Optional[str] = typer.Option(
        None, "--modality", "-m",
        help="Same as MODALITY (then the first word is the STEP)."),
    config: Path = typer.Option(DEFAULT_CONFIG_PATH, "--config", "-c", exists=True,
                                readable=True, show_default=_CONFIG_SHOWN,
                                help="Unified YAML (needs a `calibration:` section)."),
    jog: bool = typer.Option(
        False, "--jog",
        help="probe: no drag mode; the arm is jogged from the TUI's controller "
             "(□ saves a pose) and this command only records the poses."),
) -> None:
    """Camera calibration on the robot PC. Without MODALITY: calibration
    acquisition → intrinsics → hand-eye → validation acquisition → validation,
    for the camera of acquisition.camera.type. Data in DATA/camera_calibration/
    (RealSense) or DATA/camera_calibration_<type>/ (other cameras).
    `spectra calibrate probe`: probe tip (TCP) from flange poses pivoting the flat
    face in a conical seat, result in DATA/probe_calibration/output/tcp.json.
    Examples: `spectra calibrate calibration acquire`, `spectra calibrate validation`,
    `spectra calibrate probe calibrate`."""
    from . import calibration
    from .calibration import common

    modality, step = _calibrate_words(what, step, modality)
    try:
        steps = calibration.plan(modality, step)
    except ValueError as exc:
        _fail(str(exc), "uv run spectra calibrate --help")
    cfg = load_unified_config(config)
    if cfg.calibration is None:
        _fail(f"{config} has no `calibration:` section.")
    if any(m == "probe" for m, _ in steps):     # probe axis from the CAD mesh
        need = _missing(("trimesh",))
        if need:
            print(f"[red]The probe calibration needs {need}.[/red] Install "
                  "`uv sync --extra acquisition`.")
            raise typer.Exit(code=1)
    if any(s == "acquire" for _, s in steps):
        sdk = Path(__file__).resolve().parent / "acquisition" / "fairino" / "Robot.py"
        camera = any(m != "probe" for m, s in steps if s == "acquire")
        need = _missing((_camera_sdk(cfg.acquisition)[1],)) if camera else []
        need += [] if sdk.is_file() else [str(sdk)]
        if need:
            print(f"[red]The calibration acquisition needs {need}.[/red] Install "
                  "`uv sync --extra acquisition` and copy the Fairino SDK (README §1.7).")
            raise typer.Exit(code=1)
    print("[bold]spectra calibrate[/bold] — " + " → ".join(
        m + (f" {s}" if s else "") for m, s in steps))
    try:
        settings = common.settings(cfg)
        if jog:
            settings["probe"]["jog"] = True
        calibration.run(settings, steps)
    except SystemExit as exc:          # calibration modules report errors as SystemExit(msg)
        if exc.code not in (None, 0):
            print(f"[red]{escape(str(exc))}[/red]")
            raise typer.Exit(code=1) from None


# =============================================================================
# Entry point
# =============================================================================

# =============================================================================
# validate — validation against ground truth (spectra/validation/)
# =============================================================================

@app.command("validate", rich_help_panel=_MAIN,
             short_help="Validation against the ground-truth phantoms: run | summary | targets.")
def validate_cmd(
    step: Optional[str] = typer.Argument(
        None, metavar="[run|summary|targets]", show_default=False,
        help="run (default): validate the sample against its vision run | "
             "summary: every validated sample under results_root | "
             "targets (--modality robot): the points to touch in the robot base frame."),
    modality: Optional[str] = typer.Option(
        None, "--modality", "-m", help="vision (protocol phase 1) | registration (phase 2) | "
                                     "robot (phase 3, coordinates in the robot base frame). "
                                     "Omitted: vision and registration."),
    config: Path = typer.Option(DEFAULT_CONFIG_PATH, "--config", "-c", exists=True,
                                readable=True, show_default=_CONFIG_SHOWN,
                                help="Unified YAML (needs a `validation:` section)."),
    sample: Optional[str] = typer.Option(None, "--sample", help="Sample to validate, e.g. T1_P1_R1."),
    phantom: Optional[str] = typer.Option(
        None, "--phantom", help="Phantom of the sample, when its name does not say it."),
    date: Optional[str] = typer.Option(
        None, "--date", help="Run-date folder dd-mm-yyyy (default today). The vision run "
                             "used is that date's, else the most recent one."),
    set_override: List[str] = typer.Option(
        [], "--set", "-s", help="Dotted override, e.g. --set validation.vision.primary=kabsch"),
    all_cases: bool = typer.Option(
        False, "--all", help="Validate every sample with a vision run whose name says its "
                             "phantom (e.g. T1_P1_R1), then write the summary."),
    dry_run: bool = typer.Option(False, "--dry-run", help="Print what would run, run nothing."),
) -> None:
    """Validation against ground-truth phantoms. `run`: one sample (--sample) or
    every case (--all); on Mufasa when mufasa.enabled is true (like vision /
    registration), else here. `summary`: always here, from the metrics.json
    under results_root. `targets --modality robot`: the marker centres and the
    bersagli in the robot base frame (validation/robot/targets_base.json), here."""
    from . import validation

    cmd = "uv run spectra validate"
    all_steps = validation.STEPS + validation.ROBOT_STEPS
    if step is not None and step not in all_steps:
        if step in validation.ALL_MODALITIES:
            _fail(f"`{step}` is a modality: give it with --modality.",
                  f"{cmd} --modality {step}")
        meant = _suggest(step, all_steps)
        _fail(f"`{step}` is not a validation step ({' | '.join(all_steps)}).",
              f"{cmd} {meant}" if meant else f"{cmd} --help")
    if modality is not None and modality not in validation.ALL_MODALITIES:
        meant = _suggest(modality, validation.ALL_MODALITIES)
        _fail(f"--modality {modality!r} is not a validation modality "
              f"({' | '.join(validation.ALL_MODALITIES)}).",
              f"{cmd} --modality {meant}" if meant else f"{cmd} --help")
    if step in validation.ROBOT_STEPS and modality is None:
        modality = validation.ROBOT
    try:
        steps = validation.plan(modality, step)
    except ValueError as exc:
        _fail(str(exc), f"{cmd} --help")
    cfg0 = load_unified_config(config)
    if cfg0.validation is None:
        _fail(f"{config} has no `validation:` section.")
    extra = ({"validation.cases": {**cfg0.validation.cases, (sample or cfg0.sample_name): phantom}}
             if phantom else None)
    ovr = _cli_overrides(sample, date, set_override, extra)
    cfg = cfg0.with_overrides(ovr)
    modalities = [m for m, _ in steps]
    what = steps[0][1]
    if all_cases and (sample or phantom):
        _fail("--all validates every case: drop --sample / --phantom.", f"{cmd} --all")
    print(f"[bold]spectra validate[/bold] — {what}: {', '.join(modalities)}"
          + ("" if what == "summary" else ", every case" if all_cases
             else f", sample {cfg.sample_name!r}"))
    try:
        if modalities == [validation.ROBOT]:          # robot PC, never on Mufasa
            if all_cases:
                _fail("--modality robot works on one sample: drop --all.",
                      f"{cmd} {what} --modality robot --sample <sample>")
            if dry_run:
                print(f"\\[dry-run] would write the robot {what} of {cfg.sample_name} here.")
                return
            _require_local_processing(["validation"])
            from .validation import robot

            robot.run_targets(cfg)
            return
        if what == "summary":
            if dry_run:
                print(f"\\[dry-run] would summarise {cfg.results_root}/*/*/*/validation/")
                return
            missing = _missing(("openpyxl",))
            if missing:
                print(f"[red]The summary needs {missing}.[/red] Run `uv sync`.")
                raise typer.Exit(code=1)
            validation.run_summary(cfg, modalities)
            return
        if _mufasa_on(cfg):
            _run_on_mufasa(config, ovr, ["validation"], dry_run=dry_run, validate_all=all_cases)
            return
        if dry_run:
            if all_cases:
                cases = validation.find_cases(cfg)
                print(f"\\[dry-run] would validate here {len(cases)} cases: "
                      + ", ".join(f"{s} ({v})" for s, v in sorted(cases.items())))
            else:
                print(f"\\[dry-run] would validate {cfg.sample_name} here (mufasa.enabled is false).")
            return
        _require_local_processing(["validation"])
        if all_cases:
            validation.run_all(cfg, modalities)
        else:
            validation.run_validation_stage(cfg, modalities=modalities)
    except SystemExit as exc:          # validation modules report errors as SystemExit(msg)
        if exc.code not in (None, 0):
            print(f"[red]{escape(str(exc))}[/red]")
            raise typer.Exit(code=1) from None


# =============================================================================
# Menu — `uv run spectra` with no arguments
# =============================================================================

#: (label, arguments of `spectra`, uses the sample of the YAML)
@app.command("hwcheck", rich_help_panel=_OTHER,
             help="Check network, robot and camera of the cell (read-only).")
def hwcheck_cmd(
    jog: bool = typer.Option(False, "--jog", help="Also rotate joint 6 by +2 deg and back at 5%."),
) -> None:
    from . import hw
    rc = hw.main([])
    if jog and rc == 0 and typer.confirm("Robot will move J6 +2 deg and back. Arm clear?"):
        rc = hw.main(["jog"])
    raise typer.Exit(code=rc)


@app.command("show-results", rich_help_panel=_OTHER,
             help="Open the saved Rerun recordings (.rrd) of a sample in the cell viewer.")
def show_results_cmd(
    sample: Optional[str] = typer.Option(None, "--sample", help="Default: sample_name of the YAML."),
    date: Optional[str] = typer.Option(None, "--date", help="dd-mm-yyyy; default: the newest run."),
    list_only: bool = typer.Option(False, "--list", help="Only list what would be opened."),
    config: Path = typer.Option(DEFAULT_CONFIG_PATH, "--config", "-c", show_default=_CONFIG_SHOWN),
) -> None:
    from .results import find_rrds
    raw = _read_yaml(config)
    sample = sample or str(raw.get("sample_name") or "")
    root = Path(str(raw.get("results_root") or "RESULTS"))
    if not root.is_absolute():
        root = Path(config).resolve().parent.parent / root
    found = find_rrds(root, sample, date)
    if not found:
        _fail(f"No .rrd recording of sample {sample!r} under {root}"
              + (f"/{date}" if date else "") + ".",
              "uv run spectra vision   (with vision.rerun.enabled: true)")
    for p in found:
        print(f"  {escape(str(p))}")
    if list_only:
        return
    from .acquisition import rerun_hub
    sent = rerun_hub.open_rrd(found)
    print(f"[green]{len(sent)} recording(s) sent to the Rerun viewer[/green] "
          "(pick them in the viewer's recording list, left panel).")


@app.command("selftest", rich_help_panel=_OTHER,
             help="Self-tests of the cell: offline, connectivity, camera, robot, viz, pipelines.")
def selftest_cmd(
    tests: Optional[List[str]] = typer.Argument(None, help="Test ids (default: the --group)."),
    group: Optional[str] = typer.Option(None, "--group", "-g",
                                        help="offline|connectivity|camera|robot|motion|viz|pipeline|safe|all"),
    list_tests: bool = typer.Option(False, "--list", help="List the tests and exit."),
    as_json: bool = typer.Option(False, "--json", help="__TEST__ lines for the TUI."),
    yes: bool = typer.Option(False, "--yes", help="Allow the tests that MOVE the robot."),
    viz: Optional[bool] = typer.Option(None, "--viz/--no-viz",
                                       help="Rerun recording of the run (default: only if a "
                                            "Rerun viewer is already open)."),
) -> None:
    from . import selftest
    raise typer.Exit(code=selftest.main(tests or [], group=group, list_only=list_tests,
                                        as_json=as_json, allow_motion=yes, viz=viz))


@app.command("tui", rich_help_panel=_MAIN, help="Terminal UI: hardware status + pipeline.")
def tui_cmd() -> None:
    try:
        from .tui import main as tui_main
    except ImportError as exc:
        _fail(f"The TUI needs textual ({exc}).", "uv sync")
    tui_main()


_MENU = (
    ("Camera calibration (whole procedure)", ["calibrate"], False),
    ("Acquisition (the robot moves)", ["acquire"], True),
    ("Acquisition: live camera view only (focus check, no robot)", ["acquire", "live"], False),
    ("Acquisition: preview of the planned poses (the robot does not move)",
     ["acquire", "preview"], True),
    ("Vision only: 3D reconstruction", ["vision"], True),
    ("Registration only: HSI to 3D reconstruction", ["registration"], True),
    ("Validation of the sample", ["validate"], True),
    ("Validation summary of every sample", ["validate", "summary"], False),
    ("Full pipeline: specify on config.yaml, now is {stages}", ["full"], True),
    ("Quick look: VGGT-Omega on the public Hugging Face Space (uploads the images)",
     ["space"], True),
)


def _menu() -> Optional[List[str]]:
    """Numbered menu: shows what the YAML says, asks what to run, returns the
    arguments of the chosen command (None: exit)."""
    path = DEFAULT_CONFIG_PATH
    try:
        cfg = load_unified_config(path)
    except Exception as exc:
        print(f"[red]Cannot read {escape(str(path))}:[/red] {escape(str(exc))}")
        print("Fix the file, then run `uv run spectra` again.")
        raise typer.Exit(code=1) from None
    from .orchestrator import run_model

    stages = " → ".join(cfg.stages) if cfg.stages else "(stages: is empty)"
    where = _target(cfg) or "this PC"
    print(f"\n[bold]SpectraBreast[/bold] — settings: {escape(str(path))}")
    print(f"  sample        : [bold]{escape(cfg.sample_name)}[/bold]  (sample_name)")
    print(f"  model         : {escape(run_model(cfg))}  (vision.backend)")
    print(f"  vision / reg. : on {where}  (mufasa.enabled)")
    print("  To change them, edit the file and run `uv run spectra` again.\n")
    for i, (label, _, _) in enumerate(_MENU, 1):
        print(f"  [bold]{i}[/bold]  {escape(label.format(stages=stages))}")
    print("  [bold]0[/bold]  Exit\n")
    try:
        while True:
            raw = typer.prompt(f"Choice [0-{len(_MENU)}]", default="0", show_default=False).strip()
            if raw.isdigit() and 0 <= int(raw) <= len(_MENU):
                break
            print(f"[yellow]Type a number from 0 to {len(_MENU)}.[/yellow]")
        if raw == "0":
            return None
        label, args, uses_sample = _MENU[int(raw) - 1]
        on = f" on sample [bold]{escape(cfg.sample_name)}[/bold]" if uses_sample else ""
        print(f"\nCommand: [bold]uv run spectra {' '.join(args)}[/bold]{on}")
        if not typer.confirm("Start?", default=True):
            return None
    except (KeyboardInterrupt, EOFError, typer.Abort):
        print()
        return None
    return list(args)


def main(argv: Optional[list[str]] = None) -> None:
    """`spectra` entry point. No arguments in a terminal: the numbered menu."""
    args = sys.argv[1:] if argv is None else list(argv)
    if not args and sys.stdin.isatty():
        args = _menu()
        if not args:
            return
    app(args=args, prog_name="spectra")


if __name__ == "__main__":
    main()
