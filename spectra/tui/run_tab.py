"""Tab 1 · Run — the pipelines, their options, what they need, the progress."""
from __future__ import annotations

import asyncio
from dataclasses import dataclass, field
from typing import Callable

from rich.text import Text
from textual import on
from textual.app import ComposeResult
from textual.containers import Horizontal, Vertical, VerticalScroll
from textual.widgets import (Button, Checkbox, Collapsible, Input, Label, OptionList, RichLog,
                             Select, Static)
from textual.widgets.option_list import Option

# "no selection" of a Select: Select.NULL since Textual 0.86 (it was Select.BLANK;
# in Textual 8 Select.BLANK is Widget.BLANK = False, an illegal value)
NO_SELECTION = getattr(Select, "NULL", None) or Select.BLANK

from . import config_io, schema
from .theme import ACC, ERR, MUTED, OK, WARN
from .widgets import ProgressCard, card


@dataclass
class Opt:
    key: str
    label: str
    kind: str                      # select | switch
    values: tuple = ()             # select: (label, value) pairs
    default: object = None
    help: str = ""


@dataclass
class Pipeline:
    id: str
    title: str
    desc: str
    opts: list[Opt] = field(default_factory=list)
    build: Callable[[dict, dict], list[str]] = None      # (opts, ctx) -> args of `spectra`
    camera: Callable[[dict], bool] = lambda o: False     # needs the camera (handoff)
    robot: Callable[[dict], bool] = lambda o: False      # the arm moves / is owned
    jog: Callable[[dict], bool] = lambda o: False        # owns the robot, but the jog pad /
                                                         # controller may move it meanwhile
    where: str = "this PC"                               # this PC | compute | internet
    confirm: Callable[[dict, dict], str] | None = None   # text of a confirmation, or ""


def _sample(ctx):
    return ["--sample", ctx["sample"]] if ctx.get("sample") else []


def _acq_args(o, ctx):
    a = ["acquire", o["mode"]]
    if o["mode"] != "reset":
        a += _sample(ctx)
    if o.get("overwrite"):
        a.append("--overwrite")
    if o.get("no_viz"):
        a.append("--no-viz")
    return a


def _acq_confirm(o, ctx):
    if o["mode"] == "run":
        return (f"The robot will MOVE through {ctx.get('views', '?')} poses for sample "
                f"[b]{ctx.get('sample')}[/b] at {ctx.get('vel', '?')} % speed.\n"
                "Area clear, sample and markers in place, E-stop at hand?"
                + ("\n\n[b red]--overwrite: the existing images and poses of this sample are "
                   "DELETED.[/]" if o.get("overwrite") else ""))
    return ""


def _vision_args(o, ctx):
    a = ["vision", *_sample(ctx)]
    if o.get("dry"):
        a.append("--dry-run")
    elif not ctx.get("mufasa") and ctx.get("vision_rerun"):
        a += ["--set", "vision.rerun.live_viewer=true"]      # stream into the cell viewer
    return a


def _reg_args(o, ctx):
    a = ["registration", *_sample(ctx), "--mode", o["mode"]]
    if o.get("cpu"):
        a.append("--cpu")
    if o.get("dry"):
        a.append("--dry-run")
    return a


def _val_args(o, ctx):
    if o["what"] == "summary":
        return ["validate", "summary"]
    a = ["validate", "run"]
    if o["modality"] != "both":
        a += ["--modality", o["modality"]]
    a += ["--all"] if o.get("all") else _sample(ctx)
    if o.get("dry"):
        a.append("--dry-run")
    return a


def _full_args(o, ctx):
    a = ["full", *_sample(ctx)]
    for k, flag in (("force_vision", "--force-vision"), ("overwrite", "--overwrite"),
                    ("preview", "--preview"), ("dry", "--dry-run"), ("no_viz", "--no-viz")):
        if o.get(k):
            a.append(flag)
    if not ctx.get("mufasa") and ctx.get("vision_rerun") and not o.get("dry"):
        a += ["--set", "vision.rerun.live_viewer=true"]
    return a


def _full_confirm(o, ctx):
    if "acquisition" in ctx.get("stages", ()) and not (o.get("dry") or o.get("preview")):
        return (f"`full` starts with the ACQUISITION: the robot will MOVE through "
                f"{ctx.get('views', '?')} poses, then {' → '.join(ctx['stages'][1:]) or 'nothing'}."
                "\nArea clear, sample in place, E-stop at hand?")
    return ""


def _cal_args(o, ctx):
    if o["what"] == "all":
        return ["calibrate"]
    if o["what"] in ("intrinsics", "hsi"):          # modalities without a step
        return ["calibrate", o["what"]]
    return ["calibrate", o["what"], o["step"]]


def _cal_camera(o):
    return o["what"] == "all" or (o["what"] in ("calibration", "validation")
                                  and o["step"] in ("acquire", "full"))


def _cal_robot(o):
    return _cal_camera(o)


def _probe_robot(o):
    return o["step"] in ("acquire", "full")


def _probe_jog(o):
    return _probe_robot(o) and o.get("arm") == "jog"


def _probe_args(o, ctx):
    return ["calibrate", "probe", o["step"]] + (["--jog"] if _probe_jog(o) else [])


def _probe_confirm(o, c):
    if not _probe_robot(o):
        return ""
    if _probe_jog(o):
        return ("Probe calibration with the CONTROLLER: no drag mode, the arm stays "
                "under the jog pad. The frame switches to the probe tip ([b]cadtip[/b] = "
                "the tip of Probe.stl, NOT measured, until tcp.json exists): rotations "
                "pivot on it, so check the tip stays seated and correct with small "
                "translations.\n\nOPTIONS arms the controller · □ saves the pose (release "
                "the stick first) · ○ twice ends the session (then the tip is solved) · "
                "✕ STOP stops the arm only. ENTER / q in the OpenCV window still work. "
                "Continue?")
    return ("Probe calibration puts the arm in DRAG mode (free to move by hand). Hold "
            "the arm.\n\nKeep the flat face of the probe in the conical seat and change "
            "the orientation; in the OpenCV window ENTER saves the pose, q / Esc ends "
            "(then the tip is solved). Each run = one seat placement. Continue?")


def _cal_confirm(o, c):
    return ("Calibration puts the arm in DRAG mode (free to move by hand). Hold the arm."
            "\n\nAn OpenCV window opens with the chessboard preview (also mirrored in "
            "Rerun): click it, then ENTER saves a view, q / Esc ends. Continue?"
            if _cal_camera(o) else "")


PIPELINES: list[Pipeline] = [
    Pipeline("acquire", "Acquisition", "the robot takes the views of the sample",
             [Opt("mode", "mode", "select",
                  (("run — the robot moves", "run"), ("preview — plan only, no motion", "preview"),
                   ("verify — check the robot chain", "verify"),
                   ("reset — back to the start pose", "reset")), "run"),
              Opt("overwrite", "overwrite sample", "switch", default=False,
                  help="replace DATA/input_vision/<sample>"),
              Opt("no_viz", "no Rerun", "switch", default=False)],
             _acq_args, camera=lambda o: o["mode"] in ("run", "preview", "verify"),
             robot=lambda o: o["mode"] == "run", confirm=_acq_confirm),
    Pipeline("vision", "Vision · 3D reconstruction", "model + ArUco scale + surface",
             [Opt("dry", "dry run", "switch", default=False,
                  help="check config and inputs only")],
             _vision_args, where="compute"),
    Pipeline("registration", "Registration · HSI → mesh", "hyperspectral cube onto the 3D surface",
             [Opt("mode", "mode", "select", (("single", "single"), ("roi", "roi"),
                                             ("batch", "batch"), ("sweep", "sweep")), "sweep"),
              Opt("cpu", "CPU only", "switch", default=False),
              Opt("dry", "dry run", "switch", default=False)],
             _reg_args, where="compute"),
    Pipeline("full", "Full pipeline", "the `stages:` of the config, in order",
             [Opt("force_vision", "re-run vision", "switch", default=False),
              Opt("overwrite", "overwrite sample", "switch", default=False),
              Opt("preview", "acq. preview only", "switch", default=False),
              Opt("dry", "dry run", "switch", default=False),
              Opt("no_viz", "no Rerun (acq.)", "switch", default=False)],
             _full_args, where="compute",
             camera=lambda o: True, robot=lambda o: not (o.get("dry") or o.get("preview")),
             confirm=_full_confirm),
    Pipeline("validate", "Validation", "against the ground-truth phantoms",
             [Opt("what", "what", "select", (("this sample", "run"),
                                             ("summary of every sample", "summary")), "run"),
              Opt("modality", "modality", "select", (("both", "both"), ("vision", "vision"),
                                                     ("registration", "registration")), "both"),
              Opt("all", "every sample", "switch", default=False),
              Opt("dry", "dry run", "switch", default=False)],
             _val_args, where="compute"),
    Pipeline("calibrate", "Calibration", "intrinsics + hand-eye (arm moved by hand) · HSI camera intrinsics",
             [Opt("what", "part", "select", (("whole procedure", "all"),
                                             ("hand-eye calibration", "calibration"),
                                             ("validation of the hand-eye", "validation"),
                                             ("intrinsics only", "intrinsics"),
                                             ("HSI camera intrinsics (photos, no robot)",
                                              "hsi")), "all"),
              Opt("step", "step", "select", (("full", "full"), ("acquire views", "acquire"),
                                             ("solve", "calibrate"), ("validate", "validate")),
                  "full")],
             _cal_args, camera=_cal_camera, robot=_cal_robot, confirm=_cal_confirm),
    Pipeline("probe", "Probe tip calibration",
             "pivot the flat face in a conical seat (by hand or controller) → TCP",
             [Opt("step", "step", "select", (("full — acquire poses + solve", "full"),
                                             ("acquire poses (one seat placement)", "acquire"),
                                             ("solve only (every session)", "calibrate")),
                  "full", help="output: DATA/probe_calibration/output/tcp.json"),
              Opt("arm", "arm", "select", (("by hand — drag mode", "drag"),
                                           ("controller — jog about the tip", "jog")), "drag",
                  help="jog: the PS4 controller moves the arm (rotations pivot on the "
                       "tip), □ saves a pose, ○ ○ ends")],
             _probe_args, robot=_probe_robot, jog=_probe_jog, confirm=_probe_confirm),

    Pipeline("space", "Quick look · Hugging Face", "VGGT-Omega on the public Space",
             [], lambda o, ctx: ["space", "--yes", *(["--sample", ctx["sample"]]
                                                    if ctx.get("sample") else [])],
             where="internet"),
]
BY_ID = {p.id: p for p in PIPELINES}


def chip(level: str, text: str) -> str:
    c = {"ok": OK, "warn": WARN, "err": ERR}.get(level, MUTED)
    return f"[{c}]●[/] [{c if level != 'off' else MUTED}]{text}[/]"


class RunTab(Horizontal):
    """Left: pipelines with readiness chips. Right: options, progress, activity."""

    def compose(self) -> ComposeResult:
        with Vertical(id="run-left"):
            yield card(OptionList(id="pipes"), "Pipelines", "↑↓ choose · Enter = Run")
        with Vertical(id="run-right"):
            with card(Vertical(id="opts"), "Options"):
                yield Static("", id="opts-desc")
                yield Horizontal(id="opts-body", classes="row")
                yield VerticalScroll(id="params")
                with Horizontal(id="parambar"):
                    yield Static("", id="param-state", classes="spacer")
                    yield Button("↺ Reset", id="p-reset", compact=True,
                                 tooltip="back to the saved values (this pipeline's settings)")
                    yield Button("Save as defaults…", id="p-save", compact=True,
                                 tooltip="write these settings to configs/default.yaml (diff first)")
                yield Static("", id="cmdline")
                with Horizontal(id="runbar"):
                    yield Button("▶ Run", id="run", variant="success", compact=True)
                    yield Button("◇ Preview poses  p", id="preview", variant="primary",
                                 compact=True,
                                 tooltip="bootstrap on the markers, plan every pose and draw "
                                         "them in Rerun (red = unreachable). The robot does "
                                         "not move, nothing is saved.")
                    yield Button("■ Stop command  x", id="stopcmd", variant="warning",
                                 compact=True)
                    yield Static("", classes="spacer")
            yield card(ProgressCard(id="progress"), "Progress")
            act = RichLog(id="activity", wrap=True, markup=False, max_lines=400, min_width=20)
            act.border_title = "Activity"
            act.border_subtitle = "full output: 5 Logs"
            yield act
            with Horizontal(id="resbar"):
                yield Button("◫ Open results in Rerun  o", id="openres", compact=True,
                             tooltip="loads the newest .rrd recordings of the sample into the "
                                     "Rerun window (each as its own recording)")
                yield Button("⌂ Cell layout", id="celllayout", compact=True,
                             tooltip="the standard Rerun layout: robot, live camera, status")
                yield Button("📁 Results folder", id="resfolder", compact=True)
                yield Button("☁ Last HF result", id="hflast", compact=True,
                             tooltip="re-show the newest `spectra space` result (no upload)")

    def on_mount(self) -> None:
        self.current = PIPELINES[0].id
        self.values: dict[str, dict] = {p.id: {o.key: o.default for o in p.opts}
                                        for p in PIPELINES}
        self.refresh_list()
        self.query_one("#pipes", OptionList).highlighted = 0
        self.show_options(self.current)

    # ----------------------------------------------------------- list
    def refresh_list(self) -> None:
        """Rebuilds the pipeline entries with their readiness chips."""
        ol = self.query_one("#pipes", OptionList)
        hi = ol.highlighted
        ol.clear_options()
        for i, p in enumerate(PIPELINES):
            chips = "  ".join(self.app.readiness(p.id))
            where = {"compute": self.app.compute_where(), "internet": "☁ internet",
                     "this PC": "this PC"}[p.where]
            t = Text.from_markup(f"[b]{p.title}[/b]\n[{MUTED}]{p.desc} · {where}[/]\n{chips}")
            ol.add_option(Option(t, id=p.id))
            if i < len(PIPELINES) - 1:
                ol.add_option(None)
        if hi is not None:
            ol.highlighted = hi

    @on(OptionList.OptionHighlighted, "#pipes")
    def _hl(self, ev: OptionList.OptionHighlighted) -> None:
        if ev.option.id and ev.option.id != self.current:
            self.show_options(ev.option.id)

    @on(OptionList.OptionSelected, "#pipes")
    def _sel(self, ev: OptionList.OptionSelected) -> None:
        if ev.option.id:
            self.show_options(ev.option.id)
            self.app.run_pipeline(ev.option.id, self.values[ev.option.id])

    # -------------------------------------------------------- options
    def show_options(self, pid: str) -> None:
        self.current = pid
        p = BY_ID[pid]
        self.query_one("#opts", Vertical).border_title = f"Options · {p.title}"
        self.query_one("#preview", Button).display = pid in ("acquire", "full")
        self.query_one("#opts-desc", Static).update(
            f"{p.desc}.  [{MUTED}]Runs on {self.app.compute_where() if p.where == 'compute' else p.where}"
            + (" · uses the camera" if p.camera(self.values[pid]) else "")
            + (" · [b]the robot moves[/b]" if p.robot(self.values[pid]) else "") + "[/]")
        body = self.query_one("#opts-body", Horizontal)
        body.remove_children()
        widgets = []
        defaults = self.app.option_defaults(pid)
        for o in p.opts:
            v = self.values[pid].get(o.key)
            if v is None or (o.key in defaults and not self.values[pid].get("_touched_" + o.key)):
                v = defaults.get(o.key, o.default)
                self.values[pid][o.key] = v
            box = Vertical(classes="opt")
            if o.kind == "select":
                w = Select(list(o.values), value=v, allow_blank=False, compact=True,
                           id=f"opt-{o.key}")
                lab = Label(o.label)
            else:
                w = Checkbox(o.label, value=bool(v), id=f"opt-{o.key}", compact=True)
                lab = None
            w.tooltip = o.help or None
            widgets.append((box, lab, w))
        for box, lab, w in widgets:
            body.mount(box)
            box.mount(*[x for x in (lab, w) if x is not None])
        if not p.opts:
            body.mount(Label(f"[{MUTED}]no options[/]"))
        self.build_params()
        self.update_cmdline()

    # ------------------------------------------------------ parameters
    def build_params(self) -> None:
        # Not exclusive=True: cancelling a build inside remove_children() leaves the
        # panel half torn down (it froze on a backend change, which asks for two
        # builds in a row). Builds run one at a time and only the latest one runs.
        self._params_gen = getattr(self, "_params_gen", 0) + 1
        self.run_worker(self._build_params_latest(self._params_gen), group="params")

    async def _build_params_latest(self, gen: int) -> None:
        if not hasattr(self, "_params_lock"):
            self._params_lock = asyncio.Lock()
        async with self._params_lock:
            if gen == self._params_gen:
                await self._build_params(self.current)

    @staticmethod
    def _wid(path: str) -> str:
        return "rp-" + path.replace(".", "--")

    async def _build_params(self, pid: str) -> None:
        from textual.css.query import NoMatches
        try:
            box = self.query_one("#params", VerticalScroll)
            await box.remove_children()
            self._pmap: dict[str, schema.Field] = {}
            main, adv = schema.params_for(pid, self.app._backend())
            note = schema.PIPELINE_PARAMS.get(pid, {}).get("note")
            if not main and not adv:
                await box.mount(Static(f"[{MUTED}]no config settings: the options above are "
                                       "all there is[/]", classes="hint"))
            else:
                await box.mount(Static(
                    f"[{MUTED}]amber = changed for the next runs (--set) · "
                    f"[{WARN}]→ yaml[/] = written to default.yaml before the run"
                    + (f" · {note}" if note else "") + "[/]", classes="hint"))
            for f in main:
                await box.mount(self._prow(f, pid))
            self._adv = {}
            for sec, fields in adv:
                n_changed = sum(1 for f in fields if f.path in self.app.overrides)
                c = Collapsible(title=f"Advanced · {sec}  ({len(fields)} settings"
                                      + (f", {n_changed} changed" if n_changed else "") + ")",
                                collapsed=True, id="adv-" + sec.replace(".", "--"))
                self._adv[c.id] = (fields, False)
                await box.mount(c)
            self._fit_params()
            self.refresh_param_state()
        except NoMatches:
            pass

    def _fit_params(self) -> None:
        """Every row is one line: the panel is as tall as its rows, at most ~1/3 of
        the screen (then it scrolls). Set in code: an auto-height card would size
        itself from the whole scrolled content otherwise."""
        box = self.query_one("#params", VerticalScroll)
        n = 0
        for w in box.children:
            if isinstance(w, Collapsible):
                fields, built = self._adv.get(w.id, ((), False))
                n += 1 + (len(fields) if not w.collapsed and built else 0)
            else:
                n += 1
        cap = max(8, int(self.app.size.height * 0.36))
        box.styles.height = max(1, min(n, cap))

    @on(Collapsible.Expanded)
    async def _adv_open(self, ev: Collapsible.Expanded) -> None:
        cid = ev.collapsible.id or ""
        fields, built = self._adv.get(cid, (None, True))
        if fields is None or built:
            self._fit_params()
            return
        self._adv[cid] = (fields, True)
        body = ev.collapsible.query_one(Collapsible.Contents)
        for f in fields:
            await body.mount(self._prow(f, self.current))
        self._fit_params()

    @on(Collapsible.Collapsed)
    def _adv_close(self, _ev) -> None:
        self._fit_params()

    def _prow(self, f: schema.Field, pid: str) -> Horizontal:
        v = self.app.value(f.path)
        wid = self._wid(f.path)
        self._pmap[wid] = f
        if f.kind == "bool":
            w = Checkbox("on" if v else "off", value=bool(v), id=wid, compact=True)
        elif f.kind == "choice":
            opts = [str(o) for o in f.options]
            if v is not None and str(v) not in opts:
                opts = [str(v)] + opts
            w = Select([(o, o) for o in opts], value=str(v) if v is not None else NO_SELECTION,
                       allow_blank=v is None or f.nullable, id=wid, compact=True)
        elif f.kind == "stages":
            chosen = list(v or [])
            w = Horizontal(*[Checkbox(st, value=st in chosen, id=f"rp-stage-{st}", compact=True)
                             for st in f.options], classes="stages-box")
        else:
            w = Input("" if v is None else str(v), id=wid, compact=True,
                      placeholder="today" if f.kind == "date" else
                      ("null = default" if f.nullable else ""))
        save = schema.needs_save(f.path, pid) and f.path != "sample_name"
        help_ = (f"[{WARN}]→ yaml[/] " if save else "") + (f.help or f.path)
        row = Horizontal(Label(f.label, classes="flabel"), w, Static(help_, classes="fhelp"),
                         classes="frow", id="prow-" + wid[3:])
        row.set_class(f.path in self.app.overrides, "changed")
        return row

    def _param_changed(self, f: schema.Field, value) -> None:
        self.app.set_override(f.path, value)
        try:
            self.query_one("#prow-" + self._wid(f.path)[3:]).set_class(
                f.path in self.app.overrides, "changed")
        except Exception:
            pass
        if f.path == "vision.backend":
            self.build_params()                 # its variant / advanced rows change
        if f.path in ("sample_name", "vision.backend", "results_date", "mufasa.enabled",
                      "simba.enabled", "stages") or f.path.startswith("vision.") and f.path.count(".") == 2:
            self.refresh_list()
        self.refresh_param_state()
        self.update_cmdline()

    def refresh_param_state(self) -> None:
        pid = self.current
        rel = {p: v for p, v in self.app.overrides.items()
               if schema.relevant(p, pid, self.app._backend())}
        save = self.app.pending_saves(pid)
        other = len(self.app.overrides) - len(rel)
        if rel:
            txt = (f"[{WARN}]● {len(rel)} changed[/] "
                   + (f"[{MUTED}]({len(save)} → yaml before the run)[/]" if save else
                      f"[{MUTED}](this run only)[/]"))
        else:
            txt = f"[{OK}]= saved config[/]"
        if other:
            txt += f"  [{MUTED}]+{other} changed in other pipelines[/]"
        self.query_one("#param-state", Static).update(txt)

    @on(Input.Changed)
    def _p_in(self, ev: Input.Changed) -> None:
        f = getattr(self, "_pmap", {}).get(ev.input.id or "")
        if f is None:
            return
        ev.stop()
        t = ev.value.strip()
        try:
            if not t and (f.nullable or f.kind == "date"):
                v = None
            else:
                v = schema.coerce(f.kind, t, f.lo, f.hi)
            ev.input.remove_class("-invalid")
        except ValueError:
            ev.input.add_class("-invalid")
            return
        if v != self.app.value(f.path):
            self._param_changed(f, v)

    @on(Select.Changed)
    def _opt_sel(self, ev: Select.Changed) -> None:
        f = getattr(self, "_pmap", {}).get(ev.select.id or "")
        if f is not None:
            v = None if ev.value is NO_SELECTION else ev.value
            if v != (None if self.app.value(f.path) is None else str(self.app.value(f.path))):
                self._param_changed(f, v)
            return
        if ev.select.id and ev.select.id.startswith("opt-"):
            k = ev.select.id[4:]
            self.values[self.current][k] = ev.value
            self.values[self.current]["_touched_" + k] = True
            self.update_cmdline()

    @on(Checkbox.Changed)
    def _opt_sw(self, ev: Checkbox.Changed) -> None:
        cid = ev.checkbox.id or ""
        if cid.startswith("rp-stage-"):
            order = list(schema.stage_names())
            chosen = [st for st in order if self.query_one(f"#rp-stage-{st}", Checkbox).value]
            if chosen:
                self._param_changed(schema.field_for("stages"), chosen)
            else:
                self.app.notify("full needs at least one stage", severity="warning")
            return
        f = getattr(self, "_pmap", {}).get(cid)
        if f is not None:
            ev.checkbox.label = "on" if ev.value else "off"
            if bool(ev.value) != bool(self.app.value(f.path)):
                self._param_changed(f, bool(ev.value))
            return
        if ev.checkbox.id and ev.checkbox.id.startswith("opt-"):
            k = ev.checkbox.id[4:]
            self.values[self.current][k] = ev.value
            self.values[self.current]["_touched_" + k] = True
            self.update_cmdline()

    def update_cmdline(self) -> None:
        p = BY_ID[self.current]
        args = p.build(self.values[self.current], self.app.run_context())
        args = args + self.app.override_args(self.current)
        flags = []
        save = self.app.pending_saves(self.current)
        if save:
            flags.append(f"[{WARN}]→ yaml: {len(save)} setting(s) saved to default.yaml first[/]")
        if p.camera(self.values[self.current]):
            flags.append(f"[{WARN}]camera handed over from the live view[/]")
        if p.robot(self.values[self.current]):
            flags.append(f"[{ERR}]robot moves[/]")
        self.query_one("#cmdline", Static).update(
            f"[{ACC}]$[/] spectra {' '.join(args)}" + ("   " + " · ".join(flags) if flags else ""))

    def selected(self) -> tuple[str, dict]:
        return self.current, self.values[self.current]

    @on(Button.Pressed, "#p-reset")
    def _p_reset(self, ev) -> None:
        ev.stop()
        for k in [k for k in self.app.overrides
                  if schema.relevant(k, self.current, self.app._backend())]:
            del self.app.overrides[k]
        self.build_params()
        self.refresh_list()
        self.update_cmdline()

    @on(Button.Pressed, "#p-save")
    def _p_save(self, ev) -> None:
        ev.stop()
        ch = {k: v for k, v in self.app.overrides.items()
              if schema.relevant(k, self.current, self.app._backend())}
        if not ch:
            self.app.notify("Nothing changed for this pipeline.")
            return
        config_io.save_changes(self.app, ch, title=f"Save as defaults · {BY_ID[self.current].title}")

    @on(Button.Pressed, "#preview")
    def _preview(self, ev) -> None:
        ev.stop()
        self.app.action_preview_poses()

    @on(Button.Pressed, "#run")
    def _run(self, ev) -> None:
        ev.stop()
        self.app.run_pipeline(self.current, self.values[self.current])
