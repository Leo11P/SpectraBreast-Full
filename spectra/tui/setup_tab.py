"""Tab 3 · Setup — the main parameters of configs/default.yaml, edited in
place (comments kept, see yaml_edit.py). Save shows the exact diff, checks
the whole config like every command does, backs the old file up to
configs/.backup/ and only then writes it."""
from __future__ import annotations

import difflib
import os
import shutil
import subprocess
import time
from pathlib import Path

import yaml
from rich.syntax import Syntax
from textual import on, work
from textual.app import ComposeResult
from textual.containers import Horizontal, Vertical, VerticalScroll
from textual.widgets import Button, Checkbox, Input, Label, Select, Static

# "no selection" of a Select: Select.NULL since Textual 0.86 (it was Select.BLANK;
# in Textual 8 Select.BLANK is Widget.BLANK = False, an illegal value)
NO_SELECTION = getattr(Select, "NULL", None) or Select.BLANK

from . import config_io, schema, yaml_edit
from .theme import ERR, MUTED, OK, WARN
from .widgets import Confirm, card

REPO = Path(__file__).resolve().parents[2]


def _wid(path: str) -> str:
    return "f-" + path.replace(".", "__").replace("[", "_").replace("]", "")


class SetupTab(Vertical):
    def compose(self) -> ComposeResult:
        with VerticalScroll(id="setup-scroll"):
            yield Static("", id="setup-summary", classes="hint")
            for group in ("Sample", "Pipeline", "Vision", "Registration", "Acquisition"):
                with card(Vertical(id=f"grp-{group}"), group):
                    pass
            with card(Vertical(id="layers"), "Acquisition layers (rings of poses)",
                      "tilt 0 = looking down · distance = camera ↔ sample centre"):
                yield Static("", classes="layer-head", id="layer-head")
                yield Vertical(id="layer-rows", classes="auto")
                with Horizontal(classes="row"):
                    yield Button("+ Add layer", id="layer-add", compact=True)
                    yield Static("", id="views-total")
        with Horizontal(id="setupbar"):
            yield Static("", id="setup-state")
            yield Button("✔ Check", id="s-check", compact=True,
                         tooltip="validates the edited config (nothing written)")
            yield Button("💾 Save…", id="s-save", variant="success", compact=True)
            yield Button("↺ Revert", id="s-revert", compact=True)
            yield Button("↻ Reload", id="s-reload", compact=True,
                         tooltip="read configs/default.yaml again")
            yield Button("✎ Edit YAML", id="s-edit", compact=True,
                         tooltip="open configs/default.yaml in $EDITOR (or the system text editor)")

    def on_mount(self) -> None:
        schema.resolve_options()
        self.mtime = 0.0
        self.load()
        self.set_interval(2.0, self._watch_file)

    # ------------------------------------------------------------- load
    def reload_keep(self) -> None:
        """The file was written (here or from the Run tab): read it again, keeping
        the edits of this tab that the file does not have yet."""
        keep = {p: v for p, v in getattr(self, "cur", {}).items() if v != self.orig.get(p)}
        rings = self.rings if getattr(self, "rings", None) != getattr(self, "rings_orig", None) \
            else None
        self.load(keep, rings)

    def load(self, keep: dict | None = None, rings: list | None = None) -> None:
        self.text = config_io.CFG.read_text(encoding="utf-8")
        self.mtime = config_io.CFG.stat().st_mtime
        self.data = yaml.safe_load(self.text) or {}
        self.orig: dict[str, object] = {}
        self.cur: dict[str, object] = {}
        self.bad: set[str] = set()
        for f in schema.FIELDS:
            self.orig[f.path] = self._get(f.path)
        self.rings_orig = [dict(l) for l in (self.data.get("acquisition") or {}).get("layers") or []]
        self.rings = [dict(l) for l in (rings if rings is not None else self.rings_orig)]
        self.cur = dict(self.orig)
        self.cur.update(keep or {})
        self.rebuild("all")

    def rebuild(self, what: str) -> None:
        """Rebuilds widgets after the old ones are really gone (remove is async:
        mounting the same ids before that raises DuplicateIds)."""
        fn = {"all": self._build, "backend": self._build_backend,
              "layers": self._build_layers}[what]

        async def safe():
            from textual.css.query import NoMatches
            try:
                await fn()
            except NoMatches:          # tab being torn down (app closing)
                pass
        self.run_worker(safe(), group="setup-build", exclusive=False)

    def _get(self, path):
        try:
            return yaml_edit.get_path(self.data, path)
        except KeyError:
            return None

    async def _build(self) -> None:
        self._building = True
        try:
            for group in ("Sample", "Pipeline", "Vision", "Registration", "Acquisition"):
                box = self.query_one(f"#grp-{group}", Vertical)
                await box.remove_children()
                for f in schema.FIELDS:
                    if f.group == group:
                        await box.mount(self._row(f))
                        if f.path == "vision.backend":
                            await box.mount(Vertical(id="backend-rows", classes="auto"))
            await self._build_backend()
            await self._build_layers()
        finally:
            self._building = False
        for p in self.cur:
            self._mark(p)
        self._refresh_state()

    def _row(self, f: schema.Field) -> Horizontal:
        v = self.cur.get(f.path)
        wid = _wid(f.path)
        if f.kind == "bool":
            w = Checkbox("on" if v else "off", value=bool(v), id=wid, compact=True)
        elif f.kind == "choice":
            opts = list(f.options)
            if v is not None and str(v) not in opts:
                opts = [str(v)] + opts
            w = Select([(o, o) for o in opts], value=str(v) if v is not None else NO_SELECTION,
                       allow_blank=v is None, id=wid, compact=True)
        elif f.kind == "stages":
            chosen = list(v or [])
            w = Horizontal(*[Checkbox(s, value=s in chosen, id=f"stage-{s}", compact=True)
                             for s in f.options], id="stages-box")
        else:
            w = Input("" if v is None else str(v), id=wid, compact=True,
                      placeholder="today" if f.kind == "date" else "")
        row = Horizontal(Label(f.label, classes="flabel"), w,
                         Static(f.help, classes="fhelp"), classes="frow", id="row-" + wid)
        return row

    async def _build_backend(self) -> None:
        box = self.query_one("#backend-rows", Vertical)
        await box.remove_children()
        b = str(self.cur.get("vision.backend") or "")
        for f in schema.backend_fields(b):
            if f.path not in self.orig:
                v = self._get(f.path)
                if v is None:           # no section in default.yaml: the code's default
                    v = self.app.saved_values().get(f.path)
                self.orig[f.path] = v
                self.cur.setdefault(f.path, self.orig[f.path])
            f.label = f"  ↳ {b} {f.label}"
            await box.mount(self._row(f))
        self._backend_fields = {f.path: f for f in schema.backend_fields(b)}

    async def _build_layers(self) -> None:
        head = self.query_one("#layer-head", Static)
        head.update("".join(f"{lbl:<12}" if k != "name" else f"{lbl:<17}"
                            for k, lbl, *_ in schema.LAYER_KEYS))
        rows = self.query_one("#layer-rows", Vertical)
        await rows.remove_children()
        for i, lay in enumerate(self.rings):
            ws = []
            for k, lbl, kind, lo, hi in schema.LAYER_KEYS:
                v = lay.get(k)
                if kind == "bool":
                    ws.append(Checkbox("", value=bool(v), id=f"ly-{i}-{k}", compact=True))
                else:
                    ws.append(Input("" if v is None else str(v), id=f"ly-{i}-{k}", compact=True,
                                    classes="lname" if k == "name" else ""))
            ws.append(Button("✕", id=f"ly-{i}-del", compact=True, tooltip="remove this layer"))
            await rows.mount(Horizontal(*ws, classes="layer"))
        self._views()

    def _views(self) -> None:
        n = sum(int(l.get("n_poses") or 0) for l in self.rings)
        self.query_one("#views-total", Static).update(
            f"   total [b]{n}[/b] views in {len(self.rings)} layers")

    # ---------------------------------------------------------- changes
    def _all_fields(self) -> dict:
        d = {f.path: f for f in schema.FIELDS}
        d.update(getattr(self, "_backend_fields", {}))
        return d

    def changes(self) -> dict:
        out = {p: v for p, v in self.cur.items()
               if p in self._all_fields() and v != self.orig.get(p)}
        if self.rings != self.rings_orig:
            out["acquisition.layers"] = self.rings
        return out

    def _mark(self, path: str) -> None:
        try:
            row = self.query_one("#row-" + _wid(path))
        except Exception:
            return
        row.set_class(self.cur.get(path) != self.orig.get(path), "changed")

    def _refresh_state(self) -> None:
        ch = self.changes()
        st = self.query_one("#setup-state", Static)
        if self.bad:
            st.update(f"[{ERR}]✘ invalid: {', '.join(sorted(self.bad))}[/]")
        elif ch:
            st.update(f"[{WARN}]● {len(ch)} unsaved change(s):[/] "
                      + ", ".join(p.split('.')[-1] for p in ch))
        else:
            st.update(f"[{OK}]✔ in sync with configs/default.yaml[/]  "
                      f"[{MUTED}]{time.strftime('%H:%M:%S', time.localtime(self.mtime))}[/]")
        model = self._model_tag()
        mu = ("simba" if self.cur.get("simba.enabled") else
              "Mufasa" if self.cur.get("mufasa.enabled") else "this PC")
        self.query_one("#setup-summary", Static).update(
            f"sample [b]{self.cur.get('sample_name')}[/b] · model [b]{model}[/b] · vision on "
            f"[b]{mu}[/b] · full = [b]{' → '.join(self.cur.get('stages') or []) or '-'}[/b]   "
            f"[{MUTED}]edits stay here until 💾 Save[/]")
        try:
            self.app.config_changed_preview(self.cur, bool(ch))
        except Exception:
            pass

    def _model_tag(self) -> str:
        b = str(self.cur.get("vision.backend") or "?")
        parts = [b]
        for p in getattr(self, "_backend_fields", {}):
            v = self.cur.get(p)
            if v not in (None, "none"):
                parts.append(str(v))
        return "-".join(parts)

    def _set(self, path: str, value) -> None:
        self.cur[path] = value
        self._mark(path)
        if path == "vision.backend":
            self.rebuild("backend")
        self._refresh_state()

    @on(Input.Changed)
    def _in(self, ev: Input.Changed) -> None:
        wid = ev.input.id or ""
        if wid.startswith("ly-"):
            _, i, k = wid.split("-", 2)
            kind, lo, hi = next((kd, a, b) for kk, _, kd, a, b in schema.LAYER_KEYS if kk == k)
            try:
                self.rings[int(i)][k] = schema.coerce(kind, ev.value, lo, hi)
                self.bad.discard(f"layer {int(i) + 1} {k}")
                ev.input.remove_class("-invalid")
            except (ValueError, IndexError):
                self.bad.add(f"layer {int(i) + 1} {k}")
                ev.input.add_class("-invalid")
            self._views()
            self._refresh_state()
            return
        f = next((f for p, f in self._all_fields().items() if _wid(p) == wid), None)
        if f is None:
            return
        try:
            v = schema.coerce(f.kind, ev.value, f.lo, f.hi)
            self.bad.discard(f.label.strip())
            ev.input.remove_class("-invalid")
        except ValueError:
            self.bad.add(f.label.strip())
            ev.input.add_class("-invalid")
            self._refresh_state()
            return
        self._set(f.path, v)

    @on(Select.Changed)
    def _sel(self, ev: Select.Changed) -> None:
        f = next((f for p, f in self._all_fields().items() if _wid(p) == ev.select.id), None)
        if f is None or ev.value is NO_SELECTION:
            return
        if self.cur.get(f.path) != ev.value:
            self._set(f.path, ev.value)

    @on(Checkbox.Changed)
    def _cb(self, ev: Checkbox.Changed) -> None:
        wid = ev.checkbox.id or ""
        if wid.startswith("ly-"):
            _, i, k = wid.split("-", 2)
            self.rings[int(i)][k] = bool(ev.value)
            self._refresh_state()
            return
        if not wid.startswith("stage-"):
            f = next((f for p, f in self._all_fields().items() if _wid(p) == wid), None)
            if f is not None:
                ev.checkbox.label = "on" if ev.value else "off"
                if self.cur.get(f.path) != bool(ev.value):
                    self._set(f.path, bool(ev.value))
            return
        order = list(schema.stage_names())
        chosen = [s for s in order if self.query_one(f"#stage-{s}", Checkbox).value]
        self._set("stages", chosen)
        if not chosen:
            self.bad.add("stages (at least one)")
        else:
            self.bad.discard("stages (at least one)")
        self._refresh_state()

    # ---------------------------------------------------------- buttons
    @on(Button.Pressed)
    def _btn(self, ev: Button.Pressed) -> None:
        bid = ev.button.id or ""
        if bid.startswith("ly-") and bid.endswith("-del"):
            ev.stop()
            i = int(bid.split("-")[1])
            if len(self.rings) <= 1:
                self.app.notify("Keep at least one layer.", severity="warning")
                return
            del self.rings[i]
            self.bad = {b for b in self.bad if not b.startswith("layer")}
            self.rebuild("layers")
            self._refresh_state()
        elif bid == "layer-add":
            ev.stop()
            base = dict(self.rings[-1]) if self.rings else {
                "name": "layer", "distance_mm": 180, "tilt_deg": 30, "n_poses": 8,
                "azimuth_span_deg": 360, "azimuth_start_deg": 0, "roll_deg": 0, "depth": False}
            base["name"] = f"layer_{len(self.rings) + 1}"
            self.rings.append(base)
            self.rebuild("layers")
            self._refresh_state()
        elif bid == "s-check":
            ev.stop()
            ok, msg = self.validate()
            self.app.notify(msg, severity="information" if ok else "error",
                            title="config check", timeout=8)
        elif bid == "s-save":
            ev.stop()
            self.save()
        elif bid == "s-revert":
            ev.stop()
            self.load()
            self.app.notify("edits reverted")
        elif bid == "s-reload":
            ev.stop()
            if self.changes():
                self.app.confirm("Discard the unsaved edits and read the file again?",
                                 self.load, yes="Discard + reload")
            else:
                self.load()
        elif bid == "s-edit":
            ev.stop()
            self.edit_external()

    # ------------------------------------------------------- save flow
    def new_text(self) -> str:
        return yaml_edit.apply(self.text, self.changes())

    def validate(self, text: str | None = None) -> tuple[bool, str]:
        if self.bad:
            return False, "fix the fields in red first: " + ", ".join(sorted(self.bad))
        try:
            text = text if text is not None else self.new_text()
            from ..config import UnifiedConfig
            data = yaml.safe_load(text)
            cfg = UnifiedConfig.model_validate(data)
            n = sum(int(l.get("n_poses", 0)) for l in (data.get("acquisition") or {}).get("layers") or [])
            return True, (f"config OK — sample {cfg.sample_name}, stages "
                          f"{' → '.join(cfg.stages)}, {n} views")
        except Exception as e:
            msg = str(e).strip().splitlines()
            return False, " ".join(msg[:6])[:600]

    def save(self) -> None:
        ch = self.changes()
        if not ch:
            self.app.notify("Nothing to save.")
            return
        if self.bad:
            self.app.notify("fix the fields in red first: " + ", ".join(sorted(self.bad)),
                            severity="error", timeout=8)
            return
        if config_io.CFG.stat().st_mtime != self.mtime:
            self.app.notify("configs/default.yaml changed on disk meanwhile: Reload first "
                            "(your edits would overwrite it).", severity="error", timeout=10)
            return
        config_io.save_changes(self.app, ch, None, title="Save the config")

    def _watch_file(self) -> None:
        try:
            m = config_io.CFG.stat().st_mtime
        except OSError:
            return
        if m == self.mtime:
            return
        if self.changes():
            self.query_one("#setup-state", Static).update(
                f"[{ERR}]⚠ default.yaml changed on disk — Reload (your edits are not saved)[/]")
            return
        self.app.notify("configs/default.yaml changed on disk: reloaded")
        self.app.config_saved()          # reloads this tab too

    def edit_external(self) -> None:
        editor = os.environ.get("VISUAL") or os.environ.get("EDITOR")
        if editor:
            with self.app.suspend():
                subprocess.run([*editor.split(), str(config_io.CFG)])
            self._watch_file()
        else:
            from ..oscompat import open_path, text_editor_name
            open_path(config_io.CFG, text_editor=True)
            self.app.notify(f"opened in {text_editor_name()}; this tab reloads by itself when "
                            "you save there")
