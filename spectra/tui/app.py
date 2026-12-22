"""SpectraBreast cell TUI:  `uv run spectra tui`.

The TUI and the Rerun window are the only two things open while the robot
works. The TUI owns three background processes (spectra/tui/procs.py):

  robot agent   `python -m spectra.hw agent` — live robot status + commands
  live viewer   `python -m spectra.live_viewer --control` — Rerun: robot (URDF)
                and live camera, always; the camera is handed over to the
                command that needs it and taken back when it ends
  the command   one pipeline / test at a time (`python -m spectra ...`)

Tabs: 1 Run · 2 Robot · 3 Setup · 4 Tests · 5 Logs · 6 Guide (keys 1-6 or
F1-F6). The status bar (robot, camera, Rerun, compute, running command) and the
red STOP stay on top of every tab.
"""
from __future__ import annotations

import asyncio
import os
import subprocess
import sys
import time
from pathlib import Path

import yaml
from rich.text import Text
from ..oscompat import child_env, open_path
from textual import on, work
from textual.app import App, ComposeResult
from textual.binding import Binding
from textual.containers import Horizontal, Vertical
from textual.widgets import (Button, Footer, Input, MarkdownViewer, RichLog, Select, Static,
                             TabbedContent, TabPane)

import copy
import json

from . import config_io, schema, theme
from .procs import REPO, CommandRunner, GamepadAgent, RobotAgent, ViewerAgent, _env
from .robot_tab import RobotTab
from .run_tab import BY_ID, RunTab
from .setup_tab import SetupTab
from .tests_tab import TestsTab
from .theme import ACC, ERR, MUTED, OK, WARN
from .rerun_console import RerunConsole
from .widgets import Confirm, ProgressCard, text_from_ansi

GUIDE = REPO / "docs" / "CELL_GUIDE.md"
TABS = ("run", "robot", "setup", "tests", "logs", "guide")
LOG_SOURCES = (("everything", "all"), ("command", "cmd"), ("robot agent", "robot"),
               ("live viewer", "viewer"), ("TUI", "tui"))


def _load_raw() -> dict:
    try:
        return yaml.safe_load(config_io.CFG.read_text(encoding="utf-8")) or {}
    except Exception:
        return {}


class SpectraTUI(App):
    TITLE = "SpectraBreast"
    CSS = theme.CSS
    BINDINGS = [
        *[Binding(str(i + 1), f"tab('{t}')", t.capitalize(), show=False) for i, t in enumerate(TABS)],
        *[Binding(f"f{i + 1}", f"tab('{t}')", t.capitalize(), show=False) for i, t in enumerate(TABS)],
        Binding("escape", "unfocus", "Leave field", show=False),
        Binding("h", "hwcheck", "HW check"),
        Binding("o", "open_results", "Results→Rerun"),
        Binding("p", "preview_poses", "Preview poses"),
        Binding("v", "viewer", "Viewer"),
        Binding("ctrl+l", "live_camera", "Live cam"),
        Binding("x", "stop_cmd", "Stop cmd"),
        Binding("ctrl+s", "snapshot", "Snapshot"),
        Binding("ctrl+w", "webui", "Robot web UI", show=False),
        Binding("q", "quit_safe", "Quit"),
    ]

    def __init__(self, start_agents: bool = True):
        super().__init__()
        self.start_agents = start_agents
        self.raw = _load_raw()
        self.runner = CommandRunner()
        self.robot = RobotAgent(self._agent_text, self._robot_status, self._robot_event)
        self.viewer = ViewerAgent(self._agent_text, self._viewer_stats)
        self.gamepad = GamepadAgent(self._agent_text, self._gamepad_event)
        # every console line also goes to the Rerun window (/console/<source>)
        self.rr_console = RerunConsole(enabled=start_agents)
        # Run-tab parameters changed for the next runs only (dotted path -> value),
        # shared by every pipeline; passed as --set, or saved first when needed
        self.overrides: dict[str, object] = {}
        self._saved_vals: tuple | None = None
        # the default sample of this session: its date-time signature (not the
        # last sample of default.yaml). An acquisition with it asks once first.
        self.default_sample = time.strftime("%Y%m%d_%H%M")
        self._sample_ok: set[str] = set()          # default names the user chose to keep
        self.set_override("sample_name", self.default_sample)
        self.ping = {"robot": ("off", "…", ""), "camera": ("off", "…", ""),
                     "mufasa": ("off", "", 0.0), "simba": ("off", "", 0.0, "", "")}
        self._starting = False
        self._cmd_owns_robot = False
        #: the running command is the probe tip calibration in jog mode: it only
        #: reads the poses, the controller / jog pad move the arm (□ saves a pose)
        self._cmd_pad_jog = False
        self._cmd_has_camera = False
        self._stale: set[str] = set()
        self._history: list[tuple[str, Text]] = []
        self._cfg_dirty = False
        self._hf_info = None

    # ================================================================ UI
    def compose(self) -> ComposeResult:
        with Vertical(id="topbar"):
            with Horizontal(id="bar1"):
                yield Static("◆ SpectraBreast", id="brand")
                yield Static("", id="p-robot", classes="pill off")
                yield Static("", id="p-camera", classes="pill off")
                yield Static("", id="p-viewer", classes="pill off")
                yield Static("", id="p-compute", classes="pill off")
                yield Static("", id="p-simba", classes="pill off")
                yield Static("", id="barfill")
                yield Button("⇅ NetSet", id="netset", compact=True,
                             tooltip="network setup: runs spectra/scripts/net_up (.sh / .ps1) with "
                                     "administrator rights — puts this PC on the robot and "
                                     "camera subnets")
                yield Button("■ STOP ROBOT", id="rstop", variant="error", compact=True,
                             tooltip="stops any motion now and Ctrl-C's the running command")
        with TabbedContent(id="tabs", initial="run"):
            with TabPane("1 Run", id="run"):
                yield RunTab()
            with TabPane("2 Robot", id="robot"):
                yield RobotTab()
            with TabPane("3 Setup", id="setup"):
                yield SetupTab()
            with TabPane("4 Tests", id="tests"):
                yield TestsTab()
            with TabPane("5 Logs", id="logs"):
                with Horizontal(id="logbar"):
                    yield Select(list(LOG_SOURCES), value="all", allow_blank=False,
                                 id="log-src", compact=True)
                    yield Input(placeholder="filter…", id="log-filter", compact=True)
                    yield Button("Save", id="log-save", compact=True,
                                 tooltip="writes the log to DATA/logs/")
                    yield Button("⧉ Copy", id="log-copy", compact=True,
                                 tooltip="copies the lines shown (source + filter) to the "
                                         "clipboard · or select with the mouse, then ctrl+c")
                    yield Button("Clear", id="log-clear", compact=True)
                    yield Static(f"[{MUTED}]the line at the bottom answers a prompt of the "
                                 "running command · Esc leaves it[/]")
                yield RichLog(id="log", wrap=True, markup=False, highlight=False, max_lines=20000)
                yield Input(placeholder="› send a line to the running command (Enter = empty line)",
                            id="stdin")
            with TabPane("6 Guide", id="guide"):
                yield MarkdownViewer("# loading…", id="guideview", show_table_of_contents=True)
        yield Footer()

    def on_mount(self) -> None:
        self.register_theme(theme.SPECTRA_THEME)
        self.theme = "spectra"
        self.query_one("#rstop", Button).can_focus = False
        self.query_one("#netset", Button).can_focus = False
        self.log_line(f"SpectraBreast TUI — commands run from {REPO}", MUTED, "tui")
        self.rr_console.start()
        if self.start_agents:
            self.robot.start()
            self.viewer.start()
            self.gamepad.start()
            self.log_line("robot agent + live viewer started (they reconnect by themselves)",
                          MUTED, "tui")
        self.set_interval(1.0, self._safe(self._poll))
        self.set_interval(1.0, self._safe(self._tick))
        self.set_interval(5.0, self._safe(self._refresh_readiness))
        self.call_later(self._poll)
        self.call_later(self._tick)
        self.query_one("#pipes").focus()
        self.call_after_refresh(self._flush_stale)

    def _flush_stale(self) -> None:
        """Lines logged before the first layout (no width yet)."""
        if "activity" in self._stale:
            self._stale.discard("activity")
            self._rerender_activity()

    async def on_unmount(self) -> None:
        self.rr_console.stop()
        if self.runner.busy:
            self.runner.interrupt()
        for a in (self.gamepad, self.robot, self.viewer):
            try:
                await a.stop(wait=2.0)
            except Exception:
                pass

    # ============================================================ tabs
    def action_tab(self, tab: str) -> None:
        self.query_one("#tabs", TabbedContent).active = tab
        # Robot: nothing focused on purpose. Arming the jog keys must be a
        # deliberate click / Tab into the pad (its banner turns amber).
        if tab == "robot":
            self.set_focus(None)
            return
        focus = {"run": "#pipes", "tests": "#tests-table"}.get(tab)
        if focus:
            try:
                self.query_one(focus).focus()
            except Exception:
                pass

    def action_unfocus(self) -> None:
        if isinstance(self.focused, Input):
            self.set_focus(None)

    @on(TabbedContent.TabActivated, "#tabs")
    def _tab(self, ev: TabbedContent.TabActivated) -> None:
        if ev.pane.id == "guide":
            self.refresh_guide()
        stale = {"run": "activity", "logs": "log"}.get(ev.pane.id)
        if stale in self._stale:
            self._stale.discard(stale)
            # after the layout pass, so the log knows its width
            self.call_after_refresh(self._rerender_activity if stale == "activity"
                                    else self._rerender_log)

    # ============================================================ log
    def log_line(self, text: str, style: str | None = None, source: str = "tui") -> None:
        self._emit(Text(text, style=style or ""), source)

    def _emit(self, t: Text, source: str) -> None:
        self._history.append((source, t))
        self.rr_console.push(source, t.plain, " ".join(
            [str(t.style or "")] + [str(sp.style) for sp in t.spans[:6]]))
        if len(self._history) > 30000:
            del self._history[:5000]
        # A RichLog on a hidden tab has no width and would wrap at ~20 columns:
        # skip it and rebuild it from the history when its tab is shown.
        try:
            log = self.query_one("#log", RichLog)
            accepts = self._log_accepts(source, t)
        except Exception:                      # app closing: the history keeps the line
            return
        if accepts:
            if log.is_on_screen:
                log.write(t)
            else:
                self._stale.add("log")
        if source in ("cmd", "tui"):
            try:
                act = self.query_one("#activity", RichLog)
            except Exception:
                return
            if act.is_on_screen:
                act.write(t)
            else:
                self._stale.add("activity")

    def _rerender_activity(self) -> None:
        act = self.query_one("#activity", RichLog)
        act.clear()
        for src, t in [h for h in self._history if h[0] in ("cmd", "tui")][-400:]:
            act.write(t)

    def _log_accepts(self, source: str, t: Text) -> bool:
        src = self.query_one("#log-src", Select).value
        flt = self.query_one("#log-filter", Input).value.strip().lower()
        return (src in ("all", source)) and (not flt or flt in t.plain.lower())

    def _rerender_log(self) -> None:
        self._stale.discard("log")
        log = self.query_one("#log", RichLog)
        log.clear()
        for src, t in self._history[-5000:]:
            if self._log_accepts(src, t):
                log.write(t)

    @on(Select.Changed, "#log-src")
    def _logsrc(self, _ev) -> None:
        self._rerender_log()

    @on(Input.Changed, "#log-filter")
    def _logflt(self, _ev) -> None:
        self._rerender_log()

    def _agent_text(self, source: str, line: str) -> None:
        if line.startswith("[调试]") or not line.strip():
            return                                  # Fairino SDK debug chatter
        if line.startswith(f"[{source}] "):
            line = line[len(source) + 3:]
        style = WARN if ("WARN" in line or "retrying" in line) else MUTED
        if "Traceback" in line or "Error" in line:
            style = ERR
        self._emit(Text(f"[{source}] {line}", style=style), source)

    # ====================================================== status bar
    def _safe(self, fn):
        """Timer callbacks can fire while the app is closing or while widgets are
        being rebuilt: a missing widget then just means "skip this tick"."""
        from textual.css.query import NoMatches

        async def run():
            try:
                r = fn()
                if asyncio.iscoroutine(r):
                    await r
            except NoMatches:
                pass
        return run

    async def _poll(self) -> None:
        """Network path + device answer, every second (cheap: sockets in a thread)."""
        from .. import hw
        try:
            acq = self.raw.get("acquisition") or {}

            def probe():
                rip, cip = hw.device_ips(acq)
                return (rip, *hw.ping_robot(rip)), (cip, *hw.ping_camera(cip))
            (rip, rl, rm), (cip, cl, cm) = await asyncio.to_thread(probe)
            lvl = {"green": "ok", "yellow": "warn", "red": "err"}
            self.ping["robot"] = (lvl[rl], rm, rip)
            self.ping["camera"] = (lvl[cl], cm, cip)
        except Exception as e:
            self.ping["robot"] = ("err", f"check failed: {e}", "")
        mu = self.raw.get("mufasa") or {}
        if (self.start_agents and mu.get("enabled")
                and time.time() - self.ping["mufasa"][2] > 30):
            self.ping["mufasa"] = (self.ping["mufasa"][0], self.ping["mufasa"][1], time.time())
            self.run_worker(self._probe_mufasa(mu), group="mufasa")
        sb = self.raw.get("simba") or {}
        if (sb and sb.get("enabled", True) and self.start_agents
                and time.time() - self.ping["simba"][2] > 10):
            p = self.ping["simba"]
            self.ping["simba"] = (p[0], p[1], time.time(), p[3], p[4])
            self.run_worker(self._probe_simba(sb), group="simba")
        self._render_pills()

    async def _probe_simba(self, sb: dict) -> None:
        from .. import simba
        r = await asyncio.to_thread(simba.probe, sb)
        self.ping["simba"] = (r.level, r.msg, time.time(), r.via, r.host)
        self._render_pills()

    async def _probe_mufasa(self, mu: dict) -> None:
        import socket

        def p():
            try:
                with socket.create_connection((mu.get("host"), int(mu.get("port") or 22)), 2.5):
                    return "ok", "reachable"
            except OSError:
                return "err", "unreachable (Polimi LAN / VPN?)"
        lvl, msg = await asyncio.to_thread(p)
        key = mu.get("ssh_key_path")
        if lvl == "ok" and key and not Path(os.path.expanduser(str(key))).exists():
            lvl, msg = "warn", "ssh key missing on this PC"
        self.ping["mufasa"] = (lvl, msg, time.time())
        self._render_pills()

    def _pill(self, wid: str, level: str, text: str, tip: str = "") -> None:
        try:
            w = self.query_one(wid, Static)
        except Exception:                 # app closing / modal on top: next poll redraws
            return
        for c in ("ok", "warn", "err", "off"):
            w.set_class(c == level, c)
        w.update(text)
        w.tooltip = tip or None

    def _render_pills(self) -> None:
        # ---- robot
        st = self.robot.status if self.robot.connected else None
        lvl, msg, ip = self.ping["robot"]
        if st:
            err = st.get("error") or [0, 0]
            alarm = st.get("estop") or st.get("collision") or any(err)
            sp = st.get("speed")
            parts = ["ENABLED" if st.get("enabled") else "disabled",
                     str(st.get("mode", "?")).upper()]
            if isinstance(sp, (int, float)):
                parts.append(f"{sp:g}%")
            if st.get("drag"):
                parts.append("DRAG")
            if st.get("state") == "running":
                parts.append("moving")
            if alarm:
                parts.append("E-STOP" if st.get("estop") else
                             "COLLISION" if st.get("collision") else f"err {err[0]}/{err[1]}")
            level = "err" if alarm else ("ok" if st.get("enabled") else "warn")
            self._pill("#p-robot", level, f"{theme.dot(level)} ROBOT " + " · ".join(parts),
                       f"robot {ip}: connected (agent rtt {st.get('rtt_ms', '?')} ms)")
        else:
            short = {"ok": "answers, agent connecting…", "warn": "no answer",
                     "err": "no network"}.get(lvl, "…")
            self._pill("#p-robot", lvl if lvl != "ok" else "warn",
                       f"{theme.dot(lvl if lvl != 'ok' else 'warn')} ROBOT {short}",
                       f"robot {ip}: {msg} · agent: {self.robot.status.get('msg', '')}")
        # ---- camera
        vs = self.viewer.stats if self.viewer.alive and time.time() - self.viewer.t_stats < 3 else {}
        clvl, cmsg, cip = self.ping["camera"]
        cam = vs.get("camera")
        if cam == "streaming":
            fps = vs.get("cam_fps", 0)
            lv = "ok" if fps >= 5 else "warn"
            ar = f" · {vs['aruco_n']} ArUco" if vs.get("aruco_n") else ""
            self._pill("#p-camera", lv, f"{theme.dot(lv)} CAMERA {fps:g} fps{ar}",
                       f"camera {cip} streaming in the live viewer, frame age "
                       f"{vs.get('cam_age_s')} s")
        elif self._cmd_has_camera:
            self._pill("#p-camera", "warn", f"{theme.dot('warn')} CAMERA ⇄ used by the command",
                       "the live view gave the camera to the running command")
        elif not self.viewer.live_camera and clvl == "ok":
            self._pill("#p-camera", "ok", f"{theme.dot('ok')} CAMERA free",
                       f"camera {cip} answers; not held by the TUI · ctrl+l shows it live in Rerun")
        else:
            short = {"ok": "answers (not streaming)", "warn": "no answer",
                     "err": "no network"}.get(clvl, "…")
            self._pill("#p-camera", clvl if clvl != "ok" else "warn",
                       f"{theme.dot(clvl if clvl != 'ok' else 'warn')} CAMERA {short}",
                       f"camera {cip}: {cmsg} · viewer: {vs.get('camera_msg', '')}")
        # ---- viewer
        if self.viewer.alive and vs:
            self._pill("#p-viewer", "ok", f"{theme.dot('ok')} RERUN",
                       f"live viewer up: robot {vs.get('robot')} {vs.get('robot_hz')} Hz, camera "
                       f"{vs.get('camera')} · v restarts it")
        elif self.viewer.enabled and self.start_agents:
            self._pill("#p-viewer", "warn", f"{theme.dot('warn')} RERUN starting…",
                       f"restarts: {self.viewer.restarts}, last exit {self.viewer.last_exit}")
        else:
            self._pill("#p-viewer", "off", f"{theme.dot('off')} RERUN off", "v starts it")
        # ---- compute
        mu = self.raw.get("mufasa") or {}
        if (self.raw.get("simba") or {}).get("enabled"):
            self._pill("#p-compute", "ok", "⚙ compute: simba",
                       "vision/registration run on simba (simba.enabled: true)")
        elif mu.get("enabled"):
            ml, mm, _ = self.ping["mufasa"]
            short = {"ok": "", "warn": "ssh key?", "err": "unreachable"}.get(ml, "…")
            self._pill("#p-compute", ml, f"{theme.dot(ml)} MUFASA {short}".rstrip(),
                       f"vision/registration on "
                       f"Mufasa {mu.get('host')}: {mm or 'checking…'}")
        else:
            self._pill("#p-compute", "off", f"{theme.dot('off')} compute: this PC",
                       "vision/registration run on this PC (simba / mufasa.enabled: false)")
        # ---- simba (GPU workstation)
        sb = self.raw.get("simba")
        show = bool(sb) and sb.get("enabled", True)
        try:
            self.query_one("#p-simba", Static).display = show
        except Exception:
            return
        if show:
            sl, sm, _, via, host = self.ping["simba"]
            short = {"lan": "LAN", "mdns": "mDNS", "dns": "DNS", "tailscale": "tailscale"}.get(
                via, "unreachable" if sl == "err" else "…")
            self._pill("#p-simba", sl, f"{theme.dot(sl)} SIMBA {short}",
                       f"GPU workstation: {sm or 'checking…'} · ssh simba")

    def _tick(self) -> None:
        bar = self.query_one("#barfill", Static)   # the running command, in the top bar
        if self.runner.busy or self._starting:
            s = int(time.time() - (self.runner.t0 or time.time()))
            pg = self.query_one(ProgressCard)
            txt = Text.from_markup(pg.status_text or "").plain if pg.status_text else ""
            bar.update(f"▶ {self.runner.title or 'starting…'}  {s // 60}:{s % 60:02d}"
                       + (f"  · {txt[:60]}" if txt else "") + "  · x = stop")
            bar.add_class("busy")
            pg.tick()
        else:
            bar.remove_class("busy")
            bar.update(f"[{WARN}]● Setup has unsaved edits[/]" if self._cfg_dirty else "")

    # ============================================== config / readiness
    def compute_where(self) -> str:
        if (self.raw.get("simba") or {}).get("enabled"):
            return "simba"
        return "Mufasa" if (self.raw.get("mufasa") or {}).get("enabled") else "this PC"

    # ------------------------------------------------ run overrides
    def saved_values(self) -> dict:
        """Flat values of the SAVED config (code defaults included), cached."""
        if self._saved_vals is None or self._saved_vals[0] is not self.raw:
            self._saved_vals = (self.raw, config_io.saved_values(self.raw))
        return self._saved_vals[1]

    def value(self, path: str):
        """The value the next run uses: the override, else the saved one."""
        return self.overrides[path] if path in self.overrides else self.saved_values().get(path)

    def set_override(self, path: str, value) -> None:
        if value == self.saved_values().get(path):
            self.overrides.pop(path, None)
        else:
            self.overrides[path] = value

    def prune_overrides(self) -> None:
        sv = self.saved_values()
        for k in [k for k, v in self.overrides.items() if sv.get(k) == v]:
            del self.overrides[k]

    def effective_raw(self) -> dict:
        """The saved YAML with the run overrides applied."""
        if not self.overrides:
            return self.raw
        eff = copy.deepcopy(self.raw)
        for path, v in self.overrides.items():
            d = eff
            *parents, last = path.split(".")
            for k in parents:
                if not isinstance(d.get(k), dict):
                    d[k] = {}
                d = d[k]
            d[last] = v
        return eff

    def _backend(self) -> str:
        return str(self.value("vision.backend") or "")

    def override_args(self, pid: str) -> list[str]:
        """--set arguments for the run-only overrides that concern ``pid``."""
        out = []
        for path, v in sorted(self.overrides.items()):
            if path == "sample_name" or not schema.relevant(path, pid, self._backend()):
                continue
            if schema.needs_save(path, pid):
                continue
            out += ["--set", f"{path}={json.dumps(v)}"]
        return out

    def pending_saves(self, pid: str) -> dict:
        """Overrides that ``pid`` only sees once written to default.yaml."""
        return {p: v for p, v in self.overrides.items()
                if p != "sample_name" and schema.relevant(p, pid, self._backend())
                and schema.needs_save(p, pid)}

    def run_context(self) -> dict:
        raw = self.effective_raw()
        acq = raw.get("acquisition") or {}
        key = (id(self.raw), json.dumps(self.overrides, sort_keys=True, default=str))
        model = self._model_cache if getattr(self, "_model_key", None) == key else None
        if model is None:
            try:
                from ..vision.backends.registry import model_tag
                from ..config import UnifiedConfig
                model = model_tag(UnifiedConfig.model_validate(raw).vision)
            except Exception:
                model = str((raw.get("vision") or {}).get("backend") or "?")
            self._model_cache, self._model_key = model, key
        return {"sample": str(raw.get("sample_name") or ""),
                "views": sum(int(l.get("n_poses", 0)) for l in acq.get("layers") or []),
                "vel": (acq.get("robot") or {}).get("vel"),
                # remote compute (simba or Mufasa): no live viewer streaming, etc.
                "mufasa": bool((raw.get("mufasa") or {}).get("enabled")
                               or (raw.get("simba") or {}).get("enabled")),
                "target": ("simba" if (raw.get("simba") or {}).get("enabled") else
                           "Mufasa" if (raw.get("mufasa") or {}).get("enabled") else None),
                "vision_rerun": bool(((raw.get("vision") or {}).get("rerun") or {}).get("enabled")),
                "stages": list(raw.get("stages") or []), "model": model,
                "date": raw.get("results_date")}

    def option_defaults(self, pid: str) -> dict:
        if pid == "registration":
            return {"mode": str((self.raw.get("registration") or {}).get("mode") or "sweep")}
        return {}

    def readiness(self, pid: str) -> list[str]:
        from .run_tab import chip
        from .. import results
        ctx = self.run_context()
        data = REPO / str(self.raw.get("data_root") or "DATA")
        res = REPO / str(self.raw.get("results_root") or "RESULTS")
        out = []
        rl = "ok" if self.robot.connected else self.ping["robot"][0]
        cl = ("ok" if self.viewer.stats.get("camera") in ("streaming", "paused")
              else self.ping["camera"][0])
        if rl == "ok" and not self.robot.connected:
            rl = "warn"
        n_img = results.sample_images(data, ctx["sample"])
        if pid in ("acquire", "calibrate") or (pid == "full" and "acquisition" in ctx["stages"]):
            out += [chip(rl, "robot"), chip(cl if cl != "ok" or True else "ok", "camera")]
        if pid == "acquire":
            out.append(chip("ok" if self._calibrated() else "err", "calibration"))
            if n_img:
                out.append(chip("warn", f"{n_img} imgs exist"))
        if pid in ("vision", "space", "full") and not (pid == "full" and "acquisition" in ctx["stages"]):
            out.append(chip("ok" if n_img >= 2 else "err", f"{n_img} images"))
        if pid in ("vision", "registration", "validate", "full"):
            if ctx.get("target") == "simba":
                sl = self.ping["simba"][0]
                out.append(chip(sl if sl != "off" else "warn", "simba"))
            elif ctx["mufasa"]:
                ml = self.ping["mufasa"][0]
                out.append(chip(ml if ml != "off" else "warn", "Mufasa"))
            else:
                out.append(chip("warn", "local GPU"))
        if pid in ("registration", "validate"):
            d = results.vision_done(res, ctx["sample"], ctx["model"])
            out.append(chip("ok" if d else "err", f"vision {d}" if d else "no vision result"))
        if pid == "space":
            out.append(chip("warn", "uploads data"))
        if pid == "probe":
            out += self._probe_readiness(rl, data)
        return out

    def _probe_readiness(self, rl: str, data: Path) -> list[str]:
        from .run_tab import chip
        cal = self.raw.get("calibration") or {}
        pr = cal.get("probe") or {}
        ee = (self.raw.get("acquisition") or {}).get("end_effector") or {}
        r = pr.get("tip_radius_mm")
        pdir = data / "probe_calibration"
        sessions = [d for d in (pdir / "input").glob("*") if d.is_dir() and any(d.glob("posa*.txt"))]
        out = [chip(rl, "robot"),
               chip("ok" if r else "err", f"tip r {r:g} mm" if r else "tip radius not set"),
               chip("ok" if sessions else "warn", f"{len(sessions)} sessions" if sessions
                    else "no poses yet")]
        if "probe" not in str(ee.get("mount", "")):
            out.append(chip("warn", f"mount {ee.get('mount', '?')}: no probe"))
        if (pdir / "output" / "tcp.json").exists():
            out.append(chip("ok", "tcp.json"))
        return out

    def _calibrated(self) -> bool:
        try:
            from .. import hw
            cams = (hw._acq_import(), __import__("cameras"))[1]
            cfg = cams.resolve_camera_cfg((self.raw.get("acquisition") or {}).get("camera"))
            d = REPO / str(self.raw.get("data_root") or "DATA") / cams.calibration_dir_name(
                cfg["type"]) / "output" / "calibration" / "cam2gripper.txt"
            return d.exists() or cfg.get("T_cam2gripper") is not None
        except Exception:
            return False

    def _refresh_readiness(self) -> None:
        try:
            self.query_one(RunTab).refresh_list()
        except Exception:
            pass

    def config_changed_preview(self, cur: dict, dirty: bool) -> None:
        self._cfg_dirty = dirty

    def config_saved(self) -> None:
        self.raw = _load_raw()
        self.prune_overrides()
        try:
            self.query_one(SetupTab).reload_keep()
        except Exception:
            pass
        self._cfg_dirty = False
        self._refresh_readiness()
        try:
            self.query_one(RunTab).show_options(self.query_one(RunTab).current)
        except Exception:
            pass

    # ========================================================= commands
    def _cmd_env(self) -> dict:
        env = _env(SPECTRA_PHASES=1, SPECTRA_TUI=1, FORCE_COLOR=1, COLUMNS=120,
                   TERM="xterm-256color")
        if self.viewer.streaming_robot:
            env["SPECTRA_VIEWER_OWNS_ROBOT"] = "1"
        return env

    def _busy(self) -> bool:
        if self.runner.busy or self._starting:
            self.notify(f"Already running: {self.runner.title or 'a command'} — stop it first (x).",
                        severity="warning")
            return True
        if self._cfg_dirty:
            self.notify("Setup has unsaved edits: the command uses the SAVED config.",
                        severity="warning", timeout=6)
        return False

    def start_command(self, args: list[str], title: str, *, camera=False, owns_robot=False,
                      on_test=None, python_module: str = "spectra", logs_tab=False,
                      on_done=None, argv: list[str] | None = None, pad_jog=False) -> bool:
        if self._busy():
            return False
        self._starting = True
        self._cmd_owns_robot = owns_robot and not pad_jog
        self._cmd_pad_jog = pad_jog
        if pad_jog:
            self._pad_jog_changed(True)
        argv = argv or [sys.executable, "-m", python_module, *args]
        self.run_worker(self._exec(argv, title, camera, on_test, on_done), group="cmd")
        if logs_tab:
            self.action_tab("logs")
        return True

    async def _exec(self, argv, title, camera, on_test, on_done) -> None:
        pg = self.query_one(ProgressCard)
        pg.reset(title)
        rc = None
        try:
            if camera:
                self._cmd_has_camera = True
                r = await self.viewer.pause_camera()
                if not r.get("ok"):
                    self.log_line(f"✘ the live viewer did not release the camera: {r.get('msg')}",
                                  f"bold {ERR}", "cmd")
                    self.notify(f"Camera not released by the live view: {r.get('msg')}",
                                severity="error")
                    await self.viewer.resume_camera()
                    pg.finished(-1)
                    return
                self.log_line("⇄ live view released the camera (the command streams it to Rerun)",
                              WARN, "cmd")
            self.log_line(f"▶ {title}", f"bold {ACC}", "cmd")
            self.log_line("  $ " + " ".join(a if " " not in a else repr(a) for a in argv[2:]),
                          MUTED, "cmd")
            self._starting = False
            rc = await self.runner.run(
                argv, title, env=self._cmd_env(),
                on_line=lambda l: self._emit(text_from_ansi(l), "cmd"),
                on_phase=self._on_phase, on_json=self._on_cmd_json, on_test=on_test)
        finally:
            self._starting = False
            self._cmd_owns_robot = False
            if self._cmd_pad_jog:
                self._cmd_pad_jog = False
                self._pad_jog_changed(False)
            if camera:
                self._cmd_has_camera = False
                r = await self.viewer.resume_camera()
                if r.get("ok"):
                    self.log_line("⇄ camera back to the live view" if self.viewer.live_camera
                                  else f"⇄ {r.get('msg')}", MUTED, "cmd")
            ok = rc == 0
            dt = time.time() - (self.runner.t0 or time.time())
            self.log_line(f"{'✔' if ok else '✘'} {title}: exit {rc} ({dt:.0f}s)",
                          f"bold {OK if ok else ERR}", "cmd")
            try:                               # widgets may be gone if the app is closing
                pg.finished(rc)
                self._refresh_readiness()
            except Exception:
                pass
            if not ok and rc is not None:
                self.notify(f"{title}: exit {rc} — see the Activity log", severity="error",
                            timeout=8)
            if on_done is not None:
                try:
                    on_done(rc)
                except Exception as e:
                    self.log_line(f"(after-run step failed: {e})", ERR, "tui")

    def _on_phase(self, ev: dict) -> None:
        try:
            self.query_one(ProgressCard).phase(ev)
        except Exception:
            return
        k = ev.get("phase")
        if k == "upload":
            self.notify(f"Sending {ev.get('n', '?')} images ({ev.get('mb', '?')} MB) to Hugging "
                        "Face…", title="☁ data leaves this PC", severity="warning")
        elif k == "mufasa" and ev.get("sub") in ("running", "completed", "failed"):
            self.notify(ev.get("text", ""), title=self.compute_where())

    def _on_cmd_json(self, d: dict) -> None:
        self.log_line(d.get("msg", str(d)), OK if d.get("ok") else ERR, "cmd")

    def action_stop_cmd(self) -> None:
        if self.runner.interrupt():
            self.log_line("■ Ctrl-C sent to the running command…", WARN, "cmd")
        else:
            self.notify("Nothing is running.")

    # ------------------------------------------------------- pipelines
    def run_pipeline(self, pid: str, values: dict) -> None:
        p = BY_ID[pid]
        if pid == "space":
            self.hf_start()
            return
        pending = self.pending_saves(pid)
        if pending:
            names = ", ".join(schema.field_for(k).label if schema.field_for(k) else k
                              for k in pending)
            why = ("this command reads its settings from the file only"
                   if pid not in schema.TAKES_SET else
                   "the acquisition settings and the marker size are read from the file only")
            config_io.save_changes(
                self, pending, lambda: self.run_pipeline(pid, values),
                title=f"Save before running · {p.title}",
                intro=f"[b]{names}[/b] changed: {why}, so they are saved to "
                      "configs/default.yaml first (they become the defaults), then the "
                      "command starts.")
            return
        ctx = self.run_context()
        saves = ((pid == "acquire" and values.get("mode") == "run")
                 or (pid == "full" and "acquisition" in ctx["stages"]
                     and not (values.get("preview") or values.get("dry"))))
        name = ctx.get("sample") or ""
        if saves and name == self.default_sample and name not in self._sample_ok:
            def answer(keep):
                if keep:
                    self._sample_ok.add(name)
                    self.run_pipeline(pid, values)
                else:
                    self.focus_sample()
            self.push_screen(Confirm(
                f"The sample name is still the default, [b]{name}[/b] (date and time of this "
                "session): the images and poses go to DATA/input_vision/" + name + "/.\n\n"
                "Keep it, or go back and type the sample's name (Sample name, in the "
                "settings of this pipeline)?", yes=f"Keep {name}", title="Sample name",
                no="Rename"), answer)
            return
        args = p.build(values, ctx) + self.override_args(pid)
        title = "spectra " + " ".join(a for a in args if not a.startswith("vision.rerun"))
        title = title.replace("--set ", "")
        camera, robot = p.camera(values), p.robot(values)
        if pid == "full" and "acquisition" not in ctx["stages"]:
            camera = robot = False
        if robot and not self.robot.connected:
            self.notify("The robot is not connected (see the ROBOT pill).", severity="error")
            return
        if self.runner.busy or self._starting:
            self._busy()
            return

        def go():
            done = None
            if pid == "acquire" and values.get("mode") == "run":
                done = self._after_acquire(args)
            self.start_command(args, title, camera=camera, owns_robot=robot or camera,
                               on_done=done, pad_jog=p.jog(values))
        text = p.confirm(values, ctx) if p.confirm else ""
        if text:
            self.confirm(text, go, yes="Start", title=p.title, kind="danger" if robot else "")
        else:
            go()

    def action_preview_poses(self) -> None:
        """`spectra acquire preview`: the planned poses in the Rerun cell view
        before an acquisition (robot still, nothing saved). Uses the Acquisition
        pipeline's sample / settings, always with Rerun on."""
        try:
            vals = dict(self.query_one(RunTab).values["acquire"])
        except Exception:
            vals = {}
        vals.update(mode="preview", overwrite=False, no_viz=False)
        self.run_pipeline("acquire", vals)

    def focus_sample(self) -> None:
        """The Run tab's Sample name field, focused with its text selected."""
        try:
            self.action_tab("run")
            w = self.query_one("#rp-sample_name", Input)
            w.focus()
            w.select_all()
        except Exception:
            self.notify("Type the sample name in the pipeline's settings (Sample name).")

    def _after_acquire(self, args):
        def done(rc):
            hist = " ".join(t.plain for _, t in self._history[-40:])
            if rc != 0 and "--overwrite to replace" in hist and "--overwrite" not in args:
                sample = self.run_context()["sample"]
                self.confirm(f"{sample} has already been acquired (DATA/input_vision/).\n"
                             "Replace it? The existing images and poses are DELETED and the robot "
                             "starts the acquisition again.",
                             lambda: self.start_command([*args, "--overwrite"],
                                                        "spectra " + " ".join(args) + " --overwrite",
                                                        camera=True, owns_robot=True),
                             yes="Replace + acquire", kind="danger")
        return done

    # ------------------------------------------------------ network
    @work(group="netset", exclusive=True)
    async def net_set(self) -> None:
        """The net_up script of this OS with administrator rights, through the
        system's own dialog (macOS password, Ubuntu pkexec, Windows UAC): the
        TUI has no terminal for a sudo prompt. See spectra/oscompat.py."""
        from ..oscompat import WINDOWS, net_up_command
        argv, how = net_up_command(REPO)
        name = r"spectra\scripts\net_up.ps1" if WINDOWS else "spectra/scripts/net_up.sh"
        self.log_line(f"⇅ NetSet: running {name} ({how})…", ACC, "tui")
        try:
            proc = await asyncio.create_subprocess_exec(
                *argv, stdout=asyncio.subprocess.PIPE, stderr=asyncio.subprocess.PIPE)
        except FileNotFoundError as e:
            self.log_line(f"[netset] {e}", ERR, "tui")
            self.notify(f"NetSet: {argv[0]} not found — run {name} yourself as administrator "
                        "(see docs/SETUP_NEW_PC.md).", severity="error")
            return
        out, err = await proc.communicate()
        for line in (out.decode(errors="replace") + err.decode(errors="replace")).replace("\r", "\n").splitlines():
            if line.strip():
                self.log_line(f"[netset] {line}", MUTED if proc.returncode == 0 else ERR, "tui")
        if proc.returncode == 0:
            self.notify("Network set: the ROBOT / CAMERA pills turn green in a few seconds.",
                        title="NetSet")
        elif b"-128" in err or proc.returncode in (126, 1223):   # macOS / pkexec / UAC cancelled
            self.notify("NetSet cancelled (no administrator rights given).", severity="warning")
        else:
            self.notify("NetSet failed — see the Activity log.", severity="error")
        self._net_cache_reset()

    def _net_cache_reset(self) -> None:
        try:
            from .. import hw
            hw._IFCONFIG = (0.0, {})            # re-read the interfaces now
        except Exception:
            pass

    # ------------------------------------------------- Hugging Face
    def hf_start(self) -> None:
        from ..vision.hf_space import SPACE, list_images
        if self._busy():
            return
        ctx = self.run_context()
        sdir = REPO / str(self.raw.get("data_root") or "DATA") / "input_vision" / ctx["sample"]
        imgs = list_images(sdir)
        if len(imgs) < 2:
            self.notify(f"{sdir}/rgb has {len(imgs)} images: acquire the sample first.",
                        severity="error")
            return
        mb = sum(p.stat().st_size for p in imgs) / 1e6
        token = "with your HF_TOKEN (your GPU quota)" if os.environ.get("HF_TOKEN") else \
            "anonymously (small shared GPU quota)"
        text = (f"[b]{len(imgs)} images[/b] of sample [b]{ctx['sample']}[/b] ({mb:.1f} MB) will be "
                f"SENT OVER THE INTERNET to Hugging Face\nand processed by the public Space "
                f"[b]{SPACE}[/b] (Meta), {token}.\n\n"
                "• The images stay on that server: the demo never deletes them.\n"
                "• Only send data that is allowed to leave the institution.\n"
                "• What comes back: a point cloud + the cameras, shown in Rerun\n"
                "  (no ArUco scale, surface or registration).")
        self.confirm(text, lambda: self.start_command(
            ["space", "--yes", "--sample", ctx["sample"]], f"☁ HF Space · {ctx['sample']}"),
            yes="Send to Hugging Face", title="☁ Data leaves this PC", kind="danger", wide=True)

    def hf_last(self) -> None:
        ctx = self.run_context()
        res = REPO / str(self.raw.get("results_root") or "RESULTS")
        found = sorted(res.glob(f"*/{ctx['sample']}/vggt_omega-space/scene.glb"),
                       key=lambda p: p.stat().st_mtime)
        if not found:
            self.notify(f"No Hugging Face result yet for {ctx['sample']}.", severity="warning")
            return
        self.start_command(["space", "--yes", "--sample", ctx["sample"], "--glb", str(found[-1])],
                           f"☁ HF result · {ctx['sample']} (local)")

    # ------------------------------------------------------------ tests
    def run_tests(self, ids: list[str]) -> None:
        from .. import selftest
        ids = [i for i in ids if i]
        if not ids:
            self.notify("Select one or more tests first (space).")
            return
        by = {t.id: t for t in selftest.TESTS}
        needs = set().union(*(set(by[i].needs) for i in ids))
        motion = "motion" in needs
        camera = "camera" in needs or "viz-live" in ids
        tab = self.query_one(TestsTab)

        def go():
            if self.start_command(["selftest", *ids, "--json"] + (["--yes"] if motion else []),
                                  f"self-test ({len(ids)})", camera=camera,
                                  owns_robot=bool({"robot", "motion"} & needs),
                                  on_test=self._on_test, on_done=lambda rc: tab.finished()):
                tab.queued(ids)
                self.action_tab("tests")
        if motion:
            names = "\n".join(f"  • {by[i].title}" for i in ids if "motion" in by[i].needs)
            self.confirm(f"These tests MOVE the robot (small, slow moves):\n{names}\n\n"
                         "Area clear, arm enabled, E-stop at hand?", go, yes="Run (robot moves)",
                         title="Robot motion tests", kind="danger")
        else:
            go()

    def _on_test(self, r: dict) -> None:
        tab = self.query_one(TestsTab)
        tab.result(r)
        if r.get("status") not in ("run", None):
            st = r.get("status")
            col = {"pass": OK, "fail": ERR, "error": ERR}.get(st, MUTED)
            self.log_line(f"  [{st}] {r.get('id')}: {r.get('msg', '')}", col, "cmd")

    def action_hwcheck(self) -> None:
        """Quick hardware check = the connectivity + status + camera self-tests."""
        self.run_tests(["net-robot", "net-camera", "rpc", "robot-status", "cam-stream"])

    # ------------------------------------------------------------ robot
    async def robot_request(self, cmd: str, motion: bool = False, timeout: float = 20.0):
        if motion and (self.runner.busy or self._starting) and self._cmd_owns_robot:
            self.notify(f"{self.runner.title or 'A command'} owns the arm: stop it first (x).",
                        severity="warning")
            return None
        if not self.robot.connected:
            self.notify("Robot not connected (see the ROBOT pill).", severity="error")
            return None
        r = await self.robot.request(cmd, timeout=timeout)
        if r.get("busy"):                     # jog key repeat while 2 steps are queued: skip
            return r
        self.log_line(f"[robot] {r.get('msg', '')}", OK if r.get("ok") else ERR, "robot")
        if not r.get("ok"):
            self.notify(r.get("msg", "robot command failed"), severity="error", timeout=6)
        return r

    def robot_cmd(self, cmd: str, motion: bool = False, timeout: float = 30.0) -> None:
        self.run_worker(self.robot_request(cmd, motion=motion, timeout=timeout), group="robot")

    def robot_stop(self) -> None:
        """STOP: to the agent (own connection, immediate) AND a one-shot process
        as a backup, plus Ctrl-C to the running command."""
        if self.runner.busy and not self._cmd_pad_jog:
            self.runner.interrupt()
            self.log_line("■ STOP: Ctrl-C sent to the running command", f"bold {ERR}", "cmd")
        self.run_worker(self._stop_all(), group="stop")

    async def _stop_all(self) -> None:
        async def via_agent():
            return await self.robot.request("stop", timeout=3)

        async def via_process():
            p = await asyncio.create_subprocess_exec(
                sys.executable, "-m", "spectra.hw", "robot", "stop", "--json", cwd=str(REPO),
                env=child_env(), stdout=asyncio.subprocess.PIPE, stderr=asyncio.subprocess.STDOUT)
            out, _ = await p.communicate()
            line = next((l for l in out.decode(errors="replace").splitlines()
                         if l.startswith("__JSON__")), None)
            import json
            return json.loads(line[8:]) if line else {"ok": False, "msg": "no answer"}
        a, b = await asyncio.gather(via_agent(), via_process(), return_exceptions=True)
        oks = [r for r in (a, b) if isinstance(r, dict) and r.get("ok")]
        if oks:
            self.log_line("■ STOP sent to the robot", f"bold {OK}", "robot")
            self.notify("STOP sent to the robot.", severity="warning")
        else:
            msg = "; ".join(r.get("msg", "") if isinstance(r, dict) else str(r) for r in (a, b))
            self.log_line(f"■ STOP FAILED: {msg}", f"bold {ERR}", "robot")
            self.notify(f"STOP failed: {msg} — use the E-stop!", severity="error", timeout=15)

    def _robot_status(self, st: dict) -> None:
        try:
            tab = self.query_one(RobotTab)
            tab.show_status(st)
            owned = (self.runner.busy or self._starting) and self._cmd_owns_robot
            reason = ("" if st.get("connected") and not owned else
                      f"{self.runner.title} owns the arm" if owned else "robot not connected")
            tab.set_blocked(reason)
        except Exception:
            pass

    def _robot_event(self, d: dict) -> None:
        if d.get("type") == "vel":            # continuous (controller) jog
            try:
                from .robot_tab import JogPad
                self.query_one(JogPad).vel_event(d)
            except Exception:
                pass
            if d.get("state") == "end" and not d.get("ok"):     # a release is not news
                self.log_line(f"[robot] {d.get('msg')}", ERR, "robot")
            return
        if d.get("type") == "event":
            self.log_line(f"[robot] {d.get('msg')}", WARN, "robot")

    def _pad_jog_changed(self, on: bool) -> None:
        """The probe calibration in jog mode starts / ends: the jog pad offers
        the tip frame (cadtip until tcp.json exists) and □ / ○ go to it."""
        try:
            from .robot_tab import JogPad
            self.query_one(JogPad).probe_jog(on)
        except Exception as e:
            self.log_line(f"jog pad: {type(e).__name__}: {e}", ERR, "tui")

    def _gamepad_event(self, d: dict) -> None:

        """PS4 / game controller -> the Cartesian jog pad (Robot tab)."""
        try:
            from .robot_tab import JogPad
            self.query_one(JogPad).gamepad_event(d)
        except Exception as e:                 # never let the controller break the TUI
            self.log_line(f"gamepad: {type(e).__name__}: {e}", ERR, "tui")

    def _viewer_stats(self, d: dict) -> None:
        pass                                  # pills read viewer.stats every second

    # ---------------------------------------------------------- viewer
    def action_viewer(self) -> None:
        """Restart the live viewer (or start it when stopped)."""
        async def restart():
            if self.viewer.alive:
                self.log_line("restarting the live viewer…", WARN, "viewer")
                await self.viewer.stop()
                await asyncio.sleep(0.5)
            self.viewer.start()
        self.run_worker(restart(), group="viewer")

    def action_live_camera(self) -> None:
        """ctrl+l: stream the camera into Rerun (the TUI then holds it) or leave it free."""
        on = not self.viewer.live_camera
        self.viewer.live_camera = on

        async def go():
            if self._cmd_has_camera:            # applied when the command gives it back
                self.notify(f"live camera {'on' if on else 'off'} after the running command")
                return
            r = await (self.viewer.resume_camera() if on else self.viewer.pause_camera())
            ok = r.get("ok")
            self.log_line(f"live camera {'ON: the TUI holds the camera' if on else 'OFF: camera free'}"
                          + ("" if ok else f" — {r.get('msg')}"),
                          MUTED if ok else ERR, "viewer")
            self._render_pills()
        self.run_worker(go(), group="viewer")

    def action_cell_layout(self) -> None:
        async def go():
            r = await self.viewer.request("layout", timeout=5)
            self.notify(r.get("msg", ""), severity="information" if r.get("ok") else "error")
        self.run_worker(go(), group="viewer")

    def action_open_results(self) -> None:
        from .. import results
        ctx = self.run_context()
        res = REPO / str(self.raw.get("results_root") or "RESULTS")
        found = results.find_rrds(res, ctx["sample"])
        if not found:
            self.notify(f"No saved Rerun recording (.rrd) for {ctx['sample']} yet "
                        "(vision.rerun.enabled, or download them from simba).", severity="warning")
            return

        async def go():
            from ..acquisition import rerun_hub
            try:
                sent = await asyncio.to_thread(rerun_hub.open_rrd, found)
                self.log_line(f"◫ {len(sent)} recording(s) sent to Rerun: "
                              + ", ".join(Path(p).relative_to(res).as_posix() for p in sent),
                              OK, "tui")
                self.notify(f"{len(sent)} recording(s) in Rerun: pick them in the viewer's "
                            "recording list (left panel).", title="results")
            except Exception as e:
                self.notify(f"could not open the results: {e}", severity="error")
        self.run_worker(go(), group="results")

    def results_folder(self) -> None:
        from .. import results
        d = results.newest_result_dir(REPO / str(self.raw.get("results_root") or "RESULTS"),
                                      self.run_context()["sample"])
        if d is None:
            self.notify("No results for this sample yet.", severity="warning")
            return
        open_path(d)

    # -------------------------------------------------------- snapshot
    def action_snapshot(self) -> None:
        out = REPO / "DATA" / "snapshots" / time.strftime("snap_%Y%m%d_%H%M%S.png")
        if self.viewer.stats.get("camera") == "streaming":
            async def go():
                r = await self.viewer.request(f"snapshot {out}", timeout=8)
                if r.get("ok"):
                    self.log_line(f"📷 {r.get('msg')}", OK, "tui")
                    open_path(out)
                else:
                    self.notify(f"snapshot: {r.get('msg')}", severity="error")
            self.run_worker(go(), group="snap")
        else:
            out.parent.mkdir(parents=True, exist_ok=True)
            self.start_command(["snapshot", str(out), "--json"], "camera snapshot",
                               camera=True, python_module="spectra.hw",
                               on_done=lambda rc: open_path(out)
                               if rc == 0 and out.exists() else None)

    def action_webui(self) -> None:
        ip = self.ping["robot"][2] or "192.168.58.2"
        open_path(f"http://{ip}")
        self.log_line(f"opened http://{ip}", MUTED, "tui")

    # ------------------------------------------------------------ misc
    def confirm(self, text: str, fn, yes: str = "Yes, go", title: str = "", kind: str = "",
                wide: bool = False) -> None:
        self.push_screen(Confirm(text, yes=yes, title=title, kind=kind, wide=wide),
                         lambda ok: fn() if ok else None)

    def action_quit_safe(self) -> None:
        moving = (self.robot.status or {}).get("state") == "running"
        if self.runner.busy or moving:
            self.confirm(("A command is running: quitting stops it (Ctrl-C).\n" if self.runner.busy
                          else "") + ("The robot is MOVING.\n" if moving else "") + "Quit anyway?",
                         self.exit, yes="Quit", kind="danger")
        else:
            self.exit()

    @work(exclusive=True, group="guide")
    async def refresh_guide(self) -> None:
        from .guide import guide_markdown
        md = await asyncio.to_thread(guide_markdown, self.raw)
        await self.query_one("#guideview", MarkdownViewer).document.update(md)

    # --------------------------------------------------------- buttons
    @on(Button.Pressed)
    def _button(self, ev: Button.Pressed) -> None:
        bid = ev.button.id or ""
        actions = {
            "rstop": self.robot_stop, "stopcmd": self.action_stop_cmd,
            "netset": self.net_set,
            "openres": self.action_open_results, "celllayout": self.action_cell_layout,
            "resfolder": self.results_folder, "hflast": self.hf_last,
            "log-save": self._save_log, "log-clear": self._clear_log,
            "log-copy": self._copy_log,
        }
        if bid in actions:
            ev.stop()
            actions[bid]()

    def _save_log(self) -> None:
        out = REPO / "DATA" / "logs" / time.strftime("tui_%Y%m%d_%H%M%S.log")
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text("\n".join(f"[{s}] {t.plain}" for s, t in self._history) + "\n",
                       encoding="utf-8")
        self.notify(f"log saved: {out.relative_to(REPO)}")

    # ------------------------------------------------------ clipboard
    def copy_to_clipboard(self, text: str) -> None:
        """Textual copies through the terminal (OSC 52), which a terminal may
        block: on macOS pbcopy too, so a mouse selection + ctrl+c always works."""
        super().copy_to_clipboard(text)
        if sys.platform == "darwin":
            try:
                subprocess.run(["pbcopy"], input=text.encode("utf-8"), timeout=2, check=False)
            except Exception:
                pass

    def copy_text(self, text: str, what: str) -> None:
        self.copy_to_clipboard(text)
        n = text.count("\n") + 1
        self.notify(f"{what} copied to the clipboard ({n} line{'s' if n > 1 else ''})")

    def _copy_log(self) -> None:
        lines = [f"[{s}] {t.plain}" for s, t in self._history if self._log_accepts(s, t)]
        if not lines:
            self.notify("Nothing to copy.")
            return
        self.copy_text("\n".join(lines[-2000:]), "log")

    def _clear_log(self) -> None:
        self._history.clear()
        self.query_one("#log", RichLog).clear()
        self.query_one("#activity", RichLog).clear()

    @on(Input.Submitted, "#stdin")
    async def _stdin(self, ev: Input.Submitted) -> None:
        if not await self.runner.send(ev.value):
            self.notify("No running command to send input to.")
            return
        self.log_line(f"> {ev.value}", MUTED, "cmd")
        ev.input.value = ""


def main() -> None:
    SpectraTUI().run()
