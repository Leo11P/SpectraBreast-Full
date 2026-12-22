"""Robot tab · Probe touches: bring the probe tip onto each target of the
sample by hand (controller / jog pad), then record N robot states there.
The touches and both tip positions (STL and tcp.json calibration) are saved by
spectra/validation/touches.py in RESULTS/<date>/<sample>/<model>/validation/robot/.

Controller: □ records the highlighted target, ○ moves to the next target.
"""
from __future__ import annotations

import asyncio
import time
from pathlib import Path

from textual import on
from textual.app import ComposeResult
from textual.containers import Horizontal, Vertical
from textual.widgets import Button, Input, Label, OptionList, Static
from textual.widgets.option_list import Option

from .theme import ERR, MUTED, OK, WARN

REPO = Path(__file__).resolve().parents[2]


class TouchCard(Vertical):
    def __init__(self, **kw):
        super().__init__(**kw)
        self.session = None
        self._key = None
        self.busy = False

    def compose(self) -> ComposeResult:
        yield Static("", id="tc-head")
        yield OptionList(id="tc-targets")
        with Horizontal(classes="row"):
            yield Label("states")
            yield Input("1", id="tc-n", compact=True, restrict=r"[0-9]*", max_length=3,
                        tooltip="robot states recorded per touch (the arm must be still)")
            yield Label("every ms")
            yield Input("100", id="tc-period", compact=True, restrict=r"[0-9]*", max_length=4,
                        tooltip="time between the recorded states")
            yield Button("● Record touch  □", id="tc-record", variant="warning", compact=True,
                         tooltip="records the highlighted target where the probe tip is now")
            yield Button("Next  ○", id="tc-next", compact=True)
            yield Button("Discard last", id="tc-discard", compact=True,
                         tooltip="marks the last touch as discarded (kept on disk, left out "
                                 "of the summary)")
        yield Static("", id="tc-last")

    def on_mount(self) -> None:
        self.reload()

    def on_show(self) -> None:
        self.reload()

    # ------------------------------------------------------------ session
    def _where(self):
        app = self.app
        raw = app.effective_raw()
        ctx = app.run_context()
        date = ctx.get("date") or time.strftime("%d-%m-%Y")
        res = REPO / str(raw.get("results_root") or "RESULTS")
        return raw, str(ctx.get("sample") or ""), str(ctx.get("model") or "?"), str(date), res

    def reload(self, force: bool = False) -> None:
        """(Re)opens the touches of the configured sample + model."""
        from ..validation import touches as T
        raw, sample, model, date, res = self._where()
        key = (sample, model)
        if (self.session is not None and self.session.targets_doc is None
                and (self.session.dir / T.TARGETS_JSON).is_file()):
            force = True             # the predictions were written since: compare with them
        if key == self._key and self.session is not None and not force:
            self.refresh_view()
            return
        self._key = key
        self.session, self._err = None, ""
        if not sample:
            self._err = "no sample name"
        else:
            try:
                d = T.find_robot_dir(res, sample, model, date)
                data_root = REPO / str(raw.get("data_root") or "DATA")
                self.session = T.TouchSession(
                    d, sample=sample, model=model, acq=raw.get("acquisition") or {},
                    data_root=data_root,
                    n_targets=T.phantom_n_targets(raw, sample, data_root))
            except (Exception, SystemExit) as e:
                self._err = str(e)
        self.refresh_view(select=self.session.next_target() if self.session else None)

    def refresh_view(self, select: int | None = None) -> None:
        head = self.query_one("#tc-head", Static)
        ol = self.query_one("#tc-targets", OptionList)
        s = self.session
        if s is None:
            head.update(f"[{ERR}]{self._err}[/]")
            ol.clear_options()
            return
        tips = s.tips
        tl = "   ".join([
            f"[{OK}]STL tip ✔[/]" if tips.get("stl") else f"[{ERR}]STL tip ✘[/]",
            f"[{OK}]calibrated tip ✔[/]" if tips.get("calibrated")
            else f"[{WARN}]calibrated tip ✘ (no tcp.json)[/]"])
        pred = (f"predictions: [b]targets_base.json[/b] ({len(s.ids)} targets, frozen at the "
                "first touch)" if s.targets_doc else
                f"[{WARN}]no targets_base.json: touches recorded blind[/] ({len(s.ids)} targets)")
        try:
            where = s.dir.relative_to(REPO).as_posix()
        except ValueError:
            where = str(s.dir)
        head.update(f"[b]{s.sample}[/b] · {s.model}   {tl}\n{pred}\n[{MUTED}]{where}/[/]")
        cur = select if select is not None else self.current()
        ol.clear_options()
        for i in s.ids:
            done = s.touches(i)
            if done:
                last = done[-1]
                errs = [f"{k} {last['error'][k][p]['distance_mm']:.1f}"
                        for k in ("stl", "calibrated") for p in ("a",)
                        if last["error"].get(k, {}).get(p)]
                tip = last["tip"].get("calibrated") or last["tip"].get("stl")
                info = (f"[{OK}]✔ {len(done)}×[/]  " + (f"error (a) mm: {', '.join(errs)}"
                        if errs else "tip " + " ".join(f"{v:.1f}" for v in tip["p_B"]) + " mm")
                        + ("" if last.get("still", True) else f"  [{WARN}]moved while recording[/]"))
            else:
                info = f"[{MUTED}]not touched yet[/]"
            ol.add_option(Option(f"target {i:<3} {info}", id=str(i)))
        if cur in s.ids:
            ol.highlighted = s.ids.index(cur)

    def current(self) -> int | None:
        ol = self.query_one("#tc-targets", OptionList)
        if ol.highlighted is None or not ol.option_count:
            return None
        oid = ol.get_option_at_index(ol.highlighted).id
        return int(oid) if oid else None

    # ------------------------------------------------------------ actions
    def next_target(self) -> None:
        if self.session is None:
            return
        cur = self.current()
        ids = self.session.ids
        nxt = ids[(ids.index(cur) + 1) % len(ids)] if cur in ids else ids[0]
        self.refresh_view(select=nxt)

    def record(self) -> None:
        if self.busy:
            return
        if self.session is None:
            self.reload(force=True)
            if self.session is None:
                self.app.notify(f"Touches unavailable: {self._err}", severity="error")
                return
        self.reload()                # predictions written meanwhile / sample changed
        tid = self.current()
        if tid is None:
            self.app.notify("Highlight a target first.")
            return
        try:
            n = max(1, int(self.query_one("#tc-n", Input).value or 1))
            period = max(20, int(self.query_one("#tc-period", Input).value or 100)) / 1000.0
        except ValueError:
            self.app.notify("States and period must be numbers.", severity="error")
            return
        self.app.run_worker(self._record(tid, n, period), group="touch")

    async def _record(self, tid: int, n: int, period: float) -> None:
        from .robot_tab import JogPad
        self.busy = True
        self.query_one("#tc-last", Static).update(f"[{WARN}]● recording target {tid}…[/]")
        try:
            r = await self.app.robot_request(f"record {n} {period:g}", timeout=n * period + 15)
            if r is None or not r.get("ok"):
                self.query_one("#tc-last", Static).update(
                    f"[{ERR}]target {tid}: {(r or {}).get('msg', 'not recorded')}[/]")
                return
            pad = self.app.query_one(JogPad)
            raw, *_ = self._where()
            settings = {"n_states": n, "period_s": period, "frame": pad.frame,
                        "robot_ip": ((raw.get("acquisition") or {}).get("robot") or {}).get("ip"),
                        "mount": ((raw.get("acquisition") or {}).get("end_effector") or {}).get("mount"),
                        "input": "controller" if pad.pad_armed else "keyboard / TUI"}
            e = await asyncio.to_thread(self.session.add, tid, r["states"], settings=settings)
        except (Exception, SystemExit) as ex:
            self.query_one("#tc-last", Static).update(f"[{ERR}]target {tid}: {ex}[/]")
            self.app.notify(f"touch not saved: {ex}", severity="error")
            return
        finally:
            self.busy = False
        parts = []
        for k in ("stl", "calibrated"):
            if k in e["tip"]:
                p = e["tip"][k]["p_B"]
                err = e["error"].get(k, {}).get("a")
                parts.append(f"{k} [{' '.join(f'{v:.1f}' for v in p)}]"
                             + (f" → {err['distance_mm']:.2f} mm from (a)" if err else ""))
        msg = f"target {tid} touch {e['n']}: " + " · ".join(parts)
        if not e["still"]:
            msg += f"  (joints moved {e['joints_spread_deg']:.3f}° while recording)"
        self.query_one("#tc-last", Static).update(f"[{OK}]✔[/] {msg}")
        self.app.log_line(f"[touch] {msg}", OK if e["still"] else WARN, "robot")
        self.app.notify(msg, title="probe touch saved", timeout=6)
        self.refresh_view(select=self.session.next_target(tid))

    def discard(self) -> None:
        if self.session is None:
            return
        t = self.session.discard()
        if t is None:
            self.app.notify("No touch to discard.")
            return
        self.app.log_line(f"[touch] target {t['target']} touch {t['n']} discarded", WARN, "robot")
        self.refresh_view(select=t["target"])

    @on(Button.Pressed)
    def _btn(self, ev: Button.Pressed) -> None:
        bid = ev.button.id or ""
        if bid == "tc-record":
            ev.stop()
            self.record()
        elif bid == "tc-next":
            ev.stop()
            self.next_target()
        elif bid == "tc-discard":
            ev.stop()
            self.discard()
