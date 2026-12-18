"""Tab 2 · Robot — live status, power / mode, global speed, jog, saved poses.

Everything goes through the robot agent (one persistent connection, see
spectra/hw.py `agent`): no reconnect per click, and the status is live.
Motion is refused while a pipeline command runs (it owns the arm); STOP
always works.
"""
from __future__ import annotations

import asyncio
import json
import time
from pathlib import Path

from textual import on
from textual.app import ComposeResult
from textual.binding import Binding
from textual.containers import Horizontal, Vertical, VerticalScroll
from textual.widgets import Button, Checkbox, Input, Label, OptionList, Select, Static
from textual.widgets.option_list import Option

from . import schema
from .theme import ACC, ERR, MUTED, OK, WARN
from .widgets import card

REPO = Path(__file__).resolve().parents[2]
POSES = REPO / "DATA" / "poses.json"
IK_STEPS = [(0.5, 0.2), (1, 0.5), (2, 1), (5, 2), (10, 5), (20, 10)]     # (mm, deg)
IK_FRAMES = ("camera", "probe", "tool", "base")
#: the probe frame needs the CALIBRATED tip (spectra calibrate → tcp.json)
PROBE_TCP = REPO / "DATA" / "probe_calibration" / "output" / "tcp.json"
# controller: continuous jog speed per % of the pad's speed setting, at full stick
VEL_MM_S_PER_PCT, VEL_DEG_S_PER_PCT = 2.0, 1.0
VEL_RESEND_S = 0.1                  # the agent stops if nothing arrives for 0.35 s
VEL_LINGER_S = 1.0                  # the jog loop waits this long for the next push


def probe_available() -> bool:
    return PROBE_TCP.is_file()
# action -> (axis, sign) per frame. camera/tool: x right, y down, z forward
# (OpenCV); base: x forward, y left, z up (robot base).
IK_MAP = {
    "up":      {"cam": ("y", "-"),  "base": ("z", "+")},
    "down":    {"cam": ("y", "+"),  "base": ("z", "-")},
    "left":    {"cam": ("x", "-"),  "base": ("y", "+")},
    "right":   {"cam": ("x", "+"),  "base": ("y", "-")},
    "forward": {"cam": ("z", "+"),  "base": ("x", "+")},
    "back":    {"cam": ("z", "-"),  "base": ("x", "-")},
    "roll-":   {"cam": ("rz", "-"), "base": ("rx", "-")},
    "roll+":   {"cam": ("rz", "+"), "base": ("rx", "+")},
    "pitch+":  {"cam": ("rx", "+"), "base": ("ry", "+")},
    "pitch-":  {"cam": ("rx", "-"), "base": ("ry", "-")},
    "yaw-":    {"cam": ("ry", "-"), "base": ("rz", "+")},
    "yaw+":    {"cam": ("ry", "+"), "base": ("rz", "-")},
}
PAD = [
    [("up", "↑ up"), ("down", "↓ down"), ("left", "← left"), ("right", "→ right")],
    [("forward", "W forward"), ("back", "S back"), ("roll-", "A roll −"), ("roll+", "D roll +")],
    [("pitch+", "I pitch ↑"), ("pitch-", "K pitch ↓"), ("yaw-", "J yaw ←"), ("yaw+", "L yaw →")],
]
JOG_MAX = {"joint": 10.0, "base": 20.0, "tool": 20.0}


def load_poses() -> dict:
    try:
        return json.loads(POSES.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {}


def save_poses(p: dict) -> None:
    """Atomic: a crash mid-write never loses the saved poses (kept across launches)."""
    POSES.parent.mkdir(parents=True, exist_ok=True)
    tmp = POSES.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(p, indent=2), encoding="utf-8")
    tmp.replace(POSES)


def clean_name(name: str) -> str:
    return "".join(c if c.isalnum() or c in "-_" else "_" for c in name.strip())[:30]


class JogPad(Vertical, can_focus=True):
    """Cartesian steps of the camera / flange, planned + collision-checked by
    the agent before every MoveL. Keys work while this pad has the focus
    (the amber banner says so)."""

    BINDINGS = [
        Binding("up", "ik('up')", "Up", show=False), Binding("down", "ik('down')", "Down", show=False),
        Binding("left", "ik('left')", "Left", show=False),
        Binding("right", "ik('right')", "Right", show=False),
        Binding("w", "ik('forward')", "Fwd"), Binding("s", "ik('back')", "Back"),
        Binding("a", "ik('roll-')", "Roll−", show=False), Binding("d", "ik('roll+')", "Roll+", show=False),
        Binding("i", "ik('pitch+')", "Pitch↑", show=False), Binding("k", "ik('pitch-')", "Pitch↓", show=False),
        Binding("j", "ik('yaw-')", "Yaw←", show=False), Binding("l", "ik('yaw+')", "Yaw→", show=False),
        Binding("t", "frame", "Frame"), Binding("left_square_bracket", "step(-1)", "Step−"),
        Binding("right_square_bracket", "step(1)", "Step+"), Binding("comma", "vel(-5)", "Speed−"),
        Binding("full_stop", "vel(5)", "Speed+"), Binding("space", "stop", "STOP", priority=True),
    ]

    def __init__(self, **kw):
        super().__init__(**kw)
        self.frame, self.step_i, self.vel = "camera", 3, 10
        self.pending = False
        self.last, self.last_ok = "", True
        # PS4 / game controller (spectra/gamepad.py): nothing moves until armed
        # with OPTIONS; a held stick / trigger / L1 R1 sends steps back to back,
        # releasing it stops the arm
        self.pad_on, self.pad_name, self.pad_msg = False, "", ""
        self.pad_armed = False
        self.pad_hold: tuple[str | None, float] = (None, 0.0)
        self._pad_latch: str | None = None     # refused / failed: wait for a release
        self._pad_task: asyncio.Task | None = None
        self._vel_on = False                   # the agent's continuous jog is running

    def compose(self) -> ComposeResult:
        yield Static("", id="jogbanner")
        yield Static("", id="joginfo")
        yield Static("", id="padinfo")
        for row in PAD:
            with Horizontal(classes="padrow"):
                for action, label in row:
                    yield Button(label, name=action, compact=True, classes="motion")
        with Horizontal(classes="padrow"):
            yield Button("■ STOP  space", id="pad-stop", variant="error", compact=True)
            yield Button("frame  t", id="pad-frame", variant="primary", compact=True)
            yield Button("step −  [", id="pad-stepm", compact=True)
            yield Button("step +  ]", id="pad-stepp", compact=True)
        yield Static(f"[{MUTED}]↑↓←→ move · W S forward/back · A D roll · I K pitch · J L yaw · "
                     "T frame · [ ] step · , . speed · space STOP[/]", classes="hint")
        yield Static(f"[{MUTED}]🎮 OPTIONS arm · left stick fwd/back/left/right · right stick "
                     "pitch/yaw · L1 R1 roll · L2 R2 down/up · ✕ STOP · △ frame · "
                     "d-pad ←→ step ↑↓ speed · □ record touch · ○ next target · "
                     "release = stop[/]", classes="hint")

    def on_mount(self) -> None:
        self.refresh_info()

    def on_focus(self) -> None:
        self.refresh_info()

    def on_blur(self) -> None:
        self.refresh_info()

    def on_descendant_focus(self) -> None:
        self.refresh_info()

    def on_descendant_blur(self) -> None:
        self.call_after_refresh(self.refresh_info)

    def refresh_info(self) -> None:
        active = self.has_focus or self.has_focus_within
        b = self.query_one("#jogbanner", Static)
        b.set_class(active, "active")
        b.update("⌨ JOG KEYS ACTIVE — every key press moves the arm · space = STOP" if active
                 else "click here (or Tab into the pad) to jog with the keyboard")
        mm, deg = IK_STEPS[self.step_i]
        if self.frame == "probe" and not probe_available():
            self.frame = "camera"
        axes = ("x right · y down · z optical axis" if self.frame == "camera" else
                "probe tip axes · rotations pivot on the tip" if self.frame == "probe" else
                "flange axes (tool 0)" if self.frame == "tool" else
                "up/down Z · left/right Y · fwd/back X")
        state = (f"[{WARN}]● moving…[/]" if self.pending else "")
        last = f"[{OK if self.last_ok else ERR}]{self.last}[/]" if self.last else ""
        self.query_one("#joginfo", Static).update(
            f"frame [b reverse] {self.frame} [/] [{MUTED}]{axes}[/]\n"
            f"step [b]{mm:g} mm / {deg:g}°[/]   speed [b]{self.vel} %[/]   {state}\n{last}")
        self.refresh_pad()

    # ------------------------------------------------------- game controller
    def refresh_pad(self) -> None:
        w = self.query_one("#padinfo", Static)
        w.set_class(self.pad_armed, "active")
        if not self.pad_on:
            w.update(f"[{MUTED}]🎮 no controller · {self.pad_msg}[/]")
            return
        if not self.pad_armed:
            w.update(f"🎮 [b]{self.pad_name}[/b] [{MUTED}]connected · press OPTIONS to arm[/]")
            return
        a, m = self.pad_hold
        held = (f"[{WARN}]● {a} {m:.0%}[/]" if a and self._pad_latch != a else
                f"[{ERR}]{a}: release to retry[/]" if a else f"[{MUTED}]idle[/]")
        w.update(f"[b {WARN}]🎮 CONTROLLER ARMED[/] {self.pad_name} · {held}  [{MUTED}]"
                 f"≤ {self.vel * VEL_MM_S_PER_PCT:g} mm/s · {self.vel * VEL_DEG_S_PER_PCT:g} °/s"
                 f" · OPTIONS disarms[/]")

    def set_pad_armed(self, on: bool, why: str = "") -> None:
        on = bool(on and self.pad_on)
        if on == self.pad_armed:
            return
        self.pad_armed = on
        self._pad_latch = self.pad_hold[0]     # a stick already pushed never starts a move
        self.app.run_worker(self.app.gamepad.set_armed(on), group="gamepad")
        txt = ("controller ARMED: sticks move the arm (OPTIONS disarms, ✕ = STOP)" if on
               else f"controller disarmed{': ' + why if why else ''}")
        self.app.log_line(f"🎮 {txt}", WARN if on else MUTED, "robot")
        self.app.notify(f"🎮 {txt}", severity="warning" if on else "information", timeout=3)
        self.refresh_info()

    def gamepad_event(self, d: dict) -> None:
        t = d.get("type")
        if t == "pad":
            self.pad_on, self.pad_name = bool(d.get("connected")), d.get("name", "")
            self.pad_msg = d.get("msg") or self.pad_msg
            if not self.pad_on:
                self.set_pad_armed(False, "controller disconnected")
            self.refresh_pad()
        elif t == "button":
            name = d.get("name")
            if name == "stop":                 # always, armed or not
                self._pad_latch = self.pad_hold[0]
                self.action_stop()
            elif name in ("record", "next"):   # probe touches (nothing moves)
                from .touch_card import TouchCard
                tc = self.app.query_one(TouchCard)
                tc.record() if name == "record" else tc.next_target()
            elif name == "arm":
                self.set_pad_armed(not self.pad_armed)
            elif not self.pad_armed:
                return
            elif name == "frame":
                self.action_frame()
            elif name in ("step+", "step-"):
                self.action_step(1 if name == "step+" else -1)
            elif name in ("speed+", "speed-"):
                self.action_vel(5 if name == "speed+" else -5)
        elif t == "hold":
            action, mag = d.get("action"), float(d.get("mag") or 0.0)
            if action != self._pad_latch:
                self._pad_latch = None
            self.pad_hold = (action, mag)
            if (action and self.pad_armed and self._pad_latch is None
                    and (self._pad_task is None or self._pad_task.done())):
                self._pad_task = asyncio.get_running_loop().create_task(self._pad_loop())
            self.refresh_pad()

    def _vel_cmd(self) -> str:
        action, mag = self.pad_hold
        axis, sign = IK_MAP[action]["base" if self.frame == "base" else "cam"]
        per = VEL_MM_S_PER_PCT if axis in ("x", "y", "z") else VEL_DEG_S_PER_PCT
        return f"vel {self.frame} {axis} {sign} {self.vel * per * max(mag, 0.15):.2f}"

    async def _pad_loop(self) -> None:
        """Continuous jog while a motion is held: the agent streams ServoJ
        (spectra/hw.py VelocityJog, collision look-ahead every 16 ms). This
        re-sends the held direction every VEL_RESEND_S (the agent's deadman),
        "vel stop" on release (smooth ramp down). The loop outlives a short
        release (VEL_LINGER_S): pushing again, or through the dead zone to the
        other side, just continues the same jog session."""
        self.pending = True
        self.refresh_info()
        stop_sent, t_idle = True, None
        try:
            while self.pad_armed:
                action = self.pad_hold[0]
                if action and self._pad_latch is None:
                    t_idle = None
                    if not self._vel_on:               # (re)start the session
                        # (robot_request: refused while a command owns the arm; logs +
                        # notifies a failure)
                        r = await self.app.robot_request(self._vel_cmd(), motion=True, timeout=5)
                        if r is None or not r.get("ok"):
                            self._pad_latch = action      # until the stick is released
                            self.last = (r or {}).get("msg", "not started")
                            self.last_ok = False
                            self.refresh_info()
                            continue
                        self._vel_on = True
                        self.last, self.last_ok = r.get("msg", ""), True
                        self.refresh_info()
                    else:
                        await self.app.robot.send(self._vel_cmd())
                    stop_sent = False
                else:
                    if not stop_sent:
                        if self._vel_on:
                            await self.app.robot.send("vel stop")
                        stop_sent = True
                    t_idle = t_idle or time.time()
                    if time.time() - t_idle > VEL_LINGER_S:
                        break
                await asyncio.sleep(VEL_RESEND_S)
        finally:
            if not stop_sent and self._vel_on:
                await self.app.robot.send("vel stop")
            self.pending = False
            self.refresh_info()

    def vel_event(self, d: dict) -> None:
        """From the agent: the continuous jog was refused (look-ahead collision)
        or has ended."""
        st = d.get("state")
        if st == "refused":
            self._pad_latch = self.pad_hold[0]
            self.last, self.last_ok = d.get("msg", ""), False
            self.app.notify(d.get("msg", "refused"), severity="error", timeout=6)
        elif st == "end":
            self._vel_on = False
            if not d.get("ok"):
                self._pad_latch = self.pad_hold[0]
                self.last, self.last_ok = d.get("msg", ""), False
        self.refresh_info()

    async def action_ik(self, action: str) -> None:
        if self.pending:                     # key repeat while moving: dropped
            return
        axis, sign = IK_MAP[action]["base" if self.frame == "base" else "cam"]
        mm, deg = IK_STEPS[self.step_i]
        step = mm if axis in ("x", "y", "z") else deg
        self.pending = True
        self.refresh_info()
        try:
            r = await self.app.robot_request(f"move {self.frame} {axis} {sign} {step:g} {self.vel}",
                                             motion=True, timeout=30)
        finally:
            self.pending = False
        if r is not None and not r.get("busy"):
            self.last, self.last_ok = r.get("msg", ""), bool(r.get("ok"))
        self.refresh_info()

    def action_frame(self) -> None:
        frames = [f for f in IK_FRAMES if f != "probe" or probe_available()]
        cur = frames.index(self.frame) if self.frame in frames else -1
        self.frame = frames[(cur + 1) % len(frames)]
        if not probe_available() and cur == 0 and not getattr(self, "_probe_hinted", False):
            self._probe_hinted = True
            self.app.notify("Probe frame not offered: no probe tip calibration "
                            "(DATA/probe_calibration/output/tcp.json). Run the probe tip "
                            "calibration first.", severity="warning", timeout=6)
        self.refresh_info()

    def action_step(self, d: int) -> None:
        self.step_i = max(0, min(len(IK_STEPS) - 1, self.step_i + d))
        self.refresh_info()

    def action_vel(self, d: int) -> None:
        self.vel = max(5, min(30, self.vel + d))
        self.refresh_info()

    def action_stop(self) -> None:
        self.app.robot_stop()

    @on(Button.Pressed)
    async def _btn(self, ev: Button.Pressed) -> None:
        ev.stop()
        bid = ev.button.id or ""
        if bid == "pad-stop":
            self.action_stop()
        elif bid == "pad-frame":
            self.action_frame()
        elif bid == "pad-stepm":
            self.action_step(-1)
        elif bid == "pad-stepp":
            self.action_step(1)
        elif ev.button.name in IK_MAP:
            await self.action_ik(ev.button.name)
        self.focus()


class RobotTab(Horizontal):
    def compose(self) -> ComposeResult:
        with VerticalScroll(id="robot-left"):
            yield card(Static("", id="rstatus"), "Robot status", "live · robot agent")
            with card(Vertical(), "Power & mode"):
                with Horizontal(classes="row"):
                    yield Button("Enable", id="r-enable", variant="success", compact=True)
                    yield Button("Disable", id="r-disable", compact=True)
                    yield Button("Auto", id="r-auto", compact=True)
                    yield Button("Manual", id="r-manual", compact=True)
                    yield Button("Reset errors", id="r-reset", variant="warning", compact=True)
                with Horizontal(classes="row"):
                    yield Button("Drag ON", id="r-drag-on", variant="warning", compact=True,
                                 classes="motion")
                    yield Button("Drag OFF", id="r-drag-off", compact=True)
                    yield Label(f"[{MUTED}]drag = manual + enabled, arm free by hand[/]")
            with card(Vertical(), "Global speed", "override of every motion"):
                with Horizontal(classes="row"):
                    yield Button("−5", id="spd-m5", compact=True)
                    yield Static("–", id="speedval")
                    yield Button("+5", id="spd-p5", compact=True)
                    yield Input("", placeholder="1-100 ⏎", id="spd-in", compact=True,
                                restrict=r"[0-9]*", max_length=3)
                with Horizontal(classes="row"):
                    yield Label(f"[{MUTED}]presets[/]")
                    for v in (5, 10, 25, 50, 100):
                        yield Button(f"{v}%", id=f"spd-{v}", compact=True)
            with card(Vertical(), "Joint jog", "one step at 10 %, then stops"):
                with Horizontal(classes="row"):
                    yield Select([("joint", "joint"), ("base", "base"), ("tool", "tool")],
                                 value="joint", allow_blank=False, id="jframe", compact=True)
                    yield Select([(f"axis {i}", i) for i in range(1, 7)], value=6,
                                 allow_blank=False, id="jaxis", compact=True)
                    yield Input("2", id="jstep", compact=True, restrict=r"[0-9.]*",
                                tooltip="deg (joint, ≤10) or mm (base/tool, ≤20)")
                    yield Button(" − ", id="jog-minus", compact=True, classes="motion")
                    yield Button(" + ", id="jog-plus", compact=True, classes="motion")
            with card(Vertical(), "Saved poses", "DATA/poses.json"):
                yield OptionList(id="poses")
                with Horizontal(classes="row"):
                    yield Input("", placeholder="name", id="pose-name", compact=True)
                    yield Button("Save new", id="pose-new", variant="success", compact=True,
                                 tooltip="adds the current pose as a NEW entry (typed name, or "
                                         "<name>_2 … if taken): never replaces one")
                    yield Button("Save here", id="pose-save", compact=True,
                                 tooltip="saves the current pose under the typed name "
                                         "(asks before replacing an existing one)")
                    yield Button("Go to", id="pose-go", variant="warning",
                                 tooltip="plans a MoveJ at 10 %, collision-checked, then asks",
                                 compact=True, classes="motion")
                    yield Button("Rename", id="pose-ren", compact=True,
                                 tooltip="gives the highlighted pose the name typed on the left")
                    yield Button("Delete", id="pose-del", compact=True)
                # the acquisition's joint smoothing (acquisition.motion), shared with
                # the Run tab: Go to moves with it
                with Horizontal(classes="row", id="mv-row"):
                    yield Checkbox("smooth", value=True, id="mv-smooth", compact=True,
                                   tooltip="jerk-limited joint trajectory for Go to "
                                           "(acquisition.motion.smooth, as in the acquisition)")
                    yield Label("acc °/s²", classes="mv-lab")
                    yield Input("", id="mv-acc", compact=True, restrict=r"[0-9.]*",
                                tooltip="acquisition.motion.max_acc_deg_s2 — lower = gentler")
                    yield Label("jerk °/s³", classes="mv-lab")
                    yield Input("", id="mv-jerk", compact=True, restrict=r"[0-9.]*",
                                tooltip="acquisition.motion.max_jerk_deg_s3 — lower = smoother")
                    yield Static("", id="mv-state", classes="spacer")
        with VerticalScroll(id="robot-right"):
            yield card(JogPad(id="jogpad"), "Cartesian jog (IK)",
                       "planned + collision-checked before moving")
            from .touch_card import TouchCard
            yield card(TouchCard(id="touchcard"), "Probe touches",
                       "validation · tip on each target, robot state recorded")

    def on_mount(self) -> None:
        self.refresh_poses()
        self.sync_motion()
        self.show_status({"connected": False, "msg": "waiting for the robot agent…"})

    # ----------------------------------------------------------- status
    def show_status(self, r: dict) -> None:
        w = self.query_one("#rstatus", Static)
        if not r.get("connected"):
            w.update(f"[{ERR}]● not connected[/]  [b]{r.get('ip', '')}[/b]\n"
                     f"[{MUTED}]{r.get('msg', '')}[/]\n"
                     f"[{MUTED}]the agent retries every 3 s — nothing to do here once the "
                     "robot is on and the network is up[/]")
            self.query_one("#speedval", Static).update("–")
            return
        err = r.get("error") or [0, 0]
        alarms = [a for a in (f"[b {ERR}]E-STOP[/]" if r.get("estop") else "",
                              f"[b {ERR}]COLLISION[/]" if r.get("collision") else "",
                              f"[b {ERR}]error {err[0]}/{err[1]}[/]" if any(err) else "") if a]
        sp = r.get("speed")
        l1 = "   ".join([
            f"[b {OK}]● ENABLED[/]" if r.get("enabled") else f"[b {WARN}]○ DISABLED[/]",
            f"mode [b]{str(r.get('mode', '?')).upper()}[/b]",
            f"state [b]{r.get('state', '?')}[/b]",
            f"[b {WARN}]DRAG ON[/]" if r.get("drag") else f"[{MUTED}]drag off[/]",
            f"speed [b]{sp:g} %[/b]" if isinstance(sp, (int, float)) else "",
        ])
        l2 = ("   ".join(alarms) if alarms else f"[{OK}]no alarms[/]") + \
            f"   [{MUTED}]tool {r.get('tool')} · wobj {r.get('wobj')} · safety {r.get('safety')}" \
            f" · rtt {r.get('rtt_ms', '?')} ms[/]"
        j = r.get("joints") or []
        t = r.get("tcp") or []
        l3 = f"[{MUTED}]J  °  [/]" + " ".join(f"{v:8.2f}" for v in j)
        l4 = f"[{MUTED}]TCP   [/]" + " ".join(f"{v:8.1f}" for v in t[:3]) + "  mm  " + \
            " ".join(f"{v:7.1f}" for v in t[3:6]) + " °"
        w.update("\n".join((l1, l2, l3, l4)))
        self.query_one("#speedval", Static).update(
            f"{sp:g} %" if isinstance(sp, (int, float)) else "?")

    def set_blocked(self, reason: str) -> None:
        """Greys out what needs a connected robot (motion also while a command
        owns the arm). STOP is never disabled."""
        if getattr(self, "_blocked", None) == reason:
            return
        self._blocked = reason
        for b in self.query(Button):
            bid = b.id or ""
            if bid.startswith(("r-", "spd-", "jog-", "pose-go")) or b.has_class("motion"):
                b.disabled = bool(reason)
                b.tooltip = reason or None
        for b in self.query_one(JogPad).query(Button):
            if b.has_class("motion"):
                b.disabled = bool(reason)

    # ------------------------------------------------------------ poses
    def refresh_poses(self, select: str | None = None) -> None:
        ol = self.query_one("#poses", OptionList)
        ol.clear_options()
        poses = load_poses()
        for name, p in poses.items():
            j = p.get("joints") or []
            ol.add_option(Option(f"{name:18s} [{MUTED}]" + " ".join(f"{v:.0f}" for v in j)
                                 + f"  · {p.get('saved', '')}[/]", id=name))
        if not poses:
            ol.add_option(Option(f"[{MUTED}]no saved pose yet: jog the arm, type a name, "
                                 "Save new[/]", id="", disabled=True))
        elif select in poses:
            ol.highlighted = ol.get_option_index(select)

    # ---------------------------------------------------------- buttons
    @on(Button.Pressed)
    def _btn(self, ev: Button.Pressed) -> None:
        bid = ev.button.id or ""
        app = self.app
        if bid.startswith("r-"):
            ev.stop()
            action = bid[2:]
            if action == "drag-on":
                app.confirm("Drag teach: the arm is switched to MANUAL, enabled and made free "
                            "to move by hand.\nHold the arm. Continue?",
                            lambda: app.robot_cmd("drag-on", motion=True), yes="Drag ON")
            elif action == "disable":
                app.robot_cmd("disable", motion=False)
            else:
                app.robot_cmd(action, motion=action in ("enable",))
        elif bid.startswith("spd-"):
            ev.stop()
            cur = (app.robot.status or {}).get("speed")
            if bid in ("spd-m5", "spd-p5"):
                if not isinstance(cur, (int, float)):
                    app.notify("Speed unknown: robot not connected.", severity="warning")
                    return
                v = int(cur) + (5 if bid == "spd-p5" else -5)
            else:
                v = int(bid[4:])
            self.set_speed(v)
        elif bid in ("jog-minus", "jog-plus"):
            ev.stop()
            self._jog("+" if bid == "jog-plus" else "-")
        elif bid == "pose-new":
            ev.stop()
            self._save_pose(new=True)
        elif bid == "pose-save":
            ev.stop()
            self._save_pose()
        elif bid == "pose-go":
            ev.stop()
            self._go_pose()
        elif bid == "pose-ren":
            ev.stop()
            self._rename_pose()
        elif bid == "pose-del":
            ev.stop()
            name = self._highlighted_pose()
            if not name:
                return

            def delete():
                poses = load_poses()
                if poses.pop(name, None) is not None:
                    save_poses(poses)
                    self.refresh_poses()
                    self.app.notify(f"pose {name} deleted")
            self.app.confirm(f"Delete the saved pose [b]{name}[/b]?", delete, yes="Delete")

    def set_speed(self, v: int) -> None:
        v = max(1, min(100, int(v)))
        if v > 30:
            self.app.confirm(f"Global speed {v} %: every following motion (acquisition included) "
                             "runs this fast. Sure?", lambda: self.app.robot_cmd(f"speed {v}"),
                             yes=f"Set {v} %")
        else:
            self.app.robot_cmd(f"speed {v}")

    @on(Input.Submitted, "#spd-in")
    def _spd(self, ev: Input.Submitted) -> None:
        try:
            self.set_speed(int(ev.value))
        except ValueError:
            self.app.notify("Speed: a number 1-100.", severity="error")
        ev.input.value = ""

    def _jog(self, direction: str) -> None:
        frame = str(self.query_one("#jframe", Select).value)
        axis = str(self.query_one("#jaxis", Select).value)
        try:
            step = float(self.query_one("#jstep", Input).value)
        except ValueError:
            self.app.notify("Jog step must be a number.", severity="error")
            return
        if not 0 < step <= JOG_MAX[frame]:
            self.app.notify(f"Jog step must be in (0, {JOG_MAX[frame]:g}] for {frame}.",
                            severity="error")
            return
        self.app.robot_cmd(f"jog {frame} {axis} {direction} {step:g} 10", motion=True)

    def _highlighted_pose(self) -> str:
        ol = self.query_one("#poses", OptionList)
        if ol.highlighted is None:
            self.app.notify("Choose a saved pose first.")
            return ""
        return ol.get_option_at_index(ol.highlighted).id or ""

    @on(OptionList.OptionHighlighted, "#poses")
    def _pose_highlighted(self, ev: OptionList.OptionHighlighted) -> None:
        if ev.option.id:                     # its name is ready to edit for Rename
            self.query_one("#pose-name", Input).value = ev.option.id

    def _rename_pose(self) -> None:
        old = self._highlighted_pose()
        new = clean_name(self.query_one("#pose-name", Input).value)
        if not old:
            return
        if not new or new == old:
            self.app.notify("Type the new name on the left, then Rename.")
            return
        poses = load_poses()
        if new in poses:
            self.app.notify(f"a pose called {new} already exists", severity="warning")
            return
        # keep the order of the list
        poses = {(new if k == old else k): v for k, v in poses.items()}
        save_poses(poses)
        self.refresh_poses(select=new)
        self.app.notify(f"pose {old} renamed {new}")

    def _save_pose(self, new: bool = False) -> None:
        """new=True: always a new entry; a taken name gets _2, _3 … appended."""
        st = self.app.robot.status or {}
        if not st.get("connected") or not st.get("joints"):
            self.app.notify("Robot not connected: no pose to save.", severity="warning")
            return
        name = clean_name(self.query_one("#pose-name", Input).value) or \
            time.strftime("pose_%H%M%S")
        if new:
            taken = load_poses()
            import re
            base, k = (re.sub(r"_\d+$", "", name) if name in taken else name), 2
            while name in taken:
                name, k = f"{base}_{k}", k + 1
        entry = {"joints": st["joints"], "tcp": st.get("tcp"),
                 "saved": time.strftime("%Y-%m-%d %H:%M")}

        def write():
            poses = load_poses()
            poses[name] = entry
            save_poses(poses)
            self.refresh_poses(select=name)
            self.app.notify(f"pose {name} saved")
        if not new and name in load_poses():
            self.app.confirm(f"Replace the saved pose [b]{name}[/b] with the current one?",
                             write, yes="Replace")
        else:
            write()

    # ------------------------------------------------------ smoothing
    MV = {"mv-smooth": "acquisition.motion.smooth", "mv-acc": "acquisition.motion.max_acc_deg_s2",
          "mv-jerk": "acquisition.motion.max_jerk_deg_s3"}

    def motion_values(self) -> dict:
        """The smoothing the next Go to uses: TUI change, else default.yaml, else
        the acquisition's defaults (the same for both)."""
        from ..hw import _acq_import
        _acq_import()
        import acquire
        d = acquire.MOTION_DEFAULTS
        out = {}
        for wid, path in self.MV.items():
            v = self.app.value(path)
            out[path.rsplit(".", 1)[1]] = d[path.rsplit(".", 1)[1]] if v is None else v
        return acquire.motion_cfg({"motion": out})

    def sync_motion(self) -> None:
        """Shows the current values (also after a change in the Run tab)."""
        try:
            m = self.motion_values()
        except Exception:
            return
        self._syncing = True
        try:
            self.query_one("#mv-smooth", Checkbox).value = bool(m["smooth"])
            for wid, key in (("mv-acc", "max_acc_deg_s2"), ("mv-jerk", "max_jerk_deg_s3")):
                w = self.query_one(f"#{wid}", Input)
                if not w.has_focus:
                    w.value = f"{m[key]:g}"
            changed = any(p in self.app.overrides for p in self.MV.values())
            self.query_one("#mv-row").set_class(changed, "changed")
            self.query_one("#mv-state", Static).update(
                f"[{WARN}]changed (not saved)[/]" if changed else "")
        finally:
            self._syncing = False

    def on_show(self) -> None:
        self.sync_motion()

    @on(Checkbox.Changed, "#mv-smooth")
    def _mv_smooth(self, ev: Checkbox.Changed) -> None:
        if not getattr(self, "_syncing", False):
            self.app.set_override(self.MV["mv-smooth"], bool(ev.value))
            self.sync_motion()

    @on(Input.Changed, "#mv-acc, #mv-jerk")
    def _mv_num(self, ev: Input.Changed) -> None:
        if getattr(self, "_syncing", False):
            return
        f = schema.field_for(self.MV[ev.input.id])
        try:
            v = schema.coerce(f.kind, ev.value, f.lo, f.hi)
        except (ValueError, TypeError):
            ev.input.set_class(True, "-invalid")
            return
        ev.input.set_class(False, "-invalid")
        self.app.set_override(f.path, v)
        self.sync_motion()

    def _go_pose(self) -> None:
        name = self._highlighted_pose()
        p = load_poses().get(name)
        if not p:
            return
        q = " ".join(f"{v:.3f}" for v in p["joints"])
        m = self.motion_values()
        sm = f"{int(m['smooth'])} {m['max_acc_deg_s2']:g} {m['max_jerk_deg_s3']:g}"

        async def go():
            plan = await self.app.robot_request(f"planj {q} 10 {sm}", motion=True)
            if plan is None or not plan.get("ok"):
                return
            how = (f"smooth: acc ≤ {m['max_acc_deg_s2']:g} °/s², jerk ≤ "
                   f"{m['max_jerk_deg_s3']:g} °/s³" if m["smooth"] else "smoothing off")
            self.app.confirm(f"MoveJ to [b]{name}[/b] at 10 % ({how}): {plan.get('msg')}."
                             "\nArea clear?",
                             lambda: self.app.robot_cmd(f"movej {q} 10 {sm}", motion=True,
                                                        timeout=120),
                             yes="Move")
        self.app.run_worker(go(), group="robot")
