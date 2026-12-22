"""Game controller (PS4 DualShock 4, or any SDL game controller) for the TUI's
Cartesian IK jog.

    python -I spectra/gamepad.py          # agent for the TUI: __JSON__ lines on stdout
    python -I spectra/gamepad.py --test   # readable events: check the mapping, no robot

Run it as a script, not `-m spectra.gamepad`: importing the spectra package
loads OpenCV, whose bundled SDL2 clashes with pygame's (two copies of the same
Objective-C classes on macOS). This file imports nothing from spectra.

The TUI runs this as a helper process (spectra/tui/procs.py GamepadAgent) and
decides what moves; this process only reads the controller (SDL's standard
controller mapping, so the buttons have the same names over USB and Bluetooth,
on macOS, Linux and Windows) and reports:

  {"type": "pad", "connected": bool, "name": str, "msg": str}   on change / every 2 s
  {"type": "hold", "action": "forward" | ... | null, "mag": 0..1}
        the motion held now (the strongest input wins), on every change
  {"type": "button", "name": "arm" | "stop" | "frame" | "step+" | "step-"
                             | "speed+" | "speed-" | "record" | "next"
                             | "view" | "drag" | "gspeed+" | "gspeed-"}   on press

Mapping (PS4 names). Insertion forward / back (along the probe / tool axis)
is ALWAYS on L1 / L2. View frame (TUI: where you look at the robot from):
  left stick   in the base plane, as you see it (↑ = away from you, top view:
               toward the top of the screen)
  d-pad        the same, slow (NUDGE) — d-pad step / speed do not apply there
  R1 / R2      up / down along base Z (R2 pressure = speed)
  right stick  pitch / yaw about the tool tip, tool axes
  L1 / L2      insertion forward / back (L2 pressure = speed)
Other frames:
  left stick   ↑ ↓ up / down            ← → left / right
  right stick  ↑ ↓ pitch ↑ / pitch ↓    ← → yaw ← / yaw →
  L1 / L2      insertion forward / back (L2 pressure = speed)
  R1 / R2      roll − / roll + (R2 pressure = speed)
  OPTIONS      arm / disarm the controller (nothing moves until armed)
  SHARE        next view (left / front / right / top: the jog frame follows)
  touchpad     drag mode: press twice to turn ON, once to turn OFF
  ✕ (cross)    STOP                     △ (triangle) next frame
  □ (square)   record a probe touch     ○ (circle)   next touch target
  d-pad ← →    step − / +               d-pad ↑ ↓   jog speed + / −  (not in view)
  L3 / R3      global speed − / + 5 % (stick clicks; the controller stops at 30 %)

stdin: "armed 1|0" (light bar + rumble feedback), "quit".
"""
from __future__ import annotations

import json
import os
import queue
import sys
import threading
import time

DEADZONE = 0.25           # sticks: ignored below this deflection
TRIGGER_MIN = 0.10        # L2 / R2: ignored below this pressure
MAG_STEP = 0.1            # "hold" is re-sent when the magnitude changes this much
POLL_S = 0.02

# (SDL controller axis name, sign of the deflection) -> motion action of the jog pad
STICKS = [
    ("LEFTY", -1, "up"), ("LEFTY", +1, "down"),
    ("LEFTX", -1, "left"), ("LEFTX", +1, "right"),
    ("RIGHTY", -1, "pitch+"), ("RIGHTY", +1, "pitch-"),
    ("RIGHTX", -1, "yaw-"), ("RIGHTX", +1, "yaw+"),
]
# r1 / r2 / dp-*: raw names, the TUI decides by frame (view frame: up / down along
# base Z and a slow nudge in the base plane; other frames: roll, and nothing)
TRIGGERS = [("TRIGGERLEFT", "back"), ("TRIGGERRIGHT", "r2")]
SHOULDERS = [("LEFTSHOULDER", "forward"), ("RIGHTSHOULDER", "r1")]
DPAD_HOLD = [("DPAD_UP", "dp-up"), ("DPAD_DOWN", "dp-down"),
             ("DPAD_LEFT", "dp-left"), ("DPAD_RIGHT", "dp-right")]
NUDGE = 0.3               # magnitude of a held d-pad arrow (fine positioning)
BUTTONS = [("START", "arm"), ("A", "stop"), ("Y", "frame"), ("X", "record"), ("B", "next"),
           ("DPAD_LEFT", "step-"), ("DPAD_RIGHT", "step+"),
           ("DPAD_UP", "speed+"), ("DPAD_DOWN", "speed-"),
           ("BACK", "view"), ("TOUCHPAD", "drag"),
           ("LEFTSTICK", "gspeed-"), ("RIGHTSTICK", "gspeed+")]
# no pygame constant for these (SDL_GameControllerButton values, SDL >= 2.0.14)
RAW_BUTTONS = {"TOUCHPAD": 20}
LED_ARMED, LED_IDLE = (255, 120, 0), (0, 60, 255)      # amber like the TUI's jog banner


def _scaled(v: float, dz: float) -> float:
    """0 inside the dead zone, then 0..1."""
    v = abs(v)
    return 0.0 if v < dz else min(1.0, (v - dz) / (1.0 - dz))


def motion(axes: dict, buttons: dict) -> tuple[str | None, float]:
    """The strongest motion input held: (action, magnitude 0..1), or (None, 0)."""
    best, mag = None, 0.0
    for axis, sign, action in STICKS:
        v = axes.get(axis, 0.0)
        m = _scaled(v, DEADZONE) if v * sign > 0 else 0.0
        if m > mag:
            best, mag = action, m
    for axis, action in TRIGGERS:
        m = _scaled(axes.get(axis, 0.0), TRIGGER_MIN)
        if m > mag:
            best, mag = action, m
    for btn, action in SHOULDERS:
        if buttons.get(btn) and mag < 1.0:
            best, mag = action, 1.0
    for btn, action in DPAD_HOLD:
        if buttons.get(btn) and mag < NUDGE:
            best, mag = action, NUDGE
    return best, round(mag, 2)


class Pad:
    def __init__(self, out):
        os.environ.setdefault("PYGAME_HIDE_SUPPORT_PROMPT", "1")
        os.environ.setdefault("SDL_VIDEODRIVER", "dummy")
        # no window of ours has the focus: read the controller anyway
        os.environ.setdefault("SDL_JOYSTICK_ALLOW_BACKGROUND_EVENTS", "1")
        # SDL catches SIGINT / SIGTERM by default (turns them into a quit event):
        # then neither Ctrl-C nor the TUI's terminate would stop this process
        os.environ["SDL_NO_SIGNAL_HANDLERS"] = "1"
        import pygame
        from pygame._sdl2 import controller
        self.pg, self.C, self.out = pygame, controller, out
        pygame.init()
        controller.init()
        self.ctl = None
        self.name = ""
        self.axes_ids = {n: getattr(pygame, f"CONTROLLER_AXIS_{n}")
                         for n in {a for a, *_ in STICKS} | {a for a, _ in TRIGGERS}}
        self.btn_ids = {n: getattr(pygame, f"CONTROLLER_BUTTON_{n}", RAW_BUTTONS.get(n))
                        for n in {b for b, _ in SHOULDERS} | {b for b, _ in BUTTONS}
                        | {b for b, _ in DPAD_HOLD}}
        self.btn_ids = {n: i for n, i in self.btn_ids.items() if i is not None}
        self.prev_btn: dict[str, bool] = {}
        self.hold: tuple[str | None, float] = (None, 0.0)
        self.armed = False

    # ------------------------------------------------------------ device
    def _open(self) -> None:
        if self.ctl is not None and self.ctl.attached():
            return
        if self.ctl is not None:
            self._lost("controller disconnected")
        for i in range(self.C.get_count()):
            try:
                self.ctl = self.C.Controller(i)
                self.name = self.ctl.name or f"controller {i}"
                self.prev_btn = {}
                self.out({"type": "pad", "connected": True, "name": self.name,
                          "msg": f"{self.name} connected"})
                self.feedback()
                return
            except Exception as e:                       # e.g. busy, no mapping
                self.ctl = None
                self.out({"type": "pad", "connected": False, "name": "",
                          "msg": f"controller {i} not usable: {e}"})

    def _lost(self, why: str) -> None:
        self.ctl, self.name = None, ""
        if self.hold[0] is not None:
            self.hold = (None, 0.0)
            self.out({"type": "hold", "action": None, "mag": 0.0})
        self.out({"type": "pad", "connected": False, "name": "", "msg": why})

    def feedback(self) -> None:
        if self.ctl is None:
            return
        try:
            self.ctl.set_led(LED_ARMED if self.armed else LED_IDLE)
        except Exception:
            pass
        try:
            self.ctl.rumble(0.4, 0.4, 120 if self.armed else 60)
        except Exception:
            pass

    # -------------------------------------------------------------- poll
    def poll(self) -> None:
        for ev in self.pg.event.get():
            if ev.type == self.pg.QUIT:
                raise KeyboardInterrupt
            # CONTROLLERDEVICEADDED / REMOVED: handled by _open below
        self._open()
        if self.ctl is None:
            return
        try:
            axes = {n: self.ctl.get_axis(i) / 32767.0 for n, i in self.axes_ids.items()}
            btn = {}
            for n, i in self.btn_ids.items():
                try:
                    btn[n] = bool(self.ctl.get_button(i))
                except Exception:
                    if n not in RAW_BUTTONS:     # a raw id this SDL / pad lacks: ignored
                        raise
                    btn[n] = False
        except Exception as e:
            self._lost(f"controller read failed: {e}")
            return
        for b, name in BUTTONS:                          # presses (edges)
            if btn.get(b) and not self.prev_btn.get(b):
                self.out({"type": "button", "name": name})
        self.prev_btn = btn
        h = motion(axes, btn)
        if h[0] != self.hold[0] or abs(h[1] - self.hold[1]) >= MAG_STEP:
            self.hold = h
            self.out({"type": "hold", "action": h[0], "mag": h[1]})


def _stdin_reader(q: "queue.Queue[str]") -> None:
    for line in sys.stdin:
        q.put(line.strip())
    q.put("quit")


def main(argv=None) -> int:
    import argparse
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--test", action="store_true", help="print readable events (mapping check)")
    a = ap.parse_args(argv)

    def out(d):
        if a.test:
            print(time.strftime("%H:%M:%S"), " ".join(f"{k}={v}" for k, v in d.items()
                                                       if k != "type"), f"[{d['type']}]",
                  flush=True)
        else:
            print("__JSON__" + json.dumps(d), flush=True)

    cmds: "queue.Queue[str]" = queue.Queue()
    if not a.test:
        threading.Thread(target=_stdin_reader, args=(cmds,), daemon=True).start()
    try:
        pad = Pad(out)
    except ImportError:
        out({"type": "pad", "connected": False, "name": "", "unavailable": True,
             "msg": "pygame-ce not installed: uv sync --extra acquisition"})
        # stay alive (no restart loop in the TUI) until told to quit
        if not a.test:
            while cmds.get() != "quit":
                pass
        return 0
    out({"type": "pad", "connected": False, "name": "", "msg": "waiting for a controller"})
    last_beat = 0.0
    try:
        while True:
            while not cmds.empty():
                c = cmds.get_nowait().split()
                if not c:
                    continue
                if c[0] == "quit":
                    return 0
                if c[0] == "armed" and len(c) == 2:
                    pad.armed = c[1] == "1"
                    pad.feedback()
            pad.poll()
            if not a.test and time.time() - last_beat > 2.0:
                last_beat = time.time()
                out({"type": "pad", "connected": pad.ctl is not None, "name": pad.name,
                     "msg": "", "beat": True})
            time.sleep(POLL_S)
    except KeyboardInterrupt:
        return 0
    finally:
        if pad.ctl is not None:
            try:
                pad.ctl.set_led(LED_IDLE)
            except Exception:
                pass


if __name__ == "__main__":
    sys.exit(main())
