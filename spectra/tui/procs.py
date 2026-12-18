"""The processes the TUI owns, all as asyncio subprocesses of
`python -m ...` run from the repo root:

* CommandRunner  — THE pipeline command (one at a time: the camera streams to
  one program and the arm obeys one master). Streams its output line by line,
  parses `__PHASE__` / `__JSON__` / `__TEST__` lines, Ctrl-C on request.
* LineAgent      — a long-lived helper driven through stdin/stdout JSON lines,
  restarted with back-off when it dies:
    RobotAgent   `python -m spectra.hw agent`      status stream + commands
    ViewerAgent  `python -m spectra.live_viewer --control`  Rerun + camera
"""
from __future__ import annotations

import asyncio
import itertools
import json
import sys
import time
from pathlib import Path
from typing import Callable

from ..oscompat import child_env, group_kwargs, signal_group

REPO = Path(__file__).resolve().parents[2]


def _env(**extra) -> dict:
    return child_env(**extra)


def _killpg(proc, how: str) -> None:
    """Ctrl-C ('int') / 'term' / 'kill' to the child's whole process group
    (POSIX session, or Windows process group: see spectra/oscompat.py)."""
    signal_group(proc, how)


# ============================================================ command runner
class CommandRunner:
    """One command at a time. `run()` refuses (returns None) while busy:
    no worker is ever cancelled behind the back of its subprocess."""

    def __init__(self):
        self.proc: asyncio.subprocess.Process | None = None
        self.title = ""
        self.t0 = 0.0
        self.argv: list[str] = []

    @property
    def busy(self) -> bool:
        return self.proc is not None and self.proc.returncode is None

    async def run(self, argv: list[str], title: str, *, env: dict | None = None,
                  on_line: Callable[[str], None], on_phase: Callable[[dict], None] = None,
                  on_json: Callable[[dict], None] = None,
                  on_test: Callable[[dict], None] = None) -> int | None:
        if self.busy:
            return None
        self.title, self.t0, self.argv = title, time.time(), list(argv)
        try:
            self.proc = await asyncio.create_subprocess_exec(
                *argv, cwd=str(REPO), env=env or _env(), stdin=asyncio.subprocess.PIPE,
                stdout=asyncio.subprocess.PIPE, stderr=asyncio.subprocess.STDOUT,
                **group_kwargs())
        except Exception as e:
            on_line(f"cannot start {argv[0]}: {e}")
            self.title = ""
            return -1
        buf = b""
        try:
            while True:
                chunk = await self.proc.stdout.read(4096)
                if not chunk:
                    break
                buf += chunk
                *lines, buf = buf.replace(b"\r\n", b"\n").replace(b"\r", b"\n").split(b"\n")
                for raw in lines:
                    self._dispatch(raw.decode(errors="replace"), on_line, on_phase, on_json, on_test)
            if buf.strip():
                self._dispatch(buf.decode(errors="replace"), on_line, on_phase, on_json, on_test)
            return await self.proc.wait()
        finally:
            self.title = ""

    @staticmethod
    def _dispatch(line, on_line, on_phase, on_json, on_test):
        for tag, cb in (("__PHASE__", on_phase), ("__JSON__", on_json), ("__TEST__", on_test)):
            if line.startswith(tag):
                if cb is not None:
                    try:
                        cb(json.loads(line[len(tag):]))
                    except ValueError:
                        pass
                return
        if line.strip():
            on_line(line)

    async def send(self, text: str) -> bool:
        p = self.proc
        if not self.busy or p.stdin is None:
            return False
        p.stdin.write((text + "\n").encode())
        await p.stdin.drain()
        return True

    def interrupt(self) -> bool:
        """Ctrl-C to the whole process group of the command."""
        if not self.busy:
            return False
        _killpg(self.proc, "int")
        return True

    def kill(self) -> None:
        _killpg(self.proc, "kill")


# ====================================================== long-lived helpers
class LineAgent:
    """A helper process restarted with back-off. Subclasses set `argv` and
    handle `on_json` / `on_text`. `request()` sends "ID CMD" and awaits the
    `{"type":"reply","id":ID}` line."""

    name = "agent"

    def __init__(self, on_text: Callable[[str, str], None]):
        self.on_text = on_text                # (source, line)
        self.proc: asyncio.subprocess.Process | None = None
        self._ids = itertools.count(1)
        self._waiting: dict[str, asyncio.Future] = {}
        self._task: asyncio.Task | None = None
        self.enabled = True
        self.restarts = 0
        self.last_exit: int | None = None
        self.started_at = 0.0

    def argv(self) -> list[str]:
        raise NotImplementedError

    @property
    def alive(self) -> bool:
        return self.proc is not None and self.proc.returncode is None

    def start(self) -> None:
        self.enabled = True
        if self._task is None or self._task.done():
            self._task = asyncio.get_running_loop().create_task(self._supervise())

    async def _supervise(self) -> None:
        backoff = 1.0
        while self.enabled:
            self.started_at = time.time()
            try:
                self.proc = await asyncio.create_subprocess_exec(
                    *self.argv(), cwd=str(REPO), env=self.env(),
                    stdin=asyncio.subprocess.PIPE, stdout=asyncio.subprocess.PIPE,
                    stderr=asyncio.subprocess.STDOUT, **group_kwargs())
            except Exception as e:
                self.on_text(self.name, f"cannot start: {e}")
                await asyncio.sleep(5)
                continue
            self.on_started()
            while True:
                raw = await self.proc.stdout.readline()
                if not raw:
                    break
                line = raw.decode(errors="replace").rstrip()
                if line.startswith("__JSON__"):
                    try:
                        d = json.loads(line[8:])
                    except ValueError:
                        continue
                    if d.get("type") == "reply" and str(d.get("id")) in self._waiting:
                        fut = self._waiting.pop(str(d.get("id")))
                        if not fut.done():
                            fut.set_result(d)
                    self.on_json(d)
                elif line.strip():
                    self.on_text(self.name, line)
            self.last_exit = await self.proc.wait()
            for fut in self._waiting.values():
                if not fut.done():
                    fut.set_result({"ok": False, "msg": f"{self.name} exited"})
            self._waiting.clear()
            self.on_stopped(self.last_exit)
            if not self.enabled:
                break
            self.restarts += 1
            # quick crash -> wait longer before the next try
            backoff = min(30.0, backoff * 2) if time.time() - self.started_at < 10 else 1.0
            await asyncio.sleep(backoff)

    def env(self) -> dict:
        return _env()

    def on_started(self) -> None:
        pass

    def on_stopped(self, rc) -> None:
        pass

    def on_json(self, d: dict) -> None:
        pass

    async def send(self, text: str) -> bool:
        if not self.alive or self.proc.stdin is None:
            return False
        try:
            self.proc.stdin.write((text + "\n").encode())
            await self.proc.stdin.drain()
            return True
        except (BrokenPipeError, ConnectionResetError):
            return False

    async def request(self, cmd: str, timeout: float = 20.0) -> dict:
        if not self.alive:
            return {"ok": False, "msg": f"{self.name} not running"}
        cid = str(next(self._ids))
        fut = asyncio.get_running_loop().create_future()
        self._waiting[cid] = fut
        if not await self.send(f"{cid} {cmd}"):
            self._waiting.pop(cid, None)
            return {"ok": False, "msg": f"{self.name} not running"}
        try:
            return await asyncio.wait_for(fut, timeout)
        except asyncio.TimeoutError:
            self._waiting.pop(cid, None)
            return {"ok": False, "msg": f"{self.name}: no answer to {cmd!r} in {timeout:.0f}s"}

    async def stop(self, wait: float = 3.0) -> None:
        self.enabled = False
        if self.alive:
            await self.send("quit")
            try:
                await asyncio.wait_for(self.proc.wait(), wait)
            except asyncio.TimeoutError:
                _killpg(self.proc, "term")
        if self._task is not None:
            self._task.cancel()


class RobotAgent(LineAgent):
    name = "robot"

    def __init__(self, on_text, on_status, on_event):
        super().__init__(on_text)
        self.on_status, self.on_event = on_status, on_event
        self.status: dict = {"connected": False, "msg": "starting…"}
        self.t_status = 0.0

    def argv(self):
        return [sys.executable, "-m", "spectra.hw", "agent"]

    def on_json(self, d):
        t = d.get("type")
        if t == "status":
            self.status, self.t_status = d, time.time()
            self.on_status(d)
        elif t in ("event", "reply", "vel"):
            self.on_event(d)

    def on_stopped(self, rc):
        self.status = {"connected": False, "msg": f"robot agent exited ({rc}); restarting"}
        self.on_status(self.status)

    @property
    def connected(self) -> bool:
        return bool(self.status.get("connected")) and time.time() - self.t_status < 3.0


class ViewerAgent(LineAgent):
    name = "viewer"

    def __init__(self, on_text, on_stats):
        super().__init__(on_text)
        self.on_stats = on_stats
        self.stats: dict = {}
        self.t_stats = 0.0
        # The live viewer does NOT hold the camera unless asked (ctrl+l in the
        # TUI): the camera stays free for commands, Vimba X Viewer, other tools.
        self.live_camera = False
        self.camera_paused = True

    def argv(self):
        return [sys.executable, "-m", "spectra.live_viewer", "--control"] + (
            ["--camera-paused"] if self.camera_paused else [])

    def on_json(self, d):
        if d.get("type") == "stats":
            self.stats, self.t_stats = d, time.time()
            self.on_stats(d)

    def on_stopped(self, rc):
        self.stats = {}
        self.on_stats({})

    @property
    def streaming_robot(self) -> bool:
        return self.alive and self.stats.get("robot") == "streaming"

    async def pause_camera(self) -> dict:
        self.camera_paused = True                  # also if it restarts meanwhile
        if not self.alive:
            return {"ok": True, "msg": "viewer not running"}
        return await self.request("camera pause", timeout=12)

    async def resume_camera(self) -> dict:
        """Gives the camera back to the live view, only if the live camera is on."""
        if not self.live_camera:
            return {"ok": True, "msg": "camera left free (live camera off, ctrl+l turns it on)"}
        self.camera_paused = False
        if not self.alive:
            return {"ok": True, "msg": "viewer not running"}
        return await self.request("camera resume", timeout=5)


class GamepadAgent(LineAgent):
    """`python -I spectra/gamepad.py`: reads the PS4 / game controller and
    reports held motions + button presses; the JogPad decides what moves.
    Run as a script (not -m): the spectra package would load OpenCV's SDL2
    next to pygame's (see spectra/gamepad.py)."""
    name = "gamepad"

    def __init__(self, on_text, on_pad):
        super().__init__(on_text)
        self.on_pad = on_pad
        self.connected = False
        self.pad_name = ""
        self.msg = "starting…"
        self.unavailable = False

    def argv(self):
        return [sys.executable, "-I", str(REPO / "spectra" / "gamepad.py")]

    def on_json(self, d):
        if d.get("type") == "pad":
            changed = (bool(d.get("connected")) != self.connected
                       or d.get("name", "") != self.pad_name)
            self.connected, self.pad_name = bool(d.get("connected")), d.get("name", "")
            self.unavailable = bool(d.get("unavailable"))
            if d.get("msg"):
                self.msg = d["msg"]
            if d.get("beat") and not changed:
                return
        self.on_pad(d)

    def on_stopped(self, rc):
        self.connected, self.pad_name, self.msg = False, "", f"gamepad helper exited ({rc})"
        self.on_pad({"type": "pad", "connected": False, "name": "", "msg": self.msg})
        self.on_pad({"type": "hold", "action": None, "mag": 0.0})

    async def set_armed(self, on: bool) -> None:
        await self.send(f"armed {1 if on else 0}")
