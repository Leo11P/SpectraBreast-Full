"""One robot state stream for every process on this PC.

The Fairino controller sends its real-time state (port 20005, CNDE: joints,
TCP, enable, mode, E-stop, motion done, ...) to ONE client only: a second
``Robot.RPC`` gets no packets and its ``robot_state_pkg`` stays all zeros —
joints 0°, "disabled", "motion done" — which is wrong in the viewer and
dangerous for anything that moves from it (a "go back to the start pose"
would be a MoveJ to all zeros).

``connect(ip)`` replaces ``Robot.RPC(ip)``:

* if no process on this PC holds the stream, it opens it normally and becomes
  the **owner**: it re-sends every state packet on 127.0.0.1:47250 to the
  processes that subscribe;
* if another process owns it, the new RPC skips the doomed CNDE connect (3 s
  timeout) and is **fed from the owner**: the packets are copied into its
  ``robot_state_pkg``, so all the existing code reads real values;
* if the owner goes away, a subscriber tries the controller itself and takes
  over (it becomes the owner);
* with ``need_state=True`` (default) it refuses to return an RPC whose state is
  not live within ``timeout`` — nothing can then move from zeros.

XML-RPC commands (port 20003) are not affected: the controller accepts many.
``state_age(rpc)`` tells how old the newest state packet is (s).
"""
from __future__ import annotations

import ctypes
import socket
import struct
import sys
import threading
import time
from pathlib import Path

PORT = 47250
_MAGIC = b"SPX1"
_HDR = struct.Struct("!4sd")
_LOCK = threading.Lock()


class NoRobotState(RuntimeError):
    pass


def _robot_mod():
    p = str(Path(__file__).resolve().parent / "acquisition" / "fairino")
    if p not in sys.path:
        sys.path.insert(0, p)
    import Robot
    return Robot


def owner_alive(timeout: float = 0.15) -> bool:
    """Does a process on this PC already share the robot state?"""
    s = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    try:
        s.settimeout(timeout)
        s.sendto(b"ping", ("127.0.0.1", PORT))
        return s.recv(16) == b"pong"
    except OSError:
        return False
    finally:
        s.close()


class _Link:
    """Owner (publisher) or subscriber role of one RPC; switches owner on failover."""

    def __init__(self, rpc, ip: str):
        self.rpc, self.ip = rpc, ip
        self.role = "none"
        self.t_last = 0.0                 # newest packet (own CNDE or relay)
        self.stop = threading.Event()
        self.thread: threading.Thread | None = None

    # ---------------------------------------------------------- helpers
    def _pkg(self):
        return getattr(self.rpc, "robot_state_pkg", None)

    def own_cnde_live(self) -> bool:
        c = getattr(self.rpc, "_cnde_client", None)
        t = getattr(c, "_recv_thread", None)
        return bool(c and getattr(c, "_robot_state_run_flag", False) and t and t.is_alive())

    def start(self, role: str) -> None:
        self.role = role
        self.thread = threading.Thread(target=self._run, name=f"robot-link-{role}", daemon=True)
        self.thread.start()

    def _run(self) -> None:
        while not self.stop.is_set() and self._pkg() is not None:
            if self.role == "owner":
                self._publish()
            else:
                self._subscribe()

    # ---------------------------------------------------------- owner
    def _publish(self) -> None:
        srv = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        try:
            srv.bind(("127.0.0.1", PORT))
        except OSError:                   # another owner appeared: follow it
            srv.close()
            self.role = "sub"
            return
        srv.settimeout(0.008)             # the CNDE period
        subs: dict[tuple, float] = {}
        try:
            while not self.stop.is_set():
                pkg = self._pkg()
                if pkg is None:
                    return
                try:
                    msg, addr = srv.recvfrom(64)
                    if msg == b"ping":
                        srv.sendto(b"pong", addr)
                    elif msg == b"sub":
                        subs[addr] = time.time() + 3.0
                except socket.timeout:
                    pass
                except OSError:
                    pass
                if not self.own_cnde_live():
                    continue              # nothing true to share (SDK reconnects)
                self.t_last = time.time()
                now = self.t_last
                data = _HDR.pack(_MAGIC, now) + bytes(pkg)
                for a, exp in list(subs.items()):
                    if exp < now:
                        subs.pop(a, None)
                        continue
                    try:
                        srv.sendto(data, a)
                    except OSError:
                        subs.pop(a, None)
        finally:
            srv.close()

    # ---------------------------------------------------------- subscriber
    def _subscribe(self) -> None:
        s = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        s.setsockopt(socket.SOL_SOCKET, socket.SO_RCVBUF, 1 << 20)
        s.settimeout(0.5)
        t_sub, t_start = 0.0, time.time()
        try:
            while not self.stop.is_set():
                pkg = self._pkg()
                if pkg is None:
                    return
                now = time.time()
                if now - t_sub > 1.0:
                    try:
                        s.sendto(b"sub", ("127.0.0.1", PORT))
                    except OSError:
                        pass
                    t_sub = now
                try:
                    data = s.recv(65536)
                    size = ctypes.sizeof(pkg)
                    if len(data) == _HDR.size + size and data[:4] == _MAGIC:
                        ctypes.memmove(ctypes.addressof(pkg), data[_HDR.size:], size)
                        self.t_last = time.time()
                except (socket.timeout, OSError):
                    pass
                if time.time() - max(self.t_last, t_start) > 1.5 and not owner_alive():
                    if self._take_over():
                        return            # _run continues as owner
                    t_start = time.time()
        finally:
            s.close()

    def _take_over(self) -> bool:
        """The owner is gone: open the controller stream ourselves."""
        c = getattr(self.rpc, "_cnde_client", None)
        if c is None:
            return False
        try:
            ok = c.connect(self.ip, 20005) == 0
        except Exception:
            ok = False
        if ok:
            self.role = "owner"
        return ok


def state_age(rpc) -> float:
    """Seconds since the newest robot state packet (inf if never)."""
    link = getattr(rpc, "_spectra_link", None)
    if link is None:
        return float("inf")
    if link.role == "owner" and link.own_cnde_live():
        return 0.0
    return time.time() - link.t_last if link.t_last else float("inf")


def connect(ip: str, *, need_state: bool = True, timeout: float = 2.5, robot_module=None):
    """``Robot.RPC(ip)`` with a live state stream (own or shared). Raises
    NoRobotState if ``need_state`` and no state arrives within ``timeout``."""
    Robot = robot_module or _robot_mod()
    shared = owner_alive()
    if not shared:                        # global speed % is not in the SDK's default packet
        try:
            Robot.AddRobotRealtimeState([Robot.RobotState.SpeedScaleManual,
                                         Robot.RobotState.SpeedScaleAuto], ip)
        except Exception:
            pass
    with _LOCK:
        orig = Robot.FRCNDEClient.connect
        if shared:                        # the controller would not answer us anyway
            Robot.FRCNDEClient.connect = lambda self, *a, **k: -5
        try:
            rpc = Robot.RPC(ip)
        finally:
            Robot.FRCNDEClient.connect = orig
    Robot.RPC.is_connect = True
    link = _Link(rpc, ip)
    rpc._spectra_link = link
    if not shared and link.own_cnde_live():
        link.start("owner")
    else:
        link.start("sub")
    close = rpc.CloseRPC

    def close_and_unlink():
        link.stop.set()
        return close()
    rpc.CloseRPC = close_and_unlink

    if need_state:
        t0 = time.time()
        while state_age(rpc) > 0.5 and time.time() - t0 < timeout:
            time.sleep(0.02)
        if state_age(rpc) > 0.5:
            try:
                rpc.CloseRPC()
            except Exception:
                pass
            raise NoRobotState(
                f"robot {ip}: no real-time state (port 20005). The controller sends it to "
                "one client only; no process here shares it and the controller did not "
                "answer — is another PC / program connected to the robot?")
    return rpc


def role(rpc) -> str:
    link = getattr(rpc, "_spectra_link", None)
    return link.role if link else "none"
