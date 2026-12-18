"""What differs between macOS, Ubuntu and Windows for the robot-cell tools.

* child processes: one process group per command, so Ctrl-C / STOP reaches the
  command *and* what it started (POSIX: a new session + killpg; Windows: a new
  process group + CTRL_BREAK_EVENT, turned into KeyboardInterrupt by
  ``install_windows_stdio_and_break``, and ``taskkill /T`` for a hard kill);
* UTF-8 everywhere: the Fairino SDK prints Chinese, which a Windows Python
  writing to a pipe (cp1252) cannot encode, and the parent decodes UTF-8;
* "is this PC on the robot's / camera's subnet?": answered by the OS routing
  table (a UDP socket "connected" to the device sends nothing), no ifconfig;
* how to fix the network, per OS.
"""
from __future__ import annotations

import os
import signal
import socket
import subprocess
import sys
import threading

WINDOWS = sys.platform == "win32"
MACOS = sys.platform == "darwin"
LINUX = sys.platform.startswith("linux")


# ------------------------------------------------------------- stdio / signals
def install_windows_stdio_and_break() -> None:
    """Windows only, no-op elsewhere: UTF-8 stdout/stderr when they are pipes
    or files, and CTRL_BREAK (what the TUI sends for Ctrl-C) -> KeyboardInterrupt."""
    if not WINDOWS:
        return
    for name in ("stdout", "stderr"):
        s = getattr(sys, name, None)
        enc = (getattr(s, "encoding", "") or "").lower().replace("-", "")
        if s is not None and enc != "utf8" and hasattr(s, "reconfigure"):
            try:
                s.reconfigure(encoding="utf-8", errors="replace")
            except Exception:
                pass
    if threading.current_thread() is threading.main_thread() and hasattr(signal, "SIGBREAK"):
        try:
            if signal.getsignal(signal.SIGBREAK) in (signal.SIG_DFL, None):
                signal.signal(signal.SIGBREAK, signal.default_int_handler)
        except (ValueError, OSError):
            pass


def child_env(base: dict | None = None, **extra) -> dict:
    """Environment for a Python child whose output we read: unbuffered, UTF-8."""
    env = dict(os.environ if base is None else base)
    env.update(PYTHONUNBUFFERED="1", PYTHONUTF8="1", PYTHONIOENCODING="utf-8")
    env.update({k: str(v) for k, v in extra.items()})
    return env


def group_kwargs() -> dict:
    """Popen / create_subprocess_exec kwargs: the child leads its own group."""
    if WINDOWS:
        return {"creationflags": subprocess.CREATE_NEW_PROCESS_GROUP}
    return {"start_new_session": True}


def _has_console() -> bool:
    try:
        import ctypes
        return bool(ctypes.windll.kernel32.GetConsoleWindow())
    except Exception:
        return False


def signal_group(proc, how: str) -> str:
    """how: 'int' (Ctrl-C), 'term' or 'kill', to the child's whole group.
    Returns what was done: 'int' / 'term' / 'kill', or '' (already gone).
    Windows delivers CTRL_BREAK only through a console (Windows Terminal has
    one): without it, 'int' falls back to killing the process tree."""
    if proc is None or getattr(proc, "returncode", None) is not None:
        return ""
    if hasattr(proc, "poll") and proc.poll() is not None:
        return ""
    pid = proc.pid
    try:
        if WINDOWS:
            if how == "int" and _has_console():
                try:
                    os.kill(pid, signal.CTRL_BREAK_EVENT)
                    return "int"
                except OSError:
                    pass
            subprocess.run(["taskkill", "/PID", str(pid), "/T", "/F"],
                           capture_output=True, timeout=10)
            return "kill"
        sig = {"int": signal.SIGINT, "term": signal.SIGTERM, "kill": signal.SIGKILL}[how]
        os.killpg(pid, sig)
        return how
    except (ProcessLookupError, PermissionError, OSError, subprocess.SubprocessError):
        return ""


# ------------------------------------------------------------------- network
def local_addr_for(ip: str) -> str | None:
    """This PC's address on the same /24 as `ip` (the address the OS would send
    from), or None when the route goes elsewhere (Wi-Fi / default gateway)."""
    s = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    try:
        s.connect((ip, 9))                     # UDP connect: picks a route, sends nothing
        addr = s.getsockname()[0]
    except OSError:
        return None
    finally:
        s.close()
    return addr if addr.split(".")[:3] == ip.split(".")[:3] else None


def iface_of_addr(addr: str) -> str | None:
    """Name of the interface holding `addr` (best effort, for messages only)."""
    try:
        if WINDOWS:
            ps = ("(Get-NetIPAddress -IPAddress '%s' -ErrorAction SilentlyContinue)"
                  ".InterfaceAlias" % addr)
            out = subprocess.run(["powershell", "-NoProfile", "-Command", ps],
                                 capture_output=True, timeout=5).stdout
            name = out.decode("utf-8", "replace").strip()
            return name or None
        if LINUX:
            out = subprocess.run(["ip", "-o", "-4", "addr", "show"], capture_output=True,
                                 timeout=3).stdout.decode("utf-8", "replace")
            for line in out.splitlines():
                p = line.split()
                if len(p) >= 4 and p[3].split("/")[0] == addr:
                    return p[1]
            return None
        out = subprocess.run(["ifconfig"], capture_output=True, timeout=3).stdout.decode(
            "utf-8", "replace")
        iface = None
        for line in out.splitlines():
            if line and not line[0].isspace():
                iface = line.split(":")[0]
            p = line.split()
            if len(p) >= 2 and p[0] == "inet" and p[1] == addr:
                return iface
    except Exception:
        pass
    return None


def net_fix_hint() -> str:
    """The command that puts this PC on the robot + camera subnets."""
    if WINDOWS:
        return r"run spectra\scripts\net_up.ps1 as administrator (or NetSet in the TUI)"
    if LINUX:
        return "sudo spectra/scripts/net_up.sh (or NetSet in the TUI)"
    return "sudo spectra/scripts/net_up.sh"


# ---------------------------------------------------------------- open things
def open_path(target: str, text_editor: bool = False) -> None:
    """Opens a file / folder / URL with the desktop's default app (text_editor:
    the plain text editor: TextEdit, Notepad, or the default one on Linux)."""
    target = str(target)
    if WINDOWS:
        if text_editor:
            subprocess.Popen(["notepad", target])
        else:
            os.startfile(target)               # noqa: S606  (files, folders, URLs)
    elif MACOS:
        subprocess.Popen(["open", "-t", target] if text_editor else ["open", target])
    else:
        subprocess.Popen(["xdg-open", target], stdout=subprocess.DEVNULL,
                         stderr=subprocess.DEVNULL)


def text_editor_name() -> str:
    return "Notepad" if WINDOWS else "TextEdit" if MACOS else "the default text editor"


# ------------------------------------------------------------ network set-up
def net_up_command(repo) -> tuple[list[str], str]:
    """(argv, what the user will see) that runs the net_up script of this OS
    with administrator rights from a GUI (the TUI has no terminal for sudo)."""
    from pathlib import Path
    scripts = Path(repo) / "spectra" / "scripts"
    if WINDOWS:
        ps1 = str(scripts / "net_up.ps1")
        log = os.path.join(os.environ.get("TEMP", str(Path.home())), "spectra_net_up.log")
        inner = (f"-NoProfile -ExecutionPolicy Bypass -File \"{ps1}\" -LogFile \"{log}\"")
        cmd = ("$p = Start-Process powershell -Verb RunAs -Wait -PassThru -WindowStyle Hidden "
               f"-ArgumentList '{inner}'; "
               f"if (Test-Path '{log}') {{ Get-Content '{log}' }}; exit $p.ExitCode")
        return (["powershell", "-NoProfile", "-ExecutionPolicy", "Bypass", "-Command", cmd],
                "Windows asks for administrator rights (UAC)")
    if LINUX:
        return (["pkexec", "/bin/bash", str(scripts / "net_up.sh")],
                "asks for your password (pkexec)")
    q = str(scripts / "net_up.sh").replace("\\", "\\\\").replace('"', '\\"')
    osa = f'do shell script "/bin/bash \\"{q}\\" 2>&1" with administrator privileges'
    return ["osascript", "-e", osa], "asks for the administrator password"


def popen_detached(argv: list[str], **kw):
    """Starts a program that must outlive us (the Rerun viewer): own session
    (POSIX) / no console, own group, out of `uv run`'s job object when allowed
    (Windows: uv kills the job's processes when it exits)."""
    kw.setdefault("stdin", subprocess.DEVNULL)
    kw.setdefault("stdout", subprocess.DEVNULL)
    kw.setdefault("stderr", subprocess.DEVNULL)
    if not WINDOWS:
        return subprocess.Popen(argv, start_new_session=True, **kw)
    flags = 0x00000008 | 0x00000200            # DETACHED_PROCESS | CREATE_NEW_PROCESS_GROUP
    try:
        return subprocess.Popen(argv, creationflags=flags | 0x01000000, **kw)  # BREAKAWAY_FROM_JOB
    except OSError:
        return subprocess.Popen(argv, creationflags=flags, **kw)


def no_route_hint() -> str:
    """Why a device on a subnet we DO have answers 'no route to host'."""
    if MACOS:
        return "no route: Local Network permission of the terminal app?"
    if WINDOWS:
        return r"no route: adapter unplugged? re-run spectra\scripts\net_up.ps1"
    return "no route: adapter unplugged? re-run sudo spectra/scripts/net_up.sh"
