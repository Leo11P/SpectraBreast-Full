"""spectra/oscompat.py on the OS it runs on (CI: Ubuntu, Windows, macOS)."""
import subprocess
import sys
import time
from pathlib import Path

from spectra import oscompat

REPO = Path(__file__).resolve().parents[1]

CHILD = r"""
import spectra, sys, time            # spectra: UTF-8 stdio + CTRL_BREAK on Windows
print("机器人 READY", flush=True)     # the Fairino SDK prints Chinese like this
try:
    time.sleep(30)
    print("TIMEOUT", flush=True)
except KeyboardInterrupt:
    print("GOT-INT", flush=True)
"""


def test_interrupt_reaches_child_and_utf8_survives_the_pipe():
    p = subprocess.Popen([sys.executable, "-c", CHILD], cwd=str(REPO),
                         stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                         env=oscompat.child_env(), **oscompat.group_kwargs())
    try:
        first = p.stdout.readline().decode("utf-8")
        assert "机器人 READY" in first, first
        time.sleep(0.3)
        how = oscompat.signal_group(p, "int")
        out, _ = p.communicate(timeout=15)
    finally:
        if p.poll() is None:
            oscompat.signal_group(p, "kill")
    if how == "int":                       # POSIX, or Windows with a console
        assert "GOT-INT" in out.decode("utf-8", "replace")
    else:                                  # Windows without a console (CI): tree killed
        assert how == "kill" and oscompat.WINDOWS and p.returncode is not None


def test_kill_ends_the_child():
    p = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(60)"],
                         **oscompat.group_kwargs())
    oscompat.signal_group(p, "kill")
    assert p.wait(timeout=15) is not None


def test_local_addr_for():
    assert oscompat.local_addr_for("127.0.0.1") == "127.0.0.1"
    # a subnet this machine is not on -> None (the route goes elsewhere)
    assert oscompat.local_addr_for("203.0.113.7") is None


def test_hints_name_this_os_script():
    h = oscompat.net_fix_hint()
    assert ("net_up.ps1" in h) if oscompat.WINDOWS else ("net_up.sh" in h)
    argv, _ = oscompat.net_up_command(REPO)
    assert argv[0] == ("powershell" if oscompat.WINDOWS else "pkexec" if oscompat.LINUX
                       else "osascript")
