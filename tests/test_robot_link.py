"""robot_link: one process owns the (one-client) state stream, others are fed."""
import ctypes
import threading
import time
import types

import pytest

from spectra import robot_link


class Pkg(ctypes.Structure):
    _fields_ = [("jt_cur_pos", ctypes.c_double * 6), ("rbtEnableState", ctypes.c_int)]


def fake_module(controller_free: list):
    """Fake Fairino SDK: the CNDE connect succeeds only while the controller slot is free."""
    class FRCNDEClient:
        def __init__(self, pkg):
            self.pkg, self._robot_state_run_flag, self._recv_thread = pkg, False, None

        def connect(self, ip=None, port=None):
            if not controller_free[0]:
                return -5
            controller_free[0] = False
            self._robot_state_run_flag = True
            ev = threading.Event()
            self._stop = ev

            def feed():
                k = 0
                while not ev.is_set():
                    k += 1
                    self.pkg.jt_cur_pos[0] = 10.0 + k * 1e-3
                    self.pkg.rbtEnableState = 1
                    time.sleep(0.008)
            self._recv_thread = threading.Thread(target=feed, daemon=True)
            self._recv_thread.start()
            return 0

    class RPC:
        is_connect = False

        def __init__(self, ip):
            self.robot_state_pkg = Pkg()
            self._cnde_client = M.FRCNDEClient(self.robot_state_pkg)
            self._cnde_client.connect(ip, 20005)

        def CloseRPC(self):
            c = self._cnde_client
            if c._robot_state_run_flag:
                c._stop.set()
                c._robot_state_run_flag = False
                controller_free[0] = True
            self.robot_state_pkg = None

    M = types.SimpleNamespace(FRCNDEClient=FRCNDEClient, RPC=RPC)
    return M


@pytest.fixture
def port(monkeypatch):
    import socket
    s = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    s.bind(("127.0.0.1", 0))
    p = s.getsockname()[1]
    s.close()
    monkeypatch.setattr(robot_link, "PORT", p)


def test_second_client_is_fed_and_takes_over(port):
    free = [True]
    M = fake_module(free)
    a = robot_link.connect("x", robot_module=M)
    assert robot_link.role(a) == "owner"
    t0 = time.time()
    b = robot_link.connect("x", robot_module=M)
    assert time.time() - t0 < 1.5                       # no 3 s CNDE timeout
    assert robot_link.role(b) == "sub"
    time.sleep(0.2)
    assert b.robot_state_pkg.jt_cur_pos[0] > 10 and b.robot_state_pkg.rbtEnableState == 1
    assert robot_link.state_age(b) < 0.2
    a.CloseRPC()                                         # owner gone -> b takes the stream
    t0 = time.time()
    while robot_link.role(b) != "owner" and time.time() - t0 < 5:
        time.sleep(0.05)
    assert robot_link.role(b) == "owner"
    time.sleep(0.2)
    assert robot_link.state_age(b) < 0.2
    b.CloseRPC()


def test_no_state_is_refused(port):
    M = fake_module([False])                             # someone else (another PC) holds it
    with pytest.raises(robot_link.NoRobotState):
        robot_link.connect("x", robot_module=M, timeout=0.5)
    r = robot_link.connect("x", robot_module=M, need_state=False)   # STOP connection: allowed
    assert robot_link.state_age(r) == float("inf")
    r.CloseRPC()
