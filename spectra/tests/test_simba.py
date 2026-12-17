"""simba (GPU workstation) route probe + TUI pill."""
import asyncio
import socket
import threading

from spectra import simba
from spectra.tui.app import SpectraTUI


def _fake_sshd():
    srv = socket.socket()
    srv.bind(("127.0.0.1", 0))
    srv.listen(4)

    def serve():
        while True:
            try:
                c, _ = srv.accept()
            except OSError:
                return
            c.sendall(b"SSH-2.0-OpenSSH_fake\r\n")
            c.close()
    threading.Thread(target=serve, daemon=True).start()
    return srv


def test_probe_order_and_fallback():
    srv = _fake_sshd()
    port = srv.getsockname()[1]
    # first host dead (TEST-NET-1, unroutable), tailscale fallback answers
    r = simba.probe({"hosts": ["192.0.2.1"], "tailscale_host": "127.0.0.1", "port": port},
                    timeout=0.3)
    assert (r.host, r.via, r.level) == ("127.0.0.1", "tailscale", "warn")
    r = simba.probe({"hosts": ["127.0.0.1"], "tailscale_host": "192.0.2.1", "port": port})
    assert (r.via, r.level) == ("lan", "ok")
    srv.close()
    r = simba.probe({"hosts": ["192.0.2.1"], "port": port}, timeout=0.3)
    assert r.level == "err" and not r.host
    assert simba.ssh_target({"user": "spectra", "port": port},
                            simba.Route("ok", "lan", "10.0.0.1", ""))[-1] == "spectra@10.0.0.1"


def test_pill():
    async def go():
        app = SpectraTUI(start_agents=False)
        async with app.run_test(size=(200, 40)) as pilot:
            app.raw["simba"] = {"enabled": True}
            app.ping["simba"] = ("ok", "ssh answers", 0.0, "mdns", "simba.local")
            app._render_pills()
            await pilot.pause()
            w = app.query_one("#p-simba")
            assert w.display and "SIMBA mDNS" in str(w.render())
            app.raw["simba"] = {"enabled": False}
            app._render_pills()
            assert not w.display
    asyncio.run(go())
