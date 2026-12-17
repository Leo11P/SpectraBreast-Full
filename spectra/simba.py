"""simba: the GPU workstation on the robot-cell switch (successor of Mufasa).

Reachability only (no job hand-off yet). Routes are tried in order, the first
that answers SSH wins:

1. ``hosts`` (default ``192.168.50.1`` on the cell LAN, then ``simba.local``
   via mDNS, which also works over IPv6 link-local with no laptop IPv4 set up)
2. ``tailscale_host`` (fallback, once the tailnet is up)

The workstation side is ``spectra/scripts/simba_setup.sh``; the laptop side is
``spectra/scripts/net_up.sh`` (alias 192.168.50.2) and ``Host simba`` in ~/.ssh/config.
"""
from __future__ import annotations

import ipaddress
import socket
from dataclasses import dataclass
from typing import Any, Optional

DEFAULT_HOSTS = ("192.168.50.1", "simba.local")


@dataclass
class Route:
    level: str              # ok | warn | err
    via: str                # lan | mdns | tailscale | ""
    host: str               # the address that answered ("" if none)
    msg: str


def _via(name: str, tailscale: bool) -> str:
    if tailscale:
        return "tailscale"
    if name.endswith(".local"):
        return "mdns"
    try:
        ipaddress.ip_address(name)
        return "lan"
    except ValueError:
        return "dns"


def ssh_banner(host: str, port: int = 22, timeout: float = 1.5) -> Optional[str]:
    """Return the SSH server banner of host:port, or None if it does not answer."""
    try:
        with socket.create_connection((host, port), timeout) as s:
            s.settimeout(timeout)
            b = s.recv(64).decode("ascii", "replace").strip()
            return b if b.startswith("SSH-") else None
    except (OSError, UnicodeError):
        return None


def candidates(cfg: dict[str, Any] | None) -> list[tuple[str, str]]:
    cfg = cfg or {}
    out = [(h, _via(h, False)) for h in (cfg.get("hosts") or DEFAULT_HOSTS) if h]
    if cfg.get("tailscale_host"):
        out.append((str(cfg["tailscale_host"]), "tailscale"))
    return out


def probe(cfg: dict[str, Any] | None, timeout: float = 1.5) -> Route:
    """First route whose SSH answers. Blocking (mDNS lookups can take ~1-5 s)."""
    cfg = cfg or {}
    port = int(cfg.get("port") or 22)
    tried = []
    for host, via in candidates(cfg):
        if ssh_banner(host, port, timeout):
            lvl = "ok" if via != "tailscale" else "warn"     # tailscale works, but slower
            return Route(lvl, via, host, f"ssh answers on {host} ({via})")
        tried.append(host)
    return Route("err", "", "", "no answer on " + ", ".join(tried)
                 + " (powered off? cable? laptop alias 192.168.50.2: NetSet)")


def ssh_target(cfg: dict[str, Any] | None, route: Route | None = None) -> list[str]:
    """ssh argv prefix for the current best route, e.g. ['ssh', '-p', '22', 'spectra@192.168.50.1']."""
    cfg = cfg or {}
    route = route or probe(cfg)
    if not route.host:
        raise ConnectionError(route.msg)
    argv = ["ssh", "-p", str(int(cfg.get("port") or 22)),
            "-o", "ConnectTimeout=5", "-o", "BatchMode=yes"]
    if cfg.get("ssh_key_path"):
        import os
        argv += ["-i", os.path.expanduser(str(cfg["ssh_key_path"]))]
    user = cfg.get("user")
    argv.append(f"{user}@{route.host}" if user else route.host)
    return argv


if __name__ == "__main__":          # python -m spectra.simba [--config configs/default.yaml]
    import argparse
    import yaml
    ap = argparse.ArgumentParser(description="which route reaches simba")
    ap.add_argument("--config", default="configs/default.yaml")
    a = ap.parse_args()
    with open(a.config, encoding="utf-8") as f:
        c = (yaml.safe_load(f) or {}).get("simba") or {}
    r = probe(c)
    print(f"{r.level:4} {r.via or '-':9} {r.host or '-':16} {r.msg}")
    raise SystemExit(0 if r.host else 1)
