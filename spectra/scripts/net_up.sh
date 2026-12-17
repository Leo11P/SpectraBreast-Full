#!/usr/bin/env bash
# =============================================================================
#  net_up.sh — TEMPORARY network setup for the robot cell (macOS; Linux -> net_up_linux.sh, Windows -> net_up.ps1)
# -----------------------------------------------------------------------------
#  Laptop, Fairino robot and GC1020C camera all hang off one switch, but they
#  live on two subnets:
#      camera  192.168.1.121   <- laptop needs 192.168.1.x   (already set by the
#                                 "GC1020C Camera" network service: 192.168.1.50)
#      robot   192.168.58.2    <- laptop needs 192.168.58.x  (added here)
#      simba   192.168.50.1    <- laptop needs 192.168.50.x  (added here; GPU
#                                 workstation, spectra/scripts/simba_setup.sh)
#
#  This script adds 192.168.58.50/24 as an *alias* (second address) on the
#  switch adapter. Nothing is written to the macOS network preferences:
#    * removed by spectra/scripts/net_down.sh
#    * removed automatically when the adapter is unplugged or the Mac reboots
#  It also raises the max socket buffer (helps GigE streaming); the previous
#  value is saved and restored by net_down.sh (and resets on reboot anyway).
#
#  Usage:  sudo spectra/scripts/net_up.sh [interface]      (default: auto-detect)
# =============================================================================
# Ubuntu / other Linux: same job, other tools (NetworkManager or iproute2)
if [[ "$(uname -s)" == "Linux" ]]; then
    exec /bin/bash "$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)/net_up_linux.sh" "$@"
fi
# per-PC addresses (a second laptop on the same switch): spectra/scripts/net.local.env
_NET_ENV="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)/net.local.env"
# shellcheck disable=SC1090
[[ -f "$_NET_ENV" ]] && source "$_NET_ENV"
set -euo pipefail

ROBOT_ALIAS="${ROBOT_ALIAS:-192.168.58.50}"
CAMERA_NET="${CAMERA_NET:-192.168.1.}"
SIMBA_ALIAS="${SIMBA_ALIAS:-192.168.50.2}"
STATE=/tmp/spectra_net_state

[[ $EUID -eq 0 ]] || { echo "run with sudo:  sudo $0 $*"; exit 1; }

IFACE="${1:-}"
if [[ -z "$IFACE" ]]; then
    # the wired interface that already carries the camera subnet
    IFACE=$(ifconfig | awk -v net="$CAMERA_NET" '/^[a-z]/{i=$1; sub(":","",i)} $1=="inet" && index($2,net)==1 {print i; exit}')
fi
[[ -n "$IFACE" ]] || { echo "No interface on ${CAMERA_NET}x found. Plug the switch adapter, or pass it: sudo $0 en7"; exit 1; }

echo "interface: $IFACE"
if ifconfig "$IFACE" | grep -q "inet $ROBOT_ALIAS "; then
    echo "robot alias $ROBOT_ALIAS already present"
else
    ifconfig "$IFACE" alias "$ROBOT_ALIAS" netmask 255.255.255.0
    echo "added robot alias $ROBOT_ALIAS/24"
fi

if ifconfig "$IFACE" | grep -q "inet $SIMBA_ALIAS "; then
    echo "simba alias $SIMBA_ALIAS already present"
else
    ifconfig "$IFACE" alias "$SIMBA_ALIAS" netmask 255.255.255.0
    echo "added simba alias $SIMBA_ALIAS/24 (GPU workstation 192.168.50.1)"
fi

if [[ ! -f "$STATE" ]]; then
    echo "IFACE=$IFACE" > "$STATE"
    echo "MAXSOCKBUF=$(sysctl -n kern.ipc.maxsockbuf)" >> "$STATE"
fi
cur=$(sysctl -n kern.ipc.maxsockbuf)
if (( cur < 16777216 )); then sysctl -w kern.ipc.maxsockbuf=16777216 >/dev/null; fi

echo
ifconfig "$IFACE" | grep "inet "
echo
echo "Robot web UI:  http://192.168.58.2   (Chrome/Safari)"
echo "Undo with:     sudo spectra/scripts/net_down.sh"
