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
#  switch adapter, and 192.168.1.50/24 too when that adapter's macOS service
#  has no camera address (a new or different USB adapter gets its own
#  service). The adapter is auto-detected: the one on the camera subnet,
#  else the one with the robot address, else the only wired one with a link. Nothing is written to the macOS network preferences:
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
CAMERA_ALIAS="${CAMERA_ALIAS:-${CAMERA_NET}50}"
SIMBA_ALIAS="${SIMBA_ALIAS:-192.168.50.2}"
STATE=/tmp/spectra_net_state

[[ $EUID -eq 0 ]] || { echo "run with sudo:  sudo $0 $*"; exit 1; }

# wired adapters: every hardware port except Wi-Fi / Thunderbolt / bridges / iPhone
wired_ifaces() {
    networksetup -listallhardwareports | awk '
        /^Hardware Port:/ {port=$0; sub("Hardware Port: ", "", port)}
        /^Device:/ {dev=$2; if (port !~ /Wi-Fi|Thunderbolt|Bridge|iPhone|Bluetooth/ && dev ~ /^en/) print dev}'
}
has_net() { ifconfig "$1" 2>/dev/null | awk -v n="$2" '$1=="inet" && index($2,n)==1 {f=1} END {exit !f}'; }
has_link() { ifconfig "$1" 2>/dev/null | grep -q "status: active"; }

IFACE="${1:-}"
if [[ -z "$IFACE" ]]; then
    # 1) the adapter already on the camera subnet (its "GC1020C Camera"-style
    #    service), 2) one already carrying the robot address, 3) the only wired
    #    adapter with a cable link (a new / different USB adapter)
    for i in $(wired_ifaces); do has_net "$i" "$CAMERA_NET" && { IFACE=$i; break; }; done
    if [[ -z "$IFACE" ]]; then
        for i in $(wired_ifaces); do has_net "$i" "${ROBOT_ALIAS%.*}." && { IFACE=$i; break; }; done
    fi
    if [[ -z "$IFACE" ]]; then
        linked=(); for i in $(wired_ifaces); do has_link "$i" && linked+=("$i"); done
        if (( ${#linked[@]} == 1 )); then IFACE=${linked[0]}
        elif (( ${#linked[@]} > 1 )); then
            echo "Several wired adapters have a link (${linked[*]}): pass one, e.g. sudo $0 ${linked[0]}"; exit 1
        fi
    fi
fi
if [[ -z "$IFACE" ]]; then
    echo "No wired adapter found. Plug the switch adapter, or pass it: sudo $0 en7"
    echo "wired adapters seen: $(wired_ifaces | tr '\n' ' ')"
    exit 1
fi

echo "interface: $IFACE ($(networksetup -listallhardwareports | awk -v d="$IFACE" '/^Hardware Port:/{p=$0; sub("Hardware Port: ","",p)} /^Device:/ && $2==d {print p}'))"
if ! has_link "$IFACE"; then
    echo "NO ETHERNET LINK on $IFACE: the cable is not connected to a live switch port."
    echo "Check the cable at both ends and the switch power / port LEDs, then run this again."
    exit 2
fi

# a new adapter has its own macOS network service, without the camera address:
# add it as an alias too (same lifetime as the robot one)
CAM_ADDED=0
if has_net "$IFACE" "$CAMERA_NET"; then
    echo "camera subnet already present"
else
    ifconfig "$IFACE" alias "$CAMERA_ALIAS" netmask 255.255.255.0
    CAM_ADDED=1
    echo "added camera alias $CAMERA_ALIAS/24 (this adapter's network service has no ${CAMERA_NET}x address)"
fi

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
(( CAM_ADDED )) && ! grep -q "^CAM_ALIAS=" "$STATE" && echo "CAM_ALIAS=$CAMERA_ALIAS" >> "$STATE"
cur=$(sysctl -n kern.ipc.maxsockbuf)
if (( cur < 16777216 )); then sysctl -w kern.ipc.maxsockbuf=16777216 >/dev/null; fi

echo
ifconfig "$IFACE" | grep "inet "
echo
echo "Robot web UI:  http://192.168.58.2   (Chrome/Safari)"
echo "Undo with:     sudo spectra/scripts/net_down.sh"
