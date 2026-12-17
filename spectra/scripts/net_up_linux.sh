#!/usr/bin/env bash
# =============================================================================
#  net_up_linux.sh — network setup for the robot cell on Ubuntu / Linux
#  (called by spectra/scripts/net_up.sh; run that one:  sudo spectra/scripts/net_up.sh [iface])
# -----------------------------------------------------------------------------
#  Laptop, Fairino robot and GC1020C camera hang off one switch, on two subnets:
#      camera  192.168.1.121   <- this PC gets CAMERA_ALIAS (192.168.1.50/24)
#      robot   192.168.58.2    <- this PC gets ROBOT_ALIAS  (192.168.58.50/24)
#  A SECOND laptop on the same switch must use other addresses: put e.g.
#      CAMERA_ALIAS=192.168.1.51
#      ROBOT_ALIAS=192.168.58.51
#  in spectra/scripts/net.local.env (not versioned). No gateway is set: internet keeps
#  going through Wi-Fi.
#
#  With NetworkManager (Ubuntu desktop) a connection profile "spectra-cell" is
#  created on the wired adapter and activated (autoconnect off: plugging that
#  adapter elsewhere still gets DHCP). Without NetworkManager the two addresses
#  are added with `ip addr` (gone on unplug / reboot).
#  It also raises net.core.rmem_max (GigE camera stream).
#  Undo: sudo spectra/scripts/net_down.sh
# =============================================================================
set -euo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
# shellcheck disable=SC1091
[[ -f "$HERE/net.local.env" ]] && source "$HERE/net.local.env"
ROBOT_ALIAS="${ROBOT_ALIAS:-192.168.58.50}"
CAMERA_ALIAS="${CAMERA_ALIAS:-192.168.1.50}"
PROFILE="${SPECTRA_NM_PROFILE:-spectra-cell}"
STATE=/tmp/spectra_net_state

[[ $EUID -eq 0 ]] || { echo "run with sudo:  sudo $HERE/net_up.sh $*"; exit 1; }

IFACE="${1:-${SPECTRA_IFACE:-}}"
if [[ -z "$IFACE" ]]; then
    # 1) an interface already on one of the two subnets
    IFACE=$(ip -o -4 addr show | awk '$4 ~ /^192\.168\.(1|58)\./ {print $2; exit}')
fi
if [[ -z "$IFACE" ]]; then
    # 2) the one wired (non-Wi-Fi, physical) adapter with a cable in, not the default route
    defif=$(ip route show default 2>/dev/null | awk '{for(i=1;i<NF;i++) if($i=="dev"){print $(i+1); exit}}')
    cands=()
    for d in /sys/class/net/*; do
        n=$(basename "$d")
        [[ "$n" == lo || -d "$d/wireless" || -d "$d/phy80211" || ! -e "$d/device" ]] && continue
        [[ "$n" == "$defif" ]] && continue
        ip link set "$n" up 2>/dev/null || true
        cands+=("$n")
    done
    sleep 1
    wired=()
    for n in "${cands[@]}"; do
        [[ "$(cat "/sys/class/net/$n/carrier" 2>/dev/null || echo 0)" == 1 ]] && wired+=("$n")
    done
    if [[ ${#wired[@]} -eq 1 ]]; then
        IFACE="${wired[0]}"
    else
        echo "Cannot pick the switch adapter by myself. Wired adapters with a cable: ${wired[*]:-none}"
        echo "(all wired: ${cands[*]:-none}). Plug the switch cable, or pass it:"
        echo "    sudo $HERE/net_up.sh enx00e04c680001"
        exit 1
    fi
fi
echo "interface: $IFACE"

if command -v nmcli >/dev/null && [[ "$(nmcli -t -f RUNNING general 2>/dev/null)" == running ]]; then
    if nmcli -t -f NAME con show | grep -qx "$PROFILE"; then
        nmcli con mod "$PROFILE" connection.interface-name "$IFACE" \
            ipv4.addresses "$CAMERA_ALIAS/24,$ROBOT_ALIAS/24"
    else
        nmcli con add type ethernet ifname "$IFACE" con-name "$PROFILE" \
            ipv4.method manual ipv4.addresses "$CAMERA_ALIAS/24,$ROBOT_ALIAS/24" \
            ipv4.never-default yes ipv6.method disabled connection.autoconnect no >/dev/null
        echo "created NetworkManager profile '$PROFILE'"
    fi
    nmcli con up "$PROFILE" >/dev/null
    echo "MODE=nm" > "$STATE"
    echo "activated '$PROFILE' on $IFACE"
else
    : > "$STATE.tmp"; n=0
    echo "MODE=ip" >> "$STATE.tmp"
    echo "IFACE=$IFACE" >> "$STATE.tmp"
    ip link set "$IFACE" up
    for a in "$CAMERA_ALIAS" "$ROBOT_ALIAS"; do
        net="${a%.*}."
        if ip -o -4 addr show dev "$IFACE" | awk '{print $4}' | grep -q "^${net//./\\.}"; then
            echo "already on ${net}x"
        else
            ip addr add "$a/24" dev "$IFACE"
            echo "added $a/24"
            echo "ADDED_$((++n))=$a" >> "$STATE.tmp"
        fi
    done
    mv "$STATE.tmp" "$STATE"
fi

cur=$(sysctl -n net.core.rmem_max)
if (( cur < 16777216 )); then
    echo "RMEM_MAX=$cur" >> "$STATE"
    sysctl -w net.core.rmem_max=16777216 >/dev/null
    echo "net.core.rmem_max: $cur -> 16777216 (GigE camera)"
fi

echo
ip -o -4 addr show dev "$IFACE" | awk '{print "  " $4}'
echo
echo "Robot web UI:  http://192.168.58.2"
echo "Undo with:     sudo spectra/scripts/net_down.sh"
