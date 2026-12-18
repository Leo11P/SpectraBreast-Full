#!/usr/bin/env bash
# Undo spectra/scripts/net_up.sh: remove the robot + simba aliases (and the camera alias if it added
# one) and restore kern.ipc.maxsockbuf.
# Safe to run any number of times. Usage: sudo spectra/scripts/net_down.sh
# Ubuntu / other Linux: same job, other tools (NetworkManager or iproute2)
if [[ "$(uname -s)" == "Linux" ]]; then
    exec /bin/bash "$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)/net_down_linux.sh" "$@"
fi
# per-PC addresses (a second laptop on the same switch): spectra/scripts/net.local.env
_NET_ENV="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)/net.local.env"
# shellcheck disable=SC1090
[[ -f "$_NET_ENV" ]] && source "$_NET_ENV"
set -uo pipefail

ROBOT_ALIAS="${ROBOT_ALIAS:-192.168.58.50}"
SIMBA_ALIAS="${SIMBA_ALIAS:-192.168.50.2}"
STATE=/tmp/spectra_net_state

[[ $EUID -eq 0 ]] || { echo "run with sudo:  sudo $0"; exit 1; }

# remove the aliases from whichever interface has them
for a in "$ROBOT_ALIAS" "$SIMBA_ALIAS"; do
    for i in $(ifconfig -l); do
        if ifconfig "$i" 2>/dev/null | grep -q "inet $a "; then
            ifconfig "$i" -alias "$a" && echo "removed $a from $i"
        fi
    done
done

if [[ -f "$STATE" ]]; then
    # shellcheck disable=SC1090
    source "$STATE"
    # the camera alias, only if net_up.sh added it (never the service's own address)
    if [[ -n "${CAM_ALIAS:-}" ]]; then
        for i in $(ifconfig -l); do
            if ifconfig "$i" 2>/dev/null | grep -q "inet $CAM_ALIAS "; then
                ifconfig "$i" -alias "$CAM_ALIAS" && echo "removed $CAM_ALIAS from $i"
            fi
        done
    fi
    [[ -n "${MAXSOCKBUF:-}" ]] && sysctl -w kern.ipc.maxsockbuf="$MAXSOCKBUF" >/dev/null \
        && echo "restored kern.ipc.maxsockbuf=$MAXSOCKBUF"
    rm -f "$STATE"
fi
echo "network back to normal"
