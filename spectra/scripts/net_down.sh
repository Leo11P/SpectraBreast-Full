#!/usr/bin/env bash
# Undo spectra/scripts/net_up.sh: remove the robot alias and restore kern.ipc.maxsockbuf.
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
STATE=/tmp/spectra_net_state

[[ $EUID -eq 0 ]] || { echo "run with sudo:  sudo $0"; exit 1; }

# remove the alias from whichever interface has it
for i in $(ifconfig -l); do
    if ifconfig "$i" 2>/dev/null | grep -q "inet $ROBOT_ALIAS "; then
        ifconfig "$i" -alias "$ROBOT_ALIAS" && echo "removed $ROBOT_ALIAS from $i"
    fi
done

if [[ -f "$STATE" ]]; then
    # shellcheck disable=SC1090
    source "$STATE"
    [[ -n "${MAXSOCKBUF:-}" ]] && sysctl -w kern.ipc.maxsockbuf="$MAXSOCKBUF" >/dev/null \
        && echo "restored kern.ipc.maxsockbuf=$MAXSOCKBUF"
    rm -f "$STATE"
fi
echo "network back to normal"
