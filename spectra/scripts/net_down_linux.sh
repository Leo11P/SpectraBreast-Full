#!/usr/bin/env bash
# Undo spectra/scripts/net_up_linux.sh (called by spectra/scripts/net_down.sh; run that one:
# sudo spectra/scripts/net_down.sh). Safe to run any number of times.
set -uo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROFILE="${SPECTRA_NM_PROFILE:-spectra-cell}"
STATE=/tmp/spectra_net_state

[[ $EUID -eq 0 ]] || { echo "run with sudo:  sudo $HERE/net_down.sh"; exit 1; }

MODE=""; IFACE=""; RMEM_MAX=""
# shellcheck disable=SC1090
[[ -f "$STATE" ]] && source "$STATE"

if command -v nmcli >/dev/null && nmcli -t -f NAME con show --active 2>/dev/null | grep -qx "$PROFILE"; then
    nmcli con down "$PROFILE" >/dev/null && echo "deactivated NetworkManager profile '$PROFILE'"
    echo "(kept for next time; delete it with: nmcli con delete $PROFILE)"
fi
if [[ "$MODE" == ip && -n "$IFACE" ]]; then
    for v in $(compgen -v | grep '^ADDED_'); do
        a="${!v}"
        ip addr del "$a/24" dev "$IFACE" 2>/dev/null && echo "removed $a from $IFACE"
    done
fi
if [[ -n "$RMEM_MAX" ]]; then
    sysctl -w net.core.rmem_max="$RMEM_MAX" >/dev/null && echo "restored net.core.rmem_max=$RMEM_MAX"
fi
rm -f "$STATE"
echo "network back to normal"
