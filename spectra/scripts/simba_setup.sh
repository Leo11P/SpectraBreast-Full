#!/usr/bin/env bash
# =============================================================================
#  simba_setup.sh — PERMANENT network identity of the GPU workstation "simba"
#  (Ubuntu + NetworkManager). Run ON the workstation, once:
#      sudo bash spectra/scripts/simba_setup.sh
#  Safe to re-run. Over SSH through the same cable it is fine too: the address
#  does not change, the session survives the short re-activation.
# -----------------------------------------------------------------------------
#  Cell switch (isolated, no DHCP / no internet) hosts three subnets on one wire:
#      camera   192.168.1.121     robot   192.168.58.2
#      simba    192.168.50.1      (this script)  <- laptop alias 192.168.50.2
#  What it does:
#    * hostname -> simba (also /etc/hosts), so avahi announces simba.local
#    * NetworkManager profile "cell-lan" on eno1, saved to disk: static
#      192.168.50.1/24, autoconnect at boot/replug, never the default route
#      (a future internet / Tailscale uplink keeps its own gateway), IPv6
#      link-local on: `ssh simba.local` works from a laptop with NO IPv4 set up
#    * every other wired profile stops auto-connecting on eno1 (the DHCP
#      "Wired connection 1" used to win at boot and drop the static address)
#    * sleep / suspend masked: a compute server must stay reachable
#    * sshd + avahi enabled; ufw (if active) lets SSH and mDNS in on eno1
#  Tailscale (later): `sudo tailscale up --hostname=simba` once there is internet.
# =============================================================================
set -euo pipefail
NAME="${NAME:-simba}"
IFACE="${IFACE:-eno1}"
ADDR="${ADDR:-192.168.50.1/24}"
CON="${CON:-cell-lan}"
LOG=/var/log/simba_setup.log

[[ $EUID -eq 0 ]] || exec sudo -E bash "$0" "$@"
exec > >(tee -a "$LOG") 2>&1
echo "=== $(date -Is) simba_setup"

# ---- hostname
hostnamectl set-hostname "$NAME"
if grep -q '^127\.0\.1\.1' /etc/hosts; then
    sed -i -E "s/^127\.0\.1\.1[[:space:]].*/127.0.1.1\t$NAME/" /etc/hosts
else
    printf '127.0.1.1\t%s\n' "$NAME" >> /etc/hosts
fi
echo "hostname: $(hostname)"

# ---- persistent NM profile
if nmcli -t -f NAME con show | grep -qx "$CON"; then
    nmcli con mod "$CON" connection.interface-name "$IFACE"
else
    nmcli con add type ethernet con-name "$CON" ifname "$IFACE" >/dev/null
fi
nmcli con mod "$CON" \
    connection.autoconnect yes connection.autoconnect-priority 100 \
    connection.autoconnect-retries 0 \
    ipv4.method manual ipv4.addresses "$ADDR" ipv4.gateway "" \
    ipv4.never-default yes ipv4.may-fail no \
    ipv6.method link-local ipv6.never-default yes \
    ethernet.wake-on-lan magic
echo "profile $CON saved: $(nmcli -g ipv4.addresses con show "$CON")"

# ---- other wired profiles: no autoconnect on this NIC
while IFS=: read -r uuid type; do
    [[ "$type" == "802-3-ethernet" ]] || continue
    id=$(nmcli -g connection.id con show "$uuid")
    [[ "$id" == "$CON" ]] && continue
    ifn=$(nmcli -g connection.interface-name con show "$uuid")
    if [[ -z "$ifn" || "$ifn" == "$IFACE" ]]; then
        nmcli con mod "$uuid" connection.autoconnect no && echo "autoconnect off: $id"
    fi
done < <(nmcli -t -f UUID,TYPE con show)

# ---- activate (detached, with a fallback so the box never ends up unreachable)
nohup bash -c "
    sleep 1
    if ! nmcli con up '$CON' ifname '$IFACE'; then
        ip addr add '$ADDR' dev '$IFACE' 2>/dev/null || true
        echo 'nmcli con up FAILED: static address re-added by hand'
    fi
    # the old in-memory 'externally connected' profile, if any
    nmcli -t -f NAME,FILENAME con show | awk -F: '\$1==\"$IFACE\" && \$2==\"\" {print \$1}' |
        while read -r c; do nmcli con delete \"\$c\" >/dev/null 2>&1 || true; done
" >> "$LOG" 2>&1 &

# ---- services
systemctl enable --now ssh >/dev/null 2>&1 || systemctl enable --now sshd >/dev/null 2>&1 || true
systemctl enable avahi-daemon >/dev/null 2>&1 || true
systemctl restart avahi-daemon || true            # re-announce under the new name
systemctl mask sleep.target suspend.target hibernate.target hybrid-sleep.target >/dev/null
echo "sleep/suspend masked"
if command -v ufw >/dev/null && ufw status | grep -q "Status: active"; then
    ufw allow in on "$IFACE" to any port 22 proto tcp
    ufw allow in on "$IFACE" to any port 5353 proto udp
fi
if command -v tailscale >/dev/null; then
    tailscale set --hostname="$NAME" 2>/dev/null || true   # takes effect at the next `tailscale up`
fi

sleep 4
echo
nmcli -f NAME,DEVICE,STATE con show --active
ip -br addr show "$IFACE"
echo "done. From the laptop:  ssh simba   (or ssh simba.local)"
