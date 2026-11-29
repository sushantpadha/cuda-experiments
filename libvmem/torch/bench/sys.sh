#!/usr/bin/env bash
# quiet the laptop for benchmarks, and put it back
#   sys.sh status          print GPU, RAM, power state
#   sys.sh gpu [MHz]       GPU only, safe while you work: nvidia-powerd off, persistence on, clock locked (default 1800)
#   sys.sh up [MHz]        all of gpu, plus desktop off, caches dropped, swap off
#   sys.sh down            restore what was there before the first gpu/up: clocks, persistence, swap, desktop,
#                          every service that was running, nvidia-powerd; then list anything still different
# `up` closes every desktop app (unsaved work is lost) and kills any terminal inside the desktop, this script included,
# so it refuses to run there: save, switch to a text console (ctrl+alt+f3), log in, run it there.
# after `down`, log in to the desktop again: apps that were open do not come back. dropped page cache refills by itself.
# run as your user, not with sudo: the saved state lives in your home
set -euo pipefail

STATE=${XDG_CACHE_HOME:-$HOME/.cache}/libvmem-bench-state
[[ $EUID -ne 0 ]] || { echo "run as your user, not root (it calls sudo itself)"; exit 1; }

status() {
    nvidia-smi --query-gpu=persistence_mode,pstate,clocks.sm,clocks.mem,temperature.gpu,power.draw,pcie.link.gen.current,pcie.link.width.current,clocks_event_reasons.active --format=csv
    grep -E 'MemTotal|MemAvailable|SwapTotal|SwapFree' /proc/meminfo
    echo "governor $(cat /sys/devices/system/cpu/cpu0/cpufreq/scaling_governor), AC $(cat /sys/class/power_supply/AC*/online 2>/dev/null || echo ?)"
    echo "desktop $(systemctl is-active graphical.target || true), nvidia-powerd $(systemctl is-active nvidia-powerd || true)"
    echo "saved state: $([[ -d $STATE ]] && echo "$STATE (run down to restore)" || echo none)"
    echo "GPU processes:"; nvidia-smi --query-compute-apps=pid,process_name,used_memory --format=csv,noheader
}

step() { echo "== $*"; "$@"; }

running() { systemctl list-units --type=service --state=running --no-legend --plain | awk '{print $1}'; }

# first gpu/up only: a second call must not save the already changed state
save() {
    [[ -d $STATE ]] && { echo "== state already saved in $STATE"; return; }
    mkdir -p "$STATE"
    nvidia-smi --query-gpu=persistence_mode --format=csv,noheader > "$STATE/pm"
    systemctl is-active nvidia-powerd > "$STATE/powerd" || true
    systemctl is-active graphical.target > "$STATE/desktop" || true
    swapon --show=NAME --noheadings > "$STATE/swaps"
    running > "$STATE/services"
    echo "== saved state in $STATE: persistence $(cat "$STATE/pm"), nvidia-powerd $(cat "$STATE/powerd"), desktop $(cat "$STATE/desktop"), swap $(paste -sd' ' "$STATE/swaps"), $(wc -l < "$STATE/services") services"
}

gpu() {
    step sudo systemctl stop nvidia-powerd || true
    step sudo nvidia-smi -pm 1
    step sudo nvidia-smi -lgc "$1,$1"
}

restore() {
    [[ -d $STATE ]] || { echo "no saved state in $STATE: nothing to restore (gpu/up never ran, or down already did)"; exit 1; }
    step sudo nvidia-smi -rgc
    [[ "$(cat "$STATE/pm")" == Enabled ]] || step sudo nvidia-smi -pm 0
    while read -r s; do
        swapon --show=NAME --noheadings | grep -qx "$s" || step sudo swapon "$s"
    done < "$STATE/swaps"
    if [[ "$(cat "$STATE/desktop")" == active && "$(systemctl is-active graphical.target || true)" != active ]]; then
        step sudo systemctl isolate graphical.target
    fi
    # isolate stops services no target asks for (started by hand or by another unit): start them again
    comm -23 <(sort "$STATE/services") <(running | sort) | while read -r u; do
        step sudo systemctl start "$u" || echo "   could not start $u"
    done
    [[ "$(cat "$STATE/powerd")" != active ]] || step sudo systemctl start nvidia-powerd

    echo "== check against saved state"
    local diff=0
    [[ "$(nvidia-smi --query-gpu=persistence_mode --format=csv,noheader)" == "$(cat "$STATE/pm")" ]] || { echo "   persistence differs"; diff=1; }
    [[ "$(systemctl is-active nvidia-powerd || true)" == "$(cat "$STATE/powerd")" ]] || { echo "   nvidia-powerd differs"; diff=1; }
    [[ "$(swapon --show=NAME --noheadings)" == "$(cat "$STATE/swaps")" ]] || { echo "   swap differs"; diff=1; }
    local missing
    missing=$(comm -23 <(sort "$STATE/services") <(running | sort))
    [[ -z $missing ]] || { echo "   services not running:"; echo "$missing" | sed 's/^/     /'; diff=1; }
    if [[ $diff == 0 ]]; then
        rm -r "$STATE"
        echo "   all restored; saved state removed"
    else
        echo "   saved state kept in $STATE; fix the above, then run down again"
    fi
}

case "${1:-status}" in
gpu)
    save
    gpu "${2:-1800}"
    status ;;
up)
    if [[ -n "${WAYLAND_DISPLAY:-}${DISPLAY:-}" ]]; then
        echo "refusing: this shell is inside the desktop, which 'up' stops. run it from a text console (ctrl+alt+f3)"
        exit 1
    fi
    save
    step sudo systemctl isolate multi-user.target
    sync; echo "== drop page cache"; echo 3 | sudo tee /proc/sys/vm/drop_caches >/dev/null
    step sudo swapoff -a          # fails if swapped pages do not fit in RAM: close more, retry
    gpu "${2:-1800}"
    status ;;
down) restore; status ;;
status) status ;;
*) echo "usage: $0 status | gpu [MHz] | up [MHz] | down"; exit 1 ;;
esac
