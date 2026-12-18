#!/usr/bin/env bash
# WARNING: Scale-out multi-GPU script for >90 concurrent users. DO NOT run during normal daily usage (use ./start.sh for polite 1-GPU mode).
#
# Safely stops ONLY the multi-GPU scale-out replicas, sticky-prefix load balancer, and FastAPI API
# managed inside /gly/大创_智晤圆桌/run/, verifying /proc/<pid>/cmdline before signaling any PID.
#
# Usage:
#   ./scripts/lab_scale_out/scale_stop.sh
#   ./scripts/lab_scale_out/scale_stop.sh --restore-single
set -euo pipefail

ROOT_DIR="${ZHIWU_ROOT:-/gly/大创_智晤圆桌}"
RESTORE_SINGLE=0

while [ $# -gt 0 ]; do
    case "$1" in
        --restore-single)
            RESTORE_SINGLE=1
            shift
            ;;
        -h|--help)
            sed -n '2,9p' "$0"
            exit 0
            ;;
        *)
            echo "[scale_stop] ERROR: Unknown argument: $1" >&2
            exit 2
            ;;
    esac
done

stop_verified_pidfile() {
    local pid_file="$1"
    local expected_pattern="$2"
    local label="$3"

    if [ ! -f "$pid_file" ]; then
        return 0
    fi
    local pid
    pid="$(tr -d '[:space:]' < "$pid_file" || true)"
    if [ -z "$pid" ] || ! [[ "$pid" =~ ^[0-9]+$ ]]; then
        rm -f "$pid_file"
        return 0
    fi

    if [ ! -d "/proc/$pid" ]; then
        rm -f "$pid_file"
        return 0
    fi

    local cmdline
    cmdline="$(tr '\0' ' ' < "/proc/$pid/cmdline" 2>/dev/null || true)"
    if ! echo "$cmdline" | grep -qE "$expected_pattern"; then
        echo "[scale_stop] SKIP: PID $pid ($label) cmdline mismatch ('$cmdline'); removing stale pidfile only."
        rm -f "$pid_file"
        return 0
    fi

    echo "[scale_stop] Stopping $label (PID=$pid) ..."
    kill -TERM "$pid" 2>/dev/null || true
    for _ in $(seq 1 15); do
        if ! kill -0 "$pid" 2>/dev/null; then
            break
        fi
        sleep 0.5
    done
    if kill -0 "$pid" 2>/dev/null; then
        echo "[scale_stop] Force-killing stubborn $label (PID=$pid) ..."
        kill -KILL "$pid" 2>/dev/null || true
    fi
    rm -f "$pid_file"
}

# Stop in clean reverse order: API -> Load Balancer -> GPU llama-server replicas
stop_verified_pidfile "$ROOT_DIR/run/api.pid" "uvicorn|frontend_api" "FastAPI API"
stop_verified_pidfile "$ROOT_DIR/run/scale_lb.pid" "multi_gpu_lb" "Sticky-Prefix LB"

shopt -s nullglob
for llm_pid in "$ROOT_DIR"/run/scale_llm_gpu*.pid; do
    stop_verified_pidfile "$llm_pid" "llama-server" "$(basename "$llm_pid" .pid)"
done
shopt -u nullglob

echo "[scale_stop] Scale-out processes stopped cleanly."

if [ "$RESTORE_SINGLE" -eq 1 ]; then
    if [ -x "$ROOT_DIR/start.sh" ]; then
        echo "[scale_stop] Restoring polite 1-GPU daily mode via $ROOT_DIR/start.sh ..."
        exec "$ROOT_DIR/start.sh"
    else
        echo "[scale_stop] ERROR: $ROOT_DIR/start.sh not found or not executable." >&2
        exit 1
    fi
fi
