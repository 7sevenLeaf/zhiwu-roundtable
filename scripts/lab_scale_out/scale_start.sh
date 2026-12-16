#!/usr/bin/env bash
# WARNING: Scale-out multi-GPU script for >90 concurrent users. DO NOT run during normal daily usage (use ./start.sh for polite 1-GPU mode).
#
# Launches N independent data-parallel llama-server replicas (1 per free RTX 3090 GPU on
# 127.0.0.1:18081..18080+N), fronts them with the sticky-prefix + least-in-flight load
# balancer on 127.0.0.1:18080, and starts multi-worker FastAPI + single-origin Vue SPA on
# 0.0.0.0:18000.
#
# Usage:
#   ./scripts/lab_scale_out/scale_start.sh --dry-run --gpus 4
#   ./scripts/lab_scale_out/scale_start.sh --gpus 2 --workers 4
#   ./scripts/lab_scale_out/scale_start.sh --gpu-ids 0,1,2,3 --workers 4
set -euo pipefail

ROOT_DIR="${ZHIWU_ROOT:-/gly/大创_智晤圆桌}"
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PYTHON_BIN="${ZHIWU_PYTHON:-/gly/miniconda3/envs/unsloth/bin/python}"
LLAMA_BIN="$ROOT_DIR/runtime/llama-cpp/bin/llama-server"
LOYAL_LLAMA_BIN="$ROOT_DIR/runtime/llama-cpp-loyal/bin/llama-server"
CUDA124_LIB_DIR="$ROOT_DIR/runtime/cuda124-toolkit/lib"
CUDA124_LIB64_DIR="$ROOT_DIR/runtime/cuda124-toolkit/lib64"
MODEL_PROFILE="${MODEL_PROFILE:-auto}" # auto | loyal | qwen4 | qwen3
LB_SCRIPT="$SCRIPT_DIR/multi_gpu_lb.py"
if [ ! -f "$LB_SCRIPT" ] && [ -f "$ROOT_DIR/scripts/lab_scale_out/multi_gpu_lb.py" ]; then
    LB_SCRIPT="$ROOT_DIR/scripts/lab_scale_out/multi_gpu_lb.py"
fi

MIN_FREE_VRAM_MIB=20000
TARGET_GPUS=2
EXPLICIT_GPU_IDS=""
API_WORKERS=4
API_PORT=18000
LB_PORT=18080
BASE_REPLICA_PORT=18081
CTX_SIZE=65536
SLOTS_PER_GPU=16
THREADS_PER_REPLICA=8
DRY_RUN=0

while [ $# -gt 0 ]; do
    case "$1" in
        --gpus)
            TARGET_GPUS="${2:?missing value for --gpus}"
            shift 2
            ;;
        --gpu-ids)
            EXPLICIT_GPU_IDS="${2:?missing value for --gpu-ids}"
            shift 2
            ;;
        --workers)
            API_WORKERS="${2:?missing value for --workers}"
            shift 2
            ;;
        --api-port)
            API_PORT="${2:?missing value for --api-port}"
            shift 2
            ;;
        --lb-port)
            LB_PORT="${2:?missing value for --lb-port}"
            shift 2
            ;;
        --base-replica-port)
            BASE_REPLICA_PORT="${2:?missing value for --base-replica-port}"
            shift 2
            ;;
        --ctx)
            CTX_SIZE="${2:?missing value for --ctx}"
            shift 2
            ;;
        --slots)
            SLOTS_PER_GPU="${2:?missing value for --slots}"
            shift 2
            ;;
        --dry-run)
            DRY_RUN=1
            shift
            ;;
        -h|--help)
            sed -n '2,12p' "$0"
            exit 0
            ;;
        *)
            echo "[scale_start] ERROR: Unknown argument: $1" >&2
            exit 2
            ;;
    esac
done

echo "================================================================================"
echo "WARNING: Scale-out multi-GPU mode for >90 concurrent users."
echo "         DO NOT run during normal daily usage (use ./start.sh for 1-GPU mode)."
echo "================================================================================"

# ---- 1. Strict Free-GPU Selection (>= 20000 MiB free; NUMA-0 0..3 preferred, then 5..7) ----
declare -A GPU_FREE_MAP
if command -v nvidia-smi >/dev/null 2>&1; then
    while IFS=',' read -r g_idx g_free; do
        g_idx="$(echo "$g_idx" | tr -d '[:space:]')"
        g_free="$(echo "$g_free" | tr -d '[:space:]')"
        if [ -n "$g_idx" ] && [ -n "$g_free" ]; then
            GPU_FREE_MAP["$g_idx"]="$g_free"
        fi
    done < <(nvidia-smi --query-gpu=index,memory.free --format=csv,noheader,nounits)
else
    if [ "$DRY_RUN" -eq 1 ]; then
        echo "[scale_start] WARN: nvidia-smi not found (dry-run simulation mode)."
    else
        echo "[scale_start] ERROR: nvidia-smi not available on this host." >&2
        exit 1
    fi
fi

SELECTED_GPUS=()
if [ -n "$EXPLICIT_GPU_IDS" ]; then
    IFS=',' read -r -a REQ_GPUS <<< "$EXPLICIT_GPU_IDS"
    for gid in "${REQ_GPUS[@]}"; do
        gid="$(echo "$gid" | tr -d '[:space:]')"
        [ -z "$gid" ] && continue
        free_mib="${GPU_FREE_MAP[$gid]:-}"
        if [ -n "$free_mib" ]; then
            if [ "$free_mib" -lt "$MIN_FREE_VRAM_MIB" ]; then
                echo "[scale_start] ERROR: Requested GPU $gid has only ${free_mib} MiB free (< ${MIN_FREE_VRAM_MIB} MiB). Refusing to disturb busy GPU!" >&2
                exit 1
            fi
        elif [ "$DRY_RUN" -eq 0 ]; then
            echo "[scale_start] ERROR: Requested GPU $gid not found in nvidia-smi output." >&2
            exit 1
        fi
        SELECTED_GPUS+=("$gid")
    done
else
    # Prefer NUMA-0 (0,1,2,3) first, then NUMA-1 non-4 (5,6,7), then any other free GPU >= 20000 MiB
    PREF_ORDER=(0 1 2 3 5 6 7 4)
    for gid in "${PREF_ORDER[@]}"; do
        free_mib="${GPU_FREE_MAP[$gid]:-0}"
        if [ "$free_mib" -ge "$MIN_FREE_VRAM_MIB" ]; then
            SELECTED_GPUS+=("$gid")
            if [ "${#SELECTED_GPUS[@]}" -ge "$TARGET_GPUS" ]; then
                break
            fi
        fi
    done
    if [ "${#SELECTED_GPUS[@]}" -lt "$TARGET_GPUS" ]; then
        echo "[scale_start] ERROR: Needed $TARGET_GPUS free GPUs (>= ${MIN_FREE_VRAM_MIB} MiB free), found only ${#SELECTED_GPUS[@]} (${SELECTED_GPUS[*]:-none})." >&2
        exit 1
    fi
fi

# ---- 2. Auto-Detect Model: LoyalAI/loyal-6gb -> Qwen4-35B-A3B (--ple) -> Fallback Qwen3-30B-A3B-Q4_K_S ----
MODEL_KIND=""
MODEL_PATH=""
MODEL_ALIAS="qwen-local-server"
PLE_PATH=""
EXTRA_MODEL_ARGS=()
LLAMA_LD_EXTRA="$ROOT_DIR/runtime/llama-cpp/bin"

shopt -s nullglob
LOYAL_CANDS=("$ROOT_DIR"/models/loyal-6gb/loyal-6gb.gguf "$ROOT_DIR"/models/loyal-6gb/*.gguf)
QWEN4_CANDS=("$ROOT_DIR"/models/qwen4/*.gguf)
QWEN4_NGRAMS=("$ROOT_DIR"/models/qwen4/ngram/*.gguf)
QWEN3_CANDS=("$ROOT_DIR"/models/Qwen3-30B-A3B-Q4_K_S.gguf "$ROOT_DIR"/models/Qwen3-30B-A3B-*.gguf)
shopt -u nullglob

if [ "$MODEL_PROFILE" = "auto" ] || [ "$MODEL_PROFILE" = "loyal" ]; then
    for f in "${LOYAL_CANDS[@]}"; do
        case "$(basename "$f")" in
            *.part|tmp_*) continue ;;
            *)
                if [ -x "$LOYAL_LLAMA_BIN" ] || [ "$DRY_RUN" -eq 1 ]; then
                    MODEL_PATH="$f"
                    MODEL_KIND="loyal"
                    MODEL_ALIAS="loyal-6gb"
                    LLAMA_BIN="$LOYAL_LLAMA_BIN"
                    LLAMA_LD_EXTRA="$ROOT_DIR/runtime/llama-cpp-loyal/bin:$CUDA124_LIB_DIR:$CUDA124_LIB64_DIR"
                    EXTRA_MODEL_ARGS=(--jinja --reasoning off --temp 0.7 --top-p 0.95 --top-k 20 --min-p 0)
                    break
                fi
                ;;
        esac
    done
fi

if [ -z "$MODEL_PATH" ] && { [ "$MODEL_PROFILE" = "auto" ] || [ "$MODEL_PROFILE" = "qwen4" ]; }; then
    for f in "${QWEN4_CANDS[@]}"; do
        base="$(basename "$f")"
        case "$base" in
            *ngram*|*.part) continue ;;
            *)
                MODEL_PATH="$f"
                MODEL_KIND="qwen4"
                break
                ;;
        esac
    done
fi

if [ "$MODEL_KIND" = "qwen4" ]; then
    for nf in "${QWEN4_NGRAMS[@]}"; do
        case "$(basename "$nf")" in
            *.part) continue ;;
            *) PLE_PATH="$nf"; break ;;
        esac
    done
    if [ -n "$PLE_PATH" ]; then
        EXTRA_MODEL_ARGS=(--ple "$PLE_PATH" --jinja --reasoning-effort off)
    else
        EXTRA_MODEL_ARGS=(--jinja --reasoning-effort off)
    fi
elif [ -z "$MODEL_PATH" ]; then
    for f in "${QWEN3_CANDS[@]}"; do
        if [ -f "$f" ]; then
            MODEL_PATH="$f"
            MODEL_KIND="qwen3"
            break
        fi
    done
    EXTRA_MODEL_ARGS=(--jinja --reasoning off --reasoning-effort off --chat-template-kwargs '{"enable_thinking":false}')
fi

if [ -z "$MODEL_PATH" ]; then
    if [ "$DRY_RUN" -eq 1 ]; then
        MODEL_KIND="qwen3_fallback_preview"
        MODEL_PATH="$ROOT_DIR/models/Qwen3-30B-A3B-Q4_K_S.gguf"
    else
        echo "[scale_start] ERROR: No GGUF model found in $ROOT_DIR/models/qwen4/ or $ROOT_DIR/models/." >&2
        exit 1
    fi
fi

# ---- 3. Build Per-Replica Mapping & LB Backends Spec ----
LB_BACKENDS=""
REPLICA_PORTS=()
for idx in "${!SELECTED_GPUS[@]}"; do
    gid="${SELECTED_GPUS[$idx]}"
    rport=$((BASE_REPLICA_PORT + idx))
    REPLICA_PORTS+=("$rport")
    entry="http://127.0.0.1:${rport}:gpu${gid}"
    if [ -z "$LB_BACKENDS" ]; then
        LB_BACKENDS="$entry"
    else
        LB_BACKENDS="${LB_BACKENDS},${entry}"
    fi
done

echo "[scale_start] Root directory   : $ROOT_DIR"
echo "[scale_start] Selected GPUs    : ${SELECTED_GPUS[*]} (min free >= ${MIN_FREE_VRAM_MIB} MiB)"
echo "[scale_start] Model selected   : [$MODEL_KIND] $MODEL_PATH"
[ -n "$PLE_PATH" ] && echo "[scale_start] Qwen4 PLE ngram  : $PLE_PATH"
echo "[scale_start] Replica mapping  :"
for idx in "${!SELECTED_GPUS[@]}"; do
    gid="${SELECTED_GPUS[$idx]}"
    rport="${REPLICA_PORTS[$idx]}"
    echo "    - GPU ${gid} (free=${GPU_FREE_MAP[$gid]:-N/A} MiB) -> http://127.0.0.1:${rport} (ctx=${CTX_SIZE}, np=${SLOTS_PER_GPU})"
done
echo "[scale_start] Load balancer    : http://127.0.0.1:${LB_PORT} -> --backends ${LB_BACKENDS}"
echo "[scale_start] FastAPI + SPA    : http://0.0.0.0:${API_PORT} (--workers ${API_WORKERS}, ZHIWU_SERVE_FRONTEND_DIST=$ROOT_DIR/dist)"

if [ "$DRY_RUN" -eq 1 ]; then
    echo "[scale_start] DRY-RUN complete: zero processes, PID files, or GPUs were modified."
    exit 0
fi

# ---- 4. Live Launch (Only Executed When Not --dry-run) ----
if [ ! -x "$LLAMA_BIN" ]; then
    echo "[scale_start] ERROR: Missing executable $LLAMA_BIN" >&2
    exit 1
fi
if [ ! -x "$PYTHON_BIN" ]; then
    echo "[scale_start] ERROR: Missing Python runtime $PYTHON_BIN" >&2
    exit 1
fi

mkdir -p "$ROOT_DIR/run" "$ROOT_DIR/logs" "$ROOT_DIR/data"

# Cleanly stop any prior single-GPU or scale-out services managed by this folder first
if [ -x "$SCRIPT_DIR/scale_stop.sh" ]; then
    "$SCRIPT_DIR/scale_stop.sh" || true
fi
if [ -x "$ROOT_DIR/stop.sh" ]; then
    "$ROOT_DIR/stop.sh" || true
fi

wait_http_ok() {
    local url="$1"
    local label="$2"
    local max_sec="${3:-120}"
    local elapsed=0
    while [ "$elapsed" -lt "$max_sec" ]; do
        if curl -fsS --noproxy '*' --max-time 2 "$url" >/dev/null 2>&1; then
            echo "[scale_start] READY: $label ($url)"
            return 0
        fi
        sleep 2
        elapsed=$((elapsed + 2))
    done
    echo "[scale_start] ERROR: Timed out waiting for $label at $url (${max_sec}s)" >&2
    return 1
}

export LD_LIBRARY_PATH="${LLAMA_LD_EXTRA}:${LD_LIBRARY_PATH:-}"

for idx in "${!SELECTED_GPUS[@]}"; do
    gid="${SELECTED_GPUS[$idx]}"
    rport="${REPLICA_PORTS[$idx]}"
    pid_file="$ROOT_DIR/run/scale_llm_gpu${gid}.pid"
    log_file="$ROOT_DIR/logs/scale_llm_gpu${gid}.log"
    echo "[scale_start] Starting llama-server replica on GPU ${gid} -> 127.0.0.1:${rport} (model=$MODEL_ALIAS) ..."
    CUDA_VISIBLE_DEVICES="$gid" nohup "$LLAMA_BIN" \
        -m "$MODEL_PATH" \
        "${EXTRA_MODEL_ARGS[@]}" \
        --host 127.0.0.1 \
        --port "$rport" \
        --alias "$MODEL_ALIAS" \
        -ngl 99 \
        -fa on \
        -ctk q8_0 \
        -ctv q8_0 \
        -c "$CTX_SIZE" \
        -np "$SLOTS_PER_GPU" \
        -t "$THREADS_PER_REPLICA" \
        -tb "$THREADS_PER_REPLICA" \
        --metrics \
        >"$log_file" 2>&1 </dev/null &
    echo $! >"$pid_file"
done

for idx in "${!SELECTED_GPUS[@]}"; do
    gid="${SELECTED_GPUS[$idx]}"
    rport="${REPLICA_PORTS[$idx]}"
    wait_http_ok "http://127.0.0.1:${rport}/health" "llama-server GPU ${gid}" 180
done

# Launch Sticky-Prefix Multi-GPU Load Balancer on 127.0.0.1:18080
echo "[scale_start] Starting sticky-prefix LB on 127.0.0.1:${LB_PORT} ..."
CUDA_VISIBLE_DEVICES="" nohup "$PYTHON_BIN" "$LB_SCRIPT" \
    --host 127.0.0.1 \
    --port "$LB_PORT" \
    --backends "$LB_BACKENDS" \
    --health-interval 5.0 \
    >"$ROOT_DIR/logs/scale_lb.log" 2>&1 </dev/null &
echo $! >"$ROOT_DIR/run/scale_lb.pid"
wait_http_ok "http://127.0.0.1:${LB_PORT}/health" "multi_gpu_lb" 30

# Launch Multi-Worker FastAPI + Single-Origin Vue SPA on 0.0.0.0:18000 (CPU-only, zero GPU VRAM!)
echo "[scale_start] Starting FastAPI (--workers ${API_WORKERS}) on 0.0.0.0:${API_PORT} ..."
(
    cd "$ROOT_DIR/backend"
    export CUDA_VISIBLE_DEVICES=""
    export PYTHONPATH="$ROOT_DIR/backend/src:$ROOT_DIR/backend"
    export ZHIWU_SERVER_MODE="true"
    export ZHIWU_LOCAL_QWEN_BASE_URL="http://127.0.0.1:${LB_PORT}/v1"
    export ZHIWU_LOCAL_QWEN_MODEL="$MODEL_ALIAS"
    export ZHIWU_LOCAL_QWEN_TIMEOUT_S="180"
    export ZHIWU_LOCAL_QWEN_REASONING_EFFORT="off"
    export ZHIWU_ORCHESTRATOR_ENABLED="true"
    export ZHIWU_ORCHESTRATOR_TOPOLOGY="${ZHIWU_ORCHESTRATOR_TOPOLOGY:-supervisor}"
    export ZHIWU_SERVER_DB="$ROOT_DIR/data/server.sqlite3"
    export ZHIWU_SERVE_FRONTEND_DIST="$ROOT_DIR/dist"
    export COLLAB_MAS_MAX_NEW_TOKENS="${COLLAB_MAS_MAX_NEW_TOKENS:-448}"
    export ROUNDTABLE_LOCAL_FILES_ONLY="true"
    export ROUNDTABLE_EMBED_LOCAL_FILES_ONLY="true"
    export HF_HUB_OFFLINE="1"
    export DEEPSEEK_API_KEY=""
    export DEEPSEEK_BASE_URL=""
    export QWEN_API_KEY=""
    export OPENAI_API_KEY=""
    export NO_PROXY="127.0.0.1,localhost,::1"
    nohup "$PYTHON_BIN" -m uvicorn collab_mas.frontend_api:create_app \
        --factory \
        --host 0.0.0.0 \
        --port "$API_PORT" \
        --workers "$API_WORKERS" \
        >"$ROOT_DIR/logs/api.log" 2>&1 </dev/null &
    echo $! >"$ROOT_DIR/run/api.pid"
)

wait_http_ok "http://127.0.0.1:${API_PORT}/healthz" "FastAPI multi-worker (${API_WORKERS}w)" 120
echo "[scale_start] ALL READY: SPA/API=http://0.0.0.0:${API_PORT}/ | LB=http://127.0.0.1:${LB_PORT}/lb/status"
