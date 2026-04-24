#!/usr/bin/env bash
# Focused sweep over n_ane values around prior optimum (n_ane=191).
# Each split: clean up disk if low, export if missing, cool 240s, run bench.
# Appends rows to the supplied RESULTS_TSV; resume-able (skips rows already in TSV).
set -euo pipefail

SCHEDULE="${1:-parallel}"
RESULTS_TSV="${2:-experiments/ae_bnns/results/focused_tp_${SCHEDULE}_$(date +%H%M%S).tsv}"

ROOT="$(cd "$(dirname "$0")/../../.." && pwd)"
RUNNER="$ROOT/experiments/ae_bnns/scripts/run_pipeline_with_asmonitor.sh"
ASMONITOR_DIR="$(cd "$ROOT/../asmonitor" && pwd)"
EXPORT_SCRIPT="$ROOT/experiments/l_tp/export_l_tp.py"

cd "$ROOT"

N_ANE_LIST=(176 181 186 191 196 201 206 216 226 236 246 260)

if [[ ! -f "$RESULTS_TSV" ]]; then
    echo -e "n_ane\tn_gpu\tschedule\tv_p50\tl_p50\tae_p50\tcycle\tHz" > "$RESULTS_TSV"
fi
echo "Results -> $RESULTS_TSV"
DONE_NS=$(tail -n +2 "$RESULTS_TSV" | awk -F'\t' '$7 != "" {print $1}' | sort -nu | tr '\n' ' ')

cool_check() {
    swift run --package-path "$ASMONITOR_DIR" -c release asmonitor --json 2>/dev/null \
        | grep -oE '"cpu_temp_c":[0-9.]+' | head -1 | cut -d: -f2
}

ensure_split() {
    local n_ane="$1"
    local n_gpu=$((304 - n_ane))
    local missing=0
    for b in $(seq -f "%02g" 0 17); do
        if [[ ! -d "models/l_tp_mlp_ane_n${n_ane}_blk${b}.mlpackage" ]]; then missing=1; break; fi
        if [[ ! -d "models/l_tp_mlp_gpu_n${n_gpu}_blk${b}.mlpackage" ]]; then missing=1; break; fi
    done
    if [[ $missing -eq 0 ]]; then
        echo "  [exists] n_ane=$n_ane n_gpu=$n_gpu"; return 0
    fi
    rm -rf "models/l_tp_mlp_ane_n${n_ane}_blk"*.mlpackage 2>/dev/null || true
    rm -rf "models/l_tp_mlp_gpu_n${n_gpu}_blk"*.mlpackage 2>/dev/null || true
    echo "  [exporting] n_ane=$n_ane n_gpu=$n_gpu"
    uv run --with torch --with safetensors --with numpy --with coremltools \
        "$EXPORT_SCRIPT" --n-ane "$n_ane" 2>&1 | tail -5
    for b in $(seq -f "%02g" 0 17); do
        if [[ ! -d "models/l_tp_mlp_ane_n${n_ane}_blk${b}.mlpackage" ]] \
           || [[ ! -d "models/l_tp_mlp_gpu_n${n_gpu}_blk${b}.mlpackage" ]]; then
            echo "  [FAIL] export of n_ane=$n_ane missing a block"; return 1
        fi
    done
    echo "  [done] n_ane=$n_ane exported"
    return 0
}

for n_ane in "${N_ANE_LIST[@]}"; do
    n_gpu=$((304 - n_ane))
    for d in $DONE_NS; do [[ "$d" == "$n_ane" ]] && { echo "[skip] n_ane=$n_ane already in TSV"; continue 2; }; done
    echo
    echo "=========================================="
    echo "[focused n_ane=$n_ane n_gpu=$n_gpu schedule=$SCHEDULE]"
    echo "=========================================="

    # Aggressive disk management: wipe other splits' mlpackages + cache if needed.
    bash scripts/cleanup_cache.sh 2>&1 | tail -3 || true
    df -h / | tail -1

    if ! ensure_split "$n_ane"; then
        echo "skipping n_ane=$n_ane"; continue
    fi

    echo "  cooling 240s..."; sleep 240
    echo "  CPU temp: $(cool_check)°C"

    LOG_TMP=$(mktemp)
    if ! "$RUNNER" "focused_n${n_ane}_${SCHEDULE}" \
        --v-engine ane --l-engine tp --l-tp-n-ane "$n_ane" \
        --ae-engine cpu --schedule "$SCHEDULE" \
        --warmup 5 --iters 30 2>&1 | tee "$LOG_TMP"; then
        echo "  [FAIL] runner; skipping"; rm -f "$LOG_TMP"; continue
    fi

    v_p50=$(grep "concurrent.v" "$LOG_TMP" | head -1 | grep -oE 'p50=[0-9.]+' | head -1 | cut -d= -f2)
    l_p50=$(grep "concurrent.l" "$LOG_TMP" | head -1 | grep -oE 'p50=[0-9.]+' | head -1 | cut -d= -f2)
    ae_p50=$(grep "concurrent.ae" "$LOG_TMP" | head -1 | grep -oE 'p50=[0-9.]+' | head -1 | cut -d= -f2)
    if [[ "$SCHEDULE" == "async" ]]; then
        cycle=$(grep "amortized cycle" "$LOG_TMP" | grep -oE '[0-9]+\.[0-9]+ ms' | head -1 | grep -oE '[0-9]+\.[0-9]+')
        hz=$(grep "amortized cycle" "$LOG_TMP" | grep -oE '[0-9]+\.[0-9]+ Hz' | head -1 | grep -oE '[0-9]+\.[0-9]+')
    else
        cycle=$(grep "measured concurrent p50" "$LOG_TMP" | grep -oE '[0-9]+\.[0-9]+' | head -1)
        hz=$(grep "measured concurrent p50" "$LOG_TMP" | grep -oE 'Hz=[0-9.]+' | cut -d= -f2)
    fi
    echo -e "${n_ane}\t${n_gpu}\t${SCHEDULE}\t${v_p50}\t${l_p50}\t${ae_p50}\t${cycle}\t${hz}" | tee -a "$RESULTS_TSV"
    rm -f "$LOG_TMP"

    # Immediate cleanup to keep disk headroom.
    rm -rf "models/l_tp_mlp_ane_n${n_ane}_blk"*.mlpackage 2>/dev/null || true
    rm -rf "models/l_tp_mlp_gpu_n${n_gpu}_blk"*.mlpackage 2>/dev/null || true
    # DO NOT wipe pi0_cli/coreml-cache every split — only when low.
done

echo
echo "Done. Results: $RESULTS_TSV"
column -t -s $'\t' "$RESULTS_TSV"
