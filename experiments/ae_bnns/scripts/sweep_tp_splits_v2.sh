#!/usr/bin/env bash
# Sweep TP splits in pipeline context. Auto-exports missing splits.
# Defaults to V-ANE + L-TP(n) + AE-CPU + parallel schedule (the established best).
#
# Usage: sweep_tp_splits_v2.sh [schedule]   # schedule: parallel (default) or async
set -euo pipefail

SCHEDULE="${1:-parallel}"
ROOT="$(cd "$(dirname "$0")/../../.." && pwd)"
RUNNER="$ROOT/experiments/ae_bnns/scripts/run_pipeline_with_asmonitor.sh"
ASMONITOR_DIR="$(cd "$ROOT/../asmonitor" && pwd)"
EXPORT_SCRIPT="$ROOT/experiments/l_tp/export_l_tp.py"

cd "$ROOT"

# Splits to test (n_ane). Range 1..301 step 5 = 61 values.
# WARN: full sweep ~16h wall time (10h exports + 6h cool runs).
N_ANE_LIST=()
for n in $(seq 1 5 301); do N_ANE_LIST+=("$n"); done

cool_check() {
    swift run --package-path "$ASMONITOR_DIR" -c release asmonitor --json 2>/dev/null \
        | grep -E '"cpu_temp_c"' | head -1 | grep -oE '[0-9]+\.[0-9]+' | head -1
}

ensure_split() {
    local n_ane="$1"
    local n_gpu=$((304 - n_ane))
    # Check ALL 18 blocks (blk00..blk17) for both ANE and GPU shards.
    # A prior run can leave a partial export (e.g. blk00 exists but blk13 missing)
    # which silently breaks the runner — must verify the full set.
    local missing=0
    for b in $(seq -f "%02g" 0 17); do
        if [[ ! -d "models/l_tp_mlp_ane_n${n_ane}_blk${b}.mlpackage" ]]; then missing=1; break; fi
        if [[ ! -d "models/l_tp_mlp_gpu_n${n_gpu}_blk${b}.mlpackage" ]]; then missing=1; break; fi
    done
    if [[ $missing -eq 0 ]]; then
        echo "  [exists] n_ane=$n_ane n_gpu=$n_gpu (all 18 blocks)"
        return 0
    fi
    # Wipe any partial state first, otherwise CoreML cache can confuse the export.
    rm -rf "models/l_tp_mlp_ane_n${n_ane}_blk"*.mlpackage 2>/dev/null || true
    rm -rf "models/l_tp_mlp_gpu_n${n_gpu}_blk"*.mlpackage 2>/dev/null || true
    echo "  [exporting] n_ane=$n_ane n_gpu=$n_gpu (ETA ~10 min)"
    uv run --with torch --with safetensors --with numpy --with coremltools \
        "$EXPORT_SCRIPT" --n-ane "$n_ane" 2>&1 | tail -10
    # Re-verify all 18 blocks after export
    for b in $(seq -f "%02g" 0 17); do
        if [[ ! -d "models/l_tp_mlp_ane_n${n_ane}_blk${b}.mlpackage" ]]; then
            echo "  [FAIL] export of n_ane=$n_ane missing ane blk${b}"; return 1
        fi
        if [[ ! -d "models/l_tp_mlp_gpu_n${n_gpu}_blk${b}.mlpackage" ]]; then
            echo "  [FAIL] export of n_ane=$n_ane missing gpu blk${b}"; return 1
        fi
    done
    echo "  [done] n_ane=$n_ane exported (all 18 blocks)"
    return 0
}

ts=$(date +%H%M%S)
RESULTS_TSV="$ROOT/experiments/ae_bnns/results/tpsweep_${SCHEDULE}_${ts}.tsv"
echo -e "n_ane\tn_gpu\tschedule\tv_p50\tl_p50\tae_p50\tcycle\tHz" > "$RESULTS_TSV"
echo "Results -> $RESULTS_TSV"

# Resume: if RESUME_TSV env var is set + file exists, copy already-done rows
# into the new TSV and skip those n_ane values during the loop. Useful when
# a sweep was killed mid-flight (e.g. disk-full) and you want to skip the
# splits that already produced valid data.
DONE_NS=""
if [[ -n "${RESUME_TSV:-}" && -f "$RESUME_TSV" ]]; then
    echo "Resuming from: $RESUME_TSV"
    tail -n +2 "$RESUME_TSV" | awk -F'\t' '$4 != "" && $5 != "" && $7 != ""' >> "$RESULTS_TSV"
    DONE_NS=$(tail -n +2 "$RESUME_TSV" | awk -F'\t' '$4 != "" && $5 != "" && $7 != "" {print $1}' | sort -nu | tr '\n' ' ')
    echo "Already-done n_ane: $DONE_NS"
fi
is_done() {
    local n="$1"
    for d in $DONE_NS; do [[ "$d" == "$n" ]] && return 0; done
    return 1
}

START=$(date +%s)

for n_ane in "${N_ANE_LIST[@]}"; do
    n_gpu=$((304 - n_ane))
    if is_done "$n_ane"; then
        echo "[skip] n_ane=$n_ane already in resume TSV"
        continue
    fi
    echo
    echo "=========================================="
    echo "[tp_n${n_ane}_${SCHEDULE}]  n_ane=${n_ane}  n_gpu=${n_gpu}  schedule=${SCHEDULE}"
    echo "=========================================="

    # Ensure mlpackages exist (export if needed; export doesn't compete with pipeline since
    # we do it before cooldown).
    if ! ensure_split "$n_ane"; then
        echo "skipping n_ane=$n_ane"
        continue
    fi

    echo "  cooling 180s..."
    sleep 180
    echo "  CPU temp: $(cool_check)°C"

    LOG_TMP=$(mktemp)
    if ! "$RUNNER" "tp_n${n_ane}_${SCHEDULE}" \
        --v-engine ane --l-engine tp --l-tp-n-ane "$n_ane" \
        --ae-engine cpu --schedule "$SCHEDULE" \
        --warmup 5 --iters 30 2>&1 | tee "$LOG_TMP"; then
        echo "  [FAIL] runner exited non-zero for n_ane=$n_ane; cleaning + skipping"
        rm -f "$LOG_TMP"
        rm -rf "models/l_tp_mlp_ane_n${n_ane}_blk"*.mlpackage 2>/dev/null || true
        rm -rf "models/l_tp_mlp_gpu_n${n_gpu}_blk"*.mlpackage 2>/dev/null || true
        bash scripts/cleanup_cache.sh 2>&1 | tail -3 || true
        continue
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

    echo -e "${n_ane}\t${n_gpu}\t${SCHEDULE}\t${v_p50}\t${l_p50}\t${ae_p50}\t${cycle}\t${hz}" \
        | tee -a "$RESULTS_TSV"
    rm -f "$LOG_TMP"

    # Free disk: each split's 36 mlpackage shards are ~192 MB each = ~7 GB.
    # 60 splits × 7 GB > free disk; delete this split's shards before next.
    # Pre-block packages (l_tp_pre_blk*) are shared and stay.
    echo "  cleaning up split mlpackages and CoreML caches..."
    rm -rf "models/l_tp_mlp_ane_n${n_ane}_blk"*.mlpackage 2>/dev/null || true
    rm -rf "models/l_tp_mlp_gpu_n${n_gpu}_blk"*.mlpackage 2>/dev/null || true
    bash scripts/cleanup_cache.sh 2>&1 | tail -3 || true
    df -h / | tail -1
done

ELAPSED=$(( $(date +%s) - START ))
echo
echo "=========================================="
echo "Done in ${ELAPSED}s ($(printf '%dm%02ds' $((ELAPSED/60)) $((ELAPSED%60))))"
echo "Results: $RESULTS_TSV"
column -t -s $'\t' "$RESULTS_TSV"
