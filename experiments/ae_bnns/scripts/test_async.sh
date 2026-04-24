#!/usr/bin/env bash
# Test async pipeline mode (no per-iter barrier) on the best topology from
# the enumeration sweep. Run with multiple iter counts to see steady-state
# amortization (more iters = closer to true engine duty-cycle ceiling).
set -euo pipefail

ROOT="$(cd "$(dirname "$0")/../../.." && pwd)"
RUNNER="$ROOT/experiments/ae_bnns/scripts/run_pipeline_with_asmonitor.sh"
ASMONITOR_DIR="$(cd "$ROOT/../asmonitor" && pwd)"

cd "$ROOT"

# Topology from enum: V-ANE + L-TP(191) + AE-CPU is the established best.
# We test async + a few sanity baselines for direct comparison.
COMBOS=(
    # Baseline parallel for direct comparison (per-iter barrier, K=1)
    "PARALLEL_baseline|ane|tp|191|parallel|30|"
    # Async (no V stagger)
    "ASYNC_n60|ane|tp|191|async|60|"
    "ASYNC_n100|ane|tp|191|async|100|"
    # Async with V-stagger (V_t finishes right when L_{t-1} ends → L back-to-back)
    "ASYNC_STAGGER_n60|ane|tp|191|async|60|--async-v-stagger"
    "ASYNC_STAGGER_n100|ane|tp|191|async|100|--async-v-stagger"
)

cool_check() {
    swift run --package-path "$ASMONITOR_DIR" -c release asmonitor --json 2>/dev/null \
        | grep -E '"cpu_temp_c"' | head -1 | grep -oE '[0-9]+\.[0-9]+' | head -1
}

cool_to() {
    local target="$1" sleep_secs="$2"
    echo "  cooling ${sleep_secs}s, target ≤${target}°C..."
    sleep "$sleep_secs"
    echo "  CPU temp: $(cool_check)°C"
}

ts=$(date +%H%M%S)
RESULTS_TSV="$ROOT/experiments/ae_bnns/results/async_test_${ts}.tsv"
echo -e "tag\tschedule\titers\tcycle_p50\tHz\tnote" > "$RESULTS_TSV"

for combo in "${COMBOS[@]}"; do
    IFS='|' read -r tag v_eng l_eng n_ane schedule iters extra <<<"$combo"
    echo
    echo "=========================================="
    echo "[$tag] V=$v_eng  L=$l_eng (n=$n_ane)  schedule=$schedule  iters=$iters  extra=$extra"
    echo "=========================================="

    cool_to 65 240

    args=(--v-engine "$v_eng" --l-engine "$l_eng" --ae-engine cpu --schedule "$schedule" --warmup 5 --iters "$iters")
    if [[ "$l_eng" == "tp" ]]; then
        args+=(--l-tp-n-ane "$n_ane")
    fi
    if [[ -n "$extra" ]]; then
        args+=($extra)
    fi

    LOG_TMP=$(mktemp)
    "$RUNNER" "$tag" "${args[@]}" 2>&1 | tee "$LOG_TMP"

    # Async prints "amortized cycle"; barrier modes print "measured concurrent p50"
    if [[ "$schedule" == "async" ]]; then
        cycle=$(grep "amortized cycle" "$LOG_TMP" | grep -oE '[0-9]+\.[0-9]+ ms' | head -1 | grep -oE '[0-9]+\.[0-9]+')
        hz=$(grep "amortized cycle" "$LOG_TMP" | grep -oE '[0-9]+\.[0-9]+ Hz' | head -1 | grep -oE '[0-9]+\.[0-9]+')
        per_iter_p50=$(grep "pipeline.concurrent_cycle" "$LOG_TMP" | head -1 | grep -oE 'p50=[0-9.]+' | head -1 | cut -d= -f2)
        note="per-iter-delta-p50=${per_iter_p50}"
    else
        cycle=$(grep "measured concurrent p50" "$LOG_TMP" | grep -oE '[0-9]+\.[0-9]+' | head -1)
        hz=$(grep "measured concurrent p50" "$LOG_TMP" | grep -oE 'Hz=[0-9.]+' | cut -d= -f2)
        note="barrier-per-iter"
    fi

    echo -e "${tag}\t${schedule}\t${iters}\t${cycle}\t${hz}\t${note}" | tee -a "$RESULTS_TSV"
    rm -f "$LOG_TMP"
done

echo
echo "Done. Results: $RESULTS_TSV"
column -t -s $'\t' "$RESULTS_TSV"
