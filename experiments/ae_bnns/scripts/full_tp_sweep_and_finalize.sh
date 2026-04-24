#!/usr/bin/env bash
# Full TP-split sweep in parallel mode, then re-test the winning split in async.
# Total ETA: 12-16 hours wall time depending on export count.
set -euo pipefail

ROOT="$(cd "$(dirname "$0")/../../.." && pwd)"
SCRIPTS="$ROOT/experiments/ae_bnns/scripts"
RUNNER="$SCRIPTS/run_pipeline_with_asmonitor.sh"
ASMONITOR_DIR="$(cd "$ROOT/../asmonitor" && pwd)"

cd "$ROOT"

cool_check() {
    swift run --package-path "$ASMONITOR_DIR" -c release asmonitor --json 2>/dev/null \
        | grep -E '"cpu_temp_c"' | head -1 | grep -oE '[0-9]+\.[0-9]+' | head -1
}

echo "==========================================="
echo "STAGE 1: TP-split sweep in PARALLEL mode (61 splits, ~12-15h)"
echo "==========================================="
"$SCRIPTS/sweep_tp_splits_v2.sh" parallel 2>&1 | tee "$ROOT/experiments/ae_bnns/results/full_sweep_stage1.log"

# Pick latest sweep results TSV
SWEEP_TSV=$(ls -t "$ROOT"/experiments/ae_bnns/results/tpsweep_parallel_*.tsv 2>/dev/null | head -1)
if [[ -z "$SWEEP_TSV" || ! -f "$SWEEP_TSV" ]]; then
    echo "No sweep TSV found; aborting"; exit 1
fi
echo
echo "Sweep TSV: $SWEEP_TSV"

# Find best n_ane = lowest cycle p50 (column 7, 1-based: n_ane n_gpu schedule v_p50 l_p50 ae_p50 cycle Hz)
BEST_LINE=$(tail -n +2 "$SWEEP_TSV" | awk -F'\t' '$7 != "" {print $0}' | sort -t$'\t' -k7 -n | head -1)
BEST_N_ANE=$(echo "$BEST_LINE" | awk -F'\t' '{print $1}')
BEST_CYCLE=$(echo "$BEST_LINE" | awk -F'\t' '{print $7}')
BEST_HZ=$(echo "$BEST_LINE" | awk -F'\t' '{print $8}')

echo
echo "==========================================="
echo "STAGE 2: Re-test best split (n_ane=$BEST_N_ANE, parallel cycle=$BEST_CYCLE ms / $BEST_HZ Hz) in ASYNC mode"
echo "==========================================="

# Re-export the winning split if it was deleted by stage 1 cleanup
n_gpu=$((304 - BEST_N_ANE))
if [[ ! -d "models/l_tp_mlp_ane_n${BEST_N_ANE}_blk00.mlpackage" ]]; then
    echo "Re-exporting winning split n_ane=$BEST_N_ANE..."
    uv run --with torch --with safetensors --with numpy --with coremltools \
        experiments/l_tp/export_l_tp.py --n-ane "$BEST_N_ANE" 2>&1 | tail -10
fi

echo "Cooling 180s for async test..."
sleep 180
echo "CPU temp: $(cool_check)°C"

LOG_TMP=$(mktemp)
"$RUNNER" "FINAL_async_n${BEST_N_ANE}" \
    --v-engine ane --l-engine tp --l-tp-n-ane "$BEST_N_ANE" \
    --ae-engine cpu --schedule async --warmup 5 --iters 60 2>&1 | tee "$LOG_TMP"

ASYNC_CYCLE=$(grep "amortized cycle" "$LOG_TMP" | grep -oE '[0-9]+\.[0-9]+ ms' | head -1 | grep -oE '[0-9]+\.[0-9]+')
ASYNC_HZ=$(grep "amortized cycle" "$LOG_TMP" | grep -oE '[0-9]+\.[0-9]+ Hz' | head -1 | grep -oE '[0-9]+\.[0-9]+')
rm -f "$LOG_TMP"

FINAL_TSV="$ROOT/experiments/ae_bnns/results/final_winner_$(date +%H%M%S).tsv"
echo -e "n_ane\tparallel_cycle\tparallel_Hz\tasync_cycle\tasync_Hz" > "$FINAL_TSV"
echo -e "${BEST_N_ANE}\t${BEST_CYCLE}\t${BEST_HZ}\t${ASYNC_CYCLE}\t${ASYNC_HZ}" >> "$FINAL_TSV"

echo
echo "==========================================="
echo "FINAL WINNER:"
column -t -s $'\t' "$FINAL_TSV"
echo "==========================================="
echo "Pick the lower of (parallel_cycle, async_cycle) as the shipped topology."
