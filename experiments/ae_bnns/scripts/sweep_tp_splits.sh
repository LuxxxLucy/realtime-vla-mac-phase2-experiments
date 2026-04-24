#!/usr/bin/env bash
# Sweep L-TP n_ane splits within the established best topology + schedule.
# Run *after* `test_async.sh` has validated the schedule choice.
#
# Usage:
#   sweep_tp_splits.sh <schedule>   # e.g. parallel, async
#
# Splits to test = whatever mlpackages exist on disk for both ANE+GPU shards.
# Add new splits via experiments/l_tp/export_l_tp.py --n-ane N.
set -euo pipefail

SCHEDULE="${1:-parallel}"

ROOT="$(cd "$(dirname "$0")/../../.." && pwd)"
RUNNER="$ROOT/experiments/ae_bnns/scripts/run_pipeline_with_asmonitor.sh"
ASMONITOR_DIR="$(cd "$ROOT/../asmonitor" && pwd)"

cd "$ROOT"

# Discover available splits — n_ane values where BOTH ANE and GPU shards exist
ANE_NS=$(ls models/ | grep -oE "l_tp_mlp_ane_n[0-9]+" | grep -oE "[0-9]+" | sort -nu)
SPLITS=()
for n in $ANE_NS; do
    n_gpu=$((304 - n))
    if [[ -d "models/l_tp_mlp_gpu_n${n_gpu}_blk00.mlpackage" ]]; then
        SPLITS+=("$n")
    fi
done
echo "Available TP splits (n_ane): ${SPLITS[*]}"

cool_check() {
    swift run --package-path "$ASMONITOR_DIR" -c release asmonitor --json 2>/dev/null \
        | grep -E '"cpu_temp_c"' | head -1 | grep -oE '[0-9]+\.[0-9]+' | head -1
}

ts=$(date +%H%M%S)
RESULTS_TSV="$ROOT/experiments/ae_bnns/results/tp_sweep_${SCHEDULE}_${ts}.tsv"
echo -e "n_ane\tn_gpu\tschedule\tcycle\tHz" > "$RESULTS_TSV"

for n_ane in "${SPLITS[@]}"; do
    n_gpu=$((304 - n_ane))
    tag="tp_n${n_ane}_${SCHEDULE}"
    echo
    echo "=========================================="
    echo "[$tag] n_ane=$n_ane  n_gpu=$n_gpu  schedule=$SCHEDULE"
    echo "=========================================="

    echo "  cooling 240s..."
    sleep 240
    echo "  CPU temp: $(cool_check)°C"

    LOG_TMP=$(mktemp)
    "$RUNNER" "$tag" \
        --v-engine ane --l-engine tp --l-tp-n-ane "$n_ane" \
        --ae-engine cpu --schedule "$SCHEDULE" \
        --warmup 5 --iters 30 2>&1 | tee "$LOG_TMP"

    if [[ "$SCHEDULE" == "async" ]]; then
        cycle=$(grep "amortized cycle" "$LOG_TMP" | grep -oE '[0-9]+\.[0-9]+ ms' | head -1 | grep -oE '[0-9]+\.[0-9]+')
        hz=$(grep "amortized cycle" "$LOG_TMP" | grep -oE '[0-9]+\.[0-9]+ Hz' | head -1 | grep -oE '[0-9]+\.[0-9]+')
    else
        cycle=$(grep "measured concurrent p50" "$LOG_TMP" | grep -oE '[0-9]+\.[0-9]+' | head -1)
        hz=$(grep "measured concurrent p50" "$LOG_TMP" | grep -oE 'Hz=[0-9.]+' | cut -d= -f2)
    fi

    echo -e "${n_ane}\t${n_gpu}\t${SCHEDULE}\t${cycle}\t${hz}" | tee -a "$RESULTS_TSV"
    rm -f "$LOG_TMP"
done

echo
echo "Done. Results: $RESULTS_TSV"
column -t -s $'\t' "$RESULTS_TSV"
