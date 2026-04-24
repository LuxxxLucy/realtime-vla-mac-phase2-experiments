#!/usr/bin/env bash
# Enumerate untested (V_engine, L_engine, schedule) combos with proper cooldown.
# Each combo runs 5 warmup + 30 iters; iter log + asmonitor stream captured.
# Uses 4-min cooldown between runs (CPU/SoC must be ≤ 65°C at start).
set -euo pipefail

ROOT="$(cd "$(dirname "$0")/../../.." && pwd)"
RUNNER="$ROOT/experiments/ae_bnns/scripts/run_pipeline_with_asmonitor.sh"
ASMONITOR_DIR="$(cd "$ROOT/../asmonitor" && pwd)"

cd "$ROOT"

# Combos to run: (tag, --v-engine, --l-engine, [--l-tp-n-ane N], --schedule)
# Format: tag|v|l|n_ane|schedule
COMBOS=(
    # Re-run winner for variance baseline
    "REPEAT_vane_tp191_par|ane|tp|191|parallel"
    # Untested untried (V=GPU)
    "vgpu_lane_vae|gpu|ane|0|vae_chained"
    "vgpu_tp191_vae|gpu|tp|191|vae_chained"
    "vgpu_tp260_chn|gpu|tp|260|chained"
    "vgpu_tp260_vae|gpu|tp|260|vae_chained"
    # Untested untried (V=ANE)
    "vane_lane_chn|ane|ane|0|chained"
    "vane_lane_vae|ane|ane|0|vae_chained"
    "vane_tp191_chn|ane|tp|191|chained"
    "vane_tp260_chn|ane|tp|260|chained"
    "vane_tp260_vae|ane|tp|260|vae_chained"
)

cool_check() {
    local temp
    temp=$(swift run --package-path "$ASMONITOR_DIR" -c release asmonitor --json 2>/dev/null \
           | grep -E '"cpu_temp_c"' | head -1 | grep -oE '[0-9]+\.[0-9]+' | head -1)
    echo "$temp"
}

cool_to() {
    local target="$1"
    local sleep_secs="$2"
    echo "  cooling ${sleep_secs}s, target ≤${target}°C..."
    sleep "$sleep_secs"
    local t
    t=$(cool_check)
    echo "  CPU temp: ${t}°C"
}

START=$(date +%s)
RESULTS_TSV="$ROOT/experiments/ae_bnns/results/enum_summary_$(date +%H%M%S).tsv"
echo -e "tag\tv\tl\tn_ane\tschedule\tv_p50\tl_p50\tae_p50\tcycle_p50\tHz" > "$RESULTS_TSV"
echo "results -> $RESULTS_TSV"

for combo in "${COMBOS[@]}"; do
    IFS='|' read -r tag v_eng l_eng n_ane schedule <<<"$combo"
    echo
    echo "=========================================="
    echo "[$tag] V=$v_eng  L=$l_eng (n_ane=$n_ane)  schedule=$schedule"
    echo "=========================================="

    cool_to 65 240

    # Build pipeline args
    args=(--v-engine "$v_eng" --l-engine "$l_eng" --ae-engine cpu --schedule "$schedule" --warmup 5 --iters 30)
    if [[ "$l_eng" == "tp" ]]; then
        args+=(--l-tp-n-ane "$n_ane")
    fi

    # Capture output to a temp file too so we can grep
    LOG_TMP=$(mktemp)
    "$RUNNER" "$tag" "${args[@]}" 2>&1 | tee "$LOG_TMP"

    # Extract concurrent metrics from log
    v_p50=$(grep "concurrent.v" "$LOG_TMP" | head -1 | grep -oE 'p50=[0-9.]+' | head -1 | cut -d= -f2)
    l_p50=$(grep "concurrent.l" "$LOG_TMP" | head -1 | grep -oE 'p50=[0-9.]+' | head -1 | cut -d= -f2)
    ae_p50=$(grep "concurrent.ae" "$LOG_TMP" | head -1 | grep -oE 'p50=[0-9.]+' | head -1 | cut -d= -f2)
    cycle_p50=$(grep "measured concurrent p50" "$LOG_TMP" | grep -oE '[0-9]+\.[0-9]+' | head -1)
    hz=$(grep "measured concurrent p50" "$LOG_TMP" | grep -oE 'Hz=[0-9.]+' | cut -d= -f2)

    echo -e "${tag}\t${v_eng}\t${l_eng}\t${n_ane}\t${schedule}\t${v_p50}\t${l_p50}\t${ae_p50}\t${cycle_p50}\t${hz}" \
        | tee -a "$RESULTS_TSV"

    rm -f "$LOG_TMP"
done

ELAPSED=$(( $(date +%s) - START ))
echo
echo "=========================================="
echo "Done in ${ELAPSED}s ($(printf '%dm%02ds' $((ELAPSED/60)) $((ELAPSED%60))))"
echo "Results: $RESULTS_TSV"
column -t -s $'\t' "$RESULTS_TSV"
