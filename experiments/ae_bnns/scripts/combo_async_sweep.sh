#!/usr/bin/env bash
# Combo sweep under strict-async scheduling. For each engine combo, run the
# schedule hypothesised best for that combo (pure async, L-anchor, or AE-anchor).
# Each run: 5 warmup + 60 iters. Cool 240s between runs. Steady-state p50 drops
# the first 5 iters (pipeline fill).
#
# End-to-end metric = median of (AE_t.finish - AE_{t-1}.finish), reported as
# `pipeline.steady_state_cycle` by pi0_cli.
#
# Usage: combo_async_sweep.sh <tsv-out>
set -euo pipefail

OUT_TSV="${1:-experiments/ae_bnns/results/combo_async_$(date +%H%M%S).tsv}"

ROOT="$(cd "$(dirname "$0")/../../.." && pwd)"
RUNNER="$ROOT/experiments/ae_bnns/scripts/run_pipeline_with_asmonitor.sh"
cd "$ROOT"

if [[ ! -f "$OUT_TSV" ]]; then
    echo -e "combo\tschedule\tv\tl\tae\tconc_v\tconc_l\tconc_ae\tcycle_p50\tss_cycle_p50\tHz_ss\tnote" > "$OUT_TSV"
fi
echo "Results -> $OUT_TSV"

ITERS=60
WARMUP=5
COOL=240

# Each entry: combo_tag | v_eng | l_eng | l_tp_n_ane | ae_eng | schedule_args | note
# l_eng = "ane" | "tp" ; l_tp_n_ane used only when l_eng == "tp".
RUNS=(
    "A_plain|ane|tp|246|cpu|--schedule async|plain async"
    "A_lanchor|ane|tp|246|cpu|--schedule async --async-v-stagger|L-anchor stagger"
    "A_aeanchor|ane|tp|246|cpu|--schedule async --async-ae-anchor --async-stagger-ae-ms 320 --async-stagger-l-ms 250 --async-stagger-v-ms 38|AE-anchor with measured overrides"
    "B_plain|ane|ane|0|cpu|--schedule async|V-ANE + L-ANE no TP"
    "C_plain|gpu|ane|0|cpu|--schedule async|V-GPU + L-ANE phase-1 baseline"
)

parse_metric() {
    # extract `p50=NUM` from a bench_print line matching $2 in file $1
    awk -v k="$2" '$0 ~ ("^\\[" k "\\]") { for(i=1;i<=NF;i++) if ($i ~ /^p50=/) { sub(/p50=/,"",$i); print $i; exit } }' "$1"
}

parse_hz() {
    # extract Hz from the steady-state line: "[pipeline] steady-state p50 (skip N warmup) = X ms  (Hz=Y.YY)"
    awk '/steady-state p50/ { for(i=1;i<=NF;i++) if ($i ~ /^\(Hz=/) { sub(/\(Hz=/,"",$i); sub(/\)/,"",$i); print $i; exit } }' "$1"
}

for entry in "${RUNS[@]}"; do
    IFS='|' read -r tag veng leng nane aeeng schedargs note <<< "$entry"
    echo
    echo "================================================================"
    echo "[combo $tag] V=$veng L=$leng nAne=$nane AE=$aeeng  sched=\"$schedargs\""
    echo "  note: $note"
    echo "================================================================"

    echo "  cooling ${COOL}s..."; sleep "$COOL"

    LOG_TMP=$(mktemp)

    # build CLI args
    cli_args=(--v-engine "$veng" --l-engine "$leng" --ae-engine "$aeeng")
    if [[ "$leng" == "tp" ]]; then cli_args+=(--l-tp-n-ane "$nane"); fi
    # shellcheck disable=SC2086
    cli_args+=($schedargs --warmup "$WARMUP" --iters "$ITERS")

    if ! "$RUNNER" "combo_${tag}" "${cli_args[@]}" 2>&1 | tee "$LOG_TMP"; then
        echo "  [FAIL] runner; skipping"; rm -f "$LOG_TMP"; continue
    fi

    v=$(parse_metric "$LOG_TMP" "pipeline.v")
    l=$(parse_metric "$LOG_TMP" "pipeline.l")
    ae=$(parse_metric "$LOG_TMP" "pipeline.ae")
    cv=$(parse_metric "$LOG_TMP" "concurrent.v")
    cl=$(parse_metric "$LOG_TMP" "concurrent.l")
    cae=$(parse_metric "$LOG_TMP" "concurrent.ae")
    cycle=$(parse_metric "$LOG_TMP" "pipeline.concurrent_cycle")
    ss=$(parse_metric "$LOG_TMP" "pipeline.steady_state_cycle")
    hz=$(parse_hz "$LOG_TMP")

    echo -e "${tag}\tasync\t${v}\t${l}\t${ae}\t${cv}\t${cl}\t${cae}\t${cycle}\t${ss}\t${hz}\t${note}" >> "$OUT_TSV"
    rm -f "$LOG_TMP"
    echo "  [done] $tag ss=${ss}ms ${hz}Hz"
done

echo
echo "=========== SWEEP COMPLETE ==========="
column -t -s $'\t' "$OUT_TSV"
