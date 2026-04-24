#!/usr/bin/env bash
# Structured pipeline sweep: compare schedules, split, engine placements.
# Inserts 20s pauses between runs to reduce thermal contamination.
set -u

cd "$(dirname "$0")/../.."  # → realtime-vla-mac-impl/

BIN=./build/pi0_cli
MODELS=models
IMG=reference/v_in_rank4.bin
PRE=reference/prefix_embs.bin
STATE=reference/state.bin
NOISE=reference/noise.bin
OUT=/tmp/tp_pipeline_out
mkdir -p "$OUT"

WARMUP=5
ITERS=15

RES="experiments/l_tp/results/sweep_$(date +%H%M%S).log"
mkdir -p "$(dirname "$RES")"
: > "$RES"

run_case() {
    local tag="$1"; shift
    echo "=== $tag ===" | tee -a "$RES"
    $BIN pipeline "$MODELS" "$IMG" "$PRE" "$STATE" "$NOISE" "$OUT" \
        --warmup "$WARMUP" --iters "$ITERS" "$@" 2>&1 | tee -a "$RES"
    echo "" | tee -a "$RES"
    echo "(cooldown 20 s)"
    sleep 20
}

# Baseline reference
run_case "1. phase1-baseline      V=gpu L=ane(shipped) AE=cpu parallel" \
    --v-engine gpu --l-engine ane --ae-engine cpu --schedule parallel

run_case "2. V-ANE-shipped         V=ane L=ane(shipped) AE=cpu parallel" \
    --v-engine ane --l-engine ane --ae-engine cpu --schedule parallel

run_case "3. V-ANE-shipped-chained V=ane L=ane(shipped) AE=cpu chained" \
    --v-engine ane --l-engine ane --ae-engine cpu --schedule chained

run_case "4. TP-parallel           V=ane L=tp(191) AE=cpu parallel" \
    --v-engine ane --l-engine tp --l-tp-n-ane 191 --ae-engine cpu --schedule parallel

run_case "5. TP-chained            V=ane L=tp(191) AE=cpu chained" \
    --v-engine ane --l-engine tp --l-tp-n-ane 191 --ae-engine cpu --schedule chained

run_case "6. TP-chained-small      V=ane L=tp(260) AE=cpu chained" \
    --v-engine ane --l-engine tp --l-tp-n-ane 260 --ae-engine cpu --schedule chained

run_case "7. TP-chained-noAE       V=ane L=tp(191) no AE chained" \
    --v-engine ane --l-engine tp --l-tp-n-ane 191 --ae-engine cpu --schedule chained --skip-ae

run_case "8. shipped-chained-noAE  V=ane L=ane(shipped) no AE chained (control)" \
    --v-engine ane --l-engine ane --ae-engine cpu --schedule chained --skip-ae

echo "== done =="
echo "Summary file: $RES"
grep -E '^===|theoretical|measured|concurrent_cycle|concurrent\.' "$RES"
