#!/usr/bin/env bash
# Test if QoS USER_INTERACTIVE pinning improves AE under concurrent load.
# Compares against non-QoS sweep numbers.
set -u
cd "$(dirname "$0")/../.."

BIN=./build/pi0_cli
MODELS=models
IMG=reference/v_in_rank4.bin
PRE=reference/prefix_embs.bin
STATE=reference/state.bin
NOISE=reference/noise.bin
OUT=/tmp/qos_test
mkdir -p "$OUT"

RES="experiments/ae_contention/results/qos_test_$(date +%H%M%S).log"
mkdir -p "$(dirname "$RES")"
: > "$RES"

log() { echo "$@" | tee -a "$RES"; }

log "=== QoS USER_INTERACTIVE test ==="
log "=== machine: $(uptime) ==="
log ""

log "[$(date +%H:%M:%S)] 5-min initial cool"
sleep 300

run_pipeline() {
    local tag="$1"; shift
    log "=== [$(date +%H:%M:%S)] $tag ==="
    $BIN pipeline "$MODELS" "$IMG" "$PRE" "$STATE" "$NOISE" "$OUT" \
        --warmup 5 --iters 20 "$@" 2>&1 | tee -a "$RES"
    log ""
    log "[$(date +%H:%M:%S)] 3-min cool"
    sleep 180
}

# A: phase-1 baseline (compare to 394 ms / 2.54 Hz pre-QoS)
run_pipeline "A. phase-1 baseline V=gpu L=ane AE=cpu parallel" \
    --v-engine gpu --l-engine ane --ae-engine cpu --schedule parallel

# B: chained TP winner (compare to 379 ms / 2.64 Hz pre-QoS)
run_pipeline "B. TP-chained V=ane L=tp(191) AE=cpu chained" \
    --v-engine ane --l-engine tp --l-tp-n-ane 191 --ae-engine cpu --schedule chained

# C: try AE on GPU since standalone is 333 ms (not 887)
run_pipeline "C. V=ane L=ane AE=gpu parallel" \
    --v-engine ane --l-engine ane --ae-engine gpu --schedule parallel

# D: V on GPU + AE on GPU (both compete on GPU; AE on GPU during V execution)
run_pipeline "D. V=ane L=tp(191) AE=gpu chained" \
    --v-engine ane --l-engine tp --l-tp-n-ane 191 --ae-engine gpu --schedule chained

log "[$(date +%H:%M:%S)] DONE"
grep -E '^===|p50|measured|Hz=|concurrent\.' "$RES" | tail -80
