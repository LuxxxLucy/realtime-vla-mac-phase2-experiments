#!/usr/bin/env bash
# Test if capping Accelerate/BNNS thread count helps AE concurrent contention.
# M4 Air has 4 P-cores; default Accelerate may over-subscribe with E-cores.
set -u
cd "$(dirname "$0")/../.."

BIN=./build/pi0_cli
MODELS=models
IMG=reference/v_in_rank4.bin
PRE=reference/prefix_embs.bin
STATE=reference/state.bin
NOISE=reference/noise.bin
OUT=/tmp/threadcount_test
mkdir -p "$OUT"

RES="experiments/ae_contention/results/threadcount_$(date +%H%M%S).log"
mkdir -p "$(dirname "$RES")"
: > "$RES"

log() { echo "$@" | tee -a "$RES"; }

log "=== BNNS thread count test ==="
log "=== machine: $(uptime) ==="
log ""

log "[$(date +%H:%M:%S)] 5-min initial cool"
sleep 300

run_pipeline() {
    local tag="$1"; shift
    local nthreads="$1"; shift
    log "=== [$(date +%H:%M:%S)] $tag (threads=$nthreads) ==="
    VECLIB_MAXIMUM_THREADS=$nthreads OMP_NUM_THREADS=$nthreads MKL_NUM_THREADS=$nthreads \
        $BIN pipeline "$MODELS" "$IMG" "$PRE" "$STATE" "$NOISE" "$OUT" \
        --warmup 5 --iters 20 "$@" 2>&1 | tee -a "$RES"
    log ""
    log "[$(date +%H:%M:%S)] 3-min cool"
    sleep 180
}

# A: phase-1 baseline with 4 threads (P-cores only)
run_pipeline "A. phase-1 baseline V=gpu L=ane AE=cpu parallel" 4 \
    --v-engine gpu --l-engine ane --ae-engine cpu --schedule parallel

# B: chained TP winner with 4 threads
run_pipeline "B. TP-chained V=ane L=tp(191) AE=cpu chained" 4 \
    --v-engine ane --l-engine tp --l-tp-n-ane 191 --ae-engine cpu --schedule chained

# C: phase-1 baseline with 2 threads (less aggressive)
run_pipeline "C. phase-1 baseline V=gpu L=ane AE=cpu parallel" 2 \
    --v-engine gpu --l-engine ane --ae-engine cpu --schedule parallel

# D: TP-chained with 2 threads
run_pipeline "D. TP-chained V=ane L=tp(191) AE=cpu chained" 2 \
    --v-engine ane --l-engine tp --l-tp-n-ane 191 --ae-engine cpu --schedule chained

log "[$(date +%H:%M:%S)] DONE"
grep -E '^===|p50|measured|Hz=|concurrent\.' "$RES" | tail -80
