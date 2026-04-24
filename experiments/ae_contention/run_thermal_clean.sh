#!/usr/bin/env bash
# Thermally-clean AE characterisation.
# - 10-minute initial cool.
# - 3-minute cool between runs.
# - Each test uses 5 warmup + 20 iters.
# Writes timestamped log. Intended for background (expect ~60 min total).
set -u
cd "$(dirname "$0")/../.."  # → realtime-vla-mac-impl/

BIN=./build/pi0_cli
MODELS=models
IMG=reference/v_in_rank4.bin
PRE=reference/prefix_embs.bin
STATE=reference/state.bin
NOISE=reference/noise.bin
OUT=/tmp/ae_therm
mkdir -p "$OUT"

RES="experiments/ae_contention/results/thermal_clean_$(date +%H%M%S).log"
mkdir -p "$(dirname "$RES")"
: > "$RES"

log() { echo "$@" | tee -a "$RES"; }

log "=== machine: $(uptime) ==="
log "=== macOS: $(sw_vers -productVersion) $(sw_vers -buildVersion) ==="
log ""

log "[$(date +%H:%M:%S)] 10-minute initial cooldown (machine is hot from prior benches)"
sleep 600

run_ae() {
    local eng="$1"
    log "=== [$(date +%H:%M:%S)] AE standalone on $eng ==="
    $BIN ae "$MODELS" "$PRE" "$STATE" "$NOISE" "$OUT/ae" \
        --engine "$eng" --warmup 5 --iters 20 2>&1 | tee -a "$RES"
    log ""
    log "[$(date +%H:%M:%S)] 3-minute cool"
    sleep 180
}

run_pipeline() {
    local tag="$1"; shift
    log "=== [$(date +%H:%M:%S)] pipeline: $tag ==="
    $BIN pipeline "$MODELS" "$IMG" "$PRE" "$STATE" "$NOISE" "$OUT" \
        --warmup 5 --iters 15 "$@" 2>&1 | tee -a "$RES"
    log ""
    log "[$(date +%H:%M:%S)] 3-minute cool"
    sleep 180
}

# Standalone AE on each engine
run_ae cpu
run_ae ane
run_ae gpu

# Reference configs
run_pipeline "phase-1 baseline V=gpu L=ane AE=cpu parallel" \
    --v-engine gpu --l-engine ane --ae-engine cpu --schedule parallel

run_pipeline "V=gpu L=ane AE=ane parallel (AE on ANE competes with L)" \
    --v-engine gpu --l-engine ane --ae-engine ane --schedule parallel

run_pipeline "V=ane L=gpu AE=cpu parallel (L all on GPU)" \
    --v-engine ane --l-engine gpu --ae-engine cpu --schedule parallel

# TP configs
run_pipeline "V=gpu L=tp(191) AE=cpu parallel" \
    --v-engine gpu --l-engine tp --l-tp-n-ane 191 --ae-engine cpu --schedule parallel

run_pipeline "V=ane L=tp(191) AE=cpu chained" \
    --v-engine ane --l-engine tp --l-tp-n-ane 191 --ae-engine cpu --schedule chained

log "[$(date +%H:%M:%S)] DONE. Summary:"
grep -E '===|p50|concurrent_cycle|measured|Hz=' "$RES" | tail -100
