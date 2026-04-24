#!/usr/bin/env bash
# Run pipeline under asmonitor (--stream) — emits per-sample JSON-lines so we can
# correlate per-engine utilization, power, and memory bandwidth with iteration timing.
#
# Usage:
#   run_pipeline_with_asmonitor.sh <topology-tag> [pipeline args...]
# Example:
#   run_pipeline_with_asmonitor.sh vgpu_lane_aecpu_parallel \
#       --v-engine gpu --l-engine ane --ae-engine cpu --warmup 5 --iters 50
set -euo pipefail

TAG="${1:?need tag}"
shift

ROOT="$(cd "$(dirname "$0")/../../.." && pwd)"
ASMONITOR_DIR="$(cd "$ROOT/../asmonitor" && pwd)"
RESULTS_DIR="$ROOT/experiments/ae_bnns/results"
mkdir -p "$RESULTS_DIR"

ts=$(date +%H%M%S)
ASMON_OUT="$RESULTS_DIR/asmon_${TAG}_${ts}.jsonl"
PIPE_OUT="$RESULTS_DIR/pipeline_${TAG}_${ts}.log"
ITER_OUT="$RESULTS_DIR/iter_${TAG}_${ts}.jsonl"

cd "$ROOT"

# Start asmonitor streaming. 180s bound covers preload (fresh compiles can
# take 45-90s for L-TP mlpackages) + bench. Previous 30s cap was finishing
# before the bench began, producing misleading "engines idle" readings.
( cd "$ASMONITOR_DIR" && swift run -c release asmonitor --stream --interval-ms 100 --duration-s 180 ) > "$ASMON_OUT" 2>/dev/null &
ASMON_PID=$!

# Brief settling so asmonitor has produced its prime sample.
sleep 1

# Run pipeline in foreground.
./build/pi0_cli pipeline models reference/v_in_rank4.bin reference/prefix_embs.bin \
    reference/state.bin reference/noise.bin /tmp/aebnns_$TAG \
    --iter-log "$ITER_OUT" \
    "$@" 2>&1 | tee "$PIPE_OUT"

# Wait for asmonitor to finish (or kill if still running).
if kill -0 $ASMON_PID 2>/dev/null; then
    sleep 2
    kill $ASMON_PID 2>/dev/null || true
    wait $ASMON_PID 2>/dev/null || true
fi

echo
echo "asmonitor stream:  $ASMON_OUT"
echo "pipeline output:   $PIPE_OUT"
echo "iter log:          $ITER_OUT"
