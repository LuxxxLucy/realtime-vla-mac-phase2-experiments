#!/usr/bin/env bash
# G1 per-op ablation runner.
#
# 1. Exports three L-block variants (if not already present).
# 2. Compiles bench_variant.m.
# 3. Runs each variant on each engine (3 × 3 = 9 benches) and collects
#    p50 into results/ablation.txt + results/ablation.tsv.
#
# Invoke from realtime-vla-mac-impl/.
set -euo pipefail

HERE="$(cd "$(dirname "$0")" && pwd)"
IMPL_ROOT="$(cd "$HERE/../.." && pwd)"

OUT_DIR="$HERE/outputs"
RES_DIR="$HERE/results"
BUILD_DIR="$IMPL_ROOT/build"
mkdir -p "$OUT_DIR" "$RES_DIR" "$BUILD_DIR"

BIN="$BUILD_DIR/bench_l_ablation"
TXT="$RES_DIR/ablation.txt"
TSV="$RES_DIR/ablation.tsv"

WARMUP=${WARMUP:-5}
ITERS=${ITERS:-30}

VARIANTS=(full no_mlp no_attn op_rms op_mlp op_attn)
PKG_OF=(l_blk_full l_blk_no_mlp l_blk_no_attn l_op_rms l_op_mlp l_op_attn)

echo "[run] exporting variants (skip if already present) …"
needs_export=0
for pkg in "${PKG_OF[@]}"; do
    if [ ! -d "$OUT_DIR/$pkg.mlpackage" ]; then
        needs_export=1
        break
    fi
done
if [ ! -f "$OUT_DIR/x_in.bin" ]; then needs_export=1; fi

if [ "$needs_export" = "1" ]; then
    echo "[run]   running export_variants.py"
    uv run --with torch --with safetensors --with numpy --with coremltools \
        "$HERE/export_variants.py"
else
    echo "[run]   all variants present, skipping export"
fi

echo "[run] compiling bench_variant.m → $BIN"
clang -O3 -arch arm64 -fobjc-arc \
    -framework Foundation -framework CoreML \
    -o "$BIN" "$HERE/bench_variant.m"

echo "[run] running ${#VARIANTS[@]} variants × 3 engines (warmup=$WARMUP iters=$ITERS)"
: > "$TXT"
: > "$TSV"
printf "variant\tengine\tp50_ms\tp99_ms\tmin_ms\tmax_ms\n" >> "$TSV"

for i in "${!VARIANTS[@]}"; do
    variant="${VARIANTS[$i]}"
    pkg="$OUT_DIR/${PKG_OF[$i]}.mlpackage"
    for engine in ane gpu cpu; do
        echo "[run]   $variant on $engine …"
        line=$("$BIN" "$pkg" "$OUT_DIR/x_in.bin" "$engine" "$WARMUP" "$ITERS")
        echo "$line" | tee -a "$TXT"
        # RESULT pkg=… engine=… warmup=… iters=… p50=… p99=… min=… max=…
        p50=$(echo "$line"  | sed -n 's/.*p50=\([0-9.]*\).*/\1/p')
        p99=$(echo "$line"  | sed -n 's/.*p99=\([0-9.]*\).*/\1/p')
        mn=$(echo  "$line"  | sed -n 's/.*min=\([0-9.]*\).*/\1/p')
        mx=$(echo  "$line"  | sed -n 's/.*max=\([0-9.]*\).*/\1/p')
        printf "%s\t%s\t%s\t%s\t%s\t%s\n" "$variant" "$engine" "$p50" "$p99" "$mn" "$mx" >> "$TSV"
    done
done

echo
echo "[run] done"
echo "[run]   text:  $TXT"
echo "[run]   tsv:   $TSV"
column -t -s $'\t' "$TSV"
