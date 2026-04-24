# D-lite: monolithic 18-block L mlpackage — NEGATIVE RESULT

**Date:** 2026-04-21  **Host:** base M4 Air, Darwin 24.6.0

## Thesis (what we expected)

Roll the 18 shipped `l_kv_blk{00..17}.mlpackage` CoreML calls into one
multi-procedure mlpackage. One `predict()` → one dispatch → the
200-400 µs CoreML Espresso/e5rt tax paid once instead of 18 times.
Expected: L-ANE ≈ 300 → ~285 ms.

## What we measured

`experiments/l_stack/export_stack.py` loads Gemma-1-2B L weights straight
from the HF `lerobot/pi0_base` safetensors, stacks 18 fp16 `LBlockKV`
modules (Path-C anemll RMSNorm, standard attention + MLP), and exports
via coremltools with `compute_units=CPU_AND_NE`, `precision=FLOAT16`,
target=macOS 15.

Two variants, same weights:

| variant | outputs | mlpackage size | load | warmup[0] | p50 over 15 iters | cos vs PyTorch-fp16 y |
|---|---|---:|---:|---:|---:|---:|
| full   | y + 18 k + 18 v | 3.7 GB | 15.2 s | 645 ms | **452.7 ms** | 0.9995 |
| y-only | y only          | 3.7 GB | 16.0 s | 637 ms | **449.8 ms** | 0.9995 |

**Baseline to beat (from status.md):** 18-call shipped `l_kv_blk*.mlpackage`
at 304.7 ms standalone / 303 ms concurrent. Same-shape input.

**Delta: +148 ms worse.** Cos 0.9995 also below the 0.9999 gate.

## What this rules out

- Output-marshalling overhead is NOT the cost. Y-only with 1 output is
  within noise of the 37-output version.
- Dispatch-tax amortisation across 18 blocks does not materialise here.
  CoreML's per-mlpackage dispatch cost must already be small (≤ few ms
  total for 18 calls), and the monolithic graph introduces new costs
  that dwarf it.

## Most likely root cause (one or both)

1. **ANE on-chip cache spill.** 3.7 GB of weights massively exceeds the
   ANE's L2/L3 cache. Within a single `predict()` the ANE must stream
   weights for each of the 18 blocks from unified memory in sequence.
   The 18-separate-mlpackage path has the SAME weight footprint, but
   CoreML can schedule each model independently and reuse the warm
   kernel cache across `predict()` calls — inside one monolithic graph
   the compiler has a harder time arranging weight reuse.
2. **Graph-partitioner friction on a 1890-op graph.** CoreML's
   compute-plan partitioner may choose a sub-optimal ANE/GPU/CPU split
   on a large graph where it had a clean win on 18 small ones. (The
   `MLComputePlan verify` pass in the shipped setup confirmed the 18
   small blocks route 990/990 ops per block to ANE; we have not
   re-verified routing on the monolithic graph, but any ANE→CPU fallback
   would explain the regression.)

Confirming cause (1) vs (2) would require Instruments.app trace or a
smaller-footprint variant (e.g., 4 blocks) comparison. Not pursued
because the verdict is the same either way: monolithic is not a win on
this hardware.

## Verdict

D-lite is a dead end on M4 Air at Gemma-1-2B scale. The 18-separate-
mlpackage path is already the optimal CoreML-land arrangement; merging
them hurts.

## Implication for D-full (direct-ANE via maderix)

D-full was projected at ~25 ms savings (L-ANE 305 → 280) based on
dispatch-tax math that D-lite now casts doubt on. If CoreML's per-call
tax is small enough that amortising it across 18 blocks gives ZERO
savings (as D-lite shows), then D-full's ~25 ms savings estimate is
likely optimistic too. The real L-ANE bottleneck is elsewhere — compute,
weight bandwidth, or attention softmax on ANE.

## Artefacts

- `experiments/l_stack/export_stack.py`  (270 LOC, self-contained)
- `experiments/l_stack/bench_stack.m`    (bench probe, CoreML path)
- `experiments/l_stack/outputs/l_kv_stack.mlpackage`  (3.7 GB)
- `experiments/l_stack/outputs/l_y_stack.mlpackage`   (3.7 GB)
- `experiments/l_stack/outputs/ref/l_stack_*.bin`     (fp16 references)
