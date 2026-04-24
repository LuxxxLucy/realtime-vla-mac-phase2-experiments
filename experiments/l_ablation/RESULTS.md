# G per-op ablation — L-block component cost on ANE / GPU / CPU

Date: 2026-04-21. Host: base M4 Air, macOS 15.6.1 (Darwin 24.6.0).

## Goal

Re-measure the "92 % of L-block time is MLP" claim on the shipped fp16 + Path-C RMSNorm path, produce a per-op cost × engine table, and pick a TP-L split grounded in measurement.

## Setup

Six single-block mlpackages share blk00 weights, Path-C RMSNorm, and (1, 304, 2048) fp16 I/O. Single-input / single-output keeps CoreML graph partitioning identical so deltas measure work, not marshalling.

Aggregate-delta variants:

| variant | content |
|---|---|
| `l_blk_full`    | rms1 + attn + rms2 + MLP + residuals |
| `l_blk_no_mlp`  | rms1 + attn + residual (skips rms2 + MLP) |
| `l_blk_no_attn` | rms2 + MLP + residual (skips rms1 + attention) |

Op-isolated variants:

| variant | content |
|---|---|
| `l_op_rms`  | one Path-C RMSNorm (rms1 only) |
| `l_op_mlp`  | gate + up + gelu + mul + down (no rms, no residual) |
| `l_op_attn` | q/k/v/o + RoPE + softmax + 2 × matmul (no rms, no residual) |

Bench: `bench_variant.m` with `MLSpecializationStrategyFastPrediction` (matches shipped `Pi0LPrefixKV`). Canned fp16 input, warmup 5, iters 30, p50 reported.

Exporter: [`export_variants.py`](export_variants.py). Driver: [`run.sh`](run.sh). Raw: [`results/ablation.tsv`](results/ablation.tsv).

## Latency per variant × engine (p50, ms)

| variant   | ANE   | GPU   | CPU   |
|-----------|------:|------:|------:|
| full      | 17.72 | 27.49 | 36.79 |
| no_mlp    |  1.16 |  4.52 |  4.14 |
| no_attn   | 16.87 | 26.69 | 35.16 |
| op_rms    |  0.44 |  0.41 |  0.40 |
| op_mlp    | 15.42 | 26.08 | 35.32 |
| op_attn   |  0.98 |  4.28 |  4.37 |

## Per-op engine-preference map

Standalone op costs at seq=304 on blk00 weights, fp16 + Path-C:

| op                          | ANE   | GPU   | CPU   | ANE advantage |
|-----------------------------|------:|------:|------:|--------------:|
| Path-C RMSNorm (one norm)   |  0.44 |  0.41 |  0.40 | — (tied, dispatch floor) |
| Attention (q/k/v/o + RoPE + softmax + mm) |  0.98 |  4.28 |  4.37 | **4.4 × faster than GPU** |
| MLP (gate + up + gelu + mul + down)       | 15.42 | 26.08 | 35.32 | **1.69 × faster than GPU** |

MLP is 87 % of per-block compute on ANE standalone (15.4 / 17.7). The G1 delta `full − no_mlp = 16.56 ms` reads as 94 % only because attention + MLP partially overlap inside the full graph; the pure op cost is cleaner.

## Consistency checks

Sum of isolated ops vs aggregate variants:

|   | ANE predicted | ANE measured | GPU predicted | GPU measured | CPU predicted | CPU measured |
|---|-------------:|-------------:|-------------:|-------------:|-------------:|-------------:|
| no_mlp  (rms + attn)          |  1.42 |  1.16 |  4.69 |  4.52 |  4.77 |  4.14 |
| no_attn (rms + mlp)           | 15.86 | 16.87 | 26.49 | 26.69 | 35.72 | 35.16 |
| full    (2 × rms + attn + mlp)| 17.28 | 17.72 | 31.17 | 27.49 | 40.49 | 36.79 |

ANE composes almost linearly (within 1 ms). GPU and CPU show 3–4 ms of intra-graph overlap — their schedulers run independent ops in parallel inside the block. **For TP-L the right number is the standalone op cost, since ANE and GPU run as separate CoreML graphs and don't overlap.**

## Findings

1. **MLP is 87 % of standalone L-block cost on ANE** (94 % as a delta against no_mlp). TP-L's premise holds on the shipped fp16 + Path-C path.
2. **Attention on ANE is 0.98 ms/layer** at seq=304 — bidirectional softmax is cheap on ANE. Moving any attention off ANE is net-negative (4 × slower on GPU or CPU).
3. **Path-C RMSNorm is engine-agnostic at 0.4 ms/op** — dispatch-floor-bound. Not a decision driver.
4. **ANE composes linearly** inside a block. GPU/CPU show 3–4 ms of intra-graph overlap not exploitable by TP-L.
5. **CPU MLP at 35 ms** is 2.3 × slower than ANE — no CPU-MLP shard is worth proposing.

## Optimal TP-L split from op_mlp

ANE MLP at 304 tokens: 15.42 ms → 0.0507 ms/tok.
GPU MLP at 304 tokens: 26.08 ms → 0.0858 ms/tok.

Balance: `N_ANE / N_GPU = 26.08 / 15.42 = 1.69` → **N_ANE ≈ 191, N_GPU ≈ 113** (out of 304).

Per-layer MLP under TP: max(191 × 0.0507, 113 × 0.0858) = max(9.68, 9.69) = **9.69 ms**.

Candidate-split comparison (assuming linear per-token scaling; the assumption itself is worth verifying empirically on the chosen splits):

| split (ANE/GPU) | ANE ms | GPU ms | max (ms) |
|---|---:|---:|---:|
| 176 / 128 (phase-1f on-disk) | 8.92  | 10.98 | 10.98 |
| **191 / 113 (optimum)**      | 9.68  |  9.69 | **9.69** |
| 200 / 104                    | 10.14 |  8.92 | 10.14 |

On-disk 176/128 is within 1.3 ms/layer of optimal — 23 ms over 18 layers.

## Projected L-cycle under TP-L

Per-layer budget:
- rms1 + attn on ANE: 1.16 ms (measured no_mlp)
- rms2 on ANE: 0.44 ms (runs before the token split)
- MLP TP (ANE + GPU parallel): 9.69 ms
- Total per layer: **~11.3 ms** + GCD sync overhead

18 layers × 11.3 ms ≈ **203 ms ideal**, realistic **~215 ms** with per-layer sync. Vs shipped L-ANE 305 ms — ~90 ms saved on L.

New steady-state cycle `max(V_GPU=83, L_tp=215, AE_CPU=255)`. Additional GPU load per frame from TP-L's GPU shard: 18 × 9.69 ≈ 174 ms. GPU total per frame = V (83) + L-GPU (174) = **257 ms**. GPU becomes co-critical with AE-CPU at ~255–260 ms. The 317.6 → ~260 ms cycle / 3.15 → 3.85 Hz gain is likely; further gains below ~255 ms require AE-CPU BNNS or reshuffling V off GPU.

## Recommendation

1. **Start with phase-1f's on-disk 176/128 split.** 1.3 ms/layer from optimal (23 ms total) but zero re-export cost. If the Obj-C `Pi0LPrefixTP` misses its 270 ms gate by more than 20 ms, re-export at 191/113.
2. **Keep attention (q/k/v/o, RoPE, softmax) on ANE.** 4 × cheaper there; no scheme should move it.
3. **Keep rms1/rms2 on ANE** for locality — 0.4 ms each, and putting them on ANE keeps the pre-MLP tensor already on-device for the ANE half of the token split.
4. **After TP-L lands, re-benchmark V-GPU + L-GPU under concurrent load.** If V-GPU+L-GPU exceeds 260 ms, consider moving V to ANE (standalone 36 ms) and re-measuring.

## Banked observations

- **GPU intra-graph overlap ≈ 3–4 ms/block.** Observed as `sum_isolated > full` on GPU. Not exploitable across engines but good to know for any future same-engine optimisation.
- **Op-level scaling is assumed linear in token count.** This is a first-order approximation; ANE may have a per-launch overhead that shifts the optimum slightly. Verify empirically on 176/128 (on-disk) vs 191/113 (predicted optimum) in the `Pi0LPrefixTP` integration bench.
- **`no_mlp` and `op_rms + op_attn` agree within 1 ms on every engine** — the variant structure is self-consistent.
