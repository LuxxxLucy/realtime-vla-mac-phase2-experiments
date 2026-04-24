# AE contention findings (samply + asmonitor, 2026-04-22)

## Profile setup

- `pi0_cli ae --engine cpu --warmup 5 --iters 50` under `samply --rate 1000 --save-only`
- `pi0_cli pipeline --v-engine gpu --l-engine ane --ae-engine cpu --warmup 5 --iters 30/50` under both samply and `asmonitor --stream --interval-ms 100`
- All on base M4 Air (4 P-core / 6 E-core, 24 GB LPDDR5X). Cool baseline = 5 min idle, CPU/SoC ≤ 60 °C at run start.

## Headline findings

1. **AE-CPU is already a thin wrapper around libBNNS.** Samply standalone: main thread 85.9 % in `libBNNS.dylib`, 1.3 % in CoreML/Espresso. Predicted standalone gain from a hand-written BNNS port: ~5 ms (dispatch tax only). The 195 ms compute floor (Probe 8) is not reachable without removing actual BNNS time.

2. **AE inflation under concurrent load (+50–70 ms) is bandwidth contention with ANE, not CPU thread-pool contention.** During L-ANE's 305 ms window asmonitor records ANE memory bandwidth at 55–111 GB/s read. CPU bandwidth caps at 30–60 GB/s read at the same time. Unified Memory is shared; AE-CPU's GEMMs stall waiting on the bus. Samply concurrent profile shows BNNS thread time spreads across worker threads (vs. concentrated on main in standalone) — consistent with stall-and-resume behaviour, not lock contention.

3. **Engines are massively under-utilized averaged over the cycle.** Cool chained baseline (cycle 402 ms hot, 326 ms cold per status.md):
   - ANE util p50 17 %, peak 55 % during L (~25 % of cycle ANE-idle)
   - GPU active p50 22 %, peak 100 % during V (~75 % of cycle GPU-idle)
   - CPU total p50 13 %, peak ~30 % during AE (single-threaded BNNS uses ~1 of 10 cores)

4. **Thermal cap is real.** Hot run (after 50-iter warmup chain) drives CPU temp to p95 94 °C / max 97 °C and inflates AE-CPU to 392 ms. Cool run (5 min idle) keeps CPU ≤ 80 °C and AE-CPU concurrent at 305 ms. Throttle threshold ~100 °C.

## Bandwidth math (cool, chained schedule)

| component | p50 BW (GB/s) | peak BW (GB/s) |
|---|---:|---:|
| CPU read+write | 39.7 | ~80 |
| GPU read+write | 11.3 | ~46 |
| ANE read+write | 30.1 | ~115 |
| Total system (read+write) | ~207 | ~430 |

LPDDR5X peak ≈ 120 GB/s per direction; the IOReport counters include cache hits, so the totals overcount. Relative shares hold: ANE is the largest peak consumer; CPU is steady-state largest because AE runs longer than L.

## Contention sources, ranked by impact

| source | mitigation | cost | expected ms recovery |
|---|---|---:|---:|
| ANE↔CPU bandwidth contention during L | move L off ANE | killing 30 % L speed, +130 ms cycle — net negative | (negative) |
| ANE↔CPU bandwidth contention during L | TP-L (split L MLP across ANE+GPU, drops ANE share) | re-export already on disk; need cool re-run | up to 50 ms cycle if pipeline win lands |
| Thermal at hot steady state | passive cooling between runs (already in protocol) | 0 — measurement protocol | up to 70 ms (hot vs cold cycle delta) |
| CPU thread migration to E-cores under load | `QOS_CLASS_USER_INTERACTIVE` on pipeline queues | already shipped as P2-QoS | recovered ~60 ms (status.md) |
| Single-threaded AE BNNS leaves 9/10 cores idle | impossible within K=1 (sequential dependency between Euler steps and layers) | architectural | 0 within K=1 |
| ANE/GPU under-use averaged over cycle | K-streaming (≥ 2 frames in flight) | Phase 4 scope | up to 2× throughput at +1 frame latency |

## What does NOT help

- **Full BNNS port of AE.** Standalone gain ≤ 5 ms; doesn't reduce ANE bandwidth contention; doesn't help thermal; same threading characteristics as CoreML-CPU.
- **AE on GPU.** Standalone 312 ms; under load 379–521 ms (high variance), competes with V-GPU on the same MTLCommandQueue.
- **AE on ANE.** Standalone 206 ms but blocks L → cycle 511 ms.
- **Other CPU frameworks.** ggml/llama.cpp benched at parity in Phase 1b. Direct AMX private API saves ≤ 5 ms BNNS dispatch tax.
- **More BNNS threads on AE.** Probe 8 already used the BNNS thread pool max. Per-call matmul shapes (M=51) don't parallelise further inside a single call.
