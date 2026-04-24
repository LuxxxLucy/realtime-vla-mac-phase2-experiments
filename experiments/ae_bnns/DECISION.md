# AE optimization decision (2026-04-22)

## Decision

**Skip the full BNNS port of AE.** Apply the fp32 Euler accumulator fix; re-attempt TP-L on a thermally-clean run with per-iter timeline visibility; ship the better of (TP-L cool, baseline 326 ms). Bank K-streaming as the Phase-4 lever.

## Why (one paragraph)

Samply on AE-CPU shows 85.9 % of the main thread already inside `libBNNS.dylib`. CoreML-CPU is a thin wrapper. A from-scratch BNNS port saves at most ~5 ms standalone (the CoreML dispatch tax) and changes nothing about the actual GEMM time, which is what dominates. The 50–70 ms inflation AE-CPU sees under concurrent load is bandwidth contention with ANE during L's 305 ms window (asmonitor: ANE BW peaks 55–111 GB/s), not CPU thread-pool contention. A BNNS port doesn't address bandwidth. The remaining lever within K=1 is TP-L — splitting L's MLP across ANE+GPU drops the ANE bandwidth peak — but P2-TP regressed in pipeline at hot temperatures; re-run cool is the test.

## Plan

1. **fp32 Euler accumulator** in `Pi0AExpert.m:228-232`. Closes AE cos 0.9906 → ≥ 0.99. ~5 lines.
2. **Per-iter timeline log** + Gantt visualizer overlaid with asmonitor stream. Addresses the "fully use ANE/GPU" question by showing where each engine peaks within the cycle; informs K-streaming design.
3. **TP-L cool re-run** under chained schedule with timeline visibility. Cool = 5 min CPU/SoC ≤ 60 °C at start. Gate: cycle p50 ≤ 275 ms.
4. **Status.md update** with the close: shipped topology, fp32 Euler shipped, TP-L outcome, K-streaming as Phase 4 lever.

## What changes vs. status.md Phase 2 todo (lines 205-214)

| status.md said | actual |
|---|---|
| AE-BNNS port: standalone ≤ 230 ms, cycle ≤ 275 ms | **deferred** — samply shows BNNS port has ~5 ms upside |
| TP-L re-run under BNNS AE: cycle ≤ 245 ms | **TP-L cool re-run under shipped CoreML AE** — simpler test, removes thermal as confound |
| fp32 Euler folded into AE-BNNS | **fp32 Euler standalone fix** — applies regardless of port decision |
| Sustained 60 s thermal run | unchanged |
| Blog outline draft | unchanged |

## Bail criteria

- TP-L cool cycle still > 326 ms → ship phase-1 baseline at 3.06 Hz, write up as ~4× speedup over PyTorch-MPS.
- TP-L cool cycle ≤ 275 ms → ship TP-L at the new cycle, write up as ~5×.
- TP-L cool cycle in 275–326 ms range → ship the better; document the bandwidth ceiling honestly.
