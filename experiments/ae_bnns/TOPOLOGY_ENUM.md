# Engine-topology enumeration for K=1 (2026-04-22)

## Standalone times (cool, per-stage matrix from status.md + measurements)

| stage | ANE | GPU | CPU | TP(176) | TP(191) | TP(260) |
|---|---:|---:|---:|---:|---:|---:|
| V | **36** | 88 | 81 | — | — | — |
| L | 305 | 434 | 442 | ~250 | **200** | 265 |
| AE | 206 | 312 | **255** | — | — | — |

## Engine-clash rules within K=1

- V → L (data dep): if V_engine == L_engine, V must finish before L starts.
- L → AE (KV-cache dep): if L_engine == AE_engine, L must finish before AE starts.
- V ⊥ AE (no dep — AE consumes *previous* frame's KV): V and AE can run parallel even on same engine, but if they share an engine they de-facto serialize on the engine.
- TP-L uses both ANE+GPU concurrently → clashes with anything on either engine.

## Schedule modes

A. **3-queue parallel**: V ‖ L ‖ AE on independent dispatch queues; cycle = max(V_c, L_c, AE_c)
B. **chained V+L**: (V→L) ‖ AE; cycle = max(V+L, AE_c)
C. **chained V+AE**: (V→AE) ‖ L; cycle = max(V+AE, L_c)
D. **chained L+AE**: V ‖ (L→AE); cycle = max(V_c, L+AE)
E. **all serial**: V → L → AE; cycle = V+L+AE

(_c = concurrent time, may inflate from standalone due to bandwidth/QoS contention.)

## Pruning by L engine

L is the longest stage. Best L: ANE (305) or TP (200-265). L on GPU (434) or CPU (442) always loses cycle.

## Enumeration: viable combos with best schedule each

For each L choice, pick the best (V, AE) given clash rules. Cycle is theoretical from standalone times; measured concurrent inflation noted where tested.

### L = ANE (305 ms)

| V | AE | clash | best schedule | theoretical cycle | measured cycle |
|---|---|---|---|---:|---:|
| GPU | CPU | — | A parallel | max(88, 305, 255) = **305** | **335** (shipped) |
| ANE | CPU | V↔L on ANE | B chained V+L | max(36+305, 255) = 341 | not tested (predicted worse) |
| CPU | CPU | V+AE on CPU | C chained V+AE | max(81+255, 305) = 336 | not tested |
| GPU | GPU | AE↔V on GPU | D chained L+AE | max(88, 305+ ?) clash; or B w/ AE later | not tested (AE-GPU 312 + L 305 sum) |
| GPU | ANE | AE↔L on ANE | D chained L+AE | max(88, 305+206) = 511 | predicted bad |
| CPU | GPU | — | A parallel | max(81, 305, 312_var) = 312 with high variance | not tested |
| ANE | GPU | V↔L | mix | max(36+305, 312) = 341 | predicted bad |
| CPU | ANE | AE↔L on ANE | C chained V+AE | max(81+206, 305) = 305? but AE on ANE serializes after L → max(81, 305+206)=511 | bad |
| ANE | ANE | V↔L↔AE all on ANE | E all serial | 36+305+206 = 547 | bad (status.md "All ANE" 1.83 Hz) |

→ **Best L=ANE: V-GPU + L-ANE + AE-CPU parallel → 305 ceiling, 335 measured.**

### L = TP(191) — uses ANE for 191 tokens + GPU for 113 tokens

| V | AE | clash | best schedule | theoretical cycle | measured cycle |
|---|---|---|---|---:|---:|
| GPU | CPU | V↔L-TP-GPU shard | A parallel | max(88_inflate, 245, 255) = 255 | **348** (V inflates 87→247) |
| GPU | CPU | V↔L-TP-GPU shard | B chained V+L | max(88+245, 255) = 333 | **334** chained |
| **ANE** | **CPU** | **V↔L-TP-ANE shard, V short** | **A parallel** | **max(36+245, 255) = 281** | **320** ✓ |
| CPU | CPU | V+AE on CPU | C chained V+AE | max(81+255, 245) = 336 | not tested |
| GPU | GPU | AE-GPU + L-TP-GPU shard | D | max(88_inflate, 245+312)=557 | bad |

→ **Best L=TP(191): V-ANE + L-TP + AE-CPU parallel → 281 ceiling, 320 measured.**

### L = TP(260) — uses ANE for 260 tokens + GPU for 44 tokens

Smaller GPU shard → less V-GPU clash if V on GPU. But L gets less faster (265 vs 245).

| V | AE | clash | schedule | theoretical | measured |
|---|---|---|---|---:|---:|
| GPU | CPU | V↔L-TP-GPU (smaller shard) | A | max(88_mild, 265, 255) = 265 | **344** (V=137) |
| ANE | CPU | V↔L-TP-ANE | A | max(36+265, 255) = 301 | **untested** — likely 320-340 |

### L = TP(176) — uses ANE for 176 tokens + GPU for 128 tokens

Larger GPU shard → faster L theoretically but V-GPU clash worse. L standalone ~250 ms.

| V | AE | clash | schedule | theoretical | measured |
|---|---|---|---|---:|---:|
| ANE | CPU | V↔L-TP-ANE | A | max(36+250, 255) = 286 | **untested** |

## Untested topologies — verified or pruned

1. **V-ANE + L-TP(176) + AE-CPU parallel** — mlpackage output schema error (n=176 packages stale). Skipped.
2. **V-ANE + L-TP(260) + AE-CPU parallel** — measured **346 ms / 2.89 Hz**. TP260 has too little GPU work; L doesn't speed up enough.
3. **V-CPU + L-ANE + AE-GPU parallel** — measured **640 ms / 1.56 Hz**. AE-GPU still unstable even without V-GPU competition.
4. **V-ANE + L-TP(191) + AE-CPU vae_chained** (V→AE serial) — measured **350 ms / 2.85 Hz**. Forcing AE to start after V costs more than it saves; AE+L overlap window changes don't favor delaying AE.

## Final result

**V-ANE + L-TP(191) + AE-CPU parallel: 320 ms / 3.13 Hz** (cool, 30 iters).

Beats baseline V-GPU + L-ANE + AE-CPU (335 ms / 2.99 Hz) by 15 ms / 5%.

**Mechanism**: V-ANE finishes in 36 ms, freeing ANE for L-TP's ANE shard. L-TP's GPU shard runs concurrently without competing with V (V is on ANE, not GPU). The 36 ms head-start cost on L is paid by L-TP's parallelism (245 ms vs 305 ms standalone L). AE inflates the same +63 ms regardless (bandwidth-bound).

## Final cycle decomposition

```
t=0   V-ANE start ────┐
t=38  V-ANE done      ├ ANE released to L-TP ANE shard
t=38  L-TP start ─────┤ ANE-shard (191 tok) + GPU-shard (113 tok) parallel
t=294 L-TP done ──────┘
t=0   AE-CPU start ───┐
t=318 AE-CPU done ────┘ ← cycle bottleneck
```

Cycle = max(V+L = 294, AE = 318) = **318 ms** — measured 320, gap = barrier overhead.
