# realtime-vla-mac-phase2-experiments

Scratch trail behind phase 2 of [realtime-vla-mac-phase2](https://github.com/LuxxxLucy/realtime-vla-mac-phase2): topology sweeps, per-op ablations, and negative probes.

Phase 2 ship: V-ANE + L-TP-246 + AE-CPU, async + closed-loop stagger → 325 ms / 3.08 Hz on a base M4 MacBook Air.

| dir | what |
|---|---|
| `experiments/ae_bnns/` | Topology enumeration + TP-split sweep + closed-loop async slack sweep. |
| `experiments/l_ablation/` | Per-op ablation on L block (attn / MLP / RMSNorm × ANE / GPU / CPU). |
| `experiments/l_tp/` | Token-parallel L infra notes. |
| `experiments/l_stack/` | Monolithic 18-block L (NEGATIVE). |
| `experiments/l_bc1s/` | Conv2d-k1 BC1S prototype. |
| `experiments/l10_dispatch/` | Direct-ANE dispatch probe (PASS, not shipped). |
| `experiments/ae_contention/` | `dispatch_queue` QoS pinning. |
| `experiments/ae_direct/` | Direct-BNNS AE runner (NEGATIVE). |
| `experiments/ae_step_stagger/` | Per-Euler-step semaphore trigger. |
| `experiments/probe1_bnns/` | BNNSMatMul fp16 throughput. |
| `experiments/probe7_ane_smoke/` | Private `_ANEInMemoryModel` smoke. |
| `experiments/baselines/` | Phase 2 baseline snapshots. |

Large artefacts (`.mlpackage`, `.bin`, `.jsonl`, `.log`) are gitignored; `.md`, `.tsv`, and scripts are tracked.
