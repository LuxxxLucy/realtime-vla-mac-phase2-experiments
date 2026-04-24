# Phase 2 experiments

Experimental trail for Phase 2 of the realtime-vla-mac-macbook project. Source implementation lives in sibling `realtime-vla-mac-phase2/`; this repo holds the notes, measurements, and sweep scripts that produced Phase 2's shipped numbers (325 ms / 3.08 Hz) and the negative-result probes that were deferred.

## Top-level map

| dir | what |
|---|---|
| `experiments/ae_bnns/` | P2-topo topology enumeration + P2-sweep TP-split sweep + P2-async closed-loop slack sweep. Primary Phase 2 record. |
| `experiments/l_ablation/` | P2-G per-op ablation on L block (attention vs MLP vs RMSNorm, per engine). |
| `experiments/l_tp/` | P2-TP token-parallel L infrastructure notes. |
| `experiments/l_stack/` | P2-D monolithic 18-block L attempt (NEGATIVE). |
| `experiments/l_bc1s/` | P2-L1 Conv2d-k1 BC1S prototype. |
| `experiments/l10_dispatch/` | P2-L10 direct-ANE dispatch probe (PASS). |
| `experiments/ae_contention/` | P2-QoS pipeline queue QoS pinning. |
| `experiments/ae_direct/` | P3-probe direct-BNNS AE runner (NEGATIVE). Weight blobs regenerable via `scripts/export_ae.py`. |
| `experiments/ae_step_stagger/` | P3-step per-Euler-step semaphore trigger (tested, no win). |
| `experiments/probe1_bnns/` | Probes 1 + 8 BNNSMatMul fp16 throughput. |
| `experiments/probe7_ane_smoke/` | P2-Probe7 private `_ANEInMemoryModel` class-resolution smoke. |
| `experiments/baselines/` | Phase 2 baseline snapshots. |

All large regenerable artefacts (`.mlpackage`, `.bin` weight exports, per-iter `.jsonl` telemetry, `pipeline_*.log`) are gitignored. `.md` notes, `.tsv` summaries, and scripts are checked in.

Full Phase 2 narrative: `../status.md` § Phase 2 and the P2-* rows in § Completed phases.
