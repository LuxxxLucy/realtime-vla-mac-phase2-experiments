# AE-step semaphore stagger — tested, no cycle win in current regime

## What

Implements event-driven inter-frame staggering for the async pipeline. `Pi0AExpert` takes an optional `triggerStep` + `triggerSema`; it signals the semaphore at a chosen Euler step. `main.m`'s V dispatcher waits on that signal (one per iter) to start V_{t+1}, replacing the time-based closed-loop controller.

Flag: `--async-ae-step-trigger K`. Sentinels:
- `-99` (default): disabled, use existing controllers
- `-1`: fire signal at AE_t.start (pre-loop). Equivalent to closed-loop with offset=0
- `0..9`: fire after Euler step K completes (K out of 10)

## Why

The closed-loop controller uses wall-clock AE_dur / V_dur / L_dur estimates and drifts under thermal changes. Event-driven anchoring to step index *should* self-calibrate — step K always lands at the same fraction of AE's wall time whether AE runs 300 ms (cool) or 380 ms (hot).

## Result

**Same-session head-to-head** (V-ANE + L-TP(246) + AE-CPU, 20 iters, 3 warmup, 15-iter steady-state p50):

| mode | cycle_ss_p50 | AE_conc | V_conc | L_conc | cycle_mean | cycle_max |
|---|---:|---:|---:|---:|---:|---:|
| **step K=-1**          | **325.4** | 324.5 | 36.6 | 242.3 | 362.2 | 629 |
| step K=0               | 330.7     | 310.5 | 36.6 | 249.7 | 348.6 | 599 |
| step K=7               | 519.2     | 295.6 | 36.6 | 242.3 | 514.0 | 555 |
| closed-loop slack=120  | 331.3     | 314.2 | 36.7 | 242.9 | 349.0 | 592 |

## Why no win

Current regime: V+L = 280 ms, AE_conc = 310 ms. V+L < AE_conc by 30 ms, so the controller's optimal offset is 0 (V_{t+1} fires at AE_t.start). Shipped closed-loop clamps `offset ≥ 0`, so at any `target_slack ≥ 40`, the controller settles at offset=0.

Step-trigger at K=-1 ≡ closed-loop at offset=0 (mechanically identical phase).
Step-trigger at K≥0 delays V_{t+1} by (K+1) × AE_conc/N ≈ 31-248 ms; any delay > 24 ms makes L_{t+1}.end > AE_t.end, so L becomes the bottleneck and cycle grows 1:1 with the delay.

Drift robustness (the main pitched benefit) couldn't be validated in a single session at stable ambient temp. Would need a deliberate hot soak vs cool baseline.

## Kept for future

Code lives on `master` behind the default-off `--async-ae-step-trigger -99` sentinel. Becomes useful if:
- AE optimizations push AE_conc below 280 ms (V+L > AE regime), where the controller's offset can be positive and step-K ≥ 0 could outperform time-based
- Sustained thermal run (>60s) shows closed-loop drift worse than step-trigger variance
- Debugging: `--async-ae-step-trigger -1` is an easier-to-reason-about alternative to closed-loop

## Gate outcome

**Gate (cycle ≤ 320 ms, beats shipped): FAIL.** Both mechanisms cap at ~325 ms because V+L+AE dependencies pin the cycle floor. Scheduling is saturated in this regime.

## Files

- `include/pi0/Pi0AExpert.h`: new `runWithPrefixK:...:triggerStep:triggerSema:error:` method
- `src/Pi0AExpert.m`: fires semaphore on K=-1 (pre-loop) or after step K
- `src/main.m`: `--async-ae-step-trigger K` flag, `aeStepDone` per-iter semaphore array, V-dispatch waits on it
