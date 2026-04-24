#!/usr/bin/env python3
"""Summarize an asmonitor --stream JSONL trace.

Reports per-window means + 95th percentiles for:
  - CPU (P-cluster, E-cluster, total)
  - GPU active%, freq
  - ANE power + util
  - Memory bandwidth (CPU/GPU/ANE/total, read+write)
  - Power (CPU/GPU/DRAM/system)
  - Temps

Optionally splits early-warmup (first 5s) from steady-state body.
"""
import json, sys, statistics
from pathlib import Path

def load(path):
    rows = []
    for line in Path(path).read_text().splitlines():
        line = line.strip()
        if not line: continue
        try: rows.append(json.loads(line))
        except: pass
    return rows

# Bandwidth fields are bytes/sec despite the "_gbps" suffix.
GB = 1024 ** 3

def gb(x):
    return x / GB

def stats(values, fmt="{:.1f}"):
    if not values: return "—"
    p50 = statistics.median(values)
    p95 = sorted(values)[int(len(values) * 0.95)] if len(values) >= 20 else max(values)
    mean = statistics.mean(values)
    return f"p50={fmt.format(p50)}  mean={fmt.format(mean)}  p95={fmt.format(p95)}  max={fmt.format(max(values))}"

def main(path):
    rows = load(path)
    if not rows:
        print(f"empty trace: {path}"); return
    t0 = rows[0]["ts"]
    print(f"# {Path(path).name}")
    print(f"samples: {len(rows)}, span: {rows[-1]['ts'] - t0:.1f}s\n")

    # Skip first 1s as priming/warmup
    body = [r for r in rows if r["ts"] - t0 >= 1.0]
    print(f"body (after 1s prime): {len(body)} samples\n")

    if not body: body = rows

    metrics = [
        ("CPU total %",     "cpu_usage_pct",      "{:.1f}"),
        ("P-core %",        "p_core_pct",         "{:.1f}"),
        ("E-core %",        "e_core_pct",         "{:.1f}"),
        ("GPU active %",    "gpu_active_pct",     "{:.1f}"),
        ("GPU freq MHz",    "gpu_freq_mhz",       "{:.0f}"),
        ("ANE power W",     "ane_power_w",        "{:.2f}"),
        ("ANE util %",      "ane_util_pct",       "{:.1f}"),
        ("CPU power W",     "cpu_power_w",        "{:.2f}"),
        ("GPU power W",     "gpu_power_w",        "{:.2f}"),
        ("DRAM power W",    "dram_power_w",       "{:.2f}"),
        ("System power W",  "system_power_w",     "{:.2f}"),
        ("CPU temp °C",     "cpu_temp_c",         "{:.1f}"),
        ("GPU temp °C",     "gpu_temp_c",         "{:.1f}"),
    ]
    for label, key, fmt in metrics:
        vals = [r.get(key, 0) for r in body if r.get(key) is not None]
        print(f"  {label:<18} {stats(vals, fmt)}")

    print("\n  Memory bandwidth (GB/s):")
    bw_metrics = [
        ("CPU read",   "bw_cpu_read_gbps"),
        ("CPU write",  "bw_cpu_write_gbps"),
        ("GPU read",   "bw_gpu_read_gbps"),
        ("GPU write",  "bw_gpu_write_gbps"),
        ("ANE read",   "bw_ane_read_gbps"),
        ("ANE write",  "bw_ane_write_gbps"),
        ("Total read", "bw_total_read_gbps"),
        ("Total write","bw_total_write_gbps"),
    ]
    for label, key in bw_metrics:
        vals = [gb(r.get(key, 0)) for r in body]
        print(f"    {label:<14} {stats(vals, '{:.1f}')}")

    print()
    cpu_total_bw_p50 = statistics.median([gb(r.get("bw_cpu_read_gbps", 0) + r.get("bw_cpu_write_gbps", 0)) for r in body])
    gpu_total_bw_p50 = statistics.median([gb(r.get("bw_gpu_read_gbps", 0) + r.get("bw_gpu_write_gbps", 0)) for r in body])
    ane_total_bw_p50 = statistics.median([gb(r.get("bw_ane_read_gbps", 0) + r.get("bw_ane_write_gbps", 0)) for r in body])
    total_bw_p50 = statistics.median([gb(r.get("bw_total_read_gbps", 0) + r.get("bw_total_write_gbps", 0)) for r in body])
    print(f"  Bandwidth shares (p50, GB/s):")
    print(f"    CPU+GPU+ANE = {cpu_total_bw_p50:.1f} + {gpu_total_bw_p50:.1f} + {ane_total_bw_p50:.1f}")
    print(f"    Total system = {total_bw_p50:.1f}  (M4 LPDDR5X peak ≈ 120 GB/s)")
    if total_bw_p50 > 0:
        sat = total_bw_p50 / 120.0 * 100
        print(f"    Saturation = {sat:.0f}% of theoretical peak")

if __name__ == "__main__":
    for p in sys.argv[1:]:
        main(p)
        print("\n" + "="*60 + "\n")
