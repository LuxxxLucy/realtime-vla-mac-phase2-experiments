#!/usr/bin/env python3
"""Render an ASCII Gantt chart for pipeline iterations, overlaid with
asmonitor stream samples (engine util/bandwidth).

Usage:
  gantt.py <iter.jsonl> <asmon.jsonl> [--iters 0-5] [--width 100]

Each iter row shows V|L|AE bars on the cycle timeline.
Below each iter we show the asmonitor samples that fall inside the iter window:
  one row per sample, with ANE / GPU / CPU bars + total memory bandwidth.
"""
import json, sys, argparse, statistics
from pathlib import Path

GB = 1024 ** 3

def load_jsonl(p):
    out = []
    for line in Path(p).read_text().splitlines():
        line = line.strip()
        if not line: continue
        try: out.append(json.loads(line))
        except: pass
    return out

def bar(width, start_frac, end_frac, ch="█"):
    s = max(0, int(round(start_frac * width)))
    e = min(width, int(round(end_frac * width)))
    if e <= s: e = s + 1
    return " " * s + ch * (e - s) + " " * (width - e)

def util_bar(width, frac, ch="▓"):
    n = max(0, min(width, int(round(frac * width))))
    return ch * n + " " * (width - n)

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("iter_log")
    ap.add_argument("asmon_log")
    ap.add_argument("--iters", default="0-4", help="iter range to show, e.g. 0-9")
    ap.add_argument("--width", type=int, default=80)
    args = ap.parse_args()

    iters = load_jsonl(args.iter_log)
    asmon = load_jsonl(args.asmon_log)

    if not iters:
        print(f"empty iter log: {args.iter_log}"); return
    if not asmon:
        print(f"empty asmon log: {args.asmon_log}"); return

    # Parse iter range
    a, b = (int(x) for x in args.iters.split("-"))
    sel = [it for it in iters if a <= it["iter"] <= b]

    # Steady-state cycle p50 (across all iters, not just selected)
    cycles = [it["cycle_ms"] for it in iters]
    p50 = statistics.median(cycles)
    max_cycle = max(it["cycle_ms"] for it in sel) if sel else p50

    print(f"# Gantt — {Path(args.iter_log).name}")
    print(f"  iters {a}-{b} of {len(iters)} ; cycle p50={p50:.1f} ms ; window scale = {max_cycle:.1f} ms = {args.width} chars")
    print(f"  bars: V (cyan █), L (yellow █), AE (magenta █). util ▓ rows below show 100ms asmonitor samples")
    print()
    print(f"  {'iter':>4}  {'cycle':>7}  | {'0ms'.ljust(args.width)} | {f'{max_cycle:.0f}ms'}")
    print(f"  {'':>4}  {'':>7}  +-{'-'*args.width}-+")

    for it in sel:
        cyc = it["cycle_ms"]
        scale = max_cycle  # all rows same width, so they align
        # V/L/AE bars on separate stacked rows (so overlapping windows are visible)
        v_bar = bar(args.width, it["v_start_ms"]/scale, it["v_end_ms"]/scale, "V")
        l_bar = bar(args.width, it["l_start_ms"]/scale, it["l_end_ms"]/scale, "L")
        ae_bar = bar(args.width, it["ae_start_ms"]/scale, it["ae_end_ms"]/scale, "A")
        print(f"  {it['iter']:>4}  {cyc:>7.1f}  | {v_bar} |  V (GPU)")
        print(f"  {'':>4}  {'':>7}  | {l_bar} |  L (ANE/TP)")
        print(f"  {'':>4}  {'':>7}  | {ae_bar} |  AE (CPU)")

        # Find asmonitor samples that fall inside the iter wall window.
        wall_start = it["wall_start"]
        wall_end = wall_start + cyc / 1000.0
        in_window = [s for s in asmon if wall_start <= s.get("ts", 0) <= wall_end]
        for s in in_window:
            t_in = (s["ts"] - wall_start) * 1000.0
            anchor = max(0, min(args.width - 1, int(round(t_in / scale * args.width))))
            ane_pct = float(s.get("ane_util_pct", 0)) / 100.0
            gpu_pct = float(s.get("gpu_active_pct", 0)) / 100.0
            cpu_pct = float(s.get("cpu_usage_pct", 0)) / 100.0
            ane_bw = (float(s.get("bw_ane_read_gbps", 0)) + float(s.get("bw_ane_write_gbps", 0))) / GB
            cpu_bw = (float(s.get("bw_cpu_read_gbps", 0)) + float(s.get("bw_cpu_write_gbps", 0))) / GB
            # Marker line shows where in cycle the sample is centered
            marker = " " * anchor + "▼" + " " * (args.width - anchor - 1)
            print(f"  {'':>4}  ANE={ane_pct*100:>3.0f}% GPU={gpu_pct*100:>3.0f}% CPU={cpu_pct*100:>3.0f}% | {marker[:args.width]} | bw ANE={ane_bw:>5.1f} CPU={cpu_bw:>5.1f} GB/s")
        print()

    # Summary metrics
    print()
    print("Summary across selected iters:")
    print(f"  V duration  p50 = {statistics.median(it['v_end_ms']-it['v_start_ms'] for it in sel):.1f} ms")
    print(f"  L duration  p50 = {statistics.median(it['l_end_ms']-it['l_start_ms'] for it in sel):.1f} ms")
    print(f"  AE duration p50 = {statistics.median(it['ae_end_ms']-it['ae_start_ms'] for it in sel):.1f} ms")
    print(f"  cycle       p50 = {statistics.median(it['cycle_ms'] for it in sel):.1f} ms")

if __name__ == "__main__":
    main()
