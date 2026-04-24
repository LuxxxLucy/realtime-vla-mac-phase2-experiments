#!/usr/bin/env python3
"""Parse a samply profile.json.gz and produce a per-category breakdown.

Categories aggregate symbols by which subsystem owns the work:
  Espresso/CoreML  — CoreML inference engine
  Accelerate/BNNS  — fp16/fp32 matmul + vDSP primitives
  ANE/CoreML       — ANE bridging when AE engine is ANE
  Dispatch/GCD     — libdispatch.dylib
  Objc/Foundation  — runtime + Foundation
  Pi0/User         — our Obj-C / C code
  Kernel/System    — XNU + libsystem
  Other

For each category: sample count, % of all samples, top 10 leaf symbols.
"""
import gzip, json, sys, os, collections

# ---- category rules: ordered, first match wins. Match against (lib_name, symbol_name).

CATEGORIES = [
    # (label, lib_substring_or_None, symbol_substring_or_None)
    ("Espresso/CoreML",  None,           "Espresso"),
    ("Espresso/CoreML",  "Espresso",     None),
    ("Espresso/CoreML",  "CoreML",       None),
    ("Espresso/CoreML",  "ANECompiler",  None),
    ("Espresso/CoreML",  None,           "ANE"),
    ("ANE/Driver",       "AppleNeural",  None),
    ("ANE/Driver",       "ANEServices",  None),
    ("Accelerate/BNNS",  "BNNS",         None),
    ("Accelerate/BNNS",  "vecLib",       None),
    ("Accelerate/BNNS",  "vDSP",         None),
    ("Accelerate/BNNS",  "Accelerate",   None),
    ("Accelerate/BNNS",  None,           "BNNS"),
    ("Accelerate/BNNS",  None,           "vDSP"),
    ("Accelerate/BNNS",  None,           "vBLAS"),
    ("Accelerate/BNNS",  None,           "cblas"),
    ("Dispatch/GCD",     "libdispatch",  None),
    ("Dispatch/GCD",     None,           "dispatch_"),
    ("Pi0/User",         "pi0_cli",      None),
    ("Objc/Foundation",  "libobjc",      None),
    ("Objc/Foundation",  "Foundation",   None),
    ("Objc/Foundation",  "CoreFoundation", None),
    ("Kernel/System",    "libsystem",    None),
    ("Kernel/System",    "libxpc",       None),
    ("Kernel/System",    "dyld",         None),
    ("Kernel/System",    None,           "kdebug"),
    ("Kernel/System",    None,           "mach_msg"),
    ("Kernel/System",    None,           "syscall"),
]

def categorize(lib_name: str, sym_name: str) -> str:
    lib = (lib_name or "").lower()
    sym = (sym_name or "")
    sym_l = sym.lower()
    for label, lib_sub, sym_sub in CATEGORIES:
        if lib_sub and lib_sub.lower() in lib:
            return label
        if sym_sub and sym_sub.lower() in sym_l:
            return label
    return "Other"

def main(path: str):
    with gzip.open(path, "rt") as f:
        prof = json.load(f)

    libs = prof["libs"]
    threads = prof["threads"]

    # Collect per-thread samples — we want the main process's main thread
    # plus any high-CPU worker threads. Print summary for top threads.
    thread_summaries = []
    for ti, th in enumerate(threads):
        name = th.get("name", "?")
        pid = th.get("pid", "?")
        tid = th.get("tid", "?")
        process_name = th.get("processName", "?")
        if process_name and "pi0_cli" not in str(process_name) and process_name != "?":
            continue
        samples = th["samples"]
        n_samples = samples.get("length", 0) if isinstance(samples, dict) else len(samples.get("stack", []))
        thread_summaries.append((ti, name, pid, tid, n_samples))

    thread_summaries.sort(key=lambda x: -x[4])

    print(f"# Samply profile: {os.path.basename(path)}\n")
    print(f"Total threads (in pi0_cli process): {len(thread_summaries)}\n")
    print("Top threads by sample count:\n")
    print(f"  {'tid':>10}  {'samples':>10}  name")
    for ti, name, pid, tid, n in thread_summaries[:8]:
        print(f"  {tid:>10}  {n:>10}  {name}")
    print()

    # For each thread in top-N, build a leaf-symbol histogram.
    for ti, tname, pid, tid, n in thread_summaries[:6]:
        if n < 50:
            continue
        th = threads[ti]
        samples = th["samples"]
        frame_table = th["frameTable"]
        stack_table = th["stackTable"]
        func_table = th["funcTable"]
        string_array = th["stringArray"]
        resource_table = th["resourceTable"]

        cat_counts = collections.Counter()
        leaf_sym_counts = collections.Counter()

        sample_stacks = samples["stack"]
        for stack_idx in sample_stacks:
            if stack_idx is None:
                continue
            # Walk to leaf frame
            cur = stack_idx
            leaf_frame = stack_table["frame"][cur]
            # Resolve frame -> func -> name + resource (lib)
            func_idx = frame_table["func"][leaf_frame]
            sym_str_idx = func_table["name"][func_idx]
            sym = string_array[sym_str_idx] if sym_str_idx is not None else "?"
            res_idx = func_table["resource"][func_idx]
            if res_idx is not None and res_idx >= 0:
                lib_str_idx = resource_table["name"][res_idx]
                lib = string_array[lib_str_idx] if lib_str_idx is not None else "?"
            else:
                lib = "?"

            cat = categorize(lib, sym)
            cat_counts[cat] += 1
            leaf_sym_counts[(cat, lib, sym)] += 1

        total = sum(cat_counts.values())
        if total == 0:
            continue
        print(f"## Thread tid={tid} ({tname}) — {total} samples\n")
        print(f"  {'samples':>8}  {'%':>6}  category")
        for cat, c in cat_counts.most_common():
            print(f"  {c:>8}  {100.0*c/total:>5.1f}%  {cat}")
        print()
        print(f"  Top 15 leaf symbols (this thread):")
        print(f"  {'samples':>8}  {'%':>6}  {'category':<18}  symbol  [lib]")
        for (cat, lib, sym), c in leaf_sym_counts.most_common(15):
            sym_disp = sym[:80] + ("…" if len(sym) > 80 else "")
            print(f"  {c:>8}  {100.0*c/total:>5.1f}%  {cat:<18}  {sym_disp}  [{lib}]")
        print()

if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else "experiments/ae_bnns/results/ae_cpu_standalone.json.gz")
