"""Matrix-vector throughput of each kernel, with weights streamed from DRAM.

    .venv/bin/python -m bench.kernels_bench

Uses 24 matrices of 8192 x 2048 (the 1.7B model's MLP shape). 1.6 GB in fp32, far bigger
than the 16 MB L2 + SLC, so every byte comes from memory, as in a real decode step.
Reports effective GB/s (weight bytes / time) and equivalent "weights per second".
"""

import argparse
import json
import time
from pathlib import Path

import numpy as np

from engine import quant
from engine.kernels import CLinear, NumpyLinear, init_threads, lib


def bench(linears, x, reps):
    for L in linears: L(x)                            # warm-up
    t0 = time.perf_counter()
    for _ in range(reps):
        for L in linears: L(x)
    return (time.perf_counter() - t0) / reps


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n-mats", type=int, default=24)
    ap.add_argument("--rows", type=int, default=8192)
    ap.add_argument("--cols", type=int, default=2048)
    ap.add_argument("--threads", type=int, default=8, help="thread-pool size (fixed per process)")
    ap.add_argument("--formats", default="f32,bf16,q8_0,q4_0")
    ap.add_argument("--skip-baselines", action="store_true")
    ap.add_argument("--T", type=int, default=1, help="tokens per call (1 = decode)")
    args = ap.parse_args()

    rng = np.random.default_rng(0)
    W = [rng.standard_normal((args.rows, args.cols)).astype(np.float32) * 0.02 for _ in range(args.n_mats)]
    x = rng.standard_normal((args.T, args.cols)).astype(np.float32)
    n_weights = args.n_mats * args.rows * args.cols
    results = []

    def report(name, threads, dt, nbytes):
        r = {"kernel": name, "threads": threads, "ms": dt * 1e3, "GB_s": nbytes / dt / 1e9, "Gweights_s": n_weights / dt / 1e9}
        results.append(r)
        print(f"| {name:22s} | {threads:>7} | {r['ms']:8.2f} | {r['GB_s']:6.1f} | {r['Gweights_s']:6.1f} |", flush=True)

    print(f"{args.n_mats} x [{args.rows} x {args.cols}], T={args.T}\n")
    print("| kernel                 | threads |  ms/pass |   GB/s | Gweights/s |\n|---|---:|---:|---:|---:|")
    init_threads(args.threads)

    if not args.skip_baselines:
        np_lin = [NumpyLinear(w) for w in W]
        report("numpy (Accelerate)", "auto", bench(np_lin, x, 5), sum(w.nbytes for w in W))
        naive = [CLinear(w, "f32_naive", args.rows, args.cols) for w in W[:4]]   # slow: only 4 matrices
        report("C f32 naive scalar", 1, bench(naive, x, 2) * args.n_mats / 4, sum(w.nbytes for w in W))

    for fmt in args.formats.split(","):
        lins = [CLinear(quant.quantize(w, fmt), fmt, args.rows, args.cols) for w in W]
        nbytes = sum(L.nbytes for L in lins)
        if not args.skip_baselines:
            for L in lins: L.threads = 0                     # single-threaded: bypass the pool
            report(f"C {fmt} NEON", 1, bench(lins, x, 5), nbytes)
            for L in lins: L.threads = 1
        if lib.pool_threads() > 1:
            report(f"C {fmt} NEON", lib.pool_threads(), bench(lins, x, 10), nbytes)
        del lins

    out = Path(__file__).parent / "results" / f"kernels-T{args.T}-pool{args.threads}.json"
    out.write_text(json.dumps(results, indent=2))


if __name__ == "__main__":
    main()
