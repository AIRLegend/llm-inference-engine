"""Naive vs FlashAttention (NumPy) for one layer's prefill attention: 32 heads x 64 dims
(SmolLM2-1.7B), causal. Peak extra memory via tracemalloc (NumPy reports its buffers to it).

    .venv/bin/python -m bench.flash_bench
"""

import json
import time
import tracemalloc
from pathlib import Path

import numpy as np

from engine.flash import flash_attention, naive_attention


def measure(fn, *a):
    tracemalloc.start()
    t0 = time.perf_counter(); out = fn(*a); dt = time.perf_counter() - t0
    peak = tracemalloc.get_traced_memory()[1]
    tracemalloc.stop()
    return out, dt, peak


rows = []
print("| T | naive ms | naive peak MB | flash ms | flash peak MB | max abs diff |\n|---:|---:|---:|---:|---:|---:|")
for T in [512, 1024, 2048, 4096]:
    rng = np.random.default_rng(0)
    q, k, v = (rng.standard_normal((32, T, 64)).astype(np.float32) for _ in range(3))
    a, tn, mn = measure(naive_attention, q, k, v)
    b, tf, mf = measure(flash_attention, q, k, v)
    diff = float(np.abs(a - b).max())
    rows.append({"T": T, "naive_ms": tn * 1e3, "naive_mb": mn / 1e6, "flash_ms": tf * 1e3, "flash_mb": mf / 1e6, "diff": diff})
    print(f"| {T} | {tn*1e3:.0f} | {mn/1e6:.0f} | {tf*1e3:.0f} | {mf/1e6:.0f} | {diff:.1e} |", flush=True)
(Path(__file__).parent / "results" / "flash.json").write_text(json.dumps(rows, indent=2))
