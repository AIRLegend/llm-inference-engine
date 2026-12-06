"""Benchmark an engine phase and save the numbers.

    .venv/bin/python -m bench.bench --phase 0-reference

Reports:
  * load time, parameter count, bytes of weights
  * prefill (TTFT) at several prompt lengths
  * decode tok/s at several context lengths (how does the cost of ONE token change as the
    context grows?)
  * the roofline: the best decode speed memory bandwidth allows, and how far we are from it
  * peak resident memory

Results go to bench/results/<phase>.json so phases can be compared later.
"""

import argparse
import json
import platform
import resource
import subprocess
import time
from pathlib import Path

import numpy as np

from engine.generate import DEFAULT_MODEL
from engine.model import Llama

# Apple's spec for the M4 Pro's unified memory. Check yours with:  system_profiler SPHardwareDataType
SPEC_BANDWIDTH_GBS = {"Apple M4 Pro": 273, "Apple M4": 120, "Apple M4 Max": 546}


def cpu_name() -> str:
    try:
        return subprocess.check_output(["sysctl", "-n", "machdep.cpu.brand_string"], text=True).strip()
    except Exception:
        return platform.processor()


def measured_bandwidth_gbs(n_bytes: int = 1 << 30, reps: int = 5) -> float:
    """What NumPy can actually stream: copy a 1 GiB array (counts read + write bytes).
    A single NumPy copy runs on one core, so this is usually well below the chip's spec."""
    a = np.ones(n_bytes // 4, dtype=np.float32)
    b = np.empty_like(a)
    best = float("inf")
    for _ in range(reps):
        t0 = time.perf_counter(); np.copyto(b, a); best = min(best, time.perf_counter() - t0)
    return 2 * n_bytes / best / 1e9


def time_decode_cached(model: Llama, ctx: int, reps: int) -> float:
    """Prefill `ctx` tokens into a KV cache once, then time single-token steps at position ctx."""
    ids = np.random.default_rng(0).integers(0, model.cfg.vocab_size, ctx + 1)
    cache = model.new_cache(ctx + 1)
    model.forward(ids[:ctx], cache)
    times = []
    for _ in range(reps + 1):   # first one is warm-up
        cache.length = ctx      # rewind: overwrite the same slot each rep
        t0 = time.perf_counter(); model.forward(ids[ctx:], cache); times.append(time.perf_counter() - t0)
    return float(np.median(times[1:]))


def time_forward(model: Llama, n_tokens: int, reps: int) -> float:
    ids = np.random.default_rng(0).integers(0, model.cfg.vocab_size, n_tokens)
    model.forward(ids)  # warm-up
    times = []
    for _ in range(reps):
        t0 = time.perf_counter(); model.forward(ids); times.append(time.perf_counter() - t0)
    return float(np.median(times))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--phase", required=True, help="label, e.g. 0-reference")
    ap.add_argument("--model", default=DEFAULT_MODEL)
    ap.add_argument("--fmt", default="numpy", help="numpy | f32 | bf16 | q8_0 | q4_0")
    ap.add_argument("--prefill-lens", default="16,64,256,512")
    ap.add_argument("--decode-ctx", default="16,64,256,512,2048")
    ap.add_argument("--reps", type=int, default=5)
    ap.add_argument("--metal", action="store_true", help="decode on the GPU (needs a .llmq model)")
    ap.add_argument("--no-cache", action="store_true", help="step 0 behaviour: recompute everything for every token")
    args = ap.parse_args()

    t0 = time.perf_counter()
    model = Llama.from_dir(args.model, fmt=args.fmt)
    if args.metal:
        model.use_metal(max_len=max(map(int, args.decode_ctx.split(","))) + 1)
    load_s = time.perf_counter() - t0

    # Prefill: process a whole prompt of length L -> time to first token.
    prefill = {}
    for L in map(int, args.prefill_lens.split(",")):
        s = time_forward(model, L, args.reps)
        prefill[L] = {"ttft_ms": s * 1e3, "tok_s": L / s}

    # Decode: the cost of producing ONE more token when the context already holds C tokens.
    # Without a cache that's a full forward pass over C+1 tokens; with one it's a 1-token pass.
    decode = {}
    for C in map(int, args.decode_ctx.split(",")):
        s = time_forward(model, C + 1, args.reps) if args.no_cache else time_decode_cached(model, C, args.reps * 4)
        decode[C] = {"ms_per_tok": s * 1e3, "tok_s": 1 / s}

    # Record peak memory BEFORE the bandwidth test, which allocates 2 GiB of its own.
    peak_rss_mb = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 2**20  # bytes on macOS
    cpu = cpu_name()
    spec_bw = SPEC_BANDWIDTH_GBS.get(cpu)
    meas_bw = measured_bandwidth_gbs()

    # Roofline: decoding one token must read every weight once.
    roofline = {
        "weight_bytes": model.n_bytes,
        "spec_bandwidth_gbs": spec_bw,
        "measured_numpy_bandwidth_gbs": meas_bw,
        "max_tok_s_at_spec": spec_bw * 1e9 / model.n_bytes if spec_bw else None,
        "max_tok_s_at_measured": meas_bw * 1e9 / model.n_bytes,
    }

    result = {
        "phase": args.phase, "model": args.model, "cpu": cpu,
        "params": model.n_params, "fmt": model.fmt, "load_s": load_s,
        "prefill": prefill, "decode": decode, "roofline": roofline,
        "peak_rss_mb": peak_rss_mb,
    }
    out = Path(__file__).parent / "results" / f"{args.phase}.json"
    out.parent.mkdir(exist_ok=True)
    out.write_text(json.dumps(result, indent=2))

    # ---- human-readable summary (markdown, so it can be pasted into the docs)
    print(f"## {args.phase}  ({cpu}, {model.n_params/1e6:.1f}M params, {model.fmt}{' on GPU' if args.metal else ''}, "
          f"{model.n_bytes/1e6:.0f} MB weights, load {load_s:.2f}s, peak RSS {result['peak_rss_mb']:.0f} MB)\n")
    print("| prompt len | TTFT (ms) | prefill tok/s |\n|---:|---:|---:|")
    for L, r in prefill.items():
        print(f"| {L} | {r['ttft_ms']:.1f} | {r['tok_s']:.0f} |")
    print("\n| context len | ms / new token | decode tok/s |\n|---:|---:|---:|")
    for C, r in decode.items():
        print(f"| {C} | {r['ms_per_tok']:.1f} | {r['tok_s']:.1f} |")
    print(f"\nRoofline: {model.n_bytes/1e6:.0f} MB read per token. "
          f"Spec bandwidth {spec_bw} GB/s -> max {roofline['max_tok_s_at_spec'] or 0:.0f} tok/s. "
          f"Measured NumPy copy bandwidth {meas_bw:.0f} GB/s -> max {roofline['max_tok_s_at_measured']:.0f} tok/s.")
    print(f"\nSaved {out}")


if __name__ == "__main__":
    main()
