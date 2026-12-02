"""Serving benchmark: many concurrent requests through the scheduler.

    .venv/bin/python -m bench.serve_bench --policy continuous --alloc paged

Workload (fixed seed): N requests arriving as a Poisson process. Each has a random prompt
and asks for up to --max-new tokens (what the client declares), but stops after a random
16..256 tokens (simulating EOS). A reserving server must plan for the declared maximum.
Same idea as vLLM's benchmark_serving.py with --ignore-eos off.

Reports throughput, TTFT (time to first token), TPOT (time per output token after the
first), end-to-end latency (p50 / p99), batch sizes, KV-cache utilization and preemptions.
"""

import argparse
import json
import time
from pathlib import Path

import numpy as np

from engine.model import Llama
from engine.paged import BLOCK, KVPool, PagedAllocator, ReservingAllocator
from engine.scheduler import Request, Scheduler


def make_workload(n, rate, seed, max_new, prompt_range=(32, 256), out_range=(16, 256), vocab=49152, shared_prefix=0):
    rng = np.random.default_rng(seed)
    arrivals = np.cumsum(rng.exponential(1 / rate, n)) if rate > 0 else np.zeros(n)
    prefix = rng.integers(100, vocab, shared_prefix).tolist()
    reqs = []
    for i in range(n):
        plen = int(rng.integers(*prompt_range))
        reqs.append(Request(id=i, prompt=prefix + rng.integers(100, vocab, plen).tolist(), max_new_tokens=max_new,
                            stop_after=int(rng.integers(*out_range)), arrival=float(arrivals[i])))
    return reqs


def run(sched: Scheduler, reqs: list[Request], verbose=True):
    t0 = time.perf_counter()
    now = lambda: time.perf_counter() - t0
    pending = sorted(reqs, key=lambda r: r.arrival)
    i, last_print = 0, 0.0
    while len(sched.finished) < len(reqs):
        while i < len(pending) and pending[i].arrival <= now():
            sched.add(pending[i]); i += 1
        if not sched.running and not sched.waiting:
            time.sleep(max(0.0, pending[i].arrival - now()))
            continue
        sched.step(now)
        if verbose and now() - last_print > 5:
            last_print = now()
            print(f"  t={now():5.1f}s finished {len(sched.finished)}/{len(reqs)} running {len(sched.running)} "
                  f"waiting {len(sched.waiting)} free blocks {sched.alloc.n_free}", flush=True)
    return now()


def summarize(reqs, sched, wall):
    out_tokens = sum(len(r.output) for r in reqs)
    ttft = np.array([r.t_first - r.arrival for r in reqs])
    tpot = np.array([(r.t_done - r.t_first) / max(1, len(r.output) - 1) for r in reqs])
    e2e = np.array([r.t_done - r.arrival for r in reqs])
    # inter-token latency: every gap between consecutive tokens of the same request. Its tail
    # shows "stalls", e.g. a decode step that had to wait for someone else's long prefill.
    itl = np.concatenate([np.diff(r.token_times) for r in reqs if len(r.token_times) > 1])
    bs = np.array(sched.stats["batch_sizes"])
    used_b = np.array(sched.stats["kv_used_blocks"]) * BLOCK
    used_t = np.array(sched.stats["kv_used_tokens"])
    pct = lambda a, q: float(np.percentile(a, q))
    return {
        "requests": len(reqs), "output_tokens": out_tokens, "wall_s": wall,
        "throughput_tok_s": out_tokens / wall,
        "ttft_p50": pct(ttft, 50), "ttft_p99": pct(ttft, 99),
        "tpot_p50_ms": pct(tpot, 50) * 1e3, "tpot_p99_ms": pct(tpot, 99) * 1e3,
        "e2e_p50": pct(e2e, 50), "e2e_p99": pct(e2e, 99),
        "itl_p50_ms": pct(itl, 50) * 1e3, "itl_p99_ms": pct(itl, 99) * 1e3, "itl_max_ms": float(itl.max()) * 1e3,
        "mean_batch": float(bs.mean()), "max_batch": int(bs.max()),
        "kv_utilization": float(used_t.sum() / max(1, used_b.sum())),
        "preemptions": sum(r.preemptions for r in reqs),
        "prefix_hit_rate": sched.prefix_cache.hit_rate if sched.prefix_cache is not None else None,
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="models/SmolLM2-1.7B-Instruct.f32.llmq")
    ap.add_argument("--policy", default="continuous", choices=["static", "continuous"])
    ap.add_argument("--alloc", default="paged", choices=["paged", "reserve"])
    ap.add_argument("--n", type=int, default=48)
    ap.add_argument("--rate", type=float, default=4.0, help="requests/second (0 = all at once)")
    ap.add_argument("--max-new", type=int, default=512)
    ap.add_argument("--blocks", type=int, default=256, help="KV pool size in 16-token blocks")
    ap.add_argument("--max-batch", type=int, default=64)
    ap.add_argument("--watermark", type=float, default=0.0, help="paged: fraction of blocks kept free at admission")
    ap.add_argument("--prefill-chunk", type=int, default=0)
    ap.add_argument("--prefix-cache", action="store_true")
    ap.add_argument("--shared-prefix", type=int, default=0, help="tokens of system prompt shared by all requests")
    ap.add_argument("--prompt-len", default="32,256", help="min,max prompt tokens (excluding shared prefix)")
    ap.add_argument("--label", default=None)
    args = ap.parse_args()

    model = Llama.from_dir(args.model)
    pool = KVPool(model.cfg, args.blocks)
    alloc = PagedAllocator(args.blocks, args.watermark) if args.alloc == "paged" else ReservingAllocator(args.blocks)
    prefix_cache = None
    if args.prefix_cache:
        from engine.prefix_cache import PrefixCache
        prefix_cache = PrefixCache(alloc)
    sched = Scheduler(model, pool, alloc, max_batch=args.max_batch, policy=args.policy,
                      prefill_chunk=args.prefill_chunk or None, prefix_cache=prefix_cache)
    reqs = make_workload(args.n, args.rate, 0, args.max_new, shared_prefix=args.shared_prefix,
                         prompt_range=tuple(map(int, args.prompt_len.split(","))))

    label = args.label or f"{args.policy}-{args.alloc}"
    print(f"{label}: {Path(args.model).name}, {args.n} requests @ {args.rate}/s, KV pool {args.blocks} blocks "
          f"= {args.blocks * BLOCK} tokens ({pool.nbytes / 1e9:.2f} GB)")
    wall = run(sched, reqs)
    s = summarize(reqs, sched, wall)
    s["label"], s["args"] = label, vars(args)
    print(json.dumps({k: (round(v, 3) if isinstance(v, float) else v) for k, v in s.items() if k != "args"}, indent=1))
    out = Path(__file__).parent / "results" / f"serve-{label}.json"
    out.write_text(json.dumps(s, indent=2))


if __name__ == "__main__":
    main()
