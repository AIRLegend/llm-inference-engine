"""How does one decode step's cost grow with batch size B? (static batching)

    .venv/bin/python -m bench.batch_bench --model models/SmolLM2-1.7B-Instruct.q4_0.llmq

All B sequences have the same context length (--ctx), so this isolates the cost of the
step itself: weights are read once per step regardless of B, attention scales with B.
"""

import argparse
import json
import time
from pathlib import Path

import numpy as np

from engine.model import Llama
from engine.paged import BLOCK, KVPool, PagedAllocator, SeqCache


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--batches", default="1,2,4,8,16,32,64")
    ap.add_argument("--ctx", type=int, default=128)
    ap.add_argument("--steps", type=int, default=5)
    args = ap.parse_args()

    m = Llama.from_dir(args.model)
    Bs = list(map(int, args.batches.split(",")))
    blocks_per_seq = -(-(args.ctx + args.steps + 2) // BLOCK)
    pool = KVPool(m.cfg, blocks_per_seq * max(Bs))
    rng = np.random.default_rng(0)
    rows = []
    print(f"{Path(args.model).name}, context {args.ctx}\n")
    print("| batch | ms / step | tok/s (total) | tok/s per sequence | vs B=1 throughput |\n|---:|---:|---:|---:|---:|")
    for B in Bs:
        alloc = PagedAllocator(pool.num_blocks)
        seqs = []
        for _ in range(B):
            s = SeqCache(pool, alloc)
            alloc.ensure(s, args.ctx)
            s.length = args.ctx            # pretend the prompt is already cached (contents don't matter for timing)
            seqs.append(s)
        toks = rng.integers(0, m.cfg.vocab_size, B).tolist()
        m.decode_batch(toks, seqs, m_pool := pool)     # warm-up
        times = []
        for _ in range(args.steps):
            for s in seqs: s.length = args.ctx
            t0 = time.perf_counter(); m.decode_batch(toks, seqs, pool); times.append(time.perf_counter() - t0)
        dt = float(np.median(times))
        rows.append({"B": B, "ms": dt * 1e3, "tok_s": B / dt})
        print(f"| {B} | {dt*1e3:.1f} | {B/dt:.0f} | {1/dt:.1f} | {B/dt/rows[0]['tok_s']:.1f}× |", flush=True)
    out = Path(__file__).parent / "results" / f"batch-{Path(args.model).name}-ctx{args.ctx}.json"
    out.write_text(json.dumps(rows, indent=2))


if __name__ == "__main__":
    main()
