"""Speculative decoding: tok/s vs the target alone, for several k.

    .venv/bin/python -m bench.spec_bench --target models/SmolLM2-1.7B-Instruct.f32.llmq
"""

import argparse
import json
import time
from pathlib import Path

from engine.generate import generate
from engine.model import Llama
from engine.speculative import SpecStats, speculative_generate
from engine.tokenizer import Tokenizer

PROMPTS = ["Explain why the sky is blue.", "Write a short story about a robot learning to paint.",
           "List the steps to make a cup of tea.", "What are the benefits of regular exercise?"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--target", required=True)
    ap.add_argument("--draft", default="models/SmolLM2-135M-Instruct.f32.llmq")
    ap.add_argument("--draft-metal", action="store_true")
    ap.add_argument("--ks", default="1,2,3,4,6")
    ap.add_argument("--tokens", type=int, default=128)
    args = ap.parse_args()

    tok = Tokenizer("models/SmolLM2-135M-Instruct")
    target = Llama.from_dir(args.target)
    draft = Llama.from_dir(args.draft)
    if args.draft_metal:
        draft.use_metal(max_len=2048)
    prompts = [tok.chat_prompt(p) for p in PROMPTS]

    def timed(fn):
        n, t = 0, 0.0
        for p in prompts:
            t0 = time.perf_counter(); n += len(list(fn(p))); t += time.perf_counter() - t0
        return n / t

    for p in prompts[:1]:
        list(generate(target, p, 8, eos_id=None))          # warm-up
    base = timed(lambda p: generate(target, p, args.tokens, eos_id=None))
    name = f"{Path(args.target).name} <- {Path(args.draft).name}{' (GPU)' if args.draft_metal else ''}"
    print(f"{name}\n\n| k | tok/s | speed-up | acceptance | tokens / round | draft % of time |\n|---:|---:|---:|---:|---:|---:|")
    print(f"| target alone | {base:.1f} | 1.00× | | | |")
    rows = [{"k": 0, "tok_s": base}]
    for k in map(int, args.ks.split(",")):
        st = SpecStats()
        tps = timed(lambda p: speculative_generate(target, draft, p, args.tokens, k=k, stats=st))
        per_round = 1 + st.accepted / st.rounds
        draft_frac = st.draft_s / (st.draft_s + st.verify_s)
        rows.append({"k": k, "tok_s": tps, "acceptance": st.acceptance, "tokens_per_round": per_round, "draft_frac": draft_frac})
        print(f"| {k} | {tps:.1f} | {tps/base:.2f}× | {st.acceptance:.0%} | {per_round:.2f} | {draft_frac:.0%} |", flush=True)
    out = Path(__file__).parent / "results" / f"spec-{Path(args.target).stem}-{'gpu' if args.draft_metal else 'cpu'}draft.json"
    out.write_text(json.dumps(rows, indent=2))


if __name__ == "__main__":
    main()
