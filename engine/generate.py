"""The generation loop, plus a small CLI.

    python -m engine.generate "What is the capital of France?"
"""

import argparse
import sys
import time
from dataclasses import dataclass, field

from .model import Llama
from .sampler import sample
from .tokenizer import Tokenizer

DEFAULT_MODEL = "models/SmolLM2-135M-Instruct"


@dataclass
class GenStats:
    prompt_tokens: int = 0
    new_tokens: int = 0
    ttft_s: float = 0.0                       # time to first token (= prefill time)
    step_times_s: list[float] = field(default_factory=list)  # one per generated token after the first

    @property
    def decode_tok_s(self) -> float:
        return len(self.step_times_s) / sum(self.step_times_s) if self.step_times_s else 0.0


def generate(model: Llama, prompt_ids: list[int], max_new_tokens: int, eos_id: int | None = None,
             temperature: float = 0.0, top_k: int = 0, top_p: float = 1.0, stats: GenStats | None = None,
             use_cache: bool = True):
    """Yield new token ids one at a time.

    With the KV cache (step 1):
      prefill: run the whole prompt once, filling the cache  -> first token
      decode:  run ONLY the newest token each step            -> next token
    Without it (step 0): every step re-runs the full sequence.
    """
    ids = list(prompt_ids)
    cache = model.new_cache(len(ids) + max_new_tokens) if use_cache else None
    if stats is not None:
        stats.prompt_tokens = len(ids)
    feed = ids
    for step in range(max_new_tokens):
        t0 = time.perf_counter()
        logits = model.forward(feed, cache) if use_cache else model.forward(ids)
        tok = sample(logits, temperature, top_k, top_p)
        dt = time.perf_counter() - t0
        if stats is not None:
            if step == 0:
                stats.ttft_s = dt
            else:
                stats.step_times_s.append(dt)
            stats.new_tokens += 1
        if tok == eos_id:
            return
        ids.append(tok)
        feed = [tok]
        yield tok


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("prompt")
    ap.add_argument("--model", default=DEFAULT_MODEL)
    ap.add_argument("--max-new-tokens", type=int, default=64)
    ap.add_argument("--temperature", type=float, default=0.0)
    ap.add_argument("--top-p", type=float, default=1.0)
    ap.add_argument("--raw", action="store_true", help="don't wrap the prompt in the chat template")
    ap.add_argument("--fmt", default="numpy", help="numpy | f32 | bf16 | q8_0 | q4_0")
    ap.add_argument("--metal", action="store_true", help="decode on the GPU (needs a .llmq model)")
    ap.add_argument("--no-cache", action="store_true", help="step 0 behaviour: recompute everything for every token")
    args = ap.parse_args()

    tok = Tokenizer(args.model)
    model = Llama.from_dir(args.model, fmt=args.fmt)
    if args.metal:
        model.use_metal(max_len=4096)
    ids = tok.encode(args.prompt) if args.raw else tok.chat_prompt(args.prompt)

    stats = GenStats()
    out: list[int] = []
    printed = ""
    for t in generate(model, ids, args.max_new_tokens, tok.eos_id, args.temperature, top_p=args.top_p, stats=stats,
                      use_cache=not args.no_cache):
        out.append(t)
        text = tok.decode(out)          # decode the whole thing so multi-byte characters render correctly
        sys.stdout.write(text[len(printed):]); sys.stdout.flush()
        printed = text
    print(f"\n\n[{stats.prompt_tokens} prompt tokens, {stats.new_tokens} new | "
          f"TTFT {stats.ttft_s*1000:.0f} ms | decode {stats.decode_tok_s:.1f} tok/s]", file=sys.stderr)


if __name__ == "__main__":
    main()
