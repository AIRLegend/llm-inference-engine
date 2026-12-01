"""How much does quantization hurt? Perplexity on WikiText-2 (test split).

    .venv/bin/python -m bench.perplexity --model models/SmolLM2-135M-Instruct --fmts numpy,bf16,q8_0,q4_0

Perplexity = exp(mean negative log-likelihood of each next token). Lower is better, and
"how many tokens is the model choosing between, on average". We also report how often each
format's top-1 prediction agrees with the fp32 reference, and the mean KL divergence from
the fp32 distribution, the same two quality stats llama.cpp's llama-perplexity prints.

Text is split into non-overlapping windows of --ctx tokens (default 512, the first --windows
of them), each scored with one prefill pass. Only the second half of each window is scored,
so every scored token has at least ctx/2 tokens of context (llama.cpp does the same).
"""

import argparse
import json
import time
from pathlib import Path

import numpy as np

from engine.model import Llama
from engine.tokenizer import Tokenizer

DATA = Path(__file__).resolve().parent.parent / "data" / "wikitext2-test.txt"


def ensure_data():
    """Download WikiText-2 (raw, test split) from the Hugging Face Hub on first use."""
    if DATA.exists():
        return
    import pyarrow.parquet as pq
    from huggingface_hub import hf_hub_download
    p = hf_hub_download("Salesforce/wikitext", "wikitext-2-raw-v1/test-00000-of-00001.parquet",
                        repo_type="dataset", local_dir=DATA.parent / "hf")
    DATA.write_text("".join(pq.read_table(p).column("text").to_pylist()))


def log_softmax(z: np.ndarray) -> np.ndarray:
    z = z.astype(np.float64)
    z = z - z.max(-1, keepdims=True)
    return z - np.log(np.exp(z).sum(-1, keepdims=True))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="models/SmolLM2-135M-Instruct")
    ap.add_argument("--fmts", default="numpy,bf16,q8_0,q4_0")
    ap.add_argument("--ctx", type=int, default=512)
    ap.add_argument("--windows", type=int, default=20)
    args = ap.parse_args()

    ensure_data()
    ids = Tokenizer(args.model).encode(DATA.read_text())
    windows = [ids[i * args.ctx:(i + 1) * args.ctx] for i in range(args.windows)]
    half = args.ctx // 2
    print(f"{args.model}: {args.windows} windows x {args.ctx} tokens, scoring {args.windows * (args.ctx - half - 1)} tokens\n")

    ref_logp = None
    results = {}
    print("| format | weight MB | perplexity | Δ vs ref | top-1 agree | mean KL |\n|---|---:|---:|---:|---:|---:|")
    for fmt in args.fmts.split(","):
        model = Llama.from_dir(args.model, fmt=fmt)
        t0 = time.perf_counter()
        nll, logps = [], []
        for w in windows:
            lp = log_softmax(model.forward(w, last_only=False))[half:-1]     # predictions for tokens half+1..end
            targets = np.array(w[half + 1:])
            nll.append(-lp[np.arange(len(targets)), targets])
            logps.append(lp.astype(np.float32))
        ppl = float(np.exp(np.concatenate(nll).mean()))
        logp = np.concatenate(logps)
        if ref_logp is None:
            ref_logp, ref_ppl = logp, ppl
        agree = float((logp.argmax(-1) == ref_logp.argmax(-1)).mean())
        kl = float((np.exp(ref_logp) * (ref_logp - logp)).sum(-1).mean())
        results[fmt] = {"ppl": ppl, "top1_agree": agree, "kl": kl, "weight_mb": model.n_bytes / 1e6,
                        "eval_s": time.perf_counter() - t0}
        print(f"| {fmt} | {model.n_bytes/1e6:.0f} | {ppl:.3f} | {100*(ppl/ref_ppl-1):+.2f} % | {100*agree:.1f} % | {kl:.4f} |", flush=True)
        del model

    out = Path(__file__).parent / "results" / f"perplexity-{Path(args.model).name}.json"
    out.write_text(json.dumps(results, indent=2))


if __name__ == "__main__":
    main()
