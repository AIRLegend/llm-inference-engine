"""Steps 9-10: FlashAttention must equal naive attention; speculative decoding must produce
exactly the target model's greedy output."""

from pathlib import Path

import numpy as np
import pytest

from engine.flash import flash_attention, naive_attention
from engine.generate import generate
from engine.model import Llama
from engine.speculative import SpecStats, speculative_generate
from tests.conftest import needs_small_model

rng = np.random.default_rng(0)


@pytest.mark.parametrize("Tq,Tk", [(1, 1), (7, 7), (300, 300), (50, 333), (1, 257)])
@pytest.mark.parametrize("causal", [True, False])
def test_flash_equals_naive(Tq, Tk, causal):
    q = rng.standard_normal((4, Tq, 64)).astype(np.float32)
    k = rng.standard_normal((4, Tk, 64)).astype(np.float32)
    v = rng.standard_normal((4, Tk, 64)).astype(np.float32)
    a = naive_attention(q, k, v, causal)
    b = flash_attention(q, k, v, causal, block_q=64, block_k=48)   # odd tile sizes on purpose
    assert np.abs(a - b).max() < 1e-5


SMALL, BIG = "models/SmolLM2-135M-Instruct", "models/SmolLM2-1.7B-Instruct"


@needs_small_model
@pytest.mark.skipif(not Path(BIG).exists(), reason="needs SmolLM2-1.7B-Instruct (optional)")
@pytest.mark.parametrize("k", [1, 3, 5])
def test_speculative_equals_target_greedy(k):
    from engine.tokenizer import Tokenizer
    # f32 target: with q8 the target's own decode (T=1) and verify (T=k+1) passes round
    # activations to int8 slightly differently, which flips near-ties (gap 0.04 at token 16).
    target = Llama.from_dir(BIG + ".f32.llmq" if Path(BIG + ".f32.llmq").exists() else BIG, fmt="f32")
    draft = Llama.from_dir(SMALL, fmt="f32")
    prompt = Tokenizer(SMALL).chat_prompt("Explain why the sky is blue.")
    ref = list(generate(target, prompt, 40, eos_id=None))
    stats = SpecStats()
    out = list(speculative_generate(target, draft, prompt, 40, k=k, stats=stats))
    assert out == ref
    assert stats.rounds > 0


@needs_small_model
@pytest.mark.parametrize("fmt", ["numpy", "f32"])
def test_model_prefill_with_flash_matches(fmt, monkeypatch):
    """Long prefills (>= FLASH_THRESHOLD) go through flash_attention; logits must not change.
    Also covers a chunked continuation (queries start after cached keys)."""
    import engine.model as M
    m = Llama.from_dir(SMALL, fmt=fmt)
    ids = rng.integers(100, 40000, 600).tolist()
    monkeypatch.setattr(M, "FLASH_THRESHOLD", 10**9)
    ref = m.forward(ids, m.new_cache(600), last_only=False)
    monkeypatch.setattr(M, "FLASH_THRESHOLD", 256)
    c = m.new_cache(600)
    a = m.forward(ids[:300], c, last_only=False)          # flash, from position 0
    b = m.forward(ids[300:], c, last_only=False)          # flash, continuing after 300 cached tokens
    assert np.abs(np.concatenate([a, b]) - ref).max() < 1e-3
