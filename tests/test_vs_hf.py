"""Our engine must agree with Hugging Face transformers. This is the safety net for every
optimization that follows: if a change breaks these tests, it broke the model.

    .venv/bin/pytest -q tests
"""

import numpy as np
import pytest

from tests.conftest import needs_small_model

pytestmark = needs_small_model
torch = pytest.importorskip("torch")                   # test-only dependencies (requirements-dev.txt)
transformers = pytest.importorskip("transformers")
AutoModelForCausalLM = transformers.AutoModelForCausalLM

from engine.generate import DEFAULT_MODEL, generate
from engine.model import Llama
from engine.tokenizer import Tokenizer

PROMPTS = [
    "What is the capital of France?",
    "Write a haiku about memory bandwidth.",
    "Explain what a transformer is in one sentence.",
]


# Formats that are lossless w.r.t. the bf16 checkpoint, so they must match HF exactly.
# (q8_0 / q4_0 are lossy; their quality is measured by bench/perplexity.py instead.)
EXACT_FORMATS = ["numpy", "f32", "bf16"]


@pytest.fixture(scope="module", params=EXACT_FORMATS)
def ours(request):
    return Llama.from_dir(DEFAULT_MODEL, fmt=request.param)


@pytest.fixture(scope="module")
def hf():
    # float32 so the comparison is apples to apples (the checkpoint is bf16; we upcast to fp32 too)
    return AutoModelForCausalLM.from_pretrained(DEFAULT_MODEL, dtype=torch.float32).eval()


@pytest.fixture(scope="module")
def tok():
    return Tokenizer(DEFAULT_MODEL)


@pytest.mark.parametrize("prompt", PROMPTS)
def test_logits_match(ours, hf, tok, prompt):
    ids = tok.chat_prompt(prompt)
    mine = ours.forward(ids, last_only=False)
    with torch.no_grad():
        ref = hf(torch.tensor([ids])).logits[0].numpy()
    err = np.abs(mine - ref).max()
    print(f"max |Δlogit| = {err:.2e}")
    assert err < 1e-3
    assert (mine.argmax(-1) == ref.argmax(-1)).all()


@pytest.mark.parametrize("use_cache", [False, True], ids=["nocache", "kvcache"])
@pytest.mark.parametrize("prompt", PROMPTS)
def test_greedy_generation_matches(ours, hf, tok, prompt, use_cache):
    ids = tok.chat_prompt(prompt)
    mine = list(generate(ours, ids, max_new_tokens=24, eos_id=tok.eos_id, use_cache=use_cache))
    with torch.no_grad():
        out = hf.generate(torch.tensor([ids]), max_new_tokens=24, do_sample=False, eos_token_id=tok.eos_id)
    ref = [t for t in out[0, len(ids):].tolist() if t != tok.eos_id]
    assert mine == ref, f"\nours: {tok.decode(mine)!r}\nhf:   {tok.decode(ref)!r}"


def test_kv_cache_incremental_equals_full(ours, tok):
    """Prefill part of the prompt, then feed the rest in chunks of different sizes
    (including single tokens): the logits at every position must equal one full pass."""
    ids = tok.chat_prompt(PROMPTS[0])
    full = ours.forward(ids, last_only=False)
    cache = ours.new_cache(len(ids))
    pieces, pos = [], 0
    for size in [10, 1, 5, 1, 1, len(ids)]:
        chunk = ids[pos:pos + size]
        if not chunk:
            break
        pieces.append(ours.forward(chunk, cache, last_only=False))
        pos += len(chunk)
    inc = np.concatenate(pieces)
    assert inc.shape == full.shape
    assert np.abs(inc - full).max() < 1e-3
