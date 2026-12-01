"""Our engine must agree with Hugging Face transformers. This is the safety net for every
optimization that follows: if a change breaks these tests, it broke the model.

    .venv/bin/pytest -q tests
"""

import numpy as np
import pytest
import torch
from transformers import AutoModelForCausalLM

from engine.generate import DEFAULT_MODEL, generate
from engine.model import Llama
from engine.tokenizer import Tokenizer

PROMPTS = [
    "What is the capital of France?",
    "Write a haiku about memory bandwidth.",
    "Explain what a transformer is in one sentence.",
]


@pytest.fixture(scope="module")
def ours():
    return Llama.from_dir(DEFAULT_MODEL)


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


@pytest.mark.parametrize("prompt", PROMPTS)
def test_greedy_generation_matches(ours, hf, tok, prompt):
    ids = tok.chat_prompt(prompt)
    mine = list(generate(ours, ids, max_new_tokens=24, eos_id=tok.eos_id))
    with torch.no_grad():
        out = hf.generate(torch.tensor([ids]), max_new_tokens=24, do_sample=False, eos_token_id=tok.eos_id)
    ref = [t for t in out[0, len(ids):].tolist() if t != tok.eos_id]
    assert mine == ref, f"\nours: {tok.decode(mine)!r}\nhf:   {tok.decode(ref)!r}"
