"""Batched decode through the paged KV pool must equal decoding each sequence alone."""

import numpy as np
import pytest

from tests.conftest import needs_small_model

pytestmark = needs_small_model

from engine.generate import DEFAULT_MODEL
from engine.model import Llama
from engine.paged import BLOCK, KVPool, PagedAllocator, ReservingAllocator, SeqCache


@pytest.fixture(scope="module")
def model():
    return Llama.from_dir(DEFAULT_MODEL, fmt="f32")


@pytest.mark.parametrize("Alloc", [PagedAllocator, ReservingAllocator], ids=["paged", "reserve"])
def test_batched_paged_decode_matches_single(model, Alloc):
    prompts = [list(range(100, 100 + n)) for n in (5, 23, 40, 17)]   # crosses block boundaries
    pool, alloc = KVPool(model.cfg, 64), Alloc(64)
    seqs, refs, nxt = [], [], []
    for p in prompts:
        s = SeqCache(pool, alloc)
        assert alloc.admit(s, len(p) + 20)
        logits = model.forward(p, s)                     # prefill through the block table
        c = model.new_cache(len(p) + 20)
        ref = model.forward(p, c)
        assert np.abs(logits - ref).max() < 1e-4
        seqs.append(s); refs.append(c); nxt.append(int(ref.argmax()))
    for _ in range(12):
        out = model.decode_batch(nxt, seqs, pool)
        ref = np.stack([model.forward([t], c) for t, c in zip(nxt, refs)])
        assert np.abs(out - ref).max() < 1e-3
        nxt = [int(r.argmax()) for r in ref]


def test_paged_allocates_on_demand_and_frees():
    alloc = PagedAllocator(10)
    class S: blocks, length, pending = [], 0, []
    s = S()
    alloc.ensure(s, 1);         assert len(s.blocks) == 1
    alloc.ensure(s, BLOCK);     assert len(s.blocks) == 1
    alloc.ensure(s, BLOCK + 1); assert len(s.blocks) == 2
    alloc.release(s);           assert alloc.n_free == 10
