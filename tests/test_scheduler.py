"""Batching must not change WHAT is generated, only how fast: under every policy and
allocator, including preemption with recompute, each request's greedy output must equal
generating that request alone."""

import pytest

from tests.conftest import needs_small_model

pytestmark = needs_small_model

from engine.generate import DEFAULT_MODEL, generate
from engine.model import Llama
from engine.paged import KVPool, PagedAllocator, ReservingAllocator
from engine.scheduler import Request, Scheduler

PROMPTS = ["What is the capital of France?", "Name three colors.", "Write a haiku about the sea.",
           "What is 2 + 2?", "Explain gravity in one sentence.", "List two animals."]


@pytest.fixture(scope="module")
def setup():
    from engine.tokenizer import Tokenizer
    m, tok = Llama.from_dir(DEFAULT_MODEL, fmt="f32"), Tokenizer(DEFAULT_MODEL)
    prompts = [tok.chat_prompt(p) for p in PROMPTS]
    expected = [list(generate(m, p, 12, eos_id=None)) for p in prompts]
    return m, prompts, expected


@pytest.mark.parametrize("policy,Alloc,blocks,chunk,prefix", [
    ("static", ReservingAllocator, 64, None, False),
    ("continuous", ReservingAllocator, 64, None, False),
    ("continuous", PagedAllocator, 64, None, False),
    ("continuous", PagedAllocator, 9, None, False),     # tight pool: forces preemption + recompute
    ("continuous", PagedAllocator, 64, 7, False),       # chunked prefill, odd chunk size
    ("continuous", PagedAllocator, 64, None, True),     # prefix caching (prompts share the system prompt)
    ("continuous", PagedAllocator, 9, 7, True),         # everything at once
], ids=["static-reserve", "cont-reserve", "cont-paged", "cont-paged-preempt", "chunked", "prefix", "all"])
def test_scheduler_outputs_match_unbatched(setup, policy, Alloc, blocks, chunk, prefix):
    from engine.prefix_cache import PrefixCache
    m, prompts, expected = setup
    pool, alloc = KVPool(m.cfg, blocks), Alloc(blocks)
    pc = PrefixCache(alloc) if prefix else None
    sched = Scheduler(m, pool, alloc, max_batch=4, policy=policy, prefill_chunk=chunk, prefix_cache=pc)
    reqs = [Request(id=i, prompt=p, max_new_tokens=12) for i, p in enumerate(prompts)]
    for r in reqs:
        sched.add(r)
    while len(sched.finished) < len(reqs):
        sched.step()
    for r, exp in zip(reqs, expected):
        assert r.output == exp, f"request {r.id} (preempted {r.preemptions}x)"
    if blocks == 9:
        assert sum(r.preemptions for r in reqs) > 0, "the tight pool was supposed to force preemption"
    if prefix:
        assert pc.hits > 0, "requests share a system prompt; some blocks should have been reused"
