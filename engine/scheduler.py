"""Phase 3: serving many requests: static vs continuous batching, over a paged KV pool.

The engine loop (one call to `step()`):

    1. admit:   move waiting requests into the running set (policy-dependent), prefill them
    2. decode:  ONE batched forward pass that advances every running request by one token
    3. retire:  finished requests leave and release their KV blocks

Policies
  static      the classic way: take a batch, run it until EVERY member is done, then take
              the next. Short requests sit idle waiting for the longest one, and newcomers
              wait for the whole batch.
  continuous  iteration-level scheduling (Orca, OSDI'22; used by vLLM, TGI, ...): admission
              and retirement happen at every step, so the batch is always as full as memory
              allows.

Memory: requests are admitted only if the allocator can give them KV blocks
(engine/paged.py). With the paged allocator a running request can run out of blocks
mid-generation. Then we *preempt* the newest request: free its blocks and put it back
at the front of the queue. When it's readmitted it re-prefills its prompt plus what it had
generated so far ("recompute" preemption, vLLM's default).
"""

import time
from collections import deque
from dataclasses import dataclass, field

import numpy as np

from .paged import KVPool, OutOfBlocks, SeqCache
from .sampler import sample


@dataclass
class Request:
    id: int
    prompt: list[int]
    max_new_tokens: int                   # what the client asked for (what a reserving server must plan for)
    stop_after: int | None = None         # simulated EOS: actually stop after this many tokens
    arrival: float = 0.0
    output: list[int] = field(default_factory=list)
    t_first: float | None = None
    t_done: float | None = None
    token_times: list[float] = field(default_factory=list)
    preemptions: int = 0
    seq: SeqCache | None = None

    @property
    def done(self) -> bool:
        limit = self.max_new_tokens if self.stop_after is None else min(self.stop_after, self.max_new_tokens)
        return len(self.output) >= limit


class Scheduler:
    def __init__(self, model, pool: KVPool, allocator, max_batch: int = 32, policy: str = "continuous",
                 prefill_chunk: int | None = None, prefix_cache=None):
        assert policy in ("static", "continuous")
        self.model, self.pool, self.alloc = model, pool, allocator
        self.max_batch, self.policy = max_batch, policy
        self.prefill_chunk = prefill_chunk      # Phase 3c: max prompt tokens processed per step
        self.prefix_cache = prefix_cache        # Phase 3c
        self.waiting: deque[Request] = deque()
        self.running: list[Request] = []
        self.finished: list[Request] = []
        self.stats = {"steps": 0, "batch_sizes": [], "kv_used_blocks": [], "kv_used_tokens": []}

    def add(self, req: Request):
        self.waiting.append(req)

    # ---------------------------------------------------------------- admission

    def _try_admit(self, req: Request) -> bool:
        seq = SeqCache(self.pool, self.alloc)
        seq.pending = req.prompt + req.output       # after a preemption, recompute everything so far
        if self.prefix_cache is not None:
            self.prefix_cache.attach(seq)          # reuse cached blocks for a shared prefix (Phase 3c)
        if not self.alloc.admit(seq, len(req.prompt) + req.max_new_tokens):
            if self.prefix_cache is not None:
                self.prefix_cache.detach(seq)
            return False
        req.seq = seq
        return True

    def _admit(self):
        if self.policy == "static" and self.running:
            return                                  # static: wait for the whole batch to finish
        while self.waiting and len(self.running) < self.max_batch:
            if not self._try_admit(self.waiting[0]):
                break                               # FCFS: don't let later requests jump the queue
            self.running.append(self.waiting.popleft())

    def _preempt(self):
        victim = self.running.pop()                 # newest first
        self.alloc.release(victim.seq)
        victim.seq = None
        victim.preemptions += 1
        self.waiting.appendleft(victim)

    # ---------------------------------------------------------------- one step

    def _emit(self, req: Request, logits: np.ndarray, now: float):
        tok = sample(logits)
        req.output.append(tok)
        req.token_times.append(now)
        if req.t_first is None:
            req.t_first = now

    def _prefill(self, now_fn) -> int:
        """Run pending prompt tokens. Returns the number of tokens processed.
        Without chunking: each newly admitted request's whole prompt, one at a time.
        With chunking (3c): at most `prefill_chunk` tokens in total this step."""
        budget = self.prefill_chunk or 1 << 30
        done = 0
        for req in self.running:
            seq = req.seq
            if not seq.pending or budget <= 0:
                continue
            take = seq.pending[:budget]
            try:
                logits = self.model.forward(take, seq)
            except OutOfBlocks:
                raise
            seq.pending = seq.pending[len(take):]
            budget -= len(take)
            done += len(take)
            if self.prefix_cache is not None:
                self.prefix_cache.register(seq, req.prompt)
            if not seq.pending:                     # prompt complete -> this forward produced a new token
                self._emit(req, logits, now_fn())
        return done

    def step(self, now_fn=time.perf_counter) -> int:
        """Advance the engine by one iteration. Returns the number of tokens produced."""
        self._admit()
        if not self.running:
            return 0
        while True:
            try:
                self._prefill(now_fn)
                ready = [r for r in self.running if not r.seq.pending and not r.done]
                if ready:
                    logits = self.model.decode_batch([r.output[-1] for r in ready], [r.seq for r in ready], self.pool)
                    now = now_fn()
                    for r, lg in zip(ready, logits):
                        self._emit(r, lg, now)
                break
            except OutOfBlocks:
                if len(self.running) == 1:
                    raise RuntimeError("a single request doesn't fit in the KV pool")
                self._preempt()

        self.stats["steps"] += 1
        self.stats["batch_sizes"].append(len(ready))
        self.stats["kv_used_blocks"].append(self.pool.num_blocks - self.alloc.n_free)
        self.stats["kv_used_tokens"].append(sum(r.seq.length for r in self.running))

        now = now_fn()
        still = []
        for r in self.running:
            if r.done:
                r.t_done = now
                self.alloc.release(r.seq)
                self.finished.append(r)
            else:
                still.append(r)
        self.running = still
        return len(ready)
