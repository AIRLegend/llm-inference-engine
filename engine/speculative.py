"""Phase 4a: speculative decoding (Leviathan et al. 2023; Chen et al. 2023).

Decode is memory-bound: verifying k tokens in ONE forward pass of the big model costs
about the same weight traffic as generating one. So:

    1. a small, fast DRAFT model guesses k tokens, one at a time (cheap)
    2. the big TARGET model scores all k guesses in one pass (T = k+1 tokens)
    3. keep the longest prefix of guesses the target agrees with, plus one token from the
       target itself (a correction, or a bonus token if all k were accepted)

With greedy decoding, "agrees" means the target's argmax equals the draft's token, and the
output is IDENTICAL to greedy decoding with the target alone. (For sampling, there's a
rejection-sampling rule that preserves the target's distribution exactly.)

Each round yields between 1 and k+1 tokens. If the draft's per-token acceptance rate is
a, the expected yield is (1 - a^(k+1)) / (1 - a).

Rolling back is trivial with our KV caches: rejected positions are just "forgotten" by
setting cache.length back; the stale entries get overwritten later.

Draft and target must share a tokenizer. SmolLM2-135M and -1.7B do.
"""

import time
from dataclasses import dataclass, field

import numpy as np


@dataclass
class SpecStats:
    rounds: int = 0
    proposed: int = 0
    accepted: int = 0
    draft_s: float = 0.0
    verify_s: float = 0.0
    accepted_per_round: list[int] = field(default_factory=list)

    @property
    def acceptance(self) -> float:
        return self.accepted / self.proposed if self.proposed else 0.0


def speculative_generate(target, draft, prompt: list[int], max_new_tokens: int, k: int = 4,
                         eos_id: int | None = None, stats: SpecStats | None = None):
    """Greedy speculative decoding. Yields tokens; output == greedy decoding with `target`."""
    stats = stats if stats is not None else SpecStats()
    tc = target.new_cache(len(prompt) + max_new_tokens + k + 1)
    dc = draft.new_cache(len(prompt) + max_new_tokens + k + 1)

    # prefill both models; the target's prediction after the prompt is the first token
    t_logits = target.forward(prompt, tc)
    draft.forward(prompt, dc)
    nxt = int(np.argmax(t_logits))
    produced = 0

    while produced < max_new_tokens:
        if nxt == eos_id:
            return
        yield nxt
        produced += 1
        if produced >= max_new_tokens:
            return

        # 1. draft k tokens, starting from the token we just emitted
        t0 = time.perf_counter()
        base = tc.length                               # both caches hold everything before `nxt`
        guesses, tok = [], nxt
        for _ in range(k):
            tok = int(np.argmax(draft.forward([tok], dc)))
            guesses.append(tok)
        t1 = time.perf_counter()

        # 2. verify: target sees [nxt, g1..gk] in one pass -> k+1 next-token predictions
        logits = target.forward([nxt] + guesses, tc, last_only=False)
        preds = logits.argmax(-1)
        t2 = time.perf_counter()

        # 3. accept the agreeing prefix
        n_ok = 0
        while n_ok < k and guesses[n_ok] == preds[n_ok]:
            n_ok += 1
        stats.rounds += 1; stats.proposed += k; stats.accepted += n_ok
        stats.accepted_per_round.append(n_ok)
        stats.draft_s += t1 - t0; stats.verify_s += t2 - t1

        for g in guesses[:n_ok]:
            if g == eos_id:
                return
            yield g
            produced += 1
            if produced >= max_new_tokens:
                return
        nxt = int(preds[n_ok])                         # target's own token (correction or bonus)

        # 4. roll back both caches to just before `nxt`
        tc.length = base + 1 + n_ok
        dc.length = min(dc.length, base + 1 + n_ok)
        if dc.length < base + 1 + n_ok:                # draft never saw its last accepted guess
            draft.forward(guesses[n_ok - 1:n_ok], dc)
