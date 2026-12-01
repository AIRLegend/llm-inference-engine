"""Turn logits into the next token id."""

import numpy as np


def sample(logits: np.ndarray, temperature: float = 0.0, top_k: int = 0, top_p: float = 1.0,
           rng: np.random.Generator | None = None) -> int:
    """temperature == 0 means greedy (argmax), which is deterministic and what tests use.

    Otherwise:
      1. divide logits by temperature (<1 sharpens the distribution, >1 flattens it)
      2. top_k: keep only the k most likely tokens
      3. top_p (nucleus): keep the smallest set of tokens whose probabilities sum to >= p
      4. sample from what is left
    """
    if temperature == 0.0:
        return int(np.argmax(logits))

    rng = rng or np.random.default_rng()
    logits = logits.astype(np.float64) / temperature

    if top_k > 0:
        kth = np.partition(logits, -top_k)[-top_k]
        logits = np.where(logits < kth, -np.inf, logits)

    probs = np.exp(logits - logits.max())
    probs /= probs.sum()

    if top_p < 1.0:
        order = np.argsort(-probs)
        cumulative = np.cumsum(probs[order])
        cutoff = np.searchsorted(cumulative, top_p) + 1   # number of tokens to keep
        keep = order[:cutoff]
        filtered = np.zeros_like(probs)
        filtered[keep] = probs[keep]
        probs = filtered / filtered.sum()

    return int(rng.choice(len(probs), p=probs))
