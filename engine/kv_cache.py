"""Step 1: the KV cache.

In attention, token t's output depends on q_t and on the keys/values of tokens 0..t.
Keys and values of past tokens never change (causal model: the past can't see the future),
so recomputing them every step is pure waste. We compute each token's k and v once and keep them.

Layout: one contiguous buffer per (layer, k|v), preallocated for `max_len` tokens:

    k[layer] : [K, max_len, Hd]     K = kv heads, Hd = head_dim

Head-major, so `k[layer][:, :length]` is one contiguous run of memory per head, which is
exactly what the attention matmul reads.

Memory cost per token = layers x 2 (k and v) x K x Hd x bytes
SmolLM2-135M, fp32: 30 x 2 x 3 x 64 x 4 = 46 KB/token. At its full 8192 context that's 377 MB,
on top of 538 MB of weights. With 9 KV heads (no GQA) it would be 3x that.

Preallocating max_len for every request is the "contiguous" strategy, and it wastes memory
when requests end early. Step 7 replaces it with PagedAttention (engine/paged.py).
"""

import numpy as np

from .config import LlamaConfig


class KVCache:
    def __init__(self, cfg: LlamaConfig, max_len: int, dtype=np.float32):
        shape = (cfg.num_hidden_layers, cfg.num_key_value_heads, max_len, cfg.head_dim)
        self.k = np.zeros(shape, dtype=dtype)
        self.v = np.zeros(shape, dtype=dtype)
        self.max_len = max_len
        self.length = 0  # number of positions filled

    def write(self, layer: int, start: int, k: np.ndarray, v: np.ndarray):
        """k, v: [K, T, Hd] for positions start..start+T-1."""
        T = k.shape[1]
        if start + T > self.max_len:
            raise ValueError(f"KV cache full ({self.max_len} tokens)")
        self.k[layer, :, start:start + T] = k
        self.v[layer, :, start:start + T] = v

    def read(self, layer: int, end: int):
        return self.k[layer, :, :end], self.v[layer, :, :end]

    @property
    def nbytes(self) -> int:
        return self.k.nbytes + self.v.nbytes

    def bytes_used(self) -> int:
        return self.nbytes * self.length // self.max_len
