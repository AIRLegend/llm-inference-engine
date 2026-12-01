"""Llama forward pass in plain NumPy (Phase 0: no KV cache).

Shapes use these letters:
    T = sequence length, D = hidden_size, H = query heads, K = key/value heads,
    Hd = head_dim, F = intermediate_size, V = vocab_size

One transformer block:

    x ──► RMSNorm ──► Attention ──► (+) ──► RMSNorm ──► SwiGLU MLP ──► (+) ──► next block
    └──────────────────────────────┘ └────────────────────────────────┘
              residual                           residual

Phase 0 recomputed attention over the *whole* sequence for every new token.
Phase 1 adds a KV cache: pass `cache=` and only the new tokens.
"""

import math
from pathlib import Path

import numpy as np

from .config import LlamaConfig
from .kv_cache import KVCache
from .loader import load_safetensors


def rms_norm(x: np.ndarray, weight: np.ndarray, eps: float) -> np.ndarray:
    # Scale each vector to unit root-mean-square, then apply a learned per-channel gain.
    # Unlike LayerNorm there is no mean subtraction and no bias.
    rms = np.sqrt(np.mean(x * x, axis=-1, keepdims=True) + eps)
    return (x / rms) * weight


def rope_tables(positions: np.ndarray, head_dim: int, theta: float):
    """cos/sin tables for rotary position embeddings, shape [T, Hd]."""
    inv_freq = 1.0 / (theta ** (np.arange(0, head_dim, 2, dtype=np.float32) / head_dim))
    freqs = np.outer(positions.astype(np.float32), inv_freq)       # [T, Hd/2]
    emb = np.concatenate([freqs, freqs], axis=-1)                    # [T, Hd]
    return np.cos(emb), np.sin(emb)


def apply_rope(x: np.ndarray, cos: np.ndarray, sin: np.ndarray) -> np.ndarray:
    """Rotate pairs of dimensions by a position-dependent angle.

    x: [T, heads, Hd]. HF Llama pairs dimension i with i + Hd/2 ("rotate_half"),
    not adjacent dimensions. Getting this pairing wrong is the #1 bug when porting Llama.
    """
    half = x.shape[-1] // 2
    rotated = np.concatenate([-x[..., half:], x[..., :half]], axis=-1)
    return x * cos[:, None, :] + rotated * sin[:, None, :]


def softmax(x: np.ndarray, axis: int = -1) -> np.ndarray:
    x = x - np.max(x, axis=axis, keepdims=True)  # subtract the max for numerical stability
    e = np.exp(x)
    return e / np.sum(e, axis=axis, keepdims=True)


def silu(x: np.ndarray) -> np.ndarray:
    return x / (1.0 + np.exp(-x))


class Llama:
    def __init__(self, config: LlamaConfig, weights: dict[str, np.ndarray]):
        self.cfg = config
        self.w = weights
        self.embed = weights["model.embed_tokens.weight"]                 # [V, D]
        # Tied embeddings: the output projection reuses the input embedding matrix.
        self.lm_head = self.embed if config.tie_word_embeddings else weights["lm_head.weight"]

    @classmethod
    def from_dir(cls, model_dir: str | Path) -> "Llama":
        cfg = LlamaConfig.from_dir(model_dir)
        return cls(cfg, load_safetensors(Path(model_dir) / "model.safetensors"))

    @property
    def n_params(self) -> int:
        return sum(a.size for a in self.w.values())

    @property
    def n_bytes(self) -> int:
        return sum(a.nbytes for a in self.w.values())

    # ------------------------------------------------------------------ blocks

    def attention(self, x: np.ndarray, layer: int, cos, sin, cache: KVCache | None, start: int) -> np.ndarray:
        """x: [T, D] hidden states for positions start..start+T-1."""
        c, p = self.cfg, f"model.layers.{layer}.self_attn."
        T, H, K, Hd = x.shape[0], c.num_attention_heads, c.num_key_value_heads, c.head_dim
        G = H // K  # query heads per kv head

        # Linear projections. HF stores weights as [out, in], so y = x @ W.T
        q = (x @ self.w[p + "q_proj.weight"].T).reshape(T, H, Hd)
        k = (x @ self.w[p + "k_proj.weight"].T).reshape(T, K, Hd)
        v = (x @ self.w[p + "v_proj.weight"].T).reshape(T, K, Hd)

        q, k = apply_rope(q, cos, sin), apply_rope(k, cos, sin)
        k, v = k.transpose(1, 0, 2), v.transpose(1, 0, 2)                            # [K, T, Hd]

        # Phase 1: append this step's k/v to the cache, then attend over everything so far.
        if cache is not None:
            cache.write(layer, start, k, v)
            k, v = cache.read(layer, start + T)                                      # [K, S, Hd]
        S = k.shape[1]  # total positions attended to

        # Grouped-query attention: each K/V head is shared by G = H/K query heads.
        # SmolLM2-135M: 9 query heads, 3 kv heads -> G = 3. Instead of np.repeat-ing k/v
        # (which would COPY the whole cache G times every step), we view the queries as
        # [K, G, T, Hd] and let broadcasting pair each group with its kv head.
        q = q.transpose(1, 0, 2).reshape(K, G, T, Hd)
        # math.sqrt, NOT np.sqrt: np.sqrt(64) is a float64 *NumPy scalar*, and under NumPy 2's
        # promotion rules (NEP 50) float32_array / np.float64 -> float64. That silently made
        # the whole residual stream float64 and every matmul ~10x slower (see docs/00).
        scores = (q @ k.transpose(0, 2, 1)[:, None]) / math.sqrt(Hd)                 # [K, G, T, S]

        # Causal mask: query i sits at absolute position start+i and may see keys 0..start+i.
        # A single decode step (T == 1) sees everything, so no mask is needed.
        if T > 1:
            scores = scores + np.triu(np.full((T, S), -np.inf, dtype=np.float32), k=start + 1)
        probs = softmax(scores, axis=-1)

        out = (probs @ v[:, None])                                                   # [K, G, T, Hd]
        out = out.reshape(H, T, Hd).transpose(1, 0, 2).reshape(T, H * Hd)            # [T, D]
        return out @ self.w[p + "o_proj.weight"].T

    def mlp(self, x: np.ndarray, layer: int) -> np.ndarray:
        # SwiGLU: down( silu(gate(x)) * up(x) )
        p = f"model.layers.{layer}.mlp."
        gate = x @ self.w[p + "gate_proj.weight"].T                                  # [T, F]
        up = x @ self.w[p + "up_proj.weight"].T                                      # [T, F]
        return (silu(gate) * up) @ self.w[p + "down_proj.weight"].T                  # [T, D]

    # ----------------------------------------------------------------- forward

    def forward(self, tokens, cache: KVCache | None = None, last_only: bool = True) -> np.ndarray:
        """Run `tokens` through the model and return logits ([V] if last_only, else [T, V]).

        Without a cache, `tokens` is the whole sequence (Phase 0 behaviour).
        With a cache, `tokens` are only the NEW tokens; they're placed after cache.length.
        """
        c = self.cfg
        tokens = np.asarray(tokens)
        start = cache.length if cache is not None else 0
        x = self.embed[tokens]                                                       # [T, D]
        cos, sin = rope_tables(np.arange(start, start + len(tokens)), c.head_dim, c.rope_theta)

        for i in range(c.num_hidden_layers):
            p = f"model.layers.{i}."
            x = x + self.attention(rms_norm(x, self.w[p + "input_layernorm.weight"], c.rms_norm_eps), i, cos, sin, cache, start)
            x = x + self.mlp(rms_norm(x, self.w[p + "post_attention_layernorm.weight"], c.rms_norm_eps), i)
        if cache is not None:
            cache.length += len(tokens)

        assert x.dtype == self.embed.dtype, f"residual stream drifted to {x.dtype}"
        x = rms_norm(x, self.w["model.norm.weight"], c.rms_norm_eps)
        if last_only:
            x = x[-1]
        return x @ self.lm_head.T

    def new_cache(self, max_len: int) -> KVCache:
        return KVCache(self.cfg, max_len, dtype=self.embed.dtype)
