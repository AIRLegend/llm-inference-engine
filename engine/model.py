"""Llama forward pass in plain NumPy (Phase 0: no KV cache).

Shapes use these letters:
    T = sequence length, D = hidden_size, H = query heads, K = key/value heads,
    Hd = head_dim, F = intermediate_size, V = vocab_size

One transformer block:

    x ──► RMSNorm ──► Attention ──► (+) ──► RMSNorm ──► SwiGLU MLP ──► (+) ──► next block
    └──────────────────────────────┘ └────────────────────────────────┘
              residual                           residual

Phase 0 recomputes attention over the *whole* sequence for every new token. That is
correct but wasteful; Phase 1 (KV cache) fixes it.
"""

import math
from pathlib import Path

import numpy as np

from .config import LlamaConfig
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

    def attention(self, x: np.ndarray, layer: int, cos, sin) -> np.ndarray:
        c, p = self.cfg, f"model.layers.{layer}.self_attn."
        T, H, K, Hd = x.shape[0], c.num_attention_heads, c.num_key_value_heads, c.head_dim

        # Linear projections. HF stores weights as [out, in], so y = x @ W.T
        q = (x @ self.w[p + "q_proj.weight"].T).reshape(T, H, Hd)
        k = (x @ self.w[p + "k_proj.weight"].T).reshape(T, K, Hd)
        v = (x @ self.w[p + "v_proj.weight"].T).reshape(T, K, Hd)

        q, k = apply_rope(q, cos, sin), apply_rope(k, cos, sin)

        # Grouped-query attention: each K/V head is shared by H/K query heads.
        # SmolLM2-135M has 9 query heads and 3 KV heads -> each KV head serves 3 queries.
        # This shrinks the KV cache 3x, which matters a lot from Phase 1 on.
        k = np.repeat(k, H // K, axis=1)
        v = np.repeat(v, H // K, axis=1)

        q, k, v = q.transpose(1, 0, 2), k.transpose(1, 0, 2), v.transpose(1, 0, 2)  # [H, T, Hd]
        # math.sqrt, NOT np.sqrt: np.sqrt(64) is a float64 *NumPy scalar*, and under NumPy 2's
        # promotion rules (NEP 50) float32_array / np.float64 -> float64. That silently made
        # the whole residual stream float64 and every matmul ~10x slower (see docs/00).
        scores = (q @ k.transpose(0, 2, 1)) / math.sqrt(Hd)                          # [H, T, T]

        # Causal mask: token t may only look at tokens <= t.
        mask = np.triu(np.full((T, T), -np.inf, dtype=np.float32), k=1)
        probs = softmax(scores + mask, axis=-1)

        out = (probs @ v).transpose(1, 0, 2).reshape(T, H * Hd)                      # [T, D]
        return out @ self.w[p + "o_proj.weight"].T

    def mlp(self, x: np.ndarray, layer: int) -> np.ndarray:
        # SwiGLU: down( silu(gate(x)) * up(x) )
        p = f"model.layers.{layer}.mlp."
        gate = x @ self.w[p + "gate_proj.weight"].T                                  # [T, F]
        up = x @ self.w[p + "up_proj.weight"].T                                      # [T, F]
        return (silu(gate) * up) @ self.w[p + "down_proj.weight"].T                  # [T, D]

    # ----------------------------------------------------------------- forward

    def forward(self, tokens: list[int] | np.ndarray, last_only: bool = True) -> np.ndarray:
        """Return logits: [V] for the last position if last_only, else [T, V]."""
        c = self.cfg
        tokens = np.asarray(tokens)
        x = self.embed[tokens]                                                       # [T, D]
        cos, sin = rope_tables(np.arange(len(tokens)), c.head_dim, c.rope_theta)

        for i in range(c.num_hidden_layers):
            p = f"model.layers.{i}."
            x = x + self.attention(rms_norm(x, self.w[p + "input_layernorm.weight"], c.rms_norm_eps), i, cos, sin)
            x = x + self.mlp(rms_norm(x, self.w[p + "post_attention_layernorm.weight"], c.rms_norm_eps), i)

        assert x.dtype == self.embed.dtype, f"residual stream drifted to {x.dtype}"
        x = rms_norm(x, self.w["model.norm.weight"], c.rms_norm_eps)
        if last_only:
            x = x[-1]
        return x @ self.lm_head.T
