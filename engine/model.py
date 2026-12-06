"""Llama forward pass in plain NumPy (see DOC.md for the steps).

Shapes use these letters:
    T = sequence length, D = hidden_size, H = query heads, K = key/value heads,
    Hd = head_dim, F = intermediate_size, V = vocab_size

One transformer block:

    x ──► RMSNorm ──► Attention ──► (+) ──► RMSNorm ──► SwiGLU MLP ──► (+) ──► next block
    └──────────────────────────────┘ └────────────────────────────────┘
              residual                           residual

Step 0 recomputed attention over the *whole* sequence for every new token.
Step 1 adds a KV cache: pass `cache=` and only the new tokens.
"""

import math
from pathlib import Path

import numpy as np

from .config import LlamaConfig
from . import quant
from .kernels import CLinear, NumpyLinear, init_threads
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
    with np.errstate(over="ignore"):          # exp(-x) -> inf for very negative x gives x/inf = -0: correct
        return x / (1.0 + np.exp(-x))


FLASH_THRESHOLD = 256   # prefill chunks at least this long use engine/flash.py


def make_linear(w: np.ndarray, fmt: str):
    """fmt "numpy": fp32 + Accelerate (steps 0-1). Otherwise our C kernels with weights
    stored as f32 / bf16 / q8_0 / q4_0 (steps 2-3)."""
    if fmt == "numpy":
        return NumpyLinear(np.ascontiguousarray(w, np.float32))
    return CLinear(quant.quantize(w, fmt), fmt, *w.shape)


class Llama:
    def __init__(self, config: LlamaConfig, weights: dict[str, np.ndarray], fmt: str = "numpy",
                 lm_head_fmt: str | None = None):
        c = self.cfg = config
        self.fmt = fmt
        self.n_params = sum(a.size for a in weights.values())
        if fmt != "numpy":
            init_threads()

        # Embedding lookup touches one row per token, so its size doesn't affect speed.
        # Keep it in bf16 (lossless: the checkpoint IS bf16) unless we're in plain fp32 mode.
        embed = weights["model.embed_tokens.weight"]                              # [V, D]
        self.embed = embed if fmt in ("numpy", "f32") else quant.to_bf16(embed)

        # Fusion: q/k/v all multiply the same input, so stack them into one [(H+2K)*Hd, D]
        # matrix -> one kernel call instead of three. Same for the MLP's gate and up.
        # (vLLM calls these QKVParallelLinear and MergedColumnParallelLinear.)
        self.layers = []
        for i in range(c.num_hidden_layers):
            p = f"model.layers.{i}."
            g = lambda n: weights[p + n + ".weight"]
            self.layers.append({
                "ln1": g("input_layernorm"),
                "qkv": make_linear(np.concatenate([g("self_attn.q_proj"), g("self_attn.k_proj"), g("self_attn.v_proj")]), fmt),
                "o": make_linear(g("self_attn.o_proj"), fmt),
                "ln2": g("post_attention_layernorm"),
                "gate_up": make_linear(np.concatenate([g("mlp.gate_proj"), g("mlp.up_proj")]), fmt),
                "down": make_linear(g("mlp.down_proj"), fmt),
            })
        self.final_norm = weights["model.norm.weight"]

        # Tied embeddings: the output projection reuses the embedding matrix. It's the
        # single largest matrix in small models, and its errors land directly on the
        # logits, so like llama.cpp we keep it at 8 bits when the rest is 4-bit.
        if lm_head_fmt is None:
            lm_head_fmt = "q8_0" if fmt == "q4_0" else fmt
        lm = embed if c.tie_word_embeddings else weights["lm_head.weight"]
        self.lm_head = make_linear(lm, lm_head_fmt)

    @classmethod
    def from_dir(cls, model_dir: str | Path, fmt: str = "numpy", **kw) -> "Llama":
        if str(model_dir).endswith(".llmq"):          # pre-quantized, mmap'd file (step 4)
            from . import llmq
            return llmq.load(model_dir)
        cfg = LlamaConfig.from_dir(model_dir)
        return cls(cfg, load_safetensors(Path(model_dir) / "model.safetensors"), fmt, **kw)

    @property
    def n_bytes(self) -> int:
        """Bytes of weights read to decode one token (everything except the embedding table)."""
        lin = sum(L[k].nbytes for L in self.layers for k in ("qkv", "o", "gate_up", "down"))
        norms = sum(L[k].nbytes for L in self.layers for k in ("ln1", "ln2")) + self.final_norm.nbytes
        return lin + norms + self.lm_head.nbytes

    def embed_tokens(self, tokens: np.ndarray) -> np.ndarray:
        rows = self.embed[tokens]
        return quant.from_bf16(rows) if rows.dtype == np.uint16 else rows

    # ------------------------------------------------------------------ blocks

    def attention(self, x: np.ndarray, layer: int, cos, sin, cache: KVCache | None, start: int) -> np.ndarray:
        """x: [T, D] hidden states for positions start..start+T-1."""
        c, L = self.cfg, self.layers[layer]
        T, H, K, Hd = x.shape[0], c.num_attention_heads, c.num_key_value_heads, c.head_dim
        G = H // K  # query heads per kv head

        # One fused projection, then split. (HF stores weights as [out, in]: y = x @ W.T)
        qkv = L["qkv"](x)
        q = qkv[:, : H * Hd].reshape(T, H, Hd)
        k = qkv[:, H * Hd : (H + K) * Hd].reshape(T, K, Hd)
        v = qkv[:, (H + K) * Hd :].reshape(T, K, Hd)

        q, k = apply_rope(q, cos, sin), apply_rope(k, cos, sin)
        k, v = k.transpose(1, 0, 2), v.transpose(1, 0, 2)                            # [K, T, Hd]

        # Step 1: append this step's k/v to the cache, then attend over everything so far.
        if cache is not None:
            cache.write(layer, start, k, v)
            k, v = cache.read(layer, start + T)                                      # [K, S, Hd]
        S = k.shape[1]  # total positions attended to

        # Grouped-query attention: each K/V head is shared by G = H/K query heads.
        # SmolLM2-135M: 9 query heads, 3 kv heads -> G = 3. Instead of np.repeat-ing k/v
        # (which would COPY the whole cache G times every step), we view the queries as
        # [K, G, T, Hd] and let broadcasting pair each group with its kv head.
        q = q.transpose(1, 0, 2).reshape(K, G, T, Hd)

        # Long prefills: FlashAttention (step 10) never builds the [T, S] score matrix.
        if T >= FLASH_THRESHOLD:
            from .flash import flash_attention
            qf = q.reshape(H, T, Hd)                                 # [K, G, T, Hd] -> [H, T, Hd]
            kf, vf = np.repeat(k, G, axis=0), np.repeat(v, G, axis=0)  # GQA: one copy per prefill
            out = flash_attention(qf, kf, vf, causal=True)
            return L["o"](out.transpose(1, 0, 2).reshape(T, H * Hd))

        # math.sqrt, NOT np.sqrt: np.sqrt(64) is a float64 *NumPy scalar*, and under NumPy 2's
        # promotion rules (NEP 50) float32_array / np.float64 -> float64. That silently made
        # the whole residual stream float64 and the engine 5.4x slower (see DOC.md, step 0).
        scores = (q @ k.transpose(0, 2, 1)[:, None]) / math.sqrt(Hd)                 # [K, G, T, S]

        # Causal mask: query i sits at absolute position start+i and may see keys 0..start+i.
        # A single decode step (T == 1) sees everything, so no mask is needed.
        if T > 1:
            scores = scores + np.triu(np.full((T, S), -np.inf, dtype=np.float32), k=start + 1)
        probs = softmax(scores, axis=-1)

        out = (probs @ v[:, None])                                                   # [K, G, T, Hd]
        out = out.reshape(H, T, Hd).transpose(1, 0, 2).reshape(T, H * Hd)            # [T, D]
        return L["o"](out)

    def mlp(self, x: np.ndarray, layer: int) -> np.ndarray:
        # SwiGLU: down( silu(gate(x)) * up(x) )
        L, F = self.layers[layer], self.cfg.intermediate_size
        gate_up = L["gate_up"](x)                                                    # [T, 2F]
        gate, up = gate_up[:, :F], gate_up[:, F:]
        return L["down"](silu(gate) * up)                                            # [T, D]

    # ----------------------------------------------------------------- forward

    def forward(self, tokens, cache: KVCache | None = None, last_only: bool = True) -> np.ndarray:
        """Run `tokens` through the model and return logits ([V] if last_only, else [T, V]).

        Without a cache, `tokens` is the whole sequence (step 0 behaviour).
        With a cache, `tokens` are only the NEW tokens; they're placed after cache.length.
        """
        c = self.cfg
        tokens = np.asarray(tokens)
        start = cache.length if cache is not None else 0
        gpu = getattr(self, "gpu", None)
        if gpu is not None and cache is gpu.cache and len(tokens) == 1 and last_only:
            logits = gpu.step(self.embed_tokens(tokens)[0], start)
            cache.length += 1
            return logits
        x = self.embed_tokens(tokens)                                                # [T, D]
        cos, sin = rope_tables(np.arange(start, start + len(tokens)), c.head_dim, c.rope_theta)

        for i, L in enumerate(self.layers):
            x = x + self.attention(rms_norm(x, L["ln1"], c.rms_norm_eps), i, cos, sin, cache, start)
            x = x + self.mlp(rms_norm(x, L["ln2"], c.rms_norm_eps), i)
        if cache is not None:
            cache.length += len(tokens)

        assert x.dtype == np.float32, f"residual stream drifted to {x.dtype}"
        x = rms_norm(x, self.final_norm, c.rms_norm_eps)
        if last_only:
            x = x[-1:]
        logits = self.lm_head(x)
        return logits[0] if last_only else logits

    def new_cache(self, max_len: int) -> KVCache:
        gpu = getattr(self, "gpu", None)
        if gpu is not None:
            # The GPU decoder owns one KV cache in shared memory (prefill on the CPU writes
            # it through NumPy, decode on the GPU reads it). Hand that out, rewound.
            if max_len > gpu.max_len:
                raise ValueError(f"use_metal(max_len={gpu.max_len}) is too small for {max_len} tokens")
            gpu.cache.length = 0
            return gpu.cache
        return KVCache(self.cfg, max_len, dtype=np.float32)

    def use_metal(self, max_len: int = 4096):
        """Step 5: run single-token decode steps on the GPU."""
        from .metal import MetalDecoder
        self.gpu = MetalDecoder(self, max_len)
        return self

    # ---------------------------------------------------------- batched decode (step 6)

    def decode_batch(self, tokens: list[int], seqs: list, pool) -> np.ndarray:
        """One decode step for B sequences at once -> logits [B, V].

        Every weight matrix is multiplied by a [B, D] block of activations: the weights are
        read from memory ONCE for all B tokens. Attention can't be shared (each sequence
        has its own history and length), so it goes through the paged attention kernel.
        """
        from .paged import DecodeBatch, batched_decode_attention
        c = self.cfg
        B, H, K, Hd = len(tokens), c.num_attention_heads, c.num_key_value_heads, c.head_dim
        meta = DecodeBatch(seqs)
        x = self.embed_tokens(np.asarray(tokens))                                     # [B, D]
        cos, sin = rope_tables(meta.pos, Hd, c.rope_theta)                           # per-sequence positions
        for i, L in enumerate(self.layers):
            qkv = L["qkv"](rms_norm(x, L["ln1"], c.rms_norm_eps))
            q = apply_rope(qkv[:, : H * Hd].reshape(B, H, Hd), cos, sin)
            k = apply_rope(qkv[:, H * Hd : (H + K) * Hd].reshape(B, K, Hd), cos, sin)
            v = qkv[:, (H + K) * Hd :].reshape(B, K, Hd)
            att = batched_decode_attention(pool, meta, i, q, k, v)
            x = x + L["o"](att.reshape(B, H * Hd))
            x = x + self.mlp(rms_norm(x, L["ln2"], c.rms_norm_eps), i)
        for s in seqs:
            s.length += 1
        return self.lm_head(rms_norm(x, self.final_norm, c.rms_norm_eps))
