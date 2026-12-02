"""Phase 4b: FlashAttention, written in NumPy so every step is visible.

Standard attention materializes the full score matrix:

    S = Q K^T / sqrt(d)      [H, T, T]   <- for T = 4096, 32 heads: 2.1 GB in fp32
    P = softmax(S)           [H, T, T]   <- another one
    O = P V                  [H, T, d]

FlashAttention (Dao et al., 2022) never builds S. It walks over K/V in tiles and keeps,
for every query row, three running quantities:

    m   the largest score seen so far
    l   sum of exp(score - m) so far
    O   sum of exp(score - m) * v so far   (un-normalized output)

When a new tile raises the maximum from m to m', everything accumulated so far was computed
relative to the old m, so it is rescaled by exp(m - m'). At the end O / l is the exact
softmax-weighted sum. Not an approximation: the same math, reassociated.

On a GPU the point is that tiles live in fast on-chip SRAM, so HBM traffic drops from
O(T^2) to O(T^2 d^2 / SRAM). In NumPy the measurable win is memory: peak scratch is
O(tile^2) instead of O(T^2). The decode-time kernel in kernels.c (paged_attention) uses the
same online softmax with one query and one block of keys at a time.
"""

import math

import numpy as np


def naive_attention(q, k, v, causal=True):
    """q: [G, Tq, d], k/v: [G, Tk, d] (G = any batch of heads). Queries are the LAST Tq
    positions of the Tk-long sequence (so prefill continuation works)."""
    Tq, Tk = q.shape[-2], k.shape[-2]
    s = q @ k.swapaxes(-1, -2) / math.sqrt(q.shape[-1])
    if causal:
        s = s + np.triu(np.full((Tq, Tk), -np.inf, np.float32), k=Tk - Tq + 1)
    s = s - s.max(-1, keepdims=True)
    p = np.exp(s)
    return (p / p.sum(-1, keepdims=True)) @ v


def flash_attention(q, k, v, causal=True, block_q=128, block_k=128):
    G, Tq, d = q.shape
    Tk = k.shape[1]
    offset = Tk - Tq                                   # absolute position of query 0
    scale = 1.0 / math.sqrt(d)
    out = np.empty_like(q)
    for qs in range(0, Tq, block_q):
        qe = min(qs + block_q, Tq)
        qi = q[:, qs:qe] * scale                       # [G, Bq, d]
        m = np.full((G, qe - qs, 1), -np.inf, np.float32)
        l = np.zeros((G, qe - qs, 1), np.float32)
        acc = np.zeros((G, qe - qs, d), np.float32)
        # causal: keys after the last query in this tile are never needed -> skip those tiles
        k_end = min(Tk, offset + qe) if causal else Tk
        for ks in range(0, k_end, block_k):
            ke = min(ks + block_k, k_end)
            s = qi @ k[:, ks:ke].swapaxes(-1, -2)      # [G, Bq, Bk], the only "big" temporary
            if causal and ke > offset + qs:            # tile crosses the diagonal: mask it
                qpos = np.arange(offset + qs, offset + qe)[:, None]
                kpos = np.arange(ks, ke)[None, :]
                s = np.where(kpos > qpos, -np.inf, s)
            m_new = np.maximum(m, s.max(-1, keepdims=True))
            corr = np.exp(m - m_new)                   # rescale the old partial sums
            p = np.exp(s - m_new)
            l = l * corr + p.sum(-1, keepdims=True)
            acc = acc * corr + p @ v[:, ks:ke]
            m = m_new
        out[:, qs:qe] = acc / l
    return out
