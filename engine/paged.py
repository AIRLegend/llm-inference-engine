"""Phase 3: a block-based KV cache shared by many sequences (vLLM's PagedAttention).

The pool holds ALL sequences' keys and values, cut into fixed-size blocks:

    k_pool, v_pool : [layers, num_blocks, kv_heads, BLOCK, head_dim]

Each sequence owns a *block table*, a list of physical block ids. Token p of a sequence
lives in block_table[p // BLOCK] at slot p % BLOCK. The attention kernel follows that
indirection (kernels.c: paged_attention), so a sequence's blocks can be anywhere.

Two allocation policies over the same pool, to measure what paging buys:

  ReservingAllocator  the pre-vLLM way. On admission, reserve one CONTIGUOUS run of blocks
                      big enough for prompt + max_new_tokens, because the final length is
                      unknown. Wasted: everything the request never uses ("internal
                      fragmentation") plus holes between runs ("external fragmentation").
  PagedAllocator      vLLM's way. Allocate one block when the sequence needs it, from a free
                      list; any free block will do. Waste is < 1 block per sequence.
"""

import ctypes

import numpy as np

from .config import LlamaConfig
from .kernels import lib

BLOCK = 16

lib.paged_attention.argtypes = [ctypes.c_void_p] * 6 + [ctypes.c_int] * 6
lib.paged_kv_write.argtypes = [ctypes.c_void_p] * 7 + [ctypes.c_int] * 4


class KVPool:
    def __init__(self, cfg: LlamaConfig, num_blocks: int):
        shape = (cfg.num_hidden_layers, num_blocks, cfg.num_key_value_heads, BLOCK, cfg.head_dim)
        self.k = np.zeros(shape, np.float32)
        self.v = np.zeros(shape, np.float32)
        self.num_blocks = num_blocks
        self.bytes_per_block = self.k[:, 0].nbytes * 2

    @property
    def nbytes(self) -> int:
        return self.k.nbytes + self.v.nbytes


class OutOfBlocks(Exception):
    pass


class PagedAllocator:
    """Blocks are handed out one at a time from a free list. Each block has a reference count
    so that several sequences can share one (prefix caching, Phase 3c). When a block's count
    drops to 0 it either returns to the free list or, if the prefix cache knows its contents,
    becomes *evictable*: still cached, reused by a future request with the same prefix, or
    recycled (least recently used first) when the free list runs dry."""
    name = "paged"

    def __init__(self, num_blocks: int, watermark: float = 0.0):
        self.free = list(range(num_blocks - 1, -1, -1))   # a stack of free block ids
        self.ref = np.zeros(num_blocks, np.int32)
        # Admission keeps this fraction of the pool free as headroom for the sequences that
        # are already running and will keep growing. 0 = admit whenever the prompt fits
        # (maximally optimistic: risks preemption storms); higher = fewer, safer admissions.
        self.watermark_blocks = int(watermark * num_blocks)
        self.prefix_cache = None                          # set by PrefixCache

    def admit(self, seq, max_total_tokens: int) -> bool:
        """Paged admission only needs room for the uncached prompt (+1 for the first new token)."""
        need = -(-(seq.length + len(seq.pending) + 1) // BLOCK) - len(seq.blocks)
        return need + self.watermark_blocks <= self.n_free

    def _take(self) -> int:
        if self.free:
            return self.free.pop()
        if self.prefix_cache is not None:
            b = self.prefix_cache.evict_one()
            if b is not None:
                return b
        raise OutOfBlocks

    def ensure(self, seq, n_tokens: int):
        """Make sure seq has blocks for n_tokens positions, allocating on demand."""
        while len(seq.blocks) * BLOCK < n_tokens:
            b = self._take()
            self.ref[b] = 1
            seq.blocks.append(b)

    def share(self, b: int):
        self.ref[b] += 1

    def release(self, seq):
        for b in reversed(seq.blocks):
            self.ref[b] -= 1
            if self.ref[b] == 0:
                if self.prefix_cache is not None and self.prefix_cache.holds(b):
                    self.prefix_cache.make_evictable(b)
                else:
                    self.free.append(b)
        seq.blocks = []

    @property
    def n_free(self) -> int:
        return len(self.free) + (self.prefix_cache.n_evictable if self.prefix_cache is not None else 0)


class ReservingAllocator:
    """First-fit contiguous ranges, sized for the request's maximum possible length."""
    name = "reserve"

    def __init__(self, num_blocks: int):
        self.used = np.zeros(num_blocks, bool)

    def _find_run(self, n: int) -> int:
        run = 0
        for i, u in enumerate(self.used):
            run = 0 if u else run + 1
            if run == n:
                return i - n + 1
        return -1

    def admit(self, seq, max_total_tokens: int) -> bool:
        n = -(-max_total_tokens // BLOCK)
        start = self._find_run(n)
        if start < 0:
            return False
        self.used[start:start + n] = True
        seq.blocks = list(range(start, start + n))     # reserved up front, for the worst case
        return True

    def ensure(self, seq, n_tokens: int):
        if len(seq.blocks) * BLOCK < n_tokens:
            raise OutOfBlocks                          # can't happen if max_total_tokens was honest

    def release(self, seq):
        self.used[seq.blocks] = False
        seq.blocks = []

    @property
    def n_free(self) -> int:
        return int((~self.used).sum())


class SeqCache:
    """One sequence's view of the pool. Implements the KVCache interface the model's
    attention uses for prefill (write / read / length), translating positions through the
    block table. Decode doesn't use this; it goes through the batched C kernels."""

    def __init__(self, pool: KVPool, allocator):
        self.pool, self.alloc = pool, allocator
        self.blocks: list[int] = []
        self.length = 0
        self.pending: list[int] = []   # tokens not yet run through the model (prompt)

    def write(self, layer: int, start: int, k: np.ndarray, v: np.ndarray):
        """k, v: [K, T, Hd] for positions start..start+T-1."""
        T = k.shape[1]
        self.alloc.ensure(self, start + T)
        p = np.arange(start, start + T)
        blk, slot = np.asarray(self.blocks)[p // BLOCK], p % BLOCK
        self.pool.k[layer, blk, :, slot] = k.transpose(1, 0, 2)      # [T, K, Hd] scatter
        self.pool.v[layer, blk, :, slot] = v.transpose(1, 0, 2)

    def read(self, layer: int, end: int):
        """Gather positions 0..end-1 into contiguous [K, end, Hd] arrays (prefill only)."""
        nb = -(-end // BLOCK)
        ids = self.blocks[:nb]
        k = self.pool.k[layer, ids]                    # [nb, K, BLOCK, Hd]
        v = self.pool.v[layer, ids]
        K, Hd = k.shape[1], k.shape[3]
        k = k.transpose(1, 0, 2, 3).reshape(K, nb * BLOCK, Hd)[:, :end]
        v = v.transpose(1, 0, 2, 3).reshape(K, nb * BLOCK, Hd)[:, :end]
        return k, v


class DecodeBatch:
    """Per-step metadata shared by all layers: block tables, positions, lengths."""

    def __init__(self, seqs: list[SeqCache]):
        for s in seqs:
            s.alloc.ensure(s, s.length + 1)            # room for the token we're about to add
        self.max_blocks = max(len(s.blocks) for s in seqs)
        self.tables = np.zeros((len(seqs), self.max_blocks), np.int32)
        for i, s in enumerate(seqs):
            self.tables[i, :len(s.blocks)] = s.blocks
        self.pos = np.array([s.length for s in seqs], np.int32)
        self.lens = self.pos + 1


def batched_decode_attention(pool: KVPool, meta: DecodeBatch, layer: int, q, k, v):
    """q: [B, H, Hd], k/v: [B, K, Hd]: one new (RoPE'd) token per sequence. Writes k/v into
    each sequence's next slot, then attends over each sequence's whole cache."""
    B, H, Hd = q.shape
    K = k.shape[1]
    q, k, v = (np.ascontiguousarray(a, np.float32) for a in (q, k, v))
    kp, vp = pool.k[layer], pool.v[layer]
    lib.paged_kv_write(k.ctypes.data, v.ctypes.data, kp.ctypes.data, vp.ctypes.data, meta.tables.ctypes.data,
                       meta.pos.ctypes.data, B, K, Hd, BLOCK, meta.max_blocks)
    out = np.empty((B, H, Hd), np.float32)
    lib.paged_attention(q.ctypes.data, kp.ctypes.data, vp.ctypes.data, meta.tables.ctypes.data,
                        meta.lens.ctypes.data, out.ctypes.data, B, H, K, Hd, BLOCK, meta.max_blocks)
    return out
