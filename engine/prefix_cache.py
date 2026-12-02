"""Phase 3c: automatic prefix caching (vLLM's "APC").

Many requests share a prefix: a long system prompt, few-shot examples, a document being
asked several questions, the history of a multi-turn chat. Their KV entries for that
prefix are identical (keys/values depend only on the tokens up to that position), so
compute them once and share the blocks.

A FULL block is identified by a hash of its tokens chained with its parent's hash:

    h_0 = hash((None,  tokens[0:16]))
    h_i = hash((h_i-1, tokens[16i:16i+16]))

Chaining matters: the same 16 tokens at a different position, or after a different prefix,
have different keys/values (RoPE and attention see the whole past), so they must get a
different hash.

    attach(seq)     before admission: find the longest run of cached leading blocks,
                    share them (refcount++), skip their prefill
    register(seq)   after prefill progress: publish newly completed full prompt blocks
    eviction        unreferenced cached blocks stay valid ("evictable") until the allocator
                    needs space; then the least recently used one is recycled
"""

from collections import OrderedDict

from .paged import BLOCK, PagedAllocator


class PrefixCache:
    def __init__(self, alloc: PagedAllocator):
        assert isinstance(alloc, PagedAllocator), "prefix caching needs the paged allocator"
        self.alloc = alloc
        alloc.prefix_cache = self
        self.by_hash: dict[int, int] = {}          # block hash -> physical block
        self.hash_of: dict[int, int] = {}          # physical block -> its hash
        self.evictable: OrderedDict[int, None] = OrderedDict()   # ref == 0 but still cached, LRU order
        self.hits = self.queries = 0               # in blocks

    @staticmethod
    def _hashes(tokens: list[int]) -> list[int]:
        out, h = [], None
        for i in range(len(tokens) // BLOCK):
            h = hash((h, tuple(tokens[i * BLOCK:(i + 1) * BLOCK])))
            out.append(h)
        return out

    # -- allocator hooks
    def holds(self, b: int) -> bool:
        return b in self.hash_of

    def make_evictable(self, b: int):
        self.evictable[b] = None

    @property
    def n_evictable(self) -> int:
        return len(self.evictable)

    def evict_one(self) -> int | None:
        if not self.evictable:
            return None
        b, _ = self.evictable.popitem(last=False)          # least recently used
        del self.by_hash[self.hash_of.pop(b)]
        return b

    # -- scheduler hooks
    def attach(self, seq):
        """seq.pending holds the full prompt. Reuse cached leading blocks."""
        tokens = seq.pending
        hashes = self._hashes(tokens[:-1])                  # always leave >= 1 token to compute (we need its logits)
        self.queries += len(hashes)
        for h in hashes:
            b = self.by_hash.get(h)
            if b is None:
                break
            if self.alloc.ref[b] == 0:
                self.evictable.pop(b, None)                 # back in use
            self.alloc.share(b)
            seq.blocks.append(b)
            self.hits += 1
        n = len(seq.blocks) * BLOCK
        seq.length, seq.pending = n, tokens[n:]

    def detach(self, seq):
        """Undo attach() when admission fails (the scheduler then discards `seq`)."""
        self.alloc.release(seq)

    def register(self, seq, prompt: list[int]):
        """Publish the prompt's full blocks that are now computed."""
        n_full = min(seq.length, len(prompt)) // BLOCK
        for i, h in enumerate(self._hashes(prompt[:n_full * BLOCK])):
            b = seq.blocks[i]
            if h not in self.by_hash and b not in self.hash_of:
                self.by_hash[h] = b
                self.hash_of[b] = h

    @property
    def hit_rate(self) -> float:
        return self.hits / self.queries if self.queries else 0.0
