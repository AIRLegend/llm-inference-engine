"""Phase 2d: single-token decode on the Apple GPU via Metal.

Division of labour (the same one llama.cpp makes on a Mac when layers are offloaded):
  * prefill (many tokens)  -> CPU path (Accelerate sgemm), writes the KV cache
  * decode (one token)     -> GPU: the whole 30-layer step is ONE command buffer

Zero copies anywhere:
  * weights: the .llmq file is mmap'd at a page-aligned address, and Metal wraps that
    memory directly (newBufferWithBytesNoCopy)
  * KV cache + activations: allocated as Metal "shared" buffers; NumPy views the same bytes,
    so the CPU prefill writes the cache that the GPU decode then reads

Usage:  model = Llama.from_dir("models/X.q4_0.llmq"); model.use_metal(max_len=4096)
"""

import ctypes
import struct
from pathlib import Path

import numpy as np

from .kernels import KDIR
from .kv_cache import KVCache

_lib = None
FMT_CODE = {"f32": 0, "bf16": 1, "q8_0": 2, "q4_0": 3}
OP_RMSNORM, OP_GEMV, OP_ROPE, OP_KV_STORE, OP_ATTN, OP_SILU_MUL, OP_ADD = range(1, 8)
PAGE = 16384


def lib():
    global _lib
    if _lib is None:
        import subprocess
        subprocess.run(["make", "-s", "-C", str(KDIR), "libmetal.dylib"], check=True)
        _lib = ctypes.CDLL(str(KDIR / "libmetal.dylib"))
        _lib.mtl_init.argtypes = [ctypes.c_char_p]
        _lib.mtl_wrap.argtypes = [ctypes.c_void_p, ctypes.c_size_t]
        _lib.mtl_alloc.argtypes = [ctypes.c_size_t, ctypes.POINTER(ctypes.c_void_p)]
        _lib.mtl_run.argtypes = [ctypes.c_void_p, ctypes.c_int, ctypes.c_int]
        _lib.mtl_run.restype = ctypes.c_double
        _lib.mtl_device_name.restype = ctypes.c_char_p
        src = (KDIR / "metal" / "kernels.metal").read_bytes()
        rc = _lib.mtl_init(src)
        if rc != 0:
            raise RuntimeError(f"Metal init failed ({rc})")
    return _lib


def _ref(buf: int, off: int) -> int:
    return (buf << 40) | off


def _f32bits(f: float) -> int:
    return struct.unpack("<i", struct.pack("<f", f))[0]


class SharedArena:
    """One Metal shared buffer carved into NumPy arrays (CPU and GPU see the same bytes)."""

    def __init__(self, sizes: dict[str, int]):
        self.offsets, total = {}, 0
        for name, n in sizes.items():
            self.offsets[name] = total
            total += -(-n * 4 // 256) * 256              # float32 count -> bytes, 256-aligned
        ptr = ctypes.c_void_p()
        self.buf = lib().mtl_alloc(total, ctypes.byref(ptr))
        raw = (ctypes.c_char * total).from_address(ptr.value)
        self.arrays = {name: np.frombuffer(raw, np.float32, n, self.offsets[name]) for name, n in sizes.items()}

    def ref(self, name: str, extra_bytes: int = 0) -> int:
        return _ref(self.buf, self.offsets[name] + extra_bytes)


class MetalDecoder:
    def __init__(self, model, max_len: int):
        c = self.cfg = model.cfg
        if not hasattr(model, "_mmap"):
            raise ValueError("Metal decode needs a model loaded from a .llmq file (page-aligned mmap)")
        L = lib()
        self.device = L.mtl_device_name().decode()
        H, K, Hd, D, F, V = (c.num_attention_heads, c.num_key_value_heads, c.head_dim, c.hidden_size,
                             c.intermediate_size, c.vocab_size)
        self.max_len = max_len

        # ---- weights: wrap the whole mmap'd file as one GPU buffer, no copy
        _, mm = model._mmap
        base = np.frombuffer(mm, np.uint8).ctypes.data
        assert base % PAGE == 0 and len(mm) % PAGE == 0
        wbuf = L.mtl_wrap(base, len(mm))
        if wbuf < 0:
            raise RuntimeError("newBufferWithBytesNoCopy failed")
        wref = lambda a: _ref(wbuf, a.ctypes.data - base)

        # ---- activations + KV cache, shared with NumPy
        n_layers = c.num_hidden_layers
        kv_size = n_layers * K * max_len * Hd
        self.arena = SharedArena({
            "x": D, "xn": D, "qkv": (H + 2 * K) * Hd, "att": H * Hd, "tmp": D,
            "gu": 2 * F, "h": F, "logits": V, "scores": H * max_len, "k": kv_size, "v": kv_size,
        })
        A = self.arena
        self.cache = KVCache.__new__(KVCache)
        self.cache.k = A.arrays["k"].reshape(n_layers, K, max_len, Hd)
        self.cache.v = A.arrays["v"].reshape(n_layers, K, max_len, Hd)
        self.cache.max_len, self.cache.length = max_len, 0

        # ---- the decode graph: built once, replayed for every token
        ops = []

        def op(*fields):
            ops.append(list(fields) + [0] * (16 - len(fields)))

        def gemv(lin, x, y):
            op(OP_GEMV, FMT_CODE[lin.fmt], wref(lin.wq), x, y, lin.rows, lin.cols)

        eps = _f32bits(c.rms_norm_eps)
        layer_kv = K * max_len * Hd * 4                  # bytes per layer in the cache
        for i, Lw in enumerate(model.layers):
            op(OP_RMSNORM, A.ref("x"), wref(Lw["ln1"]), A.ref("xn"), D, eps)
            gemv(Lw["qkv"], A.ref("xn"), A.ref("qkv"))
            op(OP_ROPE, A.ref("qkv"), H + K, Hd, _f32bits(c.rope_theta))        # q and k heads are contiguous
            op(OP_KV_STORE, A.ref("qkv"), A.ref("k", i * layer_kv), A.ref("v", i * layer_kv), H, K, Hd, max_len)
            op(OP_ATTN, A.ref("qkv"), A.ref("k", i * layer_kv), A.ref("v", i * layer_kv), A.ref("att"),
               A.ref("scores"), H, K, Hd, max_len)
            gemv(Lw["o"], A.ref("att"), A.ref("tmp"))
            op(OP_ADD, A.ref("x"), A.ref("tmp"), D)
            op(OP_RMSNORM, A.ref("x"), wref(Lw["ln2"]), A.ref("xn"), D, eps)
            gemv(Lw["gate_up"], A.ref("xn"), A.ref("gu"))
            op(OP_SILU_MUL, A.ref("gu"), A.ref("h"), F)
            gemv(Lw["down"], A.ref("h"), A.ref("tmp"))
            op(OP_ADD, A.ref("x"), A.ref("tmp"), D)
        op(OP_RMSNORM, A.ref("x"), wref(model.final_norm), A.ref("xn"), D, eps)
        gemv(model.lm_head, A.ref("xn"), A.ref("logits"))
        self.ops = np.array(ops, dtype=np.int64)
        self.n_ops = len(ops)
        self.last_gpu_us = 0.0

    def step(self, x: np.ndarray, pos: int) -> np.ndarray:
        """x: embedding of the token at position `pos` -> logits [V]."""
        self.arena.arrays["x"][:] = x
        self.last_gpu_us = lib().mtl_run(self.ops.ctypes.data, self.n_ops, pos)
        return self.arena.arrays["logits"].copy()
