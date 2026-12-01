"""Weight formats and their NumPy reference (de)quantizers.

These run once at load time, so clarity beats speed. The C kernels read the exact same
byte layout (see kernels/kernels.c), and tests check that dequantize(quantize(W)) is
close to W, and that the C dot products agree with these.

    format   bytes/weight   layout per block of 32 weights
    f32      4
    bf16     2              (top 16 bits of the f32)
    q8_0     1.0625         fp16 scale d, 32 x int8 q          w = d * q
    q4_0     0.5625         fp16 scale d, 16 bytes of nibbles  w = d * (q - 8)
"""

import numpy as np

QK = 32
BLOCK_Q8_0 = np.dtype([("d", "<f2"), ("qs", "i1", QK)])          # 34 bytes, packed
BLOCK_Q4_0 = np.dtype([("d", "<f2"), ("qs", "u1", QK // 2)])     # 18 bytes, packed
assert BLOCK_Q8_0.itemsize == 34 and BLOCK_Q4_0.itemsize == 18

FORMATS = ("f32", "bf16", "q8_0", "q4_0")


def to_bf16(w: np.ndarray) -> np.ndarray:
    """Round-to-nearest-even f32 -> bf16 bits (uint16)."""
    u = w.astype(np.float32).view(np.uint32)
    rounding = 0x7FFF + ((u >> 16) & 1)
    return ((u + rounding) >> 16).astype(np.uint16)


def from_bf16(b: np.ndarray) -> np.ndarray:
    return (b.astype(np.uint32) << 16).view(np.float32)


def quantize_q8_0(w: np.ndarray) -> np.ndarray:
    """w: [rows, cols] f32 -> [rows, cols/32] blocks."""
    rows, cols = w.shape
    x = w.reshape(rows, cols // QK, QK).astype(np.float32)
    d = np.abs(x).max(axis=-1) / 127.0
    inv = np.divide(1.0, d, out=np.zeros_like(d), where=d > 0)
    out = np.empty((rows, cols // QK), BLOCK_Q8_0)
    out["d"] = d
    out["qs"] = np.round(x * inv[..., None]).astype(np.int8)
    return out


def dequantize_q8_0(b: np.ndarray) -> np.ndarray:
    return (b["d"].astype(np.float32)[..., None] * b["qs"]).reshape(b.shape[0], -1)


def quantize_q4_0(w: np.ndarray) -> np.ndarray:
    """Same idea as llama.cpp: the scale maps the largest-magnitude value to -8, so the
    4-bit range [-8, 7] is used asymmetrically in the direction that matters most."""
    rows, cols = w.shape
    x = w.reshape(rows, cols // QK, QK).astype(np.float32)
    idx = np.abs(x).argmax(axis=-1)
    signed_max = np.take_along_axis(x, idx[..., None], axis=-1)[..., 0]
    d = signed_max / -8.0
    inv = np.divide(1.0, d, out=np.zeros_like(d), where=d != 0)
    q = np.clip(np.round(x * inv[..., None]) + 8, 0, 15).astype(np.uint8)
    out = np.empty((rows, cols // QK), BLOCK_Q4_0)
    out["d"] = d
    out["qs"] = q[..., :16] | (q[..., 16:] << 4)
    return out


def dequantize_q4_0(b: np.ndarray) -> np.ndarray:
    lo = (b["qs"] & 0x0F).astype(np.int8) - 8
    hi = (b["qs"] >> 4).astype(np.int8) - 8
    q = np.concatenate([lo, hi], axis=-1)
    return (b["d"].astype(np.float32)[..., None] * q).reshape(b.shape[0], -1)


def quantize(w: np.ndarray, fmt: str) -> np.ndarray:
    return {"f32": lambda a: np.ascontiguousarray(a, np.float32), "bf16": to_bf16,
            "q8_0": quantize_q8_0, "q4_0": quantize_q4_0}[fmt](w)


def dequantize(q: np.ndarray, fmt: str) -> np.ndarray:
    return {"f32": lambda a: a, "bf16": from_bf16, "q8_0": dequantize_q8_0, "q4_0": dequantize_q4_0}[fmt](q)
