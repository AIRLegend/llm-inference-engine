"""A from-scratch safetensors reader.

The format is deliberately simple:

    [8 bytes]  little-endian u64 N = length of the JSON header
    [N bytes]  JSON: {"tensor.name": {"dtype": "BF16", "shape": [..], "data_offsets": [start, end]}, ...}
    [rest]     raw tensor bytes, back to back; offsets are relative to the start of this region

So "loading a model" is: read the header, then slice the byte buffer. We memory-map
the file so the OS pages bytes in lazily instead of us copying 270 MB up front.

NumPy has no bfloat16 type. bf16 is just the top 16 bits of a float32 (same sign and
8-bit exponent, mantissa truncated from 23 to 7 bits), so converting is a bit shift:
take the u16, put it in the high half of a u32, reinterpret the bits as float32.
"""

import json
import mmap
import struct
from pathlib import Path

import numpy as np

_DTYPES = {
    "F32": np.float32,
    "F16": np.float16,
    "BF16": np.uint16,  # raw bits; converted below
    "I64": np.int64,
    "I32": np.int32,
}


def bf16_to_f32(bits: np.ndarray) -> np.ndarray:
    return (bits.astype(np.uint32) << 16).view(np.float32)


def load_safetensors(path: str | Path, dtype=np.float32) -> dict[str, np.ndarray]:
    """Return {name: array}, converted to `dtype` (a copy, so the mmap can be closed)."""
    with open(path, "rb") as f:
        mm = mmap.mmap(f.fileno(), 0, access=mmap.ACCESS_READ)
    (header_len,) = struct.unpack("<Q", mm[:8])
    header = json.loads(mm[8 : 8 + header_len])
    header.pop("__metadata__", None)
    data_start = 8 + header_len

    tensors = {}
    for name, info in header.items():
        start, end = info["data_offsets"]
        raw = np.frombuffer(mm, dtype=_DTYPES[info["dtype"]], count=(end - start) // np.dtype(_DTYPES[info["dtype"]]).itemsize,
                            offset=data_start + start).reshape(info["shape"])
        arr = bf16_to_f32(raw) if info["dtype"] == "BF16" else raw
        tensors[name] = np.ascontiguousarray(arr, dtype=dtype)
    return tensors
