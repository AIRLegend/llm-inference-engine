"""Phase 2c: a GGUF-like file of pre-quantized weights that loads with mmap, zero-copy.

Loading from safetensors means: read bf16, convert to f32, fuse, quantize. For the 1.7B
model that's ~7 GB of temporary f32 and tens of seconds of NumPy work on every start.
llama.cpp avoids all of it: convert ONCE to a file whose bytes are already in the exact
in-memory layout the kernels want, then `mmap` it. "Loading" becomes building a few
hundred array views; the OS pages bytes in from disk (or its page cache) when the kernels
first touch them.

File layout (.llmq):

    [8 bytes]  magic b"LLMQ\\x00\\x00\\x00\\x01"
    [8 bytes]  u64 header length N
    [N bytes]  JSON: config, format, and for every tensor: offset, nbytes, dtype, shape
    [padding]  to a 16 KiB boundary
    [tensors]  each starting on a 16 KiB boundary

Why 16 KiB? It's the VM page size on Apple Silicon (4 KiB on most x86 Linux). Page-aligned
tensors can be handed to the GPU with no copy (Metal's newBufferWithBytesNoCopy requires
page alignment; used in Phase 2d), and nothing straddles a page needlessly.

    .venv/bin/python -m engine.llmq models/SmolLM2-1.7B-Instruct q4_0     # -> models/SmolLM2-1.7B-Instruct.q4_0.llmq
"""

import json
import mmap
import struct
import sys
import time
from pathlib import Path

import numpy as np

from .config import LlamaConfig
from .kernels import CLinear, init_threads
from .model import Llama

MAGIC = b"LLMQ\x00\x00\x00\x01"
ALIGN = 16384
LINEARS = ("qkv", "o", "gate_up", "down")


def _dtype_to_json(dt: np.dtype):
    return dt.descr if dt.fields else dt.str


def _dtype_from_json(d):
    return np.dtype([tuple(f) for f in d]) if isinstance(d, list) else np.dtype(d)


def save(model: Llama, path: str | Path):
    assert model.fmt != "numpy", "save a model built with one of the C formats"
    tensors = {"embed": model.embed, "final_norm": model.final_norm, "lm_head": model.lm_head.wq}
    meta = {"lm_head": {"fmt": model.lm_head.fmt, "rows": model.lm_head.rows, "cols": model.lm_head.cols}}
    for i, L in enumerate(model.layers):
        tensors[f"{i}.ln1"], tensors[f"{i}.ln2"] = L["ln1"], L["ln2"]
        for k in LINEARS:
            tensors[f"{i}.{k}"] = L[k].wq
            meta[f"{i}.{k}"] = {"fmt": L[k].fmt, "rows": L[k].rows, "cols": L[k].cols}

    index, offset = {}, 0
    for name, a in tensors.items():
        index[name] = {"offset": offset, "nbytes": a.nbytes, "dtype": _dtype_to_json(a.dtype), "shape": list(a.shape)}
        offset += -(-a.nbytes // ALIGN) * ALIGN
    header = json.dumps({"config": model.cfg.__dict__, "fmt": model.fmt, "n_params": model.n_params,
                         "tensors": index, "linears": meta}).encode()
    data_start = -(-(16 + len(header)) // ALIGN) * ALIGN

    with open(path, "wb") as f:
        f.write(MAGIC + struct.pack("<Q", len(header)) + header)
        for name, a in tensors.items():
            f.seek(data_start + index[name]["offset"])
            f.write(np.ascontiguousarray(a).tobytes())
        f.truncate(data_start + offset)


def load(path: str | Path) -> Llama:
    """Return a Llama whose weights are views into an mmap of `path` (no copies)."""
    f = open(path, "rb")
    mm = mmap.mmap(f.fileno(), 0, access=mmap.ACCESS_READ)
    assert mm[:8] == MAGIC, "not an .llmq file"
    (hlen,) = struct.unpack("<Q", mm[8:16])
    h = json.loads(mm[16:16 + hlen])
    data_start = -(-(16 + hlen) // ALIGN) * ALIGN

    def view(name):
        t = h["tensors"][name]
        dt = _dtype_from_json(t["dtype"])
        return np.frombuffer(mm, dtype=dt, count=t["nbytes"] // dt.itemsize,
                             offset=data_start + t["offset"]).reshape(t["shape"])

    def linear(name):
        m = h["linears"][name]
        return CLinear(view(name), m["fmt"], m["rows"], m["cols"])

    init_threads()
    model = Llama.__new__(Llama)                     # bypass __init__: nothing to convert
    model.cfg = LlamaConfig(**h["config"])
    model.fmt = h["fmt"]
    model.n_params = h["n_params"]
    model.embed = view("embed")
    model.final_norm = view("final_norm")
    model.lm_head = linear("lm_head")
    model.layers = [{"ln1": view(f"{i}.ln1"), "ln2": view(f"{i}.ln2"), **{k: linear(f"{i}.{k}") for k in LINEARS}}
                    for i in range(model.cfg.num_hidden_layers)]
    model._mmap = (f, mm)                            # keep the mapping alive with the model
    return model


def main():
    model_dir, fmt = sys.argv[1], sys.argv[2]
    out = Path(model_dir.rstrip("/") + f".{fmt}.llmq")
    t0 = time.perf_counter()
    model = Llama.from_dir(model_dir, fmt=fmt)
    t1 = time.perf_counter()
    save(model, out)
    print(f"converted in {t1 - t0:.1f}s, wrote {out} ({out.stat().st_size / 1e6:.0f} MB) in {time.perf_counter() - t1:.1f}s")


if __name__ == "__main__":
    main()
