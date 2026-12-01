"""GPU decode must match the CPU. Compared against the CPU's float-activation path
(dequantize + BLAS), because the CPU decode kernels also quantize activations to 8 bits,
while the GPU kernels keep activations in float32."""

from pathlib import Path

import numpy as np
import pytest

from engine import kernels
from engine.model import Llama

MODELS = [Path(f"models/SmolLM2-135M-Instruct.{f}.llmq") for f in ("f32", "bf16", "q8_0", "q4_0")]


@pytest.mark.parametrize("path", MODELS, ids=lambda p: p.name)
def test_metal_decode_matches_cpu(path, monkeypatch):
    if not path.exists():
        pytest.skip(f"run: python -m engine.llmq models/SmolLM2-135M-Instruct {path.suffixes[-2][1:]}")
    monkeypatch.setattr(kernels, "PREFILL_THRESHOLD", 1)
    cpu, gpu = Llama.from_dir(path), Llama.from_dir(path).use_metal(256)
    c1, c2 = cpu.new_cache(256), gpu.new_cache(256)
    ids = list(range(100, 140))
    cpu.forward(ids, c1)
    gpu.forward(ids, c2)                   # prefill runs on the CPU and fills the shared cache
    for t in [7, 8, 9, 10, 11]:
        a, b = cpu.forward([t], c1), gpu.forward([t], c2)
        assert np.abs(a - b).max() < 1e-3
        assert a.argmax() == b.argmax()
