"""C kernels vs NumPy references."""

import numpy as np
import pytest

from engine import quant
from engine.kernels import CLinear, init_threads
from tests.conftest import needs_small_model

init_threads()
rng = np.random.default_rng(0)


@pytest.mark.parametrize("fmt", quant.FORMATS)
def test_quant_roundtrip(fmt):
    w = rng.standard_normal((64, 256)).astype(np.float32) * 0.05
    err = np.abs(quant.dequantize(quant.quantize(w, fmt), fmt) - w).max() / np.abs(w).max()
    # relative error bounds: bf16 has 8 bits of mantissa, q8 ~1/254. q4 ~1/8, not 1/16: the range
    # is [-8, 7] steps, so a value near +max when the block max is negative gets clipped by 1 step.
    assert err < {"f32": 0, "bf16": 4e-3, "q8_0": 5e-3, "q4_0": 0.13}[fmt] + 1e-7


@pytest.mark.parametrize("T", [1, 3, 5, 9, 70])  # 4-token groups + remainders; 70: dequantize + BLAS path
@pytest.mark.parametrize("fmt", ["f32_naive", "f32", "bf16", "q8_0", "q4_0"])
def test_gemm_matches_dequantized_numpy(fmt, T):
    rows, cols = 200, 576            # rows not a multiple of the 16-row chunk on purpose
    w = rng.standard_normal((rows, cols)).astype(np.float32)
    x = rng.standard_normal((T, cols)).astype(np.float32)
    qfmt = "f32" if fmt == "f32_naive" else fmt
    wq = quant.quantize(w, qfmt)
    ref = x @ quant.dequantize(wq, qfmt).T
    y = CLinear(wq, fmt, rows, cols)(x)
    # q8_0/q4_0 kernels also quantize x to 8 bits -> a little extra error
    tol = {"q8_0": 2e-2, "q4_0": 2e-2}.get(fmt, 1e-4)
    assert np.abs(y - ref).max() / np.abs(ref).max() < tol


@needs_small_model
@pytest.mark.parametrize("fmt", ["f32", "bf16", "q8_0", "q4_0"])
def test_llmq_roundtrip(tmp_path, fmt):
    """A model saved to .llmq and mmap-loaded must produce identical logits."""
    from engine import llmq
    from engine.generate import DEFAULT_MODEL
    from engine.model import Llama
    m = Llama.from_dir(DEFAULT_MODEL, fmt=fmt)
    path = tmp_path / f"m.{fmt}.llmq"
    llmq.save(m, path)
    m2 = llmq.load(path)
    ids = list(range(100, 140))
    assert np.array_equal(m.forward(ids), m2.forward(ids))           # prefill path
    c1, c2 = m.new_cache(41), m2.new_cache(41)
    m.forward(ids, c1); m2.forward(ids, c2)
    assert np.array_equal(m.forward([7], c1), m2.forward([7], c2))   # decode path
