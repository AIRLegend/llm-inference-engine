"""ctypes bindings for kernels/libkernels.dylib (rebuilt automatically when kernels.c changes)."""

import ctypes
import os
import subprocess
from pathlib import Path

import numpy as np

from .quant import BLOCK_Q8_0, QK

KDIR = Path(__file__).resolve().parent.parent / "kernels"
LIB_PATH = KDIR / "libkernels.dylib"


def _build():
    src = KDIR / "kernels.c"
    if not LIB_PATH.exists() or LIB_PATH.stat().st_mtime < src.stat().st_mtime:
        subprocess.run(["make", "-s", "-C", str(KDIR)], check=True)


_build()
lib = ctypes.CDLL(str(LIB_PATH))

P = ctypes.c_void_p
I = ctypes.c_int
lib.pool_init.argtypes = [I]; lib.pool_init.restype = I
lib.pool_threads.restype = I
lib.gemm_f32_naive.argtypes = [P, P, P, I, I, I]
lib.gemm_f32.argtypes = [P, P, P, I, I, I, I]
lib.gemm_bf16.argtypes = [P, P, P, I, I, I, I]
lib.gemm_q8_0.argtypes = [P, P, P, P, I, I, I, I]
lib.gemm_q4_0.argtypes = [P, P, P, P, I, I, I, I]
lib.dequantize_rows.argtypes = [P, P, I, I, I]

# At or above this many tokens per call, expand weights to f32 and use Accelerate's sgemm
# (AMX), which is compute-efficient; below it, our kernels win. Measured crossovers on an
# M4 Pro (bench/kernels_bench.py --T N, see DOC.md, step 6): f32 needs no expansion, so sgemm wins
# from ~8 tokens; for q8_0/q4_0 the expansion itself costs ~30 ms per 1.6 GB of f32 written,
# so our kernels stay ahead until ~64 tokens.
_THRESHOLDS = {"f32": 8, "bf16": 16, "q8_0": 64, "q4_0": 64}
PREFILL_THRESHOLD = int(os.environ["LLM_PREFILL_THRESHOLD"]) if "LLM_PREFILL_THRESHOLD" in os.environ else None


def _threshold(fmt: str) -> int:
    return PREFILL_THRESHOLD if PREFILL_THRESHOLD is not None else _THRESHOLDS.get(fmt, 8)
_DEQ_FMT = {"bf16": 1, "q8_0": 2, "q4_0": 3}
_scratch = np.empty(0, np.float32)   # shared f32 buffer for dequantized weights


def _dequant_scratch(wq: np.ndarray, fmt: str, rows: int, cols: int) -> np.ndarray:
    global _scratch
    if _scratch.size < rows * cols:
        _scratch = np.empty(rows * cols, np.float32)
    out = _scratch[: rows * cols].reshape(rows, cols)
    lib.dequantize_rows(wq.ctypes.data, out.ctypes.data, rows, cols, _DEQ_FMT[fmt])
    return out


def init_threads(n: int | None = None) -> int:
    """Start the C thread pool. Default: LLM_THREADS env var, else the 8 performance cores."""
    n = n or int(os.environ.get("LLM_THREADS", "8"))
    return lib.pool_init(n)


def _ptr(a: np.ndarray) -> int:
    return a.ctypes.data


class CLinear:
    """y = x @ W.T with W stored in one of the quant formats and multiplied by our C kernels."""

    def __init__(self, wq: np.ndarray, fmt: str, rows: int, cols: int, threads: bool = True):
        assert cols % QK == 0
        self.wq, self.fmt, self.rows, self.cols, self.threads = np.ascontiguousarray(wq), fmt, rows, cols, int(threads)
        self._xq = np.empty(0, BLOCK_Q8_0)  # scratch for quantized activations

    @property
    def nbytes(self) -> int:
        return self.wq.nbytes

    def __call__(self, x: np.ndarray) -> np.ndarray:
        squeeze = x.ndim == 1
        x = np.ascontiguousarray(x.reshape(-1, self.cols), dtype=np.float32)
        T = x.shape[0]
        if self.fmt != "f32_naive" and T >= _threshold(self.fmt):
            w = self.wq if self.fmt == "f32" else _dequant_scratch(self.wq, self.fmt, self.rows, self.cols)
            y = x @ w.T
            return y[0] if squeeze else y
        y = np.empty((T, self.rows), np.float32)
        if self.fmt == "f32":
            lib.gemm_f32(_ptr(self.wq), _ptr(x), _ptr(y), self.rows, self.cols, T, self.threads)
        elif self.fmt == "f32_naive":
            lib.gemm_f32_naive(_ptr(self.wq), _ptr(x), _ptr(y), self.rows, self.cols, T)
        elif self.fmt == "bf16":
            lib.gemm_bf16(_ptr(self.wq), _ptr(x), _ptr(y), self.rows, self.cols, T, self.threads)
        else:
            nb = T * self.cols // QK
            if self._xq.size < nb:
                self._xq = np.empty(nb, BLOCK_Q8_0)
            fn = lib.gemm_q8_0 if self.fmt == "q8_0" else lib.gemm_q4_0
            fn(_ptr(self.wq), _ptr(x), _ptr(self._xq), _ptr(y), self.rows, self.cols, T, self.threads)
        return y[0] if squeeze else y


class NumpyLinear:
    """The path used in steps 0 and 1: fp32 weights, Apple Accelerate BLAS via NumPy."""

    fmt = "numpy"

    def __init__(self, w: np.ndarray):
        self.w = w

    @property
    def nbytes(self) -> int:
        return self.w.nbytes

    def __call__(self, x: np.ndarray) -> np.ndarray:
        return x @ self.w.T
