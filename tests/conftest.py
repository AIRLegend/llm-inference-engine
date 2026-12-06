"""Shared test helpers.

Most tests run the real SmolLM2-135M model, which isn't in the repo. If it hasn't been
downloaded yet (`make models`), those tests are skipped instead of failing. Tests that run
from the repo root, so model paths are relative to it.
"""

from pathlib import Path

import pytest

SMALL_MODEL = "models/SmolLM2-135M-Instruct"

needs_small_model = pytest.mark.skipif(
    not (Path(SMALL_MODEL) / "model.safetensors").exists(),
    reason=f"{SMALL_MODEL} not downloaded (run: make models)",
)
