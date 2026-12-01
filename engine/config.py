"""Model hyperparameters, read from the Hugging Face config.json."""

import json
from dataclasses import dataclass
from pathlib import Path


@dataclass
class LlamaConfig:
    vocab_size: int
    hidden_size: int          # d_model: width of the residual stream
    intermediate_size: int    # width of the MLP's hidden layer
    num_hidden_layers: int
    num_attention_heads: int  # query heads
    num_key_value_heads: int  # key/value heads (< query heads => grouped-query attention)
    rms_norm_eps: float
    rope_theta: float
    tie_word_embeddings: bool
    bos_token_id: int
    eos_token_id: int

    @property
    def head_dim(self) -> int:
        return self.hidden_size // self.num_attention_heads

    @classmethod
    def from_dir(cls, model_dir: str | Path) -> "LlamaConfig":
        raw = json.loads((Path(model_dir) / "config.json").read_text())
        return cls(**{k: raw[k] for k in cls.__dataclass_fields__})
