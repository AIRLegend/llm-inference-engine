"""Tokenizer wrapper. We use HF `tokenizers` (Rust BPE): tokenization is not where
inference time goes, so writing our own is an optional side quest."""

from pathlib import Path

from tokenizers import Tokenizer as _HFTokenizer


class Tokenizer:
    def __init__(self, model_dir: str | Path):
        if str(model_dir).endswith(".llmq"):          # "<model_dir>.<fmt>.llmq" -> "<model_dir>"
            model_dir = str(model_dir).rsplit(".", 2)[0]
        self.tok = _HFTokenizer.from_file(str(Path(model_dir) / "tokenizer.json"))
        self.eos_id = self.tok.token_to_id("<|im_end|>")

    def encode(self, text: str) -> list[int]:
        return self.tok.encode(text, add_special_tokens=False).ids

    def decode(self, ids: list[int]) -> str:
        return self.tok.decode(ids, skip_special_tokens=True)

    def chat_prompt(self, user_message: str,
                    system: str = "You are a helpful AI assistant named SmolLM, trained by Hugging Face") -> list[int]:
        """Hand-written equivalent of the model's ChatML chat template."""
        text = (f"<|im_start|>system\n{system}<|im_end|>\n"
                f"<|im_start|>user\n{user_message}<|im_end|>\n"
                f"<|im_start|>assistant\n")
        return self.encode(text)
