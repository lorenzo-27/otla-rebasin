"""Hugging Face causal-LM loading for Qwen experiments."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import torch
from torch import nn

from .qwen import validate_qwen


@dataclass(frozen=True)
class TextBuildConfig:
    model_name_or_path: str
    device: str = "cuda"
    dtype: str | None = None
    model_kind: str = "causal_lm"
    model_arch: str = "qwen"
    trust_remote_code: bool = False
    use_fast_tokenizer: bool = True


class TextLM(nn.Module):
    def __init__(self, model: nn.Module, tokenizer: Any):
        super().__init__()
        self.model = model
        self.tokenizer = tokenizer

    @staticmethod
    def build(cfg: TextBuildConfig) -> TextLM:
        from transformers import AutoConfig, AutoModelForCausalLM, AutoTokenizer

        if cfg.model_kind != "causal_lm" or cfg.model_arch not in {"auto", "qwen"}:
            raise ValueError("Language experiments support Qwen causal_lm only.")
        dtype_map = {"fp16": torch.float16, "bf16": torch.bfloat16, "fp32": torch.float32}
        if cfg.dtype is not None and cfg.dtype not in dtype_map:
            raise ValueError(f"Unknown dtype {cfg.dtype!r}; expected fp16, bf16 or fp32.")
        hf_cfg = AutoConfig.from_pretrained(cfg.model_name_or_path, trust_remote_code=cfg.trust_remote_code)
        validate_qwen(hf_cfg)
        tokenizer = AutoTokenizer.from_pretrained(
            cfg.model_name_or_path, trust_remote_code=cfg.trust_remote_code, use_fast=cfg.use_fast_tokenizer
        )
        if tokenizer.pad_token_id is None:
            if tokenizer.eos_token is None:
                raise ValueError("Qwen tokenizer requires a pad or EOS token.")
            tokenizer.pad_token = tokenizer.eos_token
        model = AutoModelForCausalLM.from_pretrained(
            cfg.model_name_or_path, trust_remote_code=cfg.trust_remote_code, torch_dtype=dtype_map.get(cfg.dtype)
        )
        model.config.pad_token_id = tokenizer.pad_token_id
        model.to(cfg.device).eval()
        return TextLM(model, tokenizer)
