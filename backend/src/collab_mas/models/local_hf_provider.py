"""
Local Open-Source HuggingFace LLM Provider (Default: Qwen/Qwen2.5-0.5B-Instruct).
Computes true token-level softmax probability confidence c_1 = (1/|r|) * sum P(t_i)
directly from generation transition logits (DOWN, 2025 Eq. 1), sharing a single loaded
model instance across diverse sampling configurations to fit cleanly inside 8GB VRAM.
"""
from __future__ import annotations

import os

os.environ.setdefault("USE_TF", "0")
os.environ.setdefault("TRANSFORMERS_NO_TF", "1")

import time
from typing import Any, Dict, List, Optional, Tuple

import torch
import torch.nn.functional as F
from transformers import AutoModelForCausalLM, AutoTokenizer, StoppingCriteria, StoppingCriteriaList

from .base import LLMProvider, LLMResponse, TokenUsage

# Process-level weight cache so multiple Qwen personas/temperatures share 1 GPU copy!
_LOADED_HF_MODELS: Dict[Tuple[str, str, bool], Tuple[Any, Any]] = {}


def _get_or_load_hf(model_id: str, device: str, local_files_only: bool, dtype_name: str):
    if local_files_only and "/" in model_id and not os.path.isdir(model_id):
        from huggingface_hub import snapshot_download

        model_id = snapshot_download(model_id, local_files_only=True)
    key = (model_id, device, local_files_only)
    if key in _LOADED_HF_MODELS:
        return _LOADED_HF_MODELS[key]

    dtype = torch.bfloat16 if (device == "cuda" and dtype_name == "bfloat16") else torch.float32
    tok = AutoTokenizer.from_pretrained(model_id, local_files_only=local_files_only, padding_side="left")
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    mod = AutoModelForCausalLM.from_pretrained(
        model_id,
        local_files_only=local_files_only,
        dtype=dtype,
    ).to(device)
    mod.eval()
    _LOADED_HF_MODELS[key] = (tok, mod)
    return tok, mod


class LocalHFProvider(LLMProvider):
    """Local Qwen / open-source Transformers provider with exact token-prob confidence."""

    def __init__(
        self,
        name: str,
        model_id: str = "Qwen/Qwen2.5-0.5B-Instruct",
        family: str = "qwen2.5",
        device: str = "auto",
        local_files_only: bool = True,
        dtype: str = "bfloat16",
        default_temperature: float = 0.0,
        default_top_p: float = 0.9,
        default_max_new_tokens: int = 220,
    ):
        super().__init__(name=name, model_id=model_id, family=family, cost_per_1k_tokens_usd=0.0)
        self.device = ("cuda" if torch.cuda.is_available() else "cpu") if device == "auto" else device
        self.local_files_only = local_files_only
        self.dtype = dtype
        self.default_temperature = float(default_temperature)
        self.default_top_p = float(default_top_p)
        self.default_max_new_tokens = int(default_max_new_tokens)
        self._tok = None
        self._mod = None

    def _ensure_loaded(self):
        if self._tok is None or self._mod is None:
            self._tok, self._mod = _get_or_load_hf(
                self.model_id, self.device, self.local_files_only, self.dtype
            )

    @torch.inference_mode()
    def generate(
        self,
        messages: List[Dict[str, str]],
        max_new_tokens: Optional[int] = None,
        temperature: Optional[float] = None,
        top_p: Optional[float] = None,
        **kwargs: Any,
    ) -> LLMResponse:
        self._ensure_loaded()
        t0 = time.perf_counter()

        eff_max = int(max_new_tokens or self.default_max_new_tokens)
        eff_temp = self.default_temperature if temperature is None else float(temperature)
        eff_top_p = self.default_top_p if top_p is None else float(top_p)

        prompt = self._tok.apply_chat_template(
            messages, tokenize=False, add_generation_prompt=True
        )
        enc = self._tok(
            prompt, return_tensors="pt", truncation=True, max_length=2048
        ).to(self.device)
        in_len = int(enc["input_ids"].shape[1])

        gen_kwargs: Dict[str, Any] = {
            "max_new_tokens": eff_max,
            "repetition_penalty": 1.08,
            "pad_token_id": self._tok.pad_token_id,
            "return_dict_in_generate": True,
            "output_scores": True,
        }
        stop = kwargs.get("should_stop")
        if stop is not None:
            class StopRequested(StoppingCriteria):
                def __call__(self, input_ids, scores, **kwargs):
                    return stop()

            gen_kwargs["stopping_criteria"] = StoppingCriteriaList([StopRequested()])
        if eff_temp > 1e-4:
            gen_kwargs["do_sample"] = True
            gen_kwargs["temperature"] = eff_temp
            gen_kwargs["top_p"] = eff_top_p
        else:
            gen_kwargs["do_sample"] = False

        out = self._mod.generate(**enc, **gen_kwargs)
        gen_ids = out.sequences[0][in_len:]
        scores = out.scores  # tuple of (1, vocab_size) tensors for each generated step

        # Compute exact DOWN (2025) Eq. 1 confidence: mean softmax prob of chosen tokens
        token_probs: List[float] = []
        for step_idx, step_logits in enumerate(scores):
            if step_idx >= len(gen_ids):
                break
            tok_id = int(gen_ids[step_idx].item())
            if tok_id == self._tok.eos_token_id or tok_id == self._tok.pad_token_id:
                break
            probs = F.softmax(step_logits[0].float(), dim=-1)
            token_probs.append(float(probs[tok_id].item()))

        mean_conf = float(sum(token_probs) / max(1, len(token_probs))) if token_probs else 0.50
        text = self._tok.decode(gen_ids, skip_special_tokens=True).strip()
        latency_ms = (time.perf_counter() - t0) * 1000.0
        comp_tokens = int(len(gen_ids))

        return LLMResponse(
            text=text,
            provider_name=self.name,
            model_id=self.model_id,
            model_family=self.family,
            confidence=max(0.0, min(1.0, mean_conf)),
            confidence_source="token_logprob",
            usage=TokenUsage(
                prompt_tokens=in_len,
                completion_tokens=comp_tokens,
                total_tokens=in_len + comp_tokens,
            ),
            latency_ms=round(latency_ms, 2),
            cost_usd=0.0,
        )
