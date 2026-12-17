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

import queue
import threading
import time
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Tuple

import torch
import torch.nn.functional as F
from transformers import (
    AutoModelForCausalLM,
    AutoTokenizer,
    StoppingCriteria,
    StoppingCriteriaList,
    TextIteratorStreamer,
)

from .base import LLMProvider, LLMResponse, TokenUsage

REPO_ROOT = Path(__file__).resolve().parents[3]

# Process-level weight cache & locks so multiple Qwen personas/temperatures share 1 GPU copy safely!
_LOADED_HF_MODELS: Dict[Tuple[str, str, bool], Tuple[Any, Any]] = {}
_HF_LOAD_LOCK = threading.Lock()
_HF_INFER_LOCKS: Dict[Tuple[str, str, bool], threading.Lock] = {}


def resolve_local_model_path(model_id: str, fallback_model_id: Optional[str] = None) -> str:
    """Resolve local relative paths (e.g. `models/Qwen2.5-3B-Instruct`) against repo root with clean fallback."""
    cand = Path(model_id)
    if cand.is_dir():
        return str(cand)
    rel = REPO_ROOT / model_id
    if rel.is_dir():
        return str(rel)
    if fallback_model_id and (model_id.startswith("models/") or model_id.startswith("models\\") or cand.is_absolute()):
        return fallback_model_id
    return model_id


def _resolve_cache_key(model_id: str, device: str, local_files_only: bool) -> Tuple[str, str, bool]:
    resolved = resolve_local_model_path(model_id)
    if local_files_only and "/" in resolved and not os.path.isdir(resolved):
        from huggingface_hub import snapshot_download

        resolved = snapshot_download(resolved, local_files_only=True)
    return (resolved, device, local_files_only)


def _get_or_load_hf(model_id: str, device: str, local_files_only: bool, dtype_name: str):
    key = _resolve_cache_key(model_id, device, local_files_only)
    if key in _LOADED_HF_MODELS:
        return _LOADED_HF_MODELS[key], _HF_INFER_LOCKS[key]

    with _HF_LOAD_LOCK:
        if key in _LOADED_HF_MODELS:
            return _LOADED_HF_MODELS[key], _HF_INFER_LOCKS[key]
        resolved_id = key[0]
        dtype = torch.bfloat16 if (device == "cuda" and dtype_name == "bfloat16") else torch.float32
        tok = AutoTokenizer.from_pretrained(resolved_id, local_files_only=local_files_only, padding_side="left")
        if tok.pad_token is None:
            tok.pad_token = tok.eos_token
        mod = AutoModelForCausalLM.from_pretrained(
            resolved_id,
            local_files_only=local_files_only,
            dtype=dtype,
        ).to(device)
        mod.eval()
        infer_lock = threading.Lock()
        _LOADED_HF_MODELS[key] = (tok, mod)
        _HF_INFER_LOCKS[key] = infer_lock
        return (tok, mod), infer_lock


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
        fallback_model_id: Optional[str] = None,
    ):
        resolved_id = resolve_local_model_path(model_id, fallback_model_id=fallback_model_id)
        super().__init__(name=name, model_id=resolved_id, family=family, cost_per_1k_tokens_usd=0.0)
        self.configured_model_id = model_id
        self.fallback_model_id = fallback_model_id
        self.device = ("cuda" if torch.cuda.is_available() else "cpu") if device == "auto" else device
        self.local_files_only = local_files_only
        self.dtype = dtype
        self.default_temperature = float(default_temperature)
        self.default_top_p = float(default_top_p)
        self.default_max_new_tokens = int(default_max_new_tokens)
        self._tok = None
        self._mod = None
        self._infer_lock: Optional[threading.Lock] = None

    def _ensure_loaded(self):
        if self._tok is None or self._mod is None or self._infer_lock is None:
            (self._tok, self._mod), self._infer_lock = _get_or_load_hf(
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
        panel_size = max(1, int(kwargs.get("panel_size") or 1))
        eff_temp = self.default_temperature if temperature is None else float(temperature)
        eff_top_p = self.default_top_p if top_p is None else float(top_p)
        model_max_pos = int(getattr(getattr(self._mod, "config", None), "max_position_embeddings", 8192) or 8192)
        req_ctx = int(kwargs.get("max_context_tokens") or 2048)
        if self.device == "cpu":
            # Keep local CPU multi-mentor inference responsive without hitting 45s/120s turn timeouts
            eff_max = min(eff_max, 110 if panel_size >= 2 else 150)
            req_ctx = min(req_ctx, 1024)
        eff_ctx = max(512, min(req_ctx, model_max_pos))

        prompt = self._tok.apply_chat_template(
            messages, tokenize=False, add_generation_prompt=True
        )
        enc = self._tok(
            prompt, return_tensors="pt", truncation=True, max_length=eff_ctx
        ).to(self.device)
        in_len = int(enc["input_ids"].shape[1])

        gen_kwargs: Dict[str, Any] = {
            "max_new_tokens": eff_max,
            "repetition_penalty": float(kwargs.get("repetition_penalty") or 1.15),
            "pad_token_id": self._tok.pad_token_id,
            "return_dict_in_generate": True,
            "output_scores": True,
        }
        stop = kwargs.get("should_stop")
        req_timeout = kwargs.get("timeout_s")
        gen_deadline = (time.monotonic() + max(0.5, float(req_timeout))) if req_timeout is not None else None
        if stop is not None or gen_deadline is not None:
            class StopRequested(StoppingCriteria):
                def __call__(self, input_ids, scores, **kwargs):
                    if stop is not None and stop():
                        return True
                    if gen_deadline is not None and time.monotonic() >= gen_deadline:
                        return True
                    return False

            gen_kwargs["stopping_criteria"] = StoppingCriteriaList([StopRequested()])
        if eff_temp > 1e-4:
            gen_kwargs["do_sample"] = True
            gen_kwargs["temperature"] = eff_temp
            gen_kwargs["top_p"] = eff_top_p
        else:
            gen_kwargs["do_sample"] = False

        assert self._infer_lock is not None
        with self._infer_lock:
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

    @torch.inference_mode()
    def generate_stream(
        self,
        messages: List[Dict[str, str]],
        on_token: Callable[[str], None],
        max_new_tokens: Optional[int] = None,
        temperature: Optional[float] = None,
        top_p: Optional[float] = None,
        repetition_penalty: float = 1.18,
        **kwargs: Any,
    ) -> LLMResponse:
        """True token-by-token streaming via TextIteratorStreamer + Nucleus Sampling (Holtzman et al., ICLR 2020)."""
        self._ensure_loaded()
        t0 = time.perf_counter()

        eff_max = int(max_new_tokens or self.default_max_new_tokens)
        panel_size = max(1, int(kwargs.get("panel_size") or 1))
        eff_temp = 0.74 if temperature is None else float(temperature)
        eff_top_p = 0.90 if top_p is None else float(top_p)
        model_max_pos = int(getattr(getattr(self._mod, "config", None), "max_position_embeddings", 8192) or 8192)
        req_ctx = int(kwargs.get("max_context_tokens") or 2048)
        if self.device == "cpu":
            eff_max = min(eff_max, 110 if panel_size >= 2 else 150)
            req_ctx = min(req_ctx, 1024)
        eff_ctx = max(512, min(req_ctx, model_max_pos))

        prompt = self._tok.apply_chat_template(
            messages, tokenize=False, add_generation_prompt=True
        )
        enc = self._tok(
            prompt, return_tensors="pt", truncation=True, max_length=eff_ctx
        ).to(self.device)
        in_len = int(enc["input_ids"].shape[1])

        stream_timeout_s = max(1.0, min(90.0, float(kwargs.get("timeout_s") or 60.0)))
        gen_deadline = time.monotonic() + stream_timeout_s
        streamer = TextIteratorStreamer(
            self._tok, skip_prompt=True, skip_special_tokens=True, timeout=stream_timeout_s
        )
        gen_kwargs: Dict[str, Any] = {
            **enc,
            "max_new_tokens": eff_max,
            "repetition_penalty": float(repetition_penalty),
            "pad_token_id": self._tok.pad_token_id,
            "streamer": streamer,
        }
        stop = kwargs.get("should_stop")

        class StreamStopRequested(StoppingCriteria):
            def __call__(self, input_ids, scores, **kwargs):
                if stop is not None and stop():
                    return True
                return time.monotonic() >= gen_deadline

        gen_kwargs["stopping_criteria"] = StoppingCriteriaList([StreamStopRequested()])

        if eff_temp > 1e-4:
            gen_kwargs["do_sample"] = True
            gen_kwargs["temperature"] = eff_temp
            gen_kwargs["top_p"] = eff_top_p
            gen_kwargs["top_k"] = 50
        else:
            gen_kwargs["do_sample"] = False

        err_box: list[BaseException] = []

        assert self._infer_lock is not None

        def _worker() -> None:
            try:
                with self._infer_lock, torch.inference_mode():
                    self._mod.generate(**gen_kwargs)
            except BaseException as exc:  # pragma: no cover
                err_box.append(exc)
                streamer.end()

        th = threading.Thread(target=_worker, daemon=True)
        th.start()

        chunks: list[str] = []
        try:
            for delta in streamer:
                if (stop is not None and stop()) or time.monotonic() >= gen_deadline:
                    break
                if delta:
                    chunks.append(delta)
                    try:
                        on_token(delta)
                    except Exception:
                        pass
        except queue.Empty:
            pass
        th.join(timeout=5.0)
        if err_box and not chunks:
            raise err_box[0]

        text = "".join(chunks).strip()
        latency_ms = (time.perf_counter() - t0) * 1000.0
        comp_tokens = max(1, len(self._tok.encode(text, add_special_tokens=False))) if text else 0

        return LLMResponse(
            text=text,
            provider_name=self.name,
            model_id=self.model_id,
            model_family=self.family,
            confidence=0.76 if text else 0.30,
            confidence_source="stream_nucleus",
            usage=TokenUsage(
                prompt_tokens=in_len,
                completion_tokens=comp_tokens,
                total_tokens=in_len + comp_tokens,
            ),
            latency_ms=round(latency_ms, 2),
            cost_usd=0.0,
        )
