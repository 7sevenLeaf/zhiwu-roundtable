"""
OpenAI-Compatible Multi-Vendor Provider (OpenAI / DeepSeek / Qwen DashScope / vLLM / Ollama).
Extracts mean token probability confidence from `logprobs` when supported, or parses
calibrated verbalized confidence fallback cleanly.
"""
from __future__ import annotations

import math
import re
import time
from typing import Any, Dict, List

import requests

from .base import LLMProvider, LLMResponse, TokenUsage


class OpenAICompatProvider(LLMProvider):
    def __init__(
        self,
        name: str,
        model_id: str,
        family: str,
        base_url: str,
        api_key: str,
        supports_logprobs: bool = False,
        cost_per_1k_tokens_usd: float = 0.0005,
        timeout_s: float = 45.0,
    ):
        super().__init__(
            name=name,
            model_id=model_id,
            family=family,
            cost_per_1k_tokens_usd=cost_per_1k_tokens_usd,
        )
        self.base_url = base_url.rstrip("/")
        self.api_key = api_key
        self.supports_logprobs = supports_logprobs
        self.timeout_s = timeout_s

    def generate(
        self,
        messages: List[Dict[str, str]],
        max_new_tokens: int = 256,
        temperature: float = 0.2,
        top_p: float = 0.9,
        **kwargs: Any,
    ) -> LLMResponse:
        should_stop = kwargs.get("should_stop")
        if should_stop and should_stop():
            raise RuntimeError("Generation cancelled")
        t0 = time.perf_counter()
        payload: Dict[str, Any] = {
            "model": self.model_id,
            "messages": messages,
            "max_tokens": int(max_new_tokens),
            "temperature": float(temperature),
            "top_p": float(top_p),
        }
        if self.supports_logprobs:
            payload["logprobs"] = True

        resp = requests.post(
            f"{self.base_url}/chat/completions",
            headers={
                "Authorization": f"Bearer {self.api_key}",
                "Content-Type": "application/json",
            },
            json=payload,
            timeout=min(self.timeout_s, max(0.05, float(kwargs.get("timeout_s", self.timeout_s)))),
        )
        resp.raise_for_status()
        try:
            data = resp.json()
            choice = data["choices"][0]
            content = choice["message"]["content"]
            if content is not None and not isinstance(content, str):
                raise TypeError("Expected a text choice")
            text = (content or "").strip()
            usage_raw = data.get("usage") or {}
            usage = TokenUsage(
                prompt_tokens=int(usage_raw.get("prompt_tokens", 0)),
                completion_tokens=int(usage_raw.get("completion_tokens", 0)),
                total_tokens=int(usage_raw.get("total_tokens", 0)),
            )
        except (KeyError, IndexError, TypeError, AttributeError, ValueError) as exc:
            raise RuntimeError("Invalid OpenAI-compatible completion response") from exc

        # Extract token-prob confidence if returned by API (DOWN Eq. 1)
        conf = 0.72
        conf_src = "heuristic"
        lp_content = (choice.get("logprobs") or {}).get("content") or []
        if lp_content:
            probs = [math.exp(float(tok["logprob"])) for tok in lp_content if "logprob" in tok]
            if probs:
                conf = sum(probs) / len(probs)
                conf_src = "token_logprob"
        else:
            m = re.search(r"(?:confidence|置信度)\s*[:：=]\s*(0?\.\d+|1\.0|\d{1,3}%)", text, re.I)
            if m:
                val = m.group(1)
                conf = float(val[:-1]) / 100.0 if val.endswith("%") else float(val)
                conf_src = "verbalized"

        latency_ms = (time.perf_counter() - t0) * 1000.0
        cost = (usage.total_tokens / 1000.0) * self.cost_per_1k_tokens_usd
        return LLMResponse(
            text=text,
            provider_name=self.name,
            model_id=self.model_id,
            model_family=self.family,
            confidence=max(0.0, min(1.0, conf)),
            confidence_source=conf_src,
            usage=usage,
            latency_ms=round(latency_ms, 2),
            cost_usd=round(cost, 6),
        )
