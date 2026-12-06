"""
Unified Multi-Vendor & Local Open-Source LLM Gateway Protocol.
Supports real token-level softmax confidence extraction (DOWN, 2025 Eq. 1) for local/logprob
models and calibrated verbalized confidence fallback for closed APIs.
"""
from __future__ import annotations

import abc
from typing import Any, Dict, List

from pydantic import BaseModel, Field


class ChatMessage(BaseModel):
    role: str  # "system" | "user" | "assistant"
    content: str


class TokenUsage(BaseModel):
    prompt_tokens: int = 0
    completion_tokens: int = 0
    total_tokens: int = 0


class LLMResponse(BaseModel):
    text: str
    provider_name: str
    model_id: str
    model_family: str = "unknown"
    # Calibrated confidence score c in [0.0, 1.0] (DOWN 2025 Eq. 1: mean softmax token probability)
    confidence: float = Field(default=0.75, ge=0.0, le=1.0)
    confidence_source: str = "verbalized"  # "token_logprob" | "verbalized" | "heuristic"
    usage: TokenUsage = Field(default_factory=TokenUsage)
    latency_ms: float = 0.0
    cost_usd: float = 0.0
    raw_meta: Dict[str, Any] = Field(default_factory=dict)


class LLMProvider(abc.ABC):
    """Abstract base interface for heterogeneous local & cloud LLM providers."""

    def __init__(
        self,
        name: str,
        model_id: str,
        family: str = "unknown",
        cost_per_1k_tokens_usd: float = 0.0,
    ):
        self.name = name
        self.model_id = model_id
        self.family = family
        self.cost_per_1k_tokens_usd = float(cost_per_1k_tokens_usd)

    @abc.abstractmethod
    def generate(
        self,
        messages: List[Dict[str, str]],
        max_new_tokens: int = 220,
        temperature: float = 0.0,
        top_p: float = 0.9,
        **kwargs: Any,
    ) -> LLMResponse:
        raise NotImplementedError
