"""
SharedEnergyPool (Beyond Text-Passing: Shared Cognitive Substrates, ICLR 2026 Workshop).
Enforces hard per-turn resource ceilings (tokens, latency, cost, LLM calls, debate rounds)
to act as a deterministic circuit breaker against runaway multi-agent debate loops.
"""
from __future__ import annotations

from pydantic import BaseModel


class BudgetExhaustedError(RuntimeError):
    """Raised when an operation exceeds the SharedEnergyPool hard limit."""


class SharedEnergyPool(BaseModel):
    max_tokens: int = 4500
    max_latency_ms: float = 25000.0
    max_cost_usd: float = 0.05
    max_llm_calls: int = 12
    max_rounds: int | None = 2

    used_tokens: int = 0
    used_latency_ms: float = 0.0
    used_cost_usd: float = 0.0
    used_llm_calls: int = 0
    used_rounds: int = 0
    exhaustion_reason: str = ""

    def can_spend(self, est_calls: int = 1, est_tokens: int = 200) -> bool:
        if self.used_llm_calls + est_calls > self.max_llm_calls:
            self.exhaustion_reason = "max_llm_calls_reached"
            return False
        if self.used_tokens + est_tokens > self.max_tokens:
            self.exhaustion_reason = "max_tokens_reached"
            return False
        if self.used_latency_ms >= self.max_latency_ms:
            self.exhaustion_reason = "max_latency_reached"
            return False
        if self.used_cost_usd >= self.max_cost_usd:
            self.exhaustion_reason = "max_cost_reached"
            return False
        return True

    def can_start_round(self) -> bool:
        if self.max_rounds is not None and self.max_rounds > 0 and self.used_rounds >= self.max_rounds:
            self.exhaustion_reason = "max_rounds_reached"
            return False
        return self.can_spend(est_calls=1, est_tokens=250)

    def record_llm_call(self, tokens: int, latency_ms: float, cost_usd: float = 0.0) -> None:
        self.used_llm_calls += 1
        self.used_tokens += max(0, int(tokens))
        self.used_latency_ms += max(0.0, float(latency_ms))
        self.used_cost_usd += max(0.0, float(cost_usd))

    def record_round(self) -> None:
        self.used_rounds += 1

    def remaining_ratio(self) -> float:
        r_calls = max(0.0, (self.max_llm_calls - self.used_llm_calls) / max(1, self.max_llm_calls))
        r_tok = max(0.0, (self.max_tokens - self.used_tokens) / max(1, self.max_tokens))
        return round(min(r_calls, r_tok), 4)
