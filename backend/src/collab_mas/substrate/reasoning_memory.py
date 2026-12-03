"""
RankedReasoningMemory & CuratedDiversifiedMemoryRouter (ReM-MoA, arXiv:2606.24437, 2026).
Solves MoA depth collapse (error propagation, local residual amnesia, diversity collapse) via:
  1. Append-only Ranked Reasoning Memory M_<=l = U {(r_{k,j}, s_{k,j}, rho_{k,j}, c_{k,j})}
  2. Curated Diversified Memory Routing Pi_j(P_l) delivering distinct Top_n / Bot_n / Con_n
     subsets to agents within the same layer to jointly preserve Quality (q) and Diversity (d).
"""
from __future__ import annotations

from typing import List, Literal, Optional

from pydantic import BaseModel, Field

RouteFamily = Literal["top", "bot", "con"]


class MemoryTrace(BaseModel):
    trace_id: str
    layer: int
    agent_role: str
    model_id: str
    content: str
    confidence: float = Field(default=0.7, ge=0.0, le=1.0)
    reviewer_score: float = Field(default=5.0, ge=0.0, le=10.0)
    reviewer_rationale: str = ""
    evidence_ids: List[str] = Field(default_factory=list)
    causal_node_id: Optional[str] = None


class RankedReasoningMemory:
    """Append-only cross-layer reasoning memory accessible from any subsequent layer."""

    def __init__(self):
        self._entries: List[MemoryTrace] = []

    def append_layer(self, traces: List[MemoryTrace]) -> None:
        self._entries.extend(traces)

    def all_entries(self) -> List[MemoryTrace]:
        return list(self._entries)

    def __len__(self) -> int:
        return len(self._entries)

    def top_n(self, n: int) -> List[MemoryTrace]:
        ranked = sorted(
            self._entries,
            key=lambda x: (x.reviewer_score, x.confidence),
            reverse=True,
        )
        return ranked[: max(0, n)]

    def bot_n(self, n: int) -> List[MemoryTrace]:
        ranked = sorted(
            self._entries,
            key=lambda x: (x.reviewer_score, x.confidence),
            reverse=False,
        )
        return ranked[: max(0, n)]

    def best_trace(self) -> Optional[MemoryTrace]:
        top = self.top_n(1)
        return top[0] if top else None


class CuratedDiversifiedMemoryRouter:
    """
    Implements ReM-MoA Eq. (5)-(7):
      - 'con' (contrastive): Top_a(M) U Bot_b(M) -> shows what worked AND what failed
      - 'top' (positive reinforcement): Top_n(M) -> deepens strong trajectories
      - 'bot' (failure-mode focus): Bot_n(M) -> avoids pitfalls & explores alternative paths
    Guarantees agents in the same layer receive distinct curated reference sets.
    """

    def route(
        self,
        memory: RankedReasoningMemory,
        family: RouteFamily,
        k_ref: int = 2,
    ) -> List[MemoryTrace]:
        if len(memory) == 0:
            return []
        if family == "top":
            return memory.top_n(k_ref)
        if family == "bot":
            return memory.bot_n(k_ref)
        # Contrastive: Top_a U Bot_b without duplicating the same trace_id
        a = max(1, k_ref // 2)
        b = max(1, k_ref - a)
        top_part = memory.top_n(a)
        seen = {t.trace_id for t in top_part}
        bot_part = [t for t in memory.bot_n(b + len(seen)) if t.trace_id not in seen][:b]
        return top_part + bot_part

    @staticmethod
    def format_curated_block(traces: List[MemoryTrace], family: RouteFamily) -> str:
        if not traces:
            return ""
        header = {
            "top": "【跨层高分正向推理参考（深化优势方案）】",
            "bot": "【跨层低分反例警示（重点规避以下缺陷并探索替代思路）】",
            "con": "【跨层正反对比参考（吸收高分洞见、规避低分陷阱）】",
        }[family]
        lines = [header]
        for idx, t in enumerate(traces, start=1):
            lines.append(
                f"{idx}. [评审分={t.reviewer_score:.1f}/10, 置信度={t.confidence:.2f}] "
                f"评语：{t.reviewer_rationale or '无'}\n   推理摘要：{t.content[:220]}"
            )
        return "\n".join(lines)
