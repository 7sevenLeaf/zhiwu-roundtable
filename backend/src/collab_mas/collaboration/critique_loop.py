"""
ConstructiveRefiner & DualModeJudge (Self-Refine NeurIPS 2023 + MAD_Liang EMNLP 2024).
- ConstructiveRefiner applies Specific + Actionable Panel-endorsed critiques + ReM-MoA memory
  to produce a strictly improved, factually grounded synthesis without dropping WorldModel state.
- DualModeJudge implements:
    * Discriminative Mode (J_d): Adaptive Break when zero major defects remain & invariants hold.
    * Extractive Mode (J_e): Selects/synthesizes best surviving trace upon circuit-breaker cutoff.
"""
from __future__ import annotations

from typing import List, Optional, Tuple

from ..models.registry import ModelRegistry
from ..substrate.energy_pool import SharedEnergyPool
from ..substrate.reasoning_memory import RankedReasoningMemory
from ..substrate.world_model import SharedWorldModel
from .moa_layer import (
    DEFAULT_COLLAB_MAX_NEW_TOKENS,
    ensure_clean_sentence_ending,
    resolve_max_new_tokens,
)
from .protocols import ConcernClaim, EvidenceItem

# 确定性模板修复没有独立的证据校验，置信度按低于门限保守取值。
FALLBACK_CONFIDENCE = 0.5


class ConstructiveRefiner:
    def __init__(self, registry: ModelRegistry):
        self.registry = registry

    def refine(
        self,
        query: str,
        current_draft: str,
        endorsed_concerns: List[ConcernClaim],
        world_model: SharedWorldModel,
        evidence_items: List[EvidenceItem],
        memory: RankedReasoningMemory,
        energy_pool: SharedEnergyPool,
        max_new_tokens: Optional[int] = None,
    ) -> Tuple[str, float]:
        eff_max_tokens = (
            resolve_max_new_tokens(
                DEFAULT_COLLAB_MAX_NEW_TOKENS,
                registry=self.registry,
                server_default=DEFAULT_COLLAB_MAX_NEW_TOKENS,
            )
            if max_new_tokens is None
            else int(max_new_tokens)
        )
        if not energy_pool.can_spend(est_calls=1, est_tokens=eff_max_tokens):
            return ensure_clean_sentence_ending(current_draft), FALLBACK_CONFIDENCE

        concerns_txt = "\n".join(
            f"- [{c.severity.upper()}|{c.lens_id}] 缺陷：{c.claim} -> 修正动作：{c.actionable_fix}"
            for c in endorsed_concerns[:4]
        )
        top_traces = memory.top_n(2)
        mem_txt = "\n".join(
            f"- 高分参考(分={t.reviewer_score:.1f})：{t.content[:150]}" for t in top_traces
        )
        ev_txt = "\n".join(
            f"- 真实升学证据：{e.mentor_response[:120]}" for e in evidence_items[:2]
        )

        sys_p = (
            "你是多智能体升学规划系统的终审综合导师（Aggregator & Refiner）。\n"
            f"{world_model.render_compact_context()}"
            "请严格落实以下评审团批准的每一条修改意见，修正事实与逻辑缺陷，并融合高分思路。\n"
            "输出铁律：1. 严禁出现“五本”或将西医综合误称为西方综合教育；"
            "2. 用中文分 1、2、3 点清晰呈现（定位判断、路径对比、可执行时间节点）；"
            "3. 语言精炼、句末完整，不要输出过程元话术。"
        )
        user_p = (
            f"学生诉求：{query}\n\n"
            f"当前草稿：{current_draft[:340]}\n\n"
            + (f"评审团批准修改清单：\n{concerns_txt}\n\n" if concerns_txt else "")
            + (f"跨层高分参考：\n{mem_txt}\n\n" if mem_txt else "")
            + (f"检索参考证据：\n{ev_txt}\n" if ev_txt else "")
        )
        prov = self.registry.for_role("aggregator")
        resp = prov.generate(
            messages=[
                {"role": "system", "content": sys_p},
                {"role": "user", "content": user_p},
            ],
            max_new_tokens=eff_max_tokens,
            temperature=0.0,
        )
        energy_pool.record_llm_call(resp.usage.total_tokens, resp.latency_ms, resp.cost_usd)
        refined = ensure_clean_sentence_ending(resp.text)

        # Post-refine hard invariant verification! Never accept a worse/hallucinated refinement!
        if world_model.validate_invariants(candidate_reply=refined):
            # Fallback to deterministic clean template repair if 0.5B still triggers a banned hallucination
            refined = self._safe_factual_repair(refined, world_model)
        return refined, resp.confidence

    @staticmethod
    def _safe_factual_repair(text: str, world_model: SharedWorldModel) -> str:
        fixed = text.replace("西方综合教育", "西医综合(306临床医学统考)")
        fixed = fixed.replace("西方综合", "西医综合(306)")
        fixed = fixed.replace("五本院校", "普通本科院校").replace("五本", "普通本科")
        return ensure_clean_sentence_ending(fixed)


class DualModeJudge:
    """
    MAD_Liang (2024) Dual-Mode Judge:
      - J_d (discriminate_stop): Adaptive Break if zero major concerns AND invariants pass.
      - J_e (extract_best): Deterministic fallback selecting top verified trace from RankedReasoningMemory.
    """

    @staticmethod
    def discriminate_stop(
        draft: str,
        endorsed_concerns: List[ConcernClaim],
        world_model: SharedWorldModel,
    ) -> Tuple[bool, str]:
        inv_errs = world_model.validate_invariants(candidate_reply=draft)
        if inv_errs:
            return False, f"invariant_violation:{inv_errs[0]}"
        major_concerns = [c for c in endorsed_concerns if c.severity == "major"]
        if not major_concerns:
            return True, "adaptive_break_zero_major_concerns"
        return False, f"major_concerns_remaining:{len(major_concerns)}"

    @staticmethod
    def extract_best(
        memory: RankedReasoningMemory,
        fallback_text: str,
        world_model: SharedWorldModel,
    ) -> Tuple[str, float]:
        for trace in memory.top_n(len(memory)):
            if not world_model.validate_invariants(candidate_reply=trace.content):
                return ensure_clean_sentence_ending(trace.content), trace.confidence
        return ConstructiveRefiner._safe_factual_repair(fallback_text, world_model), FALLBACK_CONFIDENCE
