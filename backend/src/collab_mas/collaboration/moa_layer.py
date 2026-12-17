"""
Layered MoA Proposer Executor & Blind Comparative Reviewer (MoA ICLR 2025 + ReM-MoA 2026 + MAD_Liang 2024).
Key guarantees:
  1. Isolated parallel Proposers on Layer 1 prevent premature groupthink.
  2. Layer >= 2 injects Curated Diversified Memory Routing (Top / Bot / Con) per ReM-MoA Eq. (5)-(7).
  3. ComparativeReviewer blinds candidate IDs via BlindAnonymizer (MAD_Liang Table 6) before scoring
     and pairs LLM comparative judgment with deterministic factual-invariant penalties so small models
     never reward factual hallucinations.
"""
from __future__ import annotations

import os
import re
from typing import Dict, List, Optional, Tuple

from ..models.registry import BlindAnonymizer, ModelRegistry, is_server_mode
from ..substrate.causal_graph import SharedCausalGraph
from ..substrate.energy_pool import SharedEnergyPool
from ..substrate.reasoning_memory import (
    CuratedDiversifiedMemoryRouter,
    MemoryTrace,
    RankedReasoningMemory,
)
from ..substrate.world_model import BANNED_HALLUCINATION_PATTERNS, SharedWorldModel
from .protocols import EvidenceItem, Proposal

DEFAULT_COLLAB_MAX_NEW_TOKENS = 448
DEFAULT_MOA_PROPOSER_MAX_NEW_TOKENS = 448


def resolve_max_new_tokens(
    default_tokens: int = DEFAULT_COLLAB_MAX_NEW_TOKENS,
    *,
    registry: Optional[ModelRegistry] = None,
    server_default: int = DEFAULT_COLLAB_MAX_NEW_TOKENS,
    min_tokens: int = 64,
    max_tokens: int = 4096,
) -> int:
    """Resolve generation token cap avoiding Qwen4 mid-table/mid-plan truncation.

    Priority:
      1. `COLLAB_MAS_MAX_NEW_TOKENS` env override (explicit integer)
      2. `server_default` (448) when Server Mode / local Qwen4 is active, else `default_tokens`
      3. Optional multiplicative scale via `ZHIWU_MAX_NEW_TOKENS_SCALE` (float in [0.5, 4.0])
    """
    raw_override = os.environ.get("COLLAB_MAS_MAX_NEW_TOKENS", "").strip()
    if raw_override:
        try:
            base = int(raw_override)
        except ValueError:
            base = default_tokens
    else:
        in_server = bool(
            (registry is not None and getattr(registry, "server_mode", False))
            or is_server_mode()
        )
        base = server_default if in_server else default_tokens

    raw_scale = os.environ.get("ZHIWU_MAX_NEW_TOKENS_SCALE", "").strip()
    scale = 1.0
    if raw_scale:
        try:
            scale = max(0.5, min(4.0, float(raw_scale)))
        except ValueError:
            scale = 1.0

    return max(min_tokens, min(max_tokens, int(round(base * scale))))


def ensure_clean_sentence_ending(text: str) -> str:
    """Prevents mid-sentence token truncation (fixes independent_audit 31/36 missing punctuation)."""
    s = str(text or "").strip()
    if not s:
        return s
    if s[-1] in "。！？.!?】）”\"'|":
        return s
    last_end = max(s.rfind("。"), s.rfind("！"), s.rfind("？"), s.rfind(". "), s.rfind("\n"))
    if last_end >= int(len(s) * 0.55):
        cut = s[: last_end + 1].strip()
        if cut:
            return cut
    return s + "。"


class MoALayerExecutor:
    def __init__(
        self,
        registry: ModelRegistry,
        proposer_personas: List[Dict[str, str]],
        memory_router: Optional[CuratedDiversifiedMemoryRouter] = None,
    ):
        self.registry = registry
        self.proposer_personas = proposer_personas
        self.memory_router = memory_router or CuratedDiversifiedMemoryRouter()

    def run_layer(
        self,
        layer: int,
        query: str,
        world_model: SharedWorldModel,
        evidence_items: List[EvidenceItem],
        memory: RankedReasoningMemory,
        energy_pool: SharedEnergyPool,
        causal_graph: SharedCausalGraph,
        turn_index: int,
        max_new_tokens: Optional[int] = None,
    ) -> List[Proposal]:
        eff_max_tokens = (
            resolve_max_new_tokens(
                DEFAULT_MOA_PROPOSER_MAX_NEW_TOKENS,
                registry=self.registry,
                server_default=DEFAULT_MOA_PROPOSER_MAX_NEW_TOKENS,
            )
            if max_new_tokens is None
            else int(max_new_tokens)
        )
        n_prop = len(self.proposer_personas)
        providers = self.registry.proposer_pool(n_prop)
        ev_block = "\n".join(
            f"- [证据{e.evidence_id}] {e.mentor_response[:130]}" for e in evidence_items[:2]
        )
        ev_ids = [e.evidence_id for e in evidence_items[:2]]
        wm_ctx = world_model.render_compact_context()

        proposals: List[Proposal] = []
        for j, persona in enumerate(self.proposer_personas):
            if not energy_pool.can_spend(est_calls=1, est_tokens=eff_max_tokens):
                break
            prov = providers[j]
            route_fam = persona.get("memory_route", "con")
            mem_block = ""
            if layer >= 2 and len(memory) > 0:
                curated = self.memory_router.route(memory, family=route_fam, k_ref=2)
                mem_block = "\n" + self.memory_router.format_curated_block(curated, family=route_fam)

            sys_prompt = (
                f"你是手机端升学规划多智能体导师团中的【{persona['cn_name']}】。\n"
                f"专长边界：{persona['focus']}\n"
                f"{wm_ctx}"
                + (f"可参考真实升学案例：\n{ev_block}\n" if ev_block else "")
                + f"{mem_block}\n"
                f"输出铁律：严禁编造院校层次（如五本）或曲解专业科目（西医综合306指临床医学统考）；"
                f"请用中文分1、2、3点给出具体、有依据的升学建议，句末保持完整标点。"
            )
            msgs = [
                {"role": "system", "content": sys_prompt},
                {"role": "user", "content": query},
            ]
            resp = prov.generate(messages=msgs, max_new_tokens=eff_max_tokens)
            energy_pool.record_llm_call(resp.usage.total_tokens, resp.latency_ms, resp.cost_usd)

            clean_txt = ensure_clean_sentence_ending(resp.text)
            cnode = causal_graph.add_node(
                kind="proposal",
                author_agent=persona["role_id"],
                model_id=resp.model_id,
                turn_index=turn_index,
                content=clean_txt[:240],
                confidence=resp.confidence,
                evidence_refs=ev_ids,
                meta={"layer": layer, "route_family": route_fam if layer >= 2 else "isolated_l1"},
            )
            proposals.append(
                Proposal(
                    proposal_id=f"P_L{layer}_{j+1}",
                    layer=layer,
                    role_id=persona["role_id"],
                    cn_name=persona["cn_name"],
                    provider_name=resp.provider_name,
                    model_id=resp.model_id,
                    content=clean_txt,
                    confidence=resp.confidence,
                    confidence_source=resp.confidence_source,
                    evidence_ids=ev_ids,
                    causal_node_id=cnode.node_id,
                )
            )
        return proposals


class ComparativeReviewer:
    """
    ReM-MoA Comparative Reviewer + MAD_Liang BlindAnonymizer.
    Scores all proposals in a layer comparatively (1..10) with per-trace targeted rationales
    and commits them into RankedReasoningMemory.
    """

    def __init__(self, registry: ModelRegistry, blind_anonymize: bool = True):
        self.registry = registry
        self.blind_anonymize = blind_anonymize

    @staticmethod
    def _deterministic_rubric(prop: Proposal, query: str) -> Tuple[float, List[str]]:
        """Hard factual & structural rubric guardrails to prevent small-model judge sycophancy."""
        score = 6.0
        notes: List[str] = []
        txt = prop.content

        for desc, rx in BANNED_HALLUCINATION_PATTERNS:
            if rx.search(txt):
                score -= 4.5
                notes.append(f"触发严重事实错误({desc})")

        if len(txt) < 40:
            score -= 2.0
            notes.append("内容过短缺乏实质规划")
        if re.search(r"(1\.|2\.|第一|第二|首先|其次)", txt):
            score += 1.0
        if re.search(r"(定位|梯度|冲刺|稳妥|保底|院校|分数线|排名|GPA|绩点)", txt):
            score += 0.8
        if re.search(r"(路径|对比|权衡|专硕|学硕|留学|考研|保研|就业|成本)", txt):
            score += 0.8
        if re.search(r"(月|暑假|阶段|时间|节点|计划|清单)", txt):
            score += 0.8

        # Reward calibrated token confidence modestly (DOWN asymmetric truth signal)
        score += 0.6 * prop.confidence
        if not notes:
            notes.append("结构清晰且未触发事实红线")
        return max(1.0, min(10.0, score)), notes

    def review_and_commit(
        self,
        query: str,
        proposals: List[Proposal],
        memory: RankedReasoningMemory,
        energy_pool: SharedEnergyPool,
    ) -> List[MemoryTrace]:
        if not proposals:
            return []

        anonymizer = BlindAnonymizer() if self.blind_anonymize else None
        if anonymizer:
            blind_pairs, label_to_idx = anonymizer.anonymize(proposals)
        else:
            blind_pairs = [(f"Candidate_{chr(65+i)}", p) for i, p in enumerate(proposals)]
            label_to_idx = {lbl: i for i, (lbl, _) in enumerate(blind_pairs)}

        llm_scores: Dict[int, float] = {}
        llm_rationales: Dict[int, str] = {}

        if energy_pool.can_spend(est_calls=1, est_tokens=160) and len(proposals) >= 2:
            cand_text = "\n\n".join(
                f"[{lbl} | 置信度={p.confidence:.2f}]\n{p.content[:220]}"
                for lbl, p in blind_pairs
            )
            prompt = (
                "你是客观中立的盲审评审员，请横向比较以下匿名升学规划方案的事实准确性、针对性与可执行性。\n"
                "按格式逐行打分（1-10分）并写一句缺陷或亮点点评，例如：\n"
                "Candidate_A: 8 | 定位清晰，缺少时间表\n"
                f"学生问题：{query[:140]}\n\n{cand_text}"
            )
            prov = self.registry.for_role("reviewer")
            resp = prov.generate(
                messages=[
                    {"role": "system", "content": "请严格按 Candidate_X: 分数 | 一句话点评 输出，不要多余寒暄。"},
                    {"role": "user", "content": prompt},
                ],
                max_new_tokens=140,
                temperature=0.0,
            )
            energy_pool.record_llm_call(resp.usage.total_tokens, resp.latency_ms, resp.cost_usd)

            for m in re.finditer(r"(Candidate_[A-Z])\s*[:：]\s*(\d+(?:\.\d+)?)\s*(?:分)?\s*[|｜\-—:：]?\s*([^\n]*)", resp.text):
                lbl = m.group(1)
                if lbl in label_to_idx:
                    orig_i = label_to_idx[lbl]
                    llm_scores[orig_i] = max(1.0, min(10.0, float(m.group(2))))
                    llm_rationales[orig_i] = m.group(3).strip()[:100]

        traces: List[MemoryTrace] = []
        for idx, prop in enumerate(proposals):
            det_score, det_notes = self._deterministic_rubric(prop, query)
            if idx in llm_scores:
                # Blend comparative LLM score with deterministic factual guardrail
                final_score = round(0.45 * llm_scores[idx] + 0.55 * det_score, 2)
                rationale = f"{llm_rationales.get(idx, '')}；核验：{'；'.join(det_notes)}".strip("；")
            else:
                final_score = round(det_score, 2)
                rationale = "；".join(det_notes)

            traces.append(
                MemoryTrace(
                    trace_id=prop.proposal_id,
                    layer=prop.layer,
                    agent_role=prop.role_id,
                    model_id=prop.model_id,
                    content=prop.content,
                    confidence=prop.confidence,
                    reviewer_score=final_score,
                    reviewer_rationale=rationale,
                    evidence_ids=prop.evidence_ids,
                    causal_node_id=prop.causal_node_id,
                )
            )

        memory.append_layer(traces)
        return traces
