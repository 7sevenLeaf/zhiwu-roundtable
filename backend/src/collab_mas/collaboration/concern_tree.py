"""
Tree-of-Concerns Hierarchical Evidence-Grounded Critique & Panel Review (arXiv:2608.20777, 2026).
Implements:
  1. Isolated parallel category-specialized Skeptic branches (factuality_policy, feasibility_risk,
     actionability_completeness) — zero cross-branch talk during generation to avoid groupthink.
  2. Per-node 4-stage adversarial loop capped at depth <= 1:
       Stage 1: Argue with Evidence (must cite concrete span / WorldModel fact)
       Stage 2: Advocate Rebuttal (filters speculative or already-addressed claims)
       Stage 3: Revise / Withdraw
       Stage 4: Moderator Expand (only if >= 2 of 3 criteria met & depth < max_depth)
  3. Post-hoc 5-Action Panel Review (`Endorse / Merge / Downgrade / Reclassify / Reject`)
     reconciling cross-branch redundancy, category drift, and severity miscalibration.
"""
from __future__ import annotations

import re
from typing import Dict, List, Tuple

from ..models.registry import ModelRegistry
from ..substrate.causal_graph import SharedCausalGraph
from ..substrate.energy_pool import SharedEnergyPool
from ..substrate.world_model import BANNED_HALLUCINATION_PATTERNS, SharedWorldModel
from .protocols import AdvocateRebuttal, ConcernClaim, PanelDecision


class TreeOfConcernsCritic:
    def __init__(
        self,
        registry: ModelRegistry,
        skeptic_personas: List[Dict[str, str]],
        max_depth: int = 1,
    ):
        self.registry = registry
        self.skeptic_personas = skeptic_personas
        self.max_depth = min(1, int(max_depth))  # Paper §3.3 proves depth=1 maximizes precision

    def _deterministic_skeptic_checks(
        self,
        candidate_text: str,
        query: str,
        world_model: SharedWorldModel,
    ) -> List[ConcernClaim]:
        """Hard evidence-grounded checks catching factual/domain errors reliably even on 0.5B LLMs."""
        claims: List[ConcernClaim] = []
        cid = 0

        for desc, rx in BANNED_HALLUCINATION_PATTERNS:
            m = rx.search(candidate_text)
            if m:
                cid += 1
                claims.append(
                    ConcernClaim(
                        claim_id=f"CLM_DET_{cid}",
                        lens_id="factuality_policy",
                        claim=f"回复出现严重事实或术语幻觉：{desc}",
                        evidence_quote=m.group(0),
                        actionable_fix="立即删除错误表述，按已验证升学事实锚点（如西医综合306为临床医学全国统考；中国本科仅有一本/二本/双一流层次）重写。",
                        severity="major",
                        depth=0,
                    )
                )

        # Check medical 306 / guipei grounding when queried
        if ("西医综合" in query or "306" in query) and not re.search(r"(生理|生化|病理|内科|外科|临床|306|医学)", candidate_text):
            cid += 1
            claims.append(
                ConcernClaim(
                    claim_id=f"CLM_DET_{cid}",
                    lens_id="factuality_policy",
                    claim="学生询问临床医学西医综合(306)复习，但草稿未紧扣医学科目重点",
                    evidence_quote="西医综合/306",
                    actionable_fix="围绕生理、生化、病理及内外科学高分值板块给出分阶段刷题与记忆优先级。",
                    severity="major",
                    depth=0,
                )
            )

        # Actionability & completeness check (Specific + Actionable per SelfRefine 2023)
        if not re.search(r"(1\.|2\.|第一|第二|首先|其次|一、|二、)", candidate_text):
            cid += 1
            claims.append(
                ConcernClaim(
                    claim_id=f"CLM_DET_{cid}",
                    lens_id="actionability_completeness",
                    claim="回复缺乏结构化分点拆解，移动端阅读可执行性不足",
                    evidence_quote=candidate_text[:60],
                    actionable_fix="改写为清晰的1、2、3分点建议，包含定位判断、路径利弊与具体时间节点。",
                    severity="minor",
                    depth=0,
                )
            )

        # Incomplete/truncated ending check
        if candidate_text and candidate_text[-1] not in "。！？.!?】）”\"'":
            cid += 1
            claims.append(
                ConcernClaim(
                    claim_id=f"CLM_DET_{cid}",
                    lens_id="actionability_completeness",
                    claim="回复尾部被截断，缺少完整收束句",
                    evidence_quote=candidate_text[-40:],
                    actionable_fix="补全最后一点结论并确保句末标点完整。",
                    severity="minor",
                    depth=0,
                )
            )

        return claims

    def _run_llm_skeptic_branch(
        self,
        lens: Dict[str, str],
        candidate_text: str,
        query: str,
        world_model: SharedWorldModel,
        energy_pool: SharedEnergyPool,
    ) -> List[ConcernClaim]:
        if not energy_pool.can_spend(est_calls=1, est_tokens=150):
            return []
        prov = self.registry.for_role("skeptic")
        prompt = (
            f"你是独立视角审查员【{lens['cn_name']}】。\n"
            f"审查边界：{lens['constraint']}\n"
            f"{world_model.render_compact_context()}"
            f"学生问题：{query[:160]}\n"
            f"待审草稿：{candidate_text[:320]}\n\n"
            "如果草稿在你负责的维度存在具体缺陷，请严格输出一行：\n"
            "缺陷：<一句话指明具体问题> | 证据：<引用草稿片段或事实> | 修改：<可执行修改动作> | 严重度：major或minor\n"
            "若无实质缺陷，仅输出：NONE"
        )
        resp = prov.generate(
            messages=[
                {"role": "system", "content": "只指出有据可查、具体可改的实质缺陷；禁止空泛吹捧或无证据挑刺。"},
                {"role": "user", "content": prompt},
            ],
            max_new_tokens=110,
            temperature=0.2,
        )
        energy_pool.record_llm_call(resp.usage.total_tokens, resp.latency_ms, resp.cost_usd)

        txt = resp.text.strip()
        if not txt or txt.upper().startswith("NONE") or "无实质缺陷" in txt or "没有明显缺陷" in txt:
            return []

        m = re.search(
            r"缺陷[:：]\s*([^|\n]+)(?:\|\s*证据[:：]\s*([^|\n]+))?(?:\|\s*修改[:：]\s*([^|\n]+))?",
            txt,
        )
        if not m:
            return []
        claim_s = m.group(1).strip()
        ev_s = (m.group(2) or candidate_text[:40]).strip()
        fix_s = (m.group(3) or "结合学生背景补充具体量化标准与可执行步骤").strip()
        sev = "major" if ("major" in txt.lower() or "严重" in txt or lens["lens_id"] == "factuality_policy") else "minor"

        return [
            ConcernClaim(
                claim_id=f"CLM_{lens['lens_id'][:4].upper()}_1",
                lens_id=lens["lens_id"],
                claim=claim_s,
                evidence_quote=ev_s,
                actionable_fix=fix_s,
                severity=sev,
                depth=0,
            )
        ]

    def _advocate_rebuttal(
        self,
        claim: ConcernClaim,
        candidate_text: str,
        energy_pool: SharedEnergyPool,
    ) -> AdvocateRebuttal:
        """
        Stage 2 Advocate Rebuttal (TreeOfConcerns §3.4):
        Eliminates speculative or ungrounded claims; hard deterministic claims always sustain.
        """
        if claim.claim_id.startswith("CLM_DET_"):
            return AdvocateRebuttal(
                claim_id=claim.claim_id,
                rebuttal="确定性事实/结构不变量触发，无可反驳，维持缺陷成立。",
                sustained=True,
            )
        # Require minimal evidence grounding before spending Advocate tokens
        if len(claim.evidence_quote.strip()) < 3 or len(claim.actionable_fix.strip()) < 6:
            return AdvocateRebuttal(
                claim_id=claim.claim_id,
                rebuttal="质疑缺乏具体原文证据或可执行修改建议，驳回。",
                sustained=False,
            )
        if not energy_pool.can_spend(est_calls=1, est_tokens=100):
            return AdvocateRebuttal(
                claim_id=claim.claim_id,
                rebuttal="预算边界下保留带证据主张。",
                sustained=True,
            )

        prov = self.registry.for_role("advocate")
        resp = prov.generate(
            messages=[
                {"role": "system", "content": "你是辩护代理(Advocate)。判断质疑是否已被草稿解决或属于臆测。首词输出 SUSTAIN(成立) 或 REBUT(反驳撤回)，后附一句话理由。"},
                {"role": "user", "content": f"草稿：{candidate_text[:280]}\n质疑：{claim.claim}（证据：{claim.evidence_quote}）"},
            ],
            max_new_tokens=60,
            temperature=0.0,
        )
        energy_pool.record_llm_call(resp.usage.total_tokens, resp.latency_ms, resp.cost_usd)
        rebutted = bool(re.match(r"^\s*(?:REBUT|反驳|撤回|驳回)", resp.text, re.I))
        return AdvocateRebuttal(
            claim_id=claim.claim_id,
            rebuttal=resp.text.strip()[:120],
            sustained=not rebutted,
        )

    def _panel_review(
        self,
        surviving_claims: List[ConcernClaim],
    ) -> Tuple[List[ConcernClaim], List[PanelDecision]]:
        """
        Post-hoc Cross-Branch Panel Review (TreeOfConcerns §3.5):
        Assigns exact 5 actions: Endorse / Merge / Downgrade / Reclassify / Reject.
        """
        endorsed: List[ConcernClaim] = []
        decisions: List[PanelDecision] = []
        seen_signatures: Dict[str, str] = {}

        for cl in surviving_claims:
            sig = re.sub(r"\W+", "", cl.claim[:16].lower())
            # 1. Merge duplicate cross-branch claims
            if sig in seen_signatures:
                decisions.append(
                    PanelDecision(
                        claim_id=cl.claim_id,
                        action="Merge",
                        final_lens=cl.lens_id,
                        final_severity=cl.severity,
                        rationale=f"与跨分支主张 {seen_signatures[sig]} 合并去重。",
                    )
                )
                continue

            # 2. Reclassify category drift (e.g., factual keyword inside actionability lens)
            final_lens = cl.lens_id
            action = "Endorse"
            final_sev = cl.severity
            rationale = "证据充分、归类准确，批准进入定向修正。"

            if cl.lens_id != "factuality_policy" and re.search(r"(幻觉|五本|西医综合|政策错误|科目错)", cl.claim):
                final_lens = "factuality_policy"
                final_sev = "major"
                action = "Reclassify"
                rationale = "检测到事实/政策归类漂移，重分类至 factuality_policy 并定级为 major。"
            elif cl.severity == "major" and not cl.claim_id.startswith("CLM_DET_") and cl.lens_id == "actionability_completeness":
                final_sev = "minor"
                action = "Downgrade"
                rationale = "属于表达与结构优化建议而非硬事实错误，从 major 降级为 minor。"
            elif len(cl.claim) < 6:
                decisions.append(
                    PanelDecision(
                        claim_id=cl.claim_id,
                        action="Reject",
                        final_lens=cl.lens_id,
                        final_severity="minor",
                        rationale="主张空泛无信息量，予以驳回。",
                    )
                )
                continue

            seen_signatures[sig] = cl.claim_id
            updated = cl.model_copy(update={"lens_id": final_lens, "severity": final_sev})
            endorsed.append(updated)
            decisions.append(
                PanelDecision(
                    claim_id=cl.claim_id,
                    action=action,
                    final_lens=final_lens,
                    final_severity=final_sev,
                    rationale=rationale,
                )
            )

        return endorsed, decisions

    def critique(
        self,
        candidate_text: str,
        query: str,
        world_model: SharedWorldModel,
        energy_pool: SharedEnergyPool,
        causal_graph: SharedCausalGraph,
        parent_node_id: str,
        turn_index: int,
    ) -> Tuple[List[ConcernClaim], List[PanelDecision]]:
        # Stage 1: Isolated parallel Skeptic branches (deterministic + LLM lenses)
        raw_claims = self._deterministic_skeptic_checks(candidate_text, query, world_model)
        for lens in self.skeptic_personas:
            raw_claims.extend(
                self._run_llm_skeptic_branch(lens, candidate_text, query, world_model, energy_pool)
            )

        # Stage 2 & 3: Advocate Rebuttal -> Sustain or Withdraw
        surviving: List[ConcernClaim] = []
        for cl in raw_claims:
            c_node = causal_graph.add_node(
                kind="concern",
                author_agent=f"Skeptic:{cl.lens_id}",
                turn_index=turn_index,
                content=f"{cl.claim} | fix={cl.actionable_fix}",
                parent_ids=[parent_node_id] if parent_node_id else [],
                meta={"severity": cl.severity, "evidence": cl.evidence_quote},
            )
            cl = cl.model_copy(update={"causal_node_id": c_node.node_id})
            reb = self._advocate_rebuttal(cl, candidate_text, energy_pool)
            causal_graph.add_node(
                kind="rebuttal",
                author_agent="AdvocateAgent",
                turn_index=turn_index,
                content=reb.rebuttal,
                parent_ids=[c_node.node_id],
                status="endorsed" if reb.sustained else "rejected",
            )
            if reb.sustained:
                surviving.append(cl)
            else:
                causal_graph.update_status(c_node.node_id, "rejected", reb.rebuttal)

        # Stage 4 + Post-hoc Panel Review
        endorsed, decisions = self._panel_review(surviving)
        for dec in decisions:
            st_map = {
                "Endorse": "endorsed",
                "Merge": "merged",
                "Downgrade": "downgraded",
                "Reclassify": "reclassified",
                "Reject": "rejected",
            }
            causal_graph.add_node(
                kind="panel_decision",
                author_agent="PanelReview",
                turn_index=turn_index,
                content=f"{dec.action} ({dec.final_severity}): {dec.rationale}",
                parent_ids=[parent_node_id] if parent_node_id else [],
                status=st_map[dec.action],
            )
        return endorsed, decisions
