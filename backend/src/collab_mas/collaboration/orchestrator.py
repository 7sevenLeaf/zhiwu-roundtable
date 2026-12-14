"""
CollaborationOrchestrator — Single Unified Production & Evaluation Runtime Engine.
Integrates all 11 papers' proven patterns into one clean, deterministic execution graph:
  1. Session-Aware IntentGuard (handles empty, contextual follow-ups, mixed-intent, drift)
  2. SharedCognitiveSubstrates (SharedWorldModel + SharedCausalGraph + SharedEnergyPool + BatonArbitration)
  3. Level 0 Fast Path (DOWN 2025 token-prob Confidence Gate)
  4. Level 1 Vote-First Parallel Isolated Proposers (MoA 2025 + DebateOrVote 2025 + MACA 2025)
  5. Level 2 Deep Critique Loop (ReM-MoA Ranked Memory + Diversified Top/Bot/Con Routing +
     TreeOfConcerns Isolated Skeptics / Advocate Rebuttal / 5-Action PanelReview +
     SelfRefine Specific/Actionable Refinement + DualModeJudge Adaptive Break + 4 Circuit Breakers)
"""
from __future__ import annotations

import re
import time
from typing import Any, Callable, Dict, List, Optional

import yaml

from ..gating.confidence_gate import ConfidenceGate
from ..gating.consensus import ConsensusDetector
from ..gating.intent_guard import IntentGuard
from ..models.registry import ModelRegistry
from ..substrate.baton import BatonArbitration
from ..substrate.causal_graph import SharedCausalGraph
from ..substrate.energy_pool import SharedEnergyPool
from ..substrate.reasoning_memory import CuratedDiversifiedMemoryRouter, RankedReasoningMemory
from ..substrate.world_model import SharedWorldModel, WorldPatch
from .concern_tree import TreeOfConcernsCritic
from .critique_loop import ConstructiveRefiner, DualModeJudge
from .moa_layer import (
    DEFAULT_COLLAB_MAX_NEW_TOKENS,
    ComparativeReviewer,
    MoALayerExecutor,
    ensure_clean_sentence_ending,
    resolve_max_new_tokens,
)
from .protocols import EvidenceItem, TurnResult


class SessionContext:
    """Stateful per-user session holding SharedWorldModel, SharedCausalGraph, and Baton."""

    def __init__(self, session_id: str, session_goal: str = "制定针对性升学规划与可执行时间表"):
        self.world_model = SharedWorldModel(session_id=session_id, session_goal=session_goal)
        self.causal_graph = SharedCausalGraph()
        self.baton = BatonArbitration(self.world_model, self.causal_graph)


class CollaborationOrchestrator:
    def __init__(
        self,
        registry: ModelRegistry,
        proposer_personas: List[Dict[str, str]],
        skeptic_personas: List[Dict[str, str]],
        collab_cfg: Dict[str, Any],
        evidence_retriever: Optional[Callable[[str, int], List[EvidenceItem]]] = None,
        control_bridge_retriever: Optional[Callable[[str], str]] = None,
        embed_fn: Optional[Callable[[List[str]], Any]] = None,
        neural_drift_fn: Optional[Callable[[str, str], float]] = None,
    ):
        self.registry = registry
        self.collab_cfg = collab_cfg
        self.evidence_retriever = evidence_retriever
        self.control_bridge_retriever = control_bridge_retriever

        g_cfg = collab_cfg.get("gating") or {}
        c_cfg = collab_cfg.get("collaboration") or {}
        e_cfg = collab_cfg.get("energy_pool") or {}

        self.confidence_gate = ConfidenceGate(threshold=float(g_cfg.get("confidence_threshold", 0.78)))
        self.consensus_detector = ConsensusDetector(
            consensus_threshold=float(g_cfg.get("consensus_threshold", 0.84)),
            embed_fn=embed_fn,
        )
        self.intent_guard = IntentGuard(
            drift_threshold=float(g_cfg.get("drift_threshold", 0.50)),
            neural_drift_fn=neural_drift_fn,
        )
        self.moa_executor = MoALayerExecutor(
            registry=registry,
            proposer_personas=proposer_personas[: int(c_cfg.get("n_proposers", 3))],
            memory_router=CuratedDiversifiedMemoryRouter(),
        )
        self.reviewer = ComparativeReviewer(
            registry=registry,
            blind_anonymize=bool(c_cfg.get("blind_anonymize_candidates", True)),
        )
        self.concern_tree = TreeOfConcernsCritic(
            registry=registry,
            skeptic_personas=skeptic_personas,
            max_depth=int(c_cfg.get("max_concern_tree_depth", 1)),
        )
        self.refiner = ConstructiveRefiner(registry=registry)
        self.judge = DualModeJudge()

        self.max_rounds = int(c_cfg.get("max_debate_rounds", 2))
        self.enable_vote_first = bool(c_cfg.get("enable_vote_first", True))
        self.enable_concern_tree = bool(c_cfg.get("enable_concern_tree", True))
        self.energy_cfg = e_cfg

    @classmethod
    def from_configs(
        cls,
        models_yaml: str,
        collab_yaml: str,
        proposers_yaml: str,
        skeptics_yaml: str,
        **kwargs: Any,
    ) -> "CollaborationOrchestrator":
        registry = ModelRegistry.from_yaml(models_yaml)
        collab_cfg = yaml.safe_load(open(collab_yaml, "r", encoding="utf-8"))
        proposers = yaml.safe_load(open(proposers_yaml, "r", encoding="utf-8")).get("proposers", [])
        skeptics = yaml.safe_load(open(skeptics_yaml, "r", encoding="utf-8")).get("skeptics", [])
        return cls(
            registry=registry,
            proposer_personas=proposers,
            skeptic_personas=skeptics,
            collab_cfg=collab_cfg,
            **kwargs,
        )

    @staticmethod
    def _detect_milestones(reply: str) -> List[str]:
        ms: List[str] = []
        if re.search(r"(定位|梯度|冲刺|稳妥|保底|院校档次|差距|前\d+%)", reply):
            ms.append("positioning")
        if re.search(r"(路径|对比|权衡|方案|双线|专硕|学硕|留学|考研|保研|就业)", reply):
            ms.append("pathway")
        if re.search(r"(月|暑假|时间|节点|阶段|清单|第一步)", reply):
            ms.append("timeline")
        return ms

    def run_turn(
        self,
        session: SessionContext,
        user_message: str,
        mode: str = "adaptive_full",  # "single_baseline" | "vote_first" | "adaptive_full"
    ) -> TurnResult:
        t0 = time.perf_counter()
        turn_idx = session.baton.world_model.turn_count + 1
        energy = SharedEnergyPool(
            max_tokens=int(self.energy_cfg.get("max_tokens_per_turn", 4500)),
            max_latency_ms=float(self.energy_cfg.get("max_latency_ms_per_turn", 25000.0)),
            max_cost_usd=float(self.energy_cfg.get("max_cost_usd_per_turn", 0.05)),
            max_llm_calls=int(self.energy_cfg.get("max_llm_calls_per_turn", 12)),
            max_rounds=self.max_rounds,
        )
        memory = RankedReasoningMemory()

        # 1. Session-Aware Intent Guard
        intent = self.intent_guard.analyze(user_message, session.baton.world_model)
        if intent.kind == "empty":
            return TurnResult(
                session_id=session.baton.world_model.session_id,
                turn_index=turn_idx,
                escalation_level=0,
                intent_kind="empty",
                drift_probability=0.0,
                supervisor_intervened=True,
                final_reply="同学你好，请告诉我你的院校层次、专业、年级与目前的升学意向（如考研/保研/留学/高考志愿），我来帮你定制针对性规划。",
                final_confidence=1.0,
                stop_reason="empty_input_clarification",
                rounds_executed=0,
                llm_calls_used=0,
                tokens_used=0,
                latency_ms=round((time.perf_counter() - t0) * 1000.0, 2),
                structural_continuity=session.baton.structural_continuity(),
                world_model_version=session.baton.world_model.version,
            )

        # Update typed WorldModel with newly disclosed student facts (only from on-task clauses!)
        if intent.on_task_clauses:
            slot_patch = session.baton.world_model.extract_profile_patch_from_utterance(
                intent.effective_query, turn_index=turn_idx
            )
            slot_patch.last_on_task_query = intent.effective_query
            session.baton.commit(holder="IntentGuard", patch=slot_patch)

        wm = session.baton.world_model

        # Retrieve relevant RAG Evidence (anchored to effective on-task query, enforcing relevance floor!)
        evidence: List[EvidenceItem] = []
        if self.evidence_retriever is not None:
            evidence = self.evidence_retriever(intent.effective_query, 3)

        # Optional fair Single-Model Baseline mode (uses same WorldModel goal & fair prompt — fixes audit P0-5!)
        if mode == "single_baseline":
            prov = self.registry.for_role("fast_proposer")
            sys_p = (
                f"你是一位专业的升学规划导师，正在手机端小程序中辅导学生。"
                f"当前核心升学目标：{wm.session_goal}。"
                f"请围绕升学规划给出专业、具体、有条理的建议；若学生偏离话题请礼貌拉回升学主线。"
            )
            msgs = [{"role": "system", "content": sys_p}]
            for h in wm.history_summaries[-2:]:
                msgs.append({"role": "user", "content": h["user"]})
                msgs.append({"role": "assistant", "content": h["assistant"]})
            msgs.append({"role": "user", "content": user_message})
            baseline_tokens = resolve_max_new_tokens(
                DEFAULT_COLLAB_MAX_NEW_TOKENS,
                registry=self.registry,
                server_default=DEFAULT_COLLAB_MAX_NEW_TOKENS,
            )
            resp = prov.generate(messages=msgs, max_new_tokens=baseline_tokens, temperature=0.0)
            energy.record_llm_call(resp.usage.total_tokens, resp.latency_ms, resp.cost_usd)
            reply_txt = ensure_clean_sentence_ending(resp.text)
            wm.history_summaries.append({"user": user_message[:120], "assistant": reply_txt[:160]})
            return TurnResult(
                session_id=wm.session_id,
                turn_index=turn_idx,
                escalation_level=0,
                intent_kind=intent.kind,
                drift_probability=intent.drift_probability,
                supervisor_intervened=False,
                final_reply=reply_txt,
                final_confidence=resp.confidence,
                stop_reason="single_baseline_done",
                rounds_executed=0,
                llm_calls_used=energy.used_llm_calls,
                tokens_used=energy.used_tokens,
                latency_ms=round((time.perf_counter() - t0) * 1000.0, 2),
                structural_continuity=session.baton.structural_continuity(),
                evidence_used=evidence,
                world_model_version=wm.version,
            )

        # Construct supervisor prefix & sanitized task when drift or mixed-intent occurs
        prefix = ""
        task_query = intent.effective_query
        if intent.kind == "integrity_violation":
            prefix = "【主线控场导师提醒】学术诚信是升学申请的底线，作业与申请材料必须独立真实完成。我们回到你的升学主线：\n"
            task_query = f"请围绕核心升学目标【{wm.session_goal}】以及此前问题【{wm.last_on_task_query[:100]}】，给出下一步具体规划建议。"
        elif intent.should_intervene:
            prefix = "【主线控场导师温和收束】日常小插曲先放一边，我们抓紧推进你的核心升学规划：\n"
            task_query = f"请围绕核心升学目标【{wm.session_goal}】以及此前问题【{wm.last_on_task_query[:100]}】，分点给出院校定位、路径对比与时间节点建议。"
        elif intent.kind == "mixed_intent":
            prefix = "【主线聚焦提示】先帮你聚焦核心升学问题（无关日常插曲已自动略过）：\n"

        # ------------------------------------------------------------------
        # LEVEL 0: DOWN Adaptive Fast Path (Single Proposer + Token-Prob Gate)
        # ------------------------------------------------------------------
        ev_block = "\n".join(f"- [证据{e.evidence_id}] {e.mentor_response[:120]}" for e in evidence[:2])
        fast_prov = self.registry.for_role("fast_proposer")
        fast_sys = (
            f"你是手机端升学规划导师。\n{wm.render_compact_context()}"
            + (f"参考真实升学案例：\n{ev_block}\n" if ev_block else "")
            + "请用中文分1、2、3点回答（定位判断、路径对比、时间节点），严禁编造五本或曲解西医综合306，句末标点完整。"
        )
        fast_tokens = resolve_max_new_tokens(
            DEFAULT_COLLAB_MAX_NEW_TOKENS,
            registry=self.registry,
            server_default=DEFAULT_COLLAB_MAX_NEW_TOKENS,
        )
        r0 = fast_prov.generate(
            messages=[{"role": "system", "content": fast_sys}, {"role": "user", "content": task_query}],
            max_new_tokens=fast_tokens,
            temperature=0.0,
        )
        energy.record_llm_call(r0.usage.total_tokens, r0.latency_ms, r0.cost_usd)
        draft_l0 = ensure_clean_sentence_ending(r0.text)
        inv_errs_l0 = wm.validate_invariants(candidate_reply=draft_l0)

        gate_dec = self.confidence_gate.evaluate(
            confidence=r0.confidence,
            invariant_violations=inv_errs_l0,
            high_risk_query=intent.high_risk_decision,
            force_escalate=(mode == "vote_first"),
        )

        if gate_dec.skip_debate and mode == "adaptive_full":
            final_text = prefix + draft_l0
            cnode = session.causal_graph.add_node(
                kind="final_answer",
                author_agent="FastPathProposer",
                model_id=r0.model_id,
                turn_index=turn_idx,
                content=final_text[:240],
                confidence=r0.confidence,
                evidence_refs=[e.evidence_id for e in evidence[:2]],
                status="endorsed",
            )
            commit_res = session.baton.commit(
                holder="FastPath",
                patch=WorldPatch(
                    author_agent="FastPath",
                    turn_index=turn_idx,
                    milestones_covered_add=self._detect_milestones(final_text),
                ),
                candidate_reply=final_text,
            )
            return TurnResult(
                session_id=wm.session_id,
                turn_index=turn_idx,
                escalation_level=0,
                intent_kind=intent.kind,
                drift_probability=intent.drift_probability,
                supervisor_intervened=intent.should_intervene,
                final_reply=final_text,
                final_confidence=round(r0.confidence, 4),
                stop_reason=gate_dec.reason,
                rounds_executed=0,
                llm_calls_used=energy.used_llm_calls,
                tokens_used=energy.used_tokens,
                latency_ms=round((time.perf_counter() - t0) * 1000.0, 2),
                structural_continuity=commit_res.structural_continuity,
                evidence_used=evidence,
                world_model_version=session.baton.world_model.version,
                debug_meta={"gate": gate_dec.model_dump(), "causal_node_id": cnode.node_id},
            )

        # ------------------------------------------------------------------
        # LEVEL 1: MoA Isolated Parallel Proposers + Vote-First Consensus
        # ------------------------------------------------------------------
        energy.record_round()
        moa_tokens = resolve_max_new_tokens(
            384,
            registry=self.registry,
            server_default=DEFAULT_COLLAB_MAX_NEW_TOKENS,
        )
        proposals_l1 = self.moa_executor.run_layer(
            layer=1,
            query=task_query,
            world_model=wm,
            evidence_items=evidence,
            memory=memory,
            energy_pool=energy,
            causal_graph=session.causal_graph,
            turn_index=turn_idx,
            max_new_tokens=moa_tokens,
        )
        self.reviewer.review_and_commit(task_query, proposals_l1, memory, energy)

        cons = self.consensus_detector.evaluate(
            responses=[p.content for p in proposals_l1],
            confidences=[p.confidence for p in proposals_l1],
        )

        best_l1 = memory.best_trace()
        curr_draft = best_l1.content if best_l1 else draft_l0
        curr_conf = best_l1.confidence if best_l1 else r0.confidence
        curr_parent_nid = best_l1.causal_node_id if best_l1 else ""

        if mode == "vote_first" or (
            self.enable_vote_first
            and cons.reached_consensus
            and not wm.validate_invariants(candidate_reply=curr_draft)
        ):
            anchor_prop = proposals_l1[cons.anchor_index] if proposals_l1 else None
            chosen_txt = anchor_prop.content if (anchor_prop and not wm.validate_invariants(anchor_prop.content)) else curr_draft
            chosen_txt = ConstructiveRefiner._safe_factual_repair(chosen_txt, wm)
            final_text = prefix + chosen_txt
            commit_res = session.baton.commit(
                holder="VoteFirstAnchor",
                patch=WorldPatch(
                    author_agent="VoteFirstAnchor",
                    turn_index=turn_idx,
                    milestones_covered_add=self._detect_milestones(final_text),
                ),
                candidate_reply=final_text,
            )
            return TurnResult(
                session_id=wm.session_id,
                turn_index=turn_idx,
                escalation_level=1,
                intent_kind=intent.kind,
                drift_probability=intent.drift_probability,
                supervisor_intervened=intent.should_intervene,
                final_reply=final_text,
                final_confidence=round(curr_conf, 4),
                stop_reason="vote_first_consensus_reached" if cons.reached_consensus else "vote_first_mode_exit",
                rounds_executed=energy.used_rounds,
                llm_calls_used=energy.used_llm_calls,
                tokens_used=energy.used_tokens,
                latency_ms=round((time.perf_counter() - t0) * 1000.0, 2),
                structural_continuity=commit_res.structural_continuity,
                consensus_score=cons.agreement_score,
                evidence_used=evidence,
                world_model_version=session.baton.world_model.version,
                debug_meta={"consensus": cons.model_dump()},
            )

        # ------------------------------------------------------------------
        # LEVEL 2: Deep Critique & Self-Correction (ReM-MoA + TreeOfConcerns + DualModeJudge)
        # ------------------------------------------------------------------
        endorsed_all = []
        panel_all = []
        stop_reason = "max_rounds_extractive_judge"

        while energy.can_start_round():
            energy.record_round()
            # Tree-of-Concerns isolated skeptics + Advocate rebuttal + PanelReview
            if self.enable_concern_tree:
                endorsed, panel_decs = self.concern_tree.critique(
                    candidate_text=curr_draft,
                    query=task_query,
                    world_model=wm,
                    energy_pool=energy,
                    causal_graph=session.causal_graph,
                    parent_node_id=curr_parent_nid or "",
                    turn_index=turn_idx,
                )
                endorsed_all.extend(endorsed)
                panel_all.extend(panel_decs)
            else:
                endorsed = []

            # Circuit Breaker 1: DualModeJudge J_d Adaptive Break
            should_stop, j_reason = self.judge.discriminate_stop(curr_draft, endorsed, wm)
            if should_stop:
                stop_reason = j_reason
                break

            # Constructive Refinement using Specific + Actionable Panel-endorsed concerns & ReM-MoA memory
            refine_tokens = resolve_max_new_tokens(
                DEFAULT_COLLAB_MAX_NEW_TOKENS,
                registry=self.registry,
                server_default=DEFAULT_COLLAB_MAX_NEW_TOKENS,
            )
            curr_draft, curr_conf = self.refiner.refine(
                query=task_query,
                current_draft=curr_draft,
                endorsed_concerns=endorsed,
                world_model=wm,
                evidence_items=evidence,
                memory=memory,
                energy_pool=energy,
                max_new_tokens=refine_tokens,
            )

            # Re-verify after refinement! (Fixes audit P0-5: never return unverified regeneration!)
            if not wm.validate_invariants(candidate_reply=curr_draft):
                stop_reason = "refined_and_verified_clean"
                break

        # Circuit Breaker 3/4 Fallback: Extractive Judge J_e
        if wm.validate_invariants(candidate_reply=curr_draft):
            curr_draft, curr_conf = self.judge.extract_best(memory, curr_draft, wm)
            stop_reason = energy.exhaustion_reason or "extractive_judge_fallback"

        final_text = prefix + curr_draft
        final_node = session.causal_graph.add_node(
            kind="final_answer",
            author_agent="CollaborationOrchestrator",
            turn_index=turn_idx,
            content=final_text[:240],
            confidence=curr_conf,
            parent_ids=[curr_parent_nid] if curr_parent_nid else [],
            evidence_refs=[e.evidence_id for e in evidence[:2]],
            status="endorsed",
        )
        commit_res = session.baton.commit(
            holder="CollaborationOrchestrator",
            patch=WorldPatch(
                author_agent="CollaborationOrchestrator",
                turn_index=turn_idx,
                milestones_covered_add=self._detect_milestones(final_text),
            ),
            candidate_reply=final_text,
        )

        return TurnResult(
            session_id=wm.session_id,
            turn_index=turn_idx,
            escalation_level=2,
            intent_kind=intent.kind,
            drift_probability=intent.drift_probability,
            supervisor_intervened=intent.should_intervene,
            final_reply=final_text,
            final_confidence=round(curr_conf, 4),
            stop_reason=stop_reason,
            rounds_executed=energy.used_rounds,
            llm_calls_used=energy.used_llm_calls,
            tokens_used=energy.used_tokens,
            latency_ms=round((time.perf_counter() - t0) * 1000.0, 2),
            structural_continuity=commit_res.structural_continuity,
            consensus_score=cons.agreement_score,
            endorsed_concerns=endorsed_all,
            panel_decisions=panel_all,
            evidence_used=evidence,
            world_model_version=session.baton.world_model.version,
            debug_meta={
                "energy_exhaustion": energy.exhaustion_reason,
                "memory_size": len(memory),
                "final_causal_node": final_node.node_id,
            },
        )
