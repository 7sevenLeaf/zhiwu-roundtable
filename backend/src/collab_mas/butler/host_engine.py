"""Unified Butler Host Agent (`ButlerHostAgent` — 主持人 = 管家 Agent).

Serves as the central backend orchestration kernel uniting all 12 research modules
and 6 architectural gap fixes on top of pluggable `DomainPack` definitions:
  1. Hierarchical 5-layer Interviewee Persona (`persona_model.py`)
  2. Controllable Simulated Interviewee + 5-dim Fidelity Audit (`interviewee_engine.py`)
  3. Structured 9-facet Butler/Host Persona + Constraint Guard (`host_persona.py`)
  4. 9-dim Host Capability Evaluator & Benchmark (`host_evaluator.py`)
  5–6. Traceable Versioned Memory + Conflict Retention/Resolution + Forgetting (`traceable_memory.py`)
  7. Layered State Transition Drift Detector & Auto-Repairer (`drift_detector.py`)
  8. 5-Threat Security Guard + RBAC Role Access Controller (`security_guard.py`)
  9. Information-Gain POMDP Interview Planner (`pomdp_planner.py`)
  10. Multi-Agent Full-Action & Speaker Fairness Scheduler (`action_scheduler.py`)
  11. Dynamic Communication Topology Optimizer & Selective Sharing (`comm_topology.py`)
  12. Shared Interaction State Graph & Coordination Process Controller (`interaction_state_graph.py`)
  + Advice Verifiability Evaluator (`verifiability_eval.py`) & Structured Dataset Builder (`dataset_builder.py`)
"""
from __future__ import annotations

from typing import Any

from pydantic import BaseModel, ConfigDict, Field

from ..domains import DomainPack, get_domain_registry
from .action_scheduler import ActionDecisionRecord, ButlerActionScheduler
from .comm_topology import CommunicationTopologyOptimizer, TopologySnapshot
from .dataset_builder import StructuredDatasetBuilder
from .drift_detector import BehaviorDriftDetector, DriftAuditRecord, DriftAutoRepairer
from .host_evaluator import HostCapabilityEvaluator, HostEvaluationReport
from .host_persona import ButlerHostPersona, HostCapabilityConstraintGuard, default_host_persona
from .interaction_state_graph import InteractionStateGraph
from .interviewee_engine import (
    BehavioralFidelityEvaluator,
    IntervieweeSimulator,
    SimulatedFollowUpResult,
)
from .persona_model import (
    HierarchicalIntervieweePersona,
    build_interviewee_from_world_and_persona,
    encode_persona_profile,
)
from .pomdp_planner import InterviewBeliefState, POMDPInterviewPlanner
from .security_guard import ButlerSecurityGuard, InputTrustAssessment, RoleAccessController
from .traceable_memory import (
    TraceableMemoryManager,
    TraceableMemoryStore,
    sync_world_profile_to_traceable_memory,
)
from .verifiability_eval import AdviceVerifiabilityEvaluator, VerifiabilityAuditReport


class ButlerPreTurnBundle(BaseModel):
    """Structured output produced by ButlerHostAgent before mentor generation."""

    model_config = ConfigDict(extra="forbid")

    host_id: str
    domain_pack_id: str
    security: InputTrustAssessment
    interviewee_persona: dict[str, Any] = Field(default_factory=dict)
    persona_feature_fingerprint: str = ""
    memory_sync_events: list[dict[str, Any]] = Field(default_factory=list)
    memory_summary: dict[str, Any] = Field(default_factory=dict)
    action_decision: ActionDecisionRecord
    topology: TopologySnapshot


class ButlerPostTurnBundle(BaseModel):
    """Structured output produced by ButlerHostAgent after mentor/host generation."""

    model_config = ConfigDict(extra="forbid")

    state_graph_metrics: dict[str, Any] = Field(default_factory=dict)
    graph_open_conflicts: list[dict[str, Any]] = Field(default_factory=list)
    drift_audits: list[DriftAuditRecord] = Field(default_factory=list)
    verifiability: VerifiabilityAuditReport
    host_evaluation: HostEvaluationReport
    output_security_passed: bool = True
    memory_summary: dict[str, Any] = Field(default_factory=dict)


class ButlerHostAgent:
    """Central Butler/Host (主持人 = 管家) orchestration kernel."""

    def __init__(
        self,
        *,
        host_persona: ButlerHostPersona | None = None,
        domain_pack: DomainPack | None = None,
    ) -> None:
        self.host_persona: ButlerHostPersona = host_persona or default_host_persona()
        reg = get_domain_registry()
        if domain_pack is not None:
            self.domain_pack = domain_pack
        else:
            dom_id = self.host_persona.domain_pack_id
            self.domain_pack = reg.get(dom_id) if reg.has(dom_id) else reg.get("academic_planning")

        self.acl = RoleAccessController()
        self.security_guard = ButlerSecurityGuard(acl=self.acl)
        self.host_guard = HostCapabilityConstraintGuard(self.host_persona)
        self.fidelity_evaluator = BehavioralFidelityEvaluator()
        self.interviewee_simulator = IntervieweeSimulator(fidelity_evaluator=self.fidelity_evaluator)
        self.host_evaluator = HostCapabilityEvaluator()
        self.drift_detector = BehaviorDriftDetector()
        self.drift_repairer = DriftAutoRepairer()
        self.pomdp_planner = POMDPInterviewPlanner()
        self.action_scheduler = ButlerActionScheduler(planner=self.pomdp_planner)
        self.topology_optimizer = CommunicationTopologyOptimizer(acl=self.acl)
        self.verifiability_evaluator = AdviceVerifiabilityEvaluator()
        self.dataset_builder = StructuredDatasetBuilder()

    def set_host_persona(self, persona: ButlerHostPersona) -> ButlerHostPersona:
        self.host_persona = persona.model_copy(deep=True)
        self.host_guard = HostCapabilityConstraintGuard(self.host_persona)
        reg = get_domain_registry()
        if reg.has(self.host_persona.domain_pack_id):
            self.domain_pack = reg.get(self.host_persona.domain_pack_id)
        return self.host_persona

    def memory_manager_for_world(self, world: Any) -> TraceableMemoryManager:
        """Bind a TraceableMemoryManager directly to SharedWorldModel.traceable_memory."""
        raw = getattr(world, "traceable_memory", None)
        if isinstance(raw, TraceableMemoryStore):
            store = raw
        elif isinstance(raw, dict) and raw:
            store = TraceableMemoryStore.model_validate(raw)
        else:
            store = TraceableMemoryStore()
        if hasattr(world, "traceable_memory"):
            world.traceable_memory = store.model_dump()
        return TraceableMemoryManager(store=store)

    def state_graph_for_world(self, world: Any) -> InteractionStateGraph:
        raw = getattr(world, "interaction_graph", None)
        if isinstance(raw, InteractionStateGraph):
            return raw
        if isinstance(raw, dict) and raw:
            return InteractionStateGraph.model_validate(raw)
        return InteractionStateGraph(session_id=str(getattr(world, "session_id", "") or ""))

    def pre_turn_process(
        self,
        *,
        raw_message: str,
        world: Any,
        mentors: list[Any],
        topic: str | None = None,
        utterance_id: str = "",
        round_index: int = 1,
        scheduler_mode: str = "dynamic",
        open_conflicts_count: int = 0,
        query_complexity: float = 0.5,
        token_budget_pressure: float = 0.2,
        student_distress_level: float = 0.0,
        remaining_turns: int = 4,
        has_simulated_student: bool = False,
        last_speaker_role: str = "student",
    ) -> ButlerPreTurnBundle:
        """Execute Stage A of Butler Host control: security -> traceable memory -> POMDP -> action -> topology."""
        # 1. Security input trust assessment
        sec = self.security_guard.inspect_input(raw_message, actor_id="student")
        if hasattr(world, "security_events") and sec.events:
            world.security_events = [
                *list(getattr(world, "security_events", None) or []),
                *(e.model_dump() for e in sec.events),
            ][-50:]

        # 2. Traceable memory sync (gated by security trust assessment!)
        mem_mgr = self.memory_manager_for_world(world)
        sync_events: list[dict[str, Any]] = []
        if sec.memory_write_allowed:
            sync_events = sync_world_profile_to_traceable_memory(
                mem_mgr,
                profile=getattr(world, "profile", None),
                context_ledger=getattr(world, "context_ledger", None),
                utterance_id=utterance_id,
                turn_index=int(getattr(world, "turn_count", 0) or 0),
                source="user_confirmed",
            )
            if topic and topic not in {"foreign", "integrity"}:
                mem_mgr.write(
                    tier="short_term_session",
                    slot_key="active_topic",
                    value=topic,
                    text=f"当前访谈议题：{topic}",
                    owner_id="shared",
                    subject_id="session",
                    source="user_confirmed",
                    source_ref=utterance_id,
                    turn_index=int(getattr(world, "turn_count", 0) or 0),
                    salience=0.80,
                )
        if hasattr(world, "traceable_memory"):
            world.traceable_memory = mem_mgr.store.model_dump()
        if hasattr(world, "butler_host_id"):
            world.butler_host_id = self.host_persona.host_id
        if hasattr(world, "domain_pack_id"):
            world.domain_pack_id = self.domain_pack.domain_id

        # 3. 5-layer Interviewee Persona representation & feature encoding
        interviewee = build_interviewee_from_world_and_persona(
            persona_id=f"stu_{getattr(world, 'session_id', 'session')}",
            profile=getattr(world, "profile", None),
            context_ledger=getattr(world, "context_ledger", None),
            goal=str(getattr(world, "session_goal", "") or ""),
            topic=str(topic or getattr(world, "active_topic", "") or ""),
            open_questions=list(getattr(world, "open_questions", None) or []),
            emotion_value=float(getattr(getattr(world, "student_emotion", None), "value", 5.0) or 5.0),
            emotion_4d=getattr(world, "student_emotion_4d", None),
            turn_index=int(getattr(world, "turn_count", 0) or 0),
        )
        feat_vec = encode_persona_profile(interviewee)

        # 4. Build POMDP belief state & schedule full multi-agent action + speaker
        slot_confs = {
            r.slot_key: r.confidence
            for r in mem_mgr.store.records
            if r.status in {"verified", "candidate"}
        }
        missing_slots = (
            world.profile.missing_required_slots()
            if hasattr(getattr(world, "profile", None), "missing_required_slots")
            else []
        )
        recent_acts = [
            str(d.get("chosen_action") or "")
            for d in (getattr(world, "action_decision_log", None) or [])[-5:]
            if isinstance(d, dict) and d.get("chosen_action")
        ]
        target_topics = list(getattr(world, "selected_topics", None) or []) or list(
            self.domain_pack.candidate_agenda_topics[:4]
        )
        covered_topics = list(getattr(world, "milestones_covered", None) or [])
        if topic and topic not in covered_topics:
            covered_topics = [*covered_topics, topic]

        belief = InterviewBeliefState(
            turn_index=max(1, int(getattr(world, "turn_count", 1) or 1)),
            current_topic=str(topic or getattr(world, "active_topic", "") or ""),
            target_topics=target_topics,
            covered_topics=covered_topics,
            missing_slots=missing_slots,
            slot_confidences=slot_confs,
            open_questions=list(getattr(world, "open_questions", None) or []),
            open_conflicts_count=open_conflicts_count + len(mem_mgr.store.open_conflicts()),
            remaining_turns=max(1, int(remaining_turns)),
            total_turns_budget=max(2, self.host_persona.time_control_policy.max_turns_default),
            remaining_time_ratio=max(0.1, min(1.0, 1.0 - token_budget_pressure)),
            student_distress_level=max(0.0, min(1.0, float(student_distress_level))),
            recent_actions=recent_acts,
            last_speaker_role=last_speaker_role,
            has_simulated_student=has_simulated_student,
        )

        mentor_dicts = [self._mentor_to_dict(m) for m in mentors]
        spoken_counts: dict[str, int] = {}
        for rec in getattr(world, "speech_log", None) or []:
            rid = getattr(rec, "role_id", None)
            if rid:
                spoken_counts[str(rid)] = spoken_counts.get(str(rid), 0) + 1

        action_decision = self.action_scheduler.decide_next_action(
            belief=belief,
            mentors=mentor_dicts,
            spoken_counts=spoken_counts,
            host_id=self.host_persona.host_id,
            host_name=self.host_persona.cn_name,
            round_index=round_index,
            scheduler_mode=scheduler_mode,
        )
        if hasattr(world, "action_decision_log"):
            world.action_decision_log = [
                *list(getattr(world, "action_decision_log", None) or []),
                action_decision.model_dump(),
            ][-40:]

        # 5. Dynamic communication topology optimization & selective sharing views
        topology = self.topology_optimizer.optimize(
            host_id=self.host_persona.host_id,
            student_id="student",
            mentors=mentor_dicts,
            topic=str(topic or ""),
            round_index=round_index,
            open_conflicts_count=belief.open_conflicts_count,
            query_complexity=query_complexity,
            token_budget_pressure=token_budget_pressure,
        )
        if hasattr(world, "topology_history"):
            world.topology_history = [
                *list(getattr(world, "topology_history", None) or []),
                topology.model_dump(),
            ][-30:]

        return ButlerPreTurnBundle(
            host_id=self.host_persona.host_id,
            domain_pack_id=self.domain_pack.domain_id,
            security=sec,
            interviewee_persona=interviewee.model_dump(),
            persona_feature_fingerprint=feat_vec.stability_fingerprint,
            memory_sync_events=sync_events,
            memory_summary=mem_mgr.store.summary(),
            action_decision=action_decision,
            topology=topology,
        )

    def post_turn_process(
        self,
        *,
        world: Any,
        topic: str,
        raw_message: str,
        segments: list[dict[str, Any]],
        evidence_catalog: dict[str, dict[str, Any]],
        host_synthesis: str = "",
        open_questions: list[str] | None = None,
        conflicts: list[dict[str, Any]] | None = None,
        action_tasks: list[str] | None = None,
        student_distressed: bool = False,
    ) -> ButlerPostTurnBundle:
        """Execute Stage B of Butler Host control: state graph -> drift audit -> verifiability -> host 9-dim eval."""
        turn_idx = max(1, int(getattr(world, "turn_count", 1) or 1))

        # 1. Incremental InteractionStateGraph ingestion
        state_graph = self.state_graph_for_world(world)
        graph_metrics = state_graph.ingest_turn(
            turn_index=turn_idx,
            topic=topic or "general",
            student_message=raw_message,
            host_id=self.host_persona.host_id,
            segments=segments,
            verified_facts=list(getattr(world, "verified_facts", None) or []),
            open_questions=list(open_questions or getattr(world, "open_questions", None) or []),
            conflicts=conflicts,
            action_tasks=action_tasks,
        )
        graph_conflicts = state_graph.detect_graph_conflicts()
        if hasattr(world, "interaction_graph"):
            world.interaction_graph = state_graph.model_dump()

        # 2. Drift detection for Butler/Host & mentors + output security validation
        drift_audits: list[DriftAuditRecord] = []
        output_sec_ok = True
        if host_synthesis.strip():
            host_drift = self.drift_detector.evaluate_host_drift(
                host_persona=self.host_persona,
                host_utterance=host_synthesis,
                turn_index=turn_idx,
                interview_goal=str(getattr(world, "session_goal", "") or ""),
            )
            drift_audits.append(host_drift)
            out_chk = self.security_guard.validate_output(host_synthesis, actor_id=self.host_persona.host_id)
            if not out_chk.passed:
                output_sec_ok = False
                if hasattr(world, "security_events"):
                    world.security_events = [
                        *list(getattr(world, "security_events", None) or []),
                        *(e.model_dump() for e in out_chk.events),
                    ][-50:]

        for seg in segments:
            seg_txt = str(seg.get("text") or "")
            out_chk = self.security_guard.validate_output(seg_txt, actor_id=str(seg.get("speaker") or "mentor"))
            if not out_chk.passed:
                output_sec_ok = False

        if hasattr(world, "drift_audit_log") and drift_audits:
            world.drift_audit_log = [
                *list(getattr(world, "drift_audit_log", None) or []),
                *(d.model_dump() for d in drift_audits),
            ][-40:]

        # 3. Advice verifiability audit
        prof_dict = (
            world.profile.model_dump()
            if hasattr(getattr(world, "profile", None), "model_dump")
            else {}
        )
        verifiability = self.verifiability_evaluator.evaluate(
            advice_items=segments,
            evidence_catalog=evidence_catalog,
            student_profile=prof_dict,
            student_goal=str(getattr(world, "session_goal", "") or raw_message),
        )

        # 4. 9-dimension Host Capability evaluation
        host_lines = [host_synthesis] if host_synthesis.strip() else [str(s.get("text") or "") for s in segments[:1]]
        slots_filled = sum(
            1
            for k in ("school_tier", "major", "grade", "gpa", "available_weekly_hours", "completed_courses")
            if prof_dict.get(k) not in (None, "", [])
        )
        host_eval = self.host_evaluator.evaluate(
            host_persona=self.host_persona,
            interview_goal=str(getattr(world, "session_goal", "") or raw_message),
            host_utterances=host_lines,
            interviewee_utterances=[raw_message],
            target_topics=list(getattr(world, "selected_topics", None) or [topic or "综合规划"]),
            covered_topics=list(getattr(world, "milestones_covered", None) or [topic or "综合规划"]),
            slots_filled=slots_filled,
            slots_needed=5,
            summary_text=host_synthesis or " ".join(str(s.get("text") or "")[:120] for s in segments[:2]),
            confirmed_facts=list(getattr(world, "verified_facts", None) or []),
            student_distressed=student_distressed,
        )
        if hasattr(world, "host_eval_history"):
            world.host_eval_history = [
                *list(getattr(world, "host_eval_history", None) or []),
                host_eval.model_dump(),
            ][-20:]

        # 5. Record episodic turn memory
        mem_mgr = self.memory_manager_for_world(world)
        if host_synthesis.strip():
            mem_mgr.write(
                tier="task_memory",
                slot_key=f"turn_{turn_idx}_summary",
                value=host_synthesis[:180],
                text=f"第{turn_idx}轮管家收敛：{host_synthesis[:240]}",
                owner_id="host_butler",
                subject_id="session",
                source="mentor_statement",
                turn_index=turn_idx,
                confidence=0.82,
                salience=0.75,
            )
            if hasattr(world, "traceable_memory"):
                world.traceable_memory = mem_mgr.store.model_dump()

        return ButlerPostTurnBundle(
            state_graph_metrics=graph_metrics,
            graph_open_conflicts=graph_conflicts,
            drift_audits=drift_audits,
            verifiability=verifiability,
            host_evaluation=host_eval,
            output_security_passed=output_sec_ok,
            memory_summary=mem_mgr.store.summary(),
        )

    def generate_simulated_interviewee_followup(
        self,
        persona: HierarchicalIntervieweePersona,
        *,
        previous_advice: str = "",
        open_questions: list[str] | None = None,
        topic: str = "",
        turn_index: int = 2,
        prior_utterances: list[str] | None = None,
        llm_provider: Any = None,
        use_llm: bool = False,
    ) -> SimulatedFollowUpResult:
        """Delegate persona-conditioned simulated student follow-up + 5-dim fidelity audit."""
        return self.interviewee_simulator.generate_followup(
            persona,
            previous_advice=previous_advice,
            open_questions=open_questions,
            topic=topic,
            turn_index=turn_index,
            prior_utterances=prior_utterances,
            llm_provider=llm_provider,
            use_llm=use_llm,
        )

    def architecture_manifest(self) -> dict[str, Any]:
        """Expose live architectural manifest verifying all 12 research points & 6 gap resolutions."""
        return {
            "architecture_version": "4.0.0",
            "paradigm": "butler_host_kernel_with_pluggable_domain_packs",
            "host_is_butler": True,
            "active_host": self.host_persona.model_dump(),
            "active_domain_pack": self.domain_pack.summary(),
            "available_domain_packs": get_domain_registry().list_packs(),
            "research_points_coverage": [
                {"id": 1, "name": "被访者画像分层表征与个体特征建模", "module": "collab_mas.butler.persona_model"},
                {"id": 2, "name": "被访者可控生成与五维行为忠实度评价", "module": "collab_mas.butler.interviewee_engine"},
                {"id": 3, "name": "主持人（管家）画像与角色能力建模", "module": "collab_mas.butler.host_persona"},
                {"id": 4, "name": "主持人（管家）九维访谈能力评价与策略生成", "module": "collab_mas.butler.host_evaluator"},
                {"id": 5, "name": "长短期五层记忆组织与动态联合检索", "module": "collab_mas.butler.traceable_memory"},
                {"id": 6, "name": "记忆写入/更新/合并/遗忘与冲突消解", "module": "collab_mas.butler.traceable_memory"},
                {"id": 7, "name": "分层状态转移与长期行为漂移检测及闭环修复", "module": "collab_mas.butler.drift_detector"},
                {"id": 8, "name": "数字人五类攻击安全防护与跨角色权限隔离", "module": "collab_mas.butler.security_guard"},
                {"id": 9, "name": "信息增益驱动的POMDP自适应提问与访谈规划", "module": "collab_mas.butler.pomdp_planner"},
                {"id": 10, "name": "多智能体全动作动态发言调度与话轮控制", "module": "collab_mas.butler.action_scheduler"},
                {"id": 11, "name": "多智能体动态通信拓扑优化与信息选择性共享", "module": "collab_mas.butler.comm_topology"},
                {"id": 12, "name": "多智能体共享交互状态图与协同过程控制", "module": "collab_mas.butler.interaction_state_graph"},
            ],
            "audit_gaps_resolved": [
                {"id": "gap_1", "name": "模拟学生条件追问与五维角色忠实度核验", "module": "collab_mas.butler.interviewee_engine"},
                {"id": "gap_2", "name": "逐条记忆可追溯、版本化与冲突复核修正", "module": "collab_mas.butler.traceable_memory"},
                {"id": "gap_3", "name": "多动作话轮调度与完整候选评分决策记录", "module": "collab_mas.butler.action_scheduler"},
                {"id": "gap_4", "name": "建议可核验性审计与基线A/B对照实验量化", "module": "collab_mas.butler.verifiability_eval"},
                {"id": "gap_5", "name": "带授权/去标识化/抽检/划分的结构化数据集制备", "module": "collab_mas.butler.dataset_builder"},
                {"id": "gap_6", "name": "课程取舍/科研入门/实践安排+已修课程/可用时间+真实逐轮动态Live调度", "module": "collab_mas.domains.academic_planning + collab_mas.roundtable_live_api"},
            ],
        }

    @staticmethod
    def _mentor_to_dict(mentor: Any) -> dict[str, Any]:
        if isinstance(mentor, dict):
            return dict(mentor)
        bp = getattr(mentor, "behavioral_params", None) or getattr(mentor, "behavior_params", None)
        patience = 0.65
        if isinstance(bp, dict) and "patience" in bp:
            patience = float(bp["patience"]) / 10.0
        elif bp is not None and hasattr(bp, "patience"):
            patience = float(getattr(bp, "patience", 0.65))
        return {
            "role_id": str(getattr(mentor, "role_id", None) or getattr(mentor, "persona_id", "mentor")),
            "cn_name": str(getattr(mentor, "cn_name", None) or getattr(mentor, "synthetic_name", "导师")),
            "radar_scores": dict(getattr(mentor, "radar_scores", None) or {}),
            "patience": patience,
        }
