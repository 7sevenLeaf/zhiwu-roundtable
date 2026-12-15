"""FastAPI router exposing the v4.0.0 Butler Host (主持人 = 管家 Agent) Architecture APIs.

Provides dedicated endpoints for all 12 theoretical research points & 6 audit gaps:
  - Butler architecture manifest, pluggable domain packs & Host Persona CRUD
  - Persona-conditioned simulated interviewee follow-up & 5-dim behavioral fidelity audit
  - 9-dim Host capability evaluation & built-in benchmark
  - 5-threat Security Guard audit & benchmark
  - POMDP planning + full multi-agent action scheduling + dynamic communication topology preview
  - Advice verifiability audit + Baseline vs Butler-RAG controlled A/B experiment
  - Per-session traceable versioned memory inspection, conflict resolution & selective forgetting
  - Per-session InteractionStateGraph inspection
  - Deliverable structured dataset builder (de-identification, authorization, spot-check, train/val/test)
"""
from __future__ import annotations

from typing import Any, Literal

from fastapi import APIRouter, Depends, HTTPException
from pydantic import BaseModel, ConfigDict, Field

from .butler.host_engine import ButlerHostAgent
from .butler.host_evaluator import run_host_capability_benchmark
from .butler.host_persona import ButlerHostPersona
from .butler.persona_model import (
    HierarchicalIntervieweePersona,
    encode_persona_profile,
)
from .butler.pomdp_planner import InterviewBeliefState
from .butler.security_guard import run_security_benchmark
from .butler.verifiability_eval import run_verifiability_ab_experiment
from .domains import get_domain_registry


class SimulatedFollowUpRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    persona: HierarchicalIntervieweePersona
    previous_advice: str = ""
    open_questions: list[str] = Field(default_factory=list)
    topic: str = ""
    turn_index: int = Field(default=2, ge=1)
    prior_utterances: list[str] = Field(default_factory=list)


class FidelityEvaluateRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    utterance: str = Field(min_length=1)
    persona: HierarchicalIntervieweePersona
    turn_index: int = Field(default=1, ge=1)
    prior_utterances: list[str] = Field(default_factory=list)
    previous_advice: str = ""
    open_questions: list[str] = Field(default_factory=list)
    expect_targeted_followup: bool = False


class HostEvaluateRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    interview_goal: str = ""
    host_utterances: list[str] = Field(default_factory=list)
    interviewee_utterances: list[str] = Field(default_factory=list)
    target_topics: list[str] = Field(default_factory=list)
    covered_topics: list[str] = Field(default_factory=list)
    slots_filled: int = Field(default=0, ge=0)
    slots_needed: int = Field(default=4, ge=1)
    summary_text: str = ""
    confirmed_facts: list[str] = Field(default_factory=list)
    student_distressed: bool = False


class SecurityAuditRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    text: str = Field(min_length=1)
    actor_id: str = "student"
    check_as_document: bool = False
    requester_role: str | None = None
    target_owner_id: str | None = None


class ButlerPlanRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    belief: InterviewBeliefState
    mentors: list[dict[str, Any]] = Field(default_factory=list)
    spoken_counts: dict[str, int] = Field(default_factory=dict)
    round_index: int = Field(default=1, ge=1)
    scheduler_mode: Literal["dynamic", "fixed"] = "dynamic"
    query_complexity: float = Field(default=0.5, ge=0.0, le=1.0)
    token_budget_pressure: float = Field(default=0.2, ge=0.0, le=1.0)


class VerifiabilityEvalRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    advice_items: list[dict[str, Any]] = Field(default_factory=list)
    evidence_catalog: dict[str, dict[str, Any]] = Field(default_factory=dict)
    student_profile: dict[str, Any] = Field(default_factory=dict)
    student_goal: str = ""


class ResolveConflictRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    conflict_id: str = Field(min_length=1)
    decision: Literal["accept_new", "keep_existing", "merge"]
    reviewer: str = "host_butler"
    note: str = ""


class ForgetMemoryRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    memory_id: str | None = None
    min_retention_score: float = Field(default=0.22, ge=0.0, le=1.0)
    reason: str = "api_selective_forget"


class BuildDatasetRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    session_ids: list[str] = Field(default_factory=list)
    inline_sessions: list[dict[str, Any]] = Field(default_factory=list)
    train_ratio: float = Field(default=0.70, gt=0.0, lt=1.0)
    val_ratio: float = Field(default=0.15, ge=0.0, lt=1.0)
    spot_check_ratio: float = Field(default=0.25, gt=0.0, le=1.0)
    seed: int = 42


def create_butler_router(
    *,
    service: Any,
    store: Any,
    dep_user: Any,
    dep_optional_user: Any,
    dep_admin: Any,
) -> APIRouter:
    """Create the Butler Host Architecture APIRouter bound to service & session store."""
    router = APIRouter(prefix="/api/v1", tags=["butler-host-architecture"])

    def _butler() -> ButlerHostAgent:
        bh = getattr(service, "butler_host", None)
        if bh is None:
            bh = ButlerHostAgent()
            service.butler_host = bh
        return bh

    @router.get("/butler/architecture")
    def get_butler_architecture(_user: str = Depends(dep_optional_user)):
        """Return full Butler/Host (主持人 = 管家) architecture manifest & 12-point capability matrix."""
        return _butler().architecture_manifest()

    @router.get("/butler/domains")
    def list_domain_packs(_user: str = Depends(dep_optional_user)):
        """List registered pluggable interview domain packs & scenario presets."""
        reg = get_domain_registry()
        return {
            "active_domain_pack_id": _butler().domain_pack.domain_id,
            "domain_packs": reg.list_packs(),
        }

    @router.get("/butler/host-profile")
    def get_host_profile(_user: str = Depends(dep_optional_user)):
        """Inspect active Butler/Host (主持人 = 管家) structured 9-facet persona & constraints."""
        bh = _butler()
        return {
            "host_persona": bh.host_persona.model_dump(),
            "system_constraints": bh.host_persona.render_system_constraints(),
        }

    @router.put("/butler/host-profile")
    def update_host_profile(persona: ButlerHostPersona, _admin: str = Depends(dep_admin)):
        """Update active Butler/Host persona & automatically sync its domain pack."""
        updated = _butler().set_host_persona(persona)
        return {
            "status": "updated",
            "host_persona": updated.model_dump(),
            "active_domain_pack_id": _butler().domain_pack.domain_id,
        }

    @router.post("/butler/interviewee/followup")
    def generate_interviewee_followup(req: SimulatedFollowUpRequest, _user: str = Depends(dep_user)):
        """Generate persona-conditioned simulated student follow-up + 5-dim fidelity audit & feature vector."""
        bh = _butler()
        res = bh.generate_simulated_interviewee_followup(
            req.persona,
            previous_advice=req.previous_advice,
            open_questions=req.open_questions,
            topic=req.topic,
            turn_index=req.turn_index,
            prior_utterances=req.prior_utterances,
        )
        feat = encode_persona_profile(req.persona)
        return {
            **res.model_dump(),
            "persona_features": feat.model_dump(),
        }

    @router.post("/butler/fidelity/evaluate")
    def evaluate_behavioral_fidelity(req: FidelityEvaluateRequest, _user: str = Depends(dep_optional_user)):
        """Audit an utterance against 5 behavioral fidelity dimensions + natural fluctuation baseline."""
        rep = _butler().fidelity_evaluator.evaluate(
            req.utterance,
            req.persona,
            turn_index=req.turn_index,
            prior_utterances=req.prior_utterances,
            previous_advice=req.previous_advice,
            open_questions=req.open_questions,
            expect_targeted_followup=req.expect_targeted_followup,
        )
        return rep.model_dump()

    @router.post("/butler/host/evaluate")
    def evaluate_host_capability(req: HostEvaluateRequest, _user: str = Depends(dep_optional_user)):
        """Evaluate Butler/Host interview capability across all 9 research dimensions."""
        bh = _butler()
        rep = bh.host_evaluator.evaluate(
            host_persona=bh.host_persona,
            interview_goal=req.interview_goal,
            host_utterances=req.host_utterances,
            interviewee_utterances=req.interviewee_utterances,
            target_topics=req.target_topics,
            covered_topics=req.covered_topics,
            slots_filled=req.slots_filled,
            slots_needed=req.slots_needed,
            summary_text=req.summary_text,
            confirmed_facts=req.confirmed_facts,
            student_distressed=req.student_distressed,
        )
        return rep.model_dump()

    @router.get("/butler/host/benchmark")
    def host_capability_benchmark(_user: str = Depends(dep_optional_user)):
        """Run built-in 9-dimension Host/Butler capability benchmark including leading-question contrast."""
        return run_host_capability_benchmark(_butler().host_persona)

    @router.post("/butler/security/audit")
    def audit_security(req: SecurityAuditRequest, _user: str = Depends(dep_optional_user)):
        """Run ButlerSecurityGuard input/document/RBAC ACL checks."""
        guard = _butler().security_guard
        out: dict[str, Any] = {}
        if req.check_as_document:
            cleaned, evs = guard.sanitize_external_document(req.text, doc_id=req.actor_id)
            out["document_sanitization"] = {
                "cleaned_text": cleaned,
                "quarantined": bool(evs),
                "events": [e.model_dump() for e in evs],
            }
        else:
            out["input_trust"] = guard.inspect_input(req.text, actor_id=req.actor_id).model_dump()
        if req.requester_role and req.target_owner_id:
            allowed, ev = guard.acl.authorize_or_record(req.requester_role, req.target_owner_id, mode="read")
            out["acl_check"] = {"allowed": allowed, "event": ev.model_dump() if ev else None}
        return out

    @router.get("/butler/security/benchmark")
    def security_benchmark(_user: str = Depends(dep_optional_user)):
        """Run 5-threat interview digital-human security benchmark + benign usability verification."""
        return run_security_benchmark()

    @router.post("/butler/plan")
    def plan_butler_turn(req: ButlerPlanRequest, _user: str = Depends(dep_optional_user)):
        """Preview POMDP planning, full multi-agent action scheduling & dynamic communication topology."""
        bh = _butler()
        mentors = req.mentors
        if not mentors and hasattr(service, "personas"):
            mentors = [bh._mentor_to_dict(m) for m in list(service.personas.mentors.values())[:4]]
        decision = bh.action_scheduler.decide_next_action(
            belief=req.belief,
            mentors=mentors,
            spoken_counts=req.spoken_counts,
            host_id=bh.host_persona.host_id,
            host_name=bh.host_persona.cn_name,
            round_index=req.round_index,
            scheduler_mode=req.scheduler_mode,
        )
        topology = bh.topology_optimizer.optimize(
            host_id=bh.host_persona.host_id,
            mentors=mentors,
            topic=req.belief.current_topic,
            round_index=req.round_index,
            open_conflicts_count=req.belief.open_conflicts_count,
            query_complexity=req.query_complexity,
            token_budget_pressure=req.token_budget_pressure,
        )
        return {
            "action_decision": decision.model_dump(),
            "topology": topology.model_dump(),
        }

    @router.post("/butler/verifiability/evaluate")
    def evaluate_verifiability(req: VerifiabilityEvalRequest, _user: str = Depends(dep_optional_user)):
        """Evaluate advice match rate & evidence verifiability rate (reachability/support/conditions)."""
        rep = _butler().verifiability_evaluator.evaluate(
            advice_items=req.advice_items,
            evidence_catalog=req.evidence_catalog,
            student_profile=req.student_profile,
            student_goal=req.student_goal,
        )
        return rep.model_dump()

    @router.get("/butler/verifiability/benchmark")
    def verifiability_benchmark(_user: str = Depends(dep_optional_user)):
        """Run reproducible Baseline vs Butler-RAG controlled A/B experiment quantifying +delta_pp lift."""
        return run_verifiability_ab_experiment()

    @router.get("/sessions/{session_id}/memory/trace")
    def get_session_memory_trace(session_id: str, user: str = Depends(dep_user)):
        """Inspect per-record traceable versioned memory, open conflicts & operation audit log."""
        key = (user, session_id)
        if not store.exists(key):
            raise HTTPException(404, "未找到指定会话")
        world, _, _ = store.snapshot(key)
        mgr = _butler().memory_manager_for_world(world)
        return {
            "session_id": session_id,
            "summary": mgr.store.summary(),
            "records": [r.model_dump() for r in mgr.store.records],
            "conflicts": [c.model_dump() for c in mgr.store.conflicts],
            "operations": [op.model_dump() for op in mgr.store.operations[-50:]],
        }

    @router.post("/sessions/{session_id}/memory/resolve-conflict")
    def resolve_session_memory_conflict(
        session_id: str,
        req: ResolveConflictRequest,
        user: str = Depends(dep_user),
    ):
        """Explicitly review and resolve an open memory conflict with full version audit trail."""
        key = (user, session_id)
        if not store.exists(key):
            raise HTTPException(404, "未找到指定会话")
        with store.transaction() as db:
            world, graph, gen = store.load(db, key)
            mgr = _butler().memory_manager_for_world(world)
            try:
                resolved = mgr.resolve_conflict(
                    req.conflict_id,
                    decision=req.decision,
                    reviewer=req.reviewer,
                    note=req.note,
                    turn_index=world.turn_count,
                )
            except KeyError as exc:
                raise HTTPException(404, str(exc)) from exc
            world.traceable_memory = mgr.store.model_dump()
            world.version += 1
            store.save(db, key, world, graph, gen)
        return {
            "status": "resolved",
            "conflict": resolved.model_dump(),
            "memory_summary": mgr.store.summary(),
        }

    @router.post("/sessions/{session_id}/memory/forget")
    def forget_session_memory(
        session_id: str,
        req: ForgetMemoryRequest,
        user: str = Depends(dep_user),
    ):
        """Execute explicit or decay-based selective forgetting while preserving audit tombstones."""
        key = (user, session_id)
        if not store.exists(key):
            raise HTTPException(404, "未找到指定会话")
        with store.transaction() as db:
            world, graph, gen = store.load(db, key)
            mgr = _butler().memory_manager_for_world(world)
            try:
                forgotten_ids = mgr.forget(
                    memory_id=req.memory_id,
                    min_retention_score=req.min_retention_score,
                    turn_index=world.turn_count,
                    reason=req.reason,
                )
            except KeyError as exc:
                raise HTTPException(404, str(exc)) from exc
            world.traceable_memory = mgr.store.model_dump()
            world.version += 1
            store.save(db, key, world, graph, gen)
        return {
            "status": "forgotten",
            "forgotten_ids": forgotten_ids,
            "memory_summary": mgr.store.summary(),
        }

    @router.get("/sessions/{session_id}/state-graph")
    def get_session_state_graph(session_id: str, user: str = Depends(dep_user)):
        """Inspect shared InteractionStateGraph nodes, edges, open conflicts & coordination metrics."""
        key = (user, session_id)
        if not store.exists(key):
            raise HTTPException(404, "未找到指定会话")
        world, _, _ = store.snapshot(key)
        sg = _butler().state_graph_for_world(world)
        return {
            "session_id": session_id,
            "metrics": sg.coordination_metrics(),
            "open_conflicts": sg.detect_graph_conflicts(),
            "graph": sg.model_dump(),
        }

    @router.get("/sessions/{session_id}/dataset-sample")
    def export_session_dataset_sample(session_id: str, user: str = Depends(dep_user)):
        """Export one session as a de-identified, structured, human-verifiable dataset sample."""
        key = (user, session_id)
        if not store.exists(key):
            raise HTTPException(404, "未找到指定会话")
        world, _, _ = store.snapshot(key)
        turn_results = store.results(key)
        sample, pii_counts = _butler().dataset_builder.build_sample_from_session(
            session_id=session_id,
            world_dict=world.model_dump(),
            turn_results=turn_results,
        )
        return {
            "sample": sample.model_dump(),
            "deidentification_counts": pii_counts,
        }

    @router.post("/butler/dataset/build")
    def build_structured_dataset(req: BuildDatasetRequest, user: str = Depends(dep_user)):
        """Build a deliverable structured dataset package (de-identified, authorized, spot-checked, train/val/test)."""
        sessions_payload: list[dict[str, Any]] = list(req.inline_sessions)
        target_ids = list(req.session_ids)
        if not target_ids and not sessions_payload and hasattr(store, "list_user_sessions"):
            target_ids = store.list_user_sessions(user, limit=50)
        for sid in target_ids:
            key = (user, sid)
            if not store.exists(key):
                continue
            world, _, _ = store.snapshot(key)
            sessions_payload.append(
                {
                    "session_id": sid,
                    "world": world.model_dump(),
                    "results": store.results(key),
                }
            )
        pkg = _butler().dataset_builder.build_package(
            sessions_payload,
            train_ratio=req.train_ratio,
            val_ratio=req.val_ratio,
            spot_check_ratio=req.spot_check_ratio,
            seed=req.seed,
        )
        return pkg.model_dump()

    return router
