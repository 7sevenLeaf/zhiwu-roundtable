"""
Strongly-Typed Inter-Agent Collaboration Protocols.
Replaces raw string passing with explicit Pydantic objects carrying provenance,
confidence scores (DOWN), evidence citations (TreeOfConcerns), and Panel actions.
"""
from __future__ import annotations

from typing import Any, Dict, List, Literal, Optional

from pydantic import BaseModel, ConfigDict, Field, model_validator

PanelAction = Literal["Endorse", "Merge", "Downgrade", "Reclassify", "Reject"]
Severity = Literal["major", "minor"]


class EvidenceItem(BaseModel):
    evidence_id: str
    source: str
    lang: str
    admissions_stage: str
    relevance_sim: float
    student_context: str
    mentor_response: str
    kb_scope: Literal["public_admissions", "mentor_private"] = "public_admissions"
    mentor_persona_id: str | None = None
    source_url: str | None = None
    policy_year: int | None = None


class ReplySegment(BaseModel):
    model_config = ConfigDict(extra="forbid")
    text: str = Field(min_length=1)
    verdict: Literal["verified", "unverified"]
    confidence: float = Field(ge=0, le=1)
    evidence_refs: list[str] = Field(min_length=1)
    verify_note: str | None = None
    verify_flags: list[str] = Field(default_factory=list)
    # FGI 圆桌：标注本条发言来自哪位导师，单导师路径留空。
    speaker: str | None = None
    speaker_name: str | None = None

    @model_validator(mode="after")
    def require_reason(self):
        if self.verdict == "unverified" and not self.verify_note:
            raise ValueError("Unverified segments require a reason")
        return self


class Proposal(BaseModel):
    proposal_id: str
    layer: int
    role_id: str
    cn_name: str
    provider_name: str
    model_id: str
    content: str
    confidence: float = Field(ge=0.0, le=1.0)
    confidence_source: str = "token_logprob"
    evidence_ids: List[str] = Field(default_factory=list)
    causal_node_id: Optional[str] = None


class ConcernClaim(BaseModel):
    claim_id: str
    lens_id: str
    claim: str
    evidence_quote: str
    actionable_fix: str
    severity: Severity = "major"
    depth: int = 0
    causal_node_id: Optional[str] = None


class AdvocateRebuttal(BaseModel):
    claim_id: str
    rebuttal: str
    sustained: bool  # True = concern survived rebuttal; False = withdrawn as speculative/addressed


class PanelDecision(BaseModel):
    claim_id: str
    action: PanelAction
    final_lens: str
    final_severity: Severity
    rationale: str


class TurnResult(BaseModel):
    session_id: str
    turn_index: int
    escalation_level: int  # 0=FastPath(DOWN), 1=VoteFirst(MoA), 2=DeepCritique(ReM-MoA+ToC)
    intent_kind: str
    drift_probability: float
    supervisor_intervened: bool
    final_reply: str
    final_confidence: float
    stop_reason: str
    rounds_executed: int
    llm_calls_used: int
    tokens_used: int
    latency_ms: float
    structural_continuity: float
    consensus_score: Optional[float] = None
    endorsed_concerns: List[ConcernClaim] = Field(default_factory=list)
    panel_decisions: List[PanelDecision] = Field(default_factory=list)
    evidence_used: List[EvidenceItem] = Field(default_factory=list)
    world_model_version: int = 0
    debug_meta: Dict[str, Any] = Field(default_factory=dict)
    segments: list[ReplySegment] = Field(default_factory=list)
    utterance_id: str | None = None
