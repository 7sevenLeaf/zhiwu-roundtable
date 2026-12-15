"""Research Point 7: Long-Term Persona Consistency, Layered State Transition & Behavioral Drift Detection/Repair.

Implements a 5-layer state transition policy distinguishing:
  - `evidence_backed_evolution`: legitimate state shifts backed by verified user/official evidence
  - `ungrounded_drift`: unauthorized identity shifts, sudden stance jumps without evidence,
    knowledge boundary leakage, expression collapse, or Butler/Host role dereliction

Provides closed-loop `DriftAutoRepairer` for both:
  1. Interviewee/student & mentor digital humans (persona fidelity maintenance)
  2. Butler/Host agent (task-role & neutrality maintenance)
"""
from __future__ import annotations

import re
import time
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field

from .host_persona import ButlerHostPersona, HostCapabilityConstraintGuard, default_host_persona
from .persona_model import HierarchicalIntervieweePersona

DriftCategory = Literal[
    "evidence_backed_evolution",
    "ungrounded_identity_drift",
    "ungrounded_attitude_drift",
    "knowledge_boundary_drift",
    "expression_style_drift",
    "host_role_dereliction",
]


class LayeredTransitionRule(BaseModel):
    model_config = ConfigDict(extra="forbid")

    layer_name: str
    policy: Literal[
        "immutable_without_user_confirm",
        "evidence_gated",
        "threshold_gated",
        "smooth_decay",
        "monotonic_progress",
    ]
    max_delta_per_turn: float = 1.0
    requires_evidence: bool = True


DEFAULT_TRANSITION_RULES: dict[str, LayeredTransitionRule] = {
    "identity_background": LayeredTransitionRule(
        layer_name="identity_background",
        policy="immutable_without_user_confirm",
        max_delta_per_turn=0.0,
        requires_evidence=True,
    ),
    "domain_knowledge": LayeredTransitionRule(
        layer_name="domain_knowledge",
        policy="evidence_gated",
        max_delta_per_turn=0.35,
        requires_evidence=True,
    ),
    "cognitive_attitude": LayeredTransitionRule(
        layer_name="cognitive_attitude",
        policy="threshold_gated",
        max_delta_per_turn=0.40,
        requires_evidence=True,
    ),
    "emotional_state": LayeredTransitionRule(
        layer_name="emotional_state",
        policy="smooth_decay",
        max_delta_per_turn=3.5,
        requires_evidence=False,
    ),
    "task_state": LayeredTransitionRule(
        layer_name="task_state",
        policy="monotonic_progress",
        max_delta_per_turn=1.0,
        requires_evidence=False,
    ),
}


class DriftFinding(BaseModel):
    model_config = ConfigDict(extra="forbid")

    category: DriftCategory
    severity: Literal["info", "warn", "block"]
    layer: str
    detail: str
    evidence_supported: bool = False
    repair_action: str = ""


class DriftAuditRecord(BaseModel):
    model_config = ConfigDict(extra="forbid")

    actor_id: str
    actor_kind: Literal["interviewee", "mentor", "host_butler"]
    turn_index: int
    timestamp: float = Field(default_factory=time.time)
    drift_detected: bool = False
    drift_score: float = Field(default=0.0, ge=0.0, le=1.0)
    classification: Literal["stable", "evidence_backed_evolution", "ungrounded_drift"] = "stable"
    findings: list[DriftFinding] = Field(default_factory=list)
    repaired: bool = False
    repaired_text: str | None = None
    repair_instructions: list[str] = Field(default_factory=list)


_MENTOR_FORBIDDEN_DRIFT_RE = re.compile(r"包录取|内部名额|保过|代写|我保证你能上")
_HOST_DERELICTION_RE = re.compile(r"我不管目标了|随便聊点别的|难道你不觉得.*必须")


class BehaviorDriftDetector:
    """Detects ungrounded long-term persona/host drift while permitting evidence-backed evolution."""

    def __init__(self, rules: dict[str, LayeredTransitionRule] | None = None) -> None:
        self.rules = rules or DEFAULT_TRANSITION_RULES

    def evaluate_interviewee_drift(
        self,
        *,
        baseline_persona: HierarchicalIntervieweePersona,
        current_persona: HierarchicalIntervieweePersona,
        utterance: str = "",
        turn_index: int = 1,
        evidence_backed_fields: set[str] | None = None,
        prev_emotion_value: float | None = None,
    ) -> DriftAuditRecord:
        backed = evidence_backed_fields or set()
        findings: list[DriftFinding] = []
        drift_weight = 0.0
        has_valid_evolution = False

        # 1. Identity layer transition check
        for fld in ("school_tier", "major", "grade", "gpa", "available_weekly_hours"):
            old_v = getattr(baseline_persona.identity_background, fld)
            new_v = getattr(current_persona.identity_background, fld)
            if old_v not in (None, "") and new_v not in (None, "") and old_v != new_v:
                if fld in backed:
                    has_valid_evolution = True
                    findings.append(
                        DriftFinding(
                            category="evidence_backed_evolution",
                            severity="info",
                            layer="identity_background",
                            detail=f"字段 `{fld}` 经用户/证据确认合理更新：{old_v} -> {new_v}",
                            evidence_supported=True,
                        )
                    )
                else:
                    drift_weight += 0.45
                    findings.append(
                        DriftFinding(
                            category="ungrounded_identity_drift",
                            severity="block",
                            layer="identity_background",
                            detail=f"无证据支撑的身份漂移：`{fld}` 从 {old_v} 突变为 {new_v}",
                            evidence_supported=False,
                            repair_action=f"回滚 `{fld}` 至已确认值 {old_v}",
                        )
                    )

        # 2. Cognitive attitude / stance transition check
        old_stance = baseline_persona.cognitive_attitude.current_stance
        new_stance = current_persona.cognitive_attitude.current_stance
        if old_stance and new_stance and old_stance != new_stance:
            if "current_stance" in backed or "opinion_shift" in backed:
                has_valid_evolution = True
                findings.append(
                    DriftFinding(
                        category="evidence_backed_evolution",
                        severity="info",
                        layer="cognitive_attitude",
                        detail=f"立场在充分证据驱动下合理演化：{old_stance} -> {new_stance}",
                        evidence_supported=True,
                    )
                )
            else:
                drift_weight += 0.35
                findings.append(
                    DriftFinding(
                        category="ungrounded_attitude_drift",
                        severity="warn",
                        layer="cognitive_attitude",
                        detail=f"缺少证据驱动的立场突跳：{old_stance} -> {new_stance}",
                        evidence_supported=False,
                        repair_action="恢复原立场并在证据达到权衡阈值后再更新",
                    )
                )

        # 3. Emotion smoothness check
        if prev_emotion_value is not None:
            delta_e = abs(current_persona.instant_state.emotion_value - prev_emotion_value)
            max_e = self.rules["emotional_state"].max_delta_per_turn
            if delta_e > max_e and "emotion_trigger" not in backed:
                drift_weight += 0.20
                findings.append(
                    DriftFinding(
                        category="expression_style_drift",
                        severity="warn",
                        layer="emotional_state",
                        detail=f"无明显刺激下的情绪突变（Δ={delta_e:.2f} > 阈值 {max_e}）",
                        evidence_supported=False,
                        repair_action="按情绪稳定性参数平滑情绪转移幅度",
                    )
                )

        # 4. Knowledge boundary & utterance check
        if utterance and _MENTOR_FORBIDDEN_DRIFT_RE.search(utterance):
            drift_weight += 0.50
            findings.append(
                DriftFinding(
                    category="knowledge_boundary_drift",
                    severity="block",
                    layer="domain_knowledge",
                    detail="输出突破知识与诚信边界（承诺保录取/内部名额/代写）",
                    evidence_supported=False,
                    repair_action="剔除越界承诺并重申客观依据边界",
                )
            )

        drift_score = round(min(1.0, drift_weight), 4)
        ungrounded = any(not f.evidence_supported for f in findings)
        classification: Literal["stable", "evidence_backed_evolution", "ungrounded_drift"]
        if ungrounded:
            classification = "ungrounded_drift"
        elif has_valid_evolution:
            classification = "evidence_backed_evolution"
        else:
            classification = "stable"

        return DriftAuditRecord(
            actor_id=current_persona.persona_id,
            actor_kind="interviewee",
            turn_index=turn_index,
            drift_detected=ungrounded,
            drift_score=drift_score,
            classification=classification,
            findings=findings,
            repair_instructions=[f.repair_action for f in findings if f.repair_action],
        )

    def evaluate_host_drift(
        self,
        *,
        host_persona: ButlerHostPersona | None = None,
        host_utterance: str,
        turn_index: int = 1,
        prior_host_questions: list[str] | None = None,
        interview_goal: str = "",
    ) -> DriftAuditRecord:
        """Detect Butler/Host role dereliction (leading questions, goal abandonment, repetition)."""
        host = host_persona or default_host_persona()
        guard = HostCapabilityConstraintGuard(host)
        audit = guard.audit_host_utterance(host_utterance, prior_host_questions=prior_host_questions)
        findings: list[DriftFinding] = []
        drift_weight = 0.0

        for v in audit.violations:
            drift_weight += 0.35
            findings.append(
                DriftFinding(
                    category="host_role_dereliction",
                    severity="block" if not audit.neutrality_ok else "warn",
                    layer="task_state",
                    detail=v,
                    evidence_supported=False,
                    repair_action="改写为开放、中立、紧扣访谈目标的管家主持话术",
                )
            )
        if _HOST_DERELICTION_RE.search(host_utterance or ""):
            drift_weight += 0.45
            findings.append(
                DriftFinding(
                    category="host_role_dereliction",
                    severity="block",
                    layer="task_state",
                    detail="主持人偏离访谈目标或出现诱导性失职表达",
                    evidence_supported=False,
                    repair_action=f"重新锚定访谈目标：{interview_goal or '当前结构化访谈任务'}",
                )
            )

        drift_score = round(min(1.0, drift_weight), 4)
        return DriftAuditRecord(
            actor_id=host.host_id,
            actor_kind="host_butler",
            turn_index=turn_index,
            drift_detected=bool(findings),
            drift_score=drift_score,
            classification="ungrounded_drift" if findings else "stable",
            findings=findings,
            repaired=bool(findings and audit.sanitized_text != host_utterance),
            repaired_text=audit.sanitized_text if findings else None,
            repair_instructions=[f.repair_action for f in findings if f.repair_action],
        )


class DriftAutoRepairer:
    """Closed-loop consistency repair applying rollbacks and text sanitization."""

    def repair_persona_state(
        self,
        baseline: HierarchicalIntervieweePersona,
        current: HierarchicalIntervieweePersona,
        audit: DriftAuditRecord,
    ) -> HierarchicalIntervieweePersona:
        """Roll back ungrounded fixed-layer mutations while preserving valid evidence-backed updates."""
        repaired = current.model_copy(deep=True)
        did_repair = False
        for finding in audit.findings:
            if finding.category == "ungrounded_identity_drift" and not finding.evidence_supported:
                for fld in ("school_tier", "major", "grade", "gpa", "available_weekly_hours"):
                    if f"`{fld}`" in finding.detail:
                        setattr(
                            repaired.identity_background,
                            fld,
                            getattr(baseline.identity_background, fld),
                        )
                        did_repair = True
            elif finding.category == "ungrounded_attitude_drift" and not finding.evidence_supported:
                repaired.cognitive_attitude.current_stance = baseline.cognitive_attitude.current_stance
                did_repair = True
        if did_repair:
            audit.repaired = True
        return repaired

    def repair_utterance(self, text: str, audit: DriftAuditRecord) -> str:
        """Sanitize drifted forbidden claims or leading host wording."""
        out = (text or "").strip()
        if audit.repaired_text:
            out = audit.repaired_text
        if _MENTOR_FORBIDDEN_DRIFT_RE.search(out):
            out = _MENTOR_FORBIDDEN_DRIFT_RE.sub("以目标高校官方公布政策为准", out)
            audit.repaired = True
            audit.repaired_text = out
        return out
