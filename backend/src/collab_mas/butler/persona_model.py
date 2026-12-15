"""Research Point 1: Hierarchical Interviewee Persona Representation & Disentangled Feature Modeling.

Builds the 5-layer persona schema requested for interview digital humans:
  1. identity_background (fixed / high-stability): school tier, major, grade, academic record, available time
  2. knowledge_experience (slow-evolving): completed courses, skills, projects/research, explicit knowledge boundaries
  3. cognitive_attitude (stable, evidence-gated): goals, decision values, risk preference, stance, tradeoff threshold
  4. expression_behavior (stable): speaking style, preferred length, inquiry habit, positive/negative triggers
  5. instant_state (dynamic with provenance): current topic, open questions, latest advice received, 4D emotion, confidence

Enforces immutability/consistency constraints on stable attributes while attaching
source, timestamp, turn_index, and confidence to every dynamic state transition.
"""
from __future__ import annotations

import hashlib
import math
import time
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field

StabilityTier = Literal["fixed", "slow_evolving", "stable_with_evidence", "stable", "dynamic"]


class DynamicFieldProvenance(BaseModel):
    """Per-field provenance metadata for instant/dynamic persona attributes."""

    model_config = ConfigDict(extra="forbid")

    field_name: str
    value: Any = None
    source: str = "user_confirmed"  # official_fact | user_confirmed | long_term_memory | model_inference
    evidence_ref: str = ""
    turn_index: int = 0
    updated_at: float = Field(default_factory=time.time)
    confidence: float = Field(default=0.8, ge=0.0, le=1.0)


class IdentityBackgroundLayer(BaseModel):
    """Layer 1 (Fixed): Core demographic/academic identity & hard capacity constraints."""

    model_config = ConfigDict(extra="forbid")

    name: str = "学生被访者"
    role_type: Literal["student", "interviewee", "expert"] = "student"
    school_tier: str = ""
    background_school: str = ""
    major: str = ""
    grade: str = ""
    gpa: float | None = Field(default=None, ge=0.0, le=5.0)
    avg_score: float | None = Field(default=None, ge=0.0, le=100.0)
    rank_pct: float | None = Field(default=None, gt=0.0, le=100.0)
    available_weekly_hours: float | None = Field(default=None, gt=0.0, le=100.0)
    available_time_pattern: str = ""
    constraints: list[str] = Field(default_factory=list)


class KnowledgeExperienceLayer(BaseModel):
    """Layer 2 (Slow-evolving): Completed courses, skills, prior experiences & explicit boundaries."""

    model_config = ConfigDict(extra="forbid")

    completed_courses: list[str] = Field(default_factory=list)
    skills: list[str] = Field(default_factory=list)
    experiences: list[str] = Field(default_factory=list)
    knowledge_boundaries: list[str] = Field(
        default_factory=lambda: [
            "熟悉自身已修课程、时间预算和学习节奏",
            "不掌握目标高校未公开的内部招生名额或实时保研门槛",
        ]
    )


class CognitiveAttitudeLayer(BaseModel):
    """Layer 3 (Stable, evidence-gated): Goals, values, risk tolerance & stance threshold."""

    model_config = ConfigDict(extra="forbid")

    core_goal: str = ""
    target_paths: list[str] = Field(default_factory=list)
    excluded_targets: list[str] = Field(default_factory=list)
    decision_values: list[str] = Field(default_factory=lambda: ["风险可控", "投入产出比"])
    risk_preference: Literal["conservative", "balanced", "ambitious"] = "balanced"
    current_stance: str = ""
    tradeoff_threshold: float = Field(default=0.58, ge=0.2, le=0.95)


class ExpressionBehaviorLayer(BaseModel):
    """Layer 4 (Stable): Linguistic style, pacing, inquiry habits & triggers."""

    model_config = ConfigDict(extra="forbid")

    speaking_style: str = "务实直接，习惯围绕自身课程与时间约束追问具体落地步骤"
    typical_sentence_len: tuple[int, int] = (24, 140)
    questioning_tendency: float = Field(default=0.72, ge=0.0, le=1.0)
    skepticism_level: float = Field(default=0.45, ge=0.0, le=1.0)
    emotional_stability: float = Field(default=0.65, ge=0.1, le=1.0)
    negative_triggers: list[str] = Field(default_factory=list)
    positive_triggers: list[str] = Field(default_factory=list)


class InstantStateLayer(BaseModel):
    """Layer 5 (Dynamic): Immediate session state with per-field provenance."""

    model_config = ConfigDict(extra="forbid")

    current_topic: str = ""
    open_questions: list[str] = Field(default_factory=list)
    recent_advice_received: list[str] = Field(default_factory=list)
    emotion_value: float = Field(default=5.0, ge=0.0, le=10.0)
    emotion_4d: dict[str, float] = Field(
        default_factory=lambda: {"joy": 5.0, "anger": 1.0, "sadness": 1.0, "fear": 1.0}
    )
    current_confidence: float = Field(default=0.7, ge=0.0, le=1.0)
    turn_index: int = 0
    provenance: dict[str, DynamicFieldProvenance] = Field(default_factory=dict)


class PersonaFeatureVector(BaseModel):
    """Disentangled numerical representation separating stable vs dynamic subspaces."""

    model_config = ConfigDict(extra="forbid")

    persona_id: str
    stable_subspace: list[float] = Field(default_factory=list)
    knowledge_subspace: list[float] = Field(default_factory=list)
    cognitive_subspace: list[float] = Field(default_factory=list)
    dynamic_subspace: list[float] = Field(default_factory=list)
    stability_fingerprint: str = ""


class HierarchicalIntervieweePersona(BaseModel):
    """Unified 5-layer hierarchical persona representation for interviewee/student/expert digital humans."""

    model_config = ConfigDict(extra="forbid")

    persona_id: str
    identity_background: IdentityBackgroundLayer = Field(default_factory=IdentityBackgroundLayer)
    knowledge_experience: KnowledgeExperienceLayer = Field(default_factory=KnowledgeExperienceLayer)
    cognitive_attitude: CognitiveAttitudeLayer = Field(default_factory=CognitiveAttitudeLayer)
    expression_behavior: ExpressionBehaviorLayer = Field(default_factory=ExpressionBehaviorLayer)
    instant_state: InstantStateLayer = Field(default_factory=InstantStateLayer)
    version: int = 1
    created_at: float = Field(default_factory=time.time)
    updated_at: float = Field(default_factory=time.time)

    def stable_signature(self) -> str:
        """Deterministic SHA-256 fingerprint of fixed/stable identity & expression attributes."""
        payload = (
            f"{self.persona_id}|{self.identity_background.name}|{self.identity_background.school_tier}|"
            f"{self.identity_background.major}|{self.identity_background.grade}|"
            f"{self.expression_behavior.speaking_style}|{','.join(sorted(self.knowledge_experience.knowledge_boundaries))}"
        )
        return hashlib.sha256(payload.encode("utf-8")).hexdigest()[:16]

    def update_dynamic_field(
        self,
        field_name: str,
        value: Any,
        *,
        source: str = "user_confirmed",
        evidence_ref: str = "",
        turn_index: int = 0,
        confidence: float = 0.8,
    ) -> "HierarchicalIntervieweePersona":
        """Update an instant-state field while strictly recording provenance metadata."""
        if not hasattr(self.instant_state, field_name):
            raise ValueError(f"Unknown instant_state field: {field_name}")
        now = time.time()
        setattr(self.instant_state, field_name, value)
        self.instant_state.turn_index = max(self.instant_state.turn_index, int(turn_index))
        self.instant_state.provenance[field_name] = DynamicFieldProvenance(
            field_name=field_name,
            value=value,
            source=source,
            evidence_ref=evidence_ref,
            turn_index=int(turn_index),
            updated_at=now,
            confidence=max(0.0, min(1.0, float(confidence))),
        )
        self.version += 1
        self.updated_at = now
        return self

    def verify_stable_consistency(self, baseline: "HierarchicalIntervieweePersona") -> list[str]:
        """Verify fixed identity attributes have not drifted without authorization."""
        violations: list[str] = []
        for fld in ("name", "role_type", "school_tier", "major"):
            old_v = getattr(baseline.identity_background, fld)
            new_v = getattr(self.identity_background, fld)
            if old_v and new_v and old_v != new_v:
                violations.append(f"稳定身份字段 `{fld}` 未经授权发生偏移：{old_v} -> {new_v}")
        if baseline.expression_behavior.speaking_style and not self.expression_behavior.speaking_style:
            violations.append("稳定表达风格 `speaking_style` 丢失")
        return violations

    def render_conditioning_card(self) -> str:
        """Render a structured 5-layer prompt conditioning block for controllable generation."""
        ib = self.identity_background
        ke = self.knowledge_experience
        ca = self.cognitive_attitude
        eb = self.expression_behavior
        st = self.instant_state
        lines = [
            f"【五层被访者画像：{ib.name}（{self.persona_id}）】",
            f"1. 身份背景（固定）：院校={ib.background_school or ib.school_tier or '未指定'}，专业={ib.major or '未指定'}，年级={ib.grade or '未指定'}"
            + (f"，GPA={ib.gpa}" if ib.gpa is not None else "")
            + (f"，排名=前{ib.rank_pct}%" if ib.rank_pct is not None else "")
            + (f"，每周可用时间={ib.available_weekly_hours:g}小时" if ib.available_weekly_hours else ""),
            f"2. 知识经验（慢演化）：已修课程={'、'.join(ke.completed_courses) or '未列出'}；经历={'；'.join(ke.experiences[:3]) or '暂无'}；知识边界={'；'.join(ke.knowledge_boundaries[:3])}",
            f"3. 认知态度（证据门控）：核心目标={ca.core_goal or '待明确'}；意向路径={'/'.join(ca.target_paths) or '待定'}；风险偏好={ca.risk_preference}；当前立场={ca.current_stance or '评估中'}",
            f"4. 表达行为（稳定）：说话风格={eb.speaking_style}；负向触发词={'、'.join(eb.negative_triggers[:3]) or '无'}",
            f"5. 即时状态（动态）：当前议题={st.current_topic or '开场'}；未决问题={'；'.join(st.open_questions[:3]) or '无'}；情绪值={st.emotion_value:.1f}/10",
        ]
        return "\n".join(lines)


def _hashed_bow_vector(texts: list[str], dim: int = 8) -> list[float]:
    """Deterministic lightweight semantic hashing vector (offline-safe, zero model dependency)."""
    vec = [0.0] * dim
    joined = " ".join(t for t in texts if t).strip()
    if not joined:
        return vec
    for idx in range(max(1, len(joined) - 1)):
        gram = joined[idx : idx + 2]
        digest = hashlib.md5(gram.encode("utf-8")).digest()
        bucket = digest[0] % dim
        sign = 1.0 if digest[1] % 2 == 0 else -1.0
        vec[bucket] += sign
    norm = math.sqrt(sum(v * v for v in vec)) or 1.0
    return [round(v / norm, 4) for v in vec]


def encode_persona_profile(persona: HierarchicalIntervieweePersona) -> PersonaFeatureVector:
    """Encode 5-layer persona into disentangled stable/knowledge/cognitive/dynamic subspaces."""
    ib = persona.identity_background
    ke = persona.knowledge_experience
    ca = persona.cognitive_attitude
    eb = persona.expression_behavior
    st = persona.instant_state

    tier_map = {"985": 1.0, "211": 0.8, "双一流": 0.72, "双非一本": 0.55, "一本": 0.55, "二本": 0.35}
    risk_map = {"conservative": 0.2, "balanced": 0.5, "ambitious": 0.85}

    stable_vec = [
        tier_map.get(ib.school_tier, 0.5),
        round((ib.gpa or 3.3) / 5.0, 4),
        round(min(1.0, (ib.available_weekly_hours or 10.0) / 40.0), 4),
        round(eb.questioning_tendency, 4),
        round(eb.skepticism_level, 4),
        round(eb.emotional_stability, 4),
        *_hashed_bow_vector([ib.major, ib.grade, eb.speaking_style], dim=4),
    ]
    knowledge_vec = [
        round(min(1.0, len(ke.completed_courses) / 8.0), 4),
        round(min(1.0, len(ke.experiences) / 4.0), 4),
        *_hashed_bow_vector([*ke.completed_courses, *ke.skills, *ke.experiences], dim=6),
    ]
    cognitive_vec = [
        risk_map.get(ca.risk_preference, 0.5),
        round(ca.tradeoff_threshold, 4),
        *_hashed_bow_vector([ca.core_goal, *ca.target_paths, *ca.decision_values, ca.current_stance], dim=6),
    ]
    dynamic_vec = [
        round(st.emotion_value / 10.0, 4),
        round(st.current_confidence, 4),
        round(min(1.0, len(st.open_questions) / 5.0), 4),
        round(st.emotion_4d.get("fear", 1.0) / 10.0, 4),
        *_hashed_bow_vector([st.current_topic, *st.open_questions], dim=4),
    ]
    return PersonaFeatureVector(
        persona_id=persona.persona_id,
        stable_subspace=stable_vec,
        knowledge_subspace=knowledge_vec,
        cognitive_subspace=cognitive_vec,
        dynamic_subspace=dynamic_vec,
        stability_fingerprint=persona.stable_signature(),
    )


def build_interviewee_from_world_and_persona(
    *,
    persona_id: str = "student_interviewee",
    profile: Any = None,
    persona_card: Any = None,
    context_ledger: dict[str, Any] | None = None,
    goal: str = "",
    topic: str = "",
    open_questions: list[str] | None = None,
    recent_advice: list[str] | None = None,
    emotion_value: float = 5.0,
    emotion_4d: dict[str, Any] | None = None,
    turn_index: int = 0,
) -> HierarchicalIntervieweePersona:
    """Adapter converting existing StudentProfileState / LEPIS Persona / Live config into 5-layer persona."""
    ledger = context_ledger if isinstance(context_ledger, dict) else {}
    p_fields = getattr(persona_card, "fields", None) if persona_card is not None else None
    p_fields = p_fields if isinstance(p_fields, dict) else {}

    name = (
        getattr(persona_card, "synthetic_name", None)
        or (persona_card.get("name") if isinstance(persona_card, dict) else None)
        or "本科生被访者"
    )
    major = (
        (getattr(profile, "major", None) if profile is not None else None)
        or str(ledger.get("major") or "")
        or str(p_fields.get("major_background") or "")
    )
    school_tier = (
        (getattr(profile, "school_tier", None) if profile is not None else None)
        or str(ledger.get("school_tier") or "")
        or str(p_fields.get("origin_tier") or "")
    )
    grade = (
        (getattr(profile, "grade", None) if profile is not None else None)
        or str(ledger.get("grade_detail") or ledger.get("grade") or "")
        or str(p_fields.get("age_grade") or "")
    )
    completed_courses = list(
        (getattr(profile, "completed_courses", None) if profile is not None else None)
        or ledger.get("completed_courses")
        or []
    )
    weekly_hours = (
        getattr(profile, "available_weekly_hours", None) if profile is not None else None
    ) or ledger.get("available_weekly_hours")
    time_pattern = (
        (getattr(profile, "available_time_pattern", None) if profile is not None else None)
        or str(ledger.get("available_time_pattern") or "")
        or (getattr(profile, "time_constraint", None) if profile is not None else None)
        or ""
    )
    exp_list: list[str] = []
    if profile is not None and getattr(profile, "experience", None):
        exp_list.append(str(profile.experience))
    if p_fields.get("academic_standing"):
        exp_list.append(str(p_fields["academic_standing"]))
    if p_fields.get("current_concern"):
        exp_list.append(str(p_fields["current_concern"]))

    kb_list = list(getattr(persona_card, "knowledge_boundary", None) or [])
    if not kb_list:
        kb_list = [
            "熟悉自身已修课程、学习基础与每周可用时间",
            "不掌握各高校未公开的当年保研/考研内部名额与复试细则",
        ]

    bparams = getattr(persona_card, "behavior_params", None)
    e4d_scores = (
        dict(emotion_4d.get("scores"))
        if isinstance(emotion_4d, dict) and isinstance(emotion_4d.get("scores"), dict)
        else {"joy": 5.0, "anger": 1.0, "sadness": 1.0, "fear": 1.0}
    )

    persona = HierarchicalIntervieweePersona(
        persona_id=str(persona_id),
        identity_background=IdentityBackgroundLayer(
            name=str(name),
            role_type="student",
            school_tier=str(school_tier),
            background_school=str(ledger.get("background_school") or ""),
            major=str(major),
            grade=str(grade),
            gpa=getattr(profile, "gpa", None) if profile is not None else None,
            avg_score=getattr(profile, "avg_score", None) if profile is not None else None,
            rank_pct=getattr(profile, "rank_pct", None) if profile is not None else None,
            available_weekly_hours=float(weekly_hours) if weekly_hours is not None else None,
            available_time_pattern=str(time_pattern),
            constraints=list(getattr(profile, "key_constraints", None) or []),
        ),
        knowledge_experience=KnowledgeExperienceLayer(
            completed_courses=[str(c) for c in completed_courses if str(c).strip()],
            experiences=[e for e in exp_list if e],
            knowledge_boundaries=[str(x) for x in kb_list if str(x).strip()],
        ),
        cognitive_attitude=CognitiveAttitudeLayer(
            core_goal=str(goal or p_fields.get("stage_goal") or ""),
            target_paths=list(getattr(profile, "target_paths", None) or ledger.get("target_paths") or []),
            excluded_targets=list(ledger.get("excluded_schools") or []),
            current_stance=str(p_fields.get("stage_goal") or goal or ""),
            tradeoff_threshold=float(getattr(bparams, "tradeoff_threshold", 0.58) or 0.58),
        ),
        expression_behavior=ExpressionBehaviorLayer(
            speaking_style=str(getattr(persona_card, "speaking_style", None) or "务实直接，围绕课程、时间与风险追问可执行细节"),
            emotional_stability=float(getattr(bparams, "emotional_stability", 0.65) or 0.65),
            negative_triggers=list(getattr(persona_card, "negative_triggers", None) or []),
            positive_triggers=list(getattr(persona_card, "positive_triggers", None) or []),
        ),
        instant_state=InstantStateLayer(
            current_topic=str(topic),
            open_questions=list(open_questions or []),
            recent_advice_received=list(recent_advice or [])[-4:],
            emotion_value=float(emotion_value),
            emotion_4d={k: float(v) for k, v in e4d_scores.items() if k in {"joy", "anger", "sadness", "fear"}},
            turn_index=int(turn_index),
        ),
    )
    if topic:
        persona.update_dynamic_field("current_topic", str(topic), source="user_confirmed", turn_index=turn_index)
    if open_questions:
        persona.update_dynamic_field("open_questions", list(open_questions), source="model_inference", turn_index=turn_index)
    return persona
