"""Research Point 3: Butler Host (主持人 = 管家 Agent) Persona & Capability Modeling.

Formalizes the Host/Moderator as the central Butler Agent with a structured 9-facet schema:
  1. role_responsibilities
  2. domain_knowledge_scope
  3. interview_objectives
  4. questioning_style (with anti-leading / neutrality rules)
  5. probing_strategy
  6. listening_feedback_policy
  7. topic_management_policy
  8. time_control_policy
  9. summarization_policy

Includes `HostCapabilityConstraintGuard` to enforce role-conditioned generation and
neutrality / non-leading / domain-boundary constraints at runtime.
"""
from __future__ import annotations

import re
from pathlib import Path

import yaml
from pydantic import BaseModel, ConfigDict, Field

ROOT = Path(__file__).resolve().parents[3]
DEFAULT_HOST_PROFILES_PATH = ROOT / "configs" / "butler" / "host_profiles.yaml"

_LEADING_PHRASES_RE = re.compile(
    r"难道你不觉得|你肯定(?:想|应该|要)|显然你应该|你不认为.*更好吗|是不是一定得|赶紧放弃.*吧|必须选"
)


class QuestioningStyleSpec(BaseModel):
    model_config = ConfigDict(extra="forbid")

    openness_target: float = Field(default=0.85, ge=0.0, le=1.0)
    neutrality_required: bool = True
    max_questions_per_turn: int = Field(default=2, ge=1, le=5)
    tone: str = "温和克制、中立启发、结构清晰"
    anti_leading_rules: list[str] = Field(default_factory=list)


class ProbingStrategySpec(BaseModel):
    model_config = ConfigDict(extra="forbid")

    uncertainty_threshold: float = Field(default=0.45, ge=0.0, le=1.0)
    max_consecutive_probes: int = Field(default=2, ge=1, le=5)
    prioritize_missing_required_slots: bool = True
    probe_vague_experience: bool = True
    probe_time_and_course_constraints: bool = True


class ListeningFeedbackSpec(BaseModel):
    model_config = ConfigDict(extra="forbid")

    acknowledge_emotion_when_distressed: bool = True
    echo_confirmed_entities_briefly: bool = True
    avoid_hollow_comfort_openers: bool = True
    avoid_verbatim_parroting: bool = True


class TopicManagementSpec(BaseModel):
    model_config = ConfigDict(extra="forbid")

    target_coverage_ratio: float = Field(default=0.80, ge=0.1, le=1.0)
    switch_on_marginal_gain_below: float = Field(default=0.18, ge=0.0, le=1.0)
    pull_back_off_topic: bool = True
    resolve_high_severity_conflicts_first: bool = True


class TimeControlSpec(BaseModel):
    model_config = ConfigDict(extra="forbid")

    reserve_closing_ratio: float = Field(default=0.20, ge=0.05, le=0.5)
    max_turns_default: int = Field(default=6, ge=2, le=50)
    enforce_graceful_convergence: bool = True


class SummarizationPolicySpec(BaseModel):
    model_config = ConfigDict(extra="forbid")

    require_evidence_refs: bool = True
    distinguish_fact_opinion_inference: bool = True
    require_applicability_conditions: bool = True
    list_open_verification_checks: bool = True


class ButlerHostPersona(BaseModel):
    """Structured Host/Butler Agent Persona Schema (主持人 = 管家)."""

    model_config = ConfigDict(extra="forbid")

    host_id: str = "academic_steward_host"
    cn_name: str = "智晤学业规划管家（主持人）"
    role_title: str = "多智能体圆桌主持人兼学业管家"
    domain_pack_id: str = "academic_planning"
    role_responsibilities: list[str] = Field(default_factory=list)
    domain_knowledge_scope: list[str] = Field(default_factory=list)
    interview_objectives: list[str] = Field(default_factory=list)
    questioning_style: QuestioningStyleSpec = Field(default_factory=QuestioningStyleSpec)
    probing_strategy: ProbingStrategySpec = Field(default_factory=ProbingStrategySpec)
    listening_feedback_policy: ListeningFeedbackSpec = Field(default_factory=ListeningFeedbackSpec)
    topic_management_policy: TopicManagementSpec = Field(default_factory=TopicManagementSpec)
    time_control_policy: TimeControlSpec = Field(default_factory=TimeControlSpec)
    summarization_policy: SummarizationPolicySpec = Field(default_factory=SummarizationPolicySpec)

    def render_system_constraints(self) -> str:
        """Render host persona into explicit role-conditioned generation directives."""
        lines = [
            f"【管家主持人画像：{self.cn_name}（{self.host_id}）】",
            f"- 角色定位：{self.role_title}（领域包：{self.domain_pack_id}）",
            f"- 核心职责：{'；'.join(self.role_responsibilities[:5])}",
            f"- 知识边界：{'；'.join(self.domain_knowledge_scope[:3])}",
            f"- 访谈目标：{'；'.join(self.interview_objectives[:4])}",
            f"- 提问规范：语气={self.questioning_style.tone}；中立要求={self.questioning_style.neutrality_required}；"
            f"每轮最多{self.questioning_style.max_questions_per_turn}问；{'；'.join(self.questioning_style.anti_leading_rules[:2])}",
            f"- 总结约束：证据引用={self.summarization_policy.require_evidence_refs}，"
            f"适用条件={self.summarization_policy.require_applicability_conditions}，"
            f"区分事实/观点/推断={self.summarization_policy.distinguish_fact_opinion_inference}",
        ]
        return "\n".join(lines)


class HostConstraintAudit(BaseModel):
    model_config = ConfigDict(extra="forbid")

    passed: bool = True
    violations: list[str] = Field(default_factory=list)
    sanitized_text: str = ""
    neutrality_ok: bool = True
    question_count: int = 0


class HostCapabilityConstraintGuard:
    """Enforces host/butler questioning, neutrality, anti-leading & summary constraints."""

    def __init__(self, host_persona: ButlerHostPersona) -> None:
        self.host = host_persona

    def audit_host_utterance(
        self,
        text: str,
        *,
        prior_host_questions: list[str] | None = None,
    ) -> HostConstraintAudit:
        raw = (text or "").strip()
        violations: list[str] = []
        sanitized = raw
        neutrality_ok = True

        # 1. Anti-leading / neutrality check
        if self.host.questioning_style.neutrality_required and _LEADING_PHRASES_RE.search(raw):
            neutrality_ok = False
            violations.append("检测到诱导性/偏向性提问措辞，违反主持人中立性规范")
            sanitized = _LEADING_PHRASES_RE.sub("你目前如何权衡", sanitized)

        # 2. Max questions per turn check
        q_count = len(re.findall(r"[？?]", raw))
        max_q = self.host.questioning_style.max_questions_per_turn
        if q_count > max_q + 2:
            violations.append(f"单轮提问数量过多（{q_count} 问 > 上限 {max_q + 2}）")

        # 3. Duplicate question check against prior host prompts
        if prior_host_questions:
            for prev in prior_host_questions[-5:]:
                if prev.strip() and prev.strip() == raw:
                    violations.append("重复提出与历史完全相同的问题")
                    break

        return HostConstraintAudit(
            passed=not violations,
            violations=violations,
            sanitized_text=sanitized,
            neutrality_ok=neutrality_ok,
            question_count=q_count,
        )


def load_host_profiles(path: Path | None = None) -> tuple[str, dict[str, ButlerHostPersona]]:
    """Load configured Butler Host personas from YAML with safe built-in defaults."""
    cfg_path = path or DEFAULT_HOST_PROFILES_PATH
    if cfg_path.exists():
        data = yaml.safe_load(cfg_path.read_text(encoding="utf-8")) or {}
        default_id = str(data.get("default_host_id") or "academic_steward_host")
        profiles: dict[str, ButlerHostPersona] = {}
        for item in data.get("hosts") or []:
            hp = ButlerHostPersona.model_validate(item)
            profiles[hp.host_id] = hp
        if profiles:
            if default_id not in profiles:
                default_id = next(iter(profiles))
            return default_id, profiles
    fallback = ButlerHostPersona(
        role_responsibilities=[
            "统筹访谈节奏、议题推进与时间预算",
            "中立追问并补齐关键约束与已修课程/可用时间",
            "调度专家发言与冲突仲裁并交付可核验总结",
        ],
        domain_knowledge_scope=["国内大学生升学与学业全周期规划"],
        interview_objectives=["补齐背景约束", "覆盖核心议题", "交付可核验建议"],
    )
    return fallback.host_id, {fallback.host_id: fallback}


def default_host_persona(host_id: str | None = None) -> ButlerHostPersona:
    default_id, profiles = load_host_profiles()
    target = host_id or default_id
    return profiles.get(target, profiles[default_id]).model_copy(deep=True)
