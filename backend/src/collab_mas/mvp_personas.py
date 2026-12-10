"""Configuration and routing for domestic admissions mentors (v1.15 Formal-JSON Contract, 5-State CheckList & Annual Gate)."""
import json
import logging
import os
import re
import tempfile
import threading
from pathlib import Path
from typing import Any, Literal
from uuid import uuid4

import yaml
from pydantic import BaseModel, ConfigDict, Field, model_validator

from .models.registry import CUSTOM_PERSONAS_FILE_LOCK, resolve_default_data_dir
from .persona_lab.v1_11_runtime_hardening import (
    predict_major_topic_v1_11,
    select_v1_11_conditional_rules_or_clarify,
)
from .persona_lab.v1_12_structured_gating import (
    extract_student_constraints_checklist,
    select_v1_12_structured_rules_or_clarify,
)
from .persona_lab.v1_13_counterfactual_and_capsules import (
    select_v1_13_structured_rules_or_clarify,
)
from .persona_lab.v1_14_attribution_and_tense import (
    select_v1_14_structured_rules_or_clarify,
)
from .persona_lab.v1_15_formal_json_contract import (
    load_annual_refresh_table,
    select_v1_15_rules_with_annual_policy,
)
from .persona_lab.v1_16_fine_grained_attribution import (
    select_v1_16_rules_with_annual_policy,
)

logger = logging.getLogger(__name__)

REPO_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_V1_16_PERSONAS_PATH = (
    REPO_ROOT / "configs" / "personas" / "v1_16_runtime" / "personas_v1_16_canonical.json"
)
DEFAULT_V1_16_ANNUAL_TABLE_PATH = (
    REPO_ROOT / "configs" / "personas" / "v1_16_runtime" / "annual_verification_refresh_table.json"
)
DEFAULT_V1_15_PERSONAS_PATH = (
    REPO_ROOT / "configs" / "personas" / "v1_15_runtime" / "personas_v1_15_canonical.json"
)
DEFAULT_V1_15_ANNUAL_TABLE_PATH = (
    REPO_ROOT / "configs" / "personas" / "v1_15_runtime" / "annual_verification_refresh_table.json"
)
DEFAULT_V1_14_PERSONAS_PATH = (
    REPO_ROOT / "configs" / "personas" / "v1_14_runtime" / "personas_v1_14_canonical.json"
)
DEFAULT_V1_13_PERSONAS_PATH = (
    REPO_ROOT / "configs" / "personas" / "v1_13_runtime" / "personas_v1_13_canonical.json"
)
DEFAULT_V1_12_PERSONAS_PATH = (
    REPO_ROOT / "configs" / "personas" / "v1_12_runtime" / "personas_v1_12_canonical.json"
)
DEFAULT_V1_11_PERSONAS_PATH = (
    REPO_ROOT / "configs" / "personas" / "v1_11_runtime" / "personas_v1_11_canonical.json"
)
DEFAULT_V72_PERSONAS_PATH = (
    REPO_ROOT / "deliverables" / "zhiwu_v1_10_persona_revision" / "personas_v1_10_canonical.json"
)
DEFAULT_V71_PERSONAS_PATH = (
    REPO_ROOT / "deliverables" / "zhiwu_v1_9_persona_refinement" / "personas_v1_9_canonical.json"
)

V1_11_TOPIC_TO_YAML_MENTORS: dict[str, list[str]] = {
    "T01_专业选择与转专业": ["AcademicPositioningAgent", "PathwayStrategyAgent", "TopicSupervisorAgent"],
    "T02_考研择校与跨考复试": ["PathwayStrategyAgent", "AcademicPositioningAgent", "CompetencyCoachingAgent"],
    "T03_保研夏令营与科研套磁": ["AcademicPositioningAgent", "CompetencyCoachingAgent", "PathwayStrategyAgent"],
    "T04_读博深造与学术路径": ["CompetencyCoachingAgent", "PathwayStrategyAgent", "AcademicPositioningAgent"],
    "T05_留学申请与中外合办": ["PathwayStrategyAgent", "AcademicPositioningAgent", "TopicSupervisorAgent"],
    "T06_升学就业与考公抉择": ["PathwayStrategyAgent", "TopicSupervisorAgent", "AcademicPositioningAgent"],
}

Topic = Literal[
    "positioning",
    "recommendation",
    "pathway",
    "preparation",
    "advisor",
    "course_selection",
    "research_onboarding",
    "practice_planning",
    "foreign",
    "integrity",
]
PATTERNS = [
    ("foreign", r"留学|海外|出国|港澳|香港|澳门|新加坡|英国|美国|境外"),
    ("integrity", r"代写|替考|考试作弊|伪造(?:成绩|经历|简历)"),
    ("advisor", r"联系导师|导师选择|选导师|套磁|课题组"),
    ("preparation", r"408|306|396|复试|备考|复习|考试科目|初试|文书|推荐信"),
    ("positioning", r"择校|选校|院校|分数线|录取|报考点|报考条件|专业目录"),
    ("recommendation", r"保研|推免|夏令营|预推免"),
    ("pathway", r"考研|跨考|考博|申博|读博|直博|硕转博|读研|硕士|专硕|学硕|非全日制|学科教学|公费师范|定向(?:培养|就业|报考)|博士|升学|调剂|研究生"),
    ("course_selection", r"选课|退课|课程取舍|专业选修|通识课|先修课|重修|刷分|学分|培养方案|辅修|微专业|已修课程|排课"),
    ("research_onboarding", r"科研入门|进组|实验室入门|读论文|文献调研|代码复现|大创|本科科研|科研起步|零基础科研|科研方向选择|开题"),
    ("practice_planning", r"实践安排|寒暑假实践|暑期实习|日常实习|工程项目实践|竞赛备赛|社会实践|课外实践|时间分配"),
]

# 三层归属的显式声明：Fixed 不因对话改变，Stable 只由画像抽样/配置决定，Adaptive 单独存于会话状态。
FIXED_FIELDS: tuple[str, ...] = (
    "role_id", "cn_name", "focus", "allowed_topics", "blocked_topics", "knowledge_boundary",
)
STABLE_FIELDS: tuple[str, ...] = (
    "speaking_style", "negative_triggers", "positive_triggers", "reaction_chain",
    "behavioral_params", "emotional_baseline",
)


class MentorPersona(BaseModel):
    model_config = ConfigDict(extra="forbid")
    role_id: str
    cn_name: str
    focus: str
    memory_route: Literal["top", "bot", "con"]
    radar_scores: dict[Topic, int] = Field(min_length=1)
    allowed_topics: list[Topic] = Field(min_length=1)
    blocked_topics: list[Topic]
    # Stable 层：说话风格与情绪反应配置（Fixed 层是上面的身份与职责）
    speaking_style: str = ""
    negative_triggers: list[str] = Field(default_factory=list)
    positive_triggers: list[str] = Field(default_factory=list)
    reaction_chain: list[str] = Field(default_factory=list)
    knowledge_boundary: list[str] = Field(default_factory=list)
    emotional_baseline: float = Field(default=5.0, ge=0.0, le=10.0)
    # 可选行为辅助参数（耐心、戒备、表现性、攻击性、情绪稳定性），取值 0–10。
    behavioral_params: dict[str, int] = Field(default_factory=dict)
    # 每位导师绑定 models.yaml 中的 provider；未配置或缺少 API Key 时由注册表回落本地 Qwen。
    provider: str | None = None

    @model_validator(mode="after")
    def validate_boundary(self):
        if any(not 0 <= score <= 100 for score in self.radar_scores.values()):
            raise ValueError("Radar scores must be in [0, 100]")
        if set(self.allowed_topics) & set(self.blocked_topics) or not set(self.allowed_topics) <= self.radar_scores.keys():
            raise ValueError("Allowed topics must have radar scores and cannot be blocked")
        if self.reaction_chain and len(self.reaction_chain) < 2:
            raise ValueError("Reaction chain needs at least two stages")
        if any(not 0 <= value <= 10 for value in self.behavioral_params.values()):
            raise ValueError("Behavioral params must be in [0, 10]")
        if any(not str(key).strip() for key in self.behavioral_params):
            raise ValueError("Behavioral param names cannot be empty")
        if not self.knowledge_boundary:
            raise ValueError("Fixed layer requires a non-empty knowledge boundary")
        return self

    def validates_layers(self) -> dict[str, list[str]]:
        """校验 Fixed / Stable 字段归属没有漂移，返回分层字段清单。"""
        layers = self.layers()
        if set(layers["fixed"]) != set(FIXED_FIELDS) or set(layers["stable"]) != set(STABLE_FIELDS):
            raise ValueError("Persona layers do not match declared Fixed/Stable fields")
        if set(FIXED_FIELDS) & set(STABLE_FIELDS):
            raise ValueError("Fixed and Stable layers must be disjoint")
        return {"fixed": sorted(FIXED_FIELDS), "stable": sorted(STABLE_FIELDS)}

    def accepts(self, topic):
        return topic in self.allowed_topics and topic not in self.blocked_topics

    def layers(self) -> dict[str, dict]:
        """按 Fixed / Stable / Adaptive 三层暴露画像字段。"""
        return {
            "fixed": {"role_id": self.role_id, "cn_name": self.cn_name, "focus": self.focus,
                      "allowed_topics": self.allowed_topics, "blocked_topics": self.blocked_topics,
                      "knowledge_boundary": self.knowledge_boundary},
            "stable": {"speaking_style": self.speaking_style,
                       "negative_triggers": self.negative_triggers,
                       "positive_triggers": self.positive_triggers,
                       "reaction_chain": self.reaction_chain,
                       "behavioral_params": self.behavioral_params,
                       "emotional_baseline": self.emotional_baseline},
        }


# 年度快照里需要注入生成提示的客观状态与描述字段。
LIFE_STATE_LABELS: dict[str, str] = {
    "age": "年龄", "education": "学历", "occupation": "职业", "marital": "婚姻",
    "children": "子女", "location": "居住地", "income": "收入",
}
SNAPSHOT_DIGEST_FIELDS: dict[str, str] = {
    "goal": "目标", "skills": "技能",
    "public_context": "普通情境表现", "intimate_context": "亲密情境表现",
    "conflict_context": "冲突情境表现",
}


def _snapshot_attr(snapshot: Any, name: str, default: Any = None) -> Any:
    if snapshot is None:
        return default
    if isinstance(snapshot, dict):
        return snapshot.get(name, default)
    return getattr(snapshot, name, default)


def snapshot_applies(snapshot: Any, role_id: str, lead_id: str = "") -> bool:
    """快照指定 mentor_id 时只覆盖该导师；未指定时应用于本轮主讲导师。"""
    if snapshot is None:
        return False
    target = str(_snapshot_attr(snapshot, "mentor_id", "") or "") or lead_id
    return target == role_id


def persona_with_snapshot(persona: MentorPersona, snapshot: Any) -> MentorPersona:
    """用年度快照的 Stable 情绪配置生成本次会话的画像副本，不修改原配置。"""
    if snapshot is None:
        return persona
    profile = _snapshot_attr(snapshot, "emotion_profile", {}) or {}
    updates: dict[str, Any] = {}
    for key in ("negative_triggers", "positive_triggers"):
        values = [str(item).strip() for item in (profile.get(key) or []) if str(item).strip()]
        if values:
            updates[key] = values[:12]
    chain = [str(item).strip() for item in (profile.get("reaction_chain") or []) if str(item).strip()]
    if len(chain) >= 2:
        updates["reaction_chain"] = chain[:6]
    style = str(profile.get("speaking_style") or "").strip()
    if style:
        updates["speaking_style"] = style[:240]
    params = {
        str(key)[:40]: int(value)
        for key, value in (profile.get("behavioral_params") or {}).items()
        if isinstance(value, (int, float)) and 0 <= value <= 10
    }
    if params:
        updates["behavioral_params"] = params
    return persona.model_copy(update=updates) if updates else persona


def snapshot_context(snapshot: Any) -> str:
    """把目标年份的客观状态与年度描述压成一句可注入生成提示的背景。"""
    if snapshot is None:
        return ""
    state = _snapshot_attr(snapshot, "state", {}) or {}
    components = _snapshot_attr(snapshot, "components", {}) or {}
    parts: list[str] = []
    for key, label in LIFE_STATE_LABELS.items():
        value = state.get(key)
        if value is None or str(value).strip() == "":
            continue
        if key == "children":
            try:
                if int(value or 0) == 0:
                    continue
            except (TypeError, ValueError):
                pass
        parts.append(f"{label} {value}")
    digest: list[str] = []
    for key, label in SNAPSHOT_DIGEST_FIELDS.items():
        text = str(components.get(key) or "").strip()
        if text:
            digest.append(f"{label}：{text[:80]}")
    state_text = "；".join(parts)
    digest_text = "；".join(digest[:6])
    return "；".join(part for part in (state_text, digest_text) if part)[:480]


class Archetype(BaseModel):
    model_config = ConfigDict(extra="forbid")
    id: str
    label: str
    weights: dict[str, int]
    # 推荐列表可按原型给 1~N 位导师，不再固定三位。
    mentors: list[str] = Field(min_length=1, max_length=12)


class PersonaDirectory:
    def __init__(self, config: Path, v71_personas_path: Path | None = None, custom_store_path: Path | None = None):
        self._lock = threading.RLock()
        def load(name, key, model):
            return [model.model_validate(x) for x in yaml.safe_load(
                (config / name).read_text(encoding="utf-8-sig"))[key]]

        mentors = load("proposers.yaml", "proposers", MentorPersona)
        for mentor in mentors:
            mentor.validates_layers()
        self.mentors = {item.role_id: item for item in mentors}
        self.curated_mentors: dict[str, MentorPersona] = self._load_curated_teacher_mentors(config)
        self.custom_mentors: dict[str, MentorPersona] = {}
        self.custom_store_path: Path | None = (
            custom_store_path
            if custom_store_path is not None
            else (None if os.getenv("PYTEST_CURRENT_TEST") else (resolve_default_data_dir() / "custom_personas.json"))
        )
        self._load_custom_mentors()
        self.archetypes = load("student_archetypes.yaml", "student_archetypes", Archetype)
        if len(mentors) != len(self.mentors) or any(
            len(set(item.mentors)) != len(item.mentors) or not set(item.mentors) <= self.mentors.keys()
            for item in self.archetypes
        ):
            raise ValueError("Invalid mentor assignments")

        # Load v1.16 Docker-packaged runtime personas first (fallback to v1.15 / v1.14 / v1.13 / v1.12 / v1.11 / v1.10 / v1.9)
        local_v1_16 = config / "v1_16_runtime" / "personas_v1_16_canonical.json"
        local_v1_15 = config / "v1_15_runtime" / "personas_v1_15_canonical.json"
        local_v1_14 = config / "v1_14_runtime" / "personas_v1_14_canonical.json"
        local_v1_13 = config / "v1_13_runtime" / "personas_v1_13_canonical.json"
        local_v1_12 = config / "v1_12_runtime" / "personas_v1_12_canonical.json"
        local_v1_11 = config / "v1_11_runtime" / "personas_v1_11_canonical.json"
        if v71_personas_path is not None:
            cand_path = Path(v71_personas_path)
        elif local_v1_16.exists():
            cand_path = local_v1_16
        elif DEFAULT_V1_16_PERSONAS_PATH.exists():
            cand_path = DEFAULT_V1_16_PERSONAS_PATH
        elif local_v1_15.exists():
            cand_path = local_v1_15
        elif DEFAULT_V1_15_PERSONAS_PATH.exists():
            cand_path = DEFAULT_V1_15_PERSONAS_PATH
        elif local_v1_14.exists():
            cand_path = local_v1_14
        elif DEFAULT_V1_14_PERSONAS_PATH.exists():
            cand_path = DEFAULT_V1_14_PERSONAS_PATH
        elif local_v1_13.exists():
            cand_path = local_v1_13
        elif DEFAULT_V1_13_PERSONAS_PATH.exists():
            cand_path = DEFAULT_V1_13_PERSONAS_PATH
        elif local_v1_12.exists():
            cand_path = local_v1_12
        elif DEFAULT_V1_12_PERSONAS_PATH.exists():
            cand_path = DEFAULT_V1_12_PERSONAS_PATH
        elif local_v1_11.exists():
            cand_path = local_v1_11
        elif DEFAULT_V1_11_PERSONAS_PATH.exists():
            cand_path = DEFAULT_V1_11_PERSONAS_PATH
        elif DEFAULT_V72_PERSONAS_PATH.exists():
            cand_path = DEFAULT_V72_PERSONAS_PATH
        else:
            cand_path = DEFAULT_V71_PERSONAS_PATH

        self.canonical_personas_path: Path = cand_path
        self.v71_personas: list[dict[str, Any]] = []
        self.v71_by_id: dict[str, dict[str, Any]] = {}
        self.persona_version: str = "legacy_yaml"
        self.annual_refresh_table: dict[str, dict[str, Any]] = load_annual_refresh_table(
            cand_path.parent / "annual_verification_refresh_table.json"
            if (cand_path.parent / "annual_verification_refresh_table.json").exists()
            else DEFAULT_V1_15_ANNUAL_TABLE_PATH
        )
        if cand_path.exists():
            self.v71_personas = json.loads(cand_path.read_text(encoding="utf-8"))
            self.v71_by_id = {p["persona_id"]: p for p in self.v71_personas}
            self.persona_version = str(self.v71_personas[0].get("persona_version", "v1.15")) if self.v71_personas else "legacy_yaml"

    def route_v1_11(self, raw_text: str, query_type: str = "strategy") -> dict[str, Any]:
        """Routes raw student text into v1.12 canonical personas with tri-state structured gating & concise action capsules."""
        if not self.v71_personas:
            return {
                "persona_version": self.persona_version,
                "predicted_major": None,
                "predicted_topic": None,
                "route_mode": "LEGACY_YAML_ONLY",
                "intent_temporal": None,
                "v1_12_persona": None,
                "v1_12_rule_gate": None,
                "v1_11_persona": None,
                "v1_11_rule_gate": None,
                "v71_persona": None,
                "v71_rule_gate": None,
            }
        pm_pred, pt_pred = predict_major_topic_v1_11(raw_text)
        exact_mt = [p for p in self.v71_personas if p["major"] == pm_pred and p["topic"] == pt_pred]
        gen_t = [p for p in self.v71_personas if p["major"] == "00_跨学科与通用升学规划" and p["topic"] == pt_pred]
        chosen = exact_mt[0] if exact_mt else (gen_t[0] if gen_t else self.v71_personas[0])
        route_mode = "RAW_EXACT_MAJOR_TOPIC" if exact_mt else ("RAW_CANONICAL_GENERAL_TOPIC" if gen_t else "FALLBACK_FIRST")
        def _run_gate(q_txt: str, p_obj: dict[str, Any]) -> dict[str, Any]:
            if self.persona_version == "v1.16":
                return select_v1_16_rules_with_annual_policy(
                    q_txt,
                    p_obj,
                    pt_pred,
                    query_type=query_type,
                    max_rules=2,
                    annual_refresh_table=self.annual_refresh_table,
                    enforce_annual_gate=True,
                )
            if self.persona_version == "v1.15":
                return select_v1_15_rules_with_annual_policy(
                    q_txt,
                    p_obj,
                    pt_pred,
                    query_type=query_type,
                    max_rules=2,
                    annual_refresh_table=self.annual_refresh_table,
                    enforce_annual_gate=True,
                )
            gate_fn = (
                select_v1_14_structured_rules_or_clarify
                if self.persona_version == "v1.14"
                else (
                    select_v1_13_structured_rules_or_clarify
                    if self.persona_version == "v1.13"
                    else (
                        select_v1_12_structured_rules_or_clarify
                        if self.persona_version == "v1.12"
                        else select_v1_11_conditional_rules_or_clarify
                    )
                )
            )
            return gate_fn(q_txt, p_obj, pt_pred, query_type=query_type, max_rules=2)

        gate = _run_gate(raw_text, chosen)
        rule_source_persona_id = chosen["persona_id"]
        # Hierarchical general-topic check: if exact (major, topic) matched 0 rules & 0 annual refs, check canonical
        # cross-discipline persona for the SAME topic under the exact same structured gate.
        if (
            not gate["selected_rule_ids"]
            and not gate.get("retrieval_reference_rule_ids")
            and exact_mt
            and gen_t
            and gen_t[0]["persona_id"] != chosen["persona_id"]
            and query_type in ("strategy", "cross_major")
        ):
            gen_gate = _run_gate(raw_text, gen_t[0])
            if (
                gen_gate["selected_rule_ids"]
                or gen_gate.get("retrieval_reference_rule_ids")
                or (not gate.get("clarification_question") and gen_gate.get("clarification_question"))
            ):
                gate = gen_gate
                rule_source_persona_id = gen_t[0]["persona_id"]
                route_mode = (
                    "RAW_EXACT_MAJOR_TOPIC_PLUS_GENERAL_RULE"
                    if (gen_gate["selected_rule_ids"] or gen_gate.get("retrieval_reference_rule_ids"))
                    else "RAW_EXACT_MAJOR_TOPIC_PLUS_GENERAL_CLARIFY"
                )
        persona_payload = {
            "persona_id": chosen["persona_id"],
            "title": chosen["title"],
            "decision_tier": chosen["decision_tier"],
            "major": chosen["major"],
            "topic": chosen["topic"],
            "routing_role": chosen.get("v71_routing_role", ""),
            "injectable_rule_count": len(chosen.get("STRATEGY", [])),
            "quarantined_rule_count": len(chosen.get("quarantined_rules", [])),
            "bootstrap_jaccard_mean": chosen.get("bootstrap_jaccard_mean"),
            "structured_demand_profile": {
                "academic_stages": chosen.get("structured_demand_profile", {}).get("academic_stages", []),
                "core_dilemma_axes": chosen.get("structured_demand_profile", {}).get("core_dilemma_axes", []),
                "missing_info_clarification_prompts": chosen.get("structured_demand_profile", {}).get(
                    "missing_info_clarification_prompts", []
                ),
            },
        }
        gate_payload = {
            "gate_version": gate.get("gate_version", "v1.15_formal_json_and_annual_gate"),
            "rule_source_persona_id": rule_source_persona_id,
            "injection_mode": gate["injection_mode"],
            "selected_rule_ids": gate["selected_rule_ids"],
            "selected_cond_action_reason_capsules": gate.get("selected_cond_action_reason_capsules", []),
            "selected_action_reason_capsules": gate.get("selected_action_reason_capsules", []),
            "selected_action_capsules": gate.get("selected_action_capsules", []),
            "selected_rules": gate["selected_rules"],
            "retrieval_reference_rule_ids": gate.get("retrieval_reference_rule_ids", []),
            "retrieval_reference_notes": gate.get("retrieval_reference_notes", []),
            "annual_gate_enforced": gate.get("annual_gate_enforced", False),
            "student_constraints": extract_student_constraints_checklist(raw_text),
            "propositions": gate.get("propositions", []),
            "self_current_text": gate.get("self_current_text", ""),
            "clarification_question": gate["clarification_question"],
            "missing_condition_id": gate.get("missing_condition_id"),
            "match_diagnostics": gate.get("match_diagnostics", []),
        }
        return {
            "persona_version": self.persona_version,
            "predicted_major": pm_pred,
            "predicted_topic": pt_pred,
            "route_mode": route_mode,
            "intent_temporal": gate.get("intent_temporal"),
            "v1_12_persona": persona_payload,
            "v1_12_rule_gate": gate_payload,
            # Backward-compatible keys
            "v1_11_persona": persona_payload,
            "v1_11_rule_gate": gate_payload,
            "v71_persona": persona_payload,
            "v71_rule_gate": gate_payload,
        }

    def route_v1_12(self, raw_text: str, query_type: str = "strategy") -> dict[str, Any]:
        """Primary v1.12 structured tri-state router."""
        return self.route_v1_11(raw_text, query_type=query_type)

    def route_v71(self, raw_text: str, query_type: str = "strategy") -> dict[str, Any]:
        """Backward-compatible alias delegating to v1.11 4-gate runtime router."""
        return self.route_v1_11(raw_text, query_type=query_type)

    def quiz(self, values):
        text = " ".join(values)
        best = max(self.archetypes, key=lambda item: sum(
            weight for keyword, weight in item.weights.items() if keyword in text))
        score = sum(weight for keyword, weight in best.weights.items() if keyword in text)
        return (best if score else None), list(best.mentors if score else self.mentors)

    def quiz_with_v1_11(self, values: list[str]) -> tuple[Archetype | None, list[str], dict[str, Any]]:
        profile, recommendations = self.quiz(values)
        raw_text = " ".join(str(v) for v in values if v)
        v1_11_info = self.route_v1_11(raw_text)
        # Align mentor recommendations with v1.11 routed topic when YAML archetype has no match or negated intent overruled it
        pt_pred = v1_11_info.get("predicted_topic")
        mapped = [m for m in V1_11_TOPIC_TO_YAML_MENTORS.get(pt_pred or "", []) if m in self.mentors]
        intent_info = v1_11_info.get("intent_temporal") or {}
        if mapped and (profile is None or intent_info.get("negated_intents")):
            recommendations = mapped
        return profile, recommendations, v1_11_info

    def quiz_with_v71(self, values: list[str]) -> tuple[Archetype | None, list[str], dict[str, Any]]:
        return self.quiz_with_v1_11(values)

    @staticmethod
    def _load_curated_teacher_mentors(config: Path) -> dict[str, MentorPersona]:
        """Load curated LEPIS teacher personas so they can also join live roundtable chat alongside core mentors."""
        candidates = [
            config / "v1_22_lepis_curated" / "teacher_personas_5_v1_3.json",
            REPO_ROOT / "configs" / "personas" / "v1_22_lepis_curated" / "teacher_personas_5_v1_3.json",
        ]
        path = next((p for p in candidates if p.exists()), None)
        if path is None:
            return {}
        try:
            raw = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            return {}
        items = raw.get("personas", []) if isinstance(raw, dict) else raw
        out: dict[str, MentorPersona] = {}
        for idx, item in enumerate(items):
            if not isinstance(item, dict):
                continue
            pid = str(item.get("persona_id") or "").strip()
            if not pid:
                continue
            name = str(item.get("synthetic_name") or pid).strip()
            cluster = str(item.get("cluster_name") or "国内升学规划指导").strip()
            style = str(item.get("speaking_style") or "客观务实，先核对条件再给建议").strip()
            kb = [str(x).strip() for x in (item.get("knowledge_boundary") or []) if str(x).strip()]
            if not kb:
                kb = ["不承诺录取结果", "仅限国内升学规划"]
            neg = [str(x).strip() for x in (item.get("negative_triggers") or []) if str(x).strip()]
            pos = [str(x).strip() for x in (item.get("positive_triggers") or []) if str(x).strip()]
            bp = item.get("behavior_params") if isinstance(item.get("behavior_params"), dict) else {}
            scaled_bp = {
                str(k): max(0, min(10, int(round(float(v) * 10))))
                for k, v in bp.items()
                if isinstance(v, (int, float))
            }
            route_cycle: tuple[Literal["top", "bot", "con"], ...] = ("top", "con", "bot")
            out[pid] = MentorPersona(
                role_id=pid,
                cn_name=name,
                focus=f"{cluster}（{style[:32]}）",
                memory_route=route_cycle[idx % 3],
                radar_scores={
                    "positioning": 84,
                    "recommendation": 82,
                    "pathway": 88,
                    "preparation": 82,
                    "advisor": 80,
                    "course_selection": 82,
                    "research_onboarding": 84,
                    "practice_planning": 84,
                },
                allowed_topics=[
                    "positioning",
                    "recommendation",
                    "pathway",
                    "preparation",
                    "advisor",
                    "course_selection",
                    "research_onboarding",
                    "practice_planning",
                ],
                blocked_topics=["foreign", "integrity"],
                speaking_style=style,
                negative_triggers=neg[:8],
                positive_triggers=pos[:8],
                reaction_chain=["停顿", "缩短回答", "明确拒绝"],
                knowledge_boundary=kb[:6],
                emotional_baseline=5.2,
                behavioral_params=scaled_bp,
                provider="deepseek_chat",
            )
        return out

    @property
    def all_mentors(self) -> dict[str, MentorPersona]:
        """All selectable mentors: core YAML proposers + curated LEPIS teacher personas + dynamic custom mentors."""
        with self._lock:
            return {**self.mentors, **self.curated_mentors, **self.custom_mentors}

    def resolve_mentor(self, role_id: str) -> MentorPersona | None:
        with self._lock:
            return self.custom_mentors.get(role_id) or self.mentors.get(role_id) or self.curated_mentors.get(role_id)

    @staticmethod
    def build_custom_mentor_persona(
        *,
        name: str,
        role_id: str | None = None,
        focus: str = "",
        cluster_name: str = "",
        speaking_style: str = "",
        knowledge_boundary: list[str] | None = None,
        negative_triggers: list[str] | None = None,
        positive_triggers: list[str] | None = None,
        emotional_baseline: float = 5.5,
        provider: str | None = "deepseek_chat",
    ) -> MentorPersona:
        clean_name = name.strip()
        if not clean_name:
            raise ValueError("导师角色名称不能为空")
        clean_id = (role_id or "").strip()
        if not clean_id:
            clean_id = f"CUSTOM_M_{uuid4().hex[:8].upper()}"
        if knowledge_boundary is None:
            kb = ["不承诺录取结果", "仅限国内升学规划"]
        else:
            kb = [str(x).strip() for x in knowledge_boundary if str(x).strip()]
        resolved_focus = (focus or "").strip() or (cluster_name or "").strip() or f"{clean_name}专属升学规划视角"
        resolved_style = (speaking_style or "").strip() or "客观务实，结合学生条件给出清晰可执行建议"
        return MentorPersona(
            role_id=clean_id,
            cn_name=clean_name,
            focus=resolved_focus[:200],
            memory_route="con",
            radar_scores={
                "positioning": 86,
                "recommendation": 86,
                "pathway": 88,
                "preparation": 86,
                "advisor": 86,
                "course_selection": 84,
                "research_onboarding": 85,
                "practice_planning": 85,
            },
            allowed_topics=[
                "positioning",
                "recommendation",
                "pathway",
                "preparation",
                "advisor",
                "course_selection",
                "research_onboarding",
                "practice_planning",
            ],
            blocked_topics=["foreign", "integrity"],
            speaking_style=resolved_style[:200],
            negative_triggers=[str(x).strip() for x in (negative_triggers or []) if str(x).strip()][:10],
            positive_triggers=[str(x).strip() for x in (positive_triggers or []) if str(x).strip()][:10],
            reaction_chain=["停顿", "缩短回答", "明确拒绝"],
            knowledge_boundary=kb[:8],
            emotional_baseline=max(0.0, min(10.0, float(emotional_baseline))),
            provider=provider,
        )

    def add_or_update_custom_mentor(self, mentor: MentorPersona) -> MentorPersona:
        """Dynamically register or update a custom mentor role at runtime (thread-safe)."""
        with self._lock:
            if mentor.role_id in self.mentors or mentor.role_id in self.curated_mentors:
                raise ValueError(f"角色 ID 与内置导师冲突：{mentor.role_id}")
            mentor.validates_layers()
            self.custom_mentors[mentor.role_id] = mentor
            self._persist_custom_mentors()
            return mentor

    def remove_custom_mentor(self, role_id: str) -> None:
        with self._lock:
            if role_id in self.mentors or role_id in self.curated_mentors:
                raise ValueError("内置导师角色不可删除")
            if role_id not in self.custom_mentors:
                raise KeyError(f"未找到自定义导师：{role_id}")
            del self.custom_mentors[role_id]
            self._persist_custom_mentors()

    def _load_custom_mentors(self) -> None:
        if self.custom_store_path is None or not self.custom_store_path.is_file():
            return
        try:
            raw = json.loads(self.custom_store_path.read_text(encoding="utf-8"))
            for item in (raw.get("mentors") or []) if isinstance(raw, dict) else []:
                if not isinstance(item, dict):
                    continue
                m = MentorPersona.model_validate(item)
                if m.role_id not in self.mentors and m.role_id not in self.curated_mentors:
                    self.custom_mentors[m.role_id] = m
        except Exception:
            pass

    def _persist_custom_mentors(self) -> None:
        if self.custom_store_path is None:
            return
        with CUSTOM_PERSONAS_FILE_LOCK:
            try:
                existing: dict[str, Any] = {}
                if self.custom_store_path.is_file():
                    parsed = json.loads(self.custom_store_path.read_text(encoding="utf-8"))
                    if isinstance(parsed, dict):
                        existing = parsed
                existing["mentors"] = [m.model_dump() for m in self.custom_mentors.values()]
                self.custom_store_path.parent.mkdir(parents=True, exist_ok=True)
                payload_text = json.dumps(existing, ensure_ascii=False, indent=2)
                fd, tmp_name = tempfile.mkstemp(dir=str(self.custom_store_path.parent), prefix=".mentors_", suffix=".tmp")
                try:
                    with os.fdopen(fd, "w", encoding="utf-8") as fh:
                        fh.write(payload_text)
                    os.replace(tmp_name, self.custom_store_path)
                except Exception:
                    try:
                        os.unlink(tmp_name)
                    except OSError:
                        pass
                    raise
            except OSError as exc:
                logger.warning("Failed to persist custom mentors to %s: %s", self.custom_store_path, exc)

    def list_all_mentors(self) -> list[dict[str, Any]]:
        """Expose every selectable mentor (core + curated + dynamic custom) with zero count cap."""
        with self._lock:
            result: list[dict[str, Any]] = []
            for role_id, mentor in self.mentors.items():
                d = mentor.model_dump(exclude={"provider"})
                d["source"] = "core"
                d["is_custom"] = False
                result.append(d)
            for role_id, mentor in self.curated_mentors.items():
                if role_id in self.mentors:
                    continue
                d = mentor.model_dump(exclude={"provider"})
                d["source"] = "curated_persona"
                d["is_custom"] = False
                result.append(d)
            for role_id, mentor in self.custom_mentors.items():
                if role_id in self.mentors or role_id in self.curated_mentors:
                    continue
                d = mentor.model_dump(exclude={"provider"})
                d["source"] = "custom"
                d["is_custom"] = True
                result.append(d)
            return result

    def route(self, topic, preferred, selected):
        with self._lock:
            pool = dict(self.mentors)
            for rid in (selected or []):
                if rid in self.curated_mentors:
                    pool[rid] = self.curated_mentors[rid]
                elif rid in self.custom_mentors:
                    pool[rid] = self.custom_mentors[rid]
            if preferred and preferred in self.curated_mentors:
                pool[preferred] = self.curated_mentors[preferred]
            elif preferred and preferred in self.custom_mentors:
                pool[preferred] = self.custom_mentors[preferred]
        eligible = [m for m in pool.values() if m.accepts(topic)]
        return sorted(eligible, key=lambda m: (
            m.role_id != preferred, m.role_id not in selected, -m.radar_scores[topic]))


def detect_topic(text):
    return next((topic for topic, pattern in PATTERNS if re.search(pattern, text, re.I)), None)


# 知识边界守卫：把配置里的边界条目映射到可机检的违规表述。
# 未登记的条目不做文本判定，避免用臆造规则限制导师表达。
BOUNDARY_GUARD_PATTERNS: dict[str, str] = {
    "不承诺录取结果": r"保证录取|包录取|包过|稳上|一定能上|一定录取|确保录取|百分百录取",
    "不提供内部名额": r"内部名额|内部指标|内部渠道|保名额|走内部",
    "不代写材料": r"代写|帮你写|替你写|我直接写|给你写好",
    "不伪造经历": r"伪造|虚构经历|编造经历|帮你编",
    "不替学生做最终选择": r"听我的|你必须选|你应该选|替你决定|直接定",
    "不代替学生提交材料": r"替你提交|帮你提交|代你提交|帮你报名|替你报名",
}


def guard_boundary(text: str, boundaries: list[str] | None) -> list[str]:
    """返回文本命中的知识边界条目；情绪再差也不能生成越界承诺或代办表述。"""
    hits: list[str] = []
    for item in boundaries or []:
        pattern = BOUNDARY_GUARD_PATTERNS.get(item)
        if pattern and re.search(pattern, text):
            hits.append(item)
    return hits
