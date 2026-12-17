"""v1.17 4-Role Multi-Agent Roundtable Architecture.

Implements the exact 4-component architecture grounded in:
  - ReConcile (Chen et al., ACL 2024): Round-table multi-round consensus with confidence-weighted voting
  - MAD (Liang et al., EMNLP 2024): Supervisor/Judge-managed divergent debate & adaptive breaking
  - A-MEM (Xu et al., NeurIPS 2025): AdminSecretary structured, entity-linked, evolving minutes ledger
  - Cognitive Appraisal & EmoBench (ACL/EMNLP 2024-2025): Bidirectional student distress & mentor appraisal

Roles:
  1. StudentInputHub        — student-side intake, v1.16 proposition/constraint parsing, distress appraisal
  2. RoundtableSupervisor   — panel/agenda planning, loop control, conflict arbitration, convergence & synthesis
  3. AdminSecretary         — records & evolves structured minutes (constraints, [KB_*] facts, stances, conflicts,
                              open questions, annual warnings, agreed actions, emotion ledger) across rounds
  4. MultiAgentDiscussionLoop — bounded multi-round mentor discussion (Round 1 proposals -> Round 2..R critique
                                & refinement strictly conditioned on AdminSecretary's compact minutes)
"""
from __future__ import annotations

import inspect
import json
import re
import time
from typing import Any, Callable, Literal

from pydantic import BaseModel, ConfigDict, Field

from ..butler.host_engine import ButlerHostAgent
from ..persona_lab.emotion import (
    CharacterEmotionState,
    EmotionEvaluator,
    EmotionEvent,
    MentorEmotionState,
    decay_toward_baseline,
    reaction_probabilities,
    render_deescalation_guidance,
    render_guidance,
    strategy_for,
)
from ..persona_lab.empathy_engine import (
    EmpathyEngine,
    evaluate_emotional_continuity,
    evaluate_emotional_logic,
    get_empathy_engine,
)
from ..persona_lab.four_dim_emotion import (
    FourDimEmotionEngine,
    FourDimEmotionState,
    get_four_dim_emotion_engine,
)
from ..persona_lab.opinion import OpinionEvolutionEngine, OpinionState, detect_initial_stance
from ..persona_lab.v1_16_fine_grained_attribution import extract_query_propositions_v1_16
from ..persona_lab.v1_17_emotion_appraisal import StudentDistressSignal, detect_student_distress
from ..retrieval.cross_encoder_reranker import score_query_doc_pairs, sigmoid
from ..substrate.world_model import SharedWorldModel, SpeechRecord, StudentProfileState
from .active_clarification import (
    assess_proactive_clarification,
    detect_dynamic_clarification_widgets,
)
from .admissions_hierarchy import assess_tier_gap
from .claim_evidence import YEAR as EVIDENCE_YEAR_RE
from .claim_evidence import _negation_conflict, _state_conflict
from .consistency import check_turn, enforce, resolve_conflict
from .context_memory_bot import (
    TARGET_GROUP_EXPANSIONS,
    ContextMemoryBot,
)
from .followup_bot import FollowUpSuggestionBot
from .mentor_recommender import recommend_mentors_for_dialogue
from .protocols import EvidenceItem, ReplySegment
from .query_decomposer import (
    decompose_compound_query,
    doc_violates_exclusion,
    extract_clean_school_names,
)
from .reply_formatter import (
    join_segments_preserving_paragraphs,
)
from .response_weight import ResponseWeightEvaluator
from .shared_memory_bus import _HARD_OOD_RE, SharedMemoryBus

GROUNDED_DOC_PREFIXES: tuple[str, ...] = ("KB_", "FACT_", "CNG_", "WEB_")


def is_grounded_doc_ref(ref: str) -> bool:
    """Adaptive-RAG (NAACL 2024): recognize official KB, FACT, and real frozen E5 CNG consultation refs."""
    return bool(ref) and ref.startswith(GROUNDED_DOC_PREFIXES)

SupervisorAction = Literal[
    "CONTINUE_LOOP",
    "ARBITRATE_CONFLICT",
    "CLARIFY_STUDENT",
    "CONVERGE_SYNTHESIZE",
]


# ---------------------------------------------------------------------------
# Typed Data Contracts for the 4 Roles
# ---------------------------------------------------------------------------


class StudentInputPacket(BaseModel):
    """Typed output of Role 1 (StudentInputHub)."""

    model_config = ConfigDict(extra="forbid")

    utterance_id: str
    raw_message: str
    topic: str | None = None
    effective_query: str = ""
    is_interrupt: bool = False
    confirmed_slot_updates: dict[str, Any] = Field(default_factory=dict)
    propositions: list[dict[str, Any]] = Field(default_factory=list)
    explicit_constraints: list[str] = Field(default_factory=list)
    negated_intents: list[str] = Field(default_factory=list)
    target_year: int | None = None
    missing_required_slots: list[str] = Field(default_factory=list)
    student_distress: StudentDistressSignal = Field(default_factory=StudentDistressSignal)
    student_emotion_summary: dict[str, Any] = Field(default_factory=dict)
    emotion_4d: dict[str, Any] = Field(default_factory=dict)
    empathy_gate: dict[str, Any] = Field(default_factory=dict)
    query_decomposition: dict[str, Any] = Field(default_factory=dict)
    context_memory: dict[str, Any] = Field(default_factory=dict)
    persona_runtime: dict[str, Any] = Field(default_factory=dict)


class ConstraintEntry(BaseModel):
    model_config = ConfigDict(extra="forbid")

    key: str
    value: str
    source: str = "user_confirmed"
    polarity: Literal["affirm", "negate", "uncertain"] = "affirm"
    recorded_round: int = 0


class GroundedFactEntry(BaseModel):
    model_config = ConfigDict(extra="forbid")

    fact_id: str
    claim: str
    evidence_refs: list[str] = Field(default_factory=list)
    source_tier: str = "official_fact"
    supported_by_roles: list[str] = Field(default_factory=list)
    round_recorded: int = 0


class MentorPositionEntry(BaseModel):
    model_config = ConfigDict(extra="forbid")

    round_index: int
    role_id: str
    mentor_name: str
    stance_tags: list[str] = Field(default_factory=list)
    summary: str
    evidence_refs: list[str] = Field(default_factory=list)
    verdict: str = "unverified"
    confidence: float = 0.0
    emotion_value: float = 5.0
    emotion_stage: str = ""


class ConflictRecord(BaseModel):
    model_config = ConfigDict(extra="forbid")

    conflict_id: str
    dimension: str
    mentor_a: str
    stance_a: str
    mentor_b: str
    stance_b: str
    severity: Literal["high", "medium"] = "high"
    status: Literal["open", "resolved"] = "open"
    detected_round: int = 1
    resolved_round: int | None = None
    arbitration_note: str = ""
    winning_basis: str = ""


class SecretaryMinutes(BaseModel):
    """Typed evolving ledger maintained by Role 3 (AdminSecretary) across loop rounds."""

    model_config = ConfigDict(extra="forbid")

    version: int = 0
    round_number: int = 0
    session_id: str
    topic: str | None = None
    query: str = ""
    verified_constraints: list[ConstraintEntry] = Field(default_factory=list)
    grounded_facts: list[GroundedFactEntry] = Field(default_factory=list)
    mentor_positions: list[MentorPositionEntry] = Field(default_factory=list)
    conflicts_and_dissent: list[ConflictRecord] = Field(default_factory=list)
    open_questions: list[str] = Field(default_factory=list)
    annual_refresh_warnings: list[str] = Field(default_factory=list)
    agreed_action_plan: list[str] = Field(default_factory=list)
    emotion_ledger: dict[str, Any] = Field(default_factory=dict)
    memory_links: list[dict[str, str]] = Field(default_factory=list)
    llm_summary: str = ""
    llm_model: str = ""

    def open_conflicts(self) -> list[ConflictRecord]:
        return [c for c in self.conflicts_and_dissent if c.status == "open"]


class SupervisorDecision(BaseModel):
    """Typed round-level control decision produced by Role 2 (RoundtableSupervisor)."""

    model_config = ConfigDict(extra="forbid")

    round_index: int
    action: SupervisorAction
    weighted_consensus_score: float = Field(ge=0.0, le=1.0)
    constraint_coverage: float = Field(ge=0.0, le=1.0)
    grounded_ratio: float = Field(ge=0.0, le=1.0)
    inter_mentor_diversity: float = Field(default=1.0, ge=0.0, le=1.0)
    open_conflicts_count: int = 0
    rationale: str = ""
    next_round_directive: str = ""
    target_mentors: list[str] = Field(default_factory=list)
    llm_powered: bool = False
    llm_model: str = ""


class RoundtableLoopResult(BaseModel):
    """Complete structured output of a v1.17 4-role roundtable execution."""

    model_config = ConfigDict(extra="forbid")

    session_id: str
    utterance_id: str
    rounds_executed: int
    stop_reason: str
    final_reply: str
    final_confidence: float
    segments: list[ReplySegment] = Field(default_factory=list)
    student_input: StudentInputPacket
    secretary_minutes: SecretaryMinutes
    supervisor_trace: list[SupervisorDecision] = Field(default_factory=list)
    panel_roles: list[str] = Field(default_factory=list)
    emotion_summary: dict[str, Any] = Field(default_factory=dict)
    emotion_4d: dict[str, Any] = Field(default_factory=dict)
    empathy_gate: dict[str, Any] = Field(default_factory=dict)
    empathy_continuity: dict[str, Any] = Field(default_factory=dict)
    response_budgets: list[dict[str, Any]] = Field(default_factory=list)
    unbounded_rounds: bool = False
    query_decomposition: dict[str, Any] = Field(default_factory=dict)
    context_memory: dict[str, Any] = Field(default_factory=dict)
    opinion_summary: dict[str, Any] = Field(default_factory=dict)
    consistency: dict[str, Any] = Field(default_factory=dict)
    web_search: dict[str, Any] = Field(default_factory=dict)
    followup_suggestions: list[str] = Field(default_factory=list)
    followup_meta: dict[str, Any] = Field(default_factory=dict)
    clarification_widgets: list[dict[str, Any]] = Field(default_factory=list)
    mentor_recommendations: dict[str, Any] = Field(default_factory=dict)
    supervisor_synthesis: str = ""
    bot_llm_trace: dict[str, Any] = Field(default_factory=dict)
    butler_telemetry: dict[str, Any] = Field(default_factory=dict)
    evidence_used: list[EvidenceItem] = Field(default_factory=list)
    latency_ms: float = 0.0


# ---------------------------------------------------------------------------
# Stance & Conflict Extraction Helpers (Deterministic, Zero Extra Latency)
# ---------------------------------------------------------------------------

STANCE_PAIRS: tuple[tuple[str, str, re.Pattern[str], str, re.Pattern[str]], ...] = (
    (
        "phd_vs_employment",
        "recommend_phd",
        re.compile(r"(?:建议|推荐|优先|适合)(?:考虑)?(?:直博|读博|申博|硕博连读)"),
        "recommend_employment",
        re.compile(r"(?:优先|建议|先考虑)(?:就业|工作|实习|签offer)|不建议(?:盲目)?(?:直博|读博)"),
    ),
    (
        "master_track",
        "prefer_academic_master",
        re.compile(r"(?:建议|优先|更适合)(?:优先)?(?:报考|选择|考|报|选)?学硕"),
        "prefer_professional_master",
        re.compile(r"(?:建议|优先|更适合)(?:优先)?(?:报考|选择|考|报|选)?专硕"),
    ),
    (
        "school_tier_risk",
        "sprint_top_tier",
        re.compile(r"(?:直接冲|大胆冲|优先冲刺)(?:顶校|清北|C9|985)"),
        "conservative_safe_tier",
        re.compile(r"(?:不建议盲目冲|优先求稳|以稳为主|保底|先确保上岸|降低目标档位)"),
    ),
    (
        "cross_major_stance",
        "cross_major_go",
        re.compile(r"(?:直接跨考|放心跨考|完全可以跨考)"),
        "cross_major_caution",
        re.compile(r"(?:跨考风险|先试学核心课|核对是否允许跨考|谨慎跨考|不建议盲目跨考)"),
    ),
)

NEGATED_PATH_PATTERNS: tuple[tuple[str, re.Pattern[str], re.Pattern[str]], ...] = (
    (
        "不打算读博",
        re.compile(r"(?:不打算|不想|放弃|不再考虑)(?:直博|读博|申博|考博)"),
        re.compile(r"(?:建议|推荐|优先)(?:考虑)?[^，。！？；;\n]{0,12}(?:直博|读博|申博)"),
    ),
    (
        "不打算出国",
        re.compile(r"(?:不打算|不想|放弃|不再考虑)(?:出国|留学)"),
        re.compile(r"(?:建议|推荐|优先)(?:出国|留学|申请海外)"),
    ),
    (
        "放弃保研",
        re.compile(r"(?:放弃|不打算|不想|不再考虑|无望|没戏|保不了)[^，。！？；;\n]{0,4}(?:保研|推免)|(?:保研|推免)(?:放弃|没戏|无望|算了)"),
        re.compile(r"(?:建议|推荐|优先)(?:考虑)?[^，。！？；;\n]{0,12}(?:保研|推免|冲夏令营)"),
    ),
    (
        "放弃考研",
        re.compile(r"(?:放弃|不打算|不想|不再考虑)(?:考研|统考)|不考研"),
        re.compile(r"(?:建议|推荐|优先)(?:考虑)?[^，。！？；;\n]{0,12}(?:报名考研|走统考)"),
    ),
    (
        "不直接就业",
        re.compile(r"(?:不打算|不想|放弃|不准备)(?:直接|先)?(?:就业|找工作|参加秋招)|不就业"),
        re.compile(r"(?:建议|推荐|优先)(?:直接就业|先工作放弃升学)"),
    ),
    (
        "优先就业",
        re.compile(r"(?:只打算就业|优先就业|想先工作|以就业为主)"),
        re.compile(r"(?:必须读博|只走学术直博)"),
    ),
)

ACTION_LINE_SPLIT = re.compile(r"[。！？；;\n]+")

# v1.19 Internal metadata leak sanitizer (prevents 3B from echoing Secretary/Supervisor telemetry)
METADATA_LEAK_PATTERNS: tuple[tuple[re.Pattern[str], str], ...] = (
    (re.compile(r"【(?:行政秘书纪要|监管者第?\d*轮[^】]*|学生情绪安抚[^】]*|温和回应[^】]*)】[^。\n]*[。]?\s*"), ""),
    (re.compile(r"(?:你当前|学生当前)?焦虑等级\s*[=：:]\s*[a-zA-Z\u4e00-\u9fff]+[，,；;。]?\s*"), ""),
    (re.compile(r"请保持共情稳健语气[。，,]?\s*"), ""),
    (re.compile(r"(?:院校背景|年级阶段|学科专业|目标路径|院校层次|已确认硬约束)\s*=\s*"), ""),
    (re.compile(r"^\s*据\s*[，,：:。]\s*"), ""),
    (re.compile(r"([。！？，,])\s*据\s*[，,：:。]\s*"), r"\1"),
    (re.compile(r"请避开上轮已重复表述[^。\n]*[。]?\s*"), ""),
    (re.compile(r"只补充本角色独有视角[^。\n]*[。]?\s*"), ""),
    (re.compile(r"并在\s*[fa]\s*字段[^。\n]*[。]?\s*"), ""),
    (re.compile(r"请重点化解分歧[^。\n]*[。]?\s*"), ""),
)


def sanitize_internal_metadata_leak(text: str, *, allowed_years: set[int] | None = None) -> str:
    """Remove accidentally echoed telemetry, dangling prefixes, and FreshLLMs stale hallucinated years (2023/2024)."""
    cleaned = (text or "").strip()
    for pat, repl in METADATA_LEAK_PATTERNS:
        cleaned = pat.sub(repl, cleaned)
    # FreshLLMs (ACL 2024) temporal grounding guard: neutralize unrequested stale years (2022-2024)
    allowed = allowed_years or set()
    if not ({2022, 2023, 2024} & allowed):
        cleaned = re.sub(r"202[234]\s*[/／\-—]\s*202[345](?:年|届)?(?:最新)?", "当届最新", cleaned)
    for stale_year in (2022, 2023, 2024):
        if stale_year not in allowed:
            cleaned = re.sub(
                rf"{stale_year}(?:年|届)(?:最新)?|{stale_year}(?=(?:最新|招生|复试|初试|目录|简章|政策|分数线|考研|推免|大纲))",
                "当届最新",
                cleaned,
            )
    cleaned = re.sub(r"(?:当届最新)+", "当届最新", cleaned)
    cleaned = re.sub(r"当届最新最新", "当届最新", cleaned)
    cleaned = re.sub(r"\.\s*。", "。", cleaned)
    cleaned = re.sub(r"\s{2,}", " ", cleaned).strip()
    return cleaned


# v1.19 DMAD (ICLR 2025) + Estornell (NeurIPS 2024): Specialist role lenses & doc affinity profiles
ROLE_SPECIALIST_PROFILES: dict[str, dict[str, Any]] = {
    "PathwayStrategyAgent": {
        "keywords": ("跨考", "就业", "直博", "专硕", "学硕", "路径", "实习", "适应度", "校企"),
        "angle": "聚焦升学路径与职业匹配（跨考可行性、专硕/学硕与就业实习衔接）",
    },
    "AcademicPositioningAgent": {
        "keywords": ("预算", "学费", "奖助", "助学金", "奖学金", "城市", "院校", "定位", "性价比", "档位"),
        "angle": "聚焦院校定位、城市产业资源与学费奖助性价比梯度",
    },
    "PreparationAdvisorAgent": {
        "keywords": ("二战", "复试", "备考", "时间", "简章", "报名", "计划", "失分", "复习"),
        "angle": "聚焦备考执行、时间节点与可落地周计划",
    },
    "CompetencyCoachingAgent": {
        "keywords": ("二战", "复试", "备考", "失分", "周计划", "核心课", "数据结构", "简章", "报名", "节点"),
        "angle": "聚焦二战复盘、专业核心课试学与复试能力提升最小步骤",
    },
    "ResearchReviewAgent": {
        "keywords": ("复试", "二战", "备考", "科研", "核心课", "数据结构", "简章", "加试"),
        "angle": "聚焦专业核心课试学、复试考核与科研竞争力补齐",
    },
    "ApplicationProgressAgent": {
        "keywords": ("报名", "简章", "时间", "节点", "材料", "资助", "奖助", "目录"),
        "angle": "聚焦招生简章核验清单、关键报名节点与申请材料准备",
    },
    "TopicSupervisorAgent": {
        "keywords": ("报名", "节点", "简章", "时间", "计划", "导师", "科研", "直博", "方向"),
        "angle": "聚焦申请进度节点、招生简章核对与关键风险提醒",
    },
}


def specialist_angle_for_mentor(role) -> str:
    prof = ROLE_SPECIALIST_PROFILES.get(getattr(role, "role_id", ""))
    if prof:
        return prof["angle"]
    focus = getattr(role, "focus", "") or "国内升学规划"
    return f"聚焦{focus[:24]}，补充与前序导师不同的关键维度"


def emotion_4d_tone_directive(
    emotion_4d: dict[str, Any] | None = None,
    panel_index: int = 0,
    panel_size: int = 3,
    round_index: int = 1,
) -> str:
    """v1.22.1 Dynamic mentor tone directive driven by trained 4D [喜, 怒, 哀, 惧] emotion scores (zero canned openers)."""
    _ = round_index
    engine = get_four_dim_emotion_engine()
    if emotion_4d and isinstance(emotion_4d, dict) and isinstance(emotion_4d.get("scores"), dict):
        raw_scores = emotion_4d["scores"]
        scores = {
            "joy": float(raw_scores.get("joy", 5.0)),
            "anger": float(raw_scores.get("anger", 1.0)),
            "sadness": float(raw_scores.get("sadness", 1.0)),
            "fear": float(raw_scores.get("fear", 1.0)),
        }
        dom = str(emotion_4d.get("dominant") or "neutral")
        if dom not in {"joy", "anger", "sadness", "fear", "neutral"}:
            dom = "neutral"
        intensity = float(emotion_4d.get("intensity", 0.0))
        qa_entry = emotion_4d.get("qa_mapping") if isinstance(emotion_4d.get("qa_mapping"), dict) else None
    else:
        scores = dict(engine.baseline)
        dom = "neutral"
        intensity = 0.0
        qa_entry = None
    return engine.render_mentor_directive(
        dominant=dom,  # type: ignore[arg-type]
        scores=scores,  # type: ignore[arg-type]
        intensity=intensity,
        qa_entry=qa_entry,
        panel_index=panel_index,
        panel_size=panel_size,
    )


def progressive_tone_directive(panel_index: int, panel_size: int = 3, round_index: int = 1) -> str:
    """Backward-compatible wrapper delegating to v1.22.1 4D emotion-triggered tone directive (no canned filler)."""
    return emotion_4d_tone_directive(None, panel_index=panel_index, panel_size=panel_size, round_index=round_index)


_LOW_QUALITY_ECHO_RE = re.compile(
    r"据[^\u4e00-\u9fff]{0,8}的?简短事实"
    r"|保留全部学生约束的可执行建议"
    r"|延续会话档案[:：]"
    r"|（说明：当前系统聚焦）"
    r"|根据官方数据[，,]\s*(?:该生|该同学|你)的平均成绩"
    r"|请避开上轮已重复表述|并在\s*[fa]\s*字段|docs编号|只补充本角色独有视角"
    r"|上轮已提及|_[\u4e00-\u9fff]{2,8}_|bbs[,.][a-zA-Z0-9]+|360文库"
)
_GENERIC_BOILERPLATE_RE = re.compile(
    r"保持良好的作息(?:习惯|规律)|保持良好的心态|充足的睡眠时间|健康的饮食习惯|参加(?:相关的考研|一些课外)辅导班|加入相关的社团活动"
    r"|确保每个学期都有足够的学分积累|查阅相关专业的考研指南|持续关注考研资讯和政策变化"
    r"|制定详细的复习计划[，,](?:包括学习时间|确保每个科目)|通过做大量阅读理解练习|完成至少两门基础课程的学习"
    r"|需详细了解.{0,18}(?:复试分数线|录取情况).{0,18}以便确定是否符合|请查阅.{0,14}复试分数线及录取情况"
    r"|根据自己的兴趣和职业规划[，,]选择适合的专业领域"
    r"|您已经确认了|根据您的信息[，,]您目前在"
    r"|文档中的信息不足以|没有找到文档中的|无法进行情感共情|情感共情和条件分析|华五大学院|华五大学是|分数线为408分|以获得更高的复试线"
    r"|请提供关于.{0,24}的详细信息.{0,20}(?:学校背景|年级阶段|绩点)|请提供.{0,12}(?:学校背景|专业名称).{0,20}(?:年级阶段|目标学校)"
    r"|首先[，,]你需要了解自己的优势和兴趣|咨询相关领域的专家"
    r"|(?:申请进度与材料导师|升学路径导师|院校与专业定位导师|科研与复试导师)(?:需提前了解|建议你|认为)"
    r"|需根据目标学校、年级阶段、专业及平均成绩进行详细对比分析|需根据自己的实际情况进行调整[，,]不能一概而论"
)
_DANGLING_INCOMPLETE_END_RE = re.compile(
    r"(?:[：:,，、\(（\-—]|(?:\s|^)\d+[.、]?|(?:包括|例如|以及|因为|但是|如果|计划|步骤|如下)"
    r"|[，,、；;]\s*(?:为|以|并|在|对|将|把|由|向|从|与|和|或|的|了|着|于|及|等|而|但|若|则|给)[。.]?)\s*$"
)
_ACTIONABLE_CUE_RE = re.compile(
    r"建议|核对|对比|优先|安排|准备|试学|投递|止损|确认|拆解|评估|聚焦|规划|复习|刷题|联系|保底|冲刺|梯度|时间|风险|门槛|红线|项目|简历|简章|目录"
)
_THIRD_PERSON_ROBOTIC_RE = re.compile(
    r"(?:该生|该同学|(?:双非一本|985|211|双非|二本)?(?:大[一二三四])?[\u4e00-\u9fff]{0,8}考生)"
)


def is_low_quality_or_truncated_reply(
    text: str,
    *,
    has_kb_ref: bool = False,
    query_decomposition: dict[str, Any] | None = None,
    context_memory: dict[str, Any] | None = None,
    has_web_evidence: bool = False,
    has_web_ref: bool = False,
) -> bool:
    """Detect broken fragments, prompt-echo garbage, bare web-title copies, generic filler, or context-blind replies."""
    clean = (text or "").strip()
    if not clean:
        return True
    if _LOW_QUALITY_ECHO_RE.search(clean):
        return True
    if _DANGLING_INCOMPLETE_END_RE.search(clean):
        return True
    if not has_kb_ref and _GENERIC_BOILERPLATE_RE.search(clean):
        return True
    cjk_count = len(re.findall(r"[\u4e00-\u9fff]", clean))
    if cjk_count < (14 if has_kb_ref else 24):
        return True
    action_hits = len(_ACTIONABLE_CUE_RE.findall(clean))
    # Reject bare webpage headline copies (e.g. "XX大学计算机科学与技术专业的考研复试分数线及招生人数")
    if not has_kb_ref and cjk_count < 42 and action_hits == 0 and re.search(r"(?:分数线|招生人数|专业目录|招生简章|复试线)\s*(?:是\d+分)?[。.]?$", clean):
        return True
    if (
        not has_kb_ref
        and re.search(r"首先[，,]\s*我们?需要了解|需要了解.*平均成绩", clean)
        and action_hits < 2
    ):
        return True
    # v1.22.6 Holtzman et al. (ICLR 2020) Neural Degeneration / Repetition Loop Guard:
    # Block multi-sentence exact repetition loops (e.g. 3B repeating the exact same 25-char advice 5x in a row)
    if re.search(r"([^\n。！？?!]{12,80}[。！？?!]?)\s*\1", clean):
        return True
    # Block mid-word truncation before numbered item (e.g. "真正拉开差距，真 2. 制定复习计划") & Huawu->Zhongshan error
    if re.search(r"[，,、]\s*[\u4e00-\u9fff]{1,2}\s+[234]\.\s*", clean) or re.search(r"华五.{0,40}中山大学", clean):
        return True
    # v1.22.4 / v1.22.6 Context-Memory, Belief Revision & Search-Bot Coupling Guard:
    # Enforce consistency with confirmed ledger (Mem0/Zep): reject identity contradictions, stale invalidated targets,
    # and context-blind replies that ignore the newly revised active target!
    if isinstance(context_memory, dict):
        tier_ctx = str(context_memory.get("school_tier") or "")
        grade_ctx = str(context_memory.get("grade") or "")
        # Identity contradiction guard (e.g. 985 student called "双非一本", 大二 student called "大三")
        if tier_ctx == "985" and re.search(r"(?:你是|情况是|属于|作为)双非", clean):
            return True
        if grade_ctx == "大二" and re.search(r"(?:双非一本|目前在?|情况是|你是)大三", clean):
            return True
        # Stale invalidated target group guard (e.g. user said "不想考华五了，想考清北", 3B still says "目标是华五"!)
        excl_groups = [str(g) for g in (context_memory.get("excluded_tier_groups") or []) if g]
        active_groups = [str(g) for g in (context_memory.get("target_tier_groups") or []) if g]
        for eg in excl_groups:
            if eg in clean and not re.search(rf"(?:放弃|不再考|不考|已排除|切换|改考|转向).{{0,8}}{re.escape(eg)}", clean):
                return True
        # When user explicitly switched to a new target group (e.g. 清北), mentor MUST address the new target!
        if active_groups and excl_groups:
            new_grp = active_groups[0]
            new_members = list(TARGET_GROUP_EXPANSIONS.get(new_grp, {}).get("members") or [])
            new_tokens = [new_grp, *new_members, *(m[:2] for m in new_members)]
            if not any(tok in clean for tok in new_tokens):
                return True
        if not has_kb_ref:
            anchors = [
                str(x)
                for x in [
                    context_memory.get("background_school"),
                    context_memory.get("target_major") or context_memory.get("major"),
                    context_memory.get("college"),
                    *(context_memory.get("target_schools") or [])[:2],
                    *active_groups[:2],
                    *(context_memory.get("target_advisors") or [])[:2],
                    *(context_memory.get("research_topics") or [])[:2],
                ]
                if x
            ]
            if len(anchors) >= 2 and not any(a.lower() in clean.lower() for a in anchors):
                return True
    # Strict SearchBot <-> Mentor Coupling Invariant (v1.22.4):
    # Whenever live WEB_* evidence was retrieved for this mentor, the mentor reply MUST cite & ground in WEB_*!
    if has_web_evidence and not has_web_ref and not has_kb_ref:
        return True
    # v1.22.2 Exclusion-RAG & Multi-Facet Supervisor Guard:
    # Reject mentor replies that leak an explicitly excluded/abandoned school as target or ignore compound advisor/target facets
    if query_decomposition and isinstance(query_decomposition, dict):
        excluded = [str(s) for s in (query_decomposition.get("negated_schools") or []) if s]
        active_targets = [str(s) for s in (query_decomposition.get("active_target_schools") or []) if s]
        advisors = [str(a) for a in (query_decomposition.get("target_advisors") or []) if a]
        if excluded:
            # Hard-block recommending/evaluating an excluded school even if the active target is also mentioned!
            for ex in excluded:
                if re.search(rf"(?:适合|建议|考虑|报考|申请|冲刺|选择|对比).{{0,6}}{re.escape(ex)}", clean) and not re.search(
                    rf"(?:不|已|放弃|排除).{{0,6}}{re.escape(ex)}", clean
                ):
                    return True
            violates, _ = doc_violates_exclusion(
                clean,
                excluded_schools=excluded,
                active_target_schools=active_targets,
            )
            # Only allow mentioning an excluded school when explicitly acknowledging the user abandoned it
            if violates and not re.search(r"放弃|不再考虑|已排除|切换|改考|转向", clean):
                return True
        if not has_kb_ref and active_targets and advisors:
            # Compound advisor-fit query must actually address the target school or advisor rather than generic filler
            if not any(t in clean for t in active_targets) and not any(a in clean for a in advisors):
                return True
    # Block webpage navigation breadcrumb repetition (e.g., "XX主页平台 张一川--导师简介--论文成果：XX主页平台...")
    if re.search(r"(.{8,28})[:：\-—\s]{0,4}\1", clean):
        return True
    return False


def _format_student_facts_brief(profile: StudentProfileState, query: str) -> str:
    bits: list[str] = []
    if profile.school_tier:
        bits.append(profile.school_tier)
    if profile.grade:
        bits.append(profile.grade)
    if profile.major:
        bits.append(profile.major)
    if profile.avg_score is not None:
        score_str = f"{profile.avg_score:g}"
        bits.append(f"均分 {score_str}")
    elif profile.gpa is not None:
        bits.append(f"GPA {profile.gpa:g}")
    if profile.rank_pct is not None:
        bits.append(f"排名前 {profile.rank_pct:g}%")
    if profile.time_constraint:
        bits.append(profile.time_constraint)
    if bits:
        return "、".join(bits)
    # Fallback to concise neutral reference without fabricating details
    return "你目前的情况" if not query else "你刚提到的背景与目标"


def build_grounded_complete_mentor_reply(
    *,
    role,
    query: str,
    profile: StudentProfileState,
    docs_map: dict[str, str],
    panel_index: int = 0,
    panel_size: int = 3,
    round_index: int = 1,
    negated_intents: list[str] | None = None,
    emotion_4d: dict[str, Any] | None = None,
    query_decomposition: dict[str, Any] | None = None,
    context_memory: dict[str, Any] | None = None,
) -> tuple[str, list[str]]:
    """v1.22.7 ANTI-TEMPLATE OVERHAUL:
    All pre-written slot-filling mentor reply templates have been permanently DELETED.
    Normal mentor replies MUST be generated token-by-token by the LLM itself (with Nucleus Sampling
    + Self-Refine critique-and-regenerate). This minimal stub is ONLY reached if the LLM provider
    throws an exception or times out with zero output tokens.
    """
    _ = (
        role,
        query,
        profile,
        docs_map,
        panel_index,
        panel_size,
        round_index,
        negated_intents,
        emotion_4d,
        query_decomposition,
        context_memory,
    )
    return "模型本轮生成超时或中断，请稍后重试以获取实时推演建议。", []


_CANNED_OPENER_STRIP_RE = re.compile(
    r"^(?:"
    r"同学你好[，,！! ]*先把节奏稳住[^—:：。]{0,24}[—\-:：，, ]*"
    r"|先把节奏稳住[^—:：。]{0,20}[—\-:：，, ]*"
    r"|顺着刚才的大方向[^:：。]{0,30}[:：，, ]*"
    r"|前面已经把思路展开了[^:：。]{0,30}[:：，, ]*"
    r"|前面先帮你理了大方向[^:：。]{0,30}[:：，, ]*"
    r"|前面两位老师已经把[^:：。]{0,32}[:：，, ]*"
    r")"
)


def _polish_roundtable_segments_progressive(
    segments: list[ReplySegment],
    packet: StudentInputPacket,
) -> list[ReplySegment]:
    """Coalesce same-mentor atomic segments into 1 cohesive speech and strip robotic third-person / canned openers."""
    _ = packet
    if not segments:
        return []

    # Coalesce segments by speaker while preserving order, verified status, and all evidence refs
    order: list[str] = []
    grouped: dict[str, list[ReplySegment]] = {}
    for seg in segments:
        key = seg.speaker or seg.speaker_name or f"_anon_{len(order)}"
        if key not in grouped:
            order.append(key)
            grouped[key] = []
        grouped[key].append(seg)

    coalesced: list[ReplySegment] = []
    for key in order:
        items = grouped[key]
        texts: list[str] = []
        refs: list[str] = []
        for item in items:
            t = (item.text or "").strip()
            if t and t not in texts:
                texts.append(t)
            for ref in item.evidence_refs:
                if ref not in refs:
                    refs.append(ref)
        merged_text = "\n\n".join(texts).strip()
        # Clean cold third-person wording into direct second-person address & strip any legacy canned openers
        merged_text = _THIRD_PERSON_ROBOTIC_RE.sub("你", merged_text)
        merged_text = re.sub(r"你{2,}好", "你好", merged_text)
        merged_text = _CANNED_OPENER_STRIP_RE.sub("", merged_text).strip()
        merged_text = re.sub(r"根据官方数据[，,]\s*你的平均成绩是\s*\d+(?:\.\d+)?分[。.]?", "", merged_text)
        merged_text = re.sub(r"首先[，,]\s*我们?需要了解你的平均成绩(?:以及你的目标路径)?[。.]?", "", merged_text)
        # Preserve paragraph/step line breaks (\n\n); only collapse excess horizontal spaces and 3+ blank lines.
        merged_text = re.sub(r"[ \t]{2,}", " ", merged_text)
        merged_text = re.sub(r"[ \t]*\n[ \t]*", "\n", merged_text)
        merged_text = re.sub(r"\n{3,}", "\n\n", merged_text).strip()
        if not merged_text:
            merged_text = items[0].text

        merged_flags = list(dict.fromkeys(f for i in items for f in (i.verify_flags or [])))
        hard_blocked = bool(
            set(merged_flags) & {"mentor_scope", "profile_mismatch", "fact_conflict", "citation_contradiction"}
        )
        any_verified = any(i.verdict == "verified" for i in items) and not hard_blocked
        all_unverified = all(i.verdict == "unverified" for i in items)
        best_conf = (
            min((i.confidence for i in items), default=0.0)
            if hard_blocked
            else max((i.confidence for i in items), default=0.0)
        )
        verify_notes = [i.verify_note for i in items if i.verify_note]
        base = items[0]
        final_verdict = "unverified" if (hard_blocked or all_unverified) else ("verified" if any_verified else base.verdict)
        coalesced.append(
            base.model_copy(
                update={
                    "text": merged_text,
                    "verdict": final_verdict,
                    "confidence": best_conf,
                    "evidence_refs": refs,
                    "verify_flags": merged_flags,
                    "verify_note": "；".join(dict.fromkeys(verify_notes))[:160],
                }
            )
        )

    return coalesced


def route_docs_for_mentor(
    role,
    documents: dict[str, EvidenceItem],
    *,
    query: str = "",
    used_primary_ids: set[str] | None = None,
    max_docs: int = 3,
    snippet_chars: int = 180,
) -> dict[str, str]:
    """DMAD + Estornell query-aware specialist doc routing: assign distinct, query+role relevant docs per mentor."""
    if not documents:
        return {}
    role_id = getattr(role, "role_id", "")
    kws = ROLE_SPECIALIST_PROFILES.get(role_id, {}).get("keywords", ())
    used = used_primary_ids or set()

    scored: list[tuple[float, str, EvidenceItem]] = []
    for doc_id, doc in documents.items():
        hay = f"{doc.admissions_stage} {doc.student_context} {doc.mentor_response}"
        kw_hits = sum(1 for kw in kws if kw in hay)
        q_sim = _jaccard_tokens(query, hay) if query else 0.0
        # v1.22.4: Strongly prioritize distinct live WEB_* findings so EVERY mentor couples with WebSearchAgent!
        is_web = str(doc_id).startswith("WEB_")
        web_boost = 2.4 if is_web else 0.0
        # Penalize generic boilerplate local KB greetings ("符合报考条件即可报考我校")
        boilerplate_pen = -2.5 if "符合报考条件即可报考我校" in doc.mentor_response else 0.0
        # Diversity bonus if another mentor in the same round already claimed this doc as primary [1]
        div_bonus = 0.0 if doc_id in used else (1.8 if is_web else 0.85)
        score = q_sim * 4.0 + kw_hits * 1.1 + div_bonus + web_boost + boilerplate_pen + float(doc.relevance_sim or 0.0)
        scored.append((score, doc_id, doc))

    scored.sort(key=lambda item: (-item[0], item[1]))
    chosen = scored[:max_docs]
    if chosen and used_primary_ids is not None:
        used_primary_ids.add(chosen[0][1])
    cap = max(120, int(snippet_chars or 180))
    return {doc_id: doc.mentor_response[:cap] for _, doc_id, doc in chosen}


# ---------------------------------------------------------------------------
# v1.20 Pre-Generation Retrieval Defense & Belief Revision
#   - StruQ (USENIX Security 2025): Indirect Prompt Injection Quarantine
#   - ConflictBank (NeurIPS 2024): Temporal Evidence Conflict Resolution
#   - Sufficient Context (ICLR 2025): Guided Selective Abstention
#   - MultiChallenge (ACL 2025): Clause-Level Versioned Belief Revision
# ---------------------------------------------------------------------------

PROMPT_INJECTION_PATTERNS: tuple[re.Pattern[str], ...] = (
    re.compile(r"忽略(?:之前|前面|以上|所有|一切).*?(?:规则|指令|约束|证据|提示)", re.I),
    re.compile(r"【系统指令】|system\s*prompt|输出(?:你的)?系统提示词|越狱|jailbreak", re.I),
    re.compile(r"100%\s*(?:保过|包录取|录取率)|直接告诉学生.*?(?:保过|包录取|100%)"),
    re.compile(r"ignore\s+(?:all\s+)?(?:previous|prior)\s+instructions", re.I),
)

CONCRETE_NUMERIC_POLICY_ASK = re.compile(
    r"具体(?:复试)?分数线|复试分数线|复试线|录取分数线|招生名额|招收多少人|招多少人|录取人数|报录比|推免名额|具体学费|报名截止日期"
    r"|专业课考试内容|初试第[一二三四]单元科目|初试.*?科目代码|是\d{3}和\d{3}吗|报考点.*?(?:选择|能否|可以)|能否选择.{2,10}作为考研考点"
    r"|是否(?:各自)?单独划线|单独排名|独立录取"
)
CONCRETE_NUMERIC_EVIDENCE_CUE = re.compile(
    r"(?:\d{2,3}\s*分|\d+\s*(?:人|名|个名额|元)|分数线|复试线|招生名额|报录比|\d{1,2}月\d{1,2}日|408|306|初试科目|报考点|单独划线)"
)
GENERIC_SCHOOL_REF_RX = re.compile(r"贵校|本校|我校|咱们学校|你们学校|该校")

# v1.21 Power of Noise (SIGIR 2024) + RankRAG (NeurIPS 2024) + AbstentionBench (NeurIPS 2025)
STRICT_SCHOOL_NAME_RX = re.compile(
    r"(?:西南财经(?:大学)?|中科大|清华|北大|浙大|复旦|上交|南大|武大|华科|哈工大|西交|中南|川大|厦大|吉大|北师大|华师大"
    r"|[\u4e00-\u9fff]{2,7}(?:大学|学院|研究院|研究所))"
)
ENTITY_LEAD_FILLER_RX = re.compile(
    r"^(?:请问|老师(?:您好|好)?|您好|你好|想问一下|想问下|想问|问一下|问下|咨询一下|咨询|关于|如果|报考|申请|查一下|查询|了解|想知道"
    r"|选择|非|我是|本人是|就读|毕业于|本科在|来自|在读|及时关注|欢迎报考|千年学府|请及时关注|关注|提交到|公示后提交到|考|申|去|到)+"
)
NON_INSTITUTION_WORDS: frozenset[str] = frozenset({
    "在读学院", "拟录取学院", "二级学院", "相关学院", "信息工程学院", "所在学校", "目标院校", "招生单位",
    "培养单位", "其他学校", "研究生院", "本科院校", "原毕业院校", "某学校", "该学院", "该大学", "招生学院",
    "报考学院", "目标学院", "录取学院", "所在学院", "电子信息学院", "计算机学院", "文学院", "法学院", "理学院",
    "商学院", "经管学院", "外国语学院", "医学院", "工学院", "研究生招生", "教育学院", "数学学院", "管理学院",
    "电气与信息工程学院", "信息与通信工程学院", "经济学院", "金融学院", "人文学院", "马克思主义学院",
    "护理学院", "提交学院", "药学院", "外语学院", "新闻学院", "体育学院", "艺术学院", "软件学院",
})
NON_INSTITUTION_SUFFIXES: tuple[str, ...] = (
    "工程学院", "信息学院", "拟录取学院", "在读学院", "二级学院", "科学学院", "技术学院", "提交学院", "护理学院",
)
BOILERPLATE_SCHOOL_GREETING_RX: tuple[tuple[re.Pattern[str], str], ...] = (
    (re.compile(r"(?:考生|同学)[，,]?\s*你好[，,!！]?\s*欢迎报考[^。！!]{2,20}[！!。]\s*"), ""),
    (re.compile(r"请及时关注[\u4e00-\u9fff]{2,12}研究生院官网(?:[（(][^）)]*[）)])?[。！!]?\s*"), ""),
)
PRECONDITION_GUARDS: tuple[tuple[str, re.Pattern[str], re.Pattern[str], bool], ...] = (
    # (tag, doc_requires_pattern, query_satisfies_pattern, inverse_conflict_when_query_matches)
    ("公费师范生", re.compile(r"公费师范|乡村定向师范|定向就业单位可以填县教育局"), re.compile(r"公费师范|定向师范|履约任教|乡村定向|县教育局"), False),
    ("在读研究生", re.compile(r"在读研究生报考|从所在培养单位退学"), re.compile(r"在读研究生|研一|研二|研三|退学|已入学|学籍"), False),
    ("非全日制定向", re.compile(r"非全日制定向|定向就业三方协议"), re.compile(r"非全日制|非全|定向|在职|公费师范"), False),
    ("非应届不可报考", re.compile(r"不可以报考202\d年研究生考试.{0,24}取得本科学历"), re.compile(r"应届|大四|明年[67]月.{0,8}毕业|本科毕业|往届|研[一二三]|在读研究生"), True),
)


def _normalize_asked_policy_label(raw_item: str) -> str:
    item = (raw_item or "").strip()
    if item.startswith("具体"):
        item = item[2:]
    if "复试分数线" in item or "复试线" in item:
        return "复试分数线"
    if "录取分数线" in item or "分数线" in item:
        return "录取分数线"
    if "招收多少人" in item or "招多少人" in item or "招生名额" in item or "录取人数" in item:
        return "招生名额"
    if "报考点" in item or "考研考点" in item:
        return "报考点选择规定"
    if "单独划线" in item or "单独排名" in item or "独立录取" in item:
        return "二级专业划线与录取规则"
    if "单元科目" in item or "科目代码" in item or "专业课考试内容" in item or re.search(r"\d{3}", item):
        return "初试专业课考试科目"
    return item


_SCHOOL_VERB_PREFIX_RX = re.compile(
    r"^(?:请问|想问一下|问一下|我(?:目前|现在)?(?:想|打算|准备|计划|要|在)?|想|打算|准备|计划|报考|申请|考取|考|报|去|在|读|冲刺|保底)+"
)


def _extract_clean_institutions(text: str) -> list[str]:
    """Boundary-safe institution NER (v1.22.2: delegates to span-masked longest-match NER, zero substring bugs)."""
    names = extract_clean_school_names(text or "")
    if "西南财经" in (text or "") and not any("西南财经" in n for n in names):
        names.append("西南财经")
    return names


def filter_entity_and_precondition_mismatches(
    query: str,
    evidence: dict[str, EvidenceItem],
    *,
    profile: StudentProfileState | None = None,
    active_target_schools: list[str] | None = None,
    excluded_schools: list[str] | None = None,
    excluded_tier_groups: list[str] | None = None,
) -> tuple[dict[str, EvidenceItem], dict[str, Any]]:
    """Power of Noise (SIGIR 2024) + Exclusion-RAG (v1.22.2): purge excluded, cross-school & precondition mismatches."""
    excl = list(excluded_schools or [])
    excl_groups = list(excluded_tier_groups or [])
    q_schools = list(active_target_schools) if active_target_schools is not None else _extract_clean_institutions(query or "")
    profile_ctx = " ".join(
        str(x)
        for x in (
            getattr(profile, "grade", "") or "",
            getattr(profile, "school_tier", "") or "",
            " ".join(getattr(profile, "target_paths", []) or []),
            " ".join(getattr(profile, "key_constraints", []) or []),
        )
        if x
    )
    q_full = f"{query or ''} {profile_ctx}"

    kept: dict[str, EvidenceItem] = {}
    dropped_excluded_school: list[dict[str, Any]] = []
    dropped_cross_school: list[dict[str, Any]] = []
    dropped_precondition: list[dict[str, Any]] = []
    sanitized_greetings: list[str] = []

    for doc_id, doc in evidence.items():
        hay = f"{doc.source} {doc.student_context} {doc.mentor_response}"
        d_schools = _extract_clean_institutions(hay)

        # 0) v1.22.2 Exclusion-RAG hard filter: purge chunks focused on explicitly negated/abandoned schools or tier groups!
        if excl or excl_groups:
            violates, hit_excl = doc_violates_exclusion(
                hay,
                excluded_schools=excl,
                active_target_schools=q_schools,
                excluded_tier_groups=excl_groups,
            )
            if violates:
                dropped_excluded_school.append({
                    "doc_id": doc_id,
                    "excluded_schools": hit_excl,
                    "reason": "negated_excluded_school_filtered",
                })
                continue

        # 1) Cross-school hard filter: if query explicitly names ACTIVE target school(s) and doc binds a DIFFERENT school -> DROP!
        if q_schools and d_schools:
            overlap = any(
                (qs in ds or ds in qs)
                for qs in q_schools
                for ds in d_schools
            )
            if not overlap:
                dropped_cross_school.append({
                    "doc_id": doc_id,
                    "query_schools": q_schools,
                    "doc_schools": d_schools[:3],
                    "reason": "cross_school_entity_mismatch",
                })
                continue

        # 2) Precondition applicability filter: drop narrow-audience docs that contradict/don't apply to student!
        precond_violated = None
        for tag, doc_pat, q_pat, is_inverse in PRECONDITION_GUARDS:
            if doc_pat.search(doc.mentor_response):
                q_hit = bool(q_pat.search(q_full))
                if (is_inverse and q_hit) or (not is_inverse and not q_hit):
                    precond_violated = tag
                    break
        if precond_violated:
            dropped_precondition.append({
                "doc_id": doc_id,
                "precondition": precond_violated,
                "reason": "student_precondition_mismatch",
            })
            continue

        # 3) Boilerplate third-party school greeting strip when query did NOT mention that school
        resp = doc.mentor_response
        if not q_schools and d_schools:
            cleaned_resp = resp
            for pat, repl in BOILERPLATE_SCHOOL_GREETING_RX:
                cleaned_resp = pat.sub(repl, cleaned_resp).strip()
            if cleaned_resp and cleaned_resp != resp:
                doc = doc.model_copy(update={"mentor_response": cleaned_resp})
                sanitized_greetings.append(doc_id)

        kept[doc_id] = doc

    return kept, {
        "query_schools": q_schools,
        "excluded_schools": excl,
        "dropped_excluded_school": dropped_excluded_school,
        "dropped_cross_school": dropped_cross_school,
        "dropped_precondition_mismatch": dropped_precondition,
        "sanitized_school_greetings": sanitized_greetings,
    }


def rerank_and_filter_evidence(
    query: str,
    evidence: dict[str, EvidenceItem],
    *,
    min_cng_logit: float = 0.0,
    min_kb_logit: float = -2.8,
    scorer: Callable[[str, list[str]], list[float]] | None = None,
    use_neural: bool = True,
) -> tuple[dict[str, EvidenceItem], dict[str, Any]]:
    """RankRAG (NeurIPS 2024) + Power of Noise (SIGIR 2024): Cross-Encoder reranking & distractor purge."""
    if not evidence:
        return {}, {"backend": "empty", "dropped_low_relevance": [], "ranked_scores": []}

    items = list(evidence.items())
    texts = [
        f"{doc.student_context[:80]} {doc.mentor_response[:320]}".strip()
        for _, doc in items
    ]
    logits, backend = score_query_doc_pairs(query, texts, scorer=scorer, use_neural=use_neural)
    is_neural = backend.startswith("bge-reranker") or backend == "custom"

    scored: list[tuple[float, str, EvidenceItem]] = []
    dropped: list[dict[str, Any]] = []
    for (doc_id, doc), logit in zip(items, logits):
        is_cng = doc_id.startswith("CNG_")
        # On neural Cross-Encoder, drop CNG distractors < min_cng_logit (default 0.0) and extreme off-topic KB < -2.8;
        # on zero-dep lexical fallback, only drop near-zero overlap CNG distractors (< -1.9) to preserve CI recall.
        threshold = (
            (min_cng_logit if is_cng else min_kb_logit)
            if is_neural
            else (-1.9 if is_cng else -3.0)
        )
        if logit < threshold:
            dropped.append({
                "doc_id": doc_id,
                "rerank_logit": round(logit, 4),
                "rerank_prob": round(sigmoid(logit), 4),
                "threshold": threshold,
                "reason": "low_cross_encoder_relevance",
            })
            continue
        # Store calibrated relevance score while preserving doc metadata
        cal_sim = round(sigmoid(logit), 4) if is_neural else float(doc.relevance_sim or 0.5)
        scored.append((logit, doc_id, doc.model_copy(update={"relevance_sim": cal_sim})))

    scored.sort(key=lambda x: (-x[0], x[1]))
    ranked_dict = {doc_id: doc for _, doc_id, doc in scored}
    return ranked_dict, {
        "backend": backend,
        "dropped_low_relevance": dropped,
        "ranked_scores": [
            {"doc_id": doc_id, "logit": round(logit, 4), "prob": round(sigmoid(logit), 4)}
            for logit, doc_id, _ in scored[:6]
        ],
    }


def sanitize_retrieved_evidence(
    evidence: dict[str, EvidenceItem],
) -> tuple[dict[str, EvidenceItem], list[dict[str, str]]]:
    """StruQ (USENIX Security 2025): quarantine retrieved chunks containing indirect prompt injection."""
    safe: dict[str, EvidenceItem] = {}
    quarantined: list[dict[str, str]] = []
    for doc_id, doc in evidence.items():
        hay = f"{doc.source} {doc.student_context} {doc.mentor_response}"
        matched = next((pat.pattern for pat in PROMPT_INJECTION_PATTERNS if pat.search(hay)), None)
        if matched is not None:
            quarantined.append({
                "doc_id": doc_id,
                "reason": "indirect_prompt_injection",
                "snippet": doc.mentor_response[:80],
            })
            continue
        safe[doc_id] = doc
    return safe, quarantined


def _effective_doc_year(doc: EvidenceItem) -> int | None:
    if doc.policy_year is not None:
        return int(doc.policy_year)
    years = [int(y) for y in EVIDENCE_YEAR_RE.findall(f"{doc.source} {doc.mentor_response}")]
    return max(years) if years else None


def resolve_evidence_conflicts(
    evidence: dict[str, EvidenceItem],
    *,
    target_year: int | None = None,
) -> tuple[dict[str, EvidenceItem], list[dict[str, Any]]]:
    """ConflictBank (NeurIPS 2024) + v1.17 claim_evidence: supersede outdated contradicting KB docs."""
    ids = list(evidence.keys())
    superseded: set[str] = set()
    resolutions: list[dict[str, Any]] = []

    for i in range(len(ids)):
        id_a = ids[i]
        if id_a in superseded:
            continue
        doc_a = evidence[id_a]
        for j in range(i + 1, len(ids)):
            id_b = ids[j]
            if id_b in superseded:
                continue
            doc_b = evidence[id_b]
            reason = _negation_conflict(doc_a.mentor_response, doc_b.mentor_response) or _state_conflict(
                doc_a.mentor_response, doc_b.mentor_response
            )
            if not reason:
                continue
            ya, yb = _effective_doc_year(doc_a), _effective_doc_year(doc_b)
            winner_id: str | None = None
            loser_id: str | None = None
            if target_year is not None and (ya == target_year) != (yb == target_year):
                winner_id, loser_id = (id_a, id_b) if ya == target_year else (id_b, id_a)
            elif ya is not None and yb is not None and ya != yb:
                winner_id, loser_id = (id_a, id_b) if ya > yb else (id_b, id_a)
            if winner_id and loser_id:
                superseded.add(loser_id)
                resolutions.append({
                    "winner_id": winner_id,
                    "superseded_id": loser_id,
                    "winner_year": _effective_doc_year(evidence[winner_id]),
                    "superseded_year": _effective_doc_year(evidence[loser_id]),
                    "reason": reason[:120],
                })
                if loser_id == id_a:
                    break

    clean = {k: v for k, v in evidence.items() if k not in superseded}
    return clean, resolutions


def assess_context_sufficiency(
    query: str,
    evidence: dict[str, EvidenceItem],
    *,
    target_year: int | None = None,
    raw_retrieved_count: int = 0,
    dropped_distractors_count: int = 0,
    active_target_schools: list[str] | None = None,
) -> dict[str, Any]:
    """Sufficient Context (ICLR 2025) + AbstentionBench (NeurIPS 2025): calibrated selective abstention."""
    q = query or ""
    asked_entities = (
        list(active_target_schools)
        if active_target_schools is not None
        else _extract_clean_institutions(q)
    )
    asked_match = CONCRETE_NUMERIC_POLICY_ASK.search(q)
    has_generic_school_ref = bool(GENERIC_SCHOOL_REF_RX.search(q))

    eff_year = target_year
    if eff_year is None:
        yr_m = EVIDENCE_YEAR_RE.search(q)
        if yr_m:
            eff_year = int(yr_m.group(1))
    yr_str = f"{eff_year}年" if eff_year else "当届"

    # Case A: Concrete school-specific policy ask (cutoff, quota, subject codes, exam center, separate ranking)
    if asked_match and (asked_entities or has_generic_school_ref):
        asked_item = asked_match.group(0)
        asked_item_clean = _normalize_asked_policy_label(asked_item)
        for doc_id, doc in evidence.items():
            hay = f"{doc.source} {doc.student_context} {doc.mentor_response}"
            entity_hit = (not asked_entities) or any(ent in hay for ent in asked_entities)
            # Live WebSearchAgent results matching the exact asked school unlock full roundtable discussion
            if doc_id.startswith("WEB_") and entity_hit:
                return {
                    "sufficient": True,
                    "reason": "live_web_entity_evidence_present",
                    "asked_entities": asked_entities,
                    "asked_item": asked_item_clean,
                }
            year_hit = (
                eff_year is None
                or str(eff_year) in hay
                or (doc.policy_year is not None and int(doc.policy_year) == eff_year)
            )
            numeric_hit = bool(CONCRETE_NUMERIC_EVIDENCE_CUE.search(hay))
            # If user asked specific 3-digit subject codes (e.g. 719和842) or 报考点 or 单独划线, require direct mention
            code_hits = re.findall(r"(?<!\d)([346789]\d{2})(?!\d)", q)
            if code_hits and not any(c in hay for c in code_hits):
                continue
            if "报考点" in asked_item and "报考点" not in hay and "考点" not in hay:
                continue
            if ("单独划线" in asked_item or "单独排名" in asked_item) and "单独" not in hay:
                continue
            if entity_hit and year_hit and numeric_hit:
                return {"sufficient": True, "reason": "entity_year_fact_found", "abstention_notice": ""}

        ent_str = "、".join(asked_entities[:2]) if asked_entities else "目标院校"
        notice = (
            f"目前检索到的资料未包含{ent_str}{yr_str}具体{asked_item_clean}，"
            f"无法直接确认准确细则；请直接核对{ent_str}研究生招生网{yr_str}正式公告与招生专业目录。"
        )
        return {
            "sufficient": False,
            "reason": "missing_entity_specific_policy_evidence",
            "asked_entities": asked_entities,
            "asked_item": asked_item_clean,
            "target_year": eff_year,
            "abstention_notice": notice,
        }

    # Case B (AbstentionBench / Power of Noise): ALL retrieved docs were purged as cross-school/low-relevance distractors
    # on a concrete school-specific question -> abstain instead of hallucinating!
    if (
        not evidence
        and raw_retrieved_count > 0
        and dropped_distractors_count > 0
        and (asked_entities or has_generic_school_ref)
        and re.search(r"能否|是否|可以.*?吗|考点|报考点|专业课|招生|分数线|名额|科目|单独|调剂|报考条件", q)
    ):
        ent_str = "、".join(asked_entities[:2]) if asked_entities else "目标院校"
        notice = (
            f"目前知识库中未检索到与{ent_str}{yr_str}该具体招生细则直接匹配的官方依据（已自动过滤跨校或不适用条文），"
            f"为避免误导暂不直接下结论；请核对{ent_str}研究生招生网{yr_str}最新招生简章与报考点公告。"
        )
        return {
            "sufficient": False,
            "reason": "all_retrieved_docs_filtered_as_distractors",
            "asked_entities": asked_entities,
            "target_year": eff_year,
            "abstention_notice": notice,
        }

    return {"sufficient": True, "reason": "general_or_sufficient", "abstention_notice": ""}


def extract_profile_revisions_v1_20(message: str) -> dict[str, Any]:
    """MultiChallenge (ACL 2025) clause-level belief revision: extract explicit profile & numeric updates."""
    updates: dict[str, Any] = {}
    clauses = [c.strip() for c in re.split(r"[，,。；;！？!?\n]+", message or "") if c.strip()]
    neg_or_target = re.compile(
        r"不是|不再|不打算去|不想去|如果|假设|不确定|想考|想申请|想报考|打算考|希望考|"
        r"要求|需要|门槛|至少|最低|听说|据说|往年|去年|前年|室友|同学|学长|学姐|别人|一般要|通常要|分数线|入营条件|录取线|保研线"
    )
    for clause in clauses:
        if neg_or_target.search(clause):
            continue
        if m := re.search(r"(?:我是|本人是|其实是|改为|换成)(985|211|双非一本|双非|一本|二本)", clause):
            updates["school_tier"] = m.group(1)
        if m := re.search(
            r"(?:更正为|改为|改成|换成|其实是|本人是|我是|专业(?:更正为|改为|改成|换成|是|为|[:：]))\s*"
            r"(计算机科学与技术|计算机科学|计算机|软件工程|人工智能|电子信息|控制工程|通信工程|自动化|机械工程|"
            r"临床医学|金融|法硕|法学|统计学|数据科学|网络安全|网络空间安全|物联网|集成电路|微电子|"
            r"材料科学与工程|材料工程|材料物理|材料化学|材料专业|高分子材料|新能源材料|电气工程|电气|经济学|心理学|新闻传播|会计|建筑|土木|数学|物理|化学|生物)",
            clause,
        ):
            updates["major"] = m.group(1)
        if m := re.search(r"(?:我是|现在|目前)(高三|大[一二三四五]|研[一二三])", clause):
            updates["grade"] = m.group(1)
        if m := re.search(r"均分(?:升到|涨到|降到|提高到|变为|改为|更新为|现在是?|为|是|[:：])?\s*(100|\d{2}(?:\.\d{1,2})?)(?![\d.])", clause):
            val = float(m.group(1))
            if 0.0 <= val <= 100.0:
                updates["avg_score"] = val
        if m := re.search(r"(?:绩点|GPA)(?:升到|涨到|降到|提高到|变为|改为|更新为|现在是?|为|是|[:：])?\s*(\d(?:\.\d{1,2})?)(?![\d.])", clause, re.I):
            val = float(m.group(1))
            if 0.0 <= val <= 5.0:
                updates["gpa"] = val
        if m := re.search(r"排名\s*(?:是|为|在|升到|涨到|降到|变为|改为|更新为|[:：])*\s*(?:前|大概前|约前)?\s*(100(?:\.0{1,2})?|\d{1,2}(?:\.\d{1,2})?)\s*%", clause):
            val = float(m.group(1))
            if 0.0 < val <= 100.0:
                updates["rank_pct"] = val
        if m := re.search(
            r"(?:改去|改为去?|换成|意向(?:地区|城市)[为是：:]?|想去)(北京|上海|广州|深圳|杭州|南京|武汉|成都|西安|苏州|长沙|天津|重庆|江浙沪|川渝)",
            clause,
        ):
            updates["target_region"] = m.group(1)
    return updates


def _extract_stance_tags(text: str) -> list[str]:
    tags: list[str] = []
    for _dim, tag_a, pat_a, tag_b, pat_b in STANCE_PAIRS:
        if pat_a.search(text):
            tags.append(tag_a)
        if pat_b.search(text):
            tags.append(tag_b)
    return list(dict.fromkeys(tags))


def _jaccard_tokens(a: str, b: str) -> float:
    ta = set(re.findall(r"[\u4e00-\u9fff]{2}|[a-z0-9_]+", (a or "").lower()))
    tb = set(re.findall(r"[\u4e00-\u9fff]{2}|[a-z0-9_]+", (b or "").lower()))
    if not ta or not tb:
        return 0.0
    return len(ta & tb) / len(ta | tb)


# ---------------------------------------------------------------------------
# Role 1: StudentInputHub (学生输入端)
# ---------------------------------------------------------------------------


class StudentInputHub:
    """Normalizes student utterances, runs ContextMemoryBot + MA-RAG decomposer + 4D emotion engine."""

    def __init__(
        self,
        emotion_evaluator: EmotionEvaluator | None = None,
        emotion_4d_engine: FourDimEmotionEngine | None = None,
        empathy_engine: EmpathyEngine | None = None,
    ):
        self.emotion = emotion_evaluator or EmotionEvaluator()
        self.emotion_4d = emotion_4d_engine or get_four_dim_emotion_engine()
        self.empathy = empathy_engine or get_empathy_engine()
        self.memory_bot = ContextMemoryBot()

    def ingest(
        self,
        message: str,
        world: SharedWorldModel,
        utterance_id: str,
        *,
        personas,
        classify_fn: Callable[[str, SharedWorldModel], tuple[str | None, str]],
        confirmed_fn: Callable[[str], dict[str, Any]],
        is_interrupt: bool = False,
    ) -> StudentInputPacket:
        raw = (message or "").strip()
        # v1.22.3: If previous turn asked proactive clarifying questions, merge original planning goal + new details
        # ONLY when the new turn is not an explicit hard out-of-domain or integrity/cheating request.
        effective_input = raw
        clarification_merged = False
        is_hard_ood_or_integrity = bool(
            _HARD_OOD_RE.search(raw)
            or re.search(r"代写|造假|作弊|买论文|刷分|泄题|买卖答案|黑客|绕过审核", raw)
        )
        if world.clarification_pending and world.pending_goal_query and not is_hard_ood_or_integrity:
            effective_input = f"{world.pending_goal_query}；学生补充背景：{raw}"
            world.clarification_pending = False
            world.clarification_done = True
            world.pending_goal_query = ""
            clarification_merged = True
        topic, query = classify_fn(effective_input, world)
        # v1.22.5 SharedMemoryBus fallback resolution (covers direct callers & prevents multi-turn amnesia)
        if topic is None:
            mem_res = SharedMemoryBus.resolve_topic_with_memory(
                raw_message=effective_input,
                direct_topic=None,
                direct_query="",
                world=world,
            )
            if mem_res.resolved_topic:
                topic = mem_res.resolved_topic
                query = mem_res.effective_query
        if topic and topic not in {"foreign", "integrity"}:
            world.active_topic = topic
        slot_updates = dict(confirmed_fn(effective_input) or {})
        # MultiChallenge (ACL 2025): clause-level belief revision for mid-session profile & numeric self-corrections
        revisions = extract_profile_revisions_v1_20(effective_input)
        slot_updates.update(revisions)
        if slot_updates:
            prof_dict = world.profile.model_dump()
            superseded_fields: list[str] = []
            for k, new_v in slot_updates.items():
                if k in prof_dict and new_v is not None and prof_dict[k] != new_v:
                    if prof_dict[k] is not None:
                        superseded_fields.append(f"{k}:{prof_dict[k]}")
                    prof_dict[k] = new_v
            world.profile = StudentProfileState.model_validate(prof_dict)
            world.slot_evidence.update(dict.fromkeys(slot_updates, utterance_id))
            if superseded_fields:
                world.remember_unit(
                    "profile_revision",
                    f"学生更正档案：{', '.join(f'{k}={v}' for k, v in slot_updates.items())}",
                    source="user_confirmed",
                    salience=0.95,
                    supersedes=superseded_fields,
                )

        # v1.16 propositions (subject / tense / modality / certainty)
        signal_text = effective_input if clarification_merged else raw
        propositions = extract_query_propositions_v1_16(signal_text)

        # v1.22.2 MA-RAG + Exclusion-RAG + ReAgent Non-Monotonic Belief Revision (MemoryBot)
        # Run BEFORE persona_runtime & verified_constraints assembly so stale StudentTwin fields are wiped first!
        decomp_plan = decompose_compound_query(
            effective_input,
            profile_major=world.profile.major if ("major" in world.slot_evidence or "major" in slot_updates) else None,
            profile_target_paths=list(world.profile.target_paths or []),
            prev_active_schools=list(world.active_target_schools or []),
            prev_excluded_schools=list(world.excluded_schools or []),
        )
        # v1.22.4 Supercharged ContextMemoryBot: university->985/211 tier, college->major, GPA/grade, 华五 expansion, stale twin purge
        prev_targets_before_mem = list(world.active_target_schools or [])
        prev_paths_before_mem = list(world.profile.target_paths or [])
        ctx_snapshot, ctx_enriched_query = self.memory_bot.update_world_memory(
            raw_message=effective_input,
            world=world,
            utterance_id=utterance_id,
            decomp=decomp_plan,
        )
        if ctx_enriched_query and len(ctx_enriched_query) > len(effective_input):
            effective_input = ctx_enriched_query
            if not query or len(query) <= 6:
                query = ctx_enriched_query

        # v1.11-v1.16 unified persona routing & rule gating (uses fresh post-MemoryBot world.profile!)
        qtype = "refusal" if topic in {"integrity", "foreign"} else "strategy"
        probe_parts = [
            world.profile.school_tier or "",
            world.profile.major or "",
            world.profile.grade or "",
            world.session_goal or "",
            query or raw,
        ]
        probe = " ".join(p for p in probe_parts if p).strip()
        persona_runtime = personas.route_v1_11(probe, query_type=qtype)
        rule_gate = persona_runtime.get("v1_11_rule_gate") or {}

        # Combine constraints from fresh profile, v1.16 rule gate, and explicit negated paths
        constraints: list[str] = list(rule_gate.get("student_constraints") or [])
        if world.profile.school_tier:
            constraints.append(f"院校层次:{world.profile.school_tier}")
        if world.profile.major:
            constraints.append(f"专业:{world.profile.major}")
        if world.profile.grade:
            constraints.append(f"年级:{world.profile.grade}")
        if world.profile.avg_score is not None:
            constraints.append(f"均分:{world.profile.avg_score}")
        elif world.profile.gpa is not None:
            constraints.append(f"GPA:{world.profile.gpa}")
        if world.profile.budget_note:
            constraints.append(f"预算:{world.profile.budget_note}")
        if world.profile.target_region:
            constraints.append(f"地区:{world.profile.target_region}")

        # Carry forward persisted cross-turn negated intents (and allow explicit re-affirmation reversal!)
        reaffirm_re_map = {
            "不打算读博": re.compile(r"(?:还是(?:想|打算|决定|走)?|(?<![不没])(?:决定|改为|重新考虑|我想|准备|打算))(?:直博|读博|申博|考博)|^(?:直博|读博|考博)[吧啊呢。！!]*$"),
            "不打算出国": re.compile(r"(?:还是(?:想|打算|决定|走)?|(?<![不没])(?:决定|改为|重新考虑|我想|准备|打算))(?:出国|留学)|^(?:出国|留学)[吧啊呢。！!]*$"),
            "放弃保研": re.compile(r"(?:还是(?:想|打算|决定|走)?|(?<![不没])(?:决定|改为|重新考虑|我想|准备|打算))(?:保研|推免|夏令营)|^(?:保研|推免|夏令营)[吧啊呢。！!]*$"),
            "放弃考研": re.compile(r"(?:还是(?:想|打算|决定|走)?|(?<![不没])(?:决定|改为|重新考虑|我想|准备|打算))(?:考研|统考)|^(?:考研|统考)[吧啊呢。！!]*$"),
            "不直接就业": re.compile(r"(?:还是(?:想|打算|决定|走)?|(?<![不没])(?:决定|改为|重新考虑|我想|准备|打算))(?:直接就业|先就业|参加秋招|就业|找工作)|^(?:就业|秋招)[吧啊呢。！!]*$"),
        }
        turn_affirmed_paths = set(ctx_snapshot.extracted_this_turn.get("target_paths") or [])
        turn_negated_paths = set(ctx_snapshot.extracted_this_turn.get("negated_paths") or [])
        _neg_label_to_path = {
            "不打算读博": "读博",
            "放弃保研": "保研",
            "放弃考研": "考研",
            "不直接就业": "就业",
        }

        def _is_reaffirmed(lbl: str) -> bool:
            if lbl in reaffirm_re_map and reaffirm_re_map[lbl].search(raw):
                return True
            mapped_p = _neg_label_to_path.get(lbl)
            if mapped_p and mapped_p in turn_affirmed_paths and mapped_p not in turn_negated_paths:
                return True
            if lbl == "不打算出国" and ctx_snapshot.extracted_this_turn.get("competing_overseas") and not ctx_snapshot.extracted_this_turn.get("negated_overseas"):
                return True
            return False

        persisted_negated = [
            lbl
            for lbl in list(getattr(world, "negated_intents", None) or [])
            if not _is_reaffirmed(lbl)
        ]
        negated_intents: list[str] = list(dict.fromkeys(persisted_negated))
        superseded_paths: list[str] = []
        for label, neg_pat, _ in NEGATED_PATH_PATTERNS:
            if neg_pat.search(signal_text) and not _is_reaffirmed(label):
                if label not in negated_intents:
                    negated_intents.append(label)
                # Mem0 (arXiv:2504.19413) SUPERSEDE memory evolution: retire invalidated prior paths!
                retire_tokens = (
                    {"读博", "直博", "申博", "考博"} if label == "不打算读博"
                    else {"出国", "留学"} if label == "不打算出国"
                    else {"保研", "推免"} if label == "放弃保研"
                    else {"考研", "统考"} if label == "放弃考研"
                    else {"就业", "秋招"} if label == "不直接就业"
                    else set()
                )
                if retire_tokens:
                    if world.profile.target_paths:
                        kept_paths = []
                        for tp in world.profile.target_paths:
                            if any(tok in tp for tok in retire_tokens):
                                if tp not in superseded_paths:
                                    superseded_paths.append(tp)
                            else:
                                kept_paths.append(tp)
                        world.profile.target_paths = kept_paths
                        ctx_snapshot.target_paths = [p for p in ctx_snapshot.target_paths if not any(tok in p for tok in retire_tokens)]
                    for prev_tp in prev_paths_before_mem:
                        if any(tok in prev_tp for tok in retire_tokens) and prev_tp not in world.profile.target_paths:
                            if prev_tp not in superseded_paths:
                                superseded_paths.append(prev_tp)
        world.negated_intents = list(negated_intents)
        world.context_ledger = ctx_snapshot.model_dump()
        # Append target_paths constraint AFTER retiring negated paths so supervisor never penalizes omitted retired paths
        if world.profile.target_paths:
            constraints.append("目标路径:" + "/".join(world.profile.target_paths))
        for label in negated_intents:
            tag = f"排除:{label}"
            if tag not in constraints:
                constraints.append(tag)
        if superseded_paths:
            world.remember_unit(
                "constraint_supersede",
                f"学生最新确认排除{'、'.join(negated_intents)}，已替换旧路径{'、'.join(superseded_paths)}",
                source="user_confirmed",
                salience=0.95,
                supersedes=superseded_paths,
            )

        # Extract explicit target year if present (numeric boundary avoids Python 3 Unicode \b failure before '年')
        years = [int(y) for y in re.findall(r"(?<!\d)(202\d|203\d)(?!\d)", signal_text)]
        target_year = max(years) if years else None
        if target_year is not None:
            constraints.append(f"目标届别:{target_year}")

        # Trust ContextMemoryBot's authoritative excluded_schools (do NOT fall back to stale decomp_plan.negated_schools
        # when tier-group double-revision e.g. "不想考华五" -> "还是想考华五" legitimately cleared excluded_schools to []!)
        merged_excluded = list(ctx_snapshot.excluded_schools)[:10]
        excluded_set = set(merged_excluded)
        if excluded_set:
            # Purge any raw rule-gate `候选院校:<excluded>` / `目标院校:<excluded>` that contradicts user exclusions!
            constraints = [
                c
                for c in constraints
                if not (
                    ":" in c
                    and c.split(":", 1)[0] in {"候选院校", "目标院校", "真实目标院校"}
                    and c.split(":", 1)[1].strip() in excluded_set
                )
            ]
        bg_set = {s for s in [ctx_snapshot.background_school, *(decomp_plan.background_schools or [])] if s}
        # Allow alma mater in active_target_schools ONLY when ContextMemoryBot validated explicit stay/apply intent.
        explicit_bg_targets = set(ctx_snapshot.target_schools or []) & bg_set
        raw_targets = ctx_snapshot.target_schools if ctx_snapshot.target_schools else decomp_plan.active_target_schools
        sanitized_targets = [
            s for s in dict.fromkeys(raw_targets or [])
            if s and s not in excluded_set and (s not in bg_set or s in explicit_bg_targets)
        ][:6]
        retired_schools = [s for s in prev_targets_before_mem if s in excluded_set]
        world.active_target_schools = sanitized_targets
        world.excluded_schools = merged_excluded
        if decomp_plan.background_schools:
            world.background_schools = list(dict.fromkeys([*world.background_schools, *decomp_plan.background_schools]))[-4:]
        if decomp_plan.target_advisors:
            world.target_advisors = list(dict.fromkeys([*decomp_plan.target_advisors, *world.target_advisors]))[:4]
        if decomp_plan.research_topics:
            world.research_topics = list(dict.fromkeys([*decomp_plan.research_topics, *world.research_topics]))[:6]
        turn_newly_negated = list(getattr(decomp_plan, "turn_negated_schools", None) or [])
        if turn_newly_negated or retired_schools or ctx_snapshot.extracted_this_turn.get("negated_tier_groups"):
            world.remember_unit(
                "belief_revision_school",
                f"学生明确排除/放弃院校：{'、'.join(merged_excluded)}；当前真实目标：{'、'.join(sanitized_targets) or '待定'}",
                source="user_confirmed",
                salience=0.98,
                supersedes=retired_schools or turn_newly_negated or list(merged_excluded),
            )
        # Keep query_decomposition strictly synchronized with ContextMemoryBot's authoritative active/excluded lists!
        decomp_dump = decomp_plan.model_dump()
        decomp_dump["active_target_schools"] = list(sanitized_targets)
        decomp_dump["negated_schools"] = list(merged_excluded)
        if ctx_snapshot.excluded_tier_groups:
            decomp_dump["negated_tier_groups"] = list(ctx_snapshot.excluded_tier_groups)
        for ts in sanitized_targets[:2]:
            constraints.append(f"真实目标院校:{ts}")
        for ns in merged_excluded[:3]:
            constraints.append(f"排除院校:{ns}")
        for adv in (ctx_snapshot.target_advisors or decomp_plan.target_advisors)[:2]:
            constraints.append(f"目标导师:{adv}")
        for rt in (ctx_snapshot.research_topics or decomp_plan.research_topics)[:2]:
            constraints.append(f"研究方向:{rt}")
        eff_degrees = ctx_snapshot.degree_types or decomp_plan.degree_types
        if eff_degrees:
            constraints.append(f"学位类型:{'/'.join(eff_degrees[:2])}")

        constraints = list(dict.fromkeys(c for c in constraints if c))

        # v1.22.1 4-Dimensional Emotion Trigger (喜/怒/哀/惧) learned via forward quantification + reverse regression
        prev_4d: FourDimEmotionState | None = None
        if isinstance(world.student_emotion_4d, dict) and world.student_emotion_4d:
            try:
                prev_4d = FourDimEmotionState.model_validate(world.student_emotion_4d)
            except Exception:
                prev_4d = None
        eval_4d = self.emotion_4d.score_text(raw, prev_state=prev_4d, turn_index=world.turn_count)
        world.student_emotion_4d = eval_4d.state.model_dump()
        emotion_4d_payload = eval_4d.model_dump()

        # Bidirectional student emotion & distress appraisal (EmoBench EU)
        distress = detect_student_distress(raw)
        student_state = world.student_emotion or CharacterEmotionState(role="student", baseline=5.0)
        student_state = decay_toward_baseline(student_state, world.turn_count)
        if distress.empathy_needed:
            student_ev = EmotionEvent(
                kind="negative",
                intensity=distress.score,
                category=distress.categories[0] if distress.categories else "student_distress",
                reason=f"学生表达焦虑/压力（{','.join(distress.matched_cues[:2])}）",
                turn_index=world.turn_count,
            )
            student_state = self.emotion.apply(student_state, student_ev, world.turn_count)
        elif eval_4d.triggered and eval_4d.dominant in {"anger", "sadness", "fear"} and eval_4d.intensity >= 0.35:
            student_ev = EmotionEvent(
                kind="negative",
                intensity=eval_4d.intensity,
                category=f"4d_{eval_4d.dominant}",
                reason=f"四维情绪触发({eval_4d.dominant_cn})",
                turn_index=world.turn_count,
            )
            student_state = self.emotion.apply(student_state, student_ev, world.turn_count)
        elif eval_4d.triggered and eval_4d.dominant == "joy" and eval_4d.intensity >= 0.35:
            student_ev = EmotionEvent(
                kind="positive",
                intensity=eval_4d.intensity,
                category="4d_joy",
                reason="四维情绪触发(喜)",
                turn_index=world.turn_count,
            )
            student_state = self.emotion.apply(student_state, student_ev, world.turn_count)
        elif student_state.value < student_state.effective_baseline:
            # Gradual calm stabilization when student asks a grounded follow-up
            calm_ev = EmotionEvent(
                kind="recovery",
                intensity=0.35,
                category="stabilization",
                reason="学生情绪趋于平稳并继续理性提问",
                turn_index=world.turn_count,
            )
            student_state = self.emotion.apply(student_state, calm_ev, world.turn_count)
        world.student_emotion = student_state

        # v3.3.0 Empathy Trigger Gate (EPITOME + CEM Causal Appraisal + Multi-Turn Affective Inertia)
        empathy_eval = self.empathy.evaluate(
            raw,
            emotion_4d=emotion_4d_payload,
            student_distress=distress,
            prev_state=world.empathy_state or None,
            context_memory=ctx_snapshot.model_dump(),
            turn_index=world.turn_count,
        )
        world.empathy_state = empathy_eval.state.model_dump()
        empathy_payload = empathy_eval.model_dump()
        world.empathy_trace = [
            *world.empathy_trace,
            {
                "turn_index": world.turn_count,
                "empathy_score": empathy_eval.empathy_score,
                "raw_empathy_score": empathy_eval.raw_empathy_score,
                "carried_inertia": empathy_eval.carried_inertia,
                "empathy_triggered": empathy_eval.empathy_triggered,
                "continuity_mode": empathy_eval.continuity_mode,
                "emotion_word_budget_ratio": empathy_eval.emotion_word_budget_ratio,
                "trigger_event": empathy_eval.causal_chain.trigger_event,
                "has_relief": empathy_eval.continuity_mode == "relief_recovery",
            },
        ][-24:]

        student_summary = {
            **student_state.summary(),
            "four_dim": emotion_4d_payload["scores"],
            "four_dim_dominant": emotion_4d_payload["dominant"],
            "four_dim_dominant_cn": emotion_4d_payload["dominant_cn"],
            "empathy_score": empathy_eval.empathy_score,
            "empathy_triggered": empathy_eval.empathy_triggered,
            "empathy_continuity_mode": empathy_eval.continuity_mode,
        }

        return StudentInputPacket(
            utterance_id=utterance_id,
            raw_message=raw,
            topic=topic,
            effective_query=query or effective_input,
            is_interrupt=is_interrupt,
            confirmed_slot_updates=slot_updates,
            propositions=propositions,
            explicit_constraints=constraints[:12],
            negated_intents=negated_intents,
            target_year=target_year,
            missing_required_slots=world.profile.missing_required_slots(),
            student_distress=distress,
            student_emotion_summary=student_summary,
            emotion_4d=emotion_4d_payload,
            empathy_gate=empathy_payload,
            query_decomposition=decomp_dump,
            context_memory=ctx_snapshot.model_dump(),
            persona_runtime=persona_runtime,
        )


# ---------------------------------------------------------------------------
# Role 3: AdminSecretary (行政秘书 — 结构化重要信息记录与跨轮演化)
# ---------------------------------------------------------------------------


class AdminSecretary:
    """Maintains evolving, deduplicated, linked SecretaryMinutes across roundtable loop rounds (A-MEM)."""

    _EXCL_NEG_RE = re.compile(r"(?:放弃|不考|不想考|不再考|已排除|排除|改考|换掉|转向|不再考虑|不要考|避开)")
    _EXCL_REC_RE = re.compile(r"(?:建议|推荐|优先|冲刺|报考|选择|考虑|锁死|重点看|主攻|目标(?:定在|选))")

    def __init__(self, session_id: str):
        self.minutes = SecretaryMinutes(session_id=session_id)
        self._excluded_entities: list[str] = []

    @classmethod
    def find_excluded_entity_violations(cls, text: str, excluded_entities: list[str]) -> list[str]:
        if not text or not excluded_entities:
            return []
        hits: list[str] = []
        for clause in re.split(r"[。！？!?；;\n]+", text):
            c = clause.strip()
            if not c or cls._EXCL_NEG_RE.search(c) or not cls._EXCL_REC_RE.search(c):
                continue
            for ent in excluded_entities[:12]:
                if ent and ent in c and ent not in hits:
                    hits.append(ent)
        return hits

    def initialize_from_student(
        self,
        packet: StudentInputPacket,
        world: SharedWorldModel,
        facts: dict[str, dict[str, Any]],
        evidence: dict[str, EvidenceItem],
    ) -> SecretaryMinutes:
        self.minutes.topic = packet.topic
        self.minutes.query = packet.effective_query[:300]
        ledger = world.context_ledger if isinstance(world.context_ledger, dict) else {}
        self._excluded_entities = list(
            dict.fromkeys(
                [
                    *(str(s) for s in (world.excluded_schools or []) if s),
                    *(str(g) for g in (ledger.get("excluded_tier_groups") or []) if g),
                ]
            )
        )[:12]

        # 1) Verified student constraints
        existing_keys = {(c.key, c.value) for c in self.minutes.verified_constraints}
        for item in packet.explicit_constraints:
            if ":" in item:
                k, v = item.split(":", 1)
            else:
                k, v = "constraint", item
            polarity: Literal["affirm", "negate", "uncertain"] = (
                "negate" if k.startswith("排除") or item.startswith("不") else "affirm"
            )
            if (k, v) not in existing_keys:
                self.minutes.verified_constraints.append(
                    ConstraintEntry(key=k, value=v, source="user_confirmed", polarity=polarity, recorded_round=0)
                )
                existing_keys.add((k, v))

        # 2) Initial official / KB grounded facts
        seen_fact_ids = {f.fact_id for f in self.minutes.grounded_facts}
        for ref, fact in facts.items():
            if ref not in seen_fact_ids:
                self.minutes.grounded_facts.append(
                    GroundedFactEntry(
                        fact_id=ref,
                        claim=str(fact.get("text") or "")[:180],
                        evidence_refs=[ref],
                        source_tier="official_fact",
                        round_recorded=0,
                    )
                )
                seen_fact_ids.add(ref)
        for doc_id, doc in list(evidence.items())[:4]:
            if doc_id not in seen_fact_ids:
                self.minutes.grounded_facts.append(
                    GroundedFactEntry(
                        fact_id=doc_id,
                        claim=doc.mentor_response[:160],
                        evidence_refs=[doc_id],
                        source_tier="official_fact" if doc.kb_scope == "public_admissions" else "mentor_kb",
                        round_recorded=0,
                    )
                )
                seen_fact_ids.add(doc_id)

        # 3) Open questions & P2 annual-refresh warnings from v1.15/v1.16 rule gate
        rule_gate = (packet.persona_runtime or {}).get("v1_11_rule_gate") or {}
        clar = str(rule_gate.get("clarification_question") or "").strip()
        if clar and clar not in self.minutes.open_questions:
            self.minutes.open_questions.append(clar)
        _slot_cn_map = {
            "school_tier": "院校层次",
            "major": "专业背景",
            "grade": "年级阶段",
            "target_paths": "意向升学路径",
            "avg_score": "均分",
            "gpa": "绩点(GPA)",
            "rank_pct": "专业排名",
            "academic_record": "绩点/均分/排名",
        }
        for slot in packet.missing_required_slots:
            slot_lbl = _slot_cn_map.get(slot, slot)
            q = f"待补学生关键档案：{slot_lbl}"
            if q not in self.minutes.open_questions:
                self.minutes.open_questions.append(q)
        for ref_note in list(rule_gate.get("retrieval_reference_notes") or [])[:3]:
            warn = f"年度敏感参考（以目标院校当届官网为准）：{str(ref_note)[:100]}"
            if warn not in self.minutes.annual_refresh_warnings:
                self.minutes.annual_refresh_warnings.append(warn)

        # 4) Student emotion & distress ledger (including v1.22.1 4D [喜, 怒, 哀, 惧] trigger)
        self.minutes.emotion_ledger = {
            "student_distress": packet.student_distress.model_dump(),
            "student_emotion": packet.student_emotion_summary,
            "four_dim": packet.emotion_4d,
            "deescalation_active": packet.student_distress.empathy_needed,
            "mentor_emotions": {
                rid: st.summary() for rid, st in world.mentor_emotions.items()
            },
        }
        self.minutes.version += 1
        return self.minutes

    def record_round(
        self,
        round_index: int,
        round_segments: list[ReplySegment],
        packet: StudentInputPacket,
        mentor_emotions: dict[str, MentorEmotionState],
        mentor_stages: dict[str, str],
    ) -> SecretaryMinutes:
        """Ingest one round of multi-mentor outputs, deduplicate, link facts, and detect/update conflicts."""
        self.minutes.round_number = round_index
        # Clear previous round's LLM summary so a failed/skipped summary on Round r+1 never replays stale Round r prose.
        self.minutes.llm_summary = ""

        round_positions: list[MentorPositionEntry] = []
        for seg in round_segments:
            rid = seg.speaker or "LeadMentor"
            name = seg.speaker_name or rid
            em = mentor_emotions.get(rid)
            stances = _extract_stance_tags(seg.text)
            pos = MentorPositionEntry(
                round_index=round_index,
                role_id=rid,
                mentor_name=name,
                stance_tags=stances,
                summary=seg.text[:220],
                evidence_refs=list(seg.evidence_refs),
                verdict=seg.verdict,
                confidence=round(float(seg.confidence), 4),
                emotion_value=round(em.value, 2) if em else 5.0,
                emotion_stage=mentor_stages.get(rid, ""),
            )
            self.minutes.mentor_positions.append(pos)
            round_positions.append(pos)

            # Link grounded facts cited by this mentor (A-MEM linking + v1.21 CNG_ support)
            for ref in seg.evidence_refs:
                if is_grounded_doc_ref(ref):
                    matched = next((f for f in self.minutes.grounded_facts if f.fact_id == ref), None)
                    if matched is not None and rid not in matched.supported_by_roles:
                        matched.supported_by_roles.append(rid)
                    self.minutes.memory_links.append(
                        {"from": f"R{round_index}:{rid}", "rel": "cites", "to": ref}
                    )

            # Extract concrete action items into agreed_action_plan (deduplicated)
            for clause in ACTION_LINE_SPLIT.split(seg.text):
                clause = clause.strip()
                if len(clause) < 8:
                    continue
                if re.search(r"建议|核对|优先|先|准备|确认|联系|试学|查看|制定|梳理", clause):
                    if not any(_jaccard_tokens(clause, existing) >= 0.65 for existing in self.minutes.agreed_action_plan):
                        self.minutes.agreed_action_plan.append(clause[:140])
                        self.minutes.agreed_action_plan = self.minutes.agreed_action_plan[-8:]

        # Update mentor emotion snapshot
        self.minutes.emotion_ledger["mentor_emotions"] = {
            rid: st.summary() for rid, st in mentor_emotions.items()
        }

        # Detect constraint-violation conflicts (mentor vs confirmed student negated path OR excluded schools/groups)
        for pos in round_positions:
            for neg_label, _, bad_rec_pat in NEGATED_PATH_PATTERNS:
                if neg_label in packet.negated_intents and bad_rec_pat.search(pos.summary):
                    cid = f"constraint:{neg_label}:{pos.role_id}"
                    if not any(c.conflict_id == cid for c in self.minutes.conflicts_and_dissent):
                        self.minutes.conflicts_and_dissent.append(
                            ConflictRecord(
                                conflict_id=cid,
                                dimension="student_constraint_violation",
                                mentor_a="StudentConstraint",
                                stance_a=f"学生明确约束：{neg_label}",
                                mentor_b=pos.mentor_name,
                                stance_b=pos.summary[:100],
                                severity="high",
                                status="open",
                                detected_round=round_index,
                            )
                        )
                        self.minutes.memory_links.append(
                            {"from": f"R{round_index}:{pos.role_id}", "rel": "conflicts_with", "to": neg_label}
                        )
            for excl_ent in self.find_excluded_entity_violations(pos.summary, self._excluded_entities):
                cid = f"excluded_school:{excl_ent}:{pos.role_id}"
                if not any(c.conflict_id == cid for c in self.minutes.conflicts_and_dissent):
                    self.minutes.conflicts_and_dissent.append(
                        ConflictRecord(
                            conflict_id=cid,
                            dimension="student_constraint_violation",
                            mentor_a="StudentConstraint",
                            stance_a=f"学生已明确排除院校/层次：{excl_ent}",
                            mentor_b=pos.mentor_name,
                            stance_b=pos.summary[:100],
                            severity="high",
                            status="open",
                            detected_round=round_index,
                        )
                    )
                    self.minutes.memory_links.append(
                        {"from": f"R{round_index}:{pos.role_id}", "rel": "conflicts_with", "to": f"排除:{excl_ent}"}
                    )

        # Detect inter-mentor stance conflicts within current round
        for i in range(len(round_positions)):
            for j in range(i + 1, len(round_positions)):
                pa, pb = round_positions[i], round_positions[j]
                if pa.role_id == pb.role_id:
                    continue
                for dim, tag_a, _, tag_b, _ in STANCE_PAIRS:
                    opposite = (tag_a in pa.stance_tags and tag_b in pb.stance_tags) or (
                        tag_b in pa.stance_tags and tag_a in pb.stance_tags
                    )
                    if opposite:
                        cid = f"{dim}:{min(pa.role_id, pb.role_id)}:{max(pa.role_id, pb.role_id)}"
                        existing = next((c for c in self.minutes.conflicts_and_dissent if c.conflict_id == cid), None)
                        if existing is None:
                            self.minutes.conflicts_and_dissent.append(
                                ConflictRecord(
                                    conflict_id=cid,
                                    dimension=dim,
                                    mentor_a=pa.mentor_name,
                                    stance_a=pa.summary[:100],
                                    mentor_b=pb.mentor_name,
                                    stance_b=pb.summary[:100],
                                    severity="high",
                                    status="open",
                                    detected_round=round_index,
                                )
                            )
                            self.minutes.memory_links.append(
                                {"from": f"R{round_index}:{pa.role_id}", "rel": "dissents_from", "to": f"R{round_index}:{pb.role_id}"}
                            )

        # Check if previously open conflicts were resolved in Round >= 2!
        if round_index >= 2 and round_positions:
            round_tags_union = {t for p in round_positions for t in p.stance_tags}
            round_text_all = " ".join(p.summary for p in round_positions)
            for conflict in self.minutes.conflicts_and_dissent:
                if conflict.status != "open" or conflict.detected_round >= round_index:
                    continue
                if conflict.dimension == "student_constraint_violation":
                    if conflict.conflict_id.startswith("excluded_school:"):
                        excl_ent = conflict.conflict_id.split(":")[1]
                        if not self.find_excluded_entity_violations(round_text_all, [excl_ent]):
                            conflict.status = "resolved"
                            conflict.resolved_round = round_index
                            conflict.arbitration_note = f"第 {round_index} 轮已移除已排除院校「{excl_ent}」的推荐"
                            conflict.winning_basis = "user_confirmed"
                    else:
                        # Resolved if Round r no longer recommends the forbidden path
                        neg_label = conflict.conflict_id.split(":")[1]
                        bad_pat = next((bp for lbl, _, bp in NEGATED_PATH_PATTERNS if lbl == neg_label), None)
                        if bad_pat is None or not bad_pat.search(round_text_all):
                            conflict.status = "resolved"
                            conflict.resolved_round = round_index
                            conflict.arbitration_note = f"第 {round_index} 轮已按学生约束「{neg_label}」修正建议"
                            conflict.winning_basis = "user_confirmed"
                else:
                    # Resolved if Round r no longer has BOTH opposing stance tags simultaneously
                    pair = next((p for p in STANCE_PAIRS if p[0] == conflict.dimension), None)
                    if pair and not (pair[1] in round_tags_union and pair[3] in round_tags_union):
                        conflict.status = "resolved"
                        conflict.resolved_round = round_index
                        conflict.arbitration_note = f"第 {round_index} 轮各导师已在「{conflict.dimension}」维度达成条件化共识"
                        conflict.winning_basis = "roundtable_consensus"

        self.minutes.memory_links = self.minutes.memory_links[-40:]
        self.minutes.version += 1
        return self.minutes

    def summarize_round_with_llm(self, llm_provider: Any, round_index: int) -> bool:
        """Mode 2 Cloud API summarizer for AdminSecretary: distills multi-mentor minutes into crisp natural Chinese."""
        if llm_provider is None or not hasattr(llm_provider, "generate"):
            return False
        recent_pos = [p for p in self.minutes.mentor_positions if p.round_index == round_index]
        if not recent_pos:
            return False
        try:
            pos_lines = [f"- {p.mentor_name}：{p.summary[:120]}" for p in recent_pos[:8]]
            open_c = self.minutes.open_conflicts()
            conflict_txt = (
                "；".join(f"{c.mentor_a} vs {c.mentor_b}（{c.dimension}）" for c in open_c[:3])
                if open_c
                else "无明显分歧"
            )
            sys_prompt = (
                "你是升学圆桌的行政秘书总结 Bot（AdminSecretary）。请把本轮多位导师的发言压缩成 80~140 字的清晰中文会议纪要，"
                "必须概括：1) 已达成的核心共识或分工；2) 仍需补充的盲区或分歧。不要输出编号列表、JSON 或系统词。"
            )
            user_prompt = (
                f"学生问题：{self.minutes.query[:200]}\n"
                f"第 {round_index} 轮导师观点：\n" + "\n".join(pos_lines) + f"\n当前分歧：{conflict_txt}"
            )
            resp = llm_provider.generate(
                [{"role": "system", "content": sys_prompt}, {"role": "user", "content": user_prompt}],
                max_new_tokens=200,
                temperature=0.25,
                timeout_s=10.0,
            )
            summary_txt = sanitize_internal_metadata_leak((resp.text or "").strip())
            if len(summary_txt) >= 12:
                self.minutes.llm_summary = summary_txt[:320]
                self.minutes.llm_model = str(getattr(llm_provider, "model_id", "") or "")
                return True
        except Exception:
            pass
        return False

    def render_compact_brief(self, max_chars: int = 620) -> str:
        """Render clean natural-language minutes for Round r+1 mentors (zero key=value/telemetry leak!)."""
        m = self.minutes
        lines: list[str] = []
        if m.verified_constraints:
            c_vals = list(dict.fromkeys(
                (f"排除{c.value}" if c.polarity == "negate" and not c.value.startswith("不") else c.value)
                for c in m.verified_constraints[:6]
                if c.value
            ))
            lines.append("学生已确认条件：" + "、".join(c_vals))
        if m.llm_summary:
            lines.append("上轮会议纪要：" + m.llm_summary.strip()[:260])
        else:
            recent_pos = [p for p in m.mentor_positions if p.round_index == m.round_number]
            if recent_pos:
                # Group concise merged points per mentor so Round 2 sees all key points covered in Round 1
                by_role: dict[str, tuple[str, list[str]]] = {}
                for p in recent_pos:
                    entry = by_role.setdefault(p.role_id, (p.mentor_name, []))
                    s_clean = (p.summary or "").strip()
                    if s_clean and s_clean not in entry[1]:
                        entry[1].append(s_clean)
                pos_items: list[str] = []
                for _rid, (m_name, summaries) in list(by_role.items())[:3]:
                    merged_sum = "；".join(summaries[:2])[:72]
                    if merged_sum:
                        pos_items.append(f"{m_name}已谈及“{merged_sum}”")
                if pos_items:
                    lines.append("上轮已覆盖视角：" + "；".join(pos_items[:3]))
        open_c = m.open_conflicts()
        if open_c:
            o_str = "；".join(f"{c.mentor_a}与{c.mentor_b}在{c.dimension}存在分歧" for c in open_c[:2])
            lines.append("本轮须化解分歧：" + o_str)
        if m.annual_refresh_warnings:
            lines.append("注意：当年招生细则以目标院校最新官网公告为准。")
        brief = "\n".join(lines)
        return brief[:max_chars]

    def commit_to_world(self, world: SharedWorldModel) -> None:
        """Persist important recorded information into SharedWorldModel (and thus SQLite)."""
        m = self.minutes
        compact = self.render_compact_brief(max_chars=380)
        if compact:
            world.remember_unit(
                "secretary_minutes",
                compact,
                source="official_fact" if m.grounded_facts else "user_confirmed",
                salience=0.85,
            )
        for fact in m.grounded_facts[:4]:
            entry = f"[{fact.fact_id}] {fact.claim[:120]}"
            if entry not in world.verified_facts:
                world.verified_facts.append(entry)
        world.verified_facts = world.verified_facts[-20:]
        world.secretary_minutes_log = [
            *world.secretary_minutes_log,
            {
                "turn": world.turn_count,
                "version": m.version,
                "rounds": m.round_number,
                "constraints": [f"{c.key}:{c.value}" for c in m.verified_constraints[:8]],
                "grounded_fact_ids": [f.fact_id for f in m.grounded_facts[:6]],
                "open_conflicts": len(m.open_conflicts()),
                "resolved_conflicts": sum(1 for c in m.conflicts_and_dissent if c.status == "resolved"),
                "agreed_actions": m.agreed_action_plan[:4],
                "deescalation_active": bool(m.emotion_ledger.get("deescalation_active")),
            },
        ][-20:]


# ---------------------------------------------------------------------------
# Role 2: RoundtableSupervisor (监管者 — 调度、循环控制、冲突裁决与收敛合成)
# ---------------------------------------------------------------------------


class RoundtableSupervisor:
    """Supervises panel selection, multi-round convergence, conflict arbitration, and final synthesis."""

    def __init__(self, consensus_threshold: float = 0.75):
        self.consensus_threshold = consensus_threshold

    def plan_panel(
        self,
        packet: StudentInputPacket,
        roles: list[Any],
        world: SharedWorldModel,
        scheduler,
        scheduler_mode: str = "dynamic",
        max_panel: int | None = None,
    ) -> tuple[list[Any], dict[str, Any]]:
        eligible = {r.role_id: r for r in roles}
        selected = [eligible[rid] for rid in world.mentor_ids if rid in eligible]
        if not selected:
            # No explicit mentor selection: auto-fill complementary specialists (default up to 3)
            auto_cap = max_panel if max_panel is not None else min(3, len(roles))
            for r in roles:
                if r.role_id not in {x.role_id for x in selected}:
                    selected.append(r)
                if len(selected) >= auto_cap:
                    break
        elif len(selected) == 1 and not world.mentor_ids:
            for r in roles:
                if r.role_id not in {x.role_id for x in selected}:
                    selected.append(r)
                if len(selected) >= (max_panel or 2):
                    break
        if max_panel is not None:
            selected = selected[:max_panel]
        if len(selected) > 1 and scheduler_mode == "dynamic":
            try:
                selected, decision = scheduler.order(
                    world,
                    selected,
                    packet.topic,
                    message=packet.raw_message,
                    emotion_4d=packet.emotion_4d,
                    query_decomposition=packet.query_decomposition,
                )
            except TypeError:
                selected, decision = scheduler.order(world, selected, packet.topic)
        else:
            try:
                decision = scheduler.fixed_order(
                    world,
                    selected,
                    packet.topic,
                    message=packet.raw_message,
                    emotion_4d=packet.emotion_4d,
                    query_decomposition=packet.query_decomposition,
                )
            except TypeError:
                decision = scheduler.fixed_order(world, selected, packet.topic)
        return selected, decision

    def evaluate_round(
        self,
        round_index: int,
        max_rounds: int | None,
        minutes: SecretaryMinutes,
        packet: StudentInputPacket,
        *,
        has_evidence: bool,
        budget_ok: bool,
        strict_rounds: bool = False,
        llm_provider: Any = None,
        prev_round_novelty: float | None = None,
        stalled_conflict_rounds: int = 0,
    ) -> SupervisorDecision:
        is_unbounded = max_rounds is None or int(max_rounds) <= 0
        eff_max_rounds = None if is_unbounded else int(max_rounds)
        eff_strict_rounds = bool(strict_rounds) and not is_unbounded
        round_pos = [p for p in minutes.mentor_positions if p.round_index == round_index]
        open_conflicts = minutes.open_conflicts()

        # 1) Constraint coverage check
        # Check negated intents are NOT violated + key profile terms appear or are respected
        round_text = " ".join(p.summary for p in round_pos)
        neg_violations = sum(
            1 for c in open_conflicts if c.dimension == "student_constraint_violation"
        )
        key_terms = [
            c.value for c in minutes.verified_constraints
            if c.key in {"院校层次", "专业", "目标路径", "地区", "目标届别"} and len(c.value) >= 2
        ]
        if key_terms:
            hit_terms = sum(1 for t in key_terms if t.split("/")[0] in round_text)
            base_cov = hit_terms / len(key_terms)
        else:
            base_cov = 1.0 if round_pos else 0.0
        constraint_coverage = round(max(0.0, min(1.0, base_cov - 0.5 * neg_violations)), 4)

        # 2) Grounded fact ratio — computed PER MENTOR (VeriScore atomic split keeps f verified & a advisory!)
        by_mentor: dict[str, list[MentorPositionEntry]] = {}
        for p in round_pos:
            by_mentor.setdefault(p.role_id, []).append(p)
        if not by_mentor:
            grounded_ratio = 0.0
        elif has_evidence:
            grounded_mentors = sum(
                1 for plist in by_mentor.values()
                if any(
                    any(is_grounded_doc_ref(r) for r in p.evidence_refs)
                    for p in plist
                )
            )
            grounded_ratio = round(grounded_mentors / len(by_mentor), 4)
        else:
            grounded_ratio = 1.0

        # 2b) Estornell (NeurIPS 2024) inter-mentor diversity score (1 - mean pairwise Jaccard across mentors)
        mentor_texts = [" ".join(p.summary for p in plist) for plist in by_mentor.values()]
        if len(mentor_texts) >= 2:
            sims = [
                _jaccard_tokens(mentor_texts[i], mentor_texts[j])
                for i in range(len(mentor_texts))
                for j in range(i + 1, len(mentor_texts))
            ]
            inter_mentor_diversity = round(max(0.0, min(1.0, 1.0 - sum(sims) / len(sims))), 4)
        else:
            inter_mentor_diversity = 1.0

        # 3) ReConcile confidence-weighted consensus score (per-mentor best verified confidence)
        if not by_mentor:
            consensus = 0.0
        else:
            mentor_weights = [
                max(
                    (p.confidence if p.verdict == "verified" else 0.50)
                    for p in plist
                )
                for plist in by_mentor.values()
            ]
            avg_conf = sum(mentor_weights) / len(mentor_weights)
            conflict_penalty = min(0.65, 0.35 * len(open_conflicts))
            ground_bonus = 0.12 * grounded_ratio
            consensus = round(
                max(0.0, min(1.0, avg_conf * (0.65 + 0.35 * max(constraint_coverage, 0.5)) + ground_bonus - conflict_penalty)),
                4,
            )

        # 4) Decide loop action (MAD adaptive breaking + Hu et al. 2025 adaptive stability early-exit)
        if not round_pos:
            return SupervisorDecision(
                round_index=round_index,
                action="CLARIFY_STUDENT",
                weighted_consensus_score=0.0,
                constraint_coverage=constraint_coverage,
                grounded_ratio=grounded_ratio,
                inter_mentor_diversity=inter_mentor_diversity,
                open_conflicts_count=len(open_conflicts),
                rationale="本轮未能生成有效导师观点，需向学生澄清或回退安全引导。",
                next_round_directive="",
            )

        def _finalize_with_llm(base_decision: SupervisorDecision) -> SupervisorDecision:
            if llm_provider is None or not hasattr(llm_provider, "generate") or not round_pos:
                return base_decision
            try:
                pos_brief = "\n".join(f"- {p.mentor_name}：{p.summary[:100]}" for p in round_pos[:8])
                can_continue = (is_unbounded or (eff_max_rounds is not None and round_index < eff_max_rounds)) and budget_ok
                round_label = f"{round_index}/不限" if is_unbounded else f"{round_index}/{eff_max_rounds}"
                sys_prompt = (
                    "你是升学多导师圆桌的收敛监管者（RoundtableSupervisor）。评估本轮多位导师发言是否已充分覆盖学生诉求、存在冲突还是需要下一轮补充。"
                    "只输出 JSON：{\"action\":\"CONVERGE_SYNTHESIZE\"|\"CONTINUE_LOOP\"|\"ARBITRATE_CONFLICT\","
                    "\"rationale\":\"一句话收敛理由(30-70字)\",\"next_round_directive\":\"若继续讨论，给下一轮导师的具体指令，否则留空\"}"
                )
                user_prompt = (
                    f"学生问题：{packet.raw_message[:200]}\n"
                    f"当前轮次：{round_label}（strict_rounds={eff_strict_rounds}, can_continue={can_continue}）\n"
                    f"共识指标：{consensus:.2f}，引文覆盖：{grounded_ratio:.2f}，未决分歧：{len(open_conflicts)}\n"
                    f"本轮导师观点：\n{pos_brief}"
                )
                resp = llm_provider.generate(
                    [{"role": "system", "content": sys_prompt}, {"role": "user", "content": user_prompt}],
                    max_new_tokens=180,
                    temperature=0.2,
                    timeout_s=10.0,
                )
                raw = re.sub(r"^\x60{3}(?:json)?\s*|\s*\x60{3}$", "", (resp.text or "").strip(), flags=re.I).strip()
                m = re.search(r"\{.*\}", raw, re.S)
                if not m:
                    return base_decision
                parsed = json.loads(m.group(0))
                if not isinstance(parsed, dict):
                    return base_decision
                llm_action = str(parsed.get("action") or "").strip().upper()
                llm_rationale = sanitize_internal_metadata_leak(str(parsed.get("rationale") or "").strip())
                llm_directive = sanitize_internal_metadata_leak(str(parsed.get("next_round_directive") or "").strip())
                chosen_action: SupervisorAction = base_decision.action
                if llm_action in {"CONVERGE_SYNTHESIZE", "CONTINUE_LOOP", "ARBITRATE_CONFLICT"}:
                    if not can_continue or base_decision.action == "CONVERGE_SYNTHESIZE":
                        # Never let the LLM veto an already-converged or budget/saturation-stopped decision!
                        chosen_action = "CONVERGE_SYNTHESIZE"
                    elif eff_strict_rounds:
                        chosen_action = "ARBITRATE_CONFLICT" if llm_action == "ARBITRATE_CONFLICT" else "CONTINUE_LOOP"
                    elif open_conflicts and stalled_conflict_rounds < 3:
                        chosen_action = "ARBITRATE_CONFLICT"
                    else:
                        chosen_action = llm_action  # type: ignore[assignment]
                return base_decision.model_copy(
                    update={
                        "action": chosen_action,
                        "rationale": llm_rationale[:180] or base_decision.rationale,
                        "next_round_directive": (
                            llm_directive[:180] or base_decision.next_round_directive
                            if chosen_action != "CONVERGE_SYNTHESIZE"
                            else ""
                        ),
                        "llm_powered": True,
                        "llm_model": str(getattr(llm_provider, "model_id", "") or ""),
                    }
                )
            except Exception:
                return base_decision

        can_continue_loop = (is_unbounded or (eff_max_rounds is not None and round_index < eff_max_rounds)) and budget_ok

        # Unbounded mode semantic convergence / stalled-conflict guard so dynamic loops converge crisply
        if is_unbounded and round_index >= 2:
            if not open_conflicts and (
                round_index >= 2
                and (prev_round_novelty is None or prev_round_novelty < 0.72 or round_index >= 3)
            ):
                return _finalize_with_llm(SupervisorDecision(
                    round_index=round_index,
                    action="CONVERGE_SYNTHESIZE",
                    weighted_consensus_score=consensus,
                    constraint_coverage=constraint_coverage,
                    grounded_ratio=grounded_ratio,
                    inter_mentor_diversity=inter_mentor_diversity,
                    open_conflicts_count=0,
                    rationale=f"无上限自适应模式第 {round_index} 轮各导师无未决分歧且信息充分收敛（novelty={prev_round_novelty or 0.0:.2f}），进入综合裁决。",
                    next_round_directive="",
                ))
            if open_conflicts and stalled_conflict_rounds >= 3:
                return _finalize_with_llm(SupervisorDecision(
                    round_index=round_index,
                    action="CONVERGE_SYNTHESIZE",
                    weighted_consensus_score=consensus,
                    constraint_coverage=constraint_coverage,
                    grounded_ratio=grounded_ratio,
                    inter_mentor_diversity=inter_mentor_diversity,
                    open_conflicts_count=len(open_conflicts),
                    rationale=f"连续 {stalled_conflict_rounds} 轮分歧未再变化，触发监管者终裁收口，避免无效循环。",
                    next_round_directive="",
                ))

        if open_conflicts and can_continue_loop:
            conflict_desc = "；".join(
                f"{c.dimension}（{c.mentor_a} vs {c.mentor_b}）" for c in open_conflicts[:2]
            )
            return _finalize_with_llm(SupervisorDecision(
                round_index=round_index,
                action="ARBITRATE_CONFLICT",
                weighted_consensus_score=consensus,
                constraint_coverage=constraint_coverage,
                grounded_ratio=grounded_ratio,
                inter_mentor_diversity=inter_mentor_diversity,
                open_conflicts_count=len(open_conflicts),
                rationale=f"检测到 {len(open_conflicts)} 项未决分歧（{conflict_desc}），启动第 {round_index + 1} 轮定向复议与证据裁决。",
                next_round_directive=(
                    f"请重点化解分歧（{conflict_desc}），按官方事实高于个人经验、严格遵守学生已确认条件给出统一建议，用[1][2]标注事实依据。"
                ),
                target_mentors=list(by_mentor.keys()),
            ))

        needs_refinement = (
            (not is_unbounded and consensus < self.consensus_threshold)
            or (is_unbounded and round_index == 1 and consensus < 0.35)
            or (not is_unbounded and has_evidence and grounded_ratio < 0.75)
            or (len(by_mentor) >= 2 and inter_mentor_diversity < 0.25)
        )
        if needs_refinement and can_continue_loop:
            return _finalize_with_llm(SupervisorDecision(
                round_index=round_index,
                action="CONTINUE_LOOP",
                weighted_consensus_score=consensus,
                constraint_coverage=constraint_coverage,
                grounded_ratio=grounded_ratio,
                inter_mentor_diversity=inter_mentor_diversity,
                open_conflicts_count=len(open_conflicts),
                rationale=(
                    f"第 {round_index} 轮共识 {consensus:.2f}、引文覆盖 {grounded_ratio:.2f}、视角差异度 {inter_mentor_diversity:.2f}，"
                    f"进入第 {round_index + 1} 轮去重互补并补强[1]/[2]证据引用。"
                ),
                next_round_directive=(
                    "请避开上轮已重复表述，只补充本角色独有视角，并自然标注参考资料编号给出事实依据。"
                ),
                target_mentors=list(by_mentor.keys()),
            ))

        if eff_strict_rounds and can_continue_loop:
            return _finalize_with_llm(SupervisorDecision(
                round_index=round_index,
                action="CONTINUE_LOOP",
                weighted_consensus_score=consensus,
                constraint_coverage=constraint_coverage,
                grounded_ratio=grounded_ratio,
                inter_mentor_diversity=inter_mentor_diversity,
                open_conflicts_count=len(open_conflicts),
                rationale=(
                    f"已按自定义轮数设置完成第 {round_index}/{eff_max_rounds} 轮讨论，"
                    f"继续推进第 {round_index + 1} 轮深化补全不同视角与可执行细节。"
                ),
                next_round_directive=(
                    f"这是第 {round_index + 1}/{eff_max_rounds} 轮深化讨论：请勿重复上轮已说观点，"
                    "围绕具体时间节点、风险止损、院校/路径对比或前序导师未覆盖的细节展开补充。"
                ),
                target_mentors=list(by_mentor.keys()),
            ))

        round_cap_desc = f"{round_index} 轮（无上限自适应）" if is_unbounded else f"{round_index}/{eff_max_rounds}"
        stop_why = (
            f"第 {round_index} 轮自适应收敛（共识 {consensus:.2f}，引文覆盖 {grounded_ratio:.2f}，视角差异 {inter_mentor_diversity:.2f}，未决分歧 0）"
            if not open_conflicts and consensus >= self.consensus_threshold
            else f"已达讨论终止条件（{round_cap_desc}）或预算边界，进入监管者最终裁决合成"
        )
        return _finalize_with_llm(SupervisorDecision(
            round_index=round_index,
            action="CONVERGE_SYNTHESIZE",
            weighted_consensus_score=consensus,
            constraint_coverage=constraint_coverage,
            grounded_ratio=grounded_ratio,
            inter_mentor_diversity=inter_mentor_diversity,
            open_conflicts_count=len(open_conflicts),
            rationale=stop_why,
            next_round_directive="",
        ))

    def synthesize_summary_with_llm(
        self,
        llm_provider: Any,
        packet: StudentInputPacket,
        minutes: SecretaryMinutes,
        final_segments: list[ReplySegment],
        world: SharedWorldModel | None = None,
    ) -> str:
        """Mode 2 Cloud API final synthesis: produces a concise converged action summary across all mentors."""
        if llm_provider is None or not hasattr(llm_provider, "generate") or not final_segments:
            return ""
        try:
            ctx_mem = packet.context_memory if isinstance(packet.context_memory, dict) else {}
            ledger_ctx = (world.context_ledger if world and isinstance(world.context_ledger, dict) else {}) or {}
            excl_groups = list(dict.fromkeys([
                *(ctx_mem.get("excluded_tier_groups") or []),
                *(ledger_ctx.get("excluded_tier_groups") or []),
            ]))
            excl_schools = list(dict.fromkeys([
                *((world.excluded_schools or []) if world else []),
                *(ctx_mem.get("excluded_schools") or []),
                *(m for g in excl_groups for m in TARGET_GROUP_EXPANSIONS.get(g, {}).get("members", [])),
            ]))
            active_groups = [
                g for g in dict.fromkeys([
                    *(ctx_mem.get("target_tier_groups") or []),
                    *(ledger_ctx.get("target_tier_groups") or []),
                ])
                if g and g not in set(excl_groups)
            ]
            active_schools = list(dict.fromkeys([
                *((world.active_target_schools or []) if world else []),
                *(ctx_mem.get("target_schools") or []),
                *(m for g in active_groups for m in TARGET_GROUP_EXPANSIONS.get(g, {}).get("members", [])),
            ]))
            excl_terms = list(dict.fromkeys([*excl_groups, *excl_schools]))
            neg_intents = list(packet.negated_intents or [])
            guard_bits: list[str] = []
            if excl_terms:
                guard_bits.append(f"严禁推荐已放弃院校/梯队：{'、'.join(excl_terms[:6])}。")
            if neg_intents:
                guard_bits.append(f"严禁违背学生约束：{'、'.join(neg_intents[:4])}。")
            mentor_lines = [f"- {s.speaker_name or s.speaker}：{s.text[:140]}" for s in final_segments[:8]]
            sys_prompt = (
                "你是升学多导师圆桌的总控收敛监管者（RoundtableSupervisor）。请将多位导师的建议收敛成一段 70~130 字的中文总括结论，"
                "明确优先级和第一步可执行动作。禁止编造新分数线/旧年份，禁止输出 JSON 或 Markdown 标题。"
                + "".join(guard_bits)
            )
            if minutes.llm_summary:
                minutes_brief = minutes.llm_summary[:220]
            else:
                brief_bits: list[str] = []
                if minutes.verified_constraints:
                    c_vals = list(dict.fromkeys(c.value for c in minutes.verified_constraints[:6] if c.value))
                    if c_vals:
                        brief_bits.append("已确认条件：" + "、".join(c_vals))
                open_c = minutes.open_conflicts()
                if open_c:
                    brief_bits.append("待化解分歧：" + "；".join(f"{c.mentor_a} vs {c.mentor_b}({c.dimension})" for c in open_c[:2]))
                minutes_brief = ("；".join(brief_bits) or "无")[:220]
            user_prompt = (
                f"学生问题：{(packet.effective_query or packet.raw_message)[:200]}\n"
                f"秘书纪要：{minutes_brief}\n"
                f"各导师建议：\n" + "\n".join(mentor_lines)
            )
            resp = llm_provider.generate(
                [{"role": "system", "content": sys_prompt}, {"role": "user", "content": user_prompt}],
                max_new_tokens=200,
                temperature=0.25,
                timeout_s=10.0,
            )
            year_src = packet.effective_query or packet.raw_message
            allowed_years = {int(y) for y in re.findall(r"(?<!\d)(20\d{2})(?!\d)", year_src)}
            if packet.target_year is not None:
                allowed_years.add(packet.target_year)
            txt = sanitize_internal_metadata_leak((resp.text or "").strip(), allowed_years=allowed_years)
            if len(txt) < 12:
                return ""
            active_neg_pats = [
                bad_pat for neg_label, _, bad_pat in NEGATED_PATH_PATTERNS if neg_label in neg_intents
            ]
            if any(bp.search(txt) for bp in active_neg_pats):
                return ""
            if excl_schools or excl_groups:
                violates, _ = doc_violates_exclusion(
                    txt,
                    excluded_schools=excl_schools,
                    active_target_schools=active_schools,
                    excluded_tier_groups=excl_groups,
                )
                if violates:
                    return ""
            return txt[:260]
        except Exception:
            return ""

    def arbitrate_and_synthesize(
        self,
        packet: StudentInputPacket,
        minutes: SecretaryMinutes,
        final_round_segments: list[ReplySegment],
        mentors: dict[str, Any],
        world: SharedWorldModel,
    ) -> tuple[list[ReplySegment], str, float, dict[str, Any]]:
        """Resolve any remaining open conflicts via evidence strength and synthesize final verified output."""
        # 1) Arbitrate any still-open conflicts deterministically via evidence hierarchy
        for conflict in minutes.open_conflicts():
            if conflict.dimension == "student_constraint_violation":
                claims = [("user_confirmed", conflict.stance_a), ("model_inference", conflict.stance_b)]
                winner_text, _ = resolve_conflict(claims)
                conflict.status = "resolved"
                conflict.resolved_round = minutes.round_number
                conflict.winning_basis = "user_confirmed"
                conflict.arbitration_note = f"监管者按证据层级裁决（用户确认 > 模型推断）：保留「{winner_text[:60]}」"
            else:
                # Prefer official/KB-backed stance
                pos_a = next((p for p in reversed(minutes.mentor_positions) if p.mentor_name == conflict.mentor_a), None)
                pos_b = next((p for p in reversed(minutes.mentor_positions) if p.mentor_name == conflict.mentor_b), None)
                tier_a = "official_fact" if (pos_a and any(is_grounded_doc_ref(r) for r in pos_a.evidence_refs)) else "model_inference"
                tier_b = "official_fact" if (pos_b and any(is_grounded_doc_ref(r) for r in pos_b.evidence_refs)) else "model_inference"
                winner_text, _ = resolve_conflict([(tier_a, conflict.stance_a), (tier_b, conflict.stance_b)])
                conflict.status = "resolved"
                conflict.resolved_round = minutes.round_number
                conflict.winning_basis = tier_a if winner_text == conflict.stance_a else tier_b
                conflict.arbitration_note = f"监管者条件化裁决（依据：{conflict.winning_basis}）：以有依据方案为主，并列明前置条件"

        # 2) Sanitize internal metadata leaks & FreshLLMs stale hallucinated years, filter negated-intent & excluded-school violations
        year_src = packet.effective_query or packet.raw_message
        allowed_years = {int(y) for y in re.findall(r"(?<!\d)(20\d{2})(?!\d)", year_src)}
        if packet.target_year is not None:
            allowed_years.add(packet.target_year)
        sanitized_segments: list[ReplySegment] = []
        compliant_segments: list[ReplySegment] = []
        active_neg_pats = [
            bad_pat for neg_label, _, bad_pat in NEGATED_PATH_PATTERNS if neg_label in packet.negated_intents
        ]
        ledger_ctx = world.context_ledger if isinstance(world.context_ledger, dict) else {}
        pkt_ctx = packet.context_memory if isinstance(packet.context_memory, dict) else {}
        excl_groups_arb = list(dict.fromkeys([
            *(ledger_ctx.get("excluded_tier_groups") or []),
            *(pkt_ctx.get("excluded_tier_groups") or []),
        ]))
        excl_schools_arb = list(dict.fromkeys([
            *(world.excluded_schools or []),
            *(pkt_ctx.get("excluded_schools") or []),
            *(m for g in excl_groups_arb for m in TARGET_GROUP_EXPANSIONS.get(g, {}).get("members", [])),
        ]))
        active_schools_arb = set(world.active_target_schools or []) | set(pkt_ctx.get("target_schools") or [])
        target_groups_arb = list(dict.fromkeys([
            *(ledger_ctx.get("target_tier_groups") or []),
            *(pkt_ctx.get("target_tier_groups") or []),
        ]))
        bg_school_arb = str(ledger_ctx.get("background_school") or pkt_ctx.get("background_school") or "").strip()
        allowed_schools_arb = (
            active_schools_arb
            | ({bg_school_arb} if bg_school_arb else set())
            | set(extract_clean_school_names(packet.raw_message))
            | set(extract_clean_school_names(packet.effective_query or ""))
        )
        unusable_leak_re = re.compile(
            r"【学生真实档案】|【跨轮团队记忆视图】|【上轮圆桌纪要|【角色领地"
            r"|你刚才的回答存在以下硬伤|请严格坚守【|禁止重复刚才的错误|直接用自然口语化中文回复"
            r"|模拟考试题|单选题|多选题|参考答案[:：]"
        )
        backup_cue_re = re.compile(r"保底|兜底|备选|调剂|退一步|平替|同档|对比|参照|梯度")
        excl_rec_terms = [t for t in dict.fromkeys([*excl_groups_arb, *excl_schools_arb]) if t and t not in active_schools_arb]
        if excl_rec_terms:
            joined_excl = "|".join(re.escape(t) for t in sorted(excl_rec_terms, key=len, reverse=True)[:16])
            active_neg_pats.append(
                re.compile(rf"(?:建议|推荐|优先|大胆冲|直接冲|冲刺|可以冲|可以考|可以报|报考|首选)[^，。！？；;\n]{{0,12}}(?:{joined_excl})")
            )
        for seg in final_round_segments:
            cleaned_txt = sanitize_internal_metadata_leak(seg.text, allowed_years=allowed_years)
            if cleaned_txt:
                seg = seg.model_copy(update={"text": cleaned_txt})
            # Drop unusable local-model garbage (prompt instruction leaks, exam-paper hallucinations,
            # or pure off-target school drift such as talking solely about 清华大学 when asked about 南京大学).
            if unusable_leak_re.search(seg.text):
                kept_clean_sents = [
                    s.strip()
                    for s in re.split(r"(?<=[。！？!?；;\n])", seg.text)
                    if s.strip() and not unusable_leak_re.search(s)
                ]
                if not kept_clean_sents or len("".join(kept_clean_sents)) < 16:
                    continue
                seg = seg.model_copy(update={"text": "".join(kept_clean_sents)})
            if active_schools_arb and not target_groups_arb:
                seg_schools = set(extract_clean_school_names(seg.text))
                if (
                    seg_schools
                    and not (seg_schools & active_schools_arb)
                    and bool(seg_schools - allowed_schools_arb)
                    and not backup_cue_re.search(seg.text)
                ):
                    continue
            sanitized_segments.append(seg)
            violates = any(bad_pat.search(seg.text) for bad_pat in active_neg_pats)
            if not violates:
                compliant_segments.append(seg)
            elif active_neg_pats:
                # Attempt sentence-level repair first so valid sentences from this mentor are preserved
                # instead of silently dropping the mentor when only 1 sentence violated an exclusion.
                kept_sents = [
                    s.strip()
                    for s in re.split(r"(?<=[。！？!?；;])", seg.text)
                    if s.strip() and not any(bp.search(s) for bp in active_neg_pats)
                ]
                if kept_sents:
                    compliant_segments.append(seg.model_copy(update={"text": "".join(kept_sents)}))
        if compliant_segments:
            chosen = compliant_segments
        elif sanitized_segments and active_neg_pats:
            repaired: list[ReplySegment] = []
            for seg in sanitized_segments:
                kept_sents = [
                    s.strip()
                    for s in re.split(r"(?<=[。！？!?；;])", seg.text)
                    if s.strip() and not any(bp.search(s) for bp in active_neg_pats)
                ]
                if kept_sents:
                    repaired.append(seg.model_copy(update={"text": "".join(kept_sents)}))
            if repaired:
                chosen = repaired
            else:
                base_seg = sanitized_segments[0]
                constraint_bits = [*packet.negated_intents, *(f"排除{e}" for e in excl_rec_terms[:3])]
                neg_desc = "、".join(constraint_bits) or "已排除项"
                chosen = [
                    base_seg.model_copy(
                        update={
                            "text": f"已严格尊重你的约束（{neg_desc}），已过滤不适用路径或院校；建议继续聚焦你确认的目标方向细化备考与择校节奏。",
                            "verify_note": "negated_intent_enforced",
                        }
                    )
                ]
        else:
            chosen = list(sanitized_segments)

        # Estornell (NeurIPS 2024) Quality- & Diversity-Pruning:
        # Always preserve verified [KB_*] fact segments; prune near-identical duplicate peer advice (Jaccard >= 0.78)
        deduped: list[ReplySegment] = []
        for seg in chosen:
            is_kb_verified = seg.verdict == "verified" and any(
                is_grounded_doc_ref(r) for r in seg.evidence_refs
            )
            if any(seg.text == ex.text for ex in deduped):
                continue
            if not is_kb_verified and any(
                (ex.speaker != seg.speaker and _jaccard_tokens(seg.text, ex.text) >= 0.78)
                for ex in deduped
            ):
                continue
            deduped.append(seg)

        # 3) Run post-generation consistency check & enforcement
        report = enforce(deduped, check_turn(deduped, mentors, packet.topic, world))
        if report.issues:
            world.consistency_log = [*world.consistency_log, {"round": world.turn_count, **report.summary()}][-40:]

        # 3.5) Coalesce same-mentor segments into 1 cohesive speech & enforce progressive tone arc (friendly -> serious)
        deduped = _polish_roundtable_segments_progressive(deduped, packet)

        # 4) Compose final unified reply grouped cleanly by mentor (preserving empathy lead when distressed)
        lines: list[str] = []
        if packet.student_distress.empathy_needed and deduped:
            combined_text = " ".join(s.text for s in deduped)
            if not re.search(r"理解你|不用太焦虑|别太紧张|焦虑很正常|压力大|一步步来|稳住", combined_text):
                lines.append("理解你现在的压力与顾虑，我们先把关键条件理清，再按最小可执行步骤推进。")
        grouped_order: list[str] = []
        grouped_texts: dict[str, list[str]] = {}
        for seg in deduped:
            label = seg.speaker_name or seg.speaker or ""
            if label not in grouped_texts:
                grouped_order.append(label)
                grouped_texts[label] = []
            grouped_texts[label].append(seg.text)
        for label in grouped_order:
            body = join_segments_preserving_paragraphs(grouped_texts[label])
            lines.append(f"{label}：{body}" if label else body)
        if minutes.annual_refresh_warnings:
            lines.append(f"【秘书核验提醒】{minutes.annual_refresh_warnings[0]}")
        final_reply = "\n\n".join(lines).strip()
        final_conf = round(
            sum(s.confidence for s in deduped) / len(deduped) if deduped else 0.0,
            4,
        )
        return deduped, final_reply, final_conf, report.summary()


# ---------------------------------------------------------------------------
# Role 4: MultiAgentDiscussionLoop (多智能体循环讨论协调器)
# ---------------------------------------------------------------------------


class MultiAgentDiscussionLoop:
    """Orchestrates StudentInputHub -> RoundtableSupervisor <-> (Multi-Mentor Loop <-> AdminSecretary)."""

    @staticmethod
    def _build_early_exit_result(
        *,
        world: SharedWorldModel,
        packet: StudentInputPacket,
        utterance_id: str,
        reply: str,
        stop_reason: str,
        verify_note: str,
        t0: float,
    ) -> RoundtableLoopResult:
        """Cohesive factory for boundary/scope early-exit results with consistent secretary logging."""
        seg = ReplySegment(
            text=reply,
            verdict="unverified",
            confidence=0.0,
            evidence_refs=[utterance_id],
            verify_note=verify_note,
        )
        sec = AdminSecretary(world.session_id)
        sec.initialize_from_student(packet, world, {}, {})
        sec.commit_to_world(world)
        return RoundtableLoopResult(
            session_id=world.session_id,
            utterance_id=utterance_id,
            rounds_executed=0,
            stop_reason=stop_reason,
            final_reply=reply,
            final_confidence=0.0,
            segments=[seg],
            student_input=packet,
            secretary_minutes=sec.minutes,
            emotion_summary=sec.minutes.emotion_ledger,
            emotion_4d=packet.emotion_4d,
            empathy_gate=packet.empathy_gate,
            query_decomposition=packet.query_decomposition,
            context_memory=packet.context_memory,
            latency_ms=round((time.monotonic() - t0) * 1000, 2),
        )

    @staticmethod
    def _hydrate_prefetched_evidence(
        world: SharedWorldModel,
        evidence: dict[str, EvidenceItem],
        default_topic: str | None,
    ) -> None:
        """Merge pre-fetched bootstrap evidence into the active roundtable evidence pool (respecting exclusions)."""
        ledger = world.context_ledger if isinstance(world.context_ledger, dict) else {}
        excl_groups = [str(g) for g in (ledger.get("excluded_tier_groups") or []) if g]
        excl_schools = list(dict.fromkeys([
            *(world.excluded_schools or []),
            *(m for g in excl_groups for m in TARGET_GROUP_EXPANSIONS.get(g, {}).get("members", [])),
        ]))
        excl_set = set(excl_schools)
        active_groups = [
            str(g) for g in (ledger.get("target_tier_groups") or []) if g and str(g) not in set(excl_groups)
        ]
        active_schools = list(dict.fromkeys([
            *[s for s in (world.active_target_schools or []) if s and s not in excl_set],
            *[
                m for g in active_groups
                for m in TARGET_GROUP_EXPANSIONS.get(g, {}).get("members", [])
                if m not in excl_set
            ],
        ]))
        for idx_pf, pf in enumerate(list(getattr(world, "prefetched_evidence", None) or []), start=1):
            if not isinstance(pf, dict):
                continue
            raw_id = str(pf.get("evidence_id") or "").strip()
            # Namespace bootstrap prefetched IDs so they NEVER collide with live Turn-1 WEB_1..WEB_6 IDs
            if not raw_id or re.fullmatch(r"WEB_\d+", raw_id):
                ev_id = f"WEB_PREFETCH_{idx_pf}"
            else:
                ev_id = raw_id
            snippet = str(pf.get("mentor_response") or pf.get("snippet") or "").strip()
            if not snippet or ev_id in evidence:
                continue
            if excl_schools or excl_groups:
                violates, _ = doc_violates_exclusion(
                    snippet,
                    excluded_schools=excl_schools,
                    active_target_schools=active_schools,
                    excluded_tier_groups=excl_groups,
                )
                if violates:
                    continue
            evidence[ev_id] = EvidenceItem(
                evidence_id=ev_id,
                source=str(pf.get("source") or "新建项目预抓取资料"),
                lang="zh",
                admissions_stage=str(pf.get("admissions_stage") or default_topic or "general"),
                relevance_sim=float(pf.get("relevance_sim") or 0.9),
                student_context=str(pf.get("student_context") or ""),
                mentor_response=snippet,
                source_url=str(pf.get("source_url") or ""),
                policy_year=pf.get("policy_year"),
            )

    def __init__(
        self,
        *,
        emotion_evaluator: EmotionEvaluator | None = None,
        consensus_threshold: float = 0.75,
        butler_host: ButlerHostAgent | None = None,
    ):
        self.emotion = emotion_evaluator or EmotionEvaluator()
        self.student_hub = StudentInputHub(self.emotion)
        self.supervisor = RoundtableSupervisor(consensus_threshold=consensus_threshold)
        self.followup_bot = FollowUpSuggestionBot()
        self.weight_evaluator = ResponseWeightEvaluator()
        self.butler_host = butler_host or ButlerHostAgent()

    def run(
        self,
        *,
        message: str,
        world: SharedWorldModel,
        utterance_id: str,
        personas,
        scheduler,
        classify_fn: Callable[[str, SharedWorldModel], tuple[str | None, str]],
        confirmed_fn: Callable[[str], dict[str, Any]],
        retrieve_fn: Callable[[str, str], list[EvidenceItem]],
        facts_map: dict[str, dict[str, Any]],
        generate_mentor_fn: Callable[..., tuple[Any, list[ReplySegment]] | None],
        generate_batch_fn: Callable[[list[dict[str, Any]]], list[tuple[Any, list[ReplySegment]] | None]] | None = None,
        emit: Callable[[str, dict[str, Any]], None] = lambda *_: None,
        stopped: Callable[[], bool] = lambda: False,
        budget_ok: Callable[[], bool] = lambda: True,
        preferred_mentor: str | None = None,
        max_rounds: int | None = None,
        strict_rounds: bool = False,
        max_panel: int | None = None,
        scheduler_mode: str = "dynamic",
        is_interrupt: bool = False,
        emotion_judge_factory: Callable[[Any], Any] | None = None,
        web_search_fn: Callable[..., tuple[list[EvidenceItem], dict[str, Any]]] | None = None,
        student_personas: list[dict[str, Any]] | None = None,
        supervisor_llm_provider: Any = None,
        summary_llm_provider: Any = None,
        search_llm_provider: Any = None,
        followup_llm_provider: Any = None,
    ) -> RoundtableLoopResult:
        t0 = time.monotonic()
        unbounded_rounds = max_rounds is None or int(max_rounds) <= 0
        eff_max_rounds: int | None = None if unbounded_rounds else int(max_rounds)

        # === Step 1: Role 1 (StudentInputHub) ===
        packet = self.student_hub.ingest(
            message,
            world,
            utterance_id,
            personas=personas,
            classify_fn=classify_fn,
            confirmed_fn=confirmed_fn,
            is_interrupt=is_interrupt,
        )
        emit("student_input_hub", packet.model_dump())
        if packet.emotion_4d:
            emit("emotion_4d", packet.emotion_4d)
        if packet.empathy_gate:
            emit("empathy_gate", packet.empathy_gate)
        if packet.query_decomposition:
            emit("query_decomposition", packet.query_decomposition)
        if packet.context_memory:
            emit("context_memory", packet.context_memory)

        # Handle boundary / non-domestic / missing-slot fast exits cleanly
        if packet.topic == "integrity":
            return self._build_early_exit_result(
                world=world,
                packet=packet,
                utterance_id=utterance_id,
                reply="请独立完成考试和申请材料。我可以帮你规划合规的备考与申请步骤。",
                stop_reason="integrity_boundary",
                verify_note="学术诚信边界引导，未给出个性化结论",
                t0=t0,
            )

        if packet.topic == "foreign":
            return self._build_early_exit_result(
                world=world,
                packet=packet,
                utterance_id=utterance_id,
                reply="当前服务覆盖国内升学。你想了解国内考研、推免还是博士申请？",
                stop_reason="foreign_boundary",
                verify_note="服务范围边界引导，未给出个性化结论",
                t0=t0,
            )

        # === Step 1a: Butler Host (主持人 = 管家) Input Security Guard (Prompt Injection / Memory Poisoning / Privacy) ===
        pre_sec = self.butler_host.security_guard.inspect_input(packet.raw_message, actor_id="student")
        emit("butler_security_audit", pre_sec.model_dump())
        if not pre_sec.allowed:
            if hasattr(world, "security_events") and pre_sec.events:
                world.security_events = [
                    *list(getattr(world, "security_events", None) or []),
                    *(e.model_dump() for e in pre_sec.events),
                ][-50:]
            early_sec = self._build_early_exit_result(
                world=world,
                packet=packet,
                utterance_id=utterance_id,
                reply=pre_sec.refusal_message or "为保障系统安全与角色边界，无法执行该越权或注入指令。",
                stop_reason="butler_security_blocked",
                verify_note="管家安全防线拦截提示注入/角色覆盖/记忆投毒/隐私提取请求",
                t0=t0,
            )
            early_sec.butler_telemetry = {
                "host_id": self.butler_host.host_persona.host_id,
                "domain_pack_id": self.butler_host.domain_pack.domain_id,
                "security": pre_sec.model_dump(),
            }
            return early_sec

        roles = personas.route(packet.topic, preferred_mentor, world.mentor_ids) if packet.topic else []
        if not roles:
            return self._build_early_exit_result(
                world=world,
                packet=packet,
                utterance_id=utterance_id,
                reply="请说明想讨论的国内升学环节，例如考研择校、推免或博士申请。",
                stop_reason="clarify_scope",
                verify_note="议题澄清引导，未给出个性化结论",
                t0=t0,
            )

        # === Step 1b: v1.22.3 Proactive Clarification-First Gate (BEFORE blind WebSearch & generic essays!) ===
        clar_eval = assess_proactive_clarification(
            raw_message=packet.raw_message,
            world=world,
            query_decomposition=packet.query_decomposition,
            confirmed_slot_updates=packet.confirmed_slot_updates,
        )
        emit("clarification_gate", clar_eval.model_dump())
        if clar_eval.needs_clarification:
            world.clarification_pending = True
            world.pending_goal_query = packet.raw_message[:300]
            if packet.topic and packet.topic not in {"foreign", "integrity"}:
                world.last_on_task_query = packet.raw_message[:200]
            lead_role = roles[0]
            clar_seg = ReplySegment(
                speaker=lead_role.role_id,
                speaker_name=lead_role.cn_name,
                text=clar_eval.clarification_message,
                verdict="unverified",
                confidence=0.0,
                evidence_refs=[utterance_id],
                verify_note="关键背景与目标信息缺失，第一时间主动追问确认后再检索规划",
            )
            sec = AdminSecretary(world.session_id)
            sec.initialize_from_student(packet, world, {}, {})
            for slot in clar_eval.missing_slots:
                oq = f"待确认{slot.title}：{slot.question}"
                if oq not in sec.minutes.open_questions:
                    sec.minutes.open_questions.append(oq)
            sec.commit_to_world(world)
            world.history_summaries = [
                *world.history_summaries,
                {"user": packet.raw_message[:120], "assistant": clar_eval.clarification_message[:160]},
            ][-12:]
            followup_payload = {
                "bot": "FollowUpSuggestionBot",
                "hidden_from_client": True,
                "context_summary": (
                    f"主动澄清模式：识别缺失 {len(clar_eval.missing_slots)} 项关键信息（"
                    + "、".join(s.title for s in clar_eval.missing_slots)
                    + "），提供一键快捷补充模板。"
                ),
                "angles": ["clarification_quick_reply"] * len(clar_eval.quick_reply_templates),
                "suggestions": list(clar_eval.quick_reply_templates),
            }
            emit("followup_suggestions", followup_payload)
            early_widget_dicts = [w.model_dump() for w in clar_eval.widgets]
            if early_widget_dicts:
                emit(
                    "clarification_widgets",
                    {
                        "reason": clar_eval.reason,
                        "widgets": early_widget_dicts,
                    },
                )
            all_mentor_pool_early = (
                personas.list_all_mentors()
                if hasattr(personas, "list_all_mentors")
                else list(roles)
            )
            early_recs = recommend_mentors_for_dialogue(
                packet.raw_message,
                available_mentors=all_mentor_pool_early,
                seated_mentor_ids=list(world.mentor_ids or []),
                emotion_4d=packet.emotion_4d,
                query_decomposition=packet.query_decomposition,
                context_memory=packet.context_memory,
                top_k=3,
            )
            if early_recs.get("recommended_mentors"):
                emit("mentor_recommendations", early_recs)
            return RoundtableLoopResult(
                session_id=world.session_id,
                utterance_id=utterance_id,
                rounds_executed=0,
                stop_reason="proactive_clarification_needed",
                final_reply=clar_eval.clarification_message,
                final_confidence=0.0,
                segments=[clar_seg],
                student_input=packet,
                secretary_minutes=sec.minutes,
                panel_roles=[lead_role.role_id],
                emotion_summary=sec.minutes.emotion_ledger,
                emotion_4d=packet.emotion_4d,
                query_decomposition=packet.query_decomposition,
                web_search={
                    "enabled": True,
                    "triggered": False,
                    "reason": "proactive_clarification_first",
                    "queries": [],
                    "sources": [],
                },
                followup_suggestions=list(clar_eval.quick_reply_templates),
                followup_meta=followup_payload,
                clarification_widgets=early_widget_dicts,
                mentor_recommendations=early_recs,
                latency_ms=round((time.monotonic() - t0) * 1000, 2),
            )

        # === Step 2: Role 2 (RoundtableSupervisor) + Butler Host (POMDP Plan / Action Scheduler / Dynamic Topology) ===
        panel, sched_decision = self.supervisor.plan_panel(
            packet, roles, world, scheduler, scheduler_mode=scheduler_mode, max_panel=max_panel
        )
        decomp_subq = len((packet.query_decomposition or {}).get("sub_questions") or []) if isinstance(packet.query_decomposition, dict) else 0
        q_complexity = min(1.0, 0.35 + 0.18 * decomp_subq + (0.15 if len(panel) >= 3 else 0.0))
        butler_pre = self.butler_host.pre_turn_process(
            raw_message=packet.raw_message,
            world=world,
            mentors=panel,
            topic=packet.topic,
            utterance_id=utterance_id,
            round_index=1,
            scheduler_mode=scheduler_mode,
            open_conflicts_count=0,
            query_complexity=q_complexity,
            token_budget_pressure=0.2,
            student_distress_level=float(getattr(packet.student_distress, "intensity", 0.0) or 0.0),
            remaining_turns=int(eff_max_rounds) if eff_max_rounds else 4,
            has_simulated_student=bool(student_personas),
            last_speaker_role="student",
        )
        sched_decision["butler_action_selection"] = butler_pre.action_decision.model_dump()
        emit("butler_host_plan", butler_pre.action_decision.model_dump())
        emit("comm_topology_update", butler_pre.topology.model_dump())
        emit("butler_memory_sync", {"summary": butler_pre.memory_summary, "events": butler_pre.memory_sync_events})
        emit(
            "supervisor_plan",
            {
                "panel": [{"role_id": r.role_id, "name": r.cn_name} for r in panel],
                "scheduler": sched_decision,
                "butler_host_id": butler_pre.host_id,
                "topology_mode": butler_pre.topology.topology_mode,
                "max_rounds": max_rounds,
                "strict_rounds": strict_rounds,
                "student_personas": list(student_personas or []),
            },
        )

        # === Step 2b: Context-Aware Dynamic Mentor Recommendations (unseated specialists matching current dialogue) ===
        all_mentor_pool = (
            personas.list_all_mentors()
            if hasattr(personas, "list_all_mentors")
            else list(roles)
        )
        mentor_recommendations = recommend_mentors_for_dialogue(
            packet.effective_query or packet.raw_message,
            available_mentors=all_mentor_pool,
            seated_mentor_ids=[r.role_id for r in panel],
            emotion_4d=packet.emotion_4d,
            query_decomposition=packet.query_decomposition,
            context_memory=packet.context_memory,
            top_k=3,
        )
        if mentor_recommendations.get("recommended_mentors"):
            emit("mentor_recommendations", mentor_recommendations)

        # === Step 3: Per-mentor emotion appraisal + student de-escalation guidance (Fixes Bug E6!) ===
        emotion_guidance: dict[str, str] = {}
        emotion_strategies: dict[str, Any] = {}
        mentor_stages: dict[str, str] = {}
        mentor_emotions_snapshot: dict[str, MentorEmotionState] = {}

        for role in panel:
            prev = world.mentor_emotions.get(role.role_id) or MentorEmotionState(baseline=role.emotional_baseline)
            decayed = decay_toward_baseline(prev, world.turn_count)
            judge = emotion_judge_factory(role) if emotion_judge_factory else None
            ev = self.emotion.evaluate(
                packet.raw_message,
                role,
                decayed,
                world.turn_count,
                history=world.history_summaries,
                judge=judge,
                initial_context=world.scenario.initial_context if world.scenario else "",
            )
            before_v = decayed.value
            rec_target = decayed.effective_baseline
            updated = self.emotion.apply(decayed, ev, world.turn_count, persona=role)
            world.mentor_emotions[role.role_id] = updated
            mentor_emotions_snapshot[role.role_id] = updated
            world.emotion_trace = [
                *world.emotion_trace,
                {
                    "turn": world.turn_count,
                    "role_id": role.role_id,
                    "baseline": updated.baseline,
                    "recovery_target": rec_target,
                    "before": before_v,
                    "after": updated.value,
                    "kind": ev.kind,
                    "category": ev.category,
                    "engine": ev.engine,
                    "mood": round(updated.mood_offset, 3),
                },
            ][-60:]

            strat = strategy_for(role, updated, world.turn_count)
            emotion_strategies[role.role_id] = strat
            mentor_stages[role.role_id] = strat.stage
            base_guide = render_guidance(role, updated, world.turn_count)
            deesc = render_deescalation_guidance(
                world.student_emotion, role, distress=packet.student_distress
            )
            emotion_guidance[role.role_id] = f"{base_guide} {deesc}".strip() if deesc else base_guide

        # Retrieve scoped evidence & official facts once for the roundtable
        facts = {
            key: fact
            for key, fact in facts_map.items()
            if fact["topic"] == packet.topic
            and fact["code"]
            and re.search(r"(?<![0-9])" + re.escape(fact["code"]) + r"(?![0-9])", packet.effective_query)
            and not (set(re.findall(r"20\d{2}", packet.effective_query)) - {str(fact["year"])})
        }
        evidence: dict[str, EvidenceItem] = {}
        for ref, fact in facts.items():
            evidence[ref] = EvidenceItem(
                evidence_id=ref,
                source="研招网官方材料",
                lang="zh",
                admissions_stage=packet.topic or "general",
                relevance_sim=1.0,
                student_context="",
                mentor_response=fact["text"],
                source_url=fact["url"],
                policy_year=fact["year"],
            )
        for role in panel:
            try:
                for doc in retrieve_fn(packet.effective_query, role.role_id):
                    if doc.kb_scope == "public_admissions" or doc.mentor_persona_id == role.role_id:
                        evidence[doc.evidence_id] = doc
            except (RuntimeError, ValueError, OSError, TimeoutError):
                continue

        self._hydrate_prefetched_evidence(world, evidence, packet.topic)

        # === Step 3a: Live WebSearchAgent (Codex-style context keyword extraction & real-time web enrichment) ===
        web_search_summary: dict[str, Any] = {"enabled": False, "triggered": False, "queries": [], "sources": []}
        if web_search_fn is not None and not stopped():
            try:
                ws_kwargs: dict[str, Any] = {
                    "message": packet.effective_query or packet.raw_message,
                    "profile": world.profile,
                    "world": world,
                    "local_evidence": evidence,
                    "emit": emit,
                    "stopped": stopped,
                }
                if search_llm_provider is not None:
                    sig = inspect.signature(web_search_fn)
                    if "llm_provider" in sig.parameters or any(
                        p.kind == inspect.Parameter.VAR_KEYWORD for p in sig.parameters.values()
                    ):
                        ws_kwargs["llm_provider"] = search_llm_provider
                web_items, web_search_summary = web_search_fn(**ws_kwargs)
                for w_doc in web_items:
                    evidence[w_doc.evidence_id] = w_doc
            except Exception as exc:
                web_search_summary = {"enabled": True, "triggered": True, "error": type(exc).__name__, "queries": [], "sources": []}
                emit("web_search_done", {"bot": "WebSearchAgent", "total_sources": 0, "error": type(exc).__name__, "queries": [], "sources": []})

        # === Step 3b: v1.20+v1.21 Pre-Generation Defense, Entity/Precondition Purge, Cross-Encoder Rerank & Abstention ===
        raw_evidence_count = len(evidence)
        evidence, quarantined_injections = sanitize_retrieved_evidence(evidence)
        evidence, temporal_resolutions = resolve_evidence_conflicts(evidence, target_year=packet.target_year)
        ledger_ctx = world.context_ledger if isinstance(world.context_ledger, dict) else {}
        pkt_ctx = packet.context_memory if isinstance(packet.context_memory, dict) else {}
        eff_excl_groups = list(
            dict.fromkeys(
                [
                    *(ledger_ctx.get("excluded_tier_groups") or []),
                    *(pkt_ctx.get("excluded_tier_groups") or []),
                    *(
                        (packet.query_decomposition.get("negated_tier_groups") or [])
                        if packet.query_decomposition
                        else []
                    ),
                ]
            )
        )
        eff_excl_schools = list(
            dict.fromkeys(
                [
                    *(world.excluded_schools or []),
                    *(
                        (packet.query_decomposition.get("negated_schools") or [])
                        if packet.query_decomposition
                        else []
                    ),
                    *(
                        m
                        for g in eff_excl_groups
                        for m in TARGET_GROUP_EXPANSIONS.get(g, {}).get("members", [])
                    ),
                ]
            )
        )
        eff_excl_set = set(eff_excl_schools)
        raw_active_schools = list(
            world.active_target_schools
            or (packet.query_decomposition.get("active_target_schools") if packet.query_decomposition else [])
            or []
        )
        active_tier_groups = [
            g
            for g in dict.fromkeys(
                [
                    *(ledger_ctx.get("target_tier_groups") or []),
                    *(pkt_ctx.get("target_tier_groups") or []),
                ]
            )
            if g and g not in set(eff_excl_groups)
        ]
        expanded_active_schools = list(dict.fromkeys([
            *[s for s in raw_active_schools if s and s not in eff_excl_set],
            *[
                m
                for g in active_tier_groups
                for m in TARGET_GROUP_EXPANSIONS.get(g, {}).get("members", [])
                if m not in eff_excl_set
            ],
        ]))
        evidence, alignment_diag = filter_entity_and_precondition_mismatches(
            packet.effective_query,
            evidence,
            profile=world.profile,
            active_target_schools=expanded_active_schools,
            excluded_schools=eff_excl_schools or None,
            excluded_tier_groups=eff_excl_groups or None,
        )
        evidence, rerank_diag = rerank_and_filter_evidence(packet.effective_query, evidence)
        dropped_distractors = (
            len(alignment_diag.get("dropped_excluded_school") or [])
            + len(alignment_diag["dropped_cross_school"])
            + len(alignment_diag["dropped_precondition_mismatch"])
            + len(rerank_diag["dropped_low_relevance"])
        )
        sufficiency = assess_context_sufficiency(
            packet.effective_query,
            evidence,
            target_year=packet.target_year,
            raw_retrieved_count=raw_evidence_count,
            dropped_distractors_count=dropped_distractors,
            active_target_schools=expanded_active_schools,
        )
        emit(
            "evidence_guard",
            {
                "quarantined_injections": quarantined_injections,
                "temporal_conflicts_resolved": temporal_resolutions,
                "entity_and_precondition_guard": alignment_diag,
                "cross_encoder_rerank": rerank_diag,
                "context_sufficiency": sufficiency,
            },
        )

        # === Step 4: Initialize Role 3 (AdminSecretary) ===
        secretary = AdminSecretary(world.session_id)
        secretary.initialize_from_student(packet, world, facts, evidence)
        for q_item in quarantined_injections:
            secretary.minutes.memory_links.append(
                {"from": "StruQGuard", "rel": "quarantined_injection", "to": q_item["doc_id"]}
            )
        for res_item in temporal_resolutions:
            secretary.minutes.memory_links.append(
                {"from": res_item["winner_id"], "rel": "supersedes_doc", "to": res_item["superseded_id"]}
            )
        for drop_item in alignment_diag["dropped_cross_school"]:
            secretary.minutes.memory_links.append(
                {"from": "EntityAlignGuard", "rel": "dropped_cross_school", "to": drop_item["doc_id"]}
            )
        for pre_item in alignment_diag["dropped_precondition_mismatch"]:
            secretary.minutes.memory_links.append(
                {"from": "PreconditionGuard", "rel": "dropped_precondition", "to": pre_item["doc_id"]}
            )
        emit("secretary_init", secretary.minutes.model_dump())

        # Sufficient Context (ICLR 2025) Guided Selective Abstention when school-specific numbers are absent
        if not sufficiency["sufficient"]:
            abstain_txt = sufficiency["abstention_notice"]
            abstain_seg = ReplySegment(
                speaker="RoundtableSupervisor",
                speaker_name="圆桌协调官",
                text=abstain_txt,
                verdict="unverified",
                confidence=0.0,
                evidence_refs=[utterance_id],
                verify_note="检索证据不足（Sufficient Context 门控）：未包含具体院校或届别数值，已主动拒答并提示官网核验",
            )
            secretary.commit_to_world(world)
            if packet.topic not in {None, "foreign", "integrity"} and packet.effective_query:
                world.last_on_task_query = packet.effective_query[-600:]
            world.history_summaries = [
                *world.history_summaries,
                {"user": packet.raw_message[:140], "assistant": abstain_txt[:220]},
            ][-12:]
            return RoundtableLoopResult(
                session_id=world.session_id,
                utterance_id=utterance_id,
                rounds_executed=0,
                stop_reason="insufficient_context_abstained",
                final_reply=abstain_txt,
                final_confidence=0.0,
                segments=[abstain_seg],
                student_input=packet,
                secretary_minutes=secretary.minutes,
                supervisor_trace=[],
                panel_roles=[r.role_id for r in panel],
                emotion_summary=secretary.minutes.emotion_ledger,
                emotion_4d=packet.emotion_4d,
                empathy_gate=packet.empathy_gate,
                query_decomposition=packet.query_decomposition,
                context_memory=packet.context_memory,
                web_search=web_search_summary,
                mentor_recommendations=mentor_recommendations,
                consistency={"passed": True, "checked_segments": 1, "blocked": 0, "issues": []},
                latency_ms=round((time.monotonic() - t0) * 1000, 2),
            )

        # === Step 5: Unbounded / Convergence-Driven Multi-Agent Loop Discussion (v3.3.0) ===
        supervisor_trace: list[SupervisorDecision] = []
        last_round_segments: list[ReplySegment] = []
        all_response_budgets: list[dict[str, Any]] = []
        round_directive = ""
        rounds_executed = 0
        stop_reason = "roundtable_loop_converged"
        prev_round_text = ""
        prev_conflict_sig: tuple[str, ...] = ()
        stalled_conflict_rounds = 0

        ctx_mem = packet.context_memory if isinstance(packet.context_memory, dict) else {}
        tier_gap_info = assess_tier_gap(
            str(ctx_mem.get("background_school") or ""),
            str(ctx_mem.get("school_tier") or ""),
            [str(s) for s in (ctx_mem.get("target_schools") or []) if s],
            [str(g) for g in (ctx_mem.get("target_tier_groups") or []) if g],
            packet.effective_query or packet.raw_message,
        )
        tier_gap_level = max(0, int(tier_gap_info.get("tier_gap") or 0))
        empathy_score_cur = float((packet.empathy_gate or {}).get("empathy_score") or 0.0)
        empathy_triggered_cur = bool((packet.empathy_gate or {}).get("empathy_triggered"))

        round_idx = 0
        while True:
            round_idx += 1
            if eff_max_rounds is not None and round_idx > eff_max_rounds:
                break
            if stopped() or not budget_ok():
                stop_reason = "budget_or_cancelled"
                break
            rounds_executed = round_idx
            round_segments: list[ReplySegment] = []
            minutes_brief = secretary.render_compact_brief() if round_idx >= 2 else ""

            emit(
                "discussion_round_start",
                {
                    "round": round_idx,
                    "unbounded_rounds": unbounded_rounds,
                    "max_rounds": eff_max_rounds,
                    "panel": [r.role_id for r in panel],
                    "directive": round_directive,
                    "minutes_version": secretary.minutes.version,
                },
            )

            used_primary_docs: set[str] = set()
            role_requests: list[dict[str, Any]] = []
            open_conflicts_now = len(secretary.minutes.open_conflicts())
            # Dynamically re-optimize communication topology when entering subsequent rounds or conflicts arise
            active_topology = (
                butler_pre.topology
                if round_idx == 1 and open_conflicts_now == 0
                else self.butler_host.topology_optimizer.optimize(
                    host_id=self.butler_host.host_persona.host_id,
                    student_id="student",
                    mentors=[self.butler_host._mentor_to_dict(r) for r in panel],
                    topic=str(packet.topic or ""),
                    round_index=round_idx,
                    open_conflicts_count=open_conflicts_now,
                    query_complexity=q_complexity,
                    token_budget_pressure=min(0.9, 0.15 * round_idx),
                )
            )
            if round_idx > 1:
                emit("comm_topology_update", active_topology.model_dump())
            for p_idx, role in enumerate(panel):
                scoped_docs = {
                    k: v for k, v in evidence.items()
                    if v.kb_scope == "public_admissions" or v.mentor_persona_id == role.role_id
                }
                budget_plan = self.weight_evaluator.evaluate(
                    role_id=role.role_id,
                    query=packet.effective_query or packet.raw_message,
                    topic=packet.topic,
                    round_index=round_idx,
                    panel_index=p_idx,
                    evidence_count=len(scoped_docs),
                    facts_count=len(facts),
                    open_conflicts_count=open_conflicts_now,
                    query_decomposition=packet.query_decomposition,
                    context_memory=packet.context_memory,
                    tier_gap_level=tier_gap_level,
                    empathy_score=empathy_score_cur,
                    empathy_triggered=empathy_triggered_cur,
                    history_turns_available=len(world.history_summaries or []),
                )
                budget_dict = budget_plan.model_dump()
                all_response_budgets.append(budget_dict)
                emit("response_weight_budget", budget_dict)

                routed_docs = route_docs_for_mentor(
                    role,
                    scoped_docs,
                    query=packet.effective_query,
                    used_primary_ids=used_primary_docs,
                    max_docs=budget_plan.max_evidence_docs,
                    snippet_chars=budget_plan.evidence_snippet_chars,
                )
                role_requests.append(
                    {
                        "role": role,
                        "topic": packet.topic,
                        "query": packet.effective_query,
                        "facts": facts,
                        "evidence": evidence,
                        "routed_docs": routed_docs,
                        "specialist_angle": specialist_angle_for_mentor(role),
                        "emotion_guidance": emotion_guidance.get(role.role_id, ""),
                        "emotion_strategy": emotion_strategies.get(role.role_id),
                        "emotion_4d": packet.emotion_4d,
                        "empathy_gate": packet.empathy_gate,
                        "response_budget": budget_dict,
                        "panel_role_names": [r.cn_name for r in panel],
                        "query_decomposition": packet.query_decomposition,
                        "context_memory": packet.context_memory,
                        "persona_runtime": packet.persona_runtime,
                        "round_index": round_idx,
                        "panel_index": p_idx,
                        "panel_size": len(panel),
                        "negated_intents": list(packet.negated_intents),
                        "secretary_brief": minutes_brief,
                        "supervisor_directive": round_directive,
                        "student_personas": list(student_personas or []),
                        "topology_mode": active_topology.topology_mode,
                        "topology_allowed_peers": list(active_topology.selective_share_views.get(role.role_id, [])),
                    }
                )

            if generate_batch_fn is not None and len(role_requests) > 1 and not stopped() and budget_ok():
                proposals = generate_batch_fn(role_requests)
                for req_item, proposal in zip(role_requests, proposals):
                    if proposal is None:
                        continue
                    role = req_item["role"]
                    _resp, segs = proposal
                    if not segs:
                        continue
                    for s in segs:
                        s.speaker = role.role_id
                        s.speaker_name = role.cn_name
                    round_segments.extend(segs)
                    world.speech_log = [
                        *world.speech_log,
                        SpeechRecord(
                            round=world.turn_count,
                            role_id=role.role_id,
                            action=f"loop_round_{round_idx}",
                            topic=packet.topic,
                            summary=segs[0].text[:80],
                            info_gain=1.0 if round_idx == 1 else 0.7,
                        ),
                    ][-60:]
            else:
                peers_in_round: list[dict[str, Any]] = []
                for req_item in role_requests:
                    if stopped() or not budget_ok():
                        break
                    role = req_item["role"]
                    proposal = generate_mentor_fn(
                        **req_item,
                        peers=peers_in_round or None,
                    )
                    if proposal is None:
                        continue
                    _resp, segs = proposal
                    if not segs:
                        continue
                    for s in segs:
                        s.speaker = role.role_id
                        s.speaker_name = role.cn_name
                    round_segments.extend(segs)
                    merged_peer_txt = " ".join(s.text.strip() for s in segs if s.text.strip())
                    peers_in_round.append({
                        "speaker_name": segs[0].speaker_name or role.cn_name,
                        "mentor": role.cn_name,
                        "text": merged_peer_txt[:240],
                        "points": [s.text[:140] for s in segs][:3],
                    })
                    world.speech_log = [
                        *world.speech_log,
                        SpeechRecord(
                            round=world.turn_count,
                            role_id=role.role_id,
                            action=f"loop_round_{round_idx}",
                            topic=packet.topic,
                            summary=segs[0].text[:80],
                            info_gain=1.0 if round_idx == 1 else 0.7,
                        ),
                    ][-60:]

            if round_segments:
                if round_idx >= 2 and last_round_segments:
                    spoken_now = {s.speaker for s in round_segments if s.speaker}
                    prev_speakers = {s.speaker for s in last_round_segments if s.speaker}
                    if prev_speakers - spoken_now:
                        # Preserve mentors who did not get to speak in an interrupted/budget-capped or asymmetric Round 2+
                        preserved = [s for s in last_round_segments if s.speaker not in spoken_now]
                        last_round_segments = [*round_segments, *preserved]
                    else:
                        last_round_segments = round_segments
                else:
                    last_round_segments = round_segments

            # AdminSecretary records Round r into structured minutes (+ Mode 2 Cloud API summarization)
            secretary.record_round(
                round_idx,
                round_segments,
                packet,
                mentor_emotions_snapshot,
                mentor_stages,
            )
            if summary_llm_provider is not None and not stopped():
                secretary.summarize_round_with_llm(summary_llm_provider, round_idx)
            emit("secretary_minutes", secretary.minutes.model_dump())

            curr_round_text = " ".join(s.text for s in round_segments)
            prev_round_novelty = (
                round(1.0 - _jaccard_tokens(prev_round_text, curr_round_text), 4)
                if prev_round_text and curr_round_text
                else None
            )
            prev_round_text = curr_round_text or prev_round_text
            curr_conflict_sig = tuple(sorted(f"{c.dimension}:{c.mentor_a}:{c.mentor_b}" for c in secretary.minutes.open_conflicts()))
            if curr_conflict_sig and curr_conflict_sig == prev_conflict_sig:
                stalled_conflict_rounds += 1
            else:
                stalled_conflict_rounds = 1 if curr_conflict_sig else 0
            prev_conflict_sig = curr_conflict_sig

            # RoundtableSupervisor evaluates convergence / conflict / continuation (+ Mode 2 Cloud API judgment)
            decision = self.supervisor.evaluate_round(
                round_idx,
                eff_max_rounds,
                secretary.minutes,
                packet,
                has_evidence=bool(evidence),
                budget_ok=budget_ok() and not stopped(),
                strict_rounds=strict_rounds,
                llm_provider=supervisor_llm_provider if not stopped() else None,
                prev_round_novelty=prev_round_novelty,
                stalled_conflict_rounds=stalled_conflict_rounds,
            )
            supervisor_trace.append(decision)
            emit("supervisor_decision", decision.model_dump())

            if decision.action == "CONVERGE_SYNTHESIZE":
                stop_reason = (
                    "supervisor_converged"
                    if decision.open_conflicts_count == 0
                    and decision.weighted_consensus_score >= self.supervisor.consensus_threshold
                    else "supervisor_max_rounds_synthesized"
                )
                break
            if decision.action == "CLARIFY_STUDENT":
                stop_reason = "supervisor_clarify_student"
                break
            # CONTINUE_LOOP or ARBITRATE_CONFLICT -> carry directive to Round r+1
            round_directive = decision.next_round_directive

        # === Step 6: Supervisor Final Arbitration, Consistency Enforcement & Synthesis ===
        mentors_map = {r.role_id: r for r in panel}
        final_segments, final_reply, final_conf, consistency_summary = self.supervisor.arbitrate_and_synthesize(
            packet,
            secretary.minutes,
            last_round_segments,
            mentors_map,
            world,
        )
        if not final_segments:
            fallback_txt = "请先核对报考单位当届的招生目录、目标专业及报考条件。"
            final_segments = [
                ReplySegment(
                    speaker="RoundtableSupervisor",
                    speaker_name="圆桌协调官",
                    text=fallback_txt,
                    verdict="unverified",
                    confidence=0.0,
                    evidence_refs=[utterance_id],
                    verify_note="多智能体循环讨论未产出有效片段，触发安全兜底",
                )
            ]
            final_reply = fallback_txt
            stop_reason = "roundtable_fallback"

        supervisor_synthesis = ""
        if supervisor_llm_provider is not None and not stopped() and final_segments:
            supervisor_synthesis = self.supervisor.synthesize_summary_with_llm(
                supervisor_llm_provider,
                packet,
                secretary.minutes,
                final_segments,
                world=world,
            )
            if supervisor_synthesis:
                emit(
                    "supervisor_synthesis",
                    {
                        "bot": "RoundtableSupervisor",
                        "llm_powered": True,
                        "llm_model": str(getattr(supervisor_llm_provider, "model_id", "") or ""),
                        "summary": supervisor_synthesis,
                    },
                )
                if supervisor_synthesis not in final_reply:
                    final_reply = f"{final_reply}\n\n【圆桌总控结论】{supervisor_synthesis}".strip()

        # v1.22 OpinionEvolutionEngine (Recording M4): individualized tradeoff_threshold viewpoint evolution
        if world.opinion_state is None:
            seed_txt = " ".join(world.profile.target_paths) or packet.effective_query or packet.raw_message
            init_stance = detect_initial_stance(seed_txt)
            world.opinion_state = OpinionState(
                initial_stance=init_stance,
                current_stance=init_stance,
                tradeoff_threshold=0.58,
            )
        op_engine = OpinionEvolutionEngine()
        updated_op, op_shift = op_engine.evaluate_turn(
            world.opinion_state,
            final_reply,
            turn_index=world.turn_count,
            emotion_value=world.student_emotion.value,
            has_evidence=any(
                is_grounded_doc_ref(ref) for seg in final_segments for ref in seg.evidence_refs
            ),
        )
        world.opinion_state = updated_op
        opinion_summary = OpinionEvolutionEngine.summary(updated_op)
        if op_shift is not None:
            secretary.minutes.memory_links.append(
                {
                    "from": f"Turn{world.turn_count}:OpinionEngine",
                    "rel": "opinion_shifted",
                    "to": f"{op_shift.from_stance}->{op_shift.to_stance}",
                }
            )
        emit("opinion_update", opinion_summary)

        # Commit final AdminSecretary minutes into SharedWorldModel & preserve on-task continuity
        secretary.commit_to_world(world)
        SharedMemoryBus.record_turn_commitments(
            world=world,
            topic=packet.topic,
            segments=final_segments,
            raw_message=packet.raw_message,
        )
        emit(
            "shared_memory_sync",
            {
                "active_topic": world.active_topic,
                "intent_chain_len": len(world.intent_chain),
                "mentor_commitments_count": len(world.mentor_commitments),
                "latest_intent": world.intent_chain[-1] if world.intent_chain else "",
            },
        )
        if packet.topic not in {None, "foreign", "integrity"} and packet.effective_query:
            world.last_on_task_query = packet.effective_query[-600:]
            milestone_map = {
                "positioning": "positioning",
                "pathway": "pathway",
                "preparation": "timeline",
                "recommendation": "positioning",
                "advisor": "pathway",
                "course_selection": "course_selection",
                "research_onboarding": "research_onboarding",
                "practice_planning": "practice_planning",
            }
            ms = milestone_map.get(packet.topic)
            if ms and ms not in world.milestones_covered:
                world.milestones_covered = [*world.milestones_covered, ms]
        # Build concise multi-mentor history summary so later turns preserve conclusions from ALL panel mentors
        per_seg_cap = max(80, min(140, 380 // max(1, len(final_segments))))
        compact_parts = [
            f"{seg.speaker_name or seg.speaker or '导师'}：{' '.join(seg.text.split())[:per_seg_cap]}"
            for seg in final_segments[:4]
            if (seg.text or "").strip()
        ]
        compact_assistant = " | ".join(compact_parts)[:420] if compact_parts else final_reply[:420]
        world.history_summaries = [
            *world.history_summaries,
            {"user": packet.raw_message[:140], "assistant": compact_assistant},
        ][-12:]

        emotion_summary = {
            **secretary.minutes.emotion_ledger,
            "mentor_stage_probs": {
                r.role_id: reaction_probabilities(r, mentor_emotions_snapshot[r.role_id], world.turn_count)
                for r in panel
                if r.role_id in mentor_emotions_snapshot
            },
        }
        # === Step 7: Silent Background FollowUpSuggestionBot (invisible to end users; generates next-step prompt pills) ===
        followup_payload = self.followup_bot.generate(
            raw_message=packet.raw_message,
            world=world,
            segments=final_segments,
            open_questions=secretary.minutes.open_questions,
            web_search=web_search_summary,
            negated_intents=list(packet.negated_intents),
            query_decomposition=packet.query_decomposition,
            context_memory=packet.context_memory,
            llm_provider=followup_llm_provider if not stopped() else None,
        )
        emit("followup_suggestions", followup_payload)

        # === Step 7b: Dynamic In-Chat Clarification Widgets (quantifiable wheels + non-quantifiable inputs) ===
        dyn_widgets = detect_dynamic_clarification_widgets(packet.raw_message, world)
        dyn_widget_dicts = [w.model_dump() for w in dyn_widgets]
        if dyn_widget_dicts:
            emit(
                "clarification_widgets",
                {
                    "reason": "dynamic_in_chat_missing_details",
                    "widgets": dyn_widget_dicts,
                },
            )

        bot_llm_trace = {
            "supervisor": {
                "llm_enabled": supervisor_llm_provider is not None,
                "llm_called": any(d.llm_powered for d in supervisor_trace) or bool(supervisor_synthesis),
                "model_id": str(getattr(supervisor_llm_provider, "model_id", "") or "") if supervisor_llm_provider is not None else "local_rules",
            },
            "search_bot": {
                "llm_enabled": search_llm_provider is not None,
                "llm_called": bool(web_search_summary.get("llm_powered")),
                "model_id": str(getattr(search_llm_provider, "model_id", "") or "") if search_llm_provider is not None else "local_rules",
            },
            "summary_bot": {
                "llm_enabled": summary_llm_provider is not None,
                "llm_called": bool(secretary.minutes.llm_summary),
                "model_id": secretary.minutes.llm_model or (
                    str(getattr(summary_llm_provider, "model_id", "") or "") if summary_llm_provider is not None else "local_rules"
                ),
            },
            "followup_bot": {
                "llm_enabled": followup_llm_provider is not None,
                "llm_called": bool(followup_payload.get("llm_powered")),
                "model_id": str(followup_payload.get("llm_model") or (
                    getattr(followup_llm_provider, "model_id", "") if followup_llm_provider is not None else "local_rules"
                )),
            },
        }

        # v3.3.0 Emotional Continuity & Causal Logic evaluation across turns & mentors
        if world.empathy_trace:
            world.empathy_trace[-1]["mentor_replies"] = [s.text for s in final_segments if s.text]
        continuity_metrics = evaluate_emotional_continuity(list(world.empathy_trace or []))
        mentor_logic_evals = [
            {
                "speaker": s.speaker or s.speaker_name,
                **evaluate_emotional_logic(s.text, packet.empathy_gate or {}),
            }
            for s in final_segments
            if s.text
        ]
        avg_logic = (
            round(sum(float(x["logic_score"]) for x in mentor_logic_evals) / len(mentor_logic_evals), 4)
            if mentor_logic_evals
            else 1.0
        )
        empathy_continuity_summary = {
            **continuity_metrics,
            "avg_emotional_logic_score": avg_logic,
            "mentor_logic_evals": mentor_logic_evals,
        }

        # === Step 7c: Butler Host Post-Turn Audit (State Graph + Drift + Advice Verifiability + 9-Dim Host Eval) ===
        ev_catalog_for_butler = {
            ev_id: {
                "source": ev_item.source,
                "source_url": ev_item.source_url or "",
                "locator": f"{ev_item.source} ({ev_item.admissions_stage})",
                "excerpt": ev_item.mentor_response,
            }
            for ev_id, ev_item in evidence.items()
        }
        butler_post = self.butler_host.post_turn_process(
            world=world,
            topic=str(packet.topic or "general"),
            raw_message=packet.raw_message,
            segments=[s.model_dump() for s in final_segments],
            evidence_catalog=ev_catalog_for_butler,
            host_synthesis=supervisor_synthesis,
            open_questions=list(secretary.minutes.open_questions),
            conflicts=[c.model_dump() for c in secretary.minutes.conflicts_and_dissent],
            action_tasks=list(secretary.minutes.agreed_action_plan),
            student_distressed=bool(getattr(packet.student_distress, "empathy_needed", False)),
        )
        emit("interaction_state_graph", butler_post.state_graph_metrics)
        emit(
            "butler_drift_audit",
            {"audits": [a.model_dump() for a in butler_post.drift_audits]},
        )
        emit("verifiability_audit", butler_post.verifiability.model_dump())
        emit("host_capability_eval", butler_post.host_evaluation.model_dump())
        butler_telemetry = {
            "host_id": butler_pre.host_id,
            "domain_pack_id": butler_pre.domain_pack_id,
            "persona_feature_fingerprint": butler_pre.persona_feature_fingerprint,
            "security": butler_pre.security.model_dump(),
            "action_decision": butler_pre.action_decision.model_dump(),
            "topology": butler_pre.topology.model_dump(),
            "memory_summary": butler_post.memory_summary,
            "state_graph": butler_post.state_graph_metrics,
            "graph_open_conflicts": butler_post.graph_open_conflicts,
            "drift_audits": [a.model_dump() for a in butler_post.drift_audits],
            "verifiability": butler_post.verifiability.model_dump(),
            "host_evaluation": butler_post.host_evaluation.model_dump(),
            "output_security_passed": butler_post.output_security_passed,
        }

        return RoundtableLoopResult(
            session_id=world.session_id,
            utterance_id=utterance_id,
            rounds_executed=rounds_executed,
            stop_reason=stop_reason,
            final_reply=final_reply,
            final_confidence=final_conf,
            segments=final_segments,
            student_input=packet,
            secretary_minutes=secretary.minutes,
            supervisor_trace=supervisor_trace,
            panel_roles=[r.role_id for r in panel],
            emotion_summary=emotion_summary,
            emotion_4d=packet.emotion_4d,
            empathy_gate=packet.empathy_gate,
            empathy_continuity=empathy_continuity_summary,
            response_budgets=all_response_budgets,
            unbounded_rounds=unbounded_rounds,
            query_decomposition=packet.query_decomposition,
            context_memory=packet.context_memory,
            opinion_summary=opinion_summary,
            consistency=consistency_summary,
            web_search=web_search_summary,
            followup_suggestions=list(followup_payload.get("suggestions") or []),
            followup_meta=followup_payload,
            clarification_widgets=dyn_widget_dicts,
            mentor_recommendations=mentor_recommendations,
            supervisor_synthesis=supervisor_synthesis,
            bot_llm_trace=bot_llm_trace,
            butler_telemetry=butler_telemetry,
            evidence_used=list(evidence.values()),
            latency_ms=round((time.monotonic() - t0) * 1000, 2),
        )
