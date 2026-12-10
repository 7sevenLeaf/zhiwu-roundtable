"""
SharedWorldModel (Beyond Text-Passing: Shared Cognitive Substrates, ICLR 2026 Workshop).
Replaces lossy unstructured chat concatenation with a strongly typed state store
enforcing explicit invariants across multi-turn and multi-agent handoffs.
"""
from __future__ import annotations

import copy
import re
import time
from datetime import date, timedelta
from typing import Any, ClassVar, Dict, List, Literal, Optional

from pydantic import BaseModel, ConfigDict, Field

from ..persona_lab.emotion import CharacterEmotionState, MentorEmotionState
from ..persona_lab.opinion import OpinionState
from .layered_persona import MemoryUnit, StudentDynamicState, strength_of


class InvariantViolation(ValueError):
    """Raised when a proposed state mutation breaks a declared World Model invariant."""


class StudentProfileState(BaseModel):
    REQUIRED: ClassVar[tuple[str, ...]] = ("school_tier", "major", "grade", "academic_record", "target_paths")
    OPTIONAL: ClassVar[tuple[str, ...]] = ("experience", "target_region", "budget_note", "time_constraint")
    school_tier: Optional[str] = None          # e.g. 985 / 211 / 双非一本 / 二本
    grade: Optional[str] = None                # e.g. 高三 / 大二 / 大三 / 大四
    major: Optional[str] = None                # e.g. 计算机 / 临床医学 / 机械工程
    gpa: Optional[float] = Field(default=None, ge=0.0, le=5.0)
    avg_score: Optional[float] = Field(default=None, ge=0.0, le=100.0)
    rank_pct: Optional[float] = Field(default=None, gt=0.0, le=100.0)
    language_score: Optional[str] = None       # e.g. 雅思6.0 / 六级510
    target_region: Optional[str] = None        # e.g. 南京 / 江浙沪 / 香港新加坡
    target_paths: List[str] = Field(default_factory=list)
    budget_note: Optional[str] = None
    key_constraints: List[str] = Field(default_factory=list)
    experience: Optional[str] = None
    time_constraint: Optional[str] = None
    completed_courses: List[str] = Field(default_factory=list)
    available_weekly_hours: Optional[float] = Field(default=None, gt=0.0, le=100.0)
    available_time_pattern: Optional[str] = None

    def missing_required_slots(self) -> list[str]:
        available = self._covered()
        return [key for key in self.REQUIRED if key not in available]

    def coverage_score(self) -> float:
        available = self._covered()
        return round((sum(key in available for key in self.REQUIRED) * 3 +
                      sum(key in available for key in self.OPTIONAL)) /
                     (len(self.REQUIRED) * 3 + len(self.OPTIONAL)), 4)

    def _covered(self) -> set[str]:
        def known(value: str | None) -> bool:
            return bool(value and value.strip() not in {"", "未知", "待定", "不清楚", "未填写"})

        slots = {key for key in (*self.REQUIRED, *self.OPTIONAL)
                 if key not in {"academic_record", "target_paths"} and known(getattr(self, key))}
        if any(value is not None for value in (self.gpa, self.avg_score, self.rank_pct)):
            slots.add("academic_record")
        if any(known(path) for path in self.target_paths):
            slots.add("target_paths")
        return slots


class WorldPatch(BaseModel):
    author_agent: str
    turn_index: int
    profile_updates: Dict[str, Any] = Field(default_factory=dict)
    session_goal_update: Optional[str] = None
    active_stage_update: Optional[str] = None
    verified_facts_add: List[str] = Field(default_factory=list)
    open_questions_set: Optional[List[str]] = None
    milestones_covered_add: List[str] = Field(default_factory=list)
    last_on_task_query: Optional[str] = None


# Explicit domain-safety & factual invariants (blocks known 0.5B hallucinations caught in audit!)
BANNED_HALLUCINATION_PATTERNS = [
    ("五本院校", re.compile(r"五本(?:院校|大学|高校)?")),
    ("西医综合曲解为西方综合教育", re.compile(r"西方综合(?:教育|类|学科)")),
]


class PersonaYearSnapshot(BaseModel):
    """目标年份的人物快照。

    只读接入：年度演化产出的客观状态、组件描述与情绪配置在本次访谈中生效，
    不写回静态画像，也不改变人生历史。
    """
    model_config = ConfigDict(extra="forbid")
    year: int = 0
    persona_id: str = Field(default="", max_length=80)
    # 为空表示应用于本轮主讲导师；指定后只覆盖对应 role_id。
    mentor_id: str = Field(default="", max_length=80)
    state: Dict[str, Any] = Field(default_factory=dict)
    components: Dict[str, str] = Field(default_factory=dict)
    emotion_profile: Dict[str, Any] = Field(default_factory=dict)

    @classmethod
    def from_evolution(cls, snapshot: Dict[str, Any]) -> "PersonaYearSnapshot":
        """把 ``evolve_persona`` 返回的单年快照转成访谈可用的输入。"""
        persona = snapshot.get("persona") or {}
        return cls(
            year=int(snapshot.get("year") or 0),
            persona_id=str(persona.get("persona_id") or ""),
            state=dict(snapshot.get("state") or {}),
            components={str(key): str(value) for key, value in (persona.get("components") or {}).items()},
            emotion_profile=dict(persona.get("emotion_profile") or {}),
        )

    def summary(self) -> Dict[str, Any]:
        return {"year": self.year, "persona_id": self.persona_id, "mentor_id": self.mentor_id}


class InterviewScenario(BaseModel):
    """一场仿真访谈的情境配置，随会话持久化，便于复现与导出。"""
    model_config = ConfigDict(extra="forbid")
    scenario_id: str
    label: str = ""
    # 初始情境仅描述当次互动背景（是否忙碌、地点、心情等），不作为永久画像事实。
    initial_context: str = Field(default="", max_length=240)
    max_turns: int = Field(default=3, ge=1, le=10)
    scheduler_mode: Literal["dynamic", "fixed"] = "dynamic"
    # 目标年份人物快照：访谈时按该年状态与 Stable 情绪配置回应。
    persona_year: Optional[PersonaYearSnapshot] = None


class SpeechRecord(BaseModel):
    """一次发言的调度轨迹，供跨轮去重与导出追溯。"""
    round: int
    role_id: Optional[str] = None
    action: str = "mentor_supplement"
    topic: Optional[str] = None
    summary: str = ""
    info_gain: float = 0.0


class SharedWorldModel(BaseModel):
    session_id: str
    session_goal: str = "制定针对性升学规划与可执行时间表"
    active_stage: str = "综合升学规划"
    last_on_task_query: str = ""
    turn_count: int = 0
    version: int = 0
    profile: StudentProfileState = Field(default_factory=StudentProfileState)
    verified_facts: List[str] = Field(default_factory=list)
    open_questions: List[str] = Field(default_factory=list)
    milestones_covered: List[str] = Field(default_factory=list)  # positioning / pathway / timeline
    history_summaries: List[Dict[str, str]] = Field(default_factory=list)
    slot_evidence: Dict[str, str] = Field(default_factory=dict)
    mentor_ids: List[str] = Field(default_factory=list)
    # Adaptive 层：按导师分别保存的情绪状态，随会话持久化
    mentor_emotions: Dict[str, MentorEmotionState] = Field(default_factory=dict)
    # v1.17 双向情绪：学生侧自适应情绪状态，供导师安抚控场与圆桌秘书记录
    student_emotion: CharacterEmotionState = Field(
        default_factory=lambda: CharacterEmotionState(role="student", baseline=5.0)
    )
    # v1.22.1 喜/怒/哀/惧四维情绪触发状态（先量化再反向训练的词权重累计）
    student_emotion_4d: Dict[str, Any] = Field(default_factory=dict)
    # v3.3.0 共情触发门控与多轮情感连续性状态（EPITOME + CEM 因果评估 + Affective Inertia）
    empathy_state: Dict[str, Any] = Field(default_factory=dict)
    empathy_trace: List[Dict[str, Any]] = Field(default_factory=list)
    # v1.22.2 多智能体复合提问拆解与信念修订状态（严格区分真实目标、已放弃排除院校、母校、目标导师与研究方向）
    active_target_schools: List[str] = Field(default_factory=list)
    excluded_schools: List[str] = Field(default_factory=list)
    background_schools: List[str] = Field(default_factory=list)
    target_advisors: List[str] = Field(default_factory=list)
    research_topics: List[str] = Field(default_factory=list)
    # 跨轮持久化的显式否定路径约束（如"不打算读博"/"不打算出国"/"放弃保研"），防止追问轮次遗忘
    negated_intents: List[str] = Field(default_factory=list)
    # v1.22.3 主动澄清前置门控状态（不确定提问先追问确认，下一轮自动合并原始目标继续规划）
    clarification_pending: bool = False
    clarification_done: bool = False
    pending_goal_query: str = ""
    profile_seeded_from_twin: bool = False
    last_confirmed_profile_snapshot: Dict[str, Any] = Field(default_factory=dict)
    # v1.22.4 上下文记忆Bot结构化账本（跨轮保留母校/985层次/学院专业/年级细粒度/绩点/华五等目标群/研究方向/语言模考）
    context_ledger: Dict[str, Any] = Field(default_factory=dict)
    # v3.5.0 新建项目多选关注议题与自动预抓取证据缓存（供首轮及后续全导师共享）
    selected_topics: List[str] = Field(default_factory=list)
    prefetched_evidence: List[Dict[str, Any]] = Field(default_factory=list)
    # v1.22.5 统一多智能体共享记忆总线状态（G-Memory / Transactive Memory / LoCoMo 跨轮防失忆）
    active_topic: str = ""
    intent_chain: List[str] = Field(default_factory=list)
    mentor_commitments: List[Dict[str, Any]] = Field(default_factory=list)
    # v1.22 观点/决策权衡演化状态（组会 M4：个体化 tradeoff_threshold，防止一劝就变）
    opinion_state: Optional[OpinionState] = None
    # 逐轮情绪轨迹（baseline / before / after / kind），供质量评测与回放追溯
    emotion_trace: List[Dict[str, Any]] = Field(default_factory=list)
    # v1.17 AdminSecretary 结构化会议纪要快照日志
    secretary_minutes_log: List[Dict[str, Any]] = Field(default_factory=list)
    # 仿真访谈：情境配置、发言轨迹与每轮调度决策，均为可追溯记录
    scenario: Optional[InterviewScenario] = None
    speech_log: List[SpeechRecord] = Field(default_factory=list)
    scheduler_log: List[Dict[str, Any]] = Field(default_factory=list)
    # 分层记忆：会话短期记忆单元；一致性校验逐轮留痕，供快照与导出追溯
    memory_units: List[MemoryUnit] = Field(default_factory=list)
    consistency_log: List[Dict[str, Any]] = Field(default_factory=list)
    # v4.0.0 Butler Host (主持人 = 管家 Agent) 架构持久化状态：
    # 逐条可追溯版本化记忆、共享交互状态图、全动作调度日志、动态通信拓扑、长期漂移/安全/忠实度/主持能力审计
    butler_host_id: str = "academic_steward_host"
    domain_pack_id: str = "academic_planning"
    traceable_memory: Dict[str, Any] = Field(default_factory=dict)
    interaction_graph: Dict[str, Any] = Field(default_factory=dict)
    action_decision_log: List[Dict[str, Any]] = Field(default_factory=list)
    topology_history: List[Dict[str, Any]] = Field(default_factory=list)
    drift_audit_log: List[Dict[str, Any]] = Field(default_factory=list)
    security_events: List[Dict[str, Any]] = Field(default_factory=list)
    fidelity_reports: List[Dict[str, Any]] = Field(default_factory=list)
    host_eval_history: List[Dict[str, Any]] = Field(default_factory=list)

    def validate_invariants(self, candidate_reply: Optional[str] = None) -> List[str]:
        """Checks all typed state invariants and optional reply factual invariants."""
        errors: List[str] = []
        if self.profile.gpa is not None and not (0.0 <= self.profile.gpa <= 5.0):
            errors.append(f"Invalid GPA out of [0, 5.0]: {self.profile.gpa}")
        if self.profile.avg_score is not None and not (0.0 <= self.profile.avg_score <= 100.0):
            errors.append(f"Invalid avg_score out of [0, 100]: {self.profile.avg_score}")
        if self.profile.rank_pct is not None and not (0.0 < self.profile.rank_pct <= 100.0):
            errors.append(f"Invalid rank_pct out of (0, 100]: {self.profile.rank_pct}")
        if not self.session_goal.strip():
            errors.append("session_goal must remain non-empty")
        for role_id, emotion in self.mentor_emotions.items():
            if not 0.0 <= emotion.value <= 10.0:
                errors.append(f"Emotion out of [0, 10] for {role_id}: {emotion.value}")
        if candidate_reply:
            for desc, rx in BANNED_HALLUCINATION_PATTERNS:
                if rx.search(candidate_reply):
                    errors.append(f"Factual invariant violation: {desc}")
        return errors

    def apply_patch_copy(self, patch: WorldPatch, candidate_reply: Optional[str] = None) -> "SharedWorldModel":
        """Returns a validated new copy with patch applied (atomic commit support)."""
        nxt = copy.deepcopy(self)
        prof_data = nxt.profile.model_dump()
        for k, v in patch.profile_updates.items():
            if k not in prof_data or v is None:
                continue
            if isinstance(prof_data[k], list) and isinstance(v, list):
                merged = list(dict.fromkeys(prof_data[k] + v))
                prof_data[k] = merged
            else:
                prof_data[k] = v
        nxt.profile = StudentProfileState(**prof_data)

        if patch.session_goal_update:
            nxt.session_goal = patch.session_goal_update.strip()
        if patch.active_stage_update:
            nxt.active_stage = patch.active_stage_update.strip()
        if patch.last_on_task_query:
            nxt.last_on_task_query = patch.last_on_task_query.strip()
        for f in patch.verified_facts_add:
            if f and f not in nxt.verified_facts:
                nxt.verified_facts.append(f)
        if patch.open_questions_set is not None:
            nxt.open_questions = patch.open_questions_set
        for ms in patch.milestones_covered_add:
            if ms and ms not in nxt.milestones_covered:
                nxt.milestones_covered.append(ms)

        nxt.turn_count = max(nxt.turn_count, patch.turn_index)
        nxt.version += 1

        errs = nxt.validate_invariants(candidate_reply=candidate_reply)
        if errs:
            raise InvariantViolation("; ".join(errs))
        return nxt

    def extract_profile_patch_from_utterance(self, utterance: str, turn_index: int) -> WorldPatch:
        """Deterministic fast slot extractor to keep typed WorldModel continuously synchronized."""
        updates: Dict[str, Any] = {}
        facts: List[str] = []

        if m := re.search(r"(985|211|双非一本|双非|一本|二本|末流985|中流985)", utterance):
            updates["school_tier"] = m.group(1)
        if m := re.search(r"(高三|大一|大二|大三|大四|大五|研一|研二|研三)", utterance):
            updates["grade"] = m.group(1)
        if m := re.search(r"(?:绩点|GPA)\s*[:：]?\s*(\d\.\d{1,2})", utterance, re.I):
            val = float(m.group(1))
            if 0.0 <= val <= 5.0:
                updates["gpa"] = val
        if m := re.search(r"均分\s*[:：]?\s*(100(?:\.0)?|\d{2}(?:\.\d)?)(?![\d.])", utterance):
            val = float(m.group(1))
            if 0.0 <= val <= 100.0:
                updates["avg_score"] = val
        if m := re.search(r"排名\s*(?:是|为|在|[:：])?\s*(?:前)?\s*(100(?:\.0)?|\d{1,2}(?:\.\d)?)\s*%", utterance):
            val = float(m.group(1))
            if 0.0 < val <= 100.0:
                updates["rank_pct"] = val
        if m := re.search(r"(雅思\s*\d(?:\.\d)?|托福\s*\d{2,3}|六级\s*\d{3})", utterance):
            updates["language_score"] = m.group(1)
        if m := re.search(r"(计算机科学与技术|计算机|软件工程|电子信息|临床医学|机械工程|英语专业|材料科学与工程|材料工程|材料物理|材料化学|材料专业|高分子材料|新能源材料|金融|财会|法学|人工智能)", utterance):
            updates["major"] = m.group(1)
        if m := re.search(r"(南京|北京|上海|深圳|广州|杭州|苏州|香港|新加坡|英国|美国|江浙沪|川渝)", utterance):
            updates["target_region"] = m.group(1)

        paths = re.findall(r"(保研|夏令营|考研|跨考|留学|授课硕|专硕|学硕|读博|考公|就业|选课|科研入门|实习|实践安排)", utterance)
        if paths:
            updates["target_paths"] = list(dict.fromkeys(paths))
        if m := re.search(r"每周(?:可用|能投入|大约|大概|有|挤出|投入)?\s*(\d{1,2}(?:\.\d)?)\s*小时", utterance):
            hrs = float(m.group(1))
            if 0.0 < hrs <= 100.0:
                updates["available_weekly_hours"] = hrs
        if m := re.search(r"(周中碎片[^\s，。；;]{0,12}|周末整块[^\s，。；;]{0,12}|仅周末可用|晚间碎片时间)", utterance):
            updates["available_time_pattern"] = m.group(1)
        courses_found = re.findall(
            r"(数据结构|操作系统|计算机组成原理|计组|计算机网络|计网|编译原理|数据库|算法分析|离散数学|概率论|线性代数|高等数学|微积分|机器学习|深度学习|C\+\+|Python|Java|信号与系统|电路分析|数字逻辑|生理学|病理学)",
            utterance,
            re.I,
        )
        if courses_found and re.search(r"已修|修过|学过|上过|先修|核心课", utterance):
            updates["completed_courses"] = list(dict.fromkeys(courses_found))[:10]

        if "西医综合" in utterance or "306" in utterance:
            facts.append("【专业事实锚点】西医综合(306)是临床医学硕士全国统考科目，涵盖生理学、生物化学、病理学、内科学、外科学及临床医学人文精神，严禁误解为西方综合教育。")
        if "规培" in utterance or "四证合一" in utterance:
            facts.append("【专业事实锚点】临床医学专硕实行四证合一（毕业证、学位证、执业医师资格证、规培证），适合直接进医院临床执业；学硕偏基础科研读博，毕业后进临床仍需补3年规培。")

        return WorldPatch(
            author_agent="WorldModelExtractor",
            turn_index=turn_index,
            profile_updates=updates,
            verified_facts_add=facts,
        )

    def render_compact_context(self) -> str:
        """Compact typed view replacing unbounded raw chat transcripts."""
        p = self.profile
        slots = [
            f"院校层次={p.school_tier}" if p.school_tier else None,
            f"年级={p.grade}" if p.grade else None,
            f"专业={p.major}" if p.major else None,
            f"GPA={p.gpa}" if p.gpa is not None else None,
            f"均分={p.avg_score}" if p.avg_score is not None else None,
            f"排名={p.rank_pct}%" if p.rank_pct is not None else None,
            f"语言={p.language_score}" if p.language_score else None,
            f"意向地区={p.target_region}" if p.target_region else None,
            f"意向路径={'/'.join(p.target_paths)}" if p.target_paths else None,
            f"已修课程={'/'.join(p.completed_courses[:6])}" if p.completed_courses else None,
            f"每周可用时间={p.available_weekly_hours:g}小时" if p.available_weekly_hours is not None else None,
            f"时间形态={p.available_time_pattern}" if p.available_time_pattern else None,
        ]
        slot_str = "，".join(s for s in slots if s) or "待补充"
        facts_str = "\n".join(f"- {ft}" for ft in self.verified_facts[-4:])
        return (
            f"【结构化世界状态 v{self.version}】\n"
            f"- 核心升学目标：{self.session_goal}\n"
            f"- 学生硬条件：{slot_str}\n"
            f"- 已完成规划维度：{', '.join(self.milestones_covered) or '暂无'}\n"
            + (f"- 已验证硬事实约束：\n{facts_str}\n" if facts_str else "")
        )


    def remember_unit(self, kind: str, text: str, *, source: str = "model_inference",
                      role_id: Optional[str] = None, confidence: Optional[float] = None,
                      salience: float = 0.5, supersedes: Optional[List[str]] = None,
                      turn: Optional[int] = None) -> MemoryUnit:
        """写入一条会话级记忆，按最近窗口去重，保证记忆可追溯且不无限膨胀。"""
        text = (text or "").strip()[:400]
        if not text:
            raise ValueError("记忆内容不能为空")
        for existing in self.memory_units[-20:]:
            if existing.kind == kind and existing.text == text:
                return existing
        unit = MemoryUnit(scope="mentor" if role_id else "session", role_id=role_id, kind=kind, text=text,
                          source=source, turn=self.turn_count if turn is None else turn,
                          confidence=strength_of(source) if confidence is None else confidence,
                          salience=salience, supersedes=list(supersedes or []))
        self.memory_units = [*self.memory_units, unit][-80:]
        return unit

    def short_term_units(self, now: Optional[float] = None) -> List[MemoryUnit]:
        """短期世界层视图：当前议题、待确认问题与最近发言要点。"""
        now = time.time() if now is None else now
        units: List[MemoryUnit] = []
        if self.last_on_task_query.strip():
            units.append(MemoryUnit(scope="session", kind="topic", text=self.last_on_task_query.strip()[:200],
                                    source="user_confirmed", turn=self.turn_count,
                                    confidence=strength_of("user_confirmed"), salience=0.9, created_at=now))
        for question in self.open_questions[:3]:
            if question:
                units.append(MemoryUnit(scope="session", kind="pending", text=str(question)[:120],
                                        source="model_inference", turn=self.turn_count,
                                        salience=0.7, created_at=now))
        for record in self.speech_log[-2:]:
            if record.summary:
                units.append(MemoryUnit(scope="session", role_id=record.role_id, kind="speech",
                                        text=record.summary[:120], source="model_inference",
                                        turn=record.round, confidence=0.6, salience=0.6, created_at=now))
        return units


TWIN_SLOT_LABELS = {
    "school_tier": "院校层次",
    "major": "专业",
    "grade": "年级",
    "academic_record": "均分、绩点或排名",
    "target_paths": "目标升学路径",
}


class TwinMemory(BaseModel):
    """数据分身的一条陪伴记忆。"""

    at: float
    session_id: str
    kind: str  # quiz / turn / interrupt / profile
    summary: str


class StudentTwin(BaseModel):
    """跨会话的学生数据分身：持续累积画像、目标、里程碑与陪伴记忆。"""

    model_config = ConfigDict(extra="forbid")
    user_id: str
    profile: StudentProfileState = Field(default_factory=StudentProfileState)
    goals: List[str] = Field(default_factory=list)
    milestones: List[str] = Field(default_factory=list)
    verified_facts: List[str] = Field(default_factory=list)
    open_questions: List[str] = Field(default_factory=list)
    memory: List[TwinMemory] = Field(default_factory=list)
    # 长期记忆单元：与短期会话层同构，跨会话参与联合检索
    units: List[MemoryUnit] = Field(default_factory=list)
    active_days: List[str] = Field(default_factory=list)
    turn_count: int = 0
    created_at: float = Field(default_factory=time.time)
    updated_at: float = Field(default_factory=time.time)

    def merge(self, world: SharedWorldModel, kind: str, summary: str) -> "StudentTwin":
        """把一次会话进展并入分身；只覆盖已确认信息，列表字段做并集去重。"""
        merged = self.profile.model_dump()
        for key, value in world.profile.model_dump().items():
            if key in {"target_paths", "key_constraints", "completed_courses"}:
                merged[key] = list(dict.fromkeys([*(merged.get(key) or []), *(value or [])]))
            elif value is not None:
                merged[key] = value
        self.profile = StudentProfileState.model_validate(merged)
        if world.session_goal.strip():
            self.goals = list(dict.fromkeys([*self.goals, world.session_goal.strip()]))[-10:]
        self.milestones = list(dict.fromkeys([*self.milestones, *world.milestones_covered]))
        self.verified_facts = list(dict.fromkeys([*self.verified_facts, *world.verified_facts]))[-30:]
        self.open_questions = list(world.open_questions)
        self.remember(world.session_id, kind, summary)
        if kind == "turn":
            self.turn_count += 1
        return self

    def remember(self, session_id: str, kind: str, summary: str) -> "StudentTwin":
        """追加一条陪伴记忆与对应记忆单元，并记录活跃自然日。"""
        now = time.time()
        self.memory = [
            *self.memory,
            TwinMemory(at=now, session_id=session_id, kind=kind, summary=summary[:200]),
        ][-50:]
        # 手动/测评/打断补录属于用户确认，自动回合摘要按长期记忆处理
        source = "user_confirmed" if kind in {"profile", "quiz", "interrupt", "scenario"} else "long_term_memory"
        self.units = [*self.units, MemoryUnit(
            scope="student", kind=kind, text=summary[:400], source=source, turn=self.turn_count,
            confidence=strength_of(source), salience={"profile": 0.9, "quiz": 0.7}.get(kind, 0.6),
            created_at=now)][-80:]
        day = time.strftime("%Y-%m-%d", time.localtime(now))
        self.active_days = list(dict.fromkeys([*self.active_days, day]))[-400:]
        self.updated_at = now
        return self

    def streak(self) -> int:
        """连续更新天数：从今天（或昨天）向前数连续活跃自然日。"""
        days = set(self.active_days)
        if not days:
            return 0
        cursor = date.today()
        if cursor.isoformat() not in days:
            cursor -= timedelta(days=1)
        count = 0
        while cursor.isoformat() in days:
            count += 1
            cursor -= timedelta(days=1)
        return count

    def next_actions(self) -> List[str]:
        """陪伴式下一步建议：优先补全档案，其次回应上次未决问题。"""
        missing = self.profile.missing_required_slots()
        actions = [f"补充{'、'.join(TWIN_SLOT_LABELS[key] for key in missing[:2])}"] if missing else []
        actions.extend(question for question in self.open_questions[:2] if question)
        if not actions:
            actions.append("继续细化目标院校与准备时间表")
        return actions[:3]

    def dynamic_state(self) -> StudentDynamicState:
        """把分身的长期进展折算成动态层视图，供接口与画像展示。"""
        return StudentDynamicState(
            focus_topic=self.memory[-1].summary[:80] if self.memory else "",
            current_goal=self.goals[-1] if self.goals else "",
            pending_slots=self.profile.missing_required_slots(),
            key_points=self.next_actions(),
        )

    def snapshot(self) -> Dict[str, Any]:
        return {
            "profile": self.profile.model_dump(),
            "coverage": self.profile.coverage_score(),
            "missing_required_slots": self.profile.missing_required_slots(),
            "goals": self.goals,
            "milestones": self.milestones,
            "open_questions": self.open_questions,
            "streak": self.streak(),
            "turn_count": self.turn_count,
            "next_actions": self.next_actions(),
            "dynamic_state": self.dynamic_state().model_dump(),
            "recent_memory": [item.model_dump() for item in self.memory[-5:]],
            "memory_units": [unit.model_dump() for unit in self.units[-10:]],
            "created_at": self.created_at,
            "updated_at": self.updated_at,
        }
