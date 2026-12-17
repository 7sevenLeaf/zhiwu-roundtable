"""S8.5 跨年份人设成长与年度画像更新（严格复现方案二/三第 3.5 节 + 智晤圆桌学业阶段迁移）。

完整复现所有机制：
1. 有限人生/学业事件库（Event Library）：
   - 通用生命周期事件库（毕业/继续教育、入职、换工作、失业[跨年持续态]、重新就业、退休、结婚、生育、搬家、显著收入变化）；
   - 智晤圆桌学业阶段事件库（课程修读/GPA变化、转专业/跨考、科研进组[持续态]、成果产出、保研资格、考研上岸/二战[持续态]、实习秋招Offer、毕业去向落地）。
   - 每类事件明确适用条件、条件概率 P_θ(·|X_y, y)、持续时间/结束条件、受影响客观字段、先后/互斥关系、参数来源与情景假设标记。
2. 连续状态轨迹 X_y 与逐年条件抽样：
   - E_y ~ P_θ(· | X_y, y)，X_{y+1} = F(X_y, E_y)；
   - 未结束事件（如失业、科研项目、二战备考）跨年保持，不因跨年自动重置；
   - 未知关键事实不擅自补全，历史记录不可覆盖。
3. 年度画像更新与稳定性边界：
   - 客观字段由程序确定性写入；仅更新受事件影响的人际/技能/目标描述并附依据；
   - Stable 性格/偏好/价值观/触发器默认保留，仅当累计多起长期一致事件（>=3）时允许渐进微调，严禁单事件人格反转。
4. 跨年一致性检查、局部修复/回退与完整年度快照保存；
5. 与单次会话逐轮情绪模拟无缝衔接（单次情绪绝不改写人生历史）。
"""
from __future__ import annotations

import random
import re
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field

from .emotion import CharacterEmotionState, InitialSessionContext
from .schema import Persona

LibraryMode = Literal["generic_lifecycle", "academic_stage"]


class LifeEventSpec(BaseModel):
    """事件库中的一类人生或学业事件定义。"""
    model_config = ConfigDict(extra="forbid")

    event_id: str
    name: str
    category: str
    min_age: int = 16
    max_age: int = 80
    base_prob: float = Field(ge=0.0, le=1.0)
    duration_years: int = 1
    is_ongoing_state: bool = False
    # 仅对「有明确期限」的阶段性持续态生效（如本科科研训练、二战备考）；
    # 婚育/在职/失业/研究生在读等需由显式转移事件结束的状态保持跨年延续，不按 duration 自动清除。
    ends_after_duration: bool = False
    # 一次性事件：同一人物在整段成长模拟中最多发生一次（如二战备考、本科科研进组）。
    once_only: bool = False
    ends_active_states: list[str] = Field(default_factory=list)
    requires_active_states: list[str] = Field(default_factory=list)
    forbids_active_states: list[str] = Field(default_factory=list)
    precedence_requires: list[str] = Field(default_factory=list)
    mutually_exclusive_with: list[str] = Field(default_factory=list)
    affected_objective_fields: dict[str, str] = Field(default_factory=dict)
    narrative_effect: str = ""
    long_term_trait_signal: str = ""     # 多次累计后才可渐进微调 Stable 特征
    parameter_source: str = "scenario_assumption_v1"
    is_assumption: bool = True


class ActiveState(BaseModel):
    """跨年持续事件状态（未满足结束条件前跨年保留）。"""
    model_config = ConfigDict(extra="forbid")

    state_id: str
    label: str
    start_year: int
    expected_end_year: int | None = None
    elapsed_years: int = 0


class OccurredEvent(BaseModel):
    """某一年实际抽样发生并写入历史的事件记录。"""
    model_config = ConfigDict(extra="forbid")

    year: int
    event_id: str
    name: str
    category: str
    conditional_prob: float
    narrative_effect: str
    parameter_source: str
    is_assumption: bool = True


class LifeState(BaseModel):
    """人物在年份 y 的连续客观状态 X_y。"""
    model_config = ConfigDict(extra="forbid")

    year: int
    age: int
    objective_fields: dict[str, str] = Field(default_factory=dict)
    active_states: dict[str, ActiveState] = Field(default_factory=dict)
    history_log: list[OccurredEvent] = Field(default_factory=list)


class AnnualSnapshot(BaseModel):
    """年度画像快照：保存事件记录、持续态、概率版本、种子与一致性核查结果。"""
    model_config = ConfigDict(extra="forbid")

    year: int
    age: int
    life_state: LifeState
    events_occurred: list[OccurredEvent] = Field(default_factory=list)
    persona: Persona
    prob_version: str
    seed: int
    initial_cluster_id: int
    original_evidence_person_ids: list[str] = Field(default_factory=list)
    simulated_future_events: list[str] = Field(default_factory=list)
    updated_fields_rationale: dict[str, str] = Field(default_factory=dict)
    stable_gradual_adjustments: list[str] = Field(default_factory=list)
    consistency_check: dict[str, Any] = Field(default_factory=dict)


# ---------------------------------------------------------------------------
# 通用人生事件库（严格对应方案二/三第 3.5.1 节）
# ---------------------------------------------------------------------------
GENERIC_LIFECYCLE_EVENTS: list[LifeEventSpec] = [
    LifeEventSpec(
        event_id="EVT_GRADUATE",
        name="完成当前学历阶段毕业/继续深造",
        category="education",
        min_age=21, max_age=30, base_prob=0.35,
        forbids_active_states=["STATE_RETIRED"],
        affected_objective_fields={"Education": "本科及以上毕业/深造完成"},
        narrative_effect="完成既定学业阶段，个人目标由校园学习转向职业发展或高阶深造",
        long_term_trait_signal="conscientious_growth",
        parameter_source="国家统计局教育年限分布+情景假设v1",
        is_assumption=True,
    ),
    LifeEventSpec(
        event_id="EVT_JOB_ENTRY",
        name="首次正式入职",
        category="employment",
        min_age=21, max_age=35, base_prob=0.45,
        forbids_active_states=["STATE_EMPLOYED", "STATE_RETIRED"],
        ends_active_states=["STATE_UNEMPLOYED"],
        affected_objective_fields={"Occupation": "全职职场从业者", "Income": "中等收入档"},
        narrative_effect="进入正式工作岗位，积累职场技能与同事关系网络",
        long_term_trait_signal="pragmatic_growth",
        parameter_source="高校毕业生就业率公开口径+情景假设v1",
    ),
    LifeEventSpec(
        event_id="EVT_JOB_CHANGE",
        name="主动换工作/岗位晋升",
        category="employment",
        min_age=23, max_age=55, base_prob=0.22,
        requires_active_states=["STATE_EMPLOYED"],
        mutually_exclusive_with=["EVT_UNEMPLOYMENT", "EVT_RETIREMENT"],
        affected_objective_fields={"Occupation": "资深岗位/新领域全职从业者"},
        narrative_effect="切换工作平台或晋升，拓展专业技能与行业人脉",
        long_term_trait_signal="pragmatic_growth",
        parameter_source="劳动力流动情景假设v1",
    ),
    LifeEventSpec(
        event_id="EVT_UNEMPLOYMENT",
        name="阶段性失业/求职空窗",
        category="employment",
        min_age=22, max_age=58, base_prob=0.10,
        duration_years=2,
        is_ongoing_state=True,
        requires_active_states=["STATE_EMPLOYED"],
        ends_active_states=["STATE_EMPLOYED"],
        mutually_exclusive_with=["EVT_JOB_CHANGE", "EVT_INCOME_SURGE"],
        affected_objective_fields={"Occupation": "待业求职中", "Income": "低收入档"},
        narrative_effect="面临阶段性就业波动，短期更加关注抗风险能力与支出控制",
        long_term_trait_signal="caution_growth",
        parameter_source="城镇调查失业率参考+情景假设v1",
    ),
    LifeEventSpec(
        event_id="EVT_REEMPLOY",
        name="重新就业上岗",
        category="employment",
        min_age=22, max_age=59, base_prob=0.65,
        requires_active_states=["STATE_UNEMPLOYED"],
        ends_active_states=["STATE_UNEMPLOYED"],
        affected_objective_fields={"Occupation": "重新入职全职岗位", "Income": "中等收入档"},
        narrative_effect="结束阶段性求职空窗并重新入职，恢复稳定职业节奏",
        parameter_source="再就业转移情景假设v1",
    ),
    LifeEventSpec(
        event_id="EVT_MARRIAGE",
        name="步入婚姻",
        category="family",
        min_age=24, max_age=45, base_prob=0.14,
        forbids_active_states=["STATE_MARRIED"],
        is_ongoing_state=True,
        affected_objective_fields={"marital": "已婚"},
        narrative_effect="建立新家庭关系，决策中更注重家庭协作与长期居住稳定",
        long_term_trait_signal="family_orientation",
        parameter_source="民政统计初婚年龄参考+情景假设v1",
    ),
    LifeEventSpec(
        event_id="EVT_CHILDBIRTH",
        name="家庭迎来新生儿",
        category="family",
        min_age=25, max_age=42, base_prob=0.18,
        requires_active_states=["STATE_MARRIED"],
        precedence_requires=["EVT_MARRIAGE"],
        affected_objective_fields={"family_stage": "已育家庭"},
        narrative_effect="进入育儿阶段，显著提高对安全、教育配套与时间效率的关注",
        long_term_trait_signal="family_orientation",
        parameter_source="人口生育率参考+情景假设v1",
    ),
    LifeEventSpec(
        event_id="EVT_RELOCATION",
        name="跨城市搬家与居住地变更",
        category="location",
        min_age=20, max_age=55, base_prob=0.12,
        affected_objective_fields={"Location": "新迁入发展城市（已记录过往迁徙史）"},
        narrative_effect="因工作或生活需要迁居新城市，重建本地社交圈",
        parameter_source="人口迁移情景假设v1",
    ),
    LifeEventSpec(
        event_id="EVT_INCOME_SURGE",
        name="显著收入增长",
        category="finance",
        min_age=24, max_age=58, base_prob=0.16,
        requires_active_states=["STATE_EMPLOYED"],
        mutually_exclusive_with=["EVT_UNEMPLOYMENT"],
        affected_objective_fields={"Income": "中高收入档", "Total Asset Tier": "稳健档"},
        narrative_effect="薪酬与积蓄明显提升，具备更从容的中长期规划空间",
        parameter_source="职业收入曲线情景假设v1",
    ),
    LifeEventSpec(
        event_id="EVT_RETIREMENT",
        name="正式退休",
        category="employment",
        min_age=55, max_age=70, base_prob=0.45,
        forbids_active_states=["STATE_RETIRED"],
        is_ongoing_state=True,
        ends_active_states=["STATE_EMPLOYED", "STATE_UNEMPLOYED"],
        affected_objective_fields={"Occupation": "退休"},
        narrative_effect="结束常规全职工作，生活重心转向健康、兴趣与家庭陪伴",
        parameter_source="法定退休年龄政策+情景假设v1",
    ),
]


# ---------------------------------------------------------------------------
# 「智晤圆桌」学业阶段事件库（严格对应模式卡第 5.2 节与组会 M9）
# ---------------------------------------------------------------------------
ACADEMIC_STAGE_EVENTS: list[LifeEventSpec] = [
    LifeEventSpec(
        event_id="ACA_COURSE_GPA_UP",
        name="核心专业课修读完成且绩点提升",
        category="coursework",
        min_age=18, max_age=23, base_prob=0.42,
        forbids_active_states=["STATE_GRADUATED"],
        affected_objective_fields={"course_foundation": "核心专业课已修完，绩点排名稳步提升"},
        narrative_effect="专业基础课成绩上升，提升保研或高层次院校申请信心",
        long_term_trait_signal="conscientious_growth",
        parameter_source="智晤圆桌学业推进情景假设v1",
    ),
    LifeEventSpec(
        event_id="ACA_RESEARCH_JOIN",
        name="进入课题组开展本科科研训练",
        category="research",
        min_age=19, max_age=26, base_prob=0.35,
        duration_years=2,
        is_ongoing_state=True,
        ends_after_duration=True,
        once_only=True,
        forbids_active_states=["STATE_IN_LAB", "STATE_GRADUATED"],
        affected_objective_fields={"research_status": "正在参与导师课题组科研训练"},
        narrative_effect="获得真实实验室科研体验，更清楚自身对读博与学术研究的适配度",
        long_term_trait_signal="academic_clarity",
        parameter_source="高校大创与科研训练情景假设v1",
    ),
    LifeEventSpec(
        event_id="ACA_PAPER_OR_AWARD",
        name="产出论文/高含金量竞赛成果",
        category="research",
        min_age=19, max_age=27, base_prob=0.38,
        requires_active_states=["STATE_IN_LAB"],
        precedence_requires=["ACA_RESEARCH_JOIN"],
        affected_objective_fields={"course_foundation": "具备可核验科研论文或学科竞赛获奖成果"},
        narrative_effect="阶段性科研/竞赛成果落地，在夏令营入营与复试面试中增强说服力",
        long_term_trait_signal="academic_clarity",
        parameter_source="智晤圆桌科研产出情景假设v1",
    ),
    LifeEventSpec(
        event_id="ACA_BAOYAN_QUALIFIED",
        name="获得推免资格并参加夏令营/预推免",
        category="admission",
        min_age=20, max_age=23, base_prob=0.22,
        forbids_active_states=["STATE_GRADUATED", "STATE_ADMITTED_MASTER", "STATE_SECOND_ATTEMPT"],
        mutually_exclusive_with=["ACA_KAOYAN_RETRY"],
        affected_objective_fields={"stage_goal": "保研推免与夏令营（已获推免资格）"},
        narrative_effect="锁定推免资格，规划重心转向夏令营面试、导师套磁与最终院校抉择",
        parameter_source="高校推免比例口径+情景假设v1",
    ),
    LifeEventSpec(
        event_id="ACA_INTERNSHIP_OFFER",
        name="完成核心岗位实习并获得秋招意向",
        category="practice",
        min_age=20, max_age=26, base_prob=0.32,
        forbids_active_states=["STATE_GRADUATED"],
        affected_objective_fields={"practice_status": "具备目标行业实习经历与秋招反馈"},
        narrative_effect="通过真实职场实习校准学历回报预期，权衡读研与直接就业更加务实",
        long_term_trait_signal="pragmatic_growth",
        parameter_source="智晤圆桌实践实习情景假设v1",
    ),
    LifeEventSpec(
        event_id="ACA_KAOYAN_RETRY",
        name="一战失利进入二战备考期",
        category="admission",
        min_age=21, max_age=27, base_prob=0.16,
        duration_years=1,
        is_ongoing_state=True,
        ends_after_duration=True,
        once_only=True,
        forbids_active_states=["STATE_ADMITTED_MASTER", "STATE_SECOND_ATTEMPT"],
        mutually_exclusive_with=["ACA_BAOYAN_QUALIFIED", "ACA_ADMITTED_MASTER"],
        affected_objective_fields={"age_grade": "往届/二战在职考生(23-28岁)"},
        narrative_effect="经历一战失利，情绪敏感度与止损意识增强，需要重新评估择校梯度",
        long_term_trait_signal="caution_growth",
        parameter_source="研考报录情景假设v1",
    ),
    LifeEventSpec(
        event_id="ACA_ADMITTED_MASTER",
        name="通过考核成功录取为研究生",
        category="admission",
        min_age=21, max_age=29, base_prob=0.40,
        is_ongoing_state=True,
        forbids_active_states=["STATE_ADMITTED_MASTER"],
        ends_active_states=["STATE_SECOND_ATTEMPT"],
        mutually_exclusive_with=["ACA_KAOYAN_RETRY"],
        affected_objective_fields={"age_grade": "研究生在读/申博阶段(23-27岁)"},
        narrative_effect="顺利上岸进入研究生阶段，关注焦点升级为导师培养、论文发表与申博/高质量就业",
        long_term_trait_signal="conscientious_growth",
        parameter_source="智晤圆桌升学去向情景假设v1",
    ),
]


def _state_id_for_event(event_id: str) -> str:
    mapping = {
        "EVT_JOB_ENTRY": "STATE_EMPLOYED",
        "EVT_REEMPLOY": "STATE_EMPLOYED",
        "EVT_UNEMPLOYMENT": "STATE_UNEMPLOYED",
        "EVT_MARRIAGE": "STATE_MARRIED",
        "EVT_RETIREMENT": "STATE_RETIRED",
        "ACA_RESEARCH_JOIN": "STATE_IN_LAB",
        "ACA_KAOYAN_RETRY": "STATE_SECOND_ATTEMPT",
        "ACA_ADMITTED_MASTER": "STATE_ADMITTED_MASTER",
    }
    return mapping.get(event_id, f"STATE_{event_id}")


def _infer_initial_age(persona: Persona) -> int:
    text = " ".join(str(v) for v in list(persona.fixed_layer.values()) + list(persona.fields.values()))
    m = re.search(r"(\d{2})\s*岁", text)
    if m:
        return int(m.group(1))
    if "低年级本科" in text or "大一" in text or "大二" in text:
        return 19
    if "高年级本科" in text or "大三" in text or "大四" in text or "应届" in text:
        return 21
    if "研究生" in text or "申博" in text:
        return 24
    if "往届" in text or "二战" in text or "在职" in text:
        return 25
    if persona.role == "teacher":
        if "资深教授" in text or "博导" in text:
            return 48
        if "副教授" in text:
            return 39
        return 32
    return 24


def init_life_state(persona: Persona, start_year: int) -> LifeState:
    """从初始 Persona 的可信客观字段初始化 X_0，绝不擅自编造未知事实。"""
    age = _infer_initial_age(persona)
    objective: dict[str, str] = {}
    for k, v in persona.fixed_layer.items():
        if v not in (None, ""):
            objective[k] = str(v)
    active: dict[str, ActiveState] = {}
    joined = " ".join(objective.values())
    if any(k in joined for k in ("全职", "工程师", "教师", "教授", "副教授", "在职")):
        active["STATE_EMPLOYED"] = ActiveState(state_id="STATE_EMPLOYED", label="在职状态", start_year=start_year)
    if "已婚" in joined:
        active["STATE_MARRIED"] = ActiveState(state_id="STATE_MARRIED", label="已婚状态", start_year=start_year)
    if "科研" in joined or "课题组" in joined:
        active["STATE_IN_LAB"] = ActiveState(state_id="STATE_IN_LAB", label="课题组科研中", start_year=start_year)
    return LifeState(year=start_year, age=age, objective_fields=objective, active_states=active, history_log=[])


def _conditional_probability(spec: LifeEventSpec, state: LifeState) -> float:
    """计算 P_θ(event | X_y, y)：结合年龄与当前状态动态调整条件概率。"""
    if not (spec.min_age <= state.age <= spec.max_age):
        return 0.0
    active_ids = set(state.active_states.keys())
    if any(req not in active_ids for req in spec.requires_active_states):
        return 0.0
    if any(forb in active_ids for forb in spec.forbids_active_states):
        return 0.0
    past_ids = {e.event_id for e in state.history_log}
    if any(req not in past_ids for req in spec.precedence_requires):
        return 0.0

    prob = spec.base_prob
    # 失业持续越久，再就业概率小幅上升；年龄越高退休概率上升
    if spec.event_id == "EVT_REEMPLOY" and "STATE_UNEMPLOYED" in state.active_states:
        prob = min(0.90, prob + 0.12 * state.active_states["STATE_UNEMPLOYED"].elapsed_years)
    if spec.event_id == "EVT_RETIREMENT" and state.age >= 60:
        prob = min(0.85, prob + 0.25)
    return round(max(0.0, min(1.0, prob)), 4)


def _check_annual_consistency(
    prev_state: LifeState,
    new_state: LifeState,
    expected_year: int,
) -> dict[str, Any]:
    """年度更新后跨年一致性检查：年龄↔年份、历史不可覆盖、持续状态连贯、时间线合法。"""
    issues: list[str] = []
    if new_state.year != expected_year:
        issues.append(f"年份不匹配：期望 {expected_year}，实际 {new_state.year}")
    if new_state.age != prev_state.age + (new_state.year - prev_state.year):
        issues.append(f"年龄增量异常：{prev_state.age} -> {new_state.age}")
    if len(new_state.history_log) < len(prev_state.history_log):
        issues.append("历史事件记录遭到删改")
    else:
        for old_e, new_e in zip(prev_state.history_log, new_state.history_log):
            if old_e.model_dump() != new_e.model_dump():
                issues.append(f"历史事件 {old_e.event_id}@{old_e.year} 被非法改写")
    if "STATE_EMPLOYED" in new_state.active_states and "STATE_UNEMPLOYED" in new_state.active_states:
        issues.append("持续状态冲突：同时处于在职与失业状态")
    return {"passed": not issues, "issues": issues}


def simulate_persona_growth(
    persona: Persona,
    *,
    start_year: int = 2026,
    years: int = 3,
    library_mode: LibraryMode = "academic_stage",
    custom_events: list[LifeEventSpec] | None = None,
    seed: int = 42,
    prob_version: str = "v1.0-scenario",
) -> list[AnnualSnapshot]:
    """执行跨年份 / 跨学业阶段逐年条件抽样与年度画像更新，返回完整年度快照序列。"""
    rng = random.Random(seed)
    events_lib = (
        list(custom_events)
        if custom_events is not None
        else (list(ACADEMIC_STAGE_EVENTS) if library_mode == "academic_stage" else list(GENERIC_LIFECYCLE_EVENTS))
    )

    state = init_life_state(persona, start_year)
    current_persona = persona.model_copy(deep=True)
    snapshots: list[AnnualSnapshot] = []
    signal_counts: dict[str, int] = {}

    for step in range(1, years + 1):
        target_year = start_year + step
        prev_state = state.model_copy(deep=True)
        next_state = state.model_copy(deep=True)
        next_state.year = target_year
        next_state.age = prev_state.age + 1

        # 持续状态跨年保留并递增已持续年数
        for st in next_state.active_states.values():
            st.elapsed_years += 1

        # E_y ~ P_θ(· | X_y, y)：逐个候选事件条件抽样并检查互斥关系
        occurred_this_year: list[OccurredEvent] = []
        occurred_ids_this_year: set[str] = set()
        occurred_before = {e.event_id for e in next_state.history_log}
        for spec in events_lib:
            if any(ex in occurred_ids_this_year for ex in spec.mutually_exclusive_with):
                continue
            if spec.once_only and spec.event_id in occurred_before:
                continue
            prob = _conditional_probability(spec, next_state)
            if prob <= 0.0:
                continue
            if rng.random() < prob:
                ev = OccurredEvent(
                    year=target_year,
                    event_id=spec.event_id,
                    name=spec.name,
                    category=spec.category,
                    conditional_prob=prob,
                    narrative_effect=spec.narrative_effect,
                    parameter_source=spec.parameter_source,
                    is_assumption=spec.is_assumption,
                )
                occurred_this_year.append(ev)
                occurred_ids_this_year.add(spec.event_id)
                next_state.history_log.append(ev)

                # X_{y+1} = F(X_y, E_y)：确定性写入客观字段与持续状态
                for field_name, new_val in spec.affected_objective_fields.items():
                    next_state.objective_fields[field_name] = new_val
                for end_st in spec.ends_active_states:
                    next_state.active_states.pop(end_st, None)
                if spec.is_ongoing_state or spec.event_id in ("EVT_JOB_ENTRY", "EVT_REEMPLOY"):
                    st_id = _state_id_for_event(spec.event_id)
                    next_state.active_states[st_id] = ActiveState(
                        state_id=st_id,
                        label=spec.name,
                        start_year=target_year,
                        expected_end_year=(
                            target_year + max(1, spec.duration_years)
                            if spec.ends_after_duration
                            else None
                        ),
                        elapsed_years=0,
                    )
                if spec.long_term_trait_signal:
                    signal_counts[spec.long_term_trait_signal] = signal_counts.get(spec.long_term_trait_signal, 0) + 1

        # 有明确期限的持续态在当年事件抽样结束后到期清除（当年仍可触发收尾事件，如二战→录取）
        expired_states = [
            sid for sid, st in next_state.active_states.items()
            if st.expected_end_year is not None and target_year >= st.expected_end_year
        ]
        for sid in expired_states:
            next_state.active_states.pop(sid, None)
            if (
                sid == "STATE_IN_LAB"
                and next_state.objective_fields.get("research_status") == "正在参与导师课题组科研训练"
            ):
                next_state.objective_fields["research_status"] = "已完成阶段性导师课题组科研训练"

        # 年度画像更新：客观字段由程序写入；仅更新受事件影响字段；Stable 默认保留
        updated_persona = current_persona.model_copy(deep=True)
        rationale: dict[str, str] = {}
        updated_persona.fixed_layer["simulated_year"] = target_year
        updated_persona.fixed_layer["age"] = f"{next_state.age}岁"
        for field_name, new_val in next_state.objective_fields.items():
            old_val = updated_persona.fixed_layer.get(field_name)
            if old_val != new_val:
                updated_persona.fixed_layer[field_name] = new_val
                if field_name in updated_persona.fields:
                    updated_persona.fields[field_name] = new_val
                rationale[field_name] = f"{target_year}年因事件更新：{', '.join(e.name for e in occurred_this_year)}"

        if occurred_this_year:
            summary_line = "；".join(f"{e.year}年{e.name}（{e.narrative_effect}）" for e in occurred_this_year)
            updated_persona.adaptive_layer["recent_annual_summary"] = summary_line
            rationale["recent_annual_summary"] = summary_line

        # Stable 稳定性边界：仅当同方向长期信号累计 >= 3 次才允许渐进微调（绝不单事件反转！）
        gradual: list[str] = []
        for sig, cnt in signal_counts.items():
            if cnt >= 3 and sig not in (updated_persona.stable_layer.get("gradual_adjustments") or []):
                note = f"经 {cnt} 次同类经历累计，长期倾向渐进微调（信号：{sig}），核心人格方向保持连续"
                gradual.append(note)
                updated_persona.stable_layer.setdefault("gradual_adjustments", []).append(note)

        # 年度一致性检查，若失败则回退到 prev_state 并仅推进年龄与年份
        check = _check_annual_consistency(prev_state, next_state, target_year)
        if not check["passed"]:
            fallback = prev_state.model_copy(deep=True)
            fallback.year = target_year
            fallback.age = prev_state.age + 1
            next_state = fallback
            updated_persona = current_persona.model_copy(deep=True)
            updated_persona.fixed_layer["simulated_year"] = target_year
            updated_persona.fixed_layer["age"] = f"{next_state.age}岁"
            occurred_this_year = []
            check["repaired_by_rollback"] = True

        snapshot = AnnualSnapshot(
            year=target_year,
            age=next_state.age,
            life_state=next_state,
            events_occurred=occurred_this_year,
            persona=updated_persona,
            prob_version=prob_version,
            seed=seed,
            initial_cluster_id=persona.cluster_id,
            original_evidence_person_ids=list(persona.original_evidence_person_ids),
            simulated_future_events=[f"{e.year}:{e.event_id}({e.name})" for e in next_state.history_log],
            updated_fields_rationale=rationale,
            stable_gradual_adjustments=gradual,
            consistency_check=check,
        )
        snapshots.append(snapshot)
        state = next_state
        current_persona = updated_persona

    return snapshots


def handoff_snapshot_to_session(
    snapshot: AnnualSnapshot,
    initial_context: InitialSessionContext | None = None,
) -> tuple[Persona, CharacterEmotionState]:
    """方案 3.5.5：读取某目标年份已校验快照，衔接单次会话逐轮情绪模拟（绝不改写历史）。"""
    session_persona = snapshot.persona.model_copy(deep=True)
    ctx = initial_context or InitialSessionContext()
    emotion_state = CharacterEmotionState(
        role=session_persona.role if session_persona.role in ("student", "teacher") else "generic",
        value=5.0,
        label="平静",
        baseline=5.0,
        initial_context=ctx,
    )
    return session_persona, emotion_state
