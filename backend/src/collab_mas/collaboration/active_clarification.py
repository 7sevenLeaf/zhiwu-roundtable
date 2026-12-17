"""v1.22.3 Proactive Clarification-First Gate (`ActiveClarificationGate`).

When a student asks an underspecified / uncertain planning question (e.g.,
"大三专业排名前 12%，有一段科研项目经历，想规划夏令营与考研保底节奏。"),
this gate intercepts BEFORE blind web search and BEFORE premature generic mentor essays,
and immediately asks concise, structured questions to lock down the missing critical facts:
  - 本科院校与当前专业（school / tier + major）
  - 成绩/排名（when absent）
  - 科研/项目具体方向与产出（when only mentioned vaguely as "一段科研项目经历"）
  - 夏令营意向院校/档次与本校推免资格情况（when asking about 夏令营/保研）
  - 考研/保底目标院校、目标专业与学位类型（学硕/专硕/直博）
  - 秋招/就业岗位与实习情况（when asking about 就业/秋招 without details）

On the student's follow-up turn, the gate merges the original planning goal with the
newly confirmed details and immediately hands off to live WebSearch + Roundtable mentors.
"""
from __future__ import annotations

import re
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field

from ..substrate.world_model import SharedWorldModel

# Queries that clearly ask for personal planning / roadmap / school selection / rhythm
_PLANNING_INTENT_RE = re.compile(
    r"规划|节奏|安排|时间线|路线|方案|怎么选|如何选|怎么准备|如何准备|择校|定位|梯度|"
    r"夏令营|保底|冲刺|双线|适合吗|帮我看看|怎么走|怎么平衡|怎么分配"
)

# Concrete factual / policy / numeric lookup queries that should NOT be blocked by personal clarification
_FACTUAL_POLICY_ONLY_RE = re.compile(
    r"(?:是什么|对应什么|什么科目|考什么科目|科目代码|(?<!\d)408(?!\d)|(?<!\d)306(?!\d)|"
    r"报考点|考点|必须交|是否需要提交|成绩单|在读证明|公费师范|在读研究生|"
    r"单独划线|单独排名|需要加试|加试.*?吗|报名截止|具体分数线|复试分数线是多少|招收多少人|招生名额|"
    r"学费多少|简章公布了吗|国家线是多少)"
)

# Explicit opt-out if user prefers general advice without answering clarifying questions
_OPT_OUT_CLARIFY_RE = re.compile(
    r"先给通用|先大概讲|暂不确定先|不用问了|直接帮我|先按这些|随便推荐|先给个框架"
)

# Vague research mention without concrete topic or deliverable
_VAGUE_RESEARCH_RE = re.compile(
    r"(?:一段|有个|做过|有|参加过|参与过)?(?:科研项目|科研经历|项目经历|科研背景|课题经历|实验室经历)"
)
_CONCRETE_RESEARCH_OUTPUT_RE = re.compile(
    r"(?:论文|SCI|EI|CCF|核心期刊|一作|二作|在投|录用|发表|专利|软著|竞赛|国奖|省奖|蓝桥杯|ACM|数学建模|"
    r"GitHub|开源|复现|基准|实验指标|多模态|大模型|RAG|LLM|VLM|NLP|CV|GNN|联邦学习|强化学习|知识图谱|图神经网络|"
    r"扩散模型|具身智能|自动驾驶|推荐系统|量化|计量|肿瘤|芯片|FPGA|SLAM|嵌入式)"
    , re.I
)

# Summer camp / Baoyan & Kaoyan intent cues
_SUMMER_CAMP_RE = re.compile(r"夏令营|保研|推免|预推免")
_BAOYAN_ELIGIBILITY_RE = re.compile(r"稳拿推免|有推免|有保研名额|稳保|保研边缘|没保研资格|无推免|已经拿到推免|公示推免|推免资格")
_KAOYAN_TARGET_RE = re.compile(r"考研|保底|择校|跨考|二战|读研|考博|申博")
_TARGET_TIER_CUE_RE = re.compile(r"(?:冲刺?|目标|考|申|去|保底|看|选).{0,6}(?:清北|华五|C9|985|211|双一流|双非|本省|本校|一线|江浙沪|北京|上海|深圳|广州|杭州|南京|武汉|成都|西安)")
_DEGREE_CUE_RE = re.compile(r"学硕|专硕|直博|硕博连读|非全日制|非全|全日制|博士")
_SCHOOL_TIER_IN_TEXT_RE = re.compile(r"985|211|双一流|双非一本|双非|普通一本|一本|二本|三本|民办|独立学院|中外合作|本校")
_ACADEMIC_RECORD_IN_TEXT_RE = re.compile(r"均分|绩点|GPA|排名|前\s*\d|年级第|专业第", re.I)
_JOB_TRACK_RE = re.compile(r"秋招|校招|找工作|投简历|直接工作|双线.{0,6}就业")
_JOB_DETAIL_RE = re.compile(r"开发|算法|后端|前端|测试|产品|运维|硬件|芯片|quant|实习|大厂|国企|央企|银行|选调|考公", re.I)


class MissingInfoSlot(BaseModel):
    """Single missing critical decision slot detected by ActiveClarificationGate."""

    model_config = ConfigDict(extra="forbid")

    slot_key: str
    title: str
    question: str


class ClarificationFieldSpec(BaseModel):
    """Typed interactive clarification input widget (iPhone vertical wheel picker vs text box vs multi-select)."""

    model_config = ConfigDict(extra="forbid")

    field_id: str
    label: str
    input_kind: Literal["wheel", "text", "multi_select"]
    options: list[str] = Field(default_factory=list)
    default_value: str = ""
    placeholder: str = ""
    unit: str = ""
    hint: str = ""


class ClarificationAssessment(BaseModel):
    """Structured output of ActiveClarificationGate."""

    model_config = ConfigDict(extra="forbid")

    needs_clarification: bool = False
    reason: str = ""
    missing_slots: list[MissingInfoSlot] = Field(default_factory=list)
    widgets: list[ClarificationFieldSpec] = Field(default_factory=list)
    clarification_message: str = ""
    quick_reply_templates: list[str] = Field(default_factory=list)
    merged_from_pending: bool = False


def build_clarification_widget_catalog() -> dict[str, ClarificationFieldSpec]:
    """Reusable catalog mapping every quantifiable field to an iPhone-style wheel and non-quantifiable field to text."""
    gpa_opts = ["暂不填", *[f"{v / 20:.2f}" for v in range(40, 81)]]  # 2.00 .. 4.00 step 0.05
    rank_opts = [
        "暂不填", "前 1%", "前 3%", "前 5%", "前 8%", "前 10%", "前 12%",
        "前 15%", "前 20%", "前 25%", "前 30%", "前 40%", "前 50%", "50% 以后",
    ]
    term_opts = [
        "暂不填",
        "大一上学期", "大一下学期", "大二上学期", "大二下学期",
        "大三上学期", "大三下学期", "大四上学期", "大四下学期",
        "已毕业·一战", "已毕业·二战/三战", "研一", "研二",
    ]
    cet_opts = ["未考", *[str(s) for s in range(380, 711, 10)]]
    tem8_opts = ["未考", "未通过", "合格 (60-69)", "良好 (70-79)", "优秀 (80+)"]
    ielts_opts = ["未考", *[f"{v / 2:.1f}" for v in range(10, 19)]]  # 5.0 .. 9.0 step 0.5
    toefl_opts = ["未考", *[str(s) for s in range(60, 121, 2)]]
    progress_opts = ["暂不填", "刚起步 (0-10%)", "一轮基础 (20-30%)", "一轮过半 (40-50%)", "一轮收尾 (60-70%)", "二轮强化 (80%)", "真题冲刺 (90%+)"]
    mock_total_opts = ["暂未模考", *[str(s) for s in range(240, 441, 5)]]
    mock_150_opts = ["暂未模考", *[str(s) for s in range(50, 151, 5)]]
    mock_100_opts = ["暂未模考", *[str(s) for s in range(30, 101, 2)]]

    return {
        "background_school": ClarificationFieldSpec(
            field_id="background_school", label="目前就读院校", input_kind="text",
            placeholder="例如：东北大学 / 双非一本 / 某211", hint="写校名即可自动识别高校层次",
        ),
        "major": ClarificationFieldSpec(
            field_id="major", label="本科专业", input_kind="text",
            placeholder="例如：软件工程 / 计算机科学与技术",
        ),
        "gpa": ClarificationFieldSpec(
            field_id="gpa", label="当前绩点 (GPA)", input_kind="wheel",
            options=gpa_opts, default_value="暂不填", unit="GPA", hint="上下滑动选择",
        ),
        "rank_pct": ClarificationFieldSpec(
            field_id="rank_pct", label="专业排名百分比", input_kind="wheel",
            options=rank_opts, default_value="暂不填", hint="上下滑动选择",
        ),
        "grade_detail": ClarificationFieldSpec(
            field_id="grade_detail", label="当前学期", input_kind="wheel",
            options=term_opts, default_value="暂不填", hint="上下滑动选择",
        ),
        "study_progress": ClarificationFieldSpec(
            field_id="study_progress", label="当前复习进度", input_kind="wheel",
            options=progress_opts, default_value="暂不填", hint="上下滑动选择",
        ),
        "mock_total_score": ClarificationFieldSpec(
            field_id="mock_total_score", label="考研模考总分", input_kind="wheel",
            options=mock_total_opts, default_value="暂未模考", unit="分",
        ),
        "mock_math_score": ClarificationFieldSpec(
            field_id="mock_math_score", label="数学模考分数", input_kind="wheel",
            options=mock_150_opts, default_value="暂未模考", unit="分",
        ),
        "mock_408_score": ClarificationFieldSpec(
            field_id="mock_408_score", label="专业课/408 模考分数", input_kind="wheel",
            options=mock_150_opts, default_value="暂未模考", unit="分",
        ),
        "mock_english_score": ClarificationFieldSpec(
            field_id="mock_english_score", label="考研英语模考分数", input_kind="wheel",
            options=mock_100_opts, default_value="暂未模考", unit="分",
        ),
        "cet4_score": ClarificationFieldSpec(
            field_id="cet4_score", label="英语四级 (CET-4)", input_kind="wheel",
            options=cet_opts, default_value="未考", unit="分",
        ),
        "cet6_score": ClarificationFieldSpec(
            field_id="cet6_score", label="英语六级 (CET-6)", input_kind="wheel",
            options=cet_opts, default_value="未考", unit="分",
        ),
        "tem8_score": ClarificationFieldSpec(
            field_id="tem8_score", label="英语专八 (TEM-8)", input_kind="wheel",
            options=tem8_opts, default_value="未考",
        ),
        "ielts_score": ClarificationFieldSpec(
            field_id="ielts_score", label="雅思 (IELTS) 总分", input_kind="wheel",
            options=ielts_opts, default_value="未考", unit="分",
        ),
        "toefl_score": ClarificationFieldSpec(
            field_id="toefl_score", label="托福 (TOEFL) 总分", input_kind="wheel",
            options=toefl_opts, default_value="未考", unit="分",
        ),
        "target_summer_camp": ClarificationFieldSpec(
            field_id="target_summer_camp", label="目标夏令营/推免院校", input_kind="text",
            placeholder="例如：浙大软院、复旦CS、哈工大夏令营",
        ),
        "certificate_or_proof": ClarificationFieldSpec(
            field_id="certificate_or_proof", label="需考证书/竞赛或证明材料", input_kind="text",
            placeholder="例如：CCF-CSP 300+ / 蓝桥杯国奖 / 在读排名证明",
        ),
        "research_detail": ClarificationFieldSpec(
            field_id="research_detail", label="科研/项目方向与产出", input_kind="text",
            placeholder="例如：多智能体 RAG 方向，有开源代码/在投论文",
        ),
        "target_schools": ClarificationFieldSpec(
            field_id="target_schools", label="目标院校与专业方向", input_kind="text",
            placeholder="例如：华五 / 东北大学计算机学硕 / 211专硕",
        ),
        "completed_courses": ClarificationFieldSpec(
            field_id="completed_courses", label="已修核心课程", input_kind="text",
            placeholder="例如：数据结构、操作系统、概率论、机器学习",
            hint="用于评估先修依赖、课程取舍与科研入门基础",
        ),
        "available_weekly_hours": ClarificationFieldSpec(
            field_id="available_weekly_hours", label="每周可用时间", input_kind="wheel",
            options=["暂不填", *[f"{h}小时/周" for h in range(4, 42, 2)]],
            default_value="暂不填", unit="小时/周", hint="上下滑动选择每周可稳定投入的课外时长",
        ),
    }


_PROGRESS_QUERY_RE = re.compile(r"复习|备考|模考|模拟考|能考上吗|来得及|提分|冲刺|刷题|进度|真题|408|数学")
_OVERSEAS_LANG_RE = re.compile(r"出国|留学|海外|港三|港新|英国|美国|新加坡|雅思|托福|语言成绩")
_FOREIGN_MAJOR_RE = re.compile(r"英语专业|翻译|外语|外国语|专八|专四|MTI")
_PROOF_CAMP_RE = re.compile(r"夏令营|保研|推免|预推免|证明|证书|四级|六级|英语门槛|过线")
_NEGATED_TRACK_SPAN_RE = re.compile(
    r"(?:放弃|不打算|不想|不再|不考虑|无望|没戏|保不了|别|不走|不报|不申|不先|不直接)[^，。！？；;\n]{0,6}"
    r"(?:保研|推免|夏令营|预推免|考研|统考|直博|读博|出国|留学|海外|秋招|就业|工作|找工作)"
    r"|(?:保研|推免|考研|就业|出国)[^，。！？；;\n]{0,4}(?:放弃|没戏|无望|无缘|不考虑|不了|算了)"
    r"|不保研|不考研|不读博|不就业|不出国|不留学"
)


def _strip_negated_tracks(raw: str) -> str:
    """Remove negated track spans so abandoned paths ('放弃保研'/'不打算就业') never trigger clarifying slots or widgets."""
    return _NEGATED_TRACK_SPAN_RE.sub(" ", raw or "")


def detect_dynamic_clarification_widgets(
    raw_message: str,
    world: SharedWorldModel,
) -> list[ClarificationFieldSpec]:
    """Detect missing quantifiable (wheel) & non-quantifiable (text) fields on ANY turn in dialogue."""
    raw = (raw_message or "").strip()
    if not raw or _OPT_OUT_CLARIFY_RE.search(raw):
        return []
    positive_raw = _strip_negated_tracks(raw)
    ledger = world.context_ledger if isinstance(world.context_ledger, dict) else {}
    catalog = build_clarification_widget_catalog()
    picked_ids: list[str] = []

    def _add(fid: str) -> None:
        if fid in catalog and fid not in picked_ids:
            picked_ids.append(fid)

    # 1) Study progress & mock exam scores (quantifiable wheels!)
    if _PROGRESS_QUERY_RE.search(positive_raw):
        if not ledger.get("study_progress"):
            _add("study_progress")
        mocks = ledger.get("mock_scores") if isinstance(ledger.get("mock_scores"), dict) else {}
        if not mocks:
            if re.search(r"数学|模考|模拟考|全科|总分", positive_raw):
                _add("mock_math_score")
            if re.search(r"408|专业课|模考|模拟考|全科", positive_raw):
                _add("mock_408_score")
            if re.search(r"考研英语|英语一|英语二|全科", positive_raw):
                _add("mock_english_score")

    # 2) Summer camp / Baoyan / certificates / CET-4 & CET-6 (strictly on non-negated text!)
    if _PROOF_CAMP_RE.search(positive_raw):
        if ledger.get("cet4_score") is None and re.search(r"四级|四六级|CET-?4", positive_raw, re.I):
            _add("cet4_score")
        if ledger.get("cet6_score") is None:
            _add("cet6_score")
        if not ledger.get("target_summer_camps") and _SUMMER_CAMP_RE.search(positive_raw):
            _add("target_summer_camp")
        if not ledger.get("certificates_needed"):
            _add("certificate_or_proof")

    # 3) Overseas / IELTS / TOEFL (strictly on non-negated text!)
    if _OVERSEAS_LANG_RE.search(positive_raw):
        if ledger.get("ielts_score") is None:
            _add("ielts_score")
        if ledger.get("toefl_score") is None:
            _add("toefl_score")

    # 4) Foreign language major -> TEM-8 wheel
    if _FOREIGN_MAJOR_RE.search(raw) and not ledger.get("tem8_score"):
        _add("tem8_score")

    # 4b) Course selection / research onboarding / practice planning -> completed_courses & available_weekly_hours
    if re.search(r"选课|退课|课程取舍|先修课|培养方案|科研入门|进组|读论文|复现|实践安排|实习|时间分配", positive_raw):
        if not ledger.get("completed_courses") and not (world.profile.completed_courses):
            _add("completed_courses")
        if ledger.get("available_weekly_hours") is None and world.profile.available_weekly_hours is None:
            _add("available_weekly_hours")

    # 5) Missing core identity slots on fresh session (respect both context_ledger and confirmed world.profile)
    prof = world.profile
    slot_ev = world.slot_evidence or {}
    trust_prof = not bool(world.profile_seeded_from_twin)
    has_bg_school = bool(
        ledger.get("background_school")
        or ledger.get("school_tier")
        or (trust_prof and prof.school_tier)
        or "school_tier" in slot_ev
    )
    has_major = bool(ledger.get("major") or (trust_prof and prof.major) or "major" in slot_ev)
    has_academic = (
        ledger.get("gpa") is not None
        or ledger.get("rank_pct") is not None
        or ledger.get("avg_score") is not None
        or (trust_prof and (prof.gpa is not None or prof.rank_pct is not None or prof.avg_score is not None))
        or any(k in slot_ev for k in ("gpa", "rank_pct", "avg_score"))
    )
    if not has_bg_school:
        _add("background_school")
    if not has_major:
        _add("major")
    if not has_academic:
        _add("gpa")
        _add("rank_pct")

    # Preserve a balanced mix of quantifiable wheels (<=4) AND non-quantifiable text inputs (<=2)
    wheels = [catalog[fid] for fid in picked_ids if catalog[fid].input_kind == "wheel"][:4]
    texts = [catalog[fid] for fid in picked_ids if catalog[fid].input_kind != "wheel"][:2]
    return [*wheels, *texts]


def assess_proactive_clarification(
    *,
    raw_message: str,
    world: SharedWorldModel,
    query_decomposition: dict[str, Any] | None = None,
    confirmed_slot_updates: dict[str, Any] | None = None,
) -> ClarificationAssessment:
    """Decide whether to proactively ask clarifying questions BEFORE web search and mentor discussion."""
    raw = (raw_message or "").strip()
    if not raw:
        return ClarificationAssessment(needs_clarification=False, reason="empty_message")

    # Never trap the user in repeated clarification loops or interrupt ongoing multi-turn sessions
    if world.clarification_done or world.clarification_pending or world.turn_count > 1:
        return ClarificationAssessment(needs_clarification=False, reason="clarification_already_handled")

    if _OPT_OUT_CLARIFY_RE.search(raw):
        return ClarificationAssessment(needs_clarification=False, reason="user_opted_out_clarification")

    # Do not interrupt pure factual / policy / numeric lookup questions
    has_planning_intent = bool(_PLANNING_INTENT_RE.search(raw))
    if _FACTUAL_POLICY_ONLY_RE.search(raw) and not has_planning_intent:
        return ClarificationAssessment(needs_clarification=False, reason="factual_policy_lookup")
    if not has_planning_intent:
        return ClarificationAssessment(needs_clarification=False, reason="non_planning_query")

    decomp = query_decomposition or {}
    updates = confirmed_slot_updates or {}
    slot_ev = world.slot_evidence or {}
    seeded_only = bool(world.profile_seeded_from_twin)

    active_schools = [str(s) for s in (decomp.get("active_target_schools") or []) if s]
    bg_schools = [str(s) for s in (decomp.get("background_schools") or []) if s]
    colleges = [str(c) for c in (decomp.get("target_colleges") or []) if c]
    advisors = [str(a) for a in (decomp.get("target_advisors") or []) if a]
    research_topics = [str(r) for r in (decomp.get("research_topics") or []) if r]
    degree_types = [str(d) for d in (decomp.get("degree_types") or []) if d]

    # Trust explicit session profile (or direct caller profile), but do NOT trust stale cross-session twin seed
    # unless the user actually re-confirmed the slot in THIS session!
    has_school_confirmed = bool(
        bg_schools
        or _SCHOOL_TIER_IN_TEXT_RE.search(raw)
        or "school_tier" in slot_ev
        or "school_tier" in updates
        or (not seeded_only and bool(world.profile.school_tier))
    )
    major_in_raw = bool(
        re.search(
            r"计算机|软件工程|人工智能|电子信息|控制|通信|自动化|机械|临床医学|口腔|金融|法硕|法学|"
            r"统计|数据科学|网络安全|物联网|集成电路|微电子|材料科学与工程|材料工程|材料物理|材料化学|材料学|高分子材料|新能源材料|材料(?:专业|类|学院|系|方向)|电气|经济|心理|新闻|会计|建筑|土木|数学|物理|化学|生物",
            raw,
        )
    )
    has_major_confirmed = bool(
        major_in_raw
        or colleges
        or "major" in slot_ev
        or "major" in updates
        or (not seeded_only and bool(world.profile.major))
    )
    has_academic_record = bool(
        _ACADEMIC_RECORD_IN_TEXT_RE.search(raw)
        or any(k in slot_ev or k in updates for k in ("avg_score", "gpa", "rank_pct"))
        or (
            not seeded_only
            and (
                world.profile.avg_score is not None
                or world.profile.gpa is not None
                or world.profile.rank_pct is not None
            )
        )
    )

    # If the user already named a concrete target school + advisor or concrete target school + college + degree + research,
    # they are asking a targeted fit question — do NOT block them!
    if active_schools and (advisors or (colleges and degree_types and research_topics)):
        return ClarificationAssessment(needs_clarification=False, reason="concrete_target_and_facet_specified")

    missing: list[MissingInfoSlot] = []

    # 1) 本科院校与当前专业
    if not has_school_confirmed and not has_major_confirmed:
        missing.append(
            MissingInfoSlot(
                slot_key="undergrad_school_and_major",
                title="本科院校与当前专业",
                question="你目前就读哪所学校（或 985 / 211 / 双非一本 / 二本档位），本科是什么专业？",
            )
        )
    elif not has_school_confirmed:
        missing.append(
            MissingInfoSlot(
                slot_key="undergrad_school",
                title="本科院校与层次",
                question="你目前就读哪所学校（或 985 / 211 / 双非一本 / 二本档位）？",
            )
        )
    elif not has_major_confirmed:
        missing.append(
            MissingInfoSlot(
                slot_key="current_major",
                title="本科当前专业",
                question="你目前本科是什么专业，是否打算本专业深造还是跨考？",
            )
        )

    # 2) 成绩/年级背景
    if not has_academic_record:
        missing.append(
            MissingInfoSlot(
                slot_key="academic_record",
                title="年级与成绩排名",
                question="你目前大几，均分 / GPA 或专业排名大概是多少？",
            )
        )

    # 3) 模糊科研/项目经历补问
    if _VAGUE_RESEARCH_RE.search(raw) and not research_topics and not _CONCRETE_RESEARCH_OUTPUT_RE.search(raw):
        missing.append(
            MissingInfoSlot(
                slot_key="research_detail",
                title="科研项目具体经历",
                question="你提到的科研项目具体是什么研究方向？目前是否有论文、竞赛、专利或可展示的代码/实验成果？",
            )
        )

    # 4) 夏令营 / 保研意向与推免资格补问 (strictly ignore negated 保研/夏令营!)
    positive_raw = _strip_negated_tracks(raw)
    mentions_camp = bool(_SUMMER_CAMP_RE.search(positive_raw))
    has_target_school_or_tier = bool(active_schools or _TARGET_TIER_CUE_RE.search(raw))
    if mentions_camp:
        has_baoyan_elig = bool(_BAOYAN_ELIGIBILITY_RE.search(raw))
        if not has_target_school_or_tier or not has_baoyan_elig:
            missing.append(
                MissingInfoSlot(
                    slot_key="summer_camp_target",
                    title="夏令营意向与推免资格",
                    question="你打算申请哪些学校或档位的夏令营（如清北华五 / 中坚 985 / 211）？按目前排名，你们学院往年是稳拿推免名额还是处于保研边缘？",
                )
            )

    # 5) 考研 / 保底目标院校、专业与学位类型补问 (strictly ignore negated 考研!)
    mentions_kaoyan = bool(_KAOYAN_TARGET_RE.search(positive_raw))
    has_degree = bool(degree_types or _DEGREE_CUE_RE.search(raw))
    if mentions_kaoyan and (not has_target_school_or_tier or (not has_degree and not has_school_confirmed)):
        if not has_target_school_or_tier and not has_degree:
            q_ky = "考研（或保底）方面，你意向考什么学校（或目标地区/档位）、什么专业，以及更偏向学硕、专硕还是直博？"
        elif not has_target_school_or_tier:
            q_ky = "考研（或保底）方面，你意向考哪所学校（或目标档位/地区）以及什么专业？"
        else:
            q_ky = "考研（或保底）方面，你更偏向学硕、专硕还是直博？"
        missing.append(
            MissingInfoSlot(
                slot_key="postgrad_target_spec",
                title="考研目标院校、专业与研究生类型",
                question=q_ky,
            )
        )

    # 6) 秋招/就业细节补问（仅在同时缺核心画像且未否定就业时补充）
    if _JOB_TRACK_RE.search(positive_raw) and not _JOB_DETAIL_RE.search(raw) and len(missing) >= 1:
        missing.append(
            MissingInfoSlot(
                slot_key="job_target_spec",
                title="就业/秋招意向",
                question="秋招/就业方面，你意向什么岗位方向、目标城市，以及目前是否有相关实习？",
            )
        )

    # Trigger threshold: require >= 2 missing critical slots (or combined undergrad_school_and_major missing)
    # so concrete queries like "双非一本大三计算机，均分84，对比考研211与秋招" proceed immediately without friction!
    has_core_identity_missing = any(s.slot_key == "undergrad_school_and_major" for s in missing)
    should_clarify = (len(missing) >= 2) or has_core_identity_missing

    if not should_clarify:
        return ClarificationAssessment(
            needs_clarification=False,
            reason="sufficient_context_for_roundtable",
            missing_slots=missing,
        )

    # Render concise, direct, zero-filler clarifying message
    topic_desc = (
        "夏令营与考研保底节奏" if (mentions_camp and mentions_kaoyan)
        else ("夏令营与推免规划" if mentions_camp else ("考研择校与备考规划" if mentions_kaoyan else "升学规划"))
    )
    lines = [
        f"为了给你制定贴合实际情况的{topic_desc}（避免泛泛而谈），先向你确认几个关键信息：",
    ]
    for idx, slot in enumerate(missing, start=1):
        lines.append(f"{idx}. **{slot.title}**：{slot.question}")
    lines.append("直接按上面几项补充一句（还没定好的也可以说明），我马上结合你的真实背景给出分阶段节奏与精准院校方案。")

    # Quick-fill reply templates so user can reply with 1 click or edit rapidly
    quick_replies: list[str] = []
    if mentions_camp and mentions_kaoyan:
        quick_replies = [
            "我是普通211计算机专业，做大模型应用暂无二作，前12%保研边缘，夏令营想冲中坚985，考研保底本省211专硕",
            "我是985电子信息专业，做视觉检测有一篇在投论文，稳拿推免想冲华五夏令营，考研保底本校学硕",
            "我是双非一本软件工程，做后端工程项目无科研论文，可能拿不到推免，想了解夏令营试水和211专硕考研怎么排",
        ]
    elif mentions_kaoyan:
        quick_replies = [
            "我是双非一本计算机大三，均分85，想考江浙沪211计算机专硕，希望稳妥上岸",
            "我是普通211经管大三，均分84，打算跨考应用统计专硕，意向北京或上海",
            "我是985工科大三，均分83，在学硕读博和专硕直接就业之间犹豫",
        ]
    else:
        quick_replies = [
            "我是211计算机大三，排名前10%，做过人工智能方向项目，想申985学硕夏令营",
            "我是双非一本大三，均分86，想对比考研211专硕和直接秋招就业",
        ]

    widgets = detect_dynamic_clarification_widgets(raw, world)
    return ClarificationAssessment(
        needs_clarification=True,
        reason=f"missing_{len(missing)}_critical_planning_slots",
        missing_slots=missing,
        widgets=widgets,
        clarification_message="\n\n".join(lines),
        quick_reply_templates=quick_replies,
    )
