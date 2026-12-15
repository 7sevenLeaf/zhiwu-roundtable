"""v1.22.4 Supercharged Context Memory & Profile Extraction Bot (`ContextMemoryBot`).

Solves multi-turn context loss, stale cross-session StudentTwin contamination,
missing university->tier & college->major inference, GPA/grade-detail parsing,
and target university group expansion (e.g. 华五 -> 复旦/上交/浙大/南大/中科大).

Maintains a rich persistent `context_ledger` on `SharedWorldModel` that feeds
SearchBot, SupervisorBot, every Roundtable Mentor, and FollowUpBot so even a
2-character follow-up ("考研") retains 100% of the student's confirmed context.
"""
from __future__ import annotations

import re
from typing import Any

from pydantic import BaseModel, ConfigDict, Field

from ..substrate.world_model import SharedWorldModel, StudentProfileState
from .admissions_hierarchy import classify_university_tier
from .query_decomposer import (
    CompoundQueryPlan,
    decompose_compound_query,
    extract_clean_school_names,
)

# Complete 39 Project-985 universities -> tier "985"
UNIVERSITIES_985: frozenset[str] = frozenset({
    "清华大学", "北京大学", "复旦大学", "上海交通大学", "浙江大学", "南京大学",
    "中国科学技术大学", "哈尔滨工业大学", "西安交通大学", "中国人民大学", "北京航空航天大学",
    "北京理工大学", "北京师范大学", "南开大学", "天津大学", "大连理工大学", "东北大学",
    "吉林大学", "同济大学", "华东师范大学", "东南大学", "厦门大学", "山东大学", "中国海洋大学",
    "武汉大学", "华中科技大学", "湖南大学", "中南大学", "中山大学", "华南理工大学",
    "四川大学", "电子科技大学", "重庆大学", "西北工业大学", "西北农林科技大学", "兰州大学",
    "中国农业大学", "中央民族大学", "国防科技大学",
})

# Representative Project-211 / top 双一流 non-985 universities -> tier "211"
UNIVERSITIES_211: frozenset[str] = frozenset({
    "北京邮电大学", "北京科技大学", "北京交通大学", "北京化工大学", "北京工业大学",
    "北京林业大学", "北京中医药大学", "北京外国语大学", "对外经济贸易大学", "中央财经大学",
    "中国政法大学", "中国传媒大学", "上海财经大学", "上海外国语大学", "上海大学", "东华大学",
    "华东理工大学", "苏州大学", "南京航空航天大学", "南京理工大学", "南京师范大学", "河海大学",
    "江南大学", "中国矿业大学", "中国药科大学", "南京农业大学", "合肥工业大学", "安徽大学",
    "福州大学", "南昌大学", "郑州大学", "武汉理工大学", "华中师范大学", "华中农业大学",
    "中南财经政法大学", "中国地质大学", "湖南师范大学", "暨南大学", "华南师范大学", "广西大学",
    "海南大学", "西南大学", "西南交通大学", "西南财经大学", "四川农业大学", "贵州大学",
    "云南大学", "西北大学", "西安电子科技大学", "陕西师范大学", "长安大学", "太原理工大学",
    "内蒙古大学", "辽宁大学", "大连海事大学", "东北师范大学", "东北林业大学", "东北农业大学",
    "哈尔滨工程大学", "延边大学", "青海大学", "宁夏大学", "新疆大学", "石河子大学",
    "西藏大学", "中国石油大学", "华北电力大学", "河北工业大学", "中国科学院大学",
    "南方科技大学", "上海科技大学",
})

# College / Department name -> canonical major inference (when student writes "东北大学软件学院本科生")
COLLEGE_TO_MAJOR: dict[str, str] = {
    "软件学院": "软件工程",
    "软件工程学院": "软件工程",
    "计算机学院": "计算机科学与技术",
    "计算机科学与技术学院": "计算机科学与技术",
    "计算机科学与工程学院": "计算机科学与技术",
    "人工智能学院": "人工智能",
    "信息科学与工程学院": "电子信息",
    "信息工程学院": "电子信息",
    "电子信息学院": "电子信息",
    "电子工程学院": "电子信息",
    "网络安全学院": "网络安全",
    "网络空间安全学院": "网络空间安全",
    "数据科学学院": "数据科学",
    "集成电路学院": "集成电路",
    "微电子学院": "微电子",
    "自动化学院": "自动化",
    "控制科学与工程学院": "控制工程",
    "机械工程学院": "机械工程",
    "电气工程学院": "电气工程",
    "材料科学与工程学院": "材料科学与工程",
    "数学学院": "数学",
    "数学与统计学院": "统计学",
    "物理学院": "物理学",
    "化学学院": "化学",
    "生命科学学院": "生命科学",
    "临床医学院": "临床医学",
    "医学院": "临床医学",
    "药学院": "药学",
    "经济学院": "经济学",
    "经济与管理学院": "经济学",
    "经管学院": "经济学",
    "金融学院": "金融",
    "管理学院": "管理学",
    "商学院": "工商管理",
    "法学院": "法学",
    "新闻与传播学院": "新闻传播",
    "心理学院": "心理学",
    "外国语学院": "外国语言文学",
    "建筑学院": "建筑学",
    "土木工程学院": "土木工程",
}

# Target university group expansions (for accurate SearchBot queries & mentor positioning!)
TARGET_GROUP_EXPANSIONS: dict[str, dict[str, Any]] = {
    "华五": {
        "label": "华五（复旦/上交/浙大/南大/中科大）",
        "members": ["复旦大学", "上海交通大学", "浙江大学", "南京大学", "中国科学技术大学"],
        "search_anchor": "复旦 上交 浙大 南大 中科大",
    },
    "清北": {
        "label": "清北（清华/北大）",
        "members": ["清华大学", "北京大学"],
        "search_anchor": "清华大学 北京大学",
    },
    "C9": {
        "label": "C9高校联盟",
        "members": ["清华大学", "北京大学", "复旦大学", "上海交通大学", "浙江大学", "南京大学", "中国科学技术大学", "哈尔滨工业大学", "西安交通大学"],
        "search_anchor": "C9 顶尖985",
    },
    "中坚九校": {
        "label": "中坚九校（武大/华科/中山/川大/厦大/同济/天大/南开/北航等）",
        "members": ["武汉大学", "华中科技大学", "中山大学", "四川大学", "厦门大学", "同济大学", "天津大学"],
        "search_anchor": "中坚985 武大 华科 中山",
    },
    "两电一邮": {
        "label": "两电一邮（成电/西电/北邮）",
        "members": ["电子科技大学", "西安电子科技大学", "北京邮电大学"],
        "search_anchor": "电子科技大学 西安电子科技大学 北京邮电大学",
    },
}

_TARGET_GROUP_RE = re.compile(r"(华五|清北|C9|中坚九校|两电一邮|顶尖985|中坚985|末流985)", re.I)
_NEG_GROUP_BEFORE_RE = re.compile(
    r"(?:不想考|不考|不去|不申|不报|不要|放弃|不再考|不再考虑|不打算考|不打算去|排除|换掉|不考虑|算了不考|别考|别考虑|不冲|不选)[\u4e00-\u9fff]{0,4}$"
)
_NEG_GROUP_AFTER_RE = re.compile(
    r"^(?:以外|之外|"
    r"(?:我|本人|自己)?(?:都|也|已经|现在|暂时|先|基本|实在)?"
    r"(?:算了(?=$|[，,。；;！!？?吧啊])|不想考了?|不打算考了?|不准备考了?|不考了?|不去了?|不报了?|不申了?|不选了?|放弃了?|不再考虑了?|不考虑了?|不冲了?|排除了?|排掉了?|换掉了?|划掉了?|pass掉))",
    re.I,
)
_GOAL_SWITCH_CUE_RE = re.compile(
    r"不想|不再|放弃|改考|改成|换成|换到|转向|改为|只想考|决定考|现在想考|改主意|目标改"
)
_TARGET_MAJOR_RE = re.compile(
    r"(?:想考|报考|改考|考取|冲刺|申请|目标(?:是|为)?)"
    r"(?:[\u4e00-\u9fffA-Za-z0-9]{0,12}?的?)?"
    r"(计算机科学与技术|计算机科学|计算机|软件工程|软件|人工智能|AI|电子信息|控制工程|通信工程|自动化|机械工程|临床医学|金融|法硕|统计学|数据科学|网络安全|网络空间安全|集成电路|微电子|材料科学与工程|材料工程|材料物理|材料化学|材料学|高分子材料|无机非金属材料|功能材料|新能源材料|复合材料|材料(?:专业|类|学院|系|方向)|电气|经济学|心理学|新闻传播)(?:专业|方向|专硕|学硕)?"
)
_CET4_RE = re.compile(r"(?:英语)?(?:四级|CET-?4)\s*(?:考了|过了|刷到了?|考到了?|提到了?|涨到了?|达到了?|分数|成绩|是|为|[:：])?\s*([2-7]\d{2})(?!\d)", re.I)
_CET6_RE = re.compile(r"(?:英语)?(?:六级|CET-?6)\s*(?:考了|过了|刷到了?|考到了?|提到了?|涨到了?|达到了?|分数|成绩|是|为|[:：])?\s*([2-7]\d{2})(?!\d)", re.I)
_TEM8_RE = re.compile(r"(?:英语)?(?:专八|TEM-?8)\s*(?:考了|过了|成绩|等级|是|为|[:：])?\s*(优秀|良好|合格|未通过|未考|[5-9]\d)", re.I)
_IELTS_RE = re.compile(r"(?:雅思|IELTS)\s*(?:考了|刷到了?|考到了?|提到了?|涨到了?|达到了?|总分|分数|成绩|是|为|[:：])?\s*([4-9](?:\.[05])?)(?![\d.])", re.I)
_TOEFL_RE = re.compile(r"(?:托福|TOEFL)\s*(?:考了|刷到了?|考到了?|提到了?|涨到了?|达到了?|总分|分数|成绩|是|为|[:：])?\s*(1[0-2]\d|[5-9]\d)(?!\d)", re.I)
_STUDY_PROGRESS_RE = re.compile(
    r"(?:复习(?:进度|完成了?|大概)?|备考进度)\s*(?:目前|现在|大概|约|[:：]|是|为)?\s*(\d{1,3}%|刚开始|刚起步|一轮基础|一轮过半|一轮收尾|一轮复习|二轮强化|真题冲刺|冲刺阶段|刷真题中)"
)
_MOCK_SCORE_PATTERNS: tuple[tuple[str, re.Pattern[str]], ...] = (
    ("总分", re.compile(r"(?:模考总分|模拟考总分|总分模考|考研模考)\s*(?:大概|约|考了|是|为|[:：])?\s*([2-4]\d{2})(?!\d)")),
    ("数学", re.compile(r"(?:数学(?:一|二|三)?模考|模考数学(?:一|二|三)?)\s*(?:大概|约|考了|是|为|[:：])?\s*(1[0-5]\d|[4-9]\d)(?!\d)")),
    ("专业课/408", re.compile(r"(?:(?:408|专业课)模考|模考(?:408|专业课))\s*(?:大概|约|考了|是|为|[:：])?\s*(1[0-5]\d|[4-9]\d)(?!\d)")),
    ("英语", re.compile(r"(?:(?:考研)?英语(?:一|二)?模考|模考英语(?:一|二)?)\s*(?:大概|约|考了|是|为|[:：])?\s*(100|[3-9]\d)(?!\d)")),
    ("政治", re.compile(r"(?:政治模考|模考政治)\s*(?:大概|约|考了|是|为|[:：])?\s*(100|[3-9]\d)(?!\d)")),
)
_CERT_PROOF_RE = re.compile(r"(CCF-?CSP|PAT|蓝桥杯|ACM|ICPC|教资|教师资格证|法考|CPA|软考|六级证明|在读证明|成绩排名证明)", re.I)
_CANONICAL_MAJOR_MAP: dict[str, str] = {
    "计算机": "计算机科学与技术",
    "计算机科学": "计算机科学与技术",
    "软件": "软件工程",
    "AI": "人工智能",
}
_GRADE_DETAIL_RE = re.compile(r"(大[一二三四五](?:上学期|下学期|上|下)?|研[一二三](?:上|下)?|高三|往届生?|在职)")
_GPA_RE = re.compile(
    r"(?:绩点|GPA)\s*(?:是|为|有|大概|目前|现在|升到|涨到|降到|[:：])?\s*(\d(?:\.\d{1,2})?)(?:\s*/\s*(\d(?:\.\d)?))?(?![\d.])",
    re.I,
)
_AVG_SCORE_RE = re.compile(
    r"(?:均分|平均分|加权(?:成绩|均分)?)\s*(?:是|为|有|大概|目前|现在|升到|涨到|降到|[:：])?\s*(100|\d{2}(?:\.\d{1,2})?)(?![\d.])"
)
_RANK_PCT_RE = re.compile(
    r"(?:专业|年级|综合)?排名\s*(?:是|为|在|大概|约|目前|现在|升到|涨到|降到|变为|改为|更新为|[:：])*\s*(?:前|大约前|大概前|约前)?\s*(100(?:\.0{1,2})?|\d{1,2}(?:\.\d{1,2})?)\s*%"
)
_EXPLICIT_TIER_RE = re.compile(
    r"(?<!买)(?<!借)(?<!看)(?<!写)(?<!选)(?<!考)(?<!冲)(?<!报)(?<!申)(?<!去)"
    r"(?:我是|本人是?|目前在?|本科(?:是|在)?|读)?\s*"
    r"(985|211|双非一本|双非|普通一本|一本|二本|三本|民办|大专|专科|高职|职院)"
    r"(?!书|教材|参考书|题集|资料|习题|网课|笔记本|辅导)"
)
_SELF_BG_TIER_CUE_RE = re.compile(r"我是|本人|本科|就读|毕业|出身|背景|来自|大[一二三四]|研[一二三]|学生|院校")
_REQ_OR_THIRD_PARTY_NUM_RE = re.compile(
    r"要求|需要|门槛|至少|最低|听说|据说|往年|去年|前年|室友|同学|学长|学姐|别人|一般要|通常要|分数线|入营条件|录取线|保研线"
)
_UNATTAINED_SCORE_RE = re.compile(
    r"没考过|还没考|没过|未过|还没到|未达到|没达到|达不到|想刷到|争取|希望能到|想考到|打算考到|希望达到|还差"
)


def _is_goal_or_unattained_score(clause: str, start: int, end: int) -> bool:
    """Return True if the matched score is a goal/unattained target rather than an achieved student score."""
    if _UNATTAINED_SCORE_RE.search(clause):
        return True
    prefix = clause[:start]
    suffix = clause[end:]
    if re.search(r"目标(?:是|为)?\s*$", prefix) or re.search(r"^\s*(?:是|为)?目标(?=$|[\s，,。；;！!？?])", suffix):
        return True
    return False
_OVERSEAS_CUE_RE = re.compile(r"出国|留学|海外|港三|港新|新加坡|英国|美国|北美|欧洲")
_DOMESTIC_CUE_RE = re.compile(r"考研|保研|推免|夏令营|预推免|直博|考博|申博|专硕|学硕|调剂|华五|清北|C9|408|国内(?:读研|升学|考研|保研|硕士|博士)")
_SHORT_PATH_REPLY_RE = re.compile(r"^(?:我想选|选|先看|走|考虑|准备)?(考研|保研|推免|夏令营|直博|考博|就业|秋招|专硕|学硕)[吧啊呢。！!]*$")


class ContextMemorySnapshot(BaseModel):
    """Structured persistent context extracted & maintained by ContextMemoryBot."""

    model_config = ConfigDict(extra="forbid")

    background_school: str = ""
    school_tier: str = ""
    college: str = ""
    major: str = ""
    target_major: str = ""
    grade: str = ""
    grade_detail: str = ""
    gpa: float | None = None
    gpa_scale: float | None = None
    avg_score: float | None = None
    rank_pct: float | None = None
    target_schools: list[str] = Field(default_factory=list)
    target_tier_groups: list[str] = Field(default_factory=list)
    excluded_schools: list[str] = Field(default_factory=list)
    excluded_tier_groups: list[str] = Field(default_factory=list)
    target_advisors: list[str] = Field(default_factory=list)
    research_topics: list[str] = Field(default_factory=list)
    degree_types: list[str] = Field(default_factory=list)
    target_paths: list[str] = Field(default_factory=list)
    competing_overseas: bool = False
    cet4_score: int | None = None
    cet6_score: int | None = None
    tem8_score: str = ""
    ielts_score: float | None = None
    toefl_score: int | None = None
    mock_scores: dict[str, str] = Field(default_factory=dict)
    study_progress: str = ""
    target_summer_camps: list[str] = Field(default_factory=list)
    certificates_needed: list[str] = Field(default_factory=list)
    completed_courses: list[str] = Field(default_factory=list)
    available_weekly_hours: float | None = None
    available_time_pattern: str = ""
    selected_topics: list[str] = Field(default_factory=list)
    core_question: str = ""
    extracted_this_turn: dict[str, Any] = Field(default_factory=dict)
    memory_ops: list[dict[str, Any]] = Field(default_factory=list)
    invalidated_facts: list[dict[str, Any]] = Field(default_factory=list)

    def render_student_card(self, *, for_query: bool = False) -> str:
        """Compact, unambiguous natural-language summary of confirmed student facts."""
        parts: list[str] = []
        if self.background_school:
            tier_tag = f"（{self.school_tier}）" if self.school_tier else ""
            bg_prefix = "本科在" if for_query else ""
            parts.append(f"{bg_prefix}{self.background_school}{tier_tag}")
        elif self.school_tier:
            parts.append(self.school_tier)
        if self.college and self.major and self.major not in self.college:
            parts.append(f"{self.college}/{self.major}")
        elif self.major:
            parts.append(self.major)
        elif self.college:
            parts.append(self.college)
        if self.grade_detail:
            parts.append(self.grade_detail)
        elif self.grade:
            parts.append(self.grade)
        if self.gpa is not None:
            scale = f"/{self.gpa_scale:g}" if self.gpa_scale else ""
            parts.append(f"绩点 {self.gpa:g}{scale}")
        if self.avg_score is not None:
            parts.append(f"均分 {self.avg_score:g}")
        if self.rank_pct is not None:
            parts.append(f"专业前 {self.rank_pct:g}%")
        if self.cet4_score is not None:
            parts.append(f"四级 {self.cet4_score}")
        if self.cet6_score is not None:
            parts.append(f"六级 {self.cet6_score}")
        if self.tem8_score:
            parts.append(f"专八 {self.tem8_score}")
        if self.ielts_score is not None:
            parts.append(f"雅思 {self.ielts_score:g}")
        if self.toefl_score is not None:
            parts.append(f"托福 {self.toefl_score}")
        if self.study_progress:
            parts.append(f"复习进度：{self.study_progress}")
        if self.mock_scores:
            ms_str = "/".join(f"{k}{v}" for k, v in list(self.mock_scores.items())[:4])
            parts.append(f"模考：{ms_str}")
        if self.target_summer_camps:
            parts.append(f"意向夏令营：{'/'.join(self.target_summer_camps[:3])}")
        if self.certificates_needed:
            parts.append(f"相关证明/证书：{'/'.join(self.certificates_needed[:3])}")
        if self.research_topics:
            parts.append(f"研究方向：{'/'.join(self.research_topics[:2])}")
        if self.completed_courses:
            parts.append(f"已修课程：{'/'.join(self.completed_courses[:4])}")
        if self.available_weekly_hours is not None:
            parts.append(f"每周可用 {self.available_weekly_hours:g} 小时")
        if self.available_time_pattern:
            parts.append(f"时间形态：{self.available_time_pattern}")
        return "、".join(parts)

    def render_target_summary(self, *, include_excluded: bool = True, expand_groups: bool = True) -> str:
        bits: list[str] = []
        if self.target_schools:
            bits.append("目标院校：" + "/".join(self.target_schools[:2]))
        if self.target_tier_groups:
            if expand_groups:
                expanded = [
                    TARGET_GROUP_EXPANSIONS.get(g, {}).get("label", g)
                    for g in self.target_tier_groups[:2]
                ]
                bits.append("目标层次：" + "、".join(expanded))
            else:
                bits.append("目标层次：" + "、".join(self.target_tier_groups[:2]))
        if self.target_major:
            bits.append(f"目标专业：{self.target_major}")
        if self.target_advisors:
            bits.append("目标导师：" + "/".join(self.target_advisors[:2]))
        if self.degree_types:
            bits.append("学位：" + "/".join(self.degree_types[:2]))
        if self.target_paths:
            bits.append("路径：" + "/".join(self.target_paths[:3]))
        if include_excluded:
            excluded_all = list(dict.fromkeys([*self.excluded_tier_groups, *self.excluded_schools]))
            if excluded_all:
                bits.append("已排除：" + "/".join(excluded_all[:4]))
        return "；".join(bits)


def infer_university_tier(school_name: str) -> str:
    """Map any Chinese university/college to canonical 7-tier label (985 / 211 / 双非一本 / 民办二本 / 高职专科)."""
    s = (school_name or "").strip()
    if not s:
        return ""
    if s in UNIVERSITIES_985:
        return "985"
    if s in UNIVERSITIES_211:
        return "211"
    info = classify_university_tier(s)
    if info.tier_code == "T7_VOCATIONAL":
        return info.tier_label
    if info.tier_code in {"T6_PRIVATE_ERBEN", "T6_LOCAL_COLLEGE"}:
        return info.tier_label
    if info.tier_code == "T5_PUBLIC_UNDERGRAD":
        return "双非本科"
    return ""


def infer_major_from_college(college: str) -> str:
    c = (college or "").strip()
    if not c:
        return ""
    if c in COLLEGE_TO_MAJOR:
        return COLLEGE_TO_MAJOR[c]
    for key, maj in COLLEGE_TO_MAJOR.items():
        if key in c:
            return maj
    return ""


def has_hybrid_domestic_and_overseas(message: str) -> bool:
    """Return True when the user compares overseas vs domestic admissions (MUST NOT hard-refuse!)."""
    raw = (message or "").strip()
    return bool(_OVERSEAS_CUE_RE.search(raw)) and bool(_DOMESTIC_CUE_RE.search(raw))


def extract_turn_context_facts(
    message: str,
    *,
    decomp: CompoundQueryPlan | None = None,
) -> dict[str, Any]:
    """Deep deterministic extraction of ALL student background & target facts from a single turn."""
    raw = (message or "").strip()
    if not raw:
        return {}
    plan = decomp or decompose_compound_query(raw)
    facts: dict[str, Any] = {}

    # 1) Background school & auto-inferred 985/211 tier!
    if plan.background_schools:
        bg = plan.background_schools[0]
        facts["background_school"] = bg
        inferred_tier = infer_university_tier(bg)
        if inferred_tier:
            facts["school_tier"] = inferred_tier

    # Collect all self-background text slices (handles both leading background, goal-first
    # "我想考南大。我是211大三...", and clarification-merged "原目标；学生补充背景：我是双非一本大三...")
    bg_parts: list[str] = []
    if "学生补充背景：" in raw:
        bg_parts.append(raw.split("学生补充背景：", 1)[1])
    lead_bg = re.split(r"想(?:考|去|申|报)|打算(?:考|去)|准备(?:考|去)|冲刺|目标|纠结", raw, maxsplit=1)[0]
    if lead_bg.strip():
        bg_parts.append(lead_bg)
    for cl in re.split(r"[。！？?!；;\n]+", raw):
        cl_s = cl.strip()
        if cl_s and re.match(r"^(?:我(?:是|本人|目前|现在|本科|专业)|本人|本科(?:是|在|读|学))", cl_s):
            cl_bg = re.split(r"想(?:考|去|申|报)|打算(?:考|去)|准备(?:考|去)|跨考|冲刺|改考|报考|申请|目标|纠结", cl_s, maxsplit=1)[0]
            if cl_bg.strip():
                bg_parts.append(cl_bg)
    bg_chunk = "；".join(dict.fromkeys(p.strip() for p in bg_parts if p.strip()))

    # Explicit school_tier mention in self-background clause (e.g. "我是双非一本大三" or "我是北京三里屯大专")
    if "school_tier" not in facts and bg_chunk:
        if m_tier := _EXPLICIT_TIER_RE.search(bg_chunk):
            tier_v = m_tier.group(1)
            prefix_t = bg_chunk[max(0, m_tier.start() - 8) : m_tier.start()]
            # Require self-background context for ambiguous tokens like 一本/二本/985/211 (never match "买一本教材" or "准备考985")
            is_ambiguous = tier_v in {"985", "211", "一本", "二本", "三本"}
            has_non_bg_verb = bool(re.search(r"(?:推荐|买|看|读|找|考|冲|报|申|进|去|准备|打算|想)$", prefix_t.strip()))
            if not has_non_bg_verb and (not is_ambiguous or _SELF_BG_TIER_CUE_RE.search(bg_chunk) or len(raw) <= 10):
                if tier_v in {"大专", "专科", "高职", "职院"}:
                    facts["school_tier"] = "高职专科/职业技术学院"
                elif tier_v == "普通一本":
                    facts["school_tier"] = "双非一本"
                else:
                    facts["school_tier"] = tier_v
        # Also catch "我是XX大专" even when not in known university lexicon!
        if "background_school" not in facts:
            if m_dz := re.search(r"(?:我是|在|毕业于?)([\u4e00-\u9fff]{2,12}(?:职业技术学院|职业学院|高等专科学校|专科学校|大专))", bg_chunk):
                facts["background_school"] = m_dz.group(1)
                facts["school_tier"] = classify_university_tier(m_dz.group(1)).tier_label

    # 2) College & Major (strictly distinguish undergrad background `college`/`major` vs target `target_major`!)
    bg_only_parts: list[str] = []
    if "学生补充背景：" in raw:
        bg_only_parts.append(
            re.split(r"想(?:考|去|申|报)|打算(?:考|去|申|报)|跨考|冲刺|改考|报考|申请|目标|纠结", raw.split("学生补充背景：", 1)[1], maxsplit=1)[0]
        )
    bg_only_parts.append(
        re.split(r"想(?:考|去|申|报)|打算(?:考|去|申|报)|准备(?:考|去)|跨考|冲刺|改考|报考|申请|目标|纠结", raw, maxsplit=1)[0]
    )
    for cl in re.split(r"[。！？?!；;\n]+", raw):
        cl_s = cl.strip()
        if cl_s and re.match(r"^(?:我(?:是|本人|目前|现在|本科|专业)|本人|本科(?:是|在|读|学))", cl_s):
            bg_only_parts.append(
                re.split(r"想(?:考|去|申|报)|打算(?:考|去|申|报)|准备(?:考|去)|跨考|冲刺|改考|报考|申请|目标|纠结", cl_s, maxsplit=1)[0]
            )
    bg_only_chunk = "；".join(dict.fromkeys(p.strip() for p in bg_only_parts if p.strip()))

    # Extract explicit target major from goal clause (e.g. "我想考清北的计算机专业" / "我想考浙江大学计算机专业")
    if m_tmaj := _TARGET_MAJOR_RE.search(raw):
        raw_tm = m_tmaj.group(1)
        facts["target_major"] = _CANONICAL_MAJOR_MAP.get(raw_tm, raw_tm)

    if plan.target_colleges:
        for col in plan.target_colleges:
            inferred_col_major = infer_major_from_college(col)
            if col in bg_only_chunk:
                if "college" not in facts:
                    facts["college"] = col
                if inferred_col_major and "major" not in facts:
                    facts["major"] = inferred_col_major
            elif inferred_col_major and "target_major" not in facts:
                # Target-clause college (e.g. "机械工程大三，想跨考清华大学计算机学院") -> target_major, NOT undergrad major!
                facts["target_major"] = inferred_col_major

    # Only assign background `major` when it appears in the self-background clause (NOT solely in "想考清北的计算机专业")
    if "major" not in facts and plan.majors:
        for cand_m in plan.majors:
            if cand_m in bg_only_chunk and cand_m not in {"408", "11408"}:
                facts["major"] = _CANONICAL_MAJOR_MAP.get(cand_m, cand_m)
                break
    if "major" not in facts:
        if m_maj := re.search(
            r"(?:专业(?:更正为|改为|改成|换成|[为是：:])|更正为|本科(?:专业(?:为|是)?|就读于?|读|学(?:的是)?)|就读于?)([\u4e00-\u9fff]{2,12})(?=[，,。；;的]|$)",
            bg_only_chunk,
        ):
            cand = m_maj.group(1)
            if not any(
                b in cand
                for b in (
                    "大学", "学院", "大一", "大二", "大三", "大四", "挂科", "挂过",
                    "成绩", "绩点", "均分", "排名", "毕业", "在读", "院校", "学校",
                    "阶段", "期间", "背景", "出身", "不好", "很差", "一般", "普通", "不错",
                )
            ):
                facts["major"] = _CANONICAL_MAJOR_MAP.get(cand, cand)

    # 3) Grade (both normalized `grade` for StudentProfileState & precise `grade_detail` like `大二上学期`)
    for m_g in _GRADE_DETAIL_RE.finditer(raw):
        detail = m_g.group(1)
        g_prefix = re.split(r"[，,。；;！？!\n]", raw[: m_g.start()])[-1]
        g_clause = re.split(r"[，,。；;！？!\n]", raw[max(0, m_g.start() - 12) : m_g.end() + 12])[0]
        if detail in {"在职", "往届", "往届生"}:
            # Guard against non-self mentions ("我不想读在职非全日制", "请问往届生复试会被歧视吗？")
            if re.search(r"不想|不读|不考|不报|不是|非|请问|问一下|听说|据说|歧视|影响|区别|对比|室友|同学|学长|复试", g_clause):
                continue
            if not (re.search(r"我(?:是|目前|现在)?|本人", g_prefix) or len(raw) <= 12):
                continue
        facts["grade_detail"] = detail
        if detail.startswith(("大一", "大二", "大三", "大四", "大五", "研一", "研二", "研三", "高三")):
            facts["grade"] = detail[:2]
        elif "往届" in detail:
            facts["grade"] = "往届"
        else:
            facts["grade"] = detail
        break

    # 4) GPA, Avg Score, Rank % (skip requirement/threshold/third-party/unattained clauses)
    for num_clause in [c.strip() for c in re.split(r"[，,。；;！？!\n]+", raw) if c.strip()]:
        is_req_or_other = bool(_REQ_OR_THIRD_PARTY_NUM_RE.search(num_clause))
        if "gpa" not in facts:
            if m_gpa := _GPA_RE.search(num_clause):
                if not _is_goal_or_unattained_score(num_clause, m_gpa.start(), m_gpa.end()) and (
                    not is_req_or_other
                    or (
                        re.search(r"我(?:的)?\s*$", num_clause[: m_gpa.start()])
                        and not _REQ_OR_THIRD_PARTY_NUM_RE.search(num_clause[m_gpa.end() :])
                    )
                ):
                    val = float(m_gpa.group(1))
                    if 0.0 < val <= 5.0:
                        facts["gpa"] = val
                        if m_gpa.group(2):
                            facts["gpa_scale"] = float(m_gpa.group(2))
        if "avg_score" not in facts:
            if m_avg := _AVG_SCORE_RE.search(num_clause):
                if not _is_goal_or_unattained_score(num_clause, m_avg.start(), m_avg.end()) and (
                    not is_req_or_other
                    or (
                        re.search(r"我(?:的)?\s*$", num_clause[: m_avg.start()])
                        and not _REQ_OR_THIRD_PARTY_NUM_RE.search(num_clause[m_avg.end() :])
                    )
                ):
                    val = float(m_avg.group(1))
                    if 40.0 <= val <= 100.0:
                        facts["avg_score"] = val
        if "rank_pct" not in facts:
            if m_rk := _RANK_PCT_RE.search(num_clause):
                if not _is_goal_or_unattained_score(num_clause, m_rk.start(), m_rk.end()) and (
                    not is_req_or_other
                    or (
                        re.search(r"我(?:的)?\s*$", num_clause[: m_rk.start()])
                        and not _REQ_OR_THIRD_PARTY_NUM_RE.search(num_clause[m_rk.end() :])
                    )
                ):
                    val = float(m_rk.group(1))
                    if 0.0 < val <= 100.0:
                        facts["rank_pct"] = val

    # 5) Target university tier groups with clause-level negation & self-background guard (Mem0 DELETE / Zep Invalidation!)
    pos_groups: list[str] = []
    neg_groups: list[str] = []
    grp_matches = list(_TARGET_GROUP_RE.finditer(raw))
    grp_canon = [m.group(1).upper() if m.group(1).lower() == "c9" else m.group(1) for m in grp_matches]
    prev_grp_neg = False
    for idx, m_grp in enumerate(grp_matches):
        g = grp_canon[idx]
        prefix = re.split(r"[，,。；;！？!\n]", raw[: m_grp.start()])[-1][-14:]
        suffix = re.split(r"[，,。；;！？!\n]", raw[m_grp.end() :])[0][:14]
        between_prev = raw[grp_matches[idx - 1].end() : m_grp.start()] if idx > 0 else ""
        is_post_neg = bool(_NEG_GROUP_AFTER_RE.search(suffix))
        is_coord_prev_neg = idx > 0 and prev_grp_neg and bool(re.fullmatch(r"[\s、和与及跟或还有以及]+", between_prev))
        if is_coord_prev_neg or _NEG_GROUP_BEFORE_RE.search(prefix) or is_post_neg:
            if g not in neg_groups:
                neg_groups.append(g)
            if is_post_neg:
                # Backward-propagate post-positioned negation to preceding coordinated tier groups ("清北和华五都不考虑了")
                j = idx - 1
                while j >= 0:
                    gap = raw[grp_matches[j].end() : grp_matches[j + 1].start()]
                    if re.fullmatch(r"[\s、和与及跟或还有以及]+", gap) and grp_canon[j] in pos_groups:
                        if grp_canon[j] not in neg_groups:
                            neg_groups.append(grp_canon[j])
                        j -= 1
                    else:
                        break
            prev_grp_neg = True
        elif re.search(r"(?:我是|本人是?|本科(?:是|在)?|就读于?|来自|毕业于?)", prefix) and not re.search(
            r"(?:想考|冲|报|申|目标|换|改|考)", prefix
        ):
            # Self-background tier group (e.g. "我是末流985大三，想考浙江大学") is NOT a target tier group!
            prev_grp_neg = False
            continue
        else:
            if g not in pos_groups:
                pos_groups.append(g)
            prev_grp_neg = False
    filtered_pos_groups = [g for g in pos_groups if g not in set(neg_groups)]
    if filtered_pos_groups:
        facts["target_tier_groups"] = filtered_pos_groups
    if neg_groups:
        facts["negated_tier_groups"] = neg_groups

    # 6) Target paths with clause-level negation & reversal tracking (考研 / 保研 / 读博 / 就业 / 出国)
    path_rules: tuple[tuple[str, re.Pattern[str], re.Pattern[str]], ...] = (
        (
            "考研",
            re.compile(r"考研|统考|跨考|专硕|学硕|408"),
            re.compile(r"(?:放弃|不打算|不想|不再|不考虑|不准备|不走|别).{0,6}(?:考研|统考)|不考研|考研.{0,4}(?:放弃|算了|不考虑)"),
        ),
        (
            "保研",
            re.compile(r"保研|推免|夏令营|预推免"),
            re.compile(r"(?:放弃|不打算|不想|不再|不考虑|无望|没戏|保不了|别|不走|不报|不申).{0,6}(?:保研|推免|夏令营|预推免)|不保研|(?:保研|推免).{0,4}(?:放弃|没戏|无望|无缘|不考虑|不了|算了)"),
        ),
        (
            "读博",
            re.compile(r"直博|考博|申博|读博"),
            re.compile(r"(?:放弃|不打算|不想|不再|不考虑|不走|别).{0,6}(?:直博|读博|申博|考博)|不读博"),
        ),
        (
            "就业",
            re.compile(r"秋招|就业|实习|找工作"),
            re.compile(r"(?:放弃|不打算|不想|不再|不考虑|不先|不直接|别).{0,6}(?:秋招|就业|工作|找工作)|不就业|不找工作"),
        ),
    )
    paths: list[str] = []
    negated_paths: list[str] = []
    overseas_pos = False
    overseas_neg = False
    overseas_neg_re = re.compile(r"(?:放弃|不打算|不想|不再|不考虑|别).{0,6}(?:出国|留学|海外|港校|港三|港五|申英|申美)|不出国|不留学")
    for clause in [c.strip() for c in re.split(r"[，,。！？?!；;\n]+", raw) if c.strip()]:
        is_conditional_clause = bool(re.match(r"^(?:如果|要是|假如|万一|倘若|假设|若)", clause))
        for path_name, pos_pat, neg_pat in path_rules:
            if neg_pat.search(clause) and not is_conditional_clause:
                if path_name not in negated_paths:
                    negated_paths.append(path_name)
                paths = [p for p in paths if p != path_name]
            elif pos_pat.search(clause):
                if path_name not in paths:
                    paths.append(path_name)
                negated_paths = [p for p in negated_paths if p != path_name]
        if overseas_neg_re.search(clause) and not is_conditional_clause:
            overseas_neg = True
            overseas_pos = False
        elif _OVERSEAS_CUE_RE.search(clause):
            overseas_pos = True
            overseas_neg = False
    if paths:
        facts["target_paths"] = paths
    if negated_paths:
        facts["negated_paths"] = negated_paths
    if overseas_pos and not overseas_neg:
        facts["competing_overseas"] = True
    elif overseas_neg:
        facts["negated_overseas"] = True

    # 7) Language scores (CET-4 / CET-6 / TEM-8 / IELTS / TOEFL), mock exam scores, study progress & certificates
    lang_extra_req_re = re.compile(r"还要|以上")
    for lang_clause in [c.strip() for c in re.split(r"[，,。；;！？!\n]+", raw) if c.strip()]:
        is_lang_req_or_other = bool(
            _REQ_OR_THIRD_PARTY_NUM_RE.search(lang_clause) or lang_extra_req_re.search(lang_clause)
        )
        if "cet4_score" not in facts:
            if m := _CET4_RE.search(lang_clause):
                if not _is_goal_or_unattained_score(lang_clause, m.start(), m.end()) and (
                    not is_lang_req_or_other
                    or (
                        re.search(r"我(?:的)?\s*$", lang_clause[: m.start()])
                        and not _REQ_OR_THIRD_PARTY_NUM_RE.search(lang_clause[m.end() :])
                        and not lang_extra_req_re.search(lang_clause[m.end() :])
                    )
                ):
                    val = int(m.group(1))
                    if 200 <= val <= 710:
                        facts["cet4_score"] = val
        if "cet6_score" not in facts:
            if m := _CET6_RE.search(lang_clause):
                if not _is_goal_or_unattained_score(lang_clause, m.start(), m.end()) and (
                    not is_lang_req_or_other
                    or (
                        re.search(r"我(?:的)?\s*$", lang_clause[: m.start()])
                        and not _REQ_OR_THIRD_PARTY_NUM_RE.search(lang_clause[m.end() :])
                        and not lang_extra_req_re.search(lang_clause[m.end() :])
                    )
                ):
                    val = int(m.group(1))
                    if 200 <= val <= 710:
                        facts["cet6_score"] = val
        if "tem8_score" not in facts:
            if m := _TEM8_RE.search(lang_clause):
                if not _REQ_OR_THIRD_PARTY_NUM_RE.search(lang_clause) or (
                    re.search(r"我(?:的)?\s*$", lang_clause[: m.start()])
                    and not _REQ_OR_THIRD_PARTY_NUM_RE.search(lang_clause[m.end() :])
                ):
                    facts["tem8_score"] = m.group(1)
        if "ielts_score" not in facts:
            if m := _IELTS_RE.search(lang_clause):
                if not _is_goal_or_unattained_score(lang_clause, m.start(), m.end()) and (
                    not is_lang_req_or_other
                    or (
                        re.search(r"我(?:的)?\s*$", lang_clause[: m.start()])
                        and not _REQ_OR_THIRD_PARTY_NUM_RE.search(lang_clause[m.end() :])
                        and not lang_extra_req_re.search(lang_clause[m.end() :])
                    )
                ):
                    val = float(m.group(1))
                    if 4.0 <= val <= 9.0:
                        facts["ielts_score"] = val
        if "toefl_score" not in facts:
            if m := _TOEFL_RE.search(lang_clause):
                if not _is_goal_or_unattained_score(lang_clause, m.start(), m.end()) and (
                    not is_lang_req_or_other
                    or (
                        re.search(r"我(?:的)?\s*$", lang_clause[: m.start()])
                        and not _REQ_OR_THIRD_PARTY_NUM_RE.search(lang_clause[m.end() :])
                        and not lang_extra_req_re.search(lang_clause[m.end() :])
                    )
                ):
                    val = int(m.group(1))
                    if 40 <= val <= 120:
                        facts["toefl_score"] = val
    if m := _STUDY_PROGRESS_RE.search(raw):
        facts["study_progress"] = m.group(1)
    mock_found: dict[str, str] = {}
    for subj, pat in _MOCK_SCORE_PATTERNS:
        if m := pat.search(raw):
            mock_found[subj] = f"{m.group(1)}分"
    if mock_found:
        facts["mock_scores"] = mock_found
    certs = list(dict.fromkeys(m.group(1).upper() if m.group(1).isascii() else m.group(1) for m in _CERT_PROOF_RE.finditer(raw)))
    if certs:
        facts["certificates_needed"] = certs

    return facts


def _format_language_summary(snap: ContextMemorySnapshot) -> str:
    """Single source of truth for compact student language-score summary."""
    parts: list[str] = []
    if snap.cet6_score is not None:
        parts.append(f"六级{snap.cet6_score}")
    if snap.cet4_score is not None:
        parts.append(f"四级{snap.cet4_score}")
    if snap.tem8_score:
        parts.append(f"专八{snap.tem8_score}")
    if snap.ielts_score is not None:
        parts.append(f"雅思{snap.ielts_score:g}")
    if snap.toefl_score is not None:
        parts.append(f"托福{snap.toefl_score}")
    return " / ".join(parts)


def render_mentor_student_archive(
    context_memory: dict[str, Any] | None,
    *,
    fallback_tier_label: str = "",
) -> str:
    """Render structured `【学生真实档案】` block for mentor prompts from ContextMemoryBot ledger."""
    if not isinstance(context_memory, dict):
        return ""
    ctx_parts: list[str] = []
    if context_memory.get("background_school"):
        tier = context_memory.get("school_tier") or fallback_tier_label or ""
        bg = context_memory["background_school"]
        ctx_parts.append(f"在读院校={bg}（{tier}）" if tier else f"在读院校={bg}")
    elif context_memory.get("school_tier"):
        ctx_parts.append(f"院校层次={context_memory['school_tier']}")
    if context_memory.get("college") and (
        not context_memory.get("major") or str(context_memory["major"]) not in str(context_memory["college"])
    ):
        ctx_parts.append(f"学院={context_memory['college']}")
    if context_memory.get("major"):
        ctx_parts.append(f"本科专业={context_memory['major']}")
    if context_memory.get("target_major"):
        ctx_parts.append(f"目标专业={context_memory['target_major']}")
    if context_memory.get("grade_detail") or context_memory.get("grade"):
        ctx_parts.append(f"年级={context_memory.get('grade_detail') or context_memory.get('grade')}")
    if context_memory.get("gpa") is not None:
        ctx_parts.append(f"绩点={context_memory['gpa']}")
    if context_memory.get("avg_score") is not None:
        ctx_parts.append(f"均分={context_memory['avg_score']}")
    if context_memory.get("rank_pct") is not None:
        ctx_parts.append(f"专业排名=前{context_memory['rank_pct']}%")
    if context_memory.get("study_progress"):
        ctx_parts.append(f"复习进度={context_memory['study_progress']}")
    if isinstance(context_memory.get("mock_scores"), dict) and context_memory["mock_scores"]:
        ms_txt = "/".join(f"{mk}:{mv}" for mk, mv in context_memory["mock_scores"].items())
        ctx_parts.append(f"模考成绩={ms_txt}")
    lang_parts: list[str] = []
    if context_memory.get("cet4_score") is not None:
        lang_parts.append(f"四级{context_memory['cet4_score']}")
    if context_memory.get("cet6_score") is not None:
        lang_parts.append(f"六级{context_memory['cet6_score']}")
    if context_memory.get("tem8_score"):
        lang_parts.append(f"专八{context_memory['tem8_score']}")
    if context_memory.get("ielts_score") is not None:
        lang_parts.append(f"雅思{context_memory['ielts_score']}")
    if context_memory.get("toefl_score") is not None:
        lang_parts.append(f"托福{context_memory['toefl_score']}")
    if lang_parts:
        ctx_parts.append("语言成绩=" + "/".join(lang_parts))
    if context_memory.get("target_summer_camps"):
        ctx_parts.append("意向夏令营=" + "/".join(str(x) for x in context_memory["target_summer_camps"][:3]))
    if context_memory.get("certificates_needed"):
        ctx_parts.append("需考证书/证明=" + "/".join(str(x) for x in context_memory["certificates_needed"][:3]))
    if context_memory.get("selected_topics"):
        ctx_parts.append("关注议题=" + "/".join(str(x) for x in context_memory["selected_topics"][:4]))
    if context_memory.get("target_tier_groups"):
        ctx_parts.append("目标层次=" + "/".join(context_memory["target_tier_groups"][:2]))
    if context_memory.get("target_schools"):
        ctx_parts.append("目标院校=" + "/".join(context_memory["target_schools"][:2]))
    if context_memory.get("degree_types"):
        ctx_parts.append("意向学位=" + "/".join(str(x) for x in context_memory["degree_types"][:2]))
    if context_memory.get("target_paths"):
        ctx_parts.append("目标路径=" + "/".join(str(x) for x in context_memory["target_paths"][:3]))
    if context_memory.get("target_advisors"):
        ctx_parts.append("目标导师=" + "/".join(str(x) for x in context_memory["target_advisors"][:2]))
    if context_memory.get("research_topics"):
        ctx_parts.append("研究方向=" + "/".join(str(x) for x in context_memory["research_topics"][:2]))
    excl_all = list(dict.fromkeys([
        *(context_memory.get("excluded_tier_groups") or []),
        *(context_memory.get("excluded_schools") or []),
    ]))
    if excl_all:
        ctx_parts.append("已明确放弃严禁推荐=" + "/".join(str(x) for x in excl_all[:5]))
    return ("【学生真实档案】" + "，".join(ctx_parts) + "。") if ctx_parts else ""


class ContextMemoryBot:
    """Authoritative cross-turn memory manager coordinating StudentProfileState & structured context_ledger."""

    def update_world_memory(
        self,
        *,
        raw_message: str,
        world: SharedWorldModel,
        utterance_id: str,
        decomp: CompoundQueryPlan,
    ) -> tuple[ContextMemorySnapshot, str]:
        """Extract all turn facts, clean-slate override stale twin fields on new session, and build enriched query.

        Returns `(ContextMemorySnapshot, enriched_effective_query)`.
        """
        raw = (raw_message or "").strip()
        turn_facts = extract_turn_context_facts(raw, decomp=decomp)

        # CRITICAL FIX: If this session passively inherited a stale StudentTwin profile AND the user
        # now provides fresh identity facts (e.g. "我是东北大学软件学院大二上绩点3.2"),
        # wipe stale twin profile fields that were NEVER confirmed in this session!
        has_new_identity = any(
            k in turn_facts
            for k in ("background_school", "school_tier", "college", "major", "grade", "gpa", "avg_score", "rank_pct")
        )
        if world.profile_seeded_from_twin and has_new_identity:
            clean_profile: dict[str, Any] = {}
            old_dump = world.profile.model_dump()
            for field_name, val in old_dump.items():
                if field_name in world.slot_evidence:
                    clean_profile[field_name] = val
            world.profile = StudentProfileState.model_validate(clean_profile)
            world.profile_seeded_from_twin = False

        # Load prior ledger (if any) and merge deterministically (ignore legacy internal "_" keys)
        clean_ledger = (
            {k: v for k, v in world.context_ledger.items() if not str(k).startswith("_")}
            if isinstance(world.context_ledger, dict)
            else {}
        )
        prior = ContextMemorySnapshot.model_validate(clean_ledger) if clean_ledger else ContextMemorySnapshot()
        if not world.profile_seeded_from_twin:
            for _pk in ("school_tier", "major", "grade", "gpa", "avg_score", "rank_pct"):
                _pv = getattr(world.profile, _pk, None)
                if _pv is None or _pv == "":
                    continue
                _cur = getattr(prior, _pk, None)
                # Always sync slots freshly updated on this exact utterance (e.g., via confirmed_profile or revisions)
                if _cur in (None, "") or world.slot_evidence.get(_pk) == utterance_id:
                    setattr(prior, _pk, _pv)
                    if _pk == "grade" and prior.grade_detail and not prior.grade_detail.startswith(str(_pv)):
                        prior.grade_detail = str(_pv)
            if world.profile.target_paths and (
                not prior.target_paths or world.slot_evidence.get("target_paths") == utterance_id
            ):
                prior.target_paths = list(world.profile.target_paths)[:4]

        # Apply new turn facts onto both `prior` ledger AND `world.profile` + `world.slot_evidence`
        prof_dict = world.profile.model_dump()
        profile_slot_keys = ("school_tier", "major", "grade", "gpa", "avg_score", "rank_pct")
        for key in profile_slot_keys:
            if key in turn_facts and turn_facts[key] is not None:
                setattr(prior, key, turn_facts[key])
                prof_dict[key] = turn_facts[key]
                world.slot_evidence[key] = utterance_id

        # v1.22.6 Mem0 (ADD/UPDATE/DELETE/NOOP) + Zep Bi-Temporal Edge Invalidation + A-MEM Evolution
        turn_num = int(getattr(world, "turn_count", 0) or 0) + 1
        turn_ops: list[dict[str, Any]] = []
        invalidated_terms: set[str] = set()
        prior_excluded_set = set(prior.excluded_schools or [])
        turn_negated_schools = list(getattr(decomp, "turn_negated_schools", None) or [])
        if not turn_negated_schools and decomp.negated_schools:
            turn_negated_schools = [s for s in decomp.negated_schools if s not in prior_excluded_set]
        is_goal_switch = (
            bool(_GOAL_SWITCH_CUE_RE.search(raw))
            or bool(turn_facts.get("negated_tier_groups"))
            or bool(turn_negated_schools)
        )

        if turn_facts.get("background_school"):
            old_bg = prior.background_school
            if old_bg != turn_facts["background_school"]:
                turn_ops.append({"op": "UPDATE" if old_bg else "ADD", "slot": "background_school", "old": old_bg, "new": turn_facts["background_school"], "turn": turn_num})
            prior.background_school = turn_facts["background_school"]
        if turn_facts.get("college"):
            prior.college = turn_facts["college"]
        if turn_facts.get("target_major"):
            old_tm = prior.target_major
            if old_tm != turn_facts["target_major"]:
                turn_ops.append({"op": "UPDATE" if old_tm else "ADD", "slot": "target_major", "old": old_tm, "new": turn_facts["target_major"], "turn": turn_num})
                if old_tm:
                    prior.invalidated_facts.append({"slot": "target_major", "old_value": old_tm, "superseded_by": turn_facts["target_major"], "invalidated_at_turn": turn_num})
            prior.target_major = turn_facts["target_major"]
        if turn_facts.get("grade_detail"):
            prior.grade_detail = turn_facts["grade_detail"]
        if turn_facts.get("gpa_scale"):
            prior.gpa_scale = turn_facts["gpa_scale"]

        # Apply newly extracted language, mock exam, progress & certificate memory facts (ADD/UPDATE)
        for scalar_slot in ("cet4_score", "cet6_score", "tem8_score", "ielts_score", "toefl_score", "study_progress"):
            if turn_facts.get(scalar_slot) is not None and turn_facts.get(scalar_slot) != "":
                old_val = getattr(prior, scalar_slot)
                new_val = turn_facts[scalar_slot]
                if old_val != new_val:
                    turn_ops.append({"op": "UPDATE" if old_val else "ADD", "slot": scalar_slot, "old": old_val, "new": new_val, "turn": turn_num})
                setattr(prior, scalar_slot, new_val)
        if turn_facts.get("mock_scores"):
            merged_mocks = dict(prior.mock_scores or {})
            for k, v in turn_facts["mock_scores"].items():
                if merged_mocks.get(k) != v:
                    turn_ops.append({"op": "UPDATE" if k in merged_mocks else "ADD", "slot": f"mock_{k}", "old": merged_mocks.get(k), "new": v, "turn": turn_num})
                merged_mocks[k] = v
            prior.mock_scores = merged_mocks
        if turn_facts.get("certificates_needed"):
            prior.certificates_needed = list(dict.fromkeys([*turn_facts["certificates_needed"], *prior.certificates_needed]))[:6]
            turn_ops.append({"op": "UPDATE", "slot": "certificates_needed", "new": prior.certificates_needed, "turn": turn_num})
        if lang_summary := _format_language_summary(prior):
            if prof_dict.get("language_score") != lang_summary:
                prof_dict["language_score"] = lang_summary
                world.slot_evidence["language_score"] = utterance_id

        # Step A: Process negated tier groups (e.g. "我现在不想考华五了" -> DELETE 华五 + Zep Edge Invalidation!)
        pre_turn_groups = list(prior.target_tier_groups)
        neg_groups = list(turn_facts.get("negated_tier_groups") or [])
        pos_groups = list(turn_facts.get("target_tier_groups") or [])
        for ng in neg_groups:
            if ng in prior.target_tier_groups:
                prior.target_tier_groups = [g for g in prior.target_tier_groups if g != ng]
            if ng not in prior.excluded_tier_groups:
                prior.excluded_tier_groups = [ng, *prior.excluded_tier_groups][:6]
            invalidated_terms.add(ng)
            ng_members = list(TARGET_GROUP_EXPANSIONS.get(ng, {}).get("members") or [])
            for mem in ng_members:
                invalidated_terms.add(mem)
                if mem not in prior.excluded_schools:
                    prior.excluded_schools = [mem, *prior.excluded_schools][:12]
            prior.target_schools = [s for s in prior.target_schools if s not in set(ng_members)]
            turn_ops.append({"op": "DELETE", "slot": "target_tier_groups", "value": ng, "turn": turn_num})
            prior.invalidated_facts.append({
                "slot": "target_tier_groups",
                "old_value": ng,
                "superseded_by": pos_groups[0] if pos_groups else (decomp.active_target_schools[0] if decomp.active_target_schools else "none"),
                "invalidated_at_turn": turn_num,
            })

        # Step B: Process positive tier groups (e.g. "我想考清北的计算机专业" -> UPDATE/SUPERSEDE!)
        if pos_groups:
            # Re-targeting a previously excluded group removes it from excluded lists (supports double-revision!)
            for pg in pos_groups:
                if pg in prior.excluded_tier_groups:
                    prior.excluded_tier_groups = [g for g in prior.excluded_tier_groups if g != pg]
                    pg_members = set(TARGET_GROUP_EXPANSIONS.get(pg, {}).get("members") or [])
                    prior.excluded_schools = [s for s in prior.excluded_schools if s not in pg_members]
            old_groups = list(prior.target_tier_groups)
            if is_goal_switch:
                for og in old_groups:
                    if og not in pos_groups:
                        invalidated_terms.add(og)
                        for mem in TARGET_GROUP_EXPANSIONS.get(og, {}).get("members") or []:
                            invalidated_terms.add(mem)
                        prior.invalidated_facts.append({
                            "slot": "target_tier_groups",
                            "old_value": og,
                            "superseded_by": pos_groups[0],
                            "invalidated_at_turn": turn_num,
                        })
                prior.target_tier_groups = list(pos_groups)[:4]
                # Switching to a new target group (e.g. 清北) clears unrelated stale target_schools
                prior.target_schools = [s for s in prior.target_schools if s in set(decomp.active_target_schools)]
                turn_ops.append({"op": "UPDATE" if pre_turn_groups else "ADD", "slot": "target_tier_groups", "old": pre_turn_groups, "new": pos_groups, "turn": turn_num})
            else:
                merged_groups = list(dict.fromkeys([*pos_groups, *prior.target_tier_groups]))[:4]
                if merged_groups != old_groups:
                    turn_ops.append({"op": "UPDATE" if old_groups else "ADD", "slot": "target_tier_groups", "old": old_groups, "new": merged_groups, "turn": turn_num})
                prior.target_tier_groups = merged_groups

        if turn_facts.get("competing_overseas"):
            prior.competing_overseas = True
        elif turn_facts.get("negated_overseas"):
            prior.competing_overseas = False

        # Retire explicitly negated target paths before merging newly affirmed paths
        negated_paths = list(turn_facts.get("negated_paths") or [])
        if negated_paths:
            neg_path_set = set(negated_paths)
            old_paths = list(prior.target_paths)
            prior.target_paths = [p for p in prior.target_paths if p not in neg_path_set]
            prof_dict["target_paths"] = [p for p in (prof_dict.get("target_paths") or []) if p not in neg_path_set]
            if prior.target_paths != old_paths:
                turn_ops.append({"op": "DELETE", "slot": "target_paths", "value": negated_paths, "turn": turn_num})
            world.slot_evidence["target_paths"] = utterance_id

        # Update target paths (if user says short reply "考研", lock target_paths=["考研"]!)
        if turn_facts.get("target_paths"):
            if _SHORT_PATH_REPLY_RE.match(raw):
                prior.target_paths = list(turn_facts["target_paths"])
                prior.competing_overseas = False
            else:
                prior.target_paths = list(dict.fromkeys([*turn_facts["target_paths"], *prior.target_paths]))[:4]
            prof_dict["target_paths"] = list(prior.target_paths)
            world.slot_evidence["target_paths"] = utterance_id

        world.profile = StudentProfileState.model_validate(prof_dict)

        # Concrete school double-revision: ONLY un-exclude a previously excluded school when it is
        # explicitly reaffirmed in the CURRENT utterance (not merely inherited from prior_active_targets
        # or invalidated in this same turn via a negated tier group like "不想考华五了")!
        raw_explicit_targets = set(decompose_compound_query(raw).active_target_schools) if raw else set()
        reaffirmed_schools = [
            s
            for s in decomp.active_target_schools
            if s in set(prior.excluded_schools)
            and s not in set(decomp.negated_schools)
            and s not in invalidated_terms
            and s in raw_explicit_targets
        ]
        if reaffirmed_schools:
            reaff_set = set(reaffirmed_schools)
            prior.excluded_schools = [s for s in prior.excluded_schools if s not in reaff_set]
            prior.excluded_tier_groups = [
                g for g in prior.excluded_tier_groups
                if not (set(TARGET_GROUP_EXPANSIONS.get(g, {}).get("members") or []) & reaff_set)
            ]
            turn_ops.append({"op": "UPDATE", "slot": "excluded_schools", "reaffirmed": reaffirmed_schools, "turn": turn_num})

        explicit_keep_bg = bool(
            prior.background_school
            and re.search(
                r"留本校|考本校|保本校|本校保研|本校考研|本校直博|报考" + re.escape(prior.background_school),
                raw,
            )
        )
        # Sync compound decomposition entities (never mistake prior background alma mater for a new target school
        # unless the student explicitly chose to stay/apply to their alma mater!)
        new_targets = [
            s
            for s in decomp.active_target_schools
            if not (prior.background_school and s == prior.background_school and not explicit_keep_bg)
            and s not in set(prior.excluded_schools)
            and s not in set(decomp.negated_schools)
            and s not in invalidated_terms
        ]
        if new_targets:
            old_ts = list(prior.target_schools)
            if is_goal_switch:
                prior.target_schools = list(dict.fromkeys(new_targets))[:6]
            else:
                kept_old = [
                    s for s in prior.target_schools
                    if s not in set(decomp.negated_schools) and s not in set(prior.excluded_schools)
                ]
                prior.target_schools = list(dict.fromkeys([*new_targets, *kept_old]))[:6]
            if is_goal_switch and not pos_groups and prior.target_tier_groups:
                # Switched from tier group (e.g. 华五) to concrete school (e.g. 哈工大)
                for og in prior.target_tier_groups:
                    invalidated_terms.add(og)
                prior.target_tier_groups = []
            turn_ops.append({"op": "UPDATE" if old_ts else "ADD", "slot": "target_schools", "old": old_ts, "new": prior.target_schools, "turn": turn_num})
        elif prior.target_schools:
            prior.target_schools = [s for s in prior.target_schools if s not in set(decomp.negated_schools) and s not in set(prior.excluded_schools)]
        for ns in turn_negated_schools:
            invalidated_terms.add(ns)
            turn_ops.append({"op": "DELETE", "slot": "target_schools", "value": ns, "turn": turn_num})
        # Merge ONLY schools newly negated this turn (never re-add stale inherited `decomp.negated_schools`
        # that Step B tier-group re-targeting or `reaffirmed_schools` just un-excluded!)
        prior.excluded_schools = list(dict.fromkeys([*turn_negated_schools, *prior.excluded_schools]))[:12]
        if decomp.target_advisors:
            prior.target_advisors = list(dict.fromkeys([*decomp.target_advisors, *prior.target_advisors]))[:4]
        if decomp.research_topics:
            prior.research_topics = list(dict.fromkeys([*decomp.research_topics, *prior.research_topics]))[:6]
        if decomp.negated_degrees:
            neg_deg_set = set(decomp.negated_degrees)
            old_degs = list(prior.degree_types)
            prior.degree_types = [d for d in prior.degree_types if d not in neg_deg_set]
            if prior.degree_types != old_degs:
                turn_ops.append({"op": "DELETE", "slot": "degree_types", "value": list(decomp.negated_degrees), "turn": turn_num})
        if decomp.degree_types:
            prior.degree_types = list(dict.fromkeys([*decomp.degree_types, *prior.degree_types]))[:3]

        if not turn_ops:
            turn_ops.append({"op": "NOOP", "slot": "ledger", "turn": turn_num})
        prior.memory_ops = [*prior.memory_ops, *turn_ops][-24:]
        prior.invalidated_facts = prior.invalidated_facts[-16:]

        # Sync authoritative world target/exclusion arrays (allow background_school ONLY when explicitly kept in prior.target_schools)
        allow_bg_target = bool(prior.background_school and prior.background_school in prior.target_schools)
        world.active_target_schools = [
            s
            for s in prior.target_schools
            if s
            and (allow_bg_target or s != prior.background_school)
            and s not in set(prior.excluded_schools)
        ]
        world.excluded_schools = list(prior.excluded_schools)

        # A-MEM (NeurIPS 2025) Linked Memory Evolution: prune stale mentor_commitments contradicting invalidated targets!
        # Keep commitments that explicitly acknowledge the abandonment (e.g. "既然你已放弃华五，改冲清北...").
        if invalidated_terms and world.mentor_commitments:
            evolved_commits: list[dict[str, Any]] = []
            for cm in world.mentor_commitments:
                kp = str(cm.get("key_point") or "")
                contradicts = False
                kp_lower = kp.lower()
                for term in invalidated_terms:
                    if term and term.lower() in kp_lower and not re.search(
                        rf"(?:放弃|不再考|不考|已排除|排除|切换|改考|转向).{{0,8}}{re.escape(term)}",
                        kp,
                        re.I,
                    ):
                        contradicts = True
                        break
                if not contradicts and kp:
                    for canon in extract_clean_school_names(kp):
                        if canon in invalidated_terms and not re.search(r"(?:放弃|不再考|不考|已排除|排除|切换|改考|转向)", kp):
                            contradicts = True
                            break
                if contradicts:
                    continue
                evolved_commits.append(cm)
            world.mentor_commitments = evolved_commits

        # Build rich core_question & enriched effective query when user gives a short follow-up like "考研"
        is_short_followup = len(re.findall(r"[\u4e00-\u9fffA-Za-z0-9]", raw)) <= 6
        if not is_short_followup:
            prior.core_question = raw[:240]
            enriched_query = raw
        else:
            card = prior.render_student_card(for_query=True)
            tgt = prior.render_target_summary(include_excluded=False, expand_groups=False)
            pieces = [p for p in [card, tgt, f"聚焦：{raw}"] if p]
            # Never resurrect invalidated/excluded targets from stale core_question into enriched_query!
            stale_terms = {
                *invalidated_terms,
                *(prior.excluded_tier_groups or []),
                *(prior.excluded_schools or []),
            }
            core_q_lower = prior.core_question.lower() if prior.core_question else ""
            core_q_schools = set(extract_clean_school_names(prior.core_question)) if prior.core_question else set()
            core_q_stale = (
                any(t.lower() in core_q_lower for t in stale_terms if t)
                or bool(core_q_schools & stale_terms)
            )
            if prior.core_question and prior.core_question not in raw and not core_q_stale:
                pieces.append(f"原问题：{prior.core_question[:100]}")
            enriched_query = "；".join(pieces) if pieces else raw

        prior.extracted_this_turn = turn_facts
        world.context_ledger = prior.model_dump()
        return prior, enriched_query

    def apply_structured_intake(
        self,
        *,
        world: SharedWorldModel,
        intake: dict[str, Any],
        utterance_id: str,
    ) -> ContextMemorySnapshot:
        """Persist structured memory from New-Project Intake modal or in-chat Clarification Widgets."""
        clean_ledger = (
            {k: v for k, v in world.context_ledger.items() if not str(k).startswith("_")}
            if isinstance(world.context_ledger, dict)
            else {}
        )
        prior = ContextMemorySnapshot.model_validate(clean_ledger) if clean_ledger else ContextMemorySnapshot()
        # Wipe unconfirmed stale StudentTwin fields before applying fresh structured intake!
        if world.profile_seeded_from_twin:
            old_dump = world.profile.model_dump()
            cleaned_prof = {k: v for k, v in old_dump.items() if k in world.slot_evidence}
            world.profile = StudentProfileState.model_validate(cleaned_prof)
        prof_dict = world.profile.model_dump()
        turn_num = int(getattr(world, "turn_count", 0) or 0) + 1
        ops: list[dict[str, Any]] = []

        def _as_scalar_str(val: Any) -> str:
            if val is None or isinstance(val, (bool, dict, list, tuple, set)):
                return ""
            return str(val).strip()

        def _set_str(slot: str, val: Any, *, profile_key: str | None = None) -> None:
            s = _as_scalar_str(val)
            if not s or s in {"暂不填", "未考", "暂未模考", "未知", "暂不确定"}:
                return
            old = getattr(prior, slot)
            if old != s:
                ops.append({"op": "UPDATE" if old else "ADD", "slot": slot, "old": old, "new": s, "turn": turn_num})
            setattr(prior, slot, s)
            if profile_key:
                prof_dict[profile_key] = s
                world.slot_evidence[profile_key] = utterance_id

        bg_school = _as_scalar_str(intake.get("background_school"))
        if bg_school:
            _set_str("background_school", bg_school)
            inferred = infer_university_tier(bg_school)
            if inferred:
                _set_str("school_tier", inferred, profile_key="school_tier")
        if intake.get("school_tier"):
            _set_str("school_tier", intake["school_tier"], profile_key="school_tier")
        if intake.get("major"):
            raw_m = _as_scalar_str(intake["major"])
            if raw_m:
                _set_str("major", _CANONICAL_MAJOR_MAP.get(raw_m, raw_m), profile_key="major")
        if intake.get("grade_detail"):
            gd = _as_scalar_str(intake["grade_detail"])
            if gd:
                _set_str("grade_detail", gd)
                short_g = gd[:2] if gd.startswith(("大一", "大二", "大三", "大四", "大五", "研一", "研二", "研三", "高三")) else ("往届" if "毕业" in gd or "战" in gd else gd)
                _set_str("grade", short_g, profile_key="grade")
        elif intake.get("grade"):
            _set_str("grade", intake["grade"], profile_key="grade")
            if prior.grade and prior.grade_detail and not prior.grade_detail.startswith(prior.grade):
                prior.grade_detail = prior.grade

        # Parse numeric wheels cleanly (handles "3.45", "3.5/4.0", "88/100", "前 10%", "100%", "50% 以后", "88分", "560分", "7.0")
        raw_gpa_s = _as_scalar_str(intake.get("gpa"))
        if raw_gpa_s and raw_gpa_s not in {"暂不填", "未知"}:
            if m := re.search(r"(?<!\d)(\d{1,3}(?:\.\d{1,2})?)(?:\s*/\s*(\d{1,3}(?:\.\d)?))?(?!\d)", raw_gpa_s):
                v = float(m.group(1))
                scale_v = float(m.group(2)) if m.group(2) else None
                if 0.0 < v <= 5.0 and (scale_v is None or scale_v <= 5.0):
                    ops.append({"op": "UPDATE" if prior.gpa is not None else "ADD", "slot": "gpa", "old": prior.gpa, "new": v, "turn": turn_num})
                    prior.gpa = v
                    if scale_v is not None:
                        prior.gpa_scale = scale_v
                    prof_dict["gpa"] = v
                    world.slot_evidence["gpa"] = utterance_id
                elif 40.0 <= v <= 100.0:
                    ops.append({"op": "UPDATE" if prior.avg_score is not None else "ADD", "slot": "avg_score", "old": prior.avg_score, "new": v, "turn": turn_num})
                    prior.avg_score = v
                    prof_dict["avg_score"] = v
                    world.slot_evidence["avg_score"] = utterance_id

        raw_avg_s = _as_scalar_str(intake.get("avg_score"))
        if raw_avg_s and raw_avg_s not in {"暂不填", "未知"}:
            if m := re.search(r"(?<!\d)(100(?:\.0{1,2})?|\d{2}(?:\.\d{1,2})?)(?!\d)", raw_avg_s):
                av = float(m.group(1))
                if 40.0 <= av <= 100.0:
                    ops.append({"op": "UPDATE" if prior.avg_score is not None else "ADD", "slot": "avg_score", "old": prior.avg_score, "new": av, "turn": turn_num})
                    prior.avg_score = av
                    prof_dict["avg_score"] = av
                    world.slot_evidence["avg_score"] = utterance_id

        raw_rank_s = _as_scalar_str(intake.get("rank_pct"))
        if raw_rank_s and raw_rank_s not in {"暂不填", "未知"}:
            parsed_rank: float | None = None
            if re.search(r"50%\s*以后|50\s*%?\s*以后|后\s*50%", raw_rank_s):
                parsed_rank = 75.0
            elif m := re.search(r"(?<!\d)(100(?:\.0{1,2})?|\d{1,2}(?:\.\d{1,2})?)(?!\d)", raw_rank_s):
                cand_rank = float(m.group(1))
                if 0.0 < cand_rank <= 100.0:
                    parsed_rank = cand_rank
            if parsed_rank is not None:
                ops.append({"op": "UPDATE" if prior.rank_pct is not None else "ADD", "slot": "rank_pct", "old": prior.rank_pct, "new": parsed_rank, "turn": turn_num})
                prior.rank_pct = parsed_rank
                prof_dict["rank_pct"] = parsed_rank
                world.slot_evidence["rank_pct"] = utterance_id

        int_slot_bounds = {
            "cet4_score": (220, 710),
            "cet6_score": (220, 710),
            "toefl_score": (1, 120),
        }
        for int_slot, (lo_b, hi_b) in int_slot_bounds.items():
            raw_v_s = _as_scalar_str(intake.get(int_slot))
            if raw_v_s and raw_v_s not in {"未考", "暂不填"}:
                if m := re.search(r"(?<!\d)(\d+)(?!\d)", raw_v_s):
                    iv = int(m.group(1))
                    if lo_b <= iv <= hi_b:
                        ops.append({"op": "UPDATE" if getattr(prior, int_slot) else "ADD", "slot": int_slot, "new": iv, "turn": turn_num})
                        setattr(prior, int_slot, iv)

        raw_ielts_s = _as_scalar_str(intake.get("ielts_score"))
        if raw_ielts_s and raw_ielts_s not in {"未考", "暂不填"}:
            if m := re.search(r"(?<!\d)(\d(?:\.\d)?)(?!\d)", raw_ielts_s):
                fv = float(m.group(1))
                if 4.0 <= fv <= 9.0:
                    ops.append({"op": "UPDATE" if prior.ielts_score else "ADD", "slot": "ielts_score", "new": fv, "turn": turn_num})
                    prior.ielts_score = fv

        if intake.get("tem8_score"):
            _set_str("tem8_score", intake["tem8_score"])
        if intake.get("study_progress"):
            _set_str("study_progress", intake["study_progress"])

        # Mock exam scores (dict or flat keys like mock_math_score / mock_408_score / mock_english_score / mock_total_score)
        mock_map = dict(prior.mock_scores or {})
        flat_mock_keys = {
            "mock_total_score": "总分",
            "mock_math_score": "数学",
            "mock_408_score": "专业课/408",
            "mock_english_score": "英语",
            "mock_politics_score": "政治",
        }
        for fk, label in flat_mock_keys.items():
            val = _as_scalar_str(intake.get(fk))
            if val and val not in {"暂未模考", "暂不填", "未考"}:
                mock_map[label] = val if val.endswith("分") else f"{val}分"
                ops.append({"op": "UPDATE", "slot": fk, "new": mock_map[label], "turn": turn_num})
        if isinstance(intake.get("mock_scores"), dict):
            for k, v in intake["mock_scores"].items():
                sv = _as_scalar_str(v)
                if sv and sv not in {"暂未模考", "暂不填"}:
                    mock_map[str(k)] = sv
        if mock_map:
            prior.mock_scores = mock_map

        # Text / list fields: target_summer_camp, certificate_or_proof, research_detail, target_schools, selected_topics
        camp_txt = _as_scalar_str(intake.get("target_summer_camp"))
        if camp_txt:
            camps = [c.strip() for c in re.split(r"[,，、;；\s]+", camp_txt) if c.strip()]
            prior.target_summer_camps = list(dict.fromkeys([*camps, *prior.target_summer_camps]))[:5]
            ops.append({"op": "ADD", "slot": "target_summer_camps", "new": camps, "turn": turn_num})
        cert_txt = _as_scalar_str(intake.get("certificate_or_proof"))
        if cert_txt:
            certs = [c.strip() for c in re.split(r"[,，、;；\n]+", cert_txt) if c.strip()]
            prior.certificates_needed = list(dict.fromkeys([*certs, *prior.certificates_needed]))[:6]
            ops.append({"op": "ADD", "slot": "certificates_needed", "new": certs, "turn": turn_num})
        research_txt = _as_scalar_str(intake.get("research_detail"))
        if research_txt:
            prior.research_topics = list(dict.fromkeys([research_txt[:48], *prior.research_topics]))[:6]
            prof_dict["experience"] = research_txt[:200]
            world.slot_evidence["experience"] = utterance_id
            ops.append({"op": "ADD", "slot": "research_topics", "new": research_txt[:48], "turn": turn_num})

        raw_targets = intake.get("target_schools")
        if raw_targets is None:
            raw_targets = intake.get("target_hint")
        target_items: list[str] = []
        if isinstance(raw_targets, (list, tuple)):
            for item in raw_targets:
                s_item = _as_scalar_str(item)
                if s_item:
                    target_items.extend(x.strip() for x in re.split(r"[,，、;；\n]+", s_item) if x.strip())
        else:
            s_hint = _as_scalar_str(raw_targets)
            if s_hint:
                target_items.extend(x.strip() for x in re.split(r"[,，、;；\n]+", s_hint) if x.strip())
        target_items = list(dict.fromkeys(target_items))[:8]
        if target_items:
            target_hint = "、".join(target_items)
            # Parse target groups (e.g. 华五/清北) & concrete schools cleanly without Python list repr pollution
            sub_facts = extract_turn_context_facts(f"我想考{target_hint}")
            if sub_facts.get("target_tier_groups"):
                new_grps = list(sub_facts["target_tier_groups"])
                for ng in new_grps:
                    prior.excluded_tier_groups = [g for g in prior.excluded_tier_groups if g != ng]
                    ng_members = set(TARGET_GROUP_EXPANSIONS.get(ng, {}).get("members") or [])
                    prior.excluded_schools = [s for s in prior.excluded_schools if s not in ng_members]
                prior.target_tier_groups = list(dict.fromkeys([*new_grps, *prior.target_tier_groups]))[:4]
            decomp_t = decompose_compound_query(f"我想考{target_hint}")
            resolved_schools: list[str] = list(decomp_t.active_target_schools)
            group_tokens_lower = {g.lower() for g in (sub_facts.get("target_tier_groups") or [])}
            for item in target_items:
                if item.lower() in group_tokens_lower:
                    continue
                item_canons = extract_clean_school_names(item)
                if item_canons and all(c in resolved_schools for c in item_canons):
                    continue
                if any(item in s or s in item for s in resolved_schools):
                    continue
                resolved_schools.append(item[:30])
            if resolved_schools:
                re_set = set(resolved_schools)
                prior.excluded_schools = [s for s in prior.excluded_schools if s not in re_set]
                prior.excluded_tier_groups = [
                    g for g in prior.excluded_tier_groups
                    if not (set(TARGET_GROUP_EXPANSIONS.get(g, {}).get("members") or []) & re_set)
                ]
                prior.target_schools = list(dict.fromkeys([*resolved_schools, *prior.target_schools]))[:6]
                world.active_target_schools = list(prior.target_schools)
            # Always synchronize world.excluded_schools even when only a tier group (e.g. ["华五"]) was re-selected!
            world.excluded_schools = list(prior.excluded_schools)
            ops.append({"op": "ADD", "slot": "target_hint", "new": target_hint[:60], "turn": turn_num})

        raw_courses = intake.get("completed_courses")
        if isinstance(raw_courses, str) and raw_courses.strip():
            raw_courses = [c.strip() for c in re.split(r"[,，、;；/\n]+", raw_courses) if c.strip()]
        if isinstance(raw_courses, list) and raw_courses:
            clean_courses = list(dict.fromkeys([str(c).strip() for c in raw_courses if str(c).strip()]))[:15]
            if clean_courses:
                prior.completed_courses = clean_courses
                prof_dict["completed_courses"] = clean_courses
                world.slot_evidence["completed_courses"] = utterance_id
                ops.append({"op": "UPDATE", "slot": "completed_courses", "new": clean_courses, "turn": turn_num})

        raw_hours = intake.get("available_weekly_hours")
        if raw_hours is not None and str(raw_hours).strip() not in {"", "暂不填"}:
            m_hr = re.search(r"(\d{1,2}(?:\.\d)?)", str(raw_hours))
            if m_hr:
                hrs = float(m_hr.group(1))
                if 0.0 < hrs <= 100.0:
                    prior.available_weekly_hours = hrs
                    prof_dict["available_weekly_hours"] = hrs
                    world.slot_evidence["available_weekly_hours"] = utterance_id
                    ops.append({"op": "UPDATE", "slot": "available_weekly_hours", "new": hrs, "turn": turn_num})

        _set_str("available_time_pattern", intake.get("available_time_pattern"), profile_key="available_time_pattern")

        raw_topics = intake.get("selected_topics")
        if isinstance(raw_topics, list) and raw_topics:
            clean_topics = [_as_scalar_str(t) for t in raw_topics if _as_scalar_str(t)][:8]
            prior.selected_topics = clean_topics
            world.selected_topics = clean_topics
            # Map both canonical English keys AND Chinese catalog labels to canonical topic + target_paths
            topic_alias_map = {
                "positioning": ("positioning", ["考研"]),
                "recommendation": ("recommendation", ["保研"]),
                "pathway": ("pathway", ["考研"]),
                "preparation": ("preparation", ["考研"]),
                "advisor": ("advisor", ["保研"]),
                "timeline": ("preparation", ["考研"]),
                "special_track": ("positioning", ["考研"]),
                "考研择校与三档梯度": ("positioning", ["考研"]),
                "保研推免与夏令营": ("recommendation", ["保研"]),
                "考研/保研/出国/就业路径权衡": ("pathway", ["考研", "保研"]),
                "408/数学/复试机试备考": ("preparation", ["考研"]),
                "科研项目与导师套磁": ("advisor", ["保研"]),
                "真实校历排期与材料清单": ("preparation", ["考研"]),
                "跨考/二战/专升本风险评估": ("positioning", ["考研"]),
                "course_selection": ("course_selection", ["选课"]),
                "research_onboarding": ("research_onboarding", ["科研入门"]),
                "practice_planning": ("practice_planning", ["实践安排"]),
                "课程取舍与学分规划": ("course_selection", ["选课"]),
                "本科生科研入门与进组": ("research_onboarding", ["科研入门"]),
                "实践安排与实习平衡": ("practice_planning", ["实践安排"]),
            }

            def _resolve_topic_label(label: str) -> tuple[str | None, list[str]]:
                if label in topic_alias_map:
                    return topic_alias_map[label]
                paths: list[str] = []
                if re.search(r"保研|推免|夏令营|直博", label):
                    paths.append("保研")
                if re.search(r"考研|408|数学|复试|择校|跨考|二战|专升本|校历", label):
                    paths.append("考研")
                if re.search(r"就业|秋招|春招", label):
                    paths.append("就业")
                if re.search(r"套磁|导师|科研", label):
                    return ("advisor", paths or ["保研"])
                if re.search(r"保研|推免|夏令营", label):
                    return ("recommendation", paths or ["保研"])
                if re.search(r"权衡|路径|对比", label):
                    return ("pathway", paths or ["考研"])
                if re.search(r"备考|408|数学|复试|校历|材料", label):
                    return ("preparation", paths or ["考研"])
                if re.search(r"择校|定位|梯度|跨考|二战|专升本", label):
                    return ("positioning", paths or ["考研"])
                return (None, paths)

            inferred_paths: list[str] = []
            resolved_active_topic = ""
            for cand_t in clean_topics:
                canon_t, paths_t = _resolve_topic_label(cand_t)
                inferred_paths.extend(paths_t)
                if not resolved_active_topic and canon_t in {
                    "positioning",
                    "recommendation",
                    "pathway",
                    "preparation",
                    "advisor",
                    "course_selection",
                    "research_onboarding",
                    "practice_planning",
                }:
                    resolved_active_topic = canon_t
            inferred_paths = list(dict.fromkeys(inferred_paths))
            if inferred_paths:
                prior.target_paths = list(dict.fromkeys([*inferred_paths, *prior.target_paths]))[:4]
                prof_dict["target_paths"] = list(prior.target_paths)
                world.slot_evidence["target_paths"] = utterance_id
            if resolved_active_topic:
                world.active_topic = resolved_active_topic
            ops.append({"op": "UPDATE", "slot": "selected_topics", "new": clean_topics, "turn": turn_num})

        # Sync language summary into StudentProfileState
        if lang_summary := _format_language_summary(prior):
            if prof_dict.get("language_score") != lang_summary:
                prof_dict["language_score"] = lang_summary
                world.slot_evidence["language_score"] = utterance_id

        world.profile = StudentProfileState.model_validate(prof_dict)
        world.profile_seeded_from_twin = False
        if ops:
            prior.memory_ops = [*prior.memory_ops, *ops][-24:]
            world.remember_unit(
                "structured_intake",
                f"写入结构化记忆：{prior.render_student_card() or '已更新'}",
                source="user_confirmed",
                salience=0.98,
            )
        world.context_ledger = prior.model_dump()
        world.version += 1
        return prior
