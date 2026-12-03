"""LEPIS 画像流水线的数据模型：证据 → 初始编码 → 规范编码 → 主题 → 画像陈述。

严格复现三篇核心方案文章的 S1–S7 与模板 A/B/C/E：
1. 完整 32 Component 开放式组件库（5 大一级维度，31 参与提取 + Name 独立生成）；
2. 「智晤圆桌」学生 / 教师双角色分层 Schema（区分 Fixed/Stable/Adaptive 与 必要核心/60%自适应）；
3. 模板 B 完整 InitialCode 溯源字段、模板 C 完整 Theme 审核与版本字段、独立行为辅助参数；
4. 所有可核查陈述均可沿 PersonaClaim → Theme → UniqueCode → InitialCode → 原始字段/访谈原话逐层回溯。
"""
from __future__ import annotations

from enum import Enum
from typing import Any, Literal, Optional

from pydantic import BaseModel, ConfigDict, Field

SourceType = Literal["structured", "interview"]
ReviewStatus = Literal["pending", "needs_review", "auto_reviewed", "approved", "rejected"]
AttributeLayer = Literal["fixed", "stable", "adaptive"]
ValueType = Literal["single", "multi", "enum_binned"]
PersonaRole = Literal["generic", "student", "teacher"]


class EvidenceType(str, Enum):
    DIRECT = "direct"        # 受访者明确说出
    INFERRED = "inferred"    # 由上下文合理归纳


class Polarity(str, Enum):
    SUPPORT = "support"      # 支持某特征
    DENY = "deny"            # 明确否认某特征


class ComponentSpec(BaseModel):
    """模板 A：角色组件 / Schema 规范条目。"""
    model_config = ConfigDict(extra="forbid")

    key: str
    l1_dimension: str
    l2_dimension: str = "—"
    cn_name: str
    description: str
    layer: AttributeLayer = "stable"
    value_type: ValueType = "multi"
    required_core: bool = False               # 组会 M4：必要核心属性（如年龄/年级/职称/专业）
    participates_in_extraction: bool = True   # Name=False，不参与编码提取与覆盖率计算
    evidence_sources: list[str] = Field(default_factory=lambda: ["interview"])
    enum_bins: list[str] = Field(default_factory=list)
    mapped_from_32: list[str] = Field(default_factory=list)


# ---------------------------------------------------------------------------
# 完整 32 个 Component 开放式人物画像组件库（严格对应方案第 2.2 节）
# ---------------------------------------------------------------------------
COMPONENTS_32: list[ComponentSpec] = [
    # 一、个人属性 Personal Attributes (9 项，含 Name)
    ComponentSpec(key="Name", l1_dimension="个人属性 Personal Attributes", cn_name="姓名",
                  description="合成姓名，单独赋予，不参与提取与覆盖率筛选", layer="fixed",
                  value_type="single", required_core=True, participates_in_extraction=False,
                  evidence_sources=["synthetic"]),
    ComponentSpec(key="Age", l1_dimension="个人属性 Personal Attributes", cn_name="年龄",
                  description="年龄或年龄段分档", layer="fixed", value_type="enum_binned",
                  required_core=True, evidence_sources=["structured", "interview"],
                  enum_bins=["18-22岁", "23-29岁", "30-39岁", "40-49岁", "50岁及以上"]),
    ComponentSpec(key="Gender", l1_dimension="个人属性 Personal Attributes", cn_name="性别",
                  description="性别", layer="fixed", value_type="enum_binned",
                  required_core=False, evidence_sources=["structured", "interview"],
                  enum_bins=["男", "女"]),
    ComponentSpec(key="Origin", l1_dimension="个人属性 Personal Attributes", cn_name="出身地",
                  description="籍贯或成长地背景", layer="fixed", value_type="single",
                  evidence_sources=["structured", "interview"]),
    ComponentSpec(key="Appearance", l1_dimension="个人属性 Personal Attributes", cn_name="外貌",
                  description="外貌与衣着印象特征", layer="fixed", value_type="multi",
                  evidence_sources=["interview"]),
    ComponentSpec(key="Location", l1_dimension="个人属性 Personal Attributes", cn_name="居住地",
                  description="当前居住城市或地区（单值）", layer="fixed", value_type="single",
                  evidence_sources=["structured", "interview"]),
    ComponentSpec(key="Occupation", l1_dimension="个人属性 Personal Attributes", cn_name="职业",
                  description="当前职业与岗位角色", layer="fixed", value_type="single",
                  required_core=True, evidence_sources=["structured", "interview"]),
    ComponentSpec(key="Income", l1_dimension="个人属性 Personal Attributes", cn_name="收入",
                  description="收入水平分档（单值）", layer="fixed", value_type="enum_binned",
                  evidence_sources=["structured", "interview"],
                  enum_bins=["无稳定收入/学生", "低收入档", "中等收入档", "中高收入档", "高收入档"]),
    ComponentSpec(key="Total Asset Tier", l1_dimension="个人属性 Personal Attributes", cn_name="总资产档位",
                  description="家庭或个人总资产档位（单值）", layer="fixed", value_type="enum_binned",
                  evidence_sources=["structured", "interview"],
                  enum_bins=["起步档", "稳健档", "宽裕档", "高净值档"]),

    # 二、性格特征 Personality Traits (9 项)
    ComponentSpec(key="Extraversion", l1_dimension="性格特征 Personality Traits",
                  l2_dimension="Big Five 五大人格", cn_name="外向性",
                  description="社交主动性与外向程度", layer="stable", value_type="multi"),
    ComponentSpec(key="Conscientiousness", l1_dimension="性格特征 Personality Traits",
                  l2_dimension="Big Five 五大人格", cn_name="尽责性",
                  description="计划性、自律与执行严谨度", layer="stable", value_type="multi"),
    ComponentSpec(key="Agreeableness", l1_dimension="性格特征 Personality Traits",
                  l2_dimension="Big Five 五大人格", cn_name="宜人性",
                  description="合作友善与共情包容程度", layer="stable", value_type="multi"),
    ComponentSpec(key="Neuroticism", l1_dimension="性格特征 Personality Traits",
                  l2_dimension="Big Five 五大人格", cn_name="神经质",
                  description="焦虑敏感与情绪波动倾向", layer="stable", value_type="multi"),
    ComponentSpec(key="Openness", l1_dimension="性格特征 Personality Traits",
                  l2_dimension="Big Five 五大人格", cn_name="开放性",
                  description="接受新事物与观点弹性程度", layer="stable", value_type="multi"),
    ComponentSpec(key="Like", l1_dimension="性格特征 Personality Traits",
                  l2_dimension="Preference 个人偏好", cn_name="喜欢的事物",
                  description="日常兴趣、偏好及消费/活动倾向", layer="stable", value_type="multi"),
    ComponentSpec(key="Hate", l1_dimension="性格特征 Personality Traits",
                  l2_dimension="Preference 个人偏好", cn_name="讨厌的事物",
                  description="排斥与反感的事物或做法", layer="stable", value_type="multi"),
    ComponentSpec(key="Positive Traits", l1_dimension="性格特征 Personality Traits",
                  l2_dimension="Character 性格特质", cn_name="正面性格特征",
                  description="积极正向的性格特点", layer="stable", value_type="multi"),
    ComponentSpec(key="Negative Traits", l1_dimension="性格特征 Personality Traits",
                  l2_dimension="Character 性格特质", cn_name="负面性格特征",
                  description="易引发困扰或局限的性格弱点", layer="stable", value_type="multi"),

    # 三、人际关系 Interpersonal Relationships (6 项)
    ComponentSpec(key="In Normal Situations", l1_dimension="人际关系 Interpersonal Relationships",
                  l2_dimension="Social Interaction 社交互动", cn_name="普通情境下的表现",
                  description="常规社交与日常交流中的表现与话术风格", layer="stable", value_type="multi"),
    ComponentSpec(key="In Close Relationships", l1_dimension="人际关系 Interpersonal Relationships",
                  l2_dimension="Social Interaction 社交互动", cn_name="亲密关系中的表现",
                  description="面对家人、密友或熟人时的互动特点", layer="stable", value_type="multi"),
    ComponentSpec(key="In Conflict Situations", l1_dimension="人际关系 Interpersonal Relationships",
                  l2_dimension="Social Interaction 社交互动", cn_name="冲突情境下的表现",
                  description="面对分歧、质疑或压力时的处理方式", layer="stable", value_type="multi"),
    ComponentSpec(key="Positive Relationships", l1_dimension="人际关系 Interpersonal Relationships",
                  l2_dimension="Relationships 关系类型", cn_name="正向人际关系",
                  description="提供支持与信任的积极人际关系", layer="fixed", value_type="multi"),
    ComponentSpec(key="Negative Relationships", l1_dimension="人际关系 Interpersonal Relationships",
                  l2_dimension="Relationships 关系类型", cn_name="负向人际关系",
                  description="存在紧张或摩擦的负向人际关系", layer="fixed", value_type="multi"),
    ComponentSpec(key="Neutral Relationships", l1_dimension="人际关系 Interpersonal Relationships",
                  l2_dimension="Relationships 关系类型", cn_name="中性人际关系",
                  description="一般同事、同学或事务性人际关系", layer="fixed", value_type="multi"),

    # 四、动机 Motivations (3 项)
    ComponentSpec(key="Goal", l1_dimension="动机 Motivations", cn_name="个人目标",
                  description="近期与中长期追求目标", layer="stable", value_type="multi"),
    ComponentSpec(key="Morality", l1_dimension="动机 Motivations", cn_name="道德原则",
                  description="底线原则与行为准则", layer="stable", value_type="multi"),
    ComponentSpec(key="Worldview", l1_dimension="动机 Motivations", cn_name="世界观",
                  description="核心价值观、决策权衡观（如性价比/长期主义）", layer="stable", value_type="multi"),

    # 五、能力 Abilities (5 项)
    ComponentSpec(key="Skills/Expertise", l1_dimension="能力 Abilities",
                  l2_dimension="Knowledge and Skills 知识与技能", cn_name="技能与专业知识",
                  description="专业能力、技能与擅长领域", layer="fixed", value_type="multi"),
    ComponentSpec(key="Education", l1_dimension="能力 Abilities",
                  l2_dimension="Knowledge and Skills 知识与技能", cn_name="教育背景",
                  description="最高学历、学校与专业背景", layer="fixed", value_type="enum_binned",
                  evidence_sources=["structured", "interview"],
                  enum_bins=["高中及以下", "专科", "本科在读", "本科毕业", "硕士在读/毕业", "博士在读/毕业"]),
    ComponentSpec(key="negative_triggers", l1_dimension="能力 Abilities",
                  l2_dimension="Emotional Triggers and Reactions 情绪触发与反应", cn_name="负面情绪触发因素",
                  description="易引起警惕、烦躁或拒绝的敏感话题与痛点", layer="stable", value_type="multi"),
    ComponentSpec(key="positive_triggers", l1_dimension="能力 Abilities",
                  l2_dimension="Emotional Triggers and Reactions 情绪触发与反应", cn_name="正面情绪触发因素",
                  description="易提升表达意愿与信任感的话题或反馈", layer="stable", value_type="multi"),
    ComponentSpec(key="reaction_chain", l1_dimension="能力 Abilities",
                  l2_dimension="Emotional Triggers and Reactions 情绪触发与反应", cn_name="情绪与行为反应链",
                  description="情绪受触发后的典型递进反应顺序", layer="stable", value_type="multi"),
]

COMPONENTS_32_MAP: dict[str, ComponentSpec] = {c.key: c for c in COMPONENTS_32}
ACTIVE_31_COMPONENTS: list[str] = [c.key for c in COMPONENTS_32 if c.participates_in_extraction]


# ---------------------------------------------------------------------------
# 「智晤圆桌」学生 / 教师双角色分层 Schema（严格对齐模式卡第 5.1 节、模板 A 及组会 M3/M4）
# ---------------------------------------------------------------------------
STUDENT_SCHEMA_SPECS: list[ComponentSpec] = [
    ComponentSpec(key="Name", l1_dimension="基础身份", cn_name="合成姓名",
                  description="模拟学生代号/合成姓名（独立生成）", layer="fixed",
                  value_type="single", required_core=True, participates_in_extraction=False,
                  evidence_sources=["synthetic"], mapped_from_32=["Name"]),
    ComponentSpec(key="age_grade", l1_dimension="个人属性", cn_name="年龄与年级阶段",
                  description="学生年龄档位与所处年级/报考身份", layer="fixed",
                  value_type="enum_binned", required_core=True,
                  evidence_sources=["structured", "interview"],
                  enum_bins=["低年级本科(大一/大二,18-20岁)", "高年级本科(大三/大四,20-22岁)",
                             "往届/二战在职考生(23-28岁)", "研究生在读/申博阶段(23-27岁)"],
                  mapped_from_32=["Age", "Education"]),
    ComponentSpec(key="major_background", l1_dimension="个人属性", cn_name="专业背景",
                  description="当前所属学科大类与专业方向", layer="fixed",
                  value_type="single", required_core=True,
                  evidence_sources=["structured", "interview"],
                  mapped_from_32=["Occupation", "Education"]),
    ComponentSpec(key="origin_tier", l1_dimension="个人属性", cn_name="院校层次与生源背景",
                  description="本科院校背景与基础条件", layer="fixed",
                  value_type="single", required_core=True,
                  evidence_sources=["structured", "interview"],
                  mapped_from_32=["Origin", "Location"]),
    ComponentSpec(key="course_foundation", l1_dimension="知识与技能", cn_name="已修课程与知识基础",
                  description="绩点/排名、数学英语或跨考先修与科研项目基础", layer="fixed",
                  value_type="multi", required_core=True,
                  evidence_sources=["structured", "interview"],
                  mapped_from_32=["Education", "Skills/Expertise"]),
    ComponentSpec(key="stage_goal", l1_dimension="动机", cn_name="阶段目标",
                  description="考研、保研、读博、留学、跨考或就业等核心升学目标", layer="stable",
                  value_type="multi", required_core=True,
                  evidence_sources=["interview"],
                  mapped_from_32=["Goal"]),
    ComponentSpec(key="planning_orientation", l1_dimension="动机", cn_name="规划取向与权衡观",
                  description="冲名校/求稳上岸/重就业回报/学术深造等决策取向", layer="stable",
                  value_type="multi", required_core=False,
                  evidence_sources=["interview"],
                  mapped_from_32=["Worldview", "Morality"]),
    ComponentSpec(key="learning_preference", l1_dimension="偏好", cn_name="学习与实践偏好",
                  description="偏好的学习节奏、备考方式或科研实践倾向", layer="stable",
                  value_type="multi", required_core=False,
                  evidence_sources=["interview"],
                  mapped_from_32=["Like", "Hate"]),
    ComponentSpec(key="personality_openness", l1_dimension="大五人格", cn_name="认知倾向与开放程度",
                  description="焦虑感、自律性、开放度与对建议的接受弹性", layer="stable",
                  value_type="multi", required_core=False,
                  evidence_sources=["interview"],
                  mapped_from_32=["Extraversion", "Conscientiousness", "Agreeableness", "Neuroticism", "Openness"]),
    ComponentSpec(key="questioning_style", l1_dimension="社交互动与话术", cn_name="提问逻辑与表达话术",
                  description="说话语气、提问方式与常见口头表达习惯（组会 M3）", layer="stable",
                  value_type="multi", required_core=True,
                  evidence_sources=["interview"],
                  mapped_from_32=["In Normal Situations", "In Conflict Situations"]),
    ComponentSpec(key="negative_triggers", l1_dimension="情绪触发与反应", cn_name="负面情绪触发与痛点敏感词",
                  description="过往挫败经历或易触发焦虑/防御的敏感表述（组会 M5）", layer="stable",
                  value_type="multi", required_core=False,
                  evidence_sources=["interview"],
                  mapped_from_32=["negative_triggers"]),
    ComponentSpec(key="positive_triggers", l1_dimension="情绪触发与反应", cn_name="正面情绪触发因素",
                  description="能够安抚情绪或提升参与积极性的反馈方式", layer="stable",
                  value_type="multi", required_core=False,
                  evidence_sources=["interview"],
                  mapped_from_32=["positive_triggers"]),
    ComponentSpec(key="reaction_chain", l1_dimension="情绪触发与反应", cn_name="情绪与行为反应链",
                  description="情绪受挫后的典型反应递进链条", layer="stable",
                  value_type="multi", required_core=False,
                  evidence_sources=["interview"],
                  mapped_from_32=["reaction_chain"]),
    ComponentSpec(key="current_concern", l1_dimension="动态状态", cn_name="当前关注点与核心疑问",
                  description="本次访谈中最急切想解决的具体问题", layer="adaptive",
                  value_type="multi", required_core=False,
                  evidence_sources=["interview"],
                  mapped_from_32=["Goal", "In Normal Situations"]),
]

TEACHER_SCHEMA_SPECS: list[ComponentSpec] = [
    ComponentSpec(key="Name", l1_dimension="基础身份", cn_name="合成姓名",
                  description="模拟导师姓氏/合成称呼（独立生成）", layer="fixed",
                  value_type="single", required_core=True, participates_in_extraction=False,
                  evidence_sources=["synthetic"], mapped_from_32=["Name"]),
    ComponentSpec(key="title_rank", l1_dimension="个人属性", cn_name="职称与教龄档位",
                  description="资深教授/副教授/青年讲师/招办规划导师等身份与教龄", layer="fixed",
                  value_type="enum_binned", required_core=True,
                  evidence_sources=["structured", "interview"],
                  enum_bins=["资深教授/博导(教龄15年+)", "副教授/硕导(教龄8-15年)",
                             "青年教师/讲师(教龄3-7年)", "专职升学与招生规划导师"],
                  mapped_from_32=["Age", "Occupation"]),
    ComponentSpec(key="research_domain", l1_dimension="个人属性", cn_name="研究领域与学科专长",
                  description="主责专业方向与升学指导专长领域", layer="fixed",
                  value_type="multi", required_core=True,
                  evidence_sources=["structured", "interview"],
                  mapped_from_32=["Occupation", "Skills/Expertise"]),
    ComponentSpec(key="guidance_experience", l1_dimension="知识与技能", cn_name="指导经验与核心议题",
                  description="长期指导的升学路径（考研/保研/读博/跨考/就业/复试）", layer="fixed",
                  value_type="multi", required_core=True,
                  evidence_sources=["structured", "interview"],
                  mapped_from_32=["Education", "Skills/Expertise"]),
    ComponentSpec(key="knowledge_boundary", l1_dimension="知识与技能", cn_name="知识边界与禁答原则",
                  description="明确不越界承诺或拒绝编造的范围约束", layer="fixed",
                  value_type="multi", required_core=True,
                  evidence_sources=["structured", "interview"],
                  mapped_from_32=["Skills/Expertise", "Morality"]),
    ComponentSpec(key="education_philosophy", l1_dimension="动机", cn_name="育人理念",
                  description="核心指导哲学（如证据优先、止损权衡、长期学术成长）", layer="stable",
                  value_type="multi", required_core=True,
                  evidence_sources=["interview"],
                  mapped_from_32=["Goal", "Morality", "Worldview"]),
    ComponentSpec(key="advising_style", l1_dimension="社交互动与话术", cn_name="建议风格与说话话术",
                  description="严谨直接/温和共情/清单化拆解等鲜明说话风格与话术（组会 M3）", layer="stable",
                  value_type="multi", required_core=True,
                  evidence_sources=["interview"],
                  mapped_from_32=["In Normal Situations", "Extraversion", "Agreeableness", "Conscientiousness"]),
    ComponentSpec(key="emphasis_focus", l1_dimension="偏好", cn_name="阐述重点与补充方向",
                  description="讨论中习惯优先核查和补充的关键视角", layer="stable",
                  value_type="multi", required_core=False,
                  evidence_sources=["interview"],
                  mapped_from_32=["Like", "Hate"]),
    ComponentSpec(key="response_attitude", l1_dimension="社交互动与控场", cn_name="回应态度与安抚控场方式",
                  description="面对学生焦虑、质疑或偏题时的回应与安抚话术策略（组会 M7）", layer="stable",
                  value_type="multi", required_core=False,
                  evidence_sources=["interview"],
                  mapped_from_32=["In Conflict Situations", "Agreeableness", "Openness"]),
    ComponentSpec(key="negative_triggers", l1_dimension="情绪触发与反应", cn_name="负面情绪触发因素",
                  description="易触发导师警惕、严肃或拒绝的违背边界请求", layer="stable",
                  value_type="multi", required_core=False,
                  evidence_sources=["interview"],
                  mapped_from_32=["negative_triggers"]),
    ComponentSpec(key="positive_triggers", l1_dimension="情绪触发与反应", cn_name="正面情绪触发因素",
                  description="易让导师更积极投入与细致展开讨论的学生表现", layer="stable",
                  value_type="multi", required_core=False,
                  evidence_sources=["interview"],
                  mapped_from_32=["positive_triggers"]),
    ComponentSpec(key="reaction_chain", l1_dimension="情绪触发与反应", cn_name="情绪与行为反应链",
                  description="情绪下降时的典型递进回应链", layer="stable",
                  value_type="multi", required_core=False,
                  evidence_sources=["interview"],
                  mapped_from_32=["reaction_chain"]),
]


def schema_specs_for(role: PersonaRole) -> list[ComponentSpec]:
    if role == "student":
        return list(STUDENT_SCHEMA_SPECS)
    if role == "teacher":
        return list(TEACHER_SCHEMA_SPECS)
    return list(COMPONENTS_32)


class BehaviorParams(BaseModel):
    """方案 2.8 节独立行为辅助参数 + 组会 M6 观点权衡阈值。"""
    model_config = ConfigDict(extra="forbid")

    patience: float = Field(default=0.65, ge=0.0, le=1.0)
    vigilance: float = Field(default=0.45, ge=0.0, le=1.0)
    expressiveness: float = Field(default=0.60, ge=0.0, le=1.0)
    aggressiveness: float = Field(default=0.25, ge=0.0, le=1.0)
    emotional_stability: float = Field(default=0.65, ge=0.0, le=1.0)
    tradeoff_threshold: float = Field(default=0.60, ge=0.1, le=1.0)  # 观点迁移门槛（越高越坚定）


class EvidenceRef(BaseModel):
    """一条可定位的原始证据（模板 B 定位字段）。"""
    model_config = ConfigDict(extra="forbid")

    person_id: str
    quote: str
    quote_id: str = ""
    interview_id: str = ""
    chunk_id: str = ""
    turn_id: Optional[int] = None
    source_type: SourceType = "interview"
    source_field: str = ""
    source_value: str = ""
    evidence_type: EvidenceType = EvidenceType.DIRECT
    anonymized: bool = True


class InitialCode(BaseModel):
    """模板 B：从原始资料中直接提取的一条原子含义。"""
    model_config = ConfigDict(extra="forbid")

    code_id: str
    component: str
    person_id: str
    name: str
    description: str = ""
    conditions: str = ""
    source_type: SourceType = "interview"
    time_scope: str = "present"      # past / present / future / general
    stance: str = "neutral"          # positive / negative / conditional / neutral
    target_object: str = ""          # 行为对象或社交对象（如「独自」vs「与朋友」）
    polarity: Polarity = Polarity.SUPPORT
    review_status: ReviewStatus = "approved"
    evidence: EvidenceRef


class UniqueCode(BaseModel):
    """两级归并后的规范编码，保留全部成员编码、原始证据与差异说明。"""
    model_config = ConfigDict(extra="forbid")

    unique_id: str
    component: str
    canonical_name: str
    description: str = ""
    member_code_ids: list[str] = Field(default_factory=list)
    person_ids: list[str] = Field(default_factory=list)
    evidence: list[EvidenceRef] = Field(default_factory=list)
    merge_note: str = ""
    time_scope: str = "present"
    stance: str = "neutral"
    target_object: str = ""
    intra_person_merged: int = 0
    polarity: Polarity = Polarity.SUPPORT
    review_status: ReviewStatus = "approved"


class Theme(BaseModel):
    """模板 C：若干规范编码归纳出的共同模式（经四类审核并固定版本）。"""
    model_config = ConfigDict(extra="forbid")

    theme_id: str
    component: str
    name: str
    description: str = ""
    distinction_note: str = ""
    underlying_code_ids: list[str] = Field(default_factory=list)
    person_ids: list[str] = Field(default_factory=list)
    evidence: list[EvidenceRef] = Field(default_factory=list)
    review_status: ReviewStatus = "auto_reviewed"
    version: str = "v1"
    audit_notes: list[str] = Field(default_factory=list)
    needs_inference_review: bool = False
    is_low_freq_preserved: bool = False


class ThemeStatus(str, Enum):
    SUPPORT = "support"
    DENY = "deny"
    UNKNOWN = "unknown"
    CONFLICT = "conflict"


class PersonaClaim(BaseModel):
    """画像中的一条原子陈述及其完整证据链。"""
    model_config = ConfigDict(extra="forbid")

    field: str
    text: str
    theme_id: str
    unique_code_id: str
    initial_code_id: str
    quote: str
    person_id: str
    support_type: EvidenceType = EvidenceType.DIRECT
    is_rule_constrained: bool = False  # 规则约束生成的具体属性值，不计入 DP.P 分母
    time_scope: str = "present"
    condition: str = ""
    subject: str = "self"


class Persona(BaseModel):
    """一份可溯源、分层约束的合成人物画像。"""
    model_config = ConfigDict(extra="forbid")

    persona_id: str
    cluster_id: int
    seed: int
    role: PersonaRole = "generic"
    synthetic_name: str = ""
    cluster_name: str = ""
    schema_fields: list[str] = Field(default_factory=list)
    required_fields: list[str] = Field(default_factory=list)
    adaptive_fields: list[str] = Field(default_factory=list)
    fields: dict[str, str] = Field(default_factory=dict)
    claims: list[PersonaClaim] = Field(default_factory=list)
    theme_ids: list[str] = Field(default_factory=list)
    frozen_target_theme_ids: list[str] = Field(default_factory=list)
    code_ids: list[str] = Field(default_factory=list)
    fixed_layer: dict[str, Any] = Field(default_factory=dict)
    stable_layer: dict[str, Any] = Field(default_factory=dict)
    adaptive_layer: dict[str, Any] = Field(default_factory=dict)
    behavior_params: Optional[BehaviorParams] = None
    speaking_style: str = ""
    negative_triggers: list[str] = Field(default_factory=list)
    positive_triggers: list[str] = Field(default_factory=list)
    reaction_chain: list[str] = Field(default_factory=list)
    knowledge_boundary: list[str] = Field(default_factory=list)
    original_evidence_person_ids: list[str] = Field(default_factory=list)
    conflict_audit_log: list[str] = Field(default_factory=list)

    def render_text(self) -> str:
        parts = [self.fields[key] for key in self.schema_fields if self.fields.get(key)]
        return "；".join(parts) + "。" if parts else ""
