"""方案文档 doc2 §2.1–2.2 的 32 组件登记表。

这里只做登记：组件名称、中文标签、一级/二级维度、是否参与编码，
以及和现有语料提取键的别名关系。除 Name 外的 31 个组件参与编码；
其中能在访谈字面证据中读到的（如学历、目标、正负向触发词）由
``corpus.ATTRIBUTE_RULES`` 填充，其余组件因证据不足保持为空，流水线不臆造。

注意：这 32 个组件是“人物属性”，与 ``corpus.COMPONENTS`` 里的 8 个
招生咨询主题并非同一层概念，二者互不替代。
"""
from __future__ import annotations

from dataclasses import asdict, dataclass

GROUP_LABELS: dict[str, str] = {
    "personal": "个人属性",
    "personality": "性格",
    "relational": "人际",
    "motivational": "动机",
    "capability": "能力",
}


@dataclass(frozen=True)
class Component:
    key: str
    label: str
    group: str
    subgroup: str
    coded: bool = True
    # 现有语料里与之对应的提取组件；None 表示尚无对应语料规则。
    extraction_key: str | None = None


COMPONENTS_32: tuple[Component, ...] = (
    # 个人属性（9）
    Component("name", "姓名", "personal", "基础信息", coded=False),
    Component("age", "年龄", "personal", "基础信息"),
    Component("gender", "性别", "personal", "基础信息"),
    Component("origin", "籍贯", "personal", "基础信息"),
    Component("appearance", "外貌", "personal", "基础信息"),
    Component("location", "居住地", "personal", "社会状态"),
    Component("occupation", "职业", "personal", "社会状态"),
    Component("income", "收入", "personal", "社会状态"),
    Component("asset_tier", "总资产档位", "personal", "社会状态"),
    # 性格（9）
    Component("big_five_openness", "大五-开放性", "personality", "大五人格"),
    Component("big_five_conscientiousness", "大五-尽责性", "personality", "大五人格"),
    Component("big_five_extraversion", "大五-外向性", "personality", "大五人格"),
    Component("big_five_agreeableness", "大五-宜人性", "personality", "大五人格"),
    Component("big_five_neuroticism", "大五-神经质", "personality", "大五人格"),
    Component("like", "喜欢", "personality", "偏好"),
    Component("hate", "厌恶", "personality", "偏好"),
    Component("positive_traits", "正向特质", "personality", "特质"),
    Component("negative_traits", "负向特质", "personality", "特质"),
    # 人际（6）
    Component("public_context", "普通情境表现", "relational", "情境表现"),
    Component("intimate_context", "亲密情境表现", "relational", "情境表现"),
    Component("conflict_context", "冲突情境表现", "relational", "情境表现"),
    Component("positive_relationship", "正向关系", "relational", "关系性质"),
    Component("negative_relationship", "负向关系", "relational", "关系性质"),
    Component("neutral_relationship", "中性关系", "relational", "关系性质"),
    # 动机（3）
    Component("goal", "目标", "motivational", "目标与价值"),
    Component("morality", "道德取向", "motivational", "目标与价值"),
    Component("worldview", "世界观", "motivational", "目标与价值"),
    # 能力（5）
    Component("skills", "技能与专长", "capability", "知识与技能"),
    Component("education", "教育背景", "capability", "知识与技能"),
    Component("negative_triggers", "负向触发词", "capability", "情绪与行为",
              extraction_key="emotion_negative"),
    Component("positive_triggers", "正向触发词", "capability", "情绪与行为",
              extraction_key="emotion_positive"),
    Component("reaction_chain", "反应链", "capability", "情绪与行为"),
)

COMPONENT_MAP: dict[str, Component] = {component.key: component for component in COMPONENTS_32}
CODED_COMPONENTS: tuple[Component, ...] = tuple(c for c in COMPONENTS_32 if c.coded)
EXTRACTION_ALIASES: dict[str, str] = {
    c.extraction_key: c.key for c in COMPONENTS_32 if c.extraction_key
}


def component_catalog() -> dict:
    """把登记表转成可序列化报告，供流水线与年度演化共用。"""
    groups: dict[str, list[dict]] = {}
    for component in COMPONENTS_32:
        groups.setdefault(component.group, []).append(
            {
                "key": component.key,
                "label": component.label,
                "subgroup": component.subgroup,
                "coded": component.coded,
            }
        )
    return {
        "total": len(COMPONENTS_32),
        "coded": len(CODED_COMPONENTS),
        "groups": {key: {"label": GROUP_LABELS[key], "items": items}
                   for key, items in groups.items()},
        "components": [asdict(component) for component in COMPONENTS_32],
    }
