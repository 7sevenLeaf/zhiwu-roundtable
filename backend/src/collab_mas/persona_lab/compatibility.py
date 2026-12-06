"""画像兼容性校验与逻辑冲突审查（对应 S7 兼容性过滤、S9 IPC 及组会 M2 逐人核查）。

覆盖全部三篇文章与组会要求：
1. 同时间互斥事实：婚姻、职业、居住地、培养方式、学位类型、应往届、在读/已毕业、定向/非定向；
2. 组会 M2 专项核查：性别属性一致性（如男性不能含女性特征）、年龄与家庭/子女/职称一致性（如十几岁学生不谈育儿/退休）；
3. 明确相反的价值立场与行为条件；
4. 区分合法跨时间变迁（过去居住 A → 现在居住 B）与合法情境权衡（重性价比但为安全加预算、重环保但暂不买电动车），不误判为冲突；
5. 提供 ``is_comparable_pair`` 支撑 S9 精确公式 IPC = 1 - N_contradiction / N_comparable。
"""
from __future__ import annotations

import re
from typing import Any

from .schema import Persona, PersonaClaim

# 同时间互斥项：同一人物在同一时间条件下只能成立其一
EXCLUSIVE_PAIRS: list[tuple[str, str]] = [
    ("全日制", "非全日制"),
    ("学术学位", "专业学位"),
    ("学硕", "专硕"),
    ("应届", "往届"),
    ("已婚", "未婚"),
    ("定向就业", "非定向就业"),
    ("已录取", "未录取"),
    ("在读", "已毕业"),
    ("本科在读", "同等学力"),
    ("如资深教授般", "青年教师"),
    ("如年轻教师般", "资深教授"),
    ("如年轻教师般", "博士生导师"),
    ("全职教师", "全职医生"),
    ("全职工程师", "全职医生"),
    ("只考研不就业", "只找工作不考研"),
    ("坚定读博", "绝不读博"),
    ("预算上限20万", "预算不变且愿购30万"),
]

# 性别一致性互斥词（组会 M2 反例：男性角色出现女性特征）
MALE_MARKERS = ("性别：男", "性别:男", "男性", "男学生", "男生", "男教师", "男士")
FEMALE_EXCLUSIVE_MARKERS = ("性别：女", "性别:女", "女性", "女学生", "女生", "女教师", "产假", "孕期", "怀孕", "宝妈", "女生宿舍")

# 年龄-家庭/资历互斥词（组会 M2 反例：十几岁/低龄本科生谈自己孩子或退休）
YOUNG_STUDENT_MARKERS = (
    "18岁", "19岁", "20岁", "21岁", "22岁",
    "大一", "大二", "大三", "大四", "低年级本科", "高年级本科", "本科在读", "应届本科",
)
PARENT_OR_SENIOR_MARKERS = (
    "自己的孩子", "孩子上学", "两个孩子", "育儿", "子女教育", "带娃",
    "退休", "教龄15年", "教龄20年", "资深教授", "博士生导师",
)

# 跨时间转移标记：存在明确先后时间词时，居住地/职业变迁不判为同时间冲突
TEMPORAL_TRANSITION_RE = re.compile(r"(过去|曾经|此前|早年|原先).{0,24}(现在|目前|如今|后来|当前)")
# 合法兼职/转行解释词
OCCUPATION_BRIDGE_RE = re.compile(r"(转行|兼职|曾任|此前从事|后来转做|斜杠)")

# 单值字段：同一时间不允许多个不同取值
SINGLE_VALUED_FIELDS: set[str] = {
    "age", "Age", "age_grade", "grade", "gender", "Gender",
    "income", "Income", "Total Asset Tier", "location", "Location",
    "occupation", "Occupation", "marital", "title_rank", "major_background", "origin_tier",
}

_CITY_RE = re.compile(r"(?:现居|目前居住在|居住在|位于|定居)(北京|上海|广州|深圳|杭州|南京|武汉|成都|西安|长沙|天津|重庆|苏州)")


def _all_terms() -> set[str]:
    return {term for pair in EXCLUSIVE_PAIRS for term in pair}


def _contains(text: str, term: str) -> bool:
    """判断 term 是否以独立肯定语义出现（排除超串与前置否定词）。"""
    for other in _all_terms():
        if other != term and term in other and other in text:
            text = text.replace(other, "　")
    start = 0
    while True:
        index = text.find(term, start)
        if index < 0:
            return False
        prefix = text[max(0, index - 2):index]
        if not re.search(r"[不没未非无]", prefix):
            return True
        start = index + len(term)


def _has_any(text: str, markers: tuple[str, ...]) -> str | None:
    for m in markers:
        if m in text:
            idx = text.find(m)
            prefix = text[max(0, idx - 2):idx]
            if not re.search(r"[不没未非无]", prefix):
                return m
    return None


def find_conflicts(values: list[str] | dict[str, str]) -> list[tuple[str, str]]:
    """返回所有互斥冲突对。``values`` 可以是文本列表或 {字段: 文本} 映射。"""
    texts = list(values.values()) if isinstance(values, dict) else list(values)
    joined = "；".join(t for t in texts if t)
    conflicts: list[tuple[str, str]] = []

    # 1) 通用同时间互斥对
    for left, right in EXCLUSIVE_PAIRS:
        if _contains(joined, left) and _contains(joined, right):
            # 若涉及职业且文本包含明确转行/兼职/跨时间说明，则不误判
            if ("全职" in left or "全职" in right) and (
                OCCUPATION_BRIDGE_RE.search(joined) or TEMPORAL_TRANSITION_RE.search(joined)
            ):
                continue
            conflicts.append((left, right))

    # 2) 性别一致性检查（组会 M2）
    male_hit = _has_any(joined, MALE_MARKERS)
    female_hit = _has_any(joined, FEMALE_EXCLUSIVE_MARKERS)
    if male_hit and female_hit:
        conflicts.append((f"性别冲突:{male_hit}", female_hit))

    # 3) 年龄-家庭/子女/资历一致性检查（组会 M2）
    young_hit = _has_any(joined, YOUNG_STUDENT_MARKERS)
    senior_hit = _has_any(joined, PARENT_OR_SENIOR_MARKERS)
    if young_hit and senior_hit:
        conflicts.append((f"年龄经历冲突:{young_hit}", senior_hit))

    # 4) 同时间双居住地冲突（允许“过去在A、现在在B”）
    if not TEMPORAL_TRANSITION_RE.search(joined):
        cities = list(dict.fromkeys(_CITY_RE.findall(joined)))
        if len(cities) > 1:
            conflicts.append((f"居住地冲突:{cities[0]}", cities[1]))

    # 5) 单值字段多值检查
    if isinstance(values, dict):
        for field_name in SINGLE_VALUED_FIELDS:
            value = values.get(field_name)
            if not value:
                continue
            # 对分档文本含括号内斜杠（如“低年级本科(大一/大二,18-20岁)”）先去括号再切分
            cleaned = re.sub(r"\([^)]*\)|（[^）]*）", "", value)
            parts = [part.strip() for part in re.split(r"[；;]", cleaned) if part.strip()]
            if len(set(parts)) > 1:
                conflicts.append((field_name, "多值"))

    return conflicts


def is_compatible(values: list[str] | dict[str, str]) -> bool:
    """无互斥冲突即兼容。"""
    return not find_conflicts(values)


def is_comparable_pair(left: PersonaClaim, right: PersonaClaim) -> bool:
    """判断两条 Claim 是否在同一主体、相容时间与条件下可比较（对应 S9 IPC）。"""
    if left.subject != right.subject:
        return False
    # 明确不同时间段（如 past vs present）不可直接判为同时冲突
    if left.time_scope != right.time_scope and "general" not in (left.time_scope, right.time_scope):
        return False
    # 若两者带有不同的显式限定条件（如「常规预算」vs「为安全增加预算」），视为情境权衡而非直接可比冲突
    if left.condition and right.condition and left.condition != right.condition:
        return False
    return True


def audit_persona_conflicts(persona: Persona) -> dict[str, Any]:
    """对单份画像执行逐项逻辑冲突审查，输出可直接用于组会/答辩的核查记录。"""
    field_conflicts = find_conflicts(persona.fields)
    claim_conflicts: list[dict[str, str]] = []
    comparable_pairs = 0
    claims = persona.claims
    for i in range(len(claims)):
        for j in range(i + 1, len(claims)):
            if not is_comparable_pair(claims[i], claims[j]):
                continue
            comparable_pairs += 1
            pair_hits = find_conflicts([claims[i].text, claims[j].text])
            for left_term, right_term in pair_hits:
                claim_conflicts.append({
                    "claim_a": claims[i].text,
                    "claim_b": claims[j].text,
                    "conflict": f"{left_term} <-> {right_term}",
                })

    gender_ok = not any("性别冲突" in c[0] for c in field_conflicts)
    age_family_ok = not any("年龄经历冲突" in c[0] for c in field_conflicts)
    single_val_ok = not any(c[1] == "多值" for c in field_conflicts)
    # 教师称呼与职称一致性核查（人工审查修复项 #1）
    title_name_ok = True
    if persona.role == "teacher" and persona.synthetic_name:
        tr = persona.fields.get("title_rank", "")
        if ("博导" in persona.synthetic_name or "教授" in persona.synthetic_name) and "副教授" not in persona.synthetic_name:
            if "青年教师" in tr or "专职招生" in tr:
                title_name_ok = False
        if "副教授" in persona.synthetic_name and ("青年教师" in tr or "专职招生" in tr):
            title_name_ok = False
    if not title_name_ok:
        field_conflicts.append((f"称呼职称冲突:{persona.synthetic_name}", persona.fields.get("title_rank", "")[:18]))

    all_ok = (not field_conflicts) and (not claim_conflicts)
    return {
        "persona_id": persona.persona_id,
        "role": persona.role,
        "synthetic_name": persona.synthetic_name,
        "cluster_id": persona.cluster_id,
        "cluster_name": persona.cluster_name,
        "checks": {
            "gender_consistency": gender_ok,
            "age_family_experience_consistency": age_family_ok,
            "single_value_uniqueness": single_val_ok,
            "title_name_style_consistency": title_name_ok,
            "zero_fact_or_stance_conflict": all_ok,
        },
        "comparable_claim_pairs": comparable_pairs,
        "field_conflicts": [f"{a} <-> {b}" for a, b in field_conflicts],
        "claim_conflicts": claim_conflicts,
        "passed": all_ok,
    }
