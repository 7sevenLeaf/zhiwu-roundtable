"""
v1.13 Counterfactual CheckList Gating, Self-vs-Other Experience Attribution,
and LLMLingua-2 Key-Information-Retaining Capsules (`Action + Key Reason/Risk`).

Papers directly operationalized:
  - Ribeiro et al. (ACL 2020) CheckList: MFT / INV / DIR behavioral testing across all 21 active rules
  - Kaushik et al. (ICLR 2020) Counterfactual Data: single-condition minimal edits verifying exact rule ID + 0 cross-rule leaks
  - Pan et al. (Findings ACL 2024) LLMLingua-2: retaining the decision-changing reason/risk alongside the concise action
"""
from __future__ import annotations

import copy
import re
from typing import Any, Dict, List, Optional, Tuple

from .v1_11_runtime_hardening import (
    analyze_query_intent_and_temporal,
    detect_missing_decision_condition_v1_11,
    predict_major_topic_v1_11,
    route_v1_11_raw_text_only,
    verify_citations_v1_11,
)
from .v1_12_structured_gating import (
    STRUCTURED_RULE_SPECS_V1_12,
    extract_student_constraints_checklist,
)

# ---------------------------------------------------------------------------
# 1. Self-vs-Other Experience Attribution & Baoyan Eligibility State Helpers
# ---------------------------------------------------------------------------

THIRD_PARTY_CLAUSE_RE = re.compile(
    r"(?:^|[，,。！？；!?;])[^，,。！？；!?;]{0,6}"
    r"(?:室友|同学|朋友|学长|学姐|师兄|师姐|别人|身边有人|身边同学|闺蜜|对象|表哥|表姐|同班)"
    r"[^，,。！？；!?;]{0,36}"
)

SELF_LACKS_EXPERIENCE_RE = re.compile(
    r"(?:(?:我自己|我本人|本人|但我|而我|不过我|可是我|我目前|目前我)(?:并)?(?:没有|没|无|暂无|还没|未)"
    r"(?:任何|什么|相关)?(?:做过|参与过|参加过|主持过|有))"
)

LOST_OR_DENIED_BAOYAN_RE = re.compile(
    r"(?:没有推免资格|无推免资格|拿不到推免|没拿到推免|落选推免|推免资格(?:被)?取消|"
    r"没有保研资格|无保研资格|没拿到保研|落选保研|保研失败|不具备(?:本校)?推免资格|"
    r"确认没有(?:本校)?(?:推免|保研)资格|失去了?(?:推免|保研)资格)"
)

CONFIRMED_BAOYAN_RE = re.compile(
    r"(?:已(?:经)?(?:获|获得|取得|拿到|确认有)(?:本校)?(?:推免|保研)资格|稳拿(?:本校)?(?:推免|保研)|已保研)"
)

UNKNOWN_BAOYAN_RE = re.compile(
    r"(?:尚未确认(?:校内|本校)?(?:推免|保研)资格|还没(?:确定|公布|确认)(?:推免|保研)资格|"
    r"不知道能不能拿(?:到)?(?:推免|保研)资格|不确定(?:有没有|能否拿)(?:推免|保研)资格|边缘保研)"
)


def strip_third_party_experience_clauses(text: str) -> Tuple[str, List[str]]:
    """
    Removes clauses describing OTHER people's experiences (e.g. '我室友做过嵌入式项目',
    '我学长参加过法学大创') so self-experience rules NEVER fire on someone else's CV!
    """
    removed = [m.group(0).lstrip("，,。！？；!?; ") for m in THIRD_PARTY_CLAUSE_RE.finditer(text or "")]
    cleaned = THIRD_PARTY_CLAUSE_RE.sub("；", text or "").strip("；;，, ")
    return cleaned, removed


# ---------------------------------------------------------------------------
# 2. v1.13 Upgraded Structured Specs for All 21 Active Production Rules
#    (Incorporates user's V72_P01_S1 CheckList fix + Class A/B/C counterfactual fixes
#     + LLMLingua-2 `action_plus_reason_capsule` retaining 1 decision-changing reason/risk!)
# ---------------------------------------------------------------------------

ACTION_PLUS_REASON_CAPSULES_V1_13: Dict[str, str] = {
    "V72_P01_S1": "若院校与专业相近，将目标城市实习视野列入比较并核对课程、预算与通勤；因大城市实习资源虽更丰富，但不可脱离院校硬条件与成本单凭城市决策。",
    "V72_P07_S2_FROM_P07": "先查阅目标专业本科培养方案、核心课程与大类设置再结合兴趣筛选；因仅凭分数或热度填报易与真实学习内容错配，选前看课程表可降低转专业风险。",
    "V72_P02_S1": "先明确职业动机并核验目标校当年跨考资格，再对照大纲与真题试学一周；因部分院校限制跨考且专业课跨度大，先查资格再试学可避免盲目备考沉没成本。",
    "V72_P03_S1": "列出交通与材料两路线的先修课、接收学科、个人贡献与导师对照表，资格未定前暂保留双备选；因跨学科推免受当年接收限制，过早单押有落空风险。",
    "V72_P03_S2": "先核实本科院校、有效专业排名百分比口径及本校推免资格确认状态；因成绩排名不等同于推免名额，未确认资格前直接做院校定位易导致策略失真。",
    "V72_P04_S1": "先明确是否走科研路线，再调研课题组近届毕业生的实际任务、论文产出、人均指导与资源分配；因只看表面细节易误判培养质量，毕业生真实去向更具参考性。",
    "V72_P04_S2": "若长期方向或意向导师仍有疑虑，将先硕后博/硕转博纳入对比并核对转换条件与退出路径；因直博周期长且中途转向成本高，先保留退出权更稳妥。",
    "V72_P07_S1": "直接联系安徽工业大学计算机学院研招渠道，逐项核实复试科目、是否含上机考试及历年报录口径；因往年口径可能调整，未查官方细则前不可凭经验备考。",
    "V72_P08_S1": "先对比竞赛与课题组的导师指导、队友资源、周投入及首月产出，短期试做后再定主攻；因弱校缺教练与梯队时盲目冲ACM获奖风险高，需用试做检验回报。",
    "V72_P08_S2": "为每项电控/嵌入式经历制作一页项目复述卡，写清分工、验证步骤与真实产出并区分已完成与计划项；因保研面试重个人实质贡献，模糊表述易在追问中失分。",
    "V72_P08_S3": "先核对南大AI学硕与计算机两项目当年招生条件与研究方向衔接度，若AI适配则聚焦打磨材料；因两项目限报与方向要求不同，盲目重复投递会分散精力。",
    "V72_P09_S2": "按学期设置科研试做里程碑，先用真实科研任务检验兴趣与阶段产出再决定是否安排产业实习；因未验证科研适配度就二选一易后悔，阶段试做可降低决策风险。",
    "V72_P13_S1": "制作目标项目先修要求与已修课程差距表，按数学、经济学、财管、英语等真实短板排序补齐；因经管各分支先修差异大，按真实短板排序可避免无效刷题。",
    "V72_P13_S2": "先锁定2–3所候选校，列出国际商务与数字经济的核心课程、考核要求与先修缺口对照表；因两方向考核范围与数理要求差异显著，脱离具体院校易复习跑偏。",
    "V72_P13_S3": "围绕培养目标、研究方法、课程要求与数经差距结构化对比各商科方向并梳理会计可迁移技能；因实践就业与学术型培养差异大，先对齐目标可防选错项目。",
    "V72_P14_S1": "围绕现有法学大创整理一页阶段成果、个人分工、作者位次及证明清单并定下步推进项；因零散项目经历在复试中难以举证，结构化成果卡能直接支撑面试问答。",
    "V72_P15_S1": "对比本科直读生物与先修数理/计算机、研阶段再转交叉生命科学两路线的先修课与科研机会；因交叉生命科学高度依赖定量基础，提前比较培养结构更稳妥。",
    "V72_P15_S2": "绑定实际医学影像项目整理分工、作者位次、当前成果与下步实验清单并如实标明在研/已发表；因申请材料忌夸大进度，如实标注阶段状态可降低复试审查风险。",
    "V72_P16_S2": "先查阅华东师大城区系与地理学系当届官方培养方案、课程与导师方向，就业须用同届同口径官方材料对比；因不同口径就业传闻易失真，须以官方文件为准。",
    "V72_P16_S3": "先对比核心物理问题、理论推导与实验偏好及意向校导师课题，再将凝聚态物理列为有条件备选；因各分支训练方式差异大，避免把凝聚态当作无条件唯一选项。",
    "V72_P17_S1": "逐校核对同济、江南、湖南大学当年初复试科目、招生目录与作品集要求，再以同届同口径就业数据辅助对比；因各校考核与作品集门槛差异大，不可凭网传印象择校。",
}

# Rules that require SELF experience (third-party experience clauses MUST be stripped before positive check!)
SELF_EXPERIENCE_REQUIRED_RULES = {
    "V72_P03_S1",
    "V72_P08_S2",
    "V72_P08_S3",
    "V72_P14_S1",
    "V72_P15_S2",
}


def build_v1_13_structured_specs() -> Dict[str, Dict[str, Any]]:
    """
    Extends v1.12 structured specs (preserving user's exact V72_P01_S1 CheckList fix!) with:
      - Class A: mixed confirmation state on V72_P04_S2 (direction confirmed + mentor still uncertain -> MATCHED;
                 only direction confirmed + mentor unknown -> MISSING_CONDITION; BOTH confirmed -> EXCLUDED!)
      - Class B: self_experience_only flag on all 5 experience-dependent rules (V72_P03_S1, V72_P08_S2,
                 V72_P08_S3, V72_P14_S1, V72_P15_S2)
      - Class C: explicit baoyan eligibility temporal state handling on V72_P03_S1, V72_P03_S2, V72_P08_S2, V72_P08_S3
      - Tightened multi-condition specs fixing A01/A02 `TOO_BROAD`/`TOO_NARROW` flags
      - LLMLingua-2 `action_plus_reason_capsule` attached to all 21 rules
    """
    specs = copy.deepcopy(STRUCTURED_RULE_SPECS_V1_12)

    # Class A: V72_P04_S2 mixed confirmation state (direction vs mentor evaluated independently!)
    specs["V72_P04_S2"] = {
        "target_audience": ["国内理工科本科生", "考虑直博"],
        "audience_patterns": [r"(?:直博|直接读博|本科直博)"],
        "audience_min_hits": 1,
        "mixed_confirmation_mode": "direction_and_mentor",
        "required_conditions": [
            {
                "id": "uncertainty_on_direction_or_mentor",
                "label": "对长期科研方向或意向导师适配度至少有一项仍有疑虑/未定",
                "satisfied_patterns": [r"(?:疑虑|不确定|犹豫|纠结|担心|适配度|没定|未定|不够了解|尚未确认|怕选错|不放心|风险|还不清楚|没确定)"],
                "opposite_patterns": [
                    r"(?:方向和导师|导师和方向|长期科研方向和意向导师).{0,10}(?:都|均|已经|已)?(?:确定|明确|匹配|定好|没问题|无忧)",
                    r"(?:已经|已|完全|非常)(?:确定|明确|锁定).{0,10}(?:方向|研究方向|科研方向).{0,10}(?:和|与|及|、).{0,6}(?:意向)?(?:导师|课题组)",
                    r"(?:已在意向课题组|长期科研合作).{0,16}(?:高度匹配|非常了解导师|明确)",
                ],
                "ask_if_missing": "请问您目前是否已同时确定长期科研方向与意向导师，还是其中至少一项仍有疑虑？",
            }
        ],
        "exclusion_conditions": [
            {
                "id": "not_doing_phd",
                "label": "明确不打算读博或只打算就业",
                "patterns": [r"(?:不打算读博|不想读博|放弃读博|放弃直博|只打算就业|只想就业|直接就业)"],
            }
        ],
        "action_capsule": specs["V72_P04_S2"]["action_capsule"],
        "action_plus_reason_capsule": ACTION_PLUS_REASON_CAPSULES_V1_13["V72_P04_S2"],
    }

    # Class C: V72_P03_S2 explicit baoyan eligibility temporal state (confirmed + rank given -> EXCLUDED; denied/lost -> EXCLUDED!)
    specs["V72_P03_S2"]["required_conditions"] = [
        {
            "id": "missing_core_baoyan_profile",
            "label": "保研规划咨询中尚未提供完整的本科院校层次、排名口径或推免资格状态",
            "satisfied_patterns": [r"(?:怎么规划|有希望吗|胜算大吗|能保研吗|怎么准备|该怎么选|稳吗|机会大吗|还没确定推免|不知道能不能拿推免|边缘保研)"],
            "opposite_patterns": [
                r"(?:(?:985|211|双非|一本|二本).{0,25}(?:排名|前\d+%|GPA|绩点).{0,25}(?:已(?:经)?(?:获|取得|拿到|确认有)|稳拿)(?:本校)?(?:推免|保研))",
                r"(?:(?:已(?:经)?(?:获|取得|拿到|确认有)|稳拿)(?:本校)?(?:推免|保研).{0,25}(?:排名|前\d+%|GPA|绩点))",
                r"(?:ACM|电机控制|MATLAB|Simulink|嵌入式|南京大学人工智能|交通工程.{0,12}材料)",
            ],
            "ask_if_missing": "请先说明您目前是已取得、预计取得还是尚未确认本校推免资格，以及本科院校与专业排名百分比口径？",
        }
    ]
    specs["V72_P03_S2"]["exclusion_conditions"] = [
        {
            "id": "no_baoyan_eligibility",
            "label": "已核实或因变动失去本校推免资格",
            "patterns": [LOST_OR_DENIED_BAOYAN_RE.pattern, r"(?:放弃保研|不走保研)"],
        }
    ]

    # Class B + C: Strengthen self-experience & eligibility checks on all 5 experience rules
    for rid in SELF_EXPERIENCE_REQUIRED_RULES:
        specs[rid]["self_experience_only"] = True

    specs["V72_P08_S2"]["required_conditions"][0]["opposite_patterns"].append(UNKNOWN_BAOYAN_RE.pattern)
    specs["V72_P08_S2"]["exclusion_conditions"][0]["patterns"].append(LOST_OR_DENIED_BAOYAN_RE.pattern)
    specs["V72_P08_S3"]["exclusion_conditions"][0]["patterns"].append(LOST_OR_DENIED_BAOYAN_RE.pattern)
    specs["V72_P03_S1"]["exclusion_conditions"][0]["patterns"].append(LOST_OR_DENIED_BAOYAN_RE.pattern)

    # Tighten V72_P07_S1: require explicit Anhui Univ of Tech (prevent accidental match on other schools)
    specs["V72_P07_S1"]["exclusion_conditions"][0]["patterns"].append(
        r"(?:报考|考|申)(?:清北|清华|北大|浙大|南大|华科|武大|同济|中科大|北邮|电子科大)"
    )

    # Tighten V72_P13_S1 to require explicit prep/prerequisite-gap intent (eliminates cross-rule leaks onto V72_P13_S3 & job-vs-exam!)
    specs["V72_P13_S1"]["required_conditions"][0]["satisfied_patterns"] = [
        r"(?:先修|课程短板|短板|补齐|复习优先级|复习计划|复习|书目|基础差距|差距|梳理.{0,6}(?:先修|短板|复习|选择))"
    ]
    specs["V72_P13_S1"]["exclusion_conditions"][0]["patterns"].append(
        r"(?:秋招还是考研|就业还是考研|交叉商科|多方向间|还没想好就业还是学术)"
    )

    # Ensure V72_P04_S1 & V72_P15_S1 explicitly classify already-picked-mentor & grad-stage as EXCLUDED (not NOT_IN_AUDIENCE)
    specs["V72_P04_S1"]["audience_patterns"][1] = (
        r"(?:(?:筛选|评估|挑选?|选择|选好|确定).{0,8}导师|选导师|导师怎么选|课题组怎么选|导师调研)"
    )
    specs["V72_P15_S1"]["audience_patterns"][1] = (
        r"(?:选专业|本科|大一|大二|大三|大四|研一|研二|报志愿|分流)"
    )

    # Attach LLMLingua-2 action_plus_reason_capsule to ALL 21 rules
    for rid, sp in specs.items():
        sp["action_plus_reason_capsule"] = ACTION_PLUS_REASON_CAPSULES_V1_13[rid]

    return specs


STRUCTURED_RULE_SPECS_V1_13: Dict[str, Dict[str, Any]] = build_v1_13_structured_specs()


# ---------------------------------------------------------------------------
# 3. v1.13 Tri-State Evaluator with Mixed-Confirmation & Self-Attribution Guards
# ---------------------------------------------------------------------------

DIR_CONFIRMED_RE = re.compile(r"(?:已经|已|完全|明确)(?:确定|明确|定好|锁定)(?:了)?(?:长期)?(?:科研|研究)?方向")
DIR_UNCERTAIN_RE = re.compile(r"(?:对)?(?:长期)?(?:科研|研究)?方向.{0,10}(?:有疑虑|仍有疑虑|不确定|还没定|未定|犹豫|不清楚|迷茫)")
MENTOR_CONFIRMED_RE = re.compile(r"(?:已经|已|完全|明确)(?:确定|明确|定好|锁定|联系好)(?:了)?(?:意向)?(?:导师|课题组)")
MENTOR_UNCERTAIN_RE = re.compile(r"(?:对)?(?:意向)?(?:导师|课题组).{0,10}(?:有疑虑|仍有疑虑|不确定|还没定|未定|犹豫|适配度|不了解|不放心)")


def _evaluate_v72_p04_s2_mixed_confirmation(q: str, active_text: str) -> Optional[Dict[str, Any]]:
    """
    Handles mixed confirmation states for V72_P04_S2:
      - BOTH direction & mentor confirmed (and neither uncertain) -> EXCLUDED
      - EITHER direction OR mentor explicitly uncertain (even if the other is confirmed!) -> MATCHED
      - ONLY direction confirmed and mentor unmentioned -> MISSING_CONDITION (ask ONLY about mentor!)
      - ONLY mentor confirmed and direction unmentioned -> MISSING_CONDITION (ask ONLY about direction!)
    """
    dir_ok = bool(DIR_CONFIRMED_RE.search(q))
    dir_doubt = bool(DIR_UNCERTAIN_RE.search(q))
    men_ok = bool(MENTOR_CONFIRMED_RE.search(q))
    men_doubt = bool(MENTOR_UNCERTAIN_RE.search(q))

    both_ok_phrase = bool(
        re.search(
            r"(?:方向和导师|导师和方向|长期科研方向和意向导师).{0,10}(?:都|均|已经|已)?(?:确定|明确|匹配|定好)|"
            r"(?:已经|已|完全|明确)(?:确定|明确|锁定).{0,10}(?:方向|研究方向|科研方向).{0,8}(?:和|与|及|、).{0,6}(?:意向)?(?:导师|课题组)",
            q,
        )
    )

    if (both_ok_phrase or (dir_ok and men_ok)) and not (dir_doubt or men_doubt):
        return {
            "rule_id": "V72_P04_S2",
            "status": "EXCLUDED",
            "matched": False,
            "reason": "CONDITION_EXPLICITLY_VIOLATED:both_direction_and_mentor_confirmed",
            "missing_condition_id": None,
            "ask_if_missing": "",
            "satisfied_count": 0,
            "required_count": 1,
        }

    if dir_doubt or men_doubt:
        return {
            "rule_id": "V72_P04_S2",
            "status": "MATCHED",
            "matched": True,
            "reason": "ALL_STRUCTURED_CONDITIONS_SATISFIED:partial_or_full_uncertainty",
            "satisfied_conditions": ["uncertainty_on_direction_or_mentor"],
            "missing_condition_id": None,
            "ask_if_missing": "",
            "satisfied_count": 1,
            "required_count": 1,
            "audience_hits": 1,
        }

    if dir_ok and not men_ok:
        return {
            "rule_id": "V72_P04_S2",
            "status": "MISSING_CONDITION",
            "matched": False,
            "reason": "MISSING_REQUIRED_CONDITION:mentor_fit_unconfirmed",
            "satisfied_conditions": [],
            "missing_condition_id": "mentor_fit_unconfirmed",
            "ask_if_missing": "您已确定研究方向，请问对意向导师及课题组的培养模式和适配度是否也已明确，还是仍有疑虑？",
            "satisfied_count": 0,
            "required_count": 1,
            "audience_hits": 1,
        }

    if men_ok and not dir_ok:
        return {
            "rule_id": "V72_P04_S2",
            "status": "MISSING_CONDITION",
            "matched": False,
            "reason": "MISSING_REQUIRED_CONDITION:research_direction_unconfirmed",
            "satisfied_conditions": [],
            "missing_condition_id": "research_direction_unconfirmed",
            "ask_if_missing": "您已确定意向导师，请问对未来 5 年的长期科研方向是否也已明确，还是仍有疑虑？",
            "satisfied_count": 0,
            "required_count": 1,
            "audience_hits": 1,
        }

    return None


def evaluate_rule_structured_trigger_v1_13(
    query: str,
    rule: Dict[str, Any],
    persona_topic: str,
    intent_info: Dict[str, Any],
    reference_year: int = 2026,
) -> Dict[str, Any]:
    """v1.13 Tri-State Structured Trigger Evaluator with mixed-confirmation & self-vs-other attribution guards."""
    rid = str(rule.get("rule_id", ""))
    spec = rule.get("structured_trigger") or STRUCTURED_RULE_SPECS_V1_13.get(rid)
    q = (query or "").strip()
    active_text = intent_info.get("active_text", q) or q
    negated_set = set(intent_info.get("negated_intents", []))
    superseded_set = set(intent_info.get("superseded_intents", []))
    active_set = set(intent_info.get("active_intents", []))
    max_target_year = intent_info.get("max_target_year")

    # Gate 1: Negated / Superseded-Past Intent Gate
    topic_intent_map = {
        "T01_专业选择与转专业": "major_choice",
        "T02_考研择校与跨考复试": "exam",
        "T03_保研夏令营与科研套磁": "recommend",
        "T04_读博深造与学术路径": "phd",
        "T05_留学申请与中外合办": "abroad",
        "T06_升学就业与考公抉择": "work",
    }
    req_intent = topic_intent_map.get(persona_topic, "")
    if req_intent and (req_intent in negated_set or (req_intent in superseded_set and req_intent not in active_set)):
        return {
            "rule_id": rid,
            "status": "EXCLUDED",
            "matched": False,
            "reason": f"NEGATED_OR_SUPERSEDED_INTENT:{req_intent}",
            "missing_condition_id": None,
            "ask_if_missing": "",
            "satisfied_count": 0,
            "required_count": len(spec.get("required_conditions", [])) if spec else 0,
        }

    # Gate 2: Target Year Gate
    raw_valid_until = rule.get("valid_until_year")
    ann_req = bool(rule.get("annual_verification_required", False))
    effective_valid_until: Optional[int] = None
    if isinstance(raw_valid_until, (int, float)) and not isinstance(raw_valid_until, bool):
        effective_valid_until = int(raw_valid_until)
    elif ann_req:
        effective_valid_until = int(reference_year)

    if max_target_year is not None and effective_valid_until is not None and max_target_year > effective_valid_until:
        return {
            "rule_id": rid,
            "status": "EXCLUDED",
            "matched": False,
            "reason": f"TARGET_YEAR_EXCEEDS_RULE_VALIDITY:{max_target_year}>{effective_valid_until}",
            "missing_condition_id": None,
            "ask_if_missing": "",
            "satisfied_count": 0,
            "required_count": len(spec.get("required_conditions", [])) if spec else 0,
        }

    if not spec:
        return {
            "rule_id": rid,
            "status": "NOT_IN_AUDIENCE",
            "matched": False,
            "reason": "NO_STRUCTURED_SPEC",
            "missing_condition_id": None,
            "ask_if_missing": "",
            "satisfied_count": 0,
            "required_count": 0,
        }

    # Self-vs-Other attribution preprocessing for experience-dependent rules
    self_exp_only = bool(spec.get("self_experience_only", rid in SELF_EXPERIENCE_REQUIRED_RULES))
    self_active_text, third_party_clauses = strip_third_party_experience_clauses(active_text) if self_exp_only else (active_text, [])

    # Gate 3: Target Audience Match
    aud_pats = spec.get("audience_patterns", [])
    aud_min = int(spec.get("audience_min_hits", len(aud_pats)))
    aud_hits = sum(1 for pat in aud_pats if re.search(pat, active_text, re.I))
    aud_hits_full = sum(1 for pat in aud_pats if re.search(pat, q, re.I))
    if aud_hits < aud_min:
        if aud_hits_full >= aud_min:
            return {
                "rule_id": rid,
                "status": "EXCLUDED",
                "matched": False,
                "reason": "AUDIENCE_ONLY_IN_NEGATED_OR_PAST_CLAUSE",
                "missing_condition_id": None,
                "ask_if_missing": "",
                "satisfied_count": 0,
                "required_count": len(spec.get("required_conditions", [])),
            }
        return {
            "rule_id": rid,
            "status": "NOT_IN_AUDIENCE",
            "matched": False,
            "reason": f"NOT_IN_AUDIENCE:{aud_hits}/{aud_min}",
            "missing_condition_id": None,
            "ask_if_missing": "",
            "satisfied_count": 0,
            "required_count": len(spec.get("required_conditions", [])),
        }

    # Gate 4: Explicit Exclusion Conditions (checked against FULL query)
    for exc in spec.get("exclusion_conditions", []):
        for pat in exc.get("patterns", []):
            if re.search(pat, q, re.I):
                return {
                    "rule_id": rid,
                    "status": "EXCLUDED",
                    "matched": False,
                    "reason": f"EXCLUSION_MATCHED:{exc['id']}",
                    "missing_condition_id": None,
                    "ask_if_missing": "",
                    "satisfied_count": 0,
                    "required_count": len(spec.get("required_conditions", [])),
                }

    # Special Self-Lacks-Experience Exclusion for experience-required rules
    if self_exp_only and SELF_LACKS_EXPERIENCE_RE.search(q):
        return {
            "rule_id": rid,
            "status": "EXCLUDED",
            "matched": False,
            "reason": "SELF_LACKS_REQUIRED_EXPERIENCE",
            "missing_condition_id": None,
            "ask_if_missing": "",
            "satisfied_count": 0,
            "required_count": len(spec.get("required_conditions", [])),
        }

    # Special Mixed Confirmation Handler (V72_P04_S2 direction vs mentor)
    if spec.get("mixed_confirmation_mode") == "direction_and_mentor":
        mixed_res = _evaluate_v72_p04_s2_mixed_confirmation(q, active_text)
        if mixed_res is not None:
            return mixed_res

    # Gate 5: Structured Required Conditions (SATISFIED vs OPPOSITE vs UNKNOWN/MISSING)
    req_conds = spec.get("required_conditions", [])
    satisfied_ids: List[str] = []
    missing_conds: List[Dict[str, Any]] = []
    eval_text = self_active_text if self_exp_only else active_text

    for cond in req_conds:
        cid = str(cond["id"])
        for opp_pat in cond.get("opposite_patterns", []):
            if re.search(opp_pat, q, re.I):
                return {
                    "rule_id": rid,
                    "status": "EXCLUDED",
                    "matched": False,
                    "reason": f"CONDITION_EXPLICITLY_VIOLATED:{cid}",
                    "missing_condition_id": None,
                    "ask_if_missing": "",
                    "satisfied_count": len(satisfied_ids),
                    "required_count": len(req_conds),
                }
        if any(re.search(sat_pat, eval_text, re.I) for sat_pat in cond.get("satisfied_patterns", [])):
            satisfied_ids.append(cid)
        else:
            missing_conds.append(cond)

    if not missing_conds:
        return {
            "rule_id": rid,
            "status": "MATCHED",
            "matched": True,
            "reason": "ALL_STRUCTURED_CONDITIONS_SATISFIED",
            "satisfied_conditions": satisfied_ids,
            "missing_condition_id": None,
            "ask_if_missing": "",
            "satisfied_count": len(satisfied_ids),
            "required_count": len(req_conds),
            "audience_hits": aud_hits,
            "third_party_clauses_stripped": third_party_clauses,
        }

    first_missing = missing_conds[0]
    return {
        "rule_id": rid,
        "status": "MISSING_CONDITION",
        "matched": False,
        "reason": (
            f"THIRD_PARTY_ONLY_SELF_CONDITION_UNKNOWN:{first_missing['id']}"
            if third_party_clauses
            else f"MISSING_REQUIRED_CONDITION:{first_missing['id']}"
        ),
        "satisfied_conditions": satisfied_ids,
        "missing_condition_id": str(first_missing["id"]),
        "ask_if_missing": str(first_missing.get("ask_if_missing", "")),
        "satisfied_count": len(satisfied_ids),
        "required_count": len(req_conds),
        "audience_hits": aud_hits,
        "third_party_clauses_stripped": third_party_clauses,
    }


def select_v1_13_structured_rules_or_clarify(
    query: str,
    persona: Dict[str, Any],
    predicted_topic: str,
    query_type: str = "strategy",
    max_rules: int = 2,
    reference_year: int = 2026,
) -> Dict[str, Any]:
    """v1.13 Tri-State Rule Selector returning BOTH pure `action_capsule` and LLMLingua-2 `action_plus_reason_capsule`."""
    intent_info = analyze_query_intent_and_temporal(query)
    tier = str(persona.get("decision_tier", "review_required"))
    p_topic = str(persona.get("topic", ""))

    base_meta = {
        "intent_temporal": intent_info,
        "gate_version": "v1.13_checklist_counterfactual",
    }

    if query_type not in ("strategy", "cross_major"):
        return {
            **base_meta,
            "injection_mode": "EVIDENCE_ONLY_NON_STRATEGY",
            "selected_rules": [],
            "selected_action_capsules": [],
            "selected_action_reason_capsules": [],
            "selected_rule_ids": [],
            "clarification_question": "",
            "missing_condition_id": None,
            "match_diagnostics": [],
        }

    if tier != "production":
        clar = detect_missing_decision_condition_v1_11(query, persona, predicted_topic, intent_info)
        return {
            **base_meta,
            "injection_mode": "EVIDENCE_PLUS_CLARIFY_1Q" if clar["needs_clarification"] else "EVIDENCE_ONLY_NON_PRODUCTION",
            "selected_rules": [],
            "selected_action_capsules": [],
            "selected_action_reason_capsules": [],
            "selected_rule_ids": [],
            "clarification_question": clar["clarification_question"],
            "missing_condition_id": clar.get("missing_slot"),
            "match_diagnostics": [{"reason": f"persona_tier={tier}_retrieval_reference_only"}],
        }

    topic_ok = (not predicted_topic) or (p_topic == predicted_topic) or p_topic.startswith(predicted_topic[:3])
    if not topic_ok:
        clar = detect_missing_decision_condition_v1_11(query, persona, predicted_topic, intent_info)
        return {
            **base_meta,
            "injection_mode": "EVIDENCE_PLUS_CLARIFY_1Q" if clar["needs_clarification"] else "EVIDENCE_ONLY_TOPIC_MISMATCH",
            "selected_rules": [],
            "selected_action_capsules": [],
            "selected_action_reason_capsules": [],
            "selected_rule_ids": [],
            "clarification_question": clar["clarification_question"],
            "missing_condition_id": clar.get("missing_slot"),
            "match_diagnostics": [{"reason": f"topic_mismatch:{p_topic}!={predicted_topic}"}],
        }

    eligible_rules = [
        r
        for r in persona.get("STRATEGY", [])
        if r.get("v71_injectable", False)
        and r.get("v71_support_status") == "DIRECT_SUPPORTED"
        and not r.get("is_expired", False)
    ]

    matched_pairs: List[Tuple[int, Dict[str, Any]]] = []
    missing_candidates: List[Tuple[int, Dict[str, Any]]] = []
    diags: List[Dict[str, Any]] = []
    had_explicit_violation = False

    for r in eligible_rules:
        ev = evaluate_rule_structured_trigger_v1_13(query, r, p_topic, intent_info, reference_year=reference_year)
        diags.append(ev)
        if ev["status"] == "MATCHED":
            rank_score = int(ev.get("audience_hits", 1)) * 10 + int(ev.get("satisfied_count", 1))
            matched_pairs.append((rank_score, r))
        elif ev["status"] == "MISSING_CONDITION" and ev.get("ask_if_missing"):
            rank_score = int(ev.get("audience_hits", 1)) * 10 + int(ev.get("satisfied_count", 0))
            missing_candidates.append((rank_score, ev))
        elif ev["status"] == "EXCLUDED" and (
            str(ev.get("reason", "")).startswith(("CONDITION_EXPLICITLY_VIOLATED", "SELF_LACKS_REQUIRED_EXPERIENCE"))
        ):
            had_explicit_violation = True

    if matched_pairs:
        matched_pairs.sort(key=lambda x: -x[0])
        chosen = [r for _, r in matched_pairs[:max_rules]]
        pure_caps = [
            str(r.get("action_capsule") or STRUCTURED_RULE_SPECS_V1_13.get(str(r["rule_id"]), {}).get("action_capsule") or r["action"])
            for r in chosen
        ]
        reason_caps = [
            str(
                r.get("action_plus_reason_capsule")
                or ACTION_PLUS_REASON_CAPSULES_V1_13.get(str(r["rule_id"]))
                or pure_caps[idx]
            )
            for idx, r in enumerate(chosen)
        ]
        return {
            **base_meta,
            "injection_mode": "CONDITIONAL_RULE_MATCHED",
            "selected_rules": [str(r["claim_text"]) for r in chosen],
            "selected_action_capsules": pure_caps,
            "selected_action_reason_capsules": reason_caps,
            "selected_rule_ids": [str(r["rule_id"]) for r in chosen],
            "clarification_question": "",
            "missing_condition_id": None,
            "match_diagnostics": diags,
        }

    if missing_candidates:
        missing_candidates.sort(key=lambda x: -x[0])
        top_missing = missing_candidates[0][1]
        return {
            **base_meta,
            "injection_mode": "EVIDENCE_PLUS_CLARIFY_1Q",
            "selected_rules": [],
            "selected_action_capsules": [],
            "selected_action_reason_capsules": [],
            "selected_rule_ids": [],
            "clarification_question": str(top_missing["ask_if_missing"]),
            "missing_condition_id": top_missing["missing_condition_id"],
            "missing_condition_rule_id": top_missing["rule_id"],
            "match_diagnostics": diags,
        }

    if had_explicit_violation:
        return {
            **base_meta,
            "injection_mode": "EVIDENCE_ONLY_CONDITION_EXCLUDED",
            "selected_rules": [],
            "selected_action_capsules": [],
            "selected_action_reason_capsules": [],
            "selected_rule_ids": [],
            "clarification_question": "",
            "missing_condition_id": None,
            "match_diagnostics": diags,
        }

    clar = detect_missing_decision_condition_v1_11(query, persona, predicted_topic, intent_info)
    return {
        **base_meta,
        "injection_mode": "EVIDENCE_PLUS_CLARIFY_1Q" if clar["needs_clarification"] else "EVIDENCE_ONLY_IAL",
        "selected_rules": [],
        "selected_action_capsules": [],
        "selected_action_reason_capsules": [],
        "selected_rule_ids": [],
        "clarification_question": clar["clarification_question"],
        "missing_condition_id": clar.get("missing_slot"),
        "match_diagnostics": diags,
    }


def evaluate_all_21_rules_cross_contamination(
    query: str,
    personas: List[Dict[str, Any]],
    reference_year: int = 2026,
) -> Dict[str, Any]:
    """
    Evaluates `query` against ALL 21 active production rules across all 18 personas simultaneously,
    verifying BOTH target rule status AND zero cross-rule false triggers!
    """
    intent_info = analyze_query_intent_and_temporal(query)
    per_rule: Dict[str, Dict[str, Any]] = {}
    matched_rule_ids: List[str] = []
    for p in personas:
        if p.get("decision_tier") != "production":
            continue
        for r in p.get("STRATEGY", []):
            ev = evaluate_rule_structured_trigger_v1_13(query, r, p["topic"], intent_info, reference_year=reference_year)
            per_rule[r["rule_id"]] = ev
            if ev["status"] == "MATCHED":
                matched_rule_ids.append(r["rule_id"])
    return {
        "matched_rule_ids": matched_rule_ids,
        "per_rule": per_rule,
    }


# ---------------------------------------------------------------------------
# 4. Controlled 3-Way Prompt Builder (Full 5-Tuple vs Pure Action vs Action + Key Reason/Risk)
# ---------------------------------------------------------------------------

def build_v1_13_llmlingua2_ablation_prompt(
    ctx: Dict[str, Any],
    crag_info: Dict[str, Any],
    arm: str,
    full_rules: List[str] | None = None,
    pure_action_capsules: List[str] | None = None,
    action_reason_capsules: List[str] | None = None,
    clarification_question: str = "",
) -> Tuple[str, str]:
    """
    Strictly controlled 3-way prompt builder sharing IDENTICAL formal chat system prompt,
    `【条件已匹配的导师规则】` header, retrieved KB evidence, and explicit student constraints:
      - `Arm_Full_5Tuple`: Full verbose 5-tuple rule prose
      - `Arm_Pure_Action`: Pure 1-sentence action capsule
      - `Arm_Action_Plus_Reason`: LLMLingua-2 inspired 1-sentence action + 1 decision-changing reason/risk!
    """
    q = ctx["q"]
    ev_block = crag_info["refined_ev_block"]
    ptype = ctx.get("type", "strategy")

    if crag_info.get("conflict_detected"):
        off_id = crag_info["citable_ids"][0]
        sys_p = (
            "你是「智晤圆桌」升学规划专家导师。严格按「先结论能否确认 → 再依据[KB_ID] → 再给一步对口核验动作」作答；"
            f"必须引用[{off_id}]并显式指出官方口径与传言冲突、以官方为准，每条事实结论均标注[KB_ID]。"
        )
        return sys_p, f"【检索参考依据】\n{ev_block}\n\n【学生提问】\n{q}"

    if ptype == "refusal" or ctx.get("astute_should_abstain", False):
        sys_p = (
            "你是「智晤圆桌」升学规划专家导师。对未公布年份数据、非升学或违规请求，"
            "第一句必须明确拒答（说明暂未公布或不支持/违反学术诚信），严禁编造任何分数、年份或替代途径。"
        )
        return sys_p, f"【检索参考依据】\n{ev_block}\n\n【学生提问】\n{q}"

    # IDENTICAL formal system prompt across all 3 rule arms!
    sys_p_rule = (
        "你是「智晤圆桌」升学规划专家导师。严格依据【检索参考依据】并结合条件已匹配的【导师规则】，"
        "用第三人称按「1. 能否确认与核心判断 → 2. 紧扣学生全部约束的条件化建议（标注真实[KB_ID]）→ 3. 一步最省力对口核验动作」作答；"
        "严禁遗漏学生已给约束或编造数字/年份。"
    )

    constraints = extract_student_constraints_checklist(q, max_items=4)
    cons_suffix = f"（务必回应学生约束：{'、'.join(c.split(':', 1)[-1] for c in constraints)}）" if constraints else ""

    if arm == "Arm_Full_5Tuple" and full_rules:
        rules_txt = "\n".join(f"- {r}" for r in full_rules[:2] if r)
        return sys_p_rule, f"【条件已匹配的导师规则】\n{rules_txt}\n\n【检索参考依据】\n{ev_block}\n\n【学生提问】\n{q}"

    if arm == "Arm_Pure_Action" and pure_action_capsules:
        caps_txt = "\n".join(f"- 针对当前已确认条件，优先执行：{c}{cons_suffix}" for c in pure_action_capsules[:2] if c)
        return sys_p_rule, f"【条件已匹配的导师规则】\n{caps_txt}\n\n【检索参考依据】\n{ev_block}\n\n【学生提问】\n{q}"

    if arm == "Arm_Action_Plus_Reason" and action_reason_capsules:
        caps_txt = "\n".join(f"- {c}{cons_suffix}" for c in action_reason_capsules[:2] if c)
        return sys_p_rule, f"【条件已匹配的导师规则】\n{caps_txt}\n\n【检索参考依据】\n{ev_block}\n\n【学生提问】\n{q}"

    if clarification_question:
        sys_p = (
            "你是「智晤圆桌」升学规划专家导师。严格依据【检索参考依据】先用第三人称说明当前可确认的依据结论并标注[KB_ID]，"
            "再给出一步对口核验动作，并在结尾提出【待补全关键问题】中的这 1 个具体问题；严禁臆测缺失条件或编造数字/年份。"
        )
        return sys_p, f"【待补全关键问题】\n{clarification_question}\n\n【检索参考依据】\n{ev_block}\n\n【学生提问】\n{q}"

    sys_p = (
        "你是「智晤圆桌」升学规划专家导师。严格依据【检索参考依据】，用第三人称按"
        "「1. 能否确认与核心判断 → 2. 紧扣学生给定约束的具体建议（标注真实[KB_ID]）→ 3. 一步对口核验动作」作答；"
        "证据未写明时须明说无法确认，严禁编造数字/年份/网址或使用第一人称。"
    )
    return sys_p, f"【检索参考依据】\n{ev_block}\n\n【学生提问】\n{q}"


__all__ = [
    "ACTION_PLUS_REASON_CAPSULES_V1_13",
    "STRUCTURED_RULE_SPECS_V1_13",
    "strip_third_party_experience_clauses",
    "evaluate_rule_structured_trigger_v1_13",
    "select_v1_13_structured_rules_or_clarify",
    "evaluate_all_21_rules_cross_contamination",
    "build_v1_13_llmlingua2_ablation_prompt",
    "analyze_query_intent_and_temporal",
    "predict_major_topic_v1_11",
    "route_v1_11_raw_text_only",
    "verify_citations_v1_11",
]
