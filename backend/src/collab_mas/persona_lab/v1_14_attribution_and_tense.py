"""
v1.14 Subject-Attribution & Temporal-State Proposition Extractor + Rule Gate.

Fixes two core real-world mis-triggers reproduced on v1.13:
  1. Attribution leak: "我已确定研究方向和导师，同学对导师还有疑虑" wrongly fired V72_P04_S2
     because third-party doubt was mixed into the student's own condition check.
  2. Temporal-state superseding leak: "原先没有推免资格，最新公示已获得资格" wrongly blocked
     V72_P08_S2 because the superseded past clause ("原先没有推免资格") fired the exclusion regex.

Architecture:
  - Step 1: `extract_query_propositions(query)` segments the utterance (including adversative pivots
            `但/但是/不过/可是/而/然而`) into structured propositions:
              {span, subject ("self"|"other"|"joint"), tense ("past"|"current"), certainty ("certain"|"uncertain"|"negated")}
  - Step 2: `resolve_self_current_context(query)` isolates `self_current_text` (ONLY `subject in {"self","joint"}`
            and `tense == "current"`), plus separate `self_past_clauses` and `other_clauses`.
  - Step 3: `evaluate_rule_structured_trigger_v1_14()` evaluates audience, required conditions,
            mixed-confirmation state, AND exclusions STRICTLY against `self_current_text`
            (never letting other people's doubts/experiences or superseded past states override current self state!).
  - Step 4: Splits all 11 annual-sensitive rules into `evergreen_decision_steps` vs `annual_official_check_fields`
            for clean versioned A01/A02 delta review.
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
from .v1_13_counterfactual_and_capsules import (
    ACTION_PLUS_REASON_CAPSULES_V1_13,
    DIR_CONFIRMED_RE,
    DIR_UNCERTAIN_RE,
    MENTOR_CONFIRMED_RE,
    MENTOR_UNCERTAIN_RE,
    SELF_EXPERIENCE_REQUIRED_RULES,
    SELF_LACKS_EXPERIENCE_RE,
    STRUCTURED_RULE_SPECS_V1_13,
)

# ---------------------------------------------------------------------------
# 1. Clause-Level Proposition Extractor: (subject, tense, certainty, span)
# ---------------------------------------------------------------------------

CLAUSE_SPLIT_RE = re.compile(
    r"[，,。！？；!?;\n]+|(?=(?:但是|但|不过|可是|然而|而我|后来|现在|目前|(?<!现在)(?<!目前)最新公示|(?<!现在)(?<!目前)最新沟通|如今|眼下))"
)

JOINT_SUBJECT_RE = re.compile(
    r"(?:我(?:和|与|跟)(?:室友|同学|朋友|队友|学长|学姐|师兄|师姐|搭档)|"
    r"(?:室友|同学|朋友|队友)(?:和|与|跟)我|"
    r"我们(?:俩|两个|几个人|一起|团队|小组|组队|共同)|共同(?:参与|做过|主持|完成)|一起(?:做过|参加过|参与过|组队))"
)

OTHER_SUBJECT_RE = re.compile(
    r"(?:(?:^|[，,；;、\s])(?:我(?:的)?|身边(?:的)?|同班(?:的)?)?"
    r"(?:室友|同学|朋友|学长|学姐|师兄|师姐|别人|有人|闺蜜|对象|表哥|表姐|同桌|他|她)|"
    r"(?:室友|同学|朋友|学长|学姐|师兄|师姐|别人|闺蜜|对象|表哥|表姐|同桌)"
    r"(?:的|有|做过|参加过|参与过|拿过|考过|考上|发过|发表|对|觉得|认为|说|想|打算|准备|已经|已|在|被|没|不|还))"
)

SELF_EXPLICIT_RE = re.compile(
    r"(?:我自己|我本人|本人|我已|我已经|我目前|我打算|我准备|我考虑|我是|我也是|我有|我没|我没有|我还不|我对|我向|我跟|我找)"
)

PAST_TENSE_RE = re.compile(
    r"(?:原先|原本|原来|以前|之前|起初|一开始|早先|过去|此前|曾经|一度|去年以为|上学期以为|最初)"
)

CURRENT_TENSE_RE = re.compile(
    r"(?:现在|目前|最新(?:公示|通知|结果|沟通|情况)?|刚刚|如今|现已|目前已经|当前|眼下|最终|已经确认|已经获得|已获得|已取得|已确定)"
)

UNCERTAIN_RE = re.compile(
    r"(?:疑虑|不确定|犹豫|纠结|担心|没定|未定|不够了解|尚未确认|怕选错|不放心|还不清楚|没确定|不知道能不能|不确定有没有|边缘)"
)

NEGATED_RE = re.compile(
    r"(?:不打算|不想|不准备|不计划|不考虑|放弃|明确不|没有|没做过|未参与|无推免|无保研|不具备|不允许|不看重|不在意|不相当|不太接近|"
    r"失去(?:了)?(?:推免|保研)?资格|没拿到|未获得|未通过|落选|被刷|取消(?:了)?(?:推免|保研)?资格)"
)

SELF_LACKS_EXPERIENCE_EXTRA_RE = re.compile(
    r"(?:我|本人|自己)(?:确实|还|并)?(?:没做过|未做过|没有做过|没参加过|没参与过|没打过|没有相关经历|没经历)"
)


def _build_v1_14_specs() -> Dict[str, Dict[str, Any]]:
    specs = copy.deepcopy(STRUCTURED_RULE_SPECS_V1_13)
    # Fix V72_P03_S2: accept "已获得" (not just "已获") and isolate specialized-domain routing guard on full query
    if "V72_P03_S2" in specs:
        c0 = specs["V72_P03_S2"]["required_conditions"][0]
        c0["opposite_patterns"] = [
            r"(?:(?:985|211|双非|一本|二本).{0,30}(?:排名|前\d+%|GPA|绩点).{0,30}(?:已(?:经)?(?:获得?|取得|拿到|确认有)|稳拿)(?:本校)?(?:推免|保研))",
            r"(?:(?:已(?:经)?(?:获得?|取得|拿到|确认有)|稳拿)(?:本校)?(?:推免|保研).{0,30}(?:排名|前\d+%|GPA|绩点))",
        ]
        specs["V72_P03_S2"]["topic_guard_patterns"] = [
            r"(?:ACM|电机控制|MATLAB|Simulink|嵌入式|南京大学人工智能|交通工程.{0,12}材料)"
        ]
    # Fix V72_P08_S1: include "氛围弱" / "氛围不强" alongside "氛围差"
    if "V72_P08_S1" in specs:
        c0 = specs["V72_P08_S1"]["required_conditions"][0]
        c0["satisfied_patterns"] = [
            r"(?:弱校|实力较弱|没有教练|无人带队|没人带|基础薄弱|氛围差|氛围弱|氛围不强|拿奖难)"
        ]
    # Fix V72_P08_S2: require explicit project possession (not just mentioning topic when project/eligibility is unstated)
    if "V72_P08_S2" in specs:
        c0 = specs["V72_P08_S2"]["required_conditions"][0]
        c0["satisfied_patterns"] = [
            r"(?:(?:已有|做过|有|手头有|具备|参与过|完成过).{0,22}(?:电机控制|MATLAB|Simulink|嵌入式|单片机|硬件项目))|"
            r"(?:(?:电机控制|MATLAB|Simulink|嵌入式|单片机).{0,16}(?:项目经历|工程经历|开发经历|仿真项目|实操项目))"
        ]
    return specs


STRUCTURED_RULE_SPECS_V1_14: Dict[str, Dict[str, Any]] = _build_v1_14_specs()

# 11 annual-verification production rules: split reusable evergreen steps vs annual official check fields
ANNUAL_RULE_EVERGREEN_VS_OFFICIAL_V1_14: Dict[str, Dict[str, Any]] = {
    "V72_P02_S1": {
        "evergreen_decision_steps": "明确职业与跨考动机，拿一套目标专业真题与大纲做一周试学并检查知识差距。",
        "annual_official_check_fields": ["目标院校当年招生专业目录是否限制跨专业报考或要求前置学位", "当年初试统考/自命题科目代码"],
    },
    "V72_P03_S1": {
        "evergreen_decision_steps": "为交通与材料两路线并排列出先修课程、个人真实科研贡献与意向导师方向对照表，未确认前保留双备选。",
        "annual_official_check_fields": ["当年目标院系推免通知的接收学科限制", "当年先修课与学位类型接收门槛"],
    },
    "V72_P03_S2": {
        "evergreen_decision_steps": "先核实本人推免资格确认状态，再追问本科院校与有效排名百分比口径，不把排名等同于推免名额。",
        "annual_official_check_fields": ["当年本校教务处推免资格认定细则与综合/专业排名折算口径"],
    },
    "V72_P04_S2": {
        "evergreen_decision_steps": "当研究方向或导师适配度任一未定时，将先硕后博/硕转博纳入对比，权衡学制时间成本与中途退出权。",
        "annual_official_check_fields": ["目标院系当年硕转博考核转换条件、名额比例与分流退出文件"],
    },
    "V72_P07_S1": {
        "evergreen_decision_steps": "直接联系目标学院官方研招咨询渠道，按待核字段清单逐项核对，不凭往届口耳相传备考。",
        "annual_official_check_fields": ["安徽工业大学085404当年复试科目", "当年是否包含上机考试", "历年同口径报录比与复试分数统计"],
    },
    "V72_P08_S3": {
        "evergreen_decision_steps": "先评估个人实验室经历与两项目研究方向衔接度，若单一路线高度适配则集中打磨核心材料、避免盲目海投。",
        "annual_official_check_fields": ["南京大学人工智能学硕与计算机方向当年推免接收条件", "当年院系限报或兼报规则"],
    },
    "V72_P13_S1": {
        "evergreen_decision_steps": "对照目标项目先修清单与个人成绩单，按数学、经济学、财管、英语等真实短板排序补齐优先级。",
        "annual_official_check_fields": ["目标院校当年招生专业目录与考核科目书目"],
    },
    "V72_P13_S2": {
        "evergreen_decision_steps": "先锁定2–3所候选校，并排对比国际商务与数字经济的核心课程及个人先修缺口后再定复习模块。",
        "annual_official_check_fields": ["各候选院校当年官方考试大纲与具体考核范围"],
    },
    "V72_P13_S3": {
        "evergreen_decision_steps": "先澄清实践就业还是学术研究偏好，再按培养目标、研究方法与会计可迁移技能做多方向排序。",
        "annual_official_check_fields": ["各候选商科项目当年官方培养方案、招生细则与研究方法课程要求"],
    },
    "V72_P16_S2": {
        "evergreen_decision_steps": "横向对比两院系培养方案、课程设置与导师研究方向；就业比较坚持同届同口径原则、拒绝单平台传闻。",
        "annual_official_check_fields": ["华东师范大学城区系与地理学系当届官方招生目录、培养方案及同届同口径就业去向报告"],
    },
    "V72_P17_S1": {
        "evergreen_decision_steps": "先按初复试科目与作品集匹配度筛选候选校，再以本校保研去向与同届同地域同口径就业样本做辅助对比。",
        "annual_official_check_fields": ["同济大学、江南大学、湖南大学当年初复试科目、作品集要求及招生计划"],
    },
}


def extract_query_propositions(query: str) -> List[Dict[str, Any]]:
    """
    Decomposes a student query into atomic clause propositions with explicit:
      - `span`: verbatim clause text
      - `subject`: `self` | `other` | `joint`
      - `tense`: `past` | `current`
      - `certainty`: `certain` | `uncertain` | `negated`
    """
    q = (query or "").strip()
    raw_parts = [p.strip() for p in CLAUSE_SPLIT_RE.split(q) if p and p.strip()]
    props: List[Dict[str, Any]] = []

    for part in raw_parts:
        clean = part.lstrip("，,。！？；!?; ")
        if not clean:
            continue

        # 1. Subject attribution: joint > other > self
        if JOINT_SUBJECT_RE.search(clean):
            subject = "joint"
        elif OTHER_SUBJECT_RE.search(clean) and not SELF_EXPLICIT_RE.search(clean):
            subject = "other"
        else:
            subject = "self"

        # 2. Temporal state: past vs current (if past marker appears without a stronger current override in same span)
        has_past = bool(PAST_TENSE_RE.search(clean))
        has_curr = bool(CURRENT_TENSE_RE.search(clean))
        if has_past and not has_curr:
            tense = "past"
        elif has_past and has_curr:
            # Determine which marker appears LAST (e.g. "原先已经确定方向" -> past; "之前没资格现在已获得" -> split earlier)
            last_p = max(m.start() for m in PAST_TENSE_RE.finditer(clean))
            last_c = max(m.start() for m in CURRENT_TENSE_RE.finditer(clean))
            # "原先已经确定..." has past right at start followed by "已经" -> still past!
            if re.match(r"^(?:但是|但|不过|可是)?(?:原先|原本|原来|以前|之前|起初|一开始|早先|过去|此前|曾经)", clean) and not re.search(
                r"(?:现在|目前|最新|如今|眼下|刚刚)", clean
            ):
                tense = "past"
            else:
                tense = "current" if last_c > last_p else "past"
        else:
            tense = "current"

        # 3. Certainty / polarity
        if NEGATED_RE.search(clean):
            certainty = "negated"
        elif UNCERTAIN_RE.search(clean):
            certainty = "uncertain"
        else:
            certainty = "certain"

        props.append(
            {
                "span": clean,
                "subject": subject,
                "tense": tense,
                "certainty": certainty,
            }
        )
    return props


def resolve_self_current_context(query: str) -> Dict[str, Any]:
    """
    Resolves structured propositions into cleanly separated buckets:
      - `self_current_clauses`: subject in {"self", "joint"} AND tense == "current"
      - `self_past_clauses`: subject in {"self", "joint"} AND tense == "past"
      - `other_clauses`: subject == "other" (strictly excluded from student's own trigger & doubt state!)
      - `self_current_text`: joined string of `self_current_clauses`
      - `self_current_non_negated_text`: active non-negated clauses inside `self_current_clauses`
    """
    props = extract_query_propositions(query)
    self_current = [p for p in props if p["subject"] in ("self", "joint") and p["tense"] == "current"]
    self_past = [p for p in props if p["subject"] in ("self", "joint") and p["tense"] == "past"]
    others = [p for p in props if p["subject"] == "other"]

    self_current_text = "；".join(p["span"] for p in self_current)
    # Also run v1.11 intent/temporal analyzer strictly on self_current_text (preserving target years from full query if needed)
    intent_self = analyze_query_intent_and_temporal(self_current_text or query)
    intent_full = analyze_query_intent_and_temporal(query)
    if intent_self["max_target_year"] is None and intent_full["max_target_year"] is not None:
        intent_self["target_years"] = intent_full["target_years"]
        intent_self["max_target_year"] = intent_full["max_target_year"]

    return {
        "propositions": props,
        "self_current_clauses": self_current,
        "self_past_clauses": self_past,
        "other_clauses": others,
        "self_current_text": self_current_text,
        "intent_info": intent_self,
    }


# ---------------------------------------------------------------------------
# 2. v1.14 Tri-State Rule Evaluator (Strictly Scoped to Self + Current State!)
# ---------------------------------------------------------------------------

def _evaluate_v72_p04_s2_mixed_v1_14(self_curr_text: str) -> Optional[Dict[str, Any]]:
    """
    Evaluates V72_P04_S2 mixed confirmation state STRICTLY on `self_curr_text`
    (so "同学对导师还有疑虑" and "原先对导师有疑虑" are ALREADY stripped out!).
    """
    t = self_curr_text or ""
    dir_ok = bool(DIR_CONFIRMED_RE.search(t))
    dir_doubt = bool(DIR_UNCERTAIN_RE.search(t))
    men_ok = bool(MENTOR_CONFIRMED_RE.search(t))
    men_doubt = bool(MENTOR_UNCERTAIN_RE.search(t))

    both_ok_phrase = bool(
        re.search(
            r"(?:方向和导师|导师和方向|长期科研方向和意向导师|研究方向和导师|科研方向和导师).{0,10}(?:都|均|已经|已)?(?:确定|明确|匹配|定好)|"
            r"(?:已经|已|完全|明确)(?:确定|明确|锁定).{0,10}(?:方向|研究方向|科研方向).{0,8}(?:和|与|及|、).{0,6}(?:意向)?(?:导师|课题组)",
            t,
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
            "reason": "ALL_STRUCTURED_CONDITIONS_SATISFIED:self_current_uncertainty",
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


def evaluate_rule_structured_trigger_v1_14(
    query: str,
    rule: Dict[str, Any],
    persona_topic: str,
    resolved_ctx: Optional[Dict[str, Any]] = None,
    reference_year: int = 2026,
) -> Dict[str, Any]:
    """
    v1.14 Attribution- and Tense-Aware Tri-State Evaluator:
      ALL positive conditions, mixed-confirmation checks, opposite patterns, AND exclusions
      run strictly on `self_current_text` (excluding `other` subject clauses & superseded `past` clauses)!
    """
    ctx = resolved_ctx or resolve_self_current_context(query)
    self_curr_text = ctx["self_current_text"]
    intent_info = ctx["intent_info"]
    active_text = intent_info.get("active_text", self_curr_text) or self_curr_text

    rid = str(rule.get("rule_id", ""))
    spec = STRUCTURED_RULE_SPECS_V1_14.get(rid) or rule.get("structured_trigger")
    negated_set = set(intent_info.get("negated_intents", []))
    superseded_set = set(intent_info.get("superseded_intents", []))
    active_set = set(intent_info.get("active_intents", []))
    max_target_year = intent_info.get("max_target_year")

    # Gate 1: Negated / Superseded-Past Intent Gate (evaluated on self_current_text + past intent override)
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

    # Gate 3: Target Audience Match
    # Check active self-current text first; if audience keywords appeared ONLY in self-past or negated clause -> EXCLUDED;
    # if audience keywords appeared ONLY in third-party (`other`) clause -> NOT_IN_AUDIENCE (for non-self experience) or MISSING_CONDITION!
    aud_pats = spec.get("audience_patterns", [])
    aud_min = int(spec.get("audience_min_hits", len(aud_pats)))
    aud_hits_curr = sum(1 for pat in aud_pats if re.search(pat, active_text, re.I))
    aud_hits_self_curr = sum(1 for pat in aud_pats if re.search(pat, self_curr_text, re.I))
    aud_hits_full = sum(1 for pat in aud_pats if re.search(pat, query, re.I))

    if aud_hits_curr < aud_min:
        if aud_hits_self_curr >= aud_min:
            # Appeared in student's own negated current clause (e.g. "不打算考研") -> EXCLUDED!
            return {
                "rule_id": rid,
                "status": "EXCLUDED",
                "matched": False,
                "reason": "AUDIENCE_ONLY_IN_NEGATED_SELF_CLAUSE",
                "missing_condition_id": None,
                "ask_if_missing": "",
                "satisfied_count": 0,
                "required_count": len(spec.get("required_conditions", [])),
            }
        # If self_experience rule where student mentioned third-party project ("我室友做过嵌入式...但我自己没做过")
        self_exp_only = bool(spec.get("self_experience_only", rid in SELF_EXPERIENCE_REQUIRED_RULES))
        if self_exp_only and aud_hits_full >= aud_min and ctx["other_clauses"]:
            if SELF_LACKS_EXPERIENCE_RE.search(self_curr_text) or SELF_LACKS_EXPERIENCE_EXTRA_RE.search(self_curr_text):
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
            first_req = spec.get("required_conditions", [{}])[0]
            return {
                "rule_id": rid,
                "status": "MISSING_CONDITION",
                "matched": False,
                "reason": f"THIRD_PARTY_ONLY_SELF_CONDITION_UNKNOWN:{first_req.get('id', 'self_experience')}",
                "missing_condition_id": str(first_req.get("id", "self_experience")),
                "ask_if_missing": str(first_req.get("ask_if_missing", "")),
                "satisfied_count": 0,
                "required_count": len(spec.get("required_conditions", [])),
                "audience_hits": aud_hits_curr,
            }
        if aud_hits_full >= aud_min and ctx["self_past_clauses"]:
            return {
                "rule_id": rid,
                "status": "EXCLUDED",
                "matched": False,
                "reason": "AUDIENCE_ONLY_IN_SUPERSEDED_PAST_CLAUSE",
                "missing_condition_id": None,
                "ask_if_missing": "",
                "satisfied_count": 0,
                "required_count": len(spec.get("required_conditions", [])),
            }
        return {
            "rule_id": rid,
            "status": "NOT_IN_AUDIENCE",
            "matched": False,
            "reason": f"NOT_IN_AUDIENCE:{aud_hits_curr}/{aud_min}",
            "missing_condition_id": None,
            "ask_if_missing": "",
            "satisfied_count": 0,
            "required_count": len(spec.get("required_conditions", [])),
        }

    # Gate 4a: Specialized-Domain Routing Guard (checked on full query so generic fallback rules never hijack domain-specific questions)
    for tg_pat in spec.get("topic_guard_patterns", []):
        if re.search(tg_pat, query, re.I):
            return {
                "rule_id": rid,
                "status": "EXCLUDED",
                "matched": False,
                "reason": "TOPIC_SPECIALIZATION_GUARD",
                "missing_condition_id": None,
                "ask_if_missing": "",
                "satisfied_count": 0,
                "required_count": len(spec.get("required_conditions", [])),
            }

    # Gate 4: Explicit Exclusion Conditions — STRICTLY ON `self_curr_text` (NEVER superseded past or other people!)
    for exc in spec.get("exclusion_conditions", []):
        for pat in exc.get("patterns", []):
            if re.search(pat, self_curr_text, re.I):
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

    # Self-Lacks-Experience Exclusion strictly on `self_curr_text`
    self_exp_only = bool(spec.get("self_experience_only", rid in SELF_EXPERIENCE_REQUIRED_RULES))
    if self_exp_only and (
        SELF_LACKS_EXPERIENCE_RE.search(self_curr_text) or SELF_LACKS_EXPERIENCE_EXTRA_RE.search(self_curr_text)
    ):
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

    # Special Mixed Confirmation Handler (V72_P04_S2) — STRICTLY on `self_curr_text`!
    if spec.get("mixed_confirmation_mode") == "direction_and_mentor":
        mixed_res = _evaluate_v72_p04_s2_mixed_v1_14(self_curr_text)
        if mixed_res is not None:
            return mixed_res

    # Gate 5: Structured Required Conditions — STRICTLY on `self_curr_text` / `active_text`!
    req_conds = spec.get("required_conditions", [])
    satisfied_ids: List[str] = []
    missing_conds: List[Dict[str, Any]] = []

    for cond in req_conds:
        cid = str(cond["id"])
        for opp_pat in cond.get("opposite_patterns", []):
            if re.search(opp_pat, self_curr_text, re.I):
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
        if any(re.search(sat_pat, active_text, re.I) for sat_pat in cond.get("satisfied_patterns", [])):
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
            "audience_hits": aud_hits_curr,
        }

    first_missing = missing_conds[0]
    return {
        "rule_id": rid,
        "status": "MISSING_CONDITION",
        "matched": False,
        "reason": (
            f"THIRD_PARTY_ONLY_SELF_CONDITION_UNKNOWN:{first_missing['id']}"
            if ctx["other_clauses"]
            else f"MISSING_REQUIRED_CONDITION:{first_missing['id']}"
        ),
        "satisfied_conditions": satisfied_ids,
        "missing_condition_id": str(first_missing["id"]),
        "ask_if_missing": str(first_missing.get("ask_if_missing", "")),
        "satisfied_count": len(satisfied_ids),
        "required_count": len(req_conds),
        "audience_hits": aud_hits_curr,
    }


def select_v1_14_structured_rules_or_clarify(
    query: str,
    persona: Dict[str, Any],
    predicted_topic: str,
    query_type: str = "strategy",
    max_rules: int = 2,
    reference_year: int = 2026,
) -> Dict[str, Any]:
    """v1.14 Attribution- and Tense-Aware Rule Selector returning proposition trace + action+reason capsules."""
    resolved = resolve_self_current_context(query)
    intent_info = resolved["intent_info"]
    tier = str(persona.get("decision_tier", "review_required"))
    p_topic = str(persona.get("topic", ""))

    base_meta = {
        "intent_temporal": intent_info,
        "propositions": resolved["propositions"],
        "self_current_text": resolved["self_current_text"],
        "gate_version": "v1.14_attribution_tense",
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
        clar = detect_missing_decision_condition_v1_11(resolved["self_current_text"] or query, persona, predicted_topic, intent_info)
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
        clar = detect_missing_decision_condition_v1_11(resolved["self_current_text"] or query, persona, predicted_topic, intent_info)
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
        ev = evaluate_rule_structured_trigger_v1_14(query, r, p_topic, resolved_ctx=resolved, reference_year=reference_year)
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

    clar = detect_missing_decision_condition_v1_11(resolved["self_current_text"] or query, persona, predicted_topic, intent_info)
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


def evaluate_full_rule_set_v1_14(
    query: str,
    personas: List[Dict[str, Any]],
    reference_year: int = 2026,
) -> Dict[str, Any]:
    """
    Evaluates `query` against ALL 21 active production rules simultaneously and returns the COMPLETE
    matched rule ID set + per-rule tri-state diagnostics + extracted propositions.
    """
    resolved = resolve_self_current_context(query)
    per_rule: Dict[str, Dict[str, Any]] = {}
    matched_ids: List[str] = []
    for p in personas:
        if p.get("decision_tier") != "production":
            continue
        for r in p.get("STRATEGY", []):
            ev = evaluate_rule_structured_trigger_v1_14(query, r, p["topic"], resolved_ctx=resolved, reference_year=reference_year)
            per_rule[r["rule_id"]] = ev
            if ev["status"] == "MATCHED":
                matched_ids.append(r["rule_id"])
    return {
        "propositions": resolved["propositions"],
        "self_current_text": resolved["self_current_text"],
        "matched_rule_ids": sorted(matched_ids),
        "per_rule": per_rule,
    }


__all__ = [
    "ANNUAL_RULE_EVERGREEN_VS_OFFICIAL_V1_14",
    "extract_query_propositions",
    "resolve_self_current_context",
    "evaluate_rule_structured_trigger_v1_14",
    "select_v1_14_structured_rules_or_clarify",
    "evaluate_full_rule_set_v1_14",
    "predict_major_topic_v1_11",
    "route_v1_11_raw_text_only",
    "verify_citations_v1_11",
]
