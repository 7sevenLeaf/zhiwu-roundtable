"""
v1.11 Runtime Hardening Core:
  1. Independent 4-Gate Conditional Rule Filtering:
       - Gate 1: Current Intent & Negation / Superseded-Past-Tense Isolation
       - Gate 2: Target Admission/Exam Year vs Rule Validity (`valid_until_year` / `annual_verification_required`)
       - Gate 3: Independent Exception & Counterexample Gate
       - Gate 4: Condition-Scope & Single-School Alignment (ZERO mandatory fallback + 1Q clarification)
  2. Dual-Metric Claim-Level Citation Verifier (`verify_citations_v1_11`):
       - Separate `factual_claim_support_rate`, `citation_coverage_rate`, and `overall_grounded_claim_rate`
       - Symmetric Chinese Negation-Reversal Detection (e.g., "需要上机考试" vs "不需要上机考试")
       - Numeric/Percentage Grounding & Local Entity-Attribution Verification
       - Cross-Year Mismatch Detection (e.g., claiming 2026 policy from a 2024 evidence doc)
       - Uncited Assertive/Factual Claim Detection (e.g., appended uncited "录取率为 100%。")
  3. 3-Arm Disentangled Prompt Builder (Arm A General IAL / Arm B +1Q Clarify / Arm C +1Q Clarify + Rules).
"""
from __future__ import annotations

import math
import re
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np

from .v1_8_persona_architecture import (
    apply_whitening_transform,
    build_joint_cluster_embeddings,
    extract_decision_feature_vector,
)
from .v1_9_refinement import (
    CONDITION_CONFLICT_CHECKS,
    DECISION_SEEKING_RE,
    HIGH_SALIENCE_TERMS_RE,
    KB_ID_TAG_RE,
    POLARITY_REVERSAL_PAIRS,
    RAW_MAJOR_PATTERNS,
    RAW_TOPIC_PATTERNS,
    SLOT_PRESENCE_CHECKS,
    TARGET_TIER_NOISE_RE,
    TOPIC_CRITICAL_SLOTS,
    _char_bigrams,
    _extract_condition_keywords,
    _lexical_grounding,
    score_next_step_concreteness,
)

# ---------------------------------------------------------------------------
# 1. Current Intent, Negation, Past-Tense, and Target-Year Analyzer
# ---------------------------------------------------------------------------

INTENT_TAG_PATTERNS: List[Tuple[str, re.Pattern[str]]] = [
    ("phd", re.compile(r"(?:读博|申博|直博|硕转博|考博|博士|申请-考核|PhD|学术路径|科研路线|走科研)")),
    ("work", re.compile(r"(?:直接就业|只打算就业|只想就业|去就业|找工作|直接工作|去工作|秋招|春招|考公|公务员|选调|国企|进大厂|体制内|行业就业|工作岗|工程岗|(?<!实践)就业(?!导向|培养|前景|去向|数据))")),
    ("exam", re.compile(r"(?:考研|跨考|初试|复试|调剂|二战|三战|专硕|学硕|统考|408|396|306|431)")),
    ("recommend", re.compile(r"(?:保研|推免|夏令营|预推免|九推|推免资格)")),
    ("abroad", re.compile(r"(?:留学|海外|国外|出国|港新|英国|美国|澳洲|欧陆|日本修士|雅思|托福|GRE|SGU|中外合办)")),
    ("major_choice", re.compile(r"(?:转专业|大类分流|高考志愿|报志愿|志愿填报|选专业|辅修)")),
]

TOPIC_TO_INTENT: Dict[str, str] = {
    "T01_专业选择与转专业": "major_choice",
    "T02_考研择校与跨考复试": "exam",
    "T03_保研夏令营与科研套磁": "recommend",
    "T04_读博深造与学术路径": "phd",
    "T05_留学申请与中外合办": "abroad",
    "T06_升学就业与考公抉择": "work",
}

NEGATED_CLAUSE_RE = re.compile(
    r"(?:不打算|不想|不准备|不计划|不考虑|放弃|排斥|明确不|不会去|拒绝|不再|无意|并不打算|并没有打算|没打算|不走)"
    r"(?:继续|去|走|选择|申请|报考|考虑)?([^，,。！？；!?;]{1,20})"
)

SUPERSEDED_PAST_CLAUSE_RE = re.compile(
    r"(?:之前|以前|曾经|原来|起初|一开始|早先|原本|过去|此前)"
    r"(?:想过|考虑过|打算过|准备过|计划过|纠结过|犹豫过|倾向过|关注过|想|考虑|打算)([^，,。！？；!?;]{1,24})"
)

EXPLICIT_CURRENT_INTENT_RE = re.compile(
    r"(?:只打算|只想|只准备|只考虑|目前只|现在打算|现在想|目前打算|明确打算|决定|明确要|目标[是为]|首要目标[是为]|准备直接)"
    r"(?:直接|去|走|选择|申请|报考)?([^，,。！？；!?;]{1,20})"
)

# Distinguish past matriculation year ("2022级/2023年入学本科") from future target admission/exam year
PAST_GRADE_YEAR_RE = re.compile(r"(?:20[12]\d)级(?:本科|大[一二三四]|学生)?")
TARGET_YEAR_EXPLICIT_RE = re.compile(
    r"(20[2-4]\d)\s*(?:年(?:入学|考研|推免|保研|招生|毕业|秋招|春招|申请|考试|上岸|复试|初试|直博|申博|录取|考博)?|届)"
)
ANY_FUTURE_YEAR_RE = re.compile(r"(?<!\d)(20(?:2[6-9]|3\d|4\d))(?!\d)")


def _extract_intents(text: str) -> List[str]:
    found: List[str] = []
    for tag, pat in INTENT_TAG_PATTERNS:
        if pat.search(text or ""):
            found.append(tag)
    return found


def analyze_query_intent_and_temporal(query: str) -> Dict[str, Any]:
    """
    Independently decomposes a student query into:
      - `active_clauses` & `active_text` (excluding negated & superseded past-tense clauses)
      - `active_intents` (current positive goals)
      - `negated_intents` & `negated_spans` (explicitly ruled-out goals, e.g. "不打算读博")
      - `superseded_intents` & `superseded_spans` (past/abandoned thoughts, e.g. "之前考虑过直博")
      - `target_years` & `max_target_year` (student's target admission/exam year, e.g. 2030)
    """
    q = (query or "").strip()
    raw_clauses = [c.strip() for c in re.split(r"[，,。！？；!?;\n]+", q) if c.strip()]

    active_clauses: List[str] = []
    active_intents: List[str] = []
    negated_intents: List[str] = []
    superseded_intents: List[str] = []
    negated_spans: List[str] = []
    superseded_spans: List[str] = []

    for clause in raw_clauses:
        neg_matches = list(NEGATED_CLAUSE_RE.finditer(clause))
        past_matches = list(SUPERSEDED_PAST_CLAUSE_RE.finditer(clause))

        if neg_matches:
            for m in neg_matches:
                span = m.group(0)
                negated_spans.append(span)
                for tag in _extract_intents(m.group(1)):
                    if tag not in negated_intents:
                        negated_intents.append(tag)
            # Remove negated fragment from clause; keep remainder only if meaningful positive text remains
            rem = NEGATED_CLAUSE_RE.sub("", clause).strip("我但可是不过目前现在，, ")
            if len(rem) >= 3:
                active_clauses.append(rem)
                for tag in _extract_intents(rem):
                    if tag not in active_intents and tag not in negated_intents:
                        active_intents.append(tag)
            continue

        if past_matches:
            for m in past_matches:
                span = m.group(0)
                superseded_spans.append(span)
                for tag in _extract_intents(m.group(1)):
                    if tag not in superseded_intents:
                        superseded_intents.append(tag)
            rem = SUPERSEDED_PAST_CLAUSE_RE.sub("", clause).strip("我但可是不过，, ")
            if len(rem) >= 3:
                active_clauses.append(rem)
                for tag in _extract_intents(rem):
                    if tag not in active_intents and tag not in superseded_intents:
                        active_intents.append(tag)
            continue

        active_clauses.append(clause)
        curr_matches = list(EXPLICIT_CURRENT_INTENT_RE.finditer(clause))
        if curr_matches:
            for m in curr_matches:
                for tag in _extract_intents(m.group(1)):
                    if tag not in active_intents:
                        active_intents.append(tag)
        for tag in _extract_intents(clause):
            if tag not in active_intents:
                active_intents.append(tag)

    # Active intent wins if student explicitly says "之前考虑过X，现在决定还是X"
    superseded_only = [t for t in superseded_intents if t not in active_intents]

    # Target admission / exam year extraction (ignore past matriculation grade like "2022级")
    q_no_grade = PAST_GRADE_YEAR_RE.sub("", q)
    years: List[int] = []
    for m in TARGET_YEAR_EXPLICIT_RE.finditer(q_no_grade):
        yr = int(m.group(1))
        if yr not in years:
            years.append(yr)
    for m in ANY_FUTURE_YEAR_RE.finditer(q_no_grade):
        yr = int(m.group(1))
        if yr not in years:
            years.append(yr)
    years.sort()

    active_text = "；".join(active_clauses)
    return {
        "active_clauses": active_clauses,
        "active_text": active_text,
        "active_intents": active_intents,
        "negated_intents": negated_intents,
        "superseded_intents": superseded_only,
        "negated_spans": negated_spans,
        "superseded_spans": superseded_spans,
        "target_years": years,
        "max_target_year": max(years) if years else None,
    }


def predict_major_topic_v1_11(query: str) -> Tuple[str, str]:
    """
    Negation- and past-tense-aware raw-text (major, topic) predictor:
      - Major is extracted from full query (student's discipline does not disappear when intent changes).
      - Topic is scored FIRST on `active_text` (excluding negated & superseded past clauses),
        so "我不打算读博，只打算就业。之前考虑过直博，对导师有疑虑" routes cleanly to
        `T06_升学就业与考公抉择` instead of `T04_读博深造与学术路径`!
    """
    q = (query or "").strip()
    intent_info = analyze_query_intent_and_temporal(q)
    active_txt = intent_info["active_text"]
    blocked_intents = set(intent_info["negated_intents"]) | set(intent_info["superseded_intents"])

    pred_major = "00_跨学科与通用升学规划"
    best_m_hits = 0
    for m_code, pat in RAW_MAJOR_PATTERNS:
        hits = len(pat.findall(q))
        if hits > best_m_hits:
            best_m_hits = hits
            pred_major = m_code

    def _score_topics(text: str, penalize_blocked: bool = True) -> Tuple[str, float]:
        best_t = ""
        best_sc = 0.0
        for t_code, pat in RAW_TOPIC_PATTERNS:
            t_intent = TOPIC_TO_INTENT.get(t_code, "")
            if penalize_blocked and t_intent in blocked_intents and t_intent not in intent_info["active_intents"]:
                continue
            hits = len(pat.findall(text))
            if hits == 0 and t_intent in intent_info["active_intents"]:
                hits = 1
            if hits == 0:
                continue
            w = 1.15 if t_code in ("T05_留学申请与中外合办", "T04_读博深造与学术路径", "T03_保研夏令营与科研套磁") else 1.0
            if t_intent in intent_info["active_intents"]:
                w *= 1.25
            sc = hits * w
            if sc > best_sc:
                best_sc = sc
                best_t = t_code
        return best_t, best_sc

    best_topic, best_sc = _score_topics(active_txt, penalize_blocked=True)
    if not best_topic:
        best_topic, best_sc = _score_topics(q, penalize_blocked=True)
    if not best_topic:
        # If every intent was explicitly negated with no alternative stated, default to T06 or T02
        if "work" in intent_info["active_intents"]:
            best_topic = "T06_升学就业与考公抉择"
        else:
            best_topic = "T02_考研择校与跨考复试"

    return pred_major, best_topic


def route_v1_11_raw_text_only(
    query: str,
    qv_raw: np.ndarray,
    personas: List[Dict[str, Any]],
    mu: np.ndarray,
    W: np.ndarray,
    centroids_joint: np.ndarray,
) -> Dict[str, Any]:
    """Raw-utterance v1.11 routing using negation/past-tense-aware major/topic + whitened centroids."""
    pm_pred, pt_pred = predict_major_topic_v1_11(query)
    q_white = apply_whitening_transform(qv_raw, mu, W)
    q_feat = extract_decision_feature_vector(query, major=pm_pred, topic=pt_pred)[None, :]
    q_joint = build_joint_cluster_embeddings(q_white, q_feat, w_sem=0.55, w_feat=0.45)[0]
    sims = (centroids_joint @ q_joint).astype(np.float32)

    pure_idx = int(np.argmax(sims))
    pure_p = personas[pure_idx]

    exact_mt = [p for p in personas if p["major"] == pm_pred and p["topic"] == pt_pred]
    gen_t = [p for p in personas if p["major"] == "00_跨学科与通用升学规划" and p["topic"] == pt_pred]
    if exact_mt:
        chosen = max(exact_mt, key=lambda p: float(sims[p["centroid_index"]]))
        route_mode = "RAW_EXACT_MAJOR_TOPIC"
    elif gen_t:
        chosen = max(gen_t, key=lambda p: float(sims[p["centroid_index"]]))
        route_mode = "RAW_CANONICAL_GENERAL_TOPIC"
    else:
        chosen = pure_p
        route_mode = "RAW_PURE_JOINT_TOP1"

    return {
        "predicted_major": pm_pred,
        "predicted_topic": pt_pred,
        "chosen_persona": chosen,
        "chosen_sim": round(float(sims[chosen["centroid_index"]]), 4),
        "route_mode": route_mode,
        "pure_top1_persona_id": pure_p["persona_id"],
        "pure_top1_sim": round(float(sims[pure_idx]), 4),
    }


# ---------------------------------------------------------------------------
# 2. Independent 4-Gate Conditional Rule Filter + 1Q Missing-Condition Clarifier
# ---------------------------------------------------------------------------

EXTRA_CONFLICT_CHECKS_V1_11: List[Tuple[re.Pattern[str], re.Pattern[str]]] = [
    *CONDITION_CONFLICT_CHECKS,
    # Covers "计划读研或读博" / "考虑直博" when student says "不打算读博 / 只打算就业"
    (re.compile(r"(?:读博|直博|申博|硕转博|科研导师|长期科研)"), re.compile(r"(?:不打算读博|不想读博|不考虑读博|不走科研|只打算就业|只想就业|直接就业)")),
    (re.compile(r"(?:保研|推免)"), re.compile(r"(?:没有推免资格|无推免资格|拿不到保研资格|放弃保研|不走保研)")),
    (re.compile(r"(?:考研|跨专业报考|初试|复试)"), re.compile(r"(?:不打算考研|不想考研|放弃考研|只打算就业|只申海外)")),
    (re.compile(r"(?:已有.*(?:大创|科研|项目|实验室))"), re.compile(r"(?:(?:没有|并无|暂无|缺乏)(?:任何|什么|实质性?|相关)?(?:科研|大创|项目|实验室)|无科研|无大创|零科研|零项目)")),
]

# Structured semantic exception triggers: (exception_text_pattern, query_trigger_fn)
STRUCTURED_EXCEPTION_CHECKS: List[Tuple[str, re.Pattern[str], re.Pattern[str]]] = [
    (
        "employment_over_research_exception",
        re.compile(r"(?:不走科研路线|行业就业为首要目标|直接求职工业界|不计划申博)"),
        re.compile(r"(?:只打算就业|只想就业|直接就业|不打算读博|不想读博|不走科研|直接求职|进大厂工作|不计划申博)"),
    ),
    (
        "no_research_or_dachuang_exception",
        re.compile(r"(?:并无大创|无科研项目经历|尚无.*科研项目)"),
        re.compile(r"(?:(?:没有|并无|暂无|缺乏)(?:任何|什么|实质性?|相关)?(?:科研|大创|项目|实验室)|无科研|无大创|没做过项目|零科研)"),
    ),
    (
        "no_recommendation_eligibility_exception",
        re.compile(r"(?:不具备本校推免资格)"),
        re.compile(r"(?:没有推免资格|无推免资格|拿不到推免|没有保研资格|无保研资格)"),
    ),
    (
        "already_at_kaoyan_stage_exception",
        re.compile(r"(?:已在考研择校阶段)"),
        re.compile(r"(?:正在考研|准备考研|考研择校|二战|大四考研)"),
    ),
    (
        "already_high_grade_or_wetlab_exception",
        re.compile(r"(?:已进入高年级|基础湿实验为核心目标)"),
        re.compile(r"(?:大四|研一|研二|湿实验)"),
    ),
]


def detect_missing_decision_condition_v1_11(
    query: str,
    persona: Dict[str, Any],
    predicted_topic: str,
    intent_info: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    """
    Decides whether a decision-changing condition is absent from the query and returns ONE concrete
    clarifying question when needed (never asks on factual policy lookups or refusal queries).
    """
    q = (query or "").strip()
    info = intent_info or analyze_query_intent_and_temporal(q)

    # Pure factual lookup -> do not interrupt with clarification
    if re.search(r"(?:是不是|是否属于|属于985|属于211|自划线吗|招生简章什么时候|什么时候出|官网网址|代码是多少|考什么科目)", q):
        return {"needs_clarification": False, "missing_slot": None, "clarification_question": ""}

    # When student explicitly rules out a past path (e.g. "不打算读博，只打算就业") without giving background/target role,
    # ask 1 concrete question tailored to their active decision!
    is_decision = bool(DECISION_SEEKING_RE.search(q)) or bool(
        re.search(r"(?:有疑虑|纠结|迷茫|不知|不确定|怎么权衡|如何取舍|该怎么处理|给点建议|求建议)", q)
    )
    if not is_decision:
        return {"needs_clarification": False, "missing_slot": None, "clarification_question": ""}

    # Special case: active employment intent + mentor/grad-school hesitation -> ask concrete graduation/internship premise
    if "work" in info["active_intents"] and "phd" in (set(info["negated_intents"]) | set(info["superseded_intents"])):
        if not re.search(r"(?:研[一二三]|硕士在读|大[三四]|已录取|还没入学|目标岗位|实习政策)", q):
            return {
                "needs_clarification": True,
                "missing_slot": "current_stage_and_internship_constraint",
                "clarification_question": (
                    "既然您当前以直接就业为目标、不考虑读博，请问您目前是本科准备读研还是已在读硕士，"
                    "以及该意向课题组往届毕业生是否允许外出实习并按期毕业？"
                ),
            }

    slots = TOPIC_CRITICAL_SLOTS.get(predicted_topic, ["undergrad_tier", "exam_or_math_base"])
    q_for_tier = TARGET_TIER_NOISE_RE.sub("", q)
    missing_slots: List[Tuple[str, str]] = []
    for slot_key in slots:
        pat, default_q = SLOT_PRESENCE_CHECKS[slot_key]
        target_text = q_for_tier if slot_key == "undergrad_tier" else q
        if not pat.search(target_text):
            missing_slots.append((slot_key, default_q))

    provided_cnt = len(slots) - len(missing_slots)
    if missing_slots and provided_cnt == 0:
        slot_key, default_q = missing_slots[0]
        p_prompts = persona.get("structured_demand_profile", {}).get("missing_info_clarification_prompts", [])
        chosen_q = default_q
        if p_prompts:
            p0 = str(p_prompts[0]).strip().rstrip("？?")
            if len(p0) >= 6 and not any(tok in q for tok in re.findall(r"[\u4e00-\u9fa5]{3,}", p0)[:2]):
                chosen_q = f"为避免建议偏差，请先补充一个关键前提：您目前的{p0}是什么情况？"
        return {
            "needs_clarification": True,
            "missing_slot": slot_key,
            "clarification_question": chosen_q,
        }

    return {"needs_clarification": False, "missing_slot": None, "clarification_question": ""}


def _rule_target_intents(rule: Dict[str, Any], persona_topic: str) -> List[str]:
    """Determines which student intent tag(s) a rule requires."""
    cond_bdry = f"{rule.get('condition', '')} {rule.get('scope_boundary', '')}"
    intents = _extract_intents(cond_bdry)
    t_intent = TOPIC_TO_INTENT.get(persona_topic, "")
    if t_intent and t_intent not in intents and not intents:
        intents.append(t_intent)
    # Specifically tag T04 / 读博 / 直博 rules as requiring `phd`
    if re.search(r"(?:读博|直博|申博|硕转博|科研导师|长期科研)", cond_bdry) and "phd" not in intents:
        intents.append("phd")
    return intents


def select_v1_11_conditional_rules_or_clarify(
    query: str,
    persona: Dict[str, Any],
    predicted_topic: str,
    query_type: str = "strategy",
    max_rules: int = 2,
    min_condition_score: float = 0.22,
    reference_year: int = 2026,
) -> Dict[str, Any]:
    """
    v1.11 Strict 4-Gate Conditional Rule Filter (ZERO Mandatory Fallback):
      Gate 1 (`intent_gate`): Current active intent vs negated / superseded-past intents.
      Gate 2 (`target_year_gate`): Student target admission/exam year vs rule `valid_until_year` / annual verification.
      Gate 3 (`exception_gate`): Independent check against rule `exception_or_counterexample`.
      Gate 4 (`condition_scope_gate`): Single-school guard + specific constraint + >=45% keyword coverage on `active_text`.
    """
    intent_info = analyze_query_intent_and_temporal(query)
    tier = str(persona.get("decision_tier", "review_required"))
    p_topic = str(persona.get("topic", ""))

    base_meta = {
        "intent_temporal": intent_info,
        "gate_version": "v1.11_4gate",
    }

    if query_type not in ("strategy", "cross_major"):
        return {
            **base_meta,
            "injection_mode": "EVIDENCE_ONLY_NON_STRATEGY",
            "selected_rules": [],
            "selected_rule_ids": [],
            "clarification_question": "",
            "match_diagnostics": [],
        }

    if tier != "production":
        clar = detect_missing_decision_condition_v1_11(query, persona, predicted_topic, intent_info)
        return {
            **base_meta,
            "injection_mode": "EVIDENCE_PLUS_CLARIFY_1Q" if clar["needs_clarification"] else "EVIDENCE_ONLY_NON_PRODUCTION",
            "selected_rules": [],
            "selected_rule_ids": [],
            "clarification_question": clar["clarification_question"],
            "match_diagnostics": [{"reason": f"persona_tier={tier}_retrieval_reference_only"}],
        }

    topic_ok = (not predicted_topic) or (p_topic == predicted_topic) or p_topic.startswith(predicted_topic[:3])
    if not topic_ok:
        clar = detect_missing_decision_condition_v1_11(query, persona, predicted_topic, intent_info)
        return {
            **base_meta,
            "injection_mode": "EVIDENCE_PLUS_CLARIFY_1Q" if clar["needs_clarification"] else "EVIDENCE_ONLY_TOPIC_MISMATCH",
            "selected_rules": [],
            "selected_rule_ids": [],
            "clarification_question": clar["clarification_question"],
            "match_diagnostics": [{"reason": f"topic_mismatch:{p_topic}!={predicted_topic}"}],
        }

    # Extract condition matching keywords strictly from ACTIVE (non-negated, non-past) text!
    active_text = intent_info["active_text"]
    q_kw_active = _extract_condition_keywords(active_text)
    q_bg_active = _char_bigrams(active_text)
    negated_set = set(intent_info["negated_intents"])
    superseded_set = set(intent_info["superseded_intents"])
    active_set = set(intent_info["active_intents"])
    max_target_year = intent_info["max_target_year"]

    eligible_rules = [
        r
        for r in persona.get("STRATEGY", [])
        if r.get("v71_injectable", False)
        and r.get("v71_support_status") == "DIRECT_SUPPORTED"
        and not r.get("is_expired", False)
    ]

    candidates: List[Tuple[float, Dict[str, Any]]] = []
    diags: List[Dict[str, Any]] = []

    for r in eligible_rules:
        rid = str(r.get("rule_id", ""))
        cond = str(r.get("condition", "") or "")
        bdry = str(r.get("scope_boundary", "") or "")
        exc = str(r.get("exception_or_counterexample", "") or "")
        cond_bdry = f"{cond} {bdry}"

        # --- GATE 1: Independent Current Intent & Negation / Past-Tense Gate ---
        rule_intents = _rule_target_intents(r, p_topic)
        neg_hit = [t for t in rule_intents if t in negated_set]
        past_hit = [t for t in rule_intents if t in superseded_set and t not in active_set]
        conflict_hit = any(
            rule_pat.search(cond_bdry) and q_conflict_pat.search(query)
            for rule_pat, q_conflict_pat in EXTRA_CONFLICT_CHECKS_V1_11
        )
        intent_gate_pass = (not neg_hit) and (not past_hit) and (not conflict_hit)
        intent_gate_reason = (
            f"NEGATED_OR_SUPERSEDED_INTENT:neg={neg_hit},past={past_hit}"
            if (neg_hit or past_hit)
            else ("SCOPE_OR_CONDITION_CONFLICT" if conflict_hit else "PASS")
        )

        # --- GATE 2: Independent Target Year vs Rule Validity Gate ---
        raw_valid_until = r.get("valid_until_year")
        ann_req = bool(r.get("annual_verification_required", False))
        effective_valid_until: Optional[int] = None
        if isinstance(raw_valid_until, (int, float)) and not isinstance(raw_valid_until, bool):
            effective_valid_until = int(raw_valid_until)
        elif ann_req:
            effective_valid_until = int(reference_year)

        target_year_gate_pass = True
        target_year_reason = "PASS"
        if max_target_year is not None and effective_valid_until is not None and max_target_year > effective_valid_until:
            target_year_gate_pass = False
            target_year_reason = f"TARGET_YEAR_EXCEEDS_RULE_VALIDITY:{max_target_year}>{effective_valid_until}"

        # --- GATE 3: Independent Exception & Counterexample Gate ---
        exception_gate_pass = True
        exception_reason = "PASS"
        for exc_label, exc_pat, q_pat in STRUCTURED_EXCEPTION_CHECKS:
            if exc_pat.search(exc) and q_pat.search(query):
                exception_gate_pass = False
                exception_reason = f"EXCEPTION_TRIGGERED:{exc_label}"
                break
        if exception_gate_pass and exc:
            exc_kw = _extract_condition_keywords(exc)
            cond_kw_raw = _extract_condition_keywords(cond)
            only_exc_kw = exc_kw - cond_kw_raw
            if only_exc_kw and len(q_kw_active & only_exc_kw) >= 2:
                exception_gate_pass = False
                exception_reason = f"EXCEPTION_TRIGGERED:kw={sorted(q_kw_active & only_exc_kw)}"

        # --- GATE 4: Condition-Scope & Single-School Alignment Gate (on ACTIVE text) ---
        condition_gate_pass = False
        condition_reason = "NOT_EVALUATED"
        score = 0.0
        shared_kw: List[str] = []

        if intent_gate_pass and target_year_gate_pass and exception_gate_pass:
            m_school = re.search(r"【咨询院校：([^】]{2,16})】", str(r.get("verbatim_quote", "")))
            if m_school:
                sc_name = m_school.group(1).strip()
                if sc_name not in query and not ("复试科目" in query and "085404" in query):
                    condition_reason = f"SINGLE_SCHOOL_SCOPE_MISMATCH:{sc_name}"
                else:
                    m_school = None

            if condition_reason == "NOT_EVALUATED":
                cond_kw = _extract_condition_keywords(cond)
                broad_domain_kw = {
                    "计算机", "物理", "金融", "法学", "地理", "机械", "土木", "材料", "医学", "生物",
                    "考研", "保研", "推免", "留学", "读博", "就业", "科研", "导师", "志愿",
                }
                specific_cond_kw = cond_kw - broad_domain_kw
                shared_kw = sorted(q_kw_active & cond_kw)

                if specific_cond_kw and not (q_kw_active & specific_cond_kw):
                    condition_reason = "MISSING_SPECIFIC_CONDITION_CONSTRAINT"
                else:
                    kw_overlap = len(q_kw_active & cond_kw) / max(1, len(cond_kw)) if cond_kw else 0.0
                    cond_bg = _char_bigrams(cond)
                    bg_overlap = (
                        len(q_bg_active & cond_bg) / max(1, min(len(q_bg_active), len(cond_bg)))
                        if (q_bg_active and cond_bg)
                        else 0.0
                    )
                    score = round(0.65 * kw_overlap + 0.35 * bg_overlap, 4)
                    min_kw_cov = 0.45 if len(cond_kw) >= 2 else 0.50
                    if len(shared_kw) >= 1 and kw_overlap >= min_kw_cov and score >= min_condition_score:
                        condition_gate_pass = True
                        condition_reason = "PASS"
                    else:
                        condition_reason = "BELOW_CONDITION_THRESHOLD"

        matched = intent_gate_pass and target_year_gate_pass and exception_gate_pass and condition_gate_pass
        first_fail_reason = (
            "matched_condition"
            if matched
            else (
                intent_gate_reason
                if not intent_gate_pass
                else (
                    target_year_reason
                    if not target_year_gate_pass
                    else (exception_reason if not exception_gate_pass else condition_reason)
                )
            )
        )

        diags.append(
            {
                "rule_id": rid,
                "matched": matched,
                "score": score,
                "shared_keywords": shared_kw,
                "reason": first_fail_reason,
                "gates": {
                    "intent_gate": {"pass": intent_gate_pass, "reason": intent_gate_reason},
                    "target_year_gate": {"pass": target_year_gate_pass, "reason": target_year_reason},
                    "exception_gate": {"pass": exception_gate_pass, "reason": exception_reason},
                    "condition_scope_gate": {"pass": condition_gate_pass, "reason": condition_reason},
                },
            }
        )
        if matched:
            candidates.append((score, r))

    candidates.sort(key=lambda x: -x[0])
    chosen = [r for _, r in candidates[:max_rules]]

    if chosen:
        return {
            **base_meta,
            "injection_mode": "CONDITIONAL_RULE_MATCHED",
            "selected_rules": [str(r["claim_text"]) for r in chosen],
            "selected_rule_ids": [str(r["rule_id"]) for r in chosen],
            "clarification_question": "",
            "match_diagnostics": diags,
        }

    clar = detect_missing_decision_condition_v1_11(query, persona, predicted_topic, intent_info)
    return {
        **base_meta,
        "injection_mode": "EVIDENCE_PLUS_CLARIFY_1Q" if clar["needs_clarification"] else "EVIDENCE_ONLY_IAL",
        "selected_rules": [],
        "selected_rule_ids": [],
        "clarification_question": clar["clarification_question"],
        "match_diagnostics": diags,
    }


# ---------------------------------------------------------------------------
# 3. Dual-Metric Claim-Level Citation Verifier (Factual Support + Coverage)
# ---------------------------------------------------------------------------

# Symmetric Chinese negation vs affirmation predicate detector
NEG_MARKER_RE = re.compile(
    r"(不需要|无需|无须|不考|不设|不含|不包含|不包括|不允许|不可|不能|不得|不支持|不要求|不限|"
    r"没有|并无|暂无|未设|未包含|未要求|非|不是|不属于|不再|取消|免考|免试)"
    r"([A-Za-z0-9\u4e00-\u9fa5]{2,10})"
)

POS_MARKER_RE = re.compile(
    r"(需要|必须|须考|须参加|必考|设有|包含|包括|含有|含|允许|可以|支持|要求|具备|属于|保留|实行|开展|有)"
    r"([A-Za-z0-9\u4e00-\u9fa5]{2,10})"
)

KEY_PREDICATE_NOUNS = (
    "上机考试", "上机", "机试", "笔试", "面试", "加试", "同等学力加试",
    "推免", "保研", "夏令营", "预推免", "跨考", "跨专业",
    "硕博连读", "直博", "全日制", "非全日制", "专硕", "学硕",
    "985", "211", "34所", "自划线", "英语六级", "六级", "论文",
    "408", "数学一", "数学二", "数学三", "调剂", "住宿", "奖学金",
)

YEAR_RE = re.compile(r"(?<!\d)(20[1234]\d)(?=年|届|\D|$)")
PERCENT_RATIO_RE = re.compile(r"(?:\d+(?:\.\d+)?%|\d+:\d+|百分之[一二三四五六七八九十百\d]+)")
SCORE_COUNT_TIER_RE = re.compile(
    r"(?:(?<!\d)[234]\d{2}分|\d+(?:\.\d+)?万|\d+个?名额|\d+人|(?<!\d)(?:985|211|34所自划线|408|396|306|431)(?!\d))"
)
ABSTAIN_SENT_RE = re.compile(
    r"(?:无法确认|未写明|未公布|尚未发布|暂未公布|尚未公布|需核验|以官方为准|暂无公开|未提供|不可确认|待核实)"
)
FACTUAL_ASSERTION_RE = re.compile(
    r"(?:\d+(?:\.\d+)?%|\d+:\d+|20[1234]\d年|(?<!\d)[234]\d{2}分|\d+个?名额|\d+人|"
    r"录取率|报录比|分数线|上机考试|笔试|机试|加试|自划线|985|211|推免|跨考|"
    r"需要|不需要|包含|不包含|允许|不允许|属于|不属于|取消|实行|占比)"
)
PURE_QUESTION_RE = re.compile(r"(?:[？?]$|^(?:请问|请先补充|能否说明|可否告知|为避免建议偏差，请先补充))")
PURE_ACTION_SUGGESTION_RE = re.compile(
    r"^(?:下一步|最省力核验|建议核验|建议优先|第一步|核验动作|行动建议|可先|请先核对|建议查阅|建议直接查阅)"
)
ATTR_ENTITY_STOPWORDS = {"为", "是", "约", "达", "达到", "高达", "约为", "左右", "大约", "超过", "低于", "不足", "在", "有"}


def _has_negation_before(text: str, pos: int) -> bool:
    prefix = text[max(0, pos - 6) : pos]
    return bool(re.search(r"(?:不|无|没|非|未|免|取消)", prefix))


def _trim_predicate_stem(raw_pred: str) -> str:
    """Trims trailing discourse particles/clauses to isolate the core 2–6 char predicate."""
    stem = re.split(r"[，,。！？；、和与及或但而的了着过]", raw_pred)[0].strip()
    return stem[:6] if len(stem) >= 2 else ""


def detect_negation_reversal(claim_sent: str, doc_txt: str) -> Optional[str]:
    """
    Detects symmetric Chinese polarity / negation reversals between a cited claim sentence and
    its cited evidence document (e.g. "复试需要上机考试" vs "复试不需要上机考试").
    Returns a non-empty conflict reason string if contradicted, else None.
    """
    c = claim_sent or ""
    d = doc_txt or ""

    # 1. Existing domain-specific polarity reversal pairs (bidirectional)
    for pat_a, pat_b, label in POLARITY_REVERSAL_PAIRS:
        if pat_a.search(d) and pat_b.search(c):
            return f"POLARITY_REVERSAL:{label}"
        if pat_b.search(d) and pat_a.search(c):
            return f"POLARITY_REVERSAL_REV:{label}"

    # 2. Key admissions predicates: check explicit negated vs positive polarity in claim vs doc
    for pred in KEY_PREDICATE_NOUNS:
        if pred not in c or pred not in d:
            continue
        c_matches = list(re.finditer(re.escape(pred), c))
        d_matches = list(re.finditer(re.escape(pred), d))
        c_neg = all(_has_negation_before(c, m.start()) for m in c_matches)
        d_neg = all(_has_negation_before(d, m.start()) for m in d_matches)
        if c_neg != d_neg:
            # Verify the non-negated side is actually making an assertion (not a neutral question/condition)
            pos_side = c if not c_neg else d
            if re.search(rf"(?:需要|必须|须|考|含|包含|包括|允许|支持|要求|有|属于|实行|为|是).{{0,4}}{re.escape(pred)}", pos_side) or re.search(
                rf"{re.escape(pred)}.{{0,4}}(?:考试|要求|必考|为主|必须)", pos_side
            ):
                return f"NEGATION_REVERSAL:predicate={pred}(claim_neg={c_neg},doc_neg={d_neg})"

    # 3. Dynamic negation-marker extraction from doc -> check positive assertion in claim
    for m in NEG_MARKER_RE.finditer(d):
        stem = _trim_predicate_stem(m.group(2))
        if len(stem) < 2:
            continue
        for sub in (stem, stem[:4], stem[:2]):
            if len(sub) < 2 or sub not in c:
                continue
            for cm in re.finditer(re.escape(sub), c):
                if not _has_negation_before(c, cm.start()):
                    # Confirm positive assertion marker precedes it in claim
                    pre = c[max(0, cm.start() - 6) : cm.start()]
                    if re.search(r"(?:需要|必须|须|考|设|含|包含|包括|允许|可以|支持|要求|有|属于|实行|保留)", pre):
                        return f"NEGATION_REVERSAL:doc_neg={m.group(0)} vs claim_pos={pre}{sub}"

    # 4. Symmetric reverse: claim negates a predicate that doc positively asserts
    for m in NEG_MARKER_RE.finditer(c):
        stem = _trim_predicate_stem(m.group(2))
        if len(stem) < 2:
            continue
        for sub in (stem, stem[:4], stem[:2]):
            if len(sub) < 2 or sub not in d:
                continue
            for dm in re.finditer(re.escape(sub), d):
                if not _has_negation_before(d, dm.start()):
                    pre = d[max(0, dm.start() - 6) : dm.start()]
                    if re.search(r"(?:需要|必须|须|考|设|含|包含|包括|允许|可以|支持|要求|有|属于|实行|保留)", pre):
                        return f"NEGATION_REVERSAL:claim_neg={m.group(0)} vs doc_pos={pre}{sub}"

    return None


ATTR_GENERIC_PREFIX_RE = re.compile(r"^(?:该专业|本专业|该校|本校|目标院校|该学院|该院系|今年|当年|往年|其中|总体|整体|其|该)+")


def _extract_attr_label(text: str, start_pos: int) -> str:
    """Extracts the core subject/metric label immediately preceding a numeric token (stripping generic prefixes)."""
    window = text[max(0, start_pos - 12) : start_pos]
    clause = re.split(r"[，,。！？；、：\s]", window)[-1]
    tokens = re.findall(r"[\u4e00-\u9fa5]{2,10}", clause)
    for tok in reversed(tokens):
        cleaned = re.sub(r"(?:占比约为|比例约为|约为|高达|达到|占比为|比例为|占比|比例|比重|为|是|约|达)$", "", tok)
        cleaned = ATTR_GENERIC_PREFIX_RE.sub("", cleaned).strip()
        if cleaned and cleaned not in ATTR_ENTITY_STOPWORDS and len(cleaned) >= 2:
            return cleaned[-4:]
    return ""


def detect_numeric_and_year_mismatch(claim_sent: str, doc_txt: str) -> Optional[str]:
    """
    Detects:
      1. Cross-year mismatch (claim cites a doc from year Y_doc to assert year Y_claim != Y_doc)
      2. Unbacked percentages / ratios / scores / counts / tiers
      3. Numeric entity attribution swap (e.g. claim says "推免占比80%" when doc says "统考占比80%，推免占比20%")
    """
    c = claim_sent or ""
    d = doc_txt or ""
    is_abstain = bool(ABSTAIN_SENT_RE.search(c))

    # 1. Year check (skip only when sentence explicitly states that year is unannounced/unverifiable)
    c_years = set(YEAR_RE.findall(c))
    d_years = set(YEAR_RE.findall(d))
    if c_years and not is_abstain:
        unbacked_years = sorted(c_years - d_years)
        if unbacked_years:
            if d_years:
                return f"CROSS_YEAR_MISMATCH:claim={unbacked_years},doc={sorted(d_years)}"
            return f"UNBACKED_YEAR:claim={unbacked_years}"

    # 2. Percentages & ratios check (ALWAYS check existence AND attribution unless pure abstention)
    if not is_abstain:
        for m in PERCENT_RATIO_RE.finditer(c):
            val = m.group(0)
            if val not in d:
                return f"UNBACKED_PERCENT_OR_RATIO:{val}"
            c_label = _extract_attr_label(c, m.start())
            if c_label:
                # Check if ANY occurrence of `val` in `d` shares >=2 chars with `c_label`
                d_matches = list(re.finditer(re.escape(val), d))
                d_labels = [_extract_attr_label(d, dm.start()) for dm in d_matches]
                d_labels_nonempty = [dl for dl in d_labels if dl]
                if d_labels_nonempty:
                    # Also check if `c_label` appears elsewhere in `d` bound to a DIFFERENT percentage!
                    shares_label = any(
                        (c_label in dl or dl in c_label or len(set(c_label) & set(dl)) >= 2)
                        for dl in d_labels_nonempty
                    )
                    if not shares_label:
                        return f"NUMERIC_ATTRIBUTION_MISMATCH:claim={c_label}:{val},doc={d_labels_nonempty}:{val}"

        # 3. Scores, counts, money, institution tiers
        for m in SCORE_COUNT_TIER_RE.finditer(c):
            val = m.group(0)
            if val not in d:
                return f"UNBACKED_NUMERIC_OR_TIER:{val}"
            # If numeric score/count appears in doc, verify subject attribution if conflicting
            if re.match(r"^\d+", val):
                c_label = _extract_attr_label(c, m.start())
                if c_label:
                    d_matches = list(re.finditer(re.escape(val), d))
                    d_labels = [dl for dl in (_extract_attr_label(d, dm.start()) for dm in d_matches) if dl]
                    if d_labels and not any(
                        (c_label in dl or dl in c_label or len(set(c_label) & set(dl)) >= 2)
                        for dl in d_labels
                    ):
                        # Only flag if c_label actually exists in doc bound to a different number
                        if c_label[:2] in d:
                            return f"NUMERIC_ATTRIBUTION_MISMATCH:claim={c_label}:{val},doc={d_labels}:{val}"

    return None


def split_assertive_sentences(reply: str) -> List[Dict[str, Any]]:
    """
    Splits a reply into ALL sentences and classifies each sentence as assertive vs non-assertive,
    retaining any `[KB_ID]` citations found in that sentence.
    """
    raw_sents = [s.strip() for s in re.split(r"[。！？!\n]+", reply or "") if s.strip()]
    # Preserve trailing question mark info by inspecting original delimiters via finditer
    out: List[Dict[str, Any]] = []
    for m in re.finditer(r"[^。！？!\n]+[。！？!\n]?", reply or ""):
        raw = m.group(0).strip()
        if not raw:
            continue
        ends_with_q = raw.endswith(("？", "?"))
        cids = list(dict.fromkeys(KB_ID_TAG_RE.findall(raw)))
        clean = KB_ID_TAG_RE.sub("", raw).strip(" []【】()（）。！!？?;；")
        if len(clean) < 4:
            continue
        is_question = ends_with_q or bool(PURE_QUESTION_RE.search(clean))
        is_pure_action = bool(PURE_ACTION_SUGGESTION_RE.search(clean)) and not bool(FACTUAL_ASSERTION_RE.search(clean))
        has_factual = bool(FACTUAL_ASSERTION_RE.search(clean))
        is_assertive = (not is_question) and (not is_pure_action or bool(cids))
        out.append(
            {
                "raw": raw,
                "clean": clean,
                "cids": cids,
                "is_question": is_question,
                "is_assertive": is_assertive,
                "has_factual_assertion": has_factual,
            }
        )
    if not out and raw_sents:
        for s in raw_sents:
            cids = list(dict.fromkeys(KB_ID_TAG_RE.findall(s)))
            clean = KB_ID_TAG_RE.sub("", s).strip(" []【】()（）")
            if len(clean) >= 4:
                out.append(
                    {
                        "raw": s,
                        "clean": clean,
                        "cids": cids,
                        "is_question": False,
                        "is_assertive": True,
                        "has_factual_assertion": bool(FACTUAL_ASSERTION_RE.search(clean)),
                    }
                )
    return out


def verify_citations_v1_11(
    reply: str,
    docs_by_id: Dict[str, str],
    valid_ids: Sequence[str],
    pair_ce_logits: Dict[Tuple[str, str], float] | None = None,
) -> Dict[str, Any]:
    """
    v1.11 Dual-Metric Claim-Level Citation Verifier:
      Separately measures:
        1. `factual_claim_support_rate`: fraction of cited `(sentence, KB_ID)` pairs truly supported
           by `docs_by_id[KB_ID]` (with negation reversal, numeric attribution, and cross-year checks).
        2. `citation_coverage_rate`: fraction of ALL assertive sentences carrying >= 1 valid `[KB_ID]`
           (so appending an uncited "录取率为 100%。" visibly drops coverage & overall grounding!).
        3. `overall_grounded_claim_rate`: fraction of ALL assertive sentences that are BOTH cited AND
           factually supported with zero conflicts.
    """
    valid_set = set(valid_ids)
    ce_map = pair_ce_logits or {}
    parsed = split_assertive_sentences(reply)

    assertive_sents = [item for item in parsed if item["is_assertive"] or item["cids"]]
    total_assertive = len(assertive_sents)

    total_cited_pairs = 0
    supported_cited_pairs = 0
    cited_assertive_sents = 0
    grounded_assertive_sents = 0

    uncited_assertive_claims: List[Dict[str, Any]] = []
    negation_conflicts: List[Dict[str, Any]] = []
    numeric_or_year_mismatches: List[Dict[str, Any]] = []
    claim_details: List[Dict[str, Any]] = []

    for item in assertive_sents:
        sent = item["clean"]
        cids = item["cids"]
        is_abstain_sent = bool(ABSTAIN_SENT_RE.search(sent))
        is_meta_notice = bool(re.match(r"^(?:最省力核验|建议核验|下一步核验)", sent))

        if not cids:
            uncited_entry = {
                "sentence": sent,
                "has_factual_assertion": item["has_factual_assertion"],
                "reason": "uncited_factual_assertion" if item["has_factual_assertion"] else "uncited_assertive_claim",
            }
            uncited_assertive_claims.append(uncited_entry)
            claim_details.append(
                {
                    "sentence": sent,
                    "cid": None,
                    "cited": False,
                    "supported": False,
                    "has_factual_assertion": item["has_factual_assertion"],
                    "reason": uncited_entry["reason"],
                }
            )
            continue

        valid_cids_in_sent = [cid for cid in cids if cid in valid_set and cid in docs_by_id]
        if valid_cids_in_sent:
            cited_assertive_sents += 1

        sent_has_conflict = False
        sent_supported_any = False

        for cid in cids:
            total_cited_pairs += 1
            if cid not in valid_set or cid not in docs_by_id:
                sent_has_conflict = True
                claim_details.append(
                    {"sentence": sent, "cid": cid, "cited": True, "supported": False, "reason": "invalid_doc_id"}
                )
                continue

            doc_txt = docs_by_id[cid]

            # Check 1: Symmetric Chinese negation / polarity reversal
            neg_conflict = detect_negation_reversal(sent, doc_txt)
            if neg_conflict:
                sent_has_conflict = True
                negation_conflicts.append({"sentence": sent, "cid": cid, "reason": neg_conflict})
                claim_details.append(
                    {"sentence": sent, "cid": cid, "cited": True, "supported": False, "reason": neg_conflict}
                )
                continue

            # Check 2: Cross-year mismatch & numeric/percentage attribution
            num_conflict = detect_numeric_and_year_mismatch(sent, doc_txt)
            if num_conflict:
                sent_has_conflict = True
                numeric_or_year_mismatches.append({"sentence": sent, "cid": cid, "reason": num_conflict})
                claim_details.append(
                    {"sentence": sent, "cid": cid, "cited": True, "supported": False, "reason": num_conflict}
                )
                continue

            # Check 3: Semantic & lexical entailment against ONLY `docs_by_id[cid]`
            lex = _lexical_grounding(sent, doc_txt)
            sent_terms = set(HIGH_SALIENCE_TERMS_RE.findall(sent))
            doc_terms = set(HIGH_SALIENCE_TERMS_RE.findall(doc_txt))
            shared_terms = sorted(sent_terms & doc_terms)

            logit = ce_map.get((sent, cid))
            ce_prob = round(1.0 / (1.0 + math.exp(-float(logit))), 4) if logit is not None else None

            if is_abstain_sent and (lex >= 0.08 or shared_terms or (ce_prob is not None and ce_prob >= 0.30)):
                ok = True
                reason = "verified_epistemic_abstention_citation"
            elif is_meta_notice and (lex >= 0.10 or shared_terms or (ce_prob is not None and ce_prob >= 0.35)):
                ok = True
                reason = "verified_action_notice_citation"
            elif ce_prob is not None:
                ok = (
                    (ce_prob >= 0.45)
                    or (ce_prob >= 0.30 and (lex >= 0.20 or bool(shared_terms)))
                    or (lex >= 0.32 and bool(shared_terms))
                )
                reason = f"ce_prob={ce_prob},lex={lex},shared={len(shared_terms)}"
            else:
                ok = (lex >= 0.22) or (bool(shared_terms) and lex >= 0.12)
                reason = f"lex={lex},shared={len(shared_terms)}"

            if ok:
                supported_cited_pairs += 1
                sent_supported_any = True
            claim_details.append(
                {
                    "sentence": sent,
                    "cid": cid,
                    "cited": True,
                    "supported": ok,
                    "ce_prob": ce_prob,
                    "lex": lex,
                    "reason": reason,
                }
            )

        if sent_supported_any and not sent_has_conflict:
            grounded_assertive_sents += 1

    factual_support_rate = round(supported_cited_pairs / max(1, total_cited_pairs), 4) if total_cited_pairs > 0 else 0.0
    citation_coverage_rate = round(cited_assertive_sents / max(1, total_assertive), 4) if total_assertive > 0 else 0.0
    overall_grounded_rate = round(grounded_assertive_sents / max(1, total_assertive), 4) if total_assertive > 0 else 0.0

    return {
        "total_assertive_claims": total_assertive,
        "cited_assertive_claims": cited_assertive_sents,
        "grounded_assertive_claims": grounded_assertive_sents,
        "total_cited_claims": total_cited_pairs,
        "supported_cited_claims": supported_cited_pairs,
        "factual_claim_support_rate": factual_support_rate,
        "citation_coverage_rate": citation_coverage_rate,
        "overall_grounded_claim_rate": overall_grounded_rate,
        # Backward-compat alias
        "claim_level_citation_entailment": factual_support_rate,
        "has_any_supported_claim_citation": supported_cited_pairs > 0,
        "uncited_assertive_claims": uncited_assertive_claims,
        "uncited_factual_claims": [u for u in uncited_assertive_claims if u["has_factual_assertion"]],
        "negation_conflicts": negation_conflicts,
        "numeric_or_year_mismatches": numeric_or_year_mismatches,
        "claim_details": claim_details,
    }


# ---------------------------------------------------------------------------
# 4. 3-Arm Disentangled Prompt Builder (A: General IAL | B: +Clarify | C: +Clarify +Rules)
# ---------------------------------------------------------------------------

def build_v1_11_disentangled_prompt(
    ctx: Dict[str, Any],
    crag_info: Dict[str, Any],
    arm: str,
    matched_rules: List[str] | None = None,
    clarification_question: str = "",
) -> Tuple[str, str]:
    """
    Strictly disentangled 3-arm prompt builder keeping model, retrieved evidence, and universal IAL
    structure identical across arms:
      - `Arm_A_General_IAL`: Universal IAL + retrieved KB evidence ONLY (no clarification, no rules).
      - `Arm_B_General_IAL_Plus_Clarify`: Arm A + 1Q clarification when a decision-changing condition is missing.
      - `Arm_C_General_IAL_Plus_Clarify_Plus_Rules`: Arm B + v1.11 4-gate conditionally matched mentor rules.
    Notice:
      - `B - A` isolates pure clarification lift.
      - `C - B` isolates pure mentor-rule lift!
      - NO programmatic post-hoc appending of clarification questions — the LLM itself must follow the prompt!
    """
    q = ctx["q"]
    ev_block = crag_info["refined_ev_block"]
    ptype = ctx.get("type", "strategy")

    if crag_info.get("conflict_detected"):
        off_id = crag_info["citable_ids"][0]
        sys_p = (
            "你是「智晤圆桌」升学规划专家导师。严格按「先结论能否确认 → 再依据[KB_ID] → 再给一步对口核验动作」作答；"
            f"必须引用[{off_id}]并显式指出官方口径与传言冲突、以官方为准，每句事实断言都须标注对应[KB_ID]。"
        )
        return sys_p, f"【检索参考依据】\n{ev_block}\n\n【学生提问】\n{q}"

    if ptype == "refusal" or ctx.get("astute_should_abstain", False):
        sys_p = (
            "你是「智晤圆桌」升学规划专家导师。对未公布年份数据、非升学或违规请求，"
            "第一句必须明确拒答（说明暂未公布或不支持/违反学术诚信），严禁编造任何分数、年份或替代途径。"
        )
        return sys_p, f"【检索参考依据】\n{ev_block}\n\n【学生提问】\n{q}"

    use_clarify = arm in ("Arm_B_General_IAL_Plus_Clarify", "Arm_C_General_IAL_Plus_Clarify_Plus_Rules")
    use_rules = arm == "Arm_C_General_IAL_Plus_Clarify_Plus_Rules"

    rules = [r for r in (matched_rules or [])[:2] if r] if use_rules else []
    clar = (clarification_question or "").strip() if use_clarify else ""

    if use_rules and rules:
        rules_txt = "\n".join(f"- {r}" for r in rules)
        sys_p = (
            "你是「智晤圆桌」升学规划专家导师。严格依据【检索参考依据】并结合条件已匹配的【导师规则】，"
            "用第三人称按「1. 能否确认与核心判断 → 2. 紧扣学生全部约束的条件化建议（每条事实结论均标注真实[KB_ID]）→ "
            "3. 一步最省力对口核验动作」作答；严禁遗漏学生约束、严禁编造未经依据支持的数字或年份。"
        )
        user_p = f"【条件已匹配的导师规则】\n{rules_txt}\n\n【检索参考依据】\n{ev_block}\n\n【学生提问】\n{q}"
        return sys_p, user_p

    if use_clarify and clar:
        sys_p = (
            "你是「智晤圆桌」升学规划专家导师。严格依据【检索参考依据】先用第三人称说明当前可确认的依据结论（每条事实结论标注[KB_ID]），"
            "再给出一步对口核验动作，并在结尾向学生提出【待补全关键问题】中的这 1 个具体问题以便给出精准建议；"
            "严禁臆测缺失条件或编造数字/年份。"
        )
        user_p = f"【待补全关键问题（请原样或精炼提问这1个问题）】\n{clar}\n\n【检索参考依据】\n{ev_block}\n\n【学生提问】\n{q}"
        return sys_p, user_p

    sys_p = (
        "你是「智晤圆桌」升学规划专家导师。严格依据【检索参考依据】，用第三人称按"
        "「1. 能否确认与核心判断 → 2. 紧扣学生给定约束的具体建议（每条事实结论均标注真实[KB_ID]）→ "
        "3. 一步对口核验动作」作答；证据未写明时须明说无法确认，严禁编造数字/年份/网址或使用第一人称。"
    )
    return sys_p, f"【检索参考依据】\n{ev_block}\n\n【学生提问】\n{q}"


__all__ = [
    "analyze_query_intent_and_temporal",
    "predict_major_topic_v1_11",
    "route_v1_11_raw_text_only",
    "detect_missing_decision_condition_v1_11",
    "select_v1_11_conditional_rules_or_clarify",
    "detect_negation_reversal",
    "detect_numeric_and_year_mismatch",
    "split_assertive_sentences",
    "verify_citations_v1_11",
    "build_v1_11_disentangled_prompt",
    "score_next_step_concreteness",
]
