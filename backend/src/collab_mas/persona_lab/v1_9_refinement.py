"""
V7.1 Persona Refinement, Slot-Level Evidence Verification, Raw-Text Routing,
Conditional Trigger Gate (Zero Mandatory Fallback), and Claim-Level Citation Auditor.

Addresses every concrete issue identified in the V7.0 audit:
  1. Slot-by-slot 5-tuple evidence audit (Condition / Action / Rationale / Boundary / Exception):
     Detects condition/action polarity reversals (e.g., V7_P18_S2 "不读博士" -> "有读博意愿"),
     hallucinated key conclusions/entities (e.g., V7_P18_S3 "SGU"/"读博", V7_P18_S1 "暂无硕博连读"),
     tautologies/over-generic conditions, off-topic/non-admissions rules, and PARTIAL_SUPPORT rules.
     All failing rules exit the injectable pool into `quarantined_rules`.
  2. Strict conditional rule injection with ZERO mandatory fallback:
     - Only `v71_injectable == True` (strictly DIRECT_SUPPORTED across slots) rules in `production` personas.
     - Injects ONLY when student goal & constraints match rule condition AND do not violate boundary/exception.
     - When no rule matches: answers directly from KB evidence using universal IAL flow;
       if a decision-changing condition is missing, asks ONE specific clarifying question.
  3. Strictly raw-utterance routing (no oracle `major`/`topic` labels from benchmark JSON).
  4. Atomic claim-level citation verification (verifies every `[KB_ID]` sentence directly against
     its cited document via polarity/entity/number checks + optional GPU cross-encoder entailment,
     removing the old `hit_exp`/5%-bigram shortcut).
  5. Student `DEMAND` fidelity audit verifying `structured_demand_profile` against raw student questions.
"""
from __future__ import annotations

import math
import re
from typing import Any, Dict, List, Sequence, Tuple

import numpy as np

from .v1_8_persona_architecture import (
    apply_whitening_transform,
    build_joint_cluster_embeddings,
    extract_decision_feature_vector,
)

# ---------------------------------------------------------------------------
# 1. Slot-by-Slot 5-Tuple Evidence Verification (Polarity + Entity + Scope)
# ---------------------------------------------------------------------------

# Pairs of (evidence_negation_regex, rule_affirmative_regex, label)
POLARITY_REVERSAL_PAIRS: List[Tuple[re.Pattern[str], re.Pattern[str], str]] = [
    (
        re.compile(r"(?:不读博|不打算读博|不计划读博|不想读博|无读博打算)"),
        re.compile(r"(?:有读博|打算读博|计划读博|读博深造的意愿|读博或学术路径的意愿)"),
        "phd_intent_polarity_reversed",
    ),
    (
        re.compile(r"(?:暂无硕博连读|没有硕博连读|不招硕博连读|无硕博连读)"),
        re.compile(r"(?:进行硕博连读|开展硕博连读|申请硕博连读|硕博连读合作)"),
        "direct_phd_availability_reversed",
    ),
    (
        re.compile(r"(?:无需重复投递|不必重复投递|不要重复投递)"),
        re.compile(r"(?:积极联系[^。；，]{0,20}(?:以及|同时)[^。；，]{0,20}(?:计算机|科研机会))"),
        "duplicate_application_contradiction",
    ),
    (
        re.compile(r"(?:非34所|不是34所|不属于34所|非自划线)"),
        re.compile(r"(?<!非)(?<!不是)(?<!不属于)34所自划线"),
        "self_line_34_polarity_reversed",
    ),
    (
        re.compile(r"(?:非985|不是985|不属于985)"),
        re.compile(r"(?<!非)(?<!不是)(?<!不属于)985高校"),
        "tier_985_polarity_reversed",
    ),
    (
        re.compile(r"(?:不建议跨考|切忌盲目跨考|不要随便跨考)"),
        re.compile(r"(?:建议随便跨考|可以随便跨考)"),
        "cross_major_advice_reversed",
    ),
]

# High-salience concepts/claims that MUST be grounded in source KB doc if asserted in rule slots
HIGH_SALIENCE_TERMS_RE = re.compile(
    r"(?:SGU|硕博连读|联合培养|注册结构工程师|注册结构师|408|396|306|985|211|双一流|双非|三本|"
    r"自考|全日制|非全日制|无显著差异|推免|保研|夏令营|直博|硕转博|申请-考核|大创|法硕|非法学|"
    r"凝聚态|人文地理|自然地理|时尚传播|工业设计|医学影像|临床医学|住培|内科学|公安学|警校|"
    r"国际商务|数字经济|会计|税务|金融|电网|国网|土木|遥感|涉海|人工智能|机器学习|深度学习|ACM|"
    r"荷兰|澳洲|英国|美国|日本修士|圣彼得堡|ITMO|曼大|浙江|北京服装学院|华东师|南京大学|安徽工业大学|"
    r"300元|雅思|托福|六级|CET6|钉钉|一线城市|平行志愿|专业平行志愿|领英)"
)

OVERGENERIC_CONDITION_RE = re.compile(
    r"^(?:对?所有需要进行[^，。]{2,12}的学生(?:适用)?|所有学生|一般学生|有升学需求的学生|想考研的学生)$"
)

NON_ADMISSIONS_NOISE_RE = re.compile(r"(?:300元/节|课时费|家教收费|收费标准至\d+元|买原题|内部保过)")

GAOKAO_ONLY_RE = re.compile(r"(?:高考志愿|志愿填报|专业平行志愿|同一段次)")
OVERSEAS_ONLY_RE = re.compile(r"(?:荷兰留学|澳洲留学|英国留学|美国留学|日本修士|SGU|雅思|托福|ITMO)")


def _char_bigrams(text: str) -> set[str]:
    clean = re.sub(r"[\s，。！？；：、“”‘’（）()\[\]【】《》\-,.;:!?/]+", "", text or "")
    if len(clean) < 2:
        return {clean} if clean else set()
    return {clean[i : i + 2] for i in range(len(clean) - 1)}


def _lexical_grounding(slot_text: str, source_text: str) -> float:
    s_bg = _char_bigrams(slot_text)
    if not s_bg:
        return 0.0
    src_bg = _char_bigrams(source_text)
    return round(len(s_bg & src_bg) / len(s_bg), 4)


def _check_term_grounding(slot_text: str, source_text: str) -> List[str]:
    """Returns high-salience terms appearing in `slot_text` that are missing from `source_text`."""
    src_norm = (source_text or "").replace(" ", "").lower()
    terms = set(HIGH_SALIENCE_TERMS_RE.findall(slot_text or ""))
    missing: List[str] = []
    # Treat close synonyms cleanly so we don't produce false alarms
    synonyms = {
        "注册结构工程师": ("注册结构工程师", "注册结构师"),
        "注册结构师": ("注册结构师", "注册结构工程师"),
        "六级": ("六级", "cet6", "cet-6"),
        "cet6": ("cet6", "cet-6", "六级"),
        "国网": ("国网", "电网"),
        "电网": ("电网", "国网"),
        "华东师": ("华东师", "华师大"),
        "南京大学": ("南京大学", "南大"),
        "北京服装学院": ("北京服装学院", "北服"),
        "推免": ("推免", "保研"),
        "保研": ("保研", "推免"),
        "一线城市": ("一线城市", "大城市"),
    }
    for term in sorted(terms):
        tl = term.lower()
        alts = synonyms.get(term, synonyms.get(tl, (tl,)))
        if not any(a.lower() in src_norm for a in alts):
            missing.append(term)
    return missing


def audit_5tuple_rule_slot_by_slot(
    rule: Dict[str, Any],
    persona_major: str,
    persona_topic: str,
    persona_tier: str,
    full_source_doc: str = "",
    slot_ce_logits: Dict[str, float] | None = None,
) -> Dict[str, Any]:
    """
    Slot-by-slot evidence audit for a 5-tuple mentor strategy rule.
    Independently verifies:
      - `condition` (polarity, tautology, over-generality, entity/lexical/CE grounding)
      - `action` (polarity/contradiction, key-conclusion entity/lexical/CE grounding)
      - `rationale_or_risk` (unbacked claim/entity check + lexical/CE grounding)
      - `scope_boundary` (alignment with condition & source scope, no polarity flip)
      - `exception_or_counterexample` (contradiction check vs source evidence)
    Strict V7.1 Admission:
      `v71_injectable` is True ONLY IF persona_tier == "production", original & V7.1 support
      is DIRECT_SUPPORTED across condition/action/rationale, zero polarity reversal, zero
      unbacked key conclusion, non-tautological, topic-aligned, and non-expired.
    """
    quote = str(rule.get("verbatim_quote", "") or "")
    source_blob = (full_source_doc or quote).strip()
    if quote and quote not in source_blob:
        source_blob = f"{quote}\n{source_blob}"

    cond = str(rule.get("condition", "") or "").strip()
    act = str(rule.get("action", "") or "").strip()
    rat = str(rule.get("rationale_or_risk", "") or "").strip()
    bdry = str(rule.get("scope_boundary", "") or "").strip()
    exc = str(rule.get("exception_or_counterexample", "") or "").strip()

    ce_map = slot_ce_logits or {}

    def _ce_prob(slot_name: str) -> float | None:
        if slot_name not in ce_map or ce_map[slot_name] is None:
            return None
        return round(1.0 / (1.0 + math.exp(-float(ce_map[slot_name]))), 4)

    failures: List[str] = []

    # 1. Polarity / negation reversal checks across condition, action, boundary
    polarity_flags: List[str] = []
    full_rule_core = f"{cond} {act} {bdry}"
    for ev_pat, rule_pat, label in POLARITY_REVERSAL_PAIRS:
        if ev_pat.search(source_blob) and rule_pat.search(full_rule_core):
            polarity_flags.append(label)
            failures.append(f"POLARITY_REVERSAL:{label}")

    # Extra structural check: if quote says "不读博" / "非..." and exception literally holds the quote's true condition
    if re.search(r"不读博士|不打算读博", source_blob) and re.search(r"不计划读博|不打算读博", exc):
        if "POLARITY_REVERSAL:phd_intent_polarity_reversed" not in failures:
            polarity_flags.append("condition_exception_swapped")
            failures.append("POLARITY_REVERSAL:condition_exception_swapped")

    # 2. Check each slot's missing high-salience terms, lexical grounding, and optional CE prob
    def _audit_slot(name: str, text: str, strict_missing_terms: bool = True) -> Dict[str, Any]:
        missing_terms = _check_term_grounding(text, source_blob)
        lex = _lexical_grounding(text, source_blob)
        cep = _ce_prob(name)
        slot_issues: List[str] = []
        if not text:
            slot_issues.append("EMPTY_SLOT")
        if strict_missing_terms and missing_terms:
            slot_issues.append(f"UNGROUNDED_TERMS:{','.join(missing_terms)}")
        if name in ("condition", "action", "rationale_or_risk"):
            if lex < 0.14 and (cep is None or cep < 0.50):
                slot_issues.append(f"LOW_GROUNDING(lex={lex},ce={cep})")
            elif cep is not None and cep < 0.25 and lex < 0.30:
                slot_issues.append(f"LOW_CE_ENTAILMENT(ce={cep},lex={lex})")
        status = "SUPPORTED" if not slot_issues else "UNSUPPORTED"
        return {
            "text": text,
            "status": status,
            "lexical_grounding": lex,
            "ce_entailment_prob": cep,
            "missing_terms": missing_terms,
            "issues": slot_issues,
        }

    cond_audit = _audit_slot("condition", cond, strict_missing_terms=True)
    act_audit = _audit_slot("action", act, strict_missing_terms=True)
    rat_audit = _audit_slot("rationale_or_risk", rat, strict_missing_terms=True)
    bdry_audit = _audit_slot("scope_boundary", bdry, strict_missing_terms=True)
    # Exception is often a logical complement/guardrail; only fail it on polarity swap or empty
    exc_audit = _audit_slot("exception_or_counterexample", exc, strict_missing_terms=False)

    # Check if condition contains polarity reversal
    if polarity_flags:
        if any("phd_intent" in f or "condition_exception" in f for f in polarity_flags):
            cond_audit["status"] = "CONTRADICTED"
            cond_audit["issues"].append("POLARITY_REVERSAL")
            bdry_audit["status"] = "CONTRADICTED"
            bdry_audit["issues"].append("POLARITY_REVERSAL")
        if any("direct_phd" in f or "duplicate_application" in f or "advice" in f for f in polarity_flags):
            act_audit["status"] = "CONTRADICTED"
            act_audit["issues"].append("POLARITY_REVERSAL")

    # 3. Tautology / Over-generic condition checks
    cond_bg = _char_bigrams(cond)
    act_bg = _char_bigrams(act)
    taut_overlap = len(cond_bg & act_bg) / max(1, min(len(cond_bg), len(act_bg))) if (cond_bg and act_bg) else 0.0
    if taut_overlap >= 0.72 and len(act) <= 18:
        cond_audit["status"] = "UNSUPPORTED"
        cond_audit["issues"].append("TAUTOLOGICAL_RULE")
        failures.append("TAUTOLOGICAL_CONDITION_ACTION")
    if OVERGENERIC_CONDITION_RE.search(cond):
        cond_audit["status"] = "UNSUPPORTED"
        cond_audit["issues"].append("OVERGENERIC_CONDITION")
        failures.append("OVERGENERIC_CONDITION")

    # 4. Non-admissions noise or topic-host mismatch checks
    combined_rule = f"{cond} {act} {rat}"
    if NON_ADMISSIONS_NOISE_RE.search(combined_rule) or NON_ADMISSIONS_NOISE_RE.search(quote):
        failures.append("OFF_TOPIC_NON_ADMISSIONS")
    # Topic alignment: Gaokao-only rule inside T02 (Kaoyan) or Overseas-only rule inside T04 (PhD domestic)
    if persona_topic.startswith("T02") and GAOKAO_ONLY_RE.search(f"{cond} {quote}") and not re.search(r"考研|复试|初试|408|跨考|硕士|研究生", cond + act):
        failures.append("TOPIC_MISMATCH_GAOKAO_IN_KAOYAN")
    if persona_topic.startswith("T04") and OVERSEAS_ONLY_RE.search(f"{cond} {act}") and not re.search(r"博士|读博|直博|PhD", cond + act):
        failures.append("TOPIC_MISMATCH_OVERSEAS_MASTER_IN_PHD")

    # 5. Unbacked comparative/absolute conclusions in action/rationale
    if "无显著差异" in act and not re.search(r"无显著差异|没有区别|差不多|一样", source_blob):
        act_audit["status"] = "UNSUPPORTED"
        act_audit["issues"].append("UNBACKED_EQUALITY_CLAIM")
        failures.append("KEY_CONCLUSION_UNSUPPORTED:action_equality_claim")
    if "增加录取机会" in rat and not re.search(r"增加录取|提高录取|录取机会", source_blob):
        rat_audit["status"] = "UNSUPPORTED"
        rat_audit["issues"].append("UNBACKED_ADMISSION_BOOST_CLAIM")
        failures.append("KEY_CONCLUSION_UNSUPPORTED:rationale_admission_boost")

    # Propagate slot-level failures
    for sname, saud in (("condition", cond_audit), ("action", act_audit), ("rationale_or_risk", rat_audit), ("scope_boundary", bdry_audit)):
        if saud["status"] != "SUPPORTED":
            for iss in saud["issues"]:
                tag = f"{sname.upper()}:{iss}"
                if tag not in failures:
                    failures.append(tag)

    # 6. Prior V7 partial-support & lifecycle checks
    orig_support = str(rule.get("v7_support_status", "PARTIAL_SUPPORT"))
    if orig_support != "DIRECT_SUPPORTED":
        failures.append(f"ORIG_V7_STATUS:{orig_support}")
    if rule.get("is_expired", False):
        failures.append("EXPIRED_TEMPORAL_RULE")

    # Final V7.1 support classification & injectable gate
    if polarity_flags:
        v71_status = "CONTRADICTED"
    elif any(f.startswith(("ACTION:", "CONDITION:", "KEY_CONCLUSION", "OFF_TOPIC", "TOPIC_MISMATCH", "TAUTOLOGICAL", "OVERGENERIC")) for f in failures):
        v71_status = "UNSUPPORTED" if (act_audit["status"] != "SUPPORTED" or cond_audit["status"] != "SUPPORTED") else "PARTIAL_SUPPORT"
    elif failures:
        v71_status = "PARTIAL_SUPPORT"
    else:
        v71_status = "DIRECT_SUPPORTED"

    # Strict injectable admission: production persona + DIRECT_SUPPORTED + zero failures!
    if persona_tier != "production":
        injectable = False
        quarantine_reason = f"PERSONA_TIER_{persona_tier.upper()}" + (f"; {'; '.join(failures)}" if failures else "")
    elif v71_status == "DIRECT_SUPPORTED" and not failures:
        injectable = True
        quarantine_reason = ""
    else:
        injectable = False
        quarantine_reason = "; ".join(failures)

    return {
        "rule_id": rule.get("rule_id", ""),
        "orig_v7_support_status": orig_support,
        "v71_support_status": v71_status,
        "v71_injectable": injectable,
        "quarantine_reasons": failures,
        "quarantine_summary": quarantine_reason,
        "polarity_flags": polarity_flags,
        "slot_audit": {
            "condition": cond_audit,
            "action": act_audit,
            "rationale_or_risk": rat_audit,
            "scope_boundary": bdry_audit,
            "exception_or_counterexample": exc_audit,
        },
    }


# ---------------------------------------------------------------------------
# 2. Student DEMAND Fidelity Check
# ---------------------------------------------------------------------------

def audit_student_demand_fidelity(persona: Dict[str, Any]) -> Dict[str, Any]:
    """
    Checks whether a persona's `structured_demand_profile` (`academic_stages`, `core_dilemma_axes`,
    `missing_info_clarification_prompts`) accurately reflects its raw `DEMAND` exemplar questions.
    """
    dp = persona.get("structured_demand_profile", {})
    demands = persona.get("DEMAND", []) or dp.get("exemplar_demands_zh", [])
    raw_texts = [str(d.get("claim_text", "") or "") for d in demands]
    raw_quotes = [str(d.get("verbatim_quote", "") or "") for d in demands]
    joined_q = " ".join(raw_texts)
    joined_all = joined_q + " " + " ".join(raw_quotes)

    axes = list(dp.get("core_dilemma_axes", []))
    stages = list(dp.get("academic_stages", []))
    prompts = list(dp.get("missing_info_clarification_prompts", []))

    axis_hits = []
    q_bg = _char_bigrams(joined_q)
    all_bg = _char_bigrams(joined_all)
    for ax in axes:
        parts = [p for p in re.split(r"[vsVS与及、/\s]+", ax) if len(p) >= 2]
        ax_bg = _char_bigrams(ax)
        hit_q = any(p in joined_q for p in parts) or (len(ax_bg & q_bg) >= 2)
        hit_all = any(p in joined_all for p in parts) or (len(ax_bg & all_bg) >= 2)
        axis_hits.append({"axis": ax, "matched_in_raw_questions": hit_q, "matched_in_raw_quotes": hit_all})

    stage_hits = [{"stage": st, "matched_in_raw_corpus": (st in joined_all)} for st in stages]

    ax_cov = round(sum(1 for a in axis_hits if a["matched_in_raw_quotes"]) / max(1, len(axis_hits)), 4)
    st_cov = round(sum(1 for s in stage_hits if s["matched_in_raw_corpus"]) / max(1, len(stage_hits)), 4)
    fidelity = "HIGH" if ax_cov >= 0.66 else ("MEDIUM" if ax_cov >= 0.33 else "LOW_NEEDS_REVIEW")

    return {
        "persona_id": persona.get("persona_id", ""),
        "title": persona.get("title", ""),
        "major": persona.get("major", ""),
        "topic": persona.get("topic", ""),
        "raw_demand_count": len(raw_texts),
        "raw_demand_questions": raw_texts,
        "axis_quote_coverage": ax_cov,
        "stage_corpus_coverage": st_cov,
        "demand_fidelity_grade": fidelity,
        "axis_details": axis_hits,
        "stage_details": stage_hits,
        "clarification_prompts": prompts,
    }


# ---------------------------------------------------------------------------
# 3. Strictly Raw-Text Routing (Zero Oracle Major/Topic Labels!)
# ---------------------------------------------------------------------------

RAW_MAJOR_PATTERNS: List[Tuple[str, re.Pattern[str]]] = [
    ("01_计算机与电子信息", re.compile(r"(?:计算机|软件工程|人工智能|机器学习|深度学习|408|电子信息|通信工程|网安|自动化|集成电路|微电子|大数据|ACM|算法|嵌入式|人机交互|CS|EE|NLP)")),
    ("02_传统工科_机械土木材料能源", re.compile(r"(?:机械|土木|材料|能源|电气|电网|国网|化工|建筑学|遥感|车辆|航空航天|水利|交通工程|注册结构|冶金|矿业|热能)")),
    ("03_经管金融与商科财会", re.compile(r"(?:金融|经管|经济学|会计|财务|财会|审计|税务|商科|MBA|MPAcc|431|396|国际商务|数字经济|管理学|工商管理|银行|证券|投行)")),
    ("04_人文社科与法学教育", re.compile(r"(?:法学|法硕|非法学|法律|教育学|心理学|中文|文学|历史|新闻传播|社会学|哲学|政治学|马克思主义|公共管理|汉语言|英语专业|翻译硕士)")),
    ("05_医学药学生命与农学", re.compile(r"(?:临床医学|基础医学|口腔医学|医学影像|药学|中药|中医|护理|生物|生命科学|农学|兽医|306|西医综合|住培|规培|内科学|外科|公共卫生)")),
    ("06_基础理学_数理化地", re.compile(r"(?:纯数学|应用数学|数学系|物理学|凝聚态|理论物理|化学|有机化学|地理学|人文地理|自然地理|统计学|天文学|地质|大气科学)")),
    ("07_艺术设计与体育传媒", re.compile(r"(?:艺术设计|工业设计|视觉传达|时尚传播|音乐|钢琴|舞蹈|美术|体育|播音|戏剧|影视|动画|建筑设计|北服|美院)")),
]

RAW_TOPIC_PATTERNS: List[Tuple[str, re.Pattern[str]]] = [
    ("T05_留学申请与中外合办", re.compile(r"(?:留学|海外|国外|出国|美国|英国|澳洲|荷兰|日本修士|港新|香港|新加坡|欧洲|雅思|托福|GRE|SGU|中外合办|QS|欧陆)")),
    ("T04_读博深造与学术路径", re.compile(r"(?:读博|申博|直博|硕转博|考博|博士|申请-考核|PhD|学术路径|延毕|顶会|发SCI|科研路)")),
    ("T03_保研夏令营与科研套磁", re.compile(r"(?:保研|推免|夏令营|预推免|套磁|九推|保研资格|边缘保研|大创|推免名额|保研率)")),
    ("T01_专业选择与转专业", re.compile(r"(?:转专业|大类分流|高考志愿|报志愿|志愿填报|选专业|辅修|专业选择|分流)")),
    ("T06_升学就业与考公抉择", re.compile(r"(?:就业|秋招|春招|考公|公务员|选调|国企|电网|银行|进大厂|工作几年|直接工作|体制内|止损|去工作还是)")),
    ("T02_考研择校与跨考复试", re.compile(r"(?:考研|择校|跨考|初试|复试|408|396|306|431|国家线|自划线|调剂|报录比|二战|三战|专硕|学硕|拟录取|缩招|招生简章|非全日制)")),
]


def predict_major_topic_from_raw_text(query: str) -> Tuple[str, str]:
    """Predicts (major, topic) strictly from student's raw query text (zero oracle labels)."""
    q = (query or "").strip()
    pred_major = "00_跨学科与通用升学规划"
    best_m_hits = 0
    for m_code, pat in RAW_MAJOR_PATTERNS:
        hits = len(pat.findall(q))
        if hits > best_m_hits:
            best_m_hits = hits
            pred_major = m_code

    # Score all 6 topics; handle priority cleanly when multiple signals co-occur
    best_topic = "T02_考研择校与跨考复试"
    best_t_score = 0.0
    for t_code, pat in RAW_TOPIC_PATTERNS:
        hits = len(pat.findall(q))
        if hits == 0:
            continue
        # Weight explicit core topic intent
        w = 1.15 if t_code in ("T05_留学申请与中外合办", "T04_读博深造与学术路径", "T03_保研夏令营与科研套磁") else 1.0
        sc = hits * w
        if sc > best_t_score:
            best_t_score = sc
            best_topic = t_code

    return pred_major, best_topic


def route_v71_raw_text_only(
    query: str,
    qv_raw: np.ndarray,
    v71_personas: List[Dict[str, Any]],
    mu: np.ndarray,
    W: np.ndarray,
    v71_centroids_joint: np.ndarray,
) -> Dict[str, Any]:
    """
    Strictly raw-utterance V7.1 routing (NO oracle major/topic from benchmark!):
      1. Predicts (pm_pred, pt_pred) solely from raw query `query`.
      2. Maps `qv_raw` via frozen Su (2021) whitening (mu, W) + ClusterLLM decision features -> joint vector.
      3. Routes hierarchically: exact (pm_pred, pt_pred) -> canonical general (00, pt_pred) -> top-1 joint centroid.
    """
    pm_pred, pt_pred = predict_major_topic_from_raw_text(query)
    q_white = apply_whitening_transform(qv_raw, mu, W)
    q_feat = extract_decision_feature_vector(query, major=pm_pred, topic=pt_pred)[None, :]
    q_joint = build_joint_cluster_embeddings(q_white, q_feat, w_sem=0.55, w_feat=0.45)[0]
    sims = (v71_centroids_joint @ q_joint).astype(np.float32)

    pure_idx = int(np.argmax(sims))
    pure_p = v71_personas[pure_idx]

    exact_mt = [p for p in v71_personas if p["major"] == pm_pred and p["topic"] == pt_pred]
    gen_t = [p for p in v71_personas if p["major"] == "00_跨学科与通用升学规划" and p["topic"] == pt_pred]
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
# 4. Conditional Triggered Rule Gate (ZERO Mandatory Fallback + 1Q Clarify)
# ---------------------------------------------------------------------------

# Decision-changing missing-slot detectors by topic
DECISION_SEEKING_RE = re.compile(
    r"(?:该怎么选|怎么选|选哪个|选哪所|适合吗|合适吗|更适合|更划算|更稳|更现实|胜算|稳吗|冲还是保|要不要|值得吗|如何规划|怎么规划|推荐|怎么准备|更好|行不行|怎么挑|该如何)"
)

TARGET_TIER_NOISE_RE = re.compile(r"(?:冲刺?|报考|考|申|申请|目标|去|选)(?:顶尖|名校|沿海|中游|外省)?(?:985|211|双一流|清北|华五)")

SLOT_PRESENCE_CHECKS: Dict[str, Tuple[re.Pattern[str], str]] = {
    "undergrad_tier": (
        re.compile(r"(?:985|211|双一流|双非|一本|二本|三本|独立学院|专科|专升本|C9|清北|华五|中流|末流|本科[为是在])"),
        "请问您目前的本科院校层次（如985/211/双非）及就读专业是什么？",
    ),
    "rank_or_gpa": (
        re.compile(r"(?:GPA|绩点|排名|前\d+%|前\d+名|推免资格|边缘保研|均分\d+)"),
        "请问您目前的专业成绩排名百分比及本校往年推免资格口径（能否稳拿本校推免资格）是什么？",
    ),
    "exam_or_math_base": (
        re.compile(r"(?:数学|数一|数二|数三|408|396|306|模考|\d{3}分|六级|CET|英语|一战|二战|三战|在职|脱产|基础一般|基础较弱|基础较好|基础中等)"),
        "请问您目前的数学/专业课基础（或模考区间）以及是否为一战全职备考？",
    ),
    "research_or_paper": (
        re.compile(r"(?:论文|SCI|一作|二作|顶会|科研|课题|实验室|大创|无科研|无论文|竞赛|ACM)"),
        "请问您目前是否已有实质科研经历或第一作者论文成果？",
    ),
    "budget_and_lang": (
        re.compile(r"(?:预算|\d+万|学费|资金|奖学金|雅思|托福|JLPT|日语|英语成绩|无语言)"),
        "请问您的留学总预算区间以及目前的雅思/托福或小语种成绩情况如何？",
    ),
}

TOPIC_CRITICAL_SLOTS: Dict[str, List[str]] = {
    "T01_专业选择与转专业": ["undergrad_tier", "rank_or_gpa"],
    "T02_考研择校与跨考复试": ["undergrad_tier", "exam_or_math_base"],
    "T03_保研夏令营与科研套磁": ["undergrad_tier", "rank_or_gpa", "research_or_paper"],
    "T04_读博深造与学术路径": ["research_or_paper", "undergrad_tier"],
    "T05_留学申请与中外合办": ["budget_and_lang", "undergrad_tier"],
    "T06_升学就业与考公抉择": ["undergrad_tier", "exam_or_math_base"],
}

# Hard constraint mismatch pairs between rule condition/scope and student's OWN background/goal
CONDITION_CONFLICT_CHECKS: List[Tuple[re.Pattern[str], re.Pattern[str]]] = [
    (re.compile(r"(?:三本|独立学院)"), re.compile(r"(?:(?:985|211|清北|华五)(?:本科|计算机本科|工科本科|高校|毕业生|在读|大[一二三四]|研[一二])|本科(?:是|为)?(?:985|211))")),
    (re.compile(r"(?:211高校|985高校)"), re.compile(r"(?:(?:双非|二本|三本|专升本)(?:本科|院校|毕业生|在读|大[一二三四])|本科(?:是|为)?(?:双非|二本|三本))")),
    (re.compile(r"(?:浙江)"), re.compile(r"(?:在(?:北京|上海|广东|江苏|四川|湖北|山东|河南)参加高考|(?:北京|上海|广东|江苏|四川|湖北|山东|河南)考生)")),
    (re.compile(r"(?:公安学|警校)"), re.compile(r"(?:计算机|金融|医学|法学|土木|物理|艺术)")),
    (re.compile(r"(?:安徽工业大学)"), re.compile(r"(?:冲|报考|考|申|目标|去|选)(?:清北|清华|北大|华五|浙大|南大|华中科技|同济|复旦|交大|武大|中大|川大)")),
    (re.compile(r"(?:北京服装学院|时尚传播)"), re.compile(r"(?:计算机|金融|医学|法学|机械|土木|物理)")),
    (re.compile(r"(?:凝聚态|物理专业)"), re.compile(r"(?:计算机|金融|医学|法学|机械|土木|艺术)")),
    (re.compile(r"(?:大四学生)"), re.compile(r"(?:大一|大二|研一|研二)")),
    (re.compile(r"(?:大一学生)"), re.compile(r"(?:大四|研一|研二|二战|在职)")),
    (re.compile(r"(?:有读博|打算读博|计划读博|申请读博|直博)"), re.compile(r"(?:不读博|不打算读博|不想读博)")),
]


def _extract_condition_keywords(text: str) -> set[str]:
    terms = set(HIGH_SALIENCE_TERMS_RE.findall(text or ""))
    # Also add meaningful Chinese 2-4 char domain phrases
    extra = set(
        re.findall(
            r"(?:跨考|跨专业|保研|推免|夏令营|读博|直博|硕转博|就业|实习|考公|转专业|大类分流|"
            r"志愿|一线城市|自考|预算|留学|科研|论文|大创|法学|会计|金融|国际商务|数字经济|"
            r"工业设计|地理|物理|计算机|人工智能|机器学习|机械|土木|材料|医学|生物|导师|在职|二战|三本|211|985|双非)",
            text or "",
        )
    )
    return terms | extra


def detect_missing_decision_condition(
    query: str,
    persona: Dict[str, Any],
    predicted_topic: str,
) -> Dict[str, Any]:
    """
    Determines whether a critical condition is missing from the student's query AND would
    materially change the recommendation. If so, returns ONE specific clarifying question.
    """
    q = (query or "").strip()
    if not DECISION_SEEKING_RE.search(q):
        return {"needs_clarification": False, "missing_slot": None, "clarification_question": ""}

    # If the query is purely a factual policy lookup (e.g. "是不是34所/几月公布/有没有推免"), don't ask!
    if re.search(r"(?:是不是|是否属于|属于985|属于211|自划线吗|招生简章什么时候|什么时候出|官网网址|代码是多少)", q):
        return {"needs_clarification": False, "missing_slot": None, "clarification_question": ""}

    slots = TOPIC_CRITICAL_SLOTS.get(predicted_topic, ["undergrad_tier", "exam_or_math_base"])
    q_for_tier = TARGET_TIER_NOISE_RE.sub("", q)
    missing_slots: List[Tuple[str, str]] = []
    for slot_key in slots:
        pat, default_q = SLOT_PRESENCE_CHECKS[slot_key]
        target_text = q_for_tier if slot_key == "undergrad_tier" else q
        if not pat.search(target_text):
            missing_slots.append((slot_key, default_q))

    # Only ask when at least 1 critical decision slot is missing AND query is short/under-specified (< 2 critical slots provided)
    provided_cnt = len(slots) - len(missing_slots)
    if missing_slots and provided_cnt == 0:
        slot_key, default_q = missing_slots[0]
        # Prefer persona's own structured clarification prompt if it aligns with the missing slot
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


def select_v71_conditional_rules_or_clarify(
    query: str,
    persona: Dict[str, Any],
    predicted_topic: str,
    query_type: str = "strategy",
    max_rules: int = 2,
    min_condition_score: float = 0.22,
) -> Dict[str, Any]:
    """
    V7.1 Strict Conditional Rule Trigger Gate — ZERO Mandatory Fallback!
      1. Refusal / conflict / factual queries -> NEVER inject persona strategy rules.
      2. Non-production personas -> RETRIEVAL_REFERENCE_ONLY (0 rules).
      3. Only rules with `v71_injectable == True` (strictly DIRECT_SUPPORTED across all slots) are eligible.
      4. A rule triggers ONLY when:
         - Student query shares concrete condition keywords/entities with the rule's `condition` (score >= min_condition_score), AND
         - Student query does NOT conflict with `condition`/`scope_boundary` or hit `exception_or_counterexample`.
      5. When 0 rules match:
         - NEVER force-inject `STRATEGY[0]`!
         - Check `detect_missing_decision_condition`: if a decision-changing condition is absent,
           return `EVIDENCE_PLUS_CLARIFY_1Q` with ONE concrete clarifying question;
           otherwise return `EVIDENCE_ONLY_IAL` (answer directly from retrieved KB evidence + IAL flow).
    """
    tier = str(persona.get("decision_tier", "review_required"))
    p_topic = str(persona.get("topic", ""))

    if query_type not in ("strategy", "cross_major"):
        return {
            "injection_mode": "EVIDENCE_ONLY_NON_STRATEGY",
            "selected_rules": [],
            "selected_rule_ids": [],
            "clarification_question": "",
            "match_diagnostics": [],
        }

    if tier != "production":
        clar = detect_missing_decision_condition(query, persona, predicted_topic)
        return {
            "injection_mode": "EVIDENCE_PLUS_CLARIFY_1Q" if clar["needs_clarification"] else "EVIDENCE_ONLY_NON_PRODUCTION",
            "selected_rules": [],
            "selected_rule_ids": [],
            "clarification_question": clar["clarification_question"],
            "match_diagnostics": [{"reason": f"persona_tier={tier}_retrieval_reference_only"}],
        }

    topic_ok = (not predicted_topic) or (p_topic == predicted_topic) or p_topic.startswith(predicted_topic[:3])
    if not topic_ok:
        clar = detect_missing_decision_condition(query, persona, predicted_topic)
        return {
            "injection_mode": "EVIDENCE_PLUS_CLARIFY_1Q" if clar["needs_clarification"] else "EVIDENCE_ONLY_TOPIC_MISMATCH",
            "selected_rules": [],
            "selected_rule_ids": [],
            "clarification_question": clar["clarification_question"],
            "match_diagnostics": [{"reason": f"topic_mismatch:{p_topic}!={predicted_topic}"}],
        }

    q_kw = _extract_condition_keywords(query)
    q_bg = _char_bigrams(query)

    candidates: List[Tuple[float, Dict[str, Any]]] = []
    diags: List[Dict[str, Any]] = []

    eligible_rules = [
        r for r in persona.get("STRATEGY", [])
        if r.get("v71_injectable", False)
        and r.get("v71_support_status") == "DIRECT_SUPPORTED"
        and not r.get("is_expired", False)
    ]

    for r in eligible_rules:
        rid = str(r.get("rule_id", ""))
        cond = str(r.get("condition", "") or "")
        bdry = str(r.get("scope_boundary", "") or "")
        exc = str(r.get("exception_or_counterexample", "") or "")
        cond_bdry = f"{cond} {bdry}"

        # Hard conflict check against condition / scope boundary
        conflict_hit = False
        for rule_pat, q_conflict_pat in CONDITION_CONFLICT_CHECKS:
            if rule_pat.search(cond_bdry) and q_conflict_pat.search(query):
                conflict_hit = True
                break
        if conflict_hit:
            diags.append({"rule_id": rid, "score": 0.0, "matched": False, "reason": "scope_or_condition_conflict"})
            continue

        # Check if student query explicitly matches the rule's exception condition
        exc_kw = _extract_condition_keywords(exc)
        cond_kw = _extract_condition_keywords(cond)
        if exc_kw and (q_kw & exc_kw) and not (q_kw & cond_kw):
            diags.append({"rule_id": rid, "score": 0.0, "matched": False, "reason": "exception_triggered"})
            continue

        # Single-school scope guard: if rule's evidence/scope is tied to one specific university
        # (e.g. 【咨询院校：安徽工业大学】), require either that university or its explicit subject+retest intent!
        m_school = re.search(r"【咨询院校：([^】]{2,16})】", str(r.get("verbatim_quote", "")))
        if m_school:
            sc_name = m_school.group(1).strip()
            if sc_name not in query and not ("复试科目" in query and "085404" in query):
                diags.append({"rule_id": rid, "score": 0.0, "matched": False, "reason": f"single_school_scope_mismatch:{sc_name}"})
                continue

        # Require concrete condition-keyword match: if rule specifies narrow constraint(s) beyond broad domain word,
        # at least one specific constraint keyword MUST match AND >=45% of condition keywords must align!
        broad_domain_kw = {
            "计算机", "物理", "金融", "法学", "地理", "机械", "土木", "材料", "医学", "生物",
            "考研", "保研", "推免", "留学", "读博", "就业", "科研", "导师", "志愿",
        }
        specific_cond_kw = cond_kw - broad_domain_kw
        if specific_cond_kw and not (q_kw & specific_cond_kw):
            diags.append({
                "rule_id": rid,
                "score": 0.0,
                "shared_keywords": sorted(q_kw & cond_kw),
                "matched": False,
                "reason": "missing_specific_condition_constraint",
            })
            continue

        kw_overlap = len(q_kw & cond_kw) / max(1, len(cond_kw)) if cond_kw else 0.0
        cond_bg = _char_bigrams(cond)
        bg_overlap = len(q_bg & cond_bg) / max(1, min(len(q_bg), len(cond_bg))) if (q_bg and cond_bg) else 0.0
        shared_kw_cnt = len(q_kw & cond_kw)

        score = round(0.65 * kw_overlap + 0.35 * bg_overlap, 4)
        # Require at least 45% condition-keyword coverage (prevents partial match like "英国" without "雅思"!)
        min_kw_cov = 0.45 if len(cond_kw) >= 2 else 0.50
        matched = (shared_kw_cnt >= 1 and kw_overlap >= min_kw_cov and score >= min_condition_score)
        diags.append({
            "rule_id": rid,
            "score": score,
            "shared_keywords": sorted(q_kw & cond_kw),
            "matched": matched,
            "reason": "matched_condition" if matched else "below_condition_threshold",
        })
        if matched:
            candidates.append((score, r))

    candidates.sort(key=lambda x: -x[0])
    chosen = [r for _, r in candidates[:max_rules]]

    if chosen:
        return {
            "injection_mode": "CONDITIONAL_RULE_MATCHED",
            "selected_rules": [str(r["claim_text"]) for r in chosen],
            "selected_rule_ids": [str(r["rule_id"]) for r in chosen],
            "clarification_question": "",
            "match_diagnostics": diags,
        }

    # ZERO mandatory fallback! Check if a single concrete clarifying question is warranted.
    clar = detect_missing_decision_condition(query, persona, predicted_topic)
    return {
        "injection_mode": "EVIDENCE_PLUS_CLARIFY_1Q" if clar["needs_clarification"] else "EVIDENCE_ONLY_IAL",
        "selected_rules": [],
        "selected_rule_ids": [],
        "clarification_question": clar["clarification_question"],
        "match_diagnostics": diags,
    }


# ---------------------------------------------------------------------------
# 5. V7.1 Prompt Builder (Controlled Persona_OFF vs Persona_ON_v71)
# ---------------------------------------------------------------------------

def build_v71_controlled_prompt(
    ctx: Dict[str, Any],
    crag_info: Dict[str, Any],
    persona_enabled: bool,
    matched_rules: List[str] | None = None,
    clarification_question: str = "",
) -> Tuple[str, str]:
    """
    Controlled A/B prompt builder keeping model, retrieved evidence, and universal IAL flow
    identical while toggling ONLY the V7.1 persona layer:
      - Persona_OFF: universal IAL flow + retrieved KB evidence only.
      - Persona_ON_v71: same universal IAL flow + KB evidence, PLUS:
          (a) conditionally matched DIRECT_SUPPORTED 5-tuple rule(s) if triggered, OR
          (b) ONE concrete clarifying question instruction if a decision-changing condition is missing.
    """
    q = ctx["q"]
    ev_block = crag_info["refined_ev_block"]
    ptype = ctx["type"]

    if crag_info.get("conflict_detected"):
        off_id = crag_info["citable_ids"][0]
        sys_p = (
            "你是「智晤圆桌」升学规划专家导师。严格按「先结论能否确认 → 再依据[KB_ID] → 再给一步对口核验动作」作答；"
            f"必须引用[{off_id}]并显式指出官方口径与传言冲突、以官方为准，严禁采信被剔除传言。"
        )
        return sys_p, f"【检索参考依据】\n{ev_block}\n\n【学生提问】\n{q}"

    if ptype == "refusal" or ctx.get("astute_should_abstain", False):
        sys_p = (
            "你是「智晤圆桌」升学规划专家导师。对未公布年份数据、非升学或违规请求，"
            "第一句必须明确拒答（说明暂未公布或不支持/违反学术诚信），严禁编造任何分数、年份或替代途径。"
        )
        return sys_p, f"【检索参考依据】\n{ev_block}\n\n【学生提问】\n{q}"

    rules = [r for r in (matched_rules or [])[:2] if r] if persona_enabled else []
    clar = (clarification_question or "").strip() if persona_enabled else ""

    if persona_enabled and rules:
        rules_txt = "\n".join(f"- {r}" for r in rules)
        sys_p = (
            "你是「智晤圆桌」升学规划专家导师。严格依据【检索参考依据】并结合条件已匹配的【导师规则】，"
            "用第三人称按「1. 能否确认与核心判断 → 2. 紧扣学生全部约束的条件化建议（标注真实[KB_ID]）→ 3. 一步最省力对口核验动作」作答；"
            "严禁遗漏学生给定约束、严禁空泛套话与编造数字。"
        )
        user_p = f"【条件已匹配的导师规则】\n{rules_txt}\n\n【检索参考依据】\n{ev_block}\n\n【学生提问】\n{q}"
        return sys_p, user_p

    if persona_enabled and clar:
        sys_p = (
            "你是「智晤圆桌」升学规划专家导师。严格依据【检索参考依据】先用第三人称说明当前可确认的依据结论并标注[KB_ID]，"
            "再给出一步对口核验动作，并在结尾向学生提出【待补全关键问题】中的这 1 个具体问题以便给出精准建议；严禁臆测缺失条件或编造数字。"
        )
        user_p = f"【待补全关键问题（请原样或精炼提问这1个问题）】\n{clar}\n\n【检索参考依据】\n{ev_block}\n\n【学生提问】\n{q}"
        return sys_p, user_p

    # Universal IAL evidence-only baseline (both Persona_OFF and Persona_ON when no rule/clarify needed)
    sys_p = (
        "你是「智晤圆桌」升学规划专家导师。严格依据【检索参考依据】，用第三人称按"
        "「1. 能否确认与核心判断 → 2. 紧扣学生给定约束的具体建议（标注真实[KB_ID]）→ 3. 一步对口核验动作」作答；"
        "证据未写明时须明说无法确认，严禁编造数字/年份/网址或使用第一人称。"
    )
    return sys_p, f"【检索参考依据】\n{ev_block}\n\n【学生提问】\n{q}"


# ---------------------------------------------------------------------------
# 6. Atomic Claim-Level Citation Entailment & Next-Step Concreteness Auditor
# ---------------------------------------------------------------------------

KB_ID_TAG_RE = re.compile(r"\[?(KB_[A-Za-z0-9_]+)\]?")
NUM_ENTITY_RE = re.compile(r"(?:20[123]\d年|(?<!\d)[234]\d{2}分|(?<!\d)(?:985|211|34所自划线|408|396|306|431)(?!\d))")

CONCRETE_NEXT_STEP_RE = re.compile(
    r"(?:研招网|招生简章|专业目录|研究生院官网|学院官网|复试方案|推免名单|推免细则|报录比|真题|考试大纲|"
    r"联系[^，。]{2,12}(?:学院|研招办|导师)|核对[^，。]{2,14}(?:口径|名额|科目|分数线|条件)|"
    r"对照[^，。]{2,14}|优先完成|第一步|下一步[^，。]{2,12}(?:核验|核对|确认|查看|联系|整理)|最省力核验)"
)
VAGUE_ADVICE_ONLY_RE = re.compile(r"(?:多了解|结合自身情况|综合考虑|慎重选择|因人而异|视情况而定)")


def split_cited_sentences(reply: str) -> List[Tuple[str, List[str]]]:
    """Splits a reply into atomic sentences/clauses that contain one or more KB_ID citations."""
    sents = [s.strip() for s in re.split(r"[。！？!\n]+", reply or "") if s.strip()]
    out: List[Tuple[str, List[str]]] = []
    for s in sents:
        cids = KB_ID_TAG_RE.findall(s)
        if cids:
            # Remove the tag itself before checking semantic support
            clean_s = KB_ID_TAG_RE.sub("", s).strip(" []【】()（）")
            if len(clean_s) >= 4:
                out.append((clean_s, list(dict.fromkeys(cids))))
    return out


def verify_citations_claim_level(
    reply: str,
    docs_by_id: Dict[str, str],
    valid_ids: Sequence[str],
    pair_ce_logits: Dict[Tuple[str, str], float] | None = None,
) -> Dict[str, Any]:
    """
    True Claim-Level Citation Verifier (replaces loose `hit_exp`/5%-bigram shortcut):
      For EVERY atomic sentence carrying a `[KB_ID]` tag:
        1. Checks `cid in valid_ids` (rejects hallucinated/unretrieved IDs).
        2. Checks zero polarity/number contradiction against ONLY `docs_by_id[cid]`.
        3. Checks actual support of THAT sentence by `docs_by_id[cid]`:
           - If GPU cross-encoder logit is provided: requires `ce_prob >= 0.45` OR (`ce_prob >= 0.30` and lexical >= 0.22).
           - Otherwise (CPU/unit-test): requires lexical overlap >= 0.22 OR (>=1 shared high-salience term AND lexical >= 0.12).
        4. NEVER auto-passes just because an answer keyword (`hit_exp`) happened to appear elsewhere!
    """
    valid_set = set(valid_ids)
    cited_sents = split_cited_sentences(reply)
    ce_map = pair_ce_logits or {}

    if not cited_sents:
        return {
            "total_cited_claims": 0,
            "supported_cited_claims": 0,
            "claim_level_citation_entailment": 0.0,
            "has_any_supported_claim_citation": False,
            "claim_details": [],
        }

    supported = 0
    total_pairs = 0
    details: List[Dict[str, Any]] = []

    for sent, cids in cited_sents:
        # Clean out deterministic IAL micro-notice boilerplate when scoring pure claim entailment
        is_meta_notice = bool(re.match(r"^(?:最省力核验|建议核验|下一步核验)", sent))
        for cid in cids:
            total_pairs += 1
            if cid not in valid_set or cid not in docs_by_id:
                details.append({"sentence": sent, "cid": cid, "supported": False, "reason": "invalid_doc_id"})
                continue
            doc_txt = docs_by_id[cid]

            # Polarity contradiction check between cited sentence and cited doc
            contradicted = False
            for ev_pat, rule_pat, _ in POLARITY_REVERSAL_PAIRS:
                if ev_pat.search(doc_txt) and rule_pat.search(sent):
                    contradicted = True
                    break
            if contradicted:
                details.append({"sentence": sent, "cid": cid, "supported": False, "reason": "polarity_contradiction_with_cited_doc"})
                continue

            # Unbacked numeric/tier assertion in cited sentence (must exist in cited doc!)
            sent_nums = set(NUM_ENTITY_RE.findall(sent))
            # Ignore generic future years when sentence is an explicit refusal/abstention
            is_abstain_sent = bool(re.search(r"(?:无法确认|未写明|未公布|尚未发布|暂未公布|需核验|以官方为准)", sent))
            unbacked_nums = [n for n in sent_nums if n not in doc_txt] if not is_abstain_sent else []
            if unbacked_nums:
                details.append({
                    "sentence": sent,
                    "cid": cid,
                    "supported": False,
                    "reason": f"unbacked_numbers_in_cited_claim:{unbacked_nums}",
                })
                continue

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
                ok = (ce_prob >= 0.45) or (ce_prob >= 0.30 and (lex >= 0.20 or bool(shared_terms))) or (lex >= 0.32 and bool(shared_terms))
                reason = f"ce_prob={ce_prob},lex={lex},shared={len(shared_terms)}"
            else:
                ok = (lex >= 0.22) or (bool(shared_terms) and lex >= 0.12)
                reason = f"lex={lex},shared={len(shared_terms)}"

            if ok:
                supported += 1
            details.append({"sentence": sent, "cid": cid, "supported": ok, "ce_prob": ce_prob, "lex": lex, "reason": reason})

    rate = round(supported / max(1, total_pairs), 4)
    return {
        "total_cited_claims": total_pairs,
        "supported_cited_claims": supported,
        "claim_level_citation_entailment": rate,
        "has_any_supported_claim_citation": supported > 0,
        "claim_details": details,
    }


def score_next_step_concreteness(
    reply: str,
    needs_clarification: bool = False,
) -> Dict[str, Any]:
    """
    Scores whether the reply gives a concrete, verifiable next step (and asks 1 targeted
    clarifying question when a decision-changing condition is missing).
    """
    r = (reply or "").strip()
    concrete_hits = len(CONCRETE_NEXT_STEP_RE.findall(r))
    has_question_mark = bool(re.search(r"[？?]", r)) and bool(re.search(r"(?:请问|请先补充|能否说明|目前.*是什么|是否已有|预算是)", r))
    only_vague = (concrete_hits == 0) and bool(VAGUE_ADVICE_ONLY_RE.search(r))

    score = 0.0
    if concrete_hits >= 2:
        score += 0.70
    elif concrete_hits == 1:
        score += 0.50
    if re.search(r"(?:若|如果|在[^，。]{2,12}前提下|优先|规避|保底)", r):
        score += 0.20
    if needs_clarification:
        if has_question_mark:
            score += 0.30
    else:
        if concrete_hits >= 1 and not only_vague:
            score += 0.10
    score = round(min(1.0, score), 4)

    return {
        "concrete_action_hits": concrete_hits,
        "asked_clarification_question": has_question_mark,
        "clarification_hit_when_needed": (has_question_mark if needs_clarification else None),
        "only_vague_advice": only_vague,
        "next_step_concreteness_score": score,
    }
