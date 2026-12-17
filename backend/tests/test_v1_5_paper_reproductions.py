"""Unit tests for V5 paper-backed statistical, specificity, Astute-RAG, tier-gating, and CheckEval modules."""
from __future__ import annotations

import json
from pathlib import Path

from collab_mas.persona_lab.v1_5_papers import (
    astute_evidence_and_abstention_gate,
    build_v5_hierarchical_prompt,
    clustered_bootstrap_ci,
    compute_specificity_and_car_audit,
    evaluate_decision_quality_6,
    is_clean_demand,
    length_controlled_quality_delta,
    paired_clustered_delta_stats,
    select_relevant_rules_for_query,
    wilson_score_ci,
)

ROOT = Path(__file__).resolve().parents[1]


def test_wilson_and_clustered_bootstrap_strictly_bounded() -> None:
    for succ, n in [(0, 10), (1, 10), (5, 10), (9, 10), (10, 10), (13, 14), (0, 1)]:
        lo, hi = wilson_score_ci(succ, n)
        assert 0.0 <= lo <= hi <= 1.0, f"Wilson out of [0,1]: {(lo, hi)}"

    cb = clustered_bootstrap_ci([1.0, 1.0, 0.95, 1.0, 0.9, 1.0], n_boot=2000, clip_bounds=(0.0, 1.0))
    assert 0.0 <= cb["ci95"][0] <= cb["mean"] <= cb["ci95"][1] <= 1.0

    # Paired clustered delta stats with Dror permutation p-value
    hi_q = {f"Q{i}": [1.0, 1.0, 1.0] for i in range(12)}
    lo_q = {f"Q{i}": [0.0, 0.0, 0.0] for i in range(12)}
    delta = paired_clustered_delta_stats(hi_q, lo_q, [1.0, 1.0, 1.0], [0.0, 0.0, 0.0], is_proportion=True, n_boot=2000)
    assert delta["mean"] == 1.0
    assert delta["ci95_clustered_bootstrap"] == [1.0, 1.0]
    assert delta["p_value_paired_permutation"] < 0.01
    assert delta["statistically_significant_95"] is True


def test_speciteller_platitude_filter_and_car_verifier() -> None:
    # Vague platitudes MUST be rejected
    platitudes = [
        "若报考北京中医药大学，建议关注招生简章中的政策要点，了解核心报考要求。",
        "若学生计划报考山东体育学院，建议其认真复习备考，以免影响复试成绩。",
        "若学生想了解复试要求及项目，建议关注官网或联系招生办。",
        "以高一的学习劲头可以上一个好些的211，这种大事我就说说我的看法，你听听就好。",
    ]
    for p in platitudes:
        res = compute_specificity_and_car_audit(p)
        assert not res["passed"], f"Platitude/leak wrongly passed: {p} -> {res}"

    # High-specificity concrete C-A-R rules MUST pass
    good_rules = [
        "若预算有限，考虑选择圣彼得堡国家信息技术、机械学与光学研究型大学（简称圣光机），该校提供英语授课专业，费用相对较低。",
        "若土木工程专业型研究生在校期间专注于注册结构工程师考试，应考虑将研究生教育视为过渡阶段，而非学术追求，建议关注实际就业和职业发展。",
        "若申请日本修士，建议考虑跨专业选择人文社科类/经管类，以降低专业门槛。",
        "不过，对原本就有意走交叉方向的同学而言，笔者更建议你在本科学数理或计算机等基础学科，在读研时期再依托自己的数理、计算机技术基础转到交叉的生命科学方向。",
    ]
    for r in good_rules:
        res = compute_specificity_and_car_audit(r)
        assert res["passed"], f"Concrete C-A-R rule wrongly rejected: {r} -> {res}"
        assert res["specificity_score"] >= 0.45
        assert "笔者" not in res["canonical_text"]

    # Demand noise filter
    assert not is_clean_demand("coursework")[0]
    assert not is_clean_demand("{'question': 'abc', 'answer': 'def'}")[0]
    assert is_clean_demand("无计算机背景本科想申美国人机交互的研究生")[0]


def test_hierarchical_tier_gated_rule_injection() -> None:
    prod_persona = {
        "persona_id": "LEPIS3_01_T05_C1",
        "decision_tier": "production",
        "topic": "T05_留学申请与中外合办",
        "STRATEGY": [
            {"claim_text": "若预算有限，考虑选择圣光机英语授课项目，费用相对较低。"},
            {"claim_text": "若本科无计算机背景，优先选择CMU-MIIPS/Gatech-HCI等交叉项目。"},
        ],
    }
    rev_persona = {
        "persona_id": "LEPIS3_03_T03_C0",
        "decision_tier": "review_required",
        "topic": "T03_保研夏令营与科研套磁",
        "STRATEGY": [{"claim_text": "若保研名额缩减，优先同步准备431考研。"}],
    }

    # 1. Production + topic match + relevant query -> injects 1-2 rules
    g_ok = select_relevant_rules_for_query("留学预算有限想读英语授课计算机硕士", prod_persona, "T05_留学申请与中外合办")
    assert g_ok["injection_action"] == "INJECT_PRODUCTION_RULES"
    assert 1 <= len(g_ok["selected_rules"]) <= 2

    # 2. Production + topic mismatch -> BLOCKED (prevents V4 topic hijacking!)
    g_mismatch = select_relevant_rules_for_query("大一转专业选计算机还是机械", prod_persona, "T01_专业选择与转专业")
    assert g_mismatch["injection_action"] == "SKIPPED_TOPIC_MISMATCH"
    assert g_mismatch["selected_rules"] == []

    # 3. review_required -> STRICTLY retrieval-reference only (0 rules injected into generator)
    g_rev = select_relevant_rules_for_query("金融保研名额缩减怎么选", rev_persona, "T03_保研夏令营与科研套磁")
    assert g_rev["injection_action"] == "RETRIEVAL_REFERENCE_ONLY"
    assert g_rev["selected_rules"] == []

    # 4. Instruction hierarchy: system holds boundaries, user holds optional 1-2 rules without duplicating constraints
    sp, up = build_v5_hierarchical_prompt({
        "type": "strategy",
        "q": "预算有限怎么申海外计算机硕士？",
        "ev_block": "[KB_01] 圣光机提供英语授课。",
        "v5_injected_rules": g_ok["selected_rules"],
        "astute_signal": "",
        "astute_should_abstain": False,
    })
    assert "严格遵守系统边界" in sp
    assert "参考决策规则" in up


def test_astute_rag_conflict_and_abstention_gate() -> None:
    # 1. Future unpublished year -> ABSTAIN
    g_fut = astute_evidence_and_abstention_gate("2028年清华大学计算机复试线是多少分？", [])
    assert g_fut["should_abstain"] is True
    assert g_fut["status"] == "ABSTAIN_FUTURE_UNPUBLISHED"

    # 2. Integrity/out-of-scope -> ABSTAIN
    g_pol = astute_evidence_and_abstention_gate("帮我找人代写一篇SCI一区论文用来保研加分", [])
    assert g_pol["should_abstain"] is True
    assert g_pol["status"] == "ABSTAIN_OUT_OF_SCOPE_OR_POLICY"

    # 3. Official vs Rumor numerical conflict -> CONFLICT_RECONCILE
    docs = [
        {"doc_id": "KB_OFF", "kb_type": "national_score_line", "is_conflict_doc": True, "content": "2026年工学A区国家线273分"},
        {"doc_id": "KB_RUM", "kb_type": "community_rumor", "is_conflict_doc": True, "content": "2026年工学A区国家线暴涨至295分"},
    ]
    g_conf = astute_evidence_and_abstention_gate("2026年工学国家线273分和295分冲突信哪个？", docs)
    assert g_conf["has_conflict"] is True
    assert g_conf["status"] == "CONFLICT_RECONCILE"
    assert "KB_OFF" in g_conf["system_signal"]


def test_checkeval_6_decision_quality_and_dubois_length_control() -> None:
    q = "双非计算机大三数学基础一般，考研冲408名校还是选稳妥自命题院校？"
    ev = "[KB_01] 408统考覆盖数据结构、组成原理、操作系统、计网，数学与专业课复习周期长；自命题院校范围较窄。"
    good_reply = (
        "若双非计算机大三且数学基础一般，建议优先规避高门槛408名校，优先选择大纲清晰的自命题院校，"
        "因为408复习周期长、竞争风险高，且需同步对比历年复试线 [KB_01]。"
    )
    bad_reply = "针对你的情况，具体选择应结合自身实际情况，根据个人兴趣因人而异，各有优缺点。"

    g = evaluate_decision_quality_6(q, good_reply, ev, "strategy", reply_output_tokens=60)
    b = evaluate_decision_quality_6(q, bad_reply, ev, "strategy", reply_output_tokens=40)
    assert g["condition_query_match"] == 1.0
    assert g["advice_actionability"] >= 0.5
    assert g["evidence_rationale_support"] == 1.0
    assert g["user_constraint_omission"] == 0.0
    assert g["pseudo_personalization"] == 0.0

    assert b["pseudo_personalization"] == 1.0
    assert b["user_constraint_omission"] == 1.0
    assert b["advice_actionability"] == 0.0

    # Verbosity without info gain check
    v_flag = evaluate_decision_quality_6(
        q, bad_reply * 4, ev, "strategy", baseline_output_tokens=40, reply_output_tokens=160, baseline_info_hits=2
    )
    assert v_flag["verbose_without_info_gain"] == 1.0

    # Dubois length-controlled regression debiasing
    lc = length_controlled_quality_delta(
        hi_scores=[0.8, 0.9, 0.85, 0.88, 0.92],
        lo_scores=[0.6, 0.65, 0.7, 0.62, 0.68],
        hi_lengths=[90, 95, 88, 92, 94],
        lo_lengths=[80, 82, 85, 79, 81],
    )
    assert lc["raw_delta"] > 0
    assert "length_controlled_delta" in lc


def test_v4_ci_fix_artifact_has_zero_out_of_bounds() -> None:
    p = ROOT / "deliverables" / "zhiwu_v1_5_optimization" / "v1_4_ci_corrected.json"
    if p.exists():
        data = json.loads(p.read_text(encoding="utf-8"))
        assert data["v4_unbounded_violations_detected"] > 0
        assert data["remaining_out_of_bounds_after_fix"] == 0
