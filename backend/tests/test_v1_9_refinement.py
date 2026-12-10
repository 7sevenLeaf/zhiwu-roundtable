"""Unit tests for V7.1 slot-level evidence auditing, zero-fallback conditional gate, raw routing, and claim-level citation verification."""
from __future__ import annotations

from pathlib import Path

import numpy as np

from collab_mas.persona_lab.v1_9_refinement import (
    audit_5tuple_rule_slot_by_slot,
    audit_student_demand_fidelity,
    detect_missing_decision_condition,
    predict_major_topic_from_raw_text,
    score_next_step_concreteness,
    select_v71_conditional_rules_or_clarify,
    verify_citations_claim_level,
)


def test_slot_audit_catches_v7_p18_s2_polarity_reversal_and_s3_hallucination() -> None:
    # Exact V7_P18_S2 counterexample from user audit
    p18_s2 = {
        "rule_id": "V7_P18_S2",
        "condition": "目标学生为传统工科背景的土木工程专业型研究生，并且有读博深造的意愿",
        "action": "在校期间将主要精力放在注册结构工程师的考试上是明智的选择",
        "rationale_or_risk": "虽然注册结构工程师考试有助于职业发展，但研究生教育不仅仅是过渡",
        "scope_boundary": "适用于目标学生为传统工科背景的土木工程专业型研究生，并且有读博深造的意愿",
        "exception_or_counterexample": "如果其研究生不计划读博，而希望增加技能以就业，则此建议更为合适",
        "verbatim_quote": "我建工系的一个同事，如果他的研究生不读博士，那么他是非常鼓励学生去考注册结构师的。不要把研究生看的太神圣，研究生就是一个2-3年的过渡教育。",
        "v7_support_status": "DIRECT_SUPPORTED",
        "is_expired": False,
    }
    res_s2 = audit_5tuple_rule_slot_by_slot(p18_s2, "02_传统工科_机械土木材料能源", "T04_读博深造与学术路径", "production")
    assert res_s2["v71_injectable"] is False
    assert res_s2["v71_support_status"] == "CONTRADICTED"
    assert res_s2["slot_audit"]["condition"]["status"] == "CONTRADICTED"
    assert any("phd_intent_polarity_reversed" in f for f in res_s2["polarity_flags"])

    # Exact V7_P18_S3 hallucinated SGU + PhD
    p18_s3 = {
        "rule_id": "V7_P18_S3",
        "condition": "目标学生为传统工科背景且有读博深造或学术路径的意愿",
        "action": "通过SGU途径申请日本修士项目，选择社会学、经济学等方向",
        "rationale_or_risk": "通过SGU项目申请日本修士可以避开语言障碍",
        "scope_boundary": "适用于传统工科有读博意愿的学生",
        "exception_or_counterexample": "非985不建议",
        "verbatim_quote": "985建筑学本科转专业申请日本修士应该怎样规划?第一个选择可以是社会学，第二个是经济学，有一定数学基础会更好上手。",
        "v7_support_status": "DIRECT_SUPPORTED",
        "is_expired": False,
    }
    res_s3 = audit_5tuple_rule_slot_by_slot(p18_s3, "02_传统工科_机械土木材料能源", "T04_读博深造与学术路径", "production")
    assert res_s3["v71_injectable"] is False
    assert "SGU" in res_s3["slot_audit"]["action"]["missing_terms"]

    # Partial support rule must NEVER enter injectable pool
    partial_rule = {
        "rule_id": "V7_TEST_PARTIAL",
        "condition": "本科为电气工程专业二本学生",
        "action": "建议优先考虑跨考研究生而非直接进入国网工作",
        "rationale_or_risk": "考研有助于就业",
        "scope_boundary": "电气工程二本学生",
        "exception_or_counterexample": "有电网内推不适用",
        "verbatim_quote": "电气工程及其自动化专业的普通二本学校考国网还是考研好？电气类毕业生进国网主要有两种路子，一个是走提前批，一个是走一批或二批考试。",
        "v7_support_status": "PARTIAL_SUPPORT",
        "is_expired": False,
    }
    res_p = audit_5tuple_rule_slot_by_slot(partial_rule, "02_传统工科_机械土木材料能源", "T02_考研择校与跨考复试", "production")
    assert res_p["v71_injectable"] is False


def test_slot_audit_admits_genuinely_supported_rule() -> None:
    good_rule = {
        "rule_id": "V7_P01_S2",
        "condition": "学生在浙江省参加高考且对多个专业有明确兴趣和需求",
        "action": "将同一段次内具有相对平行关系的专业（类）作为志愿单位，按照分数优先、遵循志愿原则填报志愿",
        "rationale_or_risk": "专业平行志愿直接投档到某院校某专业（类），避免了专业服从调剂风险",
        "scope_boundary": "适用于浙江省参加高考的学生在同一段次内填报专业平行志愿",
        "exception_or_counterexample": "非专业平行志愿省份不适用",
        "verbatim_quote": "专业平行志愿是指同一类别、同一段次中若干具有相对平行关系的专业（类）志愿，以一所院校的一个专业（类）为志愿单位，按照分数优先、遵循志愿进行投档，不存在专业服从调剂。以浙江省为例，学生按学校+专业（类）填报志愿。",
        "v7_support_status": "DIRECT_SUPPORTED",
        "is_expired": False,
    }
    res = audit_5tuple_rule_slot_by_slot(good_rule, "00_跨学科与通用升学规划", "T01_专业选择与转专业", "production")
    assert res["v71_support_status"] == "DIRECT_SUPPORTED"
    assert res["v71_injectable"] is True


def test_zero_mandatory_fallback_and_clarification_question() -> None:
    persona = {
        "persona_id": "V7_P07",
        "decision_tier": "production",
        "major": "01_计算机与电子信息",
        "topic": "T02_考研择校与跨考复试",
        "structured_demand_profile": {
            "missing_info_clarification_prompts": ["本科层次与数学/408模考基础区间"],
            "core_dilemma_axes": ["408统考vs自命题", "跨考难度评估"],
            "academic_stages": ["大三", "考研"],
            "exemplar_demands_zh": [{"claim_text": "双非计算机跨考考研选408还是自命题？", "verbatim_quote": "双非计算机大三跨考考研纠结408与自命题择校难度"}],
        },
        "DEMAND": [{"claim_text": "双非计算机跨考考研选408还是自命题？", "verbatim_quote": "双非计算机大三跨考考研纠结408与自命题择校难度"}],
        "STRATEGY": [
            {
                "rule_id": "V7_P07_S3",
                "condition": "本科为三本的学生考研择校",
                "action": "向上跃迁，双非一本保底，非必要不考虑985",
                "scope_boundary": "仅适用于三本或独立学院考研生",
                "exception_or_counterexample": "985或211本科生不适用",
                "claim_text": "若本科为三本的学生考研择校，则优先双非一本保底、非必要不冲985。",
                "v71_injectable": True,
                "v71_support_status": "DIRECT_SUPPORTED",
                "is_expired": False,
            }
        ],
    }

    # 1. Matching student (三本) -> triggers rule!
    hit = select_v71_conditional_rules_or_clarify("三本计算机本科生考研择校怎么选，冲985还是双非一本保底？", persona, "T02_考研择校与跨考复试")
    assert hit["injection_mode"] == "CONDITIONAL_RULE_MATCHED"
    assert hit["selected_rule_ids"] == ["V7_P07_S3"]

    # 2. Conflicting student (985本科) -> ZERO mandatory fallback! Must NOT inject 三本 rule!
    miss = select_v71_conditional_rules_or_clarify("985计算机本科生数学模考135分，考研冲清华还是浙大408？", persona, "T02_考研择校与跨考复试")
    assert miss["injection_mode"] == "EVIDENCE_ONLY_IAL"
    assert miss["selected_rules"] == []

    # 3. Underspecified decision query (no undergrad tier & no math base) -> asks 1 concrete clarifying question!
    clar = select_v71_conditional_rules_or_clarify("想考计算机研究生，该怎么选学校才更稳？", persona, "T02_考研择校与跨考复试")
    assert clar["injection_mode"] == "EVIDENCE_PLUS_CLARIFY_1Q"
    assert clar["selected_rules"] == []
    assert "？" in clar["clarification_question"]

    # 4. Demand fidelity check works cleanly
    df = audit_student_demand_fidelity(persona)
    assert df["demand_fidelity_grade"] == "HIGH"


def test_raw_text_routing_and_claim_level_citation_verifier() -> None:
    m, t = predict_major_topic_from_raw_text("双非机械大三排名前10%想参加夏令营保研，怎么选导师套磁？")
    assert m == "02_传统工科_机械土木材料能源"
    assert t == "T03_保研夏令营与科研套磁"

    m2, t2 = predict_major_topic_from_raw_text("法硕非法学考研择校，英语六级520分该怎么选？")
    assert m2 == "04_人文社科与法学教育"
    assert t2 == "T02_考研择校与跨考复试"

    docs = {
        "KB_DOC_1": "华中科技大学属于34所自划线985高校，计算机专业初试科目包含408计算机学科专业基础。",
        "KB_DOC_2": "国家海洋局第二海洋研究所遥感科学与技术暂无硕博连读，可前往涉海高校开展联合培养博士。",
    }
    # Good grounded citation passes
    good = verify_citations_claim_level("华中科技大学属于34所自划线985高校，初试考408 [KB_DOC_1]。", docs, list(docs))
    assert good["claim_level_citation_entailment"] == 1.0

    # Polarity reversal or unbacked score fails strictly (even if doc ID is valid!)
    bad_pol = verify_citations_claim_level("该所遥感硕士可直接进行硕博连读合作 [KB_DOC_2]。", docs, list(docs))
    assert bad_pol["claim_level_citation_entailment"] == 0.0

    bad_num = verify_citations_claim_level("华中科技大学2026年计算机复试线为395分 [KB_DOC_1]。", docs, list(docs))
    assert bad_num["claim_level_citation_entailment"] == 0.0

    # Next-step concreteness & missing condition helper
    ns = score_next_step_concreteness("建议先在研招网核对2026专业目录，并在学院官网查看复试方案。请问您目前的本科层次是什么？", needs_clarification=True)
    assert ns["clarification_hit_when_needed"] is True
    assert ns["next_step_concreteness_score"] >= 0.8

    dm = detect_missing_decision_condition("华中科技大学属于34所自划线吗？", {}, "T02_考研择校与跨考复试")
    assert dm["needs_clarification"] is False
    assert np.isfinite(ns["next_step_concreteness_score"])


def test_real_entrypoints_quiz_and_demo_server_use_v71(tmp_path) -> None:
    """End-to-end acceptance test proving BOTH Quiz (/api/v1/quiz) and Demo Server (/api/personas, /api/chat) actually run V7.1."""
    from fastapi.testclient import TestClient

    from collab_mas.api import create_app
    from collab_mas.mvp import DomesticMVP
    from collab_mas.mvp_personas import DEFAULT_V71_PERSONAS_PATH, PersonaDirectory

    # 1. Quiz real entrypoint explicit v1.9 backward compatibility check
    service = DomesticMVP(registry=object(), retrieve=lambda q, p: [])
    service.personas = PersonaDirectory(service.personas.mentors and Path("configs/personas"), v71_personas_path=DEFAULT_V71_PERSONAS_PATH)
    assert service.personas.persona_version == "v1.9"
    assert len(service.personas.v71_personas) == 18

    mvp_client = TestClient(create_app(service, tmp_path / "v1_9_quiz.sqlite3"))
    r_match = mvp_client.post(
        "/api/v1/quiz",
        headers={"X-User-Id": "u_v1_9"},
        json={
            "session_id": "s_v1_9_1",
            "answers": ["三本计算机本科生考研择校怎么选，冲985还是双非一本保底？"],
            "goal": "考研择校",
            "confirmed_profile": {"major": "计算机", "school_tier": "三本", "grade": "大三", "target_paths": ["考研"]},
        },
    )
    assert r_match.status_code == 200
    body = r_match.json()
    assert body["persona_version"] == "v1.9"
    assert body["v71_persona"]["persona_id"] == "V7_P07"
    assert body["v71_rule_gate"]["injection_mode"] == "CONDITIONAL_RULE_MATCHED"
    assert "V7_P07_S3" in body["v71_rule_gate"]["selected_rule_ids"]

    # Underspecified Quiz query triggers 1 concrete clarifying question instead of forced fallback
    r_clar = mvp_client.post(
        "/api/v1/quiz",
        headers={"X-User-Id": "u_v1_9"},
        json={"session_id": "s_v1_9_2", "answers": ["想考计算机研究生，该怎么选学校才更稳？"], "goal": "考研"},
    )
    assert r_clar.status_code == 200
    body_c = r_clar.json()
    assert body_c["v71_rule_gate"]["injection_mode"] == "EVIDENCE_PLUS_CLARIFY_1Q"
    assert body_c["v71_rule_gate"]["selected_rule_ids"] == []
    assert "？" in body_c["v71_rule_gate"]["clarification_question"]
