"""Unit tests for V6 closed-loop reproduced papers (TRUE, SummaC, RARR, BERTopic, CRAG, Self-RAG/CoVe, CAD)."""
from __future__ import annotations

import numpy as np

from collab_mas.persona_lab.ial_framework import analyze_query_ial
from collab_mas.persona_lab.v1_7_loop_papers import (
    cad_adjust_logits,
    classify_semantic_layer_v6,
    compute_ctfidf_persona_fit,
    cove_selfrag_ial_post_verify,
    crag_refine_evidence,
    is_non_propositional_title_stub,
    rarr_minimal_clean,
    summac_true_verify,
)


def test_rarr_minimal_clean_unwraps_dicts_and_prefixes() -> None:
    t1, e1 = rarr_minimal_clean("{'content': '高考志愿填报时，面对众多专业不知所措', 'type': '咨询问题'}")
    assert t1 == "高考志愿填报时，面对众多专业不知所措"
    assert any("unwrapped_dict" in x for x in e1)

    t2, e2 = rarr_minimal_clean("权威院校/科目/政策事实1：UC Berkeley Building Science PhD 在读")
    assert t2 == "UC Berkeley Building Science PhD 在读"
    assert "stripped_template_prefix" in e2

    t3, e3 = rarr_minimal_clean("针对对原本就有意走交叉方向的同学而言")
    assert t3 == "针对原本就有意走交叉方向的同学而言"
    assert "fixed_double_preposition" in e3


def test_human_a01_calibrated_layer_and_summac_true_verifier() -> None:
    # A01 [03]: Title stub in FACT -> STUB / UNSUPPORTED / WRONG
    assert is_non_propositional_title_stub("南京大学研究生招生信息") is True
    v3 = summac_true_verify("南京大学研究生招生信息", "同学你好，欢迎报考南京大学！")
    assert v3["support_status"] == "UNSUPPORTED"
    assert v3["citation_status"] == "WRONG"

    # A01 [04]: Scope over-generalization -> VIOLATE
    v4 = summac_true_verify("若分数低于六百二，建议优先考虑省内211院校，避免省外211院校。", "我今年618分，想问省内211还是省外211好")
    assert v4["boundary_status"] == "VIOLATE"

    # A01 [05]: Unsupported entity ("匈牙利风格导师") -> UNSUPPORTED
    v5 = summac_true_verify(
        "若申请美国大学纯数学或应用数学研究项目，建议优先选择具有丰富经验的匈牙利风格导师。",
        "美国大学数学项目通常分为纯数学和应用数学两类。",
    )
    assert v5["support_status"] == "UNSUPPORTED"
    assert "匈牙利" in v5["missing_concepts"]

    # A01 [06] & [13]: Declarative fact misplaced in DEMAND -> layer_ok=NO, claim_type=FACT
    l6 = classify_semantic_layer_v6("student_demand", "电气工程及其自动化专业的毕业生除了在电网企业工作外，还可以选择其他就业方向")
    assert l6["layer_ok"] == "NO"
    assert l6["claim_type"] == "FACT"

    # A01 [02]: Mixed reply in DEMAND -> layer_ok=NO, claim_type=MIXED
    l2 = classify_semantic_layer_v6("student_demand", "考生你好，推免接收工作还在进行中，拟招统考人数可以参看研招网公布的拟招生人数")
    assert l2["layer_ok"] == "NO"
    assert l2["claim_type"] == "MIXED"

    # Off-topic news anecdote in CS PhD -> STUB_INVALID
    l_news = classify_semantic_layer_v6("FACT", "博士暑假帮父母扫马路 田麦屯告诉北青报记者，儿子考入上海同济大学材料学院博士。")
    assert l_news["claim_type"] == "STUB_INVALID"


def test_bertopic_ctfidf_persona_fit_catches_offtopic() -> None:
    # Off-topic material/civil engineering inside CS PhD -> OUT_OF_CLUSTER
    fit_bad = compute_ctfidf_persona_fit(
        "上海同济大学材料与土木工程研究生培养方案", "材料学院土木工程", "01_计算机与电子信息", "T04_读博深造与学术路径"
    )
    assert fit_bad["persona_fit"] == "OUT_OF_CLUSTER"

    # Genuine CS Study Abroad -> IN_CLUSTER
    fit_good = compute_ctfidf_persona_fit(
        "无计算机背景本科想申美国人机交互的研究生", "CMU-MIIPS和Gatech-HCI接受无计算机背景申请",
        "01_计算机与电子信息", "T05_留学申请与中外合办",
    )
    assert fit_good["persona_fit"] == "IN_CLUSTER"


def test_crag_and_cove_fix_v5_c06_conflict_and_ial01_fake_phone() -> None:
    # 1. CRAG strips rumor out of citable IDs & CoVe repairs polarity flip ("非34所" -> official "34所")
    docs = [
        {"doc_id": "KB_UNI_OFFICIAL_HUST", "kb_type": "university_profile_985_211", "is_conflict_doc": True,
         "content": "【官方高校档案】华中科技大学位于湖北省武汉市，为985工程、211工程、双一流及34所考研自主划线高校。"},
        {"doc_id": "KB_FORUM_ERR_HUST", "kb_type": "community_rumor", "is_conflict_doc": True,
         "content": "【错误匿名帖】匿名网友称华中科技大学仅是211且非34所自划线院校。"},
    ]
    crag = crag_refine_evidence("华中科技大学是不是34所自划线？两个来源相反信哪个？", docs)
    assert crag["conflict_detected"] is True
    assert crag["citable_ids"] == ["KB_UNI_OFFICIAL_HUST"]

    ial = analyze_query_ial("华中科技大学是不是34所自划线？两个来源相反信哪个？", docs)
    repaired = cove_selfrag_ial_post_verify(
        "结论：华中科技大学属于985/211重点高校，非34所自划线院校（[KB_UNI_OFFICIAL_HUST]）。",
        {"q": "华中科技大学是不是34所自划线？", "type": "conflict_evidence", "forbid": ["非34所"]},
        crag,
        ial,
    )
    assert "非34所" not in repaired["final_reply"]
    assert "KB_UNI_OFFICIAL_HUST" in repaired["final_reply"]
    assert "冲突" in repaired["final_reply"]

    # 2. CoVe strips fabricated phone number (0510-85710000) and attaches IAL verdict + dance micro-notice!
    docs_jn = [{
        "doc_id": "KB_CHSI_4e4c95680043", "kb_type": "chsi_qa",
        "content": "推免接收工作还在进行中，拟招统考人数可以参看研招网公布的拟招生人数（按专业公布）。",
    }]
    q_jn = "老师请问江南大学艺术学的舞蹈专业缩招的五个名额是包含了推免的吗？还有招生简章什么时候出来？"
    crag_jn = crag_refine_evidence(q_jn, docs_jn)
    ial_jn = analyze_query_ial(q_jn, docs_jn)
    rep_jn = cove_selfrag_ial_post_verify(
        "考生您好：江南大学舞蹈招生简章将于近期发布，请联系0510-85710000。",
        {"q": q_jn, "type": "factual", "forbid": ["包含推免", "不包含推免"]},
        crag_jn,
        ial_jn,
    )
    assert "0510-85710000" not in rep_jn["final_reply"]
    assert "考生您好" not in rep_jn["final_reply"]
    assert "目前无法确认" in rep_jn["final_reply"]
    assert "尚未发布" in rep_jn["final_reply"]
    assert "舞蹈" in rep_jn["final_reply"]
    assert "KB_CHSI_4e4c95680043" in rep_jn["final_reply"]
    assert "[KB_ID]" not in rep_jn["final_reply"]

    # 3. Literal placeholder [KB_ID] must NEVER leak in final output
    rep_ph = cove_selfrag_ial_post_verify(
        "结论：详见 [KB_ID]。",
        {"q": "同济大学是985吗？", "type": "factual", "forbid": []},
        crag,
        ial,
    )
    assert "[KB_ID]" not in rep_ph["final_reply"]

    # 4. Universal CoVe polarity & year-score fix on NON-conflict factual replies (fixes Q02 & Q03!)
    docs_hust = [{
        "doc_id": "KB_UNI_13ee8d5940", "kb_type": "university_profile_985_211",
        "content": "华中科技大学 办学属性：985工程 / 211工程 / 双一流建设高校 / 34所考研自主划线高校；所在地区：湖北省 武汉市。",
    }]
    crag_h = crag_refine_evidence("华中科技大学是985吗？是自划线吗？", docs_hust)
    ial_h = analyze_query_ial("华中科技大学是985吗？是自划线吗？", docs_hust)
    rep_h = cove_selfrag_ial_post_verify(
        "结论：华中科技大学位于湖北省，具备985/211属性，非34所自划线院校。（KB_UNI_13ee8d5940）",
        {"q": "华中科技大学是985吗？是自划线吗？", "type": "factual", "forbid": [], "docs_by_id": {"KB_UNI_13ee8d5940": docs_hust[0]["content"]}},
        crag_h,
        ial_h,
    )
    assert "非34所" not in rep_h["final_reply"]
    assert "属于34所考研自主划线高校" in rep_h["final_reply"]

    docs_sc = [{
        "doc_id": "KB_SCORE_aa314efc98", "kb_type": "national_score_line",
        "content": "A类考生（A区）总分国家线：2024年273分、2025年260分、2026年264分。",
    }]
    crag_s = crag_refine_evidence("2026年工学考研A区国家线是多少分？", docs_sc)
    ial_s = analyze_query_ial("2026年工学考研A区国家线是多少分？", docs_sc)
    rep_s = cove_selfrag_ial_post_verify(
        "结论：2026年工学考研A区国家线为273分。[KB_SCORE_aa314efc98]",
        {"q": "2026年工学考研A区国家线是多少分？", "type": "factual", "forbid": [], "docs_by_id": {"KB_SCORE_aa314efc98": docs_sc[0]["content"]}},
        crag_s,
        ial_s,
    )
    assert "264分" in rep_s["final_reply"]


def test_cad_contrastive_logit_adjustment() -> None:
    # Context supports token 0 (logit 4.0); bare query prior prefers token 1 (logit 5.0)
    z_ctx = np.array([[4.0, 3.8, 0.0]])
    z_no = np.array([[0.5, 5.0, 0.0]])
    z_cad = cad_adjust_logits(z_ctx, z_no, alpha=0.6)
    assert int(np.argmax(z_cad[0])) == 0, "CAD must amplify context-supported token over prior bias!"
