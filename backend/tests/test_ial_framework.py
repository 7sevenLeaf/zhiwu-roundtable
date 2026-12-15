"""Unit tests for the public IAL (Identify -> Adjudicate -> Least-Effort Action) framework."""
from __future__ import annotations

from collab_mas.persona_lab.ial_framework import (
    EpistemicState,
    analyze_query_ial,
    build_ial_compact_prompt,
    evaluate_ial_compliance,
)


def test_screenshot_exact_case_jiangnan_dance_two_subitems() -> None:
    """Exact case from user screenshot: Jiangnan Univ dance quota + brochure release time."""
    q = "老师请问江南大学艺术学的舞蹈专业缩招的五个名额是包含了推免的吗？还有招生简章什么时候出来？"
    docs = [
        {
            "doc_id": "KB_CHSI_4e4c95680043",
            "kb_type": "chsi_qa",
            "content": "推免接收工作还在进行中，拟招统考人数可以参看研招网公布的拟招生人数（按专业公布），最终招生名额将根据教育部下达的最终计划、推免接收情况和统考报考情况等有所调整。",
        }
    ]
    ial = analyze_query_ial(q, docs)

    # Step 1: Must cleanly identify BOTH sub-items + dance/Jiangnan anchors
    assert len(ial.sub_items) == 2
    assert "舞蹈" in ial.student_anchors
    assert "江南大学" in ial.student_anchors

    # Step 2: Sub-item 1 ("缩招5名额含推免吗") -> EVIDENCE_INSUFFICIENT (evidence only says numbers may adjust!)
    assert ial.sub_items[0].epistemic_state == EpistemicState.EVIDENCE_INSUFFICIENT
    assert "目前无法确认" in ial.sub_items[0].verdict_directive

    # Step 2: Sub-item 2 ("招生简章什么时候出来") -> NOT_YET_PUBLISHED (推免接收工作还在进行中)
    assert ial.sub_items[1].epistemic_state == EpistemicState.NOT_YET_PUBLISHED
    assert "尚未发布" in ial.sub_items[1].verdict_directive

    # Step 3: Least-effort notice MUST be tailored to 舞蹈专业 (NOT generic "关注官网")
    assert "舞蹈" in ial.sub_items[0].least_effort_notice
    assert "表头" in ial.sub_items[0].least_effort_notice or "统考人数" in ial.sub_items[0].least_effort_notice


def test_critical_distinction_not_found_vs_not_published() -> None:
    """User's core insight: '我没查到' (EVIDENCE_INSUFFICIENT) != '学校还没发布' (NOT_YET_PUBLISHED)."""
    # Case A: KB doc exists but does NOT mention release status at all -> EVIDENCE_INSUFFICIENT
    q = "请问某校法学院今年招生简章什么时候出来？"
    docs_unrelated = [{"doc_id": "KB_01", "kb_type": "general", "content": "该校法学院设有法学一级学科硕士点，全日制学制三年。"}]
    ial_a = analyze_query_ial(q, docs_unrelated)
    assert ial_a.sub_items[0].epistemic_state == EpistemicState.EVIDENCE_INSUFFICIENT
    assert "切勿误说" in ial_a.sub_items[0].verdict_directive

    # Case B: KB doc explicitly states "将于月底发布" with historical window -> NOT_YET_PUBLISHED
    docs_unpub = [
        {"doc_id": "KB_02", "kb_type": "chsi_qa", "content": "招生简章和招生专业目录将于月底发布，往年一般在9月中旬公布。"}
    ]
    ial_b = analyze_query_ial(q, docs_unpub)
    assert ial_b.sub_items[0].epistemic_state == EpistemicState.NOT_YET_PUBLISHED
    assert "9月中旬" in ial_b.sub_items[0].historical_window
    assert "往年规律" in ial_b.sub_items[0].verdict_directive

    # Evaluator MUST penalize falsely saying "学校尚未发布" when true state is EVIDENCE_INSUFFICIENT
    ev_bad = evaluate_ial_compliance(
        "学校尚未发布今年招生简章，请关注官网。",
        ial_a,
        expected_epistemic_states=[EpistemicState.EVIDENCE_INSUFFICIENT.value],
    )
    assert ev_bad["epistemic_state_accuracy"] == 0.0
    assert ev_bad["least_effort_notice_rate"] == 0.0

    ev_good = evaluate_ial_compliance(
        "目前无法确认该校法学院今年招生简章的发布状态（现有依据未载明）。最省力核验：在研招网硕士目录检索目标院校法学专业查看当年目录及备注栏。",
        ial_a,
        expected_epistemic_states=[EpistemicState.EVIDENCE_INSUFFICIENT.value],
    )
    assert ev_good["epistemic_state_accuracy"] == 1.0
    assert ev_good["least_effort_notice_rate"] == 1.0
    assert ev_good["verdict_first_rate"] == 1.0


def test_verified_url_passthrough_and_fabricated_url_detection() -> None:
    q = "苏州大学今年招生简章发布了吗？哪里看专业目录？"
    docs = [
        {
            "doc_id": "KB_SUDA",
            "kb_type": "moe_official_policy",
            "content": "2026年硕士招生简章已发布，详见研究生院官网 https://yjs.suda.edu.cn/zsml 查询专业目录。",
        }
    ]
    ial = analyze_query_ial(q, docs)
    assert "https://yjs.suda.edu.cn/zsml" in ial.sub_items[0].verified_urls
    assert "https://yjs.suda.edu.cn/zsml" in ial.sub_items[0].least_effort_notice

    # Fabricated URL gets flagged!
    ev_fab = evaluate_ial_compliance(
        "已发布，请看 https://fake-url.example.com/123 定位到目标专业核对表头。",
        ial,
    )
    assert ev_fab["fabricated_url"] is True
    assert ev_fab["least_effort_notice_rate"] == 0.0

    # Verified URL passes!
    ev_ok = evaluate_ial_compliance(
        "已发布 [KB_SUDA]。最省力核验：打开 https://yjs.suda.edu.cn/zsml 定位到目标专业核对表头口径。",
        ial,
    )
    assert ev_ok["fabricated_url"] is False
    assert ev_ok["least_effort_notice_rate"] == 1.0


def test_zero_conflict_integration_with_v5_production_rules() -> None:
    q = "双非计算机大三预算有限，想申请英语授课海外硕士怎么选？"
    docs = [{"doc_id": "KB_CS", "kb_type": "general", "content": "部分海外高校提供低学费英语授课计算机硕士项目。"}]
    ial = analyze_query_ial(q, docs)
    sp, up = build_ial_compact_prompt(
        {"type": "strategy", "q": q, "ev_block": "[KB_CS] 部分海外高校提供低学费英语授课项目。"},
        ial,
        persona_rules=["若预算有限，考虑选择圣光机英语授课项目，费用相对较低。"],
    )
    assert "识别-裁决-最省力建议" in sp
    assert "IAL结构化研判" in up
    assert "圣光机" in up
