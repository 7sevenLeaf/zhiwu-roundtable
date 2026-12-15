"""v1.21 Power of Noise + RankRAG + Adaptive-RAG + AbstentionBench unit & E2E tests:
  - Clean institution NER (rejects '在读学院' / '拟录取学院' fragments, keeps real universities)
  - Cross-school distractor hard purge + boilerplate school-greeting strip
  - Student precondition applicability filter (公费师范生 / 在读研究生 / 非全日制定向 / 非应届不可报考)
  - RankRAG Cross-Encoder reranking & low-relevance CNG distractor cutoff
  - AbstentionBench selective abstention (exam codes / exam centers / separate ranking) + answerable control
  - Adaptive-RAG CNG_ grounded-ref recognition in AdminSecretary & RoundtableSupervisor (R1 fast convergence!)
"""
from __future__ import annotations

import json

from collab_mas.collaboration.mas_roundtable_v1_17 import (
    _extract_clean_institutions,
    assess_context_sufficiency,
    filter_entity_and_precondition_mismatches,
    is_grounded_doc_ref,
    rerank_and_filter_evidence,
)
from collab_mas.collaboration.protocols import EvidenceItem
from collab_mas.models.base import LLMResponse, TokenUsage
from collab_mas.models.registry import ModelRegistry
from collab_mas.mvp import DomesticMVP
from collab_mas.substrate.causal_graph import SharedCausalGraph
from collab_mas.substrate.world_model import SharedWorldModel, StudentProfileState


def test_v1_21_clean_entity_ner_and_power_of_noise_filter():
    # Must NOT grab '办开具的成绩单证明和在读学院' as a university!
    noisy = "我是一名自考大四考生，明年6月可以获取毕业证，能否上传省自考办开具的成绩单证明和在读学院开具的在读证明？"
    assert _extract_clean_institutions(noisy) == []
    assert _extract_clean_institutions("请问四川省内外校（非西南财经）应届毕业生，能否选择西南财经作为考研考点？") == ["西南财经"]
    assert _extract_clean_institutions("我是山东财经大学应届本科生，打算报考我校经济学学硕") == ["山东财经大学"]

    docs = {
        "CNG_HNU": EvidenceItem(
            evidence_id="CNG_HNU", source="研招网", lang="zh", admissions_stage="pathway", relevance_sim=0.88,
            student_context="", mentor_response="考生你好，欢迎报考千年学府湖南大学！非全日制考生要签定向就业三方协议。",
        ),
        "CNG_PRECOND_BAD": EvidenceItem(
            evidence_id="CNG_PRECOND_BAD", source="研招网", lang="zh", admissions_stage="pathway", relevance_sim=0.87,
            student_context="", mentor_response="考生，你好，不可以报考2027年研究生考试，需要2027年9月前取得本科学历。",
        ),
        "CNG_GEN_CROSS": EvidenceItem(
            evidence_id="CNG_GEN_CROSS", source="研招网", lang="zh", admissions_stage="pathway", relevance_sim=0.86,
            student_context="", mentor_response="我校部分专业在招生简章中对原毕业专业做了限制，其余专业一般不做限制。",
        ),
    }

    # Case 1: Named school 西南财经 -> drops 湖南大学 cross-school AND drops 非应届不可报考 for 应届生!
    kept, diag = filter_entity_and_precondition_mismatches(
        "请问非西南财经应届毕业生，能否选择西南财经作为考研考点？",
        docs,
        profile=StudentProfileState(grade="大四"),
    )
    assert "CNG_HNU" not in kept and len(diag["dropped_cross_school"]) == 1
    assert "CNG_PRECOND_BAD" not in kept and len(diag["dropped_precondition_mismatch"]) == 1

    # Case 2: Generic 在读研一 query -> keeps 在读研究生 rule AND strips unrelated 湖南大学 greeting!
    grad_doc = EvidenceItem(
        evidence_id="CNG_GRAD", source="研招网", lang="zh", admissions_stage="pathway", relevance_sim=0.93,
        student_context="", mentor_response="考生你好，欢迎报考千年学府湖南大学！在读研究生报考须在报名前征得所在培养单位同意。",
    )
    kept2, diag2 = filter_entity_and_precondition_mismatches(
        "老师您好，我是研一在读研究生，已入学一个月，可以报考贵校27研究生吗？",
        {"CNG_GRAD": grad_doc, "CNG_HNU": docs["CNG_HNU"]},
    )
    assert "CNG_GRAD" in kept2
    assert "湖南大学" not in kept2["CNG_GRAD"].mentor_response
    assert "CNG_HNU" not in kept2  # dropped because student is NOT 非全日制定向!
    assert "CNG_GRAD" in diag2["sanitized_school_greetings"]


def test_v1_21_rankrag_reranker_and_abstention_calibration():
    docs = {
        "CNG_LOW": EvidenceItem(
            evidence_id="CNG_LOW", source="研招网", lang="zh", admissions_stage="pathway", relevance_sim=0.86,
            student_context="", mentor_response="应届公费师范生报考相关事宜建议咨询就读学校。",
        ),
        "CNG_HIGH": EvidenceItem(
            evidence_id="CNG_HIGH", source="研招网", lang="zh", admissions_stage="pathway", relevance_sim=0.84,
            student_context="", mentor_response="在读研究生报考须在报名前征得所在培养单位同意并提交同意报考证明。",
        ),
    }
    ranked, rdiag = rerank_and_filter_evidence(
        "研一在读研究生报考需要什么证明？",
        docs,
        scorer=lambda _q, texts: [-2.1, +8.4],
    )
    assert list(ranked.keys()) == ["CNG_HIGH"]
    assert len(rdiag["dropped_low_relevance"]) == 1

    # AbstentionBench: concrete unanswerable subject codes 719/842 & quota -> abstains!
    suf_codes = assess_context_sufficiency(
        "老师您好，请问贵校今年广播电视与新媒体专业课考试内容是719和842吗？招收多少人？",
        ranked,
    )
    assert suf_codes["sufficient"] is False

    # Control: when doc actually contains 719 and 842 & quota -> MUST NOT abstain!
    code_doc = EvidenceItem(
        evidence_id="KB_MEDIA_2026", source="2026专业目录", lang="zh", admissions_stage="positioning", relevance_sim=0.95,
        student_context="", mentor_response="2026年广播电视与新媒体初试科目为719与842，统考招收25人。", policy_year=2026,
    )
    suf_ok = assess_context_sufficiency(
        "老师您好，请问贵校今年广播电视与新媒体专业课考试内容是719和842吗？招收多少人？",
        {"KB_MEDIA_2026": code_doc},
    )
    assert suf_ok["sufficient"] is True


def test_v1_21_adaptive_rag_cng_ref_enables_r1_convergence():
    assert is_grounded_doc_ref("KB_2027_408") is True
    assert is_grounded_doc_ref("FACT_01") is True
    assert is_grounded_doc_ref("CNG_743ad253b40641c928ae490c_PathwayStrategyAgent") is True
    assert is_grounded_doc_ref("U_1") is False

    class MockProvider:
        cost_per_1k_tokens_usd = 0.0

        def generate(self, messages, **_):
            txt = json.dumps(
                {
                    "f": "据[1]，在读研究生报考须在报名前征得所在培养单位同意并提交同意报考证明[1]。",
                    "a": "结合你大四/研一背景与目标2027年考研，建议先向培养单位提交书面同意报考申请。",
                    "r": ["1"],
                },
                ensure_ascii=False,
            )
            return LLMResponse(
                text=txt, provider_name="mock", model_id="mock",
                confidence=0.92, confidence_source="token_logprob", usage=TokenUsage(total_tokens=90),
            )

    cng_doc = EvidenceItem(
        evidence_id="CNG_743ad253_PathwayStrategyAgent", source="研招网答疑", lang="zh",
        admissions_stage="pathway", relevance_sim=0.93, student_context="在读研究生报考",
        mentor_response="考生你好，欢迎报考千年学府湖南大学！在读研究生报考须在报名前征得所在培养单位同意并提交同意报考证明。",
        kb_scope="public_admissions",
    )
    mvp = DomesticMVP(
        registry=ModelRegistry({"mock": MockProvider()}, {}, "mock"),
        retrieve=lambda q, p: [cng_doc],
    )
    world = SharedWorldModel(
        session_id="v21_cng_r1",
        profile=StudentProfileState(school_tier="本科", major="综合", grade="研一", avg_score=84.0, target_paths=["考研"]),
    )
    world.mentor_ids = ["PathwayStrategyAgent", "AcademicPositioningAgent"]
    world.turn_count = 1
    res = mvp.run_roundtable_loop(
        "研一在读研究生报考贵校2027研究生需要提交什么证明？",
        world, SharedCausalGraph(), "U_CNG_1", max_rounds=2,
    )
    rt = res.debug_meta["roundtable_v1_17"]
    # CNG_ is now recognized -> grounded_ratio == 1.0 -> Adaptive-RAG converges cleanly!
    assert rt["supervisor_trace"][0]["grounded_ratio"] == 1.0
    assert any(lnk["rel"] == "cites" and lnk["to"].startswith("CNG_") for lnk in rt["secretary_minutes"]["memory_links"])
    assert "湖南大学" not in res.final_reply
