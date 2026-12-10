"""v1.22.2 tests: MA-RAG compound query decomposition, Exclusion-RAG filtering, belief revision,
substring collision immunity, and 4-Bot (Memory/Search/Supervisor/FollowUp) end-to-end integration.
"""
from __future__ import annotations

import json
from pathlib import Path

from fastapi.testclient import TestClient

from collab_mas.api import create_app
from collab_mas.collaboration.followup_bot import FollowUpSuggestionBot
from collab_mas.collaboration.mas_roundtable_v1_17 import (
    build_grounded_complete_mentor_reply,
    filter_entity_and_precondition_mismatches,
    is_low_quality_or_truncated_reply,
)
from collab_mas.collaboration.protocols import EvidenceItem, ReplySegment
from collab_mas.collaboration.query_decomposer import (
    decompose_compound_query,
    doc_violates_exclusion,
    extract_clean_school_names,
)
from collab_mas.models.base import LLMResponse, TokenUsage
from collab_mas.models.registry import ModelRegistry
from collab_mas.mvp import DomesticMVP
from collab_mas.retrieval.web_search_bot import WebSearchAgent, extract_search_plan
from collab_mas.substrate.world_model import SharedWorldModel, StudentProfileState


def test_v1_22_2_exact_user_screenshot_bug_fixed():
    """Exact reproduction of the user's real-world compound query that broke v1.22.1."""
    msg = (
        "我不想考南京大学了，我想去东北大学的计算机学院的学硕，"
        "我想拜入张一川导师的门下，我目前在做multi-rag方向的研究工作，请问我适合吗？"
    )
    plan = decompose_compound_query(msg)
    assert plan.active_target_schools == ["东北大学"]
    assert plan.negated_schools == ["南京大学"]
    assert "北京大学" not in plan.active_target_schools  # Zero '东北大学' -> '北大' collision!
    assert "北大" not in plan.active_target_schools
    assert plan.target_colleges == ["计算机学院"]
    assert plan.degree_types == ["学硕"]
    assert plan.target_advisors == ["张一川"]
    assert any(t.lower() == "multi-rag" for t in plan.research_topics)
    assert "negation_switch" in plan.logic_archetypes
    assert "advisor_research_fit" in plan.logic_archetypes

    # SearchBot queries target NEU + 张一川 + 学硕, NEVER 南京大学 or 北大
    s_plan = extract_search_plan(msg, decomposition=plan)
    assert s_plan.detected_schools == ["东北大学"]
    assert s_plan.excluded_schools == ["南京大学"]
    assert any("东北大学" in q and "张一川" in q for q in s_plan.queries)
    assert all("南京大学" not in q and "北京大学" not in q for q in s_plan.queries)
    assert all(extract_clean_school_names(q) == ["东北大学"] for q in s_plan.queries)

    # Poisoned Nanjing University Sohu hit MUST be blocked by Exclusion-RAG
    violates, hit = doc_violates_exclusion(
        "2024年南京大学计算机科学与技术专业考研复试分数线及招生数",
        excluded_schools=s_plan.excluded_schools,
        active_target_schools=s_plan.detected_schools,
    )
    assert violates is True and "南京大学" in hit

    # Hallucinated Nanjing University 315-score reply MUST be rejected by SupervisorBot guard
    assert is_low_quality_or_truncated_reply(
        "南京大学计算机科学与技术专业的考研复试分数线及招生人数是315分。",
        query_decomposition=plan.model_dump(),
    ) is True
    assert is_low_quality_or_truncated_reply(
        "南京大学计算机科学与技术专业的考研复试分数线及招生人数",
        query_decomposition=plan.model_dump(),
    ) is True

    # FollowUpBot pills MUST target 东北大学 / 张一川 / multi-rag, NEVER 南京大学
    world = SharedWorldModel(
        session_id="s_neu_fix",
        profile=StudentProfileState(school_tier="双非一本", major="计算机", grade="大三", avg_score=85.0),
        active_target_schools=plan.active_target_schools,
        excluded_schools=plan.negated_schools,
    )
    seg = ReplySegment(
        speaker="AcademicPositioningAgent",
        speaker_name="院校与专业定位导师",
        text="聚焦东北大学计算机学院学硕与张一川导师课题组，结合你的 multi-rag 研究经历逐项核验招生目录与论文方向。",
        verdict="verified",
        confidence=0.9,
        evidence_refs=["WEB_1"],
    )
    fu = FollowUpSuggestionBot().generate(
        raw_message=msg,
        world=world,
        segments=[seg],
        web_search={"detected_schools": ["东北大学"], "excluded_schools": ["南京大学"], "sources": [1]},
        query_decomposition=plan.model_dump(),
    )
    pills = fu["suggestions"]
    assert len(pills) >= 3
    assert all("南京大学" not in p for p in pills)
    assert any("东北大学" in p or "张一川" in p or "multi-rag" in p for p in pills)


def test_v1_22_2_substring_traps_and_compound_archetypes():
    # Substring traps: 东北/西北/河北/湖北 != 北大; 湖南/西南/河南/云南 != 南大; 集成电路 != 成电(电子科技大学)
    traps = [
        ("想考东北大学集成电路学院学硕", ["东北大学"]),
        ("想考西北大学和河北大学计算机专硕", ["西北大学", "河北大学"]),
        ("想考湖南大学、西南大学、河南大学和云南大学", ["湖南大学", "西南大学", "河南大学", "云南大学"]),
        ("想考桂林电子科技大学新闻与传播学院和材料科学与工程学院", ["桂林电子科技大学"]),
    ]
    for text, expected in traps:
        got = extract_clean_school_names(text)
        assert got == expected, f"Failed trap {text}: got={got}, expected={expected}"

    # Anaphoric cross-clause abandonment ("原本打算考A，现在放弃了")
    p_ana = decompose_compound_query("我本科在湖南大学软件工程，原本打算考西北大学，现在放弃了，想冲刺浙江大学人工智能学院专硕，保底苏州大学")
    assert set(p_ana.active_target_schools) == {"浙江大学", "苏州大学"}
    assert p_ana.negated_schools == ["西北大学"]
    assert p_ana.background_schools == ["湖南大学"]

    # Third-party isolation ("室友去A，我爸让我考B，但我自己只想考C")
    p_3rd = decompose_compound_query("我室友保研去了清华大学，我爸非让我考复旦大学，但我自己只想考西南大学计算机学硕，想跟着钟志刚教授做联邦学习方向")
    assert p_3rd.active_target_schools == ["西南大学"]
    assert set(p_3rd.other_person_schools) == {"清华大学", "复旦大学"}
    assert p_3rd.target_advisors == ["钟志刚"]
    assert "联邦学习" in p_3rd.research_topics

    # Double-negation reversal ("本来不想考A，还是决定考A")
    p_rev = decompose_compound_query("本来不想考南京大学了，不过复盘后最终还是打算考南京大学软件工程专硕")
    assert p_rev.active_target_schools == ["南京大学"]
    assert p_rev.negated_schools == []
    assert "double_negation_reversal" in p_rev.logic_archetypes


def test_v1_22_2_api_decompose_and_end_to_end_roundtable_exclusion(tmp_path: Path):
    class _LeakyProvider:
        cost_per_1k_tokens_usd = 0.0

        def generate(self, messages, **_):
            user_txt = str(messages[-1]["content"])
            # When Self-Refine critiques the excluded-school leak, model rewrites cleanly for 东北大学 + 张一川!
            if "硬伤" in user_txt or "已排除" in user_txt:
                txt = (
                    "既然你已经决定转向东北大学计算机学院学硕并关注张一川导师，"
                    "结合你的 multi-rag 研究经历，建议直接核对东北大学当届学硕招生专业目录与张一川导师近三年论文方向 [WEB_NEU]。"
                )
            else:
                txt = json.dumps(
                    {
                        "f": "建议报考南京大学计算机科学与技术专业，复试分数线是315分。",
                        "a": "建议报考南京大学计算机科学与技术专业。",
                        "r": [],
                    },
                    ensure_ascii=False,
                )
            return LLMResponse(
                text=txt,
                provider_name="fixture",
                model_id="fixture",
                confidence=0.85,
                confidence_source="token_logprob",
                usage=TokenUsage(total_tokens=60),
            )

    poison_doc = EvidenceItem(
        evidence_id="WEB_POISON",
        source="联网检索(sohu.com)",
        lang="zh",
        admissions_stage="web_live_search",
        relevance_sim=0.90,
        student_context="南京大学复试线",
        mentor_response="2024年南京大学计算机科学与技术专业考研复试分数线及招生数。",
        kb_scope="public_admissions",
        policy_year=2024,
    )
    neu_doc = EvidenceItem(
        evidence_id="WEB_NEU",
        source="联网检索(cse.neu.edu.cn)",
        lang="zh",
        admissions_stage="web_live_search",
        relevance_sim=0.93,
        student_context="东北大学计算机学院张一川",
        mentor_response="东北大学计算机科学与工程学院公布当届学硕招生专业目录与导师科研团队信息。",
        kb_scope="public_admissions",
        policy_year=2026,
    )
    service = DomesticMVP(
        registry=ModelRegistry({"fixture": _LeakyProvider()}, {}, "fixture"),
        retrieve=lambda q, p: [poison_doc, neu_doc],
    )
    app = create_app(service=service, store=tmp_path / "test_v1_22_2.sqlite3")
    with TestClient(app) as client:
        # 1) Direct /api/v1/query/decompose endpoint
        d_resp = client.post(
            "/api/v1/query/decompose",
            json={
                "message": "我不想考南京大学了，我想去东北大学的计算机学院的学硕，我想拜入张一川导师的门下，我目前在做multi-rag方向的研究工作，请问我适合吗？",
            },
        )
        assert d_resp.status_code == 200
        d_body = d_resp.json()
        assert d_body["active_target_schools"] == ["东北大学"]
        assert d_body["negated_schools"] == ["南京大学"]
        assert d_body["target_advisors"] == ["张一川"]

        # 2) Full roundtable intercepts poison doc AND overrides leaky 3B output with grounded NEU + 张一川 + multi-rag reply!
        rt = client.post(
            "/api/v1/roundtable/loop",
            headers={"X-User-Id": "u_v1_22_2"},
            json={
                "session_id": "s_v1_22_2",
                "message": "我不想考南京大学了，我想去东北大学的计算机学院的学硕，我想拜入张一川导师的门下，我目前在做multi-rag方向的研究工作，请问我适合吗？",
                "confirmed_profile": {
                    "school_tier": "双非一本",
                    "major": "计算机",
                    "grade": "大三",
                    "avg_score": 85.0,
                    "target_paths": ["考研"],
                },
                "mentor_ids": ["PathwayStrategyAgent", "AcademicPositioningAgent", "CompetencyCoachingAgent"],
                "max_rounds": 1,
            },
        )
        assert rt.status_code == 200
        data = rt.json()
        assert data["query_decomposition"]["active_target_schools"] == ["东北大学"]
        assert data["query_decomposition"]["negated_schools"] == ["南京大学"]
        assert "东北大学" in data["final_reply"]
        assert "张一川" in data["final_reply"]
        assert "315分" not in data["final_reply"]
        assert "南京大学" not in data["final_reply"]
        assert all("南京大学" not in pill for pill in data["followup_suggestions"])


def test_v1_22_5_explicit_reversal_school_qualified_degree_negation_and_prefixed_advisor():
    """回归：改考类反转、带院校限定的学位否定、院校名前置的导师姓名抽取。"""
    # 1) 「改考」等显式改选词可解除历史排除项，重新纳入目标院校
    plan = decompose_compound_query("后来改考浙江大学了", prev_excluded_schools=["浙江大学"])
    assert plan.active_target_schools == ["浙江大学"]
    assert plan.negated_schools == []
    assert [t.task_type for t in plan.sub_tasks] == ["target_admissions_lookup"]

    # 2) 否定词与学位词之间存在院校限定短语时，仍应识别为被否定学位
    plan = decompose_compound_query("我不想考南京大学的学硕，想考东南大学的专硕")
    assert plan.negated_degrees == ["学硕"]
    assert plan.degree_types == ["专硕"]
    assert plan.active_target_schools == ["东南大学"]
    assert all("学硕" not in t.search_query for t in plan.sub_tasks)

    # 3) 「院校 + 姓名 + 导师」结构应抽取到姓名而非丢弃整段
    plan = decompose_compound_query("想报考清华大学张伟导师的课题组")
    assert plan.active_target_schools == ["清华大学"]
    assert plan.target_advisors == ["张伟"]

