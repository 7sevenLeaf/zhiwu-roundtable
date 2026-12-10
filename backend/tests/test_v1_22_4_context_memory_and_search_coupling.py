"""v1.22.4 tests: Supercharged ContextMemoryBot, Hybrid Overseas+Domestic Routing,
Stale StudentTwin Purge, Multi-Facet WebSearchAgent, and Per-Mentor Search Coupling.
"""
from __future__ import annotations

import json
from pathlib import Path

from fastapi.testclient import TestClient

from collab_mas.api import create_app
from collab_mas.collaboration.context_memory_bot import (
    ContextMemoryBot,
    extract_turn_context_facts,
    has_hybrid_domestic_and_overseas,
)
from collab_mas.collaboration.protocols import EvidenceItem
from collab_mas.collaboration.query_decomposer import decompose_compound_query
from collab_mas.models.base import LLMResponse, TokenUsage
from collab_mas.models.registry import ModelRegistry
from collab_mas.mvp import DomesticMVP
from collab_mas.retrieval.web_search_bot import WebSearchAgent, extract_search_plan
from collab_mas.substrate.world_model import SharedWorldModel, StudentProfileState


def test_v1_22_4_context_memory_extracts_neu_software_gpa_huawu_and_purges_stale_twin():
    msg = "我是东北大学软件学院本科生，目前大二上学期，绩点3.2，现在纠结于出国读研究生还是考研考华五"
    assert has_hybrid_domestic_and_overseas(msg) is True

    facts = extract_turn_context_facts(msg)
    assert facts["background_school"] == "东北大学"
    assert facts["school_tier"] == "985"
    assert facts["college"] == "软件学院"
    assert facts["major"] == "软件工程"
    assert facts["grade"] == "大二"
    assert facts["grade_detail"] == "大二上学期"
    assert facts["gpa"] == 3.2
    assert "华五" in facts["target_tier_groups"]
    assert "考研" in facts["target_paths"]
    assert facts["competing_overseas"] is True

    # Simulate stale StudentTwin contamination from an older unrelated session ("双非一本/大三/计算机科学与技术")
    world = SharedWorldModel(
        session_id="s_neu_huawu",
        profile=StudentProfileState(
            school_tier="双非一本",
            major="计算机科学与技术",
            grade="大三",
            avg_score=84.0,
        ),
        profile_seeded_from_twin=True,
    )
    bot = ContextMemoryBot()
    decomp = decompose_compound_query(msg)
    snap, _ = bot.update_world_memory(raw_message=msg, world=world, utterance_id="u1", decomp=decomp)

    # Stale twin values MUST be wiped and replaced with real 东北大学/985/软件工程/大二/3.2!
    assert world.profile.school_tier == "985"
    assert world.profile.major == "软件工程"
    assert world.profile.grade == "大二"
    assert world.profile.gpa == 3.2
    assert world.profile.avg_score is None
    assert snap.background_school == "东北大学"
    assert snap.target_tier_groups == ["华五"]

    # Turn 2 short reply ("考研") MUST retain full rich context AND trigger targeted Huawu search queries!
    snap2, enriched2 = bot.update_world_memory(
        raw_message="考研",
        world=world,
        utterance_id="u2",
        decomp=decompose_compound_query("考研"),
    )
    assert "东北大学" in enriched2 and "软件工程" in enriched2 and "华五" in enriched2
    assert snap2.background_school == "东北大学"
    assert snap2.gpa == 3.2

    s_plan = extract_search_plan("考研", profile=world.profile, world=world)
    assert s_plan.should_search is True
    assert len(s_plan.queries) >= 2
    assert any("华五" in q and "软件工程" in q for q in s_plan.queries)


def test_v1_22_4_hybrid_prompt_not_refused_and_every_mentor_coupled_to_search(tmp_path: Path):
    """Exact reproduction of user's 2-screenshot bug:
      - Turn 1 ("东北大学软件学院大二上绩点3.2纠结出国还是考研考华五") MUST NOT hit foreign_boundary!
      - Every mentor MUST couple with ContextMemory + live WEB_* findings and reject generic ChatGPT boilerplate!
      - Follow-up pills MUST reference 东北大学/软件工程/华五, NEVER stale 双非一本/计算机科学与技术!
    """

    class _GenericBoilerplateProvider:
        cost_per_1k_tokens_usd = 0.0

        def generate(self, messages, **_):
            sys_txt = str(messages[0]["content"])
            if "【院校与专业定位导师】" in sys_txt:
                txt = (
                    "复旦、浙大、上交、南大、中科大计算机与软件工程专硕普遍采用408统考，推免占比较高 [WEB_1]。"
                    "以东北大学（985）软件工程大二上、绩点 3.2 冲华五，建议同步留好中坚 985 与本校保底梯度。"
                )
            elif "【科研与复试导师】" in sys_txt:
                txt = (
                    "浙江大学、上海交通大学等华五高校计算机与软件复试高度看重算法机试成绩与本科高水平工程/科研项目 [WEB_2]。"
                    "大二下到假期建议重点练算法机试并沉淀硬核工程项目。"
                )
            else:
                txt = (
                    "复旦、浙大、上交、南大、中科大计算机与软件工程专硕普遍采用408统考，统考复试线竞争激烈 [WEB_1]。"
                    "结合你东北大学（985）软件工程大二上学期、绩点 3.2 的背景，建议大二先拉高核心课绩点再权衡出国与考研。"
                )
            return LLMResponse(
                text=txt,
                provider_name="fixture",
                model_id="fixture",
                confidence=0.80,
                confidence_source="token_logprob",
                usage=TokenUsage(total_tokens=70),
            )

    def _mock_web_backend(query: str, max_results: int, timeout_s: float):
        if "复试" in query or "机试" in query:
            return [
                {
                    "title": "华五软件工程考研复试机试与科研要求汇总",
                    "url": "https://cs.zju.edu.cn/retest-guide",
                    "snippet": "浙江大学、上海交通大学等华五高校计算机与软件复试高度看重算法机试成绩与本科高水平工程/科研项目。",
                }
            ]
        return [
            {
                "title": "2026华五高校软件工程考研408科目与统考报录趋势",
                "url": "https://gs.fudan.edu.cn/se-408",
                "snippet": "复旦、浙大、上交、南大、中科大计算机与软件工程专硕普遍采用408统考，推免占比较高，统考复试线竞争激烈。",
            }
        ]

    service = DomesticMVP(
        registry=ModelRegistry({"fixture": _GenericBoilerplateProvider()}, {}, "fixture"),
        retrieve=lambda q, p: [],
    )
    service.web_search_bot = WebSearchAgent(enabled=True, search_backend=_mock_web_backend)
    app = create_app(service=service, store=tmp_path / "test_v1_22_4.sqlite3")

    with TestClient(app) as client:
        # First create stale twin data in an earlier session ("双非一本大三计算机")
        client.patch(
            "/api/v1/student",
            headers={"X-User-Id": "u_neu_student"},
            json={"profile": {"school_tier": "双非一本", "grade": "大三", "major": "计算机科学与技术", "avg_score": 84.0}},
        )

        # Now start a NEW session with the exact user screenshot prompt!
        resp = client.post(
            "/api/v1/roundtable/loop",
            headers={"X-User-Id": "u_neu_student"},
            json={
                "session_id": "s_fresh_neu_huawu",
                "message": "我是东北大学软件学院本科生，目前大二上学期，绩点3.2，现在纠结于出国读研究生还是考研考华五",
                "mentor_ids": ["PathwayStrategyAgent", "AcademicPositioningAgent", "CompetencyCoachingAgent"],
                "max_rounds": 1,
            },
        )
        assert resp.status_code == 200
        data = resp.json()

        # 1) MUST NOT be refused as foreign_boundary or blocked by clarification!
        assert data["stop_reason"] not in {"foreign_boundary", "proactive_clarification_needed"}
        assert data["rounds_executed"] >= 1

        # 2) ContextMemoryBot extracted real facts and purged stale 双非一本/大三/计算机!
        cm = data["context_memory"]
        assert cm["background_school"] == "东北大学"
        assert cm["school_tier"] == "985"
        assert cm["major"] == "软件工程"
        assert cm["grade"] == "大二"
        assert cm["gpa"] == 3.2
        assert "华五" in cm["target_tier_groups"]

        # 3) WebSearchAgent fired targeted Huawu queries!
        assert data["web_search"]["triggered"] is True
        assert data["web_search"]["total_sources"] >= 2

        # 4) EVERY mentor reply is coupled to ContextMemory + live WEB_* evidence (zero boilerplate, zero stale 双非!)
        assert len(data["segments"]) >= 3
        for seg in data["segments"]:
            txt = seg["text"]
            assert "辅导班" not in txt
            assert "双非一本" not in txt
            assert "你你好" not in txt
            assert any(k in txt for k in ("东北大学", "华五", "软件工程", "大二", "3.2"))
            assert any(ref.startswith("WEB_") for ref in seg["evidence_refs"]), f"Mentor {seg['speaker_name']} not coupled to WEB_*!"

        # 5) Follow-up pills reflect 东北大学/软件工程/华五, NEVER stale 双非一本计算机科学与技术!
        assert all("双非" not in p for p in data["followup_suggestions"])
        assert any("华五" in p or "东北大学" in p or "软件工程" in p for p in data["followup_suggestions"])
