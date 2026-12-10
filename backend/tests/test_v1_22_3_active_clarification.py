"""v1.22.3 tests: Proactive Clarification-First Gate (`ActiveClarificationGate`).

Verifies:
  1. Underspecified planning queries (exact user screenshot: "大三专业排名前 12%，有一段科研项目经历，
     想规划夏令营与考研保底节奏。") IMMEDIATELY trigger proactive clarifying questions BEFORE web search
     and BEFORE mentor essays — even when a stale cross-session StudentTwin profile exists!
  2. Concrete, well-specified queries (e.g., NEU + 张一川 + multi-rag, or 双非一本大三计算机均分84对比考研211与秋招,
     or factual policy/subject-code questions) are NEVER blocked.
  3. Multi-turn follow-through: Turn 1 asks clarifying questions -> Turn 2 user supplies details ->
     automatically merges Turn 1 goal + Turn 2 answers and executes full roundtable without looping.
"""
from __future__ import annotations

import json
from pathlib import Path

from fastapi.testclient import TestClient

from collab_mas.api import create_app
from collab_mas.collaboration.active_clarification import assess_proactive_clarification
from collab_mas.collaboration.protocols import EvidenceItem
from collab_mas.collaboration.query_decomposer import decompose_compound_query
from collab_mas.models.base import LLMResponse, TokenUsage
from collab_mas.models.registry import ModelRegistry
from collab_mas.mvp import DomesticMVP
from collab_mas.substrate.world_model import SharedWorldModel, StudentProfileState


def test_v1_22_3_screenshot_prompt_triggers_proactive_clarification_even_with_stale_twin():
    """Exact reproduction of user's screenshot prompt with a stale cross-session StudentTwin profile."""
    msg = "大三专业排名前 12%，有一段科研项目经历，想规划夏令营与考研保底节奏。"
    # Simulate stale twin seed from a prior session (profile has major/school_tier, but seeded from twin!)
    world = SharedWorldModel(
        session_id="s_new_thread",
        profile=StudentProfileState(
            school_tier="双非一本",
            major="计算机科学与技术",
            grade="大三",
            rank_pct=12.0,
            target_paths=["保研", "考研"],
        ),
        slot_evidence={"grade": "u1", "rank_pct": "u1", "target_paths": "u1"},
        profile_seeded_from_twin=True,
    )
    decomp = decompose_compound_query(msg).model_dump()
    res = assess_proactive_clarification(
        raw_message=msg,
        world=world,
        query_decomposition=decomp,
        confirmed_slot_updates={"grade": "大三", "rank_pct": 12.0},
    )
    assert res.needs_clarification is True
    keys = {s.slot_key for s in res.missing_slots}
    assert "undergrad_school_and_major" in keys
    assert "research_detail" in keys
    assert "summer_camp_target" in keys
    assert "postgrad_target_spec" in keys
    assert "哪所学校" in res.clarification_message
    assert "科研项目" in res.clarification_message
    assert "夏令营" in res.clarification_message
    assert "学硕、专硕还是直博" in res.clarification_message
    assert len(res.quick_reply_templates) >= 2


def test_v1_22_3_concrete_and_factual_queries_are_not_blocked():
    # 1) Concrete compound advisor-fit query (NEU + 张一川 + multi-rag) -> MUST NOT block
    msg1 = "我不想考南京大学了，我想去东北大学的计算机学院的学硕，我想拜入张一川导师的门下，我目前在做multi-rag方向的研究工作，请问我适合吗？"
    w1 = SharedWorldModel(session_id="s_neu")
    r1 = assess_proactive_clarification(
        raw_message=msg1,
        world=w1,
        query_decomposition=decompose_compound_query(msg1).model_dump(),
    )
    assert r1.needs_clarification is False

    # 2) Concrete dual-track query with school tier + major + score + target tier -> MUST NOT block
    msg2 = "双非一本大三计算机，均分84，想对比考研211与直接秋招就业的风险与时间分配。"
    w2 = SharedWorldModel(
        session_id="s_dual",
        slot_evidence={"school_tier": "u1", "grade": "u1", "major": "u1", "avg_score": "u1"},
    )
    r2 = assess_proactive_clarification(
        raw_message=msg2,
        world=w2,
        query_decomposition=decompose_compound_query(msg2).model_dump(),
    )
    assert r2.needs_clarification is False

    # 3) Pure factual policy / subject code question -> MUST NOT block
    msg3 = "408是什么科目？2026年明川大学跨考计算机需要加试数据结构吗？"
    w3 = SharedWorldModel(session_id="s_fact")
    r3 = assess_proactive_clarification(
        raw_message=msg3,
        world=w3,
        query_decomposition=decompose_compound_query(msg3).model_dump(),
    )
    assert r3.needs_clarification is False


def test_v1_22_3_multiturn_clarify_then_merge_and_execute_roundtable(tmp_path: Path):
    """Turn 1: underspecified prompt -> asks clarifying questions & skips web search.
    Turn 2: user replies with specifics -> merges goal + details & executes full roundtable.
    """
    web_search_calls: list[str] = []

    class _FixtureProvider:
        cost_per_1k_tokens_usd = 0.0

        def generate(self, messages, **_):
            txt = json.dumps(
                {
                    "f": "据[1]，电子科技大学计算机与电子信息专硕复试看重科研项目与工程落地能力[1]。",
                    "a": "结合你211电子信息前12%的背景，上半年全力准备夏令营套磁，8月底按预推免结果决定是否全力切向电子科技大学专硕考研保底。",
                    "r": ["1"],
                },
                ensure_ascii=False,
            )
            return LLMResponse(
                text=txt,
                provider_name="fixture",
                model_id="fixture",
                confidence=0.92,
                confidence_source="token_logprob",
                usage=TokenUsage(total_tokens=90),
            )

    doc = EvidenceItem(
        evidence_id="KB_UESTC_01",
        source="研招参考",
        lang="zh",
        admissions_stage="pathway",
        relevance_sim=0.92,
        student_context="夏令营与考研保底",
        mentor_response="电子科技大学计算机与电子信息专硕复试看重科研项目与工程落地能力。",
        kb_scope="public_admissions",
        policy_year=2026,
    )
    service = DomesticMVP(
        registry=ModelRegistry({"fixture": _FixtureProvider()}, {}, "fixture"),
        retrieve=lambda q, p: [doc],
    )
    orig_search = service.web_search_bot.search_for_roundtable

    def _spy_search(**kwargs):
        web_search_calls.append(str(kwargs.get("message") or ""))
        return orig_search(**kwargs)

    service.web_search_bot.search_for_roundtable = _spy_search
    app = create_app(service=service, store=tmp_path / "test_v1_22_3.sqlite3")

    with TestClient(app) as client:
        # Turn 1: Underspecified screenshot prompt -> proactive clarification, ZERO web search!
        t1 = client.post(
            "/api/v1/roundtable/loop",
            headers={"X-User-Id": "u_clarify_flow"},
            json={
                "session_id": "s_clarify_flow",
                "message": "大三专业排名前 12%，有一段科研项目经历，想规划夏令营与考研保底节奏。",
                "max_rounds": 1,
            },
        )
        assert t1.status_code == 200
        d1 = t1.json()
        assert d1["stop_reason"] == "proactive_clarification_needed"
        assert d1["rounds_executed"] == 0
        assert len(web_search_calls) == 0, "Must NOT run blind web search before clarifying!"
        assert "本科院校" in d1["final_reply"]
        assert "科研项目" in d1["final_reply"]
        assert "夏令营" in d1["final_reply"]
        assert "学硕、专硕还是直博" in d1["final_reply"]
        assert len(d1["followup_suggestions"]) >= 2

        # Turn 2: User supplies specifics -> merges Turn 1 goal + Turn 2 answer and runs full roundtable!
        t2 = client.post(
            "/api/v1/roundtable/loop",
            headers={"X-User-Id": "u_clarify_flow"},
            json={
                "session_id": "s_clarify_flow",
                "message": "我是普通211电子信息专业，做图像分割有一篇二作在投，前12%保研边缘想冲华五夏令营，考研保底想考电子科技大学专硕。",
                "mentor_ids": ["PathwayStrategyAgent", "AcademicPositioningAgent"],
                "max_rounds": 1,
            },
        )
        assert t2.status_code == 200
        d2 = t2.json()
        assert d2["stop_reason"] != "proactive_clarification_needed"
        assert d2["rounds_executed"] >= 1
        assert len(web_search_calls) == 1
        assert "夏令营" in web_search_calls[0] and "电子科技大学" in web_search_calls[0]
        assert "电子科技大学" in d2["final_reply"]
