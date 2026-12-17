"""Tests for:
1. Context-aware dynamic mentor recommendation based on dialogue content (REST API + SSE).
2. Multi-dimensional parallel scheduling rationales (`rationales[]` + `parallel_actions[]`) in TurnScheduler & Bystander scheduler.
"""
from __future__ import annotations

from pathlib import Path

from fastapi.testclient import TestClient

from collab_mas.api import create_app
from collab_mas.collaboration.mentor_recommender import recommend_mentors_for_dialogue
from collab_mas.collaboration.turn_scheduler import TurnScheduler
from collab_mas.models import LLMResponse, ModelRegistry, TokenUsage
from collab_mas.mvp import DomesticMVP
from collab_mas.mvp_personas import PersonaDirectory
from collab_mas.persona_lab.emotion import CharacterEmotionState
from collab_mas.persona_lab.roundtable_modes import schedule_next_roundtable_action
from collab_mas.substrate.world_model import SharedWorldModel


def test_turn_scheduler_emits_multiple_parallel_rationales():
    lib = PersonaDirectory(Path(__file__).resolve().parents[1] / "configs" / "personas")
    roles = list(lib.mentors.values())
    world = SharedWorldModel(session_id="s_sched_parallel")
    world.turn_count = 1
    sched = TurnScheduler()

    ordered, decision = sched.order(
        world,
        roles,
        "pathway",
        message="双非大三计算机绩点3.2非常焦虑，想跨考清北又纠结出国还是秋招",
        emotion_4d={"triggered": True, "dominant": "fear", "dominant_cn": "惧", "intensity": 0.72},
        query_decomposition={
            "is_compound": True,
            "active_target_schools": ["清华大学"],
            "negated_schools": ["上海交通大学"],
        },
    )
    assert len(ordered) == len(roles)
    assert isinstance(decision.get("rationales"), list)
    assert len(decision["rationales"]) >= 4
    dims = [r["dimension"] for r in decision["rationales"]]
    assert any("专长" in d for d in dims)
    assert any("情绪联动" in d for d in dims)
    assert any("复合议题并行" in d for d in dims)
    assert any("多席位协同" in d for d in dims)
    assert len(decision.get("parallel_actions") or []) >= 3


def test_bystander_scheduler_emits_parallel_actions_and_rationales():
    from collab_mas.persona_lab.curated_catalog import CuratedPersonaCatalog

    cat = CuratedPersonaCatalog()
    _, teachers = cat._load()
    mentors = teachers[:2]
    emo = CharacterEmotionState(value=2.8, baseline=5.0, turn_index=1)
    res = schedule_next_roundtable_action(
        remaining_turns=3,
        discussed_topics=set(),
        candidate_topics=["院校梯度", "科研与复试"],
        open_questions=["是否需要提前套磁导师？"],
        student_emotion=emo,
        mentor_spoken_counts={},
        mentors=mentors,
    )
    assert res["chosen"]["action"] == "mentor_deescalate"
    assert len(res["active_actions"]) >= 3
    assert len(res["rationales"]) >= 3
    action_types = {a["action"] for a in res["active_actions"]}
    assert "mentor_deescalate" in action_types
    assert "mentor_supplement" in action_types
    assert "topic_switch" in action_types or "student_followup" in action_types


def test_mentor_recommender_suggests_unseated_specialists_with_reasons():
    lib = PersonaDirectory(Path(__file__).resolve().parents[1] / "configs" / "personas")
    all_mentors = lib.list_all_mentors()
    # Suppose ONLY PathwayStrategyAgent is seated, and student asks about research, advisor emails & interview!
    rec = recommend_mentors_for_dialogue(
        "我大三有两段实验室科研项目经历，想准备夏令营复试和提前给目标导师发套磁邮件，顺便核对报名时间节点",
        available_mentors=all_mentors,
        seated_mentor_ids=["PathwayStrategyAgent"],
        top_k=3,
    )
    assert rec["triggered"] is True
    ids = [m["role_id"] for m in rec["recommended_mentors"]]
    assert "PathwayStrategyAgent" not in ids
    assert "CompetencyCoachingAgent" in ids or "TopicSupervisorAgent" in ids
    for m in rec["recommended_mentors"]:
        assert m["already_seated"] is False
        assert m["match_score"] >= 52.0
        assert len(m["reasons"]) >= 1
        assert m["reasons"][0]["dimension"] and m["reasons"][0]["detail"]


def test_api_mentor_recommend_and_roundtable_sse_events(tmp_path: Path):
    class _MockProvider:
        cost_per_1k_tokens_usd = 0.0

        def generate(self, messages, **_):
            return LLMResponse(
                text="结合你目前的科研项目经历和复试准备节奏，建议本学期先整理项目亮点并核对当届夏令营材料清单。",
                provider_name="mock",
                model_id="mock",
                confidence=0.86,
                confidence_source="heuristic",
                usage=TokenUsage(total_tokens=60),
            )

    service = DomesticMVP(
        registry=ModelRegistry({"mock": _MockProvider()}, {}, "mock"),
        retrieve=lambda q, p: [],
    )
    app = create_app(service=service, store=tmp_path / "rec_test.sqlite3")
    with TestClient(app) as client:
        # 1) Standalone recommendation API
        r = client.post(
            "/api/v1/mentors/recommend",
            json={
                "message": "我想了解复试面试怎么准备，科研项目如何写进简历，以及夏令营材料截止时间",
                "seated_mentor_ids": ["AcademicPositioningAgent"],
                "top_k": 3,
            },
        )
        assert r.status_code == 200
        body = r.json()
        assert body["triggered"] is True
        assert all(m["role_id"] != "AcademicPositioningAgent" for m in body["recommended_mentors"])

        # 2) Roundtable SSE emits both parallel rationales inside supervisor_plan & mentor_recommendations event
        sse = client.post(
            "/api/v1/roundtable/loop/stream",
            headers={"X-User-Id": "u_rec"},
            json={
                "session_id": "s_rec_sse",
                "message": "我是东北大学软件学院大三本科生，绩点3.5，每周可用20小时，目标南京大学计算机专硕，做过机器学习论文项目，也在考虑北京后端开发秋招实习，怎么权衡？",
                "confirmed_profile": {
                    "school_tier": "985",
                    "major": "软件工程",
                    "grade": "大三",
                    "avg_score": 88.0,
                    "time_constraint": "每周可用20小时",
                    "target_paths": ["考研", "就业"],
                },
                "mentor_ids": ["AcademicPositioningAgent", "PathwayStrategyAgent"],
                "max_rounds": 1,
            },
        )
        assert sse.status_code == 200
        assert "event: supervisor_plan" in sse.text
        assert "event: mentor_recommendations" in sse.text
        assert '"rationales":' in sse.text
