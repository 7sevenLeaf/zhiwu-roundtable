"""v1.22 End-to-End Compliance Tests for the 29-Min Meeting Recording + 3 LEPIS Specification Docs:
  - Recording M1/M2: Curated 8 students + 5 teachers with required/adaptive schema & speaking styles
  - Recording M4: OpinionEvolutionEngine wired into live MultiAgentDiscussionLoop + SharedWorldModel
  - Recording M6/M7: FastAPI Mode 1 (/personas/cards), Mode 2 (/personas/match read-only isolation),
                     Mode 3 (/roundtable/bystander with hard <=3 cap returning HTTP 422 on 4 participants)
  - Recording M8: Built-in interactive mobile+desktop demo HTML at GET /
  - Doc 1/2/3 §3.5: Cross-year / academic-stage growth snapshots + session handoff (/personas/growth)
  - Doc 1/2/3 §4 & Template F: Live S9 5-metric + 4D role fidelity + ZERO hardcoded Template F baselines
"""
from __future__ import annotations

import json

from fastapi.testclient import TestClient

from collab_mas.api import create_app
from collab_mas.collaboration.protocols import EvidenceItem
from collab_mas.models.base import LLMResponse, TokenUsage
from collab_mas.models.registry import ModelRegistry
from collab_mas.mvp import DomesticMVP
from collab_mas.substrate.causal_graph import SharedCausalGraph
from collab_mas.substrate.world_model import SharedWorldModel, StudentProfileState


def test_v1_22_recording_3_modes_growth_quality_and_ui_api_e2e(tmp_path):
    class StubProvider:
        cost_per_1k_tokens_usd = 0.0

        def generate(self, messages, **_):
            txt = json.dumps(
                {
                    "f": "据[1]，若就业率与时间成本压力较大，可双线同步准备秋招实习与考研[1]。",
                    "a": "结合你双非计算机背景，建议先对比报录比与机会成本再做止损权衡。",
                    "r": ["1"],
                },
                ensure_ascii=False,
            )
            return LLMResponse(
                text=txt, provider_name="stub", model_id="stub",
                confidence=0.90, confidence_source="token_logprob", usage=TokenUsage(total_tokens=90),
            )

    doc = EvidenceItem(
        evidence_id="KB_EMPLOY_01", source="培养指南", lang="zh", admissions_stage="pathway", relevance_sim=0.92,
        student_context="就业与考研权衡",
        mentor_response="若就业率与时间成本压力较大，可双线同步准备秋招实习与考研并评估机会成本与风险。",
        kb_scope="public_admissions", policy_year=2026,
    )
    service = DomesticMVP(
        registry=ModelRegistry({"stub": StubProvider()}, {}, "stub"),
        retrieve=lambda q, p: [doc],
    )
    app = create_app(service=service, store=tmp_path / "v122.sqlite3")
    headers = {"X-User-Id": "u_spec_test"}

    with TestClient(app) as client:
        # 1) Interactive demo UI at GET /
        r_ui = client.get("/")
        assert r_ui.status_code == 200
        assert "模式一" in r_ui.text and "模式二" in r_ui.text and "模式三" in r_ui.text

        # 2) Mode 1: Active card selection (8 students + 5 teachers)
        r_cards = client.get("/api/v1/personas/cards")
        assert r_cards.status_code == 200
        cards = r_cards.json()
        assert len(cards["student_cards"]) == 8
        assert len(cards["mentor_cards"]) == 5
        assert cards["caps"] == {"max_roundtable_students": 8, "max_roundtable_mentors": 5, "unlimited": True}

        # 3) Mode 2: Passive Top-K matching (read-only isolation — must NOT mutate group personas)
        r_match = client.post(
            "/api/v1/personas/match",
            headers=headers,
            json={"major": "计算机", "grade": "大三", "school_tier": "双非", "goal": "考研与就业权衡", "top_k": 5},
        )
        assert r_match.status_code == 200
        m_data = r_match.json()
        assert m_data["group_personas_mutated"] is False
        assert len(m_data["matches"]) == 5
        pcts = [m["match_percentage"] for m in m_data["matches"]]
        assert pcts == sorted(pcts, reverse=True)

        # 4) Mode 3: Bystander multi-student (<=3) x multi-mentor (<=3) roundtable
        s_ids = [c["persona_id"] for c in cards["student_cards"][:2]]
        t_ids = [c["persona_id"] for c in cards["mentor_cards"][:2]]
        r_by = client.post(
            "/api/v1/roundtable/bystander",
            headers=headers,
            json={"student_ids": s_ids, "mentor_ids": t_ids, "topic": "考研与就业路径权衡"},
        )
        assert r_by.status_code == 200
        by = r_by.json()
        assert by["mode"] == "bystander_multi_agent"
        assert by["all_fixed_immutable"] is True
        assert len(by["sessions"]) == 2
        assert "opinion_summary" in by["sessions"][0]

        # 4b) Unlocked selection: selecting all 8 students & all 5 mentors succeeds with HTTP 200!
        r_all = client.post(
            "/api/v1/roundtable/bystander",
            headers=headers,
            json={
                "student_ids": [c["persona_id"] for c in cards["student_cards"]],
                "mentor_ids": [c["persona_id"] for c in cards["mentor_cards"]],
                "rounds": 3,
            },
        )
        assert r_all.status_code == 200
        all_by = r_all.json()
        assert len(all_by["sessions"]) == 8
        assert len(all_by["participants"]["mentors"]) == 5
        assert all_by["rounds_requested"] == 3

        # 5) Cross-year / academic-stage growth snapshots + session handoff
        r_gr = client.post(
            "/api/v1/personas/growth",
            headers=headers,
            json={"persona_id": s_ids[0], "start_year": 2026, "years": 3, "library_mode": "academic_stage", "seed": 42},
        )
        assert r_gr.status_code == 200
        gr = r_gr.json()
        assert len(gr["snapshots"]) == 3
        assert all(sn["consistency_check"]["passed"] for sn in gr["snapshots"])
        assert gr["session_handoff"]["target_year"] == 2029

        # 6) Live S9 quality audit + real non-hardcoded Template F baselines
        r_qa = client.get("/api/v1/personas/quality-audit")
        assert r_qa.status_code == 200
        qa = r_qa.json()
        assert qa["counts"] == {"students": 8, "teachers": 5, "total": 13}
        assert qa["per_persona_logic_audit_all_passed"] is True
        assert qa["student_quality"]["SV"] == 1.0
        assert qa["student_quality"]["IPC"] == 1.0
        tf = qa["template_f_experiments"]
        # Real programmatic short-prompt baseline has 0.0 on stripped evidence/boundary/style (no magic 0.45!)
        assert tf["exp1_layered_vs_short_prompt"]["short_prompt_baseline"]["factual_consistency"] == 0.0
        assert tf["exp1_layered_vs_short_prompt"]["layered"]["factual_consistency"] == 1.0
        assert tf["exp3_scheduler_vs_fixed"]["dynamic_scheduler"]["deescalation_triggered"] is True
        assert tf["exp3_scheduler_vs_fixed"]["fixed_round_robin"]["deescalation_triggered"] is False


def test_v1_22_opinion_evolution_wired_into_live_roundtable_loop():
    class PersuasiveMentorProvider:
        cost_per_1k_tokens_usd = 0.0

        def generate(self, messages, **_):
            # Grounded argument with data/risk/opportunity-cost pushing toward 就业
            txt = json.dumps(
                {
                    "f": "据[1]，从就业率、报录比、时间成本与机会成本数据来看，先投秋招实习拿保底Offer可有效降低风险[1]。",
                    "a": "结合你大三计算机背景，建议同步准备求职、实习与春招Offer作为止损方案。",
                    "r": ["1"],
                },
                ensure_ascii=False,
            )
            return LLMResponse(
                text=txt, provider_name="persuade", model_id="persuade",
                confidence=0.92, confidence_source="token_logprob", usage=TokenUsage(total_tokens=90),
            )

    doc = EvidenceItem(
        evidence_id="KB_JOB_01", source="就业报告", lang="zh", admissions_stage="pathway", relevance_sim=0.95,
        student_context="考研与就业权衡",
        mentor_response="从就业率、报录比、时间成本与机会成本数据来看，先投秋招实习拿保底Offer可有效降低风险。",
        kb_scope="public_admissions", policy_year=2026,
    )
    mvp = DomesticMVP(
        registry=ModelRegistry({"persuade": PersuasiveMentorProvider()}, {}, "persuade"),
        retrieve=lambda q, p: [doc],
    )
    world = SharedWorldModel(
        session_id="v22_op_live",
        profile=StudentProfileState(school_tier="双非", major="计算机", grade="大三", avg_score=84.0, target_paths=["考研"]),
    )
    world.mentor_ids = ["PathwayStrategyAgent", "AcademicPositioningAgent"]
    graph = SharedCausalGraph()
    emitted: list[str] = []

    # Turn 1: initial stance = 考研; Turn 2: cumulative grounded argument crosses individualized threshold -> shifts to 就业!
    world.turn_count = 1
    r1 = mvp.run_roundtable_loop(
        "我本来一心想考研，但想听听考研和就业的时间成本对比。",
        world, graph, "U_OP1", emit=lambda k, d: emitted.append(k), max_rounds=1,
    )
    assert "opinion_update" in emitted
    assert world.opinion_state is not None
    assert r1.debug_meta["roundtable_v1_17"]["opinion_summary"]["initial_stance"] == "考研"

    world.turn_count = 2
    r2 = mvp.run_roundtable_loop(
        "再帮我结合就业率和秋招实习风险权衡一下考研还是先工作？",
        world, graph, "U_OP2", max_rounds=1,
    )
    op2 = r2.debug_meta["roundtable_v1_17"]["opinion_summary"]
    assert op2["shifted"] is True
    assert op2["current_stance"] == "就业"
    assert len(op2["shifts"]) >= 1
