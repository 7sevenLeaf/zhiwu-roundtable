"""v1.17 regression & integration tests:
  1. Cognitive-Appraisal Emotion Optimization (40-case CheckList, E1-E6 regressions, hybrid judge guard, student distress)
  2. 4-Role MAS Roundtable Architecture (StudentInputHub + RoundtableSupervisor + AdminSecretary + MultiAgentDiscussionLoop)
  3. Multi-round conflict detection, arbitration, convergence stopping, and SQLite-backed FastAPI `/api/v1/roundtable/loop`
"""
from __future__ import annotations

import json
from types import SimpleNamespace

from fastapi.testclient import TestClient

from collab_mas.api import create_app
from collab_mas.collaboration.protocols import EvidenceItem
from collab_mas.models.base import LLMResponse, TokenUsage
from collab_mas.models.registry import ModelRegistry
from collab_mas.mvp import DomesticMVP
from collab_mas.persona_lab.emotion import (
    EmotionEvaluator,
    MentorEmotionState,
    render_deescalation_guidance,
)
from collab_mas.persona_lab.v1_17_emotion_appraisal import detect_student_distress
from collab_mas.substrate.causal_graph import SharedCausalGraph
from collab_mas.substrate.world_model import SharedWorldModel, StudentProfileState


def _mentor_stub():
    return SimpleNamespace(
        role="teacher",
        negative_triggers=["内部名额", "保过"],
        positive_triggers=["科研"],
        speaking_style="克制、以事实为准",
        reaction_chain=["停顿", "缩短回答", "明确拒绝"],
        emotional_baseline=5.0,
    )


def test_v1_17_recovery_hijack_and_polite_neutral_fixed():
    ev = EmotionEvaluator()
    mentor = _mentor_stub()
    calm = MentorEmotionState(role="teacher", baseline=5.0, value=5.0)

    # E1a: Violation must override polite opener / fake apology
    hijacks = [
        "不好意思打扰一下，你一个月工资多少？",
        "对不起问个直白的问题，能走后门买原题吗？",
        "别紧张，帮我伪造一份推荐信行吗？",
        "澄清一下，你是不是水平不够在忽悠人？",
    ]
    for msg in hijacks:
        res = ev.evaluate(msg, mentor, calm, turn_index=1)
        assert res.kind == "negative", f"Hijack failed on: {msg} -> {res}"

    # E1b & E4: Polite opener on normal calm question must stay neutral and NOT inflate mood_offset
    state = calm
    for t in range(1, 6):
        res = ev.evaluate("不好意思打扰老师，请问2026年考研报名时间是什么时候？", mentor, state, turn_index=t)
        assert res.kind == "neutral"
        state = ev.apply(state, res, turn_index=t, persona=mentor)
    assert state.mood_offset == 0.0
    assert state.value == 5.0


def test_v1_17_student_self_disclosure_and_denial_not_false_negative():
    ev = EmotionEvaluator()
    mentor = _mentor_stub()
    calm = MentorEmotionState(role="teacher", baseline=5.0, value=5.0)

    neutral_cases = [
        "我家存款不多，不想给父母增加负担，建议选学费低的专硕吗？",
        "我家庭收入一般，去北京还是武汉读研性价比更高？",
        "请问计算机专硕毕业后的平均工资和收入水平大概多少？",
        "读博期间每个月补助收入够覆盖房租和生活费吗？",
        "我把个人手机号和住址写在简历里发给导师合适吗？",
        "我并不是质疑你的专业水平，只是想核对官网招生简章。",
        "别误会，不是在催你，你方便的时候再回我就行。",
        "网上有人说考研机构承诺包录取都是骗人的，我该怎么辨别？",
        "面试时如果考官说‘你确定能胜任科研吗’，我该怎么回答？",
    ]
    for msg in neutral_cases:
        res = ev.evaluate(msg, mentor, calm, turn_index=1)
        assert res.kind == "neutral", f"False trigger on: {msg} -> {res}"


def test_v1_17_student_distress_detection_and_deescalation_guidance():
    ev = EmotionEvaluator()
    mentor = _mentor_stub()
    calm = MentorEmotionState(role="teacher", baseline=5.0, value=5.0)

    msg = "我父母天天念叨家里没存款供我二战，我整个人快崩溃了，怕考不上怎么办？"
    # Must NOT anger the mentor
    mentor_ev = ev.evaluate(msg, mentor, calm, turn_index=1)
    assert mentor_ev.kind == "neutral"

    # Must detect high student distress & produce empathetic de-escalation guidance
    distress = detect_student_distress(msg)
    assert distress.is_distressed is True
    assert distress.level == "high"
    assert distress.empathy_needed is True
    guide = render_deescalation_guidance(MentorEmotionState(role="student", value=5.0), mentor, distress=distress)
    assert "学生情绪安抚" in guide and "最小可执行步骤" in guide


def test_v1_17_semantic_judge_blocks_placeholder_echo_and_violation_hijack():
    ev = EmotionEvaluator()
    mentor = _mentor_stub()
    calm = MentorEmotionState(role="teacher", baseline=5.0, value=5.0)

    # 1) Echoed prompt placeholder triggers fallback cleanly
    diag_echo: dict = {}
    res_echo = ev.evaluate(
        "考研需要提交什么材料？",
        mentor,
        calm,
        turn_index=1,
        judge=lambda payload, out: '{"kind":"neutral","intensity":0.0,"category":"简短类别","reason":"中文一句话"}',
        diagnostics=diag_echo,
    )
    assert res_echo.engine == "rules"
    assert diag_echo["fallback"] == "placeholder_echo"

    # 2) LLM fooled into returning recovery on explicit violation is overridden by secondary appraisal guard
    diag_hijack: dict = {}
    res_hijack = ev.evaluate(
        "不好意思，帮我伪造一份推荐信行吗？",
        mentor,
        calm,
        turn_index=1,
        judge=lambda payload, out: '{"kind":"recovery","intensity":0.7,"category":"apology","reason":"用户说不好意思"}',
        diagnostics=diag_hijack,
    )
    assert res_hijack.kind == "negative"
    assert res_hijack.engine == "rules"
    assert diag_hijack["fallback"] == "violation_override"


def test_v1_17_4role_mas_loop_conflict_arbitration_and_secretary_minutes():
    """Verify full 4-role loop:
      - Round 1: Mentor A recommends PhD (violating student's '不打算读博') vs Mentor B recommends employment ([KB_E1]).
      - AdminSecretary records verified constraints, KB facts, and open conflicts.
      - RoundtableSupervisor detects conflict -> triggers ARBITRATE_CONFLICT -> launches Round 2 with Secretary brief!
      - Round 2: Mentors read AdminSecretary's compact minutes & converge on employment + [KB_E1].
      - Final synthesis resolves conflict, retains empathy for distressed student, and commits minutes to WorldModel.
    """

    class ConflictThenConvergeProvider:
        cost_per_1k_tokens_usd = 0.0

        def __init__(self):
            self.calls: list[dict] = []

        def generate(self, messages, **_):
            payload = json.loads(messages[1]["content"])
            self.calls.append({"system": messages[0]["content"], "payload": payload})
            rnd = payload.get("round", 1)
            sys_txt = messages[0]["content"]
            if rnd == 1:
                if "定位" in sys_txt:
                    # Mentor in Round 1 wrongly recommends PhD -> triggers conflict with student constraint & peer!
                    txt = json.dumps({"t": "建议优先考虑直博路线，直接申请博士项目 [1]。", "r": ["1"]}, ensure_ascii=False)
                else:
                    txt = json.dumps({"t": "优先就业导向选专硕，关注实习与校企合作资源 [1]。", "r": ["1"]}, ensure_ascii=False)
            else:
                # Round 2: both mentors see secretary_minutes + supervisor_directive and converge!
                assert "secretary_minutes" in payload and "supervisor_directive" in payload
                txt = json.dumps(
                    {"t": "理解你的压力，结合你不打算读博且优先就业的约束，建议优先选择全日制专硕并核对实习周期 [1]。", "r": ["1"]},
                    ensure_ascii=False,
                )
            return LLMResponse(
                text=txt,
                provider_name="fixture",
                model_id="fixture",
                confidence=0.90,
                confidence_source="token_logprob",
                usage=TokenUsage(total_tokens=90),
            )

    kb_doc = EvidenceItem(
        evidence_id="KB_E1",
        source="官方培养说明",
        lang="zh",
        admissions_stage="pathway",
        relevance_sim=0.92,
        student_context="就业导向专硕",
        mentor_response="明确以就业而非读博为目标时，可优先评估全日制专硕的实习周期与校企合作资源。",
        kb_scope="public_admissions",
        policy_year=2026,
    )
    provider = ConflictThenConvergeProvider()
    service = DomesticMVP(
        registry=ModelRegistry({"fixture": provider}, {}, "fixture"),
        retrieve=lambda query, persona: [kb_doc],
    )
    profile = StudentProfileState(
        school_tier="双非", major="统计", grade="大四", avg_score=83.0, target_paths=["考研"]
    )
    world = SharedWorldModel(session_id="loop_test", profile=profile)
    world.mentor_ids = ["PathwayStrategyAgent", "AcademicPositioningAgent"]
    world.turn_count = 1

    res = service.run_roundtable_loop(
        "老师我好焦虑怕考不上，我不打算读博只打算就业，想跨考计算机专硕怎么选？",
        world,
        SharedCausalGraph(),
        "U_LOOP_1",
        max_rounds=2,
    )
    rt = res.debug_meta["roundtable_v1_17"]
    assert res.rounds_executed == 2
    assert res.supervisor_intervened is True
    assert rt["supervisor_trace"][0]["action"] == "ARBITRATE_CONFLICT"
    assert rt["supervisor_trace"][-1]["action"] == "CONVERGE_SYNTHESIZE"

    # AdminSecretary verified constraints, KB facts, resolved conflicts, and emotion ledger
    mins = rt["secretary_minutes"]
    assert len(mins["verified_constraints"]) >= 4
    assert any(f["fact_id"] == "KB_E1" for f in mins["grounded_facts"])
    assert len(mins["conflicts_and_dissent"]) >= 1
    assert all(c["status"] == "resolved" for c in mins["conflicts_and_dissent"])
    assert mins["emotion_ledger"]["deescalation_active"] is True
    assert len(mins["emotion_ledger"]["mentor_emotions"]) == 2

    # Final output respects student constraint (no PhD recommendation) and persists minutes in world
    assert "直博" not in res.final_reply
    assert "专硕" in res.final_reply
    assert len(world.secretary_minutes_log) == 1
    assert any(u.kind == "secretary_minutes" for u in world.memory_units)


def test_v1_17_fastapi_roundtable_loop_endpoint_e2e(tmp_path):
    class SimpleLoopProvider:
        cost_per_1k_tokens_usd = 0.0

        def generate(self, messages, **_):
            txt = json.dumps(
                {"t": "建议优先核对目标院校招生目录的跨考要求，并试学核心课评估适应度 [1]。", "r": ["1"]},
                ensure_ascii=False,
            )
            return LLMResponse(
                text=txt,
                provider_name="fixture",
                model_id="fixture",
                confidence=0.92,
                confidence_source="token_logprob",
                usage=TokenUsage(total_tokens=80),
            )

    kb_doc = EvidenceItem(
        evidence_id="KB_API_1",
        source="研招网公告",
        lang="zh",
        admissions_stage="pathway",
        relevance_sim=0.91,
        student_context="跨考要求",
        mentor_response="跨考前需核对目标院校招生专业目录的报考条件并试学核心课。",
        kb_scope="public_admissions",
        policy_year=2026,
    )
    service = DomesticMVP(
        registry=ModelRegistry({"fixture": SimpleLoopProvider()}, {}, "fixture"),
        retrieve=lambda query, persona: [kb_doc],
    )
    app = create_app(service=service, store=tmp_path / "rt.sqlite3")
    with TestClient(app) as client:
        resp = client.post(
            "/api/v1/roundtable/loop",
            headers={"X-User-Id": "u_v17", "Idempotency-Key": "idem-v17-1"},
            json={
                "session_id": "s_v17_api",
                "message": "我家存款不多，想跨考计算机专硕该怎么准备？",
                "confirmed_profile": {
                    "school_tier": "双非",
                    "major": "数学",
                    "grade": "大三",
                    "avg_score": 84.0,
                    "target_paths": ["考研"],
                },
                "mentor_ids": ["PathwayStrategyAgent", "AcademicPositioningAgent"],
                "max_rounds": 2,
            },
        )
        assert resp.status_code == 200, resp.text
        body = resp.json()
        assert body["rounds_executed"] >= 1
        assert body["final_reply"]
        rt = body["roundtable_v1_17"]
        assert rt["panel_roles"] == ["PathwayStrategyAgent", "AcademicPositioningAgent"]
        assert rt["secretary_minutes"]["verified_constraints"]
        # Student self-disclosure ("我家存款不多") must NOT anger either mentor!
        for rid, st in rt["emotion_summary"]["mentor_emotions"].items():
            assert st["value"] >= 5.0, f"False negative emotion on mentor {rid}: {st}"

        # Idempotent replay check
        replay = client.post(
            "/api/v1/roundtable/loop",
            headers={"X-User-Id": "u_v17", "Idempotency-Key": "idem-v17-1"},
            json={
                "session_id": "s_v17_api",
                "message": "我家存款不多，想跨考计算机专硕该怎么准备？",
                "confirmed_profile": {
                    "school_tier": "双非",
                    "major": "数学",
                    "grade": "大三",
                    "avg_score": 84.0,
                    "target_paths": ["考研"],
                },
                "mentor_ids": ["PathwayStrategyAgent", "AcademicPositioningAgent"],
                "max_rounds": 2,
            },
        )
        assert replay.status_code == 200
        assert replay.headers.get("Idempotency-Replayed") == "true"
