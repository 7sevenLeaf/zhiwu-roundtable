"""v3.3.0 Unit & Integration Tests:
  1. Unbounded multi-round roundtable loop & natural convergence / saturation guards
  2. TALE-based 1x–4x Response Weight dynamic context & token budget allocator
  3. EPITOME + CEM + Affective Inertia Empathy Trigger Gate, proportional emotion-word
     reduction when untriggered, multi-turn continuity & causal emotional logic
"""
from __future__ import annotations

from pathlib import Path

from fastapi.testclient import TestClient

from collab_mas.api import BystanderRoundtableRequest, RoundtableLoopRequest, create_app
from collab_mas.collaboration.mas_roundtable_v1_17 import MultiAgentDiscussionLoop
from collab_mas.collaboration.protocols import EvidenceItem, ReplySegment
from collab_mas.collaboration.response_weight import (
    ResponseWeightEvaluator,
    render_budget_prompt_directive,
)
from collab_mas.collaboration.turn_scheduler import TurnScheduler
from collab_mas.mvp import DomesticMVP
from collab_mas.mvp_personas import PersonaDirectory
from collab_mas.persona_lab.empathy_engine import (
    EmpathyEngine,
    attenuate_untriggered_emotion_words,
    count_emotion_words,
    evaluate_emotional_continuity,
    evaluate_emotional_logic,
    render_empathy_mentor_directive,
)
from collab_mas.persona_lab.four_dim_emotion import get_four_dim_emotion_engine
from collab_mas.substrate.energy_pool import SharedEnergyPool
from collab_mas.substrate.world_model import SharedWorldModel

PERSONAS_DIR = Path(__file__).resolve().parents[1] / "configs" / "personas"


# ---------------------------------------------------------------------------
# 1. Unbounded Round Limits & Natural Convergence
# ---------------------------------------------------------------------------


def test_roundtable_request_allows_unbounded_and_above_50_rounds():
    req_default = RoundtableLoopRequest(session_id="s-unbounded", message="双非一本大三计算机，想规划考研")
    assert req_default.max_rounds is None

    req_zero = RoundtableLoopRequest(session_id="s-zero", message="想规划考研", max_rounds=0)
    assert req_zero.max_rounds == 0

    req_large = RoundtableLoopRequest(session_id="s-large", message="想规划考研", max_rounds=120)
    assert req_large.max_rounds == 120

    req_bystander = BystanderRoundtableRequest(
        student_ids=["STU_01"],
        mentor_ids=["PathwayStrategyAgent"],
        rounds=80,
    )
    assert req_bystander.rounds == 80


def test_energy_pool_unbounded_rounds_still_enforces_token_cap():
    pool = SharedEnergyPool(max_rounds=None, max_tokens=1000, max_llm_calls=100)
    for _ in range(15):
        assert pool.can_start_round() is True
        pool.record_round()
    pool.record_llm_call(tokens=900, latency_ms=50.0, cost_usd=0.0)
    assert pool.can_start_round() is False
    assert pool.exhaustion_reason == "max_tokens_reached"


def test_unbounded_loop_runs_multi_round_conflict_then_converges_cleanly():
    personas = PersonaDirectory(PERSONAS_DIR)
    scheduler = TurnScheduler()
    loop = MultiAgentDiscussionLoop(consensus_threshold=0.75)
    world = SharedWorldModel(
        session_id="unbounded-converge-1",
        mentor_ids=["PathwayStrategyAgent", "AcademicPositioningAgent", "CompetencyCoachingAgent"],
    )
    world.profile.school_tier = "双非一本"
    world.profile.major = "计算机科学与技术"
    world.profile.grade = "大三"
    world.profile.avg_score = 85.0
    world.slot_evidence.update({"school_tier": "u0", "major": "u0", "grade": "u0", "avg_score": "u0"})

    ev = [
        EvidenceItem(
            evidence_id="KB_001",
            source="moe_2027",
            lang="zh",
            admissions_stage="master",
            relevance_sim=0.92,
            student_context="2027年硕士计算机408考研",
            kb_scope="public_admissions",
            mentor_persona_id="public",
            mentor_response="2027年硕士研考计算机学科专业基础统考代码408，复试注重算法机试与项目经历。",
        )
    ]

    # Rounds 1..3: deliberate evolving stance disagreement (phd vs employment + master_track)
    # Round 4: mentors converge cleanly with grounded [KB_001] citations
    def fake_generate(**kwargs):
        role = kwargs["role"]
        r = int(kwargs["round_index"])
        if r == 1:
            txt = (
                "建议优先考虑直博路线并核对招生简章 [KB_001]。"
                if role.role_id == "PathwayStrategyAgent"
                else "不建议盲目直博，建议先考虑就业与实习并同时准备408 [KB_001]。"
                if role.role_id == "AcademicPositioningAgent"
                else "先刷算法机试和数据结构核心题并核对当届目录 [KB_001]。"
            )
        elif r == 2:
            txt = (
                "第2轮进一步比较：建议优先考学硕以保留科研深造机会 [KB_001]。"
                if role.role_id == "PathwayStrategyAgent"
                else "第2轮回应：双非背景更适合报考专硕以提升上岸概率 [KB_001]。"
                if role.role_id == "AcademicPositioningAgent"
                else "第2轮补充：无论学硕专硕，408专业课与复试机试都要尽早启动 [KB_001]。"
            )
        else:
            txt = (
                f"第{r}轮达成一致：双非一本大三计算机均分85优先按冲稳保三档准备408统考 [KB_001]。"
                if role.role_id == "PathwayStrategyAgent"
                else f"第{r}轮定位统一：冲刺211强校、稳妥公办双非强校、保底一志愿保护院校 [KB_001]。"
                if role.role_id == "AcademicPositioningAgent"
                else f"第{r}轮复试补齐：本学期完成408核心四科与一道完整工程项目产出 [KB_001]。"
            )
        seg = ReplySegment(
            text=txt,
            verdict="verified",
            confidence=0.88,
            evidence_refs=["KB_001"],
            speaker=role.role_id,
            speaker_name=role.cn_name,
        )
        return (None, [seg])

    res = loop.run(
        message="我双非一本大三计算机，均分85，想考2027年硕士，纠结直博、学硕还是专硕路线怎么定？",
        world=world,
        utterance_id="UTT_UNBOUNDED_1",
        personas=personas,
        scheduler=scheduler,
        classify_fn=lambda m, w: ("pathway", m),
        confirmed_fn=lambda m: {},
        retrieve_fn=lambda q, t: ev,
        facts_map={},
        generate_mentor_fn=fake_generate,
        max_rounds=None,  # Unbounded!
    )
    assert res.unbounded_rounds is True
    assert res.rounds_executed == 3
    assert res.stop_reason == "supervisor_converged"
    assert len(res.response_budgets) >= 9  # 3 mentors x 3 rounds


def test_unbounded_loop_saturation_guard_terminates_stalled_conflicts():
    personas = PersonaDirectory(PERSONAS_DIR)
    scheduler = TurnScheduler()
    loop = MultiAgentDiscussionLoop(consensus_threshold=0.75)
    world = SharedWorldModel(
        session_id="unbounded-stall-1",
        mentor_ids=["PathwayStrategyAgent", "AcademicPositioningAgent"],
    )
    world.profile.school_tier = "211"
    world.profile.major = "软件工程"
    world.profile.grade = "大三"
    world.slot_evidence.update({"school_tier": "u0", "major": "u0", "grade": "u0"})

    # Mentors repeat exact same unresolved conflict forever -> stalled_conflict_rounds guard MUST stop it!
    def stubborn_generate(**kwargs):
        role = kwargs["role"]
        txt = (
            "我坚持建议优先考学硕。"
            if role.role_id == "PathwayStrategyAgent"
            else "我坚持建议优先考专硕。"
        )
        seg = ReplySegment(
            text=txt,
            verdict="verified",
            confidence=0.82,
            evidence_refs=["UTT_STALL_1"],
            speaker=role.role_id,
            speaker_name=role.cn_name,
        )
        return (None, [seg])

    res = loop.run(
        message="我211大三软件工程，考研选学硕还是专硕？",
        world=world,
        utterance_id="UTT_STALL_1",
        personas=personas,
        scheduler=scheduler,
        classify_fn=lambda m, w: ("pathway", m),
        confirmed_fn=lambda m: {},
        retrieve_fn=lambda q, t: [],
        facts_map={},
        generate_mentor_fn=stubborn_generate,
        max_rounds=0,  # 0 also means unbounded
    )
    assert res.unbounded_rounds is True
    assert 2 <= res.rounds_executed <= 4
    assert res.final_reply.strip() != ""


# ---------------------------------------------------------------------------
# 2. TALE 1x–4x Response Weight Context & Budget Allocator
# ---------------------------------------------------------------------------


def test_response_weight_tiers_1x_to_4x_and_max_out():
    evaluator = ResponseWeightEvaluator()

    # 1x: short factual single-topic question
    p1 = evaluator.evaluate(
        role_id="ApplicationProgressAgent",
        query="408考什么科目？",
        topic="positioning",
        round_index=1,
        panel_index=2,
        evidence_count=1,
        facts_count=1,
        empathy_score=0.0,
        empathy_triggered=False,
    )
    assert p1.tier_multiplier == 1
    assert p1.max_context_tokens == 2048
    assert p1.max_new_tokens == 240
    assert p1.max_evidence_docs == 3
    assert p1.maxed_out is False

    # 2x: standard planning question
    p2 = evaluator.evaluate(
        role_id="AcademicPositioningAgent",
        query="双非一本大三计算机专业，均分84，想考研选一所211稳妥院校怎么定位？",
        topic="positioning",
        round_index=1,
        panel_index=0,
        evidence_count=4,
        facts_count=2,
        context_memory={"school_tier": "双非一本", "major": "计算机", "grade": "大三"},
        tier_gap_level=1,
        empathy_score=0.15,
        empathy_triggered=False,
    )
    assert p2.tier_multiplier in (2, 3)
    assert p2.max_context_tokens >= 4096
    assert p2.response_weight > p1.response_weight

    # 4x MAXED OUT: high-stakes compound belief-revision + extreme tier gap + distress + rich evidence
    p4 = evaluator.evaluate(
        role_id="AcademicPositioningAgent",
        query="我二战失败压力好大特别焦虑，专科背景不想考南京大学了，想跨考清北或华五计算机学硕并套磁张一川导师做multi-rag方向，同时纠结出国还是考研保底怎么权衡时间线？",
        topic="positioning",
        round_index=2,
        panel_index=0,
        evidence_count=10,
        facts_count=4,
        open_conflicts_count=1,
        query_decomposition={
            "is_compound": True,
            "active_target_schools": ["清华大学", "北京大学"],
            "negated_schools": ["南京大学"],
            "target_advisors": ["张一川"],
            "research_topics": ["multi-rag"],
        },
        context_memory={
            "background_school": "某职业技术学院",
            "school_tier": "专科",
            "major": "计算机",
            "gpa": 3.1,
            "grade": "大四",
            "target_tier_groups": ["清北", "华五"],
        },
        tier_gap_level=5,
        empathy_score=0.88,
        empathy_triggered=True,
        history_turns_available=8,
    )
    assert p4.tier_multiplier == 4
    assert p4.maxed_out is True
    assert p4.max_context_tokens == 8192
    assert p4.max_new_tokens == 960
    assert p4.max_evidence_docs == 10
    assert p4.history_turns == 10
    assert "4x拉满档" in render_budget_prompt_directive(p4)


def test_response_weight_auto_maxes_out_on_round2_conflict_arbitration():
    evaluator = ResponseWeightEvaluator()
    plan = evaluator.evaluate(
        role_id="PathwayStrategyAgent",
        query="学硕和专硕怎么选？",
        topic="pathway",
        round_index=2,
        open_conflicts_count=1,
        evidence_count=3,
    )
    assert plan.tier_multiplier == 4
    assert plan.maxed_out is True
    assert "open_conflict_arbitration" in plan.max_out_reason


# ---------------------------------------------------------------------------
# 3. Empathy Gate, Proportional Emotion-Word Reduction, Continuity & Logic
# ---------------------------------------------------------------------------


def test_empathy_gate_suppressed_on_factual_and_attenuates_emotion_words():
    e4d_engine = get_four_dim_emotion_engine()
    emp_engine = EmpathyEngine()

    q = "408考什么科目？东北大学计算机学硕复试机试占比多少？"
    e4d = e4d_engine.score_text(q, turn_index=1).model_dump()
    ev = emp_engine.evaluate(q, emotion_4d=e4d, turn_index=1)

    assert ev.empathy_triggered is False
    assert ev.empathy_score < ev.trigger_threshold
    assert ev.factual_suppression_applied is True
    assert ev.emotion_word_budget_ratio <= 0.35

    noisy_reply = (
        "非常理解你现在的心情，先别太焦虑，不要灰心丧气。"
        "不用一次性把所有难题扛完，今天先落地上面第一步，压力会明显小很多。"
        "408包含数据结构、计算机组成原理、操作系统和计算机网络四门核心课，东北大学复试重视机试与项目。"
    )
    before_cnt, _ = count_emotion_words(noisy_reply)
    cleaned, stats = attenuate_untriggered_emotion_words(noisy_reply, ev)
    after_cnt, _ = count_emotion_words(cleaned)

    assert stats["attenuated"] is True
    assert before_cnt >= 4
    assert after_cnt <= ev.max_emotion_words_allowed
    assert stats["reduction_ratio"] >= 0.75
    assert "408包含数据结构、计算机组成原理、操作系统和计算机网络四门核心课" in cleaned
    assert "东北大学复试重视机试与项目" in cleaned


def test_empathy_gate_causal_logic_and_multiturn_continuity():
    e4d_engine = get_four_dim_emotion_engine()
    emp_engine = EmpathyEngine()

    # Turn 1: High distress with explicit admissions trigger
    q1 = "我二战失败了压力好大，现在每天睡不着特别焦虑，怕今年又考不上华五怎么办？"
    e4d_1 = e4d_engine.score_text(q1, turn_index=1)
    ev1 = emp_engine.evaluate(q1, emotion_4d=e4d_1.model_dump(), turn_index=1)
    assert ev1.empathy_triggered is True
    assert ev1.empathy_score >= 0.65
    assert ev1.epitome.emotional_reactions >= 1
    assert ev1.epitome.interpretations == 2
    assert "二战" in ev1.causal_chain.trigger_event
    assert ev1.causal_chain.action_bridge != ""

    # Turn 2: Practical follow-up right after distress -> smooth affective inertia (NO cliff-drop!)
    q2 = "那我下个月应该怎么安排408和数学复习节奏？"
    e4d_2 = e4d_engine.score_text(q2, prev_state=e4d_1.state, turn_index=2)
    ev2 = emp_engine.evaluate(q2, emotion_4d=e4d_2.model_dump(), prev_state=ev1.state, turn_index=2)
    assert ev2.carried_inertia >= 0.35
    assert ev2.continuity_mode in {"carryover_stabilizing", "sustained_empathetic"}

    # Turn 3: Student expresses relief -> cleanly transitions to relief_recovery & untriggered
    q3 = "谢谢老师，听完清楚多了，不慌了，我先去查招生目录。"
    e4d_3 = e4d_engine.score_text(q3, prev_state=e4d_2.state, turn_index=3)
    ev3 = emp_engine.evaluate(q3, emotion_4d=e4d_3.model_dump(), prev_state=ev2.state, turn_index=3)
    assert ev3.continuity_mode == "relief_recovery"
    assert ev3.empathy_triggered is False

    # Verify cross-turn continuity metric reports ZERO abrupt drops
    cont = evaluate_emotional_continuity(
        [
            {"empathy_score": ev1.empathy_score, "empathy_triggered": ev1.empathy_triggered, "has_relief": False},
            {"empathy_score": ev2.empathy_score, "empathy_triggered": ev2.empathy_triggered, "has_relief": False},
            {"empathy_score": ev3.empathy_score, "empathy_triggered": ev3.empathy_triggered, "has_relief": True},
        ]
    )
    assert cont["abrupt_drops"] == 0
    assert cont["continuity_score"] >= 0.90

    # Verify inter-mentor continuity directives are non-redundant
    d0 = render_empathy_mentor_directive(ev1, panel_index=0, panel_size=3, round_index=1)
    d1 = render_empathy_mentor_directive(ev1, panel_index=1, panel_size=3, round_index=1)
    d2 = render_empathy_mentor_directive(ev1, panel_index=2, panel_size=3, round_index=1)
    assert "主共情位" in d0
    assert "认知承接位" in d1 and "绝对不要重复" in d1
    assert "行动收口位" in d2

    # Verify causal emotional logic scoring distinguishes causally grounded reply vs hollow platitude
    good_reply = (
        "二战经历过结果落空后对再次失利产生警觉很正常，化解风险的关键是把目标拆成三档梯度和硬性止损线："
        "先对照华五与中坚985当届目录锁定统考名额，前6周用真题摸底分数线再决定是否保底。"
    )
    bad_reply = "理解你现在的心情，别太焦虑，不要灰心丧气，保持良好心态，祝你好运！"
    good_eval = evaluate_emotional_logic(good_reply, ev1)
    bad_eval = evaluate_emotional_logic(bad_reply, ev1)
    assert good_eval["logic_score"] >= 0.85
    assert bad_eval["logic_score"] < 0.40


# ---------------------------------------------------------------------------
# 4. API Endpoint Smoke Tests (Empathy Eval + Response Weight + Unbounded Loop)
# ---------------------------------------------------------------------------


def test_api_empathy_eval_and_budget_weight_endpoints(tmp_path):
    svc = DomesticMVP(retrieve=lambda q, t: [])
    app = create_app(service=svc, store=str(tmp_path / "test_v330.db"))
    client = TestClient(app)

    r_calm = client.post(
        "/api/v1/emotion/empathy-eval",
        json={"text": "408考什么科目？学硕和专硕有什么区别？", "turn_index": 1},
    )
    assert r_calm.status_code == 200
    body_calm = r_calm.json()
    assert body_calm["empathy_gate"]["empathy_triggered"] is False
    assert body_calm["empathy_gate"]["emotion_word_budget_ratio"] <= 0.35

    r_distress = client.post(
        "/api/v1/emotion/empathy-eval",
        json={"text": "我二战失败压力好大，每天睡不着，特别害怕又考不上怎么办？", "turn_index": 1},
    )
    assert r_distress.status_code == 200
    body_distress = r_distress.json()
    assert body_distress["empathy_gate"]["empathy_triggered"] is True
    assert body_distress["empathy_gate"]["causal_chain"]["trigger_event"] != ""

    r_budget = client.post(
        "/api/v1/budget/weight",
        json={
            "role_id": "AcademicPositioningAgent",
            "query": "专科背景不想考南京大学了，想跨考清北计算机学硕并套磁张导师做multi-rag方向，同时纠结出国还是考研保底怎么权衡？",
            "topic": "positioning",
            "round_index": 2,
            "evidence_count": 8,
            "open_conflicts_count": 1,
            "tier_gap_level": 5,
            "empathy_score": 0.82,
            "empathy_triggered": True,
            "history_turns_available": 6,
        },
    )
    assert r_budget.status_code == 200
    body_budget = r_budget.json()
    assert body_budget["tier_multiplier"] == 4
    assert body_budget["maxed_out"] is True
    assert body_budget["max_context_tokens"] == 8192
