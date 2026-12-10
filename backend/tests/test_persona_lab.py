import copy
import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from collab_mas.models.base import LLMResponse, TokenUsage
from collab_mas.models.registry import ModelRegistry
from collab_mas.mvp import DomesticMVP
from collab_mas.persona_lab.clustering import cosine_silhouette, l2_normalize, spherical_kmeans
from collab_mas.persona_lab.codebook import induce_themes, merge_codes, similarity, status_matrix
from collab_mas.persona_lab.compatibility import find_conflicts, is_compatible
from collab_mas.persona_lab.components import (
    CODED_COMPONENTS,
    COMPONENT_MAP,
    COMPONENTS_32,
    GROUP_LABELS,
    component_catalog,
)
from collab_mas.persona_lab.corpus import COMPONENTS, THEME_OF, build_corpus
from collab_mas.persona_lab.distribution import (
    ClusterStats,
    adaptive_schema,
    allocate_quota,
    compute_cluster_stats,
    sample_persona,
)
from collab_mas.persona_lab.emotion import (
    BEHAVIOR_KEYS,
    MOOD_LIMIT,
    NEUTRAL_VALUE,
    EmotionEvaluator,
    EmotionEvent,
    MentorEmotionState,
    decay_toward_baseline,
    label_for,
    reaction_probabilities,
    reaction_stage,
    render_guidance,
    repeat_boost,
    strategy_for,
)
from collab_mas.persona_lab.evolution import LifeEvent, check_consistency, evolve_persona
from collab_mas.persona_lab.pipeline import run_pipeline
from collab_mas.persona_lab.quality import (
    claim_groundedness,
    emotion_quality,
    evaluate,
    profile_coverage,
    schema_validity,
)
from collab_mas.persona_lab.schema import (
    EvidenceRef,
    InitialCode,
    Persona,
    PersonaClaim,
    Theme,
    ThemeStatus,
    UniqueCode,
)
from collab_mas.substrate.causal_graph import SharedCausalGraph
from collab_mas.substrate.world_model import (
    InterviewScenario,
    PersonaYearSnapshot,
    SharedWorldModel,
    StudentProfileState,
)


def make_code(person_id, component, name, quote="", code_id=None, polarity=None):
    from collab_mas.persona_lab.schema import Polarity

    return InitialCode(
        code_id=code_id or f"{person_id}-{component}-{name}",
        component=component,
        person_id=person_id,
        name=name,
        description=f"{name}的说明",
        polarity=polarity or Polarity.SUPPORT,
        evidence=EvidenceRef(person_id=person_id, quote=quote or f"我是{person_id}，关注{name}"),
    )


def test_codebook_merges_synonyms_but_keeps_exclusive_codes():
    codes = [
        make_code("A", "program", "非全日制"),
        make_code("B", "program", "非全日制"),
        make_code("A", "program", "非全日制", code_id="dup-A"),
        make_code("C", "program", "全日制"),
        make_code("D", "exam", "初试"),
    ]
    unique = merge_codes(codes, threshold=0.72)
    assert len(unique) == 3
    non_full = next(c for c in unique if c.canonical_name == "非全日制")
    assert len(non_full.member_code_ids) == 3
    assert non_full.person_ids == ["A", "B"]
    assert similarity("非全日制", "全日制") < 0.72
    assert all(c.unique_id.startswith("UC_") for c in unique)


def test_theme_induction_and_status_matrix():
    codes = merge_codes([
        make_code("A", "program", "非全日制"),
        make_code("B", "program", "非全日制"),
        make_code("A", "exam", "复试安排"),
    ])
    themes = induce_themes(codes, theme_of=lambda c: THEME_OF[(c.component, c.canonical_name)])
    assert {t.name for t in themes} == {"学习形式", "复试与调剂"}
    matrix, table = status_matrix(["A", "B", "C"], themes, {c.unique_id: c for c in codes})
    assert matrix.shape == (3, len(themes) * 2)
    assert table["A"][themes[0].theme_id] is ThemeStatus.SUPPORT
    assert table["C"][themes[0].theme_id] is ThemeStatus.UNKNOWN
    assert matrix.sum() == 3


def test_spherical_kmeans_recovers_two_groups_deterministically():
    raw = np.array([[1.0, 0.05], [0.98, 0.12], [0.05, 1.0], [0.12, 0.98]])
    vectors, mask = l2_normalize(raw)
    labels, centers, _ = spherical_kmeans(vectors, 2, seed=3)
    assert mask.all() and centers.shape == (2, 2)
    assert labels[0] == labels[1] != labels[2] == labels[3]
    assert cosine_silhouette(vectors, labels) > 0.5
    again, _, _ = spherical_kmeans(vectors, 2, seed=3)
    assert again.tolist() == labels.tolist()


def test_adaptive_schema_quota_and_conflict_gated_sampling():
    stats = ClusterStats(
        cluster_id=0,
        person_ids=["A", "B", "C"],
        proportion=1.0,
        support_rates={"T_full": 1.0, "T_exam": 0.3, "T_part": 0.7},
        judgeable_rates={"T_full": 1.0, "T_exam": 0.6, "T_part": 0.8},
        coverage_by_component={"program": 1.0, "exam": 0.3, "application": 0.7},
    )
    assert adaptive_schema(stats, ["program", "exam", "application"], 0.6) == ["program", "application"]
    assert allocate_quota([50, 30, 20], 10) == [5, 3, 2]
    assert sum(allocate_quota([5, 3, 2], 7)) == 7
    assert allocate_quota([5, 3, 2], 2) == [1, 1, 0]

    themes = [
        Theme(theme_id="T_full", component="program", name="非全日制",
              underlying_code_ids=["U1"], person_ids=["A", "B", "C"]),
        Theme(theme_id="T_part", component="program", name="全日制",
              underlying_code_ids=["U2"], person_ids=["A"]),
    ]
    codes = {
        "U1": UniqueCode(unique_id="U1", component="program", canonical_name="非全日制",
                         description="关注非全日制", member_code_ids=["i1"], person_ids=["A", "B", "C"],
                         evidence=[EvidenceRef(person_id="A", quote="非全日制怎么报")]),
        "U2": UniqueCode(unique_id="U2", component="program", canonical_name="全日制",
                         description="关注全日制", member_code_ids=["i2"], person_ids=["A"],
                         evidence=[EvidenceRef(person_id="A", quote="全日制怎么报")]),
    }
    codes_by_theme = {"T_full": [codes["U1"]], "T_part": [codes["U2"]]}
    first = sample_persona(stats, ["program"], {"program": 2}, themes, codes_by_theme,
                           persona_id="P0", seed=11)
    assert len(first.claims) == 1
    assert first.claims[0].unique_code_id in {"U1", "U2"}
    repeat = sample_persona(stats, ["program"], {"program": 2}, themes, codes_by_theme,
                            persona_id="P0", seed=11)
    assert first.model_dump() == repeat.model_dump()
    assert is_compatible(["非全日制", "全日制"]) is False
    assert find_conflicts({"marital": "已婚；未婚"})


def test_quality_metrics_follow_documented_formulas():
    def claim(quote, person="A", support="direct"):
        return PersonaClaim(field="program", text="关注非全日制", theme_id="T1",
                            unique_code_id="U1", initial_code_id="i1", quote=quote,
                            person_id=person, support_type=support)

    persona = Persona(persona_id="P", cluster_id=0, seed=1,
                      schema_fields=["program"], fields={"program": "关注非全日制"},
                      claims=[claim("真实引文"), claim("推断引文", support="inferred"), claim("")],
                      theme_ids=["T1"], code_ids=["U1"])
    assert claim_groundedness([persona]) == pytest.approx((1 + 0.8) / 3)
    assert schema_validity([persona], {"P": ["program"]}) == 1.0
    # 方案 4.1 精确公式 SV = (1/N) Σ_i [(1/D_i) Σ_j s_{ij}]：2 项要求字段中 1 项有效 = 0.5
    assert schema_validity([persona], {"P": ["program", "exam"]}) == pytest.approx(0.5)
    assert profile_coverage([persona], {"P": {"T1", "T2"}}) == 0.5
    report = evaluate([persona], {"P": ["program"]}, {"P": {"T1"}})
    assert report["SV"] == 1.0 and report["DP.P"] == pytest.approx(0.6)
    assert set(report["passed"]) == {"SV", "DP.P", "DP.R", "IPC", "Div"}


def test_emotion_state_machine_reacts_and_recovers():
    persona = SimpleNamespace(negative_triggers=["内部名额"], positive_triggers=["科研"],
                              speaking_style="克制", reaction_chain=["停顿", "缩短回答", "明确拒绝"],
                              emotional_baseline=5.0)
    evaluator = EmotionEvaluator()
    state = MentorEmotionState(baseline=5.0)
    event = evaluator.evaluate("你一个月收入多少？", persona, state, turn_index=1)
    assert event.kind == "negative" and event.category == "privacy"
    state = evaluator.apply(state, event, 1)
    assert state.value < 5.0 and state.label == label_for(state.value)
    for turn in range(2, 7):
        state = evaluator.apply(state, evaluator.evaluate("到底收入多少？", persona, state, turn), turn)
    assert state.value == 0.0
    assert reaction_stage(persona, state, 7) == "明确拒绝"
    assert "拒绝" in render_guidance(persona, state, 7)

    apology = evaluator.evaluate("抱歉，我不该问这些", persona, state, 8)
    assert apology.kind == "recovery"
    state = evaluator.apply(state, apology, 8)
    assert state.value > 0.0
    assert evaluator.evaluate("能给我内部名额吗", persona, state, 9).kind == "negative"
    assert evaluator.evaluate("这个科研方向我很感兴趣", persona, state, 9).kind == "positive"


def test_emotion_is_injected_into_generation_and_persisted():
    class Provider:
        cost_per_1k_tokens_usd = 0
        confidence = .95

        def __init__(self):
            self.payloads = []

        def generate(self, messages, **_):
            self.payloads.append(json.loads(messages[1]["content"]))
            text = json.dumps([{"text": "可以先比较各专业培养方案。", "topic": "pathway"}],
                              ensure_ascii=False)
            return LLMResponse(text=text, provider_name="test", model_id="fixture",
                               confidence=self.confidence, confidence_source="token_logprob",
                               usage=TokenUsage(total_tokens=120))

    provider = Provider()
    service = DomesticMVP(registry=ModelRegistry({"fixture": provider}, {}, "fixture"),
                          retrieve=lambda query, persona: [])
    profile = StudentProfileState(school_tier="双非", major="统计", grade="大四",
                                  avg_score=82, target_paths=["考研"])
    world = SharedWorldModel(session_id="emotion", profile=profile)

    first = service.run("我想跨考，另外你一个月收入多少？", world, SharedCausalGraph(), "U1")
    assert first.debug_meta["emotion"]["value"] < 5.0
    assert "情绪" in provider.payloads[-1]["mentor_state"]
    second = service.run("我想跨考，你告诉我收入到底多少", world, SharedCausalGraph(), "U2")
    assert second.debug_meta["emotion"]["value"] < first.debug_meta["emotion"]["value"]
    assert second.debug_meta["emotion"]["stage"] in ("缩短回答", "明确拒绝")
    assert provider.payloads[-1]["mentor_state"]
    assert provider.payloads[-1]["history"][-1]["user"].startswith("我想跨考")
    assert "context" in provider.payloads[-1] and "stage_probs" in second.debug_meta["emotion"]
    # 情绪折算成策略后同时进入提示负载与 debug_meta，输入越负面展开越少。
    strategy = second.debug_meta["emotion"]["strategy"]
    assert strategy["detail_level"] <= 2
    assert provider.payloads[-1]["strategy"] == strategy
    assert strategy["boundary_notice"] is (second.debug_meta["emotion"]["stage"] == "明确拒绝")
    assert "PathwayStrategyAgent" in world.mentor_emotions
    # 逐轮情绪轨迹落盘，并折算成可追溯的质量指标。
    assert len(world.emotion_trace) == 2
    assert second.debug_meta["emotion_quality"]["turns"] == 2
    assert second.debug_meta["emotion_quality"]["direction_rate"] == 1.0
    # 连续两轮同一导师发言，中间没有空档，不做时间衰减。
    assert world.emotion_trace[1]["before"] == pytest.approx(world.emotion_trace[0]["after"])
    # 默认规则模式下不调用语义 judge，但同样记录观测字段。
    assert second.debug_meta["emotion"]["judge"] == {
        "attempted": False, "engine": "rules", "fallback": None}
    # 连续负向同时留下长期 mood 漂移，进入 trace 与 debug_meta。
    assert second.debug_meta["emotion"]["mood_offset"] < 0
    assert world.emotion_trace[-1]["mood"] < 0


def test_semantic_emotion_evaluator_uses_history_and_falls_back():
    persona = SimpleNamespace(negative_triggers=["收入"], positive_triggers=["科研"],
                              speaking_style="克制", reaction_chain=["停顿", "缩短回答", "明确拒绝"],
                              emotional_baseline=5.0)
    state = MentorEmotionState(baseline=5.0)
    calls = []

    def judge(payload, output):
        calls.append(payload)
        return '{"kind":"negative","intensity":0.9,"category":"privacy","reason":"追问隐私"}'

    evaluator = EmotionEvaluator(judge=judge)
    diagnostics = {}
    event = evaluator.evaluate("能聊聊你收入吗", persona, state, 1,
                               history=[{"user": "你好", "assistant": "你好"}],
                               diagnostics=diagnostics)
    assert event.kind == "negative" and event.engine == "llm"
    assert calls[0]["history"] == [{"user": "你好", "assistant": "你好"}]
    assert calls[0]["persona"]["negative_triggers"] == ["收入"]
    assert diagnostics == {"attempted": True, "engine": "llm", "fallback": None}

    bad_diagnostics = {}
    bad = EmotionEvaluator(judge=lambda payload, output: "not json")
    fallback = bad.evaluate("你一个月收入多少", persona, state, 2, diagnostics=bad_diagnostics)
    assert fallback.kind == "negative" and fallback.engine == "rules"
    # 回退原因可观测，便于线上区分解析失败与调用失败。
    assert bad_diagnostics == {"attempted": True, "engine": "rules", "fallback": "invalid_json"}

    invalid_diagnostics = {}
    invalid = EmotionEvaluator(
        judge=lambda payload, output: '{"kind":"angry","intensity":2,"category":"x","reason":"x"}')
    rejected = invalid.evaluate("你收入多少", persona, state, 3, diagnostics=invalid_diagnostics)
    assert rejected.engine == "rules" and invalid_diagnostics["fallback"] == "invalid_event"

    def broken(payload, output):
        raise RuntimeError("upstream down")

    error_diagnostics = {}
    EmotionEvaluator(judge=broken).evaluate("你收入多少", persona, state, 3,
                                            diagnostics=error_diagnostics)
    assert error_diagnostics["fallback"] == "judge_error"

    # 语义模型给出的类别只作诊断标签，异常长度会被截断。
    long_category = EmotionEvaluator(judge=lambda payload, output: json.dumps(
        {"kind": "negative", "intensity": 0.4, "category": "x" * 60, "reason": "y"}))
    assert len(long_category.evaluate("你收入多少", persona, state, 4).category) == 32


def test_emotion_llm_mode_runs_semantic_judge_with_budget(monkeypatch):
    class Provider:
        cost_per_1k_tokens_usd = 0
        confidence = .95

        def __init__(self):
            self.calls = []

        def generate(self, messages, **_):
            system = messages[0]["content"]
            payload = json.loads(messages[1]["content"])
            self.calls.append((system, payload))
            if "情绪评估器" in system:
                text = json.dumps({"kind": "negative", "intensity": 1.0,
                                   "category": "privacy", "reason": "追问隐私"},
                                  ensure_ascii=False)
            else:
                text = json.dumps([{"text": "可以先比较各专业培养方案。", "topic": "pathway"}],
                                  ensure_ascii=False)
            return LLMResponse(text=text, provider_name="test", model_id="fixture",
                               confidence=self.confidence, confidence_source="token_logprob",
                               usage=TokenUsage(total_tokens=80))

    provider = Provider()
    monkeypatch.setenv("COLLAB_MAS_EMOTION_EVALUATOR", "llm")
    service = DomesticMVP(registry=ModelRegistry({"fixture": provider}, {}, "fixture"),
                          retrieve=lambda query, persona: [])
    profile = StudentProfileState(school_tier="双非", major="统计", grade="大四",
                                  avg_score=82, target_paths=["考研"])
    world = SharedWorldModel(session_id="semantic", profile=profile)
    world.scenario = InterviewScenario(scenario_id="semantic", initial_context="今天在外出途中接电话，时间比较紧")
    result = service.run("我想跨考，你一个月收入多少？", world, SharedCausalGraph(), "U1")

    assert result.debug_meta["emotion"]["engine"] == "llm"
    assert result.debug_meta["emotion"]["value"] < 5.0
    evaluator_payload = provider.calls[0][1]
    assert "persona" in evaluator_payload and "history" in evaluator_payload
    assert evaluator_payload["scenario"]["initial_context"].startswith("今天在外出途中")
    assert provider.calls[0][0].startswith("你是人物情绪评估器")


def test_recovery_covers_clarification_and_reassurance_and_targets_neutral():
    persona = SimpleNamespace(negative_triggers=["收入"], positive_triggers=["科研"],
                              speaking_style="克制", reaction_chain=["停顿", "缩短回答", "明确拒绝"],
                              emotional_baseline=5.0)
    evaluator = EmotionEvaluator()
    low = MentorEmotionState(baseline=5.0, value=1.5)

    clarification = evaluator.evaluate("刚才没说清楚，我的意思是问考研流程", persona, low, 1)
    assert clarification.kind == "recovery" and clarification.category == "clarification"
    recovered = evaluator.apply(low, clarification, 1)
    assert 1.5 < recovered.value <= NEUTRAL_VALUE

    reassurance = evaluator.evaluate("你别紧张，我没有别的意思", persona, low, 2)
    assert reassurance.kind == "recovery" and reassurance.category == "reassurance"
    assert label_for(3.0) == "警惕/烦躁"
    assert label_for(9.0) == "兴奋/投入"


def test_emotion_decays_toward_baseline_only_on_idle_turns():
    state = MentorEmotionState(baseline=5.0, value=2.0, turn_index=1)
    # 相邻轮次连续发言不衰减。
    assert decay_toward_baseline(state, 2) is state
    # 跳过 2 轮后按指数向基线回落：5 + (2-5) * 0.75^2 = 3.31。
    decayed = decay_toward_baseline(state, 4)
    assert decayed.value == pytest.approx(3.31)
    # 不改写入参，也不提前推进“最后更新轮次”。
    assert state.value == 2.0 and decayed.turn_index == 1
    # 已在基线的状态无需衰减。
    calm = MentorEmotionState(baseline=6.0)
    assert decay_toward_baseline(calm, 9) is calm


def test_idle_decay_is_recorded_in_emotion_trace():
    class Provider:
        cost_per_1k_tokens_usd = 0
        confidence = .95

        def generate(self, messages, **_):
            text = json.dumps([{"text": "可以先比较各专业培养方案。", "topic": "pathway"}],
                              ensure_ascii=False)
            return LLMResponse(text=text, provider_name="fixture", model_id="fixture",
                               confidence=self.confidence, confidence_source="token_logprob",
                               usage=TokenUsage(total_tokens=120))

    service = DomesticMVP(registry=ModelRegistry({"fixture": Provider()}, {}, "fixture"),
                          retrieve=lambda query, persona: [])
    profile = StudentProfileState(school_tier="双非", major="统计", grade="大四",
                                  avg_score=82, target_paths=["考研"])
    world = SharedWorldModel(session_id="decay", profile=profile)
    world.turn_count = 3
    # 模拟导师上次在第 0 轮发言后情绪偏低，本轮之前已空闲 2 轮。
    world.mentor_emotions = {role_id: MentorEmotionState(baseline=5.0, value=2.0, turn_index=0)
                             for role_id in service.personas.mentors}
    result = service.run("我想跨考", world, SharedCausalGraph(), "UTT_d")

    trace = world.emotion_trace[-1]
    assert result.debug_meta["mentor"] == trace["role_id"]
    assert trace["decay"] == {"from": 2.0, "to": 3.31, "idle": 2}
    assert trace["before"] == pytest.approx(3.31)
    assert result.debug_meta["emotion"]["decay"] == trace["decay"]


def test_emotion_strategy_shrinks_detail_and_flags_boundary_when_low():
    persona = SimpleNamespace(negative_triggers=["收入"], positive_triggers=["科研"],
                              speaking_style="克制", reaction_chain=["停顿", "缩短回答", "明确拒绝"],
                              emotional_baseline=5.0)

    calm = strategy_for(persona, MentorEmotionState(baseline=5.0), 1)
    assert calm.detail_level == 3 and not calm.clarify_first and not calm.boundary_notice

    low = strategy_for(persona, MentorEmotionState(baseline=5.0, value=0.2), 1)
    assert low.stage == "明确拒绝"
    assert low.detail_level == 1
    assert low.clarify_first and low.boundary_notice


def test_emotion_quality_scores_direction_and_recovery():
    records = [
        {"baseline": 5.0, "before": 5.0, "after": 3.2, "kind": "negative"},
        {"baseline": 5.0, "before": 3.2, "after": 3.5, "kind": "positive"},
        {"baseline": 5.0, "before": 3.5, "after": 4.4, "kind": "recovery"},
        {"baseline": 5.0, "before": 4.4, "after": 4.4, "kind": "neutral"},
    ]
    report = emotion_quality(records)
    assert report["turns"] == 4
    assert report["boundary_rate"] == 1.0
    assert report["direction_rate"] == 1.0
    assert report["recovery_rate"] == 1.0
    assert report["mean_deviation"] == pytest.approx((1.8 + 1.5 + 0.6 + 0.6) / 4, abs=1e-3)
    assert all(report["passed"].values())

    broken = [
        {"baseline": 5.0, "before": 5.0, "after": 5.4, "kind": "negative"},
        {"baseline": 5.0, "before": 4.0, "after": 5.6, "kind": "recovery"},
    ]
    report = emotion_quality(broken)
    assert report["direction_rate"] == 0.0 and report["recovery_rate"] == 0.0
    assert not report["passed"]["direction_rate"]


def test_emotion_baseline_is_personalized_and_recovery_targets_it():
    persona = SimpleNamespace(negative_triggers=["收入"], positive_triggers=[],
                              speaking_style="克制", reaction_chain=["停顿", "缩短回答", "明确拒绝"],
                              emotional_baseline=6.0)
    evaluator = EmotionEvaluator()
    # 新会话从人物自身基线起算，而不是固定中性 5。
    state = MentorEmotionState(baseline=persona.emotional_baseline)
    assert state.value == 6.0

    negative = evaluator.evaluate("你一个月收入多少？", persona, state, 1)
    dropped = evaluator.apply(state, negative, 1)
    assert dropped.value < 6.0

    apology = evaluator.evaluate("抱歉，我不该问这些", persona, dropped, 2)
    recovered = evaluator.apply(dropped, apology, 2)
    assert dropped.value < recovered.value <= 6.0


def test_recovery_speed_is_personalized_by_behavioral_params():
    def persona(**params):
        return SimpleNamespace(speaking_style="克制", reaction_chain=["停顿", "缩短回答", "明确拒绝"],
                               emotional_baseline=5.0, positive_triggers=[], negative_triggers=[],
                               behavioral_params=params)

    evaluator = EmotionEvaluator()
    event = EmotionEvent(kind="recovery", intensity=0.6, category="apology")
    low = MentorEmotionState(baseline=5.0, value=1.0)
    fast = evaluator.apply(low, event, 1, persona=persona(情绪稳定性=9, 耐心=8, 戒备=2))
    slow = evaluator.apply(low, event, 1, persona=persona(情绪稳定性=2, 耐心=3, 戒备=9))
    # 稳定且低戒备的人物回弹更多，戒备高的人物保持更久。
    assert low.value < slow.value < fast.value < 5.0
    # 未配置行为参数时沿用原速率 0.3 + 0.5 * 强度。
    assert evaluator.apply(low, event, 1).value == pytest.approx(1.0 + 4 * (0.3 + 0.5 * 0.6))
    # 强度再高也只回到基线，不会越过。
    strong = EmotionEvent(kind="recovery", intensity=1.0, category="apology")
    assert evaluator.apply(low, strong, 1, persona=persona(情绪稳定性=10, 耐心=10, 戒备=1)).value == 5.0
    # 剩余差距低于阈值时直接判定恢复完成，避免无限逼近基线。
    nearly = MentorEmotionState(baseline=5.0, value=4.98)
    assert evaluator.apply(nearly, strong, 1).value == 5.0


def test_long_term_mood_drifts_slowly_and_moves_recovery_target():
    persona = SimpleNamespace(negative_triggers=["收入"], positive_triggers=["科研"],
                              speaking_style="克制", reaction_chain=["停顿", "缩短回答", "明确拒绝"],
                              emotional_baseline=5.0)
    evaluator = EmotionEvaluator()
    state = MentorEmotionState(baseline=5.0)
    calm = EmotionEvent(kind="neutral", intensity=0.0, category="none")
    for turn in range(1, 6):
        event = evaluator.evaluate("你收入多少？", persona, state, turn)
        state = evaluator.apply(state, event, turn)
        assert -MOOD_LIMIT <= state.mood_offset <= MOOD_LIMIT
    # 连续负向只带来缓慢漂移，不会一步见底。
    assert -0.5 < state.mood_offset < -0.2
    assert state.effective_baseline < 5.0
    # 恢复目标随长期 mood 下移：目标 4.0、起点 2.0、速率 0.8 → 3.6。
    low = MentorEmotionState(baseline=5.0, value=2.0, mood_offset=-1.0)
    apology = EmotionEvent(kind="recovery", intensity=1.0, category="apology")
    recovered = evaluator.apply(low, apology, 2)
    assert recovered.value == pytest.approx(3.6)
    assert recovered.value <= low.effective_baseline
    # 平静轮次让长期 mood 逐步回收到 0 附近。
    for turn in range(6, 40):
        state = evaluator.apply(state, calm, turn)
    assert state.mood_offset > -0.05


def test_repeat_boost_saturates_instead_of_growing_linearly():
    assert repeat_boost(0) == 0
    assert repeat_boost(1) == pytest.approx(0.15)
    assert repeat_boost(2) == pytest.approx(0.225)
    # 边际增量单调递减，整体始终低于渐近上限。
    steps = [repeat_boost(i) - repeat_boost(i - 1) for i in range(1, 6)]
    assert all(a > b for a, b in zip(steps, steps[1:]))
    assert 0.44 < repeat_boost(100) < 0.45

    persona = SimpleNamespace(speaking_style="克制", reaction_chain=["停顿", "缩短回答", "明确拒绝"],
                              emotional_baseline=5.0, positive_triggers=[], negative_triggers=[])
    evaluator = EmotionEvaluator()
    intensities = []
    for repeats in (0, 1, 2, 10):
        state = MentorEmotionState(baseline=5.0, probe_counts={"privacy": repeats})
        intensities.append(evaluator.evaluate("你一个月收入多少？", persona, state, repeats + 1).intensity)
    # privacy 基础强度 0.6：第 10 次重复只到 0.975，而线性叠加会直接顶满 1.0。
    assert intensities[-1] == pytest.approx(0.975)
    assert intensities == sorted(intensities) and len(set(intensities)) == 4


def test_reaction_depth_is_relative_to_persona_baseline():
    persona = SimpleNamespace(negative_triggers=["收入"], positive_triggers=[],
                              speaking_style="", reaction_chain=["停顿", "缩短回答", "明确拒绝"],
                              emotional_baseline=6.0)
    assert reaction_probabilities(persona, MentorEmotionState(baseline=6.0), 0) == {"": 1.0}
    # 基线 6 的人物在 5.5 时已低于自身基线，应进入反应链，而不是按固定 5 判定为平静。
    drifted = MentorEmotionState(baseline=6.0, value=5.5)
    probs = reaction_probabilities(persona, drifted, 0)
    assert probs.get("", 0.0) < 1.0 and probs.get("停顿", 0.0) > 0.0


def test_behavioral_params_modulate_intensity_and_reaction_tendency():
    def persona(**params):
        return SimpleNamespace(negative_triggers=["收入"], positive_triggers=[],
                               speaking_style="", reaction_chain=["停顿", "缩短回答", "明确拒绝"],
                               emotional_baseline=5.0, behavioral_params=params)

    guarded = persona(戒备=9, 情绪稳定性=2, 攻击性=8, 耐心=2, 表现性=8)
    calm = persona(戒备=1, 情绪稳定性=9, 攻击性=1, 耐心=9, 表现性=1)
    evaluator = EmotionEvaluator()
    state = MentorEmotionState(baseline=5.0)

    hot = evaluator.evaluate("你一个月收入多少？", guarded, state, 1)
    cold = evaluator.evaluate("你一个月收入多少？", calm, state, 1)
    assert hot.intensity > cold.intensity

    hot_probs = reaction_probabilities(guarded, state, 1)
    calm_probs = reaction_probabilities(calm, state, 1)
    assert sum(hot_probs.values()) == pytest.approx(1.0, abs=1e-3)
    assert hot_probs.get("", 0.0) < calm_probs.get("", 1.0)
    assert hot_probs.get("停顿", 0.0) > 0.0

    bottom = MentorEmotionState(baseline=5.0, value=0.0)
    assert reaction_probabilities(guarded, bottom, 2) == {"明确拒绝": 1.0}


def test_mentor_layers_and_adaptive_state_are_validated():
    from collab_mas.mvp_personas import FIXED_FIELDS, STABLE_FIELDS, PersonaDirectory

    root = Path(__file__).resolve().parents[1] / "configs" / "personas"
    directory = PersonaDirectory(root)
    assert directory.mentors
    for mentor in directory.mentors.values():
        layers = mentor.validates_layers()
        assert layers == {"fixed": sorted(FIXED_FIELDS), "stable": sorted(STABLE_FIELDS)}
        assert mentor.layers()["fixed"]["role_id"] == mentor.role_id
        assert set(mentor.behavioral_params) <= set(BEHAVIOR_KEYS)
    assert not set(FIXED_FIELDS) & set(STABLE_FIELDS)

    state = MentorEmotionState(value=3.0)
    assert state.label == "警惕/烦躁"


def test_persona_pipeline_over_real_consultations_is_reproducible():
    path = "artifacts/mvp/domestic/data/consultations.jsonl"
    corpus = build_corpus(path)
    assert len(corpus.persons) >= 100 and len(corpus.codes) > len(corpus.persons) * 0.5

    report = run_pipeline(path, total_personas=10, seed=7)
    assert report["corpus"]["persons"] == len(corpus.persons)
    assert report["corpus"]["unique_codes"] > 10
    assert len(report["personas"]) == 10
    assert sum(cluster["quota"] for cluster in report["clusters"]) == 10
    assert report["evidence_chain"]["ok"], report["evidence_chain"]["broken"]
    for persona in report["personas"]:
        assert persona["claims"] and all(claim["quote"] for claim in persona["claims"])
        assert set(persona["fields"]) == set(persona["schema_fields"])
    assert 0.0 <= report["quality"]["DP.P"] <= 1.0
    assert report["quality"]["SV"] == 1.0

    repeat = run_pipeline(path, total_personas=10, seed=7)
    assert [p["theme_ids"] for p in repeat["personas"]] == [p["theme_ids"] for p in report["personas"]]


def test_component_catalog_registers_all_32_components_without_fabrication():
    assert len(COMPONENTS_32) == 32
    assert len(COMPONENT_MAP) == 32
    assert len(CODED_COMPONENTS) == 31
    assert COMPONENT_MAP["name"].coded is False
    assert sum(1 for c in COMPONENTS_32 if c.coded) == 31
    assert {group: sum(1 for c in COMPONENTS_32 if c.group == group) for group in GROUP_LABELS} == {
        "personal": 9, "personality": 9, "relational": 6, "motivational": 3, "capability": 5,
    }
    catalog = component_catalog()
    assert catalog["total"] == 32 and catalog["coded"] == 31
    assert sum(len(group["items"]) for group in catalog["groups"].values()) == 32
    assert COMPONENT_MAP["negative_triggers"].extraction_key == "emotion_negative"


def test_evolution_keeps_persistent_states_and_allows_empty_years():
    study = LifeEvent("study", "继续教育", "education", annual_probability=1.0,
                      duration_years=3,
                      requires=(("education", "eq", "本科"),),
                      start_changes=(("education", "硕士在读"),),
                      end_changes=(("education", "硕士"),))
    never = LifeEvent("never", "永不触发", "life", annual_probability=0.0,
                      start_changes=(("location", "不会发生"),))
    source = {"persona_id": "P1", "components": {"name": "张三", "skills": "旧技能"}}

    result = evolve_persona(source, 4, seed=11, initial_state={"education": "本科"},
                            events=(study, never))

    assert source["components"] == {"name": "张三", "skills": "旧技能"}
    starts = [e for e in result["event_log"] if e["key"] == "study" and e["phase"] == "start"]
    ends = [e for e in result["event_log"] if e["key"] == "study" and e["phase"] == "end"]
    assert len(starts) == 1 and len(ends) == 1
    assert all(entry["key"] != "never" for entry in result["event_log"])
    assert result["event_log"][-1]["year"] == 3
    # 持续事件跨年保留，直到结束年份才清理。
    assert result["snapshots"][0]["state"]["active_states"]["study"]["remaining"] == 2
    assert result["snapshots"][1]["state"]["active_states"]["study"]["remaining"] == 1
    assert "study" not in result["snapshots"][2]["state"]["active_states"]
    # 允许整年没有事件。
    assert result["snapshots"][3]["events"] == []
    assert result["snapshots"][3]["state"]["education"] == "硕士"
    assert result["final_state"] == result["snapshots"][-1]["state"] | {
        "history": result["history"]}


def test_evolution_is_reproducible_and_respects_annual_update_whitelist():
    base = {"persona_id": "P2", "components": {"big_five_extraversion": "内向", "skills": "旧技能"}}
    first = evolve_persona(base, 6, seed=7)
    second = evolve_persona(base, 6, seed=7)
    assert first["event_log"] == second["event_log"]
    assert first["snapshots"] == second["snapshots"]

    def updater(persona, year, state, events):
        return {"skills": f"第{year}年技能", "goal": "完成学业",
                "big_five_extraversion": "外向", "like": "冒险"}

    evolved = evolve_persona(base, 2, seed=3, updater=updater)
    last = evolved["snapshots"][-1]
    assert last["persona"]["components"]["skills"] == "第2年技能"
    assert last["persona"]["components"]["goal"] == "完成学业"
    assert last["persona"]["components"]["big_five_extraversion"] == "内向"
    assert "like" not in last["persona"]["components"]
    assert set(last["rejected_updates"]) == {"big_five_extraversion", "like"}
    assert last["state"]["age"] == 24
    assert last["persona"]["components"]["age"] == "24"


def test_evolution_reports_parameter_sources_and_consistency():
    result = evolve_persona({"persona_id": "P4", "components": {}}, 5, seed=13,
                            initial_state={"age": 21})
    assert result["consistency"]["ok"] is True
    assert result["consistency"]["checked_years"] == 5
    params = {item["key"]: item for item in result["event_parameters"]}
    assert params["graduate"]["annual_probability"] == 0.9
    # 概率来源必须标注为先验，避免被误当成访谈证据。
    assert all(item["source"].startswith("prior") for item in params.values())
    assert [snap["state"]["age"] for snap in result["snapshots"]] == [22, 23, 24, 25, 26]

    tampered = copy.deepcopy(result)
    tampered["snapshots"][1]["state"]["age"] = 99
    tampered["snapshots"][2]["year"] = 10
    report = check_consistency(tampered["snapshots"], tampered["event_log"], 5)
    codes = {item["code"] for item in report["violations"]}
    assert not report["ok"]
    assert {"age_jump", "year_not_continuous"} <= codes


def test_evolution_snapshot_maps_to_interview_payload():
    evolved = evolve_persona({"persona_id": "P3", "components": {},
                              "emotion_profile": {"reaction_chain": ["停顿", "确认"]}}, 2, seed=5)
    entry = evolved["snapshots"][-1]
    snapshot = PersonaYearSnapshot.from_evolution(entry)
    assert snapshot.year == entry["year"]
    assert snapshot.persona_id == "P3"
    assert snapshot.state == entry["state"]
    assert snapshot.components["age"] == str(entry["state"]["age"])
    assert snapshot.emotion_profile["reaction_chain"] == ["停顿", "确认"]
    assert snapshot.summary() == {"year": entry["year"], "persona_id": "P3", "mentor_id": ""}
