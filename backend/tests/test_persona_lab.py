import json
from types import SimpleNamespace

import numpy as np
import pytest

from collab_mas.models.base import LLMResponse, TokenUsage
from collab_mas.models.registry import ModelRegistry
from collab_mas.mvp import DomesticMVP
from collab_mas.persona_lab.clustering import cosine_silhouette, l2_normalize, spherical_kmeans
from collab_mas.persona_lab.codebook import induce_themes, merge_codes, similarity, status_matrix
from collab_mas.persona_lab.compatibility import find_conflicts, is_compatible
from collab_mas.persona_lab.corpus import THEME_OF, build_corpus
from collab_mas.persona_lab.distribution import (
    ClusterStats,
    adaptive_schema,
    allocate_quota,
    compute_cluster_stats,
    sample_persona,
)
from collab_mas.persona_lab.emotion import (
    EmotionEvaluator,
    MentorEmotionState,
    label_for,
    reaction_stage,
    render_guidance,
)
from collab_mas.persona_lab.pipeline import run_pipeline
from collab_mas.persona_lab.quality import (
    claim_groundedness,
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
from collab_mas.substrate.world_model import SharedWorldModel, StudentProfileState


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
    assert "PathwayStrategyAgent" in world.mentor_emotions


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
