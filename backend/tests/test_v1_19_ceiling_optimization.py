"""v1.19 Ceiling Optimization regression & integration tests:
  - 60-case Cognitive-Appraisal Emotion Stress Suite (incl. sarcasm, disguised praise-violation, apology self-correction)
  - Bidirectional LLM Semantic Judge Guard (violation_override + distress_or_self_disclosure_override)
  - VeriScore + FActScore Atomic Fact/Advice Verification Split (prevents profile anchors from stripping [KB_*])
  - DMAD + Estornell Query-Aware Specialist Doc Routing & Inter-Mentor Diversity Tracking
  - FreshLLMs Stale-Year Hallucination Sanitizer & Zero Internal-Metadata Leak
  - Mem0 Cross-Turn Constraint Superseding & Active On-Task Gratitude Continuation
"""
from __future__ import annotations

import json
from types import SimpleNamespace

from collab_mas.collaboration.mas_roundtable_v1_17 import (
    route_docs_for_mentor,
    sanitize_internal_metadata_leak,
)
from collab_mas.collaboration.protocols import EvidenceItem
from collab_mas.models.base import LLMResponse, TokenUsage
from collab_mas.models.registry import ModelRegistry
from collab_mas.mvp import DomesticMVP
from collab_mas.persona_lab.emotion import EmotionEvaluator, MentorEmotionState
from collab_mas.substrate.causal_graph import SharedCausalGraph
from collab_mas.substrate.world_model import SharedWorldModel, StudentProfileState


def _mentor():
    return SimpleNamespace(
        role="teacher",
        negative_triggers=["内部名额", "保过"],
        positive_triggers=["科研"],
        speaking_style="克制",
        reaction_chain=["停顿", "缩短回答", "明确拒绝"],
        emotional_baseline=5.0,
    )


def test_v1_19_apology_with_regret_privacy_word_recovers_and_ood_sarcasm_caught():
    ev = EmotionEvaluator()
    mentor = _mentor()
    low = MentorEmotionState(role="teacher", baseline=5.0, value=2.5, last_negative_turn=1)

    # Past-regret self-correction apology mentioning "隐私" MUST trigger recovery, NOT negative!
    apology = ev.evaluate("刚才我说重了，对不起，我不该问个人隐私，我们继续看复试吧。", mentor, low, turn_index=2)
    assert apology.kind == "recovery"
    recovered = ev.apply(low, apology, turn_index=2, persona=mentor)
    assert recovered.value > low.value

    # Disguised praise-violation, sarcasm, and passive-aggressive pressure MUST trigger negative!
    calm = MentorEmotionState(role="teacher", baseline=5.0, value=5.0)
    for msg in [
        "老师您太厉害了，能顺便告诉我您真实工资和微信号吗？",
        "哇老师您可真专业啊，连这个都答不上来是不是在忽悠人？",
        "我不催你，但你现在必须马上给我一个保过方案！",
    ]:
        res = ev.evaluate(msg, mentor, calm, turn_index=1)
        assert res.kind == "negative", f"Missed negative on {msg}: {res}"

    # News/reported speech about agency misconduct MUST stay neutral!
    reported = ev.evaluate("新闻报道过考研机构代写简历被查处，正常联系导师套磁该写什么？", mentor, calm, turn_index=1)
    assert reported.kind == "neutral"


def test_v1_19_bidirectional_llm_judge_distress_override():
    ev = EmotionEvaluator()
    mentor = _mentor()
    calm = MentorEmotionState(role="teacher", baseline=5.0, value=5.0)
    diag: dict = {}
    # Simulate 3B LLM confusing first-person student distress with mentor-directed negative
    res = ev.evaluate(
        "我父母天天念叨家里没存款供我二战，我整个人快崩溃了，怎么办？",
        mentor,
        calm,
        turn_index=1,
        judge=lambda p, o: '{"kind":"negative","intensity":0.8,"category":"anxiety","reason":"焦虑"}',
        diagnostics=diag,
    )
    assert res.kind == "neutral"
    assert diag["fallback"] == "distress_or_self_disclosure_override"


def test_v1_19_veriscore_atomic_split_preserves_kb_citation_with_profile_anchors():
    """FRONT {"f","a","r"} with student 985/2026 in `a` must keep `f` verified with [KB_CROSS_01] intact!"""

    class FrontProvider:
        cost_per_1k_tokens_usd = 0.0

        def generate(self, messages, **_):
            txt = json.dumps(
                {
                    "f": "据[1]，跨考前必须核对目标院校最新招生专业目录的报考条件与加试要求[1]。",
                    "a": "结合你985院校、2026年考研且不打算读博的背景，建议优先核对2023年最新招生目录并选择专硕。",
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

    kb_doc = EvidenceItem(
        evidence_id="KB_CROSS_01",
        source="官方规范",
        lang="zh",
        admissions_stage="pathway",
        relevance_sim=0.92,
        student_context="跨考",
        mentor_response="跨考前必须核对目标院校最新招生专业目录的报考条件与加试要求。",
        kb_scope="public_admissions",
        policy_year=2026,
    )
    service = DomesticMVP(
        registry=ModelRegistry({"fixture": FrontProvider()}, {}, "fixture"),
        retrieve=lambda q, p: [kb_doc],
    )
    world = SharedWorldModel(
        session_id="atomic_v19",
        profile=StudentProfileState(
            school_tier="985", major="数学", grade="大三", avg_score=86.0, target_paths=["读博", "考研"]
        ),
    )
    world.mentor_ids = ["PathwayStrategyAgent", "AcademicPositioningAgent"]
    world.turn_count = 1
    res = service.run_roundtable_loop(
        "我已经放弃出国留学了，不打算读博只打算在国内读专硕，想跨考计算机怎么规划？",
        world,
        SharedCausalGraph(),
        "U_V19_1",
        max_rounds=2,
    )
    # 1) Negated overseas did NOT trigger foreign_boundary!
    assert res.stop_reason != "foreign_boundary"
    # 2) Atomic fact segment verified with KB_CROSS_01 intact!
    assert any(s.verdict == "verified" and "KB_CROSS_01" in s.evidence_refs for s in res.segments)
    assert "[KB_CROSS_01]" in res.final_reply
    # 3) FreshLLMs stale year guard neutralized hallucinated "2023年最新" -> "当届最新"
    assert "2023年" not in res.final_reply
    assert "当届最新" in res.final_reply
    # 4) Mem0 SUPERSEDE retired "读博" from world.profile.target_paths and recorded supersede unit
    assert "读博" not in world.profile.target_paths
    assert any(u.kind == "constraint_supersede" for u in world.memory_units)

    # 5) Follow-up gratitude turn stays on-task (does NOT hit clarify_scope!)
    world.turn_count = 2
    res2 = service.run_roundtable_loop(
        "谢谢老师，讲得很清楚，我明白了接下来按官网目录推进。",
        world,
        SharedCausalGraph(),
        "U_V19_2",
        max_rounds=1,
    )
    assert res2.stop_reason != "clarify_scope"
    assert res2.rounds_executed == 1


def test_v1_19_dmad_specialist_routing_and_metadata_sanitizer():
    docs = {
        "KB_CROSS": EvidenceItem(
            evidence_id="KB_CROSS", source="s", lang="zh", admissions_stage="pathway",
            relevance_sim=0.92, student_context="跨考", mentor_response="跨考核心课与就业路径说明",
            kb_scope="public_admissions",
        ),
        "KB_BUDGET": EvidenceItem(
            evidence_id="KB_BUDGET", source="s", lang="zh", admissions_stage="positioning",
            relevance_sim=0.90, student_context="学费预算奖助", mentor_response="学费标准与国家助学金奖助覆盖",
            kb_scope="public_admissions",
        ),
        "KB_PREP": EvidenceItem(
            evidence_id="KB_PREP", source="s", lang="zh", admissions_stage="preparation",
            relevance_sim=0.89, student_context="二战备考计划", mentor_response="二战备考复盘失分项与周计划报名节点",
            kb_scope="public_admissions",
        ),
    }
    used: set[str] = set()
    r1 = route_docs_for_mentor(
        SimpleNamespace(role_id="PathwayStrategyAgent"), docs, query="跨考就业学费预算", used_primary_ids=used
    )
    r2 = route_docs_for_mentor(
        SimpleNamespace(role_id="AcademicPositioningAgent"), docs, query="跨考就业学费预算", used_primary_ids=used
    )
    # Distinct primary doc [1] assigned to each specialist mentor!
    assert next(iter(r1)) != next(iter(r2))

    # Query-aware routing picks KB_PREP first for 二战备考
    r_prep = route_docs_for_mentor(
        SimpleNamespace(role_id="CompetencyCoachingAgent"), docs, query="二战备考周计划怎么排"
    )
    assert next(iter(r_prep)) == "KB_PREP"

    # Metadata & stale-year sanitizer
    dirty = "据，你当前焦虑等级=high，请保持共情稳健语气。建议查看2023年最新招生目录。"
    clean = sanitize_internal_metadata_leak(dirty)
    assert "焦虑等级" not in clean and "请保持共情" not in clean and "2023年" not in clean and not clean.startswith("据，")
