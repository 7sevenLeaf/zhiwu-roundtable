"""Regression tests for v3.0.1:
1. Calm decision-weighing ("纠结于出国读研究生还是考研考华五") MUST NOT trigger heavy sadness therapy mode.
2. Non-first mentors (panel_index >= 1) skip repetitive emotional comfort; cheesy therapy clichés are banned & caught by Self-Refine critic.
3. Explicit undergraduate claim at a vocational college ("辽宁职业技术学院本科生") prompts CHSI degree verification instead of blindly ordering 专升本/同等学力.
4. WebSearchAgent strictly enforces total_budget_s even when underlying search sockets hang.
5. Roundtable loop reserves sufficient deadline (>=180s for multi-mentor sessions) and skips Self-Refine when remaining time < 35s so Mentor 3 never starves into timeout.
"""
from __future__ import annotations

import time

from collab_mas.collaboration.admissions_hierarchy import (
    assess_tier_gap,
    build_admissions_reality_facts,
    critique_mentor_draft,
)
from collab_mas.models import LLMResponse, ModelRegistry, TokenUsage
from collab_mas.mvp import DomesticMVP
from collab_mas.persona_lab.four_dim_emotion import FourDimEmotionEngine
from collab_mas.retrieval.web_search_bot import WebSearchAgent
from collab_mas.substrate.causal_graph import SharedCausalGraph
from collab_mas.substrate.world_model import SharedWorldModel


def test_calm_decision_word_does_not_trigger_sadness_therapy():
    engine = FourDimEmotionEngine()
    msg = "我是辽宁职业技术学院本科生，目前大二上学期，绩点3.2，现在纠结于出国读研究生还是考研考华五"
    res = engine.score_text(msg)
    assert res.dominant == "neutral"
    assert res.triggered is False
    assert "不要灰心丧气" in res.mentor_directive
    assert "理解你现在的心情" in res.mentor_directive
    assert "先帮其减压" not in res.mentor_directive

    # Even when genuine sadness IS triggered, Mentor 2/3 must skip repetitive emotional comfort
    sad_res = engine.score_text("二战失利后真的太迷茫了，整个人快崩溃了，感觉很绝望")
    assert sad_res.dominant == "sadness"
    d_m2 = engine.render_mentor_directive(
        dominant=sad_res.dominant,
        scores=sad_res.scores,
        intensity=sad_res.intensity,
        qa_entry=sad_res.qa_mapping,
        panel_index=1,
        panel_size=3,
    )
    assert "跳过情绪安抚" in d_m2
    assert "肯定其已有付出" not in d_m2


def test_explicit_undergrad_at_vocational_college_and_cliche_critic():
    msg = "我是辽宁职业技术学院本科生，目前大二上学期，绩点3.2，现在纠结于出国读研究生还是考研考华五"
    ctx = {
        "background_school": "辽宁职业技术学院",
        "school_tier": "高职专科/职业技术学院",
        "grade": "大二",
        "gpa": 3.2,
        "target_tier_groups": ["华五"],
    }
    gap = assess_tier_gap("辽宁职业技术学院", "", [], ["华五"], raw_message=msg)
    assert gap["bg_claims_undergrad"] is True
    assert gap["feasibility"] == "extreme_unrealistic_gap"

    facts, _ = build_admissions_reality_facts(ctx, msg)
    assert "学信网" in facts
    assert "切勿在未核实前直接武断命令" in facts

    # Critic catches cheesy therapy-speak opener
    issues_cliche = critique_mentor_draft(
        "你现在的情况确实挺让人担心的，但也不要灰心丧气啊。理解你现在的心情了，面对这样的情况感觉很挫败也很迷茫吧？建议你先核实学信网再做考研规划。",
        context_memory=ctx,
        raw_message=msg,
    )
    assert any("廉价情感安慰" in x for x in issues_cliche)

    # Critic catches unconditionally ordering 专升本/同等学力 when student explicitly claimed 本科生
    issues_zsb = critique_mentor_draft(
        "你现在想要直接冲击华五难度很大，因为它们不接收同等学力的学生。建议你先参加专升本考试，争取获得一个全日制本科学位，然后再准备考研。",
        context_memory=ctx,
        raw_message=msg,
    )
    assert any("自述是本科生" in x for x in issues_zsb)

    # Critic catches "华五" mistaken for 华中科技大学 / 华中五大名校
    issues_huawu = critique_mentor_draft(
        "你现在冲刺华中五大名校或者华中科技大学（简称“华五”）难度非常大，建议先确认学信网全日制本科学历后再做决定。",
        context_memory=ctx,
        raw_message=msg,
    )
    assert any("华东五校" in x for x in issues_huawu)

    # Clean, factual, verification-aware reply passes critic with zero issues
    clean_reply = (
        "先确认一件事：辽宁职业技术学院以高职专科为主，你提到自己是本科生，建议先在学信网核实毕业证是否属于全日制本科+学位证。"
        "若确认是全日制本科可直接参加统考，无需专升本；但直接冲华五在统考竞争和复试背景上劣势很大，大二上绩点3.2建议同步评估公办双非保护一志愿院校与海外硕的院校List及预算。"
    )
    assert critique_mentor_draft(clean_reply, context_memory=ctx, raw_message=msg) == []


def test_web_search_strictly_enforces_total_wall_clock_budget():
    def _slow_backend(query: str, max_results: int, timeout_s: float) -> list[dict[str, str]]:
        time.sleep(5.0)
        return [{"title": "迟到的结果", "url": "https://example.edu.cn/1", "snippet": "很慢的响应"}]

    bot = WebSearchAgent(
        enabled=True,
        per_query_timeout_s=5.0,
        total_budget_s=1.5,
        search_backend=_slow_backend,
    )
    t0 = time.monotonic()
    items, summary = bot.search_for_roundtable(
        message="我是辽宁职业技术学院本科生，目前大二上学期，绩点3.2，现在纠结于出国读研究生还是考研考华五",
        profile=None,
        world=None,
    )
    elapsed = time.monotonic() - t0
    assert elapsed < 3.0, f"WebSearchAgent exceeded total_budget_s wall-clock cap: {elapsed:.2f}s"
    assert summary["triggered"] is True
    assert items == []


def test_roundtable_self_refine_skips_when_time_tight_so_mentor_3_completes():
    """When remaining time is tight (<35s), Mentor 1/2 skip extra Self-Refine call so Mentor 3 never times out."""

    class _CountingProvider:
        cost_per_1k_tokens_usd = 0.0

        def __init__(self):
            self.calls = 0

        def generate(self, messages, **kwargs):
            self.calls += 1
            # Return distinct drafts per mentor with a cheesy cliché that WOULD trigger Self-Refine if ample time remained
            drafts = [
                "不要灰心丧气，先确认学信网是否全日制本科，若属于全日制本科可直接统考，再对比考研与出国时间线。",
                "不要灰心丧气，华五计算机竞争极其激烈，大二上绩点3.2需要把公办双非保护一志愿院校作为务实梯度。",
                "不要灰心丧气，本学期先把核心课GPA拉高到3.5以上，寒暑假补齐算法项目和雅思基础再做最终拍板。",
            ]
            text = drafts[(self.calls - 1) % len(drafts)]
            return LLMResponse(
                text=text,
                provider_name="count_mock",
                model_id="count_mock",
                confidence=0.80,
                confidence_source="heuristic",
                usage=TokenUsage(total_tokens=60),
            )

    provider = _CountingProvider()
    service = DomesticMVP(
        registry=ModelRegistry({"count_mock": provider}, {}, "count_mock"),
        retrieve=lambda q, p: [],
    )
    world = SharedWorldModel(session_id="s_tight_budget")
    world.mentor_ids = ["PathwayStrategyAgent", "AcademicPositioningAgent", "CompetencyCoachingAgent"]

    # Explicit short test deadline (10s < 15s honored verbatim -> remaining < 35s -> Self-Refine skipped!)
    res = service.run_roundtable_loop(
        "我是辽宁职业技术学院本科生，目前大二上学期，绩点3.2，现在纠结于出国读研究生还是考研考华五",
        world,
        graph=SharedCausalGraph(),
        utterance_id="U_TIGHT",
        deadline=time.monotonic() + 10.0,
        max_rounds=1,
    )
    # All 3 mentors complete in 3 calls without wasting extra Self-Refine calls or timing out Mentor 3!
    assert provider.calls == 3
    assert "模型本轮生成超时" not in res.final_reply
    speakers = {s.speaker for s in res.segments}
    assert len(speakers) == 3
