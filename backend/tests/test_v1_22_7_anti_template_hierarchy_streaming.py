"""v1.22.7 Tests:
1. 7-Tier Chinese University Hierarchy & Admissions Domain Realism (辽宁职业技术学院 / 三里屯大专 -> 华五/耶鲁).
2. Zero Pre-Written Mentor Reply Templates in mas_roundtable_v1_17.py!
3. Self-Refine Critique-and-Regenerate (NeurIPS 2023) without falling back to hardcoded templates.
4. Real Token-by-Token SSE Streaming (`mentor_token_start`, `mentor_token`, `mentor_token_reset`) & Diversity.
5. Junk web snippet filter (`wenda.so.com` empty metadata & `ai.so.com`).
"""
from __future__ import annotations

from pathlib import Path

from collab_mas.collaboration.admissions_hierarchy import (
    assess_tier_gap,
    build_admissions_reality_facts,
    classify_university_tier,
    critique_mentor_draft,
)
from collab_mas.collaboration.context_memory_bot import ContextMemoryBot
from collab_mas.collaboration.query_decomposer import decompose_compound_query
from collab_mas.models import LLMResponse, ModelRegistry, TokenUsage
from collab_mas.mvp import DomesticMVP
from collab_mas.retrieval.web_search_bot import _is_query_relevant
from collab_mas.substrate.causal_graph import SharedCausalGraph
from collab_mas.substrate.world_model import SharedWorldModel


def test_v1_22_7_seven_tier_university_hierarchy_and_vocational_realism():
    # T7 Vocational / Junior College MUST NOT be classified as 双非一本 or 985!
    ln = classify_university_tier("辽宁职业技术学院")
    assert ln.tier_code == "T7_VOCATIONAL"
    assert ln.is_vocational is True
    assert ln.has_baoyan is False
    assert ln.has_master_point is False

    dz = classify_university_tier("北京三里屯大专")
    assert dz.tier_code == "T7_VOCATIONAL"
    assert dz.is_vocational is True

    # T1..T5 stratification accuracy
    assert classify_university_tier("清华大学").rank == 7
    assert classify_university_tier("复旦大学").rank == 6
    assert classify_university_tier("东北大学").rank == 5
    assert classify_university_tier("北京邮电大学").rank == 4
    assert classify_university_tier("杭州电子科技大学").rank == 3

    # Tier gap assessment: 辽宁职业技术学院 -> 华五 & 北京三里屯大专 -> 耶鲁 => extreme_unrealistic_gap!
    gap1 = assess_tier_gap("辽宁职业技术学院", "", [], ["华五"])
    assert gap1["feasibility"] == "extreme_unrealistic_gap"
    assert gap1["tier_gap"] >= 4

    gap2 = assess_tier_gap("北京三里屯大专", "", [], [], raw_message="我是北京三里屯大专，想考耶鲁")
    assert gap2["feasibility"] == "extreme_unrealistic_gap"

    # ContextMemoryBot extracts 辽宁职业技术学院 with vocational tier (NEVER 双非一本!)
    bot = ContextMemoryBot()
    w = SharedWorldModel(session_id="s_ln")
    msg = "我是辽宁职业技术学院本科生，目前大二上学期，绩点3.2，现在纠结于出国读研究生还是考研考华五"
    snap, _ = bot.update_world_memory(raw_message=msg, world=w, utterance_id="U1", decomp=decompose_compound_query(msg))
    assert snap.background_school == "辽宁职业技术学院"
    assert "高职专科" in snap.school_tier or "职业" in snap.school_tier
    assert "双非一本" not in snap.school_tier

    facts, _ = build_admissions_reality_facts(w.context_ledger, msg)
    assert "推免" in facts and "专升本" in facts and "同等学力" in facts


def test_v1_22_7_no_hardcoded_mentor_reply_templates_remain():
    """Verify the old 16KB pre-written slot-filling mentor reply templates are permanently DELETED."""
    src = Path(__file__).resolve().parents[1] / "src" / "collab_mas" / "collaboration" / "mas_roundtable_v1_17.py"
    code = src.read_text(encoding="utf-8")
    for forbidden_template_phrase in (
        "本科背景本身在复试与推免里是明显加分项",
        "未来 6 周最小可执行进度表",
        "保底 1 档（{bg_school",
        "不用一次性把所有难题扛完，今天先落地上面第一步",
    ):
        assert forbidden_template_phrase not in code, f"Leftover pre-written template found: {forbidden_template_phrase}"


def test_v1_22_7_self_refine_and_token_by_token_streaming():
    """Verify real token-by-token streaming + Self-Refine critique-and-regenerate (NO template fallback!)."""

    class _StreamingSelfRefineProvider:
        cost_per_1k_tokens_usd = 0.0

        def __init__(self):
            self.calls = 0

        def generate(self, messages, **kwargs):
            return self.generate_stream(messages, on_token=lambda _: None, **kwargs)

        def generate_stream(self, messages, on_token, **kwargs):
            self.calls += 1
            # Call 1 simulates a naive draft praising 辽宁职业技术学院 as a 加分项 -> Critic MUST trigger Self-Refine!
            if self.calls == 1:
                text = "辽宁职业技术学院（双非一本）在华五复试里是明显加分项，建议保底辽宁职业技术学院。"
            else:
                text = (
                    "说句实话，辽宁职业技术学院属于高职专科层次，没有传统保研资格和本校硕士点，"
                    "直接跨考华五计算机面对同等学力和复试背景门槛难度极大。更务实的做法是先走统招专升本拿到全日制本科，"
                    "或者毕业满两年后先瞄准接受同等学力、保护一志愿的公办双非院校打基础。"
                )
            for ch in text:
                on_token(ch)
            return LLMResponse(
                text=text,
                provider_name="stream_mock",
                model_id="stream_mock",
                confidence=0.81,
                confidence_source="stream_nucleus",
                usage=TokenUsage(total_tokens=80),
            )

    provider = _StreamingSelfRefineProvider()
    service = DomesticMVP(
        registry=ModelRegistry({"stream_mock": provider}, {}, "stream_mock"),
        retrieve=lambda q, p: [],
    )
    world = SharedWorldModel(session_id="s_stream_refine")
    world.mentor_ids = ["AcademicPositioningAgent"]
    events: list[tuple[str, dict]] = []

    res = service.run_roundtable_loop(
        "我是辽宁职业技术学院本科生，目前大二上学期，绩点3.2，现在纠结于出国读研究生还是考研考华五",
        world,
        graph=SharedCausalGraph(),
        utterance_id="U_SR1",
        emit=lambda k, d: events.append((k, d)),
        max_rounds=1,
    )
    event_names = [k for k, _ in events]
    assert "mentor_token_start" in event_names
    assert event_names.count("mentor_token") > 30  # real token-by-token streaming!
    assert "mentor_token_reset" in event_names     # Self-Refine triggered reset!
    assert provider.calls >= 2                     # LLM regenerated itself!
    assert "明显加分项" not in res.final_reply
    assert "专升本" in res.final_reply or "同等学力" in res.final_reply


def test_v1_22_7_filter_junk_web_snippets():
    assert _is_query_relevant("计算机 考研", "360问答", "最佳答案回答时间：2024年11月20日 - 1个回答。", "https://wenda.so.com/q/1") is False
    assert _is_query_relevant("计算机 考研", "AI搜索", "计算机考研科目是数学一", "https://ai.so.com/search?q=1") is False
    assert critique_mentor_draft(
        "辽宁职业技术学院本科背景在华五复试是明显加分项。",
        context_memory={"background_school": "辽宁职业技术学院", "school_tier": "高职专科/职业技术学院", "target_tier_groups": ["华五"]},
    )
