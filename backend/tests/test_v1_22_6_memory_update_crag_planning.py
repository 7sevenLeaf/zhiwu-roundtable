"""v1.22.6 Unit & E2E Tests:
1. SearchBot: never search undergrad background_school as target; CRAG empty-retrieval rewrite & skipped_empty=True.
2. Realistic College-Calendar Planning & 3B Degeneration Guards (5x repetition loop, 985->双非, 大二->大三, 延续会话档案 echo).
3. MemoryBot Mem0 CRUD + Zep Edge Invalidation + A-MEM Linked Evolution ("我现在不想考华五了，我想考清北的计算机专业").
4. FollowUpSuggestionBot: never suggest "冲<母校>" or invalidated tier groups ("华五").
"""
from __future__ import annotations

import json
from pathlib import Path

from fastapi.testclient import TestClient

from collab_mas.api import create_app
from collab_mas.collaboration.context_memory_bot import ContextMemoryBot
from collab_mas.collaboration.followup_bot import FollowUpSuggestionBot
from collab_mas.collaboration.mas_roundtable_v1_17 import (
    is_low_quality_or_truncated_reply,
)
from collab_mas.collaboration.query_decomposer import decompose_compound_query
from collab_mas.collaboration.shared_memory_bus import SharedMemoryBus
from collab_mas.models import LLMResponse, ModelRegistry, TokenUsage
from collab_mas.mvp import DomesticMVP
from collab_mas.retrieval.web_search_bot import WebSearchAgent, extract_search_plan
from collab_mas.substrate.world_model import SharedWorldModel


def test_v1_22_6_mem0_zep_amem_goal_switch_huawu_to_qingbei():
    """Turn 1..4 exact belief revision: 华五 -> 不想考华五了，我想考清北的计算机专业."""
    bot = ContextMemoryBot()
    world = SharedWorldModel(session_id="s_mem0_zep")

    # Turn 1: NEU Software Sophomore GPA 3.2 targeting 华五
    msg1 = "我是东北大学软件学院本科生，目前大二上学期，绩点3.2，现在纠结于出国读研究生还是考研考华五"
    snap1, _ = bot.update_world_memory(
        raw_message=msg1, world=world, utterance_id="U1", decomp=decompose_compound_query(msg1)
    )
    assert snap1.background_school == "东北大学"
    assert snap1.school_tier == "985"
    assert snap1.major == "软件工程"
    assert snap1.target_tier_groups == ["华五"]
    assert "东北大学" not in world.active_target_schools

    # Simulate Turn 1 mentor commitment mentioning 华五
    world.turn_count = 1
    world.mentor_commitments = [
        {"turn": 1, "role_id": "PathwayStrategyAgent", "mentor_name": "升学路径导师", "key_point": "盯紧华五软件工程统考408与推免门槛", "evidence_refs": []}
    ]

    # Turn 4: Explicit goal switch -> "我现在不想考华五了，我想考清北的计算机专业"
    msg4 = "我现在不想考华五了，我想考清北的计算机专业"
    snap4, _ = bot.update_world_memory(
        raw_message=msg4, world=world, utterance_id="U4", decomp=decompose_compound_query(msg4)
    )
    # Mem0 DELETE/UPDATE + Zep Edge Invalidation assertions
    assert snap4.target_tier_groups == ["清北"], f"Expected ['清北'], got {snap4.target_tier_groups}"
    assert "华五" in snap4.excluded_tier_groups
    assert "复旦大学" in snap4.excluded_schools
    assert snap4.target_major == "计算机科学与技术"
    assert snap4.major == "软件工程"  # undergrad major preserved!
    assert snap4.background_school == "东北大学"
    assert any(op["op"] == "DELETE" and op.get("value") == "华五" for op in snap4.memory_ops)
    assert any(op["op"] == "UPDATE" and op.get("slot") == "target_tier_groups" for op in snap4.memory_ops)
    assert any(inv["old_value"] == "华五" and inv["superseded_by"] == "清北" for inv in snap4.invalidated_facts)
    # A-MEM Linked Evolution: stale 华五 commitment MUST be pruned!
    assert all("华五" not in c["key_point"] for c in world.mentor_commitments)

    # SearchBot MUST target 清北/清华/北大 + 计算机, NEVER 东北大学 or 华五!
    splan = extract_search_plan(msg4, profile=world.profile, world=world)
    assert "东北大学" not in splan.novel_schools
    assert "东北大学" not in splan.detected_schools
    assert any("清华" in q or "北大" in q or "清北" in q for q in splan.queries)
    assert all("华五" not in q for q in splan.queries)

    # FollowUpBot MUST NOT suggest "冲东北大学" or "华五"!
    fbot = FollowUpSuggestionBot()
    fres = fbot.generate(raw_message=msg4, world=world, segments=[], context_memory=world.context_ledger)
    assert fres["suggestions"]
    assert all("冲东北大学" not in s for s in fres["suggestions"])
    assert all("华五" not in s for s in fres["suggestions"])
    assert any("清北" in s for s in fres["suggestions"])


def test_v1_22_6_crag_zero_hit_rewrite_and_skipped_empty_flag():
    """CRAG empty-retrieval cascade rewrites simplified query; if still 0 hits, sets skipped_empty=True."""
    calls: list[str] = []

    def empty_backend(query: str, max_res: int, timeout_s: float) -> list[dict[str, str]]:
        calls.append(query)
        return []

    world = SharedWorldModel(
        session_id="s_crag_empty",
        context_ledger={
            "background_school": "东北大学",
            "school_tier": "985",
            "major": "软件工程",
            "target_major": "计算机科学与技术",
            "target_tier_groups": ["清北"],
            "excluded_tier_groups": ["华五"],
        },
    )
    agent = WebSearchAgent(enabled=True, search_backend=empty_backend)
    ev, summary = agent.search_for_roundtable(
        message="我现在不想考华五了，我想考清北的计算机专业",
        profile=world.profile,
        world=world,
    )
    assert ev == []
    assert summary["total_sources"] == 0
    assert summary["skipped_empty"] is True
    assert len(calls) >= 2  # initial queries + CRAG simplified rewrite attempt


def test_v1_22_6_degeneration_guards_and_realistic_college_calendar_plan():
    """Verify Holtzman repetition guard, identity contradiction guard, and realistic sophomore planning."""
    ctx_qingbei = {
        "background_school": "东北大学",
        "school_tier": "985",
        "college": "软件学院",
        "major": "软件工程",
        "target_major": "计算机科学与技术",
        "grade": "大二",
        "grade_detail": "大二上学期",
        "gpa": 3.2,
        "target_tier_groups": ["清北"],
        "excluded_tier_groups": ["华五"],
    }

    # 1) 5x repetition loop from Screenshot 3 -> MUST reject!
    rep_loop = (
        "2027年硕士研考科目代码408对应计算机学科专业基础。你目前在东北大学的大二上学期，成绩为3.2。"
        "建议在大二上学期开始进行复习，同时关注各科目的考试大纲和重点，合理安排学习时间。"
        "建议在大二上学期开始进行复习，同时关注各科目的考试大纲和重点，合理安排学习时间。"
    )
    assert is_low_quality_or_truncated_reply(rep_loop, context_memory=ctx_qingbei) is True

    # 2) Stale target 华五 after switching to 清北 -> MUST reject!
    stale_huawu = "你目前在东北大学（985）的大二上学期，成绩为3.2，目标是华五（复旦/上交），建议提前准备408。"
    assert is_low_quality_or_truncated_reply(stale_huawu, context_memory=ctx_qingbei) is True

    # 3) Identity contradiction ("双非一本大三") & echo ("延续会话档案：") -> MUST reject!
    echo_contradict = "结合你东北大学计算机的情况（延续会话档案：东北大学）你东北大学的情况是双非一本大三，目标华五复旦、中山大学。"
    assert is_low_quality_or_truncated_reply(echo_contradict, context_memory=ctx_qingbei) is True

    # 4) Domain reality facts injected for LLM (NO hardcoded template reply!)
    from collab_mas.collaboration.admissions_hierarchy import build_admissions_reality_facts

    facts_txt, gap = build_admissions_reality_facts(ctx_qingbei, "我现在不想考华五了，我想考清北的计算机专业")
    assert gap["target_name"] == "清北"
    assert "408" in facts_txt and "推免" in facts_txt
    assert "核对 GPA 走势与项目产出" not in facts_txt

    # 5) SharedMemoryBus.resolve_topic_with_memory MUST NOT glue "（延续会话档案：" into effective_query!
    world = SharedWorldModel(session_id="s_clean", active_topic="pathway", context_ledger=ctx_qingbei)
    res = SharedMemoryBus.resolve_topic_with_memory(
        raw_message="结合我东北大学软件工程的情况，帮我拆一份未来 6 周最小可执行清单？",
        direct_topic=None,
        direct_query="",
        world=world,
    )
    assert res.resolved_topic is not None
    assert "延续会话档案" not in res.effective_query


def test_v1_22_6_four_turn_e2e_switch_huawu_to_qingbei(tmp_path: Path):
    """Full 4-turn FastAPI E2E test reproducing ALL 3 user screenshots end-to-end."""

    class _Weak3BProvider:
        cost_per_1k_tokens_usd = 0.0

        def generate(self, messages, **_):
            user_txt = str(messages[-1]["content"])
            # When Self-Refine critiques the stale 华五 / repetition draft, LLM rewrites cleanly for 清北!
            if "硬伤" in user_txt:
                txt = (
                    "明白你已放弃华五、转向清北（清华/北大）计算机专业。东北大学（985）大二上绩点 3.2 冲清北"
                    "必须把期末核心课绩点拉到 3.6+ 并提前打牢 408 与算法机试基础。"
                )
            else:
                txt = json.dumps(
                    {
                        "f": "你目前在东北大学（985）的大二上学期，成绩为3.2，目标是华五（复旦/上交）。",
                        "a": "建议在大二上学期开始进行复习，合理安排学习时间。建议在大二上学期开始进行复习，合理安排学习时间。",
                        "r": [],
                    },
                    ensure_ascii=False,
                )
            return LLMResponse(
                text=txt,
                provider_name="fixture",
                model_id="fixture",
                confidence=0.80,
                confidence_source="token_logprob",
                usage=TokenUsage(total_tokens=64),
            )

    service = DomesticMVP(
        registry=ModelRegistry({"fixture": _Weak3BProvider()}, {}, "fixture"),
        retrieve=lambda q, p: [],
    )
    app = create_app(service=service, store=tmp_path / "test_v1_22_6.sqlite3")

    with TestClient(app) as client:
        # Turn 1
        r1 = client.post(
            "/api/v1/roundtable/loop",
            headers={"X-User-Id": "u_4turn"},
            json={
                "session_id": "s_4turn_v1226",
                "message": "我是东北大学软件学院本科生，目前大二上学期，绩点3.2，现在纠结于出国读研究生还是考研考华五",
                "max_rounds": 1,
            },
        )
        assert r1.status_code == 200

        # Turn 2
        r2 = client.post(
            "/api/v1/roundtable/loop",
            headers={"X-User-Id": "u_4turn"},
            json={
                "session_id": "s_4turn_v1226",
                "message": "结合我东北大学软件工程的情况，帮我拆一份未来 6 周最小可执行清单？",
                "max_rounds": 1,
            },
        )
        assert r2.status_code == 200
        d2 = r2.json()
        assert d2["stop_reason"] != "clarify_scope"
        assert "核对 GPA 走势与项目产出" not in d2["final_reply"]
        assert "延续会话档案" not in d2["final_reply"]

        # Turn 3: Switch goal from 华五 -> 清北计算机!
        r3 = client.post(
            "/api/v1/roundtable/loop",
            headers={"X-User-Id": "u_4turn"},
            json={
                "session_id": "s_4turn_v1226",
                "message": "我现在不想考华五了，我想考清北的计算机专业",
                "max_rounds": 1,
            },
        )
        assert r3.status_code == 200
        d3 = r3.json()
        final3 = d3["final_reply"]
        assert "清北" in final3 or "清华" in final3
        assert "目标是华五" not in final3
        assert "建议在大二上学期开始进行复习，合理安排学习时间。建议在大二上学期开始进行复习" not in final3
