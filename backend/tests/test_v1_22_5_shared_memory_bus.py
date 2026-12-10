"""v1.22.5 tests: SharedMemoryBus anti-amnesia multi-turn continuity, transactive mentor memory,
OOD abstention, and exact 3-turn reproduction of the user's NEU Software -> Huawu -> 6-week checklist flow.
"""
from __future__ import annotations

import json
from pathlib import Path

from fastapi.testclient import TestClient

from collab_mas.api import create_app
from collab_mas.collaboration.shared_memory_bus import SharedMemoryBus
from collab_mas.models.base import LLMResponse, TokenUsage
from collab_mas.models.registry import ModelRegistry
from collab_mas.mvp import DomesticMVP
from collab_mas.substrate.world_model import SharedWorldModel, StudentProfileState


def test_v1_22_5_shared_memory_bus_prevents_turn3_amnesia_and_rejects_ood():
    world = SharedWorldModel(
        session_id="s_mem_bus",
        profile=StudentProfileState(school_tier="985", major="软件工程", grade="大二", gpa=3.2, target_paths=["考研"]),
        active_topic="pathway",
        last_on_task_query="我是东北大学软件学院本科生，目前大二上学期，绩点3.2，现在纠结于出国读研究生还是考研考华五",
        context_ledger={
            "background_school": "东北大学",
            "school_tier": "985",
            "college": "软件学院",
            "major": "软件工程",
            "grade": "大二",
            "grade_detail": "大二上学期",
            "gpa": 3.2,
            "target_tier_groups": ["华五"],
            "target_paths": ["考研"],
        },
    )

    # Exact Turn 3 prompt that suffered amnesia in v1.22.4!
    res = SharedMemoryBus.resolve_topic_with_memory(
        raw_message="结合我东北大学软件工程的情况，帮我拆一份未来 6 周最小可执行清单？",
        direct_topic=None,
        direct_query="",
        world=world,
    )
    assert res.resolved_topic == "pathway"
    assert res.inherited_from_memory is True
    assert res.ood_rejected is False
    assert "东北大学" in res.effective_query and "延续会话档案" not in res.effective_query
    assert "华五" in SharedMemoryBus.build_mentor_memory_view("PathwayStrategyAgent", world)

    # Other natural multi-turn follow-ups without literal "考研" keyword -> ZERO amnesia!
    for follow in (
        "具体每周怎么分配时间？",
        "还有哪些容易踩的坑？",
        "如果我大二下把绩点拉到3.5呢？",
        "按刚才说的再细化一下步骤",
    ):
        r_f = SharedMemoryBus.resolve_topic_with_memory(
            raw_message=follow,
            direct_topic=None,
            direct_query="",
            world=world,
        )
        assert r_f.resolved_topic == "pathway", f"Amnesia on follow-up: {follow}"
        assert r_f.inherited_from_memory is True

    # True Out-Of-Domain open-domain queries MUST STILL be rejected even inside an active session!
    for ood in (
        "今天北京天气怎么样需要带伞吗？",
        "帮我写一段Python快速排序代码",
        "西红柿炒鸡蛋怎么做才好吃？",
        "给我讲个笑话吧",
        "请把下面这句话翻译成英文",
    ):
        r_ood = SharedMemoryBus.resolve_topic_with_memory(
            raw_message=ood,
            direct_topic=None,
            direct_query="",
            world=world,
        )
        assert r_ood.resolved_topic is None, f"False continuity on OOD query: {ood}"
        assert r_ood.ood_rejected is True


def test_v1_22_5_exact_three_turn_neu_huawu_checklist_flow(tmp_path: Path):
    """Exact 3-turn end-to-end reproduction of user's 4 screenshots:
      Turn 1: 东北大学软件学院大二上绩点3.2纠结出国还是考研考华五
      Turn 2: 现在才大二上学期，怎么同时拉高绩点和打好华五软件工程408专业课底座？
      Turn 3: 结合我东北大学软件工程的情况，帮我拆一份未来 6 周最小可执行清单？ -> MUST NOT clarify_scope!
    """

    class _Provider:
        cost_per_1k_tokens_usd = 0.0

        def generate(self, messages, **_):
            user_txt = str(messages[-1]["content"])
            if "6 周" in user_txt or "清单" in user_txt:
                txt = (
                    "结合你东北大学（985）软件工程大二上学期、绩点 3.2 与华五目标，"
                    "未来 6 周先抓本学期期末前高学分核心课提分，同时查清目标院系 408 科目并把数据结构实验写扎实。"
                )
            else:
                txt = (
                    "结合你东北大学（985）软件工程大二上、绩点 3.2 的情况，瞄准华五建议先在本学期拉高绩点并打牢 408 专业课底座。"
                )
            return LLMResponse(
                text=txt,
                provider_name="fixture",
                model_id="fixture",
                confidence=0.82,
                confidence_source="token_logprob",
                usage=TokenUsage(total_tokens=70),
            )

    service = DomesticMVP(
        registry=ModelRegistry({"fixture": _Provider()}, {}, "fixture"),
        retrieve=lambda q, p: [],
    )
    app = create_app(service=service, store=tmp_path / "test_v1_22_5.sqlite3")

    with TestClient(app) as client:
        # Turn 1
        r1 = client.post(
            "/api/v1/roundtable/loop",
            headers={"X-User-Id": "u_3turn"},
            json={
                "session_id": "s_3turn_neu",
                "message": "我是东北大学软件学院本科生，目前大二上学期，绩点3.2，现在纠结于出国读研究生还是考研考华五",
                "mentor_ids": ["PathwayStrategyAgent", "AcademicPositioningAgent", "CompetencyCoachingAgent"],
                "max_rounds": 1,
            },
        )
        assert r1.status_code == 200
        d1 = r1.json()
        assert d1["rounds_executed"] >= 1
        # Verify emotion_tail does NOT repeat 3 times across all mentors
        tail_count = sum(1 for seg in d1["segments"] if "不用一次性把所有难题扛完" in seg["text"])
        assert tail_count <= 1

        # Turn 2
        r2 = client.post(
            "/api/v1/roundtable/loop",
            headers={"X-User-Id": "u_3turn"},
            json={
                "session_id": "s_3turn_neu",
                "message": "现在才大二上学期，怎么同时拉高绩点和打好华五软件工程408专业课底座？",
                "max_rounds": 1,
            },
        )
        assert r2.status_code == 200
        assert r2.json()["rounds_executed"] >= 1

        # Turn 3 — THE EXACT AMNESIA TRIGGER FROM SCREENSHOT 4!
        r3 = client.post(
            "/api/v1/roundtable/loop",
            headers={"X-User-Id": "u_3turn"},
            json={
                "session_id": "s_3turn_neu",
                "message": "结合我东北大学软件工程的情况，帮我拆一份未来 6 周最小可执行清单？",
                "max_rounds": 1,
            },
        )
        assert r3.status_code == 200
        d3 = r3.json()
        assert d3["stop_reason"] != "clarify_scope", "MemoryBot suffered amnesia on Turn 3!"
        assert d3["rounds_executed"] >= 1
        assert "东北大学" in d3["final_reply"]
        assert "6 周" in d3["final_reply"] or "第 1–2 周" in d3["final_reply"]
        assert "华五" in d3["final_reply"]
        assert "申请进度与材料导师需提前了解" not in d3["final_reply"]
        # Guard against 3B amnesia-refusal & lifestyle boilerplate uncovered in live E2E
        from collab_mas.collaboration.mas_roundtable_v1_17 import is_low_quality_or_truncated_reply

        assert is_low_quality_or_truncated_reply(
            "没有找到文档中的信息。请提供关于东北大学软件工程专业的详细信息，包括学校背景、专业名称、年级阶段、绩点以及目标学校。"
        ) is True
        assert is_low_quality_or_truncated_reply(
            "此外，参加一些课外辅导班或者加入相关的社团活动，最后保持良好的作息规律和充足的睡眠时间。"
        ) is True
