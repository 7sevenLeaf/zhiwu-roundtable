"""Comprehensive verification suite for v3.5.0 /goal requirements (Reqs 1–8).

Covers:
  1. Simulation completely removed (/api/v1/simulate -> 404, simulated_student absent)
  2. New-project structured intake (school/major/GPA/rank/term wheels) + multi-select topics
  3. Automatic key-info pre-fetch on bootstrap & injection into Turn-1 mentors
  4. In-chat dynamic clarification widgets (wheel for quantifiable, text for non-quantifiable) & writeback
  5. Multi-turn Information Extraction Bot (ContextMemoryBot + SharedMemoryBus) & Topic Convergence Bot
     (RoundtableSupervisor) updating every turn and embedding into EVERY mentor
  6. Ordered step blank-line formatting (`1. / 2. / 3.` separated by `\\n\\n`) without breaking decimals
  7. Empty Plugin Interface (`GET /api/v1/plugins` + `PluginManager` hook lifecycle)
  8. API Key deletion permanent persistence (no `.env` or restart resurrection!)
"""
from __future__ import annotations

import importlib.util
import os
from typing import Any

from fastapi.testclient import TestClient

from collab_mas.api import create_app
from collab_mas.collaboration.active_clarification import detect_dynamic_clarification_widgets
from collab_mas.collaboration.protocols import EvidenceItem
from collab_mas.collaboration.reply_formatter import (
    format_mentor_step_paragraphs,
    join_segments_preserving_paragraphs,
)
from collab_mas.models.base import LLMResponse, TokenUsage
from collab_mas.models.registry import ModelRegistry
from collab_mas.mvp import DomesticMVP
from collab_mas.plugins.registry import (
    CollabPlugin,
    PluginHookContext,
    PluginManager,
    PluginMetadata,
)
from collab_mas.substrate.world_model import SharedWorldModel


class _RecordingProvider:
    """Deterministic test provider that captures every prompt delivered to every mentor."""

    cost_per_1k_tokens_usd = 0.0

    def __init__(self, name: str, reply_fn=None):
        self.name = name
        self.model_id = "test-fixture-model"
        self.calls: list[dict[str, Any]] = []
        self._reply_fn = reply_fn

    def generate(self, messages, **_kwargs):
        sys_txt = messages[0]["content"] if messages else ""
        user_txt = "\n".join(str(m.get("content") or "") for m in messages[1:]) if len(messages) > 1 else ""
        self.calls.append({"system": sys_txt, "user": user_txt})
        if self._reply_fn is not None:
            out_txt = self._reply_fn(self.name, sys_txt, user_txt, len(self.calls))
        else:
            out_txt = (
                "结合你的真实背景，建议分三步推进："
                "1. 先核对目标院校当届最新招生目录与408初试科目。"
                "2. 按当前学期校历把数学与专业课真题拆成每周定量任务。"
                "3. 结合模考与六级分数做一次阶段复盘，锁定冲稳保三档梯队。"
            )
        return LLMResponse(
            text=out_txt,
            provider_name=self.name,
            model_id=self.model_id,
            confidence=0.88,
            confidence_source="token_logprob",
            usage=TokenUsage(total_tokens=160),
        )


def _fake_retrieve(_query: str, _role_id: str) -> list[EvidenceItem]:
    return [
        EvidenceItem(
            evidence_id="KB_TEST_1",
            source="研招网公开资料",
            lang="zh",
            admissions_stage="pathway",
            relevance_sim=0.92,
            student_context="计算机与软件工程考研",
            mentor_response="多数985高校计算机与软件工程专硕初试考数学一、英语一/二与408计算机学科专业基础。",
            source_url="https://yz.chsi.com.cn/",
            policy_year=2026,
        )
    ]


def _build_test_app(tmp_path, reply_fn=None):
    prov = _RecordingProvider("fixture_main", reply_fn=reply_fn)
    registry = ModelRegistry(
        {"fixture_main": prov},
        {"mvp_generator": "fixture_main", "mvp_reviewer": "fixture_main"},
        "fixture_main",
    )
    service = DomesticMVP(registry=registry, retrieve=_fake_retrieve)
    # Stub live web search so tests are fast, deterministic, and offline-safe
    def _stub_web_search(**kwargs):
        msg = str(kwargs.get("message") or "")
        item = EvidenceItem(
            evidence_id="WEB_PREFETCH_TEST_1",
            source="官方研招信息",
            lang="zh",
            admissions_stage="pathway",
            relevance_sim=0.95,
            student_context="",
            mentor_response=f"针对「{msg[:40]}」的预抓取官方要点：重点核对推免夏令营截止时间与统考408科目。",
            source_url="https://yz.chsi.com.cn/zsml/",
            policy_year=2026,
        )
        return [item], {
            "enabled": True,
            "triggered": True,
            "queries": [msg[:50]],
            "sources": [{"id": item.evidence_id, "title": "官方研招信息", "url": item.source_url}],
            "ai_summary": "已预抓取最新夏令营与408招生要点",
        }

    service.web_search_bot.search_for_roundtable = _stub_web_search  # type: ignore[method-assign]
    app = create_app(service, tmp_path / "goal_v3_5.sqlite3")
    return TestClient(app), prov, service


# ---------------------------------------------------------------------------
# Req 1: Simulation Completely Removed
# ---------------------------------------------------------------------------


def test_req1_simulation_removed(tmp_path):
    assert importlib.util.find_spec("collab_mas.simulated_student") is None
    client, _prov, _svc = _build_test_app(tmp_path)
    res = client.post("/api/v1/simulate", headers={"X-User-Id": "u1"}, json={"session_id": "s1"})
    assert res.status_code == 404


# ---------------------------------------------------------------------------
# Req 2 & 3: New-Project Memory Intake (Wheels) + Multi-Select Topics + Auto Prefetch
# ---------------------------------------------------------------------------


def test_req2_and_req3_bootstrap_intake_and_prefetch(tmp_path):
    client, prov, _svc = _build_test_app(tmp_path)
    headers = {"X-User-Id": "u-boot"}

    cat = client.get("/api/v1/session/intake-catalog")
    assert cat.status_code == 200
    cat_body = cat.json()
    assert cat_body["widgets"]["gpa"]["input_kind"] == "wheel"
    assert cat_body["widgets"]["rank_pct"]["input_kind"] == "wheel"
    assert cat_body["widgets"]["grade_detail"]["input_kind"] == "wheel"
    assert cat_body["widgets"]["background_school"]["input_kind"] == "text"
    assert len(cat_body["default_topics"]) >= 5

    boot = client.post(
        "/api/v1/session/bootstrap",
        headers=headers,
        json={
            "session_id": "s-boot",
            "background_school": "东北大学",
            "major": "软件工程",
            "gpa": "3.45",
            "rank_pct": "前 12%",
            "grade_detail": "大三上学期",
            "target_schools": ["浙江大学"],
            "selected_topics": ["保研推免与夏令营", "考研择校与三档梯度"],
            "run_prefetch": True,
        },
    )
    assert boot.status_code == 200
    bdata = boot.json()
    assert bdata["status"] == "bootstrapped"
    assert bdata["context_memory"]["background_school"] == "东北大学"
    assert bdata["context_memory"]["major"] == "软件工程"
    assert bdata["context_memory"]["gpa"] == 3.45
    assert bdata["context_memory"]["rank_pct"] == 12.0
    assert bdata["context_memory"]["grade_detail"] == "大三上学期"
    assert "保研推免与夏令营" in bdata["context_memory"]["selected_topics"]
    assert len(bdata["prefetched_sources"]) >= 1

    # Turn 1 must immediately use bootstrapped memory & prefetched evidence without re-asking basic identity!
    turn = client.post(
        "/api/v1/roundtable/loop",
        headers=headers,
        json={
            "session_id": "s-boot",
            "message": "结合我的情况帮我规划夏令营和考研保底节奏",
            "max_rounds": 1,
        },
    )
    assert turn.status_code == 200
    tdata = turn.json()
    assert tdata["stop_reason"] != "proactive_clarification_needed"
    assert len(prov.calls) >= 2
    for call in prov.calls:
        assert "东北大学" in call["user"]
        assert "软件工程" in call["user"]
        assert "3.45" in call["user"]
        assert "大三上学期" in call["user"]
        assert "保研推免与夏令营" in call["user"]


# ---------------------------------------------------------------------------
# Req 4: Dynamic In-Chat Clarification Widgets (Wheel vs Text) + Writeback
# ---------------------------------------------------------------------------


def test_req4_dynamic_clarification_widgets_and_memory_writeback(tmp_path):
    world = SharedWorldModel(session_id="w-clar")
    widgets = detect_dynamic_clarification_widgets(
        "我复习到一半了，想知道数学和408模考怎么提分，顺便问下夏令营证明、六级和雅思要多少分？",
        world,
    )
    by_id = {w.field_id: w for w in widgets}
    assert by_id["study_progress"].input_kind == "wheel"
    assert by_id["mock_math_score"].input_kind == "wheel"
    assert by_id["mock_408_score"].input_kind == "wheel"

    # Non-quantifiable items when asking specifically about summer camp & proofs
    world_camp = SharedWorldModel(session_id="w-camp")
    world_camp.context_ledger = {"background_school": "东北大学", "major": "软件工程", "gpa": 3.5}
    camp_widgets = detect_dynamic_clarification_widgets("夏令营需要准备什么证明和证书？四六级多少分够？", world_camp)
    camp_map = {w.field_id: w for w in camp_widgets}
    assert camp_map["cet4_score"].input_kind == "wheel"
    assert camp_map["cet6_score"].input_kind == "wheel"
    assert camp_map["target_summer_camp"].input_kind == "text"
    assert camp_map["certificate_or_proof"].input_kind == "text"

    # Write back widget answers via POST /api/v1/session/memory and verify mentors receive them!
    client, prov, _svc = _build_test_app(tmp_path)
    headers = {"X-User-Id": "u-widget"}
    client.post(
        "/api/v1/session/bootstrap",
        headers=headers,
        json={
            "session_id": "s-widget",
            "background_school": "东北大学",
            "major": "软件工程",
            "gpa": 3.5,
            "grade_detail": "大三上学期",
            "run_prefetch": False,
        },
    )
    mem_res = client.post(
        "/api/v1/session/memory",
        headers=headers,
        json={
            "session_id": "s-widget",
            "fields": {
                "study_progress": "二轮强化 (80%)",
                "mock_math_score": "118",
                "mock_408_score": "112",
                "cet6_score": "560",
                "ielts_score": "7.0",
                "target_summer_camp": "浙江大学软院夏令营",
                "certificate_or_proof": "CCF-CSP 320分与排名证明",
            },
        },
    )
    assert mem_res.status_code == 200
    cm = mem_res.json()["context_memory"]
    assert cm["study_progress"] == "二轮强化 (80%)"
    assert "118" in str(cm["mock_scores"]["数学"])
    assert "112" in str(cm["mock_scores"]["专业课/408"])
    assert cm["cet6_score"] == 560
    assert cm["ielts_score"] == 7.0
    assert "浙江大学软院夏令营" in cm["target_summer_camps"]
    assert "CCF-CSP 320分与排名证明" in cm["certificates_needed"]

    prov.calls.clear()
    turn = client.post(
        "/api/v1/roundtable/loop",
        headers=headers,
        json={
            "session_id": "s-widget",
            "message": "按我现在的模考和语言成绩，冲浙江大学计算机专硕稳不稳？",
            "max_rounds": 1,
        },
    )
    assert turn.status_code == 200
    assert len(prov.calls) >= 2
    for call in prov.calls:
        assert "二轮强化" in call["user"]
        assert "六级560" in call["user"]
        assert "雅思7.0" in call["user"]
        assert "数学:118" in call["user"]
        assert "浙江大学软院夏令营" in call["user"]


# ---------------------------------------------------------------------------
# Req 5: Multi-Turn MemoryBot Extraction & Update + Topic Convergence Bot
# ---------------------------------------------------------------------------


def test_req5_multiturn_memory_extraction_and_topic_convergence(tmp_path):
    client, prov, _svc = _build_test_app(tmp_path)
    headers = {"X-User-Id": "u-mem5"}
    sid = "s-mem5"

    # Turn 1: Initial complete profile
    r1 = client.post(
        "/api/v1/roundtable/loop",
        headers=headers,
        json={
            "session_id": sid,
            "message": "我是东北大学软件工程本科生，目前大二上学期，绩点3.2，想考研冲华五计算机专硕",
            "max_rounds": 1,
        },
    )
    assert r1.status_code == 200
    cm1 = r1.json()["context_memory"]
    assert cm1["background_school"] == "东北大学"
    assert cm1["major"] == "软件工程"
    assert cm1["gpa"] == 3.2
    assert "华五" in cm1["target_tier_groups"]
    assert len(prov.calls) >= 2
    assert all("东北大学" in c["user"] and "软件工程" in c["user"] for c in prov.calls)

    # Turn 2: Natural-language score extraction + "材料清单" must NOT corrupt major!
    prov.calls.clear()
    r2 = client.post(
        "/api/v1/roundtable/loop",
        headers=headers,
        json={
            "session_id": sid,
            "message": "我六级510分，目前复习进度一轮过半，数学模考105分，帮我列一份材料清单和复习安排",
            "max_rounds": 1,
        },
    )
    assert r2.status_code == 200
    cm2 = r2.json()["context_memory"]
    assert cm2["major"] == "软件工程"  # NOT corrupted to 材料 or 数学!
    assert cm2["cet6_score"] == 510
    assert "105" in str(cm2["mock_scores"]["数学"])
    assert all("六级510" in c["user"] and "数学:105" in c["user"] for c in prov.calls)

    # Turn 3: Dynamic goal switch & score update (华五 -> 清华大学, 六级 510 -> 580, 数学 105 -> 122)
    prov.calls.clear()
    r3 = client.post(
        "/api/v1/roundtable/loop",
        headers=headers,
        json={
            "session_id": sid,
            "message": "我最新数学模考122分，六级刷到了580分，我现在不想考华五了，我想考清华大学计算机",
            "max_rounds": 1,
        },
    )
    assert r3.status_code == 200
    cm3 = r3.json()["context_memory"]
    assert cm3["cet6_score"] == 580
    assert "122" in str(cm3["mock_scores"]["数学"])
    assert "清华大学" in cm3["target_schools"]
    assert "华五" in cm3["excluded_tier_groups"]
    assert all(
        "清华大学" in c["user"] and "已明确放弃严禁推荐=华五" in c["user"] and "六级580" in c["user"]
        for c in prov.calls
    )

    # Turn 4: Elliptical follow-up must NOT trigger amnesia ("请说明想讨论的国内升学环节")
    prov.calls.clear()
    r4 = client.post(
        "/api/v1/roundtable/loop",
        headers=headers,
        json={
            "session_id": sid,
            "message": "结合我的情况，帮我拆一份未来6周最小可执行清单？",
            "max_rounds": 1,
        },
    )
    assert r4.status_code == 200
    d4 = r4.json()
    assert d4["stop_reason"] != "clarify_scope"
    assert "请说明想讨论的国内升学环节" not in d4["final_reply"]
    assert all("东北大学" in c["user"] and "清华大学" in c["user"] for c in prov.calls)


def test_req5_topic_convergence_bot_arbitrates_and_converges(tmp_path):
    """Verify RoundtableSupervisor detects Round-1 mentor conflict, arbitrates in Round 2, and converges."""
    call_round_tracker = {"n": 0}

    def _conflicting_then_converged(_name: str, sys_txt: str, user_txt: str, _idx: int) -> str:
        call_round_tracker["n"] += 1
        # Round 2 receives supervisor directive ("本轮复议要求") -> mentors converge!
        if "本轮复议要求" in sys_txt:
            return (
                "综合核验后我们达成一致，先以稳妥就业导向的计算机专硕为主线[KB_TEST_1]："
                "1. 锁定一志愿保护好的211专硕方向，兼顾秋招工程实习。"
                "2. 本学期先把408计算机学科专业基础与数学一真题基础打牢[KB_TEST_1]。"
            )
        # Round 1: mentor 1 recommends PhD, mentor 2 recommends employment -> clear stance conflict!
        if "你是智晤升学圆桌的【院校与专业定位导师】" in sys_txt:
            return "结合你985计算机本科层次和三档择校梯度，我推荐考虑直博或硕博连读路径，早点进实验室冲学术梯队。"
        return "从赛道机会成本与投入产出比看，我不建议盲目读博，建议优先就业并选择务实的计算机专硕路径。"

    client, _prov, _svc = _build_test_app(tmp_path, reply_fn=_conflicting_then_converged)
    headers = {"X-User-Id": "u-conv"}
    res = client.post(
        "/api/v1/roundtable/loop",
        headers=headers,
        json={
            "session_id": "s-conv",
            "message": "我是985大三计算机，均分87，想对比考研专硕直接就业和直博读博怎么选？",
            "max_rounds": 3,
            "mentor_ids": ["AcademicPositioningAgent", "PathwayStrategyAgent"],
        },
    )
    assert res.status_code == 200
    body = res.json()
    trace = body["roundtable_v1_17"]["supervisor_trace"]
    assert body["rounds_executed"] >= 2
    assert body["supervisor_intervened"] is True
    assert trace[0]["action"] == "ARBITRATE_CONFLICT"
    assert trace[0]["open_conflicts_count"] >= 1
    assert trace[-1]["action"] == "CONVERGE_SYNTHESIZE"
    assert trace[-1]["open_conflicts_count"] == 0


# ---------------------------------------------------------------------------
# Req 6: Ordered Steps Blank-Line Formatting (\n\n)
# ---------------------------------------------------------------------------


def test_req6_ordered_step_blank_line_formatting(tmp_path):
    raw = "结合你绩点 3.2 和 408 基础，建议按三步走：1. 本周先核对 2026.07 夏令营通知。2. 下周集中刷数学一高数真题。3. 月底做一次 408 模考复盘。"
    formatted = format_mentor_step_paragraphs(raw)
    assert "3.2" in formatted
    assert "2026.07" in formatted
    assert "\n\n1. " in formatted
    assert "\n\n2. " in formatted
    assert "\n\n3. " in formatted

    cn_raw = "建议分步执行：第一步，拉高本学期专业核心课绩点到 3.5。第二步，整理 GitHub 开源项目代码。第三步，提前给意向导师发套磁邮件。"
    cn_fmt = format_mentor_step_paragraphs(cn_raw)
    assert "\n\n第一步" in cn_fmt
    assert "\n\n第二步" in cn_fmt
    assert "\n\n第三步" in cn_fmt

    merged = join_segments_preserving_paragraphs(["1. 第一项任务。", "2. 第二项任务。", "3. 第三项任务。"])
    assert merged == "1. 第一项任务。\n\n2. 第二项任务。\n\n3. 第三项任务。"

    # End-to-end verification through roundtable loop
    client, _prov, _svc = _build_test_app(tmp_path)
    res = client.post(
        "/api/v1/roundtable/loop",
        headers={"X-User-Id": "u-fmt"},
        json={
            "session_id": "s-fmt",
            "message": "我是东北大学软件工程大三，绩点3.5，想考浙江大学专硕，请分步骤给建议",
            "max_rounds": 1,
        },
    )
    assert res.status_code == 200
    final_reply = res.json()["final_reply"]
    assert "\n\n1. " in final_reply or "1. " in final_reply
    assert "\n\n2. " in final_reply
    assert "\n\n3. " in final_reply


# ---------------------------------------------------------------------------
# Req 7: Empty Plugin Interface & Lifecycle
# ---------------------------------------------------------------------------


def test_req7_empty_plugin_interface_and_lifecycle(tmp_path):
    client, _prov, _svc = _build_test_app(tmp_path)
    res = client.get("/api/v1/plugins")
    assert res.status_code == 200
    body = res.json()
    assert body["api_version"] == "1.0"
    assert body["count"] == 0
    assert body["plugins"] == []
    assert "on_session_bootstrap" in body["supported_hooks"]

    # Isolated manager lifecycle test (global manager stays cleanly empty)
    class _EchoPlugin(CollabPlugin):
        metadata = PluginMetadata(
            plugin_id="test_echo",
            name="Test Echo",
            version="0.1.0",
            description="Test-only hook probe",
        )

        def on_memory_updated(self, ctx: PluginHookContext) -> dict[str, Any]:
            return {"seen_session": ctx.session_id}

    class _FaultyPlugin(CollabPlugin):
        metadata = PluginMetadata(plugin_id="test_faulty", name="Faulty")

        def on_memory_updated(self, ctx: PluginHookContext) -> dict[str, Any]:
            raise RuntimeError("isolated failure")

    mgr = PluginManager()
    assert mgr.snapshot()["count"] == 0
    mgr.register(_EchoPlugin())
    mgr.register(_FaultyPlugin())
    assert mgr.snapshot()["count"] == 2
    out = mgr.invoke_hook(
        "on_memory_updated",
        PluginHookContext(session_id="s-plug", user_id="u1"),
    )
    assert out == [{"plugin_id": "test_echo", "result": {"seen_session": "s-plug"}}]
    assert mgr.unregister("test_echo") is True
    assert mgr.unregister("test_faulty") is True
    assert mgr.snapshot()["count"] == 0


# ---------------------------------------------------------------------------
# Req 8: Deleted API Key NEVER Resurrects (Across Save, Reload & Env Vars!)
# ---------------------------------------------------------------------------


def test_req8_api_key_deletion_never_resurrects(tmp_path, monkeypatch):
    persist_path = tmp_path / "model_providers.json"
    monkeypatch.setenv("DEEPSEEK_API_KEY", "sk-env-ghost-key-99999")

    # 1. Start registry with persisted file & configure deepseek_chat
    reg1 = ModelRegistry({}, {}, "local_dummy", persist_path=persist_path)
    reg1.configure_openai_compat(
        "deepseek_chat",
        api_key="sk-real-user-key-12345",
        base_url="https://api.deepseek.com/v1",
        model_id="deepseek-flash",
        activate=True,
    )
    assert "deepseek_chat" in reg1.providers

    # 2. Delete deepseek_chat -> must remove provider, pop env var, and persist tombstone!
    reg1.remove_provider("deepseek_chat")
    assert "deepseek_chat" not in reg1.providers
    assert "deepseek_chat" in reg1.deleted_providers
    assert os.environ.get("DEEPSEEK_API_KEY") is None

    # 3. Simulate server restart where .env reloads DEEPSEEK_API_KEY into os.environ AND YAML seeds deepseek_chat!
    monkeypatch.setenv("DEEPSEEK_API_KEY", "sk-env-ghost-key-99999")
    reg2 = ModelRegistry(
        {"deepseek_chat": _RecordingProvider("deepseek_chat")},
        {},
        "deepseek_chat",
        persist_path=persist_path,
    )
    reg2._load_persisted_providers()
    assert "deepseek_chat" not in reg2.providers
    assert "deepseek_chat" in reg2.deleted_providers
    listing = {p["name"]: p for p in reg2.list_providers()["providers"]}
    assert listing["deepseek_chat"]["configured"] is False
    assert listing["deepseek_chat"]["has_api_key"] is False

    # 4. Re-adding with an explicit fresh API key clears the tombstone and works cleanly
    reg2.configure_openai_compat(
        "deepseek_chat",
        api_key="sk-brand-new-key-67890",
        base_url="https://api.deepseek.com/v1",
        model_id="deepseek-flash",
        activate=True,
    )
    assert "deepseek_chat" in reg2.providers
    assert "deepseek_chat" not in reg2.deleted_providers


def test_unbounded_mode2_supervisor_llm_never_vetoes_convergence(tmp_path):
    """Ensure a Mode-2 Cloud Supervisor LLM returning CONTINUE_LOOP cannot cause runaway 20+ round loops."""
    from collab_mas.collaboration.mas_roundtable_v1_17 import (
        MentorPositionEntry,
        RoundtableSupervisor,
        SecretaryMinutes,
        StudentInputPacket,
    )

    class _StubbornContinueLLM:
        model_id = "deepseek-flash"

        def generate(self, _messages, **_kwargs):
            return LLMResponse(
                text='{"action":"CONTINUE_LOOP","rationale":"想继续细化","next_round_directive":"再说一遍"}',
                provider_name="stubborn",
                model_id=self.model_id,
                confidence=0.9,
                usage=TokenUsage(total_tokens=40),
            )

    sup = RoundtableSupervisor()
    pkt = StudentInputPacket(utterance_id="u1", raw_message="数学和408模考怎么提分？", topic="preparation")
    mins = SecretaryMinutes(
        session_id="s1",
        topic="preparation",
        query=pkt.raw_message,
        mentor_positions=[
            MentorPositionEntry(
                round_index=2,
                role_id="CompetencyCoachingAgent",
                mentor_name="科研与复试导师",
                summary="分三步推进数学与408真题训练。",
                confidence=0.72,
            )
        ],
    )
    decision = sup.evaluate_round(
        round_index=2,
        max_rounds=None,  # unbounded mode
        minutes=mins,
        packet=pkt,
        has_evidence=False,
        budget_ok=True,
        llm_provider=_StubbornContinueLLM(),
        prev_round_novelty=0.85,
    )
    assert decision.action == "CONVERGE_SYNTHESIZE"

