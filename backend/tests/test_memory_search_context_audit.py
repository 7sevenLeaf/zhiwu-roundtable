"""Regression tests for Memory Bot, Web Search Bot, and Agent Context Logic audit (P0/P1/P2)."""
from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace

from fastapi.testclient import TestClient

from collab_mas.api import create_app
from collab_mas.collaboration.context_memory_bot import (
    ContextMemoryBot,
    render_mentor_student_archive,
)
from collab_mas.collaboration.followup_bot import FollowUpSuggestionBot
from collab_mas.collaboration.mas_roundtable_v1_17 import (
    MultiAgentDiscussionLoop,
    StudentInputHub,
)
from collab_mas.collaboration.protocols import EvidenceItem, ReplySegment
from collab_mas.collaboration.query_decomposer import decompose_compound_query
from collab_mas.collaboration.shared_memory_bus import SharedMemoryBus
from collab_mas.collaboration.turn_scheduler import TurnScheduler
from collab_mas.models.base import LLMProvider, LLMResponse, TokenUsage
from collab_mas.mvp import DomesticMVP
from collab_mas.mvp_personas import PersonaDirectory
from collab_mas.retrieval.web_search_bot import (
    SearchPlan,
    WebSearchAgent,
    WebSource,
    _is_official_domain,
    extract_search_plan,
)
from collab_mas.storage import SQLiteSessionStore
from collab_mas.substrate.world_model import SharedWorldModel, StudentProfileState


class _StubLLM:
    model_id = "stub-audit-llm"

    def __init__(self, reply_text: str):
        self.reply_text = reply_text
        self.calls: list[list[dict[str, str]]] = []

    def generate(self, messages, **_kwargs):
        self.calls.append(messages)
        return LLMResponse(text=self.reply_text, provider_name="stub", model_id=self.model_id)


# ---------------------------------------------------------------------------
# P0/P1: Memory Bot (ContextMemoryBot + StudentInputHub + SharedMemoryBus)
# ---------------------------------------------------------------------------


def test_memory_bot_concrete_school_double_revision_unexcludes_school():
    bot = ContextMemoryBot()
    world = SharedWorldModel(session_id="audit-double-rev")

    msg1 = "不考浙江大学，我想考复旦大学计算机"
    d1 = decompose_compound_query(msg1)
    bot.update_world_memory(raw_message=msg1, world=world, utterance_id="u1", decomp=d1)
    assert "复旦大学" in world.active_target_schools
    assert "浙江大学" in world.excluded_schools

    msg2 = "改主意了，还是想考浙江大学，不考复旦大学了"
    d2 = decompose_compound_query(
        msg2,
        prev_active_schools=world.active_target_schools,
        prev_excluded_schools=world.excluded_schools,
    )
    snap2, _ = bot.update_world_memory(raw_message=msg2, world=world, utterance_id="u2", decomp=d2)
    assert "浙江大学" in snap2.target_schools
    assert "浙江大学" in world.active_target_schools
    assert "浙江大学" not in world.excluded_schools
    assert "复旦大学" in world.excluded_schools
    assert "复旦大学" not in world.active_target_schools


def test_memory_bot_explicit_alma_mater_target_preserved():
    bot = ContextMemoryBot()
    world = SharedWorldModel(session_id="audit-alma-mater")

    msg = "我是东北大学计算机大三，想留本校考东北大学"
    d = decompose_compound_query(msg)
    snap, _ = bot.update_world_memory(raw_message=msg, world=world, utterance_id="u1", decomp=d)
    assert snap.background_school == "东北大学"
    assert "东北大学" in snap.target_schools
    assert "东北大学" in world.active_target_schools


def test_memory_bot_negated_paths_not_extracted_and_retired():
    bot = ContextMemoryBot()
    world = SharedWorldModel(session_id="audit-neg-paths")

    # Turn 1 sets 保研 + 就业
    m1 = "我是东北大学大三，现在在纠结保研还是直接就业"
    bot.update_world_memory(raw_message=m1, world=world, utterance_id="u1", decomp=decompose_compound_query(m1))
    assert "保研" in world.profile.target_paths
    assert "就业" in world.profile.target_paths

    # Turn 2 explicitly abandons 保研 and 就业, focuses on 考研
    m2 = "我放弃保研了，也不打算直接就业，决定专心考研"
    snap2, _ = bot.update_world_memory(raw_message=m2, world=world, utterance_id="u2", decomp=decompose_compound_query(m2))
    assert snap2.target_paths == ["考研"]
    assert world.profile.target_paths == ["考研"]


def test_memory_bot_merges_second_school_and_renders_avg_score_and_ignores_internal_keys():
    bot = ContextMemoryBot()
    world = SharedWorldModel(session_id="audit-merge-avg")
    # Simulate legacy internal key stored in persisted context_ledger
    world.context_ledger = {"_last_applied_confirmed_profile": {"major": "计算机"}}

    m1 = "我是东北大学金融大三，均分87，想考浙江大学"
    s1, _ = bot.update_world_memory(raw_message=m1, world=world, utterance_id="u1", decomp=decompose_compound_query(m1))
    assert s1.avg_score == 87.0
    archive = render_mentor_student_archive(s1.model_dump())
    assert "均分=87.0" in archive

    m2 = "也想对比一下南京大学"
    d2 = decompose_compound_query(m2, prev_active_schools=world.active_target_schools)
    bot.update_world_memory(raw_message=m2, world=world, utterance_id="u2", decomp=d2)
    assert "南京大学" in world.active_target_schools
    assert "浙江大学" in world.active_target_schools


# ---------------------------------------------------------------------------
# P0/P1/P2: WebSearchBot & FollowUpBot
# ---------------------------------------------------------------------------


def test_web_search_plan_avoids_cs_408_pollution_for_non_cs_and_baoyan():
    med_profile = StudentProfileState(major="临床医学", target_paths=["保研"])
    plan_med = extract_search_plan("我是临床医学大三，想保研华五高校，复试怎么准备", profile=med_profile)
    joined_med = " ".join(plan_med.queries)
    assert "408" not in joined_med
    assert "计算机" not in joined_med
    assert "机试" not in joined_med
    assert "保研" in joined_med or "推免" in joined_med

    fin_profile = StudentProfileState(major="金融", target_paths=["考研"])
    plan_fin = extract_search_plan("我是金融大三，想考复旦大学，复试怎么准备", profile=fin_profile)
    joined_fin = " ".join(plan_fin.queries)
    assert "408" not in joined_fin
    assert "计算机" not in joined_fin


def test_web_search_official_domain_prevents_substring_spoofing():
    assert _is_official_domain("yz.chsi.com.cn") is True
    assert _is_official_domain("chsi.com.cn") is True
    assert _is_official_domain("gs.zju.edu.cn") is True
    assert _is_official_domain("moe.gov.cn") is True
    assert _is_official_domain("fake-moe.gov.cn.evil.com") is False
    assert _is_official_domain("seol.cn") is False
    assert _is_official_domain("notkaoyan.com") is False


def test_web_search_llm_summary_rejects_unknown_source_id_and_excluded_school():
    collected = [
        WebSource(
            id="WEB_1",
            title="南京大学金融专硕复试分数线",
            url="https://yzb.nju.edu.cn/fin",
            domain="yzb.nju.edu.cn",
            snippet="南京大学2026金融专硕复试线385分，包含专业课面试与英语口语考核。",
            query="南京大学 金融 考研 复试",
            is_official=True,
        )
    ]
    plan = SearchPlan(
        should_search=True,
        queries=["南京大学 金融 考研 复试"],
        detected_schools=["南京大学"],
        excluded_schools=["浙江大学"],
    )
    llm = _StubLLM(
        '{"headline":"总览","items":['
        '{"point":"幻觉来源","quote":"完全不相关的捏造信息九十九分","source_id":"WEB_999"},'
        '{"point":"排除高校泄漏","quote":"浙江大学去年录取了很多人","source_id":"WEB_1"},'
        '{"point":"南大分数线","quote":"南京大学2026金融专硕复试线385分，含专业课面试","source_id":"WEB_1"}'
        "]}"
    )
    summary = WebSearchAgent._summarize_sources_with_llm(llm, collected, plan, "南京大学金融复试线")
    assert summary is not None
    assert len(summary["items"]) == 1
    assert summary["items"][0]["source_id"] == "WEB_1"
    assert "浙江大学" not in summary["items"][0]["quote"]


def test_web_search_crag_retry_emits_web_search_result_and_respects_baoyan():
    calls: list[str] = []

    def _backend(query: str, _limit: int, _timeout: float):
        calls.append(query)
        # Fail initial multi-term queries so CRAG empty-retrieval rewrite runs, then succeed on the simplified rewrite
        if query.endswith(" 保研"):
            return [
                {
                    "title": "复旦大学临床医学夏令营预推免通知",
                    "url": "https://gsao.fudan.edu.cn/med-camp",
                    "snippet": "复旦大学医学院2026年优秀大学生夏令营申请条件与考核办法。",
                }
            ]
        return []

    agent = WebSearchAgent(enabled=True, search_backend=_backend)
    events: list[tuple[str, dict]] = []
    world = SharedWorldModel(session_id="audit-crag")
    items, meta = agent.search_for_roundtable(
        message="我是临床医学大三，想保研复旦大学夏令营怎么申请",
        profile=StudentProfileState(major="临床医学", target_paths=["保研"]),
        world=world,
        emit=lambda ev, payload: events.append((ev, payload)),
    )
    assert items
    assert any(ev == "web_search_result" and payload.get("rewritten_by_crag") for ev, payload in events)
    assert any(q.endswith(" 保研") for q in calls)
    assert meta["sources"]


def test_web_search_negated_baoyan_does_not_trigger_baoyan_queries():
    plan = extract_search_plan(
        "我放弃保研了，准备专心考研复旦大学计算机",
        profile=StudentProfileState(major="计算机", target_paths=["保研"]),
    )
    assert plan.stage_tok == "考研"
    joined = " ".join(plan.queries)
    assert "保研" not in joined
    assert "夏令营" not in joined


def test_followup_bot_non_cs_major_avoids_408_and_machine_test():
    world = SharedWorldModel(
        session_id="audit-followup-noncs",
        profile=StudentProfileState(major="临床医学", grade="大二", school_tier="985"),
        context_ledger={
            "background_school": "东北大学",
            "school_tier": "985",
            "major": "临床医学",
            "grade": "大二",
            "grade_detail": "大二上",
            "target_tier_groups": ["华五"],
        },
    )
    out = FollowUpSuggestionBot().generate(
        raw_message="我是大二临床医学学生，想冲华五研究生怎么准备",
        world=world,
        segments=[
            ReplySegment(
                speaker="AcademicPositioningAgent",
                speaker_name="明远",
                text="先稳住专业课绩点",
                verdict="verified",
                confidence=0.8,
                evidence_refs=["u1"],
            )
        ],
        negated_intents=["放弃保研", "不直接就业"],
    )
    joined = " ".join(out["suggestions"])
    assert "408" not in joined
    assert "机试" not in joined
    assert "保研" not in joined
    assert "秋招" not in joined


# ---------------------------------------------------------------------------
# P0/P1: Agent Context Logic (Round-2 Secretary Minutes + Transactive Memory + Exclusion Filter)
# ---------------------------------------------------------------------------


def test_round2_secretary_minutes_and_transactive_memory_injected_into_natural_prompt():
    captured_prompts: list[str] = []

    class _CapturingProvider(LLMProvider):
        name = "capture-cloud"
        model_id = "capture-cloud"

        def generate_stream(self, messages, **_kwargs):
            captured_prompts.append("\n".join(m.get("content", "") for m in messages))
            return LLMResponse(
                text="结合上轮团队共识与待化解分歧，我建议你把重点放在目标院校真题与科研项目补齐上。",
                provider_name="stub",
                model_id=self.model_id,
                usage=TokenUsage(prompt_tokens=40, completion_tokens=30),
            )

        def generate(self, messages, **_kwargs):
            return self.generate_stream(messages, **_kwargs)

    def _fake_retrieve(_query, _role_id=None):
        return [
            EvidenceItem(
                evidence_id="KB_AUDIT_1",
                source="研招网公开资料",
                lang="zh",
                admissions_stage="positioning",
                relevance_sim=0.9,
                student_context="计算机考研冲刺与稳妥择校平衡",
                mentor_response="2026年计算机考研择校建议做好冲刺与稳妥档位平衡，并注重数据结构与科研项目经历。",
            )
        ]

    mvp = DomesticMVP(retrieve=_fake_retrieve)
    cap_prov = _CapturingProvider("capture-cloud", "capture-cloud")
    mvp.registry.providers[cap_prov.name] = cap_prov
    mvp.registry.default_provider = cap_prov.name
    world = SharedWorldModel(
        session_id="audit-r2-ctx",
        active_topic="positioning",
        turn_count=2,
        profile=StudentProfileState(major="计算机", grade="大三", school_tier="985", gpa=3.6),
        history_summaries=[{"user": "第一轮问择校", "assistant": "明远建议稳冲结合，陆沉建议先补算法项目"}],
        mentor_commitments=[
            {
                "turn": 1,
                "role_id": "PathwayPlannerAgent",
                "mentor_name": "陆沉",
                "key_point": "优先把数据结构和操作系统真题刷完再冲名校",
                "evidence_refs": [],
            }
        ],
    )
    result = mvp.run_roundtable_loop(
        message="我还是纠结冲刺和稳妥怎么平衡，帮我继续细化一下",
        world=world,
        graph=SimpleNamespace(add_node=lambda *a, **kw: None, check_provenance_integrity=lambda: True),
        utterance_id="u_r2",
        max_rounds=2,
        strict_rounds=True,
        model_provider="capture-cloud",
    )
    assert result.rounds_executed >= 2
    assert result.evidence_used, "TurnResult.evidence_used should be populated from loop_result"
    assert any("【跨轮团队记忆视图】" in p and "陆沉曾建议" in p for p in captured_prompts)
    assert any("【上轮圆桌纪要与待化解分歧】" in p for p in captured_prompts)
    assert world.history_summaries[-1]["assistant"]


def test_tier_group_exclusions_flow_into_evidence_filter_and_abstention_has_speaker():
    world = SharedWorldModel(
        session_id="audit-tier-excl",
        profile=StudentProfileState(major="计算机", grade="大三", school_tier="985"),
    )
    loop = MultiAgentDiscussionLoop()
    personas = PersonaDirectory(Path("configs/personas"))

    # Student negates 华五 tier group (which expands to 复旦/上交/浙大/南大/中科大 in world.excluded_schools)
    msg = "不想考华五了，我想了解一下2026年哈尔滨工业大学计算机具体复试分数线是多少分"
    evidence_seen: list[str] = []

    def _retrieve(_q, _rid=None):
        return [
            EvidenceItem(
                evidence_id="KB_FUDAN_BAD",
                source="复旦大学研招网",
                lang="zh",
                admissions_stage="positioning",
                relevance_sim=0.92,
                student_context="复旦大学计算机",
                mentor_response="复旦大学2026年计算机复试线为390分。",
            )
        ]

    res = loop.run(
        message=msg,
        world=world,
        utterance_id="u_excl",
        personas=personas,
        scheduler=TurnScheduler(),
        classify_fn=lambda m, w: ("positioning", m),
        confirmed_fn=lambda _m: {},
        retrieve_fn=_retrieve,
        facts_map={},
        generate_mentor_fn=lambda **kw: (evidence_seen.extend(kw.get("evidence", {}).keys()) or None),
        max_rounds=1,
    )
    assert "复旦大学" in world.excluded_schools
    assert "KB_FUDAN_BAD" not in evidence_seen
    # Since the only doc (复旦) was excluded and 哈工大 2026 score is missing, Sufficient Context abstains with non-null speaker
    assert res.stop_reason == "insufficient_context_abstained"
    assert res.segments[0].speaker == "RoundtableSupervisor"
    assert res.segments[0].speaker_name == "圆桌协调官"
    assert world.history_summaries
    # Also ensure SharedMemoryBus view respects excluded tier group members
    mem_view = SharedMemoryBus.build_mentor_memory_view("AcademicPositioningAgent", world)
    assert "华五" in mem_view and "已放弃" in mem_view


def test_clarification_pending_does_not_hijack_hard_ood():
    mvp = DomesticMVP(retrieve=lambda _q, _rid=None: [])
    world = SharedWorldModel(
        session_id="audit-ood-guard",
        clarification_pending=True,
        pending_goal_query="我想考研择校，帮我规划一下目标院校",
    )
    pkt = StudentInputHub().ingest(
        "今天天气怎么样",
        world,
        "u_ood",
        personas=mvp.personas,
        classify_fn=mvp.classify,
        confirmed_fn=lambda _: {},
    )
    assert "我想考研择校" not in pkt.effective_query
    assert world.clarification_pending is True
    assert pkt.topic is None


def test_hybrid_domestic_and_overseas_not_blocked_and_url_stripped():
    class _HybridProvider(LLMProvider):
        name = "hybrid-stub"
        model_id = "hybrid-stub"

        def generate(self, messages, **_kwargs):
            return LLMResponse(
                text=(
                    "你可以把国内985考研和新加坡/港新海外硕士做双线对比，"
                    "具体海外留学申请时间线与官网详见 https://example.edu.cn/apply 供核验。"
                ),
                provider_name="stub",
                model_id=self.model_id,
                usage=TokenUsage(prompt_tokens=30, completion_tokens=30),
            )

    mvp = DomesticMVP(retrieve=lambda _q, _rid=None: [])
    hyb_prov = _HybridProvider("hybrid-stub", "hybrid-stub")
    mvp.registry.providers[hyb_prov.name] = hyb_prov
    mvp.registry.default_provider = hyb_prov.name
    world = SharedWorldModel(
        session_id="audit-hybrid",
        profile=StudentProfileState(major="计算机", grade="大三", school_tier="985", gpa=3.6),
    )
    res = mvp.run_roundtable_loop(
        message="我在纠结国内985考研还是去新加坡留学，怎么双线平衡时间线？",
        world=world,
        graph=SimpleNamespace(add_node=lambda *a, **kw: None, check_provenance_integrity=lambda: True),
        utterance_id="u_hyb",
        max_rounds=1,
        model_provider="hybrid-stub",
    )
    assert res.segments
    assert all(s.verify_note != "boundary_blocked" for s in res.segments)
    joined = " ".join(s.text for s in res.segments)
    assert "新加坡" in joined or "海外" in joined
    assert "https://" not in joined


def test_apply_structured_intake_wipes_stale_twin_fields_and_unexcludes_targets():
    bot = ContextMemoryBot()
    world = SharedWorldModel(
        session_id="audit-intake-wipe",
        profile=StudentProfileState(major="旧专业机械", grade="大一", gpa=3.1, school_tier="双非"),
        profile_seeded_from_twin=True,
        excluded_schools=["浙江大学"],
        context_ledger={"excluded_schools": ["浙江大学"], "excluded_tier_groups": ["华五"]},
    )
    snap = bot.apply_structured_intake(
        world=world,
        intake={
            "background_school": "东北大学",
            "major": "软件工程",
            "grade_detail": "大三上",
            "gpa": "88/100",
            "target_schools": ["浙江大学"],
        },
        utterance_id="u_intake",
    )
    assert world.profile.major == "软件工程"
    assert world.profile.gpa is None
    assert world.profile.avg_score == 88.0
    assert snap.avg_score == 88.0
    assert "浙江大学" in world.active_target_schools
    assert "浙江大学" not in world.excluded_schools
    assert "华五" not in (world.context_ledger.get("excluded_tier_groups") or [])


def test_partial_round2_interruption_preserves_unspoken_mentors():
    world = SharedWorldModel(
        session_id="audit-partial-r2",
        profile=StudentProfileState(major="计算机", grade="大三", school_tier="985", gpa=3.6),
    )
    loop = MultiAgentDiscussionLoop()
    personas = PersonaDirectory(Path("configs/personas"))
    calls = {"r2_count": 0}
    stop_flag = {"stop": False}

    def _gen(**kw):
        role = kw["role"]
        r_idx = kw["round_index"]
        if r_idx >= 2:
            calls["r2_count"] += 1
            if calls["r2_count"] >= 1:
                stop_flag["stop"] = True
        seg = ReplySegment(
            speaker=role.role_id,
            speaker_name=role.cn_name,
            text=f"第{r_idx}轮：{role.cn_name}建议聚焦目标院校核心专业课与项目积累。",
            verdict="verified",
            confidence=0.85,
            evidence_refs=["u_r2_part"],
        )
        return (None, [seg])

    res = loop.run(
        message="我是985计算机大三，GPA3.6，考研择校和复试怎么同步准备？",
        world=world,
        utterance_id="u_r2_part",
        personas=personas,
        scheduler=TurnScheduler(),
        classify_fn=lambda m, w: ("positioning", m),
        confirmed_fn=lambda _m: {},
        retrieve_fn=lambda _q, _rid=None: [
            EvidenceItem(
                evidence_id="KB_PART_1",
                source="研招网公开资料",
                lang="zh",
                admissions_stage="positioning",
                relevance_sim=0.9,
                student_context="计算机考研",
                mentor_response="2026年目标院校复试注重专业课与科研项目。",
            )
        ],
        facts_map={},
        generate_mentor_fn=_gen,
        stopped=lambda: stop_flag["stop"],
        max_rounds=2,
        strict_rounds=True,
    )
    speakers = {s.speaker for s in res.segments}
    assert len(speakers) >= 2, f"Expected all panel mentors preserved, got {speakers}"


def test_bootstrap_session_ai_summary_extracts_headline_not_dict_str(tmp_path: Path):
    mvp = DomesticMVP(retrieve=lambda _q, _rid=None: [])
    mvp.web_search_bot = WebSearchAgent(
        enabled=True,
        search_backend=lambda _q, _lim, _t: [
            {
                "title": "复旦大学计算机考研复试分数线",
                "url": "https://gsao.fudan.edu.cn/cs-score",
                "snippet": "复旦大学2026年计算机专业硕士复试线380分。",
            }
        ],
    )
    store = SQLiteSessionStore(tmp_path / "boot.db")
    app = create_app(service=mvp, store=store, rate_limit_per_min=100)
    client = TestClient(app)
    resp = client.post(
        "/api/v1/session/bootstrap",
        json={
            "session_id": "s-boot-ai",
            "background_school": "东北大学",
            "major": "计算机",
            "grade_detail": "大三",
            "target_schools": ["复旦大学"],
            "run_prefetch": True,
        },
        headers={"X-User-Id": "u-boot"},
    )
    assert resp.status_code == 200
    body = resp.json()
    assert isinstance(body["ai_summary"], str)
    assert not body["ai_summary"].startswith("{")
    assert "复旦大学" in body["ai_summary"] or "原文" in body["ai_summary"]


def test_roundtable_live_api_get_advances_to_completion(tmp_path: Path):
    store = SQLiteSessionStore(tmp_path / "live-poll.db")
    app = create_app(service=DomesticMVP(retrieve=lambda _q, _rid=None: []), store=store, rate_limit_per_min=100)
    client = TestClient(app)
    cat = client.get("/api/v1/catalog").json()
    token = client.post("/api/v1/access-sessions").json()["accessToken"]
    headers = {"Authorization": f"Bearer {token}"}
    preset = cat["presets"][0]
    snap = client.post(
        "/api/v1/sessions",
        json={"config": preset["config"], "roleIds": preset["roleIds"]},
        headers=headers,
    ).json()
    sid = snap["id"]
    polls = 0
    while snap["status"] == "running" and polls < 20:
        snap = client.get(f"/api/v1/sessions/{sid}", headers=headers).json()
        polls += 1
    assert snap["status"] == "completed"
    assert snap["stage"] == "done"
    assert len(snap["turns"]) == preset["config"]["maxTurns"]



# ---------------------------------------------------------------------------
# Pass-2 Deep Audit Regression Tests (RoleBoundary, ActiveClarification,
# WebSearch Multi-Turn/Decomposer, AdminSecretary Excluded-School Conflict,
# Admissions Hierarchy Non-CS Realism, Consistency Check)
# ---------------------------------------------------------------------------


def test_pass2_p0_1_role_boundary_discipline_aware_for_non_cs_majors():
    from collab_mas.collaboration.role_boundary_engine import (
        audit_role_boundary,
        render_role_boundary_prompt,
    )

    med_prompt = render_role_boundary_prompt("CompetencyCoachingAgent", student_major="临床医学")
    assert "408" not in med_prompt
    assert "机试" not in med_prompt
    assert "临床医学" in med_prompt

    med_reply = (
        "临床医学复试重点准备西综306核心病例分析、临床技能操作规范、外语文献阅读与病史采集答辩，"
        "同时尽早进附属医院跟诊积累病例与科研素材。"
    )
    audit = audit_role_boundary(med_reply, "CompetencyCoachingAgent", student_major="临床医学")
    assert audit.passed is True
    assert not audit.critique_issues


def test_pass2_p0_2_clarification_ignores_negated_paths_and_widgets():
    from collab_mas.collaboration.active_clarification import (
        assess_proactive_clarification,
        detect_dynamic_clarification_widgets,
    )

    world = SharedWorldModel(session_id="p2-clarify-neg")
    msg = "我放弃保研了，也不打算就业，大三想规划一下考研择校节奏"
    assess = assess_proactive_clarification(raw_message=msg, world=world)
    slot_keys = [s.slot_key for s in assess.missing_slots]
    assert "summer_camp_target" not in slot_keys
    assert "job_target_spec" not in slot_keys
    assert "postgrad_target_spec" in slot_keys

    widget_ids = [w.field_id for w in detect_dynamic_clarification_widgets(msg, world)]
    assert "target_summer_camp" not in widget_ids


def test_pass2_p0_3_web_search_preserves_alma_mater_turn2_profile_major_and_baoyan_stage():
    # A) Turn 2 follow-up after explicit 留本校 keeps alma mater in detected_schools
    w_bg = SharedWorldModel(
        session_id="p2-ws-bg",
        active_target_schools=["东北大学"],
        context_ledger={"background_school": "东北大学", "target_schools": ["东北大学"], "major": "计算机"},
    )
    plan_bg = extract_search_plan("复试分数线和报录比怎么样？", profile=w_bg.profile, world=w_bg)
    assert "东北大学" in plan_bg.detected_schools

    # B) Direct extract_search_plan(msg, profile=...) without world still respects profile.major
    plan_fin = extract_search_plan(
        "想考复旦大学复试怎么准备",
        profile=StudentProfileState(major="金融", target_paths=["考研"]),
    )
    assert any("金融" in q for q in plan_fin.queries)
    assert "金融" in plan_fin.focus_keywords

    # C) Decomposer search queries respect profile_target_paths=['保研'] without injecting 考研 考纲
    w_by = SharedWorldModel(
        session_id="p2-ws-by",
        active_target_schools=["浙江大学"],
        profile=StudentProfileState(target_paths=["保研"]),
        context_ledger={"target_paths": ["保研"]},
    )
    plan_by = extract_search_plan("浙江大学该怎么准备？", profile=w_by.profile, world=w_by)
    assert all("考研" not in q and "考纲" not in q for q in plan_by.queries)
    assert all("保研" in q or "推免" in q or "夏令营" in q for q in plan_by.queries)


def test_pass2_p0_4_secretary_detects_excluded_school_conflict_and_resolves_round2():
    from collab_mas.collaboration.mas_roundtable_v1_17 import AdminSecretary, StudentInputPacket

    world = SharedWorldModel(
        session_id="p2-sec-excl",
        active_target_schools=["复旦大学"],
        excluded_schools=["浙江大学"],
        context_ledger={"excluded_schools": ["浙江大学"]},
    )
    pkt = StudentInputPacket(
        utterance_id="u_sec_excl",
        raw_message="不考浙江大学了，专心准备复旦大学",
        effective_query="不考浙江大学了，专心准备复旦大学",
        topic="positioning",
    )
    sec = AdminSecretary(world.session_id)
    sec.initialize_from_student(pkt, world, {}, {})
    # Round 1: mentor accidentally recommends excluded 浙江大学
    r1_seg = ReplySegment(
        speaker="AcademicPositioningAgent",
        speaker_name="定位导师",
        text="建议你优先冲刺浙江大学计算机专硕。",
        verdict="verified",
        confidence=0.8,
        evidence_refs=["u1"],
    )
    sec.record_round(1, [r1_seg], pkt, {}, {})
    assert any(c.conflict_id.startswith("excluded_school:浙江大学") and c.status == "open" for c in sec.minutes.conflicts_and_dissent)

    # Round 2: mentor fixes recommendation to 复旦大学 -> conflict auto-resolves
    r2_seg = ReplySegment(
        speaker="AcademicPositioningAgent",
        speaker_name="定位导师",
        text="已尊重你放弃浙江大学的决定，建议集中精力冲刺复旦大学计算机专硕。",
        verdict="verified",
        confidence=0.85,
        evidence_refs=["u1"],
    )
    sec.record_round(2, [r2_seg], pkt, {}, {})
    excl_conflicts = [c for c in sec.minutes.conflicts_and_dissent if c.conflict_id.startswith("excluded_school:浙江大学")]
    assert excl_conflicts and excl_conflicts[0].status == "resolved"


def test_pass2_p1_1_admissions_reality_facts_non_cs_and_negated_baoyan():
    from collab_mas.collaboration.admissions_hierarchy import build_admissions_reality_facts

    rf, _ = build_admissions_reality_facts(
        {
            "background_school": "东北大学",
            "school_tier": "985",
            "major": "临床医学",
            "target_tier_groups": ["华五"],
        },
        "我放弃保研了，我想考华五临床医学",
    )
    assert "计算机" not in rf
    assert "408" not in rf
    assert "临床医学" in rf
    assert "保研/夏令营门道" not in rf


def test_pass2_p1_4_consistency_exempts_supervisor_and_blocks_excluded_school():
    from collab_mas.collaboration.consistency import check_turn

    world = SharedWorldModel(session_id="p2-cons", excluded_schools=["浙江大学"])
    segs = [
        ReplySegment(
            speaker="RoundtableSupervisor",
            speaker_name="圆桌协调官",
            text="请先核对目标院校当届官网公告。",
            verdict="unverified",
            confidence=0.0,
            evidence_refs=["u1"],
            verify_note="system_abstention",
        ),
        ReplySegment(
            speaker="AcademicPositioningAgent",
            speaker_name="定位导师",
            text="建议你优先冲刺浙江大学计算机专硕。",
            verdict="verified",
            confidence=0.8,
            evidence_refs=["u1"],
        ),
    ]
    mentors = {"AcademicPositioningAgent": SimpleNamespace(cn_name="定位导师")}
    report = check_turn(segs, mentors, "positioning", world)
    # RoundtableSupervisor must NOT trigger false role_fidelity block
    assert not any(i.kind == "role_fidelity" and i.segment_index == 0 for i in report.issues)
    # Excluded school recommendation MUST trigger fact_continuity block on segment 1
    assert any(i.kind == "fact_continuity" and i.severity == "block" and i.segment_index == 1 for i in report.issues)
    assert report.passed is False


# ---------------------------------------------------------------------------
# Pass-2 Deep Audit Regressions (P0/P1/P2)
# ---------------------------------------------------------------------------


def test_cross_major_target_college_does_not_overwrite_undergrad_major():
    bot = ContextMemoryBot()
    world = SharedWorldModel(session_id="audit-cross-major-col")
    msg = "我是东北大学机械工程大三，想跨考清华大学计算机学院"
    decomp = decompose_compound_query(msg)
    snap, _ = bot.update_world_memory(raw_message=msg, world=world, utterance_id="u_cm1", decomp=decomp)
    assert snap.background_school == "东北大学"
    assert snap.major == "机械工程"
    assert world.profile.major == "机械工程"
    assert snap.target_major == "计算机科学与技术"
    assert "清华大学" in snap.target_schools


def test_confirmed_profile_clears_twin_seed_and_syncs_grade_detail_and_target_paths():
    from collab_mas.api import confirmed

    world = SharedWorldModel(
        session_id="audit-conf-sync",
        profile=StudentProfileState(major="旧机械", grade="大二", gpa=3.0, school_tier="双非"),
        profile_seeded_from_twin=True,
        context_ledger={"grade": "大二", "grade_detail": "大二上学期", "target_paths": ["考研"]},
    )
    req = SimpleNamespace(
        confirmed_profile=StudentProfileState(grade="大三", major="计算机", target_paths=["保研"]),
        goal=None,
    )
    # Build model_dump(exclude_unset=True) accurately
    req.confirmed_profile = StudentProfileState.model_validate({"grade": "大三", "major": "计算机", "target_paths": ["保研"]})
    confirmed(world, req, "u_conf_1")
    assert world.profile_seeded_from_twin is False
    assert world.profile.gpa is None  # unconfirmed stale twin field wiped
    assert world.profile.grade == "大三"
    assert world.profile.target_paths == ["保研"]

    bot = ContextMemoryBot()
    snap, _ = bot.update_world_memory(
        raw_message="帮我规划一下接下来怎么准备",
        world=world,
        utterance_id="u_conf_1",
        decomp=decompose_compound_query("帮我规划一下接下来怎么准备"),
    )
    assert snap.grade == "大三"
    assert snap.grade_detail == "大三"
    assert snap.target_paths == ["保研"]


def test_prefetched_evidence_namespaced_no_collision_and_preserves_student_context():
    world = SharedWorldModel(
        session_id="audit-pf-ns",
        active_target_schools=["复旦大学"],
        excluded_schools=["浙江大学"],
        prefetched_evidence=[
            {
                "evidence_id": "WEB_1",
                "source": "复旦研招网",
                "student_context": "复旦大学 计算机 考研",
                "mentor_response": "复旦大学计算机专硕复试考核包含机试与面试。",
            },
            {
                "evidence_id": "WEB_2",
                "source": "浙大研招网",
                "student_context": "浙江大学 计算机",
                "mentor_response": "浙江大学计算机复试分数线395分。",
            },
        ],
    )
    ev = {
        "WEB_1": EvidenceItem(
            evidence_id="WEB_1",
            source="实时检索",
            lang="zh",
            admissions_stage="web_live_search",
            relevance_sim=0.9,
            student_context="实时查询",
            mentor_response="复旦大学最新招生目录公告。",
        )
    }
    MultiAgentDiscussionLoop._hydrate_prefetched_evidence(world, ev, "positioning")
    assert "WEB_1" in ev
    assert "WEB_PREFETCH_1" in ev
    assert ev["WEB_PREFETCH_1"].student_context == "复旦大学 计算机 考研"
    assert "WEB_PREFETCH_2" not in ev  # excluded 浙江大学 filtered out


def test_supervisor_synthesis_rejects_excluded_school_and_negated_intent():
    from collab_mas.collaboration.mas_roundtable_v1_17 import (
        RoundtableSupervisor,
        SecretaryMinutes,
        StudentInputPacket,
    )

    sup = RoundtableSupervisor()
    world = SharedWorldModel(
        session_id="audit-sup-excl",
        active_target_schools=["复旦大学"],
        excluded_schools=["浙江大学"],
        context_ledger={"target_schools": ["复旦大学"], "excluded_schools": ["浙江大学"]},
    )
    pkt = StudentInputPacket(
        utterance_id="u_sup",
        raw_message="不考浙江大学，也不打算读博，想考复旦大学专硕",
        effective_query="不考浙江大学，也不打算读博，想考复旦大学专硕",
        topic="positioning",
        negated_intents=["不打算读博"],
        context_memory=world.context_ledger,
    )
    segs = [
        ReplySegment(
            speaker="AcademicPositioningAgent",
            speaker_name="明远",
            text="建议聚焦复旦大学专硕备考节奏。",
            verdict="verified",
            confidence=0.85,
            evidence_refs=["u_sup"],
        )
    ]
    minutes = SecretaryMinutes(session_id="audit-sup-excl")

    bad_school_llm = _StubLLM("综合建议你优先冲刺浙江大学计算机专硕，同步推进专业课复习。")
    assert sup.synthesize_summary_with_llm(bad_school_llm, pkt, minutes, segs, world=world) == ""

    bad_phd_llm = _StubLLM("综合建议优先考虑直博复旦大学，提前联系课题组导师。")
    assert sup.synthesize_summary_with_llm(bad_phd_llm, pkt, minutes, segs, world=world) == ""

    good_llm = _StubLLM("综合建议优先锁定复旦大学计算机专硕，本周先核对最新考试科目并启动第一轮真题计划。")
    out = sup.synthesize_summary_with_llm(good_llm, pkt, minutes, segs, world=world)
    assert "复旦大学" in out


def test_arbitrate_and_synthesize_filters_excluded_school_recommendations():
    from collab_mas.collaboration.mas_roundtable_v1_17 import (
        RoundtableSupervisor,
        SecretaryMinutes,
        StudentInputPacket,
    )

    sup = RoundtableSupervisor()
    world = SharedWorldModel(
        session_id="audit-arb-excl",
        active_target_schools=["复旦大学"],
        excluded_schools=["浙江大学"],
        context_ledger={"target_schools": ["复旦大学"], "excluded_schools": ["浙江大学"]},
    )
    pkt = StudentInputPacket(
        utterance_id="u_arb",
        raw_message="不考浙江大学了，想考复旦大学",
        effective_query="不考浙江大学了，想考复旦大学",
        topic="positioning",
        context_memory=world.context_ledger,
    )
    seg_bad = ReplySegment(
        speaker="AcademicPositioningAgent",
        speaker_name="明远",
        text="建议优先冲刺浙江大学。同时可以把复旦大学作为主目标核对科目。",
        verdict="verified",
        confidence=0.8,
        evidence_refs=["u_arb"],
    )
    seg_good = ReplySegment(
        speaker="PathwayStrategyAgent",
        speaker_name="陆沉",
        text="围绕复旦大学专业目录尽早规划数学与专业课节奏。",
        verdict="verified",
        confidence=0.85,
        evidence_refs=["u_arb"],
    )
    personas = PersonaDirectory(Path("configs/personas"))
    mentors = {r.role_id: r for r in personas.route("positioning", None, [])}
    final_segs, final_reply, _, _ = sup.arbitrate_and_synthesize(
        pkt, SecretaryMinutes(session_id="audit-arb-excl"), [seg_bad, seg_good], mentors, world
    )
    assert final_segs
    assert "浙江大学" not in final_reply
    assert "复旦大学" in final_reply


def test_classify_continuity_shortcut_does_not_hijack_ood_or_glue_stale_parenthetical():
    mvp = DomesticMVP(retrieve=lambda _q, _rid=None: [])
    world = SharedWorldModel(
        session_id="audit-cls-ood",
        active_topic="positioning",
        last_on_task_query="我想考华五计算机研究生怎么规划",
    )
    t_ood, q_ood = mvp.classify("谢谢，帮我写一段Python冒泡排序代码", world)
    assert t_ood is None
    assert q_ood == ""

    t_ok, q_ok = mvp.classify("谢谢，接下来继续帮我规划", world)
    assert t_ok is not None
    assert "延续议题" not in q_ok
    assert "华五" not in q_ok


def test_web_search_ai_summary_includes_target_tier_group_label():
    from collab_mas.retrieval.web_search_bot import _build_ai_web_summary

    plan = SearchPlan(
        should_search=True,
        queries=["复旦大学 计算机 考研 复试"],
        target_tier_groups=["华五"],
        focus_keywords=["华五", "计算机"],
    )
    src = WebSource(
        id="WEB_1",
        title="复旦大学计算机考研复试分数线",
        url="https://gsao.fudan.edu.cn/cs",
        domain="gsao.fudan.edu.cn",
        snippet="复旦大学计算机复试线380分。",
        query="复旦大学 计算机 考研 复试",
        is_official=True,
    )
    summary = _build_ai_web_summary([src], plan)
    assert "华五" in summary["headline"]


def test_p0_memory_bot_prior_exclusion_does_not_wipe_targets_on_later_addition():
    """P0-1: Historical prev_excluded_schools must NOT trigger is_goal_switch and wipe active targets on later turns."""
    bot = ContextMemoryBot()
    world = SharedWorldModel(session_id="audit-p0-prior-excl")

    m1 = "不考复旦大学了，我想考浙江大学计算机"
    d1 = decompose_compound_query(m1)
    snap1, _ = bot.update_world_memory(raw_message=m1, world=world, utterance_id="u1", decomp=d1)
    assert "浙江大学" in snap1.target_schools
    assert "复旦大学" in world.excluded_schools
    world.turn_count = 1

    # Turn 2 adds a backup school without switching away from 浙江大学
    m2 = "另外保底也可以考虑电子科技大学"
    d2 = decompose_compound_query(
        m2,
        prev_active_schools=world.active_target_schools,
        prev_excluded_schools=world.excluded_schools,
    )
    assert d2.turn_negated_schools == []
    snap2, _ = bot.update_world_memory(raw_message=m2, world=world, utterance_id="u2", decomp=d2)
    assert "浙江大学" in snap2.target_schools
    assert "电子科技大学" in snap2.target_schools
    assert "浙江大学" in world.active_target_schools
    assert "电子科技大学" in world.active_target_schools
    assert "复旦大学" in world.excluded_schools
    # No spurious DELETE op emitted on Turn 2 for historical Turn-1 exclusion
    turn2_deletes = [op for op in snap2.memory_ops if op.get("turn") == 2 and op.get("op") == "DELETE"]
    assert not turn2_deletes


def test_p0_web_search_tier_group_excludes_explicitly_excluded_member():
    """P0-2: Expanding target tier group (华五) must filter out any excluded member (复旦大学)."""
    world = SharedWorldModel(
        session_id="audit-p0-group-excl",
        excluded_schools=["复旦大学"],
        context_ledger={
            "background_school": "东北大学",
            "school_tier": "985",
            "major": "软件工程",
            "target_tier_groups": ["华五"],
            "excluded_schools": ["复旦大学"],
            "target_paths": ["考研"],
        },
    )
    plan = extract_search_plan("我想考华五，但不考复旦大学", profile=world.profile, world=world)
    joined = " ".join(plan.queries)
    assert "复旦大学" not in joined
    assert any(s in joined for s in ("上海交通大学", "浙江大学", "南京大学", "中国科学技术大学", "华五"))


def test_p0_student_input_hub_wipes_stale_twin_before_building_constraints():
    """P0-3: Stale cross-session StudentTwin profile must be purged BEFORE persona_runtime & explicit_constraints."""
    personas = PersonaDirectory(Path("configs/personas"))
    mvp = DomesticMVP(retrieve=lambda _q, _rid=None: [])
    world = SharedWorldModel(
        session_id="audit-p0-stale-twin",
        profile=StudentProfileState(school_tier="双非一本", major="金融", grade="大三", avg_score=82.0),
        profile_seeded_from_twin=True,
    )
    hub = StudentInputHub()
    pkt = hub.ingest(
        "我是东北大学软件学院大二上绩点3.2，想考清北计算机专业",
        world,
        "u1",
        personas=personas,
        classify_fn=mvp.classify,
        confirmed_fn=mvp.confirmed_from_text,
    )
    joined_constraints = " ".join(pkt.explicit_constraints)
    assert "院校层次:985" in joined_constraints
    assert "专业:软件工程" in joined_constraints
    assert "年级:大二" in joined_constraints
    assert "双非一本" not in joined_constraints
    assert "专业:金融" not in joined_constraints
    assert "年级:大三" not in joined_constraints


def test_p1_memory_bot_retires_negated_degree_and_post_negated_tier_group():
    """P1-1: Post-position tier-group negation (华五算了) and negated degree (不考学硕) are retired cleanly."""
    bot = ContextMemoryBot()
    world = SharedWorldModel(session_id="audit-p1-deg-grp")

    m1 = "我想考华五计算机学硕"
    bot.update_world_memory(raw_message=m1, world=world, utterance_id="u1", decomp=decompose_compound_query(m1))
    world.turn_count = 1

    m2 = "华五算了，不考学硕了，改考中坚985专硕"
    snap2, _ = bot.update_world_memory(
        raw_message=m2,
        world=world,
        utterance_id="u2",
        decomp=decompose_compound_query(m2, prev_excluded_schools=world.excluded_schools),
    )
    assert "华五" in snap2.excluded_tier_groups
    assert "华五" not in snap2.target_tier_groups
    assert "中坚985" in snap2.target_tier_groups
    assert "学硕" not in snap2.degree_types
    assert "专硕" in snap2.degree_types


def test_p1_short_followup_enriched_query_keeps_background_and_excluded_clean():
    """P1-3: Short follow-up enriched_query must prefix alma mater & omit excluded schools so SearchBot never misparses."""
    bot = ContextMemoryBot()
    world = SharedWorldModel(session_id="audit-p1-short-followup")

    m1 = "我是东北大学软件学院大二，想考华五，但不考复旦大学"
    bot.update_world_memory(raw_message=m1, world=world, utterance_id="u1", decomp=decompose_compound_query(m1))
    world.turn_count = 1

    m2 = "考研"
    _, enriched = bot.update_world_memory(
        raw_message=m2,
        world=world,
        utterance_id="u2",
        decomp=decompose_compound_query(
            m2,
            prev_active_schools=world.active_target_schools,
            prev_excluded_schools=world.excluded_schools,
        ),
    )
    assert "复旦大学" not in enriched
    assert "本科在东北大学" in enriched
    plan = extract_search_plan(enriched, profile=world.profile, world=world)
    assert "东北大学" not in plan.detected_schools
    assert "复旦大学" not in " ".join(plan.queries)


def test_p1_web_search_llm_fallback_reports_false_and_decodes_gb18030():
    """P1-3 & P2-4: Failed LLM query refinement reports llm_powered=False; GB18030 .edu.cn bytes decode cleanly."""
    from collab_mas.retrieval.web_search_bot import _decode_http_bytes

    bad_llm = _StubLLM("这不是有效的JSON数组")
    plan = SearchPlan(should_search=True, queries=["南京大学 计算机 考研 复试"])
    queries, used = WebSearchAgent._refine_queries_with_llm(bad_llm, "南京大学计算机复试", plan)
    assert used is False
    assert queries == ["南京大学 计算机 考研 复试"]

    gbk_html = '<html><head><meta charset="gb2312"></head><body>南京大学研究生招生简章复试分数线</body></html>'.encode("gb18030")
    decoded = _decode_http_bytes(gbk_html, "text/html")
    assert "南京大学研究生招生简章复试分数线" in decoded


def test_p1_admin_secretary_compact_brief_retains_constraints_and_clears_stale_summary():
    """P0-4: AdminSecretary.render_compact_brief preserves constraints/conflicts alongside llm_summary and resets per round."""
    from collab_mas.collaboration.mas_roundtable_v1_17 import (
        AdminSecretary,
        ConflictRecord,
        ConstraintEntry,
    )

    sec = AdminSecretary("audit-sec-brief")
    sec.minutes.verified_constraints.append(ConstraintEntry(key="院校层次", value="985", polarity="affirm"))
    sec.minutes.conflicts_and_dissent.append(
        ConflictRecord(
            conflict_id="c1",
            dimension="master_track",
            mentor_a="明远",
            stance_a="学硕",
            mentor_b="陆沉",
            stance_b="专硕",
            status="open",
            detected_round=1,
        )
    )
    sec.minutes.llm_summary = "第一轮导师达成初步分工。"
    brief = sec.render_compact_brief()
    assert "985" in brief
    assert "第一轮导师达成初步分工" in brief
    assert "待化解" in brief or "须化解分歧" in brief

    # Recording Round 2 clears Round 1's stale llm_summary until Round 2 is explicitly summarized
    from collab_mas.collaboration.mas_roundtable_v1_17 import StudentInputPacket

    sec.record_round(2, [], StudentInputPacket(utterance_id="u1", raw_message="test"), {}, {})
    assert sec.minutes.llm_summary == ""


def test_p1_critique_negated_intents_and_followup_baoyan_only_and_summary_guard():
    """P1-4e & P2-1: critique_mentor_draft catches negated_intents; FollowUpBot honors baoyan-only and guards llm summary."""
    from collab_mas.collaboration.admissions_hierarchy import critique_mentor_draft

    issues = critique_mentor_draft(
        "建议优先冲夏令营拿推免资格，提前准备保研材料并联系导师。",
        context_memory={"school_tier": "985", "grade": "大三"},
        raw_message="我放弃保研了，想考研",
        negated_intents=["放弃保研"],
    )
    assert any("放弃保研" in iss for iss in issues)

    world = SharedWorldModel(
        session_id="audit-followup-baoyan-only",
        profile=StudentProfileState(major="计算机", grade="大二", school_tier="985", target_paths=["保研"]),
        excluded_schools=["复旦大学"],
        context_ledger={
            "background_school": "东北大学",
            "school_tier": "985",
            "major": "计算机",
            "grade": "大二",
            "grade_detail": "大二上",
            "target_tier_groups": ["清北"],
            "target_paths": ["保研"],
            "excluded_schools": ["复旦大学"],
        },
    )
    leaking_llm = _StubLLM(
        '{"context_summary":"学生想考虑复旦大学和清北保研。","suggestions":["复旦大学夏令营难吗？","清北保研夏令营需要准备什么？"]}'
    )
    out = FollowUpSuggestionBot().generate(
        raw_message="大二想保研清北，不考复旦大学",
        world=world,
        segments=[
            ReplySegment(
                speaker="AcademicPositioningAgent",
                speaker_name="明远",
                text="先冲高绩点和科研产出",
                verdict="verified",
                confidence=0.8,
                evidence_refs=["u1"],
            )
        ],
        negated_intents=["放弃考研"],
        llm_provider=leaking_llm,
    )
    assert "复旦大学" not in out["context_summary"]
    joined = " ".join(out["suggestions"])
    assert "复旦大学" not in joined
    assert "408" not in joined
    assert "统考名额" not in joined

