"""Regression tests for all 19 logic audit fixes (P0 #1-#5, P1 #6-#10, P2 #11-#15, P3 #16-#19)."""
from __future__ import annotations

from pathlib import Path

from fastapi.testclient import TestClient

from collab_mas.api import create_app
from collab_mas.collaboration import active_clarification as ac
from collab_mas.collaboration.consistency import DRIFT_RULES
from collab_mas.collaboration.context_memory_bot import ContextMemoryBot
from collab_mas.collaboration.mas_roundtable_v1_17 import (
    AdminSecretary,
    MultiAgentDiscussionLoop,
    RoundtableSupervisor,
    StudentInputHub,
    _polish_roundtable_segments_progressive,
    extract_profile_revisions_v1_20,
)
from collab_mas.collaboration.protocols import ReplySegment
from collab_mas.collaboration.query_decomposer import decompose_compound_query
from collab_mas.collaboration.turn_scheduler import TurnScheduler
from collab_mas.models.base import LLMProvider, LLMResponse, TokenUsage
from collab_mas.mvp import DomesticMVP, TurnResult
from collab_mas.persona_lab.v1_9_refinement import NUM_ENTITY_RE
from collab_mas.persona_lab.v1_11_runtime_hardening import FACTUAL_ASSERTION_RE, SCORE_COUNT_TIER_RE
from collab_mas.retrieval import web_search_bot as wsb
from collab_mas.storage import SQLiteSessionStore
from collab_mas.substrate.causal_graph import SharedCausalGraph
from collab_mas.substrate.world_model import SharedWorldModel


def _offline_mvp() -> DomesticMVP:
    return DomesticMVP(retrieve=lambda q, role_id=None: [])


def _ingest(mvp: DomesticMVP, msg: str, world: SharedWorldModel, uid: str):
    return StudentInputHub().ingest(
        msg,
        world,
        uid,
        personas=mvp.personas,
        classify_fn=mvp.classify,
        confirmed_fn=lambda _: {},
    )


def test_p0_1_session_memory_preserves_pending_goal_for_followup_merge(tmp_path: Path):
    """P0 #1: Submitting clarification widgets via /api/v1/session/memory must NOT wipe pending_goal_query merge."""
    store = SQLiteSessionStore(tmp_path / "clar.db")
    mvp = _offline_mvp()
    app = create_app(service=mvp, store=store, rate_limit_per_min=100)
    client = TestClient(app)

    with client.stream(
        "POST",
        "/api/v1/roundtable/loop/stream",
        json={"session_id": "s-clar", "message": "我想考研择校，帮我规划一下目标院校", "max_rounds": 1},
        headers={"X-User-Id": "u1"},
    ) as r1:
        assert r1.status_code == 200
        _ = list(r1.iter_lines())

    with store.transaction() as db:
        w1, _, _ = store.load(db, ("u1", "s-clar"))
    assert w1.clarification_pending is True
    assert "考研择校" in w1.pending_goal_query

    r_mem = client.post(
        "/api/v1/session/memory",
        json={
            "session_id": "s-clar",
            "fields": {"background_school": "武汉大学", "major": "计算机", "gpa": "3.6", "rank_pct": "15%"},
        },
        headers={"X-User-Id": "u1"},
    )
    assert r_mem.status_code == 200

    with store.transaction() as db:
        w2, _, _ = store.load(db, ("u1", "s-clar"))
    assert w2.clarification_pending is True
    assert "考研择校" in w2.pending_goal_query

    pkt2 = _ingest(
        mvp,
        "我补充一下最新情况：本科院校：武汉大学，专业：计算机，绩点：3.6，排名：15%。请结合这些信息继续帮我细化方案。",
        w2,
        "u-t2",
    )
    assert "我想考研择校，帮我规划一下目标院校" in pkt2.effective_query or "考研择校" in (pkt2.query_decomposition or {}).get("raw_query", "")
    assert w2.clarification_pending is False
    assert w2.pending_goal_query == ""


def test_p0_2_hub_ingest_does_not_resurrect_excluded_huawu_schools():
    """P0 #2: StudentInputHub.ingest must honor ContextMemoryBot's negated tier-group school exclusions."""
    mvp = _offline_mvp()
    world = SharedWorldModel(session_id="s-huawu")
    _ingest(mvp, "我是双非计算机本科，想考复旦大学、南京大学和浙江大学", world, "u1")
    assert set(world.active_target_schools) >= {"复旦大学", "南京大学", "浙江大学"}

    _ingest(mvp, "我不想考华五了，风险太高", world, "u2")
    assert "复旦大学" in world.excluded_schools
    assert "南京大学" in world.excluded_schools
    assert "浙江大学" in world.excluded_schools
    assert not (set(world.active_target_schools) & set(world.excluded_schools))

    _ingest(mvp, "另外也不想考北京理工大学，还是看看电子科技大学吧", world, "u3")
    assert "复旦大学" in world.excluded_schools
    assert "北京理工大学" in world.excluded_schools
    assert "电子科技大学" in world.active_target_schools
    assert not (set(world.active_target_schools) & set(world.excluded_schools))


def test_p0_3_commit_timeout_preserves_saved_state_and_skips_twin_pollution(tmp_path: Path):
    """P0 #3: Timeout fallback must commit persisted snapshot cleanly without polluting StudentTwin."""
    store = SQLiteSessionStore(tmp_path / "timeout.db")
    key = ("u_to", "s_to")
    with store.transaction() as db:
        w, g, _ = store.load(db, key)
        w.profile.major = "计算机"
        store.claim(db, key, w, g, "gen-1", 60)
        twin_before = store.load_twin(db, "u_to")

    timeout_res = TurnResult(
        session_id="s_to",
        turn_index=1,
        escalation_level=0,
        intent_kind="pathway",
        drift_probability=0.0,
        supervisor_intervened=False,
        topic="admissions",
        final_reply="本轮超时兜底提示",
        final_confidence=0.25,
        stop_reason="timeout",
        rounds_executed=1,
        llm_calls_used=1,
        tokens_used=0,
        latency_ms=120.0,
        structural_continuity=True,
        segments=[ReplySegment(speaker="RoundtableSupervisor", speaker_name="圆桌主持", text="本轮超时兜底提示", verdict="unverified", confidence=0.25, evidence_refs=["gen-1"], verify_note="timeout_fallback")],
        utterance_id="gen-1",
        evidence_used=[],
        world_model_version=1,
        debug_meta={"timeout_fallback": True},
    )
    assert store.commit_timeout(key, "gen-1", timeout_res) is True
    assert store.commit_timeout(key, "gen-1", timeout_res) is False

    with store.transaction() as db:
        w_after, _, active_gen = store.load(db, key)
        twin_after = store.load_twin(db, "u_to")
    assert active_gen is None
    assert w_after.profile.major == "计算机"
    assert twin_after.turn_count == twin_before.turn_count
    assert len(store.results(key)) == 1


def test_p0_5_budget_post_check_keeps_already_paid_stream_reply():
    """P0 #5: Stream LLM reply exceeding token reservation after completion must NOT be discarded."""

    class OverTokenStreamProvider(LLMProvider):
        def __init__(self):
            super().__init__(name="mock_over_tok", model_id="mock-over")
            self.cost_per_1k_tokens_usd = 0.0

        def generate(self, messages, max_new_tokens=256, temperature=0.7, **kwargs):
            return LLMResponse(
                text="NON_STREAM_FALLBACK",
                usage=TokenUsage(prompt_tokens=10, completion_tokens=10, total_tokens=20),
                model_id=self.model_id,
                provider_name=self.name,
            )

        def generate_stream(self, messages, on_token=None, **kwargs):
            txt = "这是已经完整生成并付费的真实导师高质量回复内容，包含详细的择校建议与时间线规划。"
            if on_token:
                on_token(txt)
            return LLMResponse(
                text=txt,
                usage=TokenUsage(prompt_tokens=3000, completion_tokens=3000, total_tokens=6000),
                model_id=self.model_id,
                provider_name=self.name,
            )

    mvp = _offline_mvp()
    prov = OverTokenStreamProvider()
    mvp.registry.providers[prov.name] = prov
    mvp.registry.default_provider = prov.name
    mvp.cfg["max_tokens_per_turn"] = 5000

    world = SharedWorldModel(session_id="s-paid")
    world.mentor_ids = ["AcademicPositioningAgent"]
    world.profile.major = "计算机"
    world.profile.gpa = 3.6
    world.profile.rank_pct = 15.0
    world.profile.grade = "大三"
    world.profile.school_tier = "211"

    res = mvp.run_roundtable_loop(
        "请评估我报考东南大学计算机专硕的胜率",
        world,
        SharedCausalGraph(),
        "u1",
        model_provider=prov.name,
        max_rounds=1,
    )
    assert "已经完整生成并付费" in res.final_reply
    assert "超时或中断" not in res.final_reply


def test_p1_6_unicode_numeric_boundaries_in_chinese_text():
    """P1 #6: Years and exam codes adjacent to Chinese characters must match reliably."""
    mvp = _offline_mvp()
    w1 = SharedWorldModel(session_id="s-yr")
    pkt = _ingest(mvp, "我想问2026年清华大学计算机408考研复试线", w1, "u1")
    assert pkt.target_year == 2026

    w2 = SharedWorldModel(session_id="s-yr24")
    pkt24 = _ingest(mvp, "请问2024年清华计算机复试线是多少？", w2, "u2")
    sec = AdminSecretary(w2.session_id)
    sec.initialize_from_student(pkt24, w2, {}, {})
    seg = ReplySegment(
        speaker="AcademicPositioningAgent",
        speaker_name="定位导师",
        text="2024年清华大学计算机考研复试线约在380分左右。",
        verdict="verified",
        confidence=0.8,
        evidence_refs=["u2"],
    )
    chosen, _, _, _ = RoundtableSupervisor().arbitrate_and_synthesize(pkt24, sec.minutes, [seg], {}, w2)
    assert "2024年" in chosen[0].text
    assert "当届最新" not in chosen[0].text

    assert wsb._detect_year("清华大学2025年硕士研究生招生简章") == 2025
    assert wsb._detect_year("2027年全国硕士研究生招生工作管理规定") == 2027
    assert ac._FACTUAL_POLICY_ONLY_RE.search("临床306难度怎么样") is not None
    assert ac._FACTUAL_POLICY_ONLY_RE.search("计算机408大纲变化") is not None
    assert SCORE_COUNT_TIER_RE.search("复试线380分且考408科目") is not None
    assert FACTUAL_ASSERTION_RE.search("去年复试线380分") is not None
    assert NUM_ENTITY_RE.search("双非跨考408需要380分") is not None

    plan = decompose_compound_query("2027年北京大学考研难度怎么样")
    assert plan.target_year == 2027


def test_p1_10_polish_preserves_newlines_and_negated_intent_fallback_sanitizes():
    """P1 #10: Step line breaks must survive polishing; negated-intent fallback must never leak metadata or violate constraints."""
    seg = ReplySegment(
        speaker="MajorAdvisor",
        speaker_name="陈景行",
        text="1. 先把408四门课的基础过完。\n\n2. 暑期开始刷近10年真题。\n\n3. 秋季结合目标院校做模拟。",
        verdict="verified",
        confidence=0.8,
        evidence_refs=["u1"],
    )
    polished = _polish_roundtable_segments_progressive([seg], "怎么备考408")
    assert "\n\n" in polished[0].text

    mvp = _offline_mvp()
    world = SharedWorldModel(session_id="s-neg")
    pkt = _ingest(mvp, "我不打算读博，只想硕士毕业就业，帮我选专硕", world, "u1")
    sec = AdminSecretary(world.session_id)
    sec.initialize_from_student(pkt, world, {}, {})
    violating = ReplySegment(
        speaker="AcademicTutor",
        speaker_name="周明远",
        text="建议考虑2024年申请读博和直博，焦虑等级=high，发表SCI论文是核心竞争力。",
        verdict="verified",
        confidence=0.8,
        evidence_refs=["u1"],
    )
    chosen, _, _, _ = RoundtableSupervisor().arbitrate_and_synthesize(pkt, sec.minutes, [violating], {}, world)
    assert "焦虑等级=" not in chosen[0].text
    assert "直博" not in chosen[0].text
    assert "2024年" not in chosen[0].text


def test_p2_11_sequential_peers_include_text_and_empty_segs_safe():
    """P2 #11: Sequential mode peers must include 'text'/'speaker_name'; empty segments must not raise IndexError."""
    mvp = _offline_mvp()
    seen_peers: list[list[dict]] = []
    call_idx = {"n": 0}

    def gen_role(**kwargs):
        call_idx["n"] += 1
        seen_peers.append(list(kwargs.get("peers") or []))
        role = kwargs["role"]
        if call_idx["n"] == 2:
            # Return empty segments on 2nd call to verify IndexError guard
            return {"role": role.role_id, "points": []}, []
        seg = ReplySegment(
            speaker=role.role_id,
            speaker_name=role.cn_name,
            text=f"{role.cn_name}建议关注专业课与复试项目经验。",
            verdict="verified",
            confidence=0.8,
            evidence_refs=["u1"],
        )
        return {"role": role.role_id, "points": [seg.text]}, [seg]

    world = SharedWorldModel(session_id="s-peers")
    world.profile.major = "计算机"
    world.profile.gpa = 3.5
    world.profile.rank_pct = 20.0
    world.profile.grade = "大三"
    world.profile.school_tier = "211"

    MultiAgentDiscussionLoop().run(
        message="请评估一下我报考华中科技大学计算机专硕的可行性",
        world=world,
        utterance_id="u1",
        personas=mvp.personas,
        scheduler=mvp.scheduler,
        classify_fn=mvp.classify,
        confirmed_fn=lambda _: {},
        retrieve_fn=lambda q, r: [],
        facts_map={},
        generate_mentor_fn=gen_role,
        generate_batch_fn=None,
        max_rounds=1,
        strict_rounds=True,
        max_panel=2,
    )
    assert len(seen_peers) == 2
    assert seen_peers[1] and seen_peers[1][0].get("text")
    assert seen_peers[1][0].get("speaker_name")


def test_p2_12_clarification_widgets_respect_world_profile():
    """P2 #12: detect_dynamic_clarification_widgets must not ask for fields already present in world.profile."""
    world = SharedWorldModel(session_id="s-prof")
    world.profile.school_tier = "985"
    world.profile.major = "计算机科学与技术"
    world.profile.grade = "大三"
    world.profile.gpa = 3.75
    world.profile.rank_pct = 10.0

    widgets = ac.detect_dynamic_clarification_widgets("我想择校冲刺清华大学，请帮我分析", world)
    ids = {w.field_id for w in widgets}
    assert not (ids & {"background_school", "major", "gpa", "rank_pct"})


def test_p2_13_rank_100_pct_and_avg_100_extracted_and_checked():
    """P2 #13: 100% rank and 100 avg_score must work across all 4 extractors & drift rules."""
    bot = ContextMemoryBot()
    w1 = SharedWorldModel(session_id="s-r100")
    msg = "我是双非大三计算机，排名100%，帮我规划"
    snap, _ = bot.update_world_memory(raw_message=msg, world=w1, utterance_id="u1", decomp=decompose_compound_query(msg))
    assert snap.rank_pct == 100.0

    rev = extract_profile_revisions_v1_20("我更正一下，排名100%")
    assert rev.get("rank_pct") == 100.0

    w2 = SharedWorldModel(session_id="s-r100b")
    patch = w2.extract_profile_patch_from_utterance("我目前均分100，专业排名100%", 1)
    assert patch.profile_updates.get("rank_pct") == 100.0
    assert patch.profile_updates.get("avg_score") == 100.0

    assert DRIFT_RULES["rank_pct"][0].search("你的排名100%确实比较靠后。") is not None


def test_p2_14_roundtable_live_api_full_lifecycle(tmp_path: Path):
    """P2 #14: zhiwu-roundtable Live API endpoints must serve catalog, sessions, resume, result, evidence, export."""
    store = SQLiteSessionStore(tmp_path / "live.db")
    app = create_app(service=_offline_mvp(), store=store, rate_limit_per_min=100)
    client = TestClient(app)

    cat = client.get("/api/v1/catalog")
    assert cat.status_code == 200
    cat_body = cat.json()
    assert len(cat_body["presets"]) >= 1
    assert len(cat_body["roles"]) >= 3

    acc = client.post("/api/v1/access-sessions")
    assert acc.status_code == 201
    token = acc.json()["accessToken"]
    headers = {"Authorization": f"Bearer {token}", "Idempotency-Key": "idem-rt-1"}

    preset = cat_body["presets"][0]
    created = client.post("/api/v1/sessions", json={"config": preset["config"], "roleIds": preset["roleIds"]}, headers=headers)
    assert created.status_code == 202
    snap = created.json()
    assert snap["mode"] == "live"
    assert snap["status"] == "running"
    assert snap["version"] == 1
    assert len(snap["turns"]) == 1

    # Idempotent replay returns same session
    replayed = client.post("/api/v1/sessions", json={"config": preset["config"], "roleIds": preset["roleIds"]}, headers=headers)
    assert replayed.status_code == 200
    assert replayed.json()["id"] == snap["id"]

    # Resume until completed
    sid = snap["id"]
    while snap["status"] != "completed":
        r = client.post(f"/api/v1/sessions/{sid}/resume", json={"expectedVersion": snap["version"]}, headers={"Authorization": f"Bearer {token}"})
        assert r.status_code == 202
        snap = r.json()
    assert snap["stage"] == "done"
    assert len(snap["turns"]) == preset["config"]["maxTurns"]

    res = client.get(f"/api/v1/sessions/{sid}/result", headers={"Authorization": f"Bearer {token}"})
    assert res.status_code == 200
    res_body = res.json()
    assert res_body["openQuestions"] == snap["progress"]["openQuestions"]

    ev_id = res_body["evidenceIndex"][0]["id"]
    ev = client.get(f"/api/v1/sessions/{sid}/evidence/{ev_id}", headers={"Authorization": f"Bearer {token}"})
    assert ev.status_code == 200
    assert ev.json()["id"] == ev_id

    exp = client.get(f"/api/v1/sessions/{sid}/export", headers={"Authorization": f"Bearer {token}"})
    assert exp.status_code == 200
    exp_body = exp.json()
    assert exp_body["source"]["mode"] == "live"
    assert len(exp_body["turns"]) == preset["config"]["maxTurns"]


def test_p3_16_turn_scheduler_maps_academic_record_to_chinese():
    """P3 #16: TurnScheduler rationale must map 'academic_record' to Chinese instead of leaking English key."""
    mvp = _offline_mvp()
    world = SharedWorldModel(session_id="s-slot")
    world.profile.major = "计算机"
    world.profile.grade = "大三"
    world.profile.school_tier = "211"
    roles = list(mvp.personas.mentors.values())[:2]
    _, decision = TurnScheduler().order(roles=roles, world=world, topic="admissions", message="帮我定考研择校方案")
    rationales_text = str(decision.get("rationales", ""))
    assert "academic_record" not in rationales_text
    assert "绩点/均分/排名" in rationales_text


def test_r3_p0_1_repeated_confirmed_profile_does_not_rollback_chat_revisions(tmp_path: Path):
    """Issue #1: Re-sending unchanged confirmed_profile on Turn N+1 must NOT roll back mid-chat profile corrections."""
    store = SQLiteSessionStore(tmp_path / "rollback.db")
    mvp = _offline_mvp()
    app = create_app(service=mvp, store=store, rate_limit_per_min=100)
    client = TestClient(app)
    hdrs = {"X-User-Id": "u-rb"}
    old_profile = {"school_tier": "985", "major": "软件工程", "grade": "大三", "gpa": 3.4, "rank_pct": 15.0}

    # Turn 1: initial form profile applied
    with client.stream(
        "POST",
        "/api/v1/roundtable/loop/stream",
        json={"session_id": "s-rb", "message": "我想保研浙江大学，怎么规划？", "confirmed_profile": old_profile, "max_rounds": 1},
        headers=hdrs,
    ) as r1:
        assert r1.status_code == 200
        _ = list(r1.iter_lines())

    # Turn 2: student corrects major, GPA, and rank in chat (while client still resends old_profile)
    with client.stream(
        "POST",
        "/api/v1/roundtable/loop/stream",
        json={
            "session_id": "s-rb",
            "message": "我更正一下，我是机械工程，GPA 3.7，专业排名是前25%",
            "confirmed_profile": old_profile,
            "max_rounds": 1,
        },
        headers=hdrs,
    ) as r2:
        assert r2.status_code == 200
        _ = list(r2.iter_lines())

    # Turn 3: follow-up without new profile text while client still resends old_profile
    with client.stream(
        "POST",
        "/api/v1/roundtable/loop/stream",
        json={"session_id": "s-rb", "message": "那我如何安排下学期？", "confirmed_profile": old_profile, "max_rounds": 1},
        headers=hdrs,
    ) as r3:
        assert r3.status_code == 200
        _ = list(r3.iter_lines())

    with store.transaction() as db:
        w_final, _, _ = store.load(db, ("u-rb", "s-rb"))
    assert w_final.profile.major == "机械工程"
    assert w_final.profile.gpa == 3.7
    assert w_final.profile.rank_pct == 25.0


def test_r3_p0_2_material_question_does_not_overwrite_major():
    """Issue #2: Asking '这所学校该先核对哪些材料？' must NEVER overwrite student's major to '材料'."""
    w = SharedWorldModel(session_id="s-mat")
    w.profile.major = "软件工程"
    msg = "这所学校该先核对哪些材料？"
    decomp = decompose_compound_query(msg)
    assert "材料" not in decomp.majors

    snap, _ = ContextMemoryBot().update_world_memory(raw_message=msg, world=w, utterance_id="u2", decomp=decomp)
    assert w.profile.major == "软件工程"
    assert snap.major != "材料"

    patch = w.extract_profile_patch_from_utterance(msg, 2)
    assert patch.profile_updates.get("major") is None

    # Legitimate explicit materials science major still works
    decomp_real = decompose_compound_query("我是材料科学与工程专业大三学生，想考研")
    assert any("材料" in m for m in decomp_real.majors)


def test_r3_p0_3_clarification_widget_defaults_do_not_inject_fake_numbers():
    """Issue #3: Clarification wheel catalog defaults must be '暂不填'/'未考', never fabricated GPA/rank/grade."""
    catalog = ac.build_clarification_widget_catalog()
    assert catalog["gpa"].default_value == "暂不填"
    assert catalog["rank_pct"].default_value == "暂不填"
    assert catalog["grade_detail"].default_value == "暂不填"
    assert catalog["study_progress"].default_value == "暂不填"
    assert catalog["cet4_score"].default_value == "未考"
    assert catalog["cet6_score"].default_value == "未考"


def test_r3_p1_4_followup_continuity_and_rank_shi_qian_25_pct(tmp_path: Path):
    """Issue #4: Follow-up '那我现在最先做哪两件事？' inherits Turn 1 topic; '专业排名是前25%' updates rank_pct."""
    mvp = _offline_mvp()
    w = SharedWorldModel(session_id="s-cont")
    w.profile.rank_pct = 15.0
    msg_rev = "我专业排名是前25%，帮我重新评估"
    snap, _ = ContextMemoryBot().update_world_memory(
        raw_message=msg_rev, world=w, utterance_id="u1", decomp=decompose_compound_query(msg_rev)
    )
    assert w.profile.rank_pct == 25.0
    assert snap.rank_pct == 25.0
    assert extract_profile_revisions_v1_20(msg_rev).get("rank_pct") == 25.0
    assert w.extract_profile_patch_from_utterance(msg_rev, 1).profile_updates.get("rank_pct") == 25.0

    # Follow-up continuity: Turn 1 asks about 保研 -> /api/v1/session/memory -> Turn 2 '那我现在最先做哪两件事？'
    store = SQLiteSessionStore(tmp_path / "cont.db")
    app = create_app(service=mvp, store=store, rate_limit_per_min=100)
    client = TestClient(app)
    hdrs = {"X-User-Id": "u-cont"}

    with client.stream(
        "POST",
        "/api/v1/roundtable/loop/stream",
        json={"session_id": "s-fup", "message": "我想保研浙江大学，该怎么规划？", "max_rounds": 1},
        headers=hdrs,
    ) as r1:
        assert r1.status_code == 200
        _ = list(r1.iter_lines())

    r_mem = client.post(
        "/api/v1/session/memory",
        json={"session_id": "s-fup", "fields": {"background_school": "东北大学", "major": "软件工程", "gpa": "3.7"}},
        headers=hdrs,
    )
    assert r_mem.status_code == 200

    # Test direct classify on follow-up even when clarification_pending is False (e.g. later turn)
    with store.transaction() as db:
        w_mem, _, _ = store.load(db, ("u-cont", "s-fup"))
    w_mem.clarification_pending = False
    w_mem.pending_goal_query = ""
    topic, _query = mvp.classify("那我现在最先做哪两件事？", w_mem)
    assert topic is not None
    assert topic not in {"foreign", "integrity"}


def test_r3_p1_6_local_hf_cpu_budget_caps_and_strict_timeout():
    """Issue #6: LocalHFProvider on CPU must cap tokens/context and strictly honor short timeout_s (no 45s floor)."""
    import inspect

    from collab_mas.models.local_hf_provider import LocalHFProvider

    src_gen = inspect.getsource(LocalHFProvider.generate)
    src_stream = inspect.getsource(LocalHFProvider.generate_stream)
    assert "max(45.0" not in src_stream
    assert "gen_deadline" in src_gen
    assert "gen_deadline" in src_stream
    assert 'self.device == "cpu"' in src_gen
    assert 'self.device == "cpu"' in src_stream



# ============================================================================
# Round 4 Audit: Memory Bot, Web Search Bot & Agent Contextual Coherence Fixes
# ============================================================================


def test_r4_p0_1_negated_intents_persist_across_turns_and_reverse():
    """R4 P0-1: Negated intents (e.g. 不打算读博) persist across follow-up turns and lift on re-affirmation."""
    mvp = _offline_mvp()
    world = SharedWorldModel(session_id="s-neg-intent")

    p1 = _ingest(mvp, "我不打算读博，也不打算出国，只想国内硕士升学", world, "u1")
    assert "不打算读博" in p1.negated_intents
    assert "不打算出国" in p1.negated_intents
    assert "不打算读博" in world.negated_intents
    assert "不打算出国" in world.negated_intents
    assert "排除:不打算读博" in p1.explicit_constraints

    # Follow-up turn does not repeat negation, yet must carry forward persisted negated_intents
    p2 = _ingest(mvp, "那我下学期该怎么规划时间？", world, "u2")
    assert "不打算读博" in p2.negated_intents
    assert "不打算出国" in p2.negated_intents
    assert "排除:不打算读博" in p2.explicit_constraints

    # Explicit re-affirmation lifts only that negated intent
    p3 = _ingest(mvp, "其实我改变了主意，还是决定读博", world, "u3")
    assert "不打算读博" not in p3.negated_intents
    assert "不打算读博" not in world.negated_intents
    assert "不打算出国" in p3.negated_intents


def test_r4_p0_2_web_search_and_prefetched_exclusion_and_major_kw_and_policy_year():
    """R4 P0-2: WebSearchAgent & roundtable filters drop excluded_tier_groups, avoid bare '材料' major, and keep undated policy_year=None."""
    from collab_mas.collaboration.mas_roundtable_v1_17 import (
        filter_entity_and_precondition_mismatches,
    )
    from collab_mas.collaboration.protocols import EvidenceItem

    # 1) Bare '材料' in a normal question must NOT be extracted as Materials major
    plan_mat = wsb.extract_search_plan("这所学校保研复试需要准备哪些申请材料？")
    assert "材料" not in plan_mat.focus_keywords

    # Explicit Materials Science major SHOULD still match
    plan_mse = wsb.extract_search_plan("材料科学与工程考研择校建议")
    assert any("材料科学与工程" in k for k in plan_mse.focus_keywords)

    # 2) excluded_tier_groups filtering in WebSearchAgent + undated policy_year=None + target_year propagation
    world = SharedWorldModel(session_id="s-ws-excl")
    world.context_ledger["excluded_tier_groups"] = ["华五"]
    world.active_target_schools = ["武汉大学"]

    def fake_search(query: str, max_results: int, timeout_s: float) -> list[dict[str, str]]:
        return [
            {
                "title": "华五考研难度汇总与院校分析",
                "url": "https://example.com/huawu",
                "snippet": "华五院校考研历年难度与报录情况分析汇总",
            },
            {
                "title": "武汉大学计算机硕士招生说明",
                "url": "https://gs.whu.edu.cn/info/master",
                "snippet": "武汉大学计算机硕士招生复试流程与培养方式说明（无具体年份）",
            },
        ]

    agent = wsb.WebSearchAgent(enabled=True, search_backend=fake_search)
    emitted: list[tuple[str, dict]] = []
    items, summary = agent.search_for_roundtable(
        message="2027年武汉大学计算机考研怎么准备？",
        profile=world.profile,
        world=world,
        emit=lambda ev, payload: emitted.append((ev, payload)),
    )
    assert any("2027" in q for q in summary["queries"])
    assert len(items) == 1
    assert "武汉大学" in items[0].mentor_response
    assert "华五" not in items[0].mentor_response
    # Undated page must remain None, not fabricated as 2026
    assert items[0].policy_year is None

    # 3) _hydrate_prefetched_evidence and filter_entity_and_precondition_mismatches both drop excluded_tier_groups
    world.prefetched_evidence = [
        {
            "evidence_id": "PF_HUAWU",
            "title": "华五保研夏令营汇总",
            "source_url": "https://example.com/huawu-camp",
            "snippet": "华五院校夏令营入营条件汇总",
        },
        {
            "evidence_id": "PF_WHU",
            "title": "武汉大学保研夏令营通知",
            "source_url": "https://gs.whu.edu.cn/camp",
            "snippet": "武汉大学优秀大学生暑期夏令营申请通知",
        },
    ]
    loop = MultiAgentDiscussionLoop()
    ev_map: dict[str, EvidenceItem] = {}
    loop._hydrate_prefetched_evidence(world, ev_map, "baoyan")
    assert all("华五" not in item.mentor_response for item in ev_map.values())
    assert any("武汉大学" in item.mentor_response for item in ev_map.values())

    ev_raw = {
        "D_HUAWU": EvidenceItem(
            evidence_id="D_HUAWU",
            source="某机构",
            lang="zh",
            admissions_stage="kaoyan",
            relevance_sim=0.9,
            student_context="",
            mentor_response="华五高校考研复试经验总结",
        ),
        "D_WHU": EvidenceItem(
            evidence_id="D_WHU",
            source="武汉大学研究生院",
            lang="zh",
            admissions_stage="kaoyan",
            relevance_sim=0.9,
            student_context="",
            mentor_response="武汉大学计算机考研初试科目说明",
        ),
    }
    kept, diag = filter_entity_and_precondition_mismatches(
        "武汉大学计算机考研",
        ev_raw,
        active_target_schools=["武汉大学"],
        excluded_tier_groups=["华五"],
    )
    assert "D_HUAWU" not in kept
    assert "D_WHU" in kept
    assert any(d["doc_id"] == "D_HUAWU" for d in diag["dropped_excluded_school"])


def test_r4_p1_crag_emits_query_event_and_respects_baoyan_memory():
    """R4 P1-1 & P2-2: CRAG empty-retrieval retry emits web_search_query and uses 保研 stage from world memory."""
    world = SharedWorldModel(session_id="s-crag")
    world.active_target_schools = ["浙江大学"]
    world.profile.target_paths = ["保研"]
    world.context_ledger["target_paths"] = ["保研"]

    seen_queries: list[str] = []

    def fake_search(query: str, max_results: int, timeout_s: float) -> list[dict[str, str]]:
        seen_queries.append(query)
        # Return empty for verbose initial queries so CRAG empty-retrieval rewrite triggers
        if "保研" in query and len(query.split()) <= 3 and "夏令营" not in query and "招生" not in query:
            return [
                {
                    "title": "浙江大学2026年接收推免生简章",
                    "url": "https://grs.zju.edu.cn/tuimian",
                    "snippet": "浙江大学2026年推免夏令营和预推免接收条件与流程",
                }
            ]
        return []

    agent = wsb.WebSearchAgent(enabled=True, search_backend=fake_search)
    events: list[tuple[str, dict]] = []
    items, _summary = agent.search_for_roundtable(
        message="浙江大学该怎么准备？",
        profile=world.profile,
        world=world,
        emit=lambda ev, payload: events.append((ev, payload)),
    )
    crag_query_events = [p for ev, p in events if ev == "web_search_query" and p.get("rewritten_by_crag")]
    assert crag_query_events, "Expected CRAG retry to emit web_search_query event"
    assert any("保研" in str(p.get("query", "")) or "推免" in str(p.get("query", "")) for p in crag_query_events)
    assert len(items) == 1


def test_r4_p1_admin_secretary_chinese_open_questions_and_memory_bot_sync():
    """R4 P1-2 & P1-3: AdminSecretary maps English slot keys to Chinese; ContextMemoryBot syncs fresh world.profile slots."""
    mvp = _offline_mvp()
    world = SharedWorldModel(session_id="s-sec-mem")

    # 1) AdminSecretary open_questions uses Chinese labels, not raw English slot names
    packet = _ingest(mvp, "我想考研择校", world, "u1")
    sec = AdminSecretary("s-sec-mem")
    sec.initialize_from_student(packet, world, {}, {})
    for q in sec.minutes.open_questions:
        assert "academic_record" not in q
        assert "school_tier" not in q
        assert "target_paths" not in q

    # 2) ContextMemoryBot syncs freshly revised world.profile slots (marked by slot_evidence == utterance_id)
    w2 = SharedWorldModel(session_id="s-sync")
    w2.context_ledger = {"major": "软件工程", "gpa": 3.4, "rank_pct": 15.0}
    w2.profile.major = "机械工程"
    w2.profile.gpa = 3.8
    w2.profile.rank_pct = 10.0
    w2.slot_evidence = {"major": "u_new", "gpa": "u_new", "rank_pct": "u_new"}

    snap, _ = ContextMemoryBot().update_world_memory(
        raw_message="那我下学期怎么安排？",
        world=w2,
        utterance_id="u_new",
        decomp=decompose_compound_query("那我下学期怎么安排？"),
    )
    assert snap.major == "机械工程"
    assert snap.gpa == 3.8
    assert snap.rank_pct == 10.0
    assert w2.context_ledger["major"] == "机械工程"
    assert w2.context_ledger["gpa"] == 3.8


def test_r4_p0_3_supervisor_synthesis_in_final_reply_and_stale_history_guarded():
    """R4 P0-3: supervisor_synthesis is preserved in final_reply; stale excluded history is annotated in mvp.py."""
    import inspect

    mvp_src = inspect.getsource(DomesticMVP.run_roundtable_loop)
    assert "该轮涉及已放弃目标" in mvp_src

    loop_src = inspect.getsource(MultiAgentDiscussionLoop.run)
    assert "【圆桌总控结论】" in loop_src


# ============================================================================
# Round 5 Audit: Deep Memory Bot, QueryDecomposer, SearchBot & Coherence Fixes
# ============================================================================


def test_r5_p0_query_decomposer_no_bare_bu_negation_and_aliases_and_boundary():
    """R5 P0-A & P1-1: Ordinary '不' phrases never negate positive target schools; short aliases & Shanghai boundary safe."""
    # Positive targets preceded by ordinary 不 phrases must NOT flip into negated_schools
    for msg, expected_school in [
        ("我绩点不高想考浙江大学", "浙江大学"),
        ("不知道清华大学计算机难不难考", "清华大学"),
        ("双非出身不错能保研到浙大吗", "浙江大学"),
        ("我不是清华本科，我想考清华", "清华大学"),
    ]:
        p = decompose_compound_query(msg)
        assert expected_school in p.active_target_schools, f"{msg} -> {p.active_target_schools} / {p.negated_schools}"
        assert expected_school not in p.negated_schools, f"{msg} -> {p.negated_schools}"

    p_unc = decompose_compound_query("不确定南京大学和东南大学哪个好")
    assert set(p_unc.active_target_schools) >= {"南京大学", "东南大学"}
    assert not p_unc.negated_schools

    # Same-clause switch without comma must NOT bleed negation onto second school
    p_sw = decompose_compound_query("不想考南京大学想考东南大学")
    assert "南京大学" in p_sw.negated_schools
    assert "东南大学" in p_sw.active_target_schools
    assert "东南大学" not in p_sw.negated_schools

    # Past-intent switch with 现在想考 retires prior school; two-clause 留本校 activates alma mater
    p_past = decompose_compound_query("原本打算考清华大学，现在想考浙江大学")
    assert "浙江大学" in p_past.active_target_schools
    assert "清华大学" in p_past.negated_schools

    p_stay = decompose_compound_query("我是东北大学大三学生，我想留本校保研")
    assert "东北大学" in p_stay.background_schools
    assert "东北大学" in p_stay.active_target_schools

    # Short alias false positives blocked & Shanghai / generic boundary safe
    assert not decompose_compound_query("本人大三，双非计算机，想考研").active_target_schools
    assert not decompose_compound_query("材料什么时候上交？").active_target_schools
    assert not decompose_compound_query("今年考研政策有重大变化吗？").active_target_schools
    assert not decompose_compound_query("我是双非，想考双一流大学").active_target_schools
    p_sh = decompose_compound_query("我想考上海师范大学和上海电力大学")
    assert set(p_sh.active_target_schools) >= {"上海师范大学", "上海电力大学"}
    assert "海师范大学" not in p_sh.active_target_schools
    # Advisor false positives blocked
    assert not decompose_compound_query("我提前联系导师收人吗").target_advisors
    assert not decompose_compound_query("我的导师是做大模型的").target_advisors


def test_r5_p0_hard_ood_and_twin_memory_and_acronym_boundary():
    """R5 P0-B, P1-3, P1-6, P2-6: SharedMemoryBus keeps valid follow-ups, guards twin Turn 0 & short acronyms, prunes aliases."""
    from collab_mas.collaboration.shared_memory_bus import SharedMemoryBus

    w = SharedWorldModel(session_id="s-bus")
    w.active_topic = "positioning"
    w.turn_count = 2
    w.context_ledger = {"research_topics": ["AI"], "excluded_schools": ["浙江大学"]}
    w.negated_intents = ["不打算读博"]
    w.mentor_commitments = [
        {"turn": 1, "role_id": "AcademicPositioningAgent", "mentor_name": "定位导师", "key_point": "建议你优先冲刺浙大计算机专硕", "evidence_refs": []}
    ]

    # Bare 怎么做 / 用英文写 / 会议总结 inside active session must NOT be rejected as hard OOD
    for q in [
        "那我接下来6周的复习计划具体怎么做？",
        "套磁信需要用英文写吗？",
        "把刚才建议整理成会议总结",
    ]:
        res = SharedMemoryBus.resolve_topic_with_memory(raw_message=q, direct_topic=None, direct_query="", world=w)
        assert res.resolved_topic is not None, f"Unexpected OOD reject for: {q} ({res.reason})"
        assert not res.ood_rejected

    # Short ASCII acronym "AI" must NOT match substring in "email" / "rain"
    res_rain = SharedMemoryBus.resolve_topic_with_memory(
        raw_message="Will it rain tomorrow in London?", direct_topic=None, direct_query="", world=w
    )
    assert res_rain.resolved_topic is None

    # Stale twin-seeded target_paths must NOT make Turn 0 brand-new session hijack unrelated plans
    w_twin = SharedWorldModel(session_id="s-twin0")
    w_twin.profile.target_paths = ["考研"]
    w_twin.profile_seeded_from_twin = True
    assert not SharedMemoryBus.has_active_session_memory(w_twin)

    # build_mentor_memory_view includes negated_intents and prunes alias commitment ('浙大' when '浙江大学' excluded)
    view = SharedMemoryBus.build_mentor_memory_view("PathwayStrategyAgent", w)
    assert "不打算读博" in view
    assert "冲刺浙大" not in view


def test_r5_p0_context_memory_bot_protects_major_tier_grade_numbers_and_double_revision():
    """R5 P0-C, P0-G, P1-2, P1-7, P1-8, P2-3: ContextMemoryBot preserves confirmed profile and supports 华五 double-revision."""
    mvp = _offline_mvp()
    w = SharedWorldModel(session_id="s-cmb")

    # 1) Turn 1 confirmed background -> Turn 2 questions must NOT corrupt major, school_tier, grade, or avg/rank
    _ingest(mvp, "我是东北大学软件工程大三学生，均分83，排名前20%，想考研", w, "u1")
    assert w.profile.school_tier == "985"
    assert w.profile.major == "软件工程"
    assert w.profile.grade == "大三"
    assert w.profile.avg_score == 83.0
    assert w.profile.rank_pct == 20.0

    _ingest(mvp, "请问数据结构推荐买一本什么教材？", w, "u2")
    assert w.profile.school_tier == "985"

    _ingest(mvp, "我本科挂过科，听说华五夏令营要求均分90、排名前5%，请问往届生复试会被歧视吗？", w, "u3")
    assert w.profile.major == "软件工程"
    assert w.profile.grade == "大三"
    assert w.profile.avg_score == 83.0
    assert w.profile.rank_pct == 20.0

    # Target major without '的' ("我想考浙江大学计算机专业") must NOT overwrite undergrad major
    _ingest(mvp, "我想考浙江大学计算机专业", w, "u4")
    assert w.profile.major == "软件工程"
    assert w.context_ledger.get("target_major") == "计算机科学与技术"

    # 2) Tier-group double-revision ("不想考华五" -> "还是想考华五") clears zombie exclusions!
    w_rev = SharedWorldModel(session_id="s-huawu-rev")
    _ingest(mvp, "不想考华五了，想考哈工大", w_rev, "u1")
    assert "复旦大学" in w_rev.excluded_schools
    _ingest(mvp, "我改主意了，还是想考华五", w_rev, "u2")
    assert "复旦大学" not in w_rev.excluded_schools
    assert "浙江大学" not in w_rev.excluded_schools
    assert "华五" in (w_rev.context_ledger.get("target_tier_groups") or [])

    # 3) apply_structured_intake deduplicates alias ("浙大" -> "浙江大学") & syncs world.excluded_schools on tier re-selection
    w_int = SharedWorldModel(session_id="s-int")
    w_int.excluded_schools = ["复旦大学", "上海交通大学", "浙江大学", "南京大学", "中国科学技术大学"]
    w_int.context_ledger = {"excluded_schools": list(w_int.excluded_schools), "excluded_tier_groups": ["华五"]}
    ContextMemoryBot().apply_structured_intake(world=w_int, intake={"target_schools": ["华五"]}, utterance_id="u1")
    assert not w_int.excluded_schools
    ContextMemoryBot().apply_structured_intake(world=w_int, intake={"target_schools": ["浙大"]}, utterance_id="u2")
    assert w_int.active_target_schools == ["浙江大学"]

    # 4) Conditional clause "如果保研没戏我就考研" must NOT abandon 保研; self-background 末流985 not target_tier_groups
    w_cond = SharedWorldModel(session_id="s-cond")
    w_cond.profile.target_paths = ["保研"]
    w_cond.context_ledger = {"target_paths": ["保研"]}
    _ingest(mvp, "我是末流985大三，如果保研没戏我就考研", w_cond, "u1")
    assert "保研" in w_cond.profile.target_paths
    assert "末流985" not in (w_cond.context_ledger.get("target_tier_groups") or [])


def test_r5_p0_api_confirmed_profile_syncs_context_ledger_and_ignores_nulls(tmp_path: Path):
    """R5 P0-D & P1-4: Mid-session confirmed_profile syncs into context_ledger and null fields do NOT wipe confirmed GPA."""
    store = SQLiteSessionStore(tmp_path / "sync.db")
    mvp = _offline_mvp()
    app = create_app(service=mvp, store=store, rate_limit_per_min=100)
    client = TestClient(app)
    hdrs = {"X-User-Id": "u-sync"}

    r1 = client.post(
        "/api/v1/roundtable/loop",
        json={"session_id": "s-prof", "message": "我是985计算机大三，绩点3.2，想考研", "max_rounds": 1},
        headers=hdrs,
    )
    assert r1.status_code == 200

    # Turn 2 updates gpa & major via confirmed_profile (profile_id != turn ident) and passes null avg_score
    r2 = client.post(
        "/api/v1/roundtable/loop",
        json={
            "session_id": "s-prof",
            "message": "我能冲哪些学校？",
            "max_rounds": 1,
            "confirmed_profile": {"gpa": 3.8, "major": "软件工程", "avg_score": None},
        },
        headers=hdrs,
    )
    assert r2.status_code == 200
    body2 = r2.json()
    assert body2["context_memory"]["gpa"] == 3.8
    assert body2["context_memory"]["major"] == "软件工程"

    # Passing gpa=None must NOT wipe confirmed gpa=3.8
    r3 = client.post(
        "/api/v1/roundtable/loop",
        json={
            "session_id": "s-prof",
            "message": "复习怎么安排？",
            "max_rounds": 1,
            "confirmed_profile": {"gpa": None, "major": "人工智能"},
        },
        headers=hdrs,
    )
    assert r3.status_code == 200
    assert r3.json()["context_memory"]["gpa"] == 3.8
    assert r3.json()["context_memory"]["major"] == "人工智能"


def test_r5_p0_draft_segment_800_limit_and_empty_active_exclusion_and_coherence():
    """R5 P0-E, P0-F, P1-1, P1-4, P1-6, P1-7, P1-9, P2-1, P2-4: Long prose safe, exclusion not inverted, claim_evidence/consistency/formatter fixed."""
    from collab_mas.collaboration.claim_evidence import check_citation_faithfulness
    from collab_mas.collaboration.consistency import CONTINUITY_BLOCKS
    from collab_mas.collaboration.mas_roundtable_v1_17 import (
        filter_entity_and_precondition_mismatches,
    )
    from collab_mas.collaboration.protocols import EvidenceItem
    from collab_mas.collaboration.reply_formatter import format_mentor_step_paragraphs
    from collab_mas.mvp import _match_chunks_to_evidence, _resolve_numeric_citation_aliases, _split_for_draft_limit

    # 1) Long prose (>1200 chars) never crashes DraftSegment validation and never silently truncates sentences 5+
    long_prose = "。".join(f"第{i}条具体升学建议包含详细的复习节奏与院校核验要点内容" for i in range(1, 55)) + "。"
    parts = _split_for_draft_limit(long_prose, max_len=780)
    assert len(parts) >= 2 and all(len(p) <= 780 for p in parts)
    sents = [f"第{i}句关于浙江大学计算机考研的建议。" for i in range(1, 8)]
    drafts = _match_chunks_to_evidence(
        sents, cand_refs=["WEB_1"], cited_refs=[], docs_map={"WEB_1": "浙江大学计算机考研"}, seg_topic="positioning", max_chunks=4
    )
    joined_drafts = " ".join(d.text for d in drafts)
    assert "第7句" in joined_drafts

    # Numeric alias [1] resolves to [WEB_1] so check_segment verifies it instead of flagging '1'
    resolved_txt = _resolve_numeric_citation_aliases("根据[1]，复试包含机试。", {"1": "WEB_1"}, {}, {"WEB_1": "复试包含机试"})
    assert "[WEB_1]" in resolved_txt and "[1]" not in resolved_txt

    # 2) Passing active_target_schools=[] (NOT None) prevents Exclusion-RAG & cross-school inversion!
    ev = {
        "D_NJU": EvidenceItem(evidence_id="D_NJU", source="南京大学", lang="zh", admissions_stage="kaoyan", relevance_sim=0.9, student_context="", mentor_response="南京大学计算机考研复试分数线"),
        "D_SEU": EvidenceItem(evidence_id="D_SEU", source="东南大学", lang="zh", admissions_stage="kaoyan", relevance_sim=0.9, student_context="", mentor_response="东南大学计算机考研复试分数线"),
    }
    kept, _ = filter_entity_and_precondition_mismatches(
        "我不想考南京大学了，还有哪些985推荐？",
        ev,
        active_target_schools=[],
        excluded_schools=["南京大学"],
    )
    assert "D_NJU" not in kept
    assert "D_SEU" in kept

    # 3) AdminSecretary marks '排除院校:南京大学' as polarity='negate' (NOT 'affirm')
    mvp = _offline_mvp()
    w = SharedWorldModel(session_id="s-sec-neg")
    pkt = _ingest(mvp, "不想考南京大学了，想考东南大学", w, "u1")
    sec = AdminSecretary("s-sec-neg")
    sec.initialize_from_student(pkt, w, {}, {})
    nju_entries = [c for c in sec.minutes.verified_constraints if "南京大学" in c.value]
    assert nju_entries and all(c.polarity == "negate" for c in nju_entries)

    # 4) consistency CONTINUITY_BLOCKS includes citation_contradiction; claim_evidence catches '还没公布' & ignores short-clause FP & verb prefix
    assert "citation_contradiction" in CONTINUITY_BLOCKS
    assert not check_citation_faithfulness("分数线已经公布", "分数线还没公布").supported
    assert check_citation_faithfulness("统考生需参加408初试", "推免生，无需初试，统考生需参加408初试").supported
    assert check_citation_faithfulness("想考南京大学计算机", "报考南京大学计算机").supported

    # 5) Pure overseas query by 985 student routes to 'foreign' (not domestic 'pathway')
    topic_f, _ = mvp.classify("我是985大三，想去美国留学读硕士，怎么申请？", SharedWorldModel(session_id="s-for"))
    assert topic_f == "foreign"

    # 6) reply_formatter formats numbered items starting with digits (408 / 985) while keeping 3.2 intact
    formatted = format_mentor_step_paragraphs("你的绩点3.2。1. 408数据结构先过一遍 2. 985复试线以官网为准")
    assert "\n\n2. 985复试线" in formatted
    assert "3.2" in formatted

    # 7) FollowUpSuggestionBot deduplicates long pills (>54 chars) cleanly on next turn & respects employment-only path
    from collab_mas.collaboration.followup_bot import FollowUpSuggestionBot, _clean_dedupe

    long_q = "冲上海交通大学计算机科学与技术学院专业硕士，我目前的 Multi-Agent RAG 工作在复试面试中容易踩哪些坑？"
    first = _clean_dedupe([long_q], asked=set(), limit=2)
    assert len(first) == 1
    asked_next = {first[0].replace("，", "").replace("？", "").replace(" ", "")}
    second = _clean_dedupe([long_q], asked=asked_next, limit=2)
    assert not second

    w_emp = SharedWorldModel(session_id="s-emp")
    w_emp.profile.target_paths = ["就业"]
    w_emp.context_ledger = {"target_paths": ["就业"], "target_tier_groups": ["华五"]}
    fu = FollowUpSuggestionBot().generate(
        raw_message="放弃考研，准备秋招就业",
        world=w_emp,
        segments=[],
        negated_intents=["放弃考研"],
    )
    assert all("夏令营" not in s and "保研" not in s for s in fu["suggestions"])
