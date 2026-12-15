"""Regression reproduction queue created by QA Agent.

Each test in this file reproduces a real, verified defect in current business logic.
Tests are expected to FAIL against the unpatched codebase and PASS once fixed.
"""
from __future__ import annotations

from types import SimpleNamespace

from collab_mas.collaboration.context_memory_bot import ContextMemoryBot
from collab_mas.collaboration.query_decomposer import (
    decompose_compound_query,
    doc_violates_exclusion,
)
from collab_mas.collaboration.shared_memory_bus import SharedMemoryBus
from collab_mas.persona_lab.lifecycle import simulate_persona_growth
from collab_mas.persona_lab.schema import Persona
from collab_mas.retrieval.web_search_bot import SearchPlan, WebSearchAgent, extract_search_plan
from collab_mas.substrate.world_model import SharedWorldModel


def test_bug01_post_negation_and_coordinated_exclusion_inversion() -> None:
    """BUG-01: Post-positioned & coordinated negations must exclude schools instead of promoting them to targets."""
    # Case A: "A我不考了，改考B"
    plan_a = decompose_compound_query("清华我不考了，改考浙江大学")
    assert "清华大学" in plan_a.negated_schools
    assert "清华大学" not in plan_a.active_target_schools
    assert "浙江大学" in plan_a.active_target_schools

    # Case B: "A和B都不考虑了，帮我看看C"
    plan_b = decompose_compound_query("复旦大学和上海交通大学都不考虑了，帮我看看浙江大学")
    assert "复旦大学" in plan_b.negated_schools
    assert "上海交通大学" in plan_b.negated_schools
    assert "复旦大学" not in plan_b.active_target_schools
    assert "上海交通大学" not in plan_b.active_target_schools
    assert "浙江大学" in plan_b.active_target_schools

    # Case C: "A和B以外我都可以考虑"
    plan_c = decompose_compound_query("清华大学和北京大学以外我都可以考虑")
    assert "清华大学" in plan_c.negated_schools
    assert "北京大学" in plan_c.negated_schools
    assert "清华大学" not in plan_c.active_target_schools
    assert "北京大学" not in plan_c.active_target_schools


def test_bug02_requirement_language_scores_pollute_student_profile() -> None:
    """BUG-02: Asking about admission thresholds for CET-6/IELTS/TOEFL must NOT overwrite student's real language scores."""
    bot = ContextMemoryBot()
    world = SharedWorldModel(session_id="qa-bug02")
    msg = "请问浙大保研夏令营要求六级550以上吗？听说申请港三还要雅思7.0和托福100，我还没考过"
    decomp = decompose_compound_query(msg)

    snap, _ = bot.update_world_memory(
        raw_message=msg,
        world=world,
        utterance_id="utt-1",
        decomp=decomp,
    )

    assert snap.cet6_score is None, f"Threshold CET-6 polluted student snapshot: {snap.cet6_score}"
    assert snap.ielts_score is None, f"Threshold IELTS polluted student snapshot: {snap.ielts_score}"
    assert snap.toefl_score is None, f"Threshold TOEFL polluted student snapshot: {snap.toefl_score}"
    assert not world.profile.language_score, f"Threshold scores polluted profile.language_score: {world.profile.language_score}"


def test_bug03_exam_code_408_pollutes_undergrad_major() -> None:
    """BUG-03: Asking about exam subject code 408 must NOT set student's undergrad major to '408'."""
    bot = ContextMemoryBot()
    world = SharedWorldModel(session_id="qa-bug03")
    msg = "我是985大三，想考浙江大学，请问408难不难？"
    decomp = decompose_compound_query(msg)

    snap, _ = bot.update_world_memory(
        raw_message=msg,
        world=world,
        utterance_id="utt-1",
        decomp=decomp,
    )

    assert snap.major != "408", f"Exam code 408 polluted snapshot.major: {snap.major}"
    assert world.profile.major != "408", f"Exam code 408 polluted world.profile.major: {world.profile.major}"


def test_bug04_short_followup_resurrects_excluded_school_alias_from_core_question() -> None:
    """BUG-04: Short follow-up after excluding a school must NOT resurrect its short alias from prior core_question."""
    bot = ContextMemoryBot()
    world = SharedWorldModel(session_id="qa-bug04")

    msg1 = "我是东北大学软件学院大三，想考浙大和南大计算机"
    d1 = decompose_compound_query(msg1)
    bot.update_world_memory(raw_message=msg1, world=world, utterance_id="utt-1", decomp=d1)
    world.turn_count = 1

    # Short exclusion follow-up (<=6 chars) leaves prior.core_question containing alias "浙大"
    msg2 = "不考浙大了"
    d2 = decompose_compound_query(
        msg2,
        prev_active_schools=list(world.active_target_schools),
        prev_excluded_schools=list(world.excluded_schools),
    )
    snap2, enriched2 = bot.update_world_memory(raw_message=msg2, world=world, utterance_id="utt-2", decomp=d2)

    assert "浙江大学" in snap2.excluded_schools
    assert "想考浙大" not in enriched2, f"Excluded school alias resurrected in enriched_query: {enriched2}"


def test_bug05_adding_sprint_school_wipes_existing_target_schools() -> None:
    """BUG-05: Adding an additional sprint school ('另外还想冲刺清华大学') must NOT wipe existing target schools."""
    bot = ContextMemoryBot()
    world = SharedWorldModel(session_id="qa-bug05")

    msg1 = "我想考浙江大学和南京大学计算机"
    d1 = decompose_compound_query(msg1)
    bot.update_world_memory(raw_message=msg1, world=world, utterance_id="utt-1", decomp=d1)
    world.turn_count = 1

    msg2 = "另外还想冲刺清华大学"
    d2 = decompose_compound_query(
        msg2,
        prev_active_schools=list(world.active_target_schools),
        prev_excluded_schools=list(world.excluded_schools),
    )
    snap2, _ = bot.update_world_memory(raw_message=msg2, world=world, utterance_id="utt-2", decomp=d2)

    assert "清华大学" in snap2.target_schools
    assert "浙江大学" in snap2.target_schools, f"Existing target school wiped: {snap2.target_schools}"
    assert "南京大学" in snap2.target_schools, f"Existing target school wiped: {snap2.target_schools}"


def test_bug06_exclusion_rag_case_insensitive_tier_group() -> None:
    """BUG-06: Exclusion filter must match excluded tier groups case-insensitively ('C9' vs 'c9')."""
    violates, hits = doc_violates_exclusion(
        "2026年c9高校计算机考研复试分数线汇总",
        excluded_schools=[],
        active_target_schools=["武汉大学"],
        excluded_tier_groups=["C9"],
    )
    assert violates is True, f"Lowercase 'c9' bypassed excluded_tier_groups=['C9'] (hits={hits})"


def test_bug07_llm_refined_search_query_leaks_excluded_school() -> None:
    """BUG-07: LLM refined search queries must NEVER include an explicitly excluded school even alongside an active target."""
    fake_llm = SimpleNamespace(
        model_id="mock-cloud",
        generate=lambda *args, **kwargs: SimpleNamespace(
            text='["复旦大学 浙江大学 计算机 复试线", "浙江大学 计算机 2026 复试分数线"]'
        ),
    )
    plan = SearchPlan(
        should_search=True,
        queries=["浙江大学 计算机 考研 复试分数线"],
        detected_schools=["浙江大学"],
        excluded_schools=["复旦大学"],
        stage_tok="考研",
    )
    refined, used_llm = WebSearchAgent._refine_queries_with_llm(
        fake_llm,
        "不考复旦大学了，只看浙江大学计算机复试线",
        plan,
    )
    assert used_llm is True
    assert all("复旦" not in q for q in refined), f"Excluded school leaked into refined search queries: {refined}"


def test_bug09_tier_group_post_negation_inversion_and_search_leak() -> None:
    """BUG-09: Post-positioned & coordinated tier-group negations must exclude the group rather than target it."""
    bot = ContextMemoryBot()
    world = SharedWorldModel(session_id="qa-bug09")
    msg = "华五我不考了，帮我看看怎么选学校"
    decomp = decompose_compound_query(msg)
    snap, _ = bot.update_world_memory(raw_message=msg, world=world, utterance_id="utt-1", decomp=decomp)
    plan = extract_search_plan(msg, profile=world.profile, world=world, decomposition=decomp)

    assert "华五" in snap.excluded_tier_groups, f"Expected 华五 in excluded_tier_groups, got {snap.excluded_tier_groups}"
    assert "华五" not in snap.target_tier_groups, f"Excluded tier group inverted into target_tier_groups: {snap.target_tier_groups}"
    assert all(
        not any(tok in q for tok in ("华五", "复旦", "上海交通")) for q in plan.queries
    ), f"Excluded tier group leaked into search queries: {plan.queries}"

    world2 = SharedWorldModel(session_id="qa-bug09b")
    msg2 = "清北和华五都不考虑了，帮我看看武汉大学"
    d2 = decompose_compound_query(msg2)
    snap2, _ = bot.update_world_memory(raw_message=msg2, world=world2, utterance_id="utt-1", decomp=d2)
    assert "清北" in snap2.excluded_tier_groups and "华五" in snap2.excluded_tier_groups
    assert "清北" not in snap2.target_tier_groups and "华五" not in snap2.target_tier_groups


def test_bug10_mentioning_active_tier_group_wipes_individually_excluded_member() -> None:
    """BUG-10: Mentioning an already-active tier group in a follow-up must NOT wipe individually excluded member schools."""
    bot = ContextMemoryBot()
    world = SharedWorldModel(session_id="qa-bug10")

    t1 = "我想考华五，但不考复旦大学"
    d1 = decompose_compound_query(t1)
    bot.update_world_memory(raw_message=t1, world=world, utterance_id="utt-1", decomp=d1)
    world.turn_count = 1
    assert "复旦大学" in world.excluded_schools

    t2 = "华五里还想看看上交计算机"
    d2 = decompose_compound_query(
        t2,
        prev_active_schools=list(world.active_target_schools),
        prev_excluded_schools=list(world.excluded_schools),
    )
    snap2, _ = bot.update_world_memory(raw_message=t2, world=world, utterance_id="utt-2", decomp=d2)

    assert "复旦大学" in snap2.excluded_schools, f"Individually excluded member wiped: {snap2.excluded_schools}"
    assert "复旦大学" in world.excluded_schools, f"world.excluded_schools wiped: {world.excluded_schools}"


def test_bug11_self_prefixed_unattained_or_goal_scores_pollute_profile() -> None:
    """BUG-11: Self-prefixed unattained/goal scores ('我六级550还没考过' / '我绩点3.8是目标') must NOT pollute student profile."""
    bot = ContextMemoryBot()
    world = SharedWorldModel(session_id="qa-bug11")
    msg = "我六级550还没考过，我绩点3.8是目标，现在还没到"
    decomp = decompose_compound_query(msg)
    snap, _ = bot.update_world_memory(raw_message=msg, world=world, utterance_id="utt-1", decomp=decomp)

    assert snap.cet6_score is None, f"Unattained CET-6 polluted snapshot: {snap.cet6_score}"
    assert snap.gpa is None, f"Goal GPA polluted snapshot: {snap.gpa}"
    assert world.profile.gpa is None, f"Goal GPA polluted world.profile.gpa: {world.profile.gpa}"


def test_bug12_shared_memory_bus_commitment_filter_case_insensitive_tier_group() -> None:
    """BUG-12: SharedMemoryBus must prune prior mentor commitments mentioning an excluded tier group regardless of case."""
    world = SharedWorldModel(session_id="qa-bug12")
    world.turn_count = 2
    world.context_ledger = {"excluded_tier_groups": ["C9"], "excluded_schools": []}
    world.mentor_commitments = [
        {
            "turn": 1,
            "role_id": "AcademicPositioningAgent",
            "mentor_name": "定位导师",
            "key_point": "建议重点准备c9高校计算机夏令营",
            "evidence_refs": [],
        }
    ]

    view = SharedMemoryBus.build_mentor_memory_view("PathwayStrategyAgent", world)
    assert "c9高校" not in view, f"Contradictory lowercase c9 commitment leaked into mentor memory view: {view}"


def test_c_item09_in_lab_expiry_updates_research_status() -> None:
    """C-ITEM-09: Expiring STATE_IN_LAB after 2 years must update objective_fields['research_status'] from ongoing to completed."""
    student = Persona(
        persona_id="STU_LAB_REPRO",
        cluster_id=0,
        seed=1,
        role="student",
        synthetic_name="林晨",
        cluster_name="考研计算机簇",
        schema_fields=["age_grade", "research_status"],
        fields={"age_grade": "高年级本科(大三/大四,20-22岁)", "research_status": "暂无科研经历"},
        fixed_layer={"age_grade": "高年级本科(大三/大四,20-22岁)"},
    )
    checked = 0
    for seed in range(40):
        snaps = simulate_persona_growth(student, start_year=2026, years=6, library_mode="academic_stage", seed=seed)
        joined_year = next(
            (s.year for s in snaps if any(e.event_id == "ACA_RESEARCH_JOIN" for e in s.events_occurred)),
            None,
        )
        if joined_year is None:
            continue
        for snap in snaps:
            if snap.year >= joined_year + 2:
                checked += 1
                assert "STATE_IN_LAB" not in snap.life_state.active_states
                assert snap.persona.fixed_layer.get("research_status") != "正在参与导师课题组科研训练"
                assert snap.persona.fixed_layer.get("research_status") == "已完成阶段性导师课题组科研训练"
    assert checked > 0, "Expected at least one post-expiry STATE_IN_LAB snapshot across 40 seeds"


def test_ticket_p0_local_model_prompt_leak_and_wrong_school_drift_filtered() -> None:
    """P0: Prompt/exam-paper leaks and off-target school drift (asking 南京大学, drifting to 清华大学) must be caught and filtered."""
    from pathlib import Path

    from collab_mas.collaboration.admissions_hierarchy import critique_mentor_draft
    from collab_mas.collaboration.mas_roundtable_v1_17 import (
        RoundtableSupervisor,
        SecretaryMinutes,
        StudentInputPacket,
    )
    from collab_mas.collaboration.protocols import ReplySegment
    from collab_mas.mvp_personas import PersonaDirectory

    ctx = {"target_schools": ["南京大学"], "major": "电子信息", "grade": "大三"}
    issues_leak = critique_mentor_draft(
        "【学生真实档案】单选题：以下哪项属于模拟考试题？参考答案：A。",
        context_memory=ctx,
        raw_message="南京大学电子信息申请门槛是什么？",
    )
    assert any("指令" in i or "模拟考试" in i for i in issues_leak), issues_leak

    issues_drift = critique_mentor_draft(
        "清华大学计算机系对夏令营入营要求极高，建议你直接围绕清华大学往年面试题准备。",
        context_memory=ctx,
        raw_message="南京大学电子信息申请门槛是什么？",
    )
    assert any("跑偏" in i and "清华大学" in i for i in issues_drift), issues_drift

    sup = RoundtableSupervisor()
    world = SharedWorldModel(
        session_id="qa-p0-drift",
        active_target_schools=["南京大学"],
        context_ledger=ctx,
    )
    pkt = StudentInputPacket(
        utterance_id="u1",
        raw_message="南京大学电子信息申请门槛是什么？",
        effective_query="南京大学电子信息申请门槛是什么？",
        topic="positioning",
        context_memory=ctx,
    )
    mentors = {r.role_id: r for r in PersonaDirectory(Path("configs/personas")).route("positioning", None, [])}

    seg_good = ReplySegment(
        speaker="AcademicPositioningAgent",
        speaker_name="定位导师",
        text="针对南京大学电子信息申请门槛，建议先核对南大电子科学与工程学院近两年复试线与夏令营入营要求。",
        verdict="verified",
        confidence=0.82,
        evidence_refs=["u1"],
    )
    seg_drift = ReplySegment(
        speaker="PathwayStrategyAgent",
        speaker_name="路径导师",
        text="清华大学计算机系历年竞争非常激烈，建议重点准备清华大学的机试和论文答辩。",
        verdict="verified",
        confidence=0.6,
        evidence_refs=["u1"],
    )
    seg_leak = ReplySegment(
        speaker="PrepExecutionAgent",
        speaker_name="备考导师",
        text="【学生真实档案】你刚才的回答存在以下硬伤，模拟考试题参考答案：B。",
        verdict="verified",
        confidence=0.5,
        evidence_refs=["u1"],
    )
    final_segs, final_reply, _, _ = sup.arbitrate_and_synthesize(
        pkt, SecretaryMinutes(session_id="qa-p0-drift"), [seg_good, seg_drift, seg_leak], mentors, world
    )
    assert len(final_segs) == 1 and final_segs[0].speaker == "AcademicPositioningAgent"
    assert "清华大学" not in final_reply and "模拟考试题" not in final_reply

    # When ALL segments are unusable leaks/drift, arbitrate must return empty final_segs (triggering fallback, not converged)
    empty_segs, _, _, _ = sup.arbitrate_and_synthesize(
        pkt, SecretaryMinutes(session_id="qa-p0-drift"), [seg_drift, seg_leak], mentors, world
    )
    assert empty_segs == []


def test_ticket_p1_profile_clear_and_revert_to_old_rank(tmp_path) -> None:
    """P1: Clearing '电子信息' must clear world/ledger/twin; reverting rank_pct 15% -> 25% -> 15% via confirmed_profile must persist 15%."""
    from fastapi.testclient import TestClient

    from collab_mas.api import create_app
    from collab_mas.mvp import DomesticMVP
    from collab_mas.storage import SQLiteSessionStore

    store = SQLiteSessionStore(tmp_path / "profile-clear-revert.db")
    app = create_app(service=DomesticMVP(retrieve=lambda _q, _rid=None: []), store=store, rate_limit_per_min=100)
    client = TestClient(app)
    hdrs = {"X-User-Id": "u-p1-prof"}

    # Turn 1: set school_tier=985, major=电子信息, rank_pct=15.0
    r1 = client.post(
        "/api/v1/roundtable/loop",
        json={
            "session_id": "s-prof-cr",
            "message": "我想规划浙江大学考研择校",
            "confirmed_profile": {"school_tier": "985", "major": "电子信息", "rank_pct": 15.0, "grade": "大三"},
            "max_rounds": 1,
        },
        headers=hdrs,
    )
    assert r1.status_code == 200
    assert r1.json()["context_memory"]["major"] == "电子信息"
    assert r1.json()["context_memory"]["rank_pct"] == 15.0

    # Turn 2: chat updates rank_pct to 25% (no confirmed_profile sent)
    r2 = client.post(
        "/api/v1/roundtable/loop",
        json={
            "session_id": "s-prof-cr",
            "message": "我更正一下，我目前专业排名是前25%",
            "max_rounds": 1,
        },
        headers=hdrs,
    )
    assert r2.status_code == 200
    assert r2.json()["context_memory"]["rank_pct"] == 25.0

    # Turn 3: clear major via cleared_profile_fields AND revert rank_pct back to 15.0 via confirmed_profile
    r_twin = client.patch(
        "/api/v1/student",
        json={"profile": {"rank_pct": 15.0}, "cleared_fields": ["major"]},
        headers=hdrs,
    )
    assert r_twin.status_code == 200
    assert r_twin.json()["profile"].get("major") is None

    r3 = client.post(
        "/api/v1/roundtable/loop",
        json={
            "session_id": "s-prof-cr",
            "message": "接下来该怎么规划？",
            "confirmed_profile": {"rank_pct": 15.0, "grade": "大三"},
            "cleared_profile_fields": ["major"],
            "max_rounds": 1,
        },
        headers=hdrs,
    )
    assert r3.status_code == 200
    cm3 = r3.json()["context_memory"]
    assert cm3.get("major") in ("", None), f"Cleared major resurrected: {cm3}"
    assert cm3.get("rank_pct") == 15.0, f"Reverted rank_pct stayed stale: {cm3}"


def test_ticket_p1_followup_after_school_switch_preserves_topic() -> None:
    """P1: Switching to '南京大学' and following up with '这所学校该先核对哪些材料？' must NOT lose topic."""
    bot = ContextMemoryBot()
    world = SharedWorldModel(session_id="qa-p1-switch")
    d1 = decompose_compound_query("改看南京大学")
    bot.update_world_memory(raw_message="改看南京大学", world=world, utterance_id="u1", decomp=d1)
    assert "南京大学" in world.active_target_schools

    res = SharedMemoryBus.resolve_topic_with_memory(
        raw_message="这所学校该先核对哪些材料？",
        direct_topic=None,
        direct_query="",
        world=world,
    )
    assert res.resolved_topic is not None, f"Topic lost after school switch: {res}"
    assert res.ood_rejected is False


def test_ticket_p1_live_session_creation_uses_bounded_deadline(tmp_path) -> None:
    """P1: POST /api/v1/sessions must pass a bounded short deadline (<=15s) to run_roundtable_loop to avoid HTTP 504."""
    import time

    from fastapi.testclient import TestClient

    from collab_mas.api import create_app
    from collab_mas.mvp import DomesticMVP
    from collab_mas.storage import SQLiteSessionStore

    captured_deadlines: list[float] = []
    svc = DomesticMVP(retrieve=lambda _q, _rid=None: [])
    orig_loop = svc.run_roundtable_loop

    def _spy_loop(*args, **kwargs):
        dl = kwargs.get("deadline")
        if dl is not None:
            captured_deadlines.append(float(dl) - time.monotonic())
        return orig_loop(*args, **kwargs)

    svc.run_roundtable_loop = _spy_loop  # type: ignore[method-assign]
    app = create_app(service=svc, store=SQLiteSessionStore(tmp_path / "live-dl.db"), rate_limit_per_min=100)
    client = TestClient(app)
    cat = client.get("/api/v1/catalog").json()
    token = client.post("/api/v1/access-sessions").json()["accessToken"]
    preset = cat["presets"][0]
    resp = client.post(
        "/api/v1/sessions",
        json={"config": preset["config"], "roleIds": preset["roleIds"]},
        headers={"Authorization": f"Bearer {token}"},
    )
    assert resp.status_code == 202
    assert captured_deadlines and 0.0 < captured_deadlines[0] <= 15.0, f"Unbounded deadline: {captured_deadlines}"


def test_todo_p0_adaptive_convergence_and_thinking_and_highlights(tmp_path) -> None:
    """BACKEND_TODO P0-1/P0-2/P2-6: Adaptive depth convergence returns endReason='topics_resolved', thinkingSummary, headline & highlights."""
    from fastapi.testclient import TestClient

    from collab_mas.api import create_app
    from collab_mas.mvp import DomesticMVP
    from collab_mas.storage import SQLiteSessionStore

    app = create_app(
        service=DomesticMVP(retrieve=lambda _q, _rid=None: []),
        store=SQLiteSessionStore(tmp_path / "live-conv.db"),
        rate_limit_per_min=100,
    )
    client = TestClient(app)
    cat = client.get("/api/v1/catalog").json()
    token = client.post("/api/v1/access-sessions").json()["accessToken"]
    headers = {"Authorization": f"Bearer {token}"}
    preset = cat["presets"][0]
    cfg = {**preset["config"], "maxTurns": 8, "depth": "brief", "enableThinking": True}
    snap = client.post("/api/v1/sessions", json={"config": cfg, "roleIds": preset["roleIds"]}, headers=headers).json()
    sid = snap["id"]

    polls = 0
    while snap["status"] == "running" and polls < 10:
        snap = client.get(f"/api/v1/sessions/{sid}", headers=headers).json()
        polls += 1

    assert snap["status"] == "completed"
    assert snap["endReason"] == "topics_resolved"
    assert snap.get("convergenceNote")
    assert len(snap["turns"]) < 8, f"Expected early convergence before maxTurns=8, got {len(snap['turns'])}"
    # Validate remainingTurns invariant matches zhiwu-roundtable validateInterview.ts
    assert snap["progress"]["remainingTurns"] == snap["config"]["maxTurns"] - len(snap["turns"])

    teacher_ids = {r["id"] for r in snap["roles"] if r["type"] == "teacher"}
    for t in snap["turns"]:
        assert t.get("headline")
        assert isinstance(t.get("highlights"), list) and len(t["highlights"]) >= 1
        if t["roleId"] in teacher_ids:
            assert t.get("thinkingSummary")

    res = client.get(f"/api/v1/sessions/{sid}/result", headers=headers).json()
    assert res.get("headline")
    assert isinstance(res.get("highlights"), list) and len(res["highlights"]) >= 1
    assert all(r.get("headline") and r.get("highlights") for r in res["recommendations"])


def test_todo_p0_embedder_local_cache_resolver(tmp_path, monkeypatch) -> None:
    """BACKEND_TODO P0-3: EvidencePacker._resolve_local_model discovers local directories and HF_HUB_CACHE snapshots offline."""
    from collab_mas.retrieval.evidence_packer import EvidencePacker

    # 1) Direct local folder path
    local_dir = tmp_path / "my-e5"
    local_dir.mkdir()
    assert EvidencePacker._resolve_local_model(str(local_dir)) == str(local_dir)

    # 2) HF_HUB_CACHE snapshots layout
    snap_dir = tmp_path / "hf_cache" / "models--intfloat--multilingual-e5-base" / "snapshots" / "rev123"
    snap_dir.mkdir(parents=True)
    monkeypatch.setenv("HF_HUB_CACHE", str(tmp_path / "hf_cache"))
    assert EvidencePacker._resolve_local_model("intfloat/multilingual-e5-base") == str(snap_dir)


def test_todo_p1_recommendations_teachers_and_questions(tmp_path) -> None:
    """BACKEND_TODO P1-5: POST /api/v1/recommendations/teachers & /questions return ranked teachers and personalized questions."""
    from fastapi.testclient import TestClient

    from collab_mas.api import create_app
    from collab_mas.mvp import DomesticMVP
    from collab_mas.storage import SQLiteSessionStore

    app = create_app(
        service=DomesticMVP(retrieve=lambda _q, _rid=None: []),
        store=SQLiteSessionStore(tmp_path / "live-rec.db"),
        rate_limit_per_min=100,
    )
    client = TestClient(app)
    payload = {
        "major": "软件工程",
        "grade": 3,
        "weeklyHours": 14,
        "goal": "权衡考研择校与科研入门",
        "courses": ["数据结构", "操作系统"],
        "topK": 3,
    }
    r_t = client.post("/api/v1/recommendations/teachers", json=payload)
    assert r_t.status_code == 200
    teachers = r_t.json()["teachers"]
    assert 1 <= len(teachers) <= 3
    assert all(t["id"] and t["name"] and t["reason"] and 0.0 < t["score"] <= 1.0 for t in teachers)
    assert teachers == sorted(teachers, key=lambda x: x["score"], reverse=True)

    r_q = client.post("/api/v1/recommendations/questions", json=payload)
    assert r_q.status_code == 200
    questions = r_q.json()["questions"]
    assert 3 <= len(questions) <= 4
    assert any("软件工程" in q and "14" in q for q in questions)


def test_todo_p2_live_session_followup_and_next_role_scheduling(tmp_path) -> None:
    """BACKEND_TODO P2-7: POST /api/v1/sessions/{id}/followup injects user follow-up and schedules explicit nextRoleId."""
    from fastapi.testclient import TestClient

    from collab_mas.api import create_app
    from collab_mas.mvp import DomesticMVP
    from collab_mas.storage import SQLiteSessionStore

    app = create_app(
        service=DomesticMVP(retrieve=lambda _q, _rid=None: []),
        store=SQLiteSessionStore(tmp_path / "live-fu.db"),
        rate_limit_per_min=100,
    )
    client = TestClient(app)
    cat = client.get("/api/v1/catalog").json()
    token = client.post("/api/v1/access-sessions").json()["accessToken"]
    headers = {"Authorization": f"Bearer {token}"}
    preset = cat["presets"][0]
    snap = client.post("/api/v1/sessions", json={"config": preset["config"], "roleIds": preset["roleIds"]}, headers=headers).json()
    sid = snap["id"]
    teachers = [r["id"] for r in snap["roles"] if r["type"] == "teacher"]
    target_teacher = teachers[1]

    # Invalid nextRoleId -> 422
    r_bad = client.post(
        f"/api/v1/sessions/{sid}/followup",
        json={"message": "追问测试", "nextRoleId": "NonExistentRole"},
        headers=headers,
    )
    assert r_bad.status_code == 422

    # Valid follow-up with explicit nextRoleId
    r_fu = client.post(
        f"/api/v1/sessions/{sid}/followup",
        json={"message": "如果每周周末集中刷408真题，该如何分配时间？", "expectedVersion": snap["version"], "nextRoleId": target_teacher},
        headers=headers,
    )
    assert r_fu.status_code == 200
    fu_snap = r_fu.json()
    assert len(fu_snap["turns"]) == 3
    assert fu_snap["turns"][-2]["text"] == "如果每周周末集中刷408真题，该如何分配时间？"
    assert fu_snap["turns"][-1]["roleId"] == target_teacher
    assert fu_snap["turns"][-1].get("thinkingSummary")
