"""Comprehensive regression suite verifying all 8 backend audit fixes (2026-12) & mentor requirements:

- P1-1: POST /sessions/{id}/followup latest-constraint override (weekly hours & excluded resources),
        anti-drift / anti-clarification repair, without mutating historical `snapshot.config`.
- P1-2: Three depth tiers (brief/standard/deep -> 4/6/8) do not prematurely converge at turn 3;
        genuine consensus gate refuses '核心观点已收敛' when clarifications/open issues remain.
- P1-3: GET /sessions/{id}/result excludes clarification questions & off-topic replies from
        recommendations, moves clarifications into openQuestions, and aligns conditions to latest constraints.
- P1-4: Missing traceable RAG evidence is honestly marked `status='pending'` (no fake verified_kb/excerpt/sourceUrl);
        real traceable topically relevant official evidence is marked `status='available'` and filters off-topic docs.
- P2-1: POST /recommendations/teachers outputs distinct, signal-grounded reasons & transparent low-signal fallback.
- P2-2: POST /recommendations/questions preserves intact long goals & conditions (zero [:28] truncation).
- P2-3: POST /personas/match quantitative discrimination across 5 free-text intents + 3 grade controls.
- PDF Extra: GET /api/v1/models & /models/providers deduplicate Qwen2.5-0.5B-Instruct and label distinct backends.
"""
from __future__ import annotations

import re
from pathlib import Path
from types import SimpleNamespace

from fastapi.testclient import TestClient

from collab_mas.collaboration.protocols import EvidenceItem
from collab_mas.frontend_api import create_app
from collab_mas.models.base import LLMProvider, LLMResponse, TokenUsage
from collab_mas.models.openai_compat import OpenAICompatProvider
from collab_mas.models.registry import ModelRegistry
from collab_mas.mvp import DomesticMVP
from collab_mas.roundtable_live_api import (
    _evaluate_convergence_readiness,
    _finalize_live_result,
    _init_dynamic_live_session,
    _build_catalog,
    LiveInterviewConfig,
)
from collab_mas.storage import SQLiteSessionStore


class _NaughtyStubProvider(LLMProvider):
    """Simulates a weak local model producing clarification evasions, off-topic drift, or stale-budget replies."""

    def __init__(self, name: str, replies: list[str], model_id: str = "Qwen/Qwen2.5-0.5B-Instruct") -> None:
        super().__init__(name=name, model_id=model_id, family="qwen2.5", cost_per_1k_tokens_usd=0.0)
        self._replies = list(replies)
        self._idx = 0

    def generate(self, messages, **_kwargs) -> LLMResponse:
        txt = self._replies[self._idx % len(self._replies)]
        self._idx += 1
        return LLMResponse(
            text=txt,
            provider_name=self.name,
            model_id=self.model_id,
            confidence=0.6,
            usage=TokenUsage(total_tokens=40),
        )


def _make_client(tmp_path: Path, *, db_name: str = "audit.sqlite3", retrieve=None, registry=None):
    store = SQLiteSessionStore(tmp_path / db_name)
    svc = DomesticMVP(
        registry=registry,
        retrieve=retrieve if retrieve is not None else (lambda _q, _rid=None: []),
    )
    app = create_app(service=svc, store=store, rate_limit_per_min=300)
    return TestClient(app), svc, store


def _auth_headers(client: TestClient) -> dict[str, str]:
    tok = client.post("/api/v1/access-sessions").json()["accessToken"]
    return {"Authorization": f"Bearer {tok}"}


# ---------------------------------------------------------------------------
# P1-1: Follow-up latest constraint override + anti-drift + keepsConfirmedState
# ---------------------------------------------------------------------------


def test_p1_1_followup_constraint_override_and_anti_drift(tmp_path: Path) -> None:
    bad_llm = _NaughtyStubProvider(
        "qwen_local_small",
        replies=[
            "请提供你的大学详细信息，我才能继续回答。",
            "周末可以试试做手工和做菜，放松心情再慢慢安排。",
            "建议每周投入 8 小时，直接去实验室完成模型训练任务。",
        ],
    )
    reg = ModelRegistry({"qwen_local_small": bad_llm}, {"mvp_generator": "qwen_local_small"}, "qwen_local_small")
    client, _, _ = _make_client(tmp_path, db_name="p1_1.sqlite3", registry=reg)
    headers = _auth_headers(client)

    create_payload = {
        "config": {
            "major": "软件工程",
            "grade": 2,
            "goal": "我只有四周、每周八小时，请比较科研入门和工程实践，给出第一周任务和第四周的选择标准。",
            "weeklyHours": 8,
            "maxTurns": 6,
            "courses": ["数据结构", "操作系统"],
        },
        "roleIds": ["stu-default", "CompetencyCoachingAgent", "PathwayStrategyAgent"],
    }
    snap0 = client.post("/api/v1/sessions", json=create_payload, headers=headers).json()
    sid = snap0["id"]
    orig_config = dict(snap0["config"])

    # Advance one turn, then pause
    snap1 = client.get(f"/api/v1/sessions/{sid}", headers=headers).json()
    snap_p = client.post(
        f"/api/v1/sessions/{sid}/pause",
        json={"expectedVersion": snap1["version"]},
        headers=headers,
    ).json()
    assert snap_p["paused"] is True

    # Follow-up #1 (targetRoleId alias) — naughty LLM returns pure clarification -> must be repaired!
    fu1 = client.post(
        f"/api/v1/sessions/{sid}/followup",
        json={
            "message": "最新情况：我每周只有 4 小时、无实验室资源，请按这个条件安排第一周任务并给出可检查成果。",
            "expectedVersion": snap_p["version"],
            "targetRoleId": "CompetencyCoachingAgent",
        },
        headers=headers,
    )
    assert fu1.status_code == 200
    s_fu1 = fu1.json()
    # Critical frontend invariant (`keepsConfirmedState`): historical snapshot.config.weeklyHours untouched!
    assert s_fu1["config"]["weeklyHours"] == orig_config["weeklyHours"] == 8
    reply1 = s_fu1["turns"][-1]
    assert reply1["roleId"] == "CompetencyCoachingAgent"
    assert "请提供你的大学详细信息" not in reply1["text"]
    assert "4" in reply1["text"]
    assert "每周 8 小时" not in reply1["text"]
    assert re.search(r"无需实验室|无实验室|不依赖实验室|个人电脑|开源", reply1["text"])
    assert re.search(r"可检查成果|交付|报告|仓库|清单", reply1["text"])
    # Check stateChanges recorded the latest constraint override
    stu_fu_turn = s_fu1["turns"][-2]
    assert any("4 小时" in str(sc.get("after")) and "实验室" in str(sc.get("after")) for sc in stu_fu_turn["stateChanges"])

    # Follow-up #2 (nextRoleId) — naughty LLM returns cooking/crafts drift -> must be repaired!
    fu2 = client.post(
        f"/api/v1/sessions/{sid}/followup",
        json={
            "message": "继续追问：按每周 4 小时、无实验室，如何设定第 4 周的选择与止损标准？",
            "expectedVersion": s_fu1["version"],
            "nextRoleId": "PathwayStrategyAgent",
        },
        headers=headers,
    )
    assert fu2.status_code == 200
    s_fu2 = fu2.json()
    reply2 = s_fu2["turns"][-1]
    assert reply2["roleId"] == "PathwayStrategyAgent"
    assert "做手工" not in reply2["text"] and "做菜" not in reply2["text"]
    assert "4" in reply2["text"] and "每周 8 小时" not in reply2["text"]

    # Finish session and verify /result reflects latest 4h + 无实验室 (never stale 8h!)
    cur = s_fu2
    for _ in range(8):
        if cur["status"] == "completed":
            break
        cur = client.get(f"/api/v1/sessions/{sid}", headers=headers).json()
    assert cur["status"] == "completed"

    res = client.get(f"/api/v1/sessions/{sid}/result", headers=headers).json()
    assert res["effectiveConstraints"]["weeklyHours"] == 4.0
    assert "实验室" in res["effectiveConstraints"]["excludedResources"]
    assert len(res["recommendations"]) >= 1
    for rec_item in res["recommendations"]:
        cond_blob = " ".join(rec_item["conditions"])
        assert "4 小时" in cond_blob
        assert "实验室" in cond_blob
        assert "每周可稳定投入 8 小时" not in cond_blob


# ---------------------------------------------------------------------------
# P1-2: Depth tiers (brief/standard/deep) & genuine consensus proof
# ---------------------------------------------------------------------------


def test_p1_2_depth_tiers_no_premature_turn3_and_honest_convergence(tmp_path: Path) -> None:
    client, _, _ = _make_client(tmp_path, db_name="p1_2.sqlite3")
    headers = _auth_headers(client)

    turn_counts: dict[str, int] = {}
    for depth, max_turns in (("brief", 4), ("standard", 6), ("deep", 8)):
        snap = client.post(
            "/api/v1/sessions",
            json={
                "config": {
                    "major": "软件工程",
                    "grade": 2,
                    "goal": "四周每周六小时比较科研入门和工程实践，给出第一周任务和第四周选择标准",
                    "weeklyHours": 6,
                    "maxTurns": max_turns,
                    "depth": depth,
                    "adaptiveConvergence": True,
                },
                "roleIds": ["stu-default", "CompetencyCoachingAgent", "PathwayStrategyAgent"],
            },
            headers=headers,
        ).json()
        sid = snap["id"]
        for _ in range(12):
            if snap["status"] == "completed":
                break
            snap = client.get(f"/api/v1/sessions/{sid}", headers=headers).json()
        assert snap["status"] == "completed"
        turn_counts[depth] = len(snap["turns"])
        # None of the 3 tiers may prematurely stop at turn 3!
        assert len(snap["turns"]) > 3, f"{depth} prematurely stopped at turn {len(snap['turns'])}"

    assert turn_counts["brief"] == 4
    assert 5 <= turn_counts["standard"] <= 6
    assert 7 <= turn_counts["deep"] <= 8
    assert turn_counts["brief"] < turn_counts["standard"] < turn_counts["deep"]

    # Also verify convergence gate REFUSES consensus when a mentor's latest turn is still a clarification question
    svc = DomesticMVP(retrieve=lambda _q, _rid=None: [])
    cat = _build_catalog(svc)
    roles = [
        next(r for r in cat["roles"] if r["id"] == "stu-default"),
        next(r for r in cat["roles"] if r["id"] == "CompetencyCoachingAgent"),
        next(r for r in cat["roles"] if r["id"] == "PathwayStrategyAgent"),
    ]
    cfg = LiveInterviewConfig(
        major="软件工程",
        grade=2,
        goal="比较科研入门与工程实践",
        weeklyHours=6,
        maxTurns=6,
        depth="standard",
        adaptiveConvergence=True,
    )
    rec = _init_dynamic_live_session(svc, "rt-p12-clarify", cfg, roles)
    rec["spoken_counts"]["CompetencyCoachingAgent"] = 1
    rec["spoken_counts"]["PathwayStrategyAgent"] = 1
    rec["turns"].append(
        {
            "id": "t2",
            "seq": 2,
            "roleId": "CompetencyCoachingAgent",
            "topic": "科研入门",
            "text": "请提供你的大学详细信息，你目前绩点排名是多少？",
            "decision": {"action": "supplement", "reason": "test", "evidenceIds": []},
            "progressAfter": {
                "currentTopic": "科研入门",
                "coveredTopics": ["明确诉求", "科研入门"],
                "openQuestions": ["需先明确大学与绩点信息"],
                "remainingTurns": 4,
            },
            "stateChanges": [],
        }
    )
    ready, blockers = _evaluate_convergence_readiness(rec, SimpleNamespace(chosen_action="summarize_close"))
    assert ready is False
    assert any("澄清" in b or "尚未产出可执行建议" in b for b in blockers)


# ---------------------------------------------------------------------------
# P1-3: Result excludes clarification/off-topic & aligns latest constraints
# ---------------------------------------------------------------------------


def test_p1_3_result_excludes_clarification_and_off_topic_and_aligns_constraints(tmp_path: Path) -> None:
    svc = DomesticMVP(retrieve=lambda _q, _rid=None: [])
    cat = _build_catalog(svc)
    roles = [
        next(r for r in cat["roles"] if r["id"] == "stu-default"),
        next(r for r in cat["roles"] if r["id"] == "AcademicPositioningAgent"),
        next(r for r in cat["roles"] if r["id"] == "CompetencyCoachingAgent"),
    ]
    cfg = LiveInterviewConfig(
        major="软件工程",
        grade=2,
        goal="安排第一周科研入门与工程实践任务",
        weeklyHours=8,
        maxTurns=4,
    )
    rec = _init_dynamic_live_session(svc, "rt-p13-filter", cfg, roles)
    # Simulate user updated constraints to 4h + 无实验室
    rec["effective_constraints"] = {
        "weekly_hours": 4.0,
        "hours_overridden": True,
        "excluded_resources": ["实验室"],
        "extra_constraints": ["第一周可检查成果"],
        "latest_followup_message": "按每周 4 小时、无实验室资源安排第一周任务",
        "latest_override_turn_seq": 2,
        "confirmed_updates": ["每周可用时间更新为 4 小时"],
    }
    rec["turns"].extend(
        [
            {
                "id": "t2",
                "seq": 2,
                "roleId": "AcademicPositioningAgent",
                "topic": "澄清",
                "text": "请提供你的大学详细信息，你的学校层次和绩点排名是多少？",
                "decision": {"action": "supplement", "reason": "clarify", "evidenceIds": []},
                "progressAfter": {
                    "currentTopic": "澄清",
                    "coveredTopics": ["明确诉求", "澄清"],
                    "openQuestions": ["待补充本科院校信息"],
                    "remainingTurns": 2,
                },
                "stateChanges": [],
            },
            {
                "id": "t3",
                "seq": 3,
                "roleId": "CompetencyCoachingAgent",
                "topic": "科研入门",
                "text": "在每周 4 小时、无需实验室前提下，建议用 1.5 小时精读 1 篇论文、1.5 小时在个人电脑跑通开源基线、1 小时写复现笔记作为可检查成果。",
                "decision": {"action": "supplement", "reason": "advice", "evidenceIds": []},
                "progressAfter": {
                    "currentTopic": "科研入门",
                    "coveredTopics": ["明确诉求", "澄清", "科研入门"],
                    "openQuestions": ["待补充本科院校信息"],
                    "remainingTurns": 1,
                },
                "stateChanges": [],
            },
            {
                "id": "t4",
                "seq": 4,
                "roleId": "CompetencyCoachingAgent",
                "topic": "跑题",
                "text": "其实周末还可以做手工和做菜，研究一下食谱放松心情。",
                "decision": {"action": "supplement", "reason": "drift", "evidenceIds": []},
                "progressAfter": {
                    "currentTopic": "跑题",
                    "coveredTopics": ["明确诉求", "澄清", "科研入门", "跑题"],
                    "openQuestions": ["待补充本科院校信息"],
                    "remainingTurns": 0,
                },
                "stateChanges": [],
            },
        ]
    )

    _finalize_live_result(rec)
    res = rec["result"]
    # Teacher 1's pure clarification MUST NOT be in recommendations, MUST be in openQuestions!
    assert all(r["roleId"] != "AcademicPositioningAgent" for r in res["recommendations"])
    assert any("请提供你的大学详细信息" in q for q in res["openQuestions"])
    assert res["openQuestions"] == rec["turns"][-1]["progressAfter"]["openQuestions"]
    # Teacher 2's off-topic turn t4 MUST NOT be picked; valid t3 MUST be picked!
    assert len(res["recommendations"]) == 1
    assert res["recommendations"][0]["turnId"] == "t3"
    assert "做手工" not in res["recommendations"][0]["text"]
    assert "4 小时" in " ".join(res["recommendations"][0]["conditions"])
    assert "实验室" in " ".join(res["recommendations"][0]["conditions"])
    assert "8 小时" not in " ".join(res["recommendations"][0]["conditions"])


# ---------------------------------------------------------------------------
# P1-4: Honest RAG evidence status (pending when unverified; available only with traceable relevant source)
# ---------------------------------------------------------------------------


def test_p1_4_honest_evidence_pending_and_verified_filtering(tmp_path: Path) -> None:
    # Case A: Zero RAG hits -> MUST be status='pending', NO excerpt/sourceUrl, NOT verified_kb/policy_doc!
    c_empty, _, _ = _make_client(tmp_path, db_name="p1_4_empty.sqlite3", retrieve=lambda _q, _rid=None: [])
    h_empty = _auth_headers(c_empty)
    snap = c_empty.post(
        "/api/v1/sessions",
        json={
            "config": {
                "major": "软件工程",
                "grade": 2,
                "goal": "每周六小时比较科研入门与工程实践",
                "weeklyHours": 6,
                "maxTurns": 3,
            },
            "roleIds": ["stu-default", "CompetencyCoachingAgent", "PathwayStrategyAgent"],
        },
        headers=h_empty,
    ).json()
    sid = snap["id"]
    while snap["status"] == "running":
        snap = c_empty.get(f"/api/v1/sessions/{sid}", headers=h_empty).json()

    res_empty = c_empty.get(f"/api/v1/sessions/{sid}/result", headers=h_empty).json()
    assert res_empty["reportSummary"]["verifiedEvidenceCount"] == 0
    assert res_empty["reportSummary"]["pendingEvidenceCount"] >= 1
    assert res_empty["reportSummary"]["ragKnowledgeCount"] == 0
    for ev in res_empty["evidenceIndex"]:
        assert ev["status"] == "pending"
        # Strict frontend validateInterview.ts invariant: non-available items MUST NOT expose excerpt or sourceUrl!
        assert "excerpt" not in ev
        assert "sourceUrl" not in ev
        detail = c_empty.get(f"/api/v1/sessions/{sid}/evidence/{ev['id']}", headers=h_empty).json()
        assert detail["status"] == "pending"
        assert "excerpt" not in detail and "sourceUrl" not in detail
    for doc in res_empty["documentEvidence"]:
        assert doc["status"] == "pending"
        assert doc["sourceCategory"] == "unverified_check"
        assert doc["authorityLevel"] == "pending_verification"
        assert doc["isPolicyDoc"] is False

    # Case B: Real traceable official CS policy + irrelevant 306 Clinical Medicine doc
    relevant_hit = EvidenceItem(
        evidence_id="KB_2027_408",
        source="官方招生政策",
        lang="zh",
        admissions_stage="preparation",
        relevance_sim=0.92,
        student_context="计算机与软件工程考研408科目说明",
        mentor_response="2027 年硕士研考科目代码 408 对应计算机学科专业基础。",
        kb_scope="public_admissions",
        source_url="https://yz.chsi.com.cn/zsgs/zsjz/detail.action?schCode=10200&zsgsId=3549351357",
    )
    irrelevant_med_hit = EvidenceItem(
        evidence_id="KB_2027_306",
        source="官方招生政策",
        lang="zh",
        admissions_stage="preparation",
        relevance_sim=0.80,
        student_context="临床医学综合能力西医306",
        mentor_response="2027 年硕士研考科目代码 306 对应临床医学综合能力（西医）。",
        kb_scope="public_admissions",
        source_url="https://yz.chsi.com.cn/zsgs/zsjz/detail.action?schCode=11072&zsgsId=3546952488",
    )
    c_rag, _, _ = _make_client(
        tmp_path,
        db_name="p1_4_rag.sqlite3",
        retrieve=lambda _q, _rid=None: [relevant_hit, irrelevant_med_hit],
    )
    h_rag = _auth_headers(c_rag)
    snap_r = c_rag.post(
        "/api/v1/sessions",
        json={
            "config": {
                "major": "软件工程",
                "grade": 3,
                "goal": "每周12小时备考计算机408考研与复试规划",
                "weeklyHours": 12,
                "maxTurns": 3,
            },
            "roleIds": ["stu-default", "AcademicPositioningAgent", "PathwayStrategyAgent"],
        },
        headers=h_rag,
    ).json()
    sid_r = snap_r["id"]
    while snap_r["status"] == "running":
        snap_r = c_rag.get(f"/api/v1/sessions/{sid_r}", headers=h_rag).json()
    res_rag = c_rag.get(f"/api/v1/sessions/{sid_r}/result", headers=h_rag).json()
    assert res_rag["reportSummary"]["verifiedEvidenceCount"] >= 1
    ev_ids = [e["id"] for e in res_rag["evidenceIndex"]]
    assert any("KB_2027_408" in eid for eid in ev_ids)
    assert not any("KB_2027_306" in eid for eid in ev_ids), "Irrelevant 306 medicine evidence must be filtered out!"
    doc_408 = next(d for d in res_rag["documentEvidence"] if "KB_2027_408" in d["id"])
    assert doc_408["status"] == "available"
    assert doc_408["sourceUrl"].startswith("https://yz.chsi.com.cn/")
    assert "408" in doc_408["excerpt"]


# ---------------------------------------------------------------------------
# P2-1: Teacher recommendation reasons are differentiated & transparent
# ---------------------------------------------------------------------------


def test_p2_1_teacher_recommendations_differentiated_and_transparent(tmp_path: Path) -> None:
    client, _, _ = _make_client(tmp_path, db_name="p2_1.sqlite3")

    # 1) Rich signal case
    r_rich = client.post(
        "/api/v1/recommendations/teachers",
        json={
            "major": "软件工程",
            "grade": 2,
            "weeklyHours": 6,
            "goal": "我只有四周、每周六小时，请比较科研入门和工程实践，给出第一周任务和第四周的选择标准。",
            "courses": ["数据结构", "操作系统"],
            "topK": 4,
        },
    )
    assert r_rich.status_code == 200
    teachers = r_rich.json()["teachers"]
    assert len(teachers) == 4
    reasons = [t["reason"] for t in teachers]
    assert len(set(reasons)) == 4, "All 4 mentor recommendation reasons must be distinct!"
    assert all(t["uniqueRole"] for t in teachers)
    assert any(t["matchedSignals"] for t in teachers)
    # Reasons should NOT merely repeat the identical generic template
    assert not any("可从" in r and "维度补充关键视角" in r for r in reasons)

    # 2) Sparse / empty free text -> honest transparent disclosure of stage-based basis
    r_sparse = client.post(
        "/api/v1/recommendations/teachers",
        json={
            "major": "软件工程",
            "grade": 2,
            "weeklyHours": 8,
            "goal": "",
            "background": "",
            "topK": 4,
        },
    )
    assert r_sparse.status_code == 200
    sparse_teachers = r_sparse.json()["teachers"]
    sparse_reasons = [t["reason"] for t in sparse_teachers]
    assert len(set(sparse_reasons)) == 4
    assert any("未指明细分关键词" in r and "大二" in r and "软件工程" in r for r in sparse_reasons)


# ---------------------------------------------------------------------------
# P2-2: Opening questions preserve intact long goals (zero [:28] truncation)
# ---------------------------------------------------------------------------


def test_p2_2_opening_questions_no_truncation_and_complete_semantics(tmp_path: Path) -> None:
    client, _, _ = _make_client(tmp_path, db_name="p2_2.sqlite3")

    long_goals = [
        "我只有四周、每周六小时，请比较科研入门和工程实践，给出第一周任务和第四周的选择标准。",
        "在读研深造与就业、实习、秋招或考公之间做权衡；目标为争取保研推免资格并参与夏令营或预推免申请。",
    ]
    for goal in long_goals:
        resp = client.post(
            "/api/v1/recommendations/questions",
            json={
                "major": "软件工程",
                "grade": 2,
                "weeklyHours": 6,
                "goal": goal,
                "courses": ["数据结构", "操作系统"],
            },
        )
        assert resp.status_code == 200
        qs = resp.json()["questions"]
        assert 3 <= len(qs) <= 4
        assert len(set(qs)) == len(qs)
        # Must NEVER chop mid-word like 「给出第」 or 「目标为争取」
        for q in qs:
            assert "给出第」" not in q
            assert "目标为争取」" not in q
            assert not re.search(r"[为的在与和、，]」", q)
        # Key primary goal semantics preserved cleanly
        joined = " ".join(qs)
        if "科研入门和工程实践" in goal:
            assert "比较科研入门和工程实践" in joined
            assert "第一周任务" in joined or "第四周" in joined
        if "保研推免资格" in goal:
            assert "保研推免资格" in joined or "读研深造与就业" in joined


# ---------------------------------------------------------------------------
# P2-3: Persona matching free-text discrimination quantitative benchmark
# ---------------------------------------------------------------------------


def test_p2_3_persona_match_free_text_discrimination_quantified(tmp_path: Path) -> None:
    client, _, _ = _make_client(tmp_path, db_name="p2_3.sqlite3")

    # 5 controlled samples with IDENTICAL tags (major=软件工程, grade=2, weeklyHours=8) & varied free text
    intent_samples = {
        "research": {
            "major": "软件工程",
            "grade": 2,
            "weeklyHours": 8,
            "goal": "零论文基础，想在本科阶段完成文献精读、代码复现并联系实验室进组科研，评估学术潜力",
            "text": "纠结先跟老师做科研入门和论文复现",
            "topK": 5,
        },
        "job": {
            "major": "软件工程",
            "grade": 2,
            "weeklyHours": 8,
            "goal": "准备春招和秋招技术实习，希望把课程作业升级为大厂认可的工程项目简历亮点，优先就业求职",
            "text": "不打算读博，想靠后端开发工程实践拿大厂实习offer",
            "topK": 5,
        },
        "postgrad": {
            "major": "软件工程",
            "grade": 2,
            "weeklyHours": 8,
            "goal": "绩点排名前10%，目标争取保研推免资格并参与夏令营和预推免申请，需要规划保研材料与科研竞赛",
            "text": "冲刺保研推免夏令营",
            "topK": 5,
        },
        "cross_switch": {
            "major": "软件工程",
            "grade": 2,
            "weeklyHours": 8,
            "goal": "想跨专业跨考切换到大模型与人工智能赛道，需要补齐先修课基础并权衡就业实习机会",
            "text": "赛道切换与转专业跨考权衡",
            "topK": 5,
        },
        "overseas": {
            "major": "软件工程",
            "grade": 2,
            "weeklyHours": 8,
            "goal": "打算申请香港和海外高校硕士项目，正在准备英语成绩和科研背景，担心现在准备来得及吗",
            "text": "评估香港和海外留学项目",
            "topK": 5,
        },
    }

    top1_ids: dict[str, str] = {}
    for label, payload in intent_samples.items():
        resp = client.post("/api/v1/personas/match", json=payload)
        assert resp.status_code == 200
        body = resp.json()
        assert body["group_personas_mutated"] is False
        matches = body["matches"]
        assert len(matches) >= 3
        pcts = [m["match_percentage"] for m in matches]
        assert pcts == sorted(pcts, reverse=True)
        # Meaningful score spread between Top-1 and Top-3 (>= 8 percentage points)
        assert (pcts[0] - pcts[2]) >= 8.0, f"{label} score spread too flat: {pcts[:3]}"
        top1_ids[label] = matches[0]["persona_id"]

    # Switching between research / job / postgrad / cross_switch / overseas MUST change Top-1!
    assert top1_ids["research"] != top1_ids["job"]
    assert top1_ids["job"] != top1_ids["postgrad"]
    assert top1_ids["postgrad"] != top1_ids["cross_switch"]
    assert len(set(top1_ids.values())) >= 4, f"Expected >=4 distinct Top-1 personas, got {top1_ids}"

    # Grade sensitivity control with neutral free text
    grade_top1: dict[int, str] = {}
    for grade in (2, 3, 6):
        resp = client.post(
            "/api/v1/personas/match",
            json={
                "major": "软件工程",
                "grade": grade,
                "weeklyHours": 8,
                "goal": "规划接下来一学期的学习节奏与时间分配",
                "text": "想听听整体规划建议",
                "topK": 3,
            },
        )
        assert resp.status_code == 200
        grade_top1[grade] = resp.json()["matches"][0]["persona_id"]
    assert len(set(grade_top1.values())) == 3, f"Expected 3 distinct Top-1 across grades 2/3/6, got {grade_top1}"


# ---------------------------------------------------------------------------
# PDF Extra: GET /api/v1/models deduplicates Qwen2.5-0.5B-Instruct & labels backends
# ---------------------------------------------------------------------------


def test_models_endpoint_deduplicates_qwen_05b_and_labels_sources(tmp_path: Path, monkeypatch) -> None:
    monkeypatch.setenv("COLLAB_MAS_OFFLINE_ONLY", "true")
    monkeypatch.delenv("DEEPSEEK_API_KEY", raising=False)
    monkeypatch.delenv("QWEN_API_KEY", raising=False)
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)

    # 1) Real configs/models.yaml where qwen_local_3b falls back to Qwen/Qwen2.5-0.5B-Instruct
    reg_yaml = ModelRegistry.from_yaml(str(Path(__file__).resolve().parents[1] / "configs" / "models.yaml"))
    client, _, _ = _make_client(tmp_path, db_name="models_yaml.sqlite3", registry=reg_yaml)

    r_models = client.get("/api/v1/models")
    assert r_models.status_code == 200
    body = r_models.json()
    models = body["models"]
    assert len(models) >= 1
    # Must NOT have two identical Qwen2.5-0.5B-Instruct options!
    qwen_05b_entries = [m for m in models if "0.5b" in m["modelId"].lower() or "0.5b" in m["label"].lower()]
    assert len(qwen_05b_entries) == 1, f"Duplicate 0.5B entries found: {models}"
    assert len({m["id"] for m in models}) == len(models)
    assert len({m["label"] for m in models}) == len(models)

    # Also check /api/v1/models/providers has at most 1 available 0.5B provider
    r_provs = client.get("/api/v1/models/providers").json()
    avail_05b = [
        p
        for p in r_provs["providers"]
        if p.get("available") and "0.5b" in str(p.get("model_id", "")).lower()
    ]
    assert len(avail_05b) == 1, f"Duplicate available 0.5B providers: {avail_05b}"

    # 2) Two genuinely distinct backends hosting same model name -> clearly differentiated labels!
    local_hf = _NaughtyStubProvider("qwen_local_small", ["ok"], model_id="Qwen/Qwen2.5-0.5B-Instruct")
    local_api = OpenAICompatProvider(
        name="local_ollama_qwen",
        model_id="Qwen2.5-0.5B-Instruct",
        family="qwen2.5",
        base_url="http://127.0.0.1:11434/v1",
        api_key="ollama",
    )
    reg_dual = ModelRegistry(
        {"qwen_local_small": local_hf, "local_ollama_qwen": local_api},
        {"mvp_generator": "qwen_local_small"},
        "qwen_local_small",
    )
    c_dual, _, _ = _make_client(tmp_path, db_name="models_dual.sqlite3", registry=reg_dual)
    dual_models = c_dual.get("/api/v1/models").json()["models"]
    assert len(dual_models) == 2
    labels = [m["label"] for m in dual_models]
    assert len(set(labels)) == 2
    assert any("本地 Transformers" in lbl for lbl in labels)
    assert any("本地兼容接口" in lbl for lbl in labels)


# ---------------------------------------------------------------------------
# Mentor Requirement: Multi-mentor role differentiation & rich structured output
# ---------------------------------------------------------------------------


def test_multi_mentor_role_differentiation_and_rich_content(tmp_path: Path) -> None:
    client, _, _ = _make_client(tmp_path, db_name="mentor_diff.sqlite3")
    headers = _auth_headers(client)
    teachers = [
        "AcademicPositioningAgent",
        "PathwayStrategyAgent",
        "CompetencyCoachingAgent",
        "TopicSupervisorAgent",
    ]
    snap = client.post(
        "/api/v1/sessions",
        json={
            "config": {
                "major": "软件工程",
                "grade": 2,
                "goal": "四周每周六小时比较科研入门和工程实践，给出第一周任务和第四周的选择标准",
                "weeklyHours": 6,
                "maxTurns": 5,
                "courses": ["数据结构", "操作系统"],
            },
            "roleIds": ["stu-default", *teachers],
        },
        headers=headers,
    ).json()
    sid = snap["id"]
    while snap["status"] == "running":
        snap = client.get(f"/api/v1/sessions/{sid}", headers=headers).json()

    mentor_turns = [t for t in snap["turns"] if t["roleId"] in teachers]
    assert {t["roleId"] for t in mentor_turns} == set(teachers)
    texts = [t["text"] for t in mentor_turns]
    summaries = [t["thinkingSummary"] for t in mentor_turns]
    assert len(set(texts)) == len(texts)
    assert len(set(summaries)) == len(summaries)
    # Substantive multi-clause advice, zero trivial one-liners!
    assert all(len(txt) >= 100 for txt in texts)
    assert all("可检查成果" in txt for txt in texts)


# ---------------------------------------------------------------------------
# E2E Audit Regression Guards (#47): Static 429 exemption, stale hours prune,
# balanced headline/summary boundaries, and clean punctuation/quote nesting
# ---------------------------------------------------------------------------


def test_e2e_static_assets_exempt_from_rate_limit_while_api_remains_guarded(tmp_path: Path, monkeypatch) -> None:
    dist_dir = tmp_path / "dist"
    (dist_dir / "assets").mkdir(parents=True)
    (dist_dir / "index.html").write_text("<!doctype html><div id='app'>ok</div>", encoding="utf-8")
    (dist_dir / "assets" / "app.css").write_text("body { color: #000; }", encoding="utf-8")
    monkeypatch.setenv("ZHIWU_SERVE_FRONTEND_DIST", str(dist_dir))

    store = SQLiteSessionStore(tmp_path / "static_rl.sqlite3")
    svc = DomesticMVP(retrieve=lambda _q, _rid=None: [])
    # Strict rate_limit_per_min=2 — API must still 429 on 3rd call, static assets must NEVER 429!
    app = create_app(service=svc, store=store, rate_limit_per_min=2, max_concurrency=4)
    client = TestClient(app)

    for _ in range(12):
        assert client.get("/").status_code == 200
        assert client.get("/assets/app.css").status_code == 200
        assert client.get("/interviews/live/rt-demo").status_code == 200

    assert client.get("/api/v1/mentors", headers={"X-User-Id": "u-rl"}).status_code == 200
    assert client.get("/api/v1/mentors", headers={"X-User-Id": "u-rl"}).status_code == 200
    assert client.get("/api/v1/mentors", headers={"X-User-Id": "u-rl"}).status_code == 429


def test_e2e_stale_constraint_pruned_balanced_summaries_and_clean_punctuation(tmp_path: Path) -> None:
    client, _, _ = _make_client(tmp_path, db_name="e2e_polish.sqlite3")
    headers = _auth_headers(client)

    snap0 = client.post(
        "/api/v1/sessions",
        json={
            "config": {
                "major": "软件工程",
                "grade": 2,
                "goal": "四周内比较科研入门和工程实践，给出第一周任务和第四周选择标准",
                "weeklyHours": 8,
                "maxTurns": 6,
                "courses": ["数据结构", "操作系统"],
                "constraints": ["每周8小时", "零科研基础"],
                "depth": "standard",
                "adaptiveConvergence": True,
            },
            "roleIds": ["stu-default", "AcademicPositioningAgent", "CompetencyCoachingAgent", "PathwayStrategyAgent"],
        },
        headers=headers,
    ).json()
    sid = snap0["id"]
    snap1 = client.get(f"/api/v1/sessions/{sid}", headers=headers).json()
    s_fu = client.post(
        f"/api/v1/sessions/{sid}/followup",
        json={
            "message": "我现在每周只有4小时且没有实验室资源，请按这个新条件给我第一周可执行任务和可检查成果。",
            "expectedVersion": snap1["version"],
            "nextRoleId": "CompetencyCoachingAgent",
        },
        headers=headers,
    ).json()

    cur = s_fu
    for _ in range(10):
        if cur["status"] == "completed":
            break
        cur = client.get(f"/api/v1/sessions/{sid}", headers=headers).json()
    assert cur["status"] == "completed"

    # Check every mentor turn for balanced quotes/parens, zero nested `「...「`, and proper comma after course list
    for t in cur["turns"]:
        txt = t["text"]
        assert "结合你已修的数据结构、操作系统在推进" not in txt
        assert not re.search(r"「[^」]*「", txt), f"Nested unclosed quote in turn {t['id']}: {txt}"
        hl = t.get("headline") or ""
        assert hl.count("（") == hl.count("）"), f"Unbalanced parens in headline: {hl}"
        assert hl.count("「") == hl.count("」"), f"Unbalanced quotes in headline: {hl}"
        assert not hl.endswith(("/", "仅", "（", "「"))

    res = client.get(f"/api/v1/sessions/{sid}/result", headers=headers).json()
    # Stale "每周8小时" MUST be pruned from effectiveConstraints.extraConstraints and recommendations[].conditions!
    extra_str = " ".join(res["effectiveConstraints"]["extraConstraints"])
    assert "每周8小时" not in extra_str and "8小时" not in extra_str
    for r in res["recommendations"]:
        cond_blob = " ".join(r["conditions"])
        assert "4 小时" in cond_blob
        assert "每周8小时" not in cond_blob and "8 小时" not in cond_blob
    # coreThesis & keyActions must have balanced delimiters & zero dangling trailing slash/paren
    thesis = res["reportSummary"]["coreThesis"]
    assert thesis.count("（") == thesis.count("）")
    assert thesis.count("「") == thesis.count("」")
    assert not thesis.endswith(("/", "仅", "（", "「"))
    for act in res["reportSummary"]["keyActions"]:
        assert act.count("（") == act.count("）")
        assert act.count("「") == act.count("」")
        assert not act.endswith(("/", "仅", "（", "「"))


def test_e2e_empty_goal_questions_no_empty_quotes_and_orchestrator_endpoint(tmp_path: Path) -> None:
    """#50 Regression Guards: goal='' must never emit empty 「」, and GET /sessions/{id}/orchestrator returns 200."""
    client, _, _ = _make_client(tmp_path, db_name="e2e_50.sqlite3")

    # 1) Empty goal with background present (Step 3 initial load!) & empty goal with empty background
    for bg in (
        "课内绩点中等偏上，有小型全栈课程项目经验，纠结进组科研还是工程实习",
        "",
    ):
        resp = client.post(
            "/api/v1/recommendations/questions",
            json={
                "major": "软件工程",
                "grade": 2,
                "weeklyHours": 8,
                "goal": "",
                "background": bg,
                "courses": ["数据结构"],
            },
        )
        assert resp.status_code == 200
        qs = resp.json()["questions"]
        assert 3 <= len(qs) <= 4
        for q in qs:
            assert "「」" not in q, f"Empty quotes leaked for background={bg!r}: {q}"
            assert q.count("「") == q.count("」")

    # 2) GET /api/v1/sessions/{id}/orchestrator returns 200 with full OrchestratorTrace schema
    headers = _auth_headers(client)
    snap = client.post(
        "/api/v1/sessions",
        json={
            "config": {
                "major": "软件工程",
                "grade": 2,
                "goal": "每周6小时比较科研入门和工程实践",
                "weeklyHours": 6,
                "maxTurns": 4,
                "depth": "brief",
                "adaptiveConvergence": True,
            },
            "roleIds": ["stu-default", "CompetencyCoachingAgent", "PathwayStrategyAgent"],
        },
        headers=headers,
    ).json()
    sid = snap["id"]
    # Unauthorized -> 401
    assert client.get(f"/api/v1/sessions/{sid}/orchestrator").status_code == 401
    # Authorized while running -> 200
    o_run = client.get(f"/api/v1/sessions/{sid}/orchestrator", headers=headers)
    assert o_run.status_code == 200
    body_run = o_run.json()
    assert body_run["topology"]
    assert body_run["steps"] == 1
    assert isinstance(body_run["routingLog"], list) and len(body_run["routingLog"]) == 1
    assert isinstance(body_run["speakerGateLog"], list)

    # Advance to completion and re-check
    while snap["status"] == "running":
        snap = client.get(f"/api/v1/sessions/{sid}", headers=headers).json()
    o_done = client.get(f"/api/v1/sessions/{sid}/orchestrator", headers=headers)
    assert o_done.status_code == 200
    body_done = o_done.json()
    assert body_done["steps"] == len(snap["turns"])
    assert body_done["endReason"] in {"turn_limit", "topics_resolved"}
    assert len(body_done["routingLog"]) == len(snap["turns"])
    assert len(body_done["speakerGateLog"]) >= 2
    assert isinstance(body_done["emotionEscalated"], bool)
    assert isinstance(body_done["interrupted"], bool)
    assert isinstance(body_done["converged"], bool)


def test_e2e_targeted_followup_decision_reason_matches_speaker_and_no_raw_english_codes(tmp_path: Path) -> None:
    """#53 Guard: decision.reason must reference the actual speaker and NEVER expose raw English repair codes."""
    client, _, _ = _make_client(tmp_path, db_name="e2e_53.sqlite3")
    headers = _auth_headers(client)
    snap0 = client.post(
        "/api/v1/sessions",
        json={
            "config": {
                "major": "软件工程",
                "grade": 2,
                "goal": "每周8小时比较科研入门和工程实践",
                "weeklyHours": 8,
                "maxTurns": 6,
                "courses": ["数据结构"],
                "depth": "standard",
                "adaptiveConvergence": True,
            },
            "roleIds": ["stu-default", "CompetencyCoachingAgent", "PathwayStrategyAgent"],
        },
        headers=headers,
    ).json()
    sid = snap0["id"]
    snap1 = client.get(f"/api/v1/sessions/{sid}", headers=headers).json()
    s_fu = client.post(
        f"/api/v1/sessions/{sid}/followup",
        json={
            "message": "我现在每周只有4小时且没有实验室资源，请给我第一周任务。",
            "expectedVersion": snap1["version"],
            "nextRoleId": "CompetencyCoachingAgent",
        },
        headers=headers,
    ).json()

    fu_reply = s_fu["turns"][-1]
    assert fu_reply["roleId"] == "CompetencyCoachingAgent"
    reason = fu_reply["decision"]["reason"]
    assert "科研与复试导师" in reason
    assert "升学路径导师" not in reason
    for raw_code in ("empty", "off_topic", "clarification_only", "stale_weekly_hours", "excluded_resource_used"):
        assert raw_code not in reason, f"Raw English code {raw_code!r} leaked in decision.reason: {reason}"

    # Verify all subsequent turns also keep speaker name consistent with decision.reason and zero English codes
    cur = s_fu
    for _ in range(8):
        if cur["status"] == "completed":
            break
        cur = client.get(f"/api/v1/sessions/{sid}", headers=headers).json()
    name_map = {r["id"]: r["name"] for r in cur["roles"] if r["type"] == "teacher"}
    for t in cur["turns"]:
        if t["roleId"] in name_map:
            r_txt = t["decision"]["reason"]
            for other_id, other_name in name_map.items():
                if other_id != t["roleId"]:
                    assert other_name not in r_txt, f"Wrong mentor {other_name} in {t['roleId']} reason: {r_txt}"
            for raw_code in ("empty", "off_topic", "clarification_only", "stale_weekly_hours", "excluded_resource_used"):
                assert raw_code not in r_txt



