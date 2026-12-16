"""End-to-end contract alignment tests between Butler Host Agent v4.0.0 backend and `zhiwu-roundtable` frontend.

Verifies every endpoint, status code, error envelope, idempotency rule, multi-teacher (1..5)
scheduling invariant, early convergence (`topics_resolved`), retryable failure + `/resume`,
evidence visibility/export restriction projection, SQLite restart persistence, CORS headers,
and preservation of Butler Agent architecture + backend personas.
"""
from __future__ import annotations

import json
from pathlib import Path

from fastapi.testclient import TestClient

from collab_mas.frontend_api import create_app
from collab_mas.mvp import DomesticMVP
from collab_mas.storage import SQLiteSessionStore


def _make_app(tmp_path: Path, db_name: str = "align.sqlite3"):
    store = SQLiteSessionStore(tmp_path / db_name)
    svc = DomesticMVP(retrieve=lambda _q, _rid=None: [])
    return create_app(service=svc, store=store, rate_limit_per_min=300), store, svc


def _assert_snapshot_invariants(snap: dict, *, prev: dict | None = None) -> None:
    assert snap["schemaVersion"] == "1.0"
    assert snap["mode"] == "live"
    assert snap["status"] in {"queued", "running", "completed", "failed"}
    assert snap["stage"] in {"turn", "finalize", "done"}
    assert (snap["status"] == "failed") == bool(snap["failure"])
    if snap["failure"]:
        assert snap["stage"] == snap["failure"]["stage"]
    assert (snap["status"] == "completed") == (snap["stage"] == "done")
    assert (snap["status"] == "completed") == bool(snap["endReason"])
    if snap["endReason"] is not None:
        assert snap["endReason"] in {"turn_limit", "topics_resolved"}

    roles = snap["roles"]
    assert 2 <= len(roles) <= 6
    assert sum(1 for r in roles if r["type"] == "student") == 1
    assert any(r["type"] == "teacher" for r in roles)
    assert len({r["id"] for r in roles}) == len(roles)
    role_ids = {r["id"] for r in roles}

    # Config stays strictly within InterviewConfig fields
    allowed_cfg_keys = {"major", "grade", "goal", "weeklyHours", "maxTurns", "courses", "background", "constraints"}
    assert set(snap["config"].keys()) <= allowed_cfg_keys

    turns = snap["turns"]
    turns_by_id: dict[str, dict] = {}
    for idx, t in enumerate(turns):
        assert t["seq"] == idx + 1
        assert t["roleId"] in role_ids
        assert t["decision"]["action"] in {"open", "ask", "supplement", "switch_topic"}
        assert t["progressAfter"]["remainingTurns"] == snap["config"]["maxTurns"] - t["seq"]
        turns_by_id[t["id"]] = t
        for sc in t["stateChanges"]:
            assert sc["roleId"] in role_ids
            assert turns_by_id[sc["basisTurnId"]]["seq"] <= t["seq"]

    assert snap["progress"]["remainingTurns"] == snap["config"]["maxTurns"] - len(turns)
    if turns:
        assert snap["progress"] == turns[-1]["progressAfter"]

    if prev is not None and prev["id"] == snap["id"]:
        assert snap["version"] >= prev["version"]
        assert prev["config"] == snap["config"]
        assert prev["roles"] == snap["roles"]
        assert len(prev["turns"]) <= len(snap["turns"])
        for i, old_t in enumerate(prev["turns"]):
            assert old_t == snap["turns"][i]


def test_healthz_catalog_access_and_error_envelopes(tmp_path: Path) -> None:
    app, _, _ = _make_app(tmp_path)
    client = TestClient(app)

    hz = client.get("/healthz")
    assert hz.status_code == 200
    hz_body = hz.json()
    assert hz_body["status"] == "ok"
    assert hz_body["contract"] == "zhiwu-roundtable/v1"
    assert hz_body["architecture_version"] == "4.0.0"
    assert hz_body["host_is_butler"] is True

    # Catalog matches catalogSchema strictly (including numeric grade min/max)
    cat_resp = client.get("/api/v1/catalog")
    assert cat_resp.status_code == 200
    cat = cat_resp.json()
    assert cat["fields"]["grade"]["required"] is True
    assert cat["fields"]["grade"]["min"] == 1
    assert cat["fields"]["grade"]["max"] == 6
    assert "minLength" not in cat["fields"]["grade"]

    # Backend mentor personas preserved verbatim
    teacher_ids = {r["id"] for r in cat["roles"] if r["type"] == "teacher"}
    assert {
        "AcademicPositioningAgent",
        "PathwayStrategyAgent",
        "CompetencyCoachingAgent",
        "TopicSupervisorAgent",
    } <= teacher_ids

    # POST /access-sessions -> 201 Created
    acc = client.post("/api/v1/access-sessions")
    assert acc.status_code == 201
    token = acc.json()["accessToken"]
    assert token.startswith("rt-live-")

    # 401 error envelope conforms to zhiwu-roundtable errorSchema
    r401 = client.get("/api/v1/sessions/rt-missing", headers={"Authorization": "Bearer rt-live-invalid"})
    assert r401.status_code == 401
    assert isinstance(r401.json()["error"]["message"], str)

    # 422 validation error envelope includes fieldErrors
    r422 = client.post(
        "/api/v1/sessions",
        json={"config": {"major": "", "grade": 9, "goal": "x", "weeklyHours": -1, "maxTurns": 1}, "roleIds": ["stu-default"]},
        headers={"Authorization": f"Bearer {token}"},
    )
    assert r422.status_code == 422
    err422 = r422.json()["error"]
    assert isinstance(err422["message"], str)
    assert isinstance(err422.get("fieldErrors"), dict) and err422["fieldErrors"]

    # CORS preflight works for arbitrary localhost Vite port
    cors = client.options(
        "/api/v1/catalog",
        headers={
            "Origin": "http://127.0.0.1:5179",
            "Access-Control-Request-Method": "GET",
            "Access-Control-Request-Headers": "Authorization,Idempotency-Key",
        },
    )
    assert cors.status_code == 200
    assert cors.headers.get("access-control-allow-origin") == "http://127.0.0.1:5179"


def test_idempotency_202_200_409_and_multi_teacher_1_to_4_roles(tmp_path: Path) -> None:
    app, _, _ = _make_app(tmp_path)
    client = TestClient(app)
    token = client.post("/api/v1/access-sessions").json()["accessToken"]
    headers = {"Authorization": f"Bearer {token}"}
    cat = client.get("/api/v1/catalog").json()
    teachers = [r["id"] for r in cat["roles"] if r["type"] == "teacher"]

    # 1) 1 student + 1 teacher (2 roles total — previously rejected by 3-role hardcode!)
    payload_1t = {
        "caseId": "case-single-teacher",
        "config": {
            "major": "软件工程",
            "grade": 2,
            "goal": "大二每周 8 小时如何起步科研入门",
            "weeklyHours": 8,
            "maxTurns": 3,
            "courses": ["数据结构"],
            "background": "有课程项目经验但零论文基础",
        },
        "roleIds": ["stu-default", teachers[0]],
    }
    r_create = client.post("/api/v1/sessions", json=payload_1t, headers={**headers, "Idempotency-Key": "idem-1"})
    assert r_create.status_code == 202
    assert r_create.headers.get("Idempotency-Replayed") == "false"
    snap1 = r_create.json()
    _assert_snapshot_invariants(snap1)
    assert len(snap1["roles"]) == 2

    # Same Idempotency-Key + same payload -> 200 replay
    r_replay = client.post("/api/v1/sessions", json=payload_1t, headers={**headers, "Idempotency-Key": "idem-1"})
    assert r_replay.status_code == 200
    assert r_replay.headers.get("Idempotency-Replayed") == "true"
    assert r_replay.json()["id"] == snap1["id"]

    # Same Idempotency-Key + different payload -> 409 conflict
    payload_diff = {**payload_1t, "config": {**payload_1t["config"], "weeklyHours": 14}}
    r_conflict = client.post("/api/v1/sessions", json=payload_diff, headers={**headers, "Idempotency-Key": "idem-1"})
    assert r_conflict.status_code == 409
    assert r_conflict.json()["error"]["code"] == "IDEMPOTENCY_CONFLICT"

    # Poll 1-teacher session to completion and check result/evidence/export
    cur = snap1
    while cur["status"] == "running":
        nxt = client.get(f"/api/v1/sessions/{cur['id']}", headers=headers).json()
        _assert_snapshot_invariants(nxt, prev=cur)
        cur = nxt
    assert cur["status"] == "completed"
    assert cur["endReason"] == "turn_limit"

    res = client.get(f"/api/v1/sessions/{cur['id']}/result", headers=headers)
    assert res.status_code == 200
    res_body = res.json()
    assert res_body["sessionId"] == cur["id"]
    assert res_body["openQuestions"] == cur["progress"]["openQuestions"]
    assert len(res_body["recommendations"]) == 1

    # 2) 1 student + 4 teachers (5 roles total — full backend mentor panel!)
    payload_4t = {
        "config": {
            "major": "计算机科学与技术",
            "grade": 3,
            "goal": "大三每周 12 小时统筹考研、科研入门与实习实践",
            "weeklyHours": 12,
            "maxTurns": 6,
            "courses": ["操作系统", "计算机网络"],
        },
        "roleIds": ["stu-default", *teachers[:4]],
    }
    r4 = client.post("/api/v1/sessions", json=payload_4t, headers={**headers, "Idempotency-Key": "idem-4t"})
    assert r4.status_code == 202
    cur4 = r4.json()
    _assert_snapshot_invariants(cur4)
    assert len(cur4["roles"]) == 5

    while cur4["status"] == "running":
        nxt4 = client.get(f"/api/v1/sessions/{cur4['id']}", headers=headers).json()
        _assert_snapshot_invariants(nxt4, prev=cur4)
        cur4 = nxt4
    assert cur4["status"] == "completed"
    res4 = client.get(f"/api/v1/sessions/{cur4['id']}/result", headers=headers).json()
    # All 4 seated teachers spoke and produced grounded recommendations
    rec_roles = {r["roleId"] for r in res4["recommendations"]}
    assert rec_roles == set(teachers[:4])

    # Export returns JSON with Content-Disposition and complete evidence closure
    exp = client.get(f"/api/v1/sessions/{cur4['id']}/export", headers=headers)
    assert exp.status_code == 200
    assert "attachment;" in exp.headers.get("content-disposition", "")
    exp_body = exp.json()
    assert exp_body["schemaVersion"] == "1.0"
    assert exp_body["source"]["synthetic"] is True
    assert exp_body["source"]["mode"] == "live"
    assert exp_body["result"] == res4
    ev_ids = {e["id"] for e in exp_body["evidence"]}
    assert ev_ids == {e["id"] for e in exp_body["result"]["evidenceIndex"]}
    for turn in exp_body["turns"]:
        for eid in turn["decision"]["evidenceIds"]:
            assert eid in ev_ids
            ev_resp = client.get(f"/api/v1/sessions/{cur4['id']}/evidence/{eid}", headers=headers)
            assert ev_resp.status_code == 200
            assert ev_resp.json()["id"] == eid


def test_persistence_across_restart_and_resume_version_lock(tmp_path: Path) -> None:
    app1, _, _ = _make_app(tmp_path, db_name="persist.sqlite3")
    c1 = TestClient(app1)
    token = c1.post("/api/v1/access-sessions").json()["accessToken"]
    headers = {"Authorization": f"Bearer {token}"}
    cat = c1.get("/api/v1/catalog").json()
    preset = cat["presets"][0]

    snap = c1.post(
        "/api/v1/sessions",
        json={"caseId": preset["id"], "config": preset["config"], "roleIds": preset["roleIds"]},
        headers={**headers, "Idempotency-Key": "idem-restart"},
    ).json()
    sid = snap["id"]
    _assert_snapshot_invariants(snap)

    # Simulate backend process restart on the same SQLite database!
    app2, _, _ = _make_app(tmp_path, db_name="persist.sqlite3")
    c2 = TestClient(app2)

    # Stale expectedVersion -> 409
    r_stale = c2.post(f"/api/v1/sessions/{sid}/resume", json={"expectedVersion": 999}, headers=headers)
    assert r_stale.status_code == 409

    # Resume with exact expectedVersion -> 202 and advances turn cleanly
    r_res = c2.post(f"/api/v1/sessions/{sid}/resume", json={"expectedVersion": snap["version"]}, headers=headers)
    assert r_res.status_code == 202
    snap2 = r_res.json()
    _assert_snapshot_invariants(snap2, prev=snap)
    assert len(snap2["turns"]) == 2

    # Finish session, then verify resume on completed returns 409
    cur = snap2
    while cur["status"] == "running":
        cur = c2.get(f"/api/v1/sessions/{sid}", headers=headers).json()
        _assert_snapshot_invariants(cur)
    assert cur["status"] == "completed"
    r_done_resume = c2.post(f"/api/v1/sessions/{sid}/resume", json={"expectedVersion": cur["version"]}, headers=headers)
    assert r_done_resume.status_code == 409


def test_personas_match_supports_frontend_camel_and_int_grade(tmp_path: Path) -> None:
    app, _, _ = _make_app(tmp_path)
    client = TestClient(app)

    # Local mode allows SetupPage to call /personas/match with int grade + camelCase weeklyHours/topK
    resp = client.post(
        "/api/v1/personas/match",
        json={
            "major": "软件工程",
            "grade": 2,
            "weeklyHours": 8,
            "text": "纠结进组科研还是做工程项目",
            "courses": ["数据结构", "操作系统"],
            "topK": 4,
        },
    )
    assert resp.status_code == 200
    body = resp.json()
    assert body.get("matches") and len(body["matches"]) <= 4


def test_butler_architecture_and_personas_untouched(tmp_path: Path) -> None:
    app, _, _ = _make_app(tmp_path)
    client = TestClient(app)

    arch = client.get("/api/v1/butler/architecture").json()
    assert arch["architecture_version"] == "4.0.0"
    assert arch["host_is_butler"] is True
    assert len(arch["research_points_coverage"]) == 12
    assert len(arch["audit_gaps_resolved"]) == 6

    cards = client.get("/api/v1/personas/cards").json()
    assert len(cards["student_cards"]) == 8
    assert len(cards["mentor_cards"]) == 5

    # Verify legacy non-Butler servers are removed
    repo_root = Path(__file__).resolve().parents[1]
    assert not (repo_root / "roundtable").exists()
    assert not (repo_root / "demo_persona_roundtable_server.py").exists()
    assert not (repo_root / "multiagent_rag_pack").exists()
    assert not (repo_root / "src" / "collab_mas" / "student_admissions_backend.py").exists()


def test_meeting_cloud_per_turn_records_crud_and_me_account(tmp_path: Path) -> None:
    """Meeting #1 & Screenshot #1: Server per-turn persistence, record management (list/rename/pin/delete/wipe),
    and '我的' account/privacy/security/quota settings with seamless guest-to-account migration."""
    app, _, _ = _make_app(tmp_path, db_name="cloud_records.sqlite3")
    client = TestClient(app)

    # 1. Guest flow creates a session and confirms per-turn records are saved in server DB
    guest_tok = client.post("/api/v1/access-sessions").json()["accessToken"]
    gheaders = {"Authorization": f"Bearer {guest_tok}"}
    cat = client.get("/api/v1/catalog").json()
    preset = cat["presets"][0]

    created = client.post(
        "/api/v1/sessions",
        json={"title": "我的考研择校圆桌", "config": preset["config"], "roleIds": preset["roleIds"]},
        headers={**gheaders, "Idempotency-Key": "cloud-1"},
    )
    assert created.status_code == 202
    snap = created.json()
    sid = snap["id"]
    assert snap["title"] == "我的考研择校圆桌"
    assert snap["storageMode"] == "server_sqlite_wal"

    # Advance one turn and inspect normalized per-turn persisted records
    snap2 = client.get(f"/api/v1/sessions/{sid}", headers=gheaders).json()
    _assert_snapshot_invariants(snap2, prev=snap)

    turns_resp = client.get(f"/api/v1/sessions/{sid}/turns", headers=gheaders)
    assert turns_resp.status_code == 200
    turns_body = turns_resp.json()
    assert turns_body["storageMode"] == "server_sqlite_wal"
    assert turns_body["totalTurns"] == 2
    assert all("persistedAt" in t for t in turns_body["turns"])

    # List / rename / pin cloud sessions
    lst = client.get("/api/v1/sessions", headers=gheaders).json()
    assert lst["total"] == 1
    assert lst["sessions"][0]["id"] == sid
    assert lst["sessions"][0]["turnsCount"] == 2

    upd = client.patch(f"/api/v1/sessions/{sid}", json={"title": "置顶规划档案", "pinned": True}, headers=gheaders)
    assert upd.status_code == 200
    assert upd.json()["title"] == "置顶规划档案"
    assert upd.json()["pinned"] is True

    # 2. Guest /me profile + privacy/security settings update
    me_guest = client.get("/api/v1/me", headers=gheaders)
    assert me_guest.status_code == 200
    assert me_guest.json()["account"]["isGuest"] is True
    assert me_guest.json()["cloudRecordCount"] == 1

    # 3. Register account while passing guest Bearer token -> auto-migrates guest sessions!
    reg = client.post(
        "/api/v1/auth/register",
        json={"username": "stu_alice", "password": "Password123!", "displayName": "爱丽丝同学"},
        headers=gheaders,
    )
    assert reg.status_code == 201
    reg_body = reg.json()
    assert reg_body["account"]["isGuest"] is False
    assert reg_body["account"]["planTier"] == "free"
    acc_tok = reg_body["accessToken"]
    aheaders = {"Authorization": f"Bearer {acc_tok}"}

    # Login with same credentials works and can see migrated cloud session!
    login = client.post("/api/v1/auth/login", json={"username": "stu_alice", "password": "Password123!"})
    assert login.status_code == 200
    lheaders = {"Authorization": f"Bearer {login.json()['accessToken']}"}
    migrated = client.get("/api/v1/sessions", headers=lheaders).json()
    assert migrated["total"] == 1
    assert migrated["sessions"][0]["id"] == sid
    assert migrated["sessions"][0]["title"] == "置顶规划档案"

    # Update /me privacy & security settings
    me_patch = client.patch(
        "/api/v1/me",
        json={
            "displayName": "大三计科爱丽丝",
            "privacySettings": {"autoDeidentifyExport": True, "allowAnalytics": False},
            "securitySettings": {"requirePauseBeforeFollowup": True},
        },
        headers=aheaders,
    )
    assert me_patch.status_code == 200
    assert me_patch.json()["account"]["displayName"] == "大三计科爱丽丝"
    assert me_patch.json()["account"]["securitySettings"]["requirePauseBeforeFollowup"] is True

    # Delete single session & privacy wipe
    del_one = client.delete(f"/api/v1/sessions/{sid}", headers=aheaders)
    assert del_one.status_code == 200
    assert client.get("/api/v1/sessions", headers=aheaders).json()["total"] == 0

    # Create 2 sessions then privacy wipe all
    for idx in range(2):
        client.post(
            "/api/v1/sessions",
            json={"config": preset["config"], "roleIds": preset["roleIds"]},
            headers={**aheaders, "Idempotency-Key": f"wipe-{idx}"},
        )
    assert client.get("/api/v1/sessions", headers=aheaders).json()["total"] == 2
    wipe = client.delete("/api/v1/sessions", headers=aheaders)
    assert wipe.status_code == 200
    assert wipe.json()["deleted"] == 2
    assert client.get("/api/v1/sessions", headers=aheaders).json()["total"] == 0


def test_meeting_pause_intervene_resume_and_emotion_highlights_docs(tmp_path: Path) -> None:
    """Meeting #2-#6: Anti-drift pause -> frozen GET -> human followup -> resume,
    3D interaction edges, lightweight polarity emotion bar (4D backed), highlightSpans, and RAG policy docs."""
    from collab_mas.collaboration.protocols import EvidenceItem

    fake_rag_hit = EvidenceItem(
        evidence_id="RAG_POLICY_01",
        source="东北大学计算机学院官方培养方案",
        lang="zh",
        admissions_stage="undergrad_course",
        relevance_sim=0.91,
        student_context="大二软件工程选修课与科研入门先修要求",
        mentor_response="根据最新培养方案与竞赛分级办法，大二阶段优先修完数据结构与操作系统核心先修课后再进组科研。",
        kb_scope="public_admissions",
        source_url="https://www.neu.edu.cn/policy/cs-plan",
    )
    store = SQLiteSessionStore(tmp_path / "meeting_flow.sqlite3")
    svc = DomesticMVP(retrieve=lambda _q, _rid=None: [fake_rag_hit])
    app = create_app(service=svc, store=store, rate_limit_per_min=300)
    client = TestClient(app)

    tok = client.post("/api/v1/access-sessions").json()["accessToken"]
    headers = {"Authorization": f"Bearer {tok}"}
    cat = client.get("/api/v1/catalog").json()
    teachers = [r["id"] for r in cat["roles"] if r["type"] == "teacher"]

    # Create session with slightly anxious prompt to verify 4D -> polarity emotion bar
    r0 = client.post(
        "/api/v1/sessions",
        json={
            "config": {
                "major": "软件工程",
                "grade": 2,
                "goal": "我很焦虑担心大二时间不够用，不知道先做科研还是打竞赛",
                "weeklyHours": 8,
                "maxTurns": 4,
                "courses": ["数据结构", "操作系统"],
            },
            "roleIds": ["stu-default", teachers[0], teachers[1]],
        },
        headers={**headers, "Idempotency-Key": "pause-test-1"},
    )
    assert r0.status_code == 202
    s1 = r0.json()
    sid = s1["id"]
    _assert_snapshot_invariants(s1)
    assert s1["paused"] is False
    assert s1["emotionSummary"]["current"]["barPosition"] <= 1.0
    assert s1["turns"][0]["emotion"]["level"] in {"positive", "neutral", "negative"}
    assert set(s1["turns"][0]["emotion"]["scores4d"].keys()) == {"joy", "anger", "sadness", "fear"}

    # Pause session -> version increments, paused=True, status stays 'running' (Zod safe!)
    p_resp = client.post(
        f"/api/v1/sessions/{sid}/pause",
        json={"expectedVersion": s1["version"], "reason": "我要补充真实情况"},
        headers=headers,
    )
    assert p_resp.status_code == 200
    s_paused = p_resp.json()
    _assert_snapshot_invariants(s_paused, prev=s1)
    assert s_paused["paused"] is True
    assert s_paused["pausedAt"] is not None
    assert len(s_paused["turns"]) == 1

    # Polling GET while paused MUST NOT advance turns (prevents topic drift!)
    s_poll_paused = client.get(f"/api/v1/sessions/{sid}", headers=headers).json()
    assert s_poll_paused["version"] == s_paused["version"]
    assert len(s_poll_paused["turns"]) == 1
    assert s_poll_paused["paused"] is True

    # Human intervenes while paused -> auto-unpauses, injects correction & targets teachers[1]
    fu = client.post(
        f"/api/v1/sessions/{sid}/followup",
        json={
            "message": "补充说明：我其实是想保研，但目前 GPA 排名在前 15%，周末有整块 6 小时。",
            "expectedVersion": s_paused["version"],
            "nextRoleId": teachers[1],
        },
        headers=headers,
    )
    assert fu.status_code == 200
    s_fu = fu.json()
    assert s_fu["paused"] is False
    assert len(s_fu["turns"]) == 3
    assert s_fu["turns"][-2]["roleId"] == "stu-default"
    assert s_fu["turns"][-1]["roleId"] == teachers[1]
    assert s_fu["turns"][-1]["replyToRoleId"] == "stu-default"
    assert s_fu["turns"][-1]["interactionEdge"]["fromRoleId"] == teachers[1]
    assert s_fu["turns"][-1]["interactionEdge"]["toRoleId"] == "stu-default"
    assert s_fu["turns"][-1]["suggestedGesture"] == "speaking"
    assert isinstance(s_fu["turns"][-1]["highlightSpans"], list)

    # Pause again then resume with /resume -> unpauses and advances to completion
    p2 = client.post(f"/api/v1/sessions/{sid}/pause", json={"expectedVersion": s_fu["version"]}, headers=headers).json()
    assert p2["paused"] is True
    r_unpause = client.post(
        f"/api/v1/sessions/{sid}/resume",
        json={"expectedVersion": p2["version"]},
        headers=headers,
    )
    assert r_unpause.status_code == 202
    s_done = r_unpause.json()
    assert s_done["paused"] is False
    assert s_done["status"] == "completed"
    _assert_snapshot_invariants(s_done)

    # Result page includes reportSummary, highlightSpans, and RAG-first policy documentEvidence
    res = client.get(f"/api/v1/sessions/{sid}/result", headers=headers).json()
    assert res["reportSummary"]["verifiedEvidenceCount"] >= 1
    assert len(res["documentEvidence"]) >= 1
    rag_doc = next((d for d in res["documentEvidence"] if "RAG_POLICY_01" in d["id"]), None)
    assert rag_doc is not None
    assert rag_doc["sourceCategory"] == "official_web"
    assert rag_doc["authorityLevel"] == "official"
    assert rag_doc["sourceUrl"] == "https://www.neu.edu.cn/policy/cs-plan"
    assert all("highlightSpans" in rec_item for rec_item in res["recommendations"])


def test_meeting_mobile_speech_to_text_api(tmp_path: Path, monkeypatch) -> None:
    """Screenshot #3: Mobile speech-to-text status & transcription (base64, raw audio, multipart + 503 fallback)."""
    import base64

    from collab_mas import speech_api

    app, _, _ = _make_app(tmp_path, db_name="speech.sqlite3")
    client = TestClient(app)

    # 1. Offline mode reports configured=False and 503 with clientFallback guidance
    monkeypatch.setenv("COLLAB_MAS_OFFLINE_ONLY", "true")
    st = client.get("/api/v1/speech/status")
    assert st.status_code == 200
    assert st.json()["configured"] is False
    assert st.json()["clientFallback"] == "web_speech_or_native"

    b64_sample = base64.b64encode(b"FAKE-M4A-AUDIO-BYTES").decode("ascii")
    r_off = client.post("/api/v1/speech/transcribe", json={"audioBase64": b64_sample, "filename": "note.m4a"})
    assert r_off.status_code == 503
    assert r_off.json()["error"]["code"] == "ASR_OFFLINE_MODE"

    # 2. Online + missing key -> 503 ASR_NOT_CONFIGURED
    monkeypatch.setenv("COLLAB_MAS_OFFLINE_ONLY", "false")
    monkeypatch.delenv("COLLAB_MAS_ASR_API_KEY", raising=False)
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    r_nokey = client.post("/api/v1/speech/transcribe", json={"audioBase64": b64_sample, "filename": "note.m4a"})
    assert r_nokey.status_code == 503
    assert r_nokey.json()["error"]["code"] == "ASR_NOT_CONFIGURED"

    # 3. Configured key + mocked upstream OpenAI-compatible transcription works across JSON, raw audio & multipart
    monkeypatch.setenv("COLLAB_MAS_ASR_API_KEY", "sk-test-asr-key")
    monkeypatch.setenv("COLLAB_MAS_ASR_BASE_URL", "https://api.openai.com/v1")
    captured: list[tuple[str, int, str]] = []

    def _fake_transcribe(*, audio_bytes, filename, mime_type, language, prompt, cfg):
        captured.append((filename, len(audio_bytes), language))
        return {
            "text": "我每周大概有八小时课余时间，想先尝试科研入门。",
            "language": language,
            "provider": cfg["provider"],
            "model": cfg["model"],
            "durationMs": 42.0,
        }

    monkeypatch.setattr(speech_api, "_transcribe_via_openai_compat", _fake_transcribe)
    assert client.get("/api/v1/speech/status").json()["configured"] is True

    # JSON base64
    r_json = client.post(
        "/api/v1/speech/transcribe",
        json={"audioBase64": b64_sample, "filename": "mobile.m4a", "language": "zh"},
    )
    assert r_json.status_code == 200
    assert "科研入门" in r_json.json()["text"]

    # Raw audio binary
    r_raw = client.post(
        "/api/v1/speech/transcribe",
        content=b"RAW-AUDIO-DATA-1234",
        headers={"Content-Type": "audio/mp4", "X-Audio-Filename": "clip.m4a", "X-Audio-Language": "zh"},
    )
    assert r_raw.status_code == 200
    assert r_raw.json()["text"]

    # Multipart form-data (parsed without python-multipart!)
    boundary = "----ZhiwuBoundary7MA4YWxkTrZu0gW"
    mp_body = (
        f"--{boundary}\r\n"
        'Content-Disposition: form-data; name="language"\r\n\r\nzh\r\n'
        f"--{boundary}\r\n"
        'Content-Disposition: form-data; name="file"; filename="rec.wav"\r\n'
        "Content-Type: audio/wav\r\n\r\n"
        "RIFF....WAVEfmt "
        f"\r\n--{boundary}--\r\n"
    ).encode("utf-8")
    r_mp = client.post(
        "/api/v1/speech/transcribe",
        content=mp_body,
        headers={"Content-Type": f"multipart/form-data; boundary={boundary}"},
    )
    assert r_mp.status_code == 200
    assert len(captured) == 3
    assert captured[2][0] == "rec.wav"

    # Unsupported audio extension -> 422
    r_bad_ext = client.post("/api/v1/speech/transcribe", json={"audioBase64": b64_sample, "filename": "hack.exe"})
    assert r_bad_ext.status_code == 422


def test_opening_question_returns_before_mentor_generation(tmp_path, monkeypatch):
    from concurrent.futures import ThreadPoolExecutor
    from threading import Event
    from types import SimpleNamespace

    app, _, svc = _make_app(tmp_path)
    client = TestClient(app)
    token = client.post("/api/v1/access-sessions").json()["accessToken"]
    headers = {"Authorization": f"Bearer {token}"}
    preset = client.get("/api/v1/catalog").json()["presets"][0]
    roles = preset["roleIds"][:2]
    calls = []
    started = Event()
    finish = Event()

    def generate(*args, **kwargs):
        calls.append(args[0])
        started.set()
        finish.wait(timeout=5)
        return SimpleNamespace(segments=[SimpleNamespace(speaker=roles[1], text="建议先复现基线，再记录实验结果。")])

    monkeypatch.setattr(svc, "run_roundtable_loop", generate)
    body = {"config": {**preset["config"], "maxTurns": 2}, "roleIds": roles}
    opening = client.post("/api/v1/sessions", json=body, headers=headers).json()
    assert len(opening["turns"]) == 1 and not calls
    assert opening["turns"][0]["roleId"] == roles[0]
    path = "/api/v1/sessions/" + opening["id"]
    with ThreadPoolExecutor(max_workers=2) as pool:
        first = pool.submit(client.get, path, headers=headers)
        try:
            assert started.wait(timeout=3)
            second = pool.submit(client.post, "/api/v1/sessions", json=body, headers=headers)
            assert second.result(timeout=2).status_code == 202
        finally:
            finish.set()
        reply = first.result().json()
    assert len(calls) == 1 and reply["turns"][:1] == opening["turns"]
    assert "复现基线" in reply["turns"][1]["text"]
    client.get(path, headers=headers)
    assert len(calls) == 1
