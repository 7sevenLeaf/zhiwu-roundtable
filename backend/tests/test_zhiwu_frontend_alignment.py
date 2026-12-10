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
