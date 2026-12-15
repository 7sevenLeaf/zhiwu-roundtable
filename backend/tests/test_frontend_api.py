import json
import time
from pathlib import Path
from types import SimpleNamespace

import pytest
from fastapi.testclient import TestClient

from collab_mas.frontend_api import InterviewRecord, InterviewService, create_app

BACKEND = Path(__file__).resolve().parents[1]


class FakeAdapter:
    """只替换模型推理，完整执行真实 API、调度、持久化与契约流程。"""

    def __init__(self, fail_first=False):
        self.personas = [
            SimpleNamespace(**item)
            for item in json.loads((BACKEND / "roundtable" / "personas.json").read_text(encoding="utf-8"))
        ]
        self.fail_first = fail_first
        self.calls = 0

    def new_session(self, anchor, teacher_ids):
        return SimpleNamespace(anchor=anchor, teacher_ids=teacher_ids, board={"open": []}, facts=[], log=[])

    def restore_session(self, record):
        return self.new_session(record.config["goal"], [r["id"] for r in record.roles if r["type"] == "teacher"])

    def accept_student(self, session, message):
        session.facts.append(message)
        session.log.append({"role": "student", "text": message})

    def student_followup(self, session, config, previous):
        return f"每周只有{config['weeklyHours']:g}小时，我应该先验证哪一个步骤？"

    def speak(self, session, persona_id, message, speaker_idx=0):
        self.calls += 1
        if self.fail_first and self.calls == 1:
            raise RuntimeError("fixture model unavailable")
        persona = next(item for item in self.personas if item.id == persona_id)
        session.board["open"] = ["请核实目标方向当年的官方要求"]
        reply = {"text": f"针对你提到的{message[-18:]}，{persona.title}建议先完成一个可验证的小步骤，再记录实际产出。"}
        evidence = [{
            "pair_id": f"KB_TEST_{persona_id}",
            "kb_scope": "public_admissions",
            "source": "官方招生政策",
            "student_context": f"{persona.title}的公开测试依据",
            "mentor_response": "先核对当年官方要求，再安排可执行行动。",
            "source_url": "https://example.com/policy",
        }]
        return reply, evidence


@pytest.fixture
def client(tmp_path):
    service = InterviewService(FakeAdapter(), tmp_path / "sessions.json")
    with TestClient(create_app(service)) as test_client:
        yield test_client


def token(client):
    response = client.post("/api/v1/access-sessions")
    assert response.status_code == 201
    return {"Authorization": f"Bearer {response.json()['accessToken']}"}


def request_body(roles=None, turns=4):
    return {
        "caseId": "preset-research-career",
        "config": {
            "major": "软件工程", "grade": 2,
            "goal": "比较科研入门和工程实践该怎么选", "weeklyHours": 8,
            "maxTurns": turns, "courses": ["数据结构"],
        },
        "roleIds": roles or ["stu-default", "T05_research", "T09_career"],
    }


def wait_for(client, session_id, headers, status="completed"):
    latest = None
    for _ in range(150):
        response = client.get(f"/api/v1/sessions/{session_id}", headers=headers)
        assert response.status_code == 200
        latest = response.json()
        if latest["status"] == status:
            return latest
        if latest["status"] == "failed" and status != "failed":
            pytest.fail(str(latest["failure"]))
        time.sleep(0.02)
    pytest.fail(f"session did not reach {status}: {latest}")


def test_catalog_access_and_complete_frontend_contract(client):
    catalog = client.get("/api/v1/catalog")
    assert catalog.status_code == 200
    assert len(catalog.json()["roles"]) == 11
    assert catalog.json()["fields"]["maxTurns"] == {"required": True, "min": 2, "max": 8}
    preflight = client.options("/api/v1/catalog", headers={
        "Origin": "http://127.0.0.1:5173", "Access-Control-Request-Method": "GET",
    })
    assert preflight.status_code == 200
    assert preflight.headers["access-control-allow-origin"] == "http://127.0.0.1:5173"
    assert client.post("/api/v1/sessions", json=request_body()).status_code == 401

    headers = token(client)
    created = client.post("/api/v1/sessions", json=request_body(), headers={
        **headers, "Idempotency-Key": "create-one",
    })
    assert created.status_code == 202
    assert "background" not in created.json()["config"]
    assert "constraints" not in created.json()["config"]
    session_id = created.json()["id"]
    replayed = client.post("/api/v1/sessions", json=request_body(), headers={
        **headers, "Idempotency-Key": "create-one",
    })
    assert replayed.status_code == 200
    assert replayed.json()["id"] == session_id
    assert replayed.headers["Idempotency-Replayed"] == "true"

    changed = request_body()
    changed["config"]["goal"] = "另一个目标"
    conflict = client.post("/api/v1/sessions", json=changed, headers={
        **headers, "Idempotency-Key": "create-one",
    })
    assert conflict.status_code == 409
    assert conflict.json()["error"]["message"]

    snapshot = wait_for(client, session_id, headers)
    assert snapshot["stage"] == "done" and snapshot["endReason"] == "turn_limit"
    assert snapshot["progress"]["remainingTurns"] == 0
    assert snapshot["progress"]["completedRounds"] == 4
    assert snapshot["progress"]["currentRound"] == 4
    assert snapshot["turns"][-1]["progressAfter"] == snapshot["progress"]
    assert [turn["seq"] for turn in snapshot["turns"]] == list(range(1, len(snapshot["turns"]) + 1))
    student_turns = [turn for turn in snapshot["turns"] if turn["roleId"] == "stu-default"]
    teacher_turns = [turn for turn in snapshot["turns"] if turn["roleId"] != "stu-default"]
    assert [turn["round"] for turn in student_turns] == [1, 2, 3, 4]
    assert student_turns[0]["text"].startswith("我是软件工程专业大二学生")
    assert {turn["roleId"] for turn in teacher_turns} == {"T05_research", "T09_career"}
    assert snapshot["turns"][-1]["roleId"] != "stu-default"
    assert snapshot["turns"][-1]["round"] == 4
    assert all(
        turn["progressAfter"]["remainingTurns"] == 4 - turn["progressAfter"]["completedRounds"]
        for turn in snapshot["turns"]
    )

    result = client.get(f"/api/v1/sessions/{session_id}/result", headers=headers)
    assert result.status_code == 200
    assert len(result.json()["recommendations"]) == len(teacher_turns)
    assert result.json()["openQuestions"] == snapshot["progress"]["openQuestions"]
    evidence_id = result.json()["evidenceIndex"][0]["id"]
    evidence = client.get(f"/api/v1/sessions/{session_id}/evidence/{evidence_id}", headers=headers)
    assert evidence.status_code == 200
    assert evidence.json()["sourceUrl"] == "https://example.com/policy"

    exported = client.get(f"/api/v1/sessions/{session_id}/export", headers=headers)
    assert exported.status_code == 200
    assert exported.json()["source"]["mode"] == "live"
    assert exported.json()["session"]["id"] == session_id
    assert len(exported.json()["turns"]) == len(snapshot["turns"])
    assert exported.json()["result"] == result.json()

    other = token(client)
    assert client.get(f"/api/v1/sessions/{session_id}", headers=other).status_code == 404


def test_failed_turn_can_resume_without_duplicating_confirmed_turns(tmp_path):
    service = InterviewService(FakeAdapter(fail_first=True), tmp_path / "sessions.json")
    with TestClient(create_app(service)) as client:
        headers = token(client)
        created = client.post("/api/v1/sessions", json=request_body(turns=2), headers={
            **headers, "Idempotency-Key": "resume-one",
        })
        session_id = created.json()["id"]
        failed = wait_for(client, session_id, headers, "failed")
        assert failed["failure"]["retryable"] is True
        assert len(failed["turns"]) == 1

        resumed = client.post(f"/api/v1/sessions/{session_id}/resume",
                              json={"expectedVersion": failed["version"]}, headers=headers)
        assert resumed.status_code == 202
        completed = wait_for(client, session_id, headers)
        assert completed["progress"]["completedRounds"] == 2
        assert completed["progress"]["remainingTurns"] == 0
        assert [turn["id"] for turn in completed["turns"]] == [
            f"turn-{i}" for i in range(1, len(completed["turns"]) + 1)
        ]
        assert completed["turns"][0]["text"] == failed["turns"][0]["text"]
        assert [t["round"] for t in completed["turns"] if t["roleId"] == "stu-default"] == [1, 2]


def test_completed_session_survives_service_restart(tmp_path):
    path = tmp_path / "sessions.json"
    with TestClient(create_app(InterviewService(FakeAdapter(), path))) as client:
        response = client.post("/api/v1/access-sessions")
        raw_token = response.json()["accessToken"]
        headers = {"Authorization": f"Bearer {raw_token}"}
        created = client.post("/api/v1/sessions", json=request_body(turns=2), headers={
            **headers, "Idempotency-Key": "persist-one",
        })
        session_id = created.json()["id"]
        wait_for(client, session_id, headers)

    with TestClient(create_app(InterviewService(FakeAdapter(), path))) as restarted:
        snapshot = restarted.get(f"/api/v1/sessions/{session_id}", headers=headers)
        assert snapshot.status_code == 200
        assert snapshot.json()["status"] == "completed"
        assert snapshot.json()["progress"]["completedRounds"] == 2
        assert len(snapshot.json()["turns"]) >= 4
        assert restarted.get(f"/api/v1/sessions/{session_id}/result", headers=headers).status_code == 200


def test_one_student_and_one_teacher_are_supported(client):
    headers = token(client)
    created = client.post("/api/v1/sessions", json=request_body(
        roles=["stu-default", "T05_research"], turns=2,
    ), headers={**headers, "Idempotency-Key": "two-roles"})
    assert created.status_code == 202
    snapshot = wait_for(client, created.json()["id"], headers)
    assert len(snapshot["roles"]) == 2
    assert snapshot["progress"]["completedRounds"] == 2
    assert len(snapshot["turns"]) == 4
    assert [t["roleId"] for t in snapshot["turns"]] == ["stu-default", "T05_research", "stu-default", "T05_research"]
    assert [t["round"] for t in snapshot["turns"]] == [1, 1, 2, 2]


def test_legacy_null_optional_fields_are_omitted_from_snapshots():
    record = InterviewRecord(
        id="legacy-live", access_id="access", case_id=None,
        config={**request_body(turns=2)["config"], "background": None, "constraints": None},
        roles=[], progress={"currentTopic": None, "coveredTopics": [], "openQuestions": [], "remainingTurns": 2},
    )
    config = record.snapshot()["config"]
    assert "background" not in config
    assert "constraints" not in config
    assert config["courses"] == ["数据结构"]
