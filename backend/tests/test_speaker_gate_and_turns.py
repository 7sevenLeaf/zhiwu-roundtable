"""Regression guard tests for explicit per-teacher Speaker Gate & multi-teacher wave scheduling.

Prevents regression of the '4 turns + 5 teachers -> only 1-2 teachers speak / irrelevant teacher forced'
bug across all 4 orchestrator topologies (`supervisor`, `selector`, `parallel_fanout`, `swarm`) and
legacy fallback mode.
"""
from __future__ import annotations

import json
import sys
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest
from fastapi.testclient import TestClient

BACKEND = Path(__file__).resolve().parents[1]
if str(BACKEND) not in sys.path:
    sys.path.insert(0, str(BACKEND))

from collab_mas.frontend_api import InterviewService, RoundtableAdapter, create_app  # noqa: E402
from collab_mas.models.openai_compat import OpenAICompatProvider  # noqa: E402
from roundtable.engine import RoundtableEngine  # noqa: E402


class _GateFakeAdapter:
    """Fast deterministic adapter with full personas.json metadata."""

    def __init__(self) -> None:
        self.personas = [
            SimpleNamespace(**item)
            for item in json.loads((BACKEND / "roundtable" / "personas.json").read_text(encoding="utf-8"))
        ]

    def new_session(self, anchor: str, teacher_ids: list[str]) -> SimpleNamespace:
        return SimpleNamespace(
            anchor=anchor,
            teacher_ids=teacher_ids,
            board={"consensus": [], "disagreement": [], "open": ["待核实具体方案"]},
            facts=[],
            memories=[],
            log=[],
            turn=0,
        )

    def restore_session(self, record: Any) -> SimpleNamespace:
        return self.new_session(record.config["goal"], [r["id"] for r in record.roles if r["type"] == "teacher"])

    def accept_student(self, session: SimpleNamespace, message: str) -> None:
        session.facts.append(message)
        session.log.append({"role": "student", "text": message})
        session.turn += 1

    def student_followup(self, session: SimpleNamespace, config: dict[str, Any], previous: str) -> str:
        return "结合各位老师刚才的建议，我还想进一步确认套磁联系导师的时间节点？"

    def speak(self, session: SimpleNamespace, persona_id: str, message: str, speaker_idx: int = 0):
        persona = next(item for item in self.personas if item.id == persona_id)
        return (
            {
                "persona_id": persona_id,
                "name": persona.name,
                "text": f"从{persona.title}角度看，针对你当前问题建议先做一个两周可验证动作。",
                "weight": 0.9,
            },
            [],
        )


class _SchemaGateMockServer:
    """Loopback OpenAI-compatible server that answers `roundtable_speaker_gate` JSON schema calls."""

    def __init__(self, gate_decisions_by_wave: list[list[dict[str, Any]]]) -> None:
        self.gate_decisions_by_wave = gate_decisions_by_wave
        self.gate_calls = 0
        self._lock = threading.Lock()
        self._server = ThreadingHTTPServer(("127.0.0.1", 0), self._make_handler())
        self.base_url = f"http://127.0.0.1:{self._server.server_address[1]}/v1"
        self._thread = threading.Thread(target=self._server.serve_forever, daemon=True)

    def _make_handler(self):
        parent = self

        class Handler(BaseHTTPRequestHandler):
            def log_message(self, format, *args):  # noqa: A002
                return

            def do_GET(self) -> None:
                payload = {"status": "ok"} if self.path == "/health" else {"object": "list", "data": []}
                raw = json.dumps(payload).encode("utf-8")
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(raw)))
                self.end_headers()
                self.wfile.write(raw)

            def do_POST(self) -> None:
                length = int(self.headers.get("Content-Length", "0"))
                body = json.loads(self.rfile.read(length).decode("utf-8"))
                rf = body.get("response_format") or {}
                schema_name = (rf.get("json_schema") or {}).get("name", "")
                if schema_name == "roundtable_speaker_gate":
                    with parent._lock:
                        idx = min(parent.gate_calls, len(parent.gate_decisions_by_wave) - 1)
                        parent.gate_calls += 1
                    content = json.dumps({"decisions": parent.gate_decisions_by_wave[idx]}, ensure_ascii=False)
                else:
                    sys_msg = next((m["content"] for m in body.get("messages", []) if m.get("role") == "system"), "")
                    if "圆桌中的学生" in sys_msg:
                        content = "那我是不是应该同时提前联系导师聊聊暑期科研？"
                    else:
                        content = "建议先把你的核心课程项目指标实测出来，再对照目标岗位或课题组要求补齐短板。"
                resp = {
                    "id": "chatcmpl-gate",
                    "object": "chat.completion",
                    "model": "qwen-local-server",
                    "choices": [{"index": 0, "message": {"role": "assistant", "content": content}, "finish_reason": "stop"}],
                    "usage": {"prompt_tokens": 50, "completion_tokens": 30, "total_tokens": 80},
                }
                raw = json.dumps(resp, ensure_ascii=False).encode("utf-8")
                self.send_response(200)
                self.send_header("Content-Type", "application/json; charset=utf-8")
                self.send_header("Content-Length", str(len(raw)))
                self.end_headers()
                self.wfile.write(raw)

        return Handler

    def __enter__(self) -> "_SchemaGateMockServer":
        self._thread.start()
        return self

    def __exit__(self, *_exc: Any) -> None:
        self._server.shutdown()
        self._server.server_close()


def _wait_completed(client: TestClient, session_id: str, headers: dict[str, str]) -> dict[str, Any]:
    for _ in range(300):
        resp = client.get(f"/api/v1/sessions/{session_id}", headers=headers)
        assert resp.status_code == 200
        snap = resp.json()
        if snap["status"] == "completed":
            return snap
        if snap["status"] == "failed":
            pytest.fail(f"Session failed: {snap['failure']}")
        time.sleep(0.02)
    pytest.fail("Timed out waiting for session completion")


FIVE_TEACHERS = [
    "stu-default",
    "T02_recommendation",
    "T05_research",
    "T07_advisor",
    "T08_phd",
    "T09_career",
]


@pytest.mark.parametrize("topology", ["supervisor", "selector", "parallel_fanout", "swarm"])
def test_four_turns_five_teachers_lets_three_relevant_teachers_speak(tmp_path, monkeypatch, topology):
    """With 4 turns & 5 teachers on a multi-angle question, 3 distinct teachers speak (not 1-2!)."""
    monkeypatch.setenv("ZHIWU_ORCHESTRATOR_ENABLED", "true")
    monkeypatch.setenv("ZHIWU_ORCHESTRATOR_TOPOLOGY", topology)

    svc = InterviewService(_GateFakeAdapter(), server_db_path=tmp_path / f"t4_{topology}.sqlite3")
    with TestClient(create_app(svc)) as client:
        tok = client.post("/api/v1/access-sessions").json()["accessToken"]
        headers = {"Authorization": f"Bearer {tok}"}
        created = client.post(
            "/api/v1/sessions",
            headers={**headers, "Idempotency-Key": f"t4-{topology}"},
            json={
                "config": {
                    "major": "软件工程",
                    "grade": 2,
                    "goal": "同时比较保研、科研项目、联系导师、读博和实习就业怎么规划",
                    "weeklyHours": 8,
                    "maxTurns": 4,
                },
                "roleIds": FIVE_TEACHERS,
            },
        )
        assert created.status_code == 202
        snap = _wait_completed(client, created.json()["id"], headers)
        assert len(snap["turns"]) == 4
        assert snap["turns"][0]["roleId"] == "stu-default"
        teacher_turns = [t for t in snap["turns"] if t["roleId"] != "stu-default"]
        assert len(teacher_turns) == 3, f"{topology} expected 3 teachers in 4 turns, got {[t['roleId'] for t in snap['turns']]}"
        assert len({t["roleId"] for t in teacher_turns}) == 3

        trace = client.get(f"/api/v1/sessions/{snap['id']}/orchestrator", headers=headers).json()
        assert len(trace["speakerGateLog"]) >= 1
        gate = trace["speakerGateLog"][0]
        assert len(gate["decisions"]) == 5
        assert {d["roleId"] for d in gate["decisions"]} == set(FIVE_TEACHERS[1:])


def test_six_turns_five_teachers_lets_all_five_speak(tmp_path, monkeypatch):
    """With 6 turns & 5 relevant teachers, all 5 distinct teachers speak in Wave 1."""
    monkeypatch.setenv("ZHIWU_ORCHESTRATOR_ENABLED", "true")
    monkeypatch.setenv("ZHIWU_ORCHESTRATOR_TOPOLOGY", "supervisor")

    svc = InterviewService(_GateFakeAdapter(), server_db_path=tmp_path / "t6_all5.sqlite3")
    with TestClient(create_app(svc)) as client:
        tok = client.post("/api/v1/access-sessions").json()["accessToken"]
        headers = {"Authorization": f"Bearer {tok}"}
        created = client.post(
            "/api/v1/sessions",
            headers={**headers, "Idempotency-Key": "t6-all5"},
            json={
                "config": {
                    "major": "计算机科学与技术",
                    "grade": 3,
                    "goal": "保研、科研论文、联系导师套磁、读博以及实习就业五个方向怎么权衡",
                    "weeklyHours": 10,
                    "maxTurns": 6,
                },
                "roleIds": FIVE_TEACHERS,
            },
        )
        assert created.status_code == 202
        snap = _wait_completed(client, created.json()["id"], headers)
        assert len(snap["turns"]) == 6
        teacher_ids = [t["roleId"] for t in snap["turns"] if t["roleId"] != "stu-default"]
        assert len(teacher_ids) == 5
        assert set(teacher_ids) == set(FIVE_TEACHERS[1:])


def test_llm_speaker_gate_skips_irrelevant_teachers_and_re_evaluates_on_followup(tmp_path, monkeypatch):
    """LLM Speaker Gate explicitly skips off-topic teachers (e.g. T08_phd) and re-runs on student follow-up."""
    wave1 = [
        {"role_id": "T05_research", "should_speak": True, "priority": 1, "reason": "直接涉及课程项目量化与科研经历"},
        {"role_id": "T09_career", "should_speak": True, "priority": 2, "reason": "直接涉及全栈工程简历与实习价值"},
        {"role_id": "T02_recommendation", "should_speak": False, "priority": 3, "reason": "学生未提问保研资格，暂不发言"},
        {"role_id": "T07_advisor", "should_speak": False, "priority": 4, "reason": "尚未提及套磁联系导师，暂不发言"},
        {"role_id": "T08_phd", "should_speak": False, "priority": 5, "reason": "大二工程问题未涉及读博，暂不发言"},
    ]
    wave2 = [
        {"role_id": "T07_advisor", "should_speak": True, "priority": 1, "reason": "学生追问联系导师时机，需要发言"},
        {"role_id": "T05_research", "should_speak": False, "priority": 2, "reason": "科研项目量化已在首轮说明"},
        {"role_id": "T09_career", "should_speak": False, "priority": 3, "reason": "追问转向联系导师，就业暂不发言"},
        {"role_id": "T02_recommendation", "should_speak": False, "priority": 4, "reason": "未涉及保研政策"},
        {"role_id": "T08_phd", "should_speak": False, "priority": 5, "reason": "未涉及读博"},
    ]

    with _SchemaGateMockServer([wave1, wave2]) as srv:
        monkeypatch.setenv("ZHIWU_LOCAL_QWEN_BASE_URL", srv.base_url)
        monkeypatch.setenv("ZHIWU_ORCHESTRATOR_ENABLED", "true")
        monkeypatch.setenv("ZHIWU_ORCHESTRATOR_TOPOLOGY", "supervisor")

        provider = OpenAICompatProvider(
            name="qwen_local_server",
            model_id="qwen-local-server",
            family="qwen4_local",
            base_url=srv.base_url,
            local_server=True,
            supports_json_schema=True,
        )
        engine = RoundtableEngine(llm_provider=provider)
        svc = InterviewService(RoundtableAdapter(engine), server_db_path=tmp_path / "llm_gate.sqlite3")

        with TestClient(create_app(svc)) as client:
            tok = client.post("/api/v1/access-sessions").json()["accessToken"]
            headers = {"Authorization": f"Bearer {tok}"}
            created = client.post(
                "/api/v1/sessions",
                headers={**headers, "Idempotency-Key": "llm-gate-1"},
                json={
                    "config": {
                        "major": "软件工程",
                        "grade": 2,
                        "goal": "我有小型全栈课程项目，每周8小时该聚焦工程实习还是科研项目？",
                        "weeklyHours": 8,
                        "maxTurns": 5,  # Turn1 stu -> Turn2 T05 -> Turn3 T09 -> Turn4 stu followup -> Turn5 T07!
                    },
                    "roleIds": FIVE_TEACHERS,
                },
            )
            assert created.status_code == 202
            snap = _wait_completed(client, created.json()["id"], headers)
            role_seq = [t["roleId"] for t in snap["turns"]]
            assert role_seq == ["stu-default", "T05_research", "T09_career", "stu-default", "T07_advisor"]
            assert "T08_phd" not in role_seq
            assert "本轮评估暂不发言" in snap["turns"][1]["decision"]["reason"]

            trace = client.get(f"/api/v1/sessions/{snap['id']}/orchestrator", headers=headers).json()
            assert len(trace["speakerGateLog"]) == 2
            assert trace["speakerGateLog"][0]["source"] == "llm_gate"
            assert set(trace["speakerGateLog"][0]["speakers"]) == {"T05_research", "T09_career"}
            assert "T08_phd" in trace["speakerGateLog"][0]["skippedRoleIds"]
            assert trace["speakerGateLog"][1]["speakers"] == ["T07_advisor"]


def test_speaker_gate_zero_speaker_guardrail_always_keeps_top_teacher(tmp_path, monkeypatch):
    """If the LLM gate declines every seated teacher, the guardrail promotes the top-1 teacher."""
    all_false = [
        {"role_id": rid, "should_speak": False, "priority": idx, "reason": "暂不发言"}
        for idx, rid in enumerate(FIVE_TEACHERS[1:], start=1)
    ]
    with _SchemaGateMockServer([all_false]) as srv:
        monkeypatch.setenv("ZHIWU_LOCAL_QWEN_BASE_URL", srv.base_url)
        monkeypatch.setenv("ZHIWU_ORCHESTRATOR_ENABLED", "true")
        monkeypatch.setenv("ZHIWU_ORCHESTRATOR_TOPOLOGY", "supervisor")

        provider = OpenAICompatProvider(
            name="qwen_local_server",
            model_id="qwen-local-server",
            family="qwen4_local",
            base_url=srv.base_url,
            local_server=True,
            supports_json_schema=True,
        )
        svc = InterviewService(RoundtableAdapter(RoundtableEngine(llm_provider=provider)), server_db_path=tmp_path / "guard.sqlite3")
        with TestClient(create_app(svc)) as client:
            tok = client.post("/api/v1/access-sessions").json()["accessToken"]
            headers = {"Authorization": f"Bearer {tok}"}
            created = client.post(
                "/api/v1/sessions",
                headers={**headers, "Idempotency-Key": "zero-guard-1"},
                json={
                    "config": {
                        "major": "软件工程",
                        "grade": 2,
                        "goal": "每周8小时怎么安排学习计划",
                        "weeklyHours": 8,
                        "maxTurns": 2,
                    },
                    "roleIds": FIVE_TEACHERS,
                },
            )
            assert created.status_code == 202
            snap = _wait_completed(client, created.json()["id"], headers)
            assert len(snap["turns"]) == 2
            assert snap["turns"][1]["roleId"] in FIVE_TEACHERS[1:]
            trace = client.get(f"/api/v1/sessions/{snap['id']}/orchestrator", headers=headers).json()
            assert len(trace["speakerGateLog"][0]["speakers"]) == 1


def test_legacy_mode_with_five_teachers_lets_three_teachers_speak_in_four_turns(tmp_path, monkeypatch):
    monkeypatch.setenv("ZHIWU_ORCHESTRATOR_ENABLED", "false")
    svc = InterviewService(_GateFakeAdapter(), server_db_path=tmp_path / "legacy5.sqlite3")
    with TestClient(create_app(svc)) as client:
        tok = client.post("/api/v1/access-sessions").json()["accessToken"]
        headers = {"Authorization": f"Bearer {tok}"}
        created = client.post(
            "/api/v1/sessions",
            headers={**headers, "Idempotency-Key": "legacy-5t"},
            json={
                "config": {
                    "major": "软件工程",
                    "grade": 2,
                    "goal": "比较保研科研与实习就业",
                    "weeklyHours": 8,
                    "maxTurns": 4,
                },
                "roleIds": FIVE_TEACHERS,
            },
        )
        assert created.status_code == 202
        snap = _wait_completed(client, created.json()["id"], headers)
        teacher_turns = [t for t in snap["turns"] if t["roleId"] != "stu-default"]
        assert len(teacher_turns) == 3
        assert len({t["roleId"] for t in teacher_turns}) == 3


def test_lazy_engine_llm_initializes_speaker_gate_on_first_server_session(tmp_path, monkeypatch):
    """Even when engine._llm starts as None (cold server boot), server mode initializes llm_gate on Wave 1."""
    wave1 = [
        {"role_id": "T05_research", "should_speak": True, "priority": 1, "reason": "科研项目相关"},
        {"role_id": "T09_career", "should_speak": True, "priority": 2, "reason": "实习就业相关"},
        {"role_id": "T02_recommendation", "should_speak": False, "priority": 3, "reason": "暂不发言"},
        {"role_id": "T07_advisor", "should_speak": False, "priority": 4, "reason": "暂不发言"},
        {"role_id": "T08_phd", "should_speak": False, "priority": 5, "reason": "暂不发言"},
    ]
    with _SchemaGateMockServer([wave1]) as srv:
        monkeypatch.setenv("ZHIWU_LOCAL_QWEN_BASE_URL", srv.base_url)
        monkeypatch.setenv("ZHIWU_LOCAL_QWEN_MODEL", "qwen-local-server")
        monkeypatch.setenv("ZHIWU_ORCHESTRATOR_ENABLED", "true")
        monkeypatch.setenv("ZHIWU_ORCHESTRATOR_TOPOLOGY", "supervisor")

        engine = RoundtableEngine(llm_provider=None)
        assert engine._llm is None
        svc = InterviewService(RoundtableAdapter(engine), server_db_path=tmp_path / "cold_boot.sqlite3")
        with TestClient(create_app(svc)) as client:
            tok = client.post("/api/v1/access-sessions").json()["accessToken"]
            headers = {"Authorization": f"Bearer {tok}"}
            created = client.post(
                "/api/v1/sessions",
                headers={**headers, "Idempotency-Key": "cold-boot-1"},
                json={
                    "config": {
                        "major": "软件工程",
                        "grade": 2,
                        "goal": "聚焦科研项目还是工程实习？",
                        "weeklyHours": 8,
                        "maxTurns": 3,
                    },
                    "roleIds": FIVE_TEACHERS,
                },
            )
            assert created.status_code == 202
            snap = _wait_completed(client, created.json()["id"], headers)
            assert [t["roleId"] for t in snap["turns"]] == ["stu-default", "T05_research", "T09_career"]
            trace = client.get(f"/api/v1/sessions/{snap['id']}/orchestrator", headers=headers).json()
            assert trace["speakerGateLog"][0]["source"] == "llm_gate"

