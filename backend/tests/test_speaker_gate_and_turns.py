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
def test_four_turns_five_teachers_lets_all_relevant_teachers_speak_per_round(tmp_path, monkeypatch, topology):
    """With 4 rounds & 5 teachers on a multi-angle question, Round 1 lets ALL 5 seated teachers speak clockwise."""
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
        assert snap["progress"]["completedRounds"] == 4
        assert snap["progress"]["remainingTurns"] == 0
        assert snap["turns"][0]["roleId"] == "stu-default"
        round1_teachers = [t["roleId"] for t in snap["turns"] if t["round"] == 1 and t["roleId"] != "stu-default"]
        assert round1_teachers == FIVE_TEACHERS[1:], f"{topology} expected clockwise 5 teachers in Round 1, got {round1_teachers}"

        trace = client.get(f"/api/v1/sessions/{snap['id']}/orchestrator", headers=headers).json()
        assert len(trace["speakerGateLog"]) >= 4
        gate = trace["speakerGateLog"][0]
        assert gate["round"] == 1
        assert gate["passIndex"] == 1
        assert gate["isSupplement"] is False
        assert len(gate["decisions"]) == 5
        assert {d["roleId"] for d in gate["decisions"]} == set(FIVE_TEACHERS[1:])


def test_six_turns_five_teachers_lets_all_five_speak(tmp_path, monkeypatch):
    """With 6 rounds & 5 relevant teachers, all 6 rounds complete and all 5 distinct teachers speak in Round 1."""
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
        assert snap["progress"]["completedRounds"] == 6
        assert snap["progress"]["remainingTurns"] == 0
        round1_ids = [t["roleId"] for t in snap["turns"] if t["round"] == 1 and t["roleId"] != "stu-default"]
        assert round1_ids == FIVE_TEACHERS[1:]
        assert snap["turns"][-1]["round"] == 6
        assert snap["turns"][-1]["roleId"] != "stu-default"


def test_llm_speaker_gate_skips_irrelevant_teachers_and_re_evaluates_on_followup(tmp_path, monkeypatch):
    """LLM Speaker Gate explicitly skips off-topic teachers (e.g. T08_phd) and re-runs on Round 2 follow-up."""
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
                        "maxTurns": 2,  # Round 1: stu -> T05 -> T09; Round 2: stu -> T07!
                    },
                    "roleIds": FIVE_TEACHERS,
                },
            )
            assert created.status_code == 202
            snap = _wait_completed(client, created.json()["id"], headers)
            role_seq = [t["roleId"] for t in snap["turns"]]
            assert role_seq == ["stu-default", "T05_research", "T09_career", "stu-default", "T07_advisor"]
            assert [t["round"] for t in snap["turns"]] == [1, 1, 1, 2, 2]
            assert snap["progress"]["completedRounds"] == 2
            assert "T08_phd" not in role_seq
            assert "本轮评估暂不发言" in snap["turns"][1]["decision"]["reason"]

            trace = client.get(f"/api/v1/sessions/{snap['id']}/orchestrator", headers=headers).json()
            assert len(trace["speakerGateLog"]) == 2
            assert trace["speakerGateLog"][0]["source"] == "llm_gate"
            assert trace["speakerGateLog"][0]["speakers"] == ["T05_research", "T09_career"]
            assert "T08_phd" in trace["speakerGateLog"][0]["skippedRoleIds"]
            assert trace["speakerGateLog"][1]["speakers"] == ["T07_advisor"]


def test_speaker_gate_zero_speaker_guardrail_always_keeps_top_teacher(tmp_path, monkeypatch):
    """If the LLM gate declines every seated teacher, the guardrail promotes the top-1 teacher each round."""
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
            assert snap["progress"]["completedRounds"] == 2
            assert len(snap["turns"]) == 4  # 2 rounds × (1 student + 1 guardrail teacher)
            assert snap["turns"][1]["roleId"] in FIVE_TEACHERS[1:]
            assert snap["turns"][3]["roleId"] in FIVE_TEACHERS[1:]
            trace = client.get(f"/api/v1/sessions/{snap['id']}/orchestrator", headers=headers).json()
            assert len(trace["speakerGateLog"][0]["speakers"]) == 1


def test_legacy_mode_with_five_teachers_runs_all_rounds_clockwise(tmp_path, monkeypatch):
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
                    "goal": "同时比较保研、科研项目、联系导师、读博和实习就业",
                    "weeklyHours": 8,
                    "maxTurns": 4,
                },
                "roleIds": FIVE_TEACHERS,
            },
        )
        assert created.status_code == 202
        snap = _wait_completed(client, created.json()["id"], headers)
        assert snap["progress"]["completedRounds"] == 4
        assert snap["progress"]["remainingTurns"] == 0
        round1_teachers = [t["roleId"] for t in snap["turns"] if t["round"] == 1 and t["roleId"] != "stu-default"]
        assert round1_teachers == FIVE_TEACHERS[1:]


def test_lazy_engine_llm_initializes_speaker_gate_on_first_server_session(tmp_path, monkeypatch):
    """Even when engine._llm starts as None (cold server boot), server mode initializes llm_gate on Round 1."""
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
                        "maxTurns": 2,
                    },
                    "roleIds": FIVE_TEACHERS,
                },
            )
            assert created.status_code == 202
            snap = _wait_completed(client, created.json()["id"], headers)
            assert snap["progress"]["completedRounds"] == 2
            round1_roles = [t["roleId"] for t in snap["turns"] if t["round"] == 1]
            assert round1_roles == ["stu-default", "T05_research", "T09_career"]
            trace = client.get(f"/api/v1/sessions/{snap['id']}/orchestrator", headers=headers).json()
            assert trace["speakerGateLog"][0]["source"] == "llm_gate"


# ---------------------------------------------------------------------------
# Poker-Round Semantics & Live Mid-Round Student Supplement Guard Tests
# ---------------------------------------------------------------------------


class _GatedSupplementAdapter(_GateFakeAdapter):
    """Deterministic adapter that pauses on specified teacher speak calls so the test can POST /supplement."""

    def __init__(self, *, trigger_calls: dict[int, tuple[threading.Event, threading.Event]]) -> None:
        super().__init__()
        self.trigger_calls = trigger_calls
        self._call_lock = threading.Lock()
        self.speak_calls: list[tuple[int, str, str]] = []
        self.followup_prev_args: list[str] = []

    def student_followup(self, session: SimpleNamespace, config: dict[str, Any], previous: str) -> str:
        self.followup_prev_args.append(previous)
        return "结合各位老师上一轮关于保研、科研、联系导师、读博和实习就业的建议，我还想深入确认下一步动作？"

    def speak(self, session: SimpleNamespace, persona_id: str, message: str, speaker_idx: int = 0):
        with self._call_lock:
            call_num = len(self.speak_calls) + 1
            self.speak_calls.append((call_num, persona_id, message))
        if call_num in self.trigger_calls:
            entered_ev, release_ev = self.trigger_calls[call_num]
            entered_ev.set()
            assert release_ev.wait(timeout=8.0), f"Timed out waiting to release speak call #{call_num}"
        return super().speak(session, persona_id, message, speaker_idx=speaker_idx)


@pytest.mark.parametrize("mode", ["supervisor", "selector", "parallel_fanout", "swarm", "legacy"])
def test_five_rounds_five_teachers_completes_all_five_full_rounds(tmp_path, monkeypatch, mode):
    """maxTurns=5 with 5 teachers MUST finish all 5 complete rounds including Round 5's teachers."""
    if mode == "legacy":
        monkeypatch.setenv("ZHIWU_ORCHESTRATOR_ENABLED", "false")
    else:
        monkeypatch.setenv("ZHIWU_ORCHESTRATOR_ENABLED", "true")
        monkeypatch.setenv("ZHIWU_ORCHESTRATOR_TOPOLOGY", mode)

    adapter = _GatedSupplementAdapter(trigger_calls={})
    svc = InterviewService(adapter, server_db_path=tmp_path / f"five_rounds_{mode}.sqlite3")
    with TestClient(create_app(svc)) as client:
        tok = client.post("/api/v1/access-sessions").json()["accessToken"]
        headers = {"Authorization": f"Bearer {tok}"}
        created = client.post(
            "/api/v1/sessions",
            headers={**headers, "Idempotency-Key": f"r5-{mode}"},
            json={
                "config": {
                    "major": "计算机科学与技术",
                    "grade": 3,
                    "goal": "保研、科研论文、联系导师、读博和实习就业五个方向如何制定完整规划",
                    "weeklyHours": 12,
                    "maxTurns": 5,
                },
                "roleIds": FIVE_TEACHERS,
            },
        )
        assert created.status_code == 202
        snap = _wait_completed(client, created.json()["id"], headers)

        assert snap["endReason"] == "turn_limit"
        assert snap["progress"]["completedRounds"] == 5
        assert snap["progress"]["currentRound"] == 5
        assert snap["progress"]["remainingTurns"] == 0
        assert snap["turns"][-1]["progressAfter"] == snap["progress"]

        # 5 distinct main student questions (Rounds 1..5), and Round 5 MUST still have teacher replies!
        main_student_turns = [
            t for t in snap["turns"] if t["roleId"] == "stu-default" and not t.get("isSupplement")
        ]
        assert [t["round"] for t in main_student_turns] == [1, 2, 3, 4, 5]

        # Every round 1..5 has all 5 seated teachers speaking in exact clockwise order!
        for r in range(1, 6):
            r_teachers = [t["roleId"] for t in snap["turns"] if t["round"] == r and t["roleId"] != "stu-default"]
            assert r_teachers == FIVE_TEACHERS[1:], f"{mode} Round {r} order mismatch: {r_teachers}"

        # Total messages = 5 rounds × (1 student + 5 teachers) = 30, well beyond maxTurns=5!
        assert len(snap["turns"]) == 30
        assert snap["turns"][-1]["roleId"] == "T09_career"
        assert snap["turns"][-1]["round"] == 5
        # Student follow-ups receive multi-teacher previous-round summaries (all 5 teachers!).
        assert len(adapter.followup_prev_args) == 4
        assert "T02" in adapter.followup_prev_args[0] or "保研" in adapter.followup_prev_args[0]
        assert "就业" in adapter.followup_prev_args[0]


@pytest.mark.parametrize("mode", ["supervisor", "selector", "parallel_fanout", "swarm", "legacy"])
def test_mid_round_student_supplement_keeps_round_preserves_history_and_restarts_from_teacher1(
    tmp_path, monkeypatch, mode
):
    """Mid-Round 1 supplement keeps round=1, preserves prior turns verbatim, and restarts from Teacher #1."""
    if mode == "legacy":
        monkeypatch.setenv("ZHIWU_ORCHESTRATOR_ENABLED", "false")
    else:
        monkeypatch.setenv("ZHIWU_ORCHESTRATOR_ENABLED", "true")
        monkeypatch.setenv("ZHIWU_ORCHESTRATOR_TOPOLOGY", mode)

    entered = threading.Event()
    release = threading.Event()
    adapter = _GatedSupplementAdapter(trigger_calls={1: (entered, release)})
    three_teachers = ["stu-default", "T02_recommendation", "T05_research", "T09_career"]

    svc = InterviewService(adapter, server_db_path=tmp_path / f"sup_{mode}.sqlite3")
    with TestClient(create_app(svc)) as client:
        tok = client.post("/api/v1/access-sessions").json()["accessToken"]
        headers = {"Authorization": f"Bearer {tok}"}
        created = client.post(
            "/api/v1/sessions",
            headers={**headers, "Idempotency-Key": f"sup-{mode}"},
            json={
                "config": {
                    "major": "软件工程",
                    "grade": 2,
                    "goal": "比较保研、科研和实习就业路线",
                    "weeklyHours": 10,
                    "maxTurns": 2,
                },
                "roleIds": three_teachers,
            },
        )
        assert created.status_code == 202
        sid = created.json()["id"]

        # Wait until Teacher #1 is actively speaking in Round 1 Pass 1, then POST mid-round supplement!
        assert entered.wait(timeout=8.0), f"{mode}: Teacher #1 never entered speak()"
        pre_snap = client.get(f"/api/v1/sessions/{sid}", headers=headers).json()
        pre_turn1_text = pre_snap["turns"][0]["text"]

        sup_text = "补充说明：我目前GPA 3.9，已有科研经历，也想知道保研与实习就业如何兼顾。"
        sup_resp = client.post(
            f"/api/v1/sessions/{sid}/supplement",
            json={"text": sup_text},
            headers=headers,
        )
        assert sup_resp.status_code == 202
        assert sup_resp.json() == {
            "accepted": True,
            "sessionId": sid,
            "round": 1,
            "pendingSupplements": 1,
        }
        release.set()

        snap = _wait_completed(client, sid, headers)
        assert snap["progress"]["completedRounds"] == 2
        assert snap["progress"]["remainingTurns"] == 0
        assert snap["turns"][-1]["progressAfter"] == snap["progress"]

        # Prior turns remain 100% untouched verbatim.
        assert snap["turns"][0]["text"] == pre_turn1_text
        assert snap["turns"][0]["round"] == 1
        assert snap["turns"][0]["isSupplement"] is False

        # Exactly 1 supplement turn, strictly in Round 1, without incrementing completedRounds!
        sup_turns = [t for t in snap["turns"] if t.get("isSupplement")]
        assert len(sup_turns) == 1
        sup_turn = sup_turns[0]
        assert sup_turn["roleId"] == "stu-default"
        assert sup_turn["round"] == 1
        assert sup_turn["text"] == sup_text
        assert sup_turn["topic"] == "补充信息"
        assert sup_turn["decision"]["action"] == "supplement"
        assert sup_turn["progressAfter"]["completedRounds"] == 0
        assert sup_turn["progressAfter"]["remainingTurns"] == 2

        sup_idx = snap["turns"].index(sup_turn)
        # Round 1 turns AFTER the supplement MUST restart from Teacher #1 (`T02_recommendation`) clockwise!
        round1_after_sup = [
            t for t in snap["turns"][sup_idx + 1 :] if t["round"] == 1
        ]
        assert [t["roleId"] for t in round1_after_sup] == [
            "T02_recommendation",
            "T05_research",
            "T09_career",
        ]
        # Only on the LAST teacher turn of Pass 2 does Round 1 complete (`completedRounds == 1`)!
        assert round1_after_sup[0]["progressAfter"]["completedRounds"] == 0
        assert round1_after_sup[-1]["progressAfter"]["completedRounds"] == 1
        assert round1_after_sup[-1]["progressAfter"]["remainingTurns"] == 1

        # For sequential modes, Pass 1 interrupted right after Teacher #1 (`T02_recommendation`)!
        if mode != "parallel_fanout":
            assert [t["roleId"] for t in snap["turns"][:sup_idx]] == ["stu-default", "T02_recommendation"]

        # Round 2 runs cleanly afterwards and finishes!
        round2_turns = [t for t in snap["turns"] if t["round"] == 2]
        assert round2_turns[0]["roleId"] == "stu-default"
        assert round2_turns[0]["isSupplement"] is False
        assert [t["roleId"] for t in round2_turns[1:]] == [
            "T02_recommendation",
            "T05_research",
            "T09_career",
        ]


def test_multiple_supplements_in_same_round_never_increment_round_until_clean_pass(tmp_path, monkeypatch):
    """Two consecutive mid-round supplements in Round 1 BOTH stay in Round 1 and re-sweep from Teacher #1."""
    monkeypatch.setenv("ZHIWU_ORCHESTRATOR_ENABLED", "true")
    monkeypatch.setenv("ZHIWU_ORCHESTRATOR_TOPOLOGY", "supervisor")

    e1, r1 = threading.Event(), threading.Event()
    e2, r2 = threading.Event(), threading.Event()
    # Call #1 = Pass 1 Teacher #1; Call #2 = Pass 2 Teacher #1 (after supplement 1)!
    adapter = _GatedSupplementAdapter(trigger_calls={1: (e1, r1), 2: (e2, r2)})
    three_teachers = ["stu-default", "T02_recommendation", "T05_research", "T09_career"]

    svc = InterviewService(adapter, server_db_path=tmp_path / "multi_sup.sqlite3")
    with TestClient(create_app(svc)) as client:
        tok = client.post("/api/v1/access-sessions").json()["accessToken"]
        headers = {"Authorization": f"Bearer {tok}"}
        created = client.post(
            "/api/v1/sessions",
            headers={**headers, "Idempotency-Key": "multi-sup-1"},
            json={
                "config": {
                    "major": "软件工程",
                    "grade": 2,
                    "goal": "比较保研、科研和实习就业路线",
                    "weeklyHours": 10,
                    "maxTurns": 2,
                },
                "roleIds": three_teachers,
            },
        )
        sid = created.json()["id"]

        # Inject Supplement #1 during Pass 1 Teacher #1
        assert e1.wait(timeout=8.0)
        resp1 = client.post(
            f"/api/v1/sessions/{sid}/supplement",
            json={"text": "第一次补充：我GPA 3.9，想看保研、科研和实习机会。"},
            headers=headers,
        )
        assert resp1.status_code == 202 and resp1.json()["round"] == 1
        r1.set()

        # Inject Supplement #2 during Pass 2 Teacher #1
        assert e2.wait(timeout=8.0)
        resp2 = client.post(
            f"/api/v1/sessions/{sid}/supplement",
            json={"text": "第二次补充：我英语六级600分，暑期可以全职实习或进组科研，保研资格排名前5%。"},
            headers=headers,
        )
        assert resp2.status_code == 202 and resp2.json()["round"] == 1
        r2.set()

        snap = _wait_completed(client, sid, headers)
        assert snap["progress"]["completedRounds"] == 2
        round1 = [t for t in snap["turns"] if t["round"] == 1]
        # Expected exact Round 1 sequence:
        # [stu(open), T02(p1), stu(sup1), T02(p2), stu(sup2), T02(p3), T05(p3), T09(p3)]
        assert [t["roleId"] for t in round1] == [
            "stu-default",
            "T02_recommendation",
            "stu-default",
            "T02_recommendation",
            "stu-default",
            "T02_recommendation",
            "T05_research",
            "T09_career",
        ]
        assert [bool(t["isSupplement"]) for t in round1] == [
            False, False, True, False, True, False, False, False
        ]
        # CompletedRounds remained 0 until the VERY LAST turn of Pass 3!
        assert all(t["progressAfter"]["completedRounds"] == 0 for t in round1[:-1])
        assert round1[-1]["progressAfter"]["completedRounds"] == 1


@pytest.mark.parametrize("mode", ["supervisor", "selector", "parallel_fanout", "swarm", "legacy"])
def test_clockwise_seat_order_overrides_reversed_llm_priority(tmp_path, monkeypatch, mode):
    """Even when LLM Speaker Gate returns reversed priorities (T09=1, T07=2, T02=3), speakers go clockwise T02->T07->T09."""
    reversed_wave = [
        {"role_id": "T09_career", "should_speak": True, "priority": 1, "reason": "实习就业高度相关"},
        {"role_id": "T07_advisor", "should_speak": True, "priority": 2, "reason": "联系导师相关"},
        {"role_id": "T02_recommendation", "should_speak": True, "priority": 3, "reason": "保研路径相关"},
        {"role_id": "T05_research", "should_speak": False, "priority": 4, "reason": "暂不发言"},
        {"role_id": "T08_phd", "should_speak": False, "priority": 5, "reason": "暂不发言"},
    ]
    with _SchemaGateMockServer([reversed_wave]) as srv:
        monkeypatch.setenv("ZHIWU_LOCAL_QWEN_BASE_URL", srv.base_url)
        if mode == "legacy":
            monkeypatch.setenv("ZHIWU_ORCHESTRATOR_ENABLED", "false")
        else:
            monkeypatch.setenv("ZHIWU_ORCHESTRATOR_ENABLED", "true")
            monkeypatch.setenv("ZHIWU_ORCHESTRATOR_TOPOLOGY", mode)

        provider = OpenAICompatProvider(
            name="qwen_local_server",
            model_id="qwen-local-server",
            family="qwen4_local",
            base_url=srv.base_url,
            local_server=True,
            supports_json_schema=True,
        )
        svc = InterviewService(RoundtableAdapter(RoundtableEngine(llm_provider=provider)), server_db_path=tmp_path / f"cw_{mode}.sqlite3")
        with TestClient(create_app(svc)) as client:
            tok = client.post("/api/v1/access-sessions").json()["accessToken"]
            headers = {"Authorization": f"Bearer {tok}"}
            created = client.post(
                "/api/v1/sessions",
                headers={**headers, "Idempotency-Key": f"cw-{mode}"},
                json={
                    "config": {
                        "major": "软件工程",
                        "grade": 3,
                        "goal": "保研、联系导师与就业之间如何规划",
                        "weeklyHours": 10,
                        "maxTurns": 2,
                    },
                    "roleIds": FIVE_TEACHERS,
                },
            )
            assert created.status_code == 202
            snap = _wait_completed(client, created.json()["id"], headers)
            round1_teachers = [t["roleId"] for t in snap["turns"] if t["round"] == 1 and t["roleId"] != "stu-default"]
            assert round1_teachers == ["T02_recommendation", "T07_advisor", "T09_career"]


def test_supplement_endpoint_error_codes_401_404_422_409(tmp_path, monkeypatch):
    monkeypatch.setenv("ZHIWU_ORCHESTRATOR_ENABLED", "true")
    monkeypatch.setenv("ZHIWU_ORCHESTRATOR_TOPOLOGY", "supervisor")

    svc = InterviewService(_GateFakeAdapter(), server_db_path=tmp_path / "sup_err.sqlite3")
    with TestClient(create_app(svc)) as client:
        tok_a = client.post("/api/v1/access-sessions").json()["accessToken"]
        tok_b = client.post("/api/v1/access-sessions").json()["accessToken"]
        headers_a = {"Authorization": f"Bearer {tok_a}"}
        headers_b = {"Authorization": f"Bearer {tok_b}"}

        created = client.post(
            "/api/v1/sessions",
            headers={**headers_a, "Idempotency-Key": "sup-err-1"},
            json={
                "config": {
                    "major": "软件工程",
                    "grade": 2,
                    "goal": "比较科研与就业",
                    "weeklyHours": 8,
                    "maxTurns": 2,
                },
                "roleIds": ["stu-default", "T05_research", "T09_career"],
            },
        )
        sid = created.json()["id"]
        _wait_completed(client, sid, headers_a)

        # 401 without token
        assert client.post(f"/api/v1/sessions/{sid}/supplement", json={"text": "补充"}).status_code == 401
        # 404 for another user
        assert client.post(
            f"/api/v1/sessions/{sid}/supplement", json={"text": "补充"}, headers=headers_b
        ).status_code == 404
        # 422 for blank text
        assert client.post(
            f"/api/v1/sessions/{sid}/supplement", json={"text": "   "}, headers=headers_a
        ).status_code == 422
        # 409 on completed session
        res_409 = client.post(
            f"/api/v1/sessions/{sid}/supplement", json={"text": "完成后补充"}, headers=headers_a
        )
        assert res_409.status_code == 409


