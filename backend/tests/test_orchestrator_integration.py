"""End-to-end integration tests for the strictly pluggable `agent_orchestrator` host bridge.

Verifies:
  1. Default legacy parity (`ZHIWU_ORCHESTRATOR_ENABLED=false`) and graceful missing-module fallback
     when `agent_orchestrator` is uninstalled/absent (`sys.modules['agent_orchestrator'] = None`).
  2. All 4 built-in topologies (`supervisor`, `selector`, `parallel_fanout`, `swarm`) driving real
     `RoundtableAdapter(RoundtableEngine)` against a loopback mock OpenAI-compatible local Qwen4
     HTTP server (zero DeepSeek calls, `<think>` stripped, strict `/api/v1` Zod contract preserved).
  3. Early convergence terminating cleanly before `maxTurns` with `endReason == "topics_resolved"`.
  4. Emotion/stress de-escalation routing anxious students to `T10_wellbeing`.
  5. `parallel_fanout` true concurrent HTTP execution (no `_GEN_LOCK` serialization), wall-clock
     speedup, isolated anti-echo diversity, and deterministic consensus aggregation.
  6. Durable SQLite WAL checkpoint crash/resume (zero duplicate turns) + HITL `Interrupt`/`resume`.
  7. 100% persona / `StudentTwin` / `LayeredPersona` / M9 LEPIS V4 read-only preservation under
     orchestrated Server Mode + runtime `GET/POST /api/v1/server/orchestrator` hot-swapping.
"""
from __future__ import annotations

import hashlib
import json
import sqlite3
import sys
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest
import requests
from fastapi.testclient import TestClient

BACKEND = Path(__file__).resolve().parents[1]
if str(BACKEND) not in sys.path:
    sys.path.insert(0, str(BACKEND))

from collab_mas.frontend_api import (  # noqa: E402
    InterviewRecord,
    InterviewService,
    RoundtableAdapter,
    _evidence_public,
    _grade_text,
    _opening,
    create_app,
)
from collab_mas.models.openai_compat import OpenAICompatProvider  # noqa: E402
from collab_mas.orchestrator_bridge import RoundtableOrchestratorBridge  # noqa: E402
from roundtable.engine import RoundtableEngine  # noqa: E402

# ---------------------------------------------------------------------------
# Helpers: Loopback Mock Local Qwen4 HTTP Server + Polling Helper
# ---------------------------------------------------------------------------


class _ConcurrentMockQwen4Server:
    """Loopback OpenAI-compatible server emulating local llama-server Qwen4 with concurrency metrics."""

    def __init__(
        self,
        *,
        delay_s: float = 0.0,
        convergent_replies: bool = False,
        emit_thinking: bool = True,
    ) -> None:
        self.delay_s = float(delay_s)
        self.convergent_replies = bool(convergent_replies)
        self.emit_thinking = bool(emit_thinking)
        self.received_requests: list[dict[str, Any]] = []
        self._lock = threading.Lock()
        self._in_flight = 0
        self.max_in_flight = 0
        self._server = ThreadingHTTPServer(("127.0.0.1", 0), self._make_handler())
        self.port = self._server.server_address[1]
        self.base_url = f"http://127.0.0.1:{self.port}/v1"
        self._thread = threading.Thread(target=self._server.serve_forever, daemon=True)

    def _make_handler(self):
        parent = self

        class Handler(BaseHTTPRequestHandler):
            def log_message(self, format, *args):  # noqa: A002
                return

            def _send_json(self, code: int, payload: dict[str, Any]) -> None:
                raw = json.dumps(payload, ensure_ascii=False).encode("utf-8")
                self.send_response(code)
                self.send_header("Content-Type", "application/json; charset=utf-8")
                self.send_header("Content-Length", str(len(raw)))
                self.end_headers()
                self.wfile.write(raw)

            def do_GET(self) -> None:
                if self.path == "/health":
                    self._send_json(200, {"status": "ok"})
                elif self.path == "/v1/models":
                    self._send_json(
                        200,
                        {"object": "list", "data": [{"id": "qwen4-35b-a3b-iq2s", "object": "model"}]},
                    )
                else:
                    self._send_json(404, {"error": "not found"})

            def do_POST(self) -> None:
                if self.path != "/v1/chat/completions":
                    self._send_json(404, {"error": "not found"})
                    return
                length = int(self.headers.get("Content-Length", "0"))
                body = json.loads(self.rfile.read(length).decode("utf-8"))

                with parent._lock:
                    parent._in_flight += 1
                    if parent._in_flight > parent.max_in_flight:
                        parent.max_in_flight = parent._in_flight
                    parent.received_requests.append(body)
                    call_idx = len(parent.received_requests)

                try:
                    if parent.delay_s > 0:
                        time.sleep(parent.delay_s)

                    sys_msg = next(
                        (m["content"] for m in body.get("messages", []) if m.get("role") == "system"),
                        "",
                    )
                    if "圆桌中的学生" in sys_msg:
                        answer = "如果每周只有八小时，我第一步该验证哪一个具体动作？"
                    elif parent.convergent_replies:
                        # High semantic consensus without trailing open questions -> triggers early convergence.
                        answer = (
                            "建议先按当前每周可用时间列出两周最小验证清单，每周固定复盘进度并核对当年官方培养方案要求。"
                        )
                    elif "心态与执行" in sys_msg or "情绪" in sys_msg or "T10" in sys_msg:
                        answer = (
                            "从心态调节和每日执行节奏来看，先暂停大目标带来的焦虑内耗，今晚只做一个二十分钟可完成的微任务来重建掌控感，你现在最卡壳的是哪一科？"
                        )
                    elif "科研" in sys_msg:
                        answer = (
                            "从科研与项目经历呈现来看，建议先把你现有课程实验整理成结构化代码仓库和可量化评测报告，你目前有没有可以复现的课程项目？"
                        )
                    elif "就业" in sys_msg:
                        answer = (
                            "从就业岗位与学历回报来看，先拉取十份目标岗位的真实招聘需求对比自身短板再决定时间配比，你更看重工程落地还是算法研究？"
                        )
                    elif "院校梯度" in sys_msg or "定位" in sys_msg:
                        answer = (
                            "从院校梯度和报考定位来看，建议按冲稳保三档拆分目标并逐项核对专业目录与复试口径，你目前的专业成绩排名大概在什么区间？"
                        )
                    else:
                        variants = [
                            "从初试各科复习节奏来看，先把整块时间留给数学和核心专业课，每周复盘一次错题原因，你目前哪一科基础最薄弱？",
                            "从保研资格和双线取舍来看，先核对往年夏令营材料清单并明确自身硬性条件差距，你目前的英语成绩达标了吗？",
                        ]
                        answer = variants[(call_idx - 1) % len(variants)]

                    content = f"<think>分析学生画像与角色边界。</think>\n{answer}" if parent.emit_thinking else answer
                    self._send_json(
                        200,
                        {
                            "id": f"chatcmpl-orch-{call_idx}",
                            "object": "chat.completion",
                            "model": body.get("model", "qwen4-35b-a3b-iq2s"),
                            "choices": [
                                {
                                    "index": 0,
                                    "message": {"role": "assistant", "content": content},
                                    "logprobs": None,
                                    "finish_reason": "stop",
                                }
                            ],
                            "usage": {"prompt_tokens": 80, "completion_tokens": 42, "total_tokens": 122},
                        },
                    )
                finally:
                    with parent._lock:
                        parent._in_flight -= 1

        return Handler

    def __enter__(self) -> "_ConcurrentMockQwen4Server":
        self._thread.start()
        return self

    def __exit__(self, *_exc: Any) -> None:
        self._server.shutdown()
        self._server.server_close()


class _FakeAdapter:
    """Lightweight deterministic adapter supporting fault injection & convergence control."""

    def __init__(
        self,
        *,
        fail_on_call: int | None = None,
        converge_cleanly: bool = False,
        delay_s: float = 0.0,
    ) -> None:
        self.personas = [
            SimpleNamespace(**item)
            for item in json.loads((BACKEND / "roundtable" / "personas.json").read_text(encoding="utf-8"))
        ]
        self.fail_on_call = fail_on_call
        self.converge_cleanly = converge_cleanly
        self.delay_s = float(delay_s)
        self._lock = threading.Lock()
        self.calls = 0
        self.in_flight = 0
        self.max_in_flight = 0

    def new_session(self, anchor: str, teacher_ids: list[str]) -> SimpleNamespace:
        return SimpleNamespace(
            anchor=anchor,
            teacher_ids=teacher_ids,
            board={"consensus": [], "disagreement": [], "open": []},
            facts=[],
            memories=[],
            log=[],
            turn=0,
        )

    def restore_session(self, record: InterviewRecord) -> SimpleNamespace:
        return self.new_session(record.config["goal"], [r["id"] for r in record.roles if r["type"] == "teacher"])

    def accept_student(self, session: SimpleNamespace, message: str) -> None:
        session.facts.append(message)
        session.log.append({"role": "student", "text": message})
        session.turn += 1

    def student_followup(self, session: SimpleNamespace, config: dict[str, Any], previous: str) -> str:
        return f"如果每周只有{config['weeklyHours']:g}小时，接下来应该先验证哪一步？"

    def speak(self, session: SimpleNamespace, persona_id: str, message: str, speaker_idx: int = 0):
        with self._lock:
            self.calls += 1
            call_num = self.calls
            self.in_flight += 1
            if self.in_flight > self.max_in_flight:
                self.max_in_flight = self.in_flight
        try:
            if self.delay_s > 0:
                time.sleep(self.delay_s)
            if self.fail_on_call is not None and call_num == self.fail_on_call:
                raise RuntimeError("injected transient inference failure")
            persona = next(item for item in self.personas if item.id == persona_id)
            if self.converge_cleanly:
                session.board = {
                    "consensus": ["按周推进最小可执行验证清单并核对官方要求"],
                    "disagreement": [],
                    "open": [],
                }
                text = f"{persona.title}一致建议：按周落实最小验证清单并核对官方要求。"
            else:
                session.board = {
                    "consensus": [f"{persona.title}核心建议"],
                    "disagreement": [],
                    "open": ["请核实目标院校当年官方招生要求"],
                }
                text = f"针对{message[-14:]}，{persona.title}给出独立视角的实操建议与验证步骤。"
            evidence = [
                {
                    "pair_id": f"KB_ORCH_{persona_id}",
                    "kb_scope": "public_admissions",
                    "source": "官方招生政策",
                    "student_context": f"{persona.title}测试依据",
                    "mentor_response": "先核对当年官方培养方案再安排周计划。",
                    "source_url": "https://example.com/official",
                }
            ]
            return {"persona_id": persona_id, "name": persona.name, "text": text, "weight": 0.9}, evidence
        finally:
            with self._lock:
                self.in_flight -= 1


def _wait_session(
    client: TestClient,
    session_id: str,
    headers: dict[str, str],
    target: str = "completed",
) -> dict[str, Any]:
    latest = None
    for _ in range(300):
        resp = client.get(f"/api/v1/sessions/{session_id}", headers=headers)
        assert resp.status_code == 200
        latest = resp.json()
        if latest["status"] == target:
            return latest
        if latest["status"] == "failed" and target != "failed":
            pytest.fail(f"session failed unexpectedly: {latest['failure']}")
        time.sleep(0.02)
    pytest.fail(f"session timed out waiting for {target}: {latest}")


def _assert_zod_v1_contract(snapshot: dict[str, Any], max_turns: int) -> None:
    """Assert strict compatibility with `src/domain/interview.ts` + `validateInterview.ts` Poker-Round schemas."""
    assert snapshot["schemaVersion"] == "1.0"
    assert snapshot["mode"] == "live"
    assert snapshot["status"] == "completed"
    assert snapshot["stage"] == "done"
    assert snapshot["endReason"] in {"turn_limit", "topics_resolved"}
    assert snapshot["failure"] is None
    completed_rounds = snapshot["progress"]["completedRounds"]
    assert 1 <= completed_rounds <= max_turns
    if snapshot["endReason"] == "turn_limit":
        assert completed_rounds == max_turns
    assert snapshot["progress"]["remainingTurns"] == max_turns - completed_rounds
    assert snapshot["progress"]["remainingTurns"] >= 0
    assert len(snapshot["turns"]) >= 2
    assert snapshot["turns"][-1]["progressAfter"] == snapshot["progress"]
    prev_round = 1
    for idx, turn in enumerate(snapshot["turns"], start=1):
        assert turn["seq"] == idx
        assert turn["id"] == f"turn-{idx}"
        assert 1 <= turn["round"] <= max_turns
        assert turn["round"] >= prev_round
        prev_round = turn["round"]
        assert turn["decision"]["action"] in {"open", "ask", "supplement", "switch_topic"}
        t_comp = turn["progressAfter"]["completedRounds"]
        assert turn["progressAfter"]["remainingTurns"] == max_turns - t_comp
        assert turn["progressAfter"]["remainingTurns"] >= 0
        assert "<think>" not in turn["text"]


def _sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


# ---------------------------------------------------------------------------
# 1. Legacy Parity & Graceful Missing-Module Fallback
# ---------------------------------------------------------------------------


def test_legacy_parity_and_missing_module_graceful_fallback(tmp_path, monkeypatch):
    # A. Default ZHIWU_ORCHESTRATOR_ENABLED=false -> legacy parity, module still reported available.
    monkeypatch.setenv("ZHIWU_ORCHESTRATOR_ENABLED", "false")
    svc = InterviewService(_FakeAdapter(), server_db_path=tmp_path / "legacy.sqlite3")
    with TestClient(create_app(svc)) as client:
        info = client.get("/api/v1/server/info?probe=false").json()
        orch = info["orchestrator"]
        assert orch["available"] is True
        assert orch["enabled"] is False
        assert orch["topology"] == "legacy"
        assert set(orch["plugins"]) == {"supervisor", "selector", "parallel_fanout", "swarm"}
        assert all(isinstance(p, str) for p in orch["plugins"])

        tok = client.post("/api/v1/access-sessions").json()["accessToken"]
        headers = {"Authorization": f"Bearer {tok}"}
        created = client.post(
            "/api/v1/sessions",
            headers={**headers, "Idempotency-Key": "legacy-1"},
            json={
                "config": {
                    "major": "软件工程",
                    "grade": 2,
                    "goal": "比较科研入门和工程实践",
                    "weeklyHours": 8,
                    "maxTurns": 4,
                },
                "roleIds": ["stu-default", "T05_research", "T09_career"],
            },
        )
        assert created.status_code == 202
        snap = _wait_session(client, created.json()["id"], headers)
        _assert_zod_v1_contract(snap, max_turns=4)
        assert snap["endReason"] == "turn_limit"
        assert snap["progress"]["completedRounds"] == 4
        assert len(snap["turns"]) >= 8
        trace = client.get(f"/api/v1/sessions/{snap['id']}/orchestrator", headers=headers).json()
        assert trace["topology"] == "legacy"

    # B. Simulate uninstalled/deleted `agent_orchestrator` package -> ZERO ImportError, graceful legacy fallback!
    monkeypatch.setenv("ZHIWU_ORCHESTRATOR_ENABLED", "true")
    monkeypatch.setitem(sys.modules, "agent_orchestrator", None)

    svc_missing = InterviewService(_FakeAdapter(), server_db_path=tmp_path / "missing.sqlite3")
    with TestClient(create_app(svc_missing)) as client:
        info = client.get("/api/v1/server/info?probe=false").json()
        assert info["orchestrator"]["available"] is False
        assert info["orchestrator"]["enabled"] is False
        assert info["orchestrator"]["topology"] == "legacy"
        assert info["orchestrator"]["plugins"] == []

        # Attempting to enable via runtime endpoint returns clean 503 instead of crashing.
        err_resp = client.post("/api/v1/server/orchestrator", json={"enabled": True, "topology": "supervisor"})
        assert err_resp.status_code == 503

        tok = client.post("/api/v1/access-sessions").json()["accessToken"]
        headers = {"Authorization": f"Bearer {tok}"}
        created = client.post(
            "/api/v1/sessions",
            headers={**headers, "Idempotency-Key": "missing-fallback-1"},
            json={
                "config": {
                    "major": "软件工程",
                    "grade": 2,
                    "goal": "测试缺省编排器时无缝降级",
                    "weeklyHours": 8,
                    "maxTurns": 2,
                },
                "roleIds": ["stu-default", "T05_research", "T09_career"],
                "orchestratorEnabled": True,
                "orchestratorTopology": "parallel_fanout",
            },
        )
        assert created.status_code == 202
        snap = _wait_session(client, created.json()["id"], headers)
        _assert_zod_v1_contract(snap, max_turns=2)
        assert snap["progress"]["completedRounds"] == 2
        assert len(snap["turns"]) >= 4
        assert client.get(f"/api/v1/sessions/{snap['id']}/result", headers=headers).status_code == 200


# ---------------------------------------------------------------------------
# 2. All 4 Topologies via Real RoundtableAdapter + Loopback Local Qwen4
# ---------------------------------------------------------------------------


def test_all_four_topologies_drive_real_roundtable_over_local_qwen4(tmp_path, monkeypatch):
    with _ConcurrentMockQwen4Server(emit_thinking=True) as qwen_srv:
        monkeypatch.setenv("ZHIWU_LOCAL_QWEN_BASE_URL", qwen_srv.base_url)
        monkeypatch.setenv("DEEPSEEK_API_KEY", "sk-must-never-be-called")
        monkeypatch.setenv("ZHIWU_ORCHESTRATOR_ENABLED", "true")

        real_post = requests.post
        called_urls: list[str] = []

        def guarded_post(url, *args, **kwargs):
            called_urls.append(str(url))
            assert "deepseek" not in str(url).lower(), f"FORBIDDEN DeepSeek call: {url}"
            return real_post(url, *args, **kwargs)

        monkeypatch.setattr("collab_mas.models.openai_compat.requests.post", guarded_post)

        provider = OpenAICompatProvider(
            name="qwen_local_server",
            model_id="qwen4-35b-a3b-iq2s",
            family="qwen4_local",
            base_url=qwen_srv.base_url,
            cost_per_1k_tokens_usd=0.0,
            timeout_s=120.0,
            local_server=True,
        )
        engine = RoundtableEngine(llm_provider=provider)
        svc = InterviewService(RoundtableAdapter(engine), server_db_path=tmp_path / "all4.sqlite3")

        with TestClient(create_app(svc)) as client:
            tok = client.post("/api/v1/access-sessions").json()["accessToken"]
            headers = {"Authorization": f"Bearer {tok}"}

            # Unknown topology rejected cleanly with 422
            bad = client.post("/api/v1/server/orchestrator", json={"enabled": True, "topology": "nonexistent"})
            assert bad.status_code == 422

            for topo in ("supervisor", "selector", "parallel_fanout", "swarm"):
                # Runtime hot-swap via API without server restart!
                swapped = client.post(
                    "/api/v1/server/orchestrator",
                    json={"enabled": True, "topology": topo},
                )
                assert swapped.status_code == 200
                assert swapped.json()["enabled"] is True
                assert swapped.json()["topology"] == topo

                info = client.get("/api/v1/server/info?probe=false").json()
                assert info["orchestrator"]["enabled"] is True
                assert info["orchestrator"]["topology"] == topo

                created = client.post(
                    "/api/v1/sessions",
                    headers={**headers, "Idempotency-Key": f"topo-{topo}"},
                    json={
                        "config": {
                            "major": "计算机科学与技术",
                            "grade": 3,
                            "goal": "大三比较科研入门、考研定位与工程就业的取舍",
                            "weeklyHours": 10,
                            "maxTurns": 4,
                        },
                        "roleIds": ["stu-default", "T05_research", "T09_career", "T01_positioning"],
                    },
                )
                assert created.status_code == 202
                sid = created.json()["id"]
                snap = _wait_session(client, sid, headers)
                _assert_zod_v1_contract(snap, max_turns=4)

                # Verify teacher turns exist & selector never repeats speakers consecutively
                teacher_turns = [t for t in snap["turns"] if t["roleId"] != "stu-default"]
                assert len(teacher_turns) >= 2
                if topo == "selector":
                    role_seq = [t["roleId"] for t in snap["turns"]]
                    assert all(a != b for a, b in zip(role_seq, role_seq[1:]))

                # Verify result, export & orchestrator trace endpoints
                res = client.get(f"/api/v1/sessions/{sid}/result", headers=headers)
                assert res.status_code == 200
                assert len(res.json()["recommendations"]) == len(teacher_turns)
                exp = client.get(f"/api/v1/sessions/{sid}/export", headers=headers)
                assert exp.status_code == 200
                trace = client.get(f"/api/v1/sessions/{sid}/orchestrator", headers=headers).json()
                assert trace["topology"] == topo
                assert trace["steps"] >= 2
                assert trace["checkpointId"]

                if topo == "parallel_fanout":
                    assert len(trace["parallelBatches"]) >= 1
                    assert len(trace["parallelBatches"][0]["roles"]) >= 2

        # Zero DeepSeek calls; 100% routed to local Qwen4 loopback server!
        assert called_urls and all(u.startswith(qwen_srv.base_url) for u in called_urls)


# ---------------------------------------------------------------------------
# 3. Early Convergence Before maxTurns (`endReason == "topics_resolved"`)
# ---------------------------------------------------------------------------


def test_early_convergence_terminates_before_max_turns(tmp_path, monkeypatch):
    monkeypatch.setenv("ZHIWU_ORCHESTRATOR_ENABLED", "true")

    for topo in ("supervisor", "parallel_fanout"):
        bridge = RoundtableOrchestratorBridge(
            checkpoint_db_path=tmp_path / f"converge_{topo}_ckpt.sqlite3",
            enabled=True,
            topology=topo,
            early_converge=True,
        )
        svc = InterviewService(
            _FakeAdapter(converge_cleanly=True),
            server_db_path=tmp_path / f"converge_{topo}.sqlite3",
            orchestrator_bridge=bridge,
        )
        with TestClient(create_app(svc)) as client:
            tok = client.post("/api/v1/access-sessions").json()["accessToken"]
            headers = {"Authorization": f"Bearer {tok}"}
            created = client.post(
                "/api/v1/sessions",
                headers={**headers, "Idempotency-Key": f"conv-{topo}"},
                json={
                    "config": {
                        "major": "软件工程",
                        "grade": 3,
                        "goal": "确认每周复习清单并尽快达成一致方案",
                        "weeklyHours": 10,
                        "maxTurns": 8,
                    },
                    "roleIds": ["stu-default", "T05_research", "T09_career"],
                },
            )
            assert created.status_code == 202
            snap = _wait_session(client, created.json()["id"], headers)
            _assert_zod_v1_contract(snap, max_turns=8)
            assert snap["endReason"] == "topics_resolved"
            assert snap["progress"]["completedRounds"] < 8
            assert snap["progress"]["remainingTurns"] > 0
            trace = client.get(f"/api/v1/sessions/{snap['id']}/orchestrator", headers=headers).json()
            assert trace["converged"] is True
            assert trace["endReason"] == "topics_resolved"


# ---------------------------------------------------------------------------
# 4. Emotion / Stress De-escalation Routing (`T10_wellbeing`)
# ---------------------------------------------------------------------------


def test_emotion_distress_routes_first_to_wellbeing_teacher(tmp_path, monkeypatch):
    monkeypatch.setenv("ZHIWU_ORCHESTRATOR_ENABLED", "true")
    monkeypatch.setenv("ZHIWU_ORCHESTRATOR_TOPOLOGY", "supervisor")

    svc = InterviewService(_FakeAdapter(), server_db_path=tmp_path / "emotion.sqlite3")
    with TestClient(create_app(svc)) as client:
        tok = client.post("/api/v1/access-sessions").json()["accessToken"]
        headers = {"Authorization": f"Bearer {tok}"}
        created = client.post(
            "/api/v1/sessions",
            headers={**headers, "Idempotency-Key": "emotion-1"},
            json={
                "config": {
                    "major": "计算机科学与技术",
                    "grade": 3,
                    "goal": "最近备考压力很大、焦虑失眠、完全学不下去怎么调整心态",
                    "weeklyHours": 6,
                    "maxTurns": 4,
                },
                "roleIds": ["stu-default", "T05_research", "T09_career", "T10_wellbeing"],
            },
        )
        assert created.status_code == 202
        snap = _wait_session(client, created.json()["id"], headers)
        _assert_zod_v1_contract(snap, max_turns=4)
        first_teacher_turn = next(t for t in snap["turns"] if t["roleId"] != "stu-default")
        assert first_teacher_turn["roleId"] == "T10_wellbeing"
        assert first_teacher_turn["decision"]["action"] == "switch_topic"
        trace = client.get(f"/api/v1/sessions/{snap['id']}/orchestrator", headers=headers).json()
        assert trace["emotionEscalated"] is True


# ---------------------------------------------------------------------------
# 5. Parallel Fan-Out True Concurrency Speedup & Anti-Echo Diversity
# ---------------------------------------------------------------------------


def test_parallel_fanout_concurrent_execution_and_anti_echo_diversity(tmp_path, monkeypatch):
    delay_s = 0.22
    with _ConcurrentMockQwen4Server(delay_s=delay_s, emit_thinking=True) as qwen_srv:
        monkeypatch.setenv("ZHIWU_LOCAL_QWEN_BASE_URL", qwen_srv.base_url)
        monkeypatch.setenv("ZHIWU_ORCHESTRATOR_ENABLED", "true")
        monkeypatch.setenv("ZHIWU_ORCHESTRATOR_TOPOLOGY", "parallel_fanout")

        provider = OpenAICompatProvider(
            name="qwen_local_server",
            model_id="qwen4-35b-a3b-iq2s",
            family="qwen4_local",
            base_url=qwen_srv.base_url,
            cost_per_1k_tokens_usd=0.0,
            timeout_s=120.0,
            local_server=True,
        )
        engine = RoundtableEngine(llm_provider=provider)
        svc = InterviewService(RoundtableAdapter(engine), server_db_path=tmp_path / "parallel.sqlite3")

        with TestClient(create_app(svc)) as client:
            tok = client.post("/api/v1/access-sessions").json()["accessToken"]
            headers = {"Authorization": f"Bearer {tok}"}

            t0 = time.perf_counter()
            created = client.post(
                "/api/v1/sessions",
                headers={**headers, "Idempotency-Key": "parallel-speed-1"},
                json={
                    "config": {
                        "major": "软件工程",
                        "grade": 3,
                        "goal": "同时比较科研入门、就业岗位与院校定位三条路径",
                        "weeklyHours": 10,
                        "maxTurns": 2,  # 2 complete rounds × (1 student + 3 simultaneous teachers)
                    },
                    "roleIds": ["stu-default", "T05_research", "T09_career", "T01_positioning"],
                },
            )
            assert created.status_code == 202
            snap = _wait_session(client, created.json()["id"], headers)
            elapsed = time.perf_counter() - t0

            _assert_zod_v1_contract(snap, max_turns=2)
            round1_teachers = [t for t in snap["turns"] if t["roleId"] != "stu-default" and t["round"] == 1]
            assert len(round1_teachers) == 3
            assert [t["roleId"] for t in round1_teachers] == ["T05_research", "T09_career", "T01_positioning"]

            # Anti-echo diversity: all 3 simultaneous teachers produced distinct perspectives!
            assert len({t["text"] for t in round1_teachers}) == 3

            # True concurrency proof: at least 2 HTTP calls ran simultaneously on the server!
            assert qwen_srv.max_in_flight >= 2, (
                f"Expected concurrent HTTP fan-out (>=2 in-flight), got max_in_flight={qwen_srv.max_in_flight}"
            )
            # Sequential time for N calls would be >= N * delay_s; parallel waves complete noticeably faster.
            n_http = len(qwen_srv.received_requests)
            assert n_http >= 6
            assert elapsed < n_http * delay_s * 0.90 + 0.35

            trace = client.get(f"/api/v1/sessions/{snap['id']}/orchestrator", headers=headers).json()
            assert trace["topology"] == "parallel_fanout"
            assert len(trace["parallelBatches"]) == 2
            assert len(trace["parallelBatches"][0]["roles"]) == 3
            assert trace["parallelBatches"][0]["distinctness"] is not None


# ---------------------------------------------------------------------------
# 6. SQLite WAL Checkpoint Crash/Resume & HITL Interrupt/Resume
# ---------------------------------------------------------------------------


def test_sqlite_wal_checkpoint_crash_resume_without_duplicate_turns(tmp_path, monkeypatch):
    monkeypatch.setenv("ZHIWU_ORCHESTRATOR_ENABLED", "true")
    monkeypatch.setenv("ZHIWU_ORCHESTRATOR_TOPOLOGY", "supervisor")

    db_path = tmp_path / "crash_resume.sqlite3"
    svc = InterviewService(_FakeAdapter(fail_on_call=1), server_db_path=db_path)
    ckpt_db = svc.orchestrator_bridge.checkpoint_db_path
    assert ckpt_db is not None

    with TestClient(create_app(svc)) as client:
        tok = client.post("/api/v1/access-sessions").json()["accessToken"]
        headers = {"Authorization": f"Bearer {tok}"}

        created = client.post(
            "/api/v1/sessions",
            headers={**headers, "Idempotency-Key": "crash-resume-1"},
            json={
                "config": {
                    "major": "软件工程",
                    "grade": 2,
                    "goal": "测试中途推理失败后从 SQLite WAL 检查点断点续跑",
                    "weeklyHours": 8,
                    "maxTurns": 2,
                },
                "roleIds": ["stu-default", "T05_research", "T09_career"],
            },
        )
        assert created.status_code == 202
        sid = created.json()["id"]

        failed = _wait_session(client, sid, headers, target="failed")
        assert failed["failure"]["retryable"] is True
        assert len(failed["turns"]) == 1
        turn1_text = failed["turns"][0]["text"]

        # Verify SQLite WAL checkpoint exists on disk BEFORE resume!
        assert ckpt_db.exists()
        with sqlite3.connect(ckpt_db) as conn:
            mode = conn.execute("PRAGMA journal_mode").fetchone()[0].lower()
            assert mode == "wal"
        saved_ckpt = svc.orchestrator_bridge.get_checkpoint(sid)
        assert saved_ckpt is not None
        assert len(saved_ckpt.next_tasks) >= 1

        # Resume via standard /api/v1/sessions/{id}/resume endpoint!
        resumed = client.post(
            f"/api/v1/sessions/{sid}/resume",
            json={"expectedVersion": failed["version"]},
            headers=headers,
        )
        assert resumed.status_code == 202
        completed = _wait_session(client, sid, headers, target="completed")
        _assert_zod_v1_contract(completed, max_turns=2)
        assert completed["progress"]["completedRounds"] == 2
        assert [t["id"] for t in completed["turns"]] == [f"turn-{i}" for i in range(1, len(completed["turns"]) + 1)]
        assert completed["turns"][0]["text"] == turn1_text
        assert {t["roleId"] for t in completed["turns"] if t["roleId"] != "stu-default"} == {
            "T05_research",
            "T09_career",
        }


def test_hitl_dynamic_interrupt_and_command_resume(tmp_path):
    """Verify HITL `interrupt()` pauses before teacher delegation and `Command(resume=...)` steers routing."""
    ckpt_db = tmp_path / "hitl_orch.sqlite3"
    bridge = RoundtableOrchestratorBridge(
        checkpoint_db_path=ckpt_db,
        enabled=True,
        topology="supervisor",
    )
    adapter = _FakeAdapter()
    svc = InterviewService(adapter, server_db_path=tmp_path / "hitl.sqlite3", orchestrator_bridge=bridge)

    roles = [
        {
            "id": "stu-default",
            "type": "student",
            "name": "林同学",
            "expertise": "本科在读",
            "knowledgeBoundary": "真实背景",
        },
        {
            "id": "T05_research",
            "type": "teacher",
            "name": "周明远 · 科研与项目导师",
            "expertise": "科研与项目",
            "knowledgeBoundary": "仅科研建议",
        },
        {
            "id": "T09_career",
            "type": "teacher",
            "name": "陈岚 · 就业与职业导师",
            "expertise": "就业与职业",
            "knowledgeBoundary": "仅就业建议",
        },
    ]
    record = InterviewRecord(
        id="hitl-session-1",
        access_id="acc-hitl",
        case_id=None,
        config={
            "major": "软件工程",
            "grade": 3,
            "goal": "比较科研入门和就业路径",
            "weeklyHours": 8,
            "maxTurns": 2,
        },
        roles=roles,
        progress={"currentTopic": "明确诉求", "coveredTopics": [], "openQuestions": [], "remainingTurns": 2},
    )
    record.engine_session = adapter.new_session(_opening(record.config), ["T05_research", "T09_career"])

    def hitl_gate(ctx: dict[str, Any]) -> Any:
        # Pause once right after student opening (turns_so_far == 1) so human operator can pick teacher.
        if ctx["phase"] == "before_teacher" and ctx["turns_so_far"] == 1:
            return {"prompt": "请选择下一位优先发言导师", "turns_so_far": 1}
        return None

    first_res = bridge.run_session(
        record=record,
        adapter=adapter,
        get_session_cb=svc._session,
        append_turn_cb=svc._append_turn,
        evidence_public_cb=_evidence_public,
        opening_cb=_opening,
        grade_text_cb=_grade_text,
        record_lock=svc.lock,
        dynamic_hitl_gate=hitl_gate,
    )
    assert first_res.interrupted is True
    assert len(first_res.interrupts) == 1
    assert first_res.interrupts[0]["when"] == "dynamic"
    assert len(record.turns) == 1  # Opening student turn committed, teacher paused!

    ckpt = bridge.get_checkpoint(record.id)
    assert ckpt is not None and len(ckpt.pending_interrupts) == 1

    # Resume with explicit human steering to `T09_career`!
    resumed_res = bridge.run_session(
        record=record,
        adapter=adapter,
        get_session_cb=svc._session,
        append_turn_cb=svc._append_turn,
        evidence_public_cb=_evidence_public,
        opening_cb=_opening,
        grade_text_cb=_grade_text,
        record_lock=svc.lock,
        resume_command={"preferred_role_id": "T09_career", "followup": "请优先评估就业可行性"},
        dynamic_hitl_gate=hitl_gate,
    )
    assert resumed_res.interrupted is False
    assert resumed_res.end_reason == "turn_limit"
    assert record.completed_rounds == 2
    assert len(record.turns) == 6
    assert [t["id"] for t in record.turns] == [f"turn-{i}" for i in range(1, 7)]
    assert record.turns[1]["roleId"] == "T09_career"


# ---------------------------------------------------------------------------
# 7. Persona / StudentTwin / M9 Isolation Preservation Under Orchestration
# ---------------------------------------------------------------------------


def test_orchestrated_server_mode_preserves_student_twin_personas_and_m9_isolation(tmp_path, monkeypatch):
    lepis_dir = BACKEND / "deliverables" / "lepis_persona_v4_release"
    before_digests = {
        "students": _sha256_file(lepis_dir / "student_personas_8_v4.json"),
        "teachers": _sha256_file(lepis_dir / "teacher_personas_5_v4.json"),
        "roundtable": _sha256_file(BACKEND / "roundtable" / "personas.json"),
    }

    with _ConcurrentMockQwen4Server(emit_thinking=True) as qwen_srv:
        monkeypatch.setenv("ZHIWU_LOCAL_QWEN_BASE_URL", qwen_srv.base_url)
        monkeypatch.setenv("ZHIWU_ORCHESTRATOR_ENABLED", "true")
        monkeypatch.setenv("ZHIWU_ORCHESTRATOR_TOPOLOGY", "parallel_fanout")

        provider = OpenAICompatProvider(
            name="qwen_local_server",
            model_id="qwen4-35b-a3b-iq2s",
            family="qwen4_local",
            base_url=qwen_srv.base_url,
            cost_per_1k_tokens_usd=0.0,
            timeout_s=120.0,
            local_server=True,
        )
        engine = RoundtableEngine(llm_provider=provider)
        svc = InterviewService(RoundtableAdapter(engine), server_db_path=tmp_path / "persona_orch.sqlite3")

        with TestClient(create_app(svc)) as client:
            reg = client.post(
                "/api/v1/users/register",
                json={"username": "orch_user", "password": "pw-orch-123", "displayName": "张宁"},
            )
            assert reg.status_code == 201
            headers = {"Authorization": f"Bearer {reg.json()['accessToken']}"}

            # Save rich profile + LayeredPersona + customPersona
            put_prof = client.put(
                "/api/v1/users/me/profile",
                headers=headers,
                json={
                    "profile": {
                        "school_tier": "211",
                        "major": "计算机科学与技术",
                        "grade": "大三",
                        "gpa": 3.72,
                        "avg_score": 88.0,
                        "rank_pct": 12.0,
                        "target_paths": ["保研", "科研"],
                        "weekly_hours": 14,
                    },
                    "goal": "保研科研与工程实习如何并行推进",
                    "constraints": ["偏好国内顶尖高校"],
                    "layeredPersona": {
                        "fixed": {"academic_track": "CS"},
                        "stable": {"preferred_tone": "直截了当"},
                    },
                },
            )
            assert put_prof.status_code == 200

            # Launch orchestrated `parallel_fanout` session
            created = client.post(
                "/api/v1/sessions",
                headers={**headers, "Idempotency-Key": "persona-orch-1"},
                json={
                    "config": {
                        "major": "计算机科学与技术",
                        "grade": 3,
                        "goal": "保研科研与工程实习如何并行推进",
                        "weeklyHours": 14,
                        "maxTurns": 3,
                    },
                    "roleIds": ["stu-default", "T05_research", "T09_career"],
                },
            )
            assert created.status_code == 202
            sid = created.json()["id"]

            # StudentTwin slots seeded into engine_session.memories before execution!
            record = svc.records[sid]
            seeded_keys = {m["key"] for m in record.engine_session.memories}
            assert "成绩与排名" in seeded_keys
            assert "偏好与限制" in seeded_keys

            completed = _wait_session(client, sid, headers)
            _assert_zod_v1_contract(completed, max_turns=3)

            # StudentTwin automatically updated after orchestrated completion!
            prof_after = client.get("/api/v1/users/me/profile", headers=headers).json()
            assert prof_after["twin"]["turn_count"] >= 1
            assert "roundtable_completed" in prof_after["twin"]["milestones"]
            assert prof_after["layered_persona"]["layers"]["fixed"]["academic_track"] == "CS"
            assert prof_after["m9_isolated"] is True

            # Verify all 10 roundtable teacher persona fields & M9 files 100% untouched!
            lepis = client.get("/api/v1/personas/lepis").json()
            assert len(lepis["roundtable_teachers"]) == 10
            assert _sha256_file(lepis_dir / "student_personas_8_v4.json") == before_digests["students"]
            assert _sha256_file(lepis_dir / "teacher_personas_5_v4.json") == before_digests["teachers"]
            assert _sha256_file(BACKEND / "roundtable" / "personas.json") == before_digests["roundtable"]


# ---------------------------------------------------------------------------
# 8. Regression: Round 2 parallel_fanout & swarm HITL Resume Never Duplicates Student Turn
# ---------------------------------------------------------------------------


def test_parallel_fanout_round2_hitl_resume_does_not_duplicate_student_turn(tmp_path):
    """Reproduces Round 2 HITL interrupt in `parallel_fanout` and verifies zero consecutive student turns."""
    bridge = RoundtableOrchestratorBridge(
        checkpoint_db_path=tmp_path / "pf_hitl.sqlite3",
        enabled=True,
        topology="parallel_fanout",
    )
    adapter = _FakeAdapter(converge_cleanly=False)
    svc = InterviewService(adapter, server_db_path=tmp_path / "pf_srv.sqlite3", orchestrator_bridge=bridge)

    roles = [
        {"id": "stu-default", "type": "student", "name": "林同学", "expertise": "本科", "knowledgeBoundary": "真实"},
        {"id": "T05_research", "type": "teacher", "name": "周明远", "expertise": "科研", "knowledgeBoundary": "科研"},
        {"id": "T09_career", "type": "teacher", "name": "陈岚", "expertise": "就业", "knowledgeBoundary": "就业"},
    ]
    record = InterviewRecord(
        id="pf-hitl-round2",
        access_id="acc-pf",
        case_id=None,
        config={
            "major": "软件工程",
            "grade": 3,
            "goal": "比较两轮并行讨论中的科研与就业路径",
            "weeklyHours": 10,
            "maxTurns": 2,  # 2 complete rounds: Round 1 (turn 1 stu + turns 2,3 teachers), Round 2 (turn 4 stu + turns 5,6)
        },
        roles=roles,
        progress={
            "currentTopic": "明确诉求", "coveredTopics": [], "openQuestions": [],
            "remainingTurns": 2, "currentRound": 0, "completedRounds": 0,
        },
    )
    record.engine_session = adapter.new_session(_opening(record.config), ["T05_research", "T09_career"])

    def round2_gate(ctx: dict[str, Any]) -> Any:
        # Pause specifically on Round 2 (after Wave 1 completed and Round 2 student followup appended turn 4).
        if ctx["phase"] == "before_parallel_fanout" and int(ctx["state"].get("round", 0)) == 1:
            return {"prompt": "确认第2轮并行讨论优先导师", "turns_so_far": ctx["turns_so_far"]}
        return None

    paused = bridge.run_session(
        record=record,
        adapter=adapter,
        get_session_cb=svc._session,
        append_turn_cb=svc._append_turn,
        evidence_public_cb=_evidence_public,
        opening_cb=_opening,
        grade_text_cb=_grade_text,
        record_lock=svc.lock,
        dynamic_hitl_gate=round2_gate,
    )
    assert paused.interrupted is True
    assert len(record.turns) == 4
    assert [t["roleId"] for t in record.turns] == ["stu-default", "T05_research", "T09_career", "stu-default"]
    turn4_text = record.turns[3]["text"]

    resumed = bridge.run_session(
        record=record,
        adapter=adapter,
        get_session_cb=svc._session,
        append_turn_cb=svc._append_turn,
        evidence_public_cb=_evidence_public,
        opening_cb=_opening,
        grade_text_cb=_grade_text,
        record_lock=svc.lock,
        resume_command={"preferred_role_id": "T09_career"},
        dynamic_hitl_gate=round2_gate,
    )
    assert resumed.interrupted is False
    assert len(record.turns) == 6
    role_ids = [t["roleId"] for t in record.turns]
    # Zero consecutive student turns!
    assert all(not (a == "stu-default" and b == "stu-default") for a, b in zip(role_ids, role_ids[1:]))
    assert role_ids[0] == "stu-default"
    assert role_ids[3] == "stu-default"
    assert record.turns[3]["text"] == turn4_text
    assert role_ids[4] == "T09_career"
    assert [t["id"] for t in record.turns] == [f"turn-{i}" for i in range(1, 7)]


def test_swarm_hitl_resume_does_not_duplicate_student_turn(tmp_path):
    """Verify `swarm` HITL interrupt inside `student_peer` never duplicates the student turn on resume."""
    bridge = RoundtableOrchestratorBridge(
        checkpoint_db_path=tmp_path / "swarm_hitl.sqlite3",
        enabled=True,
        topology="swarm",
    )
    adapter = _FakeAdapter(converge_cleanly=False)
    svc = InterviewService(adapter, server_db_path=tmp_path / "swarm_srv.sqlite3", orchestrator_bridge=bridge)

    roles = [
        {"id": "stu-default", "type": "student", "name": "林同学", "expertise": "本科", "knowledgeBoundary": "真实"},
        {"id": "T05_research", "type": "teacher", "name": "周明远", "expertise": "科研", "knowledgeBoundary": "科研"},
        {"id": "T09_career", "type": "teacher", "name": "陈岚", "expertise": "就业", "knowledgeBoundary": "就业"},
    ]
    record = InterviewRecord(
        id="swarm-hitl-1",
        access_id="acc-swarm",
        case_id=None,
        config={
            "major": "软件工程",
            "grade": 3,
            "goal": "Swarm 交接人工确认测试",
            "weeklyHours": 8,
            "maxTurns": 2,
        },
        roles=roles,
        progress={
            "currentTopic": "明确诉求", "coveredTopics": [], "openQuestions": [],
            "remainingTurns": 2, "currentRound": 0, "completedRounds": 0,
        },
    )
    record.engine_session = adapter.new_session(_opening(record.config), ["T05_research", "T09_career"])

    def swarm_gate(ctx: dict[str, Any]) -> Any:
        if ctx["phase"] == "before_swarm_handoff" and ctx["turns_so_far"] == 1:
            return {"prompt": "确认首轮交接导师"}
        return None

    paused = bridge.run_session(
        record=record,
        adapter=adapter,
        get_session_cb=svc._session,
        append_turn_cb=svc._append_turn,
        evidence_public_cb=_evidence_public,
        opening_cb=_opening,
        grade_text_cb=_grade_text,
        record_lock=svc.lock,
        dynamic_hitl_gate=swarm_gate,
    )
    assert paused.interrupted is True
    assert len(record.turns) == 1
    assert record.turns[0]["roleId"] == "stu-default"

    resumed = bridge.run_session(
        record=record,
        adapter=adapter,
        get_session_cb=svc._session,
        append_turn_cb=svc._append_turn,
        evidence_public_cb=_evidence_public,
        opening_cb=_opening,
        grade_text_cb=_grade_text,
        record_lock=svc.lock,
        resume_command={"preferred_role_id": "T09_career"},
        dynamic_hitl_gate=swarm_gate,
    )
    assert resumed.interrupted is False
    assert record.completed_rounds == 2
    assert len(record.turns) == 6
    role_ids = [t["roleId"] for t in record.turns]
    assert role_ids[:3] == ["stu-default", "T09_career", "T05_research"]
    assert all(not (a == "stu-default" and b == "stu-default") for a, b in zip(role_ids, role_ids[1:]))
    assert [t["id"] for t in record.turns] == [f"turn-{i}" for i in range(1, 7)]
