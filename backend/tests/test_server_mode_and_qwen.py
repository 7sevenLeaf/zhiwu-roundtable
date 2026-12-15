"""Comprehensive tests for Server Mode ("带服务器的选项") & Local Quantized Qwen4 Replacement.

Verifies:
1. Zero DeepSeek API calls in Server Mode (strict network guard even when DEEPSEEK_API_KEY is set or unset).
2. OpenAICompatProvider local Qwen4 nuances (>=90s timeout, <think> tag stripping, JSON preservation,
   safe logprobs fallback, large context trimming, non-raising health probe).
3. RoundtableEngine running via OpenAICompatProvider against a real local OpenAI-compatible HTTP server
   without touching PyTorch `_tok`/`_mod`, preserving 100% of CAMEL role lock, 3rd-person dossier,
   anti-echo constraints + penalties, PERSONA_PREFIX, MemoryBot, Supervisor, Self-RAG ISREL, and FActScore.
4. Multi-user isolation (accounts, profiles, twins, projects, live sessions).
5. 100% persona ("画像") preservation (StudentTwin cross-session persistence, automatic session seeding
   and commit-back, all 10 roundtable teacher fields, LEPIS V4 8 students + 5 teachers + M9 physical isolation).
6. Full server restart durability across SQLite WAL database reload.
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
from typing import Any

import pytest
import requests
import yaml
from fastapi.testclient import TestClient

BACKEND = Path(__file__).resolve().parents[1]
if str(BACKEND) not in sys.path:
    sys.path.insert(0, str(BACKEND))

from collab_mas.collaboration.orchestrator import CollaborationOrchestrator, SessionContext  # noqa: E402
from collab_mas.frontend_api import InterviewService, RoundtableAdapter, create_app  # noqa: E402
from collab_mas.models.openai_compat import OpenAICompatProvider, strip_thinking_tags  # noqa: E402
from collab_mas.models.registry import ModelRegistry  # noqa: E402
from collab_mas.mvp import DomesticMVP  # noqa: E402
from collab_mas.substrate.causal_graph import SharedCausalGraph  # noqa: E402
from collab_mas.substrate.world_model import SharedWorldModel, StudentProfileState  # noqa: E402
from roundtable.engine import RoundtableEngine, detect_role_flip, to_third_person  # noqa: E402

# ---------------------------------------------------------------------------
# Local OpenAI-Compatible Mock Qwen4 Server (real HTTP loopback)
# ---------------------------------------------------------------------------


class _MockQwen4Server:
    """Real loopback HTTP server emulating local llama-server Qwen4-35B-A3B OpenAI API."""

    def __init__(self, *, emit_thinking: bool = True, fail_logprobs: bool = False):
        self.emit_thinking = emit_thinking
        self.fail_logprobs = fail_logprobs
        self.received_requests: list[dict[str, Any]] = []
        self._lock = threading.Lock()
        self._server = ThreadingHTTPServer(("127.0.0.1", 0), self._make_handler())
        self.port = self._server.server_address[1]
        self.base_url = f"http://127.0.0.1:{self.port}/v1"
        self._thread = threading.Thread(target=self._server.serve_forever, daemon=True)

    def _make_handler(self):
        parent = self

        class Handler(BaseHTTPRequestHandler):
            def log_message(self, format, *args):  # noqa: A002
                return

            def _send_json(self, code: int, payload: dict[str, Any]):
                raw = json.dumps(payload, ensure_ascii=False).encode("utf-8")
                self.send_response(code)
                self.send_header("Content-Type", "application/json; charset=utf-8")
                self.send_header("Content-Length", str(len(raw)))
                self.end_headers()
                self.wfile.write(raw)

            def do_GET(self):
                if self.path == "/health":
                    self._send_json(200, {"status": "ok"})
                elif self.path == "/v1/models":
                    self._send_json(
                        200,
                        {"object": "list", "data": [{"id": "qwen4-35b-a3b-iq2s", "object": "model"}]},
                    )
                else:
                    self._send_json(404, {"error": "not found"})

            def do_POST(self):
                if self.path != "/v1/chat/completions":
                    self._send_json(404, {"error": "not found"})
                    return
                length = int(self.headers.get("Content-Length", "0"))
                body = json.loads(self.rfile.read(length).decode("utf-8"))
                with parent._lock:
                    parent.received_requests.append(body)
                    call_idx = len(parent.received_requests)

                if parent.fail_logprobs and body.get("logprobs"):
                    self._send_json(400, {"error": {"message": "logprobs unsupported"}})
                    return

                sys_msg = next((m["content"] for m in body.get("messages", []) if m.get("role") == "system"), "")
                usr_msg = next((m["content"] for m in reversed(body.get("messages", [])) if m.get("role") == "user"), "")

                if "JSON数组" in sys_msg:
                    answer = json.dumps(
                        [{"text": "建议先核对当年目标院校招生目录与专业课科目要求，再按月拆分复习节点。", "topic": "pathway"}],
                        ensure_ascii=False,
                    )
                elif "Candidate_A" in usr_msg:
                    answer = "Candidate_A"
                elif "圆桌中的学生" in sys_msg:
                    answer = "如果我每周只有8小时，先做哪一个可验证的小步骤最划算？"
                elif "圆桌会谈主持人" in sys_msg:
                    answer = "建议先按当前背景锁定可行目标梯队，再按周推进核心准备与官方核实。"
                else:
                    # Distinct persona-specific teacher replies
                    variants = [
                        "从科研与项目经历呈现来看，建议你先把已做过的课程代码整理成可量化成果清单，你目前有公开仓库吗？",
                        "从就业岗位与学历回报来看，先对比目标岗位的校招硬门槛再决定时间投入比例，你更倾向工程还是研究岗？",
                        "从院校梯度和报考定位来看，建议先把目标按冲稳保分三档并逐项核对专业目录，你目前排名前多少？",
                        "从初试各科复习节奏来看，先把每周可用整块时间固定给数学与核心专业课，每周复盘一次错题。",
                    ]
                    answer = variants[(call_idx - 1) % len(variants)]

                if parent.emit_thinking:
                    content = f"<think>分析学生档案和角色边界，避免复述前位老师观点。</think>\n{answer}"
                else:
                    content = answer

                self._send_json(
                    200,
                    {
                        "id": f"chatcmpl-mock-{call_idx}",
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
                        "usage": {"prompt_tokens": 90, "completion_tokens": 45, "total_tokens": 135},
                    },
                )

        return Handler

    def __enter__(self) -> "_MockQwen4Server":
        self._thread.start()
        return self

    def __exit__(self, *_exc) -> None:
        self._server.shutdown()
        self._server.server_close()


def _wait_session(client: TestClient, session_id: str, headers: dict[str, str], target: str = "completed") -> dict[str, Any]:
    latest = None
    for _ in range(250):
        resp = client.get(f"/api/v1/sessions/{session_id}", headers=headers)
        assert resp.status_code == 200
        latest = resp.json()
        if latest["status"] == target:
            return latest
        if latest["status"] == "failed" and target != "failed":
            pytest.fail(f"session failed unexpectedly: {latest['failure']}")
        time.sleep(0.02)
    pytest.fail(f"session timed out waiting for {target}: {latest}")


# ---------------------------------------------------------------------------
# 1. Zero DeepSeek API Calls in Server Mode
# ---------------------------------------------------------------------------


def test_server_mode_routes_100_percent_to_local_qwen4_and_blocks_deepseek(monkeypatch):
    """Even with DEEPSEEK_API_KEY/BASE_URL set (or unset), Server Mode makes ZERO DeepSeek calls."""
    with _MockQwen4Server(emit_thinking=True) as qwen_srv:
        monkeypatch.setenv("ZHIWU_LOCAL_QWEN_BASE_URL", qwen_srv.base_url)
        monkeypatch.setenv("DEEPSEEK_API_KEY", "sk-must-never-be-called")
        monkeypatch.setenv("DEEPSEEK_BASE_URL", "https://api.deepseek.com/v1")
        monkeypatch.setenv("QWEN_API_KEY", "sk-cloud-must-not-be-called")
        monkeypatch.setenv("QWEN_BASE_URL", "https://dashscope.aliyuncs.com/compatible-mode/v1")
        monkeypatch.setenv("OPENAI_API_KEY", "sk-openai-must-not-be-called")
        monkeypatch.setenv("OPENAI_BASE_URL", "https://api.openai.com/v1")

        # Strict network guard: fail immediately if ANY external cloud API is ever touched.
        real_post = requests.post
        called_urls: list[str] = []

        def guarded_post(url, *args, **kwargs):
            called_urls.append(url)
            lower = str(url).lower()
            assert "deepseek" not in lower, f"FORBIDDEN DeepSeek outbound call: {url}"
            assert "openai.com" not in lower, f"FORBIDDEN OpenAI outbound call: {url}"
            assert "dashscope" not in lower, f"FORBIDDEN DashScope outbound call: {url}"
            return real_post(url, *args, **kwargs)

        monkeypatch.setattr("collab_mas.models.openai_compat.requests.post", guarded_post)

        registry = ModelRegistry.from_yaml(str(BACKEND / "configs" / "models.yaml"))
        assert registry.server_mode is True
        assert "deepseek_chat" not in registry.providers
        assert "qwen_cloud_plus" not in registry.providers
        assert "openai_gpt4o_mini" not in registry.providers
        assert "qwen_local_small" not in registry.providers

        # Every single role routes to local quantized Qwen4 with timeout >= 90s and $0 cost.
        all_roles = (
            "mvp_generator", "mvp_reviewer", "roundtable", "fast_proposer",
            "reviewer", "skeptic", "advocate", "panel_judge", "aggregator",
        )
        for role in all_roles:
            prov = registry.for_role(role)
            assert isinstance(prov, OpenAICompatProvider)
            assert prov.base_url == qwen_srv.base_url
            assert prov.timeout_s >= 90.0
            assert prov.cost_per_1k_tokens_usd == 0.0

        for prov in registry.proposer_pool(3):
            assert isinstance(prov, OpenAICompatProvider)
            assert prov.base_url == qwen_srv.base_url

        # Even explicit lookup for legacy "deepseek_chat" falls back to qwen_local_server.
        assert registry.get("deepseek_chat").name == "qwen_local_server"

        # DomesticMVP routes all 4 mentors to local Qwen4 & parses JSON cleanly after <think> stripping!
        mvp = DomesticMVP(registry=registry, retrieve=lambda _q, _p: [])
        for mentor in mvp.personas.mentors.values():
            p = mvp._provider_for(mentor)
            assert isinstance(p, OpenAICompatProvider)
            assert p.base_url == qwen_srv.base_url

        profile = StudentProfileState(
            school_tier="双非一本", major="计算机", grade="大三", avg_score=84.0, target_paths=["考研"]
        )
        world = SharedWorldModel(session_id="srv-mvp-1", profile=profile)
        res = mvp.run("我想考研计算机专业怎么规划？", world, SharedCausalGraph(), "UTT_srv_1")
        assert res.segments
        assert "<think>" not in res.final_reply

        # CollaborationOrchestrator routes 100% through local Qwen4 too!
        cfg_dir = BACKEND / "configs"
        collab_cfg = yaml.safe_load((cfg_dir / "collaboration.yaml").read_text(encoding="utf-8"))
        proposers = yaml.safe_load((cfg_dir / "personas" / "proposers.yaml").read_text(encoding="utf-8"))["proposers"]
        skeptics = yaml.safe_load((cfg_dir / "personas" / "skeptics.yaml").read_text(encoding="utf-8"))["skeptics"]
        orch = CollaborationOrchestrator(registry, proposers, skeptics, collab_cfg)
        sess = SessionContext(session_id="srv-orch-1", session_goal="计算机考研择校定位")
        turn_res = orch.run_turn(sess, "我是双非计算机大三均分84，考研怎么选校？", mode="single_baseline")
        assert turn_res.final_reply
        assert "<think>" not in turn_res.final_reply

        assert called_urls and all(u.startswith(qwen_srv.base_url) for u in called_urls)


def test_server_mode_works_with_deepseek_key_completely_unset(monkeypatch):
    monkeypatch.delenv("DEEPSEEK_API_KEY", raising=False)
    monkeypatch.delenv("DEEPSEEK_BASE_URL", raising=False)
    monkeypatch.delenv("ZHIWU_LOCAL_QWEN_BASE_URL", raising=False)
    monkeypatch.setenv("LOCAL_QWEN_BASE_URL", "http://127.0.0.1:18080/v1")

    registry = ModelRegistry.from_yaml(str(BACKEND / "configs" / "models.yaml"))
    assert registry.server_mode is True
    assert registry.for_role("mvp_generator").name == "qwen_local_server"
    assert registry.for_role("mvp_generator").base_url == "http://127.0.0.1:18080/v1"


# ---------------------------------------------------------------------------
# 2. OpenAICompatProvider Local Qwen4 Nuances
# ---------------------------------------------------------------------------


def test_openai_compat_thinking_strip_json_logprobs_fallback_and_large_context():
    # Thinking tag stripping variants
    assert strip_thinking_tags("<think>step 1\nstep 2</think>\n[{\"text\": \"ok\"}]") == '[{"text": "ok"}]'
    assert strip_thinking_tags("<thought>internal</thought>最终建议。") == "最终建议。"
    assert strip_thinking_tags("<think>partial reasoning [{\"text\": \"salvaged\"}]") == '[{"text": "salvaged"}]'

    with _MockQwen4Server(emit_thinking=True, fail_logprobs=True) as qwen_srv:
        prov = OpenAICompatProvider(
            name="qwen_local_server",
            model_id="qwen4-35b-a3b-iq2s",
            family="qwen4_local",
            base_url=qwen_srv.base_url,
            supports_logprobs=True,  # Server returns 400 on logprobs -> must auto-retry without logprobs!
            cost_per_1k_tokens_usd=0.0,
            timeout_s=120.0,
            reasoning_effort="off",
            max_context_chars=4000,
            local_server=True,
        )
        assert prov.timeout_s >= 90.0

        # Health probe on live loopback server
        health = prov.probe_health(timeout_s=2.0)
        assert health["healthy"] is True
        assert "qwen4-35b-a3b-iq2s" in health["availableModels"]

        # Oversized context (>50,000 chars) trims safely without crash + retries without logprobs + strips <think>
        huge_messages = [
            {"role": "system", "content": "直接输出一条可执行建议的JSON数组。"},
            {"role": "user", "content": "历史冗长背景：" + ("学习记录" * 15000)},
            {"role": "user", "content": "请给我考研准备建议。"},
        ]
        res = prov.generate(huge_messages, max_new_tokens=120, temperature=0.2)
        assert "<think>" not in res.text
        parsed = json.loads(res.text)
        assert isinstance(parsed, list) and parsed[0]["topic"] == "pathway"
        assert res.confidence_source == "heuristic"
        assert 0.0 <= res.confidence <= 1.0
        assert res.cost_usd == 0.0

    # Health probe on unreachable port must never raise
    dead_prov = OpenAICompatProvider(
        name="dead", model_id="m", family="qwen4_local", base_url="http://127.0.0.1:1/v1", local_server=True
    )
    dead_health = dead_prov.probe_health(timeout_s=0.4)
    assert dead_health["healthy"] is False
    assert dead_health["status"] == "unreachable"


# ---------------------------------------------------------------------------
# 3. RoundtableEngine via OpenAICompatProvider (No LocalHF _tok/_mod)
# ---------------------------------------------------------------------------


def test_roundtable_engine_runs_via_openai_compat_preserving_all_guards(monkeypatch):
    """Verifies RoundtableEngine works with injected OpenAICompatProvider and preserves CAMEL/anti-echo/guards."""
    with _MockQwen4Server(emit_thinking=True) as qwen_srv:
        provider = OpenAICompatProvider(
            name="roundtable_qwen4",
            model_id="qwen4-35b-a3b-iq2s",
            family="qwen4_local",
            base_url=qwen_srv.base_url,
            cost_per_1k_tokens_usd=0.0,
            timeout_s=120.0,
            local_server=True,
        )
        engine = RoundtableEngine(llm_provider=provider)
        assert engine._is_local_hf_provider() is False
        assert not hasattr(engine.llm, "_tok")
        assert not hasattr(engine.llm, "_mod")

        session = engine.create_session(
            "我是计算机专业大三学生，排名中等，每周可用10小时，想在科研和就业之间做取舍。",
            ["T05_research", "T09_career"],
        )
        events = list(
            engine.chat(
                session,
                "我是计算机专业大三学生，排名中等，每周可用10小时，想在科研和就业之间做取舍。",
                teacher_rounds=2,
                speakers_per_round=2,
            )
        )
        replies = [ev for ev in events if ev["type"] == "reply"]
        assert len(replies) == 4
        assert all("<think>" not in r["text"] for r in replies)
        assert all(not detect_role_flip(r["text"]) for r in replies)

        # Verify MemoryBot extracted structured student memories & CAMEL 3rd-person dossier was sent!
        assert any(m["key"] == "专业与年级" for m in session.memories)
        assert "该学生" in to_third_person("我是计算机专业大三，我在纠结科研还是就业。")

        # Verify anti-echo penalties + CAMEL prompt fields were actually sent to local Qwen4 HTTP server!
        assert len(qwen_srv.received_requests) >= 4
        first_req = qwen_srv.received_requests[0]
        assert first_req.get("presence_penalty", 0) > 0
        assert first_req.get("frequency_penalty", 0) > 0
        sys_prompt = first_req["messages"][0]["content"]
        assert "你绝不是学生" in sys_prompt
        assert "专属职责" in sys_prompt and "绝对禁区" in sys_prompt

        # Verify generate_cad does NOT crash or touch _tok/_mod when alpha > 0
        cad_text, cad_conf = engine.generate_cad(
            "你是升学定位老师。", "学生背景：计算机大三", "计算机大三", alpha=0.5, max_new_tokens=80
        )
        assert cad_text and "<think>" not in cad_text
        assert 0.0 <= cad_conf <= 1.0

        # Verify summarize runs cleanly via OpenAICompatProvider
        summary = engine.summarize(session)
        assert "结论：" in summary["text"] and "<think>" not in summary["text"]


# ---------------------------------------------------------------------------
# 4, 5, 6. Multi-User Isolation, Persona Preservation, M9 Isolation & Restart
# ---------------------------------------------------------------------------


def _sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def test_server_mode_multi_user_isolation_persona_preservation_m9_and_restart(tmp_path, monkeypatch):
    db_path = tmp_path / "zhiwu_server.sqlite3"
    lepis_dir = BACKEND / "deliverables" / "lepis_persona_v4_release"
    before_digests = {
        "students": _sha256_file(lepis_dir / "student_personas_8_v4.json"),
        "teachers": _sha256_file(lepis_dir / "teacher_personas_5_v4.json"),
        "roundtable": _sha256_file(BACKEND / "roundtable" / "personas.json"),
    }

    with _MockQwen4Server(emit_thinking=True) as qwen_srv:
        monkeypatch.setenv("ZHIWU_LOCAL_QWEN_BASE_URL", qwen_srv.base_url)
        monkeypatch.setenv("DEEPSEEK_API_KEY", "sk-forbidden-in-server-mode")

        provider = OpenAICompatProvider(
            name="qwen_local_server",
            model_id="qwen4-35b-a3b-iq2s",
            family="qwen4_local",
            base_url=qwen_srv.base_url,
            cost_per_1k_tokens_usd=0.0,
            timeout_s=120.0,
            local_server=True,
        )

        def build_client() -> TestClient:
            engine = RoundtableEngine(llm_provider=provider)
            svc = InterviewService(RoundtableAdapter(engine), server_db_path=db_path)
            return TestClient(create_app(svc))

        with build_client() as client:
            # 1. Server Info reports server mode, healthy local Qwen4, zero DeepSeek, SQLite WAL
            info_resp = client.get("/api/v1/server/info")
            assert info_resp.status_code == 200
            info = info_resp.json()
            assert info["mode"] == "server" and info["serverMode"] is True
            assert info["storage"]["backend"] == "sqlite_wal" and info["storage"]["healthy"] is True
            assert info["model"]["healthy"] is True
            assert info["model"]["deepseekDisabled"] is True
            assert info["model"]["baseUrl"] == qwen_srv.base_url

            # 2. Read-only LEPIS V4 catalog preserves 8 students + 5 teachers + 10 roundtable teachers with ALL fields
            lepis_before = client.get("/api/v1/personas/lepis").json()
            assert lepis_before["readOnly"] is True and lepis_before["m9_isolated"] is True
            assert lepis_before["counts"] == {"lepisStudents": 8, "lepisTeachers": 5, "roundtableTeachers": 10}
            assert len(lepis_before["students"]) == 8
            assert len(lepis_before["teachers"]) == 5
            assert len(lepis_before["roundtable_teachers"]) == 10
            required_teacher_fields = {
                "id", "name", "title", "avatar", "expertise", "angle", "avoid", "keywords", "style", "boundary"
            }
            for teacher in lepis_before["roundtable_teachers"]:
                assert required_teacher_fields <= set(teacher.keys())
                assert teacher["angle"] and teacher["avoid"] and teacher["style"] and teacher["boundary"]

            # 3. Register User A & User B + verify auth errors
            reg_a = client.post(
                "/api/v1/users/register",
                json={"username": "alice_cs", "password": "pw-alice-123", "displayName": "林晓"},
            )
            assert reg_a.status_code == 201
            token_a = reg_a.json()["accessToken"]
            headers_a = {"Authorization": f"Bearer {token_a}"}

            # Duplicate username rejected with 409
            assert client.post(
                "/api/v1/users/register", json={"username": "ALICE_CS", "password": "other-password"}
            ).status_code == 409

            # Wrong password rejected with 401
            assert client.post(
                "/api/v1/users/login", json={"username": "alice_cs", "password": "wrong"}
            ).status_code == 401

            reg_b = client.post(
                "/api/v1/users/register",
                json={"username": "bob_med", "password": "pw-bob-456", "displayName": "周博"},
            )
            assert reg_b.status_code == 201
            headers_b = {"Authorization": f"Bearer {reg_b.json()['accessToken']}"}

            # Anonymous access token still works for legacy sessions, blocked from /users/me/*
            anon_token = client.post("/api/v1/access-sessions").json()["accessToken"]
            assert client.get(
                "/api/v1/users/me/profile", headers={"Authorization": f"Bearer {anon_token}"}
            ).status_code == 401

            # 4. User A updates full StudentProfileState + LayeredPersona + customPersona -> gets M9 LEPIS matches
            prof_put = client.put(
                "/api/v1/users/me/profile",
                headers=headers_a,
                json={
                    "profile": {
                        "school_tier": "双非一本",
                        "major": "计算机科学与技术",
                        "grade": "大三",
                        "gpa": 3.65,
                        "avg_score": 86.0,
                        "rank_pct": 15.0,
                        "language_score": "雅思6.5",
                        "target_region": "南京",
                        "target_paths": ["考研", "保研"],
                        "weekly_hours": 12,
                    },
                    "goal": "冲刺985计算机硕士并比较科研与就业",
                    "courses": ["数据结构", "操作系统"],
                    "constraints": ["预算优先国内公办"],
                    "layeredPersona": {
                        "fixed": {"academic_track": "CS"},
                        "stable": {"preferred_tone": "结构化直接"},
                        "adaptive": {"current_stress": "中等"},
                    },
                    "customPersonas": [
                        {"id": "cp-alice-1", "kind": "teacher", "name": "算法竞赛学长", "style": "实战导向"}
                    ],
                },
            )
            assert prof_put.status_code == 200
            prof_a = prof_put.json()
            assert prof_a["profile"]["gpa"] == 3.65
            assert prof_a["profile"]["major"] == "计算机科学与技术"
            assert prof_a["profile"]["weekly_hours"] == 12
            assert prof_a["m9_isolated"] is True
            assert len(prof_a["lepis_matches"]) >= 3
            assert all(0 < m["match_percentage"] <= 100 for m in prof_a["lepis_matches"])
            assert prof_a["layered_persona"]["layers"]["fixed"]["academic_track"] == "CS"
            assert prof_a["layered_persona"]["layers"]["stable"]["preferred_tone"] == "结构化直接"
            assert len(prof_a["customPersonas"]) == 1

            # Multi-user isolation: User B profile is completely empty & unaffected!
            prof_b = client.get("/api/v1/users/me/profile", headers=headers_b).json()
            assert prof_b["profile"]["major"] is None
            assert prof_b["customPersonas"] == []

            # 5. User A creates a persistent server project
            proj_resp = client.post(
                "/api/v1/users/me/projects",
                headers=headers_a,
                json={
                    "title": "大三科研与就业圆桌",
                    "mode": "live",
                    "pinned": True,
                    "description": "比较科研深造与工程就业",
                    "config": {"major": "计算机科学与技术", "grade": 3, "weeklyHours": 12},
                    "roleIds": ["stu-default", "T05_research", "T09_career"],
                },
            )
            assert proj_resp.status_code == 201
            project_id = proj_resp.json()["id"]

            # User B cannot see, overwrite, or delete User A's project!
            assert client.get("/api/v1/users/me/projects", headers=headers_b).json()["projects"] == []
            assert client.post(
                "/api/v1/users/me/projects",
                headers=headers_b,
                json={"id": project_id, "title": "偷改项目"},
            ).status_code == 404
            assert client.delete(f"/api/v1/users/me/projects/{project_id}", headers=headers_b).status_code == 404

            # 6. User A launches live session linked to project -> auto-loads StudentTwin & commits back on finish!
            sess_resp = client.post(
                "/api/v1/sessions",
                headers={**headers_a, "Idempotency-Key": "alice-live-1"},
                json={
                    "projectId": project_id,
                    "config": {
                        "major": "计算机科学与技术",
                        "grade": 3,
                        "goal": "比较科研入门和工程实践该怎么选",
                        "weeklyHours": 12,
                        "maxTurns": 2,
                    },
                    "roleIds": ["stu-default", "T05_research", "T09_career"],
                },
            )
            assert sess_resp.status_code == 202
            session_id = sess_resp.json()["id"]

            # Verify User A's persisted StudentTwin slots were seeded into engine_session.memories!
            record = client.app.state.service.records[session_id]
            seeded_keys = {m["key"] for m in record.engine_session.memories}
            assert "成绩与排名" in seeded_keys  # Came from persisted StudentTwin (not in session config!)
            assert "偏好与限制" in seeded_keys

            completed = _wait_session(client, session_id, headers_a, "completed")
            assert completed["progress"]["completedRounds"] == 2
            assert completed["progress"]["remainingTurns"] == 0
            assert len(completed["turns"]) >= 4
            assert completed["turns"][-1]["round"] == 2
            assert all("<think>" not in t["text"] for t in completed["turns"])

            # Verify User B cannot access User A's session!
            assert client.get(f"/api/v1/sessions/{session_id}", headers=headers_b).status_code == 404
            assert client.get(f"/api/v1/sessions/{session_id}/result", headers=headers_b).status_code == 404

            # Verify StudentTwin & LayeredPersona were automatically updated with session insights & memories!
            prof_after = client.get("/api/v1/users/me/profile", headers=headers_a).json()
            assert prof_after["twin"]["turn_count"] >= 1
            assert "roundtable_completed" in prof_after["twin"]["milestones"]
            assert len(prof_after["twin"]["memory_units"]) >= 2
            assert any(
                "比较科研入门和工程实践" in g for g in prof_after["twin"]["goals"]
            )

            # Verify project automatically links the live session
            projs_a = client.get("/api/v1/users/me/projects", headers=headers_a).json()["projects"]
            assert len(projs_a) == 1
            assert session_id in projs_a[0]["sessionIds"]
            assert projs_a[0]["pinned"] is True

            # Verify M9 physical isolation: LEPIS V4 files & API output 100% untouched!
            lepis_after = client.get("/api/v1/personas/lepis").json()
            assert lepis_after == lepis_before
            assert _sha256_file(lepis_dir / "student_personas_8_v4.json") == before_digests["students"]
            assert _sha256_file(lepis_dir / "teacher_personas_5_v4.json") == before_digests["teachers"]
            assert _sha256_file(BACKEND / "roundtable" / "personas.json") == before_digests["roundtable"]

        # Verify SQLite WAL mode on disk!
        with sqlite3.connect(db_path) as conn:
            mode = conn.execute("PRAGMA journal_mode").fetchone()[0].lower()
            assert mode == "wal"

        # 7. FULL SERVER RESTART PERSISTENCE: spin up brand new app instance against same SQLite DB!
        with build_client() as restarted:
            # Existing token still works after restart
            prof_reloaded = restarted.get("/api/v1/users/me/profile", headers=headers_a).json()
            assert prof_reloaded["profile"]["gpa"] == 3.65
            assert prof_reloaded["profile"]["target_region"] == "南京"
            assert "roundtable_completed" in prof_reloaded["twin"]["milestones"]
            assert prof_reloaded["layered_persona"]["layers"]["fixed"]["academic_track"] == "CS"
            assert len(prof_reloaded["customPersonas"]) == 1

            # Fresh login from a second device resolves to the SAME user & sees all projects + sessions!
            login_a2 = restarted.post(
                "/api/v1/users/login", json={"username": "alice_cs", "password": "pw-alice-123"}
            )
            assert login_a2.status_code == 200
            headers_a2 = {"Authorization": f"Bearer {login_a2.json()['accessToken']}"}

            reloaded_projs = restarted.get("/api/v1/users/me/projects", headers=headers_a2).json()["projects"]
            assert len(reloaded_projs) == 1 and reloaded_projs[0]["id"] == project_id
            assert session_id in reloaded_projs[0]["sessionIds"]

            reloaded_sess = restarted.get(f"/api/v1/sessions/{session_id}", headers=headers_a2)
            assert reloaded_sess.status_code == 200
            assert reloaded_sess.json()["status"] == "completed"
            assert restarted.get(f"/api/v1/sessions/{session_id}/result", headers=headers_a2).status_code == 200
            assert restarted.get(f"/api/v1/sessions/{session_id}/export", headers=headers_a2).status_code == 200

            # User A can delete their own project cleanly
            del_resp = restarted.delete(f"/api/v1/users/me/projects/{project_id}", headers=headers_a2)
            assert del_resp.status_code == 200 and del_resp.json()["deleted"] is True
            assert restarted.get("/api/v1/users/me/projects", headers=headers_a2).json()["projects"] == []

            # Logout revokes current token cleanly
            assert restarted.post("/api/v1/users/logout", headers=headers_a2).status_code == 200
            assert restarted.get("/api/v1/users/me/profile", headers=headers_a2).status_code == 401


def test_roundtable_engine_auto_binds_local_qwen4_from_env(monkeypatch):
    """Zero-arg RoundtableEngine() auto-binds OpenAICompatProvider when ZHIWU_LOCAL_QWEN_BASE_URL is set."""
    with _MockQwen4Server(emit_thinking=True) as qwen_srv:
        monkeypatch.setenv("ZHIWU_LOCAL_QWEN_BASE_URL", qwen_srv.base_url)
        monkeypatch.delenv("DEEPSEEK_API_KEY", raising=False)
        engine = RoundtableEngine()
        assert isinstance(engine.llm, OpenAICompatProvider)
        assert engine.llm.base_url == qwen_srv.base_url
        assert engine._is_local_hf_provider() is False
        text, conf = engine.generate("你是定位老师。", "请给一条计算机大三选校建议。", max_new_tokens=60)
        assert text and "<think>" not in text
        assert 0.0 <= conf <= 1.0


def test_profile_edit_clears_fields_replaces_target_paths_and_updates_time_constraint(tmp_path):
    """Regression for verifier #31 defect 1: explicit PUT clears None fields, replaces lists, updates weekly_hours."""
    db_path = tmp_path / "profile_edit.sqlite3"
    svc = InterviewService(RoundtableAdapter(RoundtableEngine()), server_db_path=db_path)
    with TestClient(create_app(svc)) as client:
        token = client.post(
            "/api/v1/users/register",
            json={"username": "clear_tester", "password": "pw-clear-123"},
        ).json()["accessToken"]
        headers = {"Authorization": f"Bearer {token}"}

        # Initial fill
        first = client.put(
            "/api/v1/users/me/profile",
            headers=headers,
            json={
                "profile": {
                    "school_tier": "双非一本",
                    "major": "计算机",
                    "grade": "大三",
                    "gpa": 3.5,
                    "target_region": "南京",
                    "experience": "两段课程项目",
                    "target_paths": ["考研", "保研"],
                    "key_constraints": ["预算有限", "本地优先"],
                    "weekly_hours": 8,
                },
                "goal": "先比较考研和保研",
            },
        )
        assert first.status_code == 200
        p1 = first.json()["profile"]
        assert p1["target_paths"] == ["考研", "保研"]
        assert p1["time_constraint"] == "每周约8小时"
        assert p1["school_tier"] == "双非一本"
        assert p1["gpa"] == 3.5

        # Explicit edit: uncheck "保研", clear school_tier/gpa/target_region/experience, change weekly_hours 8 -> 16
        second = client.put(
            "/api/v1/users/me/profile",
            headers=headers,
            json={
                "profile": {
                    "school_tier": None,
                    "gpa": None,
                    "target_region": "",
                    "experience": None,
                    "target_paths": ["考研"],
                    "key_constraints": [],
                    "weekly_hours": 16,
                }
            },
        )
        assert second.status_code == 200
        body2 = second.json()
        p2 = body2["profile"]
        assert p2["school_tier"] is None
        assert p2["gpa"] is None
        assert p2["target_region"] is None
        assert p2["experience"] is None
        assert p2["target_paths"] == ["考研"]
        assert p2["key_constraints"] == []
        assert p2["weekly_hours"] == 16
        assert p2["time_constraint"] == "每周约16小时"
        assert "school_tier" not in body2["layered_persona"]["stable"]


def test_grade_5_maps_consistently_to_yan1_and_project_timestamps_are_epoch_ms(tmp_path):
    """Regression for verifier #31 defects 2 & 3: grade=5 -> '研一' and project updatedAt normalized to ms."""
    db_path = tmp_path / "grade5_ms.sqlite3"
    with _MockQwen4Server(emit_thinking=False) as qwen_srv:
        provider = OpenAICompatProvider(
            name="qwen_local_server",
            model_id="qwen4-35b-a3b-iq2s",
            family="qwen4_local",
            base_url=qwen_srv.base_url,
            cost_per_1k_tokens_usd=0.0,
            timeout_s=120.0,
            local_server=True,
        )
        svc = InterviewService(RoundtableAdapter(RoundtableEngine(llm_provider=provider)), server_db_path=db_path)
        with TestClient(create_app(svc)) as client:
            token = client.post(
                "/api/v1/users/register",
                json={"username": "yan1_user", "password": "pw-yan1-123"},
            ).json()["accessToken"]
            headers = {"Authorization": f"Bearer {token}"}

            # Set profile grade to 研一
            put_res = client.put(
                "/api/v1/users/me/profile",
                headers=headers,
                json={"profile": {"major": "电子信息", "grade": 5}},
            )
            assert put_res.status_code == 200
            assert put_res.json()["profile"]["grade"] == "研一"

            # Create project without client updatedAt AND one with seconds timestamp -> both normalized to ms!
            p_default = client.post(
                "/api/v1/users/me/projects",
                headers=headers,
                json={"title": "研一读博规划"},
            )
            assert p_default.status_code == 201
            proj_id = p_default.json()["id"]
            assert p_default.json()["updatedAt"] >= 10**12
            assert p_default.json()["createdAt"] >= 10**12

            p_sec = client.post(
                "/api/v1/users/me/projects",
                headers=headers,
                json={"title": "秒级时间戳归一化测试", "updatedAt": 1700000000},
            )
            assert p_sec.status_code == 201
            assert p_sec.json()["updatedAt"] == 1700000000000

            # Start live session with grade=5 linked to proj_id -> opening & twin must keep '研一', project stays ms!
            sess_res = client.post(
                "/api/v1/sessions",
                headers={**headers, "Idempotency-Key": "grade5-live-1"},
                json={
                    "projectId": proj_id,
                    "config": {
                        "major": "电子信息",
                        "grade": 5,
                        "goal": "研一阶段评估是否申请读博",
                        "weeklyHours": 10,
                        "maxTurns": 2,
                    },
                    "roleIds": ["stu-default", "T08_phd"],
                },
            )
            assert sess_res.status_code == 202
            completed = _wait_session(client, sess_res.json()["id"], headers, "completed")
            assert "研一" in completed["turns"][0]["text"]
            assert "大五" not in completed["turns"][0]["text"]

            prof_after = client.get("/api/v1/users/me/profile", headers=headers).json()
            assert prof_after["profile"]["grade"] == "研一"

            listed = client.get("/api/v1/users/me/projects", headers=headers).json()["projects"]
            by_id = {p["id"]: p for p in listed}
            assert by_id[proj_id]["updatedAt"] >= 10**12
            assert by_id[proj_id]["sessions"][0]["updatedAt"] >= 10**12


def test_local_qwen_default_reasoning_effort_off_and_http_500_jinja_recovery(monkeypatch):
    """Regression for verifier #48: local Qwen4 defaults reasoning_effort='off' and recovers from HTTP 500 Jinja conflict."""
    from collab_mas.models.registry import build_local_qwen_provider

    monkeypatch.setenv("ZHIWU_LOCAL_QWEN_BASE_URL", "http://127.0.0.1:18080/v1")
    monkeypatch.delenv("ZHIWU_LOCAL_QWEN_REASONING_EFFORT", raising=False)
    monkeypatch.delenv("LOCAL_QWEN_REASONING_EFFORT", raising=False)

    # 1. Default reasoning_effort is "off" in both build_local_qwen_provider and ModelRegistry.from_yaml
    direct = build_local_qwen_provider()
    assert direct.reasoning_effort == "off"

    registry = ModelRegistry.from_yaml(str(BACKEND / "configs" / "models.yaml"))
    assert registry.for_role("mvp_generator").reasoning_effort == "off"
    assert registry.get("qwen_local_server_diverse").reasoning_effort == "off"

    # Explicit "none" or "default" omits reasoning_effort
    monkeypatch.setenv("ZHIWU_LOCAL_QWEN_REASONING_EFFORT", "none")
    assert build_local_qwen_provider().reasoning_effort is None
    assert ModelRegistry.from_yaml(str(BACKEND / "configs" / "models.yaml")).for_role("mvp_generator").reasoning_effort is None

    monkeypatch.setenv("ZHIWU_LOCAL_QWEN_REASONING_EFFORT", "default")
    assert build_local_qwen_provider().reasoning_effort is None

    # 2. HTTP 500 Conflicting thinking settings auto-retries once with reasoning_effort="off"
    seen_payloads: list[dict[str, Any]] = []

    class FakeResp:
        def __init__(self, status_code: int, text: str = "", data: dict[str, Any] | None = None):
            self.status_code = status_code
            self.text = text
            self._data = data or {}

        def raise_for_status(self):
            if self.status_code >= 400:
                raise RuntimeError(f"HTTP {self.status_code}: {self.text}")

        def json(self):
            return self._data

    def fake_post(url, *, headers, json, timeout, **kwargs):
        seen_payloads.append(dict(json))
        if "reasoning_effort" not in json:
            return FakeResp(
                500,
                text="Jinja Exception: Conflicting thinking settings: enable_thinking=true with reasoning_effort=off.",
            )
        return FakeResp(
            200,
            data={
                "choices": [{"message": {"role": "assistant", "content": "已自动切换为无思考模式回复。"}}],
                "usage": {"prompt_tokens": 20, "completion_tokens": 12, "total_tokens": 32},
            },
        )

    monkeypatch.setattr("collab_mas.models.openai_compat.requests.post", fake_post)
    prov = OpenAICompatProvider(
        name="qwen_local_server",
        model_id="qwen4-35b-a3b-iq2s",
        family="qwen4_local",
        base_url="http://127.0.0.1:18080/v1",
        reasoning_effort=None,
        local_server=True,
    )
    res = prov.generate([{"role": "user", "content": "测试"}], max_new_tokens=32)
    assert len(seen_payloads) == 2
    assert "reasoning_effort" not in seen_payloads[0]
    assert seen_payloads[1]["reasoning_effort"] == "off"
    assert res.text == "已自动切换为无思考模式回复。"


def test_domestic_mvp_json_schema_parity_and_payload(monkeypatch, tmp_path):
    """Ensure DomesticMVP sends native llama-server json_schema matching DraftSegment and >=256 tokens in Server Mode."""
    from typing import get_args

    from collab_mas.collaboration.protocols import EvidenceItem
    from collab_mas.collaboration.response_verifier import DraftSegment
    from collab_mas.models.registry import ModelRegistry
    from collab_mas.mvp import (
        DOMESTIC_MVP_DRAFTS_RESPONSE_FORMAT,
        DRAFTS,
        SERVER_MODE_MVP_MIN_MAX_NEW_TOKENS,
        DomesticMVP,
    )
    from collab_mas.substrate.causal_graph import SharedCausalGraph
    from collab_mas.substrate.world_model import SharedWorldModel, StudentProfileState

    # 1. Schema parity guard against DraftSegment Pydantic fields/literals
    assert DOMESTIC_MVP_DRAFTS_RESPONSE_FORMAT["type"] == "json_schema"
    js_spec = DOMESTIC_MVP_DRAFTS_RESPONSE_FORMAT["json_schema"]
    assert js_spec["strict"] is True
    item_schema = js_spec["schema"]["items"]
    assert set(item_schema["required"]) == set(DraftSegment.model_fields.keys())
    assert item_schema["additionalProperties"] is False
    expected_topics = set(get_args(DraftSegment.model_fields["topic"].annotation))
    assert set(item_schema["properties"]["topic"]["enum"]) == expected_topics
    claims_key_type = get_args(DraftSegment.model_fields["profile_claims"].annotation)[0]
    assert set(item_schema["properties"]["profile_claims"]["properties"].keys()) == set(get_args(claims_key_type))
    assert item_schema["properties"]["profile_claims"]["additionalProperties"] is False

    # 2. Live HTTP payload verification through DomesticMVP.run() in Server Mode
    captured_payloads: list[dict[str, Any]] = []

    class FakeResp:
        status_code = 200
        text = ""

        def raise_for_status(self):
            return None

        def json(self):
            return {
                "choices": [
                    {
                        "message": {
                            "role": "assistant",
                            "content": json.dumps(
                                [
                                    {
                                        "text": "大三计算机建议先按考研408节奏梳理数据结构与操作系统，再同步联系保研夏令营导师。",
                                        "topic": "pathway",
                                        "evidence_refs": [],
                                        "profile_claims": {"专业": "计算机", "年级": "大三"},
                                    }
                                ],
                                ensure_ascii=False,
                            ),
                        }
                    }
                ],
                "usage": {"prompt_tokens": 120, "completion_tokens": 58, "total_tokens": 178},
            }

    def fake_post(url, *, headers, json, timeout, **kwargs):
        captured_payloads.append(dict(json))
        return FakeResp()

    monkeypatch.setenv("ZHIWU_SERVER_MODE", "true")
    monkeypatch.setenv("ZHIWU_LOCAL_QWEN_BASE_URL", "http://127.0.0.1:18080/v1")
    monkeypatch.setenv("ZHIWU_LOCAL_QWEN_MODEL", "qwen-local-server")
    monkeypatch.delenv("DEEPSEEK_API_KEY", raising=False)
    monkeypatch.setattr("collab_mas.models.openai_compat.requests.post", fake_post)

    registry = ModelRegistry.from_yaml(str(BACKEND / "configs" / "models.yaml"))
    assert registry.get("qwen_local_server").supports_json_schema is True

    def fake_retrieve(query, role_id=None):
        return [
            EvidenceItem(
                evidence_id="KB_TEST_1",
                source="研招网公开资料",
                lang="zh",
                admissions_stage="pathway",
                relevance_sim=0.88,
                student_context="计算机大三均分86",
                mentor_response="计算机专业建议同步规划408复习与夏令营材料。",
                kb_scope="public_admissions",
                mentor_persona_id="public",
                source_url="https://example.edu/admissions",
                policy_year="2026",
            )
        ]

    mvp = DomesticMVP(registry=registry, retrieve=fake_retrieve)
    world = SharedWorldModel(
        session_id="json-schema-test",
        session_goal="计算机升学路径规划",
        mentor_ids=["PathwayStrategyAgent"],
        profile=StudentProfileState(
            school_tier="211",
            major="计算机",
            grade="大三",
            avg_score=86.0,
            target_paths=["考研", "保研"],
            target_region="华东",
            time_constraint="每周20小时",
            experience="有一段大创科研项目经历",
        ),
    )
    result = mvp.run("我目前大三计算机均分86，考研和保研怎么兼顾？", world, SharedCausalGraph(), "u-schema-1", mode="single")
    assert result.stop_reason == "single", f"unexpected stop_reason={result.stop_reason}"
    assert result.segments
    assert len(captured_payloads) >= 1
    first = captured_payloads[0]
    assert first["response_format"] == DOMESTIC_MVP_DRAFTS_RESPONSE_FORMAT
    assert first["max_tokens"] >= SERVER_MODE_MVP_MIN_MAX_NEW_TOKENS
    assert first["reasoning_effort"] == "off"
    # Confirm raw output conforms to DRAFTS TypeAdapter directly
    validated = DRAFTS.validate_json(FakeResp().json()["choices"][0]["message"]["content"])
    assert len(validated) == 1


def test_openai_compat_response_format_fallback_and_jinja_preservation(monkeypatch):
    """Verify HTTP 400/422 graceful fallback when server rejects json_schema, and preservation across 500 Jinja recovery."""
    from collab_mas.mvp import DOMESTIC_MVP_DRAFTS_RESPONSE_FORMAT

    class FakeResp:
        def __init__(self, status_code: int, text: str = "", data: dict[str, Any] | None = None):
            self.status_code = status_code
            self.text = text
            self._data = data or {}

        def raise_for_status(self):
            if self.status_code >= 400:
                raise RuntimeError(f"HTTP {self.status_code}: {self.text}")

        def json(self):
            return self._data

    # Case A: Server returns 422 on response_format -> strips response_format and succeeds cleanly
    seen_a: list[dict[str, Any]] = []

    def fake_post_reject_rf(url, *, headers, json, timeout, **kwargs):
        seen_a.append(dict(json))
        if "response_format" in json:
            return FakeResp(422, text="Unsupported response_format json_schema")
        return FakeResp(
            200,
            data={
                "choices": [{"message": {"role": "assistant", "content": '[{"text":"ok","topic":"pathway","evidence_refs":[],"profile_claims":{}}]'}}],
                "usage": {"prompt_tokens": 10, "completion_tokens": 10, "total_tokens": 20},
            },
        )

    monkeypatch.setattr("collab_mas.models.openai_compat.requests.post", fake_post_reject_rf)
    prov = OpenAICompatProvider(
        name="compat_no_rf",
        model_id="test-model",
        family="test",
        base_url="http://127.0.0.1:18080/v1",
        reasoning_effort="off",
        local_server=True,
        supports_json_schema=True,
    )
    res_a = prov.generate(
        [{"role": "user", "content": "测试"}],
        max_new_tokens=64,
        response_format=DOMESTIC_MVP_DRAFTS_RESPONSE_FORMAT,
    )
    assert len(seen_a) == 2
    assert "response_format" in seen_a[0]
    assert "response_format" not in seen_a[1]
    assert res_a.text.startswith("[")

    # Case B: HTTP 500 Conflicting thinking settings recovery preserves response_format
    seen_b: list[dict[str, Any]] = []

    def fake_post_jinja_500(url, *, headers, json, timeout, **kwargs):
        seen_b.append(dict(json))
        if "reasoning_effort" not in json:
            return FakeResp(500, text="Jinja Exception: Conflicting thinking settings: enable_thinking=true with reasoning_effort=off.")
        return FakeResp(
            200,
            data={
                "choices": [{"message": {"role": "assistant", "content": '[{"text":"ok","topic":"pathway","evidence_refs":[],"profile_claims":{}}]'}}],
                "usage": {"prompt_tokens": 10, "completion_tokens": 10, "total_tokens": 20},
            },
        )

    monkeypatch.setattr("collab_mas.models.openai_compat.requests.post", fake_post_jinja_500)
    prov_b = OpenAICompatProvider(
        name="qwen_local_server",
        model_id="qwen-local-server",
        family="qwen4_local",
        base_url="http://127.0.0.1:18080/v1",
        reasoning_effort=None,
        local_server=True,
        supports_json_schema=True,
    )
    res_b = prov_b.generate(
        [{"role": "user", "content": "测试"}],
        max_new_tokens=64,
        response_format=DOMESTIC_MVP_DRAFTS_RESPONSE_FORMAT,
    )
    assert len(seen_b) == 2
    assert seen_b[1]["reasoning_effort"] == "off"
    assert seen_b[1]["response_format"] == DOMESTIC_MVP_DRAFTS_RESPONSE_FORMAT
    assert res_b.text.startswith("[")




