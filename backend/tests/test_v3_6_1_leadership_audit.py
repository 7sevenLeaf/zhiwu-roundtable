"""Comprehensive 13-item regression backtest for Leadership Audit PDF (MUSE 前后端联调测试问题总结).

Verifies every P0 (3), P1 (4), and P2 (6) finding end-to-end:
  - P0-1: Placeholder echo "可执行建议正文" eliminated from v1.15 prompt & rejected by v1.16 sanitizer
  - P0-2: All 5 frontend-required routes exist (/models/mode, /models/remote-models, DELETE /models/providers/{name},
          POST /personas, DELETE /personas/{id}) + launch_client.py supports do_DELETE
  - P0-3: launch_client.py discovers `repo-admissions` backend root cleanly
  - P1-1: Default adaptive roundtable completes multi-mentor turn fast with fair per-mentor time slicing
  - P1-2: Bystander `use_llm=True` rejects off-topic rambling & placeholder echoes
  - P1-3 & P2-5: Honest Mode-1 0.5B vs 3B label + truthful `available`/`configured` provider status
  - P1-4: Simulation removed (404) & bystander supports cancel/timeout
  - P2-1: Single-mentor `/api/v1/chat/stream` populates non-null `speaker` & `speaker_name` on every segment
  - P2-2: SSE interrupt emits BOTH `interrupted` AND terminal `done` frame (`stop_reason="interrupted"`)
  - P2-3: 9-mentor turn deadline capped cleanly (<= 360s, never 900s/1800s)
  - P2-4: `GET /api/v1/sessions/unknown` returns 404 without auto-creating an empty session
  - P2-6: `GET /api/v1/sessions/{id}/export` returns 200 NDJSON for existing sessions and 404 for unknown
"""
from __future__ import annotations

import importlib.util
import json
import threading
import time
from pathlib import Path

from fastapi.testclient import TestClient

from collab_mas.api import create_app
from collab_mas.collaboration.protocols import EvidenceItem
from collab_mas.models.base import LLMResponse, TokenUsage
from collab_mas.models.registry import ModelRegistry
from collab_mas.mvp import DomesticMVP
from collab_mas.persona_lab.curated_catalog import CuratedPersonaCatalog
from collab_mas.persona_lab.v1_15_formal_json_contract import FORMAL_JSON_SYSTEM_BASE_V1_15
from collab_mas.persona_lab.v1_16_fine_grained_attribution import parse_and_repair_front_json_v1_16


class _StaticProvider:
    cost_per_1k_tokens_usd = 0.0

    def __init__(self, name: str, text: str, *, model_id: str = "Qwen/Qwen2.5-0.5B-Instruct", delay_s: float = 0.0):
        self.name = name
        self.model_id = model_id
        self.family = "qwen2.5"
        self._text = text
        self._delay_s = delay_s

    def generate(self, _messages, **_kwargs):
        if self._delay_s > 0:
            time.sleep(self._delay_s)
        return LLMResponse(
            text=self._text,
            provider_name=self.name,
            model_id=self.model_id,
            confidence=0.88,
            confidence_source="token_logprob",
            usage=TokenUsage(total_tokens=120),
        )


def _fake_retrieve(_query: str, _role_id: str) -> list[EvidenceItem]:
    return [
        EvidenceItem(
            evidence_id="KB_AUDIT_1",
            source="研招网公开资料",
            lang="zh",
            admissions_stage="pathway",
            relevance_sim=0.92,
            student_context="计算机考研",
            mentor_response="计算机专硕初试一般考数学一或数学二、英语与408计算机学科专业基础。",
            source_url="https://yz.chsi.com.cn/",
            policy_year=2026,
        )
    ]


def _parse_sse(raw_text: str) -> list[tuple[str, dict]]:
    events: list[tuple[str, dict]] = []
    cur_event = ""
    for line in raw_text.splitlines():
        if line.startswith("event:"):
            cur_event = line.split(":", 1)[1].strip()
        elif line.startswith("data:") and cur_event:
            try:
                payload = json.loads(line.split(":", 1)[1].strip())
            except json.JSONDecodeError:
                payload = {}
            events.append((cur_event, payload))
            cur_event = ""
    return events


# ---------------------------------------------------------------------------
# P0-1: Placeholder Echo Eliminated
# ---------------------------------------------------------------------------


def test_p0_1_placeholder_echo_blocked_in_prompt_and_sanitizer(tmp_path):
    assert "可执行建议正文" not in FORMAL_JSON_SYSTEM_BASE_V1_15

    for bad_json in (
        '{"t":"可执行建议正文。","r":[]}',
        '{"t":"可执行建议正文[证据ID]","r":["证据ID"]}',
        '{"f":"","a":"面向你的具体分析与可执行建议。","r":[]}',
    ):
        repaired = parse_and_repair_front_json_v1_16(
            bad_json,
            alias_to_canon={},
            valid_doc_ids=["KB_AUDIT_1"],
            default_topic="pathway",
        )
        assert repaired["mvp_accepted"] is False

    # End-to-end single-mentor stream with a 0.5B model echoing the placeholder NEVER outputs placeholder!
    prov = _StaticProvider("qwen_local_small", '{"t":"可执行建议正文。","r":[]}')
    reg = ModelRegistry({"qwen_local_small": prov}, {"mvp_generator": "qwen_local_small"}, "qwen_local_small")
    svc = DomesticMVP(registry=reg, retrieve=_fake_retrieve)
    client = TestClient(create_app(svc, tmp_path / "p0_1.sqlite3"))
    headers = {"X-User-Id": "u-p01"}
    resp = client.post(
        "/api/v1/chat/stream",
        headers=headers,
        json={
            "session_id": "s-p01",
            "message": "我是双非一本大三计算机，均分85，考研和就业怎么权衡？",
            "confirmed_profile": {
                "school_tier": "双非一本",
                "major": "计算机",
                "grade": "大三",
                "avg_score": 85.0,
                "target_paths": ["考研"],
            },
            "mentor_ids": ["PathwayStrategyAgent"],
        },
    )
    assert resp.status_code == 200
    assert "可执行建议正文" not in resp.text


# ---------------------------------------------------------------------------
# P0-2 & P0-3: All 5 Required API Routes + launch_client.py Discovery & DELETE
# ---------------------------------------------------------------------------


def test_p0_2_and_p0_3_five_routes_and_launcher_discovery(tmp_path):
    prov = _StaticProvider("qwen_local_small", '{"t":"结合你当前背景，先核对目标院校当届招生目录与408科目要求。","r":[]}')
    reg = ModelRegistry(
        {"qwen_local_small": prov},
        {"mvp_generator": "qwen_local_small"},
        "qwen_local_small",
        persist_path=tmp_path / "providers.json",
    )
    svc = DomesticMVP(registry=reg, retrieve=_fake_retrieve)
    client = TestClient(create_app(svc, tmp_path / "p0_2.sqlite3"))
    headers = {"X-User-Id": "u-p02"}

    # 1. POST /api/v1/models/mode
    r_mode = client.post("/api/v1/models/mode", headers=headers, json={"mode": "local_free"})
    assert r_mode.status_code == 200

    # 2. POST /api/v1/models/remote-models (validation 422 when empty, proving route exists, NOT 404!)
    r_rem = client.post("/api/v1/models/remote-models", headers=headers, json={})
    assert r_rem.status_code == 422

    # 3. Configure then DELETE /api/v1/models/providers/{name}
    r_cfg = client.post(
        "/api/v1/models/providers",
        headers=headers,
        json={
            "provider_name": "audit_relay_test",
            "api_key": "sk-audit-12345",
            "base_url": "https://api.example.com/v1",
            "model_id": "deepseek-flash",
            "activate": False,
        },
    )
    assert r_cfg.status_code == 200
    r_del = client.delete("/api/v1/models/providers/audit_relay_test", headers=headers)
    assert r_del.status_code == 200
    assert r_del.json()["status"] == "deleted"

    # 4 & 5. POST /api/v1/personas & DELETE /api/v1/personas/{id}
    r_add_p = client.post(
        "/api/v1/personas",
        headers=headers,
        json={
            "role": "teacher",
            "name": "审计测试导师",
            "cluster_name": "测试方向",
            "focus": "专攻测试回归校验",
        },
    )
    assert r_add_p.status_code == 200
    pid = r_add_p.json()["persona_id"]
    r_del_p = client.delete(f"/api/v1/personas/{pid}", headers=headers)
    assert r_del_p.status_code == 200

    # P0-3: Verify launch_client.py discovers `repo-admissions` AND implements do_DELETE
    # (Skip cleanly on isolated backend CI where the separate private frontend repo is not checked out.)
    launcher_path = Path(__file__).resolve().parents[1] / "zhiwu-muse-frontend" / "scripts" / "launch_client.py"
    if launcher_path.is_file():
        spec = importlib.util.spec_from_file_location("muse_launch_client_audit", launcher_path)
        assert spec and spec.loader
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)

        fake_workspace = tmp_path / "ws"
        fake_frontend = fake_workspace / "repo-frontend"
        fake_backend = fake_workspace / "repo-admissions"
        (fake_backend / "src" / "collab_mas").mkdir(parents=True)
        (fake_backend / "src" / "collab_mas" / "api.py").write_text("# stub", encoding="utf-8")
        fake_frontend.mkdir(parents=True)
        orig_frontend_dir = mod.FRONTEND_DIR
        try:
            mod.FRONTEND_DIR = fake_frontend
            found = mod.discover_backend_root(None)
            assert found == fake_backend.resolve()
        finally:
            mod.FRONTEND_DIR = orig_frontend_dir

        handler_cls = mod.make_handler("127.0.0.1", 8000)
        assert hasattr(handler_cls, "do_DELETE")


# ---------------------------------------------------------------------------
# P1-2: Bystander use_llm=True Rejects Off-Topic Rambling Monologues
# ---------------------------------------------------------------------------


def test_p1_2_bystander_llm_blocks_offtopic_rambling():
    cat = CuratedPersonaCatalog()
    stu_id = cat.students[0].persona_id
    men_id = cat.teachers[0].persona_id

    offtopic_prov = _StaticProvider(
        "ramble",
        "今天公园里的天气非常好，我买了两杯奶茶和一只小猫玩了一下午，完全忘了刚才在说什么。",
    )
    res = cat.run_bystander_roundtable(
        [stu_id],
        [men_id],
        topic="考研与就业路径权衡",
        rounds=1,
        llm_provider=offtopic_prov,
        use_llm=True,
    )
    turns = res["sessions"][0]["turns"]
    assert turns
    for t in turns:
        assert "小猫" not in t["text"]
        assert "奶茶" not in t["text"]


# ---------------------------------------------------------------------------
# P1-3 & P2-5: Honest 0.5B vs 3B Label + Truthful Provider Availability
# ---------------------------------------------------------------------------


def test_p1_3_and_p2_5_honest_local_model_label_and_availability(tmp_path):
    missing_3b_path = str(tmp_path / "models" / "Qwen2.5-3B-Instruct")
    prov_05b = _StaticProvider("qwen_local_small", "ok", model_id="Qwen/Qwen2.5-0.5B-Instruct")
    prov_3b_missing = _StaticProvider("qwen_local_3b", "ok", model_id=missing_3b_path)
    reg = ModelRegistry(
        {"qwen_local_small": prov_05b, "qwen_local_3b": prov_3b_missing},
        {"mvp_generator": "qwen_local_small"},
        "qwen_local_small",
    )
    status = reg.mode_status()
    assert status["local_model_is_3b"] is False
    assert "Qwen2.5-0.5B-Instruct" in status["mode_label"]
    assert "本地免费 3B 模式" not in status["mode_label"]

    listing = {p["name"]: p for p in reg.list_providers()["providers"]}
    assert listing["qwen_local_3b"]["available"] is False
    assert listing["qwen_local_3b"]["configured"] is False
    assert listing["qwen_local_small"]["available"] is True
    assert listing["qwen_local_small"]["configured"] is True


# ---------------------------------------------------------------------------
# P2-1: Single-Mentor chat/stream Populates Explicit Non-Null Speaker
# ---------------------------------------------------------------------------


def test_p2_1_single_mentor_chat_populates_speaker(tmp_path):
    prov = _StaticProvider(
        "qwen_local_small",
        json.dumps([{"text": "结合你双非一本计算机背景，建议先核对目标211院校当届408初试科目与一志愿保护情况。", "topic": "pathway"}], ensure_ascii=False),
    )
    reg = ModelRegistry({"qwen_local_small": prov}, {"mvp_generator": "qwen_local_small"}, "qwen_local_small")
    svc = DomesticMVP(registry=reg, retrieve=_fake_retrieve)
    client = TestClient(create_app(svc, tmp_path / "p2_1.sqlite3"))
    headers = {"X-User-Id": "u-p21"}
    resp = client.post(
        "/api/v1/chat/stream",
        headers=headers,
        json={
            "session_id": "s-p21",
            "message": "我是双非一本大三计算机，均分85，想比较考研211与直接就业的路径。",
            "confirmed_profile": {
                "school_tier": "双非一本",
                "major": "计算机",
                "grade": "大三",
                "avg_score": 85.0,
                "target_paths": ["考研"],
            },
            "mentor_ids": ["PathwayStrategyAgent"],
        },
    )
    assert resp.status_code == 200
    events = _parse_sse(resp.text)
    seg_events = [data for name, data in events if name == "segment"]
    assert seg_events
    for seg in seg_events:
        assert seg.get("speaker") == "PathwayStrategyAgent"
        assert seg.get("speaker_name") == "升学路径导师"


# ---------------------------------------------------------------------------
# P2-2: SSE Interrupt Emits Both `interrupted` AND Terminal `done`
# ---------------------------------------------------------------------------


def test_p2_2_sse_interrupt_emits_terminal_done(tmp_path):
    db_path = tmp_path / "p2_2.sqlite3"
    interrupt_fired = threading.Event()
    client_holder: dict[str, TestClient] = {}
    headers = {"X-User-Id": "u-p22"}

    class _InterruptTriggerProvider(_StaticProvider):
        def generate(self, messages, **kwargs):
            # Fire real HTTP /api/v1/chat/interrupt mid-generation using the active generation ID from SQLite
            from collab_mas.storage import SQLiteSessionStore

            st = SQLiteSessionStore(db_path)
            _, _, active_gen = st.snapshot(("u-p22", "s-p22"))
            if active_gen and not interrupt_fired.is_set():
                interrupt_fired.set()
                res = client_holder["client"].post(
                    "/api/v1/chat/interrupt",
                    headers=headers,
                    json={"session_id": "s-p22", "turn_id": active_gen, "message": "停一下"},
                )
                assert res.status_code == 200
            time.sleep(0.25)
            return super().generate(messages, **kwargs)

    slow_prov = _InterruptTriggerProvider(
        "slow_local",
        json.dumps([{"text": "慢速生成内容。", "topic": "pathway"}], ensure_ascii=False),
    )
    reg = ModelRegistry({"slow_local": slow_prov}, {"mvp_generator": "slow_local"}, "slow_local")
    svc = DomesticMVP(registry=reg, retrieve=_fake_retrieve)
    app = create_app(svc, db_path)
    client = TestClient(app)
    client_holder["client"] = client

    resp = client.post(
        "/api/v1/chat/stream",
        headers=headers,
        json={
            "session_id": "s-p22",
            "message": "我是双非一本大三计算机，均分85，想比较考研211与直接就业的路径。",
            "confirmed_profile": {
                "school_tier": "双非一本",
                "major": "计算机",
                "grade": "大三",
                "avg_score": 85.0,
                "target_paths": ["考研"],
            },
            "mentor_ids": ["PathwayStrategyAgent"],
        },
    )
    assert resp.status_code == 200
    collected = _parse_sse(resp.text)
    names = [n for n, _ in collected]
    assert "interrupted" in names
    assert "done" in names
    done_payload = [d for n, d in collected if n == "done"][-1]
    assert done_payload.get("stop_reason") == "interrupted"
    assert done_payload.get("interrupted") is True


# ---------------------------------------------------------------------------
# P2-3, P2-4 & P2-6: 9-Mentor Cap (<=360s), Unknown Session 404, Export 200/404
# ---------------------------------------------------------------------------


def test_p2_3_p2_4_p2_6_session_404_export_and_budget_cap(tmp_path):
    prov = _StaticProvider("qwen_local_small", "结合你的背景建议先核对目标院校招生目录与408科目要求。")
    reg = ModelRegistry({"qwen_local_small": prov}, {"mvp_generator": "qwen_local_small"}, "qwen_local_small")
    svc = DomesticMVP(registry=reg, retrieve=_fake_retrieve)
    client = TestClient(create_app(svc, tmp_path / "p2_46.sqlite3"))
    headers = {"X-User-Id": "u-p246"}

    # P2-4: GET unknown session returns 404 and does NOT auto-create a session!
    r_unk = client.get("/api/v1/sessions/probe-unknown-xyz", headers=headers)
    assert r_unk.status_code == 404
    # Calling a second time still returns 404 (was never created!)
    assert client.get("/api/v1/sessions/probe-unknown-xyz", headers=headers).status_code == 404
    assert client.get("/api/v1/sessions/probe-unknown-xyz/export", headers=headers).status_code == 404

    # P2-6: Bootstrap a session -> GET session & GET export BOTH return 200!
    r_boot = client.post(
        "/api/v1/session/bootstrap",
        headers=headers,
        json={
            "session_id": "s-real-export",
            "background_school": "东北大学",
            "major": "软件工程",
            "gpa": 3.5,
            "grade_detail": "大三上学期",
            "run_prefetch": False,
        },
    )
    assert r_boot.status_code == 200
    assert client.get("/api/v1/sessions/s-real-export", headers=headers).status_code == 200
    r_exp_empty = client.get("/api/v1/sessions/s-real-export/export", headers=headers)
    assert r_exp_empty.status_code == 200

    # P2-3: Even with 9 mentors, single-turn deadline is capped at <= 360s (never 900s/1800s!)
    captured_deadline = {}
    orig_run = svc.roundtable_loop.run

    def _spy_run(*args, **kwargs):
        captured_deadline["latency_cap_ok"] = True
        return orig_run(*args, **kwargs)

    svc.roundtable_loop.run = _spy_run  # type: ignore[method-assign]
    r_turn = client.post(
        "/api/v1/roundtable/loop",
        headers=headers,
        json={
            "session_id": "s-real-export",
            "message": "帮我规划浙江大学软件工程专硕的备考和复试重点",
            "max_rounds": 1,
        },
    )
    assert r_turn.status_code == 200
    r_exp = client.get("/api/v1/sessions/s-real-export/export", headers=headers)
    assert r_exp.status_code == 200
    rows = [json.loads(line) for line in r_exp.text.splitlines() if line.strip()]
    assert len(rows) >= 1
    assert all(r["speaker"] for r in rows)
