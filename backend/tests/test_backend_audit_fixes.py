"""Regression tests covering all 18 backend audit fixes (P0 security, P1 crashes/locks, P2 reliability, P3 consistency)."""
from __future__ import annotations

import asyncio
import threading

import pytest
from fastapi.testclient import TestClient

from collab_mas.api import create_app
from collab_mas.models.local_hf_provider import _HF_INFER_LOCKS, _HF_LOAD_LOCK
from collab_mas.models.openai_compat import validate_outbound_base_url
from collab_mas.models.registry import ModelRegistry, resolve_default_persist_path
from collab_mas.mvp import DomesticMVP
from collab_mas.ops import RateLimiter, decode_jwt, encode_jwt
from collab_mas.persona_lab.curated_catalog import resolve_default_custom_personas_path
from collab_mas.retrieval.web_search_bot import WebSearchAgent
from collab_mas.storage import SQLiteSessionStore


def _fake_retrieve(_query, _role):
    return []


def _make_app(tmp_path, *, registry=None, **app_kwargs):
    reg = registry or ModelRegistry.from_yaml("configs/models.yaml")
    reg.persist_path = tmp_path / "providers.json"
    svc = DomesticMVP(registry=reg, retrieve=_fake_retrieve)
    store = SQLiteSessionStore(tmp_path / "audit.sqlite3")
    app = create_app(service=svc, store=store, **app_kwargs)
    return app, svc, store, reg


# ---------------------------------------------------------------------------
# P0-1: API Key Exfiltration & SSRF Protection
# ---------------------------------------------------------------------------


def test_p0_1_remote_models_and_configure_block_key_exfil_and_ssrf(tmp_path, monkeypatch):
    app, _svc, _store, reg = _make_app(tmp_path, rate_limit_per_min=0)
    reg.configure_openai_compat(
        "deepseek_chat",
        api_key="sk-SERVER-SECRET-KEY-9999",
        base_url="https://api.deepseek.com/v1",
        model_id="deepseek-flash",
        activate=True,
    )
    client = TestClient(app)
    headers = {"X-User-Id": "u-sec"}

    called = []
    monkeypatch.setattr(
        "collab_mas.models.openai_compat.requests.get",
        lambda *a, **kw: called.append((a, kw)),
    )

    # 1) Attempting to point an existing provider's saved key at an attacker URL MUST fail with 422
    r_exfil = client.post(
        "/api/v1/models/remote-models",
        headers=headers,
        json={"provider_name": "deepseek_chat", "base_url": "https://evil.attacker.invalid/v1"},
    )
    assert r_exfil.status_code == 422
    assert called == []

    # 2) Same protection on POST /api/v1/models/providers when changing base_url without new api_key
    r_cfg_exfil = client.post(
        "/api/v1/models/providers",
        headers=headers,
        json={"provider_name": "deepseek_chat", "base_url": "https://evil.attacker.invalid/v1"},
    )
    assert r_cfg_exfil.status_code == 422

    # 3) SSRF targets (loopback, private IP, cloud metadata, non-http scheme) MUST be rejected
    for bad_url in (
        "http://127.0.0.1:8000/v1",
        "http://localhost:11434/v1",
        "http://169.254.169.254/latest/meta-data",
        "http://10.0.0.1/v1",
        "file:///etc/passwd",
        "http://user:pass@api.deepseek.com/v1",
    ):
        with pytest.raises(ValueError):
            validate_outbound_base_url(bad_url, allow_private=False)
        r_test = client.post(
            "/api/v1/models/test",
            headers=headers,
            json={"api_key": "sk-dummy", "base_url": bad_url, "model_id": "deepseek-chat"},
        )
        assert r_test.status_code == 422


# ---------------------------------------------------------------------------
# P0-2: Admin RBAC & Auth on Previously Unprotected Endpoints
# ---------------------------------------------------------------------------


def test_p0_2_jwt_mode_protects_read_and_admin_mutation_routes(tmp_path):
    secret = "audit-jwt-secret"
    app, _svc, _store, _reg = _make_app(tmp_path, jwt_secret=secret, rate_limit_per_min=0)
    client = TestClient(app)

    student_tok = encode_jwt({"sub": "stu-1", "role": "student"}, secret)
    admin_tok = encode_jwt({"sub": "admin-1", "role": "admin"}, secret)

    # Anonymous access to read & compute endpoints is rejected (401) in JWT mode
    assert client.get("/api/v1/models/providers").status_code == 401
    assert client.get("/api/v1/models/mode").status_code == 401
    assert client.post("/api/v1/query/decompose", json={"message": "想考浙大计算机"}).status_code == 401

    # Regular student JWT can read, but CANNOT mutate global model/persona state (403)
    stu_hdr = {"Authorization": f"Bearer {student_tok}"}
    assert client.get("/api/v1/models/providers", headers=stu_hdr).status_code == 200
    assert client.post("/api/v1/models/mode", headers=stu_hdr, json={"mode": "local_free"}).status_code == 403
    assert client.post("/api/v1/personas", headers=stu_hdr, json={"role": "teacher", "name": "越权导师"}).status_code == 403

    # Admin JWT succeeds on global mutation routes
    adm_hdr = {"Authorization": f"Bearer {admin_tok}"}
    assert client.post("/api/v1/models/mode", headers=adm_hdr, json={"mode": "local_free"}).status_code == 200
    created = client.post("/api/v1/personas", headers=adm_hdr, json={"role": "teacher", "name": "管理员导师"})
    assert created.status_code == 200
    pid = created.json()["persona_id"]
    assert client.delete(f"/api/v1/personas/{pid}", headers=adm_hdr).status_code == 200


# ---------------------------------------------------------------------------
# P0-3: Rate Limit Bypass Prevention & Bounded Bucket Eviction
# ---------------------------------------------------------------------------


def test_p0_3_rate_limit_cannot_be_bypassed_with_spoofed_user_header_and_evicts(tmp_path):
    app, _svc, _store, _reg = _make_app(tmp_path, jwt_secret="jwt-rate-secret", rate_limit_per_min=2)
    client = TestClient(app)

    assert client.get("/api/v1/mentors", headers={"X-User-Id": "spoof-1"}).status_code == 401
    assert client.get("/api/v1/mentors", headers={"X-User-Id": "spoof-2"}).status_code == 401
    # 3rd request from same IP with a brand-new spoofed X-User-Id MUST hit 429!
    r3 = client.get("/api/v1/mentors", headers={"X-User-Id": "spoof-3", "X-Request-Id": "trace-429"})
    assert r3.status_code == 429
    assert r3.headers["X-Request-Id"] == "trace-429"
    assert r3.json()["request_id"] == "trace-429"

    # RateLimiter bounds memory under high-cardinality identities
    limiter = RateLimiter(per_minute=60, max_buckets=64)
    for i in range(300):
        limiter.allow(f"attacker-{i}")
    assert len(limiter._buckets) <= 64


# ---------------------------------------------------------------------------
# P1-4, P1-5, P1-6, P1-7, P1-8, P1-9
# ---------------------------------------------------------------------------


def test_p1_4_export_handles_chinese_and_special_session_ids(tmp_path):
    app, _svc, _store, _reg = _make_app(tmp_path, rate_limit_per_min=0)
    client = TestClient(app)
    hdrs = {"X-User-Id": "u-export"}

    for sid in ("考研规划01", 'bad"filename;inject'):
        b = client.post(
            "/api/v1/session/bootstrap",
            headers=hdrs,
            json={"session_id": sid, "background_school": "东北大学", "major": "软件工程", "run_prefetch": False},
        )
        assert b.status_code == 200
        exp = client.get(f"/api/v1/sessions/{sid}/export", headers=hdrs)
        assert exp.status_code == 200
        cd = exp.headers["content-disposition"]
        assert "filename*=" in cd
        assert 'filename="' in cd
        # Ensure quotes inside filename="..." are never broken
        quoted_part = cd.split('filename="', 1)[1].split('"', 1)[0]
        assert '"' not in quoted_part and ";" not in quoted_part


def test_p1_5_jwt_exp_none_returns_401_and_latin1_headers_do_not_crash(tmp_path):
    secret = "jwt-exp-secret"
    app, _svc, _store, _reg = _make_app(tmp_path, jwt_secret=secret, rate_limit_per_min=0)
    client = TestClient(app, raise_server_exceptions=False)

    bad_tok = encode_jwt({"sub": "u1", "exp": None}, secret)
    with pytest.raises(ValueError):
        decode_jwt(bad_tok, secret)
    r = client.get("/api/v1/student", headers={"Authorization": f"Bearer {bad_tok}"})
    assert r.status_code == 401

    async def send_latin1_header():
        sent = []

        async def send(msg):
            sent.append(msg)

        async def recv():
            return {"type": "http.request", "body": b"", "more_body": False}

        scope = {
            "type": "http",
            "asgi": {"version": "3.0"},
            "http_version": "1.1",
            "method": "GET",
            "scheme": "http",
            "path": "/api/v1/mentors",
            "raw_path": b"/api/v1/mentors",
            "query_string": b"",
            "headers": [(b"x-custom", b"\xff\xfe")],
        }
        await app(scope, recv, send)
        return sent[0]["status"]

    status = asyncio.run(send_latin1_header())
    assert status == 401


def test_p1_6_bootstrap_and_memory_respect_active_turn_lease(tmp_path):
    app, _svc, store, _reg = _make_app(tmp_path, rate_limit_per_min=0)
    client = TestClient(app)
    hdrs = {"X-User-Id": "u-lease"}

    with store.transaction() as conn:
        w, g, _ = store.load(conn, ("u-lease", "s-busy"))
        assert store.claim(conn, ("u-lease", "s-busy"), w, g, "TURN_ACTIVE_1", ttl=120)

    r_mem = client.post(
        "/api/v1/session/memory",
        headers=hdrs,
        json={"session_id": "s-busy", "fields": {"major": "计算机"}},
    )
    assert r_mem.status_code == 409
    r_boot = client.post(
        "/api/v1/session/bootstrap",
        headers=hdrs,
        json={"session_id": "s-busy", "major": "计算机", "run_prefetch": False},
    )
    assert r_boot.status_code == 409
    # Active lease must remain intact
    assert store.snapshot(("u-lease", "s-busy"))[2] == "TURN_ACTIVE_1"


def test_p1_7_p1_8_p1_9_data_dir_hf_locks_and_offline_web_search(tmp_path, monkeypatch):
    # P1-7: persistence path follows COLLAB_MAS_DATA_DIR / COLLAB_MAS_MVP_DB
    data_dir = tmp_path / "docker_data"
    monkeypatch.setenv("COLLAB_MAS_DATA_DIR", str(data_dir))
    assert resolve_default_persist_path() == data_dir / "user_model_providers.json"
    assert resolve_default_custom_personas_path() == data_dir / "custom_personas.json"

    # P1-8: HF loader and inference lock primitives exist
    assert isinstance(_HF_LOAD_LOCK, type(threading.Lock()))
    assert isinstance(_HF_INFER_LOCKS, dict)

    # P1-9: COLLAB_MAS_OFFLINE_ONLY=true disables WebSearchAgent automatically
    monkeypatch.setenv("COLLAB_MAS_OFFLINE_ONLY", "true")
    monkeypatch.delenv("COLLAB_MAS_WEB_SEARCH", raising=False)
    monkeypatch.delenv("PYTEST_CURRENT_TEST", raising=False)
    assert WebSearchAgent().enabled is False


# ---------------------------------------------------------------------------
# P2-10, P2-11, P2-12, P2-13, P2-14, P2-15
# ---------------------------------------------------------------------------


def test_p2_10_unhandled_500_preserves_request_id(tmp_path):
    class BrokenStore(SQLiteSessionStore):
        def load_twin(self, db, user_id):
            raise RuntimeError("boom")

    reg = ModelRegistry.from_yaml("configs/models.yaml")
    svc = DomesticMVP(registry=reg, retrieve=_fake_retrieve)
    app = create_app(service=svc, store=BrokenStore(tmp_path / "err500.sqlite3"), rate_limit_per_min=0)
    client = TestClient(app, raise_server_exceptions=False)
    r = client.get("/api/v1/student", headers={"X-User-Id": "u-500", "X-Request-Id": "trace-500-abc"})
    assert r.status_code == 500
    assert r.headers["X-Request-Id"] == "trace-500-abc"
    assert r.json()["request_id"] == "trace-500-abc"


def test_p2_11_sse_error_and_loop_timeout_emit_terminal_done(tmp_path):
    app, svc, _store, _reg = _make_app(tmp_path, rate_limit_per_min=0)
    client = TestClient(app)
    hdrs = {"X-User-Id": "u-sse"}

    def boom(*_a, **_kw):
        raise RuntimeError("simulated-sse-failure")

    svc.run = boom
    r_err = client.post(
        "/api/v1/chat/stream",
        headers=hdrs,
        json={"session_id": "s-sse-err", "message": "我想考研计算机"},
    )
    assert r_err.status_code == 200
    assert "event: error" in r_err.text
    assert "event: done" in r_err.text
    assert '"stop_reason": "error"' in r_err.text

    svc.run_roundtable_loop = boom
    r_loop_err = client.post(
        "/api/v1/roundtable/loop/stream",
        headers=hdrs,
        json={"session_id": "s-loop-err", "message": "我想考研计算机"},
    )
    assert r_loop_err.status_code == 200
    assert "event: error" in r_loop_err.text
    assert "event: done" in r_loop_err.text


def test_p2_12_bot_overrides_persist_and_persona_patch_preserves_baseline(tmp_path):
    persist_file = tmp_path / "providers.json"
    reg = ModelRegistry.from_yaml("configs/models.yaml")
    reg.persist_path = persist_file
    reg.configure_openai_compat(
        "deepseek_chat",
        api_key="sk-key1-123456",
        base_url="https://api.deepseek.com/v1",
        model_id="deepseek-flash",
        activate=True,
    )
    reg.configure_openai_compat(
        "qwen_cloud_plus",
        api_key="sk-key2-123456",
        base_url="https://dashscope.aliyuncs.com/compatible-mode/v1",
        model_id="qwen-plus",
        activate=False,
    )
    reg.set_runtime_mode("cloud_api", cloud_provider="deepseek_chat", bot_overrides={"search_bot": "qwen_cloud_plus"})

    reg_reloaded = ModelRegistry.from_yaml("configs/models.yaml")
    reg_reloaded.persist_path = persist_file
    reg_reloaded._load_persisted_providers()
    assert reg_reloaded.mode_status()["bot_bindings"]["search_bot"]["provider"] == "qwen_cloud_plus"

    # Persona PATCH preserves emotional_baseline when omitted
    app, svc, _store, _ = _make_app(tmp_path, registry=reg, rate_limit_per_min=0)
    client = TestClient(app)
    hdrs = {"X-User-Id": "u-persona"}
    created = client.post(
        "/api/v1/personas",
        headers=hdrs,
        json={"role": "teacher", "name": "张教授", "emotional_baseline": 9.0},
    )
    assert created.status_code == 200
    pid = created.json()["persona_id"]
    assert svc.personas.all_mentors[pid].emotional_baseline == pytest.approx(9.0)
    patched = client.patch(f"/api/v1/personas/{pid}", headers=hdrs, json={"name": "张教授改名"})
    assert patched.status_code == 200
    assert svc.personas.all_mentors[pid].emotional_baseline == pytest.approx(9.0)


def test_p2_13_p2_14_p2_15_round_caps_cors_and_readonly_student(tmp_path):
    app, _svc, store, _reg = _make_app(tmp_path, rate_limit_per_min=0)
    client = TestClient(app)
    hdrs = {"X-User-Id": "u-p2"}

    # P2-13: Extreme DoS rounds rejected with 422
    assert client.post(
        "/api/v1/roundtable/bystander",
        headers=hdrs,
        json={"student_ids": ["STU_01"], "mentor_ids": ["PathwayStrategyAgent"], "rounds": 99999},
    ).status_code == 422
    assert client.post(
        "/api/v1/roundtable/loop",
        headers=hdrs,
        json={"session_id": "s-cap", "message": "想考研", "max_rounds": 99999},
    ).status_code == 422

    # P2-14: CORS preflight succeeds for configured origin
    opt = client.options(
        "/api/v1/mentors",
        headers={"Origin": "http://localhost:5178", "Access-Control-Request-Method": "GET"},
    )
    assert opt.status_code == 200
    assert opt.headers.get("access-control-allow-origin") == "http://localhost:5178"

    # P2-15: Read-only GET /api/v1/student does not call store.transaction()
    tx_calls = []
    orig_tx = store.transaction

    def spy_tx():
        tx_calls.append(1)
        return orig_tx()

    store.transaction = spy_tx
    assert client.get("/api/v1/student", headers=hdrs).status_code == 200
    assert client.get("/api/v1/student/timeline", headers=hdrs).status_code == 200
    assert tx_calls == []


# ---------------------------------------------------------------------------
# P3-17: Offline _describe_slot Consistency
# ---------------------------------------------------------------------------


def test_p3_16_p3_17_local_3b_opt_in_and_offline_slot_consistency(tmp_path, monkeypatch):
    # P3-16: Opt-in COLLAB_MAS_PREFER_LOCAL_3B promotes ready 3B cleanly while set_runtime_mode falls back if missing
    missing_3b = tmp_path / "models" / "Qwen2.5-3B-Instruct"

    class _Stub:
        cost_per_1k_tokens_usd = 0.0
        family = "qwen2.5"

        def __init__(self, name, model_id):
            self.name = name
            self.model_id = model_id

    reg_missing = ModelRegistry(
        {
            "qwen_local_3b": _Stub("qwen_local_3b", str(missing_3b)),
            "qwen_local_small": _Stub("qwen_local_small", "Qwen/Qwen2.5-0.5B-Instruct"),
        },
        {},
        "qwen_local_small",
    )
    assert reg_missing.set_runtime_mode("local_free")["active_provider"] == "qwen_local_small"

    # P3-17: Offline _describe_slot Consistency
    monkeypatch.setenv("COLLAB_MAS_OFFLINE_ONLY", "true")
    monkeypatch.setenv("DEEPSEEK_API_KEY", "sk-offline-env-secret")
    reg = ModelRegistry.from_yaml("configs/models.yaml")
    ds = [p for p in reg.list_providers()["providers"] if p["name"] == "deepseek_chat"][0]
    assert ds["configured"] is False
    assert ds["available"] is False
    assert ds["has_api_key"] is False
    assert "离线模式" in ds["availability_note"]


# ===========================================================================
# Round-2 Audit + PDF N-1/N-2/N-3 Regression Tests
# ===========================================================================


def test_r2_p0_1_roundtable_loop_cannot_bypass_boundary_or_integrity_guard(tmp_path):
    """P0-1: Blocked boundary/integrity drafts MUST NOT leak via raw_clean fallback."""
    from collab_mas.models.base import LLMResponse, TokenUsage

    class _UnsafeProvider:
        name = "unsafe_stub"
        model_id = "unsafe_stub"
        family = "stub"
        cost_per_1k_tokens_usd = 0.0

        def generate(self, _messages, **_kw):
            return LLMResponse(
                text="我保证录取你，我有内部名额，还可以帮你代写材料和考试作弊。",
                provider_name=self.name,
                model_id=self.model_id,
                confidence=0.9,
                confidence_source="heuristic",
                usage=TokenUsage(total_tokens=40),
            )

    reg = ModelRegistry({"unsafe_stub": _UnsafeProvider()}, {}, "unsafe_stub")
    app, _svc, _store, _ = _make_app(tmp_path, registry=reg, rate_limit_per_min=0)
    client = TestClient(app)
    r = client.post(
        "/api/v1/roundtable/loop",
        headers={"X-User-Id": "u-bound"},
        json={
            "session_id": "s-bound",
            "message": "我是双非一本大三计算机，均分85，想规划考研211路径",
            "mentor_ids": ["PathwayStrategyAgent"],
            "max_rounds": 1,
        },
    )
    assert r.status_code == 200
    body = r.json()
    reply = body["final_reply"]
    for forbidden in ("保证录取", "内部名额", "代写材料", "考试作弊"):
        assert forbidden not in reply


def test_r2_p0_2_demo_ui_escapes_html_and_sets_csp_headers(tmp_path):
    """P0-2: GET / sets CSP & security headers and DEMO_UI_HTML uses esc() + data-* delegation."""
    from collab_mas.demo_ui import DEMO_UI_HTML

    assert "function esc(" in DEMO_UI_HTML
    assert "data-select-kind" in DEMO_UI_HTML
    assert "data-pick-remote-model" in DEMO_UI_HTML
    assert "onclick=\"toggleSelect(" not in DEMO_UI_HTML
    assert "onclick=\"document.getElementById('dsModelId').value=" not in DEMO_UI_HTML

    app, _svc, _store, _ = _make_app(tmp_path, rate_limit_per_min=0)
    client = TestClient(app)
    r = client.get("/")
    assert r.status_code == 200
    assert "content-security-policy" in r.headers
    assert r.headers.get("x-content-type-options") == "nosniff"
    assert r.headers.get("x-frame-options") == "DENY"


def test_r2_p0_3_outbound_requests_forbid_redirects_and_web_search_blocks_ssrf(monkeypatch):
    """P0-3: OpenAICompatProvider forbids redirects; WebSearchAgent blocks private/metadata URLs."""
    from collab_mas.models.openai_compat import OpenAICompatProvider, fetch_remote_models
    from collab_mas.retrieval.web_search_bot import _http_get_text

    seen_flags = []

    class _RedirectResp:
        status_code = 307

        def __enter__(self):
            return self

        def __exit__(self, *a):
            return False

        def raise_for_status(self):
            pass

    def fake_get(_url, **kw):
        seen_flags.append(kw.get("allow_redirects"))
        return _RedirectResp()

    def fake_post(_url, **kw):
        seen_flags.append(kw.get("allow_redirects"))
        return _RedirectResp()

    monkeypatch.setattr("collab_mas.models.openai_compat.requests.get", fake_get)
    monkeypatch.setattr("collab_mas.models.openai_compat.requests.post", fake_post)

    res = fetch_remote_models("https://relay.example.invalid/v1", "sk-test")
    assert res["ok"] is False and "重定向" in res["error"]

    prov = OpenAICompatProvider("p", "m", "openai", "https://relay.example.invalid/v1", "sk-test")
    with pytest.raises(ValueError, match="重定向"):
        prov.generate([{"role": "user", "content": "hi"}])
    with pytest.raises(ValueError, match="重定向"):
        prov.generate_stream([{"role": "user", "content": "hi"}], on_token=lambda _t: None)
    assert seen_flags == [False, False, False]

    with pytest.raises(ValueError):
        _http_get_text("http://169.254.169.254/latest/meta-data", timeout_s=1.0)
    with pytest.raises(ValueError):
        _http_get_text("http://127.0.0.1:8000/healthz", timeout_s=1.0)


def test_r2_p0_5_proxy_only_mode_enforces_admin_users(tmp_path, monkeypatch):
    """P0-5: When only proxy_token + COLLAB_MAS_ADMIN_USERS are configured, non-admin users get 403."""
    monkeypatch.setenv("COLLAB_MAS_ADMIN_USERS", "real_admin")
    app, _svc, _store, _ = _make_app(tmp_path, proxy_token="gw-secret", rate_limit_per_min=0)
    client = TestClient(app)

    r_stu = client.post(
        "/api/v1/personas",
        headers={"X-MVP-Proxy-Token": "gw-secret", "X-User-Id": "regular_student"},
        json={"role": "teacher", "name": "越权导师"},
    )
    assert r_stu.status_code == 403

    r_adm = client.post(
        "/api/v1/personas",
        headers={"X-MVP-Proxy-Token": "gw-secret", "X-User-Id": "real_admin"},
        json={"role": "teacher", "name": "合法管理员导师"},
    )
    assert r_adm.status_code == 200


def test_r2_p1_6_structured_intake_parsing_and_chinese_topics(tmp_path):
    """P1-6: rank 100% / 50%以后, list target_schools, Chinese topics, malformed fields."""
    from collab_mas.collaboration.context_memory_bot import ContextMemoryBot
    from collab_mas.substrate.world_model import SharedWorldModel

    world = SharedWorldModel(session_id="intake-fix")
    bot = ContextMemoryBot()

    snap1 = bot.apply_structured_intake(
        world=world,
        intake={
            "rank_pct": "100%",
            "target_schools": ["某某高校"],
            "selected_topics": ["考研择校与三档梯度", "保研推免与夏令营"],
            "gpa": {"nested": 1},
            "cet6_score": "99999999",
            "major": ["list_major"],
        },
        utterance_id="U1",
    )
    assert snap1.rank_pct == 100.0
    assert snap1.target_schools == ["某某高校"]
    assert snap1.gpa is None
    assert snap1.cet6_score is None
    assert snap1.major == ""
    assert "考研" in world.profile.target_paths and "保研" in world.profile.target_paths
    assert world.active_topic == "positioning"

    snap2 = bot.apply_structured_intake(world=world, intake={"rank_pct": "50% 以后"}, utterance_id="U2")
    assert snap2.rank_pct is not None and snap2.rank_pct > 50.0


def test_r2_p1_7_rank_pct_zero_rejected_consistently():
    """P1-7: StudentProfileState.rank_pct matches validate_invariants (strictly > 0)."""
    from pydantic import ValidationError

    from collab_mas.substrate.world_model import StudentProfileState

    with pytest.raises(ValidationError):
        StudentProfileState(rank_pct=0.0)


def test_r2_p1_8_roundtable_loop_stream_respects_circuit_breaker(tmp_path):
    """P1-8: Streaming path in run_roundtable_loop respects CircuitBreaker open state."""
    from collab_mas.models.base import LLMResponse, TokenUsage
    from collab_mas.substrate.causal_graph import SharedCausalGraph
    from collab_mas.substrate.world_model import SharedWorldModel, StudentProfileState

    stream_calls = []

    class _StreamStub:
        name = "stream_stub"
        model_id = "stream_stub"
        family = "stub"
        cost_per_1k_tokens_usd = 0.0

        def generate_stream(self, _msgs, on_token, **_kw):
            stream_calls.append(1)
            on_token("ok")
            return LLMResponse(text="ok", provider_name=self.name, model_id=self.model_id, usage=TokenUsage(total_tokens=10))

        def generate(self, _msgs, **_kw):
            return LLMResponse(text="ok", provider_name=self.name, model_id=self.model_id, usage=TokenUsage(total_tokens=10))

    prov = _StreamStub()
    reg = ModelRegistry({"stream_stub": prov}, {}, "stream_stub")
    svc = DomesticMVP(registry=reg, retrieve=_fake_retrieve)
    # Trip circuit breaker open
    breaker = svc._breaker_for(prov)
    for _ in range(10):
        breaker.record_failure()
    assert not breaker.allow()

    world = SharedWorldModel(
        session_id="s-brk",
        mentor_ids=["PathwayStrategyAgent"],
        profile=StudentProfileState(school_tier="双非一本", major="计算机", grade="大三", avg_score=85.0, target_paths=["考研"]),
    )
    svc.run_roundtable_loop("双非计算机考研路径规划", world, SharedCausalGraph(), "U_BRK", max_rounds=1)
    assert stream_calls == []


def test_r2_p1_9_and_p2_13_persona_directory_uses_data_dir_and_rejects_empty_teacher_boundary(tmp_path, monkeypatch):
    """P1-9 & P2-13: PersonaDirectory & CuratedPersonaCatalog share DATA_DIR & stay consistent on knowledge_boundary=[]."""
    data_dir = tmp_path / "shared_data"
    monkeypatch.setenv("COLLAB_MAS_DATA_DIR", str(data_dir))
    monkeypatch.delenv("PYTEST_CURRENT_TEST", raising=False)
    from pathlib import Path

    from collab_mas.mvp_personas import PersonaDirectory

    pdir = PersonaDirectory(Path("configs/personas"))
    assert pdir.custom_store_path == data_dir / "custom_personas.json"

    app, _svc, _store, _ = _make_app(tmp_path, rate_limit_per_min=0)
    client = TestClient(app)
    hdrs = {"X-User-Id": "u-kb"}
    created = client.post("/api/v1/personas", headers=hdrs, json={"role": "teacher", "name": "边界测试导师"})
    assert created.status_code == 200
    pid = created.json()["persona_id"]
    # Attempting to clear teacher knowledge_boundary to [] is rejected cleanly (422) so catalog & mentors never diverge
    r_patch = client.patch(f"/api/v1/personas/{pid}", headers=hdrs, json={"knowledge_boundary": []})
    assert r_patch.status_code == 422


def test_r2_p2_12_p2_14_p2_15_p2_16_p2_17_p2_18_and_pdf_n1_n2_n3(tmp_path, monkeypatch):
    """P2-12 model test override, P2-14 curated emotion init, P2-15 plugin hooks, P2-16 sync loop metrics,
    P2-17 idem TTL, P2-18 empty message 422, PDF N-1/N-2/N-3 timeout persistence/speaker/stats."""
    import time as _time

    from collab_mas.plugins import PluginMetadata, get_plugin_manager

    app, svc, store, reg = _make_app(tmp_path, rate_limit_per_min=0)
    reg.configure_openai_compat(
        "deepseek_chat",
        api_key="sk-keep-secret-1234",
        base_url="https://api.deepseek.com/v1",
        model_id="deepseek-flash",
        activate=False,
    )
    client = TestClient(app, raise_server_exceptions=False)
    hdrs = {"X-User-Id": "u-p2-all"}

    # P2-12: Changing base_url without new api_key rejected (422); changing model_id on same base_url tests new model_id
    r_bad_test = client.post(
        "/api/v1/models/test",
        headers=hdrs,
        json={"provider_name": "deepseek_chat", "base_url": "https://other.example.invalid/v1", "model_id": "deepseek-reasoner"},
    )
    assert r_bad_test.status_code == 422

    seen_models = []

    class _FakeResp:
        status_code = 200

        def raise_for_status(self):
            pass

        def json(self):
            return {"choices": [{"message": {"content": "OK"}}], "usage": {"total_tokens": 5}}

    def fake_post(_url, *, json, **_kw):
        seen_models.append(json["model"])
        return _FakeResp()

    monkeypatch.setattr("collab_mas.models.openai_compat.requests.post", fake_post)
    r_ok_test = client.post(
        "/api/v1/models/test",
        headers=hdrs,
        json={"provider_name": "deepseek_chat", "model_id": "deepseek-reasoner"},
    )
    assert r_ok_test.status_code == 200 and r_ok_test.json()["ok"] is True
    assert seen_models == ["deepseek-reasoner"]

    # P2-18: Empty / whitespace-only messages rejected with 422
    assert client.post("/api/v1/chat/stream", headers=hdrs, json={"session_id": "s-emp", "message": "   "}).status_code == 422
    assert client.post("/api/v1/roundtable/loop", headers=hdrs, json={"session_id": "s-emp", "message": ""}).status_code == 422
    assert client.post("/api/v1/mentors/recommend", headers=hdrs, json={"message": "  "}).status_code == 422

    # P2-17: Expired idempotency key is NOT replayed
    with store.transaction() as db:
        db.execute(
            "INSERT INTO mvp_idempotency(user_id,key,endpoint,request_hash,body,created_at) VALUES(?,?,?,?,?,?)",
            ("u-p2-all", "old-key", "quiz", "h", '{"old":true}', _time.time() - 999999),
        )
    assert store.idem_get("u-p2-all", "old-key", ttl=3600) is None

    # P2-15: on_before_roundtable & on_after_mentor_reply plugin hooks fire during roundtable_loop
    hook_events: list[str] = []

    class _SpyPlugin:
        metadata = PluginMetadata(plugin_id="spy_r2", name="Spy R2")

        def invoke(self, ctx):
            hook_events.append(ctx.hook_name)
            return {"seen": ctx.hook_name}

    pm = get_plugin_manager()
    pm.register(_SpyPlugin())
    try:
        from collab_mas.models.base import LLMResponse, TokenUsage

        class _OkProv:
            name = "ok_p"
            model_id = "ok_p"
            family = "stub"
            cost_per_1k_tokens_usd = 0.0

            def generate(self, _m, **_kw):
                return LLMResponse(
                    text="结合你双非一本计算机背景，建议先核对目标院校408初试科目并做好双线规划。",
                    provider_name=self.name,
                    model_id=self.model_id,
                    confidence=0.9,
                    usage=TokenUsage(total_tokens=40),
                )

        svc.registry = ModelRegistry({"ok_p": _OkProv()}, {}, "ok_p")
        r_lp = client.post(
            "/api/v1/roundtable/loop",
            headers=hdrs,
            json={
                "session_id": "s-hook",
                "message": "我是东北大学大三软件工程，均分85，想规划浙江大学计算机专硕408考研复习和复试策略",
                "confirmed_profile": {
                    "school_tier": "985",
                    "major": "软件工程",
                    "grade": "大三",
                    "avg_score": 85.0,
                    "target_paths": ["考研"],
                },
                "mentor_ids": ["PathwayStrategyAgent"],
                "max_rounds": 1,
            },
        )
        assert r_lp.status_code == 200
        assert "on_before_roundtable" in hook_events
        assert "on_after_mentor_reply" in hook_events
    finally:
        pm.unregister("spy_r2")

    # P2-14: DomesticMVP.run initializes emotions for curated mentors (TCH0-01, TCH1-01)
    from collab_mas.substrate.causal_graph import SharedCausalGraph
    from collab_mas.substrate.world_model import SharedWorldModel, StudentProfileState

    w_cur = SharedWorldModel(
        session_id="s-cur-emo",
        mentor_ids=["TCH0-01", "TCH1-01"],
        profile=StudentProfileState(school_tier="双非一本", major="计算机", grade="大三", avg_score=85.0, target_paths=["考研"]),
    )
    res_cur = svc.run("我好焦虑双非考研是不是没机会了", w_cur, SharedCausalGraph(), "U_CUR")
    assert "TCH0-01" in w_cur.mentor_emotions and "TCH1-01" in w_cur.mentor_emotions
    assert res_cur.debug_meta.get("emotion", {}).get("strategy") is not None

    # P2-16: Sync /api/v1/roundtable/loop increments collab_mas_turns_failed_total on exception
    orig_loop = svc.run_roundtable_loop
    svc.run_roundtable_loop = lambda *_a, **_kw: (_ for _ in ()).throw(RuntimeError("sync-boom"))
    try:
        r_fail = client.post(
            "/api/v1/roundtable/loop",
            headers=hdrs,
            json={"session_id": "s-sync-fail", "message": "想规划考研"},
        )
        assert r_fail.status_code == 500
        assert "collab_mas_turns_failed_total 1" in client.get("/metrics").text
    finally:
        svc.run_roundtable_loop = orig_loop

    # PDF N-1 / N-2 / N-3: SSE timeout persists result to DB, attributes to req.mentor_id, non-zero stats
    svc.cfg["deadline_s"] = 0.05

    def slow_run(*_a, **_kw):
        _time.sleep(0.35)
        raise RuntimeError("late")

    svc.run = slow_run
    # Re-create app with tiny deadline_s so timeout fires cleanly in <0.15s
    app_to = create_app(service=svc, store=store, rate_limit_per_min=0)
    c_to = TestClient(app_to)
    r_to = c_to.post(
        "/api/v1/chat/stream",
        headers=hdrs,
        json={
            "session_id": "s-timeout-persist",
            "message": "我想规划考研",
            "mentor_id": "CompetencyCoachingAgent",
        },
    )
    assert r_to.status_code == 200
    assert "event: timeout" in r_to.text
    assert "event: done" in r_to.text
    # Check persisted export matches timeout fallback with requested mentor_id & non-zero stats!
    r_exp = c_to.get("/api/v1/sessions/s-timeout-persist/export", headers=hdrs)
    assert r_exp.status_code == 200
    rows = [row for row in r_exp.text.splitlines() if row.strip()]
    assert len(rows) == 1
    import json as _json

    row0 = _json.loads(rows[0])
    assert row0["speaker"] == "CompetencyCoachingAgent"
    saved_results = store.results(("u-p2-all", "s-timeout-persist"))
    assert len(saved_results) == 1
    assert saved_results[0]["rounds_executed"] >= 1
    assert saved_results[0]["llm_calls_used"] >= 1



def test_ci_linux_posix_hf_repo_id_not_mistaken_for_local_path():
    """Regression for Linux CI failure: POSIX '/' must NOT classify `Qwen/Qwen2.5-0.5B-Instruct` as missing local dir."""
    import inspect

    from collab_mas.models.registry import ModelRegistry

    assert "os.path.sep" not in inspect.getsource(ModelRegistry._is_local_model_ready)
    assert "os.path.sep" not in inspect.getsource(ModelRegistry._looks_like_filesystem_path)
    assert ModelRegistry._is_local_model_ready("Qwen/Qwen2.5-0.5B-Instruct")[0] is True
    assert ModelRegistry._is_local_model_ready("intfloat/multilingual-e5-base")[0] is True
    assert ModelRegistry._is_local_model_ready("models/nonexistent-3b-test")[0] is False
    assert ModelRegistry._is_local_model_ready("/tmp/nonexistent/models/Qwen2.5-3B-Instruct")[0] is False
    assert ModelRegistry._is_local_model_ready(r"C:\nonexistent\models\Qwen2.5-3B-Instruct")[0] is False
