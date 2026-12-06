import json
import sqlite3
import time

from fastapi.testclient import TestClient

from collab_mas.api import create_app
from collab_mas.models.base import LLMResponse, TokenUsage
from collab_mas.models.registry import ModelRegistry
from collab_mas.mvp import DomesticMVP
from collab_mas.ops import CircuitBreaker, ConcurrencyLimiter, RateLimiter, decode_jwt, encode_jwt
from collab_mas.storage import SQLiteSessionStore
from collab_mas.substrate.causal_graph import SharedCausalGraph
from collab_mas.substrate.world_model import SharedWorldModel, StudentProfileState


def fake_retrieve(query, persona):
    return []


def make_service(provider=None):
    registry = ModelRegistry({provider.name: provider}, {}, provider.name) if provider else object()
    return DomesticMVP(registry=registry, retrieve=fake_retrieve)


def test_jwt_user_auth_requires_valid_token(tmp_path):
    client = TestClient(create_app(make_service(), tmp_path / "jwt.sqlite3", jwt_secret="s3cret"))
    token = encode_jwt({"sub": "jwt-user"}, "s3cret")
    assert client.get("/api/v1/student", headers={"Authorization": f"Bearer {token}"}).status_code == 200
    # 配置了密钥后，单独伪造 X-User-Id 不再生效
    assert client.get("/api/v1/student").status_code == 401
    assert client.get("/api/v1/student", headers={"X-User-Id": "spoof"}).status_code == 401
    assert client.get("/api/v1/student", headers={"Authorization": "Bearer not.a.token"}).status_code == 401
    expired = encode_jwt({"sub": "u", "exp": int(time.time()) - 5}, "s3cret")
    assert client.get("/api/v1/student", headers={"Authorization": f"Bearer {expired}"}).status_code == 401


def test_jwt_roundtrip_and_signature_guard():
    token = encode_jwt({"sub": "u1", "role": "student"}, "k")
    assert decode_jwt(token, "k")["sub"] == "u1"
    try:
        decode_jwt(token, "wrong")
    except ValueError as exc:
        assert "signature" in str(exc)
    else:
        raise AssertionError("wrong secret must be rejected")


def test_rate_limit_and_concurrency_limiters():
    limiter = RateLimiter(per_minute=2)
    assert limiter.allow("u") and limiter.allow("u")
    assert not limiter.allow("u")
    assert limiter.allow("other")

    slots = ConcurrencyLimiter(limit=1)
    assert slots.enter("u") and not slots.enter("u")
    assert slots.total == 1
    slots.leave("u")
    assert slots.enter("u") and slots.total == 1
    slots.leave("u")


def test_http_rate_limit_returns_429(tmp_path):
    client = TestClient(create_app(make_service(), tmp_path / "rate.sqlite3", rate_limit_per_min=1))
    headers = {"X-User-Id": "u-rate"}
    assert client.get("/api/v1/student", headers=headers).status_code == 200
    limited = client.get("/api/v1/student", headers=headers)
    assert limited.status_code == 429
    assert limited.json()["request_id"]


def test_health_metrics_and_request_id(tmp_path):
    client = TestClient(create_app(make_service(), tmp_path / "ops.sqlite3"))
    health = client.get("/healthz")
    assert health.status_code == 200 and health.json()["status"] == "ok"
    assert health.json()["schema_version"] >= 3

    response = client.get("/api/v1/student", headers={"X-User-Id": "u-ops", "X-Request-Id": "trace-1"})
    assert response.status_code == 200 and response.headers["X-Request-Id"] == "trace-1"
    metrics = client.get("/metrics").text
    assert "collab_mas_http_requests_total" in metrics
    assert "collab_mas_http_request_duration_seconds_count" in metrics


def test_quiz_idempotency_replays_and_rejects_key_reuse(tmp_path):
    client = TestClient(create_app(make_service(), tmp_path / "idem.sqlite3"))
    headers = {"X-User-Id": "u-idem", "Idempotency-Key": "quiz-1"}
    payload = {"session_id": "s1", "answers": ["考研"], "goal": "国内考研"}
    first = client.post("/api/v1/quiz", headers=headers, json=payload)
    second = client.post("/api/v1/quiz", headers=headers, json=payload)
    assert first.status_code == second.status_code == 200
    assert first.json()["utterance_id"] == second.json()["utterance_id"]
    assert second.headers["Idempotency-Replayed"] == "true"

    conflict = client.post("/api/v1/quiz", headers=headers, json={**payload, "goal": "争取保研"})
    assert conflict.status_code == 409


def test_schema_migration_is_idempotent_and_indexed(tmp_path):
    path = tmp_path / "mig.sqlite3"
    first = SQLiteSessionStore(path)
    assert first.schema_version >= 3
    second = SQLiteSessionStore(path)
    assert second.schema_version == first.schema_version
    with sqlite3.connect(path) as db:
        assert db.execute("PRAGMA journal_mode").fetchone()[0].lower() == "wal"
        indexes = {row[0] for row in db.execute("SELECT name FROM sqlite_master WHERE type='index'")}
    assert {"idx_mvp_utterances_session", "idx_mvp_results_session"} <= indexes


def test_llm_retry_succeeds_with_backoff(monkeypatch):
    class Flaky:
        name = "flaky"
        model_id = "flaky"
        cost_per_1k_tokens_usd = 0

        def __init__(self):
            self.calls = 0

        def generate(self, messages, **_):
            self.calls += 1
            if self.calls <= 2:
                raise RuntimeError("upstream 502")
            return LLMResponse(text=json.dumps([{"text": "建议先核对招生目录。", "topic": "pathway"}],
                                              ensure_ascii=False),
                               provider_name="flaky", model_id="flaky", confidence=.95,
                               confidence_source="token_logprob", usage=TokenUsage(total_tokens=100))

    monkeypatch.setenv("COLLAB_MAS_LLM_RETRIES", "2")
    provider = Flaky()
    service = make_service(provider)
    profile = StudentProfileState(school_tier="双非", major="计算机", grade="大三",
                                  avg_score=82, target_paths=["考研"])
    world = SharedWorldModel(session_id="retry", profile=profile)
    result = service.run("我想跨考", world, SharedCausalGraph(), "UTT_retry")
    assert provider.calls >= 3
    assert service.stats["llm_retries_total"] == 2
    assert result.segments


def test_circuit_breaker_opens_and_recovers():
    breaker = CircuitBreaker(threshold=2, cooldown=60)
    assert breaker.allow()
    breaker.record_failure()
    assert breaker.allow()
    breaker.record_failure()
    assert not breaker.allow()
    breaker.record_success()
    assert breaker.allow()


def test_error_envelope_for_http_validation_and_auth(tmp_path):
    client = TestClient(create_app(make_service(), tmp_path / "errors.sqlite3"))
    missing = client.get("/api/v1/unknown", headers={"X-User-Id": "u-err"})
    assert missing.status_code == 404
    assert missing.json()["code"] == "not_found" and missing.json()["request_id"]

    invalid = client.post("/api/v1/quiz", headers={"X-User-Id": "u-err"}, json={"answers": []})
    assert invalid.status_code == 422
    assert invalid.json()["code"] == "validation_error"
    assert invalid.json()["request_id"] == invalid.headers["X-Request-Id"]

    unauth = client.get("/api/v1/student")
    assert unauth.status_code == 401 and unauth.json()["code"] == "unauthorized"


def test_unhandled_error_returns_envelope_without_leaking_details(tmp_path):
    class BrokenStore(SQLiteSessionStore):
        def load_twin(self, db, user_id):
            raise RuntimeError("boom-secret")

    app = create_app(make_service(), BrokenStore(tmp_path / "broken.sqlite3"))
    response = TestClient(app, raise_server_exceptions=False).get(
        "/api/v1/student", headers={"X-User-Id": "u-broken"})
    assert response.status_code == 500
    assert response.json()["code"] == "internal_error"
    assert "boom-secret" not in response.json()["detail"]


def test_body_size_limit_rejects_oversized_payload(tmp_path):
    client = TestClient(create_app(make_service(), tmp_path / "body.sqlite3", max_body_bytes=64))
    response = client.post("/api/v1/quiz", headers={"X-User-Id": "u-body"},
                           json={"session_id": "s" * 200})
    assert response.status_code == 413
    assert response.json()["code"] == "payload_too_large"


def test_request_timeout_returns_504(tmp_path):
    class SlowStore(SQLiteSessionStore):
        def load_twin(self, db, user_id):
            time.sleep(0.3)
            return super().load_twin(db, user_id)

    app = create_app(make_service(), SlowStore(tmp_path / "slow.sqlite3"), request_timeout=0.05)
    response = TestClient(app).get("/api/v1/student", headers={"X-User-Id": "u-slow"})
    assert response.status_code == 504
    assert response.json()["code"] == "timeout"


def test_lifespan_cleanup_and_shutdown_flag(tmp_path):
    app = create_app(make_service(), tmp_path / "life.sqlite3", cleanup_interval=0)
    with TestClient(app) as client:
        assert client.get("/healthz").status_code == 200
        assert app.state.shutting_down is False
    assert app.state.shutting_down is True


def test_cleanup_prunes_expired_rows(tmp_path):
    store = SQLiteSessionStore(tmp_path / "clean.sqlite3")
    old = time.time() - 10 * 86400
    with store.transaction() as db:
        db.execute("INSERT INTO mvp_idempotency(user_id,key,endpoint,request_hash,body,created_at) "
                   "VALUES(?,?,?,?,?,?)", ("u", "k", "quiz", "h", "{}", old))
        db.execute("INSERT INTO mvp_results(id,user_id,session_id,result,created_at) VALUES(?,?,?,?,?)",
                   ("UTT_old", "u", "s", "{}", old))
        db.execute("INSERT INTO mvp_utterances(id,user_id,session_id,kind,text,timestamp) "
                   "VALUES(?,?,?,?,?,datetime(?, 'unixepoch'))",
                   ("UTT_old_msg", "u", "s", "message", "hi", old))
    assert store.cleanup(idempotency_ttl=3600, retention=86400) == {
        "idempotency": 1, "results": 1, "utterances": 1}
    with store.transaction() as db:
        assert db.execute("SELECT COUNT(*) FROM mvp_results").fetchone()[0] == 0
        assert db.execute("SELECT COUNT(*) FROM mvp_idempotency").fetchone()[0] == 0
