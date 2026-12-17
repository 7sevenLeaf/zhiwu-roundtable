"""Concurrency, SQLite WAL contention, Keep-Alive pooling, GZip/ETag/304 transfer,
and thin-client download endpoint tests.
"""
from __future__ import annotations

import hashlib
import json
import threading
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from types import SimpleNamespace
from urllib.parse import quote

import pytest
from fastapi.testclient import TestClient

from agent_orchestrator.checkpoint import Checkpoint, SQLiteCheckpointStore
from collab_mas.frontend_api import InterviewService, _resolve_session_workers, create_app
from collab_mas.models.openai_compat import OpenAICompatProvider
from collab_mas.server_store import ServerStore

BACKEND = Path(__file__).resolve().parents[1]


class SlowFakeAdapter:
    """Thread-safe fake adapter with configurable latency and optional gate."""

    def __init__(self, *, speak_delay_s: float = 0.28, gate: threading.Event | None = None):
        self.personas = [
            SimpleNamespace(**item)
            for item in json.loads((BACKEND / "roundtable" / "personas.json").read_text(encoding="utf-8"))
        ]
        self.speak_delay_s = speak_delay_s
        self.gate = gate
        self._lock = threading.Lock()
        self._seq = 0
        self.engine = SimpleNamespace(sessions={})

    def new_session(self, anchor, teacher_ids):
        with self._lock:
            self._seq += 1
            sid = f"eng-{self._seq}"
            sess = SimpleNamespace(
                id=sid,
                anchor=anchor,
                teacher_ids=list(teacher_ids),
                board={"open": []},
                facts=[],
                log=[],
                memories=[],
            )
            self.engine.sessions[sid] = sess
            return sess

    def restore_session(self, record):
        return self.new_session(record.config["goal"], [r["id"] for r in record.roles if r["type"] == "teacher"])

    def accept_student(self, session, message):
        session.facts.append(message)
        session.log.append({"role": "student", "text": message})

    def student_followup(self, session, config, previous):
        return f"围绕「{config['goal']}」，每周{config['weeklyHours']:g}小时先做什么？"

    def speak(self, session, persona_id, message, speaker_idx=0):
        if self.gate is not None:
            self.gate.wait(timeout=5.0)
        if self.speak_delay_s > 0:
            time.sleep(self.speak_delay_s)
        persona = next(item for item in self.personas if item.id == persona_id)
        session.board["open"] = [f"核实 {session.id} 目标官方要求"]
        reply = {
            "text": (
                f"[{session.id}] 针对「{message[:24]}」，{persona.title}建议先做可验证小实验并记录量化结果。"
            ),
        }
        evidence = [{
            "pair_id": f"KB_{session.id}_{persona_id}",
            "kb_scope": "public_admissions",
            "source": "官方政策",
            "student_context": f"{session.id}:{persona.title}",
            "mentor_response": "先验证核心假设。",
            "source_url": "https://example.com/policy",
        }]
        return reply, evidence


def _session_body(goal: str, turns: int = 2) -> dict:
    return {
        "caseId": "preset-research-career",
        "config": {
            "major": "软件工程",
            "grade": 2,
            "goal": goal,
            "weeklyHours": 8,
            "maxTurns": turns,
            "courses": ["数据结构"],
        },
        "roleIds": ["stu-default", "T05_research", "T09_career"],
    }


def _wait_completed(client: TestClient, session_id: str, headers: dict[str, str], timeout_s: float = 10.0) -> dict:
    deadline = time.monotonic() + timeout_s
    latest = None
    while time.monotonic() < deadline:
        resp = client.get(f"/api/v1/sessions/{session_id}", headers=headers)
        assert resp.status_code == 200
        latest = resp.json()
        if latest["status"] == "completed":
            return latest
        if latest["status"] == "failed":
            pytest.fail(f"Session {session_id} failed: {latest.get('failure')}")
        time.sleep(0.015)
    pytest.fail(f"Session {session_id} timed out: {latest}")


# ---------------------------------------------------------------------------
# 1. Multi-session true parallel execution + memory release + worker clamping
# ---------------------------------------------------------------------------


def test_four_sessions_execute_in_parallel_and_release_engine_memory(tmp_path, monkeypatch):
    monkeypatch.delenv("ZHIWU_SESSION_WORKERS", raising=False)
    assert _resolve_session_workers(None) == 16
    monkeypatch.setenv("ZHIWU_SESSION_WORKERS", "999")
    assert _resolve_session_workers(None) == 64
    monkeypatch.setenv("ZHIWU_SESSION_WORKERS", "0")
    assert _resolve_session_workers(None) == 1
    monkeypatch.delenv("ZHIWU_SESSION_WORKERS", raising=False)

    speak_delay = 0.28
    adapter = SlowFakeAdapter(speak_delay_s=speak_delay)
    store = ServerStore(tmp_path / "parallel.sqlite3")
    service = InterviewService(adapter, tmp_path / "parallel.sqlite3", server_store=store)
    assert service.use_sqlite_sessions is True
    assert service.max_workers == 16

    with TestClient(create_app(service)) as client:
        info = client.get("/api/v1/server/info", params={"probe": "false"}).json()
        assert info["concurrency"]["sessionWorkers"] == 16
        assert info["concurrency"]["activeSessions"] == 0

        # Submit 4 independent user sessions concurrently; serial execution would take >= 4 * 0.28s = 1.12s.
        tokens = []
        for idx in range(4):
            tok_resp = client.post("/api/v1/access-sessions")
            assert tok_resp.status_code == 201
            tokens.append({"Authorization": f"Bearer {tok_resp.json()['accessToken']}"})

        t0 = time.perf_counter()
        session_ids: list[tuple[int, str]] = []
        for idx in range(4):
            goal = f"并行测试目标-{idx}-比较科研与工程路径"
            res = client.post(
                "/api/v1/sessions",
                json=_session_body(goal, turns=2),
                headers={**tokens[idx], "Idempotency-Key": f"parallel-{idx}"},
            )
            assert res.status_code == 202
            session_ids.append((idx, res.json()["id"]))

        snapshots = {}
        with ThreadPoolExecutor(max_workers=4) as waiter:
            futs = {
                waiter.submit(_wait_completed, client, sid, tokens[idx]): (idx, sid)
                for idx, sid in session_ids
            }
            for fut in as_completed(futs):
                idx, sid = futs[fut]
                snapshots[idx] = fut.result()
        elapsed = time.perf_counter() - t0

        # Must run truly in parallel (each session runs 2 rounds = >=2 * 0.28s = 0.56s;
        # serialized across 4 sessions would take >= 2.24s).
        assert elapsed < 1.4, f"Expected parallel execution < 1.4s, got {elapsed:.3f}s"

        # Verify zero cross-session contamination & clean memory release.
        for idx, sid in session_ids:
            snap = snapshots[idx]
            assert snap["progress"]["completedRounds"] == 2
            assert snap["progress"]["remainingTurns"] == 0
            assert len(snap["turns"]) >= 4
            assert f"并行测试目标-{idx}" in snap["turns"][0]["text"]
            assert snap["turns"][1]["roleId"] in {"T05_research", "T09_career"}
            assert snap["turns"][-1]["round"] == 2
            record = service.records[sid]
            assert record.engine_session is None
        assert adapter.engine.sessions == {}


# ---------------------------------------------------------------------------
# 2. 16-Thread SQLite WAL contention stress (ServerStore + CheckpointStore)
# ---------------------------------------------------------------------------


def test_sqlite_wal_16_thread_concurrent_writes_zero_lock_errors(tmp_path):
    store = ServerStore(tmp_path / "stress_server.db")
    ckpt_store = SQLiteCheckpointStore(tmp_path / "stress_ckpt.db")

    # Verify PRAGMA tuning on both stores.
    with store._connect() as conn:
        assert conn.execute("PRAGMA busy_timeout").fetchone()[0] == 30000
        assert conn.execute("PRAGMA temp_store").fetchone()[0] == 2  # MEMORY
        assert conn.execute("PRAGMA cache_size").fetchone()[0] == -32000
    with ckpt_store._connect() as conn:
        assert conn.execute("PRAGMA busy_timeout").fetchone()[0] == 30000
        assert conn.execute("PRAGMA temp_store").fetchone()[0] == 2
        assert conn.execute("PRAGMA cache_size").fetchone()[0] == -32000

    errors: list[Exception] = []
    barrier = threading.Barrier(16)

    def worker(tid: int) -> None:
        try:
            barrier.wait(timeout=5.0)
            user, _tok = store.register_user(f"user_{tid:02d}", "pass1234", display_name=f"同学{tid}")
            uid = user["id"]
            for step in range(5):
                store.upsert_project(uid, {"id": f"proj-{tid}-{step}", "title": f"项目{tid}-{step}"})
                store.save_session(
                    f"sess-{tid}-{step}",
                    owner_id=f"user:{uid}",
                    user_id=uid,
                    access_id=f"tok-{tid}",
                    case_id="preset-research-career",
                    status="completed",
                    version=step + 1,
                    persisted_payload={"id": f"sess-{tid}-{step}", "version": step + 1},
                )
                ckpt_store.put(
                    Checkpoint(
                        thread_id=f"thread-{tid}",
                        checkpoint_id=f"cp-{tid}-{step}",
                        parent_checkpoint_id=f"cp-{tid}-{step - 1}" if step > 0 else None,
                        step=step,
                        channel_values={"tid": tid, "step": step},
                        channel_versions={"tid": step + 1, "step": step + 1},
                    )
                )
        except Exception as exc:  # pragma: no cover - captured for assertion
            errors.append(exc)

    threads = [threading.Thread(target=worker, args=(i,)) for i in range(16)]
    for t in threads:
        t.start()
    for t in threads:
        t.join(timeout=30.0)
        assert not t.is_alive()

    assert errors == [], f"Unexpected SQLite concurrency errors: {errors}"
    assert len(store.load_all_sessions()) == 16 * 5
    for tid in range(16):
        latest = ckpt_store.get_latest(f"thread-{tid}")
        assert latest is not None
        assert latest.step == 4


# ---------------------------------------------------------------------------
# 3. OpenAICompatProvider Keep-Alive session pooling + monkeypatch support
# ---------------------------------------------------------------------------


def test_openai_compat_keepalive_pooling_and_monkeypatch_compat(monkeypatch):
    accept_count = 0
    request_count = 0

    class KeepAliveHandler(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"

        def log_message(self, format, *args):  # noqa: A002
            return

        def do_POST(self):
            nonlocal request_count
            request_count += 1
            length = int(self.headers.get("Content-Length", "0"))
            _ = self.rfile.read(length)
            body = json.dumps({
                "id": f"cmpl-{request_count}",
                "choices": [{"message": {"content": f"reply-{request_count}"}}],
                "usage": {"prompt_tokens": 10, "completion_tokens": 5},
            }).encode("utf-8")
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Connection", "keep-alive")
            self.end_headers()
            self.wfile.write(body)

    class CountingHTTPServer(ThreadingHTTPServer):
        def get_request(self):
            nonlocal accept_count
            accept_count += 1
            return super().get_request()

    server = CountingHTTPServer(("127.0.0.1", 0), KeepAliveHandler)
    port = server.server_address[1]
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        provider = OpenAICompatProvider(
            name="test_qwen",
            family="qwen",
            base_url=f"http://127.0.0.1:{port}/v1",
            model_id="qwen4-test",
            local_server=True,
        )
        assert provider._http_session.trust_env is False
        adapter = provider._http_session.get_adapter("http://127.0.0.1")
        assert adapter._pool_maxsize >= 64

        for idx in range(6):
            res = provider.generate(
                [{"role": "system", "content": "sys"}, {"role": "user", "content": f"hello-{idx}"}],
                max_tokens=32,
            )
            assert res.text == f"reply-{idx + 1}"

        assert request_count == 6
        # True HTTP/1.1 Keep-Alive reuses the TCP socket instead of opening 6 connections.
        assert accept_count <= 2, f"Expected TCP Keep-Alive reuse (<=2 accepts), got {accept_count}"

        # Monkeypatching collab_mas.models.openai_compat.requests.post must still work seamlessly.
        patched_calls = []

        def fake_post(url, **kwargs):
            patched_calls.append(url)
            resp = SimpleNamespace(
                status_code=200,
                raise_for_status=lambda: None,
                json=lambda: {
                    "choices": [{"message": {"content": "monkeypatched-ok"}}],
                    "usage": {"prompt_tokens": 3, "completion_tokens": 2},
                },
            )
            return resp

        monkeypatch.setattr("collab_mas.models.openai_compat.requests.post", fake_post)
        patched_res = provider.generate(
            [{"role": "system", "content": "sys"}, {"role": "user", "content": "hi"}],
            max_tokens=16,
        )
        assert patched_res.text == "monkeypatched-ok"
        assert len(patched_calls) == 1
    finally:
        server.shutdown()
        server.server_close()


# ---------------------------------------------------------------------------
# 4. GZip compression on /api/v1/personas/lepis (> 70% reduction)
# ---------------------------------------------------------------------------


def test_gzip_compression_on_lepis_personas(tmp_path):
    service = InterviewService(SlowFakeAdapter(speak_delay_s=0.0), tmp_path / "gzip.json")
    with TestClient(create_app(service)) as client:
        resp = client.get("/api/v1/personas/lepis", headers={"Accept-Encoding": "gzip"})
        assert resp.status_code == 200
        assert resp.headers.get("content-encoding") == "gzip"

        uncompressed_bytes = len(resp.content)
        compressed_bytes = int(resp.headers["content-length"])
        assert uncompressed_bytes > 100_000
        reduction = 1.0 - (compressed_bytes / uncompressed_bytes)
        assert reduction > 0.70, (
            f"Expected >70% gzip reduction on /personas/lepis, got {reduction:.1%} "
            f"({compressed_bytes} / {uncompressed_bytes})"
        )


# ---------------------------------------------------------------------------
# 5. Conditional ETag + If-None-Match -> 304 Not Modified & SPA Cache-Control
# ---------------------------------------------------------------------------


def test_etag_304_conditional_requests_and_spa_asset_caching(tmp_path):
    dist_dir = tmp_path / "dist"
    (dist_dir / "assets").mkdir(parents=True)
    (dist_dir / "index.html").write_text("<!doctype html><html><body>SPA</body></html>", encoding="utf-8")
    (dist_dir / "assets" / "app-hash123.js").write_text("console.log('zhiwu');", encoding="utf-8")

    gate = threading.Event()
    service = InterviewService(SlowFakeAdapter(speak_delay_s=0.0, gate=gate), tmp_path / "etag.json")
    with TestClient(create_app(service, frontend_dist=dist_dir)) as client:
        # 5a. /api/v1/catalog ETag -> 304
        cat1 = client.get("/api/v1/catalog")
        assert cat1.status_code == 200
        cat_etag = cat1.headers["etag"]
        assert cat_etag.startswith('W/"catalog-')
        assert "max-age=300" in cat1.headers["cache-control"]
        cat2 = client.get("/api/v1/catalog", headers={"If-None-Match": cat_etag})
        assert cat2.status_code == 304
        assert cat2.content == b""

        # 5b. /api/v1/personas/lepis ETag -> 304
        lep1 = client.get("/api/v1/personas/lepis")
        assert lep1.status_code == 200
        lep_etag = lep1.headers["etag"]
        assert lep_etag.startswith('W/"lepis-')
        assert "max-age=300" in lep1.headers["cache-control"]
        lep2 = client.get("/api/v1/personas/lepis", headers={"If-None-Match": lep_etag})
        assert lep2.status_code == 304
        assert lep2.content == b""

        # 5c. CORS preflight allows If-None-Match
        preflight = client.options(
            "/api/v1/catalog",
            headers={
                "Origin": "http://127.0.0.1:5173",
                "Access-Control-Request-Method": "GET",
                "Access-Control-Request-Headers": "If-None-Match",
            },
        )
        assert preflight.status_code == 200
        assert "if-none-match" in preflight.headers.get("access-control-allow-headers", "").lower()

        # 5d. /api/v1/sessions/{id} ETag -> 304 while version unchanged, 200 after version bump
        tok = client.post("/api/v1/access-sessions").json()["accessToken"]
        headers = {"Authorization": f"Bearer {tok}"}
        created = client.post(
            "/api/v1/sessions",
            json=_session_body("ETag 条件轮询验证", turns=2),
            headers={**headers, "Idempotency-Key": "etag-session"},
        )
        assert created.status_code == 202
        sid = created.json()["id"]

        # Wait until student turn 1 completes and worker blocks at teacher speak gate.
        snap_before = None
        for _ in range(100):
            r = client.get(f"/api/v1/sessions/{sid}", headers=headers)
            assert r.status_code == 200
            if len(r.json()["turns"]) >= 1:
                snap_before = r
                break
            time.sleep(0.015)
        assert snap_before is not None
        etag_before = snap_before.headers["etag"]
        assert etag_before == f'W/"{sid}-v{snap_before.json()["version"]}"'
        assert snap_before.headers["cache-control"] == "no-cache"

        # Same version -> 304 Not Modified with 0-byte body!
        not_mod = client.get(
            f"/api/v1/sessions/{sid}",
            headers={**headers, "If-None-Match": etag_before},
        )
        assert not_mod.status_code == 304
        assert not_mod.content == b""
        assert not_mod.headers["etag"] == etag_before

        # Release gate so session finishes -> old ETag now returns 200 with newer ETag!
        gate.set()
        completed = _wait_completed(client, sid, headers)
        refreshed = client.get(
            f"/api/v1/sessions/{sid}",
            headers={**headers, "If-None-Match": etag_before},
        )
        assert refreshed.status_code == 200
        assert refreshed.headers["etag"] != etag_before
        assert refreshed.json()["version"] == completed["version"]

        # 5e. SPA immutable asset caching vs no-cache index.html
        asset = client.get("/assets/app-hash123.js")
        assert asset.status_code == 200
        assert asset.headers["cache-control"] == "public, max-age=31536000, immutable"
        index = client.get("/")
        assert index.status_code == 200
        assert index.headers["cache-control"] == "no-cache"


# ---------------------------------------------------------------------------
# 6. GET /api/v1/client/download + features.clientDownload
# ---------------------------------------------------------------------------


def test_client_download_endpoint_and_sha256_header(tmp_path, monkeypatch):
    service = InterviewService(SlowFakeAdapter(speak_delay_s=0.0), tmp_path / "dl.json")
    with TestClient(create_app(service)) as client:
        # Unconfigured -> 404 and features.clientDownload is False
        monkeypatch.delenv("ZHIWU_CLIENT_EXE_PATH", raising=False)
        info_off = client.get("/api/v1/server/info", params={"probe": "false"}).json()
        assert info_off["features"]["clientDownload"] is False
        assert client.get("/api/v1/client/download").status_code == 404

        # Configured -> 200, exact bytes, X-File-SHA256, RFC5987 Content-Disposition
        fake_exe = tmp_path / "智晤圆桌客户端.exe"
        payload = b"MZ\x90\x00ZHIWU-THIN-CLIENT-BINARY-FIXTURE" * 64
        fake_exe.write_bytes(payload)
        expected_sha = hashlib.sha256(payload).hexdigest()
        monkeypatch.setenv("ZHIWU_CLIENT_EXE_PATH", str(fake_exe))

        info_on = client.get("/api/v1/server/info", params={"probe": "false"}).json()
        assert info_on["features"]["clientDownload"] is True

        dl = client.get("/api/v1/client/download")
        assert dl.status_code == 200
        assert dl.content == payload
        assert dl.headers["x-file-sha256"] == expected_sha
        cd = dl.headers["content-disposition"]
        assert 'filename="zhiwu-roundtable-client.exe"' in cd
        assert f"filename*=UTF-8''{quote('智晤圆桌客户端.exe')}" in cd
