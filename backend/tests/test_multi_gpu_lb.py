"""Unit tests for the Multi-GPU Sticky-Prefix Load Balancer (`scripts/lab_scale_out/multi_gpu_lb.py`).

Spins up ephemeral loopback mock OpenAI HTTP servers (zero GPUs touched) and verifies:
  1. Sticky-prefix affinity (same `system` prompt or `X-Session-Id` hits preferred replica).
  2. Least-in-flight spillover when preferred replica is busy (`in_flight > min_in_flight + 1`).
  3. SSE streaming passthrough integrity (chunk-by-chunk UTF-8 Chinese text + `[DONE]`).
  4. Automatic failover when a replica is shut down or returns HTTP 503 (both JSON & SSE).
  5. `/health`, `/v1/models`, `/metrics`, and `/lb/status` accuracy.
  6. Static validation of `scale_start.sh` & `scale_stop.sh` (LF line endings, warning banner,
     `/gly/大创_智晤圆桌` path consistency, zero stale `/gly/zhiwu-roundtable` references).
"""
from __future__ import annotations

import importlib.util
import json
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any

from fastapi.testclient import TestClient

REPO_ROOT = Path(__file__).resolve().parents[2]
SCALE_DIR = REPO_ROOT / "scripts" / "lab_scale_out"
LB_PATH = SCALE_DIR / "multi_gpu_lb.py"

_spec = importlib.util.spec_from_file_location("multi_gpu_lb", LB_PATH)
assert _spec is not None and _spec.loader is not None
lb_mod = importlib.util.module_from_spec(_spec)
import sys  # noqa: E402

sys.modules["multi_gpu_lb"] = lb_mod
_spec.loader.exec_module(lb_mod)


class _MockReplicaServer:
    """Ephemeral loopback mock llama-server supporting JSON, SSE UTF-8 streaming, delay, and fault injection."""

    def __init__(
        self,
        replica_name: str,
        *,
        delay_s: float = 0.0,
        fail_503: bool = False,
        unhealthy: bool = False,
    ) -> None:
        self.replica_name = replica_name
        self.delay_s = float(delay_s)
        self.fail_503 = bool(fail_503)
        self.unhealthy = bool(unhealthy)
        self.requests_seen: list[dict[str, Any]] = []
        self._lock = threading.Lock()
        self._server = ThreadingHTTPServer(("127.0.0.1", 0), self._make_handler())
        self.port = self._server.server_address[1]
        self.url = f"http://127.0.0.1:{self.port}"
        self._thread = threading.Thread(target=self._server.serve_forever, daemon=True)
        self._closed = False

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
                    if parent.unhealthy:
                        self._send_json(503, {"status": "loading"})
                    else:
                        self._send_json(200, {"status": "ok", "replica": parent.replica_name})
                elif self.path == "/v1/models":
                    self._send_json(
                        200,
                        {"object": "list", "data": [{"id": "qwen-local-server", "object": "model"}]},
                    )
                elif self.path == "/metrics":
                    body = f'llamacpp_requests_processing{{replica="{parent.replica_name}"}} 0\n'.encode("utf-8")
                    self.send_response(200)
                    self.send_header("Content-Type", "text/plain; charset=utf-8")
                    self.send_header("Content-Length", str(len(body)))
                    self.end_headers()
                    self.wfile.write(body)
                else:
                    self._send_json(404, {"error": "not found"})

            def do_POST(self) -> None:
                if self.path != "/v1/chat/completions":
                    self._send_json(404, {"error": "not found"})
                    return
                length = int(self.headers.get("Content-Length", "0"))
                body = json.loads(self.rfile.read(length).decode("utf-8"))
                with parent._lock:
                    parent.requests_seen.append(body)

                if parent.fail_503:
                    self._send_json(503, {"error": {"message": f"{parent.replica_name} overloaded"}})
                    return

                if parent.delay_s > 0:
                    time.sleep(parent.delay_s)

                if body.get("stream"):
                    self.send_response(200)
                    self.send_header("Content-Type", "text/event-stream; charset=utf-8")
                    self.end_headers()
                    chunks = [
                        f"来自{parent.replica_name}的",
                        "中文流式回复：",
                        "请先核对目标院校专业目录。",
                    ]
                    for part in chunks:
                        ev = {
                            "id": f"chatcmpl-{parent.replica_name}",
                            "object": "chat.completion.chunk",
                            "choices": [{"index": 0, "delta": {"content": part}, "finish_reason": None}],
                        }
                        self.wfile.write(f"data: {json.dumps(ev, ensure_ascii=False)}\n\n".encode("utf-8"))
                        self.wfile.flush()
                    self.wfile.write(b"data: [DONE]\n\n")
                    self.wfile.flush()
                    return

                self._send_json(
                    200,
                    {
                        "id": f"chatcmpl-{parent.replica_name}",
                        "object": "chat.completion",
                        "model": body.get("model", "qwen-local-server"),
                        "choices": [
                            {
                                "index": 0,
                                "message": {
                                    "role": "assistant",
                                    "content": f"replica={parent.replica_name}: 收到升学规划请求。",
                                },
                                "finish_reason": "stop",
                            }
                        ],
                        "usage": {"prompt_tokens": 30, "completion_tokens": 15, "total_tokens": 45},
                    },
                )

        return Handler

    def start(self) -> "_MockReplicaServer":
        self._thread.start()
        return self

    def stop(self) -> None:
        if not self._closed:
            self._closed = True
            self._server.shutdown()
            self._server.server_close()

    def __enter__(self) -> "_MockReplicaServer":
        return self.start()

    def __exit__(self, *_exc: Any) -> None:
        self.stop()


def _payload(system: str, user: str, *, stream: bool = False) -> dict[str, Any]:
    return {
        "model": "qwen-local-server",
        "messages": [
            {"role": "system", "content": system},
            {"role": "user", "content": user},
        ],
        "stream": stream,
        "max_tokens": 64,
    }


# ---------------------------------------------------------------------------
# 1. Sticky-Prefix Affinity + Status/Health/Models/Metrics Accuracy
# ---------------------------------------------------------------------------


def test_sticky_prefix_affinity_and_status_endpoints():
    with _MockReplicaServer("gpu0") as r0, _MockReplicaServer("gpu1") as r1, _MockReplicaServer("gpu2") as r2:
        spec = f"{r0.url}:gpu0,{r1.url}:gpu1,{r2.url}:gpu2"
        replicas = lb_mod.parse_backends_spec(spec)
        assert [r.gpu_id for r in replicas] == ["gpu0", "gpu1", "gpu2"]

        app = lb_mod.create_lb_app(replicas, health_interval_s=10.0)
        with TestClient(app) as client:
            h = client.get("/health")
            assert h.status_code == 200
            assert h.json() == {"status": "ok", "healthy_replicas": 3, "total_replicas": 3}

            m = client.get("/v1/models")
            assert m.status_code == 200
            assert m.json()["data"][0]["id"] == "qwen-local-server"

            # Same system prompt must stick deterministically to the same preferred replica
            sys_prompt = "你是智晤圆桌的科研与项目导师，保持专业且严谨。"
            routed_gpus = []
            for turn in range(5):
                resp = client.post("/v1/chat/completions", json=_payload(sys_prompt, f"第{turn}轮追问"))
                assert resp.status_code == 200
                routed_gpus.append(resp.headers["x-lb-replica"])
                assert resp.headers["x-lb-route"] == "sticky"
            assert len(set(routed_gpus)) == 1

            # Same X-Session-Id also sticks deterministically even if system prompt varies
            sid_gpus = []
            for idx in range(4):
                resp = client.post(
                    "/v1/chat/completions",
                    headers={"X-Session-Id": "session-alpha-42"},
                    json=_payload(f"不同提示词{idx}", "问题"),
                )
                assert resp.status_code == 200
                sid_gpus.append(resp.headers["x-lb-replica"])
            assert len(set(sid_gpus)) == 1

            # Distinct system prompts spread across multiple replicas
            spread = set()
            for idx in range(18):
                resp = client.post("/v1/chat/completions", json=_payload(f"导师角色槽位#{idx}-独立前缀", "测试"))
                assert resp.status_code == 200
                spread.add(resp.headers["x-lb-replica"])
            assert len(spread) >= 2

            # Verify /lb/status and /metrics telemetry accuracy
            status = client.get("/lb/status").json()
            assert status["status"] == "ok"
            assert status["healthy_replicas"] == 3
            assert status["routing"]["total_routed"] == 27
            assert status["routing"]["sticky_hits"] == 27
            assert status["routing"]["failovers"] == 0
            assert sum(r["total_requests"] for r in status["replicas"]) == 27
            assert all(r["in_flight"] == 0 and r["errors"] == 0 for r in status["replicas"])

            prom = client.get("/metrics")
            assert prom.status_code == 200
            assert "zhiwu_lb_healthy_replicas 3" in prom.text
            assert "zhiwu_lb_sticky_hits_total 27" in prom.text


# ---------------------------------------------------------------------------
# 2. Least-In-Flight Spillover Under Burst
# ---------------------------------------------------------------------------


def test_least_in_flight_spillover_when_preferred_replica_busy():
    # Pure state-level determinism check + live concurrent spillover verification
    replicas = lb_mod.parse_backends_spec("http://127.0.0.1:19001:gpu0,http://127.0.0.1:19002:gpu1")
    state = lb_mod.StickyLoadBalancerState(replicas, spillover_delta=1)
    key = "sys:科研导师前缀"

    pref, mode1 = state.select_replica(key)
    assert pref is not None and mode1 == "sticky"
    other = next(r for r in replicas if r.url != pref.url)

    # When preferred has in_flight=1 and other has 0 (diff <= 1), still stays sticky!
    pref.in_flight = 1
    chosen2, mode2 = state.select_replica(key)
    assert chosen2 is pref and mode2 == "sticky"

    # When preferred has in_flight=2 and other has 0 (diff > 1), MUST spill over to least-in-flight replica!
    pref.in_flight = 2
    chosen3, mode3 = state.select_replica(key)
    assert chosen3 is other and mode3 == "spillover"
    assert state.spillover_routes == 1

    # Live HTTP concurrent burst test against slow mock servers
    with _MockReplicaServer("gpu0", delay_s=0.35) as r0, _MockReplicaServer("gpu1", delay_s=0.35) as r1:
        live_replicas = lb_mod.parse_backends_spec(f"{r0.url}:gpu0,{r1.url}:gpu1")
        app = lb_mod.create_lb_app(live_replicas, health_interval_s=10.0, spillover_delta=1)
        with TestClient(app) as client:
            same_payload = _payload("固定前缀-突发流量测试", "同一前缀并发4路")

            def _send(_i: int) -> tuple[int, str, str]:
                resp = client.post("/v1/chat/completions", json=same_payload)
                return resp.status_code, resp.headers["x-lb-replica"], resp.headers["x-lb-route"]

            with ThreadPoolExecutor(max_workers=4) as pool:
                results = list(pool.map(_send, range(4)))

            assert all(code == 200 for code, _, _ in results)
            # With 4 simultaneous identical-prefix requests and spillover_delta=1, BOTH replicas receive traffic!
            hit_gpus = {gpu for _, gpu, _ in results}
            assert len(hit_gpus) == 2
            status = client.get("/lb/status").json()
            assert status["routing"]["spillover_routes"] >= 1
            assert all(r["in_flight"] == 0 for r in status["replicas"])


# ---------------------------------------------------------------------------
# 3. SSE Streaming Passthrough Integrity (UTF-8 Chinese Chunks)
# ---------------------------------------------------------------------------


def test_sse_streaming_utf8_chinese_passthrough_integrity():
    with _MockReplicaServer("gpu0") as r0, _MockReplicaServer("gpu1") as r1:
        replicas = lb_mod.parse_backends_spec(f"{r0.url}:gpu0,{r1.url}:gpu1")
        app = lb_mod.create_lb_app(replicas, health_interval_s=10.0)
        with TestClient(app) as client:
            payload = _payload("流式测试导师", "请流式输出中文建议", stream=True)
            assembled: list[str] = []
            saw_done = False
            with client.stream("POST", "/v1/chat/completions", json=payload) as resp:
                assert resp.status_code == 200
                assert "text/event-stream" in resp.headers["content-type"]
                chosen_gpu = resp.headers["x-lb-replica"]
                assert chosen_gpu in {"gpu0", "gpu1"}
                for raw_line in resp.iter_lines():
                    if not raw_line or not raw_line.startswith("data: "):
                        continue
                    data = raw_line[6:].strip()
                    if data == "[DONE]":
                        saw_done = True
                        break
                    obj = json.loads(data)
                    assembled.append(obj["choices"][0]["delta"]["content"])

            assert saw_done is True
            full_text = "".join(assembled)
            assert f"来自{chosen_gpu}的中文流式回复：请先核对目标院校专业目录。" == full_text
            status = client.get("/lb/status").json()
            assert all(r["in_flight"] == 0 for r in status["replicas"])
            chosen_stat = next(r for r in status["replicas"] if r["gpu_id"] == chosen_gpu)
            assert chosen_stat["total_requests"] == 1
            assert chosen_stat["avg_latency_ms"] >= 0.0


# ---------------------------------------------------------------------------
# 4. Automatic Failover (Dead Backend & HTTP 503) for JSON and SSE
# ---------------------------------------------------------------------------


def test_automatic_failover_on_closed_and_503_backends():
    with _MockReplicaServer("gpu0") as r0, _MockReplicaServer("gpu1") as r1:
        replicas = lb_mod.parse_backends_spec(f"{r0.url}:gpu0,{r1.url}:gpu1")
        app = lb_mod.create_lb_app(replicas, health_interval_s=60.0)
        with TestClient(app) as client:
            # Find which replica handles key_a, then shut it down mid-flight!
            key_payload = _payload("故障切换测试-主节点", "请回答")
            first = client.post("/v1/chat/completions", json=key_payload)
            assert first.status_code == 200
            primary_gpu = first.headers["x-lb-replica"]
            primary_srv = r0 if primary_gpu == "gpu0" else r1
            backup_gpu = "gpu1" if primary_gpu == "gpu0" else "gpu0"

            # Hard-stop primary replica -> LB must automatically fail over to backup!
            primary_srv.stop()

            # A. Non-streaming JSON failover
            failover_json = client.post("/v1/chat/completions", json=key_payload)
            assert failover_json.status_code == 200
            assert failover_json.headers["x-lb-replica"] == backup_gpu
            assert f"replica={backup_gpu}" in failover_json.json()["choices"][0]["message"]["content"]

            status = client.get("/lb/status").json()
            assert status["healthy_replicas"] == 1
            assert status["routing"]["failovers"] >= 1
            dead_stat = next(r for r in status["replicas"] if r["gpu_id"] == primary_gpu)
            assert dead_stat["healthy"] is False
            assert dead_stat["errors"] >= 1

            # B. SSE streaming failover when a replica returns HTTP 503
            backup_srv = r1 if backup_gpu == "gpu1" else r0
            backup_srv.fail_503 = True
            # Now BOTH replicas are broken -> must return clean 503 JSON
            all_down = client.post("/v1/chat/completions", json=_payload("全宕机测试", "你好", stream=True))
            assert all_down.status_code == 503
            assert client.get("/health").status_code == 503

            # Recover backup_srv -> SSE succeeds cleanly again
            backup_srv.fail_503 = False
            with client.stream("POST", "/v1/chat/completions", json=_payload("恢复测试", "你好", stream=True)) as s_resp:
                assert s_resp.status_code == 200
                body = "".join(s_resp.iter_text())
                assert "中文流式回复" in body and "[DONE]" in body


# ---------------------------------------------------------------------------
# 5. Static Hygiene Check for scale_start.sh & scale_stop.sh
# ---------------------------------------------------------------------------


def test_scale_out_shell_scripts_hygiene():
    for name in ("scale_start.sh", "scale_stop.sh"):
        path = SCALE_DIR / name
        assert path.is_file(), f"Missing {path}"
        raw = path.read_bytes()
        assert b"\r\n" not in raw, f"{name} must use LF line endings for Linux"
        text = raw.decode("utf-8")
        assert "WARNING: Scale-out multi-GPU script for >90 concurrent users" in text
        assert "/gly/大创_智晤圆桌" in text
        assert "/gly/zhiwu-roundtable" not in text
    start_text = (SCALE_DIR / "scale_start.sh").read_text(encoding="utf-8")
    for flag in ("--gpus", "--gpu-ids", "--workers", "--dry-run", "20000", "--ple", "Qwen3-30B-A3B-Q4_K_S.gguf"):
        assert flag in start_text
    stop_text = (SCALE_DIR / "scale_stop.sh").read_text(encoding="utf-8")
    assert "--restore-single" in stop_text
    assert "/proc/$pid/cmdline" in stop_text
