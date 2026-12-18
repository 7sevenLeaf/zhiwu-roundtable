#!/usr/bin/env python3
"""Multi-GPU Sticky-Prefix + Least-In-Flight OpenAI-Compatible Load Balancer.

Designed as an exact drop-in replacement on `127.0.0.1:18080` in front of N local
`llama-server` GPU replicas (`127.0.0.1:18081..18080+N`), requiring ZERO backend code
changes and ZERO extra dependencies beyond `fastapi`, `uvicorn`, `httpx`, and stdlib.

Routing policy:
  1. Deterministic Sticky-Prefix (Rendezvous / HRW hashing) keyed on `X-Session-Id`
     header or the `system` prompt prefix so repeat turns reuse warm KV prefix caches.
  2. Least-In-Flight Spillover: routes to the sticky preferred replica whenever
     `preferred.in_flight <= min_in_flight + 1`, spilling over to the least-loaded
     healthy replica during bursts.
  3. Background `/health` polling (default 5s) + immediate pre-stream automatic failover
     on connection errors, timeouts, or 502/503/504 responses.

WARNING: Scale-out multi-GPU component for >90 concurrent users.
         Do NOT run during normal daily usage (use single-GPU `./start.sh` instead).
"""
from __future__ import annotations

import argparse
import asyncio
import hashlib
import json
import logging
import os
import time
from contextlib import asynccontextmanager
from dataclasses import dataclass
from typing import Any

import httpx
import uvicorn
from fastapi import FastAPI, Request, Response
from fastapi.responses import JSONResponse, PlainTextResponse, StreamingResponse

logger = logging.getLogger("zhiwu.multi_gpu_lb")

_RETRYABLE_STATUS_CODES = frozenset({502, 503, 504})


@dataclass
class BackendReplica:
    """Mutable runtime state for a single local GPU `llama-server` replica."""

    url: str
    gpu_id: str = "gpu0"
    healthy: bool = True
    in_flight: int = 0
    total_requests: int = 0
    errors: int = 0
    total_latency_ms: float = 0.0
    completed_requests: int = 0
    last_error: str = ""
    last_health_check_ts: float = 0.0

    @property
    def avg_latency_ms(self) -> float:
        if self.completed_requests <= 0:
            return 0.0
        return round(self.total_latency_ms / self.completed_requests, 2)

    def status_dict(self) -> dict[str, Any]:
        return {
            "gpu_id": self.gpu_id,
            "url": self.url,
            "healthy": self.healthy,
            "in_flight": self.in_flight,
            "total_requests": self.total_requests,
            "errors": self.errors,
            "avg_latency_ms": self.avg_latency_ms,
            "last_error": self.last_error,
            "last_health_check_ts": round(self.last_health_check_ts, 3),
        }


def parse_backends_spec(spec: str) -> list[BackendReplica]:
    """Parse `--backends http://127.0.0.1:18081:gpu0,http://127.0.0.1:18082:gpu1`."""
    replicas: list[BackendReplica] = []
    seen_urls: set[str] = set()
    for idx, raw_item in enumerate(spec.split(",")):
        item = raw_item.strip()
        if not item:
            continue
        gpu_id = f"gpu{idx}"
        url = item
        # Extract optional trailing `:gpu<id>` tag after scheme://host:port
        scheme_sep = item.find("://")
        after_scheme = item[scheme_sep + 3 :] if scheme_sep >= 0 else item
        # Look for a second ':' after host:port (e.g. 127.0.0.1:18081:gpu0)
        if after_scheme.count(":") >= 2 and "/" not in after_scheme.rsplit(":", 1)[1]:
            base_part, tag_part = item.rsplit(":", 1)
            if tag_part and not tag_part.isdigit():
                url = base_part
                gpu_id = tag_part
        url = url.rstrip("/")
        if not url.startswith(("http://", "https://")):
            url = f"http://{url}"
        if url not in seen_urls:
            seen_urls.add(url)
            replicas.append(BackendReplica(url=url, gpu_id=gpu_id))
    if not replicas:
        raise ValueError("At least one backend replica URL must be specified")
    return replicas


def extract_routing_key(headers: dict[str, str], body_obj: dict[str, Any] | None) -> str:
    """Derive deterministic KV-prefix affinity key from `X-Session-Id` or `system` message prefix."""
    for h_key, h_val in headers.items():
        if h_key.lower() == "x-session-id" and h_val.strip():
            return f"sid:{h_val.strip()[:256]}"

    if isinstance(body_obj, dict):
        messages = body_obj.get("messages")
        if isinstance(messages, list):
            sys_parts: list[str] = []
            first_user = ""
            for msg in messages:
                if not isinstance(msg, dict):
                    continue
                role = str(msg.get("role") or "").strip().lower()
                content = msg.get("content")
                if isinstance(content, list):
                    text = " ".join(
                        str(part.get("text") or "")
                        for part in content
                        if isinstance(part, dict)
                    ).strip()
                else:
                    text = str(content or "").strip()
                if role == "system" and text:
                    sys_parts.append(text)
                elif role == "user" and text and not first_user:
                    first_user = text
            if sys_parts:
                prefix = "\n".join(sys_parts)[:512]
                return f"sys:{prefix}"
            if first_user:
                return f"usr:{first_user[:256]}"
    return "default"


def _hrw_score(routing_key: str, replica_url: str) -> bytes:
    """Highest Random Weight (Rendezvous) score for stable KV affinity across failovers."""
    return hashlib.sha256(f"{routing_key}|{replica_url}".encode("utf-8")).digest()


class StickyLoadBalancerState:
    """Thread/task-safe replica pool implementing sticky-prefix + least-in-flight routing."""

    def __init__(
        self,
        replicas: list[BackendReplica],
        *,
        health_interval_s: float = 5.0,
        request_timeout_s: float = 300.0,
        connect_timeout_s: float = 5.0,
        spillover_delta: int = 1,
    ) -> None:
        if not replicas:
            raise ValueError("replicas must not be empty")
        self.replicas = list(replicas)
        self.health_interval_s = max(0.5, float(health_interval_s))
        self.request_timeout_s = max(5.0, float(request_timeout_s))
        self.connect_timeout_s = max(0.5, float(connect_timeout_s))
        self.spillover_delta = max(0, int(spillover_delta))
        self.started_at = time.time()

        self.sticky_hits = 0
        self.spillover_routes = 0
        self.failovers = 0
        self.total_routed = 0

    def healthy_replicas(self, exclude: set[str] | None = None) -> list[BackendReplica]:
        ex = exclude or set()
        return [r for r in self.replicas if r.healthy and r.url not in ex]

    def select_replica(
        self,
        routing_key: str,
        *,
        exclude: set[str] | None = None,
    ) -> tuple[BackendReplica | None, str]:
        """Select optimal healthy replica using Rendezvous sticky-prefix + least-in-flight spillover."""
        candidates = self.healthy_replicas(exclude=exclude)
        if not candidates:
            # Last resort: try any non-excluded replica in case health probe hasn't recovered it yet
            ex = exclude or set()
            fallback_pool = [r for r in self.replicas if r.url not in ex]
            if not fallback_pool:
                return None, "none"
            candidates = fallback_pool

        preferred = max(candidates, key=lambda r: _hrw_score(routing_key, r.url))
        min_in_flight = min(r.in_flight for r in candidates)

        if preferred.in_flight <= min_in_flight + self.spillover_delta:
            self.sticky_hits += 1
            return preferred, "sticky"

        # Spill over to least-in-flight healthy replica (tie-break deterministically by HRW score)
        least_loaded = [r for r in candidates if r.in_flight == min_in_flight]
        chosen = max(least_loaded, key=lambda r: _hrw_score(routing_key, r.url))
        self.spillover_routes += 1
        return chosen, "spillover"

    def status_payload(self) -> dict[str, Any]:
        healthy_count = sum(1 for r in self.replicas if r.healthy)
        return {
            "status": "ok" if healthy_count > 0 else "degraded",
            "uptime_s": round(time.time() - self.started_at, 2),
            "healthy_replicas": healthy_count,
            "total_replicas": len(self.replicas),
            "routing": {
                "policy": "sticky_prefix_least_in_flight",
                "spillover_delta": self.spillover_delta,
                "total_routed": self.total_routed,
                "sticky_hits": self.sticky_hits,
                "spillover_routes": self.spillover_routes,
                "failovers": self.failovers,
            },
            "replicas": [r.status_dict() for r in self.replicas],
        }


def create_lb_app(
    replicas: list[BackendReplica],
    *,
    health_interval_s: float = 5.0,
    request_timeout_s: float = 300.0,
    connect_timeout_s: float = 5.0,
    spillover_delta: int = 1,
) -> FastAPI:
    """Construct the FastAPI multi-GPU sticky-prefix load balancer application."""
    lb = StickyLoadBalancerState(
        replicas,
        health_interval_s=health_interval_s,
        request_timeout_s=request_timeout_s,
        connect_timeout_s=connect_timeout_s,
        spillover_delta=spillover_delta,
    )

    timeout = httpx.Timeout(
        connect=connect_timeout_s,
        read=request_timeout_s,
        write=60.0,
        pool=30.0,
    )
    limits = httpx.Limits(max_connections=256, max_keepalive_connections=64)

    async def _probe_replica(client: httpx.AsyncClient, replica: BackendReplica) -> None:
        now = time.time()
        try:
            resp = await client.get(f"{replica.url}/health", timeout=min(3.0, connect_timeout_s))
            replica.last_health_check_ts = now
            if resp.status_code == 200:
                replica.healthy = True
                replica.last_error = ""
            else:
                replica.healthy = False
                replica.last_error = f"health HTTP {resp.status_code}"
        except Exception as exc:
            replica.last_health_check_ts = now
            replica.healthy = False
            replica.last_error = str(exc)[:180]

    async def _health_loop(client: httpx.AsyncClient, stop_evt: asyncio.Event) -> None:
        while not stop_evt.is_set():
            await asyncio.gather(*(_probe_replica(client, r) for r in lb.replicas), return_exceptions=True)
            try:
                await asyncio.wait_for(stop_evt.wait(), timeout=lb.health_interval_s)
            except asyncio.TimeoutError:
                continue

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        # trust_env=False guarantees loopback traffic never traverses corporate/local HTTP proxies!
        client = httpx.AsyncClient(timeout=timeout, limits=limits, trust_env=False)
        app.state.http_client = client
        app.state.lb = lb
        stop_evt = asyncio.Event()
        # Run initial health check immediately so /health & /lb/status reflect live state at startup
        await asyncio.gather(*(_probe_replica(client, r) for r in lb.replicas), return_exceptions=True)
        bg_task = asyncio.create_task(_health_loop(client, stop_evt))
        try:
            yield
        finally:
            stop_evt.set()
            bg_task.cancel()
            try:
                await bg_task
            except asyncio.CancelledError:
                pass
            await client.aclose()

    app = FastAPI(title="Zhiwu Multi-GPU Sticky-Prefix Load Balancer", version="1.0.0", lifespan=lifespan)
    app.state.lb = lb

    @app.get("/health")
    async def health() -> JSONResponse:
        healthy_count = sum(1 for r in lb.replicas if r.healthy)
        code = 200 if healthy_count > 0 else 503
        return JSONResponse(
            {
                "status": "ok" if healthy_count > 0 else "degraded",
                "healthy_replicas": healthy_count,
                "total_replicas": len(lb.replicas),
            },
            status_code=code,
        )

    @app.get("/lb/status")
    async def lb_status() -> dict[str, Any]:
        return lb.status_payload()

    @app.get("/v1/models")
    async def list_models(request: Request) -> Response:
        client: httpx.AsyncClient = request.app.state.http_client
        tried: set[str] = set()
        merged_models: list[dict[str, Any]] = []
        seen_ids: set[str] = set()

        for replica in lb.healthy_replicas() or lb.replicas:
            tried.add(replica.url)
            try:
                resp = await client.get(f"{replica.url}/v1/models", timeout=min(5.0, connect_timeout_s + 2.0))
                if resp.status_code == 200:
                    data = resp.json()
                    for item in data.get("data") or []:
                        if isinstance(item, dict):
                            mid = str(item.get("id") or "")
                            if mid and mid not in seen_ids:
                                seen_ids.add(mid)
                                merged_models.append(item)
                    if merged_models:
                        return JSONResponse({"object": "list", "data": merged_models})
            except Exception as exc:
                replica.healthy = False
                replica.last_error = str(exc)[:180]
                continue

        return JSONResponse(
            {"error": {"message": f"No healthy LLM replicas available for /v1/models (tried {len(tried)})"}},
            status_code=503,
        )

    @app.get("/metrics")
    async def metrics(request: Request) -> PlainTextResponse:
        client: httpx.AsyncClient = request.app.state.http_client
        lines: list[str] = [
            "# HELP zhiwu_lb_healthy_replicas Number of healthy GPU LLM replicas",
            "# TYPE zhiwu_lb_healthy_replicas gauge",
            f"zhiwu_lb_healthy_replicas {sum(1 for r in lb.replicas if r.healthy)}",
            "# HELP zhiwu_lb_sticky_hits_total Requests routed to sticky-prefix preferred replica",
            "# TYPE zhiwu_lb_sticky_hits_total counter",
            f"zhiwu_lb_sticky_hits_total {lb.sticky_hits}",
            "# HELP zhiwu_lb_spillover_routes_total Requests spilled over to least-in-flight replica",
            "# TYPE zhiwu_lb_spillover_routes_total counter",
            f"zhiwu_lb_spillover_routes_total {lb.spillover_routes}",
            "# HELP zhiwu_lb_failovers_total Requests failed over after replica error",
            "# TYPE zhiwu_lb_failovers_total counter",
            f"zhiwu_lb_failovers_total {lb.failovers}",
        ]
        for r in lb.replicas:
            lines.append(f'zhiwu_lb_replica_healthy{{gpu="{r.gpu_id}",url="{r.url}"}} {1 if r.healthy else 0}')
            lines.append(f'zhiwu_lb_replica_in_flight{{gpu="{r.gpu_id}",url="{r.url}"}} {r.in_flight}')
            lines.append(f'zhiwu_lb_replica_requests_total{{gpu="{r.gpu_id}",url="{r.url}"}} {r.total_requests}')
            lines.append(f'zhiwu_lb_replica_errors_total{{gpu="{r.gpu_id}",url="{r.url}"}} {r.errors}')

        # Append raw upstream metrics from healthy replicas (comment-headered per replica)
        for r in lb.healthy_replicas():
            try:
                resp = await client.get(f"{r.url}/metrics", timeout=min(3.0, connect_timeout_s))
                if resp.status_code == 200 and resp.text:
                    lines.append(f"# --- upstream {r.gpu_id} ({r.url}) ---")
                    lines.append(resp.text.rstrip())
            except Exception:
                continue

        return PlainTextResponse("\n".join(lines) + "\n", media_type="text/plain; version=0.0.4; charset=utf-8")

    @app.post("/v1/chat/completions")
    async def chat_completions(request: Request) -> Response:
        client: httpx.AsyncClient = request.app.state.http_client
        raw_body = await request.body()
        body_obj: dict[str, Any] | None = None
        try:
            parsed = json.loads(raw_body.decode("utf-8"))
            if isinstance(parsed, dict):
                body_obj = parsed
        except Exception:
            body_obj = None

        is_stream = bool(body_obj.get("stream")) if body_obj else False
        routing_key = extract_routing_key(dict(request.headers), body_obj)

        forward_headers = {
            "Content-Type": request.headers.get("content-type", "application/json"),
            "Accept": request.headers.get("accept", "text/event-stream" if is_stream else "application/json"),
        }
        if "authorization" in request.headers:
            forward_headers["Authorization"] = request.headers["authorization"]

        excluded: set[str] = set()
        last_err_detail = "No healthy replicas available"
        max_attempts = len(lb.replicas)

        for attempt in range(max_attempts):
            replica, route_mode = lb.select_replica(routing_key, exclude=excluded)
            if replica is None:
                break

            lb.total_routed += 1
            replica.total_requests += 1
            replica.in_flight += 1
            t0 = time.perf_counter()
            upstream_url = f"{replica.url}/v1/chat/completions"

            if is_stream:
                upstream_resp: httpx.Response | None = None
                try:
                    req = client.build_request("POST", upstream_url, content=raw_body, headers=forward_headers)
                    upstream_resp = await client.send(req, stream=True)
                except (httpx.ConnectError, httpx.ConnectTimeout, httpx.ReadTimeout, httpx.RemoteProtocolError, OSError) as exc:
                    replica.in_flight = max(0, replica.in_flight - 1)
                    replica.errors += 1
                    replica.healthy = False
                    replica.last_error = str(exc)[:180]
                    last_err_detail = f"{replica.gpu_id} connection failed: {exc}"
                    excluded.add(replica.url)
                    if attempt + 1 < max_attempts:
                        lb.failovers += 1
                    continue

                if upstream_resp.status_code in _RETRYABLE_STATUS_CODES:
                    err_body = (await upstream_resp.aread()).decode("utf-8", errors="replace")[:200]
                    await upstream_resp.aclose()
                    replica.in_flight = max(0, replica.in_flight - 1)
                    replica.errors += 1
                    replica.healthy = False
                    replica.last_error = f"HTTP {upstream_resp.status_code}: {err_body}"
                    last_err_detail = f"{replica.gpu_id} returned HTTP {upstream_resp.status_code}"
                    excluded.add(replica.url)
                    if attempt + 1 < max_attempts:
                        lb.failovers += 1
                    continue

                # Stream established — wrap byte iterator so in_flight & latency release on completion/disconnect!
                chosen_replica = replica
                chosen_resp = upstream_resp
                media_type = chosen_resp.headers.get("content-type", "text/event-stream; charset=utf-8")
                resp_headers = {
                    "X-LB-Replica": chosen_replica.gpu_id,
                    "X-LB-Route": route_mode,
                    "Cache-Control": "no-cache",
                }

                async def _iter_stream():
                    try:
                        async for chunk in chosen_resp.aiter_bytes():
                            if chunk:
                                yield chunk
                    except Exception as exc:
                        chosen_replica.errors += 1
                        chosen_replica.last_error = str(exc)[:180]
                        raise
                    finally:
                        elapsed_ms = (time.perf_counter() - t0) * 1000.0
                        chosen_replica.total_latency_ms += elapsed_ms
                        chosen_replica.completed_requests += 1
                        chosen_replica.in_flight = max(0, chosen_replica.in_flight - 1)
                        await chosen_resp.aclose()

                return StreamingResponse(
                    _iter_stream(),
                    status_code=chosen_resp.status_code,
                    media_type=media_type,
                    headers=resp_headers,
                )

            # Non-streaming JSON proxy path
            try:
                upstream_resp = await client.post(upstream_url, content=raw_body, headers=forward_headers)
            except (httpx.ConnectError, httpx.ConnectTimeout, httpx.ReadTimeout, httpx.RemoteProtocolError, OSError) as exc:
                replica.in_flight = max(0, replica.in_flight - 1)
                replica.errors += 1
                replica.healthy = False
                replica.last_error = str(exc)[:180]
                last_err_detail = f"{replica.gpu_id} connection failed: {exc}"
                excluded.add(replica.url)
                if attempt + 1 < max_attempts:
                    lb.failovers += 1
                continue

            elapsed_ms = (time.perf_counter() - t0) * 1000.0
            replica.in_flight = max(0, replica.in_flight - 1)

            if upstream_resp.status_code in _RETRYABLE_STATUS_CODES:
                replica.errors += 1
                replica.healthy = False
                replica.last_error = f"HTTP {upstream_resp.status_code}"
                last_err_detail = f"{replica.gpu_id} returned HTTP {upstream_resp.status_code}"
                excluded.add(replica.url)
                if attempt + 1 < max_attempts:
                    lb.failovers += 1
                continue

            replica.total_latency_ms += elapsed_ms
            replica.completed_requests += 1
            if upstream_resp.status_code >= 500:
                replica.errors += 1

            return Response(
                content=upstream_resp.content,
                status_code=upstream_resp.status_code,
                media_type=upstream_resp.headers.get("content-type", "application/json"),
                headers={
                    "X-LB-Replica": replica.gpu_id,
                    "X-LB-Route": route_mode,
                },
            )

        return JSONResponse(
            {"error": {"message": f"All LLM replicas failed: {last_err_detail}"}},
            status_code=503,
        )

    return app


def main() -> int:
    parser = argparse.ArgumentParser(description="Zhiwu Multi-GPU Sticky-Prefix OpenAI Load Balancer")
    parser.add_argument("--host", default=os.environ.get("ZHIWU_LB_HOST", "127.0.0.1"))
    parser.add_argument("--port", type=int, default=int(os.environ.get("ZHIWU_LB_PORT", "18080")))
    parser.add_argument(
        "--backends",
        default=os.environ.get("ZHIWU_LB_BACKENDS", ""),
        help="Comma-separated backends, e.g. http://127.0.0.1:18081:gpu0,http://127.0.0.1:18082:gpu1",
    )
    parser.add_argument("--health-interval", type=float, default=5.0)
    parser.add_argument("--timeout", type=float, default=300.0)
    parser.add_argument("--spillover-delta", type=int, default=1)
    args = parser.parse_args()

    if not args.backends.strip():
        parser.error("Provide --backends or set ZHIWU_LB_BACKENDS")

    replicas = parse_backends_spec(args.backends)
    app = create_lb_app(
        replicas,
        health_interval_s=args.health_interval,
        request_timeout_s=args.timeout,
        spillover_delta=args.spillover_delta,
    )
    uvicorn.run(app, host=args.host, port=args.port, log_level="info")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
