"""Production hardening primitives: auth tokens, rate limiting, JSON logs and metrics."""
from __future__ import annotations

import asyncio
import base64
import hashlib
import hmac
import json
import logging
import threading
import time
from contextvars import ContextVar
from uuid import uuid4

request_id_var: ContextVar[str] = ContextVar("request_id", default="-")

PUBLIC_PATHS = {"/healthz", "/metrics", "/docs", "/openapi.json", "/redoc"}

# 流式回复与多轮仿真自带回合截止时间，不能再用整体请求超时去中断。
DEFAULT_TIMEOUT_EXEMPT = ("/api/v1/chat/stream", "/api/v1/simulate")

ERROR_CODES = {
    400: "invalid_request",
    401: "unauthorized",
    403: "forbidden",
    404: "not_found",
    405: "method_not_allowed",
    409: "conflict",
    413: "payload_too_large",
    422: "validation_error",
    429: "rate_limited",
    500: "internal_error",
    503: "unavailable",
    504: "timeout",
}


class PayloadTooLarge(Exception):
    """Raised when the request body exceeds the configured limit."""


def error_body(detail, status: int = 500, code: str | None = None) -> dict:
    """统一的错误响应体：机器可读 code、人类可读 detail 与链路 request_id。"""
    return {
        "code": code or ERROR_CODES.get(int(status), "error"),
        "detail": detail,
        "request_id": request_id_var.get(),
    }


def _b64encode(raw: bytes) -> str:
    return base64.urlsafe_b64encode(raw).rstrip(b"=").decode()


def _b64decode(part: str) -> bytes:
    return base64.urlsafe_b64decode(part + "=" * (-len(part) % 4))


def encode_jwt(claims: dict, secret: str, expires_in: int = 3600) -> str:
    """Issue an HS256 token with a mandatory `sub` claim for user-level auth."""
    now = int(time.time())
    payload = {**claims, "iat": claims.get("iat", now), "exp": claims.get("exp", now + expires_in)}
    if not payload.get("sub"):
        raise ValueError("sub claim is required")
    head = _b64encode(json.dumps({"alg": "HS256", "typ": "JWT"}, separators=(",", ":")).encode())
    body = _b64encode(json.dumps(payload, separators=(",", ":"), ensure_ascii=False).encode())
    signature = hmac.new(secret.encode(), f"{head}.{body}".encode(), hashlib.sha256).digest()
    return f"{head}.{body}.{_b64encode(signature)}"


def decode_jwt(token: str, secret: str) -> dict:
    """Verify an HS256 token and return its claims; raise ValueError when invalid."""
    parts = token.split(".")
    if len(parts) != 3:
        raise ValueError("malformed token")
    signing = f"{parts[0]}.{parts[1]}".encode()
    expected = _b64encode(hmac.new(secret.encode(), signing, hashlib.sha256).digest())
    if not hmac.compare_digest(expected, parts[2]):
        raise ValueError("bad signature")
    header = json.loads(_b64decode(parts[0]))
    if header.get("alg") != "HS256":
        raise ValueError("unsupported algorithm")
    claims = json.loads(_b64decode(parts[1]))
    if int(claims.get("exp", 0)) <= time.time():
        raise ValueError("token expired")
    if not str(claims.get("sub") or "").strip():
        raise ValueError("missing subject")
    return claims


class RateLimiter:
    """Per-identity token bucket. `per_minute=0` disables the limit."""

    def __init__(self, per_minute: int = 60, burst: int | None = None):
        self.per_minute = int(per_minute)
        self.rate = self.per_minute / 60.0
        self.burst = float(burst or max(1, self.per_minute))
        self._buckets: dict[str, tuple[float, float]] = {}
        self._lock = threading.Lock()

    def allow(self, identity: str, cost: float = 1.0) -> bool:
        if self.per_minute <= 0:
            return True
        now = time.monotonic()
        with self._lock:
            tokens, stamped = self._buckets.get(identity, (self.burst, now))
            tokens = min(self.burst, tokens + (now - stamped) * self.rate)
            allowed = tokens >= cost
            self._buckets[identity] = (tokens - cost if allowed else tokens, now)
        return allowed


class ConcurrencyLimiter:
    """Cap simultaneous in-flight requests per identity; also tracks the global total."""

    def __init__(self, limit: int = 4):
        self.limit = int(limit)
        self._active: dict[str, int] = {}
        self._total = 0
        self._lock = threading.Lock()

    def enter(self, identity: str) -> bool:
        if self.limit <= 0:
            return True
        with self._lock:
            used = self._active.get(identity, 0)
            if used >= self.limit:
                return False
            self._active[identity] = used + 1
            self._total += 1
        return True

    def leave(self, identity: str) -> None:
        if self.limit <= 0:
            return
        with self._lock:
            used = self._active.get(identity, 0)
            if used <= 1:
                self._active.pop(identity, None)
            else:
                self._active[identity] = used - 1
            self._total = max(0, self._total - 1)

    @property
    def total(self) -> int:
        with self._lock:
            return self._total


class CircuitBreaker:
    """Trip after consecutive failures; reject calls until the cooldown elapses."""

    def __init__(self, threshold: int = 5, cooldown: float = 30.0):
        self.threshold = int(threshold)
        self.cooldown = float(cooldown)
        self._failures = 0
        self._opened_at = 0.0
        self._lock = threading.Lock()

    def allow(self) -> bool:
        if self.threshold <= 0:
            return True
        with self._lock:
            if self._opened_at and time.monotonic() - self._opened_at >= self.cooldown:
                # 冷却结束，进入半开状态，放行一次探测请求。
                self._opened_at = 0.0
                self._failures = 0
                return True
            return not self._opened_at

    def record_success(self) -> None:
        with self._lock:
            self._failures = 0
            self._opened_at = 0.0

    def record_failure(self) -> None:
        if self.threshold <= 0:
            return
        with self._lock:
            self._failures += 1
            if self._failures >= self.threshold and not self._opened_at:
                self._opened_at = time.monotonic()


class Metrics:
    """In-process counters rendered in Prometheus text format at /metrics."""

    def __init__(self):
        self._counters: dict[str, float] = {}
        self._latency_sum = 0.0
        self._latency_count = 0
        self._lock = threading.Lock()

    def inc(self, name: str, value: float = 1.0) -> None:
        with self._lock:
            self._counters[name] = self._counters.get(name, 0.0) + value

    def observe(self, seconds: float) -> None:
        with self._lock:
            self._latency_sum += seconds
            self._latency_count += 1

    def render(self, gauges: dict[str, float] | None = None) -> str:
        with self._lock:
            counters = dict(self._counters)
            latency_sum, latency_count = self._latency_sum, self._latency_count
        counters["collab_mas_http_request_duration_seconds_sum"] = round(latency_sum, 6)
        counters["collab_mas_http_request_duration_seconds_count"] = latency_count
        counters.update(gauges or {})
        lines = []
        for name in sorted(counters):
            metric_type = "gauge" if name in (gauges or {}) else "counter"
            lines.append(f"# TYPE {name} {metric_type}")
            lines.append(f"{name} {counters[name]}")
        return "\n".join(lines) + "\n"


class JsonFormatter(logging.Formatter):
    def format(self, record: logging.LogRecord) -> str:
        payload = {
            "ts": round(record.created, 3),
            "level": record.levelname,
            "logger": record.name,
            "msg": record.getMessage(),
            "request_id": request_id_var.get(),
        }
        if record.exc_info:
            payload["exc"] = self.formatException(record.exc_info)
        return json.dumps(payload, ensure_ascii=False)


def configure_json_logging(level: int = logging.INFO) -> None:
    """Attach a single JSON handler to the package logger, idempotently."""
    logger = logging.getLogger("collab_mas")
    if any(isinstance(handler.formatter, JsonFormatter) for handler in logger.handlers):
        return
    handler = logging.StreamHandler()
    handler.setFormatter(JsonFormatter())
    logger.handlers = [handler]
    logger.setLevel(level)
    logger.propagate = False


class RequestGuardMiddleware:
    """ASGI middleware: request id, per-user rate/concurrency limits and access metrics."""

    def __init__(self, app, *, limiter: RateLimiter, concurrency: ConcurrencyLimiter, metrics: Metrics,
                 jwt_secret: str = "", max_body_bytes: int = 0, timeout_seconds: float = 0.0,
                 timeout_exempt: tuple[str, ...] = DEFAULT_TIMEOUT_EXEMPT):
        self.app = app
        self.limiter = limiter
        self.concurrency = concurrency
        self.metrics = metrics
        self.jwt_secret = jwt_secret
        self.max_body_bytes = int(max_body_bytes)
        self.timeout_seconds = float(timeout_seconds)
        self.timeout_exempt = set(timeout_exempt)
        self.logger = logging.getLogger("collab_mas.http")

    def _identity(self, headers: dict[str, str], scope) -> str:
        if self.jwt_secret and (auth := headers.get("authorization", "")).startswith("Bearer "):
            try:
                return decode_jwt(auth[7:].strip(), self.jwt_secret)["sub"]
            except ValueError:
                pass
        if user := headers.get("x-user-id"):
            return user
        client = scope.get("client")
        return f"ip:{client[0]}" if client else "anonymous"

    async def _reject(self, send, status: int, detail: str, request_id: str,
                      code: str | None = None) -> None:
        body = json.dumps(error_body(detail, status, code), ensure_ascii=False).encode()
        await send({"type": "http.response.start", "status": status,
                    "headers": [(b"content-type", b"application/json; charset=utf-8"),
                                (b"x-request-id", request_id.encode())]})
        await send({"type": "http.response.body", "body": body})

    async def __call__(self, scope, receive, send):
        if scope["type"] != "http" or scope.get("path") in PUBLIC_PATHS:
            return await self.app(scope, receive, send)

        headers = {key.decode().lower(): value.decode() for key, value in scope.get("headers") or []}
        request_id = headers.get("x-request-id") or uuid4().hex
        identity = self._identity(headers, scope)
        token = request_id_var.set(request_id)
        status = 0

        async def wrapped_send(message):
            nonlocal status
            if message["type"] == "http.response.start":
                status = message["status"]
                if not any(key == b"x-request-id" for key, _ in message["headers"]):
                    message = {**message, "headers": [*message["headers"], (b"x-request-id", request_id.encode())]}
            await send(message)

        path = scope.get("path", "")
        if not self.limiter.allow(identity):
            self.metrics.inc("collab_mas_rate_limited_total")
            self.logger.info("rate limited identity=%s path=%s", identity, path)
            request_id_var.reset(token)
            return await self._reject(send, 429, "请求过于频繁，请稍后再试", request_id)

        if not self.concurrency.enter(identity):
            self.metrics.inc("collab_mas_concurrency_rejected_total")
            self.logger.info("concurrency capped identity=%s path=%s", identity, path)
            request_id_var.reset(token)
            return await self._reject(send, 429, "并发请求过多，请稍后再试", request_id)

        # 优先用 Content-Length 快速拒绝，再对分块上传按接收字节数兜底。
        declared = headers.get("content-length", "")
        if self.max_body_bytes > 0 and declared.isdigit() and int(declared) > self.max_body_bytes:
            self.metrics.inc("collab_mas_body_too_large_total")
            self.logger.info("body too large identity=%s path=%s", identity, path)
            self.concurrency.leave(identity)
            request_id_var.reset(token)
            return await self._reject(send, 413, "请求体超过大小限制", request_id)

        received = 0

        async def limited_receive():
            nonlocal received
            message = await receive()
            if message["type"] == "http.request" and self.max_body_bytes > 0:
                received += len(message.get("body", b""))
                if received > self.max_body_bytes:
                    raise PayloadTooLarge()
            return message

        started = time.perf_counter()
        try:
            if self.timeout_seconds > 0 and path not in self.timeout_exempt:
                await asyncio.wait_for(
                    self.app(scope, limited_receive, wrapped_send), self.timeout_seconds
                )
            else:
                await self.app(scope, limited_receive, wrapped_send)
        except PayloadTooLarge:
            self.metrics.inc("collab_mas_body_too_large_total")
            self.logger.info("body too large identity=%s path=%s", identity, path)
            if not status:
                status = 413
                await self._reject(send, 413, "请求体超过大小限制", request_id)
        except asyncio.TimeoutError:
            self.metrics.inc("collab_mas_request_timeouts_total")
            self.logger.info("request timeout path=%s", path)
            if not status:
                status = 504
                await self._reject(send, 504, "请求处理超时，请稍后重试", request_id, code="timeout")
        except Exception:
            self.metrics.inc("collab_mas_http_errors_total")
            self.logger.exception("unhandled request error path=%s", path)
            raise
        finally:
            elapsed = time.perf_counter() - started
            self.metrics.inc("collab_mas_http_requests_total")
            if status >= 500:
                self.metrics.inc("collab_mas_http_5xx_total")
            self.metrics.observe(elapsed)
            self.logger.info(json.dumps({"event": "http_request", "method": scope.get("method"),
                                         "path": scope.get("path"), "status": status,
                                         "duration_ms": round(elapsed * 1000, 2),
                                         "request_id": request_id, "user": identity},
                                        ensure_ascii=False))
            self.concurrency.leave(identity)
            request_id_var.reset(token)
