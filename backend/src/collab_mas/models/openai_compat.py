"""
OpenAI-Compatible Multi-Vendor Provider (OpenAI / DeepSeek / Qwen DashScope / vLLM / Ollama).
Extracts mean token probability confidence from `logprobs` when supported, or parses
calibrated verbalized confidence fallback cleanly.
"""
from __future__ import annotations

import inspect
import ipaddress
import json
import math
import os
import re
import socket
import time
from typing import Any, Callable, Dict, List
from urllib.parse import urlparse

import requests

from .base import LLMProvider, LLMResponse, TokenUsage


def mask_api_key(api_key: str) -> str:
    """Return a safe masked preview of an API key for UI/API diagnostics (never exposes raw secret)."""
    key = (api_key or "").strip()
    if not key:
        return ""
    if len(key) <= 8:
        return "*" * len(key)
    return f"{key[:4]}***{key[-4:]}"


def normalize_openai_base_url(base_url: str) -> str:
    """Normalize official or third-party relay base URLs (strips trailing / and /chat/completions)."""
    url = (base_url or "").strip().rstrip("/")
    for suffix in ("/chat/completions", "/completions", "/models"):
        if url.lower().endswith(suffix):
            url = url[: -len(suffix)].rstrip("/")
    return url


_BLOCKED_HOSTS = {
    "localhost",
    "localhost.localdomain",
    "metadata",
    "metadata.google.internal",
    "metadata.goog",
    "instance-data",
}
_BLOCKED_HOST_SUFFIXES = (".localhost", ".local", ".internal", ".home.arpa")
_SYNTHETIC_TEST_SUFFIXES = (".invalid", ".example", ".example.com", ".example.org", ".example.net", ".test")


def _is_forbidden_ip(ip_obj: ipaddress.IPv4Address | ipaddress.IPv6Address) -> bool:
    if isinstance(ip_obj, ipaddress.IPv6Address) and ip_obj.ipv4_mapped is not None:
        ip_obj = ip_obj.ipv4_mapped
    return (
        ip_obj.is_private
        or ip_obj.is_loopback
        or ip_obj.is_link_local
        or ip_obj.is_multicast
        or ip_obj.is_reserved
        or ip_obj.is_unspecified
    )


def validate_outbound_base_url(base_url: str, *, allow_private: bool | None = None) -> str:
    """Validate and normalize an outbound OpenAI-compatible base URL against SSRF targets."""
    clean_url = normalize_openai_base_url(base_url)
    if not clean_url:
        raise ValueError("请提供有效的 Base URL")
    parsed = urlparse(clean_url)
    if parsed.scheme not in {"http", "https"}:
        raise ValueError("Base URL 必须使用 http 或 https 协议")
    if parsed.username or parsed.password:
        raise ValueError("Base URL 不允许包含内嵌凭据")
    host = (parsed.hostname or "").strip().lower().rstrip(".")
    if not host:
        raise ValueError("Base URL 缺少有效主机名")

    if allow_private is None:
        allow_private = os.getenv("COLLAB_MAS_ALLOW_PRIVATE_MODEL_URLS", "").strip().lower() in {
            "1",
            "true",
            "yes",
        }
    if not allow_private:
        if host in _BLOCKED_HOSTS or host.endswith(_BLOCKED_HOST_SUFFIXES):
            raise ValueError("禁止访问本地回环、内网或云元数据地址")
        try:
            ip_obj = ipaddress.ip_address(host)
        except ValueError:
            ip_obj = None
        if ip_obj is not None:
            if _is_forbidden_ip(ip_obj):
                raise ValueError("禁止访问内网、回环或保留 IP 地址")
        elif not os.getenv("PYTEST_CURRENT_TEST") and not host.endswith(_SYNTHETIC_TEST_SUFFIXES):
            try:
                infos = socket.getaddrinfo(host, parsed.port or (443 if parsed.scheme == "https" else 80), type=socket.SOCK_STREAM)
            except OSError:
                infos = []
            for info in infos:
                addr = info[4][0]
                try:
                    resolved_ip = ipaddress.ip_address(addr)
                except ValueError:
                    continue
                if _is_forbidden_ip(resolved_ip):
                    raise ValueError("Base URL 解析到受限内网或回环地址，已拦截")
    return clean_url


def _supports_kwarg(fn: Callable[..., Any], kwarg: str) -> bool:
    try:
        sig = inspect.signature(fn)
    except (TypeError, ValueError):
        return True
    return kwarg in sig.parameters or any(
        p.kind == inspect.Parameter.VAR_KEYWORD for p in sig.parameters.values()
    )


def fetch_remote_models(base_url: str, api_key: str, timeout_s: float = 10.0) -> Dict[str, Any]:
    """Query `GET {base_url}/models` for any official or third-party relay API to discover available models."""
    clean_url = validate_outbound_base_url(base_url)
    t0 = time.perf_counter()
    try:
        extra = {"allow_redirects": False} if _supports_kwarg(requests.get, "allow_redirects") else {}
        resp = requests.get(
            f"{clean_url}/models",
            headers={"Authorization": f"Bearer {api_key.strip()}"},
            timeout=max(1.0, float(timeout_s)),
            **extra,
        )
        if 300 <= getattr(resp, "status_code", 200) < 400:
            raise ValueError("禁止模型列表请求跟随重定向")
        resp.raise_for_status()
        payload = resp.json()
        raw_items = payload.get("data") if isinstance(payload, dict) else (payload if isinstance(payload, list) else [])
        models: List[str] = []
        for item in raw_items or []:
            mid = item.get("id") if isinstance(item, dict) else (str(item) if item else "")
            if isinstance(mid, str) and mid.strip() and mid.strip() not in models:
                models.append(mid.strip())
        return {
            "ok": True,
            "base_url": clean_url,
            "models": models,
            "latency_ms": round((time.perf_counter() - t0) * 1000.0, 2),
            "error": "",
        }
    except Exception as exc:
        return {
            "ok": False,
            "base_url": clean_url,
            "models": [],
            "latency_ms": round((time.perf_counter() - t0) * 1000.0, 2),
            "error": f"{type(exc).__name__}: {str(exc)[:240]}",
        }


class OpenAICompatProvider(LLMProvider):
    def __init__(
        self,
        name: str,
        model_id: str,
        family: str,
        base_url: str,
        api_key: str,
        supports_logprobs: bool = False,
        cost_per_1k_tokens_usd: float = 0.0005,
        timeout_s: float = 45.0,
        reasoning_effort: str | None = None,
    ):
        super().__init__(
            name=name,
            model_id=model_id,
            family=family,
            cost_per_1k_tokens_usd=cost_per_1k_tokens_usd,
        )
        self.base_url = normalize_openai_base_url(base_url)
        self.api_key = api_key
        self.supports_logprobs = supports_logprobs
        self.timeout_s = timeout_s
        self.reasoning_effort = reasoning_effort

    def _is_reasoner(self) -> bool:
        return "reasoner" in self.model_id.lower()

    def _is_hybrid_flash(self) -> bool:
        return "deepseek-flash" in self.model_id.lower()

    def describe(self) -> Dict[str, Any]:
        return {
            "name": self.name,
            "backend": "openai_compat",
            "model_id": self.model_id,
            "family": self.family,
            "base_url": self.base_url,
            "supports_logprobs": self.supports_logprobs,
            "reasoning_effort": self.reasoning_effort,
            "cost_per_1k_tokens_usd": self.cost_per_1k_tokens_usd,
            "timeout_s": self.timeout_s,
            "has_api_key": bool(self.api_key),
            "api_key_masked": mask_api_key(self.api_key),
            "is_cloud": True,
        }

    def test_connection(self, timeout_s: float = 15.0) -> Dict[str, Any]:
        """Run a lightweight completion ping to verify API key, endpoint and real latency."""
        t0 = time.perf_counter()
        try:
            ping_tokens = 128 if (self._is_hybrid_flash() or self._is_reasoner()) else 16
            resp = self.generate(
                [{"role": "user", "content": "请只回复 OK"}],
                max_new_tokens=ping_tokens,
                temperature=0.0,
                timeout_s=timeout_s,
            )
            return {
                "ok": True,
                "provider_name": self.name,
                "model_id": self.model_id,
                "family": self.family,
                "base_url": self.base_url,
                "latency_ms": round((time.perf_counter() - t0) * 1000.0, 2),
                "sample_reply": resp.text[:120],
                "usage": resp.usage.model_dump(),
                "error": "",
            }
        except Exception as exc:
            return {
                "ok": False,
                "provider_name": self.name,
                "model_id": self.model_id,
                "family": self.family,
                "base_url": self.base_url,
                "latency_ms": round((time.perf_counter() - t0) * 1000.0, 2),
                "sample_reply": "",
                "usage": None,
                "error": f"{type(exc).__name__}: {str(exc)[:240]}",
            }

    def generate(
        self,
        messages: List[Dict[str, str]],
        max_new_tokens: int = 256,
        temperature: float = 0.2,
        top_p: float = 0.9,
        **kwargs: Any,
    ) -> LLMResponse:
        should_stop = kwargs.get("should_stop")
        if should_stop and should_stop():
            raise RuntimeError("Generation cancelled")
        t0 = time.perf_counter()
        eff_max_tokens = int(max_new_tokens)
        if self._is_hybrid_flash() and eff_max_tokens >= 64:
            # DeepSeek-V4.1-Flash shares max_tokens between reasoning_content and content; ensure headroom
            eff_max_tokens = max(eff_max_tokens, 512)
        payload: Dict[str, Any] = {
            "model": self.model_id,
            "messages": messages,
            "max_tokens": eff_max_tokens,
        }
        if self._is_hybrid_flash():
            payload["reasoning_effort"] = self.reasoning_effort or "low"
        elif not self._is_reasoner():
            payload["temperature"] = float(temperature)
            payload["top_p"] = float(top_p)
            if self.supports_logprobs:
                payload["logprobs"] = True
        if self.reasoning_effort and "reasoning_effort" not in payload and not self._is_reasoner():
            payload["reasoning_effort"] = self.reasoning_effort

        eff_timeout = max(self.timeout_s, 75.0) if eff_max_tokens >= 600 else self.timeout_s
        post_extra = {"allow_redirects": False} if _supports_kwarg(requests.post, "allow_redirects") else {}
        resp = requests.post(
            f"{self.base_url}/chat/completions",
            headers={
                "Authorization": f"Bearer {self.api_key}",
                "Content-Type": "application/json",
            },
            json=payload,
            timeout=min(eff_timeout, max(0.05, float(kwargs.get("timeout_s", eff_timeout)))),
            **post_extra,
        )
        if 300 <= getattr(resp, "status_code", 200) < 400:
            raise ValueError("禁止模型接口请求跟随重定向")
        resp.raise_for_status()
        try:
            data = resp.json()
            choice = data["choices"][0]
            msg_obj = choice["message"]
            content = msg_obj.get("content")
            reasoning = msg_obj.get("reasoning_content")
            if content is not None and not isinstance(content, str):
                raise TypeError("Expected a text choice")
            text = (content or "").strip()
            if not text and isinstance(reasoning, str) and reasoning.strip():
                text = reasoning.strip()
            usage_raw = data.get("usage") or {}
            usage = TokenUsage(
                prompt_tokens=int(usage_raw.get("prompt_tokens", 0)),
                completion_tokens=int(usage_raw.get("completion_tokens", 0)),
                total_tokens=int(usage_raw.get("total_tokens", 0)),
            )
        except (KeyError, IndexError, TypeError, AttributeError, ValueError) as exc:
            raise RuntimeError("Invalid OpenAI-compatible completion response") from exc

        # Extract token-prob confidence if returned by API (DOWN Eq. 1)
        conf = 0.72
        conf_src = "heuristic"
        lp_content = (choice.get("logprobs") or {}).get("content") or []
        if lp_content:
            probs = [math.exp(float(tok["logprob"])) for tok in lp_content if "logprob" in tok]
            if probs:
                conf = sum(probs) / len(probs)
                conf_src = "token_logprob"
        else:
            m = re.search(r"(?:confidence|置信度)\s*[:：=]\s*(0?\.\d+|1\.0|\d{1,3}%)", text, re.I)
            if m:
                val = m.group(1)
                conf = float(val[:-1]) / 100.0 if val.endswith("%") else float(val)
                conf_src = "verbalized"

        latency_ms = (time.perf_counter() - t0) * 1000.0
        cost = (usage.total_tokens / 1000.0) * self.cost_per_1k_tokens_usd
        raw_meta: Dict[str, Any] = {}
        if isinstance(reasoning, str) and reasoning.strip():
            raw_meta["reasoning_content"] = reasoning.strip()[:1200]
        return LLMResponse(
            text=text,
            provider_name=self.name,
            model_id=self.model_id,
            model_family=self.family,
            confidence=max(0.0, min(1.0, conf)),
            confidence_source=conf_src,
            usage=usage,
            latency_ms=round(latency_ms, 2),
            cost_usd=round(cost, 6),
            raw_meta=raw_meta,
        )

    def generate_stream(
        self,
        messages: List[Dict[str, str]],
        on_token: Callable[[str], None],
        max_new_tokens: int = 256,
        temperature: float = 0.74,
        top_p: float = 0.9,
        **kwargs: Any,
    ) -> LLMResponse:
        """True token-by-token SSE streaming for OpenAI-compatible chat completions (DeepSeek / Qwen / OpenAI)."""
        should_stop = kwargs.get("should_stop")
        if should_stop and should_stop():
            raise RuntimeError("Generation cancelled")
        t0 = time.perf_counter()
        eff_max_tokens = int(max_new_tokens)
        if self._is_hybrid_flash():
            eff_max_tokens = max(eff_max_tokens, 512)
        payload: Dict[str, Any] = {
            "model": self.model_id,
            "messages": messages,
            "max_tokens": eff_max_tokens,
            "stream": True,
        }
        if self._is_hybrid_flash():
            payload["reasoning_effort"] = self.reasoning_effort or "low"
        elif not self._is_reasoner():
            payload["temperature"] = float(temperature)
            payload["top_p"] = float(top_p)
        chunks: list[str] = []
        usage_raw: Dict[str, Any] = {}
        stream_post_extra = {"allow_redirects": False} if _supports_kwarg(requests.post, "allow_redirects") else {}
        with requests.post(
            f"{self.base_url}/chat/completions",
            headers={
                "Authorization": f"Bearer {self.api_key}",
                "Content-Type": "application/json",
            },
            json=payload,
            stream=True,
            timeout=min(self.timeout_s, max(0.05, float(kwargs.get("timeout_s", self.timeout_s)))),
            **stream_post_extra,
        ) as resp:
            if 300 <= getattr(resp, "status_code", 200) < 400:
                raise ValueError("禁止流式模型接口请求跟随重定向")
            resp.raise_for_status()
            for raw_line in resp.iter_lines(decode_unicode=True):
                if should_stop and should_stop():
                    break
                if not raw_line:
                    continue
                line = raw_line.strip()
                if not line.startswith("data:"):
                    continue
                body = line[5:].strip()
                if body == "[DONE]":
                    break
                try:
                    ev = json.loads(body)
                    if isinstance(ev.get("usage"), dict) and ev["usage"]:
                        usage_raw = ev["usage"]
                    delta_obj = (ev.get("choices") or [{}])[0].get("delta") or {}
                    delta = delta_obj.get("content") or ""
                except Exception:
                    delta = ""
                if delta:
                    chunks.append(delta)
                    try:
                        on_token(delta)
                    except Exception:
                        pass
        text = "".join(chunks).strip()
        latency_ms = (time.perf_counter() - t0) * 1000.0
        if usage_raw:
            usage = TokenUsage(
                prompt_tokens=int(usage_raw.get("prompt_tokens", 0)),
                completion_tokens=int(usage_raw.get("completion_tokens", 0)),
                total_tokens=int(usage_raw.get("total_tokens", 0)),
            )
        else:
            est_comp = max(1, len(text) // 2) if text else 0
            usage = TokenUsage(prompt_tokens=0, completion_tokens=est_comp, total_tokens=est_comp)
        return LLMResponse(
            text=text,
            provider_name=self.name,
            model_id=self.model_id,
            model_family=self.family,
            confidence=0.78 if text else 0.30,
            confidence_source="stream_openai",
            usage=usage,
            latency_ms=round(latency_ms, 2),
            cost_usd=round((usage.total_tokens / 1000.0) * self.cost_per_1k_tokens_usd, 6),
        )
