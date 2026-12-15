"""
OpenAI-Compatible Multi-Vendor & Local Quantized Qwen4 Provider
(Local llama-server Qwen4-35B-A3B-GSQ-RCO-GGUF / vLLM / Ollama / OpenAI / DeepSeek / Qwen DashScope).

Features:
- Configurable timeout (default 120s >= 90s for local quantized MoE inference)
- Automatic `<think>...</think>` / `<thought>...</thought>` tag stripping while preserving JSON extraction
- Optional `reasoning_effort`, `presence_penalty`, `frequency_penalty`, and `stop` parameters
- Safe `logprobs` fallback when `llama-server` omits or rejects token logprobs
- Safe context window trimming to avoid crashes on oversized prompts
- Loopback proxy bypass (`127.0.0.1` / `localhost`) so local `llama-server` never routes through HTTP proxy
- Non-raising `/health` and `/v1/models` health probe
"""
from __future__ import annotations

import math
import re
import time
from typing import Any, Dict, List, Optional
from urllib.parse import urlparse

import requests
from requests.adapters import HTTPAdapter

from .base import LLMProvider, LLMResponse, TokenUsage

_ORIG_REQUESTS_POST = requests.post
_ORIG_REQUESTS_GET = requests.get

_THINK_BLOCK_RE = re.compile(
    r"<(?:think|thought|\|thought\|)>.*?</(?:think|thought|\|thought\|)>",
    re.IGNORECASE | re.DOTALL,
)
_UNCLOSED_THINK_RE = re.compile(
    r"<(?:think|thought|\|thought\|)>.*$",
    re.IGNORECASE | re.DOTALL,
)
_OPEN_THINK_TAG_RE = re.compile(r"</?(?:think|thought|\|thought\|)>", re.IGNORECASE)


def strip_thinking_tags(text: str) -> str:
    """Remove Qwen/reasoning `<think>...</think>` blocks while keeping structured JSON / final answer intact."""
    if not text:
        return ""
    cleaned = _THINK_BLOCK_RE.sub("", text).strip()
    if "<think" in cleaned.lower() or "<thought" in cleaned.lower() or "<|thought|>" in cleaned.lower():
        # If there is already non-empty content before an unclosed <think>, keep the prefix.
        before = _UNCLOSED_THINK_RE.sub("", cleaned).strip()
        if before:
            cleaned = before
        else:
            # Otherwise strip the opening tag and try to salvage structured JSON or final line.
            stripped = _OPEN_THINK_TAG_RE.sub("", cleaned).strip()
            json_match = re.search(r"(\[[\s\S]*\]|\{[\s\S]*\})\s*$", stripped)
            cleaned = json_match.group(1).strip() if json_match else stripped
    return _OPEN_THINK_TAG_RE.sub("", cleaned).strip()


def _is_loopback_url(url: str) -> bool:
    try:
        host = (urlparse(url).hostname or "").lower()
    except ValueError:
        return False
    return host in {"127.0.0.1", "localhost", "::1"}


def _accepts_proxies_kwarg(fn: Any) -> bool:
    import inspect

    try:
        sig = inspect.signature(fn)
    except (TypeError, ValueError):
        return False
    for param in sig.parameters.values():
        if param.kind == inspect.Parameter.VAR_KEYWORD or param.name == "proxies":
            return True
    return False


def _trim_messages_for_context(messages: List[Dict[str, str]], max_chars: int) -> List[Dict[str, str]]:
    """Trim overly long prompts without crashing, preserving system prompt and latest user turn."""
    if max_chars <= 0 or not messages:
        return messages
    total = sum(len(str(m.get("content") or "")) for m in messages)
    if total <= max_chars:
        return messages

    cloned = [dict(m) for m in messages]
    # Keep system message (first) and latest user message (last), trim middle messages first.
    if len(cloned) > 2:
        middle_budget = max(0, max_chars - len(str(cloned[0].get("content") or "")) - len(str(cloned[-1].get("content") or "")))
        kept_middle: List[Dict[str, str]] = []
        used = 0
        for msg in reversed(cloned[1:-1]):
            c = str(msg.get("content") or "")
            if used + len(c) <= middle_budget:
                kept_middle.append(msg)
                used += len(c)
            elif middle_budget - used > 120:
                trimmed = dict(msg)
                trimmed["content"] = c[: middle_budget - used]
                kept_middle.append(trimmed)
                break
        kept_middle.reverse()
        cloned = [cloned[0], *kept_middle, cloned[-1]]

    # If still over budget, trim system and/or latest user message gently.
    total = sum(len(str(m.get("content") or "")) for m in cloned)
    if total > max_chars:
        per_msg = max(512, max_chars // max(1, len(cloned)))
        for msg in cloned:
            c = str(msg.get("content") or "")
            if len(c) > per_msg:
                msg["content"] = c[:per_msg]
    return cloned


class OpenAICompatProvider(LLMProvider):
    def __init__(
        self,
        name: str,
        model_id: str,
        family: str,
        base_url: str,
        api_key: str = "local-qwen4",
        supports_logprobs: bool = False,
        cost_per_1k_tokens_usd: float = 0.0005,
        timeout_s: float = 120.0,
        *,
        reasoning_effort: Optional[str] = None,
        strip_thinking: bool = True,
        max_context_chars: int = 32000,
        local_server: bool = False,
        default_temperature: Optional[float] = None,
        supports_json_schema: bool = True,
    ):
        super().__init__(
            name=name,
            model_id=model_id,
            family=family,
            cost_per_1k_tokens_usd=cost_per_1k_tokens_usd,
        )
        self.base_url = base_url.rstrip("/")
        self.api_key = api_key or "local-qwen4"
        self.supports_logprobs = supports_logprobs
        self.timeout_s = float(timeout_s)
        self.reasoning_effort = (reasoning_effort or "").strip() or None
        self.strip_thinking = bool(strip_thinking)
        self.max_context_chars = int(max_context_chars)
        self.local_server = bool(local_server or _is_loopback_url(self.base_url))
        self.default_temperature = default_temperature
        self.supports_json_schema = bool(supports_json_schema)
        self._http_session = requests.Session()
        if self.local_server:
            self._http_session.trust_env = False
        adapter = HTTPAdapter(pool_connections=32, pool_maxsize=64)
        self._http_session.mount("http://", adapter)
        self._http_session.mount("https://", adapter)

    def _post_json(
        self,
        url: str,
        headers: Dict[str, str],
        payload: Dict[str, Any],
        timeout: float,
    ) -> Any:
        if requests.post is _ORIG_REQUESTS_POST:
            if self.local_server and _is_loopback_url(url):
                return self._http_session.post(
                    url,
                    headers=headers,
                    json=payload,
                    timeout=timeout,
                    proxies={"http": None, "https": None},
                )
            return self._http_session.post(url, headers=headers, json=payload, timeout=timeout)
        if self.local_server and _is_loopback_url(url) and _accepts_proxies_kwarg(requests.post):
            return requests.post(
                url,
                headers=headers,
                json=payload,
                timeout=timeout,
                proxies={"http": None, "https": None},
            )
        return requests.post(url, headers=headers, json=payload, timeout=timeout)

    def _get_json(self, url: str, timeout: float) -> Any:
        headers = {"Accept": "application/json"}
        if self.api_key:
            headers["Authorization"] = f"Bearer {self.api_key}"
        if requests.get is _ORIG_REQUESTS_GET:
            if self.local_server and _is_loopback_url(url):
                return self._http_session.get(
                    url,
                    headers=headers,
                    timeout=timeout,
                    proxies={"http": None, "https": None},
                )
            return self._http_session.get(url, headers=headers, timeout=timeout)
        if self.local_server and _is_loopback_url(url) and _accepts_proxies_kwarg(requests.get):
            return requests.get(
                url,
                headers=headers,
                timeout=timeout,
                proxies={"http": None, "https": None},
            )
        return requests.get(url, headers=headers, timeout=timeout)

    def probe_health(self, timeout_s: float = 1.5) -> Dict[str, Any]:
        """Probe local llama-server `/health` and OpenAI `/v1/models` cleanly without raising."""
        t0 = time.perf_counter()
        root_url = self.base_url[:-3] if self.base_url.endswith("/v1") else self.base_url
        models_url = f"{self.base_url}/models"
        health_url = f"{root_url}/health"

        available_models: List[str] = []
        status = "unreachable"
        detail = ""
        healthy = False

        try:
            h_resp = self._get_json(health_url, timeout=timeout_s)
            if h_resp.status_code == 200:
                try:
                    h_data = h_resp.json()
                    h_status = str(h_data.get("status", "ok")).lower()
                except Exception:
                    h_status = "ok"
                if h_status in {"ok", "healthy", "ready"}:
                    healthy = True
                    status = "ok"
                else:
                    status = h_status
                    detail = f"health={h_status}"
            else:
                detail = f"health HTTP {h_resp.status_code}"
        except Exception as exc:
            detail = str(exc)[:160]

        try:
            m_resp = self._get_json(models_url, timeout=timeout_s)
            if m_resp.status_code == 200:
                m_data = m_resp.json()
                available_models = [
                    str(item.get("id"))
                    for item in (m_data.get("data") or [])
                    if isinstance(item, dict) and item.get("id")
                ]
                if not healthy:
                    healthy = True
                    status = "ok"
                    detail = ""
        except Exception as exc:
            if not healthy and not detail:
                detail = str(exc)[:160]

        latency_ms = round((time.perf_counter() - t0) * 1000.0, 2)
        return {
            "healthy": healthy,
            "status": status,
            "baseUrl": self.base_url,
            "modelId": self.model_id,
            "availableModels": available_models,
            "detail": detail,
            "latencyMs": latency_ms,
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

        safe_messages = _trim_messages_for_context(messages, self.max_context_chars)
        eff_temp = (
            float(self.default_temperature)
            if self.default_temperature is not None and temperature == 0.2 and "temperature" not in kwargs
            else float(temperature)
        )
        payload: Dict[str, Any] = {
            "model": self.model_id,
            "messages": safe_messages,
            "max_tokens": int(max_new_tokens),
            "temperature": eff_temp,
            "top_p": float(top_p),
        }
        if self.supports_logprobs:
            payload["logprobs"] = True

        effort = kwargs.get("reasoning_effort", self.reasoning_effort)
        if effort:
            payload["reasoning_effort"] = str(effort)
        if kwargs.get("presence_penalty") is not None:
            payload["presence_penalty"] = float(kwargs["presence_penalty"])
        if kwargs.get("frequency_penalty") is not None:
            payload["frequency_penalty"] = float(kwargs["frequency_penalty"])
        if kwargs.get("stop"):
            payload["stop"] = kwargs["stop"]
        response_format = kwargs.get("response_format")
        if isinstance(response_format, dict) and self.supports_json_schema:
            payload["response_format"] = response_format

        headers = {
            "Authorization": f"Bearer {self.api_key}",
            "Content-Type": "application/json",
        }
        eff_timeout = min(self.timeout_s, max(0.05, float(kwargs.get("timeout_s", self.timeout_s))))
        endpoint = f"{self.base_url}/chat/completions"

        active_payload = payload
        resp = self._post_json(endpoint, headers=headers, payload=active_payload, timeout=eff_timeout)
        # Safe fallback: some servers return 400 when `logprobs=True` or `reasoning_effort` is unsupported.
        if getattr(resp, "status_code", 200) == 400 and ("logprobs" in active_payload or "reasoning_effort" in active_payload):
            active_payload = {k: v for k, v in active_payload.items() if k not in {"logprobs", "reasoning_effort"}}
            resp = self._post_json(endpoint, headers=headers, payload=active_payload, timeout=eff_timeout)
        # Safe fallback: some external OpenAI-compatible servers reject native `response_format=json_schema` (400/422).
        if getattr(resp, "status_code", 200) in {400, 422} and "response_format" in active_payload:
            active_payload = {k: v for k, v in active_payload.items() if k != "response_format"}
            resp = self._post_json(endpoint, headers=headers, payload=active_payload, timeout=eff_timeout)
        # Safe fallback for llama-server Qwen4 Jinja template when server uses `--reasoning-effort off`
        # and caller omitted `reasoning_effort`, triggering HTTP 500 Conflicting thinking settings.
        if self.local_server and getattr(resp, "status_code", 200) == 500 and "reasoning_effort" not in active_payload:
            err_body = str(getattr(resp, "text", "") or "").lower()
            if "conflicting thinking settings" in err_body or "enable_thinking" in err_body:
                retry_payload = {**active_payload, "reasoning_effort": "off"}
                resp = self._post_json(endpoint, headers=headers, payload=retry_payload, timeout=eff_timeout)
        resp.raise_for_status()

        try:
            data = resp.json()
            choice = data["choices"][0]
            msg_obj = choice["message"]
            content = msg_obj.get("content")
            if content is not None and not isinstance(content, str):
                raise TypeError("Expected a text choice")
            raw_text = (content or "").strip()
            if not raw_text and isinstance(msg_obj.get("reasoning_content"), str):
                raw_text = msg_obj["reasoning_content"].strip()
            text = strip_thinking_tags(raw_text) if self.strip_thinking else raw_text
            usage_raw = data.get("usage") or {}
            usage = TokenUsage(
                prompt_tokens=int(usage_raw.get("prompt_tokens", 0)),
                completion_tokens=int(usage_raw.get("completion_tokens", 0)),
                total_tokens=int(usage_raw.get("total_tokens", 0)),
            )
        except (KeyError, IndexError, TypeError, AttributeError, ValueError) as exc:
            raise RuntimeError("Invalid OpenAI-compatible completion response") from exc

        # Extract token-prob confidence if returned by API (DOWN Eq. 1); fall back safely if omitted.
        conf = 0.72
        conf_src = "heuristic"
        logprobs_obj = choice.get("logprobs")
        lp_content = (logprobs_obj.get("content") if isinstance(logprobs_obj, dict) else None) or []
        if lp_content:
            probs: List[float] = []
            for tok in lp_content:
                if not isinstance(tok, dict) or tok.get("logprob") is None:
                    continue
                try:
                    lp = float(tok["logprob"])
                    if math.isfinite(lp):
                        probs.append(math.exp(max(-50.0, min(0.0, lp))))
                except (TypeError, ValueError):
                    continue
            if probs:
                conf = sum(probs) / len(probs)
                conf_src = "token_logprob"
        if conf_src != "token_logprob":
            m = re.search(r"(?:confidence|置信度)\s*[:：=]\s*(0?\.\d+|1\.0|\d{1,3}%)", text, re.I)
            if m:
                val = m.group(1)
                conf = float(val[:-1]) / 100.0 if val.endswith("%") else float(val)
                conf_src = "verbalized"

        latency_ms = (time.perf_counter() - t0) * 1000.0
        cost = (usage.total_tokens / 1000.0) * self.cost_per_1k_tokens_usd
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
        )
