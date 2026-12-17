"""
ModelRegistry & BlindAnonymizer.
- Loads heterogeneous local (Qwen4 quantized server / Qwen small HF) + legacy API providers from `configs/models.yaml`.
- In Server Mode (`ZHIWU_LOCAL_QWEN_BASE_URL` / `LOCAL_QWEN_BASE_URL` set or `ZHIWU_SERVER_MODE=true`),
  100% of roles & proposers route to the local quantized Qwen4 OpenAI-compatible server with ZERO external
  DeepSeek / cloud API calls (even if `DEEPSEEK_API_KEY` is present in environment).
- Implements BlindAnonymizer (MAD_Liang, 2024 Table 6) to strip model identities and randomly
  permute candidate order before Reviewer / Panel Judge evaluation to eliminate self-family bias.
"""
from __future__ import annotations

import os
import random
from typing import Any, Dict, List, Optional, Sequence, Tuple

import yaml

from .base import LLMProvider
from .local_hf_provider import LocalHFProvider
from .openai_compat import OpenAICompatProvider

DEFAULT_LOCAL_QWEN_BASE_URL = "http://127.0.0.1:18080/v1"
DEFAULT_LOCAL_QWEN_MODEL = "qwen4-35b-a3b-iq2s"
DEFAULT_LOCAL_QWEN_TIMEOUT_S = 120.0
DEFAULT_LOCAL_QWEN_REASONING_EFFORT = "off"


def _normalize_reasoning_effort(raw: Any, default: Optional[str] = DEFAULT_LOCAL_QWEN_REASONING_EFFORT) -> Optional[str]:
    if raw is None:
        return default
    if isinstance(raw, bool):
        return "off" if raw is False else "low"
    text = str(raw).strip()
    if not text:
        return default
    if text.lower() in {"none", "default", "omit"}:
        return None
    return text


def _first_env(*names: str) -> str:
    for env_name in names:
        if not env_name:
            continue
        val = os.getenv(env_name, "").strip()
        if val:
            return val
    return ""


def resolve_local_qwen_base_url() -> str:
    """Resolve local quantized Qwen4 base URL when Server Mode is active; returns '' otherwise."""
    explicit = _first_env("ZHIWU_LOCAL_QWEN_BASE_URL", "LOCAL_QWEN_BASE_URL", "ROUNDTABLE_LLM_BASE_URL")
    if explicit:
        return explicit.rstrip("/")
    if os.getenv("ZHIWU_SERVER_MODE", "").strip().lower() in {"1", "true", "yes", "on"}:
        return DEFAULT_LOCAL_QWEN_BASE_URL
    return ""


def is_server_mode() -> bool:
    """True when local quantized Qwen4 Server Mode is active."""
    return bool(resolve_local_qwen_base_url())


def build_local_qwen_provider(
    name: str = "qwen_local_server",
    *,
    base_url: Optional[str] = None,
    model_id: Optional[str] = None,
    timeout_s: Optional[float] = None,
    temperature: Optional[float] = None,
    reasoning_effort: Optional[str] = None,
) -> OpenAICompatProvider:
    """Create an OpenAICompatProvider configured for the local quantized Qwen4 llama-server."""
    resolved_url = (base_url or resolve_local_qwen_base_url() or DEFAULT_LOCAL_QWEN_BASE_URL).rstrip("/")
    resolved_model = (
        model_id
        or _first_env("ZHIWU_LOCAL_QWEN_MODEL", "LOCAL_QWEN_MODEL")
        or DEFAULT_LOCAL_QWEN_MODEL
    )
    resolved_key = _first_env("ZHIWU_LOCAL_QWEN_API_KEY", "LOCAL_QWEN_API_KEY") or "local-qwen4"
    env_timeout = _first_env("ZHIWU_LOCAL_QWEN_TIMEOUT_S", "LOCAL_QWEN_TIMEOUT_S")
    resolved_timeout = float(timeout_s if timeout_s is not None else (float(env_timeout) if env_timeout else DEFAULT_LOCAL_QWEN_TIMEOUT_S))
    resolved_timeout = max(90.0, resolved_timeout) if timeout_s is None and not env_timeout else max(1.0, resolved_timeout)
    raw_effort = (
        reasoning_effort
        if reasoning_effort is not None
        else _first_env("ZHIWU_LOCAL_QWEN_REASONING_EFFORT", "LOCAL_QWEN_REASONING_EFFORT") or None
    )
    resolved_effort = _normalize_reasoning_effort(raw_effort, default=DEFAULT_LOCAL_QWEN_REASONING_EFFORT)
    return OpenAICompatProvider(
        name=name,
        model_id=resolved_model,
        family="qwen4_local",
        base_url=resolved_url,
        api_key=resolved_key,
        supports_logprobs=False,
        cost_per_1k_tokens_usd=0.0,
        timeout_s=resolved_timeout,
        reasoning_effort=resolved_effort,
        strip_thinking=True,
        local_server=True,
        default_temperature=temperature,
        supports_json_schema=True,
    )


class BlindAnonymizer:
    """
    Replaces real model/agent IDs with randomly permuted blind labels (`Candidate_A`, `Candidate_B`, ...)
    before Reviewer / Judge inspection (MAD_Liang, 2024 Table 6).
    """

    def __init__(self, seed: Optional[int] = None):
        self._rng = random.Random(seed)

    def anonymize(self, items: Sequence[Any]) -> Tuple[List[Tuple[str, Any]], Dict[str, int]]:
        idxs = list(range(len(items)))
        self._rng.shuffle(idxs)
        blind_list: List[Tuple[str, Any]] = []
        label_to_orig_idx: Dict[str, int] = {}
        for pos, orig_idx in enumerate(idxs):
            label = f"Candidate_{chr(ord('A') + pos)}"
            blind_list.append((label, items[orig_idx]))
            label_to_orig_idx[label] = orig_idx
        return blind_list, label_to_orig_idx


class ModelRegistry:
    def __init__(
        self,
        providers: Dict[str, LLMProvider],
        role_routing: Dict[str, Any],
        default_provider: str,
        *,
        server_mode: bool = False,
    ):
        self.providers = providers
        self.role_routing = role_routing
        self.default_provider = default_provider
        self.server_mode = server_mode

    @classmethod
    def from_yaml(cls, config_path: str) -> "ModelRegistry":
        with open(config_path, "r", encoding="utf-8") as f:
            cfg = yaml.safe_load(f)

        local_qwen_url = resolve_local_qwen_base_url()
        server_mode = bool(local_qwen_url)
        offline_only = os.getenv("COLLAB_MAS_OFFLINE_ONLY", "").lower() == "true"

        providers: Dict[str, LLMProvider] = {}
        for pname, spec in (cfg.get("providers") or {}).items():
            if spec.get("enabled") is False:
                continue
            backend = spec.get("backend", "local_hf")
            is_local_srv = bool(spec.get("local_server", False))

            if backend == "local_hf":
                # In Server Mode, keep local_hf unregistered so nothing falls back to PyTorch 0.5B weights.
                if server_mode:
                    continue
                providers[pname] = LocalHFProvider(
                    name=pname,
                    model_id=spec.get("model_id", "Qwen/Qwen2.5-0.5B-Instruct"),
                    family=spec.get("family", "qwen2.5"),
                    device=spec.get("device", "auto"),
                    local_files_only=bool(spec.get("local_files_only", True)),
                    dtype=spec.get("dtype", "bfloat16"),
                    default_temperature=float(spec.get("temperature", 0.0)),
                    default_top_p=float(spec.get("top_p", 0.9)),
                    default_max_new_tokens=int(spec.get("max_new_tokens", 220)),
                )
            elif backend == "openai_compat":
                if is_local_srv:
                    if not server_mode:
                        continue
                    url_envs = [spec.get("base_url_env", ""), *(spec.get("base_url_fallback_envs") or [])]
                    base_url = _first_env(*url_envs) or local_qwen_url
                    model_envs = [spec.get("model_id_env", ""), *(spec.get("model_id_fallback_envs") or [])]
                    model_id = _first_env(*model_envs) or spec["model_id"]
                    key_envs = [spec.get("api_key_env", ""), *(spec.get("api_key_fallback_envs") or [])]
                    api_key = _first_env(*key_envs) or spec.get("default_api_key", "local-qwen4")
                    env_timeout = _first_env("ZHIWU_LOCAL_QWEN_TIMEOUT_S", "LOCAL_QWEN_TIMEOUT_S")
                    timeout_s = float(env_timeout) if env_timeout else float(spec.get("timeout_s", DEFAULT_LOCAL_QWEN_TIMEOUT_S))
                    raw_effort = _first_env("ZHIWU_LOCAL_QWEN_REASONING_EFFORT", "LOCAL_QWEN_REASONING_EFFORT")
                    effort = _normalize_reasoning_effort(
                        raw_effort if raw_effort else spec.get("reasoning_effort"),
                        default=DEFAULT_LOCAL_QWEN_REASONING_EFFORT,
                    )
                    providers[pname] = OpenAICompatProvider(
                        name=pname,
                        model_id=model_id,
                        family=spec.get("family", "qwen4_local"),
                        base_url=base_url,
                        api_key=api_key,
                        supports_logprobs=bool(spec.get("supports_logprobs", False)),
                        cost_per_1k_tokens_usd=float(spec.get("cost_per_1k_tokens_usd", 0.0)),
                        timeout_s=timeout_s,
                        reasoning_effort=effort,
                        strip_thinking=bool(spec.get("strip_thinking", True)),
                        local_server=True,
                        default_temperature=float(spec["temperature"]) if "temperature" in spec else None,
                        supports_json_schema=bool(spec.get("supports_json_schema", True)),
                    )
                else:
                    # STRICT SERVER-MODE GUARANTEE: zero external DeepSeek / cloud providers loaded!
                    if server_mode or offline_only:
                        continue
                    api_key = os.getenv(spec.get("api_key_env", ""), "").strip()
                    base_url = os.getenv(spec.get("base_url_env", ""), "").strip()
                    if api_key and base_url:
                        providers[pname] = OpenAICompatProvider(
                            name=pname,
                            model_id=spec["model_id"],
                            family=spec.get("family", "openai_compat"),
                            base_url=base_url,
                            api_key=api_key,
                            supports_logprobs=bool(spec.get("supports_logprobs", False)),
                            cost_per_1k_tokens_usd=float(spec.get("cost_per_1k_tokens_usd", 0.0005)),
                            timeout_s=float(spec.get("timeout_s", 45.0)),
                            supports_json_schema=bool(spec.get("supports_json_schema", True)),
                        )

        if server_mode and not providers:
            providers["qwen_local_server"] = build_local_qwen_provider("qwen_local_server", base_url=local_qwen_url)
            providers["qwen_local_server_diverse"] = build_local_qwen_provider(
                "qwen_local_server_diverse", base_url=local_qwen_url, temperature=0.55
            )

        if not providers:
            raise ValueError("No enabled model providers")
        default_name = next(
            (name for name in cfg.get("provider_priority", []) if name in providers),
            cfg.get("default_provider", next(iter(providers))),
        )
        if default_name not in providers:
            default_name = next(iter(providers.keys()))
        return cls(
            providers=providers,
            role_routing=cfg.get("role_routing") or {},
            default_provider=default_name,
            server_mode=server_mode,
        )

    def get(self, name: Optional[str] = None) -> LLMProvider:
        if name and name in self.providers:
            return self.providers[name]
        return self.providers[self.default_provider]

    def for_role(self, role: str) -> LLMProvider:
        target = self.role_routing.get(role, self.default_provider)
        if isinstance(target, list):
            for t in target:
                if isinstance(t, str) and t in self.providers:
                    return self.providers[t]
            return self.get()
        return self.get(target)

    def proposer_pool(self, n: int = 3) -> List[LLMProvider]:
        entries = self.role_routing.get("proposer_pool") or [self.default_provider]
        resolved: List[LLMProvider] = []
        for entry in entries:
            if isinstance(entry, list):
                picked = next((self.providers[nm] for nm in entry if nm in self.providers), None)
                resolved.append(picked or self.get())
            else:
                resolved.append(self.get(entry))
        while len(resolved) < n:
            resolved.append(self.get())
        return resolved[:n]
