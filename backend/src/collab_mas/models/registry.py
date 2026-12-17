"""
ModelRegistry & BlindAnonymizer.
- Loads heterogeneous local (Qwen small model) + external API providers from `configs/models.yaml`.
- Implements BlindAnonymizer (MAD_Liang, 2024 Table 6) to strip model identities and randomly
  permute candidate order before Reviewer / Panel Judge evaluation to eliminate self-family bias.
"""
from __future__ import annotations

import json
import logging
import os
import random
import tempfile
import threading
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import yaml

from .base import LLMProvider
from .local_hf_provider import LocalHFProvider, resolve_local_model_path
from .openai_compat import (
    OpenAICompatProvider,
    mask_api_key,
    normalize_openai_base_url,
    validate_outbound_base_url,
)

logger = logging.getLogger(__name__)

REPO_ROOT = Path(__file__).resolve().parents[3]
DEFAULT_PERSIST_PATH = REPO_ROOT / "artifacts" / "mvp" / "user_model_providers.json"
CUSTOM_PERSONAS_FILE_LOCK = threading.RLock()


def resolve_default_data_dir() -> Path:
    """Resolve writable runtime persistence directory (prefers COLLAB_MAS_DATA_DIR or COLLAB_MAS_MVP_DB parent)."""
    explicit = os.getenv("COLLAB_MAS_DATA_DIR", "").strip()
    if explicit:
        return Path(explicit)
    db_env = os.getenv("COLLAB_MAS_MVP_DB", "").strip()
    if db_env:
        return Path(db_env).resolve().parent
    return REPO_ROOT / "artifacts" / "mvp"


def resolve_default_persist_path() -> Path:
    return resolve_default_data_dir() / "user_model_providers.json"


def load_dotenv_if_present(dotenv_path: Optional[Path] = None) -> None:
    """Load key=value entries from project `.env` into `os.environ` without overriding existing env vars."""
    path = dotenv_path or (REPO_ROOT / ".env")
    if not path.is_file():
        return
    try:
        for raw_line in path.read_text(encoding="utf-8-sig").splitlines():
            line = raw_line.strip()
            if not line or line.startswith("#") or "=" not in line:
                continue
            key, val = line.split("=", 1)
            key = key.strip()
            val = val.strip().strip('"').strip("'")
            if key and key not in os.environ:
                os.environ[key] = val
    except OSError:
        return

ALL_BOT_ROLES: Tuple[str, ...] = (
    "mentors",
    "supervisor",
    "search_bot",
    "summary_bot",
    "followup_bot",
    "emotion_judge",
    "reviewer",
)

BOT_ROLE_LABELS: Dict[str, str] = {
    "mentors": "导师团 Agent 系统",
    "supervisor": "收敛 Supervisor",
    "search_bot": "搜索 Bot (WebSearchAgent)",
    "summary_bot": "总结 Bot (AdminSecretary 纪要)",
    "followup_bot": "追问总结 Bot (FollowUpSuggestionBot)",
    "emotion_judge": "情绪评估 Bot",
    "reviewer": "盲评裁决 Reviewer",
}

DEFAULT_PROVIDER_TEMPLATES: Dict[str, Dict[str, Any]] = {
    "deepseek_chat": {
        "backend": "openai_compat",
        "label": "DeepSeek Flash (官方 API)",
        "api_type": "official",
        "model_id": "deepseek-flash",
        "family": "deepseek",
        "base_url_env": "DEEPSEEK_BASE_URL",
        "default_base_url": "https://api.deepseek.com/v1",
        "api_key_env": "DEEPSEEK_API_KEY",
        "supports_logprobs": False,
        "reasoning_effort": "low",
        "cost_per_1k_tokens_usd": 0.0004,
        "timeout_s": 45.0,
        "preset_models": ["deepseek-flash"],
    },
    "qwen_cloud_plus": {
        "backend": "openai_compat",
        "label": "通义千问 Qwen Plus (DashScope)",
        "api_type": "official",
        "model_id": "qwen-plus",
        "family": "qwen_cloud",
        "base_url_env": "QWEN_BASE_URL",
        "default_base_url": "https://dashscope.aliyuncs.com/compatible-mode/v1",
        "api_key_env": "QWEN_API_KEY",
        "supports_logprobs": False,
        "cost_per_1k_tokens_usd": 0.0008,
        "timeout_s": 45.0,
        "preset_models": ["qwen-plus", "qwen-max", "qwen-turbo"],
    },
    "openai_gpt4o_mini": {
        "backend": "openai_compat",
        "label": "OpenAI 官方",
        "api_type": "official",
        "model_id": "gpt-4o-mini",
        "family": "openai",
        "base_url_env": "OPENAI_BASE_URL",
        "default_base_url": "https://api.openai.com/v1",
        "api_key_env": "OPENAI_API_KEY",
        "supports_logprobs": True,
        "cost_per_1k_tokens_usd": 0.0006,
        "timeout_s": 45.0,
        "preset_models": ["gpt-4o-mini", "gpt-4o"],
    },
}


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
        provider_catalog: Optional[Dict[str, Dict[str, Any]]] = None,
        persist_path: Optional[Path] = None,
    ):
        self._lock = threading.RLock()
        self.providers = providers
        self.role_routing = role_routing
        self.default_provider = default_provider
        self.active_override: Optional[str] = None
        self.persist_path: Optional[Path] = persist_path
        # Two-Mode runtime architecture:
        #   - "local_free" (Mode 1): free local 3B model for mentors, fast local rules for auxiliary bots
        #   - "cloud_api"  (Mode 2): cloud API (DeepSeek / OpenAI-compat) wired into ALL bots & agents
        default_prov = providers.get(default_provider)
        self.runtime_mode: str = "cloud_api" if isinstance(default_prov, OpenAICompatProvider) else "local_free"
        self.bot_overrides: Dict[str, str] = {}
        self.deleted_providers: set[str] = set()
        self.provider_catalog: Dict[str, Dict[str, Any]] = {
            k: dict(v) for k, v in DEFAULT_PROVIDER_TEMPLATES.items()
        }
        if provider_catalog:
            for k, v in provider_catalog.items():
                self.provider_catalog[k] = {**self.provider_catalog.get(k, {}), **dict(v)}
        for pname, prov in providers.items():
            if pname not in self.provider_catalog:
                self.provider_catalog[pname] = {
                    "backend": "openai_compat" if isinstance(prov, OpenAICompatProvider) else "local_hf",
                    "label": pname,
                    "model_id": getattr(prov, "model_id", pname),
                    "family": getattr(prov, "family", "unknown"),
                }

    @classmethod
    def from_yaml(cls, config_path: str) -> "ModelRegistry":
        with open(config_path, "r", encoding="utf-8") as f:
            cfg = yaml.safe_load(f)

        providers: Dict[str, LLMProvider] = {}
        catalog: Dict[str, Dict[str, Any]] = {}
        offline_only = os.getenv("COLLAB_MAS_OFFLINE_ONLY", "").lower() == "true"

        for pname, spec in (cfg.get("providers") or {}).items():
            if spec.get("enabled") is False:
                continue
            backend = spec.get("backend", "local_hf")
            catalog[pname] = dict(spec)
            if backend == "openai_compat" and offline_only:
                continue
            if backend == "local_hf":
                env_local_model = os.getenv("COLLAB_MAS_LOCAL_MODEL_ID", "").strip() or os.getenv("COLLAB_MAS_LOCAL_MODEL", "").strip()
                raw_spec_model = str(spec.get("model_id", "Qwen/Qwen2.5-0.5B-Instruct"))
                # Keep dedicated qwen_local_3b pinned to its 3B path unless explicitly overridden by COLLAB_MAS_LOCAL_3B_MODEL
                if pname == "qwen_local_3b":
                    resolved_model_id = os.getenv("COLLAB_MAS_LOCAL_3B_MODEL", "").strip() or raw_spec_model
                else:
                    resolved_model_id = env_local_model or raw_spec_model
                fallback_id = spec.get("fallback_model_id")
                prov = LocalHFProvider(
                    name=pname,
                    model_id=resolved_model_id,
                    family=spec.get("family", "qwen2.5"),
                    device=spec.get("device", "auto"),
                    local_files_only=bool(spec.get("local_files_only", True)),
                    dtype=spec.get("dtype", "bfloat16"),
                    default_temperature=float(spec.get("temperature", 0.0)),
                    default_top_p=float(spec.get("top_p", 0.9)),
                    default_max_new_tokens=int(spec.get("max_new_tokens", 220)),
                    fallback_model_id=fallback_id,
                )
                catalog[pname]["model_id"] = prov.model_id
                providers[pname] = prov
            elif backend == "openai_compat":
                api_key = os.getenv(spec.get("api_key_env", ""), "").strip()
                base_url = (
                    os.getenv(spec.get("base_url_env", ""), "").strip()
                    or str(spec.get("default_base_url", "")).strip()
                )
                model_id = spec["model_id"]
                if pname == "deepseek_chat":
                    env_ds_model = os.getenv("DEEPSEEK_MODEL", "").strip()
                    if env_ds_model:
                        model_id = env_ds_model
                if api_key and base_url:
                    providers[pname] = OpenAICompatProvider(
                        name=pname,
                        model_id=model_id,
                        family=spec.get("family", "openai_compat"),
                        base_url=base_url,
                        api_key=api_key,
                        supports_logprobs=bool(spec.get("supports_logprobs", False)),
                        cost_per_1k_tokens_usd=float(spec.get("cost_per_1k_tokens_usd", 0.0005)),
                        timeout_s=float(spec.get("timeout_s", 45.0)),
                        reasoning_effort=spec.get("reasoning_effort"),
                    )

        if not providers:
            raise ValueError("No enabled model providers")
        default_name = next((name for name in cfg.get("provider_priority", []) if name in providers),
                            cfg.get("default_provider", next(iter(providers))))
        if default_name not in providers:
            default_name = next(iter(providers.keys()))
        # Opt-in startup promotion to local 3B when weights exist on disk (keeps models.yaml default_provider deterministic).
        if (
            os.getenv("COLLAB_MAS_PREFER_LOCAL_3B", "").strip().lower() in {"1", "true", "yes"}
            and default_name == "qwen_local_small"
            and "qwen_local_3b" in providers
        ):
            prov_3b = providers["qwen_local_3b"]
            mid_3b = str(getattr(prov_3b, "model_id", ""))
            if cls._is_local_model_ready(mid_3b)[0] and "3b" in mid_3b.lower():
                default_name = "qwen_local_3b"
        persist = None if os.getenv("PYTEST_CURRENT_TEST") else resolve_default_persist_path()
        reg = cls(
            providers=providers,
            role_routing=cfg.get("role_routing") or {},
            default_provider=default_name,
            provider_catalog=catalog,
            persist_path=persist,
        )
        if persist is not None and not offline_only:
            reg._load_persisted_providers()
        return reg

    def get(self, name: Optional[str] = None, *, ignore_override: bool = False) -> LLMProvider:
        with self._lock:
            if not ignore_override and self.active_override and self.active_override in self.providers:
                return self.providers[self.active_override]
            if name and name in self.providers:
                return self.providers[name]
            return self.providers[self.default_provider]

    def for_role(self, role: str) -> LLMProvider:
        with self._lock:
            if self.active_override and self.active_override in self.providers:
                return self.providers[self.active_override]
            target = self.role_routing.get(role, self.default_provider)
            if isinstance(target, list):
                for t in target:
                    if t in self.providers:
                        return self.providers[t]
                return self.get()
            return self.get(target)

    def proposer_pool(self, n: int = 3) -> List[LLMProvider]:
        with self._lock:
            if self.active_override and self.active_override in self.providers:
                return [self.providers[self.active_override]] * n
            names = self.role_routing.get("proposer_pool") or [self.default_provider]
            resolved = [self.get(nm) for nm in names]
            while len(resolved) < n:
                resolved.append(resolved[len(resolved) % len(resolved)])
            return resolved[:n]

    def configure_openai_compat(
        self,
        name: str,
        *,
        api_key: Optional[str] = None,
        base_url: Optional[str] = None,
        model_id: Optional[str] = None,
        family: Optional[str] = None,
        label: Optional[str] = None,
        api_type: Optional[str] = None,
        supports_logprobs: Optional[bool] = None,
        reasoning_effort: Optional[str] = None,
        cost_per_1k_tokens_usd: Optional[float] = None,
        timeout_s: Optional[float] = None,
        activate: bool = True,
        override_all_roles: bool = True,
        persist: bool = True,
    ) -> Dict[str, Any]:
        """Dynamically register or update ANY official or third-party relay OpenAI-compatible API at runtime."""
        clean_name = name.strip()
        if not clean_name:
            raise ValueError("provider_name 不能为空")
        with self._lock:
            tpl = dict(self.provider_catalog.get(clean_name) or {})
            existing = self.providers.get(clean_name)
            req_url = normalize_openai_base_url(base_url or "")
            existing_url = normalize_openai_base_url(existing.base_url) if isinstance(existing, OpenAICompatProvider) else ""
            url_changed = bool(req_url and existing_url and req_url != existing_url)
            resolved_key = (api_key or "").strip()
            if not resolved_key and url_changed:
                raise ValueError("修改 Base URL 时必须显式提供新的 API Key，禁止复用已保存密钥")
            if not resolved_key and isinstance(existing, OpenAICompatProvider):
                resolved_key = existing.api_key
            if not resolved_key and clean_name not in self.deleted_providers and tpl.get("api_key_env"):
                default_tpl_url = normalize_openai_base_url(
                    (os.getenv(str(tpl.get("base_url_env", "")), "").strip() if tpl.get("base_url_env") else "")
                    or str(tpl.get("default_base_url", "")).strip()
                )
                if not req_url or not default_tpl_url or req_url == default_tpl_url:
                    resolved_key = os.getenv(str(tpl["api_key_env"]), "").strip()
            if not resolved_key:
                raise ValueError("请提供有效的 API Key")

            resolved_url = (
                req_url
                or existing_url
                or (os.getenv(str(tpl.get("base_url_env", "")), "").strip() if tpl.get("base_url_env") else "")
                or str(tpl.get("default_base_url", "")).strip()
            )
            resolved_url = validate_outbound_base_url(resolved_url)

            resolved_model = (
                (model_id or "").strip()
                or (existing.model_id if isinstance(existing, OpenAICompatProvider) else "")
                or str(tpl.get("model_id", "")).strip()
            )
            if not resolved_model:
                raise ValueError("请提供有效的 model_id")

            resolved_family = (
                (family or "").strip()
                or (existing.family if isinstance(existing, OpenAICompatProvider) else "")
                or str(tpl.get("family") or ("deepseek" if "deepseek" in clean_name.lower() or "deepseek" in resolved_model.lower() else "openai_compat"))
            )
            resolved_api_type = (
                (api_type or "").strip().lower()
                or str(tpl.get("api_type") or ("official" if clean_name in DEFAULT_PROVIDER_TEMPLATES else "relay"))
            )
            if supports_logprobs is None:
                resolved_logprobs = (
                    False
                    if ("reasoner" in resolved_model.lower() or "deepseek-flash" in resolved_model.lower())
                    else bool(tpl.get("supports_logprobs", isinstance(existing, OpenAICompatProvider) and existing.supports_logprobs))
                )
            else:
                resolved_logprobs = bool(supports_logprobs)

            resolved_effort = (
                reasoning_effort
                if reasoning_effort is not None
                else (tpl.get("reasoning_effort") or ("low" if "deepseek-flash" in resolved_model.lower() else None))
            )
            resolved_cost = float(
                cost_per_1k_tokens_usd
                if cost_per_1k_tokens_usd is not None
                else tpl.get("cost_per_1k_tokens_usd", 0.0004 if resolved_family == "deepseek" else 0.0005)
            )
            resolved_timeout = float(
                timeout_s
                if timeout_s is not None
                else tpl.get("timeout_s", 60.0 if "reasoner" in resolved_model.lower() else 45.0)
            )

            provider = OpenAICompatProvider(
                name=clean_name,
                model_id=resolved_model,
                family=resolved_family,
                base_url=resolved_url,
                api_key=resolved_key,
                supports_logprobs=resolved_logprobs,
                cost_per_1k_tokens_usd=resolved_cost,
                timeout_s=resolved_timeout,
                reasoning_effort=resolved_effort,
            )
            self.providers[clean_name] = provider
            self.deleted_providers.discard(clean_name)
            self.provider_catalog[clean_name] = {
                **tpl,
                "backend": "openai_compat",
                "label": label or tpl.get("label") or clean_name,
                "api_type": resolved_api_type,
                "model_id": resolved_model,
                "family": resolved_family,
                "default_base_url": provider.base_url,
                "supports_logprobs": resolved_logprobs,
                "reasoning_effort": resolved_effort,
                "cost_per_1k_tokens_usd": resolved_cost,
                "timeout_s": resolved_timeout,
                "is_custom": clean_name not in DEFAULT_PROVIDER_TEMPLATES,
            }
            if activate:
                self.default_provider = clean_name
                self.active_override = clean_name if override_all_roles else None
                self.runtime_mode = "cloud_api"
                self.bot_overrides = {}
            if persist:
                self._save_persisted_providers()
            return self._describe_slot(clean_name)

    def _purge_provider_artifacts(self, provider_name: str) -> None:
        """Single source of truth for clearing env var & custom catalog metadata of a deleted provider."""
        tpl = self.provider_catalog.get(provider_name) or DEFAULT_PROVIDER_TEMPLATES.get(provider_name) or {}
        env_var = str(tpl.get("api_key_env") or "").strip()
        if env_var:
            os.environ.pop(env_var, None)
        if provider_name not in DEFAULT_PROVIDER_TEMPLATES:
            self.provider_catalog.pop(provider_name, None)

    def remove_provider(self, name: str) -> Dict[str, Any]:
        """Permanently remove a configured cloud/relay API provider and tombstone it against .env resurrection."""
        clean_name = name.strip()
        with self._lock:
            prov = self.providers.get(clean_name)
            if prov is None:
                raise KeyError(f"模型提供商不存在或未配置: {clean_name}")
            if not isinstance(prov, OpenAICompatProvider):
                raise ValueError("内置本地模型不支持删除")
            del self.providers[clean_name]
            self.deleted_providers.add(clean_name)
            self._purge_provider_artifacts(clean_name)
            self.bot_overrides = {k: v for k, v in self.bot_overrides.items() if v != clean_name}
            if self.default_provider == clean_name or self.active_override == clean_name:
                next_cloud = self._preferred_cloud_name()
                if next_cloud:
                    self.default_provider = next_cloud
                    self.active_override = next_cloud
                    self.runtime_mode = "cloud_api"
                else:
                    local_fallback = self._preferred_local_3b_name()
                    self.default_provider = local_fallback
                    self.active_override = local_fallback
                    self.runtime_mode = "local_free"
            self._save_persisted_providers()
            return self.list_providers()

    def _save_persisted_providers(self) -> None:
        if self.persist_path is None:
            return
        try:
            saved: Dict[str, Any] = {
                "runtime_mode": self.runtime_mode,
                "active_provider": self.active_override or self.default_provider,
                "bot_overrides": dict(self.bot_overrides),
                "deleted_providers": sorted(self.deleted_providers),
                "providers": {},
            }
            for pname, prov in self.providers.items():
                if not isinstance(prov, OpenAICompatProvider):
                    continue
                tpl = self.provider_catalog.get(pname) or {}
                saved["providers"][pname] = {
                    "label": tpl.get("label") or pname,
                    "api_type": tpl.get("api_type") or ("official" if pname in DEFAULT_PROVIDER_TEMPLATES else "relay"),
                    "model_id": prov.model_id,
                    "family": prov.family,
                    "base_url": prov.base_url,
                    "api_key": prov.api_key,
                    "supports_logprobs": prov.supports_logprobs,
                    "reasoning_effort": prov.reasoning_effort,
                    "cost_per_1k_tokens_usd": prov.cost_per_1k_tokens_usd,
                    "timeout_s": prov.timeout_s,
                }
            self.persist_path.parent.mkdir(parents=True, exist_ok=True)
            payload_text = json.dumps(saved, ensure_ascii=False, indent=2)
            fd, tmp_name = tempfile.mkstemp(dir=str(self.persist_path.parent), prefix=".providers_", suffix=".tmp")
            try:
                with os.fdopen(fd, "w", encoding="utf-8") as fh:
                    fh.write(payload_text)
                try:
                    os.chmod(tmp_name, 0o600)
                except OSError:
                    pass
                os.replace(tmp_name, self.persist_path)
            except Exception:
                try:
                    os.unlink(tmp_name)
                except OSError:
                    pass
                raise
        except OSError as exc:
            logger.warning("Failed to persist model providers to %s: %s", self.persist_path, exc)

    def _load_persisted_providers(self) -> None:
        if self.persist_path is None or not self.persist_path.is_file():
            return
        try:
            raw = json.loads(self.persist_path.read_text(encoding="utf-8"))
            if not isinstance(raw, dict):
                return
            # Apply persisted tombstones FIRST so deleted providers never resurrect from .env / os.environ!
            tombstones = {str(x).strip() for x in (raw.get("deleted_providers") or []) if str(x).strip()}
            self.deleted_providers.update(tombstones)
            for dead_name in tombstones:
                if dead_name in self.providers and not isinstance(self.providers.get(dead_name), LocalHFProvider):
                    del self.providers[dead_name]
                self._purge_provider_artifacts(dead_name)

            for pname, item in (raw.get("providers") or {}).items():
                if pname in tombstones:
                    continue
                if not isinstance(item, dict) or not item.get("api_key") or not item.get("base_url"):
                    continue
                self.configure_openai_compat(
                    pname,
                    api_key=item["api_key"],
                    base_url=item["base_url"],
                    model_id=item.get("model_id"),
                    family=item.get("family"),
                    label=item.get("label"),
                    api_type=item.get("api_type"),
                    supports_logprobs=item.get("supports_logprobs"),
                    reasoning_effort=item.get("reasoning_effort"),
                    cost_per_1k_tokens_usd=item.get("cost_per_1k_tokens_usd"),
                    timeout_s=item.get("timeout_s"),
                    activate=False,
                    persist=False,
                )
            saved_active = str(raw.get("active_provider") or "").strip()
            saved_mode = str(raw.get("runtime_mode") or "").strip()
            raw_overrides = raw.get("bot_overrides") if isinstance(raw.get("bot_overrides"), dict) else {}
            valid_overrides = {
                str(role): str(prov_name)
                for role, prov_name in raw_overrides.items()
                if str(role) in ALL_BOT_ROLES and str(prov_name) in self.providers
            }
            if saved_mode == "local_free":
                self.set_runtime_mode("local_free", persist=False)
            elif saved_mode == "cloud_api" and saved_active and isinstance(self.providers.get(saved_active), OpenAICompatProvider):
                self.set_runtime_mode("cloud_api", cloud_provider=saved_active, bot_overrides=valid_overrides, persist=False)
            elif saved_active and saved_active in self.providers:
                self.set_active_provider(saved_active, override_all_roles=True, persist=False)
                if self.runtime_mode == "cloud_api" and valid_overrides:
                    self.bot_overrides = valid_overrides
            elif self.default_provider not in self.providers or self.active_override not in self.providers:
                next_cloud = self._preferred_cloud_name()
                if next_cloud:
                    self.set_runtime_mode("cloud_api", cloud_provider=next_cloud, bot_overrides=valid_overrides, persist=False)
                else:
                    self.set_runtime_mode("local_free", persist=False)
        except Exception as exc:
            logger.warning("Failed to load persisted model providers from %s: %s", self.persist_path, exc)

    def _preferred_local_3b_name(self) -> str:
        if "qwen_local_3b" in self.providers:
            mid = str(getattr(self.providers["qwen_local_3b"], "model_id", ""))
            if self._is_local_model_ready(mid)[0]:
                return "qwen_local_3b"
        for pname, prov in self.providers.items():
            if not isinstance(prov, OpenAICompatProvider):
                mid = str(getattr(prov, "model_id", pname))
                if self._is_local_model_ready(mid)[0]:
                    return pname
        if "qwen_local_3b" in self.providers:
            return "qwen_local_3b"
        for pname, prov in self.providers.items():
            if not isinstance(prov, OpenAICompatProvider):
                return pname
        return self.default_provider

    def _preferred_cloud_name(self) -> Optional[str]:
        if self.active_override and isinstance(self.providers.get(self.active_override), OpenAICompatProvider):
            return self.active_override
        if isinstance(self.providers.get(self.default_provider), OpenAICompatProvider):
            return self.default_provider
        for key in ("deepseek_chat", "deepseek_reasoner", "qwen_cloud_plus", "openai_gpt4o_mini"):
            if isinstance(self.providers.get(key), OpenAICompatProvider):
                return key
        for pname, prov in self.providers.items():
            if isinstance(prov, OpenAICompatProvider):
                return pname
        return None

    def set_active_provider(self, name: str, *, override_all_roles: bool = True, persist: bool = True) -> Dict[str, Any]:
        with self._lock:
            if name not in self.providers:
                raise KeyError(f"模型提供商未配置或不存在: {name}")
            self.default_provider = name
            self.active_override = name if override_all_roles else None
            self.runtime_mode = "cloud_api" if isinstance(self.providers[name], OpenAICompatProvider) else "local_free"
            if self.runtime_mode == "local_free":
                self.bot_overrides = {}
            if persist:
                self._save_persisted_providers()
            return self.active_info()

    def set_runtime_mode(
        self,
        mode: str,
        *,
        cloud_provider: Optional[str] = None,
        local_provider: Optional[str] = None,
        bot_overrides: Optional[Dict[str, str]] = None,
        persist: bool = True,
    ) -> Dict[str, Any]:
        """Switch explicitly between Mode 1 (local_free 3B) and Mode 2 (cloud_api wired into ALL bots)."""
        clean_mode = mode.strip().lower()
        if clean_mode not in {"local_free", "cloud_api"}:
            raise ValueError("mode 必须为 'local_free' (Mode 1) 或 'cloud_api' (Mode 2)")
        with self._lock:
            if clean_mode == "local_free":
                target = local_provider if (local_provider and local_provider in self.providers) else self._preferred_local_3b_name()
                if target not in self.providers:
                    raise ValueError("未找到可用的本地 3B/本地模型提供商")
                self.runtime_mode = "local_free"
                self.default_provider = target
                self.active_override = target
                self.bot_overrides = {}
                if persist:
                    self._save_persisted_providers()
                return self.mode_status()

            # Mode 2: cloud_api — wire ALL bots to cloud API!
            target = cloud_provider or self._preferred_cloud_name()
            if not target or target not in self.providers or not isinstance(self.providers[target], OpenAICompatProvider):
                raise ValueError("启用 Mode 2（云端 API 模式）前，请先配置 DeepSeek 或其他云端 API Key")
            cleaned_overrides: Dict[str, str] = {}
            for b_role, b_prov in (bot_overrides or {}).items():
                if b_role not in ALL_BOT_ROLES:
                    raise ValueError(f"未知的 Bot 角色：{b_role}")
                if b_prov not in self.providers:
                    raise ValueError(f"Bot {b_role} 指定的模型提供商未配置：{b_prov}")
                cleaned_overrides[b_role] = b_prov
            self.runtime_mode = "cloud_api"
            self.default_provider = target
            self.active_override = target
            self.bot_overrides = cleaned_overrides
            if persist:
                self._save_persisted_providers()
            return self.mode_status()

    def provider_for_bot(self, bot_role: str, *, override_provider: Optional[str] = None) -> Optional[LLMProvider]:
        """Return the LLMProvider for a specific MAS bot.

        - Mode 1 (local_free): returns local 3B model for mentors/reviewer, None for auxiliary bots (fast local rules).
        - Mode 2 (cloud_api): returns the cloud API provider for EVERY bot (mentors, supervisor, search_bot,
          summary_bot, followup_bot, emotion_judge, reviewer).
        """
        with self._lock:
            if override_provider and override_provider in self.providers:
                prov = self.providers[override_provider]
                if isinstance(prov, OpenAICompatProvider) or bot_role in {"mentors", "reviewer"}:
                    return prov
                return None
            if self.runtime_mode == "cloud_api":
                target_name = self.bot_overrides.get(bot_role) or self.active_override or self._preferred_cloud_name()
                if target_name and target_name in self.providers:
                    return self.providers[target_name]
                return None
            if bot_role in {"mentors", "reviewer"}:
                if not self.providers:
                    return None
                return self.get()
            return None

    @staticmethod
    def _looks_like_filesystem_path(model_id: str) -> bool:
        """Distinguish local filesystem paths (POSIX & Windows) from HuggingFace `org/repo` IDs."""
        mid = (model_id or "").strip()
        if not mid:
            return False
        if "\\" in mid:
            return True
        if len(mid) > 2 and mid[1] == ":":
            return True
        if mid.startswith(("models/", "./", "../", "/", "~")):
            return True
        # Multi-segment slash paths (e.g. a/b/c) are filesystem paths; single `org/repo` is a HF repo ID
        return mid.count("/") >= 2

    @classmethod
    def _is_local_model_ready(cls, model_id: str) -> tuple[bool, str]:
        """Truthfully report whether a local model path/ID is ready on disk (fixes P1-3, P2-5 & Linux CI)."""
        mid = (model_id or "").strip()
        if not mid:
            return False, "未指定模型路径"
        if cls._looks_like_filesystem_path(mid):
            p = Path(mid)
            if p.is_dir() and (p / "config.json").is_file():
                return True, "本地权重已就绪"
            return False, "本地权重未下载"
        return True, "本地缓存/HF 模型可用"

    def mode_status(self) -> Dict[str, Any]:
        """Full Mode 1 / Mode 2 status plus per-bot LLM wiring table (with honest active local model label)."""
        with self._lock:
            info = self.active_info()
            local_3b_prov = self.providers.get("qwen_local_3b")
            local_3b_path = resolve_local_model_path("models/Qwen2.5-3B-Instruct")
            local_3b_available = os.path.isfile(os.path.join(local_3b_path, "config.json"))
            active_mid = str(info.get("active_model_id") or "")
            active_local_short = active_mid.replace("\\", "/").split("/")[-1] or "本地模型"
            local_model_is_3b = (
                not info["is_cloud"]
                and ("3b" in active_local_short.lower())
                and (local_3b_available or not self._looks_like_filesystem_path(active_mid))
            )
            cloud_name = self._preferred_cloud_name()
            bot_bindings: Dict[str, Dict[str, Any]] = {}
            for role in ALL_BOT_ROLES:
                prov = self.provider_for_bot(role)
                is_cloud = isinstance(prov, OpenAICompatProvider)
                bot_bindings[role] = {
                    "role": role,
                    "label": BOT_ROLE_LABELS.get(role, role),
                    "llm_enabled": prov is not None,
                    "is_cloud": is_cloud,
                    "provider": getattr(prov, "name", None) if prov is not None else None,
                    "model_id": getattr(prov, "model_id", None) if prov is not None else "local_rules",
                    "mode": "cloud_api" if is_cloud else ("local_3b" if local_model_is_3b and prov is not None else ("local_small" if prov is not None else "local_rules")),
                }
            if self.runtime_mode == "cloud_api":
                mode_label = "Mode 2 · 云端 API 全智能体模式"
            elif local_model_is_3b:
                mode_label = "Mode 1 · 本地免费 3B 模式"
            else:
                suffix = " · 3B 未下载" if not local_3b_available else ""
                mode_label = f"Mode 1 · 本地免费模式（当前：{active_local_short}{suffix}）"
            return {
                "runtime_mode": self.runtime_mode,
                "mode_label": mode_label,
                "active_provider": info["active_provider"],
                "active_model_id": info["active_model_id"],
                "active_local_model_short": active_local_short,
                "local_model_is_3b": local_model_is_3b,
                "is_cloud": info["is_cloud"],
                "all_bots_cloud_wired": self.runtime_mode == "cloud_api" and all(
                    b["is_cloud"] for b in bot_bindings.values()
                ),
                "local_3b_provider": "qwen_local_3b" if local_3b_prov is not None else self._preferred_local_3b_name(),
                "local_3b_model_id": getattr(local_3b_prov, "model_id", local_3b_path),
                "local_3b_available": local_3b_available,
                "cloud_configured": cloud_name is not None,
                "cloud_provider": cloud_name,
                "bot_bindings": bot_bindings,
            }

    def active_info(self) -> Dict[str, Any]:
        with self._lock:
            active_name = self.active_override or self.default_provider
            prov = self.providers.get(active_name) or self.providers.get(self.default_provider)
            if prov is None and self.providers:
                active_name, prov = next(iter(self.providers.items()))
            if prov is None:
                return {
                    "runtime_mode": self.runtime_mode,
                    "active_provider": "",
                    "active_model_id": "",
                    "family": "none",
                    "is_cloud": False,
                    "override_all_roles": False,
                }
            is_cloud = isinstance(prov, OpenAICompatProvider)
            return {
                "runtime_mode": self.runtime_mode,
                "active_provider": getattr(prov, "name", active_name),
                "active_model_id": getattr(prov, "model_id", active_name),
                "family": getattr(prov, "family", "unknown"),
                "is_cloud": is_cloud,
                "override_all_roles": bool(self.active_override),
            }

    def _describe_slot(self, name: str) -> Dict[str, Any]:
        active_name = self.active_override or self.default_provider
        prov = self.providers.get(name)
        tpl = self.provider_catalog.get(name) or {}
        if isinstance(prov, OpenAICompatProvider):
            desc = prov.describe()
            return {
                **desc,
                "label": tpl.get("label") or name,
                "api_type": tpl.get("api_type") or ("official" if name in DEFAULT_PROVIDER_TEMPLATES else "relay"),
                "is_custom": name not in DEFAULT_PROVIDER_TEMPLATES,
                "configured": True,
                "available": True,
                "availability_note": "云端接口已配置可用",
                "active": active_name == name,
                "preset_models": list(tpl.get("preset_models") or [prov.model_id]),
            }
        if prov is not None:
            mid = str(getattr(prov, "model_id", name))
            configured_mid = str(getattr(prov, "configured_model_id", mid) or mid)
            is_fallback_alias = bool(configured_mid and configured_mid != mid)
            duplicate_of_local_small = (
                is_fallback_alias
                and name != "qwen_local_small"
                and "qwen_local_small" in self.providers
                and str(getattr(self.providers["qwen_local_small"], "model_id", "")) == mid
            )
            if duplicate_of_local_small:
                is_ready = False
                avail_note = f"本地权重未下载（当前回退 {mid.replace(chr(92), '/').split('/')[-1]}，已折叠重复项）"
                slot_label = f"本地 3B 槽位（未下载 · 回退 {mid.replace(chr(92), '/').split('/')[-1]}）"
            else:
                is_ready, avail_note = self._is_local_model_ready(mid)
                slot_label = tpl.get("label") or f"本地 Transformers · {mid.replace(chr(92), '/').split('/')[-1]}"
            return {
                "name": name,
                "label": slot_label,
                "backend": "local_hf",
                "model_id": mid,
                "configured_model_id": configured_mid,
                "is_fallback_alias": is_fallback_alias,
                "family": getattr(prov, "family", "local"),
                "base_url": "",
                "supports_logprobs": True,
                "cost_per_1k_tokens_usd": float(getattr(prov, "cost_per_1k_tokens_usd", 0.0)),
                "timeout_s": 60.0,
                "has_api_key": False,
                "api_key_masked": "",
                "is_cloud": False,
                "configured": is_ready,
                "available": is_ready,
                "availability_note": avail_note,
                "active": active_name == name,
                "preset_models": [mid],
            }
        offline_only = os.getenv("COLLAB_MAS_OFFLINE_ONLY", "").strip().lower() == "true"
        is_cloud_tpl = tpl.get("backend", "openai_compat") == "openai_compat"
        env_key = os.getenv(str(tpl.get("api_key_env", "")), "").strip() if tpl.get("api_key_env") else ""
        if is_cloud_tpl and offline_only:
            avail_note = "离线模式已禁用云端接口（COLLAB_MAS_OFFLINE_ONLY=true）"
        elif is_cloud_tpl:
            avail_note = "未配置 API Key"
        else:
            avail_note = "本地权重未下载"
        return {
            "name": name,
            "label": tpl.get("label") or name,
            "backend": tpl.get("backend", "openai_compat"),
            "model_id": tpl.get("model_id", ""),
            "family": tpl.get("family", "openai_compat"),
            "base_url": str(tpl.get("default_base_url", "")),
            "supports_logprobs": bool(tpl.get("supports_logprobs", False)),
            "cost_per_1k_tokens_usd": float(tpl.get("cost_per_1k_tokens_usd", 0.0005)),
            "timeout_s": float(tpl.get("timeout_s", 45.0)),
            "has_api_key": bool(env_key) and not (is_cloud_tpl and offline_only),
            "api_key_masked": mask_api_key(env_key) if (env_key and not (is_cloud_tpl and offline_only)) else "",
            "is_cloud": is_cloud_tpl,
            "configured": False,
            "available": False,
            "availability_note": avail_note,
            "active": False,
            "preset_models": list(tpl.get("preset_models") or ([tpl["model_id"]] if tpl.get("model_id") else [])),
        }

    def list_providers(self) -> Dict[str, Any]:
        with self._lock:
            order: List[str] = []
            for key in ("qwen_local_3b", "deepseek_chat", "deepseek_reasoner", "qwen_cloud_plus", "openai_gpt4o_mini"):
                if key in self.provider_catalog or key in self.providers:
                    order.append(key)
            for key in list(self.providers.keys()) + list(self.provider_catalog.keys()):
                if key not in order and key != "qwen_local_diverse":
                    order.append(key)
            info = self.active_info()
            status = self.mode_status()
            return {
                **info,
                "mode_label": status["mode_label"],
                "active_local_model_short": status["active_local_model_short"],
                "local_model_is_3b": status["local_model_is_3b"],
                "all_bots_cloud_wired": status["all_bots_cloud_wired"],
                "local_3b_provider": status["local_3b_provider"],
                "local_3b_model_id": status["local_3b_model_id"],
                "local_3b_available": status["local_3b_available"],
                "cloud_configured": status["cloud_configured"],
                "bot_bindings": status["bot_bindings"],
                "providers": [self._describe_slot(k) for k in order],
            }

    def list_selectable_models(self) -> Dict[str, Any]:
        """Return deduplicated, clearly labeled model options for frontend selectors (`GET /api/v1/models`)."""
        with self._lock:
            reg_info = self.list_providers()
            raw_slots: List[Dict[str, Any]] = list(reg_info.get("providers") or [])
            seen_keys: set[tuple[str, str]] = set()
            available_models: List[Dict[str, Any]] = []
            unavailable_models: List[Dict[str, Any]] = []
            short_name_counts: Dict[str, int] = {}

            def _short_model_name(model_id: str) -> str:
                clean = (model_id or "").replace("\\", "/").strip()
                return clean.split("/")[-1] if clean else "unknown"

            def _backend_tag(slot: Dict[str, Any]) -> str:
                backend = str(slot.get("backend") or "")
                if backend == "local_hf":
                    return "本地 Transformers"
                base_url = str(slot.get("base_url") or "").lower()
                if any(h in base_url for h in ("127.0.0.1", "localhost", "ollama", "vllm")):
                    return "本地兼容接口"
                if slot.get("api_type") == "relay":
                    return "中转 API"
                return "云端 API"

            # First pass: deduplicate available providers by (backend, normalized_model_id)
            candidates: List[Dict[str, Any]] = []
            for slot in raw_slots:
                mid = str(slot.get("model_id") or "").strip()
                if not mid:
                    continue
                backend = str(slot.get("backend") or "local_hf")
                norm_mid = mid.replace("\\", "/").strip().lower()
                dedupe_key = (backend, norm_mid)
                if slot.get("available"):
                    if dedupe_key in seen_keys:
                        continue
                    seen_keys.add(dedupe_key)
                    candidates.append(slot)
                else:
                    unavailable_models.append(
                        {
                            "id": str(slot["name"]),
                            "provider": str(slot["name"]),
                            "modelId": mid,
                            "label": str(slot.get("label") or _short_model_name(mid)),
                            "backend": backend,
                            "sourceTag": _backend_tag(slot),
                            "isCloud": bool(slot.get("is_cloud")),
                            "available": False,
                            "active": False,
                            "note": str(slot.get("availability_note") or "未配置"),
                        }
                    )

            for slot in candidates:
                short_name = _short_model_name(str(slot.get("model_id") or slot["name"]))
                short_name_counts[short_name.lower()] = short_name_counts.get(short_name.lower(), 0) + 1

            used_labels: set[str] = set()
            for slot in candidates:
                mid = str(slot.get("model_id") or slot["name"])
                short_name = _short_model_name(mid)
                src_tag = _backend_tag(slot)
                # Always include source tag so local Transformers vs local API / cloud API are unmistakable
                display_label = f"{src_tag} · {short_name}"
                if short_name_counts.get(short_name.lower(), 0) > 1 or display_label in used_labels:
                    display_label = f"{src_tag} · {short_name} ({slot['name']})"
                used_labels.add(display_label)
                available_models.append(
                    {
                        "id": str(slot["name"]),
                        "provider": str(slot["name"]),
                        "modelId": mid,
                        "label": display_label,
                        "backend": str(slot.get("backend") or "local_hf"),
                        "sourceTag": src_tag,
                        "isCloud": bool(slot.get("is_cloud")),
                        "available": True,
                        "active": bool(slot.get("active")),
                        "note": str(slot.get("availability_note") or "可用"),
                    }
                )

            active_provider = str(reg_info.get("active_provider") or "")
            if available_models and not any(m["active"] for m in available_models):
                # If active_provider was a deduplicated fallback alias (e.g. qwen_local_3b -> 0.5B), highlight the canonical entry
                active_mid = str(reg_info.get("active_model_id") or "").replace("\\", "/").lower()
                matched = next((m for m in available_models if m["modelId"].replace("\\", "/").lower() == active_mid), None)
                if matched is not None:
                    matched["active"] = True
                    active_provider = matched["id"]
                else:
                    available_models[0]["active"] = True
                    active_provider = available_models[0]["id"]

            return {
                "defaultModelId": active_provider or (available_models[0]["id"] if available_models else ""),
                "activeProvider": active_provider,
                "activeModelId": str(reg_info.get("active_model_id") or ""),
                "runtimeMode": str(reg_info.get("runtime_mode") or "local_free"),
                "modeLabel": str(reg_info.get("mode_label") or ""),
                "models": available_models,
                "unavailableModels": unavailable_models,
            }
