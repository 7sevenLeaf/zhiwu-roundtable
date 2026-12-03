"""
ModelRegistry & BlindAnonymizer.
- Loads heterogeneous local (Qwen small model) + external API providers from `configs/models.yaml`.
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
    ):
        self.providers = providers
        self.role_routing = role_routing
        self.default_provider = default_provider

    @classmethod
    def from_yaml(cls, config_path: str) -> "ModelRegistry":
        with open(config_path, "r", encoding="utf-8") as f:
            cfg = yaml.safe_load(f)

        providers: Dict[str, LLMProvider] = {}
        for pname, spec in (cfg.get("providers") or {}).items():
            if spec.get("enabled") is False or (
                spec.get("backend") == "openai_compat" and os.getenv("COLLAB_MAS_OFFLINE_ONLY", "").lower() == "true"
            ):
                continue
            backend = spec.get("backend", "local_hf")
            if backend == "local_hf":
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
                        timeout_s=float(spec.get("timeout_s", 10)),
                    )

        if not providers:
            raise ValueError("No enabled model providers")
        default_name = next((name for name in cfg.get("provider_priority", []) if name in providers),
                            cfg.get("default_provider", next(iter(providers))))
        if default_name not in providers:
            default_name = next(iter(providers.keys()))
        return cls(
            providers=providers,
            role_routing=cfg.get("role_routing") or {},
            default_provider=default_name,
        )

    def get(self, name: Optional[str] = None) -> LLMProvider:
        if name and name in self.providers:
            return self.providers[name]
        return self.providers[self.default_provider]

    def for_role(self, role: str) -> LLMProvider:
        target = self.role_routing.get(role, self.default_provider)
        if isinstance(target, list):
            for t in target:
                if t in self.providers:
                    return self.providers[t]
            return self.get()
        return self.get(target)

    def proposer_pool(self, n: int = 3) -> List[LLMProvider]:
        names = self.role_routing.get("proposer_pool") or [self.default_provider]
        resolved = [self.get(nm) for nm in names]
        while len(resolved) < n:
            resolved.append(resolved[len(resolved) % len(resolved)])
        return resolved[:n]
