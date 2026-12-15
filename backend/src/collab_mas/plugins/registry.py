"""Clean, extensible Plugin Registry & Lifecycle Interface for collab-mas.

By design, ZERO built-in plugins are pre-registered so the host application stays
lightweight while providing a stable, typed extension surface for future plugins.
"""
from __future__ import annotations

import threading
from typing import Any, Literal, Protocol, runtime_checkable

from pydantic import BaseModel, ConfigDict, Field

PluginCapability = Literal[
    "session_bootstrap",
    "memory_enrichment",
    "pre_roundtable",
    "post_mentor_reply",
    "custom_tool",
    "ui_panel",
]

SUPPORTED_PLUGIN_HOOKS: tuple[str, ...] = (
    "on_session_bootstrap",
    "on_memory_updated",
    "on_before_roundtable",
    "on_after_mentor_reply",
)


class PluginMetadata(BaseModel):
    """Typed manifest describing an installed plugin."""

    model_config = ConfigDict(extra="forbid")

    plugin_id: str = Field(min_length=1, max_length=80)
    name: str = Field(min_length=1, max_length=120)
    version: str = Field(default="0.1.0", max_length=32)
    description: str = Field(default="", max_length=300)
    author: str = Field(default="", max_length=80)
    capabilities: list[PluginCapability] = Field(default_factory=list)
    enabled: bool = True


class PluginHookContext(BaseModel):
    """Controlled, decoupled context snapshot passed to plugin hooks."""

    model_config = ConfigDict(extra="allow")

    session_id: str = ""
    hook_name: str = ""
    payload: dict[str, Any] = Field(default_factory=dict)


@runtime_checkable
class CollabPlugin(Protocol):
    """Protocol that any future backend plugin implements."""

    metadata: PluginMetadata

    def invoke(self, ctx: PluginHookContext) -> dict[str, Any] | None:
        """Handle a lifecycle hook and optionally return structured data."""
        ...


class PluginManager:
    """Thread-safe registry managing optional runtime plugins (empty by default)."""

    API_VERSION: str = "1.0"

    def __init__(self) -> None:
        self._lock = threading.RLock()
        self._plugins: dict[str, CollabPlugin] = {}

    def register(self, plugin: CollabPlugin) -> PluginMetadata:
        pid = plugin.metadata.plugin_id.strip()
        if not pid:
            raise ValueError("plugin_id 不能为空")
        with self._lock:
            self._plugins[pid] = plugin
            return plugin.metadata.model_copy()

    def unregister(self, plugin_id: str) -> bool:
        with self._lock:
            return self._plugins.pop(plugin_id.strip(), None) is not None

    def set_enabled(self, plugin_id: str, enabled: bool) -> PluginMetadata:
        with self._lock:
            plugin = self._plugins.get(plugin_id.strip())
            if plugin is None:
                raise KeyError(f"未找到插件: {plugin_id}")
            plugin.metadata = plugin.metadata.model_copy(update={"enabled": bool(enabled)})
            return plugin.metadata.model_copy()

    def list_plugins(self) -> list[dict[str, Any]]:
        with self._lock:
            return [p.metadata.model_dump() for p in self._plugins.values()]

    def snapshot(self) -> dict[str, Any]:
        return {
            "api_version": self.API_VERSION,
            "supported_hooks": list(SUPPORTED_PLUGIN_HOOKS),
            "plugins": self.list_plugins(),
            "count": len(self._plugins),
        }

    def invoke_hook(
        self,
        hook_name: str,
        context: PluginHookContext | None = None,
        *,
        session_id: str = "",
        payload: dict[str, Any] | None = None,
    ) -> list[dict[str, Any]]:
        if hook_name not in SUPPORTED_PLUGIN_HOOKS:
            return []
        if context is not None:
            ctx = context.model_copy(update={"hook_name": hook_name})
        else:
            ctx = PluginHookContext(session_id=session_id, hook_name=hook_name, payload=dict(payload or {}))
        results: list[dict[str, Any]] = []
        with self._lock:
            active = [p for p in self._plugins.values() if p.metadata.enabled]
        for plugin in active:
            try:
                method = getattr(plugin, hook_name, None)
                if callable(method):
                    out = method(ctx)
                else:
                    out = plugin.invoke(ctx)
                if isinstance(out, dict):
                    results.append({"plugin_id": plugin.metadata.plugin_id, "result": out})
            except Exception:
                # Plugin isolation: never let an optional plugin crash core roundtable execution
                continue
        return results


_DEFAULT_PLUGIN_MANAGER = PluginManager()


def get_plugin_manager() -> PluginManager:
    """Return process-wide PluginManager singleton (initialized empty)."""
    return _DEFAULT_PLUGIN_MANAGER
