"""Extensible, low-coupling Plugin Architecture for collab-mas (initialized empty by design)."""
from .registry import (
    SUPPORTED_PLUGIN_HOOKS,
    CollabPlugin,
    PluginHookContext,
    PluginManager,
    PluginMetadata,
    get_plugin_manager,
)

__all__ = [
    "CollabPlugin",
    "PluginHookContext",
    "PluginManager",
    "PluginMetadata",
    "SUPPORTED_PLUGIN_HOOKS",
    "get_plugin_manager",
]
