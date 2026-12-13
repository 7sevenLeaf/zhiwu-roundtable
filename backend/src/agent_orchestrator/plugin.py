"""Strict pluggable registry, lifecycle hooks, and zero-coupling host facade.

Allows any host application to:
  1. Register/unregister custom or built-in orchestration topologies dynamically.
  2. Hot-swap topologies (`supervisor` <-> `selector` <-> `parallel_fanout` <-> `swarm`) at runtime.
  3. Toggle orchestration OFF (`enabled=False`) or detach completely so the host falls back
     to its legacy sequential execution path with zero hard coupling.
"""
from __future__ import annotations

import threading
from abc import ABC, abstractmethod
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from typing import Any

from .checkpoint import Checkpoint
from .errors import PluginNotFoundError
from .patterns import (
    build_parallel_fanout_graph,
    build_selector_groupchat_graph,
    build_supervisor_graph,
    build_swarm_handoff_graph,
)
from .runtime import CompiledGraph
from .types import Interrupt, NodeExecutionRecord, ScheduledTask


class OrchestratorHooks:
    """Optional lifecycle callbacks observed across supersteps without coupling core logic."""

    def on_step_start(
        self, step: int, tasks: Sequence[ScheduledTask], state: dict[str, Any]
    ) -> None:
        pass

    def on_step_end(
        self,
        step: int,
        records: Sequence[NodeExecutionRecord],
        state: dict[str, Any],
        checkpoint: Checkpoint,
    ) -> None:
        pass

    def on_interrupt(
        self, step: int, interrupts: Sequence[Interrupt], state: dict[str, Any]
    ) -> None:
        pass

    def on_error(self, step: int, node: str, error: BaseException) -> None:
        pass


class OrchestratorPlugin(ABC):
    """Contract implemented by any pluggable inter-agent orchestration topology."""

    name: str
    topology: str
    description: str = ""

    @abstractmethod
    def build(self, **kwargs: Any) -> CompiledGraph:
        """Build and return a compiled Pregel BSP graph from host-injected callables."""


@dataclass
class FunctionTopologyPlugin(OrchestratorPlugin):
    """Lightweight adapter turning any topology factory function into a registered plugin."""

    name: str
    topology: str
    factory: Callable[..., CompiledGraph]
    description: str = ""
    default_kwargs: dict[str, Any] = field(default_factory=dict)

    def build(self, **kwargs: Any) -> CompiledGraph:
        merged = {**self.default_kwargs, **kwargs}
        return self.factory(**merged)


class PluginRegistry:
    """Thread-safe registry for discovering, registering, and hot-swapping orchestrator plugins."""

    def __init__(self) -> None:
        self._lock = threading.RLock()
        self._plugins: dict[str, OrchestratorPlugin] = {}

    def register(self, plugin: OrchestratorPlugin, *, overwrite: bool = False) -> None:
        with self._lock:
            if not overwrite and plugin.name in self._plugins:
                raise ValueError(f"Plugin '{plugin.name}' is already registered")
            self._plugins[plugin.name] = plugin

    def unregister(self, name: str) -> bool:
        with self._lock:
            return self._plugins.pop(name, None) is not None

    def get(self, name: str) -> OrchestratorPlugin:
        with self._lock:
            plugin = self._plugins.get(name)
            if plugin is None:
                raise PluginNotFoundError(
                    f"Orchestrator plugin '{name}' is not registered. Available: {sorted(self._plugins)}"
                )
            return plugin

    def list_plugins(self) -> list[dict[str, str]]:
        with self._lock:
            return [
                {
                    "name": p.name,
                    "topology": p.topology,
                    "description": p.description,
                }
                for p in self._plugins.values()
            ]

    def __contains__(self, name: str) -> bool:
        with self._lock:
            return name in self._plugins


def create_default_registry() -> PluginRegistry:
    """Create a PluginRegistry pre-loaded with all 4 built-in multi-agent topologies."""
    reg = PluginRegistry()
    reg.register(
        FunctionTopologyPlugin(
            name="supervisor",
            topology="supervisor",
            factory=build_supervisor_graph,
            description="Central supervisor dynamically routing tasks to specialist agents.",
        )
    )
    reg.register(
        FunctionTopologyPlugin(
            name="selector",
            topology="selector_groupchat",
            factory=build_selector_groupchat_graph,
            description="AutoGen-style dynamic speaker selector with anti-repeat and early convergence.",
        )
    )
    reg.register(
        FunctionTopologyPlugin(
            name="parallel_fanout",
            topology="parallel_fanout",
            factory=build_parallel_fanout_graph,
            description="LangGraph Send map-reduce / ChatEval Simultaneous-Talk parallel deliberation.",
        )
    )
    reg.register(
        FunctionTopologyPlugin(
            name="swarm",
            topology="swarm_handoff",
            factory=build_swarm_handoff_graph,
            description="Decentralized peer-to-peer handoffs via Command(goto=peer).",
        )
    )
    return reg


class OrchestratorHostFacade:
    """Pluggable mount-point shielding host applications from orchestrator coupling.

    - When `enabled=True` and a plugin is mounted: executes via the active plugin graph.
    - When `enabled=False` or detached: invokes `fallback_fn` directly with zero orchestrator overhead.
    - Supports safe runtime `hot_swap(plugin_name)` across topologies without restarting the host.
    """

    def __init__(
        self,
        *,
        registry: PluginRegistry | None = None,
        active_plugin: str | None = "supervisor",
        enabled: bool = True,
        fallback_fn: Callable[..., Any] | None = None,
    ) -> None:
        self._lock = threading.RLock()
        self.registry = registry or create_default_registry()
        self._enabled = bool(enabled)
        self._active_plugin: str | None = active_plugin
        self._fallback_fn = fallback_fn
        if self._enabled and self._active_plugin is not None:
            self.registry.get(self._active_plugin)

    @property
    def enabled(self) -> bool:
        with self._lock:
            return self._enabled and self._active_plugin is not None

    @property
    def active_plugin_name(self) -> str | None:
        with self._lock:
            return self._active_plugin

    def enable(self, plugin_name: str | None = None) -> None:
        with self._lock:
            target = plugin_name if plugin_name is not None else self._active_plugin
            if target is None:
                raise PluginNotFoundError("Cannot enable orchestrator without an active plugin")
            self.registry.get(target)
            self._active_plugin = target
            self._enabled = True

    def disable(self) -> None:
        with self._lock:
            self._enabled = False

    def detach(self) -> None:
        """Completely detach any active plugin; subsequent executions route to `fallback_fn`."""
        with self._lock:
            self._active_plugin = None
            self._enabled = False

    def hot_swap(self, plugin_name: str) -> str:
        """Atomically switch active orchestration topology plugin at runtime."""
        with self._lock:
            self.registry.get(plugin_name)
            previous = self._active_plugin or ""
            self._active_plugin = plugin_name
            self._enabled = True
            return previous

    def build_graph(self, **build_kwargs: Any) -> CompiledGraph | None:
        with self._lock:
            if not self._enabled or self._active_plugin is None:
                return None
            plugin = self.registry.get(self._active_plugin)
        return plugin.build(**build_kwargs)

    def execute(
        self,
        *,
        inputs: dict[str, Any],
        build_kwargs: dict[str, Any],
        thread_id: str | None = None,
        fallback_args: tuple[Any, ...] = (),
        fallback_kwargs: dict[str, Any] | None = None,
    ) -> tuple[str, Any]:
        """Run via active orchestrator plugin when enabled, else seamlessly delegate to `fallback_fn`."""
        with self._lock:
            active = self._active_plugin if self._enabled else None
            fallback = self._fallback_fn
        if active is None:
            if fallback is None:
                raise RuntimeError("Orchestrator is disabled/detached and no fallback_fn was configured")
            return "legacy_fallback", fallback(*fallback_args, **(fallback_kwargs or {}))
        graph = self.registry.get(active).build(**build_kwargs)
        result = graph.invoke(inputs, thread_id=thread_id)
        return active, result

    async def aexecute(
        self,
        *,
        inputs: dict[str, Any],
        build_kwargs: dict[str, Any],
        thread_id: str | None = None,
        fallback_args: tuple[Any, ...] = (),
        fallback_kwargs: dict[str, Any] | None = None,
    ) -> tuple[str, Any]:
        """Async counterpart to `execute()` with identical hot-swap & fallback semantics."""
        with self._lock:
            active = self._active_plugin if self._enabled else None
            fallback = self._fallback_fn
        if active is None:
            if fallback is None:
                raise RuntimeError("Orchestrator is disabled/detached and no fallback_fn was configured")
            res = fallback(*fallback_args, **(fallback_kwargs or {}))
            if hasattr(res, "__await__"):
                res = await res
            return "legacy_fallback", res
        graph = self.registry.get(active).build(**build_kwargs)
        result = await graph.ainvoke(inputs, thread_id=thread_id)
        return active, result
