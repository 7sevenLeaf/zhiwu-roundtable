"""Declarative StateGraph builder with structural validation and Mermaid export."""
from __future__ import annotations

from collections.abc import Callable, Sequence
from typing import Any

from .channels import BaseChannel
from .checkpoint import CheckpointStore
from .errors import GraphValidationError
from .runtime import BarrierEdgeSpec, CompiledGraph, ConditionalEdgeSpec, NodeSpec
from .types import END, START, BudgetPolicy, RetryPolicy


class StateGraph:
    """LangGraph-style declarative stateful graph builder backed by typed channels."""

    def __init__(self, channels: dict[str, BaseChannel]) -> None:
        if not channels:
            raise GraphValidationError("StateGraph requires at least one declared channel")
        self._channels: dict[str, BaseChannel] = {}
        for name, ch in channels.items():
            if not name or name.startswith("__"):
                raise GraphValidationError(f"Invalid channel name '{name}'")
            if not isinstance(ch, BaseChannel):
                raise GraphValidationError(
                    f"Channel '{name}' must inherit from BaseChannel, got {type(ch).__name__}"
                )
            cloned = ch.copy()
            cloned.key = name
            self._channels[name] = cloned
        self._nodes: dict[str, NodeSpec] = {}
        self._edges: dict[str, list[str]] = {}
        self._conditional_edges: dict[str, list[ConditionalEdgeSpec]] = {}
        self._barrier_edges: list[BarrierEdgeSpec] = []

    def add_node(
        self,
        name: str,
        fn: Callable[[dict[str, Any]], Any],
        *,
        retry: RetryPolicy | None = None,
        metadata: dict[str, Any] | None = None,
    ) -> StateGraph:
        if not name or name in {START, END} or name.startswith("__"):
            raise GraphValidationError(f"Reserved or empty node name: '{name}'")
        if name in self._nodes:
            raise GraphValidationError(f"Duplicate node name: '{name}'")
        if not callable(fn):
            raise GraphValidationError(f"Node '{name}' handler must be callable")
        self._nodes[name] = NodeSpec(name=name, fn=fn, retry=retry, metadata=dict(metadata or {}))
        return self

    def add_edge(self, source: str | Sequence[str], target: str) -> StateGraph:
        if target == START:
            raise GraphValidationError("Cannot add an edge targeting START")
        if isinstance(source, str):
            if source == END:
                raise GraphValidationError("Cannot add an outgoing edge from END")
            targets = self._edges.setdefault(source, [])
            if target not in targets:
                targets.append(target)
        else:
            sources = tuple(dict.fromkeys(source))
            if not sources:
                raise GraphValidationError("Multi-source barrier edge cannot have empty sources")
            if any(s in {START, END} for s in sources):
                raise GraphValidationError("Multi-source barrier edge sources must be concrete node names")
            ch_key = f"__barrier__:{target}:{len(self._barrier_edges)}"
            self._barrier_edges.append(BarrierEdgeSpec(sources=sources, target=target, channel_key=ch_key))
        return self

    def add_conditional_edges(
        self,
        source: str,
        router: Callable[[dict[str, Any]], Any],
        path_map: dict[str, str] | None = None,
    ) -> StateGraph:
        if source == END:
            raise GraphValidationError("Cannot attach conditional edges to END")
        if not callable(router):
            raise GraphValidationError(f"Conditional router for '{source}' must be callable")
        self._conditional_edges.setdefault(source, []).append(
            ConditionalEdgeSpec(source=source, router=router, path_map=dict(path_map) if path_map else None)
        )
        return self

    def set_entry_point(self, node: str) -> StateGraph:
        return self.add_edge(START, node)

    def set_finish_point(self, node: str) -> StateGraph:
        return self.add_edge(node, END)

    def validate(
        self,
        *,
        interrupt_before: Sequence[str] = (),
        interrupt_after: Sequence[str] = (),
    ) -> StateGraph:
        if not self._nodes:
            raise GraphValidationError("StateGraph has no nodes registered")

        # Entry point check
        has_start = bool(self._edges.get(START)) or bool(self._conditional_edges.get(START))
        if not has_start:
            raise GraphValidationError("StateGraph must define at least one edge from START")

        valid_sources = set(self._nodes) | {START}
        valid_targets = set(self._nodes) | {END}

        for src, targets in self._edges.items():
            if src not in valid_sources:
                raise GraphValidationError(f"Edge source '{src}' is not a registered node")
            for dst in targets:
                if dst not in valid_targets:
                    raise GraphValidationError(f"Edge target '{dst}' from '{src}' is not a registered node")

        for be in self._barrier_edges:
            for src in be.sources:
                if src not in self._nodes:
                    raise GraphValidationError(f"Barrier edge source '{src}' is not a registered node")
            if be.target not in valid_targets:
                raise GraphValidationError(f"Barrier edge target '{be.target}' is not a registered node")

        for src, conds in self._conditional_edges.items():
            if src not in valid_sources:
                raise GraphValidationError(f"Conditional edge source '{src}' is not a registered node")
            for cond in conds:
                if cond.path_map:
                    for key, dst in cond.path_map.items():
                        if dst not in valid_targets:
                            raise GraphValidationError(
                                f"Conditional path_map['{key}']='{dst}' on '{src}' is not a registered node"
                            )

        for node in (*interrupt_before, *interrupt_after):
            if node not in self._nodes:
                raise GraphValidationError(f"Interrupt node '{node}' is not a registered node")

        return self

    def compile(
        self,
        *,
        checkpointer: CheckpointStore | None = None,
        interrupt_before: Sequence[str] = (),
        interrupt_after: Sequence[str] = (),
        budget: BudgetPolicy | None = None,
        max_concurrency: int = 8,
        hooks: Any | None = None,
    ) -> CompiledGraph:
        self.validate(interrupt_before=interrupt_before, interrupt_after=interrupt_after)
        return CompiledGraph(
            nodes=self._nodes,
            channels=self._channels,
            edges=self._edges,
            conditional_edges=self._conditional_edges,
            barrier_edges=self._barrier_edges,
            checkpointer=checkpointer,
            interrupt_before=interrupt_before,
            interrupt_after=interrupt_after,
            budget=budget,
            max_concurrency=max_concurrency,
            hooks=hooks,
        )

    def to_mermaid(self) -> str:
        """Render a clean Mermaid `flowchart TD` diagram of the graph topology."""
        lines = ["flowchart TD"]
        lines.append('    __start__(["START"])')
        lines.append('    __end__(["END"])')
        for name in self._nodes:
            lines.append(f'    {name}["{name}"]')
        for src, targets in self._edges.items():
            for dst in targets:
                lines.append(f"    {src} --> {dst}")
        for be in self._barrier_edges:
            for src in be.sources:
                lines.append(f"    {src} -- barrier --> {be.target}")
        for src, conds in self._conditional_edges.items():
            for cond in conds:
                if cond.path_map:
                    for label, dst in cond.path_map.items():
                        lines.append(f"    {src} -. {label} .-> {dst}")
                else:
                    lines.append(f"    {src} -. dynamic .-> __end__")
        return "\n".join(lines)
