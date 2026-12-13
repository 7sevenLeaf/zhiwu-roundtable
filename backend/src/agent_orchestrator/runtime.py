"""Pregel Bulk Synchronous Parallel (BSP) execution runtime (sync + async).

Implements the exact superstep lifecycle inspired by LangGraph's `PregelLoop`:
  1. Plan (`next_tasks` from edges, conditional routers, `Command.goto`, `Send` fan-out, barriers)
  2. Guard (`BudgetPolicy` circuit breakers & `interrupt_before` HITL pause)
  3. Execute (isolated frozen state snapshot; parallel `ThreadPoolExecutor` or `asyncio.gather`;
     per-node `RetryPolicy` exponential backoff; dynamic `interrupt()` support)
  4. Apply (`BaseChannel.update` deterministic reduction, `LastValue` conflict detection,
     `EphemeralChannel` consumption, atomic `CheckpointStore.put`)
  5. Emit (`StepEvent` stream, `ExecutionTrace` telemetry, plugin lifecycle hooks, `interrupt_after`)
"""
from __future__ import annotations

import asyncio
import concurrent.futures
import contextvars
import copy
import inspect
import time
import uuid
from collections.abc import AsyncIterator, Callable, Iterator, Sequence
from dataclasses import dataclass, field
from typing import Any

from .channels import BarrierChannel, BaseChannel, EphemeralChannel
from .checkpoint import Checkpoint, CheckpointStore, InMemoryCheckpointStore
from .errors import (
    BudgetExceededError,
    CheckpointNotFoundError,
    EmptyChannelError,
    GraphValidationError,
    InterruptSignal,
    OrchestratorError,
    RecursionLimitError,
)
from .types import (
    END,
    MISSING,
    RESUME_KEY,
    START,
    BudgetPolicy,
    Command,
    ExecutionTrace,
    GraphResult,
    Interrupt,
    NodeExecutionRecord,
    RetryPolicy,
    ScheduledTask,
    Send,
    StateSnapshot,
    StepEvent,
)

# Context variable allowing nodes to use dynamic LangGraph-style `interrupt(value)`.
_RESUME_BOX: contextvars.ContextVar[list[Any] | None] = contextvars.ContextVar(
    "ao_resume_box", default=None
)


def interrupt(value: Any, *, interrupt_id: str | None = None) -> Any:
    """Pause execution dynamically inside a node until resumed with `Command(resume=...)`.

    On initial execution, raises `InterruptSignal` so the runtime persists a durable
    checkpoint and returns `GraphResult(status="interrupted")`. On resume, pops and
    returns the caller-supplied resume value directly to the node.
    """
    box = _RESUME_BOX.get()
    if box is not None and len(box) > 0:
        return box.pop(0)
    raise InterruptSignal(value=value, interrupt_id=interrupt_id)


@dataclass(frozen=True)
class NodeSpec:
    """Registered executable node inside a CompiledGraph."""

    name: str
    fn: Callable[[dict[str, Any]], Any]
    retry: RetryPolicy | None = None
    metadata: dict[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class ConditionalEdgeSpec:
    """Conditional routing function attached to a source node (or START)."""

    source: str
    router: Callable[[dict[str, Any]], Any]
    path_map: dict[str, str] | None = None


@dataclass(frozen=True)
class BarrierEdgeSpec:
    """Multi-source fan-in join edge backed by an internal BarrierChannel."""

    sources: tuple[str, ...]
    target: str
    channel_key: str


class CompiledGraph:
    """Immutable compiled Pregel BSP graph supporting sync/async execution & durable checkpoints."""

    def __init__(
        self,
        *,
        nodes: dict[str, NodeSpec],
        channels: dict[str, BaseChannel],
        edges: dict[str, list[str]],
        conditional_edges: dict[str, list[ConditionalEdgeSpec]],
        barrier_edges: list[BarrierEdgeSpec],
        checkpointer: CheckpointStore | None = None,
        interrupt_before: Sequence[str] = (),
        interrupt_after: Sequence[str] = (),
        budget: BudgetPolicy | None = None,
        max_concurrency: int = 8,
        hooks: Any | None = None,
    ) -> None:
        self._nodes = dict(nodes)
        self._channel_templates = {k: ch.copy() for k, ch in channels.items()}
        for k, ch in self._channel_templates.items():
            ch.key = k
        self._edges = {k: list(v) for k, v in edges.items()}
        self._conditional_edges = {k: list(v) for k, v in conditional_edges.items()}
        self._barrier_edges = list(barrier_edges)
        for be in self._barrier_edges:
            self._channel_templates[be.channel_key] = BarrierChannel(
                expected_sources=be.sources, key=be.channel_key
            )
        self.checkpointer: CheckpointStore = checkpointer if checkpointer is not None else InMemoryCheckpointStore()
        self.interrupt_before: frozenset[str] = frozenset(interrupt_before)
        self.interrupt_after: frozenset[str] = frozenset(interrupt_after)
        self.budget: BudgetPolicy = budget or BudgetPolicy()
        self.max_concurrency: int = max(1, int(max_concurrency))
        self.hooks = hooks

    # ------------------------------------------------------------------
    # State Inspection Helpers
    # ------------------------------------------------------------------

    def _fresh_channels(self) -> dict[str, BaseChannel]:
        return {k: ch.copy() for k, ch in self._channel_templates.items()}

    @staticmethod
    def _is_internal_channel(key: str) -> bool:
        return key.startswith("__barrier__:")

    def _public_state(self, channels: dict[str, BaseChannel]) -> dict[str, Any]:
        out: dict[str, Any] = {}
        for k, ch in channels.items():
            if self._is_internal_channel(k):
                continue
            if ch.is_available():
                try:
                    out[k] = ch.get()
                except EmptyChannelError:
                    pass
        return out

    def _checkpoint_channel_values(self, channels: dict[str, BaseChannel]) -> dict[str, Any]:
        return {k: ch.checkpoint() for k, ch in channels.items()}

    def _restore_channels(self, ckpt: Checkpoint) -> tuple[dict[str, BaseChannel], dict[str, int]]:
        channels = self._fresh_channels()
        for k, ch in channels.items():
            if k in ckpt.channel_values:
                ch.restore(ckpt.channel_values[k])
        versions = {k: int(ckpt.channel_versions.get(k, 0)) for k in channels}
        return channels, versions

    def get_state(self, thread_id: str, checkpoint_id: str | None = None) -> StateSnapshot | None:
        ckpt = (
            self.checkpointer.get(thread_id, checkpoint_id)
            if checkpoint_id is not None
            else self.checkpointer.get_latest(thread_id)
        )
        if ckpt is None:
            return None
        channels, _ = self._restore_channels(ckpt)
        return ckpt.to_snapshot(self._public_state(channels))

    def get_history(self, thread_id: str) -> list[StateSnapshot]:
        snapshots: list[StateSnapshot] = []
        for ckpt in self.checkpointer.list_history(thread_id):
            channels, _ = self._restore_channels(ckpt)
            snapshots.append(ckpt.to_snapshot(self._public_state(channels)))
        return snapshots

    # ------------------------------------------------------------------
    # Routing & Channel Application Helpers
    # ------------------------------------------------------------------

    def _make_task(
        self,
        node: str,
        *,
        step: int,
        index: int,
        source: str,
        payload: dict[str, Any] | None = None,
        is_send: bool = False,
    ) -> ScheduledTask:
        if node not in self._nodes:
            raise GraphValidationError(f"Attempted to route to unknown node '{node}' from '{source}'")
        return ScheduledTask(
            task_id=f"s{step}-n{index}-{node}-{uuid.uuid4().hex[:6]}",
            node=node,
            payload=copy.deepcopy(payload) if payload is not None else None,
            is_send=is_send,
            source=source,
        )

    def _normalize_targets(
        self,
        raw: Any,
        *,
        source: str,
        path_map: dict[str, str] | None = None,
    ) -> list[str | Send]:
        if raw is None or raw == END:
            return []
        if isinstance(raw, (str, Send)):
            items: list[Any] = [raw]
        elif isinstance(raw, Sequence):
            items = list(raw)
        else:
            raise GraphValidationError(
                f"Router/Command from '{source}' returned unsupported target type: {type(raw).__name__}"
            )
        resolved: list[str | Send] = []
        for item in items:
            if isinstance(item, Send):
                if item.node not in self._nodes:
                    raise GraphValidationError(f"Send from '{source}' targets unknown node '{item.node}'")
                resolved.append(item)
            elif isinstance(item, str):
                mapped = path_map[item] if (path_map is not None and item in path_map) else item
                if mapped == END:
                    continue
                if mapped not in self._nodes:
                    raise GraphValidationError(
                        f"Route '{item}' (mapped='{mapped}') from '{source}' targets unknown node"
                    )
                resolved.append(mapped)
            else:
                raise GraphValidationError(
                    f"Unsupported route element {item!r} returned from '{source}'"
                )
        return resolved

    def _apply_writes(
        self,
        channels: dict[str, BaseChannel],
        versions: dict[str, int],
        writes_by_key: dict[str, list[Any]],
        *,
        consume_unwritten_ephemerals: bool,
    ) -> list[str]:
        updated_keys: list[str] = []
        for key, values in writes_by_key.items():
            if key not in channels:
                raise GraphValidationError(
                    f"Node wrote unknown state channel '{key}'. Declared channels: {sorted(k for k in channels if not self._is_internal_channel(k))}"
                )
            if channels[key].update(values):
                versions[key] = versions.get(key, 0) + 1
                if not self._is_internal_channel(key):
                    updated_keys.append(key)
        if consume_unwritten_ephemerals:
            for key, ch in channels.items():
                if self._is_internal_channel(key):
                    continue
                if (
                    isinstance(ch, (EphemeralChannel, BarrierChannel))
                    and key not in writes_by_key
                    and ch.consume()
                ):
                    versions[key] = versions.get(key, 0) + 1
        return updated_keys

    def _plan_from_source(
        self,
        source: str,
        state: dict[str, Any],
        channels: dict[str, BaseChannel],
        versions: dict[str, int],
        step: int,
        counter: list[int],
    ) -> list[ScheduledTask]:
        tasks: list[ScheduledTask] = []
        # 1. Static direct edges
        for target in self._edges.get(source, []):
            if target == END:
                continue
            tasks.append(self._make_task(target, step=step, index=counter[0], source=source))
            counter[0] += 1
        # 2. Barrier fan-in join edges
        for be in self._barrier_edges:
            if source in be.sources:
                ch = channels[be.channel_key]
                assert isinstance(ch, BarrierChannel)
                if ch.update([source]):
                    versions[be.channel_key] = versions.get(be.channel_key, 0) + 1
                if ch.is_available():
                    ch.consume()
                    versions[be.channel_key] = versions.get(be.channel_key, 0) + 1
                    if be.target != END:
                        tasks.append(
                            self._make_task(be.target, step=step, index=counter[0], source=source)
                        )
                        counter[0] += 1
        # 3. Conditional edges (sync router)
        for cond in self._conditional_edges.get(source, []):
            raw = cond.router(copy.deepcopy(state))
            if inspect.isawaitable(raw):
                raise OrchestratorError(
                    f"Async conditional router on '{source}' requires `ainvoke`/`astream`"
                )
            for item in self._normalize_targets(raw, source=source, path_map=cond.path_map):
                if isinstance(item, Send):
                    tasks.append(
                        self._make_task(
                            item.node, step=step, index=counter[0], source=source,
                            payload=item.payload, is_send=True,
                        )
                    )
                else:
                    tasks.append(self._make_task(item, step=step, index=counter[0], source=source))
                counter[0] += 1
        return tasks

    async def _aplan_from_source(
        self,
        source: str,
        state: dict[str, Any],
        channels: dict[str, BaseChannel],
        versions: dict[str, int],
        step: int,
        counter: list[int],
    ) -> list[ScheduledTask]:
        tasks: list[ScheduledTask] = []
        for target in self._edges.get(source, []):
            if target == END:
                continue
            tasks.append(self._make_task(target, step=step, index=counter[0], source=source))
            counter[0] += 1
        for be in self._barrier_edges:
            if source in be.sources:
                ch = channels[be.channel_key]
                assert isinstance(ch, BarrierChannel)
                if ch.update([source]):
                    versions[be.channel_key] = versions.get(be.channel_key, 0) + 1
                if ch.is_available():
                    ch.consume()
                    versions[be.channel_key] = versions.get(be.channel_key, 0) + 1
                    if be.target != END:
                        tasks.append(
                            self._make_task(be.target, step=step, index=counter[0], source=source)
                        )
                        counter[0] += 1
        for cond in self._conditional_edges.get(source, []):
            raw = cond.router(copy.deepcopy(state))
            if inspect.isawaitable(raw):
                raw = await raw
            for item in self._normalize_targets(raw, source=source, path_map=cond.path_map):
                if isinstance(item, Send):
                    tasks.append(
                        self._make_task(
                            item.node, step=step, index=counter[0], source=source,
                            payload=item.payload, is_send=True,
                        )
                    )
                else:
                    tasks.append(self._make_task(item, step=step, index=counter[0], source=source))
                counter[0] += 1
        return tasks

    @staticmethod
    def _dedupe_tasks(tasks: list[ScheduledTask]) -> list[ScheduledTask]:
        """Deduplicate identical pull tasks per superstep while keeping every Send push task."""
        seen_pull: set[str] = set()
        out: list[ScheduledTask] = []
        for task in tasks:
            if task.is_send:
                out.append(task)
            elif task.node not in seen_pull:
                seen_pull.add(task.node)
                out.append(task)
        return out

    def _call_hook(self, name: str, *args: Any, **kwargs: Any) -> None:
        if self.hooks is None:
            return
        fn = getattr(self.hooks, name, None)
        if callable(fn):
            fn(*args, **kwargs)

    # ------------------------------------------------------------------
    # Task Execution (Sync & Async with RetryPolicy + Dynamic Interrupt)
    # ------------------------------------------------------------------

    def _execute_single_sync(
        self,
        task: ScheduledTask,
        frozen_state: dict[str, Any],
        step: int,
        resume_payload: Any,
        has_resume: bool,
        dynamic_resume_nodes: set[str],
    ) -> tuple[ScheduledTask, Any, NodeExecutionRecord]:
        spec = self._nodes[task.node]
        node_input = copy.deepcopy(task.payload) if task.is_send else copy.deepcopy(frozen_state)
        if has_resume and not task.is_send:
            node_input[RESUME_KEY] = copy.deepcopy(resume_payload)
        retry = spec.retry or RetryPolicy(max_attempts=1, initial_backoff_s=0.0)
        attempts = 0
        t0 = time.perf_counter()
        provide_dyn = has_resume and task.node in dynamic_resume_nodes
        dyn_val = (
            resume_payload[task.node]
            if (provide_dyn and len(dynamic_resume_nodes) > 1 and isinstance(resume_payload, dict) and task.node in resume_payload)
            else resume_payload
        )
        while True:
            attempts += 1
            token = _RESUME_BOX.set([copy.deepcopy(dyn_val)] if provide_dyn else None)
            try:
                raw_out = spec.fn(node_input)
                if inspect.isawaitable(raw_out):
                    raise OrchestratorError(
                        f"Node '{task.node}' is async; invoke via `ainvoke()` or `astream()`"
                    )
                dur_ms = (time.perf_counter() - t0) * 1000.0
                rec = NodeExecutionRecord(
                    step=step,
                    node=task.node,
                    task_id=task.task_id,
                    duration_ms=dur_ms,
                    attempts=attempts,
                    is_send=task.is_send,
                )
                return task, raw_out, rec
            except InterruptSignal as sig:
                if sig.node is None:
                    sig.node = task.node
                if sig.task_id is None:
                    sig.task_id = task.task_id
                raise
            except retry.retry_on as exc:
                if attempts >= retry.max_attempts:
                    self._call_hook("on_error", step, task.node, exc)
                    raise
                delay = min(
                    retry.max_backoff_s,
                    retry.initial_backoff_s * (retry.backoff_factor ** (attempts - 1)),
                )
                if delay > 0:
                    time.sleep(delay)
            except Exception as exc:
                self._call_hook("on_error", step, task.node, exc)
                raise
            finally:
                _RESUME_BOX.reset(token)

    async def _execute_single_async(
        self,
        task: ScheduledTask,
        frozen_state: dict[str, Any],
        step: int,
        resume_payload: Any,
        has_resume: bool,
        dynamic_resume_nodes: set[str],
    ) -> tuple[ScheduledTask, Any, NodeExecutionRecord]:
        spec = self._nodes[task.node]
        node_input = copy.deepcopy(task.payload) if task.is_send else copy.deepcopy(frozen_state)
        if has_resume and not task.is_send:
            node_input[RESUME_KEY] = copy.deepcopy(resume_payload)
        retry = spec.retry or RetryPolicy(max_attempts=1, initial_backoff_s=0.0)
        attempts = 0
        t0 = time.perf_counter()
        provide_dyn = has_resume and task.node in dynamic_resume_nodes
        dyn_val = (
            resume_payload[task.node]
            if (provide_dyn and len(dynamic_resume_nodes) > 1 and isinstance(resume_payload, dict) and task.node in resume_payload)
            else resume_payload
        )
        while True:
            attempts += 1
            token = _RESUME_BOX.set([copy.deepcopy(dyn_val)] if provide_dyn else None)
            try:
                if inspect.iscoroutinefunction(spec.fn):
                    raw_out = await spec.fn(node_input)
                else:
                    ctx = contextvars.copy_context()
                    raw_out = await asyncio.to_thread(ctx.run, spec.fn, node_input)
                    if inspect.isawaitable(raw_out):
                        raw_out = await raw_out
                dur_ms = (time.perf_counter() - t0) * 1000.0
                rec = NodeExecutionRecord(
                    step=step,
                    node=task.node,
                    task_id=task.task_id,
                    duration_ms=dur_ms,
                    attempts=attempts,
                    is_send=task.is_send,
                )
                return task, raw_out, rec
            except InterruptSignal as sig:
                if sig.node is None:
                    sig.node = task.node
                if sig.task_id is None:
                    sig.task_id = task.task_id
                raise
            except retry.retry_on as exc:
                if attempts >= retry.max_attempts:
                    self._call_hook("on_error", step, task.node, exc)
                    raise
                delay = min(
                    retry.max_backoff_s,
                    retry.initial_backoff_s * (retry.backoff_factor ** (attempts - 1)),
                )
                if delay > 0:
                    await asyncio.sleep(delay)
            except Exception as exc:
                self._call_hook("on_error", step, task.node, exc)
                raise
            finally:
                _RESUME_BOX.reset(token)

    # ------------------------------------------------------------------
    # Session Init / Restore
    # ------------------------------------------------------------------

    def _init_run_state(
        self,
        inputs: dict[str, Any] | Command | None,
        *,
        thread_id: str,
        checkpoint_id: str | None,
        is_async: bool = False,
    ) -> dict[str, Any]:
        """Prepare channels, versions, step counter, pending tasks, and resume context."""
        if inputs is None or isinstance(inputs, Command):
            ckpt = (
                self.checkpointer.get(thread_id, checkpoint_id)
                if checkpoint_id is not None
                else self.checkpointer.get_latest(thread_id)
            )
            if ckpt is None:
                raise CheckpointNotFoundError(
                    f"No checkpoint found for thread_id='{thread_id}' checkpoint_id={checkpoint_id!r}"
                )
            channels, versions = self._restore_channels(ckpt)
            pending_tasks = list(ckpt.next_tasks)
            step = ckpt.step
            parent_id = ckpt.checkpoint_id
            skip_before_nodes: set[str] = {
                intr.node for intr in ckpt.pending_interrupts if intr.when == "before"
            }
            dynamic_resume_nodes: set[str] = set()
            resume_val: Any = MISSING
            has_resume = False
            needs_resume_checkpoint = bool(ckpt.pending_interrupts)

            if isinstance(inputs, Command):
                if inputs.update:
                    writes = {k: [v] for k, v in inputs.update.items()}
                    self._apply_writes(channels, versions, writes, consume_unwritten_ephemerals=False)
                    needs_resume_checkpoint = True
                if inputs.has_resume:
                    resume_val = inputs.resume
                    has_resume = True
                for intr in ckpt.pending_interrupts:
                    if intr.when == "dynamic":
                        dynamic_resume_nodes.add(intr.node)
                if inputs.goto is not None:
                    needs_resume_checkpoint = True
                    counter = [0]
                    override_tasks: list[ScheduledTask] = []
                    for item in self._normalize_targets(inputs.goto, source="__resume__"):
                        if isinstance(item, Send):
                            override_tasks.append(
                                self._make_task(
                                    item.node, step=step + 1, index=counter[0],
                                    source="__resume__", payload=item.payload, is_send=True,
                                )
                            )
                        else:
                            override_tasks.append(
                                self._make_task(item, step=step + 1, index=counter[0], source="__resume__")
                            )
                        counter[0] += 1
                    pending_tasks = self._dedupe_tasks(override_tasks)
            return {
                "channels": channels,
                "versions": versions,
                "pending_tasks": pending_tasks,
                "step": step,
                "parent_id": parent_id,
                "skip_before_nodes": skip_before_nodes,
                "dynamic_resume_nodes": dynamic_resume_nodes,
                "resume_val": resume_val,
                "has_resume": has_resume,
                "needs_start_plan": False,
                "needs_resume_checkpoint": needs_resume_checkpoint,
            }

        # Fresh invocation with dict inputs
        if not isinstance(inputs, dict):
            raise TypeError(f"inputs must be dict, Command, or None; got {type(inputs).__name__}")
        channels = self._fresh_channels()
        versions = {k: 0 for k in channels}
        if inputs:
            self._apply_writes(
                channels,
                versions,
                {k: [v] for k, v in inputs.items()},
                consume_unwritten_ephemerals=False,
            )
        return {
            "channels": channels,
            "versions": versions,
            "pending_tasks": [],
            "step": 0,
            "parent_id": None,
            "skip_before_nodes": set(),
            "dynamic_resume_nodes": set(),
            "resume_val": MISSING,
            "has_resume": False,
            "needs_start_plan": True,
            "needs_resume_checkpoint": False,
        }

    # ------------------------------------------------------------------
    # Synchronous Execution (`stream` & `invoke`)
    # ------------------------------------------------------------------

    def _stream_sync(
        self,
        inputs: dict[str, Any] | Command | None,
        *,
        thread_id: str | None = None,
        checkpoint_id: str | None = None,
        budget: BudgetPolicy | None = None,
        _result_holder: list[GraphResult] | None = None,
    ) -> Iterator[StepEvent]:
        """Internal sync Pregel BSP loop storing optional final GraphResult in a call-local holder."""
        tid = thread_id or f"thread-{uuid.uuid4().hex[:10]}"
        eff_budget = budget or self.budget
        run_t0 = time.perf_counter()
        trace = ExecutionTrace(thread_id=tid)

        def _store_result(res: GraphResult) -> None:
            if _result_holder is not None:
                _result_holder.clear()
                _result_holder.append(res)

        st = self._init_run_state(inputs, thread_id=tid, checkpoint_id=checkpoint_id, is_async=False)
        channels: dict[str, BaseChannel] = st["channels"]
        versions: dict[str, int] = st["versions"]
        pending_tasks: list[ScheduledTask] = st["pending_tasks"]
        step: int = st["step"]
        parent_id: str | None = st["parent_id"]
        skip_before_nodes: set[str] = st["skip_before_nodes"]
        dynamic_resume_nodes: set[str] = st["dynamic_resume_nodes"]
        resume_val: Any = st["resume_val"]
        has_resume: bool = st["has_resume"]
        needs_resume_checkpoint: bool = st["needs_resume_checkpoint"]

        if st["needs_start_plan"]:
            counter = [0]
            pub0 = self._public_state(channels)
            pending_tasks = self._dedupe_tasks(
                self._plan_from_source(START, pub0, channels, versions, step=1, counter=counter)
            )
            ckpt0 = Checkpoint.new(
                thread_id=tid,
                parent_checkpoint_id=None,
                step=0,
                channel_values=self._checkpoint_channel_values(channels),
                channel_versions=versions,
                next_tasks=pending_tasks,
                metadata={"phase": "input"},
            )
            self.checkpointer.put(ckpt0)
            parent_id = ckpt0.checkpoint_id

        steps_this_call = 0
        node_execs_this_call = 0

        while pending_tasks:
            next_step = step + 1
            if next_step > eff_budget.max_steps:
                trace.status = "failed"
                raise RecursionLimitError(
                    f"Thread '{tid}' exceeded BudgetPolicy.max_steps={eff_budget.max_steps}"
                )
            elapsed_s = time.perf_counter() - run_t0
            if elapsed_s > eff_budget.max_wall_time_s:
                trace.status = "failed"
                raise BudgetExceededError(
                    f"Thread '{tid}' exceeded max_wall_time_s={eff_budget.max_wall_time_s}"
                )
            if node_execs_this_call + len(pending_tasks) > eff_budget.max_node_executions:
                trace.status = "failed"
                raise BudgetExceededError(
                    f"Thread '{tid}' exceeded max_node_executions={eff_budget.max_node_executions}"
                )

            # Check declarative interrupt_before
            before_hits = [
                t for t in pending_tasks
                if t.node in self.interrupt_before and t.node not in skip_before_nodes
            ]
            if before_hits:
                interrupts = [
                    Interrupt(
                        interrupt_id=f"intr-before-{next_step}-{t.node}",
                        node=t.node,
                        value={"phase": "before", "node": t.node},
                        when="before",
                    )
                    for t in before_hits
                ]
                ckpt = Checkpoint.new(
                    thread_id=tid,
                    parent_checkpoint_id=parent_id,
                    step=step,
                    channel_values=self._checkpoint_channel_values(channels),
                    channel_versions=versions,
                    next_tasks=pending_tasks,
                    pending_interrupts=interrupts,
                    metadata={"phase": "interrupt_before"},
                )
                self.checkpointer.put(ckpt)
                parent_id = ckpt.checkpoint_id
                pub = self._public_state(channels)
                trace.status = "interrupted"
                trace.total_steps = steps_this_call
                trace.total_node_executions = node_execs_this_call
                trace.total_duration_ms = (time.perf_counter() - run_t0) * 1000.0
                self._call_hook("on_interrupt", next_step, interrupts, pub)
                ev = StepEvent(
                    step=step,
                    event_type="interrupt",
                    node=before_hits[0].node,
                    payload={"interrupts": [i.to_dict() for i in interrupts]},
                    state_values=pub,
                    checkpoint_id=ckpt.checkpoint_id,
                )
                _store_result(
                    GraphResult(
                        thread_id=tid,
                        status="interrupted",
                        values=pub,
                        steps_executed=steps_this_call,
                        checkpoint_id=ckpt.checkpoint_id,
                        interrupts=interrupts,
                        trace=trace,
                    )
                )
                yield ev
                return

            skip_before_nodes.clear()
            step_t0 = time.perf_counter()
            frozen_state = self._public_state(channels)
            self._call_hook("on_step_start", next_step, pending_tasks, frozen_state)
            yield StepEvent(
                step=next_step,
                event_type="step_start",
                payload={"tasks": [t.node for t in pending_tasks]},
                state_values=frozen_state,
                checkpoint_id=parent_id,
            )

            # Execute tasks in parallel (BSP isolation on frozen_state)
            dyn_signals: list[InterruptSignal] = []
            task_results: list[tuple[ScheduledTask, Any, NodeExecutionRecord]] = []
            if len(pending_tasks) == 1:
                try:
                    task_results = [
                        self._execute_single_sync(
                            pending_tasks[0],
                            frozen_state,
                            next_step,
                            resume_val,
                            has_resume,
                            dynamic_resume_nodes,
                        )
                    ]
                except InterruptSignal as sig:
                    dyn_signals.append(sig)
            else:
                workers = min(self.max_concurrency, len(pending_tasks))
                with concurrent.futures.ThreadPoolExecutor(
                    max_workers=workers, thread_name_prefix="ao-bsp"
                ) as pool:
                    futures = [
                        pool.submit(
                            self._execute_single_sync,
                            t,
                            frozen_state,
                            next_step,
                            resume_val,
                            has_resume,
                            dynamic_resume_nodes,
                        )
                        for t in pending_tasks
                    ]
                    first_err: BaseException | None = None
                    for fut in futures:
                        try:
                            task_results.append(fut.result())
                        except InterruptSignal as sig:
                            dyn_signals.append(sig)
                        except BaseException as exc:  # noqa: BLE001 - re-raised immediately below
                            if first_err is None:
                                first_err = exc
                    if first_err is not None:
                        raise first_err

            if dyn_signals:
                interrupts = [
                    Interrupt(
                        interrupt_id=sig.interrupt_id
                        or f"intr-dyn-{next_step}-{sig.node or pending_tasks[0].node}",
                        node=sig.node or pending_tasks[0].node,
                        value=sig.value,
                        when="dynamic",
                    )
                    for sig in dyn_signals
                ]
                ckpt = Checkpoint.new(
                    thread_id=tid,
                    parent_checkpoint_id=parent_id,
                    step=step,
                    channel_values=self._checkpoint_channel_values(channels),
                    channel_versions=versions,
                    next_tasks=pending_tasks,
                    pending_interrupts=interrupts,
                    metadata={"phase": "interrupt_dynamic"},
                )
                self.checkpointer.put(ckpt)
                pub = self._public_state(channels)
                trace.status = "interrupted"
                trace.total_steps = steps_this_call
                trace.total_node_executions = node_execs_this_call
                trace.total_duration_ms = (time.perf_counter() - run_t0) * 1000.0
                self._call_hook("on_interrupt", next_step, interrupts, pub)
                _store_result(
                    GraphResult(
                        thread_id=tid,
                        status="interrupted",
                        values=pub,
                        steps_executed=steps_this_call,
                        checkpoint_id=ckpt.checkpoint_id,
                        interrupts=interrupts,
                        trace=trace,
                    )
                )
                yield StepEvent(
                    step=step,
                    event_type="interrupt",
                    node=interrupts[0].node,
                    payload={"interrupts": [i.to_dict() for i in interrupts]},
                    state_values=pub,
                    checkpoint_id=ckpt.checkpoint_id,
                )
                return

            has_resume = False
            resume_val = MISSING
            dynamic_resume_nodes.clear()

            # Collect writes across all tasks in deterministic order
            writes_by_key: dict[str, list[Any]] = {}
            for task, raw_out, rec in task_results:
                node_execs_this_call += 1
                update_dict: dict[str, Any] | None = None
                if isinstance(raw_out, Command):
                    update_dict = raw_out.update
                    rec.rationale = raw_out.rationale
                elif isinstance(raw_out, dict):
                    update_dict = raw_out
                elif raw_out is None:
                    update_dict = None
                else:
                    raise GraphValidationError(
                        f"Node '{task.node}' must return dict, Command, or None; got {type(raw_out).__name__}"
                    )
                if update_dict:
                    rec.state_keys_updated = sorted(update_dict.keys())
                    for k, v in update_dict.items():
                        writes_by_key.setdefault(k, []).append(v)

            # Atomic BSP channel application
            self._apply_writes(
                channels, versions, writes_by_key, consume_unwritten_ephemerals=True
            )
            post_state = self._public_state(channels)

            # Plan next superstep tasks
            next_tasks_raw: list[ScheduledTask] = []
            counter = [0]
            for task, raw_out, rec in task_results:
                if isinstance(raw_out, Command) and raw_out.goto is not None:
                    targets = self._normalize_targets(raw_out.goto, source=task.node)
                    planned_for_task: list[ScheduledTask] = []
                    for item in targets:
                        if isinstance(item, Send):
                            planned_for_task.append(
                                self._make_task(
                                    item.node, step=next_step + 1, index=counter[0],
                                    source=task.node, payload=item.payload, is_send=True,
                                )
                            )
                        else:
                            planned_for_task.append(
                                self._make_task(
                                    item, step=next_step + 1, index=counter[0], source=task.node
                                )
                            )
                        counter[0] += 1
                    rec.routed_to = [t.node for t in planned_for_task] or [END]
                    next_tasks_raw.extend(planned_for_task)
                else:
                    planned_for_task = self._plan_from_source(
                        task.node, post_state, channels, versions,
                        step=next_step + 1, counter=counter,
                    )
                    rec.routed_to = [t.node for t in planned_for_task] or [END]
                    next_tasks_raw.extend(planned_for_task)
                trace.records.append(rec)
                yield StepEvent(
                    step=next_step,
                    event_type="task_end",
                    node=task.node,
                    payload=rec.to_dict(),
                    state_values=post_state,
                    duration_ms=rec.duration_ms,
                )

            next_tasks = self._dedupe_tasks(next_tasks_raw)
            step = next_step
            steps_this_call += 1
            step_dur_ms = (time.perf_counter() - step_t0) * 1000.0

            # Check declarative interrupt_after
            after_hits = [t for t, _, _ in task_results if t.node in self.interrupt_after]
            pending_interrupts = (
                [
                    Interrupt(
                        interrupt_id=f"intr-after-{step}-{t.node}",
                        node=t.node,
                        value={"phase": "after", "node": t.node},
                        when="after",
                    )
                    for t in after_hits
                ]
                if after_hits
                else []
            )

            ckpt = Checkpoint.new(
                thread_id=tid,
                parent_checkpoint_id=parent_id,
                step=step,
                channel_values=self._checkpoint_channel_values(channels),
                channel_versions=versions,
                next_tasks=next_tasks,
                pending_interrupts=pending_interrupts,
                metadata={
                    "executed_nodes": [t.node for t, _, _ in task_results],
                    "step_duration_ms": round(step_dur_ms, 3),
                },
            )
            self.checkpointer.put(ckpt)
            parent_id = ckpt.checkpoint_id
            needs_resume_checkpoint = False
            self._call_hook("on_step_end", step, [r for _, _, r in task_results], post_state, ckpt)

            yield StepEvent(
                step=step,
                event_type="step_end",
                payload={"next_tasks": [t.node for t in next_tasks]},
                state_values=post_state,
                checkpoint_id=ckpt.checkpoint_id,
                duration_ms=step_dur_ms,
            )

            if pending_interrupts:
                trace.status = "interrupted"
                trace.total_steps = steps_this_call
                trace.total_node_executions = node_execs_this_call
                trace.total_duration_ms = (time.perf_counter() - run_t0) * 1000.0
                self._call_hook("on_interrupt", step, pending_interrupts, post_state)
                _store_result(
                    GraphResult(
                        thread_id=tid,
                        status="interrupted",
                        values=post_state,
                        steps_executed=steps_this_call,
                        checkpoint_id=ckpt.checkpoint_id,
                        interrupts=pending_interrupts,
                        trace=trace,
                    )
                )
                yield StepEvent(
                    step=step,
                    event_type="interrupt",
                    node=pending_interrupts[0].node,
                    payload={"interrupts": [i.to_dict() for i in pending_interrupts]},
                    state_values=post_state,
                    checkpoint_id=ckpt.checkpoint_id,
                )
                return

            pending_tasks = next_tasks

        if needs_resume_checkpoint:
            term_ckpt = Checkpoint.new(
                thread_id=tid,
                parent_checkpoint_id=parent_id,
                step=step,
                channel_values=self._checkpoint_channel_values(channels),
                channel_versions=versions,
                next_tasks=[],
                pending_interrupts=[],
                metadata={"phase": "resumed_completed"},
            )
            self.checkpointer.put(term_ckpt)
            parent_id = term_ckpt.checkpoint_id

        final_state = self._public_state(channels)
        trace.status = "completed"
        trace.total_steps = steps_this_call
        trace.total_node_executions = node_execs_this_call
        trace.total_duration_ms = (time.perf_counter() - run_t0) * 1000.0
        _store_result(
            GraphResult(
                thread_id=tid,
                status="completed",
                values=final_state,
                steps_executed=steps_this_call,
                checkpoint_id=parent_id,
                interrupts=[],
                trace=trace,
            )
        )
        yield StepEvent(
            step=step,
            event_type="completed",
            state_values=final_state,
            checkpoint_id=parent_id,
            duration_ms=trace.total_duration_ms,
        )

    def stream(
        self,
        inputs: dict[str, Any] | Command | None,
        *,
        thread_id: str | None = None,
        checkpoint_id: str | None = None,
        budget: BudgetPolicy | None = None,
    ) -> Iterator[StepEvent]:
        """Run the Pregel BSP loop synchronously, yielding structured `StepEvent`s per step."""
        yield from self._stream_sync(
            inputs,
            thread_id=thread_id,
            checkpoint_id=checkpoint_id,
            budget=budget,
            _result_holder=None,
        )

    def invoke(
        self,
        inputs: dict[str, Any] | Command | None,
        *,
        thread_id: str | None = None,
        checkpoint_id: str | None = None,
        budget: BudgetPolicy | None = None,
    ) -> GraphResult:
        """Run the compiled graph synchronously to completion or interrupt."""
        holder: list[GraphResult] = []
        for _ in self._stream_sync(
            inputs,
            thread_id=thread_id,
            checkpoint_id=checkpoint_id,
            budget=budget,
            _result_holder=holder,
        ):
            pass
        return holder[0]

    # ------------------------------------------------------------------
    # Asynchronous Execution (`astream` & `ainvoke`)
    # ------------------------------------------------------------------

    async def _astream_async(
        self,
        inputs: dict[str, Any] | Command | None,
        *,
        thread_id: str | None = None,
        checkpoint_id: str | None = None,
        budget: BudgetPolicy | None = None,
        _result_holder: list[GraphResult] | None = None,
    ) -> AsyncIterator[StepEvent]:
        """Internal async Pregel BSP loop storing optional final GraphResult in a call-local holder."""
        tid = thread_id or f"thread-{uuid.uuid4().hex[:10]}"
        eff_budget = budget or self.budget
        run_t0 = time.perf_counter()
        trace = ExecutionTrace(thread_id=tid)

        def _store_result(res: GraphResult) -> None:
            if _result_holder is not None:
                _result_holder.clear()
                _result_holder.append(res)

        st = self._init_run_state(inputs, thread_id=tid, checkpoint_id=checkpoint_id, is_async=True)
        channels: dict[str, BaseChannel] = st["channels"]
        versions: dict[str, int] = st["versions"]
        pending_tasks: list[ScheduledTask] = st["pending_tasks"]
        step: int = st["step"]
        parent_id: str | None = st["parent_id"]
        skip_before_nodes: set[str] = st["skip_before_nodes"]
        dynamic_resume_nodes: set[str] = st["dynamic_resume_nodes"]
        resume_val: Any = st["resume_val"]
        has_resume: bool = st["has_resume"]
        needs_resume_checkpoint: bool = st["needs_resume_checkpoint"]

        if st["needs_start_plan"]:
            counter = [0]
            pub0 = self._public_state(channels)
            pending_tasks = self._dedupe_tasks(
                await self._aplan_from_source(START, pub0, channels, versions, step=1, counter=counter)
            )
            ckpt0 = Checkpoint.new(
                thread_id=tid,
                parent_checkpoint_id=None,
                step=0,
                channel_values=self._checkpoint_channel_values(channels),
                channel_versions=versions,
                next_tasks=pending_tasks,
                metadata={"phase": "input"},
            )
            self.checkpointer.put(ckpt0)
            parent_id = ckpt0.checkpoint_id

        steps_this_call = 0
        node_execs_this_call = 0
        sem = asyncio.Semaphore(self.max_concurrency)

        while pending_tasks:
            next_step = step + 1
            if next_step > eff_budget.max_steps:
                trace.status = "failed"
                raise RecursionLimitError(
                    f"Thread '{tid}' exceeded BudgetPolicy.max_steps={eff_budget.max_steps}"
                )
            if time.perf_counter() - run_t0 > eff_budget.max_wall_time_s:
                trace.status = "failed"
                raise BudgetExceededError(
                    f"Thread '{tid}' exceeded max_wall_time_s={eff_budget.max_wall_time_s}"
                )
            if node_execs_this_call + len(pending_tasks) > eff_budget.max_node_executions:
                trace.status = "failed"
                raise BudgetExceededError(
                    f"Thread '{tid}' exceeded max_node_executions={eff_budget.max_node_executions}"
                )

            before_hits = [
                t for t in pending_tasks
                if t.node in self.interrupt_before and t.node not in skip_before_nodes
            ]
            if before_hits:
                interrupts = [
                    Interrupt(
                        interrupt_id=f"intr-before-{next_step}-{t.node}",
                        node=t.node,
                        value={"phase": "before", "node": t.node},
                        when="before",
                    )
                    for t in before_hits
                ]
                ckpt = Checkpoint.new(
                    thread_id=tid,
                    parent_checkpoint_id=parent_id,
                    step=step,
                    channel_values=self._checkpoint_channel_values(channels),
                    channel_versions=versions,
                    next_tasks=pending_tasks,
                    pending_interrupts=interrupts,
                    metadata={"phase": "interrupt_before"},
                )
                self.checkpointer.put(ckpt)
                pub = self._public_state(channels)
                trace.status = "interrupted"
                trace.total_steps = steps_this_call
                trace.total_node_executions = node_execs_this_call
                trace.total_duration_ms = (time.perf_counter() - run_t0) * 1000.0
                self._call_hook("on_interrupt", next_step, interrupts, pub)
                _store_result(
                    GraphResult(
                        thread_id=tid,
                        status="interrupted",
                        values=pub,
                        steps_executed=steps_this_call,
                        checkpoint_id=ckpt.checkpoint_id,
                        interrupts=interrupts,
                        trace=trace,
                    )
                )
                yield StepEvent(
                    step=step,
                    event_type="interrupt",
                    node=before_hits[0].node,
                    payload={"interrupts": [i.to_dict() for i in interrupts]},
                    state_values=pub,
                    checkpoint_id=ckpt.checkpoint_id,
                )
                return

            skip_before_nodes.clear()
            step_t0 = time.perf_counter()
            frozen_state = self._public_state(channels)
            self._call_hook("on_step_start", next_step, pending_tasks, frozen_state)
            yield StepEvent(
                step=next_step,
                event_type="step_start",
                payload={"tasks": [t.node for t in pending_tasks]},
                state_values=frozen_state,
                checkpoint_id=parent_id,
            )

            async def _run_bounded(
                t: ScheduledTask,
                _state: dict[str, Any] = frozen_state,
                _step: int = next_step,
                _rval: Any = resume_val,
                _hres: bool = has_resume,
                _dnodes: set[str] = dynamic_resume_nodes,
            ) -> tuple[ScheduledTask, Any, NodeExecutionRecord]:
                async with sem:
                    return await self._execute_single_async(
                        t, _state, _step, _rval, _hres, _dnodes
                    )

            raw_outcomes = await asyncio.gather(
                *[_run_bounded(t) for t in pending_tasks],
                return_exceptions=True,
            )
            dyn_signals: list[InterruptSignal] = []
            task_results: list[tuple[ScheduledTask, Any, NodeExecutionRecord]] = []
            first_err: BaseException | None = None
            for outcome in raw_outcomes:
                if isinstance(outcome, InterruptSignal):
                    dyn_signals.append(outcome)
                elif isinstance(outcome, BaseException):
                    if first_err is None:
                        first_err = outcome
                else:
                    task_results.append(outcome)
            if first_err is not None:
                raise first_err

            if dyn_signals:
                interrupts = [
                    Interrupt(
                        interrupt_id=sig.interrupt_id
                        or f"intr-dyn-{next_step}-{sig.node or pending_tasks[0].node}",
                        node=sig.node or pending_tasks[0].node,
                        value=sig.value,
                        when="dynamic",
                    )
                    for sig in dyn_signals
                ]
                ckpt = Checkpoint.new(
                    thread_id=tid,
                    parent_checkpoint_id=parent_id,
                    step=step,
                    channel_values=self._checkpoint_channel_values(channels),
                    channel_versions=versions,
                    next_tasks=pending_tasks,
                    pending_interrupts=interrupts,
                    metadata={"phase": "interrupt_dynamic"},
                )
                self.checkpointer.put(ckpt)
                pub = self._public_state(channels)
                trace.status = "interrupted"
                trace.total_steps = steps_this_call
                trace.total_node_executions = node_execs_this_call
                trace.total_duration_ms = (time.perf_counter() - run_t0) * 1000.0
                self._call_hook("on_interrupt", next_step, interrupts, pub)
                _store_result(
                    GraphResult(
                        thread_id=tid,
                        status="interrupted",
                        values=pub,
                        steps_executed=steps_this_call,
                        checkpoint_id=ckpt.checkpoint_id,
                        interrupts=interrupts,
                        trace=trace,
                    )
                )
                yield StepEvent(
                    step=step,
                    event_type="interrupt",
                    node=interrupts[0].node,
                    payload={"interrupts": [i.to_dict() for i in interrupts]},
                    state_values=pub,
                    checkpoint_id=ckpt.checkpoint_id,
                )
                return

            has_resume = False
            resume_val = MISSING
            dynamic_resume_nodes.clear()

            writes_by_key: dict[str, list[Any]] = {}
            for task, raw_out, rec in task_results:
                node_execs_this_call += 1
                update_dict: dict[str, Any] | None = None
                if isinstance(raw_out, Command):
                    update_dict = raw_out.update
                    rec.rationale = raw_out.rationale
                elif isinstance(raw_out, dict):
                    update_dict = raw_out
                elif raw_out is None:
                    update_dict = None
                else:
                    raise GraphValidationError(
                        f"Node '{task.node}' must return dict, Command, or None; got {type(raw_out).__name__}"
                    )
                if update_dict:
                    rec.state_keys_updated = sorted(update_dict.keys())
                    for k, v in update_dict.items():
                        writes_by_key.setdefault(k, []).append(v)

            self._apply_writes(
                channels, versions, writes_by_key, consume_unwritten_ephemerals=True
            )
            post_state = self._public_state(channels)

            next_tasks_raw: list[ScheduledTask] = []
            counter = [0]
            for task, raw_out, rec in task_results:
                if isinstance(raw_out, Command) and raw_out.goto is not None:
                    targets = self._normalize_targets(raw_out.goto, source=task.node)
                    planned_for_task: list[ScheduledTask] = []
                    for item in targets:
                        if isinstance(item, Send):
                            planned_for_task.append(
                                self._make_task(
                                    item.node, step=next_step + 1, index=counter[0],
                                    source=task.node, payload=item.payload, is_send=True,
                                )
                            )
                        else:
                            planned_for_task.append(
                                self._make_task(
                                    item, step=next_step + 1, index=counter[0], source=task.node
                                )
                            )
                        counter[0] += 1
                    rec.routed_to = [t.node for t in planned_for_task] or [END]
                    next_tasks_raw.extend(planned_for_task)
                else:
                    planned_for_task = await self._aplan_from_source(
                        task.node, post_state, channels, versions,
                        step=next_step + 1, counter=counter,
                    )
                    rec.routed_to = [t.node for t in planned_for_task] or [END]
                    next_tasks_raw.extend(planned_for_task)
                trace.records.append(rec)
                yield StepEvent(
                    step=next_step,
                    event_type="task_end",
                    node=task.node,
                    payload=rec.to_dict(),
                    state_values=post_state,
                    duration_ms=rec.duration_ms,
                )

            next_tasks = self._dedupe_tasks(next_tasks_raw)
            step = next_step
            steps_this_call += 1
            step_dur_ms = (time.perf_counter() - step_t0) * 1000.0

            after_hits = [t for t, _, _ in task_results if t.node in self.interrupt_after]
            pending_interrupts = (
                [
                    Interrupt(
                        interrupt_id=f"intr-after-{step}-{t.node}",
                        node=t.node,
                        value={"phase": "after", "node": t.node},
                        when="after",
                    )
                    for t in after_hits
                ]
                if after_hits
                else []
            )

            ckpt = Checkpoint.new(
                thread_id=tid,
                parent_checkpoint_id=parent_id,
                step=step,
                channel_values=self._checkpoint_channel_values(channels),
                channel_versions=versions,
                next_tasks=next_tasks,
                pending_interrupts=pending_interrupts,
                metadata={
                    "executed_nodes": [t.node for t, _, _ in task_results],
                    "step_duration_ms": round(step_dur_ms, 3),
                },
            )
            self.checkpointer.put(ckpt)
            parent_id = ckpt.checkpoint_id
            needs_resume_checkpoint = False
            self._call_hook("on_step_end", step, [r for _, _, r in task_results], post_state, ckpt)

            yield StepEvent(
                step=step,
                event_type="step_end",
                payload={"next_tasks": [t.node for t in next_tasks]},
                state_values=post_state,
                checkpoint_id=ckpt.checkpoint_id,
                duration_ms=step_dur_ms,
            )

            if pending_interrupts:
                trace.status = "interrupted"
                trace.total_steps = steps_this_call
                trace.total_node_executions = node_execs_this_call
                trace.total_duration_ms = (time.perf_counter() - run_t0) * 1000.0
                self._call_hook("on_interrupt", step, pending_interrupts, post_state)
                _store_result(
                    GraphResult(
                        thread_id=tid,
                        status="interrupted",
                        values=post_state,
                        steps_executed=steps_this_call,
                        checkpoint_id=ckpt.checkpoint_id,
                        interrupts=pending_interrupts,
                        trace=trace,
                    )
                )
                yield StepEvent(
                    step=step,
                    event_type="interrupt",
                    node=pending_interrupts[0].node,
                    payload={"interrupts": [i.to_dict() for i in pending_interrupts]},
                    state_values=post_state,
                    checkpoint_id=ckpt.checkpoint_id,
                )
                return

            pending_tasks = next_tasks

        if needs_resume_checkpoint:
            term_ckpt = Checkpoint.new(
                thread_id=tid,
                parent_checkpoint_id=parent_id,
                step=step,
                channel_values=self._checkpoint_channel_values(channels),
                channel_versions=versions,
                next_tasks=[],
                pending_interrupts=[],
                metadata={"phase": "resumed_completed"},
            )
            self.checkpointer.put(term_ckpt)
            parent_id = term_ckpt.checkpoint_id

        final_state = self._public_state(channels)
        trace.status = "completed"
        trace.total_steps = steps_this_call
        trace.total_node_executions = node_execs_this_call
        trace.total_duration_ms = (time.perf_counter() - run_t0) * 1000.0
        _store_result(
            GraphResult(
                thread_id=tid,
                status="completed",
                values=final_state,
                steps_executed=steps_this_call,
                checkpoint_id=parent_id,
                interrupts=[],
                trace=trace,
            )
        )
        yield StepEvent(
            step=step,
            event_type="completed",
            state_values=final_state,
            checkpoint_id=parent_id,
            duration_ms=trace.total_duration_ms,
        )

    async def astream(
        self,
        inputs: dict[str, Any] | Command | None,
        *,
        thread_id: str | None = None,
        checkpoint_id: str | None = None,
        budget: BudgetPolicy | None = None,
    ) -> AsyncIterator[StepEvent]:
        """Run the Pregel BSP loop asynchronously using `asyncio.gather` for parallel tasks."""
        async for ev in self._astream_async(
            inputs,
            thread_id=thread_id,
            checkpoint_id=checkpoint_id,
            budget=budget,
            _result_holder=None,
        ):
            yield ev

    async def ainvoke(
        self,
        inputs: dict[str, Any] | Command | None,
        *,
        thread_id: str | None = None,
        checkpoint_id: str | None = None,
        budget: BudgetPolicy | None = None,
    ) -> GraphResult:
        """Run the compiled graph asynchronously to completion or interrupt."""
        holder: list[GraphResult] = []
        async for _ in self._astream_async(
            inputs,
            thread_id=thread_id,
            checkpoint_id=checkpoint_id,
            budget=budget,
            _result_holder=holder,
        ):
            pass
        return holder[0]
