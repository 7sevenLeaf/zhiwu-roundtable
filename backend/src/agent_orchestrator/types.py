"""Core control-flow, policy, telemetry, and state snapshot types.

Replicates the foundational primitives of LangGraph's Pregel BSP runtime
(`START`, `END`, `Send`, `Command`, `Interrupt`, `Overwrite`, `RetryPolicy`,
`StateSnapshot`) using 100% Python standard library types.
"""
from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass, field
from typing import Any, Literal

START: str = "__start__"
END: str = "__end__"
RESUME_KEY: str = "__resume__"


class _MissingType:
    """Copy/deepcopy-safe singleton sentinel indicating a channel has no assigned value yet."""

    _instance: _MissingType | None = None

    def __new__(cls) -> _MissingType:  # noqa: PYI034 - stdlib-only Python 3.10 compatibility
        if cls._instance is None:
            cls._instance = super().__new__(cls)
        return cls._instance

    def __copy__(self) -> _MissingType:
        return self

    def __deepcopy__(self, memo: dict[int, Any]) -> _MissingType:
        return self

    def __repr__(self) -> str:
        return "MISSING"


MISSING: Any = _MissingType()


@dataclass(frozen=True)
class Overwrite:
    """Bypass a ReducerChannel's binary operator and replace the channel value directly."""

    value: Any


@dataclass(frozen=True)
class Send:
    """Dispatch a parallel isolated task to `node` with explicit `payload` in the next superstep."""

    node: str
    payload: dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if not self.node or not isinstance(self.node, str):
            raise ValueError("Send.node must be a non-empty string")
        if not isinstance(self.payload, dict):
            raise TypeError("Send.payload must be a dict")


@dataclass(frozen=True)
class Command:
    """Atomic state update + dynamic control-flow routing (and/or HITL resume payload)."""

    update: dict[str, Any] | None = None
    goto: str | Send | Sequence[str | Send] | None = None
    resume: Any = MISSING
    rationale: str = ""

    @property
    def has_resume(self) -> bool:
        return self.resume is not MISSING


@dataclass(frozen=True)
class Interrupt:
    """Represents a human-in-the-loop pause point persisted in a Checkpoint."""

    interrupt_id: str
    node: str
    value: Any = None
    when: Literal["before", "after", "dynamic"] = "before"

    def to_dict(self) -> dict[str, Any]:
        return {
            "interrupt_id": self.interrupt_id,
            "node": self.node,
            "value": self.value,
            "when": self.when,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> Interrupt:
        return cls(
            interrupt_id=str(data["interrupt_id"]),
            node=str(data["node"]),
            value=data.get("value"),
            when=data.get("when", "before"),
        )


@dataclass(frozen=True)
class RetryPolicy:
    """Exponential backoff retry specification for individual graph nodes."""

    max_attempts: int = 2
    initial_backoff_s: float = 0.05
    backoff_factor: float = 2.0
    max_backoff_s: float = 5.0
    retry_on: tuple[type[BaseException], ...] = (RuntimeError, TimeoutError, OSError)

    def __post_init__(self) -> None:
        if self.max_attempts < 1:
            raise ValueError("RetryPolicy.max_attempts must be >= 1")
        if self.initial_backoff_s < 0.0:
            raise ValueError("RetryPolicy.initial_backoff_s must be >= 0")


@dataclass(frozen=True)
class BudgetPolicy:
    """Hard circuit-breaker ceilings preventing runaway cycles or unbounded latency."""

    max_steps: int = 25
    max_node_executions: int = 60
    max_wall_time_s: float = 60.0

    def __post_init__(self) -> None:
        if self.max_steps < 1:
            raise ValueError("BudgetPolicy.max_steps must be >= 1")
        if self.max_node_executions < 1:
            raise ValueError("BudgetPolicy.max_node_executions must be >= 1")
        if self.max_wall_time_s <= 0.0:
            raise ValueError("BudgetPolicy.max_wall_time_s must be > 0")


@dataclass(frozen=True)
class ScheduledTask:
    """Serializable descriptor for a single node execution planned for a BSP superstep."""

    task_id: str
    node: str
    payload: dict[str, Any] | None = None
    is_send: bool = False
    source: str = START

    def to_dict(self) -> dict[str, Any]:
        return {
            "task_id": self.task_id,
            "node": self.node,
            "payload": self.payload,
            "is_send": self.is_send,
            "source": self.source,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> ScheduledTask:
        return cls(
            task_id=str(data["task_id"]),
            node=str(data["node"]),
            payload=data.get("payload"),
            is_send=bool(data.get("is_send", False)),
            source=str(data.get("source", START)),
        )


@dataclass
class NodeExecutionRecord:
    """Per-node execution telemetry captured during a superstep."""

    step: int
    node: str
    task_id: str
    duration_ms: float
    attempts: int = 1
    routed_to: list[str] = field(default_factory=list)
    state_keys_updated: list[str] = field(default_factory=list)
    rationale: str = ""
    is_send: bool = False
    error: str | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "step": self.step,
            "node": self.node,
            "task_id": self.task_id,
            "duration_ms": round(self.duration_ms, 3),
            "attempts": self.attempts,
            "routed_to": list(self.routed_to),
            "state_keys_updated": list(self.state_keys_updated),
            "rationale": self.rationale,
            "is_send": self.is_send,
            "error": self.error,
        }


@dataclass
class ExecutionTrace:
    """Structured end-to-end execution trace for observability and backtesting."""

    thread_id: str
    status: Literal["running", "completed", "interrupted", "failed"] = "running"
    total_steps: int = 0
    total_node_executions: int = 0
    total_duration_ms: float = 0.0
    records: list[NodeExecutionRecord] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return {
            "thread_id": self.thread_id,
            "status": self.status,
            "total_steps": self.total_steps,
            "total_node_executions": self.total_node_executions,
            "total_duration_ms": round(self.total_duration_ms, 3),
            "records": [r.to_dict() for r in self.records],
        }


@dataclass(frozen=True)
class StepEvent:
    """Real-time event yielded by `stream()` / `astream()` during graph execution."""

    step: int
    event_type: Literal["step_start", "task_end", "step_end", "interrupt", "completed"]
    node: str | None = None
    payload: dict[str, Any] = field(default_factory=dict)
    state_values: dict[str, Any] = field(default_factory=dict)
    checkpoint_id: str | None = None
    duration_ms: float = 0.0


@dataclass(frozen=True)
class StateSnapshot:
    """Read-only view of a persisted thread checkpoint."""

    thread_id: str
    checkpoint_id: str
    parent_checkpoint_id: str | None
    step: int
    values: dict[str, Any]
    channel_versions: dict[str, int]
    next_tasks: tuple[ScheduledTask, ...]
    pending_interrupts: tuple[Interrupt, ...]
    metadata: dict[str, Any]
    created_at: float


@dataclass
class GraphResult:
    """Final return object from `invoke()` / `ainvoke()`."""

    thread_id: str
    status: Literal["completed", "interrupted"]
    values: dict[str, Any]
    steps_executed: int
    checkpoint_id: str | None
    interrupts: list[Interrupt] = field(default_factory=list)
    trace: ExecutionTrace | None = None
