"""Exception hierarchy for the standalone agent_orchestrator package."""
from __future__ import annotations

from typing import Any


class OrchestratorError(Exception):
    """Base exception for all agent_orchestrator errors."""


class GraphValidationError(OrchestratorError):
    """Raised when a StateGraph definition fails structural validation."""


class EmptyChannelError(OrchestratorError):
    """Raised when reading from a channel that has not received any value."""


class InvalidUpdateError(OrchestratorError):
    """Raised when conflicting writes occur on a channel in the same superstep."""


class RecursionLimitError(OrchestratorError):
    """Raised when graph execution exceeds BudgetPolicy.max_steps."""


class BudgetExceededError(OrchestratorError):
    """Raised when graph execution exceeds node-execution or wall-time budgets."""


class CheckpointNotFoundError(OrchestratorError):
    """Raised when resuming a thread or checkpoint ID that does not exist."""


class PluginNotFoundError(OrchestratorError):
    """Raised when requesting an unregistered orchestrator plugin."""


class InterruptSignal(Exception):
    """Internal control-flow signal raised by dynamic `interrupt(value)` calls inside nodes."""

    def __init__(
        self,
        value: Any,
        interrupt_id: str | None = None,
        node: str | None = None,
        task_id: str | None = None,
    ):
        super().__init__("Dynamic graph interrupt triggered")
        self.value = value
        self.interrupt_id = interrupt_id
        self.node = node
        self.task_id = task_id
