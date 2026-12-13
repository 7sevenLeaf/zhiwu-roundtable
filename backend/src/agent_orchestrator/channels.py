"""Typed state channels with deterministic BSP superstep update semantics.

Mirrors LangGraph's `BaseChannel`, `LastValue`, `BinaryOperatorAggregate`,
`EphemeralValue`, and `NamedBarrierValue` channels using stdlib only.
"""
from __future__ import annotations

import copy
from abc import ABC, abstractmethod
from collections.abc import Callable, Sequence
from typing import Any

from .errors import EmptyChannelError, InvalidUpdateError
from .types import MISSING, Overwrite

# ---------------------------------------------------------------------------
# Standard deterministic reducers for ReducerChannel
# ---------------------------------------------------------------------------

def append_list(current: list[Any], incoming: Any) -> list[Any]:
    """Append a single item or extend with a list while returning a fresh copy."""
    base = list(current)
    if isinstance(incoming, list):
        base.extend(incoming)
    else:
        base.append(incoming)
    return base


def unique_append(current: list[Any], incoming: Any) -> list[Any]:
    """Order-preserving deduplicating list append/extend."""
    items = incoming if isinstance(incoming, list) else [incoming]
    out = list(current)
    for item in items:
        if item not in out:
            out.append(item)
    return out


def merge_dict(current: dict[str, Any], incoming: dict[str, Any]) -> dict[str, Any]:
    """Shallow-merge dictionaries with later keys winning deterministically."""
    if not isinstance(incoming, dict):
        raise InvalidUpdateError(f"merge_dict expects dict update, got {type(incoming).__name__}")
    out = dict(current)
    out.update(incoming)
    return out


def add_int(current: int, incoming: int) -> int:
    """Additive counter reducer."""
    return int(current) + int(incoming)


# ---------------------------------------------------------------------------
# Channel Abstractions
# ---------------------------------------------------------------------------

class BaseChannel(ABC):
    """Abstract typed state channel persisted across Pregel supersteps."""

    def __init__(self, key: str = ""):
        self.key = key

    @abstractmethod
    def copy(self) -> BaseChannel:
        """Return an isolated deep copy of this channel."""

    @abstractmethod
    def get(self) -> Any:
        """Return current value or raise EmptyChannelError if empty."""

    @abstractmethod
    def is_available(self) -> bool:
        """Return True when the channel holds a readable/ready value."""

    @abstractmethod
    def update(self, values: Sequence[Any]) -> bool:
        """Apply all writes from a single superstep atomically. Returns True if mutated."""

    @abstractmethod
    def checkpoint(self) -> Any:
        """Return a JSON-serializable snapshot of channel state (or MISSING)."""

    @abstractmethod
    def restore(self, snapshot: Any) -> None:
        """Restore internal state from a checkpoint snapshot."""

    def consume(self) -> bool:
        """Called at the end of a superstep after tasks have observed this channel."""
        return False


class LastValue(BaseChannel):
    """Stores the latest value; raises InvalidUpdateError if >1 writes occur in one superstep."""

    def __init__(self, default: Any = MISSING, key: str = ""):
        super().__init__(key=key)
        self._default = default
        self._value: Any = copy.deepcopy(default) if default is not MISSING else MISSING

    def copy(self) -> LastValue:
        clone = LastValue(default=self._default, key=self.key)
        clone._value = copy.deepcopy(self._value) if self._value is not MISSING else MISSING
        return clone

    def get(self) -> Any:
        if self._value is MISSING:
            raise EmptyChannelError(f"Channel '{self.key}' is empty")
        return copy.deepcopy(self._value)

    def is_available(self) -> bool:
        return self._value is not MISSING

    def update(self, values: Sequence[Any]) -> bool:
        if not values:
            return False
        if len(values) > 1:
            raise InvalidUpdateError(
                f"LastValue channel '{self.key}' received {len(values)} concurrent writes in one superstep"
            )
        val = values[0]
        if isinstance(val, Overwrite):
            val = val.value
        self._value = copy.deepcopy(val)
        return True

    def checkpoint(self) -> Any:
        return copy.deepcopy(self._value) if self._value is not MISSING else MISSING

    def restore(self, snapshot: Any) -> None:
        self._value = copy.deepcopy(snapshot) if snapshot is not MISSING else MISSING


class ReducerChannel(BaseChannel):
    """Folds multiple same-superstep writes deterministically using a binary operator."""

    def __init__(
        self,
        reducer: Callable[[Any, Any], Any],
        initial_factory: Callable[[], Any] = list,
        key: str = "",
    ):
        super().__init__(key=key)
        self._reducer = reducer
        self._initial_factory = initial_factory
        self._value: Any = initial_factory()

    def copy(self) -> ReducerChannel:
        clone = ReducerChannel(self._reducer, self._initial_factory, key=self.key)
        clone._value = copy.deepcopy(self._value)
        return clone

    def get(self) -> Any:
        return copy.deepcopy(self._value)

    def is_available(self) -> bool:
        return True

    def update(self, values: Sequence[Any]) -> bool:
        if not values:
            return False
        current = copy.deepcopy(self._value)
        overwrites = [v for v in values if isinstance(v, Overwrite)]
        if len(overwrites) > 1:
            raise InvalidUpdateError(
                f"ReducerChannel '{self.key}' received multiple Overwrite writes in one superstep"
            )
        for val in values:
            if isinstance(val, Overwrite):
                current = copy.deepcopy(val.value)
            else:
                current = self._reducer(current, copy.deepcopy(val))
        self._value = current
        return True

    def checkpoint(self) -> Any:
        return copy.deepcopy(self._value)

    def restore(self, snapshot: Any) -> None:
        if snapshot is MISSING:
            self._value = self._initial_factory()
        else:
            self._value = copy.deepcopy(snapshot)


class EphemeralChannel(BaseChannel):
    """Holds a transient value for exactly one superstep, then clears on `consume()`."""

    def __init__(self, guard_multiple: bool = True, key: str = ""):
        super().__init__(key=key)
        self._guard_multiple = guard_multiple
        self._value: Any = MISSING

    def copy(self) -> EphemeralChannel:
        clone = EphemeralChannel(guard_multiple=self._guard_multiple, key=self.key)
        clone._value = copy.deepcopy(self._value) if self._value is not MISSING else MISSING
        return clone

    def get(self) -> Any:
        if self._value is MISSING:
            raise EmptyChannelError(f"EphemeralChannel '{self.key}' is empty")
        return copy.deepcopy(self._value)

    def is_available(self) -> bool:
        return self._value is not MISSING

    def update(self, values: Sequence[Any]) -> bool:
        if not values:
            if self._value is not MISSING:
                self._value = MISSING
                return True
            return False
        if self._guard_multiple and len(values) > 1:
            raise InvalidUpdateError(
                f"EphemeralChannel '{self.key}' received {len(values)} writes in one superstep"
            )
        val = values[-1]
        if isinstance(val, Overwrite):
            val = val.value
        self._value = copy.deepcopy(val)
        return True

    def consume(self) -> bool:
        if self._value is not MISSING:
            self._value = MISSING
            return True
        return False

    def checkpoint(self) -> Any:
        return copy.deepcopy(self._value) if self._value is not MISSING else MISSING

    def restore(self, snapshot: Any) -> None:
        self._value = copy.deepcopy(snapshot) if snapshot is not MISSING else MISSING


class BarrierChannel(BaseChannel):
    """Waits until every expected upstream source has reported before becoming available."""

    def __init__(self, expected_sources: Sequence[str], key: str = ""):
        super().__init__(key=key)
        self._expected: frozenset[str] = frozenset(expected_sources)
        if not self._expected:
            raise ValueError("BarrierChannel requires at least one expected source")
        self._seen: set[str] = set()

    @property
    def expected_sources(self) -> frozenset[str]:
        return self._expected

    def copy(self) -> BarrierChannel:
        clone = BarrierChannel(sorted(self._expected), key=self.key)
        clone._seen = set(self._seen)
        return clone

    def get(self) -> list[str]:
        if not self.is_available():
            raise EmptyChannelError(
                f"BarrierChannel '{self.key}' waiting on {sorted(self._expected - self._seen)}"
            )
        return sorted(self._seen)

    def is_available(self) -> bool:
        return self._expected.issubset(self._seen)

    def update(self, values: Sequence[Any]) -> bool:
        changed = False
        for val in values:
            if isinstance(val, Overwrite):
                new_seen = set(val.value) & self._expected
                if new_seen != self._seen:
                    self._seen = new_seen
                    changed = True
                continue
            items = val if isinstance(val, (list, set, tuple, frozenset)) else [val]
            for src in items:
                if src in self._expected and src not in self._seen:
                    self._seen.add(src)
                    changed = True
        return changed

    def consume(self) -> bool:
        if self.is_available():
            self._seen.clear()
            return True
        return False

    def checkpoint(self) -> list[str]:
        return sorted(self._seen)

    def restore(self, snapshot: Any) -> None:
        if snapshot is MISSING or snapshot is None:
            self._seen = set()
        else:
            self._seen = set(snapshot) & self._expected
