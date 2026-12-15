"""Durable superstep checkpointing (`InMemoryCheckpointStore` & `SQLiteCheckpointStore` WAL)."""
from __future__ import annotations

import copy
import json
import sqlite3
import threading
import time
import uuid
from contextlib import closing
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Protocol, runtime_checkable

from .types import Interrupt, ScheduledTask, StateSnapshot

_MISSING_SENTINEL = {"__ao_missing__": True}


def _encode_value(val: Any) -> Any:
    """Recursively encode values for JSON persistence, preserving MISSING markers."""
    from .types import MISSING, _MissingType

    if val is MISSING or isinstance(val, _MissingType):
        return _MISSING_SENTINEL
    if isinstance(val, dict):
        return {str(k): _encode_value(v) for k, v in val.items()}
    if isinstance(val, list):
        return [_encode_value(v) for v in val]
    if isinstance(val, tuple):
        return [_encode_value(v) for v in val]
    return val


def _decode_value(val: Any) -> Any:
    """Recursively restore JSON-encoded values, reversing MISSING markers."""
    from .types import MISSING

    if isinstance(val, dict):
        if val == _MISSING_SENTINEL:
            return MISSING
        return {k: _decode_value(v) for k, v in val.items()}
    if isinstance(val, list):
        return [_decode_value(v) for v in val]
    return val


@dataclass(frozen=True)
class Checkpoint:
    """Atomic durable state snapshot recorded after every Pregel superstep."""

    thread_id: str
    checkpoint_id: str
    parent_checkpoint_id: str | None
    step: int
    channel_values: dict[str, Any]
    channel_versions: dict[str, int]
    next_tasks: tuple[ScheduledTask, ...] = ()
    pending_interrupts: tuple[Interrupt, ...] = ()
    metadata: dict[str, Any] = field(default_factory=dict)
    created_at: float = field(default_factory=time.time)

    @classmethod
    def new(
        cls,
        *,
        thread_id: str,
        parent_checkpoint_id: str | None,
        step: int,
        channel_values: dict[str, Any],
        channel_versions: dict[str, int],
        next_tasks: list[ScheduledTask] | tuple[ScheduledTask, ...] = (),
        pending_interrupts: list[Interrupt] | tuple[Interrupt, ...] = (),
        metadata: dict[str, Any] | None = None,
    ) -> Checkpoint:
        return cls(
            thread_id=thread_id,
            checkpoint_id=f"ckpt-{step:04d}-{uuid.uuid4().hex[:10]}",
            parent_checkpoint_id=parent_checkpoint_id,
            step=step,
            channel_values=copy.deepcopy(channel_values),
            channel_versions=dict(channel_versions),
            next_tasks=tuple(next_tasks),
            pending_interrupts=tuple(pending_interrupts),
            metadata=copy.deepcopy(metadata or {}),
            created_at=time.time(),
        )

    def to_snapshot(self, public_values: dict[str, Any]) -> StateSnapshot:
        return StateSnapshot(
            thread_id=self.thread_id,
            checkpoint_id=self.checkpoint_id,
            parent_checkpoint_id=self.parent_checkpoint_id,
            step=self.step,
            values=copy.deepcopy(public_values),
            channel_versions=dict(self.channel_versions),
            next_tasks=self.next_tasks,
            pending_interrupts=self.pending_interrupts,
            metadata=copy.deepcopy(self.metadata),
            created_at=self.created_at,
        )

    def to_json_dict(self) -> dict[str, Any]:
        return {
            "thread_id": self.thread_id,
            "checkpoint_id": self.checkpoint_id,
            "parent_checkpoint_id": self.parent_checkpoint_id,
            "step": self.step,
            "channel_values": _encode_value(self.channel_values),
            "channel_versions": self.channel_versions,
            "next_tasks": [_encode_value(t.to_dict()) for t in self.next_tasks],
            "pending_interrupts": [_encode_value(i.to_dict()) for i in self.pending_interrupts],
            "metadata": _encode_value(self.metadata),
            "created_at": self.created_at,
        }

    @classmethod
    def from_json_dict(cls, data: dict[str, Any]) -> Checkpoint:
        return cls(
            thread_id=str(data["thread_id"]),
            checkpoint_id=str(data["checkpoint_id"]),
            parent_checkpoint_id=data.get("parent_checkpoint_id"),
            step=int(data["step"]),
            channel_values=_decode_value(data.get("channel_values", {})),
            channel_versions={k: int(v) for k, v in (data.get("channel_versions") or {}).items()},
            next_tasks=tuple(
                ScheduledTask.from_dict(_decode_value(t)) for t in (data.get("next_tasks") or [])
            ),
            pending_interrupts=tuple(
                Interrupt.from_dict(_decode_value(i)) for i in (data.get("pending_interrupts") or [])
            ),
            metadata=dict(_decode_value(data.get("metadata") or {})),
            created_at=float(data.get("created_at", 0.0)),
        )


@runtime_checkable
class CheckpointStore(Protocol):
    """Minimal persistence protocol for durable graph checkpoints."""

    def put(self, checkpoint: Checkpoint) -> None: ...
    def get_latest(self, thread_id: str) -> Checkpoint | None: ...
    def get(self, thread_id: str, checkpoint_id: str) -> Checkpoint | None: ...
    def list_history(self, thread_id: str) -> list[Checkpoint]: ...
    def delete_thread(self, thread_id: str) -> None: ...


class InMemoryCheckpointStore:
    """Thread-safe in-memory checkpoint store ideal for unit testing and ephemeral runs."""

    def __init__(self) -> None:
        self._lock = threading.RLock()
        self._threads: dict[str, list[Checkpoint]] = {}
        self._by_id: dict[tuple[str, str], Checkpoint] = {}

    def put(self, checkpoint: Checkpoint) -> None:
        with self._lock:
            stored = copy.deepcopy(checkpoint)
            self._threads.setdefault(stored.thread_id, []).append(stored)
            self._by_id[(stored.thread_id, stored.checkpoint_id)] = stored

    def get_latest(self, thread_id: str) -> Checkpoint | None:
        with self._lock:
            history = self._threads.get(thread_id)
            return copy.deepcopy(history[-1]) if history else None

    def get(self, thread_id: str, checkpoint_id: str) -> Checkpoint | None:
        with self._lock:
            ckpt = self._by_id.get((thread_id, checkpoint_id))
            return copy.deepcopy(ckpt) if ckpt is not None else None

    def list_history(self, thread_id: str) -> list[Checkpoint]:
        with self._lock:
            return [copy.deepcopy(c) for c in self._threads.get(thread_id, [])]

    def delete_thread(self, thread_id: str) -> None:
        with self._lock:
            removed = self._threads.pop(thread_id, [])
            for ckpt in removed:
                self._by_id.pop((thread_id, ckpt.checkpoint_id), None)


class SQLiteCheckpointStore:
    """Durable SQLite WAL checkpoint store surviving process crashes and restarts."""

    def __init__(self, path: str | Path) -> None:
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self._lock = threading.RLock()
        with closing(self._connect()) as db:
            db.execute("PRAGMA journal_mode=WAL")
            db.execute("PRAGMA synchronous=NORMAL")
            db.executescript(
                """
                CREATE TABLE IF NOT EXISTS ao_checkpoints (
                    seq INTEGER PRIMARY KEY AUTOINCREMENT,
                    thread_id TEXT NOT NULL,
                    checkpoint_id TEXT NOT NULL,
                    parent_checkpoint_id TEXT,
                    step INTEGER NOT NULL,
                    payload TEXT NOT NULL,
                    created_at REAL NOT NULL,
                    UNIQUE(thread_id, checkpoint_id)
                );
                CREATE INDEX IF NOT EXISTS idx_ao_checkpoints_thread_seq
                    ON ao_checkpoints(thread_id, seq);
                """
            )
            db.commit()

    def _connect(self) -> sqlite3.Connection:
        conn = sqlite3.connect(self.path, timeout=30.0)
        conn.execute("PRAGMA busy_timeout=30000")
        conn.execute("PRAGMA temp_store=MEMORY")
        conn.execute("PRAGMA cache_size=-32000")
        return conn

    def put(self, checkpoint: Checkpoint) -> None:
        payload = json.dumps(checkpoint.to_json_dict(), ensure_ascii=False)
        with self._lock, closing(self._connect()) as db:
            db.execute("BEGIN IMMEDIATE")
            db.execute(
                """
                INSERT INTO ao_checkpoints(
                    thread_id, checkpoint_id, parent_checkpoint_id, step, payload, created_at
                ) VALUES (?, ?, ?, ?, ?, ?)
                ON CONFLICT(thread_id, checkpoint_id) DO UPDATE SET
                    payload=excluded.payload,
                    created_at=excluded.created_at
                """,
                (
                    checkpoint.thread_id,
                    checkpoint.checkpoint_id,
                    checkpoint.parent_checkpoint_id,
                    checkpoint.step,
                    payload,
                    checkpoint.created_at,
                ),
            )
            db.commit()

    def get_latest(self, thread_id: str) -> Checkpoint | None:
        with self._lock, closing(self._connect()) as db:
            row = db.execute(
                """
                SELECT payload FROM ao_checkpoints
                WHERE thread_id = ?
                ORDER BY seq DESC
                LIMIT 1
                """,
                (thread_id,),
            ).fetchone()
        return Checkpoint.from_json_dict(json.loads(row[0])) if row else None

    def get(self, thread_id: str, checkpoint_id: str) -> Checkpoint | None:
        with self._lock, closing(self._connect()) as db:
            row = db.execute(
                """
                SELECT payload FROM ao_checkpoints
                WHERE thread_id = ? AND checkpoint_id = ?
                """,
                (thread_id, checkpoint_id),
            ).fetchone()
        return Checkpoint.from_json_dict(json.loads(row[0])) if row else None

    def list_history(self, thread_id: str) -> list[Checkpoint]:
        with self._lock, closing(self._connect()) as db:
            rows = db.execute(
                """
                SELECT payload FROM ao_checkpoints
                WHERE thread_id = ?
                ORDER BY seq ASC
                """,
                (thread_id,),
            ).fetchall()
        return [Checkpoint.from_json_dict(json.loads(r[0])) for r in rows]

    def delete_thread(self, thread_id: str) -> None:
        with self._lock, closing(self._connect()) as db:
            db.execute("BEGIN IMMEDIATE")
            db.execute("DELETE FROM ao_checkpoints WHERE thread_id = ?", (thread_id,))
            db.commit()
