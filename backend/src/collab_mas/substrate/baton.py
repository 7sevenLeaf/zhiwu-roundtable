"""
BatonArbitration (Beyond Text-Passing: Shared Cognitive Substrates, ICLR 2026 Workshop).
Ensures exclusive atomic write ownership when mutating SharedWorldModel + SharedCausalGraph,
rejecting invariant-violating commits and computing Structural Continuity across handoffs.
"""
from __future__ import annotations

import threading
from typing import List, Optional

from pydantic import BaseModel

from .causal_graph import SharedCausalGraph
from .world_model import InvariantViolation, SharedWorldModel, WorldPatch


class CommitResult(BaseModel):
    committed: bool
    new_version: int
    holder: str
    violation_reason: str = ""
    structural_continuity: float = 1.0


class BatonArbitration:
    def __init__(self, world_model: SharedWorldModel, causal_graph: SharedCausalGraph):
        self._lock = threading.Lock()
        self.world_model = world_model
        self.causal_graph = causal_graph
        self._current_holder: Optional[str] = None
        self.total_commit_attempts: int = 0
        self.successful_commits: int = 0
        self.audit_log: List[CommitResult] = []

    def commit(
        self,
        holder: str,
        patch: WorldPatch,
        candidate_reply: Optional[str] = None,
    ) -> CommitResult:
        """Acquires exclusive baton, validates invariants atomically, and commits or rolls back."""
        with self._lock:
            self._current_holder = holder
            self.total_commit_attempts += 1
            try:
                updated = self.world_model.apply_patch_copy(patch, candidate_reply=candidate_reply)
                self.world_model = updated
                self.successful_commits += 1
                sc = self.structural_continuity()
                res = CommitResult(
                    committed=True,
                    new_version=self.world_model.version,
                    holder=holder,
                    structural_continuity=sc,
                )
            except InvariantViolation as exc:
                res = CommitResult(
                    committed=False,
                    new_version=self.world_model.version,
                    holder=holder,
                    violation_reason=str(exc),
                    structural_continuity=self.structural_continuity(),
                )
            finally:
                self._current_holder = None
            self.audit_log.append(res)
            return res

    def structural_continuity(self) -> float:
        """
        Structural Continuity metric (SharedCognitiveSubstrates, 2026):
        Harmonic blend of invariant-clean commit ratio and CausalGraph provenance integrity.
        """
        inv_ok = 1.0 if not self.world_model.validate_invariants() else 0.0
        commit_ratio = (
            1.0
            if self.total_commit_attempts == 0
            else self.successful_commits / self.total_commit_attempts
        )
        prov_ratio = self.causal_graph.check_provenance_integrity()
        return round(0.4 * inv_ok + 0.3 * commit_ratio + 0.3 * prov_ratio, 4)
