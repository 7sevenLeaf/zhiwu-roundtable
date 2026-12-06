"""
SharedCausalGraph (Beyond Text-Passing: Shared Cognitive Substrates, ICLR 2026 Workshop).
Tracks explicit provenance & dependency DAG across proposals, evidence refs, skeptic concerns,
advocate rebuttals, and panel decisions — enabling attribution and targeted invalidation.
"""
from __future__ import annotations

from typing import Any, Dict, List, Literal, Optional, Set

from pydantic import BaseModel, Field

NodeKind = Literal["fact", "proposal", "evidence", "concern", "rebuttal", "panel_decision", "final_answer"]
NodeStatus = Literal["active", "endorsed", "merged", "downgraded", "reclassified", "rejected", "invalidated"]


class CausalNode(BaseModel):
    node_id: str
    kind: NodeKind
    author_agent: str
    model_id: str = "deterministic"
    turn_index: int = 0
    content: str
    confidence: float = Field(default=1.0, ge=0.0, le=1.0)
    parent_ids: List[str] = Field(default_factory=list)
    evidence_refs: List[str] = Field(default_factory=list)
    status: NodeStatus = "active"
    meta: Dict[str, Any] = Field(default_factory=dict)


class SharedCausalGraph(BaseModel):
    nodes: Dict[str, CausalNode] = Field(default_factory=dict)
    _counter: int = 0

    def add_node(
        self,
        kind: NodeKind,
        author_agent: str,
        content: str,
        model_id: str = "deterministic",
        turn_index: int = 0,
        confidence: float = 1.0,
        parent_ids: Optional[List[str]] = None,
        evidence_refs: Optional[List[str]] = None,
        status: NodeStatus = "active",
        meta: Optional[Dict[str, Any]] = None,
    ) -> CausalNode:
        if not self._counter:
            self._counter = max(
                (int(key.rsplit("_", 1)[1]) for key in self.nodes if key.rsplit("_", 1)[-1].isdigit()),
                default=0,
            )
        self._counter += 1
        nid = f"{kind[:4].upper()}_{self._counter:04d}"
        node = CausalNode(
            node_id=nid,
            kind=kind,
            author_agent=author_agent,
            model_id=model_id,
            turn_index=turn_index,
            content=content,
            confidence=max(0.0, min(1.0, confidence)),
            parent_ids=list(parent_ids or []),
            evidence_refs=list(evidence_refs or []),
            status=status,
            meta=dict(meta or {}),
        )
        self.nodes[nid] = node
        return node

    def update_status(self, node_id: str, new_status: NodeStatus, note: str = "") -> None:
        if node_id in self.nodes:
            self.nodes[node_id].status = new_status
            if note:
                self.nodes[node_id].meta["status_note"] = note

    def invalidate_downstream(self, root_node_id: str) -> List[str]:
        """Propagates invalidation along DAG edges when an upstream fact/claim changes."""
        invalidated: List[str] = []
        queue: List[str] = [root_node_id]
        visited: Set[str] = set()
        while queue:
            curr = queue.pop(0)
            if curr in visited:
                continue
            visited.add(curr)
            for nid, node in self.nodes.items():
                if curr in node.parent_ids and node.status != "invalidated":
                    node.status = "invalidated"
                    invalidated.append(nid)
                    queue.append(nid)
        return invalidated

    def check_provenance_integrity(self) -> float:
        """Fraction of non-root nodes whose parent_ids all exist in the graph (Structural Continuity)."""
        if not self.nodes:
            return 1.0
        total_refs = 0
        valid_refs = 0
        for node in self.nodes.values():
            for pid in node.parent_ids:
                total_refs += 1
                if pid in self.nodes:
                    valid_refs += 1
        return 1.0 if total_refs == 0 else round(valid_refs / total_refs, 4)
