"""Research Point 12: Multi-Agent Shared Interaction State Graph & Coordination Process Control.

Maintains a structured, traceable, incrementally updated directed graph across multi-turn
and multi-role interviews:
  - Node types (`StateNodeType`): actor | topic | question | fact | opinion | evidence | task
  - Edge types (`StateEdgeType`): speaks | responds_to | supports | challenges | confirms |
                                  cites | resolves | conflicts_with
  - Supports:
      * incremental extraction & upsert per turn (`ingest_turn`)
      * explicit graph-level conflict detection (`detect_graph_conflicts`)
      * topology/ACL-aware actor state synchronization (`sync_view_for_actor`)
      * quantitative coordination & task-completion metrics (`coordination_metrics`)
"""
from __future__ import annotations

import time
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field

StateNodeType = Literal["actor", "topic", "question", "fact", "opinion", "evidence", "task"]
StateEdgeType = Literal[
    "speaks",
    "responds_to",
    "supports",
    "challenges",
    "confirms",
    "cites",
    "resolves",
    "conflicts_with",
]


class StateGraphNode(BaseModel):
    model_config = ConfigDict(extra="forbid")

    node_id: str
    node_type: StateNodeType
    label: str
    owner_id: str = "shared"
    turn_index: int = 0
    status: str = "active"  # active | resolved | conflicted | superseded
    confidence: float = Field(default=0.8, ge=0.0, le=1.0)
    attributes: dict[str, Any] = Field(default_factory=dict)
    updated_at: float = Field(default_factory=time.time)


class StateGraphEdge(BaseModel):
    model_config = ConfigDict(extra="forbid")

    src: str
    dst: str
    relation: StateEdgeType
    turn_index: int = 0
    weight: float = Field(default=1.0, ge=0.0, le=1.0)
    note: str = ""


class InteractionStateGraph(BaseModel):
    """Serializable multi-agent shared interaction state graph persisted on SharedWorldModel."""

    model_config = ConfigDict(extra="forbid")

    session_id: str = ""
    version: int = 0
    nodes: dict[str, StateGraphNode] = Field(default_factory=dict)
    edges: list[StateGraphEdge] = Field(default_factory=list)

    def upsert_node(
        self,
        node_id: str,
        node_type: StateNodeType,
        label: str,
        *,
        owner_id: str = "shared",
        turn_index: int = 0,
        status: str = "active",
        confidence: float = 0.8,
        attributes: dict[str, Any] | None = None,
    ) -> StateGraphNode:
        existing = self.nodes.get(node_id)
        if existing is not None:
            existing.label = label or existing.label
            existing.status = status
            existing.turn_index = max(existing.turn_index, int(turn_index))
            existing.confidence = max(0.0, min(1.0, float(confidence)))
            if attributes:
                existing.attributes.update(attributes)
            existing.updated_at = time.time()
            return existing
        node = StateGraphNode(
            node_id=node_id,
            node_type=node_type,
            label=label[:240],
            owner_id=owner_id,
            turn_index=int(turn_index),
            status=status,
            confidence=max(0.0, min(1.0, float(confidence))),
            attributes=dict(attributes or {}),
        )
        self.nodes[node_id] = node
        return node

    def add_edge(
        self,
        src: str,
        dst: str,
        relation: StateEdgeType,
        *,
        turn_index: int = 0,
        weight: float = 1.0,
        note: str = "",
    ) -> None:
        for e in self.edges[-40:]:
            if e.src == src and e.dst == dst and e.relation == relation and e.turn_index == turn_index:
                return
        self.edges.append(
            StateGraphEdge(
                src=src,
                dst=dst,
                relation=relation,
                turn_index=int(turn_index),
                weight=max(0.0, min(1.0, float(weight))),
                note=note[:160],
            )
        )
        if len(self.edges) > 400:
            self.edges = self.edges[-400:]

    def ingest_turn(
        self,
        *,
        turn_index: int,
        topic: str,
        student_id: str = "student",
        student_message: str = "",
        host_id: str = "academic_steward_host",
        segments: list[dict[str, Any]] | None = None,
        verified_facts: list[str] | None = None,
        open_questions: list[str] | None = None,
        resolved_questions: list[str] | None = None,
        conflicts: list[dict[str, Any]] | None = None,
        action_tasks: list[str] | None = None,
    ) -> dict[str, Any]:
        """Incrementally ingest a full roundtable turn into the shared state graph."""
        self.upsert_node(f"actor:{student_id}", "actor", "学生被访者", owner_id="student", turn_index=turn_index)
        self.upsert_node(f"actor:{host_id}", "actor", "管家主持人", owner_id="host_butler", turn_index=turn_index)

        topic_id = f"topic:{topic or 'general'}"
        self.upsert_node(topic_id, "topic", topic or "综合访谈", turn_index=turn_index, status="active")
        self.add_edge(f"actor:{student_id}", topic_id, "speaks", turn_index=turn_index, note=student_message[:80])

        # Facts
        for idx, ft in enumerate(verified_facts or []):
            if not ft:
                continue
            fid = f"fact:{idx}:{abs(hash(ft)) % 100000}"
            self.upsert_node(fid, "fact", str(ft)[:180], turn_index=turn_index, confidence=0.9)
            self.add_edge(f"actor:{host_id}", fid, "confirms", turn_index=turn_index)

        # Open & resolved questions
        for idx, q in enumerate(open_questions or []):
            if not q:
                continue
            qid = f"question:{abs(hash(q)) % 100000}"
            self.upsert_node(qid, "question", str(q)[:180], turn_index=turn_index, status="active")
            self.add_edge(f"actor:{student_id}", qid, "speaks", turn_index=turn_index)
        for q in resolved_questions or []:
            qid = f"question:{abs(hash(q)) % 100000}"
            if qid in self.nodes:
                self.nodes[qid].status = "resolved"
                self.add_edge(f"actor:{host_id}", qid, "resolves", turn_index=turn_index)

        # Mentor opinions + evidence citations
        for idx, seg in enumerate(segments or []):
            spk = str(seg.get("speaker") or f"mentor_{idx}")
            spk_name = str(seg.get("speaker_name") or spk)
            txt = str(seg.get("text") or "").strip()
            refs = list(seg.get("evidence_refs") or [])
            conf = float(seg.get("confidence") or 0.7)
            actor_nid = f"actor:{spk}"
            self.upsert_node(actor_nid, "actor", spk_name, owner_id=spk, turn_index=turn_index)
            op_nid = f"opinion:t{turn_index}:{spk}:{idx}"
            self.upsert_node(
                op_nid,
                "opinion",
                txt[:180],
                owner_id=spk,
                turn_index=turn_index,
                confidence=conf,
                attributes={"verdict": seg.get("verdict", "unverified"), "topic": topic},
            )
            self.add_edge(actor_nid, op_nid, "speaks", turn_index=turn_index)
            self.add_edge(op_nid, topic_id, "responds_to", turn_index=turn_index)
            for ref in refs:
                ev_nid = f"evidence:{ref}"
                self.upsert_node(ev_nid, "evidence", str(ref), turn_index=turn_index, confidence=0.9)
                self.add_edge(op_nid, ev_nid, "cites", turn_index=turn_index)
                self.add_edge(ev_nid, op_nid, "supports", turn_index=turn_index)

        # Explicit conflicts
        for c in conflicts or []:
            cid = str(c.get("conflict_id") or f"conf_{turn_index}")
            ma = str(c.get("mentor_a") or "A")
            mb = str(c.get("mentor_b") or "B")
            status = str(c.get("status") or "open")
            na = f"actor:{ma}"
            nb = f"actor:{mb}"
            self.upsert_node(na, "actor", ma, turn_index=turn_index)
            self.upsert_node(nb, "actor", mb, turn_index=turn_index)
            rel: StateEdgeType = "conflicts_with" if status == "open" else "resolves"
            self.add_edge(na, nb, rel, turn_index=turn_index, note=f"{cid}: {c.get('dimension', '')}")

        # Actionable tasks
        for idx, task_txt in enumerate((action_tasks or [])[:6]):
            if not task_txt:
                continue
            tid = f"task:t{turn_index}:{idx}"
            self.upsert_node(tid, "task", str(task_txt)[:160], turn_index=turn_index, status="active")
            self.add_edge(f"actor:{host_id}", tid, "confirms", turn_index=turn_index)

        self.version += 1
        return self.coordination_metrics()

    def detect_graph_conflicts(self) -> list[dict[str, Any]]:
        """Return explicit unresolved conflict/challenge edges in the graph."""
        resolved_pairs = {
            (e.src, e.dst) for e in self.edges if e.relation == "resolves"
        } | {(e.dst, e.src) for e in self.edges if e.relation == "resolves"}
        open_conflicts: list[dict[str, Any]] = []
        for e in self.edges:
            if e.relation in {"conflicts_with", "challenges"} and (e.src, e.dst) not in resolved_pairs:
                open_conflicts.append(
                    {
                        "src": e.src,
                        "dst": e.dst,
                        "relation": e.relation,
                        "turn_index": e.turn_index,
                        "note": e.note,
                    }
                )
        return open_conflicts

    def sync_view_for_actor(
        self,
        actor_id: str,
        *,
        allowed_peers: list[str] | None = None,
    ) -> dict[str, Any]:
        """Build a synchronized, permission- and topology-scoped view for a target agent."""
        peer_set = set(allowed_peers) if allowed_peers is not None else None
        visible_nodes: list[dict[str, Any]] = []
        for node in self.nodes.values():
            if node.node_type == "opinion" and peer_set is not None:
                if node.owner_id != actor_id and node.owner_id not in peer_set:
                    continue
            visible_nodes.append(
                {
                    "node_id": node.node_id,
                    "node_type": node.node_type,
                    "label": node.label,
                    "status": node.status,
                    "turn_index": node.turn_index,
                }
            )
        return {
            "actor_id": actor_id,
            "graph_version": self.version,
            "visible_node_count": len(visible_nodes),
            "nodes": visible_nodes[-30:],
            "open_conflicts": self.detect_graph_conflicts(),
        }

    def coordination_metrics(self) -> dict[str, Any]:
        """Compute quantitative multi-agent coordination stability & completion metrics."""
        by_type: dict[str, int] = {}
        for n in self.nodes.values():
            by_type[n.node_type] = by_type.get(n.node_type, 0) + 1

        opinions = [n for n in self.nodes.values() if n.node_type == "opinion"]
        cited_opinions = {e.src for e in self.edges if e.relation == "cites"}
        evidence_support_ratio = (
            round(sum(1 for op in opinions if op.node_id in cited_opinions) / len(opinions), 4)
            if opinions
            else 1.0
        )

        questions = [n for n in self.nodes.values() if n.node_type == "question"]
        resolved_q = sum(1 for q in questions if q.status == "resolved")
        question_resolution_ratio = round(resolved_q / len(questions), 4) if questions else 1.0

        conflict_edges = [e for e in self.edges if e.relation in {"conflicts_with", "challenges"}]
        open_conflicts = self.detect_graph_conflicts()
        conflict_resolution_ratio = (
            round(1.0 - len(open_conflicts) / len(conflict_edges), 4) if conflict_edges else 1.0
        )

        return {
            "version": self.version,
            "node_count": len(self.nodes),
            "edge_count": len(self.edges),
            "nodes_by_type": by_type,
            "evidence_support_ratio": evidence_support_ratio,
            "question_resolution_ratio": question_resolution_ratio,
            "conflict_resolution_ratio": conflict_resolution_ratio,
            "open_conflicts_count": len(open_conflicts),
        }
