"""Research Point 11: Multi-Agent Communication Topology Optimization & Selective Information Sharing.

Inspired by AgentPrune (ICLR 2025), G-Designer (ICML 2025) & AMAS (EMNLP 2025):
  - Abstracts Butler/Host, Interviewee/Student, and Specialist Mentors as graph nodes and
    information flows as weighted directed edges `CommEdge(src, dst, weight, info_type, ...)`.
  - Dynamically selects the task-optimal topology among 4 modes:
      1. `centralized_star`: Host <-> each actor (low cost, ideal for clarification or simple turns)
      2. `sparse_chain`: sequential relay Host -> Lead -> Reviewer (high efficiency, low redundancy)
      3. `grouped_cluster`: topic-clustered sub-groups (isolates noisy cross-domain chatter)
      4. `fully_connected`: full cross-mentor peer mesh (activated when high-severity conflict
         or complex multi-intent synthesis requires multi-perspective debate)
  - Prunes low-gain, redundant, or ACL-prohibited edges and builds customized
    `selective_share_views` per recipient actor to reduce context token waste without losing quality.
"""
from __future__ import annotations

from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field

from .security_guard import RoleAccessController

TopologyMode = Literal[
    "centralized_star",
    "sparse_chain",
    "grouped_cluster",
    "fully_connected",
]


class CommEdge(BaseModel):
    model_config = ConfigDict(extra="forbid")

    src: str
    dst: str
    info_type: Literal["student_context", "host_directive", "peer_summary", "conflict_brief", "evidence_slice"]
    task_relevance: float = Field(ge=0.0, le=1.0)
    expected_gain: float = Field(ge=0.0, le=1.0)
    token_cost_ratio: float = Field(ge=0.0, le=1.0)
    weight: float = Field(ge=0.0, le=1.0)
    permission_allowed: bool = True
    pruned: bool = False
    reason: str = ""


class TopologySnapshot(BaseModel):
    model_config = ConfigDict(extra="forbid")

    round_index: int = 1
    topology_mode: TopologyMode
    nodes: list[str] = Field(default_factory=list)
    active_edges: list[CommEdge] = Field(default_factory=list)
    pruned_edges: list[CommEdge] = Field(default_factory=list)
    full_mesh_edge_count: int = 0
    estimated_token_savings_ratio: float = Field(default=0.0, ge=0.0, le=1.0)
    selection_rationale: str = ""
    selective_share_views: dict[str, list[str]] = Field(default_factory=dict)


class CommunicationTopologyOptimizer:
    """Dynamically builds, scores, and prunes multi-agent directed communication graphs."""

    def __init__(
        self,
        *,
        acl: RoleAccessController | None = None,
        prune_threshold: float = 0.36,
    ) -> None:
        self.acl = acl or RoleAccessController()
        self.prune_threshold = float(prune_threshold)

    def optimize(
        self,
        *,
        host_id: str = "academic_steward_host",
        student_id: str = "student",
        mentors: list[dict[str, Any]],
        topic: str = "",
        round_index: int = 1,
        open_conflicts_count: int = 0,
        query_complexity: float = 0.5,
        token_budget_pressure: float = 0.2,
    ) -> TopologySnapshot:
        mentor_ids = [str(m.get("role_id") or m.get("id") or f"m{i}") for i, m in enumerate(mentors)]
        nodes = [host_id, student_id, *mentor_ids]
        n_m = len(mentor_ids)

        # 1. Select optimal topology regime based on conflicts, complexity, panel size & budget pressure
        mode: TopologyMode
        if open_conflicts_count > 0 and n_m >= 2 and token_budget_pressure < 0.75:
            mode = "fully_connected"
            rationale = f"检测到 {open_conflicts_count} 项未解冲突且预算允许，切换为全连接辩论拓扑以便交叉核对。"
        elif token_budget_pressure >= 0.65 or n_m <= 1:
            mode = "centralized_star"
            rationale = f"上下文/预算压力较高（{token_budget_pressure:.2f}）或单导师，采用中心化星型拓扑压低冗余通信。"
        elif query_complexity >= 0.68 and n_m >= 3:
            mode = "grouped_cluster"
            rationale = f"复合议题复杂度较高（{query_complexity:.2f}）且入座 {n_m} 位导师，采用专长分组拓扑避免无关信息干扰。"
        else:
            mode = "sparse_chain"
            rationale = "常规多导师接力讨论，采用稀疏链式拓扑（前序精选观点向后序按需传递）平衡信息增益与上下文成本。"

        # Pre-compute expertise relevance per mentor for the active topic
        rel_map: dict[str, float] = {}
        for m in mentors:
            mid = str(m.get("role_id") or m.get("id") or "")
            radar = m.get("radar_scores") if isinstance(m.get("radar_scores"), dict) else {}
            rel_map[mid] = round(float(radar.get(topic, 70)) / 100.0, 4) if radar else 0.75

        all_candidate_edges: list[CommEdge] = []

        # Core student <-> host & host -> mentor edges (always evaluated)
        all_candidate_edges.append(
            self._make_edge(student_id, host_id, "student_context", 1.0, 0.95, 0.15, "学生诉求与约束上报管家")
        )
        for mid in mentor_ids:
            rel = rel_map.get(mid, 0.75)
            all_candidate_edges.append(
                self._make_edge(host_id, mid, "host_directive", rel, 0.85, 0.18, "管家定向下发议题指令与裁剪档案")
            )
            all_candidate_edges.append(
                self._make_edge(mid, host_id, "peer_summary", rel, 0.88, 0.18, "导师向管家汇报核心结论与引文")
            )

        # Inter-mentor candidate edges depending on mode
        for i, src in enumerate(mentor_ids):
            for j, dst in enumerate(mentor_ids):
                if i == j:
                    continue
                rel_pair = round(0.5 * (rel_map.get(src, 0.7) + rel_map.get(dst, 0.7)), 4)
                if mode == "fully_connected":
                    gain = 0.82 if open_conflicts_count > 0 else 0.65
                    cost = 0.30
                    reason = "全连接冲突交叉审校边"
                elif mode == "sparse_chain":
                    # Only pass forward from speaker i -> speaker i+1 (or lead -> all)
                    if j == i + 1:
                        gain = 0.78
                        cost = 0.18
                        reason = "稀疏链式前序接力去重边"
                    else:
                        gain = 0.22
                        cost = 0.45
                        reason = "非相邻导师冗余边（剪枝降本）"
                elif mode == "grouped_cluster":
                    same_cluster = abs(rel_map.get(src, 0.7) - rel_map.get(dst, 0.7)) <= 0.22
                    gain = 0.76 if same_cluster else 0.20
                    cost = 0.22 if same_cluster else 0.48
                    reason = "同专长分组协同边" if same_cluster else "跨组低相关冗余边（剪枝隔离）"
                else:  # centralized_star
                    gain = 0.18
                    cost = 0.50
                    reason = "中心化模式下由管家汇总，剪枝点对点直连"

                edge = self._make_edge(src, dst, "peer_summary", rel_pair, gain, cost, reason)
                # Enforce RBAC: private notes never cross mentors directly
                allowed, _ = self.acl.authorize_or_record(dst, src, mode="read", scope="memory")
                # Peer public summaries are allowed by host mediation, private notes are blocked
                edge.permission_allowed = allowed or edge.info_type == "peer_summary"
                all_candidate_edges.append(edge)

        active_edges: list[CommEdge] = []
        pruned_edges: list[CommEdge] = []
        for edge in all_candidate_edges:
            if not edge.permission_allowed or edge.weight < self.prune_threshold:
                edge.pruned = True
                pruned_edges.append(edge)
            else:
                edge.pruned = False
                active_edges.append(edge)

        # Build per-actor selective share map: dst -> list of allowed upstream peer src IDs
        selective_views: dict[str, list[str]] = {mid: [] for mid in mentor_ids}
        for edge in active_edges:
            if edge.dst in selective_views and edge.src in mentor_ids:
                selective_views[edge.dst].append(edge.src)

        full_mesh_cnt = max(1, len(nodes) * (len(nodes) - 1))
        pruned_ratio = round(max(0.0, min(0.95, 1.0 - len(active_edges) / full_mesh_cnt)), 4)

        return TopologySnapshot(
            round_index=round_index,
            topology_mode=mode,
            nodes=nodes,
            active_edges=active_edges,
            pruned_edges=pruned_edges,
            full_mesh_edge_count=full_mesh_cnt,
            estimated_token_savings_ratio=pruned_ratio,
            selection_rationale=rationale,
            selective_share_views=selective_views,
        )

    @staticmethod
    def _make_edge(
        src: str,
        dst: str,
        info_type: Any,
        relevance: float,
        gain: float,
        cost: float,
        reason: str,
    ) -> CommEdge:
        weight = round(max(0.0, min(1.0, 0.30 * relevance + 0.50 * gain - 0.35 * cost)), 4)
        return CommEdge(
            src=src,
            dst=dst,
            info_type=info_type,
            task_relevance=round(relevance, 4),
            expected_gain=round(gain, 4),
            token_cost_ratio=round(cost, 4),
            weight=weight,
            reason=reason,
        )
