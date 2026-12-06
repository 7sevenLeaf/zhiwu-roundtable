"""
ConsensusDetector (Debate or Vote, NeurIPS 2025 & MACA, 2025 Eq. 1-2).
Implements Vote-First agreement checking across parallel independent proposals:
  - Uses normalized semantic embedding cosine agreement + key-recommendation overlap
    (DebateOrVote Section 4 generalized open-ended consensus).
  - Returns high-confidence consensus anchor when d_M(x) >= consensus_threshold so
    unnecessary multi-round debate is avoided.
"""
from __future__ import annotations

import re
from typing import Callable, List, Optional, Sequence

import numpy as np
from pydantic import BaseModel


class ConsensusResult(BaseModel):
    agreement_score: float
    reached_consensus: bool
    majority_indices: List[int]
    dissenting_indices: List[int]
    anchor_index: int
    method: str


class ConsensusDetector:
    def __init__(
        self,
        consensus_threshold: float = 0.84,
        embed_fn: Optional[Callable[[List[str]], np.ndarray]] = None,
    ):
        self.consensus_threshold = float(consensus_threshold)
        self.embed_fn = embed_fn

    @staticmethod
    def _lexical_jaccard(a: str, b: str) -> float:
        tok_a = set(re.findall(r"[\u4e00-\u9fff]{2}|[A-Za-z0-9]{2,}", a.lower()))
        tok_b = set(re.findall(r"[\u4e00-\u9fff]{2}|[A-Za-z0-9]{2,}", b.lower()))
        if not tok_a or not tok_b:
            return 0.0
        return len(tok_a & tok_b) / max(1, len(tok_a | tok_b))

    def evaluate(
        self,
        responses: Sequence[str],
        confidences: Optional[Sequence[float]] = None,
    ) -> ConsensusResult:
        m = len(responses)
        if m <= 1:
            return ConsensusResult(
                agreement_score=0.0,
                reached_consensus=False,
                majority_indices=[0] if m == 1 else [],
                dissenting_indices=[],
                anchor_index=0,
                method="single",
            )

        confs = list(confidences) if confidences is not None else [0.75] * m

        if self.embed_fn is not None:
            embs = self.embed_fn(list(responses))
            norms = np.linalg.norm(embs, axis=1, keepdims=True).clip(min=1e-9)
            embs = embs / norms
            sim_mat = embs @ embs.T
            method = "embedding_cosine"
        else:
            sim_mat = np.eye(m, dtype=np.float32)
            for i in range(m):
                for j in range(i + 1, m):
                    s = self._lexical_jaccard(responses[i], responses[j])
                    sim_mat[i, j] = sim_mat[j, i] = s
            method = "lexical_jaccard"

        # Compute confidence-weighted centrality for each candidate (asymmetric truth-bias)
        centrality = []
        for i in range(m):
            peer_sims = [float(sim_mat[i, j]) * confs[j] for j in range(m) if j != i]
            peer_w = sum(confs[j] for j in range(m) if j != i)
            centrality.append((sum(peer_sims) / max(1e-9, peer_w), confs[i], i))

        centrality.sort(reverse=True)
        anchor_idx = centrality[0][2]

        # Agreement ratio against confidence-weighted anchor (MACA Eq. 2 generalized)
        agree_cut = self.consensus_threshold if method == "embedding_cosine" else 0.45
        maj_idxs = [i for i in range(m) if float(sim_mat[anchor_idx, i]) >= agree_cut]
        dis_idxs = [i for i in range(m) if i not in maj_idxs]

        off_diag = [float(sim_mat[i, j]) for i in range(m) for j in range(i + 1, m)]
        mean_pair_sim = float(sum(off_diag) / max(1, len(off_diag)))
        maj_frac = len(maj_idxs) / m

        # Combine semantic alignment & majority fraction
        agreement_score = round(0.6 * mean_pair_sim + 0.4 * maj_frac, 4)
        reached = bool(maj_frac >= 0.66 and mean_pair_sim >= agree_cut)

        return ConsensusResult(
            agreement_score=agreement_score,
            reached_consensus=reached,
            majority_indices=maj_idxs,
            dissenting_indices=dis_idxs,
            anchor_index=anchor_idx,
            method=method,
        )
