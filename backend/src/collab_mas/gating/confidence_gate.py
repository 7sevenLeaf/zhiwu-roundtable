"""
ConfidenceGate & Wilson Lower-Bound Threshold Calibrator (DOWN, arXiv:2504.05047, 2025).
Implements:
  - Adaptive debate gating: skip multi-agent debate when c_1 > theta AND no factual/risk flags.
  - Statistically grounded Val-only threshold selection using one-sided 95% Wilson lower bound
    (DOWN Section 3.2 Eq. 2-3).
"""
from __future__ import annotations

import math
from typing import Dict, List, Sequence, Tuple

from pydantic import BaseModel


class GateDecision(BaseModel):
    skip_debate: bool
    confidence: float
    threshold: float
    reason: str


class ConfidenceGate:
    def __init__(self, threshold: float = 0.78):
        self.threshold = float(threshold)

    def evaluate(
        self,
        confidence: float,
        invariant_violations: Sequence[str] = (),
        high_risk_query: bool = False,
        force_escalate: bool = False,
    ) -> GateDecision:
        if force_escalate:
            return GateDecision(
                skip_debate=False,
                confidence=confidence,
                threshold=self.threshold,
                reason="forced_escalation_mode",
            )
        if invariant_violations:
            return GateDecision(
                skip_debate=False,
                confidence=confidence,
                threshold=self.threshold,
                reason=f"factual_invariant_violation:{invariant_violations[0]}",
            )
        if high_risk_query:
            return GateDecision(
                skip_debate=False,
                confidence=confidence,
                threshold=self.threshold,
                reason="high_risk_decision_requires_peer_check",
            )
        if confidence > self.threshold:
            return GateDecision(
                skip_debate=True,
                confidence=confidence,
                threshold=self.threshold,
                reason="high_confidence_fast_path",
            )
        return GateDecision(
            skip_debate=False,
            confidence=confidence,
            threshold=self.threshold,
            reason="low_confidence_escalate_to_collaboration",
        )


def wilson_lower_bound(k: int, n: int, z: float = 1.645) -> float:
    """DOWN (2025) Eq. 2: One-sided 95% Wilson lower bound for accuracy k/n."""
    if n <= 0:
        return 0.0
    z2 = z * z
    denom = 2.0 * (n + z2)
    rad = math.sqrt(max(0.0, z2 + 4.0 * k * (1.0 - k / n)))
    return (2.0 * k + z2 - z * rad) / denom


def calibrate_wilson_threshold(
    confidences: Sequence[float],
    single_correct: Sequence[bool],
    collab_correct: Sequence[bool],
    candidates: Sequence[float] = (0.55, 0.60, 0.65, 0.70, 0.75, 0.80, 0.85, 0.90),
    s_min: float = 0.15,
    z: float = 1.645,
) -> Dict[str, float]:
    """
    Calibrates optimal DOWN threshold theta* strictly on a held-out Validation set
    following DOWN (2025) Section 3.2 Eq. (2)-(3).
    """
    n = len(confidences)
    assert n > 0 and n == len(single_correct) == len(collab_correct)

    records: List[Tuple[float, float, float, int]] = []
    for th in candidates:
        k_correct = 0
        m_skipped = 0
        for c, sc, cc in zip(confidences, single_correct, collab_correct):
            if c > th:
                m_skipped += 1
                k_correct += int(bool(sc))
            else:
                k_correct += int(bool(cc))
        records.append((float(th), k_correct / n, m_skipped / n, k_correct))

    k_max = max(r[3] for r in records)
    a_min = min(r[1] for r in records)
    a_max = max(r[1] for r in records)
    s_min_obs = min(r[2] for r in records)
    s_max_obs = max(r[2] for r in records)
    a_wilson = wilson_lower_bound(k_max, n, z=z)

    eps = 1e-6
    best_th = records[0][0]
    best_util = -1e9
    best_acc = 0.0
    best_skip = 0.0

    for th, a_th, s_th, _ in records:
        a_norm = (a_th - a_min) / (a_max - a_min + eps)
        s_norm = (s_th - s_min_obs) / (s_max_obs - s_min_obs + eps)
        penalty = (
            max(0.0, a_wilson - a_th)
            + max(0.0, s_min - s_th)
            + max(0.0, s_th - (1.0 - s_min))
        )
        util = 0.5 * a_norm + 0.5 * s_norm - 2.0 * penalty
        if util > best_util:
            best_util = util
            best_th = th
            best_acc = a_th
            best_skip = s_th

    return {
        "optimal_threshold": round(best_th, 4),
        "val_accuracy": round(best_acc, 4),
        "val_skip_rate": round(best_skip, 4),
        "wilson_lower_bound": round(a_wilson, 4),
        "utility_score": round(best_util, 4),
    }
