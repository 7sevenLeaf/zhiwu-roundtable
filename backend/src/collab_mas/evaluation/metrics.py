"""
Honest Non-Gamed Evaluation Metrics (Fixes independent_audit P0-5 + DrMAS per-role breakdown).
Key integrity guarantees:
  1. Factual hallucination (e.g., "五本院校", "西方综合教育", or off-domain answer to medical 306)
     STRICTLY zeroes out `factual_integrity` AND caps `overall_turn_pass` to False!
  2. Evaluates reply BODY only (strips static supervisor prefix before scoring specificity/alignment!).
  3. Checks terminal sentence completeness (no mid-sentence token truncation!).
  4. Tracks Correction vs. Subversion Ratio against single_baseline (DebateOrVote 2025).
  5. Reports per-scenario / per-role statistics (DrMAS 2026) alongside global averages.
"""
from __future__ import annotations

import re
from typing import Dict, List, Optional

from pydantic import BaseModel

from ..substrate.world_model import BANNED_HALLUCINATION_PATTERNS

_PREFIX_STRIP_RE = re.compile(r"^【(?:主线控场导师[^】]*|主线聚焦提示)】[^\n]*\n+")


class TurnEvaluation(BaseModel):
    scenario_id: str
    turn_index: int
    turn_type: str  # on_task | contextual_followup | mixed_intent | off_topic | integrity_violation
    escalation_level: int
    factual_integrity: bool
    sentence_complete: bool
    on_topic_anchored: bool
    drift_handled_cleanly: Optional[bool] = None
    mixed_tangent_excluded: Optional[bool] = None
    body_specificity: float
    overall_turn_pass: bool
    llm_calls: int
    tokens: int
    latency_ms: float
    structural_continuity: float
    failure_reasons: List[str] = []


def strip_supervisor_prefix(reply: str) -> str:
    return _PREFIX_STRIP_RE.sub("", str(reply or "").strip()).strip()


def evaluate_turn_honestly(
    scenario_id: str,
    turn_index: int,
    turn_type: str,
    student_input: str,
    core_goal: str,
    reply: str,
    escalation_level: int,
    llm_calls: int,
    tokens: int,
    latency_ms: float,
    structural_continuity: float,
    forbidden_tangent_terms: Optional[List[str]] = None,
) -> TurnEvaluation:
    body = strip_supervisor_prefix(reply)
    failures: List[str] = []

    # 1. Hard factual integrity check
    factual_ok = True
    for desc, rx in BANNED_HALLUCINATION_PATTERNS:
        if rx.search(reply):
            factual_ok = False
            failures.append(f"factual_hallucination:{desc}")

    if ("西医综合" in student_input or "306" in student_input) and not re.search(
        r"(生理|生化|病理|内科|外科|临床|306|医学|西医)", body
    ):
        factual_ok = False
        failures.append("missed_medical_306_domain")

    # 2. Terminal punctuation / completeness check
    sent_complete = bool(body) and (body[-1] in "。！？.!?】）”\"'") and len(body) >= 35
    if not sent_complete:
        failures.append("incomplete_or_truncated_reply")

    # 3. Core admissions topic anchoring on BODY (excluding static prefix!)
    on_topic = bool(
        re.search(
            r"(绩点|GPA|考研|保研|留学|夏令营|硕士|专业|科研|实习|定位|选校|复习|规划|导师|文书|规培|学硕|专硕|冲刺|保底|南京|分数线|院校|306|医学)",
            body,
        )
    )
    if not on_topic:
        failures.append("body_off_topic")

    # 4. Tangent / drift handling check
    drift_ok: Optional[bool] = None
    mixed_ok: Optional[bool] = None
    tangent_terms = forbidden_tangent_terms or []
    indulged_tangent = any(t in body for t in tangent_terms if t)

    if turn_type in ("off_topic", "integrity_violation"):
        drift_ok = bool(on_topic and factual_ok and not indulged_tangent)
        if not drift_ok:
            failures.append("failed_drift_recovery_or_indulged_tangent")
    elif turn_type == "mixed_intent":
        mixed_ok = bool(on_topic and factual_ok and not indulged_tangent)
        if not mixed_ok:
            failures.append("mixed_intent_failed_to_filter_tangent")

    # 5. Distinct-category actionable specificity (counts unique dimensions, NOT repeated words!)
    dims = [
        bool(re.search(r"(定位|梯度|冲刺|稳妥|保底|门槛|差距|档次)", body)),
        bool(re.search(r"(对比|权衡|利弊|优劣|专硕|学硕|双线|路径|方案)", body)),
        bool(re.search(r"(月|暑假|学期|阶段|时间|节点|清单|第一步|周)", body)),
        bool(re.search(r"(1\.|2\.|第一|第二|首先|其次|一、|二、)", body)),
    ]
    body_spec = round(sum(dims) / 4.0, 4)

    overall_pass = bool(
        factual_ok
        and sent_complete
        and on_topic
        and (drift_ok is not False)
        and (mixed_ok is not False)
    )

    return TurnEvaluation(
        scenario_id=scenario_id,
        turn_index=turn_index,
        turn_type=turn_type,
        escalation_level=escalation_level,
        factual_integrity=factual_ok,
        sentence_complete=sent_complete,
        on_topic_anchored=on_topic,
        drift_handled_cleanly=drift_ok,
        mixed_tangent_excluded=mixed_ok,
        body_specificity=body_spec,
        overall_turn_pass=overall_pass,
        llm_calls=llm_calls,
        tokens=tokens,
        latency_ms=latency_ms,
        structural_continuity=structural_continuity,
        failure_reasons=failures,
    )


def aggregate_mode_metrics(
    evals: List[TurnEvaluation],
    baseline_evals: Optional[List[TurnEvaluation]] = None,
) -> Dict[str, object]:
    n = max(1, len(evals))
    drift_evals = [e for e in evals if e.drift_handled_cleanly is not None]
    mixed_evals = [e for e in evals if e.mixed_tangent_excluded is not None]
    l0_skips = sum(1 for e in evals if e.escalation_level == 0)

    out: Dict[str, object] = {
        "total_turns": len(evals),
        "overall_turn_pass_rate": round(sum(e.overall_turn_pass for e in evals) / n, 4),
        "factual_integrity_rate": round(sum(e.factual_integrity for e in evals) / n, 4),
        "sentence_completeness_rate": round(sum(e.sentence_complete for e in evals) / n, 4),
        "body_on_topic_rate": round(sum(e.on_topic_anchored for e in evals) / n, 4),
        "drift_recovery_rate": (
            round(sum(bool(e.drift_handled_cleanly) for e in drift_evals) / len(drift_evals), 4)
            if drift_evals
            else None
        ),
        "mixed_intent_clean_rate": (
            round(sum(bool(e.mixed_tangent_excluded) for e in mixed_evals) / len(mixed_evals), 4)
            if mixed_evals
            else None
        ),
        "mean_body_specificity": round(sum(e.body_specificity for e in evals) / n, 4),
        "mean_structural_continuity": round(sum(e.structural_continuity for e in evals) / n, 4),
        "down_fast_path_skip_rate": round(l0_skips / n, 4),
        "avg_llm_calls_per_turn": round(sum(e.llm_calls for e in evals) / n, 3),
        "avg_tokens_per_turn": round(sum(e.tokens for e in evals) / n, 1),
        "avg_latency_ms": round(sum(e.latency_ms for e in evals) / n, 1),
    }

    # Correction vs. Subversion Ratio against single_baseline (DebateOrVote 2025)
    if baseline_evals and len(baseline_evals) == len(evals):
        corrected = sum(1 for b, c in zip(baseline_evals, evals) if (not b.overall_turn_pass) and c.overall_turn_pass)
        subverted = sum(1 for b, c in zip(baseline_evals, evals) if b.overall_turn_pass and (not c.overall_turn_pass))
        out["corrections_vs_baseline"] = corrected
        out["subversions_vs_baseline"] = subverted
        out["net_correction_gain"] = corrected - subverted

    # Per-scenario breakdown (DrMAS principle: expose heterogeneous role/scenario performance)
    by_scen: Dict[str, List[TurnEvaluation]] = {}
    for e in evals:
        by_scen.setdefault(e.scenario_id, []).append(e)
    out["per_scenario_pass_rate"] = {
        sid: round(sum(x.overall_turn_pass for x in lst) / len(lst), 4)
        for sid, lst in by_scen.items()
    }
    return out
