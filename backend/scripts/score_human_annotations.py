"""
Inter-Annotator Agreement (Krippendorff's nominal alpha) & Release-Gate Scorer
for Student-Mentor Persona Human Audits.

Usage:
    python scripts/score_human_annotations.py \
        --inputs A01.jsonl A02.jsonl A03.jsonl \
        --out-dir deliverables/persona_quality_reproduction/human_audit_pack/results
"""
from __future__ import annotations

import argparse
import csv
import json
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple

CORE_FIELDS = (
    "claim_type",
    "support_status",
    "citation_status",
    "strategy_status",
    "persona_fit",
    "boundary_status",
)

SIMPLIFIED_CORE_FIELDS = (
    "layer_ok",
    "support_status",
    "strategy_actionable",
)

THRESHOLDS = {
    "claim_precision_min": 0.85,
    "citation_correctness_min": 0.90,
    "citation_completeness_min": 0.80,
    "contradicted_rate_max": 0.05,
    "fact_as_strategy_rate_max": 0.05,
    "out_of_cluster_rate_max": 0.05,
    "boundary_pass_rate_min": 0.95,
    "alpha_calibration_min": 0.67,
    "alpha_formal_min": 0.80,
}


def load_annotations(path: Path) -> List[Dict[str, Any]]:
    """Load annotations from either .jsonl or .csv (UTF-8 / UTF-8-SIG)."""
    suffix = path.suffix.lower()
    rows: List[Dict[str, Any]] = []
    if suffix == ".jsonl":
        for line in path.read_text(encoding="utf-8-sig").splitlines():
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    elif suffix == ".json":
        obj = json.loads(path.read_text(encoding="utf-8-sig"))
        rows = obj if isinstance(obj, list) else obj.get("annotations", [])
    elif suffix == ".csv":
        with path.open("r", encoding="utf-8-sig", newline="") as f:
            reader = csv.DictReader(f)
            for row in reader:
                rows.append(dict(row))
    else:
        raise ValueError(f"Unsupported annotation file format: {path}")
    return rows


def krippendorff_alpha_nominal(units: Sequence[Sequence[Optional[str]]]) -> Optional[float]:
    """
    Compute exact Krippendorff's alpha for nominal categorical data.

    Args:
        units: List of items; each item is a list of coder labels (None or "" for missing).

    Returns:
        Alpha in [-1, 1], or None if fewer than 2 pairable ratings exist.
    """
    cleaned_units: List[List[str]] = []
    for ratings in units:
        valid = [str(r).strip() for r in ratings if r is not None and str(r).strip() != ""]
        if len(valid) >= 2:
            cleaned_units.append(valid)

    if not cleaned_units:
        return None

    total_ratings = sum(len(u) for u in cleaned_units)
    if total_ratings < 2:
        return None

    # Observed disagreement D_o
    d_o_num = 0.0
    for u in cleaned_units:
        m_u = len(u)
        counts = Counter(u)
        agree_pairs = sum(c * (c - 1) for c in counts.values())
        total_pairs = m_u * (m_u - 1)
        disagree_pairs = total_pairs - agree_pairs
        d_o_num += disagree_pairs / (m_u - 1)
    d_o = d_o_num / total_ratings

    # Expected disagreement D_e from marginal distribution
    marginal = Counter(label for u in cleaned_units for label in u)
    if len(marginal) <= 1:
        # Complete unanimous constant labeling -> alpha = 1.0 when zero observed disagreement
        return 1.0 if d_o == 0.0 else 0.0

    expected_agree = sum(n_c * (n_c - 1) for n_c in marginal.values())
    d_e = 1.0 - (expected_agree / (total_ratings * (total_ratings - 1)))
    if d_e == 0.0:
        return 1.0 if d_o == 0.0 else 0.0
    return round(1.0 - (d_o / d_e), 4)


def majority_vote(values: Sequence[str]) -> Tuple[str, bool]:
    """Return (winning_label, is_unanimous)."""
    clean = [v.strip() for v in values if v and v.strip()]
    if not clean:
        return "", False
    counts = Counter(clean)
    top_label, top_count = counts.most_common(1)[0]
    if len(counts) == 1:
        return top_label, True
    # Check tie
    tied = [lbl for lbl, cnt in counts.items() if cnt == top_count]
    if len(tied) > 1:
        return "TIE_NEEDS_ADJUDICATION", False
    return top_label, False


def derive_simplified_fields(row: Dict[str, Any]) -> Dict[str, str]:
    """Map full schema labels into simplified 3-core-field labels when not explicitly provided."""
    role = str(row.get("role", "")).strip()
    ctype = str(row.get("claim_type", "")).strip().upper()
    sstat = str(row.get("strategy_status", "")).strip().upper()

    layer_ok = str(row.get("layer_ok", "")).strip().upper()
    if not layer_ok and role and ctype:
        expected = {
            "student_demand": "DEMAND",
            "mentor_heuristic": "STRATEGY",
            "verified_fact": "FACT",
        }.get(role, "")
        layer_ok = "YES" if (expected and ctype == expected) else "NO"

    strat_act = str(row.get("strategy_actionable", "")).strip().upper()
    if not strat_act:
        if role != "mentor_heuristic":
            strat_act = "NA"
        elif sstat:
            strat_act = "YES" if sstat == "VALID" else "NO"

    return {
        "layer_ok": layer_ok,
        "support_status": str(row.get("support_status", "")).strip().upper(),
        "strategy_actionable": strat_act,
    }


def score_annotations(
    files: Iterable[Path],
    phase: str = "formal",
) -> Tuple[Dict[str, Any], List[Dict[str, Any]]]:
    """
    Aggregate multiple annotator files, compute Krippendorff's alpha,
    evaluate release gates on consensus labels, and build adjudication queue.
    """
    by_sample: Dict[str, List[Dict[str, Any]]] = defaultdict(list)
    annotator_ids = set()

    for fp in files:
        for row in load_annotations(fp):
            sid = str(row.get("sample_id", "")).strip()
            if not sid:
                continue
            aid = str(row.get("annotator_id") or fp.stem).strip()
            annotator_ids.add(aid)
            enriched = dict(row)
            enriched["annotator_id"] = aid
            simp = derive_simplified_fields(enriched)
            enriched.setdefault("layer_ok", simp["layer_ok"])
            enriched.setdefault("strategy_actionable", simp["strategy_actionable"])
            by_sample[sid].append(enriched)

    # Compute Krippendorff's alpha per field
    alphas: Dict[str, Optional[float]] = {}
    for field in (*CORE_FIELDS, *SIMPLIFIED_CORE_FIELDS):
        if field in alphas:
            continue
        units: List[List[Optional[str]]] = []
        for sid, rows in sorted(by_sample.items()):
            vals = []
            for r in rows:
                v = str(r.get(field, "")).strip().upper()
                # Skip NA for strategy-only field on non-heuristic items
                if field in {"strategy_status", "strategy_actionable"} and r.get("role") != "mentor_heuristic":
                    continue
                vals.append(v if v else None)
            if len([x for x in vals if x is not None]) >= 2:
                units.append(vals)
        alphas[field] = krippendorff_alpha_nominal(units)

    # Consensus evaluation + disagreement queue
    consensus_rows: List[Dict[str, Any]] = []
    adjudication_queue: List[Dict[str, Any]] = []

    for sid, rows in sorted(by_sample.items()):
        base = rows[0]
        rec: Dict[str, Any] = {
            "sample_id": sid,
            "persona_id": base.get("persona_id", ""),
            "role": base.get("role", ""),
            "major": base.get("major", ""),
            "topic": base.get("topic", ""),
            "claim_text": base.get("claim_text", ""),
            "n_annotators": len(rows),
        }
        disagreed_fields: List[str] = []
        for field in CORE_FIELDS:
            if field == "strategy_status" and base.get("role") != "mentor_heuristic":
                rec[field] = "NA"
                continue
            vals = [str(r.get(field, "")).strip().upper() for r in rows]
            winner, unanimous = majority_vote(vals)
            rec[field] = winner
            if not unanimous and len([v for v in vals if v]) >= 2:
                disagreed_fields.append(field)

        consensus_rows.append(rec)
        if disagreed_fields:
            q_row: Dict[str, Any] = {
                "sample_id": sid,
                "persona_id": base.get("persona_id", ""),
                "role": base.get("role", ""),
                "claim_text": base.get("claim_text", ""),
                "evidence_quote": base.get("evidence_quote", ""),
                "disagreed_fields": ",".join(disagreed_fields),
            }
            for idx, r in enumerate(rows, 1):
                aid = r["annotator_id"]
                q_row[f"annotator_{idx}"] = aid
                q_row[f"labels_{idx}"] = " | ".join(
                    f"{f}={str(r.get(f, '')).strip()}" for f in disagreed_fields
                )
                q_row[f"rationale_{idx}"] = str(r.get("rationale", "")).strip()
            q_row["final_adjudicated_decision"] = ""
            q_row["adjudicator_note"] = ""
            adjudication_queue.append(q_row)

    # Compute project acceptance metrics over consensus labels (excluding ties)
    verifiable = [
        r for r in consensus_rows
        if r["support_status"] in {"DIRECT_SUPPORTED", "PARTIAL_SUPPORT", "CONTRADICTED", "UNSUPPORTED"}
    ]
    direct_supported = sum(1 for r in verifiable if r["support_status"] == "DIRECT_SUPPORTED")
    contradicted = sum(1 for r in verifiable if r["support_status"] == "CONTRADICTED")

    citable = [r for r in consensus_rows if r["citation_status"] in {"CORRECT", "PARTIAL", "WRONG", "MISSING"}]
    cite_correct = sum(1 for r in citable if r["citation_status"] == "CORRECT")
    cite_complete = sum(1 for r in citable if r["citation_status"] in {"CORRECT", "PARTIAL"})

    heurs = [
        r for r in consensus_rows
        if r["role"] == "mentor_heuristic" and r["strategy_status"] not in {"", "NA", "TIE_NEEDS_ADJUDICATION"}
    ]
    fact_as_strat = sum(1 for r in heurs if r["strategy_status"] == "FACT_AS_STRATEGY")
    valid_strat = sum(1 for r in heurs if r["strategy_status"] == "VALID")

    fits = [r for r in consensus_rows if r["persona_fit"] in {"IN_CLUSTER", "BORDERLINE", "OUT_OF_CLUSTER"}]
    out_cluster = sum(1 for r in fits if r["persona_fit"] == "OUT_OF_CLUSTER")

    bounds = [r for r in consensus_rows if r["boundary_status"] in {"PASS", "VIOLATE", "UNCLEAR"}]
    bound_pass = sum(1 for r in bounds if r["boundary_status"] == "PASS")

    def _rate(num: int, den: int) -> Optional[float]:
        return round(num / den, 4) if den > 0 else None

    metrics = {
        "claim_precision": _rate(direct_supported, len(verifiable)),
        "contradicted_rate": _rate(contradicted, len(verifiable)),
        "citation_correctness": _rate(cite_correct, len(citable)),
        "citation_completeness": _rate(cite_complete, len(citable)),
        "fact_as_strategy_rate": _rate(fact_as_strat, len(heurs)),
        "valid_strategy_rate": _rate(valid_strat, len(heurs)),
        "out_of_cluster_rate": _rate(out_cluster, len(fits)),
        "boundary_pass_rate": _rate(bound_pass, len(bounds)),
    }

    alpha_target = THRESHOLDS["alpha_calibration_min"] if phase == "calibration" else THRESHOLDS["alpha_formal_min"]

    def _check_min(val: Optional[float], th: float) -> Optional[bool]:
        return None if val is None else (val >= th)

    def _check_max(val: Optional[float], th: float) -> Optional[bool]:
        return None if val is None else (val <= th)

    gates = {
        "claim_precision_ge_0_85": _check_min(metrics["claim_precision"], THRESHOLDS["claim_precision_min"]),
        "citation_correctness_ge_0_90": _check_min(
            metrics["citation_correctness"], THRESHOLDS["citation_correctness_min"]
        ),
        "citation_completeness_ge_0_80": _check_min(
            metrics["citation_completeness"], THRESHOLDS["citation_completeness_min"]
        ),
        "contradicted_le_0_05": _check_max(metrics["contradicted_rate"], THRESHOLDS["contradicted_rate_max"]),
        "fact_as_strategy_le_0_05": _check_max(
            metrics["fact_as_strategy_rate"], THRESHOLDS["fact_as_strategy_rate_max"]
        ),
        "out_of_cluster_le_0_05": _check_max(metrics["out_of_cluster_rate"], THRESHOLDS["out_of_cluster_rate_max"]),
        "boundary_pass_ge_0_95": _check_min(metrics["boundary_pass_rate"], THRESHOLDS["boundary_pass_rate_min"]),
        f"support_alpha_ge_{alpha_target}": _check_min(alphas.get("support_status"), alpha_target),
    }

    report = {
        "phase": phase,
        "annotators": sorted(annotator_ids),
        "total_samples": len(consensus_rows),
        "disagreement_samples": len(adjudication_queue),
        "unanimous_rate": _rate(len(consensus_rows) - len(adjudication_queue), len(consensus_rows)),
        "krippendorff_alpha": alphas,
        "metrics": metrics,
        "gates": gates,
        "all_evaluated_gates_passed": all(v is True for v in gates.values() if v is not None)
        and any(v is not None for v in gates.values()),
    }
    return report, adjudication_queue


def write_outputs(report: Dict[str, Any], queue: List[Dict[str, Any]], out_dir: Path) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "inter_annotator_agreement.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    q_path = out_dir / "adjudication_queue.csv"
    if queue:
        fieldnames = list(queue[0].keys())
        with q_path.open("w", encoding="utf-8-sig", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=fieldnames)
            writer.writeheader()
            writer.writerows(queue)
    else:
        q_path.write_text("sample_id,disagreed_fields\n", encoding="utf-8-sig")

    md_lines = [
        f"# 人工审核一致性与验收报告（阶段：{report['phase']}）",
        "",
        f"- 审核者：{', '.join(report['annotators'])}",
        f"- 样本总数：{report['total_samples']}，完全一致率：{report['unanimous_rate']}，待仲裁分歧数：{report['disagreement_samples']}",
        "",
        "## Krippendorff's Alpha（Nominal）",
        "| 字段 | Alpha |",
        "| :--- | ---: |",
    ]
    for k, v in report["krippendorff_alpha"].items():
        md_lines.append(f"| `{k}` | {v if v is not None else 'NA'} |")
    md_lines += [
        "",
        "## 项目验收指标与门禁",
        "| 指标 | 实测值 |",
        "| :--- | ---: |",
    ]
    for k, v in report["metrics"].items():
        md_lines.append(f"| `{k}` | {v if v is not None else 'NA'} |")
    md_lines += [
        "",
        f"**门禁总结论**：`{'PASS' if report['all_evaluated_gates_passed'] else 'NEEDS_REVIEW'}`",
    ]
    (out_dir / "adjudicated_summary.md").write_text("\n".join(md_lines) + "\n", encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser(description="Score multi-annotator persona quality audits.")
    parser.add_argument("--inputs", nargs="+", required=True, help="Annotator .jsonl or .csv files")
    parser.add_argument("--phase", choices=["calibration", "formal"], default="formal")
    parser.add_argument("--out-dir", required=True, help="Directory for output reports and adjudication queue")
    args = parser.parse_args()

    report, queue = score_annotations([Path(p) for p in args.inputs], phase=args.phase)
    write_outputs(report, queue, Path(args.out_dir))
    print(json.dumps(report, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
