import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))

from score_human_annotations import krippendorff_alpha_nominal, score_annotations


def test_krippendorff_alpha_nominal_perfect_and_mixed():
    perfect = [["DIRECT_SUPPORTED", "DIRECT_SUPPORTED", "DIRECT_SUPPORTED"]] * 5 + [
        ["PARTIAL_SUPPORT", "PARTIAL_SUPPORT", "PARTIAL_SUPPORT"]
    ] * 5
    assert krippendorff_alpha_nominal(perfect) == 1.0

    noisy = [
        ["DIRECT_SUPPORTED", "UNSUPPORTED", "PARTIAL_SUPPORT"],
        ["PARTIAL_SUPPORT", "DIRECT_SUPPORTED", "UNSUPPORTED"],
        ["UNSUPPORTED", "PARTIAL_SUPPORT", "DIRECT_SUPPORTED"],
        ["DIRECT_SUPPORTED", "UNSUPPORTED", "CONTRADICTED"],
    ]
    alpha = krippendorff_alpha_nominal(noisy)
    assert alpha is not None and alpha < 0.2


def test_score_annotations_end_to_end(tmp_path):
    base_rows = [
        {
            "sample_id": f"S{i:02d}",
            "persona_id": "LEPIS3_00_T01_C0",
            "role": "mentor_heuristic" if i < 10 else "student_demand",
            "claim_text": f"测试规则 {i}",
            "claim_type": "STRATEGY" if i < 10 else "DEMAND",
            "support_status": "PARTIAL_SUPPORT" if i >= 18 else "DIRECT_SUPPORTED",
            "citation_status": "CORRECT",
            "strategy_status": "VALID" if i < 10 else "NA",
            "persona_fit": "IN_CLUSTER",
            "boundary_status": "PASS",
            "rationale": "证据充分支持",
        }
        for i in range(20)
    ]

    files = []
    for aid in ("A01", "A02", "A03"):
        fp = tmp_path / f"{aid}.jsonl"
        rows = []
        for idx, r in enumerate(base_rows):
            item = dict(r, annotator_id=aid)
            # Introduce 1 controlled disagreement for adjudication queue coverage
            if idx == 0 and aid == "A03":
                item["support_status"] = "PARTIAL_SUPPORT"
            rows.append(item)
        fp.write_text("\n".join(json.dumps(x, ensure_ascii=False) for x in rows), encoding="utf-8")
        files.append(fp)

    report, queue = score_annotations(files, phase="formal")
    assert report["total_samples"] == 20
    assert report["disagreement_samples"] == 1
    assert report["metrics"]["claim_precision"] == 0.9
    assert report["metrics"]["citation_correctness"] == 1.0
    assert report["metrics"]["fact_as_strategy_rate"] == 0.0
    assert report["krippendorff_alpha"]["support_status"] >= 0.80
    assert report["all_evaluated_gates_passed"] is True
    assert queue[0]["sample_id"] == "S00"
    assert "support_status" in queue[0]["disagreed_fields"]
