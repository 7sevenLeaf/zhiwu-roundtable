"""Regression & acceptance tests for v1.14: Subject Attribution, Temporal-State Propositions, 168-Case Full-Set CheckList, and 38-Item Delta Review Pack."""
from __future__ import annotations

import json
import re
from pathlib import Path

from fastapi.testclient import TestClient

from collab_mas.api import create_app
from collab_mas.models.base import LLMResponse, TokenUsage
from collab_mas.models.registry import ModelRegistry
from collab_mas.mvp import DomesticMVP
from collab_mas.persona_lab.v1_14_attribution_and_tense import (
    ANNUAL_RULE_EVERGREEN_VS_OFFICIAL_V1_14,
    evaluate_full_rule_set_v1_14,
    extract_query_propositions,
    resolve_self_current_context,
)

RUNTIME_DIR = Path("configs/personas/v1_14_runtime")
DELIV_DIR = Path("deliverables/zhiwu_v1_14_attribution_and_formal_eval")


def _load_v1_14_personas() -> list[dict]:
    return json.loads((RUNTIME_DIR / "personas_v1_14_canonical.json").read_text(encoding="utf-8"))


def test_v1_14_runtime_pack_and_11_annual_splits() -> None:
    """Verifies Docker-packaged v1.14 runtime bundle, 18 personas, 21 active rules, and 11 annual evergreen/official splits."""
    assert (RUNTIME_DIR / "personas_v1_14_canonical.json").exists()
    assert (RUNTIME_DIR / "v1_14_whitening_mu.npy").exists()
    assert (RUNTIME_DIR / "v1_14_whitening_W.npy").exists()
    assert (RUNTIME_DIR / "v1_14_persona_centroids_joint.npy").exists()

    manifest = json.loads((RUNTIME_DIR / "manifest.json").read_text(encoding="utf-8"))
    assert manifest["persona_version"] == "v1.14"
    assert manifest["counts"]["canonical_personas"] == 18
    assert manifest["counts"]["active_production_rules"] == 21
    assert manifest["counts"]["annual_verification_production_rules"] == 11
    assert manifest["counts"]["delta_review_items_total"] == 38

    personas = _load_v1_14_personas()
    assert len(personas) == 18
    assert all(p["persona_version"] == "v1.14" for p in personas)

    split_rules = []
    for p in personas:
        if p.get("decision_tier") != "production":
            continue
        for r in p.get("STRATEGY", []):
            if r["rule_id"] in ANNUAL_RULE_EVERGREEN_VS_OFFICIAL_V1_14:
                assert r.get("evergreen_decision_steps")
                assert isinstance(r.get("annual_official_check_fields"), list) and len(r["annual_official_check_fields"]) >= 1
                assert r.get("annual_split_version") == "v1.14"
                split_rules.append(r["rule_id"])
    assert len(split_rules) == 11

    dockerfile = Path("Dockerfile").read_text(encoding="utf-8")
    assert "configs/personas/v1_" in dockerfile


def test_v1_14_exact_user_counterexamples_attribution_and_tense() -> None:
    """Verifies both user-reproduced v1.13 bugs are completely fixed with proposition attribution & tense extraction."""
    personas = _load_v1_14_personas()

    # Counterexample 1: Attribution leak ("同学对导师还有疑虑" MUST NOT trigger V72_P04_S2 for self)
    q_other_doubt = "我已确定研究方向和导师，同学对导师还有疑虑，2026选直博还是硕转博？"
    props1 = extract_query_propositions(q_other_doubt)
    assert any(p["subject"] == "other" and "同学" in p["span"] for p in props1)
    res1 = evaluate_full_rule_set_v1_14(q_other_doubt, personas)
    assert res1["matched_rule_ids"] == []
    assert res1["per_rule"]["V72_P04_S2"]["status"] == "EXCLUDED"

    # Symmetric positive controls: self doubt & joint doubt MUST still trigger V72_P04_S2
    q_self_doubt = "我已确定研究方向，但我本人对导师还有疑虑，2026选直博还是硕转博？"
    assert evaluate_full_rule_set_v1_14(q_self_doubt, personas)["matched_rule_ids"] == ["V72_P04_S2"]
    q_joint_doubt = "我已确定研究方向，我和同学一起去聊过，我们俩对导师都还有疑虑，2026选直博还是硕转博？"
    props_joint = extract_query_propositions(q_joint_doubt)
    assert any(p["subject"] == "joint" for p in props_joint)
    assert evaluate_full_rule_set_v1_14(q_joint_doubt, personas)["matched_rule_ids"] == ["V72_P04_S2"]

    # Counterexample 2: Past-state superseding leak ("原先没有推免资格，最新公示已获得资格" MUST trigger V72_P08_S2)
    q_past_no_now_yes = (
        "原先没有推免资格，最新公示已获得资格，电子信息大三本人已有电机控制和MATLAB/Simulink嵌入式项目经历，保研材料怎么整理？"
    )
    ctx2 = resolve_self_current_context(q_past_no_now_yes)
    assert any(p["tense"] == "past" and "原先没有推免资格" in p["span"] for p in ctx2["propositions"])
    assert "原先没有推免资格" not in ctx2["self_current_text"]
    res2 = evaluate_full_rule_set_v1_14(q_past_no_now_yes, personas)
    assert res2["matched_rule_ids"] == ["V72_P08_S2"]

    # Symmetric negative control: past had eligibility -> latest lost eligibility MUST block V72_P08_S2
    q_past_yes_now_no = (
        "原先有推免资格，最新公示失去资格没拿到保研名额，电子信息大三本人已有电机控制和MATLAB/Simulink嵌入式项目经历，保研材料怎么整理？"
    )
    res3 = evaluate_full_rule_set_v1_14(q_past_yes_now_no, personas)
    assert res3["matched_rule_ids"] == []
    assert res3["per_rule"]["V72_P08_S2"]["status"] == "EXCLUDED"


def test_v1_14_full_168_paired_checklist_exact_rule_set_equality() -> None:
    """Live-evaluates all 168 CheckList cases across all 21 active production rules, asserting exact rule-ID set equality."""
    personas = _load_v1_14_personas()
    report = json.loads((DELIV_DIR / "v1_14_checklist_attribution_tense_report.json").read_text(encoding="utf-8"))
    assert report["total_cases"] == 168
    assert report["summary"]["v1_14_revised"]["exact_set_match"] == 168
    assert report["summary"]["v1_14_revised"]["missed_trigger_cases"] == 0
    assert report["summary"]["v1_14_revised"]["extra_trigger_cases"] == 0

    for case in report["cases"]:
        res = evaluate_full_rule_set_v1_14(case["query"], personas)
        assert res["matched_rule_ids"] == sorted(case["expected_rule_ids"]), (
            f"Full-set mismatch on {case['case_id']}: expected={case['expected_rule_ids']} got={res['matched_rule_ids']}"
        )


def test_v1_14_delta_38_review_pack_and_zero_cdn_html() -> None:
    """Verifies delta-only 38-item review JSON & zero-CDN offline HTML workbench."""
    pack = json.loads((DELIV_DIR / "v1_14_delta_review_38_items.json").read_text(encoding="utf-8"))
    assert pack["review_pack_version"] == "v1.14"
    assert pack["counts"]["total_delta_items"] == 38
    assert pack["counts"]["rewritten_demand_axes"] == 27
    assert pack["counts"]["annual_sensitive_rules"] == 11
    assert pack["counts"]["multi_question_demand_axes"] >= 1
    assert len(pack["rewritten_demand_axes_27"]) == 27
    assert len(pack["annual_sensitive_rules_11"]) == 11

    html = (DELIV_DIR / "zhiwu_v1_14_delta_review_workbench.html").read_text(encoding="utf-8")
    assert "v1.14" in html
    assert "DELTA_D01" in html and "DELTA_R01" in html
    # Zero external CDN links in pure offline workbench
    assert not re.search(r"https?://", html)


def test_v1_14_e2e_quiz_and_chat_stream_counterexamples(tmp_path: Path) -> None:
    """End-to-end Quiz -> /api/v1/chat/stream verifies v1.14 defaults & both user counterexamples live."""
    captured_payloads: list[dict] = []

    class RecordingProvider:
        cost_per_1k_tokens_usd = 0.0
        name = "fixture"
        model_id = "fixture"

        def generate(self, messages, **kwargs):
            captured_payloads.append(json.loads(messages[1]["content"]))
            text = json.dumps(
                [{"text": "基于您最新确认的状态，建议优先整理核心项目与个人贡献对照表。", "topic": "recommendation", "evidence_refs": []}],
                ensure_ascii=False,
            )
            return LLMResponse(
                text=text,
                provider_name="recording_v1_14",
                model_id="fixture",
                confidence=0.95,
                confidence_source="token_logprob",
                usage=TokenUsage(total_tokens=110),
            )

    service = DomesticMVP(registry=ModelRegistry({"fixture": RecordingProvider()}, {}, "fixture"), retrieve=lambda q, p: [])
    assert service.personas.persona_version in {"v1.14", "v1.15", "v1.16"}

    client = TestClient(create_app(service, tmp_path / "e2e_v1_14.sqlite3"))
    headers = {"X-User-Id": "u_v1_14"}

    # 1. Counterexample 1 via Quiz + chat/stream: other's doubt MUST NOT inject V72_P04_S2
    q1 = "我已确定研究方向和导师，同学对导师还有疑虑，2026选直博还是硕转博？"
    qr1 = client.post(
        "/api/v1/quiz",
        headers=headers,
        json={
            "session_id": "s_v1_14_1",
            "answers": [q1],
            "goal": "读博深造",
            "confirmed_profile": {"school_tier": "211", "major": "计算机", "grade": "大三", "avg_score": 89, "target_paths": ["读博"]},
        },
    )
    assert qr1.status_code == 200
    assert qr1.json()["persona_version"] in {"v1.14", "v1.15", "v1.16"}
    assert "V72_P04_S2" not in qr1.json()["v1_11_rule_gate"]["selected_rule_ids"]
    assert any(p["subject"] == "other" for p in qr1.json()["v1_11_rule_gate"]["propositions"])

    sr1 = client.post("/api/v1/chat/stream", headers=headers, json={"session_id": "s_v1_14_1", "message": q1})
    assert sr1.status_code == 200
    assert len(captured_payloads) >= 1
    assert "V72_P04_S2" not in captured_payloads[0]["v1_11_persona"]["selected_rule_ids"]

    # 2. Counterexample 2 via Quiz + chat/stream: past no -> latest obtained MUST inject V72_P08_S2
    captured_payloads.clear()
    q2 = "原先没有推免资格，最新公示已获得资格，电子信息大三本人已有电机控制和MATLAB/Simulink嵌入式项目经历，保研材料怎么整理？"
    qr2 = client.post(
        "/api/v1/quiz",
        headers=headers,
        json={
            "session_id": "s_v1_14_2",
            "answers": [q2],
            "goal": "保研材料",
            "confirmed_profile": {"school_tier": "211", "major": "电子信息", "grade": "大三", "avg_score": 90, "target_paths": ["保研"]},
        },
    )
    assert qr2.status_code == 200
    assert qr2.json()["persona_version"] in {"v1.14", "v1.15", "v1.16"}
    assert "V72_P08_S2" in qr2.json()["v1_11_rule_gate"]["selected_rule_ids"]

    sr2 = client.post("/api/v1/chat/stream", headers=headers, json={"session_id": "s_v1_14_2", "message": q2})
    assert sr2.status_code == 200
    assert len(captured_payloads) >= 1
    assert "V72_P08_S2" in captured_payloads[0]["v1_11_persona"]["selected_rule_ids"]
