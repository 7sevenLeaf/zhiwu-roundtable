"""Regression & acceptance tests for v1.13: 21-rule CheckList counterfactuals, 9 rewritten demands & LLMLingua-2 capsules."""
from __future__ import annotations

import json
from pathlib import Path

from fastapi.testclient import TestClient

from collab_mas.api import create_app
from collab_mas.models.base import LLMResponse, TokenUsage
from collab_mas.models.registry import ModelRegistry
from collab_mas.mvp import DomesticMVP
from collab_mas.persona_lab.v1_13_counterfactual_and_capsules import (
    ACTION_PLUS_REASON_CAPSULES_V1_13,
    analyze_query_intent_and_temporal,
    evaluate_all_21_rules_cross_contamination,
    evaluate_rule_structured_trigger_v1_13,
)

RUNTIME_V1_13 = Path("configs/personas/v1_13_runtime")
DELIV_V1_13 = Path("deliverables/zhiwu_v1_13_counterfactual_and_capsules")


def _load_v1_13_personas() -> list[dict]:
    return json.loads((RUNTIME_V1_13 / "personas_v1_13_canonical.json").read_text(encoding="utf-8"))


def test_v1_13_18_personas_9_rewritten_demands_and_21_reason_capsules() -> None:
    """Maintains 18 personas, verifies all 9 rewritten distorted demand profiles bind every axis to a real KB doc_id."""
    personas = _load_v1_13_personas()
    assert len(personas) == 18
    assert all(p["persona_version"] == "v1.13" for p in personas)

    rewritten_ids = {"V7_P03", "V7_P06", "V7_P07", "V7_P08", "V7_P09", "V7_P10", "V7_P12", "V7_P14", "V7_P17"}
    for p in personas:
        if p["persona_id"] in rewritten_ids:
            sdp = p["structured_demand_profile"]
            grounded = sdp.get("core_dilemma_axes_grounded", [])
            assert len(grounded) == len(sdp["core_dilemma_axes"]) >= 3
            for item in grounded:
                assert item["evidence_doc_id"].startswith("KB_")
                assert len(item["verbatim_question"]) >= 8

    active_rules = [
        r for p in personas if p.get("decision_tier") == "production" for r in p.get("STRATEGY", [])
    ]
    assert len(active_rules) == 21
    assert {r["rule_id"] for r in active_rules} == set(ACTION_PLUS_REASON_CAPSULES_V1_13)
    for r in active_rules:
        cap = r["action_plus_reason_capsule"]
        assert 40 <= len(cap) <= 95, f"Action+reason capsule out of range for {r['rule_id']}: {len(cap)}"
        assert len(cap) < len(r["claim_text"]), f"Capsule must stay shorter than full 5-tuple for {r['rule_id']}"

    dockerfile = Path("Dockerfile").read_text(encoding="utf-8")
    assert "configs/personas/v1_" in dockerfile


def test_v1_13_all21_checklist_counterfactual_132_cases_and_zero_cross_leaks() -> None:
    """Re-evaluates ALL 132 CheckList counterfactual cases live and asserts 132/132 + 0 cross-rule leaks."""
    personas = _load_v1_13_personas()
    by_rid = {
        r["rule_id"]: (p, r)
        for p in personas
        if p.get("decision_tier") == "production"
        for r in p.get("STRATEGY", [])
    }
    report = json.loads((DELIV_V1_13 / "v1_13_all21_checklist_counterfactual_report.json").read_text(encoding="utf-8"))
    assert report["total_cases"] == 132
    assert report["rules_covered"] == 21
    assert report["summary"]["v1_13_revised"]["correct"] == 132
    assert report["summary"]["v1_13_revised"]["unexpected_matches"] == 0
    assert report["summary"]["v1_13_revised"]["cross_rule_false_triggers"] == 0

    for c in report["cases"]:
        rid = c["rule_id"]
        q = c["query"]
        expected = c["expected"]
        p, r = by_rid[rid]
        ev = evaluate_rule_structured_trigger_v1_13(q, r, p["topic"], analyze_query_intent_and_temporal(q))
        assert ev["status"] == expected, f"[{rid}:{c['case_id']}] expected={expected} got={ev}"
        cross = evaluate_all_21_rules_cross_contamination(q, personas)
        other = [x for x in cross["matched_rule_ids"] if x != rid]
        assert other == [], f"[{rid}:{c['case_id']}] cross-rule leak: {other}"


def test_v1_13_priority_3_counterfactual_classes_and_e2e_chat_stream(tmp_path) -> None:
    """Explicitly tests mixed confirmation, self-vs-other experience, baoyan temporal state, and E2E chat injection."""
    captured_payloads: list[dict] = []

    class RecordingProvider:
        cost_per_1k_tokens_usd = 0.0
        name = "recording_v1_13"

        def generate(self, messages, **_):
            captured_payloads.append(json.loads(messages[1]["content"]))
            text = json.dumps(
                [{"text": "因直博周期长、中途转向成本高，建议先将硕转博纳入对比并核对退出路径。", "topic": "pathway", "evidence_refs": []}],
                ensure_ascii=False,
            )
            return LLMResponse(
                text=text, provider_name="recording_v1_13", model_id="fixture",
                confidence=0.95, confidence_source="token_logprob", usage=TokenUsage(total_tokens=115),
            )

    service = DomesticMVP(registry=ModelRegistry({"fixture": RecordingProvider()}, {}, "fixture"), retrieve=lambda q, p: [])
    if "V72_P04_S2" in getattr(service.personas, "annual_refresh_table", {}):
        service.personas.annual_refresh_table["V72_P04_S2"].update(
            {"verification_status": "VERIFIED", "last_verified_date": "2026-12-04", "injectable_for_strong_rule": True}
        )
    assert service.personas.persona_version in {"v1.13", "v1.14", "v1.15", "v1.16"}

    client = TestClient(create_app(service, tmp_path / "e2e_v1_13.sqlite3"))
    headers = {"X-User-Id": "u_v1_13"}

    # Class A (Mixed Confirmation): Direction confirmed BUT mentor STILL uncertain -> MUST inject V72_P04_S2 action+reason!
    q_mixed = "我已经确定长期科研方向，但对意向导师的适配度仍有疑虑，2026选直博还是硕转博？"
    qr = client.post(
        "/api/v1/quiz",
        headers=headers,
        json={
            "session_id": "s_v1_13",
            "answers": [q_mixed],
            "goal": "读博深造",
            "confirmed_profile": {"school_tier": "211", "major": "计算机", "grade": "大三", "avg_score": 89, "target_paths": ["读博"]},
        },
    )
    assert qr.status_code == 200
    assert qr.json()["persona_version"] in {"v1.13", "v1.14", "v1.15", "v1.16"}
    assert "V72_P04_S2" in qr.json()["v1_11_rule_gate"]["selected_rule_ids"]

    sr = client.post("/api/v1/chat/stream", headers=headers, json={"session_id": "s_v1_13", "message": q_mixed})
    assert sr.status_code == 200
    assert len(captured_payloads) >= 1
    caps = captured_payloads[0]["v1_13_action_reason_capsules"]
    assert len(caps) == 1 and "因" in caps[0]

    # Class A (Both Confirmed): Direction AND mentor BOTH confirmed -> MUST NOT inject V72_P04_S2!
    captured_payloads.clear()
    q_both = "我已经确定长期科研方向和意向导师，2026选直博还是硕转博？"
    sr2 = client.post("/api/v1/chat/stream", headers=headers, json={"session_id": "s_v1_13", "message": q_both})
    assert sr2.status_code == 200
    assert len(captured_payloads) >= 1
    assert "V72_P04_S2" not in captured_payloads[0]["v1_11_persona"]["selected_rule_ids"]
    assert "v1_13_action_reason_capsules" not in captured_payloads[0]
