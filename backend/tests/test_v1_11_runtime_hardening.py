"""Regression and end-to-end acceptance tests for v1.11 Runtime Hardening."""
from __future__ import annotations

import json
from pathlib import Path

from fastapi.testclient import TestClient

from collab_mas.api import create_app
from collab_mas.models.base import LLMResponse, TokenUsage
from collab_mas.models.registry import ModelRegistry
from collab_mas.mvp import DomesticMVP
from collab_mas.persona_lab.v1_11_runtime_hardening import (
    analyze_query_intent_and_temporal,
    predict_major_topic_v1_11,
    select_v1_11_conditional_rules_or_clarify,
    verify_citations_v1_11,
)

RUNTIME_DIR = Path("configs/personas/v1_11_runtime")


def _load_v1_11_by_id() -> dict:
    ps = json.loads((RUNTIME_DIR / "personas_v1_11_canonical.json").read_text(encoding="utf-8"))
    return {p["persona_id"]: p for p in ps}


def test_docker_packaged_v1_11_assets_and_dockerignore_safety() -> None:
    """Priority Fix 1: Audited v1.11 runtime assets live inside configs/ (included by Dockerfile, not ignored)."""
    assert (RUNTIME_DIR / "personas_v1_11_canonical.json").exists()
    assert (RUNTIME_DIR / "v1_11_whitening_mu.npy").exists()
    assert (RUNTIME_DIR / "v1_11_whitening_W.npy").exists()
    assert (RUNTIME_DIR / "v1_11_persona_centroids_joint.npy").exists()
    manifest = json.loads((RUNTIME_DIR / "manifest.json").read_text(encoding="utf-8"))
    assert manifest["persona_version"] == "v1.11"
    assert manifest["human_signoff_status"] == "PENDING_HUMAN"
    assert manifest["counts"]["canonical_personas"] == 18
    assert manifest["counts"]["active_production_rules"] == 21
    assert manifest["counts"]["annual_verification_production_rules"] == 11

    dockerfile = Path("Dockerfile").read_text(encoding="utf-8")
    dockerignore = Path(".dockerignore").read_text(encoding="utf-8")
    assert "COPY configs ./configs" in dockerfile
    assert "configs/personas/v1_" in dockerfile
    ignored_lines = {line.strip().rstrip("/") for line in dockerignore.splitlines() if line.strip() and not line.strip().startswith("#")}
    assert "configs" not in ignored_lines
    assert "configs/personas" not in ignored_lines


def test_4gate_negation_past_intent_and_exception_regression() -> None:
    """Priority Fix 2a: Negated + past PhD mention with active employment MUST NOT trigger PhD mentor rules."""
    by_id = _load_v1_11_by_id()
    q = "我不打算读博，只打算就业。之前考虑过直博，对导师有疑虑"

    intent = analyze_query_intent_and_temporal(q)
    assert "work" in intent["active_intents"]
    assert "phd" in intent["negated_intents"]
    assert "phd" in intent["superseded_intents"]

    pm, pt = predict_major_topic_v1_11(q)
    assert pt == "T06_升学就业与考公抉择"

    # Even if directly evaluated against V7_P04 (T04 PhD persona), Gate 1 & Gate 3 MUST block V72_P04_S1/S2!
    gate_p04 = select_v1_11_conditional_rules_or_clarify(q, by_id["V7_P04"], "T04_读博深造与学术路径")
    assert gate_p04["selected_rule_ids"] == []
    assert gate_p04["injection_mode"] == "EVIDENCE_PLUS_CLARIFY_1Q"
    assert "？" in gate_p04["clarification_question"]
    diag_map = {d["rule_id"]: d for d in gate_p04["match_diagnostics"]}
    assert diag_map["V72_P04_S1"]["gates"]["intent_gate"]["pass"] is False
    assert diag_map["V72_P04_S1"]["gates"]["exception_gate"]["pass"] is False
    assert diag_map["V72_P04_S2"]["gates"]["intent_gate"]["pass"] is False

    # Symmetric check: past employment, current explicit direct PhD SHOULD still match V72_P04_S2!
    q_rev = "我之前考虑过就业，现在明确打算直博，对科研方向和导师适配度仍有疑虑"
    _, pt_rev = predict_major_topic_v1_11(q_rev)
    assert pt_rev == "T04_读博深造与学术路径"
    gate_rev = select_v1_11_conditional_rules_or_clarify(q_rev, by_id["V7_P04"], pt_rev)
    assert "V72_P04_S2" in gate_rev["selected_rule_ids"]


def test_4gate_target_year_validity_regression() -> None:
    """Priority Fix 2b: Rule valid_until_year=2026 / annual_verification_required MUST NOT fire on 2030 query."""
    by_id = _load_v1_11_by_id()
    q_2030 = "我打算2030年入学，报考安徽工业大学计算机技术（085404），复试科目怎么核实？"
    g_2030 = select_v1_11_conditional_rules_or_clarify(q_2030, by_id["V7_P07"], "T02_考研择校与跨考复试")
    assert g_2030["selected_rule_ids"] == []
    d2030 = next(d for d in g_2030["match_diagnostics"] if d["rule_id"] == "V72_P07_S1")
    assert d2030["gates"]["target_year_gate"]["pass"] is False
    assert "TARGET_YEAR_EXCEEDS_RULE_VALIDITY:2030>2026" in d2030["gates"]["target_year_gate"]["reason"]

    # Same question for 2026 admission year SHOULD pass Gate 2 and match V72_P07_S1
    q_2026 = "我打算2026年入学，报考安徽工业大学计算机技术（085404），复试科目怎么核实？"
    g_2026 = select_v1_11_conditional_rules_or_clarify(q_2026, by_id["V7_P07"], "T02_考研择校与跨考复试")
    assert "V72_P07_S1" in g_2026["selected_rule_ids"]


def test_dual_citation_verifier_4_failure_regressions_and_demo_server() -> None:
    """Priority Fix 3: Regressions for negation reversal, uncited assertion, numeric attribution, and cross-year."""
    # 1. Negation reversal ("复试需要上机考试" vs "复试不需要上机考试")
    docs_neg = {"KB_1": "该专业复试不需要上机考试，仅进行综合面试。"}
    v_neg = verify_citations_v1_11("复试需要上机考试 [KB_1]。", docs_neg, ["KB_1"])
    assert v_neg["factual_claim_support_rate"] == 0.0
    assert v_neg["overall_grounded_claim_rate"] == 0.0
    assert len(v_neg["negation_conflicts"]) == 1

    # Positive control: matching negation passes
    v_neg_ok = verify_citations_v1_11("该专业复试不需要上机考试 [KB_1]。", docs_neg, ["KB_1"])
    assert v_neg_ok["factual_claim_support_rate"] == 1.0
    assert v_neg_ok["citation_coverage_rate"] == 1.0
    assert v_neg_ok["overall_grounded_claim_rate"] == 1.0

    # 2. Appended uncited factual assertion ("录取率为 100%。") MUST drop citation_coverage_rate & overall_grounded_claim_rate!
    v_uncited = verify_citations_v1_11("该专业复试不需要上机考试 [KB_1]。录取率为 100%。", docs_neg, ["KB_1"])
    assert v_uncited["factual_claim_support_rate"] == 1.0
    assert v_uncited["citation_coverage_rate"] == 0.5
    assert v_uncited["overall_grounded_claim_rate"] == 0.5
    assert len(v_uncited["uncited_factual_claims"]) == 1

    # 3. Numeric attribution swap ("推免占比为80%" vs doc "统考占比为80%，推免占比为20%")
    docs_attr = {"KB_1": "该专业统考占比为80%，推免占比为20%。"}
    v_attr = verify_citations_v1_11("该专业推免占比为80% [KB_1]。", docs_attr, ["KB_1"])
    assert v_attr["factual_claim_support_rate"] == 0.0
    assert any("NUMERIC_ATTRIBUTION_MISMATCH" in x["reason"] for x in v_attr["numeric_or_year_mismatches"])

    # 4. Cross-year mismatch ("2026年复试分数线350分" cited to "2024年复试分数线350分")
    docs_yr = {"KB_1": "2024年该校计算机专业复试分数线为350分。"}
    v_yr = verify_citations_v1_11("2026年该校计算机专业复试分数线为350分 [KB_1]。", docs_yr, ["KB_1"])
    assert v_yr["factual_claim_support_rate"] == 0.0
    assert any("CROSS_YEAR_MISMATCH" in x["reason"] for x in v_yr["numeric_or_year_mismatches"])


def test_same_request_end_to_end_quiz_to_chat_stream_v1_11(tmp_path) -> None:
    """Priority Fix 1 End-to-End: Same request from /api/v1/quiz -> /api/v1/chat/stream runs v1.11 consistently."""
    captured_payloads: list[dict] = []
    captured_prompts: list[str] = []

    class RecordingProvider:
        cost_per_1k_tokens_usd = 0.0
        name = "recording_fixture"

        def generate(self, messages, **_):
            captured_prompts.append(messages[0]["content"])
            data = json.loads(messages[1]["content"])
            captured_payloads.append(data)
            text = json.dumps(
                [
                    {
                        "text": "建议将直博与先硕后博或硕转博的转换条件、退出路径及课题组培养模式一并对比后再决定。",
                        "topic": "pathway",
                        "evidence_refs": [],
                    }
                ],
                ensure_ascii=False,
            )
            return LLMResponse(
                text=text,
                provider_name="recording_fixture",
                model_id="fixture",
                confidence=0.95,
                confidence_source="token_logprob",
                usage=TokenUsage(total_tokens=160),
            )

    provider = RecordingProvider()
    service = DomesticMVP(registry=ModelRegistry({"fixture": provider}, {}, "fixture"), retrieve=lambda q, p: [])
    if "V72_P04_S2" in getattr(service.personas, "annual_refresh_table", {}):
        service.personas.annual_refresh_table["V72_P04_S2"].update(
            {"verification_status": "VERIFIED", "last_verified_date": "2026-12-04", "injectable_for_strong_rule": True}
        )
    assert service.personas.persona_version in {"v1.11", "v1.12", "v1.13", "v1.14", "v1.15", "v1.16"}

    app = create_app(service, tmp_path / "e2e_v1_11.sqlite3")
    client = TestClient(app)
    headers = {"X-User-Id": "u_e2e_v1_11"}
    same_query = "国内理工科本科生考虑直博，但对长期科研方向和意向导师适配度仍有疑虑，该怎么权衡？"

    # Step 1: /api/v1/quiz
    q_resp = client.post(
        "/api/v1/quiz",
        headers=headers,
        json={
            "session_id": "s_e2e_1",
            "answers": [same_query],
            "goal": "读博深造",
            "confirmed_profile": {
                "school_tier": "211",
                "major": "计算机",
                "grade": "大三",
                "avg_score": 88,
                "target_paths": ["读博"],
            },
        },
    )
    assert q_resp.status_code == 200
    q_data = q_resp.json()
    assert q_data["persona_version"] in {"v1.11", "v1.12", "v1.13", "v1.14", "v1.15", "v1.16"}
    # CS major + T04 PhD routes to V7_P09 and inherits general STEM PhD rule V72_P04_S2 via strict 4-gate check
    assert q_data["v1_11_persona"]["persona_id"] == "V7_P09"
    assert q_data["v1_11_rule_gate"]["injection_mode"] == "CONDITIONAL_RULE_MATCHED"
    assert "V72_P04_S2" in q_data["v1_11_rule_gate"]["selected_rule_ids"]
    assert q_data["v1_11_rule_gate"]["rule_source_persona_id"] == "V7_P04"

    # Step 2: /api/v1/chat/stream with the EXACT SAME request
    s_resp = client.post(
        "/api/v1/chat/stream",
        headers=headers,
        json={"session_id": "s_e2e_1", "message": same_query},
    )
    assert s_resp.status_code == 200

    # Parse SSE frames
    events: list[tuple[str, dict]] = []
    cur_ev = ""
    for line in s_resp.text.splitlines():
        if line.startswith("event: "):
            cur_ev = line.removeprefix("event: ").strip()
        elif line.startswith("data: "):
            events.append((cur_ev, json.loads(line.removeprefix("data: "))))

    pr_events = [data for ev, data in events if ev == "persona_runtime"]
    done_events = [data for ev, data in events if ev == "done"]
    assert len(pr_events) == 1
    assert len(done_events) == 1

    # Verify /api/v1/chat/stream loaded the EXACT SAME v1.11 version, persona, and rule as /api/v1/quiz!
    pr = pr_events[0]
    assert pr["persona_version"] in {"v1.11", "v1.12", "v1.13", "v1.14", "v1.15", "v1.16"}
    assert pr["persona_id"] == q_data["v1_11_persona"]["persona_id"] == "V7_P09"
    assert pr["injection_mode"] == "CONDITIONAL_RULE_MATCHED"
    assert "V72_P04_S2" in pr["selected_rule_ids"]

    # Verify formal chat generator ACTUALLY received the matched rule in BOTH system prompt & payload!
    assert len(captured_payloads) >= 1
    assert captured_payloads[0]["v1_11_persona"]["persona_version"] in {"v1.11", "v1.12", "v1.13", "v1.14", "v1.15", "v1.16"}
    assert "V72_P04_S2" in captured_payloads[0]["v1_11_persona"]["selected_rule_ids"]
    assert len(captured_payloads[0]["v1_11_rules"]) >= 1
    assert ("核心动作建议" in captured_prompts[0]) or ("条件已匹配的导师规则" in captured_prompts[0]) or ("规则：" in captured_prompts[0])

    # Verify debug_meta in done event carries full persona_runtime trace
    done_pr = done_events[0]["debug_meta"]["persona_runtime"]
    assert done_pr["persona_version"] in {"v1.11", "v1.12", "v1.13", "v1.14", "v1.15", "v1.16"}
    assert "V72_P04_S2" in done_pr["v1_11_rule_gate"]["selected_rule_ids"]
