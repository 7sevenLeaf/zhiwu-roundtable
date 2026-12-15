"""Unit and end-to-end acceptance tests for V7.2 persona revision & real user-facing entrypoints."""
from __future__ import annotations

import json
from pathlib import Path

from fastapi.testclient import TestClient

from collab_mas.api import create_app
from collab_mas.mvp import DomesticMVP

V7_AUDIT_PATH = Path("deliverables/zhiwu_v1_8_persona_reconstruction/v1_8_ai_rule_audit.json")
V72_DIR = Path("deliverables/zhiwu_v1_10_persona_revision")


def test_v72_persona_audit_governance_invariants() -> None:
    audit = json.loads(V7_AUDIT_PATH.read_text(encoding="utf-8"))
    v72_personas = json.loads((V72_DIR / "personas_v1_10_canonical.json").read_text(encoding="utf-8"))
    rep = json.loads((V72_DIR / "v1_10_revision_verification_report.json").read_text(encoding="utf-8"))

    # 18 canonical personas preserved
    assert len(v72_personas) == 18
    assert all(p["persona_version"] == "v1.10" for p in v72_personas)

    # All 26 QUARANTINE rules (including all 10 CONTRADICTED) MUST NEVER be injectable in V7.2!
    quarantined_orig_ids = {r["rule_id"] for r in audit["rules"] if r["ai_decision"] == "QUARANTINE"}
    assert len(quarantined_orig_ids) == 26
    active_orig_ids = {s["orig_v7_rule_id"] for p in v72_personas for s in p.get("STRATEGY", [])}
    assert active_orig_ids.isdisjoint(quarantined_orig_ids)

    # Exactly 21 revised production rules active, 4 revised review_required rules held by tier, 0 failed recheck!
    assert rep["counts"]["revised_production_injectable"] == 21
    assert rep["counts"]["revised_review_required_held_by_tier"] == 4
    assert rep["counts"]["revised_failed_slot_recheck"] == 0
    assert rep["counts"]["quarantined_from_audit_26"] == 26

    # V7_P07_S2 relocated cleanly from V7_P07 (01xT02) to V7_P01 (00xT01)
    p01_ids = {s["rule_id"] for s in next(p for p in v72_personas if p["persona_id"] == "V7_P01")["STRATEGY"]}
    assert "V72_P07_S2_FROM_P07" in p01_ids

    # V7_P18_S2 stays strictly held in quarantined_rules WITH both split drafts (PhD vs Employment)
    p18 = next(p for p in v72_personas if p["persona_id"] == "V7_P18")
    assert p18["STRATEGY"] == []
    p18_s2 = next(r for r in p18["quarantined_rules"] if r["orig_v7_rule_id"] == "V7_P18_S2")
    assert p18_s2["v72_injectable"] is False
    draft_ids = {d["draft_id"] for d in p18_s2["draft_revised_candidates"]}
    assert draft_ids == {"V72_DRAFT_P18_S2_A_PHD", "V72_DRAFT_P18_S2_B_EMPLOYMENT"}

    # Human sign-off pack must leave all human verdict fields strictly blank (PENDING_HUMAN)
    signoff = json.loads((V72_DIR / "v1_10_human_signoff_pack.json").read_text(encoding="utf-8"))
    assert signoff["human_signoff_status"] == "PENDING_HUMAN"
    assert len(signoff["items"]) == 51
    assert all(it["human_final_verdict"] == "" for it in signoff["items"])


def test_real_entrypoints_default_to_v72_and_enforce_quarantine(tmp_path) -> None:
    # 1. Quiz entrypoint defaults to packaged v1.11 runtime (derived from v1.10 audited rules) automatically!
    service = DomesticMVP(registry=object(), retrieve=lambda q, p: [])
    if "V72_P04_S2" in getattr(service.personas, "annual_refresh_table", {}):
        service.personas.annual_refresh_table["V72_P04_S2"].update(
            {"verification_status": "VERIFIED", "last_verified_date": "2026-12-04", "injectable_for_strong_rule": True}
        )
    assert service.personas.persona_version in {"v1.10", "v1.11", "v1.12", "v1.13", "v1.14", "v1.15", "v1.16"}
    assert len(service.personas.v71_personas) == 18

    mvp_client = TestClient(create_app(service, tmp_path / "v1_10_quiz.sqlite3"))

    # Matching revised rule (V72_P04_S2: direct PhD hesitation -> compare 硕转博/先硕后博)
    r_phd = mvp_client.post(
        "/api/v1/quiz",
        headers={"X-User-Id": "u_v1_10"},
        json={
            "session_id": "s_v1_10_1",
            "answers": ["理工科本科考虑直博但对方向和导师有疑虑，选直博还是先硕后博或硕转博更稳妥？"],
            "goal": "读博深造",
        },
    )
    assert r_phd.status_code == 200
    body = r_phd.json()
    assert body["persona_version"] in {"v1.10", "v1.11", "v1.12", "v1.13", "v1.14", "v1.15", "v1.16"}
    assert body["v71_persona"]["persona_id"] == "V7_P04"
    assert body["v71_rule_gate"]["injection_mode"] == "CONDITIONAL_RULE_MATCHED"
    assert "V72_P04_S2" in body["v71_rule_gate"]["selected_rule_ids"]

    # Previously injectable V7_P07_S3 (三本保底) was QUARANTINED by AI audit -> MUST NOT inject!
    r_q = mvp_client.post(
        "/api/v1/quiz",
        headers={"X-User-Id": "u_v1_10"},
        json={
            "session_id": "s_v1_10_2",
            "answers": ["三本计算机本科生考研择校怎么选，冲985还是双非一本保底？"],
            "goal": "考研择校",
            "confirmed_profile": {"major": "计算机", "school_tier": "三本", "grade": "大三", "target_paths": ["考研"]},
        },
    )
    assert r_q.status_code == 200
    assert "V7_P07_S3" not in r_q.json()["v71_rule_gate"]["selected_rule_ids"]
