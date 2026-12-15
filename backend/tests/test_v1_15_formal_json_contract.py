"""Regression & acceptance tests for v1.15: Single-Object JSON Contract, Stage-2 Repair, 198-Case 5-State CheckList & P2 Annual Gate."""
from __future__ import annotations

import json
import re
from pathlib import Path

from fastapi.testclient import TestClient

from collab_mas.api import create_app
from collab_mas.models.base import LLMResponse, TokenUsage
from collab_mas.models.registry import ModelRegistry
from collab_mas.mvp import DomesticMVP
from collab_mas.persona_lab.v1_15_formal_json_contract import (
    COND_ACTION_REASON_CAPSULES_V1_15,
    evaluate_full_rule_set_v1_15,
    load_annual_refresh_table,
    repair_and_parse_formal_json_v1_15,
    select_v1_15_rules_with_annual_policy,
)

RUNTIME_DIR = Path("configs/personas/v1_15_runtime")
DELIV_DIR = Path("deliverables/zhiwu_v1_15_formal_json_contract")


def _load_v1_15_personas() -> list[dict]:
    return json.loads((RUNTIME_DIR / "personas_v1_15_canonical.json").read_text(encoding="utf-8"))


def test_v1_15_runtime_pack_and_annual_refresh_table() -> None:
    """Verifies Docker-packaged v1.15 runtime bundle, 21 cond+action+reason capsules, and 11-rule P2 annual refresh table."""
    assert (RUNTIME_DIR / "personas_v1_15_canonical.json").exists()
    assert (RUNTIME_DIR / "annual_verification_refresh_table.json").exists()
    manifest = json.loads((RUNTIME_DIR / "manifest.json").read_text(encoding="utf-8"))
    assert manifest["persona_version"] == "v1.15"
    assert manifest["counts"]["canonical_personas"] == 18
    assert manifest["counts"]["active_production_rules"] == 21
    assert manifest["counts"]["annual_verification_production_rules"] == 11

    personas = _load_v1_15_personas()
    assert len(personas) == 18
    assert all(p["persona_version"] == "v1.15" for p in personas)

    active_ids = set()
    for p in personas:
        if p.get("decision_tier") != "production":
            continue
        for r in p.get("STRATEGY", []):
            active_ids.add(r["rule_id"])
            cap = r.get("cond_action_reason_capsule", "")
            assert "条件：" in cap and "动作：" in cap and "理由：" in cap
    assert active_ids == set(COND_ACTION_REASON_CAPSULES_V1_15)

    table = load_annual_refresh_table(RUNTIME_DIR / "annual_verification_refresh_table.json")
    assert len(table) == 11
    for rid, row in table.items():
        assert row["rule_id"] == rid
        assert row["applicable_year"] == 2026
        assert row["official_source_url"]
        assert isinstance(row["expiring_fields"], list) and len(row["expiring_fields"]) >= 1
        assert row["injectable_for_strong_rule"] is False
        assert row["fallback_policy"] == "RETRIEVAL_REFERENCE_ONLY"

    dockerfile = Path("Dockerfile").read_text(encoding="utf-8")
    assert "configs/personas/v1_" in dockerfile
    assert "annual_verification_refresh_table.json" in dockerfile


def test_v1_15_stage1_strict_and_stage2_deterministic_json_repair() -> None:
    """Tests strict single-object JSON parsing AND deterministic Stage-2 repair on truncated/malformed outputs."""
    valid_docs = ["KB_QA_101", "KB_QA_202"]

    # 1. Strict clean single-object JSON
    r1 = repair_and_parse_formal_json_v1_15(
        '{"t":"建议先核实2026招生目录再备考 [KB_QA_101]。","r":["KB_QA_101"]}',
        valid_doc_ids=valid_docs,
    )
    assert r1["strict_json_ok"] is True
    assert r1["repaired_json_ok"] is True
    assert r1["refs"] == ["KB_QA_101"]
    assert json.loads(r1["canonical_json"])["r"] == ["KB_QA_101"]

    # 2. Truncated mid-JSON object without closing quote/brace (the exact v1.14 failure mode!)
    r2 = repair_and_parse_formal_json_v1_15(
        '{"t":"针对电子信息大三推免材料，请按问题—本人方案—量化结果重构项目 [KB_QA_202]。下一步建议整理代码仓库并核对',
        valid_doc_ids=valid_docs,
    )
    assert r2["strict_json_ok"] is False
    assert r2["repaired_json_ok"] is True
    assert r2["mvp_accepted"] is True
    assert r2["refs"] == ["KB_QA_202"]
    assert "重构项目" in r2["text"]
    assert json.loads(r2["canonical_json"])["t"] == r2["text"]

    # 3. Markdown code-fenced JSON + trailing comma + fabricated doc ID filtering
    r3 = repair_and_parse_formal_json_v1_15(
        '```json\n{"t":"优先对比两方向培养方案 [KB_QA_101]。","r":["KB_QA_101","KB_FAKE_999",],}\n```',
        valid_doc_ids=valid_docs,
    )
    assert r3["repaired_json_ok"] is True
    assert r3["refs"] == ["KB_QA_101"]  # KB_FAKE_999 strictly stripped!

    # 4. Pure truncated prose safely wrapped into canonical JSON
    r4 = repair_and_parse_formal_json_v1_15(
        "结合您的背景，建议先核对官网简章 [KB_QA_101]。同时避免凭往届口耳相传备",
        valid_doc_ids=valid_docs,
    )
    assert r4["repaired_json_ok"] is True
    assert r4["refs"] == ["KB_QA_101"]
    assert json.loads(r4["canonical_json"])["t"].endswith("。")


def test_v1_15_full_198_five_state_checklist_exact_rule_set_equality() -> None:
    """Live-evaluates all 198 CheckList cases (168 v1.14 + 30 new 5-state scenarios) with 100% full-set equality."""
    personas = _load_v1_15_personas()
    report = json.loads((DELIV_DIR / "v1_15_checklist_198_and_annual_gate_report.json").read_text(encoding="utf-8"))
    assert report["total_cases"] == 198
    assert report["summary"]["v1_15_revised"]["exact_set_match"] == 198
    assert report["summary"]["v1_15_revised"]["missed_trigger_cases"] == 0
    assert report["summary"]["v1_15_revised"]["extra_trigger_cases"] == 0
    assert report["p2_annual_refresh_gate_verified_11_of_11"] is True

    for case in report["cases"]:
        res = evaluate_full_rule_set_v1_15(case["query"], personas)
        assert res["matched_rule_ids"] == sorted(case["expected_rule_ids"]), (
            f"198-case full-set mismatch on {case['case_id']}: exp={case['expected_rule_ids']} got={res['matched_rule_ids']}"
        )


def test_v1_15_p2_annual_gate_and_e2e_single_object_json_chat_stream(tmp_path: Path) -> None:
    """End-to-end Quiz -> /api/v1/chat/stream verifying P2 annual demotion, non-annual strong injection & Stage-2 JSON repair."""
    captured_payloads: list[dict] = []

    class TruncatedSingleObjectProvider:
        cost_per_1k_tokens_usd = 0.0
        name = "fixture"
        model_id = "fixture"

        def generate(self, messages, **kwargs):
            captured_payloads.append(json.loads(messages[1]["content"]))
            # Return a truncated single-object JSON to verify live Stage-2 deterministic repair inside DomesticMVP!
            return LLMResponse(
                text='{"t":"已收到您的约束，请按问题—本人贡献—量化结果重构嵌入式项目并附仿真证据。","r":[',
                provider_name="fixture",
                model_id="fixture",
                confidence=0.95,
                confidence_source="token_logprob",
                usage=TokenUsage(total_tokens=90),
            )

    service = DomesticMVP(
        registry=ModelRegistry({"fixture": TruncatedSingleObjectProvider()}, {}, "fixture"),
        retrieve=lambda q, p: [],
    )
    assert service.personas.persona_version in {"v1.15", "v1.16"}

    client = TestClient(create_app(service, tmp_path / "e2e_v1_15.sqlite3"))
    headers = {"X-User-Id": "u_v1_15"}

    # 1. Unverified annual rule (V72_P04_S2) MUST be demoted to retrieval_reference_rule_ids (NOT strong selected_rule_ids!)
    q_annual = "2026选直博还是硕转博，我已经确定研究方向，但对意向导师还不确定仍有疑虑。"
    qr1 = client.post(
        "/api/v1/quiz",
        headers=headers,
        json={
            "session_id": "s_v1_15_annual",
            "answers": [q_annual],
            "goal": "读博深造",
            "confirmed_profile": {"school_tier": "211", "major": "计算机", "grade": "大三", "avg_score": 89, "target_paths": ["读博"]},
        },
    )
    assert qr1.status_code == 200
    g1 = qr1.json()["v1_11_rule_gate"]
    assert g1["injection_mode"] == "RETRIEVAL_REFERENCE_ONLY_UNVERIFIED_ANNUAL"
    assert g1["selected_rule_ids"] == []
    assert "V72_P04_S2" in g1["retrieval_reference_rule_ids"]

    # 2. Non-annual rule (V72_P08_S2) MUST still inject strongly as `条件｜动作｜理由` & Stage-2 repair accepts truncated JSON!
    q_non_annual = "原先没有推免资格，最新公示已获得资格，电子信息大三本人已有电机控制和MATLAB/Simulink嵌入式项目经历，保研材料怎么整理？"
    qr2 = client.post(
        "/api/v1/quiz",
        headers=headers,
        json={
            "session_id": "s_v1_15_strong",
            "answers": [q_non_annual],
            "goal": "保研材料",
            "confirmed_profile": {"school_tier": "211", "major": "电子信息", "grade": "大三", "avg_score": 90, "target_paths": ["保研"]},
        },
    )
    assert qr2.status_code == 200
    g2 = qr2.json()["v1_11_rule_gate"]
    assert "V72_P08_S2" in g2["selected_rule_ids"]
    assert any("条件：" in c and "动作：" in c and "理由：" in c for c in g2["selected_cond_action_reason_capsules"])

    sr2 = client.post("/api/v1/chat/stream", headers=headers, json={"session_id": "s_v1_15_strong", "message": q_non_annual})
    assert sr2.status_code == 200
    assert len(captured_payloads) >= 1
    assert "V72_P08_S2" in captured_payloads[0]["v1_11_persona"]["selected_rule_ids"]
    assert "重构嵌入式项目" in sr2.text

    # 3. Verify upgraded v1.15 offline HTML workbench stays zero-CDN
    html = (DELIV_DIR / "zhiwu_v1_15_delta_and_annual_workbench.html").read_text(encoding="utf-8")
    assert "v1.15" in html
    assert not re.search(r"https?://", html)

    # 4. Verify select_v1_15_rules_with_annual_policy promotes annual rule immediately once verified
    p04 = next(p for p in _load_v1_15_personas() if p["persona_id"] == "V7_P04")
    tbl = load_annual_refresh_table(RUNTIME_DIR / "annual_verification_refresh_table.json")
    tbl["V72_P04_S2"] = {
        **tbl["V72_P04_S2"],
        "verification_status": "VERIFIED",
        "last_verified_date": "2026-12-04",
        "injectable_for_strong_rule": True,
    }
    promoted = select_v1_15_rules_with_annual_policy(
        q_annual, p04, "T04_读博深造与学术路径", annual_refresh_table=tbl, enforce_annual_gate=True
    )
    assert "V72_P04_S2" in promoted["selected_rule_ids"]
