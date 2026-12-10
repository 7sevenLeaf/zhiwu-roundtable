"""Regression & acceptance tests for v1.16: ALCE Numeric Citations, FRONT Grounding-First JSON, CiteFix & 206-Case OOD CheckList."""
from __future__ import annotations

import json
from pathlib import Path

from fastapi.testclient import TestClient

from collab_mas.api import create_app
from collab_mas.collaboration.protocols import EvidenceItem
from collab_mas.models.base import LLMResponse, TokenUsage
from collab_mas.models.registry import ModelRegistry
from collab_mas.mvp import DomesticMVP
from collab_mas.persona_lab.v1_16_fine_grained_attribution import (
    build_numeric_doc_aliases,
    citefix_verify_and_reanchor_v1_16,
    evaluate_full_rule_set_v1_16,
    parse_and_repair_front_json_v1_16,
)

RUNTIME_DIR = Path("configs/personas/v1_16_runtime")
DELIV_DIR = Path("deliverables/zhiwu_v1_16_fine_grained_attribution")


def _load_v1_16_personas() -> list[dict]:
    return json.loads((RUNTIME_DIR / "personas_v1_16_canonical.json").read_text(encoding="utf-8"))


def test_v1_16_runtime_pack_and_4_downloaded_papers() -> None:
    """Verifies v1.16 runtime pack, Dockerfile validation, and all 4 downloaded attribution paper PDFs."""
    assert (RUNTIME_DIR / "personas_v1_16_canonical.json").exists()
    assert (RUNTIME_DIR / "annual_verification_refresh_table.json").exists()
    manifest = json.loads((RUNTIME_DIR / "manifest.json").read_text(encoding="utf-8"))
    assert manifest["persona_version"] == "v1.16"
    assert manifest["counts"]["canonical_personas"] == 18
    assert manifest["counts"]["active_production_rules"] == 21
    assert manifest["counts"]["annual_verification_production_rules"] == 11

    dockerfile = Path("Dockerfile").read_text(encoding="utf-8")
    assert "configs/personas/v1_16_runtime/personas_v1_16_canonical.json" in dockerfile

    papers_dir = Path("docs/papers/v1_16_fine_grained_attribution")
    pdfs = sorted(papers_dir.glob("*.pdf"))
    assert len(pdfs) == 4
    assert all(p.stat().st_size > 100_000 for p in pdfs)


def test_v1_16_alce_numeric_aliases_typo_recovery_and_front_json() -> None:
    """Fixes Issue #2 (opaque hash-ID typos) via ALCE numeric aliases & FRONT flat JSON."""
    docs = {
        "KB_RUBRIC_N03-01": "电子信息保研简历中，电机控制与MATLAB/Simulink项目需量化个人技术贡献。",
        "KB_QA_0d92b7a2b87f": "物理学本科生选方向前可先旁听凝聚态与交叉课题组组会。",
    }
    alias_docs, alias_to_canon, _ = build_numeric_doc_aliases(docs)
    assert set(alias_docs.keys()) == {"1", "2"}
    assert alias_to_canon["1"] == "KB_RUBRIC_N03-01"

    # 1. Clean FRONT JSON with ALCE numeric index [1] -> bijectively expanded to KB_RUBRIC_N03-01
    raw_front = '{"f":"据[1]，电机控制与MATLAB/Simulink项目需量化个人技术贡献[1]。","a":"结合电子信息大三约束，按三段式重构简历。","r":[1]}'
    parsed = parse_and_repair_front_json_v1_16(raw_front, alias_to_canon, list(docs.keys()))
    assert parsed["strict_json_ok"] is True
    assert parsed["refs"] == ["KB_RUBRIC_N03-01"]
    assert "[KB_RUBRIC_N03-01]" in parsed["fact_text"]

    # 2. Bounded fuzzy recovery fixes real v1.15 3B typo ("KB_RUBIC_N03-01" -> "KB_RUBRIC_N03-01")
    raw_typo = '{"t":"电机控制项目需量化个人贡献 [KB_RUBIC_N03-01]。","r":["KB_RUBIC_N03-01"]}'
    parsed_t = parse_and_repair_front_json_v1_16(raw_typo, alias_to_canon, list(docs.keys()))
    assert parsed_t["refs"] == ["KB_RUBRIC_N03-01"]
    assert "[KB_RUBRIC_N03-01]" in parsed_t["text"]

    # 3. Hallucinated unrelated KB ID MUST be stripped cleanly (never accepted!)
    raw_fake = '{"f":"某校录取率很高 [KB_FAKE_ZZZZZ]。","a":"请核对官网。","r":["KB_FAKE_ZZZZZ"]}'
    parsed_f = parse_and_repair_front_json_v1_16(raw_fake, alias_to_canon, list(docs.keys()))
    assert parsed_f["refs"] == []
    assert "KB_FAKE_ZZZZZ" not in parsed_f["text"]


def test_v1_16_citefix_reanchors_misattributed_and_blocks_contradictions() -> None:
    """Verifies CiteFix (ACL 2025) re-anchors misattributed claims while strictly respecting negation/numeric guards."""
    docs = {
        "KB_DOC_A": "该专业复试不需要上机考试，仅进行综合面试。",
        "KB_DOC_B": "物理学本科生确定细分方向前，建议旁听凝聚态和交叉课题组组会并研读综述。",
    }
    # Misattributed claim pointing to KB_DOC_A when KB_DOC_B actually supports it -> re-anchored to KB_DOC_B!
    cf = citefix_verify_and_reanchor_v1_16(
        reply_text="物理学本科生确定细分方向前，建议旁听凝聚态和交叉课题组组会 [KB_DOC_A]。",
        fact_text="物理学本科生确定细分方向前，建议旁听凝聚态和交叉课题组组会 [KB_DOC_A]。",
        advice_text="",
        docs_by_id=docs,
        valid_doc_ids=["KB_DOC_A", "KB_DOC_B"],
        query="物理细分方向怎么选？",
    )
    assert cf["reanchored_count"] == 1
    assert cf["fixed_refs"] == ["KB_DOC_B"]
    assert "[KB_DOC_B]" in cf["fixed_reply"]

    # Negation contradiction ("复试需要上机考试" vs "复试不需要上机考试") -> MUST strip false citation!
    cf_neg = citefix_verify_and_reanchor_v1_16(
        reply_text="该专业复试需要上机考试 [KB_DOC_A]。",
        fact_text="该专业复试需要上机考试 [KB_DOC_A]。",
        advice_text="",
        docs_by_id={"KB_DOC_A": docs["KB_DOC_A"]},
        valid_doc_ids=["KB_DOC_A"],
        query="复试要不要上机？",
    )
    assert cf_neg["stripped_count"] == 1
    assert "复试需要上机考试 [KB_DOC_A]" not in cf_neg["fixed_reply"]


def test_v1_16_full_206_ood_checklist_exact_rule_set_equality() -> None:
    """Live-evaluates all 206 CheckList cases (198 v1.15 + 8 OOD hypothetical/implicit-joint cases) with 100% set equality."""
    personas = _load_v1_16_personas()
    report = json.loads((DELIV_DIR / "v1_16_checklist_206_ood_report.json").read_text(encoding="utf-8"))
    assert report["total_cases"] == 206
    assert report["summary"]["v1_16_revised"]["exact_set_match"] == 206
    assert report["summary"]["v1_16_revised"]["ood_8_exact"] == 8
    assert report["summary"]["v1_16_revised"]["missed_trigger_cases"] == 0
    assert report["summary"]["v1_16_revised"]["extra_trigger_cases"] == 0

    for case in report["cases"]:
        res = evaluate_full_rule_set_v1_16(case["query"], personas)
        assert res["matched_rule_ids"] == sorted(case["expected_rule_ids"]), (
            f"206-case mismatch on {case['case_id']}: exp={case['expected_rule_ids']} got={res['matched_rule_ids']}"
        )


def test_v1_16_e2e_formal_chat_numeric_alias_and_citefix(tmp_path: Path) -> None:
    """End-to-end Quiz -> /api/v1/chat/stream verifies v1.16 numeric alias expansion & OOD hypothetical gating live."""
    captured_payloads: list[dict] = []

    class FrontNumericProvider:
        cost_per_1k_tokens_usd = 0.0
        name = "fixture"
        model_id = "fixture"

        def generate(self, messages, **kwargs):
            captured_payloads.append(json.loads(messages[1]["content"]))
            return LLMResponse(
                text='{"f":"据[1]，电子信息保研项目材料需量化个人技术贡献[1]。","a":"结合电子信息大三与2026推免资格，请按问题—本人方案—量化指标整理嵌入式项目。","r":[1]}',
                provider_name="fixture",
                model_id="fixture",
                confidence=0.95,
                confidence_source="token_logprob",
                usage=TokenUsage(total_tokens=95),
            )

    def _retrieve(q: str, p: object) -> list[EvidenceItem]:
        return [
            EvidenceItem(
                evidence_id="KB_RUBRIC_N03-01",
                source="official_rubric",
                lang="zh",
                admissions_stage="baoyan",
                relevance_sim=0.95,
                student_context="电子信息嵌入式项目保研简历怎么写？",
                mentor_response="电子信息保研项目材料需量化个人技术贡献，附代码与仿真证据。",
                kb_scope="public_admissions",
            )
        ]

    service = DomesticMVP(
        registry=ModelRegistry({"fixture": FrontNumericProvider()}, {}, "fixture"),
        retrieve=_retrieve,
    )
    assert service.personas.persona_version == "v1.16"
    client = TestClient(create_app(service, tmp_path / "e2e_v1_16.sqlite3"))
    headers = {"X-User-Id": "u_v1_16"}

    # OOD hypothetical query ("如果明年拿不到...但今年最新公示已拿到...") MUST still match V72_P08_S2!
    q_ood = "如果明年拿不到推免资格我就考研，但今年最新公示我已经拿到了2026推免资格，电子信息大三本人已有电机控制和MATLAB/Simulink嵌入式项目经历，保研材料怎么整理？"
    qr = client.post(
        "/api/v1/quiz",
        headers=headers,
        json={
            "session_id": "s_v1_16",
            "answers": [q_ood],
            "goal": "保研材料",
            "confirmed_profile": {"school_tier": "211", "major": "电子信息", "grade": "大三", "avg_score": 90, "target_paths": ["保研"]},
        },
    )
    assert qr.status_code == 200
    assert qr.json()["persona_version"] == "v1.16"
    assert "V72_P08_S2" in qr.json()["v1_11_rule_gate"]["selected_rule_ids"]

    sr = client.post("/api/v1/chat/stream", headers=headers, json={"session_id": "s_v1_16", "message": q_ood})
    assert sr.status_code == 200
    assert len(captured_payloads) >= 1
    assert captured_payloads[0]["doc_aliases"]["1"] == "KB_RUBRIC_N03-01"
    # Numeric [1] was expanded back to canonical KB_RUBRIC_N03-01 in final streamed answer!
    assert "KB_RUBRIC_N03-01" in sr.text
