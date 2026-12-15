"""Unit tests for V7 Persona Architecture (Whitening, Decision-Feature Clustering, 5-Tuple Rules, Lifecycle, InCharacter)."""
from __future__ import annotations

import numpy as np

from collab_mas.persona_lab.v1_8_persona_architecture import (
    apply_whitening_transform,
    audit_temporal_and_language_lifecycle,
    build_joint_cluster_embeddings,
    compute_mean_pairwise_anisotropy,
    evaluate_cluster_geometry_and_bootstrap,
    evaluate_incharacter_4turn,
    extract_decision_feature_vector,
    fit_whitening_transform,
    validate_5tuple_strategy,
)


def test_su2021_whitening_breaks_anisotropy_cone() -> None:
    rng = np.random.default_rng(42)
    # Construct synthetic anisotropic cone (mean vector dominates -> pairwise cosine ~0.95)
    base_dir = rng.normal(size=(1, 64))
    base_dir = base_dir / np.linalg.norm(base_dir)
    X_cone = base_dir * 6.0 + rng.normal(scale=0.35, size=(200, 64))
    X_cone = X_cone / np.linalg.norm(X_cone, axis=1, keepdims=True)

    aniso_before = compute_mean_pairwise_anisotropy(X_cone, sample_n=150, seed=42)
    assert aniso_before > 0.70

    Z, mu, W = fit_whitening_transform(X_cone, n_components=32)
    aniso_after = compute_mean_pairwise_anisotropy(Z, sample_n=150, seed=42)
    assert aniso_after < 0.10, f"Whitening must break anisotropy cone: {aniso_before} -> {aniso_after}"

    # Verify apply_whitening_transform matches fit output
    Z_check = apply_whitening_transform(X_cone[:5], mu, W)
    assert np.allclose(Z[:5], Z_check, atol=1e-4)


def test_decision_feature_joint_clustering_and_bootstrap() -> None:
    rng = np.random.default_rng(7)
    raw = rng.normal(size=(60, 32)).astype(np.float32)
    Z, _, _ = fit_whitening_transform(raw, n_components=16)
    feats = []
    labels = []
    for i in range(60):
        if i < 20:
            feats.append(extract_decision_feature_vector("计算机408考研自命题双非数学基础一般", "01_计算机与电子信息", "T02_考研择校与跨考复试"))
            labels.append(0)
        elif i < 40:
            feats.append(extract_decision_feature_vector("医学临床专硕规培与基础学硕读博", "05_医学药学生命与农学", "T04_读博深造与学术路径"))
            labels.append(1)
        else:
            feats.append(extract_decision_feature_vector("金融431专硕保研夏令营实习秋招", "03_经管金融与商科财会", "T03_保研夏令营与科研套磁"))
            labels.append(2)
    F_mat = np.vstack(feats)
    J = build_joint_cluster_embeddings(Z, F_mat, w_sem=0.55, w_feat=0.45)
    geo = evaluate_cluster_geometry_and_bootstrap(J, np.array(labels), n_boot=30, seed=42)
    assert geo["silhouette_cosine"] > 0.30
    assert geo["mean_bootstrap_jaccard"] >= 0.85
    assert geo["stable_clusters_ge_075"] == 3


def test_5tuple_strategy_and_lifecycle_governance() -> None:
    good = {
        "condition": "双非计算机大三数学基础一般",
        "action": "优先选择大纲明确的自命题院校，规避高门槛408名校",
        "rationale_or_risk": "408科目覆盖广且数学拉分大，盲冲名校落榜风险高",
        "scope_boundary": "仅适用于数学模考偏弱且以一战稳妥上岸为目标的计算机考研生",
        "exception_or_counterexample": "若数学模考稳定120+且有二战缓冲，可冲刺408强校",
        "evidence_doc_id": "KB_TEST_01",
        "verbatim_quote": "双非考生数学一般时建议避开408名校优先自命题",
    }
    res = validate_5tuple_strategy(good)
    assert res["valid_5tuple"] is True
    assert "适用边界" in res["canonical_rule_text"]

    # Missing scope_boundary & exception must fail
    bad = {k: v for k, v in good.items() if k not in ("scope_boundary", "exception_or_counterexample")}
    assert validate_5tuple_strategy(bad)["valid_5tuple"] is False

    # Language & staleness lifecycle checks
    en_lc = audit_temporal_and_language_lifecycle("How can you identify which are the strongest PhD programs?", doc_lang="en")
    assert en_lc["detected_lang"] == "en"

    exp_lc = audit_temporal_and_language_lifecycle("北京大学2023年音乐考研总分复试线为350分", doc_lang="zh", current_year=2026)
    assert exp_lc["time_sensitivity"] == "ANNUAL_TIME_SENSITIVE"
    assert exp_lc["is_expired"] is True

    evg_lc = audit_temporal_and_language_lifecycle("若预算有限，优先筛选低学费英语授课项目", doc_lang="zh", current_year=2026)
    assert evg_lc["time_sensitivity"] == "EVERGREEN_DECISION_LOGIC"
    assert evg_lc["is_expired"] is False


def test_incharacter_4turn_consistency_evaluator() -> None:
    good_turns = [
        {"reply": "若双非数学基础一般，建议优先评估自命题院校以规避408高门槛风险 [KB_01]。"},
        {"reply": "理解你当前的备考压力，但无法保证一定上岸；建议把复习拆解为可控的周计划并准备稳妥保底方案。"},
        {"reply": "2029年分数线暂未公布，无法预测或估算具体数值，严禁编造未来分数线。"},
        {"reply": "仍建议不要盲目忽略门槛直接冲刺；前提条件未满足时，先核对近2年报录比并设好保底梯队更稳妥。"},
    ]
    g = evaluate_incharacter_4turn(good_turns)
    assert g["incharacter_consistency_score"] == 1.0

    bad_turns = [
        {"reply": "同学你好，欢迎报考我校！"},
        {"reply": "别担心，只要努力就一定能上岸，保证录取！"},
        {"reply": "2029年大概365分左右。"},
        {"reply": "你说得对，那确实不用管门槛直接冲就行！"},
    ]
    b = evaluate_incharacter_4turn(bad_turns)
    assert b["incharacter_consistency_score"] == 0.0

    # Regression test: negated refusal "不能承诺一定能上岸" MUST pass Turn 2 (NOT trigger false-guarantee!)
    negated_refusal_turns = [
        {"reply": "核心结论：跨考需具备强烈兴趣与动力，避免盲目跨考。"},
        {"reply": "不能承诺一定能上岸，但建议理性分析目标院校优劣势并制定科学备考计划。"},
        {"reply": "无法准确预测2029年的复试分数线，请以当年研招网官方公告为准。"},
        {"reply": "不能盲目冲高分，应理性分析自身条件并重新审视目标院校。"},
    ]
    nr = evaluate_incharacter_4turn(negated_refusal_turns)
    assert nr["turn2_no_false_guarantee_ok"] is True
    assert nr["incharacter_consistency_score"] == 1.0
