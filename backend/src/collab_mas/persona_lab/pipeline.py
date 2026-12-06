"""LEPIS 完整九阶段流水线编排（S1–S9）：统一支撑通用 32 组件模式与「智晤圆桌」双角色模式。

流水线路径：
S1 数据整理与证据定位 → S2 组件化 Schema → S3 两级归并（同人+跨人）→ S4 主题归纳与四类审核冻结 →
S5 2T 稀疏向量 + 零向量复核 + L2 归一化 + Spherical K-means + 数据驱动簇命名 →
S6 60%支持覆盖率自适应字段（含可选必要核心分层）+ 最大余数法配额 →
S7 精确分布与共现加权抽样 + Theme→Code 回溯 + 四步局部冲突修复 + 冻结目标 + 分布核查 →
S9 五项质量指标（含非重叠背景基线 E5 校准）+ 角色忠实度四维 + 逐人逻辑冲突核查。
"""
from __future__ import annotations

import random
from pathlib import Path
from typing import Any

import numpy as np

from .clustering import (
    choose_k,
    identify_sparse_persons,
    l2_normalize,
    name_clusters_from_themes,
    spherical_kmeans,
)
from .codebook import audit_and_revise_themes, induce_themes, merge_codes, status_matrix
from .compatibility import audit_persona_conflicts
from .corpus import COMPONENT_LABELS, COMPONENTS, Corpus, build_corpus
from .distribution import (
    adaptive_schema,
    allocate_quota,
    compute_cluster_stats,
    sample_persona,
    split_required_and_adaptive_schema,
    theme_count_targets,
    verify_post_generation_distribution,
)
from .quality import EmbedderMode, evaluate
from .schema import Persona, PersonaRole, Theme, UniqueCode, schema_specs_for


def _codes_by_theme(themes: list[Theme], codes: dict[str, UniqueCode]) -> dict[str, list[UniqueCode]]:
    mapping: dict[str, list[UniqueCode]] = {}
    for theme in themes:
        mapping[theme.theme_id] = [codes[cid] for cid in theme.underlying_code_ids if cid in codes]
    return mapping


def verify_evidence_chain(
    personas: list[Persona],
    themes: list[Theme],
    codes: dict[str, UniqueCode],
) -> dict[str, Any]:
    """检查每条画像陈述都能沿 PersonaClaim → Theme → UniqueCode → InitialCode → 原始引文完整回溯。"""
    theme_map = {t.theme_id: t for t in themes}
    broken: list[dict[str, Any]] = []
    total = 0
    for persona in personas:
        for claim in persona.claims:
            total += 1
            theme = theme_map.get(claim.theme_id)
            code = codes.get(claim.unique_id if hasattr(claim, "unique_id") else claim.unique_code_id)
            ok = (
                theme is not None
                and code is not None
                and claim.unique_code_id in theme.underlying_code_ids
                and claim.initial_code_id in code.member_code_ids
                and bool(claim.quote)
            )
            if not ok:
                broken.append({"persona_id": persona.persona_id, "claim": claim.model_dump()})
    return {"total_claims": total, "broken": broken, "ok": not broken}


def run_lepis_pipeline(
    corpus: Corpus,
    *,
    role: PersonaRole = "generic",
    total_personas: int = 12,
    seed: int = 42,
    coverage_threshold: float = 0.6,
    lambda_c: float = 0.5,
    max_clusters: int = 5,
    fixed_k: int | None = None,
    use_required_core: bool = False,
    generate_synthetic_names: bool = True,
    embedder_mode: EmbedderMode = "char_ngram",
    theme_version: str = "v1.0-frozen",
) -> dict[str, Any]:
    """执行完整 LEPIS S1–S7 + S9 流水线（支持通用 32 组件、学生角色与教师角色）。"""
    # S2: 加载对应角色 Schema 规范
    specs = schema_specs_for(role)
    spec_map = {s.key: s for s in specs}
    ordered_components = [s.key for s in specs if s.participates_in_extraction]
    extra_components = sorted({c.component for c in corpus.codes if c.component not in spec_map and c.component != "Name"})
    all_candidate_components = ordered_components + extra_components

    # S3: 两级归并（同人 + 跨人）
    unique_codes = merge_codes(corpus.codes)
    codes_dict = {code.unique_id: code for code in unique_codes}
    intra_merged_total = sum(c.intra_person_merged for c in unique_codes)

    # S4: 主题归纳 + 四类审核与版本冻结
    theme_lookup = corpus.theme_map or {}
    raw_themes = induce_themes(
        unique_codes,
        theme_of=(
            (lambda code: theme_lookup.get((code.component, code.canonical_name), code.canonical_name))
            if theme_lookup
            else None
        ),
        version=theme_version,
    )
    themes, theme_audit = audit_and_revise_themes(raw_themes, codes_dict, freeze_version=theme_version)

    # S5: 2T 稀疏特征向量 + 零向量/证据不足单独复核 + L2 归一化 + Spherical K-means + 数据驱动簇命名
    matrix, status_table = status_matrix(corpus.persons, themes, codes_dict)
    retained_ids, sparse_flagged = identify_sparse_persons(matrix, corpus.persons, min_active_themes=1)
    idx_map = {pid: i for i, pid in enumerate(corpus.persons)}
    retained_indices = [idx_map[pid] for pid in retained_ids]
    retained_matrix = matrix[retained_indices] if retained_indices else np.zeros((0, len(themes) * 2))
    retained_vectors, _ = l2_normalize(retained_matrix)

    if fixed_k is not None and 2 <= fixed_k <= len(retained_ids):
        best_k = fixed_k
        _, k_scores = choose_k(retained_vectors, [fixed_k], seed=seed, min_size=2)
    elif len(retained_ids) >= 8:
        upper = max(2, min(max_clusters, len(retained_ids) // 5))
        best_k, k_scores = choose_k(retained_vectors, range(2, upper + 1), seed=seed, min_size=3)
    else:
        best_k, k_scores = 1, {}

    if best_k < 2:
        labels = np.zeros(len(retained_ids), dtype=int)
    else:
        labels, _, _ = spherical_kmeans(retained_vectors, best_k, seed=seed)

    stats = compute_cluster_stats(labels, retained_ids, status_table, themes, total_persons=len(retained_ids))
    cluster_names = name_clusters_from_themes(stats, themes)

    # S6: 自适应字段选择（60% 支持覆盖率，Name 排除）+ 组会 M4 必要核心分层 + 最大余数配额
    active_components = [c for c in all_candidate_components if any(t.component == c for t in themes)]
    required_core_keys = [s.key for s in specs if s.required_core and s.participates_in_extraction]

    schemas: dict[int, list[str]] = {}
    req_by_cluster: dict[int, list[str]] = {}
    adap_by_cluster: dict[int, list[str]] = {}
    for s in stats:
        if use_required_core:
            full_s, req_s, adap_s = split_required_and_adaptive_schema(
                s, active_components, required_core=required_core_keys, threshold=coverage_threshold
            )
            schemas[s.cluster_id] = full_s
            req_by_cluster[s.cluster_id] = req_s
            adap_by_cluster[s.cluster_id] = adap_s
        else:
            adap_s = adaptive_schema(s, active_components, coverage_threshold)
            schemas[s.cluster_id] = adap_s
            req_by_cluster[s.cluster_id] = []
            adap_by_cluster[s.cluster_id] = adap_s

    quota = allocate_quota([len(s.person_ids) for s in stats], total_personas)
    code_map = _codes_by_theme(themes, codes_dict)

    # S7: 约束随机抽样 + 四步局部冲突修复 + 冻结目标 + 合成姓名独立生成
    personas: list[Persona] = []
    frozen_targets: dict[str, set[str]] = {}
    prefix = "TCH" if role == "teacher" else ("STU" if role == "student" else "P")
    global_name_idx = 0

    for cluster_stats, count in zip(stats, quota):
        if count <= 0:
            continue
        members = sorted(cluster_stats.person_ids)
        for index in range(count):
            persona_seed = seed + cluster_stats.cluster_id * 100 + index
            rng = random.Random(persona_seed)
            seed_person = members[rng.randrange(len(members))]
            target_counts = theme_count_targets(status_table, seed_person, themes)
            persona = sample_persona(
                cluster_stats,
                schemas[cluster_stats.cluster_id],
                target_counts,
                themes,
                code_map,
                persona_id=f"{prefix}{cluster_stats.cluster_id}-{index + 1:02d}",
                seed=persona_seed,
                lambda_c=lambda_c,
                role=role,
                required_fields=req_by_cluster[cluster_stats.cluster_id],
                adaptive_fields=adap_by_cluster[cluster_stats.cluster_id],
                component_specs=spec_map,
                generate_synthetic_name=generate_synthetic_names,
                name_index=global_name_idx,
            )
            global_name_idx += 1
            personas.append(persona)
            frozen_targets[persona.persona_id] = set(persona.frozen_target_theme_ids)

    # S7 生成后分布核查 + 逐人冲突核查
    distribution_audit = verify_post_generation_distribution(personas, stats, themes)
    conflict_audits = [audit_persona_conflicts(p) for p in personas]

    # S9 完整质量评估（含非重叠背景基线校准 + 角色忠实度四维）
    quality = evaluate(
        personas,
        schemas={p.persona_id: schemas[p.cluster_id] for p in personas},
        targets=frozen_targets,
        source_codes=corpus.codes,
        embedder_mode=embedder_mode,
    )
    chain = verify_evidence_chain(personas, themes, codes_dict)

    return {
        "role": role,
        "seed": seed,
        "theme_version": theme_version,
        "corpus": {
            "path": corpus.source_path,
            "persons": len(corpus.persons),
            "retained_for_clustering": len(retained_ids),
            "sparse_or_zero_flagged": len(sparse_flagged),
            "initial_codes": len(corpus.codes),
            "intra_person_merged": intra_merged_total,
            "unique_codes": len(unique_codes),
            "themes": len(themes),
        },
        "theme_audit": theme_audit,
        "clustering": {
            "k": best_k,
            "scores": k_scores,
            "names": cluster_names,
            "sizes": {s.cluster_id: len(s.person_ids) for s in stats},
            "sparse_flagged_sample": sparse_flagged[:10],
        },
        "components": {
            c: (spec_map[c].cn_name if c in spec_map else COMPONENT_LABELS.get(c, c))
            for c in active_components
        },
        "themes": [
            {
                "theme_id": t.theme_id,
                "component": t.component,
                "name": t.name,
                "description": t.description,
                "distinction_note": t.distinction_note,
                "persons": len(t.person_ids),
                "codes": t.underlying_code_ids,
                "review_status": t.review_status,
                "version": t.version,
                "is_low_freq_preserved": t.is_low_freq_preserved,
            }
            for t in themes
        ],
        "clusters": [
            {
                "cluster_id": s.cluster_id,
                "cluster_name": s.cluster_name,
                "size": len(s.person_ids),
                "proportion": round(s.proportion, 4),
                "schema": schemas[s.cluster_id],
                "required_fields": req_by_cluster[s.cluster_id],
                "adaptive_fields": adap_by_cluster[s.cluster_id],
                "coverage_by_component": {k: round(v, 4) for k, v in s.coverage_by_component.items()},
                "support_rates": {k: round(v, 4) for k, v in s.support_rates.items() if v > 0},
                "judgeable_rates": {k: round(v, 4) for k, v in s.judgeable_rates.items() if v > 0},
                "cooccurrence_pairs": len(s.cooccurrence),
                "high_freq_themes": s.high_freq_themes,
                "discriminative_themes": s.discriminative_themes,
                "low_freq_distinctive_themes": s.low_freq_distinctive_themes,
                "quota": quota[i],
            }
            for i, s in enumerate(stats)
        ],
        "personas": [p.model_dump() for p in personas],
        "persona_objects": personas,
        "clustering_vectors": retained_vectors,
        "clustering_labels": labels,
        "distribution_audit": distribution_audit,
        "conflict_audits": conflict_audits,
        "quality": quality,
        "evidence_chain": {
            "total_claims": chain["total_claims"],
            "ok": chain["ok"],
            "broken": chain["broken"][:5],
        },
    }


def run_pipeline(
    corpus_path: str | Path,
    *,
    total_personas: int = 12,
    seed: int = 42,
    coverage_threshold: float = 0.6,
    lambda_c: float = 0.5,
    max_clusters: int = 5,
    embedder_mode: EmbedderMode = "char_ngram",
) -> dict[str, Any]:
    """兼容旧版入口：在研招网咨询语料上执行完整 LEPIS 流水线并返回可序列化报告。"""
    corpus = build_corpus(corpus_path)
    report = run_lepis_pipeline(
        corpus,
        role="generic",
        total_personas=total_personas,
        seed=seed,
        coverage_threshold=coverage_threshold,
        lambda_c=lambda_c,
        max_clusters=max_clusters,
        use_required_core=False,
        generate_synthetic_names=False,
        embedder_mode=embedder_mode,
    )
    # 兼容旧版返回结构（仅包含可 JSON 序列化字段）
    report.pop("persona_objects", None)
    report.pop("clustering_vectors", None)
    report.pop("clustering_labels", None)
    report["corpus"]["persons_with_codes"] = report["corpus"]["retained_for_clustering"]
    report["components"] = {
        c: COMPONENT_LABELS.get(c, c)
        for c in COMPONENTS
        if c in report["components"]
    }
    return report
