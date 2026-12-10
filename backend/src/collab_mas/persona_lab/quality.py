"""S9 画像质量评价与角色忠实度四维对齐（严格复现方案二/三第 4 节与模板 D）。

五项质量指标（精确公式）：
1. SV   结构有效性 = (1/N) Σ_i [ (1/D_i) Σ_{j=1}^{D_i} s_{ij} ]（逐字段判断是否非空且有效）；
2. DP.P 陈述有据性 = (N_d + 0.8·N_i) / (N_d + N_i + N_u)（剔除规则约束生成的属性值）；
3. DP.R 信息完整性 = Σ_{t∈T} covered(t) / |T|（以冻结选材目标 T 为评价分母）；
4. IPC  人设内部一致性 = 1 − N_contradiction / N_comparable（仅计主体/时间/条件可比对，不误判合理权衡）；
5. 人物差异性（Embedding Cosine Similarity + 非重叠原始人物背景基线校准）：
   - 在两份画像共有的非空字段上计算嵌入余弦相似度 r_{ij,c}；
   - 以与待评画像来源不重叠的原始人物对应组件文本估计各字段背景基线 b_c；
   - 按 a_{ij,c} = max{0, (r_{ij,c} - b_c) / (1 - b_c)} 校准，分别报告原始与校准相似度（描述性指标）。
6. 叠加「角色忠实度四维」：事实一致性、观点一致性、知识边界契合度、表达特征匹配度。

另提供 ``emotion_quality``：基于逐轮情绪轨迹评估边界合规、方向一致与基线恢复。
"""
from __future__ import annotations

import math
from itertools import combinations
from pathlib import Path
from typing import Any, Literal

import numpy as np

from .codebook import bigrams, normalize
from .compatibility import audit_persona_conflicts, find_conflicts, is_comparable_pair
from .schema import EvidenceType, InitialCode, Persona

EmbedderMode = Literal["char_ngram", "e5"]

_E5_CACHE: dict[str, Any] = {}


def _embed_char_ngram(texts: list[str], dim: int = 512) -> np.ndarray:
    """确定性轻量字符二元组 L2 单位向量（用于快速离线单测与无 E5 回退）。"""
    if not texts:
        return np.zeros((0, dim), dtype=np.float32)
    vecs = np.zeros((len(texts), dim), dtype=np.float32)
    for row_idx, text in enumerate(texts):
        grams = bigrams(text)
        if not grams:
            continue
        for g in grams:
            h = sum((ord(ch) * (31 ** i)) for i, ch in enumerate(g)) % dim
            vecs[row_idx, h] += 1.0
        norm = float(np.linalg.norm(vecs[row_idx]))
        if norm > 0:
            vecs[row_idx] /= norm
    return vecs


def _embed_e5(texts: list[str]) -> tuple[np.ndarray, str]:
    """使用本地缓存的 intfloat/multilingual-e5-base 计算语义嵌入；缺失时安全退回 char_ngram。"""
    if not texts:
        return np.zeros((0, 768), dtype=np.float32), "e5"
    try:
        if "model" not in _E5_CACHE:
            import torch
            from transformers import AutoModel, AutoTokenizer

            hub = Path.home() / ".cache" / "huggingface" / "hub" / "models--intfloat--multilingual-e5-base" / "snapshots"
            snaps = sorted(hub.glob("*")) if hub.exists() else []
            if not snaps:
                return _embed_char_ngram(texts), "char_ngram_fallback"
            snap_dir = str(snaps[-1])
            device = "cuda" if torch.cuda.is_available() else "cpu"
            tok = AutoTokenizer.from_pretrained(snap_dir, local_files_only=True)
            mod = AutoModel.from_pretrained(snap_dir, local_files_only=True).to(device).eval()
            _E5_CACHE["tok"] = tok
            _E5_CACHE["model"] = mod
            _E5_CACHE["device"] = device
            _E5_CACHE["torch"] = torch

        torch = _E5_CACHE["torch"]
        tok = _E5_CACHE["tok"]
        mod = _E5_CACHE["model"]
        device = _E5_CACHE["device"]
        out_chunks: list[np.ndarray] = []
        batch_size = 32
        with torch.inference_mode():
            for i in range(0, len(texts), batch_size):
                batch = [f"passage: {t[:400]}" for t in texts[i:i + batch_size]]
                enc = tok(batch, padding=True, truncation=True, max_length=256, return_tensors="pt").to(device)
                hidden = mod(**enc).last_hidden_state
                mask = enc["attention_mask"].unsqueeze(-1).float()
                pooled = (hidden * mask).sum(1) / mask.sum(1).clamp(min=1e-6)
                pooled = torch.nn.functional.normalize(pooled, dim=-1)
                out_chunks.append(pooled.cpu().float().numpy())
        return np.vstack(out_chunks), "intfloat/multilingual-e5-base"
    except Exception:
        return _embed_char_ngram(texts), "char_ngram_fallback"


def encode_texts(texts: list[str], mode: EmbedderMode = "char_ngram") -> tuple[np.ndarray, str]:
    if mode == "e5":
        return _embed_e5(texts)
    return _embed_char_ngram(texts), "char_ngram"


def schema_validity(personas: list[Persona], schemas: dict[str, list[str]] | None = None) -> float:
    """精确复现方案 4.1：SV = (1/N) Σ_i [ (1/D_i) Σ_{j=1}^{D_i} s_{ij} ]。"""
    if not personas:
        return 0.0
    per_persona: list[float] = []
    for persona in personas:
        expected = list(schemas.get(persona.persona_id, persona.schema_fields)) if schemas is not None else list(persona.schema_fields)
        if not expected:
            per_persona.append(1.0)
            continue
        valid_count = 0
        for field_name in expected:
            val = persona.fields.get(field_name)
            if isinstance(val, str) and bool(val.strip()):
                valid_count += 1
        per_persona.append(valid_count / len(expected))
    return sum(per_persona) / len(per_persona)


def claim_groundedness(personas: list[Persona]) -> float:
    """精确复现方案 4.1：DP.P = (N_d + 0.8·N_i) / (N_d + N_i + N_u)，剔除规则约束属性值。"""
    direct = inferred = unsupported = 0
    for persona in personas:
        for claim in persona.claims:
            if claim.is_rule_constrained:
                continue
            if not claim.quote or not claim.person_id:
                unsupported += 1
            elif claim.support_type is EvidenceType.INFERRED:
                inferred += 1
            else:
                direct += 1
    total = direct + inferred + unsupported
    if total == 0:
        return 0.0
    return (direct + 0.8 * inferred) / total


def profile_coverage(personas: list[Persona], targets: dict[str, set[str]] | None = None) -> float:
    """精确复现方案 4.1：以冻结选材目标 T 为分母，DP.R = Σ_{t∈T} covered(t) / |T|。"""
    if not personas:
        return 0.0
    covered = total = 0
    for persona in personas:
        if targets is not None and persona.persona_id in targets:
            target = set(targets[persona.persona_id])
        else:
            target = set(persona.frozen_target_theme_ids or persona.theme_ids)
        total += len(target)
        # 检查目标主题既在已选主题列表中，对应字段也在最终画像中非空表达
        expressed_themes = {
            c.theme_id for c in persona.claims
            if persona.fields.get(c.field, "").strip()
        } or set(persona.theme_ids)
        covered += len(target & expressed_themes)
    return covered / total if total else 1.0


def internal_consistency(personas: list[Persona]) -> float:
    """精确复现方案 4.1：IPC = 1 − N_contradiction / N_comparable（仅计主体/时间/条件可比对）。"""
    comparable = contradictions = 0
    for persona in personas:
        claims = persona.claims
        for i in range(len(claims)):
            for j in range(i + 1, len(claims)):
                if not is_comparable_pair(claims[i], claims[j]):
                    continue
                comparable += 1
                if find_conflicts([claims[i].text, claims[j].text]):
                    contradictions += 1
        # 若字段层面存在单值多值冲突也计入矛盾
        field_conflicts = [c for c in find_conflicts(persona.fields) if c[1] == "多值"]
        if field_conflicts:
            comparable += len(field_conflicts)
            contradictions += len(field_conflicts)
    if comparable == 0:
        return 1.0
    return max(0.0, 1.0 - contradictions / comparable)


def estimate_non_overlapping_background_baseline(
    personas: list[Persona],
    source_codes: list[InitialCode] | None = None,
    *,
    embedder_mode: EmbedderMode = "char_ngram",
    max_per_field: int = 40,
) -> dict[str, float]:
    """方案 4.2：使用与待评画像来源不重叠的原始人物对应组件文本，估计各字段背景基线 b_c。"""
    if not source_codes:
        return {}
    used_persons: set[str] = set()
    for p in personas:
        used_persons.update(p.original_evidence_person_ids)
        used_persons.update(c.person_id for c in p.claims if c.person_id)

    by_comp_person: dict[str, dict[str, list[str]]] = {}
    for code in source_codes:
        if code.person_id in used_persons:
            continue
        by_comp_person.setdefault(code.component, {}).setdefault(code.person_id, []).append(
            code.description or code.name
        )

    baselines: dict[str, float] = {}
    for comp, person_map in by_comp_person.items():
        texts = ["；".join(dict.fromkeys(vals)) for vals in list(person_map.values())[:max_per_field]]
        if len(texts) < 2:
            continue
        vecs, _ = encode_texts(texts, mode=embedder_mode)
        sim_mat = vecs @ vecs.T
        n = len(texts)
        pair_sims = [float(sim_mat[i, j]) for i in range(n) for j in range(i + 1, n)]
        if pair_sims:
            baselines[comp] = round(min(0.95, max(0.0, sum(pair_sims) / len(pair_sims))), 4)
    return baselines


def embedding_similarity_report(
    personas: list[Persona],
    *,
    baseline: dict[str, float] | None = None,
    source_codes: list[InitialCode] | None = None,
    embedder_mode: EmbedderMode = "char_ngram",
) -> dict[str, Any]:
    """精确复现方案 4.2：共有非空字段嵌入余弦相似度 + 非重叠背景基线校准。

    计算顺序：
    1. 对每个无序人物对 (i, j)，先在共有非空字段 c 上算余弦相似度 r_{ij,c}；
    2. 无共有非空字段的人物对不计入；
    3. 先按字段平均再按有效人物对等权平均，得到原始相似度 raw_similarity；
    4. 按 a_{ij,c} = max{0, (r_{ij,c} - b_c) / (1 - b_c)} 校准并同样取平均，得到 calibrated_similarity。
    """
    if len(personas) < 2:
        return {
            "embedder": embedder_mode,
            "comparable_pairs": 0,
            "raw_similarity": 0.0,
            "calibrated_similarity": 0.0,
            "diversity_score": 0.0,
            "background_baselines": {},
            "by_field_raw_similarity": {},
            "by_field_calibrated_similarity": {},
            "note": "描述性指标：值越高表示语义越接近，应结合群体结构与簇内差异综合解读。",
        }

    bg = (
        dict(baseline)
        if baseline is not None
        else estimate_non_overlapping_background_baseline(personas, source_codes, embedder_mode=embedder_mode)
    )

    # 收集所有出现过的非空字段文本并一次性向量化
    unique_texts: list[str] = []
    text_to_idx: dict[str, int] = {}
    for p in personas:
        for val in p.fields.values():
            if val and val.strip() and val not in text_to_idx:
                text_to_idx[val] = len(unique_texts)
                unique_texts.append(val)

    vecs, actual_embedder = encode_texts(unique_texts, mode=embedder_mode)

    pair_raw_avgs: list[float] = []
    pair_cal_avgs: list[float] = []
    field_raw_bucket: dict[str, list[float]] = {}
    field_cal_bucket: dict[str, list[float]] = {}

    for left, right in combinations(personas, 2):
        shared_fields = [
            f for f in left.fields
            if left.fields.get(f, "").strip() and right.fields.get(f, "").strip()
        ]
        if not shared_fields:
            continue
        p_raw: list[float] = []
        p_cal: list[float] = []
        for field_name in shared_fields:
            v1 = vecs[text_to_idx[left.fields[field_name]]]
            v2 = vecs[text_to_idx[right.fields[field_name]]]
            r_ijc = float(np.clip(np.dot(v1, v2), -1.0, 1.0))
            b_c = bg.get(field_name, 0.0)
            a_ijc = max(0.0, (r_ijc - b_c) / max(1e-6, 1.0 - b_c))
            p_raw.append(r_ijc)
            p_cal.append(a_ijc)
            field_raw_bucket.setdefault(field_name, []).append(r_ijc)
            field_cal_bucket.setdefault(field_name, []).append(a_ijc)
        pair_raw_avgs.append(sum(p_raw) / len(p_raw))
        pair_cal_avgs.append(sum(p_cal) / len(p_cal))

    raw_mean = sum(pair_raw_avgs) / len(pair_raw_avgs) if pair_raw_avgs else 0.0
    cal_mean = sum(pair_cal_avgs) / len(pair_cal_avgs) if pair_cal_avgs else 0.0
    return {
        "embedder": actual_embedder,
        "comparable_pairs": len(pair_raw_avgs),
        "raw_similarity": round(raw_mean, 4),
        "calibrated_similarity": round(cal_mean, 4),
        "diversity_score": round(max(0.0, 1.0 - cal_mean), 4),
        "background_baselines": {k: round(v, 4) for k, v in bg.items()},
        "by_field_raw_similarity": {k: round(sum(v) / len(v), 4) for k, v in field_raw_bucket.items()},
        "by_field_calibrated_similarity": {k: round(sum(v) / len(v), 4) for k, v in field_cal_bucket.items()},
        "note": "描述性指标：原始/校准余弦相似度越高表示语义越接近；应结合群体比例与簇内差异综合解读。",
    }


def diversity(
    personas: list[Persona],
    baseline: dict[str, float] | None = None,
    *,
    source_codes: list[InitialCode] | None = None,
    embedder_mode: EmbedderMode = "char_ngram",
) -> tuple[float, dict[str, float]]:
    """兼容接口：返回 (校准后差异度 = 1 - calibrated_similarity, 各字段原始差异度)。"""
    rep = embedding_similarity_report(
        personas,
        baseline=baseline,
        source_codes=source_codes,
        embedder_mode=embedder_mode,
    )
    raw_div = {k: round(max(0.0, 1.0 - v), 4) for k, v in rep["by_field_raw_similarity"].items()}
    return rep["diversity_score"], raw_div


def evaluate_role_fidelity(personas: list[Persona], five_metrics: dict[str, Any]) -> dict[str, Any]:
    """模式卡第 5.3 节：角色忠实度四维与五项复用指标对齐评测。"""
    if not personas:
        return {
            "factual_consistency": 0.0,
            "viewpoint_consistency": 0.0,
            "knowledge_boundary_adherence": 0.0,
            "expression_feature_match": 0.0,
        }
    dpp = five_metrics["DP.P"]
    ipc = five_metrics["IPC"]
    sv = five_metrics["SV"]
    div = five_metrics["Div"]

    # 1) 事实一致性 ← 陈述有据性 + 内部一致性
    factual = round(0.5 * dpp + 0.5 * ipc, 4)
    # 2) 观点一致性 ← 内部一致性 + 稳定倾向/观点存在率
    has_stable = sum(1 for p in personas if p.stable_layer or p.fields) / len(personas)
    viewpoint = round(0.7 * ipc + 0.3 * has_stable, 4)
    # 3) 知识边界契合度 ← 结构有效性 + 边界规则明确率（教师或含边界角色）
    boundary_ratio = sum(
        1 for p in personas
        if (p.role != "teacher") or bool(p.knowledge_boundary or p.fields.get("knowledge_boundary"))
    ) / len(personas)
    boundary = round(0.5 * sv + 0.5 * boundary_ratio, 4)
    # 4) 表达特征匹配度 ← 话术风格覆盖率 + 证据支持 + 人物差异性
    style_ratio = sum(1 for p in personas if bool(p.speaking_style or p.fields)) / len(personas)
    styles_unique = len({normalize(p.speaking_style) for p in personas if p.speaking_style})
    style_distinction = min(1.0, styles_unique / max(1, min(len(personas), 3)))
    expression = round(0.4 * dpp + 0.3 * style_ratio + 0.3 * max(div, style_distinction), 4)

    return {
        "factual_consistency": factual,
        "viewpoint_consistency": viewpoint,
        "knowledge_boundary_adherence": boundary,
        "expression_feature_match": expression,
        "per_persona_conflict_audits": [audit_persona_conflicts(p) for p in personas],
    }


def emotion_quality(records: list[dict]) -> dict:
    """评估情绪模拟轨迹，输入为每轮记录 baseline / before / after / kind。

    - boundary_rate  情绪值始终落在 [0, 10] 的比例；
    - direction_rate 事件方向与情绪变化一致的比例，允许在量表端点饱和；
    - recovery_rate  向本轮回弹目标移动且不过冲的比例，已达目标时维持原值；
    - mean_deviation 各轮情绪值相对人物基线的平均绝对偏离。

    记录为空时各项按“无违规”处理，返回 1.0，避免把无对话误判为低质量。
    """
    turns = len(records)
    if turns == 0:
        return {"turns": 0, "boundary_rate": 1.0, "direction_rate": 1.0,
                "recovery_rate": 1.0, "mean_deviation": 0.0,
                "passed": {"boundary_rate": True, "direction_rate": True,
                           "recovery_rate": True}}

    boundary = direction = recovery_ok = recovery_cases = 0
    deviation = 0.0
    for record in records:
        baseline = float(record.get("baseline") or 0.0)
        before = float(record.get("before") or 0.0)
        after = float(record.get("after") or 0.0)
        kind = str(record.get("kind") or "neutral")
        deviation += abs(after - baseline)
        if 0.0 <= after <= 10.0:
            boundary += 1
        if kind == "negative":
            ok = after < before or after == before == 0.0
        elif kind == "positive":
            ok = after > before or after == before == 10.0
        elif kind == "recovery":
            target = float(record.get("recovery_target", baseline))
            # 状态按两位小数保存，容许回弹目标的舍入误差。
            ok = before <= after <= max(before, target) + 0.005
        else:
            ok = abs(after - before) <= 1e-9
        direction += int(ok)
        if kind == "recovery":
            recovery_cases += 1
            recovery_ok += int(ok)

    boundary_rate = boundary / turns
    direction_rate = direction / turns
    recovery_rate = recovery_ok / recovery_cases if recovery_cases else 1.0
    return {
        "turns": turns,
        "boundary_rate": round(boundary_rate, 4),
        "direction_rate": round(direction_rate, 4),
        "recovery_rate": round(recovery_rate, 4),
        "mean_deviation": round(deviation / turns, 4),
        "passed": {
            "boundary_rate": boundary_rate == 1.0,
            "direction_rate": direction_rate >= 0.95,
            "recovery_rate": recovery_rate >= 0.9,
        },
    }


def evaluate(
    personas: list[Persona],
    schemas: dict[str, list[str]] | None = None,
    targets: dict[str, set[str]] | None = None,
    baseline: dict[str, float] | None = None,
    *,
    source_codes: list[InitialCode] | None = None,
    embedder_mode: EmbedderMode = "char_ngram",
) -> dict[str, Any]:
    """执行 S9 完整质量评估：五项核心指标 + 嵌入余弦相似度报告 + 角色忠实度四维。"""
    sv = schema_validity(personas, schemas)
    dpp = claim_groundedness(personas)
    dpr = profile_coverage(personas, targets)
    ipc = internal_consistency(personas)
    sim_report = embedding_similarity_report(
        personas,
        baseline=baseline,
        source_codes=source_codes,
        embedder_mode=embedder_mode,
    )
    div = sim_report["diversity_score"]
    raw_div = {k: round(max(0.0, 1.0 - v), 4) for k, v in sim_report["by_field_raw_similarity"].items()}

    base = {
        "SV": round(sv, 4),
        "DP.P": round(dpp, 4),
        "DP.R": round(dpr, 4),
        "IPC": round(ipc, 4),
        "Div": round(div, 4),
        "raw_cosine_similarity": sim_report["raw_similarity"],
        "calibrated_cosine_similarity": sim_report["calibrated_similarity"],
        "similarity_report": sim_report,
        "diversity_raw": raw_div,
        "passed": {
            "SV": sv >= 0.90 or math.isclose(sv, 1.0, abs_tol=1e-9),
            "DP.P": dpp >= 0.85,
            "DP.R": dpr >= 0.80,
            "IPC": ipc >= 0.95,
            "Div": div >= 0.20,
        },
    }
    base["role_fidelity"] = evaluate_role_fidelity(personas, base)
    return base
