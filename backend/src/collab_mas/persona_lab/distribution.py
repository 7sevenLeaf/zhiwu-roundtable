"""S5.2–S7 分布统计、自适应字段选择、最大余数配额、约束抽样与四步局部冲突修复。

严格复现方案第 2.7 节所有公式与口径：
1. 三种统计口径严格分离，绝不混用：
   - Component 支持覆盖率：ρ_{g,c} = k_{g,c} / n_g（决定组件是否进入群体字段，默认阈值 60%，Name 不参与）；
   - Theme 证据支持率：r_{g,t} = s^+_{g,t} / n_g（影响主题抽样权重）；
   - Theme 可判断覆盖率：c_{g,t} = (s^+_{g,t} + s^-_{g,t}) / n_g（反映证据充分程度，并记录 s^+, s^-, s^?）。
2. 共现关系与综合抽样权重：
   - a_g(t, j) = #{簇 g 内同时支持 Theme t 和 Theme j 的真人} / n_g（涵盖跨组件与组件内全部主题对）；
   - B_{g,t}(S) = 1 (S=∅) 或 1 + (λ_c / |S|) · Σ_{j∈S} a_g(t, j) (S≠∅)；
   - w_{g,t} = r_{g,t} · B_{g,t}(S)，P(t | g, S, A) = w_{g,t} / Σ_{u∈A} w_{g,u}。
3. 四步局部冲突修复（一致性优先于完整性与预设数量）：
   换 Code → 换主题 → 减数量 → 留空（绝不强行写入冲突特征）。
4. 冻结选材目标 T（frozen_target_theme_ids），并支持生成后群体分布核查。
"""
from __future__ import annotations

import math
import random
from dataclasses import dataclass, field
from typing import Any

from .compatibility import SINGLE_VALUED_FIELDS, is_compatible
from .schema import (
    BehaviorParams,
    ComponentSpec,
    EvidenceType,
    Persona,
    PersonaClaim,
    PersonaRole,
    Theme,
    ThemeStatus,
    UniqueCode,
)

# 合成中文姓氏池（仅用于独立生成合成姓名，不来自真实受访者）
_SYNTHETIC_STUDENT_NAMES = [
    "林晨", "苏念", "周明远", "陈思语", "陆景行", "许嘉禾",
    "沈知夏", "顾清扬", "韩牧野", "唐若溪", "宋砚舟", "江晚晴",
]
_SYNTHETIC_TEACHER_SURNAMES = [
    "林", "周", "陈", "赵", "许", "吴", "郑", "孙",
]


def _synthetic_teacher_name(title_rank_text: str, name_index: int) -> str:
    """按已抽样职称匹配合成称呼，防止「青年教师」被错配为「博导/教授」。"""
    surname = _SYNTHETIC_TEACHER_SURNAMES[name_index % len(_SYNTHETIC_TEACHER_SURNAMES)]
    if "资深教授" in title_rank_text or "博导" in title_rank_text:
        return f"{surname}教授"
    if "副教授" in title_rank_text or "硕导" in title_rank_text:
        return f"{surname}副教授"
    if "专职招生" in title_rank_text or "招生规划" in title_rank_text:
        return f"{surname}规划导师"
    return f"{surname}老师"


@dataclass
class ClusterStats:
    cluster_id: int
    person_ids: list[str]
    proportion: float
    cluster_name: str = ""
    support_rates: dict[str, float] = field(default_factory=dict)       # r_{g,t}
    judgeable_rates: dict[str, float] = field(default_factory=dict)     # c_{g,t}
    support_counts: dict[str, int] = field(default_factory=dict)        # s^+_{g,t}
    deny_counts: dict[str, int] = field(default_factory=dict)           # s^-_{g,t}
    unknown_counts: dict[str, int] = field(default_factory=dict)        # s^?_{g,t}
    coverage_by_component: dict[str, float] = field(default_factory=dict)  # ρ_{g,c}
    cooccurrence: dict[tuple[str, str], float] = field(default_factory=dict)  # a_g(t,j)
    high_freq_themes: list[str] = field(default_factory=list)
    shared_themes: list[str] = field(default_factory=list)
    discriminative_themes: list[str] = field(default_factory=list)
    low_freq_distinctive_themes: list[str] = field(default_factory=list)


def compute_cluster_stats(
    labels,
    person_ids: list[str],
    status_table: dict[str, dict[str, ThemeStatus]],
    themes: list[Theme],
    total_persons: int,
) -> list[ClusterStats]:
    """计算各簇比例 π_g、支持率 r_{g,t}、可判断覆盖率 c_{g,t}、组件支持覆盖率 ρ_{g,c} 及共现率 a_g(t,j)。"""
    clusters: dict[int, list[str]] = {}
    for person_id, label in zip(person_ids, labels.tolist()):
        clusters.setdefault(int(label), []).append(person_id)

    stats: list[ClusterStats] = []
    for cluster_id in sorted(clusters):
        members = clusters[cluster_id]
        n = len(members)
        supports = {t.theme_id: 0 for t in themes}
        denies = {t.theme_id: 0 for t in themes}
        unknowns = {t.theme_id: 0 for t in themes}
        judgeable = {t.theme_id: 0 for t in themes}
        component_hits: dict[str, int] = {}

        for person_id in members:
            statuses = status_table[person_id]
            hit_components = set()
            for theme in themes:
                status = statuses.get(theme.theme_id, ThemeStatus.UNKNOWN)
                if status is ThemeStatus.SUPPORT:
                    supports[theme.theme_id] += 1
                    judgeable[theme.theme_id] += 1
                    hit_components.add(theme.component)
                elif status is ThemeStatus.DENY:
                    denies[theme.theme_id] += 1
                    judgeable[theme.theme_id] += 1
                elif status is ThemeStatus.CONFLICT:
                    judgeable[theme.theme_id] += 1
                else:
                    unknowns[theme.theme_id] += 1
            for component in hit_components:
                component_hits[component] = component_hits.get(component, 0) + 1

        # 精确复现方案 2.7 节共现比例公式：
        # a_g(t, j) = #{同一簇内同时支持 Theme t 和 Theme j 的真人} / n_g（含跨组件共现！）
        cooccurrence: dict[tuple[str, str], float] = {}
        active_themes = [t for t in themes if supports[t.theme_id] > 0]
        for i, left in enumerate(active_themes):
            for right in active_themes[i + 1:]:
                both = 0
                for person_id in members:
                    statuses = status_table[person_id]
                    if (
                        statuses.get(left.theme_id) is ThemeStatus.SUPPORT
                        and statuses.get(right.theme_id) is ThemeStatus.SUPPORT
                    ):
                        both += 1
                if both > 0:
                    cooccurrence[(left.theme_id, right.theme_id)] = both / n

        support_rates = {k: v / n for k, v in supports.items()}
        high_freq = sorted(
            [tid for tid, r in support_rates.items() if r >= 0.4],
            key=lambda tid: -support_rates[tid],
        )
        low_freq = sorted(
            [tid for tid, c in supports.items() if 0 < c <= max(2, int(0.15 * n))],
            key=lambda tid: supports[tid],
        )

        stats.append(
            ClusterStats(
                cluster_id=cluster_id,
                person_ids=members,
                proportion=n / max(1, total_persons),
                support_rates=support_rates,
                judgeable_rates={k: v / n for k, v in judgeable.items()},
                support_counts=supports,
                deny_counts=denies,
                unknown_counts=unknowns,
                coverage_by_component={c: v / n for c, v in component_hits.items()},
                cooccurrence=cooccurrence,
                high_freq_themes=high_freq,
                low_freq_distinctive_themes=low_freq,
            )
        )

    # 汇总跨群体共享 Theme 与各簇强区分性 Theme
    if len(stats) >= 2:
        for t in themes:
            rates = [s.support_rates.get(t.theme_id, 0.0) for s in stats]
            if all(r >= 0.25 for r in rates):
                for s in stats:
                    s.shared_themes.append(t.theme_id)
            avg_r = sum(rates) / len(rates)
            for s, r in zip(stats, rates):
                if r - avg_r >= 0.15:
                    s.discriminative_themes.append(t.theme_id)

    return stats


def adaptive_schema(
    stats: ClusterStats,
    components: list[str],
    threshold: float = 0.6,
) -> list[str]:
    """支持覆盖率 ρ_{g,c} ≥ 阈值（默认 60%）的组件进入群体画像字段；Name 不参与筛选。"""
    return [
        c for c in components
        if c != "Name" and stats.coverage_by_component.get(c, 0.0) >= threshold
    ]


def split_required_and_adaptive_schema(
    stats: ClusterStats,
    components: list[str],
    *,
    required_core: list[str] | None = None,
    threshold: float = 0.6,
) -> tuple[list[str], list[str], list[str]]:
    """组会 M4：显式划分必要核心字段与 60% 自适应适配字段，返回 (全量字段, 必要核心, 自适应字段)。"""
    core_set = set(required_core or [])
    req = [c for c in components if c != "Name" and c in core_set and stats.coverage_by_component.get(c, 0.0) > 0]
    adap = [
        c for c in components
        if c != "Name" and c not in req and stats.coverage_by_component.get(c, 0.0) >= threshold
    ]
    return req + adap, req, adap


def allocate_quota(cluster_sizes: list[int], total: int, min_each: int = 1) -> list[int]:
    """最大余数法按 π_g 分配 M 个画像名额，保证每簇至少 min_each 且总和精确等于 total。"""
    if total <= 0 or not cluster_sizes:
        return [0] * len(cluster_sizes)
    k = len(cluster_sizes)
    min_each = max(1, min_each)
    if total < k * min_each:
        order = sorted(range(k), key=lambda i: (-cluster_sizes[i], i))
        quota = [0] * k
        for i in order[:total]:
            quota[i] = 1
        return quota
    total_size = sum(cluster_sizes)
    exact = [total * size / total_size for size in cluster_sizes]
    quota = [max(min_each, int(math.floor(value))) for value in exact]
    while sum(quota) < total:
        # 优先分配给尚未获得额外名额且余数最大的簇
        remainders = [(exact[i] - quota[i], -i) for i in range(k)]
        best_i = max(range(k), key=lambda i: remainders[i])
        quota[best_i] += 1
    while sum(quota) > total:
        order = sorted(range(k), key=lambda i: (exact[i] - math.floor(exact[i]), -i))
        for i in order:
            if quota[i] > min_each:
                quota[i] -= 1
                break
        else:
            break
    return quota


def theme_count_targets(
    status_table: dict[str, dict[str, ThemeStatus]],
    person_id: str,
    themes: list[Theme],
) -> dict[str, int]:
    """构建参考真人的各组件主题数量向量 m_i = (m_{i,1}, ..., m_{i,C})。"""
    counts: dict[str, int] = {}
    for theme in themes:
        if status_table[person_id].get(theme.theme_id) is ThemeStatus.SUPPORT:
            counts[theme.component] = counts.get(theme.component, 0) + 1
    return counts


def _cooccurrence_lookup(stats: ClusterStats, tid_a: str, tid_b: str) -> float:
    return stats.cooccurrence.get((tid_a, tid_b), stats.cooccurrence.get((tid_b, tid_a), 0.0))


def _theme_weight(
    theme: Theme,
    stats: ClusterStats,
    selected: list[Theme],
    lambda_c: float,
) -> float:
    """精确复现方案 2.7 节公式：w_{g,t} = r_{g,t} · B_{g,t}(S)。"""
    r_gt = stats.support_rates.get(theme.theme_id, 0.0)
    if r_gt <= 0.0:
        return 0.0
    if not selected:
        boost = 1.0
    else:
        cooc_sum = sum(_cooccurrence_lookup(stats, theme.theme_id, other.theme_id) for other in selected)
        boost = 1.0 + (lambda_c / len(selected)) * cooc_sum
    return r_gt * boost


def _pick_theme(
    candidates: list[Theme],
    stats: ClusterStats,
    selected: list[Theme],
    rng: random.Random,
    lambda_c: float,
) -> Theme | None:
    """按 P(t | g, S, A) = w_{g,t} / Σ_{u∈A} w_{g,u} 加权抽样。"""
    weights = [_theme_weight(t, stats, selected, lambda_c) for t in candidates]
    total = sum(weights)
    if total <= 0:
        return None
    point = rng.random() * total
    cursor = 0.0
    for theme, weight in zip(candidates, weights):
        cursor += weight
        if point <= cursor:
            return theme
    return candidates[-1]


def _candidate_codes_in_cluster(
    theme: Theme,
    cluster_persons: list[str],
    codes_by_theme: dict[str, list[UniqueCode]],
    rng: random.Random,
) -> list[UniqueCode]:
    """返回目标簇内具有原始证据的候选 Code，按簇内证据人数加权随机排序（用于四步修复 Step 1 换 Code）。"""
    cluster_set = set(cluster_persons)
    in_cluster = [
        code for code in codes_by_theme.get(theme.theme_id, [])
        if cluster_set & set(code.person_ids)
    ]
    pool = in_cluster or list(codes_by_theme.get(theme.theme_id, []))
    ordered: list[UniqueCode] = []
    remaining = list(pool)
    while remaining:
        weights = [max(1, len(cluster_set & set(c.person_ids))) for c in remaining]
        total = sum(weights)
        point = rng.random() * total
        cursor = 0.0
        chosen_idx = len(remaining) - 1
        for idx, w in enumerate(weights):
            cursor += w
            if point <= cursor:
                chosen_idx = idx
                break
        ordered.append(remaining.pop(chosen_idx))
    return ordered


def _quote_for(code: UniqueCode, cluster_persons: list[str]) -> tuple[str, str, EvidenceType]:
    cluster_set = set(cluster_persons)
    refs = [r for r in code.evidence if r.person_id in cluster_set] or code.evidence
    if not refs:
        return "", "", EvidenceType.DIRECT
    ref = refs[0]
    return (ref.quote or ref.source_value), ref.person_id, ref.evidence_type


def _derive_behavior_params(fields: dict[str, str], role: PersonaRole, rng: random.Random) -> BehaviorParams:
    """根据画像性格/偏好/话术文本透明推导独立行为辅助参数与观点权衡阈值。"""
    joined = " ".join(fields.values())
    patience = 0.65
    vigilance = 0.45
    expressiveness = 0.60
    aggressiveness = 0.20
    stability = 0.65
    tradeoff = 0.58

    if any(k in joined for k in ("严谨", "严格", "直接", "数据", "博导", "教授")):
        aggressiveness += 0.12
        vigilance += 0.12
        stability += 0.10
        tradeoff += 0.12
    if any(k in joined for k in ("温和", "随和", "共情", "亲和", "青年", "耐心")):
        patience += 0.18
        aggressiveness -= 0.10
        expressiveness += 0.10
    if any(k in joined for k in ("焦虑", "迷茫", "压力", "二战", "担心", "纠结")):
        stability -= 0.18
        vigilance += 0.10
        tradeoff -= 0.08
    if any(k in joined for k in ("开放", "灵活", "双线", "权衡", "跨考")):
        tradeoff -= 0.10
        expressiveness += 0.08
    if any(k in joined for k in ("坚定", "一心", "目标明确", "读博")):
        tradeoff += 0.16
    if role == "teacher":
        stability = max(stability, 0.72)
        tradeoff = max(tradeoff, 0.72)

    jitter = lambda v: round(min(0.95, max(0.10, v + rng.uniform(-0.04, 0.04))), 3)  # noqa: E731
    return BehaviorParams(
        patience=jitter(patience),
        vigilance=jitter(vigilance),
        expressiveness=jitter(expressiveness),
        aggressiveness=jitter(aggressiveness),
        emotional_stability=jitter(stability),
        tradeoff_threshold=round(min(0.90, max(0.25, tradeoff + rng.uniform(-0.04, 0.04))), 3),
    )


def _split_layers(
    fields: dict[str, str],
    component_specs: dict[str, ComponentSpec] | None,
    *,
    synthetic_name: str,
    role: PersonaRole,
) -> tuple[dict[str, Any], dict[str, Any], dict[str, Any]]:
    fixed: dict[str, Any] = {}
    stable: dict[str, Any] = {}
    adaptive: dict[str, Any] = {}
    if synthetic_name:
        fixed["Name"] = synthetic_name
    for key, value in fields.items():
        if not value:
            continue
        spec = (component_specs or {}).get(key)
        layer = spec.layer if spec is not None else ("fixed" if key in SINGLE_VALUED_FIELDS else "stable")
        if layer == "fixed":
            fixed[key] = value
        elif layer == "adaptive":
            adaptive[key] = value
        else:
            stable[key] = value
    adaptive.setdefault("emotion_value", 5.0)
    adaptive.setdefault("emotion_label", "平静")
    if role == "student" and "stage_goal" in fields:
        adaptive.setdefault("current_stance", fields["stage_goal"])
    return fixed, stable, adaptive


def sample_persona(
    stats: ClusterStats,
    schema: list[str],
    target_counts: dict[str, int],
    themes: list[Theme],
    codes_by_theme: dict[str, list[UniqueCode]],
    *,
    persona_id: str,
    seed: int,
    lambda_c: float = 0.5,
    min_per_component: int = 1,
    role: PersonaRole = "generic",
    required_fields: list[str] | None = None,
    adaptive_fields: list[str] | None = None,
    component_specs: dict[str, ComponentSpec] | None = None,
    generate_synthetic_name: bool = False,
    name_index: int = 0,
) -> Persona:
    """S7 约束随机抽样 + Theme→Code 分级选择 + 四步局部冲突修复 + 冻结选材目标。

    冲突修复严格顺序（一致性优先于完整性与预设数量）：
    1. 换 Code：遍历当前 Theme 在目标簇内的其余候选 Code；
    2. 换主题：若均不兼容，屏蔽该 Theme 并尝试同组件其他候选 Theme；
    3. 减数量：若无兼容替代项，减少该组件最终选中的 Theme 数量；
    4. 留空：遍历全部候选仍不兼容时，该字段留空（绝不强行写入冲突内容）。
    """
    rng = random.Random(seed)
    by_component: dict[str, list[Theme]] = {}
    for theme in themes:
        by_component.setdefault(theme.component, []).append(theme)

    selected_themes: list[Theme] = []
    selected_field_values: dict[str, list[str]] = {}
    claims: list[PersonaClaim] = []
    conflict_log: list[str] = []

    def _current_merged() -> dict[str, str]:
        return {k: "；".join(dict.fromkeys(v)) for k, v in selected_field_values.items() if v}

    for component in schema:
        candidates = [
            t for t in by_component.get(component, [])
            if stats.support_rates.get(t.theme_id, 0.0) > 0
        ]
        if not candidates:
            continue

        spec = (component_specs or {}).get(component)
        is_single_val = (
            component in SINGLE_VALUED_FIELDS
            or (spec is not None and spec.value_type in ("single", "enum_binned"))
        )

        raw_want = target_counts.get(component, 0)
        # 若初始参考数量为 0 且存在兼容主题，优先补充 1 个；单值属性最多 1 个
        want = max(min_per_component, raw_want)
        if is_single_val:
            want = 1
        want = min(want, len(candidates))

        picked_for_comp: list[Theme] = []
        blocked_themes: set[str] = set()

        while len(picked_for_comp) < want:
            remaining = [
                t for t in candidates
                if t not in picked_for_comp and t.theme_id not in blocked_themes
            ]
            if not remaining:
                break
            trial_theme = _pick_theme(remaining, stats, selected_themes + picked_for_comp, rng, lambda_c)
            if trial_theme is None:
                break

            # Step 1: 换 Code — 遍历目标簇内当前 Theme 的候选 Code
            candidate_codes = _candidate_codes_in_cluster(trial_theme, stats.person_ids, codes_by_theme, rng)
            accepted_code: UniqueCode | None = None
            accepted_text = ""

            for code in candidate_codes:
                text = (code.description or code.canonical_name).strip()
                trial_fields = _current_merged()
                existing_list = list(selected_field_values.get(component, []))
                if is_single_val and existing_list:
                    continue
                trial_fields[component] = "；".join(dict.fromkeys(existing_list + [text]))
                # 同时检查主题名与正文是否与已选字段冲突
                if is_compatible(trial_fields) and is_compatible(
                    [t.name for t in selected_themes + picked_for_comp] + [trial_theme.name, text]
                ):
                    accepted_code = code
                    accepted_text = text
                    break
                conflict_log.append(
                    f"[换Code] 组件={component} 主题={trial_theme.name} 编码={code.canonical_name} 冲突已跳过"
                )

            if accepted_code is None:
                # Step 2: 换主题 — 当前 Theme 无兼容 Code，屏蔽并尝试同组件其他 Theme
                blocked_themes.add(trial_theme.theme_id)
                conflict_log.append(f"[换主题] 组件={component} 主题={trial_theme.name} 无兼容编码，切换候选主题")
                continue

            quote, person_id, support_type = _quote_for(accepted_code, stats.person_ids)
            picked_for_comp.append(trial_theme)
            selected_field_values.setdefault(component, []).append(accepted_text)
            claims.append(
                PersonaClaim(
                    field=component,
                    text=accepted_text,
                    theme_id=trial_theme.theme_id,
                    unique_code_id=accepted_code.unique_id,
                    initial_code_id=(
                        accepted_code.member_code_ids[0]
                        if accepted_code.member_code_ids
                        else accepted_code.unique_id
                    ),
                    quote=quote,
                    person_id=person_id,
                    support_type=support_type,
                    time_scope=accepted_code.time_scope,
                    condition=accepted_code.target_object,
                )
            )

        # Step 3 & Step 4: 若无法满足 want 则自然减少数量，若为 0 则字段留空（绝不强填冲突项！）
        if len(picked_for_comp) < want:
            if not picked_for_comp:
                conflict_log.append(f"[留空] 组件={component} 遍历全部候选均不兼容，遵循一致性优先原则留空")
            else:
                conflict_log.append(
                    f"[减数量] 组件={component} 目标={want} 实际兼容={len(picked_for_comp)}"
                )
        selected_themes.extend(picked_for_comp)

    merged_fields = _current_merged()
    # 冻结选材目标 T（供 S9 DP.R 信息完整性精确评估）
    frozen_targets = [t.theme_id for t in selected_themes]

    synthetic_name = ""
    if generate_synthetic_name:
        if role == "teacher":
            synthetic_name = _synthetic_teacher_name(merged_fields.get("title_rank", ""), name_index)
        else:
            synthetic_name = _SYNTHETIC_STUDENT_NAMES[name_index % len(_SYNTHETIC_STUDENT_NAMES)]

    fixed_layer, stable_layer, adaptive_layer = _split_layers(
        merged_fields, component_specs, synthetic_name=synthetic_name, role=role
    )
    behavior = _derive_behavior_params(merged_fields, role, rng)

    speaking_style = (
        merged_fields.get("advising_style")
        or merged_fields.get("questioning_style")
        or merged_fields.get("In Normal Situations")
        or ""
    )

    def _split_list(val: str) -> list[str]:
        if not val:
            return []
        return [x.strip() for x in val.replace("、", "；").split("；") if x.strip()]

    return Persona(
        persona_id=persona_id,
        cluster_id=stats.cluster_id,
        seed=seed,
        role=role,
        synthetic_name=synthetic_name,
        cluster_name=stats.cluster_name,
        schema_fields=[c for c in schema if c in merged_fields],
        required_fields=list(required_fields or []),
        adaptive_fields=list(adaptive_fields or []),
        fields=merged_fields,
        claims=claims,
        theme_ids=[t.theme_id for t in selected_themes],
        frozen_target_theme_ids=frozen_targets,
        code_ids=[c.unique_code_id for c in claims],
        fixed_layer=fixed_layer,
        stable_layer=stable_layer,
        adaptive_layer=adaptive_layer,
        behavior_params=behavior,
        speaking_style=speaking_style,
        negative_triggers=_split_list(merged_fields.get("negative_triggers", "")),
        positive_triggers=_split_list(merged_fields.get("positive_triggers", "")),
        reaction_chain=_split_list(merged_fields.get("reaction_chain", "")) or ["停顿", "缩短回答", "明确拒绝"],
        knowledge_boundary=_split_list(merged_fields.get("knowledge_boundary", "")),
        original_evidence_person_ids=sorted({c.person_id for c in claims if c.person_id}),
        conflict_audit_log=conflict_log,
    )


def verify_post_generation_distribution(
    personas: list[Persona],
    stats_list: list[ClusterStats],
    themes: list[Theme],
) -> dict[str, Any]:
    """S7 生成后群体分布核查：检查簇配额占比、主题使用频率、组件覆盖率与真实样本的贴合度。"""
    if not personas or not stats_list:
        return {"ok": True, "cluster_distribution": {}, "theme_l1_drift": 0.0}
    total = len(personas)
    by_cluster: dict[int, list[Persona]] = {}
    for p in personas:
        by_cluster.setdefault(p.cluster_id, []).append(p)

    cluster_check: dict[int, dict[str, Any]] = {}
    drifts: list[float] = []
    for s in stats_list:
        members = by_cluster.get(s.cluster_id, [])
        gen_prop = len(members) / total
        prop_diff = abs(gen_prop - s.proportion)
        # 计算簇内主题使用率与真实支持率 r_{g,t} 的平均绝对偏差（仅在已生成簇计算）
        theme_diffs: list[float] = []
        if members:
            for t in themes:
                real_r = s.support_rates.get(t.theme_id, 0.0)
                gen_r = sum(1 for p in members if t.theme_id in p.theme_ids) / len(members)
                if real_r > 0 or gen_r > 0:
                    theme_diffs.append(abs(gen_r - real_r))
        mean_drift = sum(theme_diffs) / len(theme_diffs) if theme_diffs else 0.0
        drifts.append(mean_drift)
        cluster_check[s.cluster_id] = {
            "cluster_name": s.cluster_name,
            "generated_count": len(members),
            "generated_proportion": round(gen_prop, 4),
            "real_proportion": round(s.proportion, 4),
            "proportion_abs_diff": round(prop_diff, 4),
            "mean_theme_rate_abs_diff": round(mean_drift, 4),
        }

    avg_drift = sum(drifts) / len(drifts) if drifts else 0.0
    return {
        "total_personas": total,
        "cluster_distribution": cluster_check,
        "mean_theme_rate_abs_diff": round(avg_drift, 4),
        "ok": avg_drift <= 0.45,
    }
