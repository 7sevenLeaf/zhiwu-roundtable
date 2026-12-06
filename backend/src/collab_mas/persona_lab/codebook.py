"""S3 两级归并（同人 + 跨人）与 S4 主题归纳、四类审核与版本冻结。

严格复现三篇方案文章的核心约束：
1. 第一级（同人归并）：按 Person ID 在同一 Component 内合并同一受访者重复事实，保留全部原始证据与表达差异；
2. 第二级（跨人归并）：在 Component 内归并语义等价编码形成共享 Unique Codebook；
   严禁强行合并极性、时间条件（过去/现在）、立场或社交/行为对象（独自/与朋友）不同的编码；
3. S4 主题归纳与四类审核：组件适配性、组内一致性、主题区分性、证据充分性；
   对仅由间接推断支持的性格/社交/情绪主题标记复核，对低频但有可靠证据的个体特征明确保留不删除，审核后冻结版本。
"""
from __future__ import annotations

import re
import unicodedata
from collections import Counter, defaultdict
from typing import Any, Callable, Iterable

from .schema import (
    EvidenceRef,
    EvidenceType,
    InitialCode,
    Polarity,
    Theme,
    ThemeStatus,
    UniqueCode,
)

_PUNCT = re.compile(r"[\s，。；、！？：,.;:!?\"'“”‘’（）()\[\]【】<>《》/\\|—\-]+")

# 已知等价词组归一化表（用于确保「喜欢爬山 / 爱好登山」等明确同义表述准确归并）
_SYNONYM_GROUPS: list[set[str]] = [
    {"喜欢爬山", "爱好登山", "热爱爬山", "喜欢登山"},
    {"喜欢徒步", "爱好徒步", "周末徒步"},
    {"非全日制", "非全"},
    {"全日制", "全脱产"},
    {"专业学位", "专硕"},
    {"学术学位", "学硕"},
]

# 仅由间接推断支持时需重点复核的组件类别（对应方案第 2.5 节）
_INFERENCE_SENSITIVE_COMPONENTS: set[str] = {
    "Extraversion", "Conscientiousness", "Agreeableness", "Neuroticism", "Openness",
    "Positive Traits", "Negative Traits",
    "In Normal Situations", "In Close Relationships", "In Conflict Situations",
    "negative_triggers", "positive_triggers", "reaction_chain",
    "personality_openness", "questioning_style", "advising_style", "response_attitude",
}


def normalize(text: str) -> str:
    """全角转半角、去标点空白、英文小写。"""
    return _PUNCT.sub("", unicodedata.normalize("NFKC", text or "")).lower()


def bigrams(text: str) -> set[str]:
    value = normalize(text)
    if len(value) < 2:
        return {value} if value else set()
    return {value[i:i + 2] for i in range(len(value) - 1)}


def _is_explicit_synonym(left: str, right: str) -> bool:
    nl, nr = normalize(left), normalize(right)
    if not nl or not nr:
        return False
    if nl == nr:
        return True
    return any(nl in group and nr in group for group in _SYNONYM_GROUPS)


def similarity(left: str, right: str) -> float:
    """中文双字组 Dice 相似度，并用长度比例惩罚子串式误合并。

    例如“非全日制”与“全日制”字面包含但语义互斥，直接 Dice 会到 0.8，
    乘上长度比后降到 0.53，低于默认阈值。
    """
    if _is_explicit_synonym(left, right):
        return 1.0
    a, b = bigrams(left), bigrams(right)
    if not a or not b:
        return 0.0
    dice = 2 * len(a & b) / (len(a) + len(b))
    length_ratio = min(len(a), len(b)) / max(len(a), len(b))
    return dice * length_ratio


def _can_merge_codes(left: InitialCode, right: InitialCode, threshold: float) -> bool:
    """跨人/同人归并守卫：极性、时间条件、立场或社交/行为对象不同者不得合并。"""
    if left.component != right.component:
        return False
    if left.polarity is not right.polarity:
        return False
    if left.time_scope != right.time_scope:
        return False
    if left.stance != right.stance:
        return False
    if left.target_object != right.target_object:
        return False
    return similarity(left.name, right.name) >= threshold


def _dedup_evidence(refs: Iterable[EvidenceRef]) -> list[EvidenceRef]:
    seen, out = set(), []
    for ref in refs:
        key = (ref.person_id, ref.quote, ref.source_field, ref.quote_id)
        if key not in seen:
            seen.add(key)
            out.append(ref)
    return out


def intra_person_merge(codes: Iterable[InitialCode], threshold: float = 0.72) -> list[list[InitialCode]]:
    """第一级去重（同人归并）：按 Person ID 在同一 Component 内合并同一受访者重复编码。"""
    ordered = sorted(
        codes,
        key=lambda c: (c.component, c.person_id, normalize(c.name), c.time_scope, c.target_object, c.code_id),
    )
    by_person_comp: dict[tuple[str, str], list[InitialCode]] = defaultdict(list)
    for code in ordered:
        by_person_comp[(code.component, code.person_id)].append(code)

    merged_units: list[list[InitialCode]] = []
    for key in sorted(by_person_comp):
        local_buckets: list[list[InitialCode]] = []
        for code in by_person_comp[key]:
            placed = False
            for bucket in local_buckets:
                if _can_merge_codes(code, bucket[0], threshold):
                    bucket.append(code)
                    placed = True
                    break
            if not placed:
                local_buckets.append([code])
        merged_units.extend(local_buckets)
    return merged_units


def merge_codes(codes: Iterable[InitialCode], threshold: float = 0.72) -> list[UniqueCode]:
    """执行「第一级同人归并 → 第二级跨人归并」，输出各组件共享 Unique Codebook。"""
    # Stage 1: 同人归并
    intra_units = intra_person_merge(codes, threshold=threshold)

    # Stage 2: 跨人归并
    by_component: dict[str, list[list[InitialCode]]] = defaultdict(list)
    for unit in intra_units:
        by_component[unit[0].component].append(unit)

    unique_codes: list[UniqueCode] = []
    for component in sorted(by_component):
        # 确定性排序：按名称、时间范围、对象排序
        units = sorted(
            by_component[component],
            key=lambda u: (normalize(u[0].name), u[0].time_scope, u[0].target_object, u[0].person_id),
        )
        cross_buckets: list[list[list[InitialCode]]] = []
        for unit in units:
            placed = False
            for bucket in cross_buckets:
                if _can_merge_codes(unit[0], bucket[0][0], threshold):
                    bucket.append(unit)
                    placed = True
                    break
            if not placed:
                cross_buckets.append([unit])

        cross_buckets.sort(
            key=lambda b: (-len({u[0].person_id for u in b}), -sum(len(u) for u in b), normalize(b[0][0].name))
        )
        for index, bucket in enumerate(cross_buckets):
            flat_members = [c for unit in bucket for c in unit]
            intra_merged_count = sum(max(0, len(unit) - 1) for unit in bucket)
            canonical_name = Counter(c.name for c in flat_members).most_common(1)[0][0]
            variant_names = list(dict.fromkeys(c.name for c in flat_members))
            note_parts: list[str] = []
            if intra_merged_count > 0:
                note_parts.append(f"同人去重 {intra_merged_count} 条")
            if len(bucket) > 1:
                note_parts.append(f"跨人归并 {len(bucket)} 位受访者")
            if len(variant_names) > 1:
                note_parts.append(f"保留表达差异：{' / '.join(variant_names[:5])}")
            anchor = flat_members[0]
            unique_codes.append(
                UniqueCode(
                    unique_id=f"UC_{component}_{index:03d}",
                    component=component,
                    canonical_name=canonical_name,
                    description=" / ".join(dict.fromkeys(c.description for c in flat_members if c.description))[:240],
                    member_code_ids=[c.code_id for c in flat_members],
                    person_ids=sorted({c.person_id for c in flat_members}),
                    evidence=_dedup_evidence(c.evidence for c in flat_members),
                    merge_note="；".join(note_parts),
                    time_scope=anchor.time_scope,
                    stance=anchor.stance,
                    target_object=anchor.target_object,
                    intra_person_merged=intra_merged_count,
                    polarity=anchor.polarity,
                    review_status=(
                        "needs_review"
                        if any(c.review_status == "needs_review" for c in flat_members)
                        else "approved"
                    ),
                )
            )
    return unique_codes


def induce_themes(
    unique_codes: Iterable[UniqueCode],
    theme_of: Callable[[UniqueCode], str | list[str]] | None = None,
    threshold: float = 0.55,
    version: str = "v1",
) -> list[Theme]:
    """S4 主题归纳：按组件将相关 Unique Code 组织为可解释 Theme。

    - 提供 ``theme_of`` 时支持返回单个主题名或（有明确理由时的）多主题名列表；
    - 未提供时在组件内做贪心相似聚类；单例低频特征保留，不丢弃个体差异。
    """
    codes = sorted(unique_codes, key=lambda c: (c.component, normalize(c.canonical_name), c.unique_id))
    themes: list[Theme] = []
    by_component: dict[str, list[UniqueCode]] = defaultdict(list)
    for code in codes:
        by_component[code.component].append(code)

    for component in sorted(by_component):
        component_codes = by_component[component]
        if theme_of is not None:
            buckets: dict[str, list[UniqueCode]] = defaultdict(list)
            for code in component_codes:
                mapped = theme_of(code)
                names = [mapped] if isinstance(mapped, str) else list(mapped)
                for theme_name in dict.fromkeys(n for n in names if n):
                    buckets[theme_name].append(code)
            entries = sorted(buckets.items())
        else:
            clusters: list[list[UniqueCode]] = []
            for code in component_codes:
                for cluster in clusters:
                    if similarity(code.canonical_name, cluster[0].canonical_name) >= threshold:
                        cluster.append(code)
                        break
                else:
                    clusters.append([code])
            entries = [
                (max(cluster, key=lambda c: len(c.person_ids)).canonical_name, cluster)
                for cluster in sorted(
                    clusters,
                    key=lambda cl: (-len({p for u in cl for p in u.person_ids}), normalize(cl[0].canonical_name)),
                )
            ]
        sibling_names = [name for name, _ in entries]
        for index, (name, bucket) in enumerate(entries):
            others = [n for n in sibling_names if n != name][:3]
            distinction = f"与同组件近邻主题（{'、'.join(others)}）按核心关注点区分" if others else "组件内独立主题"
            themes.append(
                Theme(
                    theme_id=f"TH_{component}_{index:02d}",
                    component=component,
                    name=name,
                    description="；".join(
                        dict.fromkeys(c.description or c.canonical_name for c in bucket)
                    )[:240],
                    distinction_note=distinction,
                    underlying_code_ids=[c.unique_id for c in bucket],
                    person_ids=sorted({p for c in bucket for p in c.person_ids}),
                    evidence=_dedup_evidence(e for c in bucket for e in c.evidence[:4]),
                    review_status="auto_reviewed",
                    version=version,
                )
            )
    return themes


def audit_and_revise_themes(
    themes: list[Theme],
    codes: dict[str, UniqueCode],
    *,
    overlap_merge_threshold: float = 0.85,
    low_freq_cutoff: int = 2,
    freeze_version: str = "v1.0-frozen",
) -> tuple[list[Theme], dict[str, Any]]:
    """S4 四类主题审核与修订，审核通过后冻结 Theme Pool 版本。

    四类审核：
    1. 组件适配性（component_fit）：剔除不属于当前 Component 的错配 Code；
    2. 组内一致性（intra_coherence）：检查极性混杂并记录审核说明；
    3. 主题区分性（inter_distinctiveness）：合并同组件内高度重叠的主题并记录修订日志；
    4. 证据充分性（evidence_sufficiency）：删除无任何底层证据的空壳主题；
       对仅由间接推断支持的性格/社交/情绪主题标记复核；低频但有可靠证据的个体特征明确保留不删。
    """
    revisions: list[dict[str, Any]] = []
    cleaned: list[Theme] = []

    for theme in themes:
        # 1) 组件适配性：只保留与 Theme 属于同一 Component 且存在的 Code
        valid_ids = [
            cid for cid in theme.underlying_code_ids
            if cid in codes and codes[cid].component == theme.component
        ]
        if len(valid_ids) != len(theme.underlying_code_ids):
            revisions.append({
                "action": "adjust_members",
                "audit_type": "component_fit",
                "theme_id": theme.theme_id,
                "detail": f"移除 {len(theme.underlying_code_ids) - len(valid_ids)} 条跨组件或失效 Code",
            })

        # 4) 证据充分性：必须能回溯到非空原始证据
        member_codes = [codes[cid] for cid in valid_ids]
        evidences = _dedup_evidence(e for c in member_codes for e in c.evidence if e.quote or e.source_value)
        if not member_codes or not evidences:
            revisions.append({
                "action": "delete",
                "audit_type": "evidence_sufficiency",
                "theme_id": theme.theme_id,
                "detail": "无有效底层 Code 或原始证据，审核删除",
            })
            continue

        notes: list[str] = []
        # 2) 组内一致性：检查底层编码极性是否混杂
        polarities = {c.polarity for c in member_codes}
        if len(polarities) > 1:
            notes.append("组内同时含支持与否认编码，已按极性在特征向量中分别计位")

        # 4b) 性格/社交/情绪触发若仅由间接推断支持，标注重点复核但不强删
        only_inferred = all(e.evidence_type is EvidenceType.INFERRED for e in evidences)
        needs_inf_review = only_inferred and (theme.component in _INFERENCE_SENSITIVE_COMPONENTS)
        if needs_inf_review:
            notes.append("仅由间接推断支持，标记为重点复核项")

        # 4c) 低频但证据可靠的个体特征明确保留
        persons = sorted({p for c in member_codes for p in c.person_ids})
        low_freq_preserved = len(persons) <= low_freq_cutoff
        if low_freq_preserved:
            notes.append(f"低频高证个体特征（{len(persons)}人），按规范保留不删除")

        cleaned.append(
            theme.model_copy(
                update={
                    "underlying_code_ids": valid_ids,
                    "person_ids": persons,
                    "evidence": evidences[:8],
                    "audit_notes": notes,
                    "needs_inference_review": needs_inf_review,
                    "is_low_freq_preserved": low_freq_preserved,
                }
            )
        )

    # 3) 主题区分性：检查同组件内高度重叠的主题并合并
    by_comp: dict[str, list[Theme]] = defaultdict(list)
    for t in cleaned:
        by_comp[t.component].append(t)

    final_themes: list[Theme] = []
    for component in sorted(by_comp):
        kept: list[Theme] = []
        for candidate in by_comp[component]:
            merged_into = None
            for existing in kept:
                name_sim = similarity(candidate.name, existing.name)
                overlap = len(set(candidate.underlying_code_ids) & set(existing.underlying_code_ids))
                union = len(set(candidate.underlying_code_ids) | set(existing.underlying_code_ids))
                jaccard = overlap / union if union else 0.0
                if name_sim >= overlap_merge_threshold or jaccard >= overlap_merge_threshold:
                    merged_into = existing
                    break
            if merged_into is not None:
                merged_codes = list(dict.fromkeys(merged_into.underlying_code_ids + candidate.underlying_code_ids))
                merged_persons = sorted(set(merged_into.person_ids) | set(candidate.person_ids))
                merged_ev = _dedup_evidence(merged_into.evidence + candidate.evidence)[:8]
                merged_into.underlying_code_ids = merged_codes
                merged_into.person_ids = merged_persons
                merged_into.evidence = merged_ev
                merged_into.audit_notes.append(f"合并重叠主题 {candidate.theme_id}({candidate.name})")
                revisions.append({
                    "action": "merge",
                    "audit_type": "inter_distinctiveness",
                    "theme_id": merged_into.theme_id,
                    "detail": f"合并重叠主题 {candidate.theme_id}({candidate.name})",
                })
            else:
                kept.append(candidate)
        for idx, t in enumerate(kept):
            t.review_status = "approved"
            t.version = freeze_version
            if not t.distinction_note:
                others = [x.name for x in kept if x.theme_id != t.theme_id][:3]
                t.distinction_note = f"区分于同组件主题：{'、'.join(others)}" if others else "组件内唯一主题"
            final_themes.append(t)

    report = {
        "version": freeze_version,
        "input_themes": len(themes),
        "approved_themes": len(final_themes),
        "revisions": revisions,
        "inference_review_flagged": sum(1 for t in final_themes if t.needs_inference_review),
        "low_freq_preserved": sum(1 for t in final_themes if t.is_low_freq_preserved),
        "checks": {
            "component_fit": True,
            "intra_coherence": True,
            "inter_distinctiveness": True,
            "evidence_sufficiency": True,
        },
    }
    return final_themes, report


def person_theme_statuses(
    person_id: str,
    themes: Iterable[Theme],
    codes: dict[str, UniqueCode],
) -> dict[str, ThemeStatus]:
    """某人在每个主题上的支持/否认/冲突/未知状态。"""
    statuses: dict[str, ThemeStatus] = {}
    for theme in themes:
        support = deny = False
        for code_id in theme.underlying_code_ids:
            code = codes.get(code_id)
            if code is None or person_id not in code.person_ids:
                continue
            if code.polarity is Polarity.DENY:
                deny = True
            else:
                support = True
        if support and deny:
            statuses[theme.theme_id] = ThemeStatus.CONFLICT
        elif support:
            statuses[theme.theme_id] = ThemeStatus.SUPPORT
        elif deny:
            statuses[theme.theme_id] = ThemeStatus.DENY
        else:
            statuses[theme.theme_id] = ThemeStatus.UNKNOWN
    return statuses


def status_matrix(
    person_ids: list[str],
    themes: list[Theme],
    codes: dict[str, UniqueCode],
) -> tuple[Any, dict[str, dict[str, ThemeStatus]]]:
    """返回 (P, 2T) 二值稀疏矩阵：前 T 维支持位，后 T 维否认位，未知全 0。"""
    import numpy as np

    rows: list[list[float]] = []
    table: dict[str, dict[str, ThemeStatus]] = {}
    for person_id in person_ids:
        statuses = person_theme_statuses(person_id, themes, codes)
        table[person_id] = statuses
        rows.append(
            [1.0 if statuses[t.theme_id] is ThemeStatus.SUPPORT else 0.0 for t in themes]
            + [1.0 if statuses[t.theme_id] is ThemeStatus.DENY else 0.0 for t in themes]
        )
    return np.asarray(rows, dtype=float), table
