"""Context-Aware Dynamic Mentor Recommender for Roundtable Dialogue (v3.2.0).

Analyzes the student's latest utterance, session memory ledger, 4D emotion profile, and compound
query facets to recommend the best-matching mentors who are NOT yet seated at the roundtable —
each accompanied by multiple simultaneous, human-readable recommendation reasons so the frontend
can display all reasons expanded and let the user invite the mentor into the 3D roundtable in 1 click.
"""
from __future__ import annotations

import re
from typing import Any, Iterable

_SIGNAL_RULES: tuple[tuple[str, str, re.Pattern[str], tuple[str, ...]], ...] = (
    (
        "pathway_tradeoff",
        "升学路径权衡",
        re.compile(r"考研|出国|留学|秋招|就业|工作|读博|跨考|二战|还是|权衡|选择|专升本"),
        ("路径", "升学", "考研", "跨考", "推免", "读博", "规划", "就业", "出国"),
    ),
    (
        "school_positioning",
        "院校与专业定位",
        re.compile(r"985|211|双非|华五|清北|C9|学校|院校|择校|专业|绩点|GPA|均分|排名|保底|冲刺|职业技术|大专|本科"),
        ("院校", "定位", "条件", "梯度", "名校", "择校", "专业", "门槛", "985", "211"),
    ),
    (
        "research_interview",
        "科研复试与套磁",
        re.compile(r"科研|论文|项目|复试|面试|套磁|导师|实验室|夏令营|算法|机试|竞赛|简历"),
        ("科研", "复试", "导师", "项目", "面试", "套磁", "经历", "论文", "学术"),
    ),
    (
        "progress_timeline",
        "复习进度与材料节点",
        re.compile(r"时间|进度|计划|安排|复习|备考|节点|截止|材料|报名|网报|408|数学|英语|大一|大二|大三|大四|来得及"),
        ("进度", "材料", "任务", "节点", "节奏", "安排", "计划", "报考", "时间"),
    ),
    (
        "emotion_support",
        "情绪减压与节奏梳理",
        re.compile(r"焦虑|迷茫|崩溃|害怕|担心|压力|失落|难受|烦躁|没底|怕考不上|太难"),
        ("温和", "耐心", "克制", "拆解", "节奏", "鼓励", "稳健", "减压"),
    ),
)

_ROLE_AFFINITY_BONUS: dict[str, tuple[str, ...]] = {
    "PathwayStrategyAgent": ("pathway_tradeoff",),
    "AcademicPositioningAgent": ("school_positioning",),
    "CompetencyCoachingAgent": ("research_interview",),
    "TopicSupervisorAgent": ("progress_timeline",),
}


def _bigrams(text: str) -> set[str]:
    clean = re.sub(r"\s+", "", text or "")
    if len(clean) < 2:
        return set(clean)
    return {clean[i : i + 2] for i in range(len(clean) - 1)}


def _mentor_to_dict(item: Any) -> dict[str, Any]:
    if isinstance(item, dict):
        return {
            "role_id": str(item.get("role_id") or item.get("persona_id") or ""),
            "cn_name": str(item.get("cn_name") or item.get("synthetic_name") or item.get("name") or ""),
            "short_name": str(item.get("short_name") or item.get("synthetic_name") or item.get("cn_name") or ""),
            "focus": str(item.get("focus") or item.get("cluster_name") or ""),
            "speaking_style": str(item.get("speaking_style") or ""),
            "is_custom": bool(item.get("is_custom", False)),
            "source": str(item.get("source") or "core"),
        }
    return {
        "role_id": str(getattr(item, "role_id", "") or ""),
        "cn_name": str(getattr(item, "cn_name", "") or ""),
        "short_name": str(getattr(item, "short_name", "") or getattr(item, "cn_name", "") or ""),
        "focus": str(getattr(item, "focus", "") or ""),
        "speaking_style": str(getattr(item, "speaking_style", "") or ""),
        "is_custom": bool(getattr(item, "is_custom", False)),
        "source": str(getattr(item, "source", "core") or "core"),
    }


def recommend_mentors_for_dialogue(
    message: str,
    *,
    available_mentors: Iterable[Any],
    seated_mentor_ids: Iterable[str] = (),
    emotion_4d: dict[str, Any] | None = None,
    query_decomposition: dict[str, Any] | None = None,
    context_memory: dict[str, Any] | None = None,
    top_k: int = 3,
    include_seated: bool = False,
) -> dict[str, Any]:
    """Recommend unseated mentors whose expertise & style best complement the user's current dialogue."""
    raw = (message or "").strip()
    seated_set = {str(x) for x in seated_mentor_ids if x}
    pool = [_mentor_to_dict(m) for m in available_mentors]
    pool = [m for m in pool if m["role_id"]]

    if not raw or not pool:
        return {
            "triggered": False,
            "query_signals": [],
            "recommended_mentors": [],
        }

    # Combine message + lightweight context cues for lexical & rule signal extraction
    ctx_bits: list[str] = [raw]
    if isinstance(context_memory, dict):
        for k in ("background_school", "school_tier", "major", "target_major"):
            val = context_memory.get(k)
            if val:
                ctx_bits.append(str(val))
        for k in ("target_schools", "target_tier_groups", "research_topics"):
            vals = context_memory.get(k) or []
            if isinstance(vals, list):
                ctx_bits.extend(str(v) for v in vals[:3])
    full_query = " ".join(ctx_bits)
    q_bg = _bigrams(full_query)

    # Detect active signals from user dialogue
    hit_signals: list[tuple[str, str, tuple[str, ...]]] = []
    for sig_id, sig_label, pattern, mentor_cues in _SIGNAL_RULES:
        if pattern.search(full_query):
            hit_signals.append((sig_id, sig_label, mentor_cues))

    # Add emotion trigger signal from 4D engine when active
    emo_dom = str((emotion_4d or {}).get("dominant") or "neutral") if isinstance(emotion_4d, dict) else "neutral"
    emo_cn = str((emotion_4d or {}).get("dominant_cn") or "") if isinstance(emotion_4d, dict) else ""
    emo_triggered = bool((emotion_4d or {}).get("triggered")) and emo_dom != "neutral"
    if emo_triggered and not any(s[0] == "emotion_support" for s in hit_signals):
        hit_signals.append(("emotion_support", f"情绪支持({emo_cn})", ("温和", "耐心", "克制", "拆解", "稳健", "清晰")))

    # Detect compound multi-facet signals
    is_compound = bool(isinstance(query_decomposition, dict) and query_decomposition.get("is_compound"))
    has_advisor_q = bool(isinstance(query_decomposition, dict) and query_decomposition.get("target_advisors"))
    if has_advisor_q and not any(s[0] == "research_interview" for s in hit_signals):
        hit_signals.append(("research_interview", "导师与科研方向匹配", ("科研", "复试", "导师", "项目", "套磁")))

    query_signals = [label for _, label, _ in hit_signals]
    if is_compound and "复合多议题并行" not in query_signals:
        query_signals.append("复合多议题并行")

    # Determine which core signals are already covered by seated mentors (so missing roles get a complementarity boost!)
    seated_covered_sigs: set[str] = set()
    for m in pool:
        if m["role_id"] in seated_set:
            for sig_id in _ROLE_AFFINITY_BONUS.get(m["role_id"], ()):
                seated_covered_sigs.add(sig_id)

    scored: list[dict[str, Any]] = []
    for m in pool:
        already_seated = m["role_id"] in seated_set
        if already_seated and not include_seated:
            continue

        haystack = f"{m['cn_name']} {m['short_name']} {m['focus']} {m['speaking_style']}"
        m_bg = _bigrams(haystack)
        lex_sim = (len(q_bg & m_bg) / max(1, min(len(q_bg), len(m_bg)))) if (q_bg and m_bg) else 0.0

        score = 0.28 + 0.34 * min(1.0, lex_sim * 2.2)
        reasons: list[dict[str, Any]] = []

        # 1) Direct role affinity & coverage gap complementarity
        affinities = _ROLE_AFFINITY_BONUS.get(m["role_id"], ())
        for sig_id, sig_label, mentor_cues in hit_signals:
            cue_hits = [c for c in mentor_cues if c in haystack]
            direct_aff = sig_id in affinities
            if direct_aff or cue_hits:
                is_gap_fill = not already_seated and sig_id not in seated_covered_sigs
                bonus = (0.24 if direct_aff else 0.14) + (0.12 if is_gap_fill else 0.0)
                score += bonus
                reasons.append({
                    "dimension": "席位缺口补位" if is_gap_fill else "议题专长命中",
                    "detail": (
                        f"当前对话涉及「{sig_label}」，"
                        + (f"现有圆桌尚缺此分工，「{m['short_name']}」专注：{m['focus'][:36]}" if is_gap_fill else f"精准契合其专长（{'/'.join(cue_hits[:3]) or sig_label}）")
                    ),
                    "weight": round(bonus, 3),
                })

        # 2) Emotion / communication style fit
        if m["speaking_style"]:
            if emo_triggered and emo_dom in {"fear", "sadness", "anger"}:
                if any(w in m["speaking_style"] for w in ("克制", "客观", "直接", "结构", "清晰", "稳健", "核对")):
                    score += 0.12
                    reasons.append({
                        "dimension": "情绪与风格契合",
                        "detail": f"面对当前「{emo_cn}」状态，其风格（{m['speaking_style'][:34]}）有助于给出清晰落地标准",
                        "weight": 0.12,
                    })
            elif not reasons and lex_sim > 0.05:
                reasons.append({
                    "dimension": "语义视角互补",
                    "detail": f"其关注点「{m['focus'][:36] or m['cn_name']}」可为当前对话补充第二视角",
                    "weight": round(lex_sim, 3),
                })

        # 3) Compound query extra-perspective boost
        if is_compound and not already_seated and len(reasons) >= 1:
            score += 0.08
            reasons.append({
                "dimension": "复合问题并行",
                "detail": "本轮属于多目标复合咨询，引入该导师可与其他席位并行拆解不同子问题",
                "weight": 0.08,
            })

        if not reasons:
            reasons.append({
                "dimension": "圆桌视角拓展",
                "detail": f"擅长「{m['focus'][:36] or m['cn_name']}」，可丰富圆桌讨论维度",
                "weight": 0.08,
            })

        match_pct = round(min(98.5, max(52.0, score * 100.0)), 1)
        scored.append({
            **m,
            "match_score": match_pct,
            "already_seated": already_seated,
            "reasons": reasons[:4],
        })

    scored.sort(key=lambda x: (-x["match_score"], x["already_seated"], x["role_id"]))
    picked = scored[: max(1, int(top_k))]
    return {
        "triggered": bool(picked),
        "query_signals": query_signals[:5],
        "recommended_mentors": picked,
    }
