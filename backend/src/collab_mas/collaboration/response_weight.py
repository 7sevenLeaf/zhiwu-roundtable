"""Dynamic 1x–4x Mentor Context & Token Budget Allocator driven by Response Weight.

Grounded in TALE: Token-Budget-Aware LLM Reasoning (Han et al., Findings of ACL 2025, arXiv:2412.18547):
  - Estimates per-mentor turn importance (`response_weight` in [0.0, 1.0]) BEFORE generation
    using 5 transparent factors:
      1. complexity_score       (query length, compound sub-intents, multi-school/advisor/topic breadth)
      2. stakes_score           (school tier-gap, GPA/rank boundary pressure, high-stakes track tradeoffs, open conflicts)
      3. role_centrality_score  (alignment between mentor specialty and primary query facet / arbitration round)
      4. evidence_richness_score (available KB/WEB evidence & verified official facts to synthesize)
      5. empathy_load_score     (empathy & causal appraisal depth required to keep tone coherent)
  - Maps `response_weight` onto 4 discrete scaling tiers (1x / 2x / 3x / 4x) expanding:
      * max_context_tokens: 2048 -> 4096 -> 6144 -> 8192
      * max_new_tokens:      240 ->  480 ->  720 ->  960
      * max_evidence_docs:     3 ->    5 ->    7 ->   10
      * history_turns:         2 ->    4 ->    6 ->   10
      * peer_chars:          110 ->  190 ->  280 ->  420
  - High-weight max-out rule: whenever `response_weight >= 0.78` or critical multi-mentor
    conflict arbitration / extreme tier-gap complex deliberation occurs, the mentor's context
    and generation budget is automatically MAXED OUT to 4x (`拉满`).
"""
from __future__ import annotations

import re
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field

TierMultiplier = Literal[1, 2, 3, 4]

TIER_CONFIGS: dict[int, dict[str, Any]] = {
    1: {
        "tier_label": "1x_compact",
        "max_context_tokens": 2048,
        "max_new_tokens": 240,
        "target_char_range": (95, 160),
        "max_evidence_docs": 3,
        "evidence_snippet_chars": 140,
        "history_turns": 2,
        "peer_chars": 110,
    },
    2: {
        "tier_label": "2x_standard",
        "max_context_tokens": 4096,
        "max_new_tokens": 480,
        "target_char_range": (140, 240),
        "max_evidence_docs": 5,
        "evidence_snippet_chars": 220,
        "history_turns": 4,
        "peer_chars": 190,
    },
    3: {
        "tier_label": "3x_extended",
        "max_context_tokens": 6144,
        "max_new_tokens": 720,
        "target_char_range": (200, 340),
        "max_evidence_docs": 7,
        "evidence_snippet_chars": 320,
        "history_turns": 6,
        "peer_chars": 280,
    },
    4: {
        "tier_label": "4x_maxed",
        "max_context_tokens": 8192,
        "max_new_tokens": 960,
        "target_char_range": (260, 480),
        "max_evidence_docs": 10,
        "evidence_snippet_chars": 480,
        "history_turns": 10,
        "peer_chars": 420,
    },
}

_HIGH_STAKES_RE = re.compile(
    r"跨考|二战|三战|辞职|脱产|直博|读博|出国|留学|夏令营|预推免|保研|同等学力|专升本|大专|专科|调剂|止损|两手准备|双线|换方向|换导师|拜入|套磁"
)
_COMPARISON_RE = re.compile(r"还是|对比|权衡|区别|怎么选|哪个更|优劣|性价比|取舍|保底|冲刺|梯度")
_PLANNING_DEPTH_RE = re.compile(r"时间线|清单|规划|阶段|方案|策略|路线|全流程|复盘|备考计划|节奏")

_ROLE_TOPIC_CENTRALITY: dict[str, set[str]] = {
    "PathwayStrategyAgent": {"pathway", "preparation"},
    "AcademicPositioningAgent": {"positioning", "recommendation"},
    "CompetencyCoachingAgent": {"advisor", "preparation", "recommendation"},
    "TopicSupervisorAgent": {"preparation", "pathway", "advisor"},
    "ApplicationProgressAgent": {"preparation", "pathway", "advisor"},
}

_ROLE_KEYWORD_HINTS: dict[str, re.Pattern[str]] = {
    "PathwayStrategyAgent": re.compile(r"考研|保研|推免|出国|就业|学硕|专硕|直博|路径|权衡|二战|跨考"),
    "AcademicPositioningAgent": re.compile(r"学校|院校|梯度|定位|985|211|华五|清北|双非|专科|分数线|报录比|推免占比|冲刺|保底"),
    "CompetencyCoachingAgent": re.compile(r"科研|论文|导师|套磁|机试|复试|408|项目|实验室|rag|算法|竞赛"),
    "TopicSupervisorAgent": re.compile(r"时间线|清单|计划|夏令营|预推免|材料|节奏|截止|周|月|止损|进度"),
    "ApplicationProgressAgent": re.compile(r"时间线|清单|计划|夏令营|预推免|材料|节奏|截止|周|月|止损|进度"),
}


def _clamp01(v: float) -> float:
    return round(max(0.0, min(1.0, float(v))), 4)


class ResponseWeightBreakdown(BaseModel):
    """5-factor interpretable breakdown of a mentor turn's response weight."""

    model_config = ConfigDict(extra="forbid")

    complexity_score: float = Field(ge=0.0, le=1.0)
    stakes_score: float = Field(ge=0.0, le=1.0)
    role_centrality_score: float = Field(ge=0.0, le=1.0)
    evidence_richness_score: float = Field(ge=0.0, le=1.0)
    empathy_load_score: float = Field(ge=0.0, le=1.0)


class ResponseBudgetPlan(BaseModel):
    """TALE-style per-mentor dynamic context & generation budget (1x to 4x)."""

    model_config = ConfigDict(extra="forbid")

    role_id: str
    round_index: int = 1
    response_weight: float = Field(ge=0.0, le=1.0)
    tier_multiplier: TierMultiplier = 1
    tier_label: str = "1x_compact"
    maxed_out: bool = False
    max_out_reason: str = ""
    max_context_tokens: int = 2048
    max_new_tokens: int = 240
    target_char_range: tuple[int, int] = (95, 160)
    max_evidence_docs: int = 3
    evidence_snippet_chars: int = 140
    history_turns: int = 2
    peer_chars: int = 110
    breakdown: ResponseWeightBreakdown
    rationale: str = ""


class ResponseWeightEvaluator:
    """Computes `response_weight` and maps each mentor turn to 1x / 2x / 3x / 4x context budgets."""

    MAX_OUT_WEIGHT_THRESHOLD: float = 0.75
    TIER_3_THRESHOLD: float = 0.54
    TIER_2_THRESHOLD: float = 0.28

    def evaluate(
        self,
        *,
        role_id: str,
        query: str,
        topic: str | None = None,
        round_index: int = 1,
        panel_index: int = 0,
        evidence_count: int = 0,
        facts_count: int = 0,
        open_conflicts_count: int = 0,
        query_decomposition: dict[str, Any] | None = None,
        context_memory: dict[str, Any] | None = None,
        tier_gap_level: int = 0,
        empathy_score: float = 0.0,
        empathy_triggered: bool = False,
        history_turns_available: int = 0,
    ) -> ResponseBudgetPlan:
        q = (query or "").strip()
        decomp = query_decomposition if isinstance(query_decomposition, dict) else {}
        ctx = context_memory if isinstance(context_memory, dict) else {}

        # 1) Complexity score: length + compound sub-intents + multi-entity breadth + comparison/planning depth
        q_len_score = min(1.0, len(q) / 110.0)
        is_compound = bool(decomp.get("is_compound"))
        neg_count = len(decomp.get("negated_schools") or []) + len(ctx.get("excluded_schools") or [])
        target_count = len(decomp.get("active_target_schools") or []) + len(ctx.get("target_tier_groups") or [])
        advisor_count = len(decomp.get("target_advisors") or [])
        research_count = len(decomp.get("research_topics") or [])
        facet_hits = (
            (1 if is_compound else 0)
            + (1 if neg_count >= 1 else 0)
            + (1 if target_count >= 2 else 0)
            + (1 if advisor_count >= 1 else 0)
            + (1 if research_count >= 1 else 0)
            + (1 if _COMPARISON_RE.search(q) else 0)
            + (1 if _PLANNING_DEPTH_RE.search(q) else 0)
        )
        complexity_score = _clamp01(0.32 * q_len_score + 0.68 * min(1.0, facet_hits / 4.0))

        # 2) Stakes score: decision irreversibility + tier gap + open conflicts + GPA/background detail
        stakes_matches = len(_HIGH_STAKES_RE.findall(q))
        has_rich_profile = sum(
            1
            for k in ("background_school", "major", "gpa", "grade", "target_schools", "target_tier_groups")
            if ctx.get(k)
        )
        stakes_raw = (
            min(0.45, stakes_matches * 0.16)
            + min(0.30, max(0, int(tier_gap_level)) * 0.10)
            + (0.28 if open_conflicts_count > 0 else 0.0)
            + min(0.18, has_rich_profile * 0.035)
        )
        stakes_score = _clamp01(stakes_raw)

        # 3) Role centrality score: specialty match + arbitration / deep round boost + lead panelist
        central_topics = _ROLE_TOPIC_CENTRALITY.get(role_id, set())
        topic_hit = 0.45 if (topic and topic in central_topics) else 0.22
        kw_pat = _ROLE_KEYWORD_HINTS.get(role_id)
        kw_hits = len(kw_pat.findall(q)) if kw_pat is not None else 0
        kw_bonus = min(0.35, kw_hits * 0.12)
        round_bonus = 0.18 if round_index >= 2 else (0.10 if panel_index == 0 else 0.04)
        role_centrality_score = _clamp01(topic_hit + kw_bonus + round_bonus)

        # 4) Evidence richness score: how much evidence + history must fit cleanly into context without truncation
        ev_norm = min(1.0, (max(0, int(evidence_count)) + 0.5 * max(0, int(facts_count))) / 8.0)
        hist_norm = min(1.0, max(0, int(history_turns_available)) / 6.0)
        evidence_richness_score = _clamp01(0.72 * ev_norm + 0.28 * hist_norm)

        # 5) Empathy load score: high emotional stakes need fuller causal reasoning context
        empathy_load_score = _clamp01(
            (0.25 + 0.75 * float(empathy_score)) if empathy_triggered else 0.45 * float(empathy_score)
        )

        # Weighted aggregation (TALE complexity-conditioned budget score)
        response_weight = _clamp01(
            0.32 * complexity_score
            + 0.28 * stakes_score
            + 0.18 * role_centrality_score
            + 0.12 * evidence_richness_score
            + 0.10 * empathy_load_score
        )

        # High-weight max-out rules ("如果认为这个回复权重很大，那么就给他拉满")
        max_out_reason = ""
        if response_weight >= self.MAX_OUT_WEIGHT_THRESHOLD:
            tier: TierMultiplier = 4
            max_out_reason = f"high_response_weight({response_weight:.2f}>={self.MAX_OUT_WEIGHT_THRESHOLD:.2f})"
        elif open_conflicts_count > 0 and round_index >= 2:
            tier = 4
            response_weight = max(response_weight, 0.84)
            max_out_reason = f"open_conflict_arbitration(conflicts={open_conflicts_count},round={round_index})"
        elif int(tier_gap_level) >= 3 and (complexity_score >= 0.50 or stakes_score >= 0.65):
            tier = 4
            response_weight = max(response_weight, 0.82)
            max_out_reason = f"extreme_tier_gap_high_stakes(gap={tier_gap_level})"
        elif is_compound and (advisor_count >= 1 or neg_count >= 1) and stakes_score >= 0.55 and complexity_score >= 0.70:
            tier = 4
            response_weight = max(response_weight, 0.80)
            max_out_reason = "compound_belief_revision_deep_query"
        elif response_weight >= self.TIER_3_THRESHOLD:
            tier = 3
        elif response_weight >= self.TIER_2_THRESHOLD:
            tier = 2
        else:
            tier = 1

        cfg = TIER_CONFIGS[tier]
        maxed_out = tier == 4
        rationale = (
            f"权重={response_weight:.2f} → {tier}x档（上下文上限 {cfg['max_context_tokens']} tok，"
            f"生成上限 {cfg['max_new_tokens']} tok，路由证据 {cfg['max_evidence_docs']} 条，"
            f"历史 {cfg['history_turns']} 轮）"
            + (f"；已触发高权重拉满（{max_out_reason}）" if maxed_out else "")
        )

        return ResponseBudgetPlan(
            role_id=role_id,
            round_index=max(1, int(round_index)),
            response_weight=response_weight,
            tier_multiplier=tier,
            tier_label=str(cfg["tier_label"]),
            maxed_out=maxed_out,
            max_out_reason=max_out_reason,
            max_context_tokens=int(cfg["max_context_tokens"]),
            max_new_tokens=int(cfg["max_new_tokens"]),
            target_char_range=tuple(cfg["target_char_range"]),
            max_evidence_docs=int(cfg["max_evidence_docs"]),
            evidence_snippet_chars=int(cfg["evidence_snippet_chars"]),
            history_turns=int(cfg["history_turns"]),
            peer_chars=int(cfg["peer_chars"]),
            breakdown=ResponseWeightBreakdown(
                complexity_score=complexity_score,
                stakes_score=stakes_score,
                role_centrality_score=role_centrality_score,
                evidence_richness_score=evidence_richness_score,
                empathy_load_score=empathy_load_score,
            ),
            rationale=rationale,
        )


def render_budget_prompt_directive(plan: ResponseBudgetPlan | dict[str, Any] | None) -> str:
    """Render concise TALE token-budget depth guidance for a mentor prompt."""
    if not plan:
        return ""
    if isinstance(plan, dict):
        tier = int(plan.get("tier_multiplier") or 1)
        weight = float(plan.get("response_weight") or 0.0)
        lo, hi = plan.get("target_char_range") or (110, 180)
        maxed = bool(plan.get("maxed_out"))
    else:
        tier = int(plan.tier_multiplier)
        weight = float(plan.response_weight)
        lo, hi = plan.target_char_range
        maxed = bool(plan.maxed_out)

    if maxed or tier >= 4:
        return (
            f"回复权重={weight:.2f}（4x拉满档）：本问题决策权重极高，请充分展开分析（{lo}–{hi}字），"
            "完整结合档案条件、参考证据、现实门槛、利弊对比与可执行止损方案。"
        )
    if tier == 3:
        return (
            f"回复权重={weight:.2f}（3x扩展档）：请深入分析（{lo}–{hi}字），"
            "覆盖核心门槛、关键权衡与具体落地动作。"
        )
    if tier == 2:
        return (
            f"回复权重={weight:.2f}（2x标准档）：保持清晰充实（{lo}–{hi}字），"
            "直击核心条件与可执行建议。"
        )
    return (
        f"回复权重={weight:.2f}（1x精炼档）：问题聚焦明确，请简明扼要（{lo}–{hi}字），"
        "直接给出精准结论与核查要点。"
    )
