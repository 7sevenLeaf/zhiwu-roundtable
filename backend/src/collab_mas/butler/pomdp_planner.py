"""Research Point 9: Information-Gain-Driven Adaptive Questioning & Interview Planning (POMDP / EVPI).

Models interview planning as a Partially Observable Markov Decision Process (POMDP):
  - Belief State (`InterviewBeliefState`):
      known_facts_ratio, slot_confidences (Shannon belief entropy), open_questions,
      covered_topics vs target_topics (topic_coverage_ratio), open_conflicts,
      remaining_turns, remaining_time_ratio, student_distress_level, recent_actions
  - Action Space (`PlannerActionKind`):
      host_clarify | host_probe | mentor_supplement | student_followup |
      switch_topic | deescalate | arbitrate_conflict | summarize_close | yield_turn
  - Reward + Depth-2 Lookahead:
      R(s, a) = w_ig * expected_info_gain + w_cov * coverage_delta + w_emp * empathy_urgency
                + w_conf * conflict_urgency - w_rep * repetition_penalty - w_time * time_cost
                + gamma * V_next(s')
"""
from __future__ import annotations

import math
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field

PlannerActionKind = Literal[
    "host_clarify",
    "host_probe",
    "mentor_supplement",
    "student_followup",
    "switch_topic",
    "deescalate",
    "arbitrate_conflict",
    "summarize_close",
    "yield_turn",
]


def _binary_entropy(p: float) -> float:
    p_c = max(1e-6, min(1.0 - 1e-6, float(p)))
    return -(p_c * math.log2(p_c) + (1.0 - p_c) * math.log2(1.0 - p_c))


class InterviewBeliefState(BaseModel):
    """Compact POMDP belief state maintained by the Butler/Host planner."""

    model_config = ConfigDict(extra="forbid")

    turn_index: int = 1
    current_topic: str = ""
    target_topics: list[str] = Field(default_factory=list)
    covered_topics: list[str] = Field(default_factory=list)
    missing_slots: list[str] = Field(default_factory=list)
    slot_confidences: dict[str, float] = Field(default_factory=dict)
    open_questions: list[str] = Field(default_factory=list)
    open_conflicts_count: int = 0
    remaining_turns: int = 4
    total_turns_budget: int = 6
    remaining_time_ratio: float = Field(default=1.0, ge=0.0, le=1.0)
    student_distress_level: float = Field(default=0.0, ge=0.0, le=1.0)
    recent_actions: list[str] = Field(default_factory=list)
    last_speaker_role: str = "student"  # student | mentor | host_butler
    has_simulated_student: bool = False

    def belief_entropy(self) -> float:
        """Mean Shannon uncertainty over tracked profile slots & missing slots."""
        vals: list[float] = []
        for conf in self.slot_confidences.values():
            vals.append(_binary_entropy(conf))
        for _ in self.missing_slots:
            vals.append(1.0)  # maximal uncertainty for missing required slots
        if not vals:
            return 0.25 if self.open_questions else 0.08
        return round(sum(vals) / len(vals), 4)

    def topic_coverage_ratio(self) -> float:
        if not self.target_topics:
            return 1.0 if self.covered_topics else 0.0
        cov = set(self.covered_topics)
        return round(sum(1 for t in self.target_topics if t in cov) / len(self.target_topics), 4)

    def uncovered_topics(self) -> list[str]:
        cov = set(self.covered_topics)
        return [t for t in self.target_topics if t not in cov]


class PlannerActionScore(BaseModel):
    """Per-action POMDP value decomposition for full auditability."""

    model_config = ConfigDict(extra="forbid")

    action: PlannerActionKind
    target_topic: str = ""
    expected_info_gain: float = Field(ge=0.0, le=1.0)
    coverage_delta: float = Field(ge=0.0, le=1.0)
    empathy_urgency: float = Field(default=0.0, ge=0.0, le=1.0)
    conflict_urgency: float = Field(default=0.0, ge=0.0, le=1.0)
    repetition_penalty: float = Field(ge=0.0, le=1.0)
    time_cost: float = Field(ge=0.0, le=1.0)
    lookahead_value: float = Field(default=0.0, ge=0.0, le=1.0)
    total_score: float = Field(ge=0.0, le=2.0)
    rationale: str = ""


class POMDPPlanResult(BaseModel):
    model_config = ConfigDict(extra="forbid")

    belief_entropy: float
    topic_coverage: float
    chosen_action: PlannerActionKind
    recommended_topic: str = ""
    recommended_question: str = ""
    ranked_actions: list[PlannerActionScore] = Field(default_factory=list)
    decision_summary: str = ""


class POMDPInterviewPlanner:
    """Information-gain POMDP planner with depth-2 lookahead & explicit reward breakdown."""

    def __init__(
        self,
        *,
        weights: dict[str, float] | None = None,
        discount_gamma: float = 0.25,
    ) -> None:
        self.weights = {
            "info_gain": 0.34,
            "coverage": 0.24,
            "empathy": 0.48,
            "conflict": 0.30,
            "repetition": 0.16,
            "time_cost": 0.12,
            **(weights or {}),
        }
        self.gamma = float(discount_gamma)

    def plan(self, belief: InterviewBeliefState) -> POMDPPlanResult:
        entropy = belief.belief_entropy()
        coverage = belief.topic_coverage_ratio()
        uncovered = belief.uncovered_topics()
        last_action = belief.recent_actions[-1] if belief.recent_actions else ""
        recent_tail = belief.recent_actions[-3:]

        candidates: list[PlannerActionScore] = []

        def _rep_penalty(act: str) -> float:
            if act == last_action:
                return 0.85
            cnt = recent_tail.count(act)
            return min(1.0, 0.35 * cnt)

        # 1. deescalate (high priority when student distress is elevated)
        if belief.student_distress_level >= 0.40:
            emp_u = min(1.0, belief.student_distress_level)
            ig = round(0.45 + 0.35 * emp_u, 4)
            rep = _rep_penalty("deescalate")
            t_cost = 0.08
            la = round(0.65 + 0.30 * emp_u, 4)
            tot = self._score(ig, 0.30, emp_u, 0.0, rep, t_cost, la)
            candidates.append(
                PlannerActionScore(
                    action="deescalate",
                    target_topic=belief.current_topic or "情绪安抚与控场",
                    expected_info_gain=ig,
                    coverage_delta=0.15,
                    empathy_urgency=round(emp_u, 4),
                    repetition_penalty=round(rep, 4),
                    time_cost=t_cost,
                    lookahead_value=la,
                    total_score=tot,
                    rationale=f"检测到学生焦虑/压力较高（distress={emp_u:.2f}），优先共情安抚以恢复有效沟通。",
                )
            )

        # 2. arbitrate_conflict (when open inter-mentor or memory conflicts exist)
        if belief.open_conflicts_count > 0:
            conf_u = min(1.0, 0.60 + 0.20 * belief.open_conflicts_count)
            ig = round(min(1.0, 0.55 + 0.15 * belief.open_conflicts_count), 4)
            rep = _rep_penalty("arbitrate_conflict")
            t_cost = 0.18
            la = 0.55
            tot = self._score(ig, 0.25, 0.0, conf_u, rep, t_cost, la)
            candidates.append(
                PlannerActionScore(
                    action="arbitrate_conflict",
                    target_topic=belief.current_topic or "冲突仲裁",
                    expected_info_gain=ig,
                    coverage_delta=0.25,
                    conflict_urgency=round(conf_u, 4),
                    repetition_penalty=round(rep, 4),
                    time_cost=t_cost,
                    lookahead_value=la,
                    total_score=tot,
                    rationale=f"存在 {belief.open_conflicts_count} 项未消解冲突，管家启动证据优先仲裁收敛分歧。",
                )
            )

        # 3. host_clarify (when key decision slots are missing and budget permits)
        if belief.missing_slots and belief.remaining_turns > 1:
            slot_ratio = min(1.0, len(belief.missing_slots) / 4.0)
            ig = round(min(1.0, 0.45 + 0.50 * max(entropy, slot_ratio)), 4)
            cov_d = round(0.25 * slot_ratio, 4)
            rep = _rep_penalty("host_clarify")
            t_cost = 0.20 if belief.remaining_turns > 2 else 0.45
            la = round(0.50 + 0.30 * slot_ratio, 4)
            tot = self._score(ig, cov_d, 0.0, 0.0, rep, t_cost, la)
            candidates.append(
                PlannerActionScore(
                    action="host_clarify",
                    target_topic=belief.current_topic or "背景槽位澄清",
                    expected_info_gain=ig,
                    coverage_delta=cov_d,
                    repetition_penalty=round(rep, 4),
                    time_cost=t_cost,
                    lookahead_value=la,
                    total_score=tot,
                    rationale=f"当前信念熵={entropy:.2f}，仍缺 {len(belief.missing_slots)} 项关键条件（{'/'.join(belief.missing_slots[:3])}），主动澄清信息增益最高。",
                )
            )

        # 4. mentor_supplement (domain expert advice filling open questions or uncovered topic)
        gap_boost = 0.35 if uncovered else 0.15
        oq_boost = 0.38 if belief.open_questions else 0.18
        # Strongly favor mentor response right after student speaks!
        turn_flow_bonus = 0.22 if belief.last_speaker_role == "student" else 0.0
        ig_m = round(min(1.0, 0.35 + oq_boost + turn_flow_bonus), 4)
        cov_m = round(min(1.0, 0.25 + gap_boost), 4)
        rep_m = _rep_penalty("mentor_supplement") * (0.45 if belief.last_speaker_role == "student" else 1.0)
        t_cost_m = 0.16
        la_m = round(0.55 if belief.remaining_turns > 1 else 0.70, 4)
        tot_m = self._score(ig_m, cov_m, 0.0, 0.0, rep_m, t_cost_m, la_m)
        candidates.append(
            PlannerActionScore(
                action="mentor_supplement",
                target_topic=belief.current_topic or (uncovered[0] if uncovered else "专业建议补充"),
                expected_info_gain=ig_m,
                coverage_delta=cov_m,
                repetition_penalty=round(rep_m, 4),
                time_cost=t_cost_m,
                lookahead_value=la_m,
                total_score=tot_m,
                rationale=(
                    f"基于当前议题「{belief.current_topic or '综合规划'}」与 {len(belief.open_questions)} 项待解问题，"
                    f"由最匹配导师提供带证据与适用条件的专业补充。"
                ),
            )
        )

        # 5. student_followup (targeted follow-up by simulated or real student after mentor advice)
        if (belief.has_simulated_student or belief.open_questions) and belief.remaining_turns > 1:
            after_mentor = 0.32 if belief.last_speaker_role == "mentor" else 0.0
            ig_s = round(min(1.0, 0.42 + (0.25 if belief.open_questions else 0.10) + after_mentor), 4)
            cov_s = round(0.28 if belief.open_questions else 0.15, 4)
            rep_s = _rep_penalty("student_followup")
            t_cost_s = 0.15
            la_s = round(0.62 if after_mentor > 0 else 0.38, 4)
            tot_s = self._score(ig_s, cov_s, 0.0, 0.0, rep_s, t_cost_s, la_s)
            candidates.append(
                PlannerActionScore(
                    action="student_followup",
                    target_topic=belief.open_questions[0][:28] if belief.open_questions else (belief.current_topic or "深化追问"),
                    expected_info_gain=ig_s,
                    coverage_delta=cov_s,
                    repetition_penalty=round(rep_s, 4),
                    time_cost=t_cost_s,
                    lookahead_value=la_s,
                    total_score=tot_s,
                    rationale=(
                        f"由学生结合自身画像与上轮建议，围绕「{(belief.open_questions[0] if belief.open_questions else '落地约束')[:30]}」发起针对性追问。"
                    ),
                )
            )

        # 6. switch_topic (advance to next uncovered agenda item when current topic is covered & turns remain)
        if uncovered and belief.remaining_turns > 1:
            cov_sw = round(min(1.0, 0.55 + 0.40 * (1.0 - coverage)), 4)
            ig_sw = round(min(1.0, 0.45 + 0.25 * (1.0 - coverage)), 4)
            rep_sw = _rep_penalty("switch_topic")
            t_cost_sw = 0.22
            la_sw = round(0.58 * (1.0 - coverage) + 0.20, 4)
            tot_sw = self._score(ig_sw, cov_sw, 0.0, 0.0, rep_sw, t_cost_sw, la_sw)
            candidates.append(
                PlannerActionScore(
                    action="switch_topic",
                    target_topic=uncovered[0],
                    expected_info_gain=ig_sw,
                    coverage_delta=cov_sw,
                    repetition_penalty=round(rep_sw, 4),
                    time_cost=t_cost_sw,
                    lookahead_value=la_sw,
                    total_score=tot_sw,
                    rationale=f"尚有 {len(uncovered)} 个未覆盖议题（覆盖率 {coverage:.0%}），建议切换至「{uncovered[0]}」以提升全局覆盖。",
                )
            )

        # 7. host_probe (probing low-confidence slots or vague statements)
        low_conf_slots = [k for k, v in belief.slot_confidences.items() if v < 0.65]
        if (low_conf_slots or belief.open_questions) and belief.remaining_turns > 1:
            ig_p = round(min(1.0, 0.48 + 0.35 * entropy), 4)
            rep_p = _rep_penalty("host_probe")
            t_cost_p = 0.20
            la_p = 0.48
            tot_p = self._score(ig_p, 0.22, 0.0, 0.0, rep_p, t_cost_p, la_p)
            candidates.append(
                PlannerActionScore(
                    action="host_probe",
                    target_topic=low_conf_slots[0] if low_conf_slots else (belief.current_topic or "细节追问"),
                    expected_info_gain=ig_p,
                    coverage_delta=0.22,
                    repetition_penalty=round(rep_p, 4),
                    time_cost=t_cost_p,
                    lookahead_value=la_p,
                    total_score=tot_p,
                    rationale=f"存在低置信槽位/待验证细节（熵={entropy:.2f}），由管家提出中立追问降低不确定性。",
                )
            )

        # 8. summarize_close (closing convergence when budget exhausted or coverage & confidence both high)
        near_end = belief.remaining_turns <= 1 or belief.remaining_time_ratio <= 0.20
        well_covered = coverage >= 0.80 and not belief.missing_slots and belief.open_conflicts_count == 0
        if near_end or well_covered:
            ig_c = 0.85 if near_end else 0.50
            cov_c = 0.95 if near_end else 0.72
            rep_c = _rep_penalty("summarize_close")
            t_cost_c = 0.02
            la_c = 1.0 if near_end else 0.75
            tot_c = round(min(1.5, self._score(ig_c, cov_c, 0.0, 0.0, rep_c, t_cost_c, la_c) + (0.28 if near_end else 0.08)), 4)
            candidates.append(
                PlannerActionScore(
                    action="summarize_close",
                    target_topic="总结收敛与可核验交付",
                    expected_info_gain=ig_c,
                    coverage_delta=cov_c,
                    repetition_penalty=round(rep_c, 4),
                    time_cost=t_cost_c,
                    lookahead_value=la_c,
                    total_score=tot_c,
                    rationale=(
                        f"剩余轮次={belief.remaining_turns}、覆盖率={coverage:.0%}，触发总结收敛并输出带证据与适用条件的行动清单。"
                    ),
                )
            )

        candidates.sort(key=lambda c: (-c.total_score, c.action))
        best = candidates[0]
        rec_q = self._suggest_host_question(best, belief)
        return POMDPPlanResult(
            belief_entropy=entropy,
            topic_coverage=coverage,
            chosen_action=best.action,
            recommended_topic=best.target_topic,
            recommended_question=rec_q,
            ranked_actions=candidates,
            decision_summary=best.rationale,
        )

    def _score(
        self,
        ig: float,
        cov: float,
        emp: float,
        conf: float,
        rep: float,
        time_cost: float,
        lookahead: float,
    ) -> float:
        w = self.weights
        raw = (
            w["info_gain"] * ig
            + w["coverage"] * cov
            + w["empathy"] * emp
            + w["conflict"] * conf
            - w["repetition"] * rep
            - w["time_cost"] * time_cost
            + self.gamma * lookahead
        )
        return round(max(0.0, raw), 4)

    @staticmethod
    def _suggest_host_question(best: PlannerActionScore, belief: InterviewBeliefState) -> str:
        if best.action == "host_clarify" and belief.missing_slots:
            return f"为了给出更贴合你个人条件的方案，能否先补充一下你的{'、'.join(belief.missing_slots[:3])}，以及每周大约可投入的可用时间？"
        if best.action == "switch_topic" and best.target_topic:
            return f"前面的问题已有初步判断，接下来我们切换到「{best.target_topic}」，你在这方面目前最核心的顾虑或已修基础是什么？"
        if best.action == "host_probe" and belief.open_questions:
            return f"针对刚才尚未明确的点「{belief.open_questions[0][:40]}」，你更看重哪类量化指标或现实约束？"
        if best.action == "deescalate":
            return "能理解你现在的压力，我们先不急着一次做完所有决定；你眼下最担心踩坑的是哪一个具体环节？"
        if best.action == "summarize_close":
            return "基于前面各轮确认的条件与原始依据，我们现在收敛形成分阶段执行清单与待核查事项。"
        return ""
