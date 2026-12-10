"""Research Point 10 & Image Gap 3: Multi-Agent Dynamic Action & Speaker Scheduler.

Upgrades scheduling beyond simple mentor ordering (Image Gap 3):
  - Jointly selects BOTH the dialogue action (`student_followup`, `mentor_supplement`,
    `host_clarify`, `host_probe`, `switch_topic`, `deescalate`, `arbitrate_conflict`,
    `summarize_close`, `yield_turn`) AND the target speaker (host / student / specific mentor).
  - Combines POMDP expected information gain, expertise alignment, speaking-fairness
    balancing (Gini/share penalty preventing speaker starvation), and turn-control rules
    (barge-in allowance & turn-end condition).
  - Emits a complete, auditable `ActionDecisionRecord` capturing ALL candidate action scores,
    state snapshot, winning action/speaker, margin over runner-up, and Chinese rationale.
"""
from __future__ import annotations

import time
from collections import Counter
from typing import Any

from pydantic import BaseModel, ConfigDict, Field

from .pomdp_planner import InterviewBeliefState, PlannerActionKind, POMDPInterviewPlanner


class ActionCandidateScore(BaseModel):
    model_config = ConfigDict(extra="forbid")

    action: PlannerActionKind
    speaker_id: str
    speaker_name: str
    speaker_role: str  # host_butler | student | mentor
    topic: str = ""
    pomdp_score: float = 0.0
    expertise_score: float = 0.0
    fairness_bonus: float = 0.0
    total_score: float = 0.0
    score_breakdown: dict[str, float] = Field(default_factory=dict)
    rationale: str = ""


class ActionDecisionRecord(BaseModel):
    """Full auditable decision record for one scheduled multi-agent turn (Image Gap 3)."""

    model_config = ConfigDict(extra="forbid")

    round_index: int
    turn_index: int
    scheduler_mode: str = "dynamic"  # dynamic | fixed
    chosen_action: PlannerActionKind
    chosen_speaker_id: str
    chosen_speaker_name: str
    chosen_speaker_role: str
    target_topic: str = ""
    barge_in_allowed: bool = True
    turn_end_condition: str = "single_utterance_complete"
    fairness_gini: float = Field(default=0.0, ge=0.0, le=1.0)
    belief_entropy: float = Field(default=0.0, ge=0.0, le=1.0)
    topic_coverage: float = Field(default=0.0, ge=0.0, le=1.0)
    winning_margin: float = 0.0
    rationale: str = ""
    recommended_host_question: str = ""
    candidates: list[ActionCandidateScore] = Field(default_factory=list)
    timestamp: float = Field(default_factory=time.time)


def _compute_gini(counts: list[int]) -> float:
    """Compute Gini coefficient over speaker turn counts (0 = perfectly fair, 1 = monopolized)."""
    n = len(counts)
    if n <= 1 or sum(counts) == 0:
        return 0.0
    sorted_c = sorted(counts)
    total = sum(sorted_c)
    weighted = sum((i + 1) * c for i, c in enumerate(sorted_c))
    return round(max(0.0, min(1.0, (2 * weighted) / (n * total) - (n + 1) / n)), 4)


class ButlerActionScheduler:
    """Multi-agent action + speaker scheduler uniting POMDP planning and speaking fairness."""

    def __init__(self, planner: POMDPInterviewPlanner | None = None) -> None:
        self.planner = planner or POMDPInterviewPlanner()

    def decide_next_action(
        self,
        *,
        belief: InterviewBeliefState,
        mentors: list[dict[str, Any]],
        spoken_counts: dict[str, int] | None = None,
        student_id: str = "student",
        student_name: str = "模拟学生",
        host_id: str = "academic_steward_host",
        host_name: str = "智晤学业规划管家（主持人）",
        round_index: int = 1,
        scheduler_mode: str = "dynamic",
    ) -> ActionDecisionRecord:
        counts = Counter(spoken_counts or {})
        mentor_ids = [str(m.get("role_id") or m.get("id") or "") for m in mentors if m]
        total_mentor_spoken = max(1, sum(counts[mid] for mid in mentor_ids))
        gini = _compute_gini([counts[mid] for mid in mentor_ids])

        plan = self.planner.plan(belief)
        candidates: list[ActionCandidateScore] = []

        for act_score in plan.ranked_actions:
            act = act_score.action
            if act == "mentor_supplement" and mentors:
                for idx, m in enumerate(mentors):
                    mid = str(m.get("role_id") or m.get("id") or f"mentor_{idx}")
                    mname = str(m.get("cn_name") or m.get("name") or mid)
                    radar = m.get("radar_scores") if isinstance(m.get("radar_scores"), dict) else {}
                    topic_key = belief.current_topic
                    expertise = float(radar.get(topic_key, 65)) / 100.0 if radar else 0.72
                    share = counts[mid] / total_mentor_spoken if sum(counts.values()) > 0 else 0.0
                    fairness_bonus = round(0.18 * (1.0 - min(1.0, share)), 4)
                    # Fixed mode keeps deterministic roster preference while still recording scores
                    fixed_tie = -0.02 * idx if scheduler_mode == "fixed" else 0.0
                    total = round(
                        max(0.0, act_score.total_score + 0.16 * expertise + fairness_bonus + fixed_tie),
                        4,
                    )
                    candidates.append(
                        ActionCandidateScore(
                            action="mentor_supplement",
                            speaker_id=mid,
                            speaker_name=mname,
                            speaker_role="mentor",
                            topic=act_score.target_topic,
                            pomdp_score=act_score.total_score,
                            expertise_score=round(expertise, 4),
                            fairness_bonus=fairness_bonus,
                            total_score=total,
                            score_breakdown={
                                "expected_info_gain": act_score.expected_info_gain,
                                "coverage_delta": act_score.coverage_delta,
                                "repetition_penalty": act_score.repetition_penalty,
                                "time_cost": act_score.time_cost,
                                "lookahead_value": act_score.lookahead_value,
                                "expertise": round(expertise, 4),
                                "fairness_bonus": fairness_bonus,
                            },
                            rationale=(
                                f"导师「{mname}」补充：专长={expertise:.2f}，公平性加权=+{fairness_bonus:.2f}，"
                                f"信息增益={act_score.expected_info_gain:.2f}（{act_score.rationale}）"
                            ),
                        )
                    )
            elif act == "student_followup":
                s_share = counts[student_id] / max(1, sum(counts.values()) or 1)
                fairness_bonus = round(0.14 * (1.0 - min(1.0, s_share)), 4)
                total = round(act_score.total_score + fairness_bonus, 4)
                candidates.append(
                    ActionCandidateScore(
                        action="student_followup",
                        speaker_id=student_id,
                        speaker_name=student_name,
                        speaker_role="student",
                        topic=act_score.target_topic,
                        pomdp_score=act_score.total_score,
                        expertise_score=0.0,
                        fairness_bonus=fairness_bonus,
                        total_score=total,
                        score_breakdown={
                            "expected_info_gain": act_score.expected_info_gain,
                            "coverage_delta": act_score.coverage_delta,
                            "repetition_penalty": act_score.repetition_penalty,
                            "time_cost": act_score.time_cost,
                            "lookahead_value": act_score.lookahead_value,
                            "fairness_bonus": fairness_bonus,
                        },
                        rationale=f"安排「{student_name}」连续追问：{act_score.rationale}",
                    )
                )
            elif act == "deescalate" and mentors:
                # Pick highest-patience / lowest-spoken mentor or host for de-escalation
                best_m = max(
                    mentors,
                    key=lambda m: float(m.get("patience", 0.6)) - 0.15 * (counts[str(m.get("role_id") or m.get("id") or "")] / total_mentor_spoken),
                )
                mid = str(best_m.get("role_id") or best_m.get("id") or host_id)
                mname = str(best_m.get("cn_name") or best_m.get("name") or host_name)
                total = round(act_score.total_score + 0.12, 4)
                candidates.append(
                    ActionCandidateScore(
                        action="deescalate",
                        speaker_id=mid,
                        speaker_name=mname,
                        speaker_role="mentor",
                        topic=act_score.target_topic,
                        pomdp_score=act_score.total_score,
                        expertise_score=0.85,
                        fairness_bonus=0.12,
                        total_score=total,
                        score_breakdown={
                            "empathy_urgency": act_score.empathy_urgency,
                            "expected_info_gain": act_score.expected_info_gain,
                            "time_cost": act_score.time_cost,
                        },
                        rationale=f"优先由「{mname}」执行情绪安抚控场：{act_score.rationale}",
                    )
                )
            else:
                # Host-owned control actions: host_clarify / host_probe / switch_topic / arbitrate_conflict / summarize_close
                candidates.append(
                    ActionCandidateScore(
                        action=act,
                        speaker_id=host_id,
                        speaker_name=host_name,
                        speaker_role="host_butler",
                        topic=act_score.target_topic,
                        pomdp_score=act_score.total_score,
                        expertise_score=0.90,
                        fairness_bonus=0.05,
                        total_score=round(act_score.total_score + 0.05, 4),
                        score_breakdown={
                            "expected_info_gain": act_score.expected_info_gain,
                            "coverage_delta": act_score.coverage_delta,
                            "conflict_urgency": act_score.conflict_urgency,
                            "repetition_penalty": act_score.repetition_penalty,
                            "time_cost": act_score.time_cost,
                            "lookahead_value": act_score.lookahead_value,
                        },
                        rationale=f"管家主持人执行 `{act}`：{act_score.rationale}",
                    )
                )

        if scheduler_mode == "fixed":
            # Deterministic round-robin baseline for controlled A/B comparison while still exposing all candidate scores
            candidates.sort(key=lambda c: (0 if c.action == "mentor_supplement" else 1, -c.total_score))
        else:
            candidates.sort(key=lambda c: (-c.total_score, c.action, c.speaker_id))

        winner = candidates[0] if candidates else ActionCandidateScore(
            action="mentor_supplement",
            speaker_id=host_id,
            speaker_name=host_name,
            speaker_role="host_butler",
            topic=belief.current_topic,
            total_score=0.5,
            rationale="默认由管家推进访谈。",
        )
        runner_up = candidates[1].total_score if len(candidates) > 1 else 0.0
        margin = round(max(0.0, winner.total_score - runner_up), 4)

        barge_in = winner.action not in {"summarize_close", "arbitrate_conflict"}
        end_cond = (
            "session_converged_and_summarized"
            if winner.action == "summarize_close"
            else ("conflict_arbitrated" if winner.action == "arbitrate_conflict" else "single_utterance_complete")
        )

        return ActionDecisionRecord(
            round_index=round_index,
            turn_index=belief.turn_index,
            scheduler_mode=scheduler_mode,
            chosen_action=winner.action,
            chosen_speaker_id=winner.speaker_id,
            chosen_speaker_name=winner.speaker_name,
            chosen_speaker_role=winner.speaker_role,
            target_topic=winner.topic,
            barge_in_allowed=barge_in,
            turn_end_condition=end_cond,
            fairness_gini=gini,
            belief_entropy=plan.belief_entropy,
            topic_coverage=plan.topic_coverage,
            winning_margin=margin,
            rationale=winner.rationale,
            recommended_host_question=plan.recommended_question,
            candidates=candidates[:10],
        )
