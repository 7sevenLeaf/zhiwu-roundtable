"""访谈状态驱动的多智能体话轮调度（支持多维并行调度理由与协同动作展开）。

调度器读取 SharedWorldModel 的已讨论主题、待补槽位、历史发言，并结合本轮消息的
4D 情绪状态与复合意图拆解，输出本轮导师发言顺序、完整候选打分，以及可同时展开的
多维度并行调度理由 `rationales[]` 与并行动作 `parallel_actions[]`。
"""
from __future__ import annotations

from collections import Counter
from typing import Any, Dict, Iterable, List, Tuple

from ..butler.action_scheduler import ActionDecisionRecord, ButlerActionScheduler
from ..butler.pomdp_planner import InterviewBeliefState, POMDPInterviewPlanner

DEFAULT_WEIGHTS = {"topic_gap": 0.4, "info_gain": 0.3, "expertise": 0.2, "repetition": 0.1}

_SLOT_CN = {
    "school_tier": "院校层次",
    "major": "专业背景",
    "grade": "年级阶段",
    "target_paths": "意向升学路径",
    "avg_score": "绩点/均分",
    "gpa": "GPA绩点",
    "rank_pct": "专业排名",
    "academic_record": "绩点/均分/排名",
    "time_constraint": "可用备考时间",
}


class TurnScheduler:
    def __init__(self, config: Dict[str, Any] | None = None):
        config = config or {}
        self.weights = {**DEFAULT_WEIGHTS, **(config.get("weights") or {})}
        self.action_scheduler = ButlerActionScheduler(planner=POMDPInterviewPlanner())

    def select_next_action(
        self,
        *,
        world,
        roles: Iterable,
        topic: str | None,
        round_index: int = 1,
        remaining_turns: int = 4,
        scheduler_mode: str = "dynamic",
        open_conflicts_count: int = 0,
        student_distress_level: float = 0.0,
        has_simulated_student: bool = False,
        last_speaker_role: str = "student",
    ) -> ActionDecisionRecord:
        """Full multi-agent action + speaker selection backed by POMDP & fairness scoring."""
        role_list = list(roles)
        missing = world.profile.missing_required_slots()
        spoken = Counter(record.role_id for record in world.speech_log)
        recent_acts = [
            str(d.get("chosen_action") or "")
            for d in (getattr(world, "action_decision_log", None) or [])[-5:]
            if isinstance(d, dict) and d.get("chosen_action")
        ]
        belief = InterviewBeliefState(
            turn_index=max(1, int(getattr(world, "turn_count", 1) or 1)),
            current_topic=str(topic or getattr(world, "active_topic", "") or ""),
            target_topics=list(getattr(world, "selected_topics", None) or ["positioning", "pathway", "timeline"]),
            covered_topics=list(getattr(world, "milestones_covered", None) or []),
            missing_slots=missing,
            open_questions=list(getattr(world, "open_questions", None) or []),
            open_conflicts_count=open_conflicts_count,
            remaining_turns=max(1, int(remaining_turns)),
            student_distress_level=student_distress_level,
            recent_actions=recent_acts,
            last_speaker_role=last_speaker_role,
            has_simulated_student=has_simulated_student,
        )
        mentor_dicts = [
            {
                "role_id": r.role_id,
                "cn_name": r.cn_name,
                "radar_scores": dict(getattr(r, "radar_scores", None) or {}),
            }
            for r in role_list
        ]
        return self.action_scheduler.decide_next_action(
            belief=belief,
            mentors=mentor_dicts,
            spoken_counts=dict(spoken),
            round_index=round_index,
            scheduler_mode=scheduler_mode,
        )

    def order(
        self,
        world,
        roles: Iterable,
        topic: str | None,
        *,
        message: str = "",
        emotion_4d: Dict[str, Any] | None = None,
        query_decomposition: Dict[str, Any] | None = None,
    ) -> Tuple[List, Dict[str, Any]]:
        """按信息增益、专长匹配、情绪与复合议题并行重排本轮导师，输出可同时展开的多维调度理由。"""
        roles = list(roles)
        missing = world.profile.missing_required_slots()
        discussed = set(world.milestones_covered)
        spoken = Counter(record.role_id for record in world.speech_log)
        total_spoken = max(1, len(world.speech_log))
        candidates = []
        for rank, role in enumerate(roles):
            mastery = (role.radar_scores.get(topic, 0) if topic else 0) / 100.0
            # 主题尚未覆盖时信息增益更高；没有识别出主题时退回中性值。
            gap = 1.0 if topic and topic not in discussed else (0.5 if topic else 0.0)
            gain = 1.0 if missing else 0.4
            repetition = min(1.0, spoken[role.role_id] / total_spoken)
            score = (
                self.weights["topic_gap"] * gap
                + self.weights["info_gain"] * gain
                + self.weights["expertise"] * mastery
                + self.weights["repetition"] * (1 - repetition)
            )
            candidates.append({
                "role_id": role.role_id,
                "name": role.cn_name,
                "action": "mentor_supplement",
                "topic": topic,
                "score": round(score, 4),
                "mastery": round(mastery, 4),
                "spoken": spoken[role.role_id],
                "selection_rank": rank,
            })
        ordered = sorted(zip(roles, candidates), key=lambda item: (-item[1]["score"], item[1]["selection_rank"]))
        chosen = [role for role, _ in ordered]
        top = ordered[0][1] if ordered else {}
        ordered_cands = [entry for _, entry in ordered]

        rationales, parallel_actions = self._build_parallel_rationales(
            ordered=ordered,
            topic=topic,
            missing=missing,
            discussed=discussed,
            spoken=spoken,
            message=message,
            emotion_4d=emotion_4d,
            query_decomposition=query_decomposition,
            mode="dynamic",
        )
        decision = {
            "mode": "dynamic",
            "round": world.turn_count,
            "topic": topic,
            "missing_slots": missing,
            "candidates": ordered_cands,
            "chosen": [entry["role_id"] for entry in ordered_cands],
            "rationale": self._rationale(top, missing),
            "rationales": rationales,
            "parallel_actions": parallel_actions,
        }
        world.scheduler_log = [*world.scheduler_log, decision][-30:]
        return chosen, decision

    @staticmethod
    def _build_parallel_rationales(
        *,
        ordered: List[Tuple[Any, Dict[str, Any]]],
        topic: str | None,
        missing: List[str],
        discussed: set[str],
        spoken: Counter,
        message: str,
        emotion_4d: Dict[str, Any] | None,
        query_decomposition: Dict[str, Any] | None,
        mode: str,
    ) -> Tuple[List[Dict[str, Any]], List[str]]:
        """生成可同时触发、同时展开的多维度并行调度理由列表。"""
        rationales: List[Dict[str, Any]] = []
        actions: List[str] = []

        if not ordered:
            return (
                [
                    {
                        "id": "reason_empty",
                        "dimension": "席位状态",
                        "priority": "high",
                        "target_role_id": "",
                        "target_role_name": "无",
                        "action": "clarify_scope",
                        "detail": "本轮没有可用导师，请先在圆桌席位中选择至少一位导师。",
                        "score": 0.0,
                    }
                ],
                ["clarify_scope"],
            )

        top_role, top = ordered[0]
        # 1. 专长匹配与首发定位
        rationales.append({
            "id": "reason_expertise",
            "dimension": "专长首发",
            "priority": "high",
            "target_role_id": top["role_id"],
            "target_role_name": top["name"],
            "action": "mentor_supplement",
            "detail": (
                f"首轮优先由「{top['name']}」切入"
                + (f"（当前主题「{topic}」专长匹配度 {top['mastery']:.2f}，综合分 {top['score']:.2f}）" if mode == "dynamic" else "（按既定入座顺序首发）")
            ),
            "score": round(float(top.get("score", 0.7)), 3),
        })
        actions.append("mentor_supplement")

        # 2. 议题缺口 / 新主题展开
        if topic and topic not in discussed:
            rationales.append({
                "id": "reason_topic_gap",
                "dimension": "议题缺口",
                "priority": "high",
                "target_role_id": top["role_id"],
                "target_role_name": top["name"],
                "action": "topic_expand",
                "detail": f"主题「{topic}」尚未在历史圆桌中充分覆盖，触发新议题展开与关键门槛拆解。",
                "score": 0.88,
            })
            actions.append("topic_expand")

        # 3. 关键背景槽位缺口
        if missing:
            slot_names = "、".join(_SLOT_CN.get(s, s) for s in missing[:4])
            rationales.append({
                "id": "reason_info_gap",
                "dimension": "信息补齐",
                "priority": "medium",
                "target_role_id": top["role_id"],
                "target_role_name": top["name"],
                "action": "info_clarify",
                "detail": f"学生画像仍缺 {len(missing)} 项关键条件（{slot_names}），同步在建议中附带前置核查点。",
                "score": 0.76,
            })
            actions.append("info_clarify")

        # 4. 4D 情绪触发并行调度
        if isinstance(emotion_4d, dict) and emotion_4d.get("triggered"):
            dom = str(emotion_4d.get("dominant") or "neutral")
            dom_cn = str(emotion_4d.get("dominant_cn") or dom)
            intensity = float(emotion_4d.get("intensity", 0.0))
            if dom != "neutral":
                act = "mentor_deescalate" if dom in {"anger", "sadness", "fear"} else "momentum_boost"
                rationales.append({
                    "id": "reason_emotion",
                    "dimension": f"情绪联动({dom_cn})",
                    "priority": "high" if intensity >= 0.55 else "medium",
                    "target_role_id": top["role_id"],
                    "target_role_name": top["name"],
                    "action": act,
                    "detail": (
                        f"检测到学生情绪触发「{dom_cn}」（强度 {intensity:.2f}），同步调整首位导师语气温和度并要求后序导师直给确定性方案。"
                    ),
                    "score": round(min(0.96, 0.62 + intensity * 0.35), 3),
                })
                actions.append(act)

        # 5. 复合议题 / 多视角并行拆解
        if isinstance(query_decomposition, dict) and (
            query_decomposition.get("is_compound")
            or len(query_decomposition.get("active_target_schools") or []) >= 2
            or bool(query_decomposition.get("negated_schools"))
            or bool(query_decomposition.get("target_advisors"))
        ):
            facets: List[str] = []
            if query_decomposition.get("active_target_schools"):
                facets.append("目标校=" + "/".join(query_decomposition["active_target_schools"][:2]))
            if query_decomposition.get("negated_schools"):
                facets.append("排除校=" + "/".join(query_decomposition["negated_schools"][:2]))
            if query_decomposition.get("target_advisors"):
                facets.append("导师=" + "/".join(query_decomposition["target_advisors"][:2]))
            if query_decomposition.get("research_topics"):
                facets.append("方向=" + "/".join(query_decomposition["research_topics"][:2]))
            second_name = ordered[1][1]["name"] if len(ordered) > 1 else top["name"]
            second_id = ordered[1][1]["role_id"] if len(ordered) > 1 else top["role_id"]
            rationales.append({
                "id": "reason_compound_facets",
                "dimension": "复合议题并行",
                "priority": "high",
                "target_role_id": second_id,
                "target_role_name": second_name,
                "action": "multi_facet_parallel",
                "detail": (
                    f"提问包含多个并行诉求（{'；'.join(facets) or '多路径对比'}），并行编排多位导师分视角拆解而非单线串行。"
                ),
                "score": 0.89,
            })
            actions.append("multi_facet_parallel")
        elif any(k in (message or "") for k in ("还是", "对比", "出国", "就业", "秋招", "保研")):
            second_name = ordered[1][1]["name"] if len(ordered) > 1 else top["name"]
            second_id = ordered[1][1]["role_id"] if len(ordered) > 1 else top["role_id"]
            rationales.append({
                "id": "reason_tradeoff_compare",
                "dimension": "路径权衡并行",
                "priority": "medium",
                "target_role_id": second_id,
                "target_role_name": second_name,
                "action": "multi_facet_parallel",
                "detail": f"检测到多路径权衡诉求，并行调度「{top['name']}」与「{second_name}」分别评估方向回报与现实门槛。",
                "score": 0.81,
            })
            actions.append("multi_facet_parallel")

        # 6. 多席位分工互补与发言均衡
        if len(ordered) >= 2:
            complements = "、".join(entry["name"] for _, entry in ordered[1:4])
            least_spoken = min(ordered, key=lambda item: spoken.get(item[1]["role_id"], 0))[1]
            rationales.append({
                "id": "reason_panel_complement",
                "dimension": "多席位协同",
                "priority": "normal",
                "target_role_id": least_spoken["role_id"],
                "target_role_name": least_spoken["name"],
                "action": "turn_balance",
                "detail": (
                    f"同轮并行安排「{complements}」接力补齐门槛、科研与风控视角"
                    f"（兼顾发言均衡，优先拉起历史发言较少的「{least_spoken['name']}」）。"
                ),
                "score": 0.72,
            })
            actions.append("turn_balance")

        return rationales, list(dict.fromkeys(actions))

    @staticmethod
    def _rationale(top: Dict[str, Any], missing: List[str]) -> str:
        if not top:
            return "本轮没有可用导师"
        reason = f"优先{top.get('name', top.get('role_id'))}：专长匹配度 {top.get('mastery', 0):.2f}"
        reason += f"，仍有待补关键信息 {len(missing)} 项" if missing else "，关键信息已齐备，转向深入建议"
        return reason

    def fixed_order(
        self,
        world,
        roles: Iterable,
        topic: str | None,
        *,
        message: str = "",
        emotion_4d: Dict[str, Any] | None = None,
        query_decomposition: Dict[str, Any] | None = None,
    ) -> Dict[str, Any]:
        """固定顺序基线：保留用户选择顺序，同时输出可同时展开的多维并行调度理由。"""
        roles = list(roles)
        missing = world.profile.missing_required_slots()
        discussed = set(world.milestones_covered)
        spoken = Counter(record.role_id for record in world.speech_log)
        ordered = [
            (
                role,
                {
                    "role_id": role.role_id,
                    "name": role.cn_name,
                    "action": "mentor_supplement",
                    "topic": topic,
                    "score": round(0.75 - idx * 0.03, 4),
                    "mastery": round((role.radar_scores.get(topic, 0) if topic else 0) / 100.0, 4),
                    "spoken": spoken[role.role_id],
                    "selection_rank": idx,
                },
            )
            for idx, role in enumerate(roles)
        ]
        rationales, parallel_actions = self._build_parallel_rationales(
            ordered=ordered,
            topic=topic,
            missing=missing,
            discussed=discussed,
            spoken=spoken,
            message=message,
            emotion_4d=emotion_4d,
            query_decomposition=query_decomposition,
            mode="fixed",
        )
        decision = {
            "mode": "fixed",
            "round": world.turn_count,
            "topic": topic,
            "missing_slots": missing,
            "candidates": [entry for _, entry in ordered],
            "chosen": [role.role_id for role in roles],
            "rationale": "固定顺序基线：按用户选择顺序依次发言",
            "rationales": rationales,
            "parallel_actions": parallel_actions,
        }
        world.scheduler_log = [*world.scheduler_log, decision][-30:]
        return decision
