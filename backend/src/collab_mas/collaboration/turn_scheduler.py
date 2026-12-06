"""访谈状态驱动的多智能体话轮调度（M1 规则版）。

调度器只读取 SharedWorldModel 的已讨论主题、待补槽位和历史发言，
输出本轮导师的发言顺序与完整候选打分，供界面与导出追溯决策依据。
"""
from __future__ import annotations

from collections import Counter
from typing import Any, Dict, Iterable, List, Tuple

DEFAULT_WEIGHTS = {"topic_gap": 0.4, "info_gain": 0.3, "expertise": 0.2, "repetition": 0.1}


class TurnScheduler:
    def __init__(self, config: Dict[str, Any] | None = None):
        config = config or {}
        self.weights = {**DEFAULT_WEIGHTS, **(config.get("weights") or {})}

    def order(self, world, roles: Iterable, topic: str | None) -> Tuple[List, Dict[str, Any]]:
        """按信息增益与专长匹配重排本轮导师，并写入调度日志。"""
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
            score = (self.weights["topic_gap"] * gap
                     + self.weights["info_gain"] * gain
                     + self.weights["expertise"] * mastery
                     + self.weights["repetition"] * (1 - repetition))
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
        decision = {
            "mode": "dynamic",
            "round": world.turn_count,
            "topic": topic,
            "missing_slots": missing,
            "candidates": [entry for _, entry in ordered],
            "chosen": [entry["role_id"] for _, entry in ordered],
            "rationale": self._rationale(top, missing),
        }
        world.scheduler_log = [*world.scheduler_log, decision][-30:]
        return chosen, decision

    @staticmethod
    def _rationale(top: Dict[str, Any], missing: List[str]) -> str:
        if not top:
            return "本轮没有可用导师"
        reason = f"优先{top.get('name', top.get('role_id'))}：专长匹配度 {top.get('mastery', 0):.2f}"
        reason += f"，仍有待补关键信息 {len(missing)} 项" if missing else "，关键信息已齐备，转向深入建议"
        return reason

    @staticmethod
    def fixed_order(world, roles: Iterable, topic: str | None) -> Dict[str, Any]:
        """固定顺序基线：保留用户选择顺序，同时记录决策日志用于对照。"""
        roles = list(roles)
        decision = {
            "mode": "fixed",
            "round": world.turn_count,
            "topic": topic,
            "missing_slots": world.profile.missing_required_slots(),
            "chosen": [role.role_id for role in roles],
            "rationale": "固定顺序基线：按用户选择顺序依次发言",
        }
        world.scheduler_log = [*world.scheduler_log, decision][-30:]
        return decision
