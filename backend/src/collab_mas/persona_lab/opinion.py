"""S8 观点/意向演化与个体化 Trade-off 平衡机制（组会 M6）。

核心要求（来自 2026-12-03 组会 04:15–04:45）：
1. 不仅情绪会变化，学生在多轮圆桌讨论中对升学/就业路径的观点与意向也可能变化
   （例如原本一心考研，听完就业紧迫性与风险分析后转向「先求职/保底工作」）；
2. 但绝不能「一劝就变」导致人设漂移，必须建立个体化 Trade-off（平衡阈值）：
   - 不同画像因开放性/尽责性/戒备度不同，持有不同的 `tradeoff_threshold`；
   - 仅当来自有据论点的累计权衡分跨越该人物的阈值，且当前情绪未处于封闭抵触状态时，
     Adaptive 层的 `current_stance` 才发生可解释迁移并记录完整理由。
"""
from __future__ import annotations

import re
from typing import Any

from pydantic import BaseModel, ConfigDict, Field

PATH_KEYWORDS: dict[str, tuple[str, ...]] = {
    "考研": ("考研", "初试", "复试", "调剂", "统考", "二战"),
    "保研": ("保研", "推免", "夏令营", "预推免", "九推"),
    "就业": ("就业", "找工作", "秋招", "春招", "实习", "Offer", "入职", "薪资", "考公", "选调"),
    "读博": ("读博", "申博", "直博", "硕博连读", "申请考核", "科研", "课题组"),
    "留学": ("留学", "出国", "港三", "海外", "中外合办", "雅思", "托福"),
    "跨考": ("跨考", "跨专业", "转专业", "换方向"),
}

EVIDENCE_ARGUMENT_RE = re.compile(r"(数据|报录比|分数线|时间成本|周期|风险|就业率|门槛|简章|对比|止损|双线|条件|机会成本)")


class OpinionShiftEvent(BaseModel):
    model_config = ConfigDict(extra="forbid")

    turn_index: int
    from_stance: str
    to_stance: str
    cumulative_pressure: float
    threshold: float
    rationale: str


class OpinionState(BaseModel):
    """单个角色的动态观点与意向权衡状态（Adaptive 层）。"""
    model_config = ConfigDict(extra="forbid")

    initial_stance: str
    current_stance: str
    tradeoff_threshold: float = Field(default=0.60, ge=0.1, le=1.0)
    pressure_by_path: dict[str, float] = Field(default_factory=dict)
    shift_history: list[OpinionShiftEvent] = Field(default_factory=list)


def detect_initial_stance(text: str) -> str:
    for path, kws in PATH_KEYWORDS.items():
        if any(kw in (text or "") for kw in kws):
            return path
    return "考研"


class OpinionEvolutionEngine:
    """基于个体化 Trade-off 阈值的可控观点演化引擎。"""

    def evaluate_turn(
        self,
        state: OpinionState,
        utterance: str,
        *,
        turn_index: int,
        emotion_value: float = 5.0,
        has_evidence: bool = True,
    ) -> tuple[OpinionState, OpinionShiftEvent | None]:
        """根据本轮外部论述评估观点压力；仅当有据论点累计跨过阈值且情绪未封闭时迁移。"""
        new = state.model_copy(deep=True)
        # 情绪极度消极/封闭（<= 2.5）时拒绝接受说服，观点不漂移
        if emotion_value <= 2.5:
            return new, None

        text = utterance or ""
        # 识别本轮重点论证的备选路径
        candidate_scores: dict[str, float] = {}
        for path, kws in PATH_KEYWORDS.items():
            if path == new.current_stance:
                continue
            hits = sum(1 for kw in kws if kw in text)
            if hits > 0:
                evidence_bonus = 0.20 if (has_evidence and EVIDENCE_ARGUMENT_RE.search(text)) else 0.05
                # 情绪越积极，倾听开放度越高
                emotion_factor = 0.7 if emotion_value < 4.0 else (1.15 if emotion_value >= 7.0 else 1.0)
                candidate_scores[path] = round((0.16 * min(hits, 3) + evidence_bonus) * emotion_factor, 4)

        if not candidate_scores:
            return new, None

        for path, delta in candidate_scores.items():
            new.pressure_by_path[path] = round(min(1.5, new.pressure_by_path.get(path, 0.0) + delta), 4)

        # 检查是否有备选路径跨过个体化 Trade-off 阈值
        best_path, best_pressure = max(new.pressure_by_path.items(), key=lambda x: x[1])
        if best_path != new.current_stance and best_pressure >= new.tradeoff_threshold:
            shift = OpinionShiftEvent(
                turn_index=turn_index,
                from_stance=new.current_stance,
                to_stance=best_path,
                cumulative_pressure=best_pressure,
                threshold=new.tradeoff_threshold,
                rationale=(
                    f"经多轮有据对比，备选路径「{best_path}」的累计权衡分（{best_pressure:.2f}）"
                    f"超过个体权衡阈值（{new.tradeoff_threshold:.2f}），在保持长期倾向连续的前提下调整阶段意向"
                ),
            )
            new.current_stance = best_path
            new.shift_history.append(shift)
            return new, shift

        return new, None

    @staticmethod
    def summary(state: OpinionState) -> dict[str, Any]:
        return {
            "initial_stance": state.initial_stance,
            "current_stance": state.current_stance,
            "shifted": state.current_stance != state.initial_stance,
            "tradeoff_threshold": state.tradeoff_threshold,
            "pressure_by_path": dict(state.pressure_by_path),
            "shifts": [s.model_dump() for s in state.shift_history],
        }
