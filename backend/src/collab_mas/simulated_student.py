"""硅基学生：按访谈状态自动生成下一轮提问。

M1 采用可解释的规则版：缺失关键信息优先补全，其次推进未覆盖的里程碑，
最后追问当前待确认问题。每个问题都带目标槽位与生成理由，便于追溯。
"""
from __future__ import annotations

from .substrate.world_model import TWIN_SLOT_LABELS

SLOT_QUESTIONS = {
    "school_tier": "我本科层次一般，考研择校时应该重点看什么？",
    "major": "我想跨考，专业背景这块需要怎么补？",
    "grade": "我现在大三，考研复习时间应该怎么安排？",
    "academic_record": "我均分不算高，考研复试会不会受影响？",
    "target_paths": "考研和跨考我还没定，路径该怎么选？",
}

MILESTONE_QUESTIONS = {
    "positioning": "考研择校时，院校和专业应该怎么比较？",
    "pathway": "考研和跨考路径，我该怎么选？",
    "timeline": "考研复习时间表应该怎么安排？",
}


class SimulatedStudent:
    """与 PersonaDirectory 对齐的轻量角色：只负责提问，不产出建议。"""

    def ask(self, world) -> dict:
        for slot in world.profile.missing_required_slots():
            if slot in SLOT_QUESTIONS:
                return {
                    "question": SLOT_QUESTIONS[slot],
                    "slot_target": slot,
                    "rationale": f"补全缺失的{TWIN_SLOT_LABELS.get(slot, slot)}",
                }
        covered = set(world.milestones_covered)
        for milestone, question in MILESTONE_QUESTIONS.items():
            if milestone not in covered:
                return {
                    "question": question,
                    "slot_target": None,
                    "rationale": f"推进未覆盖的{milestone}阶段",
                }
        if world.open_questions:
            question = world.open_questions[0]
            return {
                "question": f"关于「{question}」，你能再具体说明一下吗？",
                "slot_target": None,
                "rationale": "追问上一轮未确认的问题",
            }
        return {
            "question": "如果时间有限，我应该优先准备哪一项？",
            "slot_target": None,
            "rationale": "信息已齐备，收敛到执行优先级",
        }
