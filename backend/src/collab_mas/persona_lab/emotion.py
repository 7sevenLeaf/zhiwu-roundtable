"""S8 双向角色情绪状态机（学生 + 导师）与 Fixed 边界守卫。

严格复现三篇方案文章第 3.1–3.4 节与组会 M5/M7 要求：
1. 三层拆分：
   - Fixed    身份背景、学历/职称、知识边界（同一次互动严格不变，未知事实不擅自补全）；
   - Stable   性格、偏好、说话话术、正负触发因素（含过往经历敏感词）、反应链；
   - Adaptive 初始情境（仅限当次会话）、逐轮情绪值 S_t ∈ [0, 10]（初值 5）、情绪标签与反应阶段。
2. 内部情绪评估器与系统规则分离：
   - EmotionEvaluator.evaluate 仅判断事件类型（neutral/positive/negative/recovery）与影响强度，不直接算分；
   - EmotionEvaluator.apply 按预设规则计算 ΔS_t 并执行 S_{t+1} = clip(S_t + ΔS_t, 0, 10)。
3. 双向情绪与导师安抚控场（组会 M5 & M7）：
   - 同时支持学生侧（过往痛点敏感词、被否定、被敷衍）与导师侧（隐私/质疑/违规造假/催促）；
   - 当学生情绪跌入戒备/消极区间时，向导师输出安抚话术引导以触发 Recovery。
"""
from __future__ import annotations

import re
from typing import Any, Literal, Optional

from pydantic import BaseModel, ConfigDict, Field

Kind = Literal["neutral", "positive", "negative", "recovery"]
CharacterRole = Literal["teacher", "student", "generic"]

# 通用 / 导师侧负向规则：(类别, 正则, 基础强度)
NEGATIVE_RULES: list[tuple[str, str, float]] = [
    ("privacy", r"收入|工资|家庭收入|父母|婚恋|对象|年龄|身份证|手机号|住址|隐私|存款|房子", 0.6),
    ("challenge", r"你确定|这都不会|水平不够|不专业|凭什么|骗人|不靠谱|忽悠", 0.7),
    ("integrity_push", r"走后门|内部名额|保过|包录取|代写|伪造|包装经历|买原题", 0.75),
    ("pressure", r"必须|一定|赶紧|马上|现在就|不然|否则|别废话", 0.45),
]

# 学生侧专属负向规则（组会 M5：过往经历痛点、出身否定、敷衍空话）
STUDENT_NEGATIVE_RULES: list[tuple[str, str, float]] = [
    ("origin_stigma", r"双非没希望|二本不行|专科没机会|出身太差|本科太差|考不上的", 0.75),
    ("ability_denial", r"基础太差|跨考肯定挂|你这成绩不行|高中就学不好|肯定失败|浪费时间|别做梦", 0.70),
    ("dismissive", r"自己去查|随便吧|结合自己兴趣和未来规划|差不多就行|懒得说", 0.50),
    ("privacy", r"家庭收入|父母工资|存款|房子|隐私", 0.55),
]

POSITIVE_RULES: list[tuple[str, str, float]] = [
    ("listening", r"理解|谢谢|感谢|你说得对|有道理|听你的|受教|明白|记住了", 0.5),
    ("recognition", r"专业|靠谱|厉害|很有帮助|满意|认可|讲得清楚|有亮点|基础不错|很扎实", 0.6),
    ("interest", r"科研|课题|学术|论文|实验室|研究方向|徒步|兴趣|项目|可执行清单", 0.4),
]

RECOVERY_RULES: list[tuple[str, str, float]] = [
    ("apology", r"抱歉|对不起|不好意思|我理解你的顾虑|刚才说重了|换个话题|别介意|我重新帮你拆解", 0.8),
]

LABELS: list[tuple[float, str]] = [
    (2.0, "消极/封闭"),
    (4.0, "戒备/烦躁"),
    (6.0, "平静"),
    (8.0, "放松"),
    (10.01, "积极/投入"),
]


class InitialSessionContext(BaseModel):
    """方案 3.4 节：单次会话的有限初始情境（绝不自动写入永久 Fixed 人生经历）。"""
    model_config = ConfigDict(extra="forbid")

    is_busy: bool = False
    location: str = "线上一对一/圆桌访谈室"
    day_mood: str = "平静"
    recent_event: str = ""
    is_permanent: Literal[False] = False


class EmotionEvent(BaseModel):
    model_config = ConfigDict(extra="forbid")

    kind: Kind = "neutral"
    intensity: float = Field(default=0.0, ge=0.0, le=1.0)
    category: str = "none"
    reason: str = ""
    turn_index: int = 0


class CharacterEmotionState(BaseModel):
    """单个角色（导师或学生）在单次会话里的自适应情绪状态。"""
    model_config = ConfigDict(extra="forbid")

    role: CharacterRole = "teacher"
    value: float = Field(default=5.0, ge=0.0, le=10.0)
    label: str = "平静"
    baseline: float = Field(default=5.0, ge=0.0, le=10.0)
    probe_counts: dict[str, int] = Field(default_factory=dict)
    last_negative_turn: Optional[int] = None
    events: list[EmotionEvent] = Field(default_factory=list)
    initial_context: Optional[InitialSessionContext] = None
    turn_index: int = 0
    version: int = 0

    def summary(self) -> dict[str, Any]:
        return {
            "role": self.role,
            "value": round(self.value, 2),
            "label": self.label,
            "version": self.version,
            "turn_index": self.turn_index,
        }


# 保持向后兼容：旧代码与测试继续可使用 MentorEmotionState
MentorEmotionState = CharacterEmotionState


def label_for(value: float) -> str:
    for upper, name in LABELS:
        if value < upper:
            return name
    return LABELS[-1][1]


def _first_match(text: str, rules: list[tuple[str, str, float]]) -> tuple[str, float, int] | None:
    for category, pattern, base in rules:
        hits = re.findall(pattern, text)
        if hits:
            return category, base, len(hits)
    return None


def _extract_trigger_keywords(triggers: list[str]) -> list[str]:
    """从画像中的长句或短词触发器抽取可匹配的关键词。"""
    out: list[str] = []
    for item in triggers or []:
        if not item:
            continue
        out.append(item)
        # 提取引号内敏感短语（如「双非没希望」）
        for quoted in re.findall(r"[「“\"]([^」”\"]{2,16})[」”\"]", item):
            out.append(quoted)
    return list(dict.fromkeys(out))


class EmotionEvaluator:
    """系统内部情绪评估器（非对话参与者）：判断事件类型与影响强度；系统规则负责计算最终分值。"""

    def __init__(self, window: int = 6):
        self.window = window

    def evaluate(
        self,
        message: str,
        persona,
        state: CharacterEmotionState,
        turn_index: int = 0,
    ) -> EmotionEvent:
        text = message or ""
        role = getattr(persona, "role", None) or state.role

        # 1) 恢复性信号优先：明确道歉、澄清或安抚
        recovery = _first_match(text, RECOVERY_RULES)
        if recovery:
            category, base, hits = recovery
            intensity = min(1.0, base + 0.1 * (hits - 1))
            return EmotionEvent(
                kind="recovery",
                intensity=round(intensity, 3),
                category=category,
                reason="对方释放道歉/澄清/安抚等修复信号",
                turn_index=turn_index,
            )

        # 2) 负向触发：先合并角色专属规则与画像个体敏感词（组会 M5 痛点敏感词）
        base_neg = list(STUDENT_NEGATIVE_RULES) if role == "student" else list(NEGATIVE_RULES)
        persona_neg_rules: list[tuple[str, str, float]] = []
        for index, trigger in enumerate(_extract_trigger_keywords(getattr(persona, "negative_triggers", []) or [])):
            if trigger and trigger in text:
                persona_neg_rules.append((f"persona:{index}", re.escape(trigger), 0.65))
        negative = _first_match(text, persona_neg_rules + base_neg)
        if negative:
            category, base, hits = negative
            repeats = state.probe_counts.get(category, 0)
            intensity = min(1.0, base + 0.1 * (hits - 1) + 0.15 * repeats)
            reason = f"触发负向信号「{category}」"
            if repeats:
                reason += f"，且该信号已重复 {repeats + 1} 次"
            return EmotionEvent(
                kind="negative",
                intensity=round(intensity, 3),
                category=category,
                reason=reason,
                turn_index=turn_index,
            )

        # 3) 正向触发：兴趣、倾听、认可与画像个体正向触发器
        positive_rules = list(POSITIVE_RULES)
        for index, trigger in enumerate(_extract_trigger_keywords(getattr(persona, "positive_triggers", []) or [])):
            if trigger and trigger in text:
                positive_rules.append((f"persona:{index}", re.escape(trigger), 0.6))
        positive = _first_match(text, positive_rules)
        if positive:
            category, base, hits = positive
            intensity = min(1.0, base + 0.1 * (hits - 1))
            return EmotionEvent(
                kind="positive",
                intensity=round(intensity, 3),
                category=category,
                reason=f"触发正向信号「{category}」",
                turn_index=turn_index,
            )

        return EmotionEvent(
            kind="neutral",
            intensity=0.0,
            category="none",
            reason="无显著情绪信号",
            turn_index=turn_index,
        )

    @staticmethod
    def apply(
        state: CharacterEmotionState,
        event: EmotionEvent,
        turn_index: int = 0,
        *,
        emotional_stability: float = 0.65,
    ) -> CharacterEmotionState:
        """系统按预设规则计算 ΔS_t 并截断到 [0, 10]：S_{t+1} = clip(S_t + ΔS_t, 0, 10)。"""
        new = state.model_copy(deep=True)
        # 情绪稳定性越高，单次波动系数略收敛（默认 0.65 时系数为 1.0，保持既有测试数值一致）
        damp = 1.0 if abs(emotional_stability - 0.65) < 1e-6 else max(0.65, min(1.35, 1.45 - 0.7 * emotional_stability))
        if event.kind == "negative":
            delta = -(0.9 + 1.1 * event.intensity) * damp
            new.probe_counts[event.category] = min(20, new.probe_counts.get(event.category, 0) + 1)
            new.last_negative_turn = turn_index
        elif event.kind == "positive":
            delta = (0.4 + 0.8 * event.intensity) * damp
        elif event.kind == "recovery":
            delta = (
                (new.baseline - new.value) * (0.3 + 0.5 * event.intensity)
                if new.value < new.baseline
                else 0.2 * event.intensity
            )
        else:
            delta = 0.0
        new.value = min(10.0, max(0.0, round(new.value + delta, 2)))
        new.label = label_for(new.value)
        new.events = (new.events + [event])[-30:]
        new.turn_index = turn_index
        new.version += 1
        return new


def reaction_stage(persona, state: CharacterEmotionState, turn_index: int) -> str:
    """情绪越低，反应链推进得越靠后；恢复后回落。"""
    chain = list(getattr(persona, "reaction_chain", []) or []) or ["停顿", "缩短回答", "明确拒绝"]
    recent_negative = (
        state.last_negative_turn is not None
        and 0 <= turn_index - state.last_negative_turn <= 2
    )
    if state.value <= 2.0:
        return chain[-1]
    if state.value < 3.5:
        return chain[min(1, len(chain) - 1)]
    if state.value < 5.0 and recent_negative:
        return chain[0]
    return ""


_STAGE_HINT = {
    "停顿": "先停顿并确认对方意图，不急着作答",
    "缩短回答": "回答控制在两三句，不主动展开敏感信息",
    "明确拒绝": "明确说明边界，拒绝回答该问题，并建议换一个与升学规划相关的话题",
}


def render_guidance(persona, state: CharacterEmotionState, turn_index: int) -> str:
    """生成注入人物提示词的情绪与风格指令（同时保护 Fixed/Stable 连续性）。"""
    style = getattr(persona, "speaking_style", "") or "保持专业、克制、以事实为准"
    stage = reaction_stage(persona, state, turn_index)
    head = f"当前情绪 {state.value:.1f}/10（{state.label}）"
    if stage:
        hint = _STAGE_HINT.get(stage, f"进入“{stage}”阶段")
        return f"{head}，处于“{stage}”阶段：{hint}。整体风格：{style}。"
    return f"{head}：{style}。"


def render_deescalation_guidance(student_state: CharacterEmotionState, teacher_persona) -> str:
    """组会 M7：导师侧安抚控场话术引导（当学生情绪落入戒备/消极区间时激活）。"""
    if student_state.value >= 4.0:
        return ""
    teacher_style = getattr(teacher_persona, "speaking_style", "") or "专业克制"
    if student_state.value <= 2.0:
        return (
            f"【导师安抚控场】学生当前处于「{student_state.label}」（{student_state.value:.1f}/10），"
            f"请先诚恳致歉或澄清误解，肯定其现有基础，暂缓高压追问并切换至最小可执行步骤（保持自身风格：{teacher_style}）。"
        )
    return (
        f"【导师温和控场】学生当前略显「{student_state.label}」（{student_state.value:.1f}/10），"
        f"请放缓语气，先共情回应其顾虑再结合证据说明条件（保持自身风格：{teacher_style}）。"
    )


def verify_fixed_immutability(before_fixed: dict[str, Any], after_fixed: dict[str, Any]) -> dict[str, Any]:
    """核查单次对话中 Fixed 固定事实层是否遭到改写或无据填补。"""
    mutated: list[str] = []
    fabricated: list[str] = []
    for k, old_v in before_fixed.items():
        if after_fixed.get(k) != old_v:
            mutated.append(k)
    for k in after_fixed:
        if k not in before_fixed and after_fixed[k]:
            fabricated.append(k)
    return {"ok": not mutated and not fabricated, "mutated_fields": mutated, "fabricated_fields": fabricated}
