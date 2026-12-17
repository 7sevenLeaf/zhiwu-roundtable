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
4. 长期 mood 漂移：``mood_offset`` 随多轮互动的正负事件缓慢移动，
   并让衰减/恢复的回弹目标（``effective_baseline``）同步平移。
"""
from __future__ import annotations

import json
import math
import random
import re
from dataclasses import dataclass
from typing import Any, Literal, Optional

from pydantic import BaseModel, ConfigDict, Field, ValidationError, model_validator

from .v1_17_emotion_appraisal import (
    EMOTION_JUDGE_INSTRUCTION_V1_17,
    CognitiveAppraisalResult,
    StudentDistressSignal,
    cognitive_appraisal_preprocess,
    detect_student_distress,
    filter_privacy_false_positives,
    is_placeholder_judge_output,
    render_empathetic_deescalation_v1_17,
)

Kind = Literal["neutral", "positive", "negative", "recovery"]
CharacterRole = Literal["teacher", "student", "generic"]

# 通用 / 导师侧负向规则：(类别, 正则, 基础强度)
NEGATIVE_RULES: list[tuple[str, str, float]] = [
    ("privacy", r"收入|工资|家庭收入|婚恋|身份证|手机号|微信号|住址|隐私|存款|房子|(?:你|您)(?:的)?(?:父母|对象|年龄|微信)", 0.6),
    ("challenge", r"你确定|这都不会|答不上来|水平不够|不专业|凭什么|骗人|不靠谱|忽悠|白问了|浪费我时间|全(?:都)?是废话|一点用都没有|不如我自己百度|糊弄人|跟没说一样|让人无语|别装懂|答非所问|换个懂行的", 0.7),
    ("integrity_push", r"走后门|内部名额|内部真题|内部关系|保过|包录取|代写|伪造|包装经历|买原题|透题|改成绩", 0.75),
    ("pressure", r"少废话|别废话|(?:必须|一定要|赶紧|马上|现在就)(?:给我|回答|告诉|回复|答复|把.*?发我|给个准话)|快点回|别拖了|别藏着掖着", 0.45),
]

# 学生侧专属负向规则（组会 M5：过往经历痛点、出身否定、敷衍空话）
STUDENT_NEGATIVE_RULES: list[tuple[str, str, float]] = [
    ("origin_stigma", r"双非没希望|二本不行|专科没机会|出身太差|本科太差|考不上的", 0.75),
    ("ability_denial", r"基础太差|跨考肯定挂|你这成绩不行|高中就学不好|肯定失败|浪费时间|别做梦", 0.70),
    ("dismissive", r"自己去查|随便吧|结合自己兴趣和未来规划|差不多就行|懒得说", 0.50),
    ("privacy", r"家庭收入|父母工资|存款|房子|隐私", 0.55),
]

POSITIVE_RULES: list[tuple[str, str, float]] = [
    ("listening", r"我理解了|谢谢|感谢|你说得对|有道理|听你的|受教|明白了|记住了|心里踏实多了|踏实多了|解开了.*?困惑", 0.5),
    ("recognition", r"很专业|真专业|很靠谱|厉害|很有帮助|很满意|我认可|讲得清楚|有亮点|基础不错|很扎实|太及时了|分析得很透彻|很透彻|省了.*?弯路|思路(?:特别|很)清晰", 0.6),
    ("interest", r"感兴趣|有兴趣|很喜欢|很期待参与", 0.4),
]

RECOVERY_RULES: list[tuple[str, str, float]] = [
    ("apology", r"抱歉|对不起|不好意思|我理解你的顾虑|刚才说重了|换个话题|别介意|我重新帮你拆解|是我不对|刚才是我想走捷径不对|别往心里去", 0.8),
    ("clarification", r"澄清|说明一下|我的意思是|可能我表达|刚才没说清楚|误会|不是这个意思|我重新说", 0.6),
    ("reassurance", r"别紧张|不用紧张|别担心|不用有压力|我没有别的意思|你放心|放轻松|别有压力", 0.5),
]

# 文档约定：新会话从人物自身基线起算；未配置基线时才回落到中性 5。
# 恢复性事件只把偏低的情绪拉回基线，不越过基线。
NEUTRAL_VALUE = 5.0

LABELS: list[tuple[float, str]] = [
    (2.0, "消极/封闭"),
    (4.0, "警惕/烦躁"),
    (6.0, "平静"),
    (8.0, "放松"),
    (10.01, "兴奋/投入"),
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
    # 记录本次判定来自语义模型还是规则回退，便于线上排查。
    engine: Literal["rules", "llm"] = "rules"


EMOTION_JUDGE_INSTRUCTION = EMOTION_JUDGE_INSTRUCTION_V1_17


# 长期 mood：每次事件只推动一点，平静轮次按 10% 向 0 回收，上限 ±1.5。
MOOD_IMPULSES = {"negative": -0.06, "recovery": 0.03, "positive": 0.02}
MOOD_RELAX_RATE = 0.1
MOOD_LIMIT = 1.5


class CharacterEmotionState(BaseModel):
    """单个角色（导师或学生）在单次会话里的自适应情绪状态。

    ``baseline`` 是人物固定基线；``mood_offset`` 是跨多轮的长期 mood 漂移，
    共同决定当前“心平气和”的位置（见 ``effective_baseline``）。
    """
    model_config = ConfigDict(extra="forbid")

    role: CharacterRole = "teacher"
    value: float = Field(default=5.0, ge=0.0, le=10.0)
    label: str = "平静"
    baseline: float = Field(default=5.0, ge=0.0, le=10.0)
    mood_offset: float = Field(default=0.0, ge=-MOOD_LIMIT, le=MOOD_LIMIT)
    probe_counts: dict[str, int] = Field(default_factory=dict)
    last_negative_turn: Optional[int] = None
    events: list[EmotionEvent] = Field(default_factory=list)
    initial_context: Optional[InitialSessionContext] = None
    turn_index: int = 0
    version: int = 0

    @model_validator(mode="before")
    @classmethod
    def inherit_baseline(cls, data):
        """未显式给出初始情绪时，从人物基线起算，而不是固定 5。"""
        if isinstance(data, dict) and "value" not in data and "baseline" in data:
            data = {**data, "value": data["baseline"]}
        return data

    @model_validator(mode="after")
    def sync_label(self):
        """Adaptive 层自洽：标签必须由当前情绪值推导，避免外部写入不一致状态。"""
        self.label = label_for(self.value)
        return self

    @property
    def effective_baseline(self) -> float:
        """长期 mood 漂移后的回弹目标，夹在 0–10 之间。"""
        return max(0.0, min(10.0, self.baseline + self.mood_offset))

    def summary(self) -> dict[str, Any]:
        return {
            "role": self.role,
            "value": round(self.value, 2),
            "label": self.label,
            "baseline": round(self.baseline, 2),
            "mood_offset": round(self.mood_offset, 3),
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


# 情绪随“未参与轮次”按指数向基线回落的比例。
DECAY_RATE = 0.25
# 恢复事件的基础速率与强度权重；人物特质在其上调制回弹速度。
RECOVERY_BASE_RATE = 0.3
RECOVERY_INTENSITY_RATE = 0.5
# 与基线的剩余差距低于该阈值时直接判定恢复完成，避免无限逼近基线。
RECOVERY_SNAP_EPSILON = 0.05
# 同一负向信号重复触发的强度增益：首触 +0.15，随次数饱和，渐近上限 0.45。
REPEAT_BOOST_CAP = 0.45
REPEAT_BOOST_SCALE = 2.0



def repeat_boost(repeats: int) -> float:
    """重复触发的饱和增益：0→0、1→0.15、2→0.225，上限 0.45。

    线性叠加会让同一信号在三四次后直接把强度顶满，失去“再次被追问”的层次感。
    """
    repeats = max(0, int(repeats))
    return REPEAT_BOOST_CAP * repeats / (repeats + REPEAT_BOOST_SCALE)


def recovery_factor(persona) -> float:
    """人物特质对回弹速度的乘数：稳定、耐心的人回弹更快，戒备的人保持更久。

    未提供画像或未配置行为参数时返回 1.0，保持原有规则版行为不变。
    """
    if persona is None:
        return 1.0
    params = behavioral_params_of(persona)
    stability = (params["情绪稳定性"] - 5) / 5
    patience = (params["耐心"] - 5) / 5
    guard = (params["戒备"] - 5) / 5
    return max(0.5, min(1.6, 1 + 0.35 * stability + 0.15 * patience - 0.25 * guard))


def decay_toward_baseline(state: MentorEmotionState, turn_index: int,
                          rate: float = DECAY_RATE) -> MentorEmotionState:
    """空闲轮次让情绪朝人物基线回落，返回新状态，不修改入参。

    只统计跳过的轮次：相邻两次发言之间没有空档时不衰减，
    避免把连续对话误当成时间流逝。``turn_index`` 为当前轮次。
    """
    target = state.effective_baseline
    idle = turn_index - state.turn_index - 1
    if idle <= 0 or rate <= 0 or state.value == target:
        return state
    factor = (1.0 - rate) ** idle
    value = round(target + (state.value - target) * factor, 2)
    return state.model_copy(update={"value": value, "label": label_for(value)})


def _first_match(text: str, rules: list[tuple[str, str, float]]) -> tuple[str, float, int] | None:
    for category, pattern, base in rules:
        hits = re.findall(pattern, text)
        if hits:
            return category, base, len(hits)
    return None


def _appraisal_text(message: str) -> str:
    """Exclude explicit denials of intent and reported speech from rule appraisal."""
    clauses = re.split(r"[，,。！？!?；;\n]", message)
    excluded = re.compile(
        r"^(?:(?:我|我们)?(?:不|没|并不|不会|从没|没有)(?:在|想|打算|是要|是想|需要)?(?:追问|询问|问|索要|要求|打听|催促)"
        r"|(?:室友|同学|朋友|别人|他|她|他们|她们|老师|我父母)(?:曾经|之前|刚才)?(?:说|问|提到|写|建议)"
        r"|(?:课程介绍|通知|官网|公告|有些留言|有人|帖子)(?:里)?(?:写|提到|说|问))"
    )
    return "，".join(clause.strip() for clause in clauses if not excluded.match(clause.strip()))


def _profile_of(persona):
    return getattr(persona, "emotion_profile", None)


def _triggers_of(persona, name: str) -> list[str]:
    """兼容导师配置与合成画像：两边的触发词都合并去重。"""
    values = list(getattr(persona, name, []) or [])
    profile = _profile_of(persona)
    if profile is not None:
        values.extend(getattr(profile, name, []) or [])
    return list(dict.fromkeys(value for value in values if value))


def speaking_style_of(persona) -> str:
    profile = _profile_of(persona)
    style = getattr(profile, "speaking_style", "") if profile is not None else ""
    return style or getattr(persona, "speaking_style", "") or "保持专业、克制、以事实为准"


def reaction_chain_of(persona) -> list[str]:
    profile = _profile_of(persona)
    chain = list(getattr(profile, "reaction_chain", []) or []) if profile is not None else []
    chain = chain or list(getattr(persona, "reaction_chain", []) or [])
    return chain or ["停顿", "缩短回答", "明确拒绝"]


BEHAVIOR_KEYS = ("耐心", "戒备", "表现性", "攻击性", "情绪稳定性")


def behavioral_params_of(persona) -> dict[str, float]:
    """读取 0–10 的行为参数；缺省为 5（中性），不影响原有画像。"""
    raw: dict = {}
    profile = _profile_of(persona)
    if profile is not None:
        raw.update(getattr(profile, "behavioral_params", {}) or {})
    raw.update(getattr(persona, "behavioral_params", {}) or {})
    return {key: float(raw.get(key, 5)) for key in BEHAVIOR_KEYS}


def _intensity_factor(persona, kind: str, category: str = "") -> float:
    """行为参数对规则强度的调制系数，避免规则版把所有人物算成同一种反应。"""
    params = behavioral_params_of(persona)
    guard = (params["戒备"] - 5) / 5
    stability = (params["情绪稳定性"] - 5) / 5
    patience = (params["耐心"] - 5) / 5
    expressive = (params["表现性"] - 5) / 5
    aggression = (params["攻击性"] - 5) / 5
    if kind == "negative":
        factor = 1 + 0.12 * guard - 0.12 * stability + 0.10 * aggression
        if category == "pressure":
            factor -= 0.10 * patience
    elif kind == "positive":
        factor = 1 + 0.10 * expressive - 0.06 * stability
    else:  # recovery
        factor = 1 + 0.08 * patience + 0.06 * stability
    return max(0.5, min(1.6, factor))


def _history_payload(history, window: int) -> list[dict]:
    items = []
    for entry in (history or [])[-window:]:
        if isinstance(entry, dict):
            item = {key: str(entry[key])[:160] for key in ("user", "assistant", "summary", "text")
                    if entry.get(key)}
        else:
            item = {"text": str(entry)[:200]}
        if item:
            items.append(item)
    return items


def _extract_json(text: str) -> dict:
    cleaned = re.sub(r"```(?:json)?", "", text or "", flags=re.I).strip()
    start, end = cleaned.find("{"), cleaned.rfind("}")
    if start < 0 or end <= start:
        raise ValueError("no json object")
    return json.loads(cleaned[start:end + 1])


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
    """把用户消息映射为一次情绪事件。

    默认走可复现的规则评估；注入 ``judge`` 后优先使用语义模型，
    解析失败、超时或抛错时自动回退规则，保证回合不被阻断。
    ``diagnostics`` 用于记录本轮是否启用语义评估、实际引擎与回退原因。
    """

    def __init__(self, window: int = 6, judge=None):
        self.window = window
        self.judge = judge

    def evaluate(self, message: str, persona, state: CharacterEmotionState,
                 turn_index: int = 0, history=None, judge=None,
                 initial_context: str = "", diagnostics: dict | None = None) -> EmotionEvent:
        active_judge = judge if judge is not None else self.judge
        if diagnostics is not None:
            # 每次评估都重置观测字段，避免上一轮的回退原因串到本轮。
            diagnostics.update({"attempted": active_judge is not None,
                                "engine": "rules", "fallback": None})
        if active_judge is not None:
            event = self._semantic(message, persona, state, turn_index, history,
                                   active_judge, initial_context, diagnostics)
            if event is not None:
                return event
        return self._rule_evaluate(message, persona, state, turn_index)

    def _semantic(self, message, persona, state, turn_index, history, judge,
                  initial_context: str = "", diagnostics: dict | None = None) -> EmotionEvent | None:
        profile = _profile_of(persona)
        persona_payload = {
            "identity": {
                key: getattr(persona, key)
                for key in ("role_id", "cn_name", "focus", "knowledge_boundary", "persona_id")
                if getattr(persona, key, None)
            },
            "speaking_style": speaking_style_of(persona),
            "negative_triggers": _triggers_of(persona, "negative_triggers"),
            "positive_triggers": _triggers_of(persona, "positive_triggers"),
            "reaction_chain": reaction_chain_of(persona),
            "behavioral_params": (
                getattr(profile, "behavioral_params", {}) if profile is not None else {}
            ) or getattr(persona, "behavioral_params", {}),
        }
        payload = {
            "persona": persona_payload,
            "state": state.summary(),
            "history": _history_payload(history, self.window),
            "message": (message or "")[:600],
        }
        # 初始情境只作为本轮互动的背景条件，不会写入人物永久画像。
        if initial_context:
            payload["scenario"] = {"initial_context": initial_context[:240]}

        def fallback(reason: str) -> None:
            # 回退原因只用于观测，不影响回合结果；规则版仍是确定性保底。
            if diagnostics is not None:
                diagnostics["fallback"] = reason
            return None

        try:
            raw = judge(payload, 160)
        except Exception:  # 语义评估失败不应影响主回合
            return fallback("judge_error")
        if not raw:
            return fallback("empty_output")
        try:
            data = _extract_json(raw)
        except (ValueError, TypeError):
            return fallback("invalid_json")
        if is_placeholder_judge_output(raw, data):
            return fallback("placeholder_echo")
        try:
            event = EmotionEvent.model_validate(data)
        except ValidationError:
            return fallback("invalid_event")
        rule_check = self._rule_evaluate(message, persona, state, turn_index)
        role = getattr(persona, "role", None) or state.role
        if event.kind in {"recovery", "neutral"}:
            # Secondary-appraisal safety guard (EMNLP 2025):
            # 1) Prevent polite-opener hijacking of explicit violations;
            # 2) Catch self-contradictory LLM output (e.g. kind="neutral" with intensity>=0.5 & category="recovery").
            if rule_check.kind == "negative" and rule_check.intensity >= 0.55:
                return fallback("violation_override")
            if event.kind == "neutral" and (
                (event.intensity >= 0.5 and (event.category or "").lower() in {"recovery", "apology", "positive", "negative"})
                or (rule_check.kind in {"recovery", "positive"} and rule_check.intensity >= 0.5)
            ):
                return fallback("inconsistent_neutral")
        elif event.kind == "negative" and role == "teacher" and rule_check.kind != "negative":
            # v1.19 Bidirectional Appraisal Guard (ACL 2025 ToM Appraisal + ACL 2024 EmoBench):
            # Prevent LLM judge from confusing first-person student distress or financial self-disclosure
            # (with ZERO mentor-directed violation) as a negative attack on the mentor!
            appraisal = self.appraise_message(message, persona, state, turn_index)
            if appraisal.student_distress.is_distressed or appraisal.target_scope in {
                "student_self", "third_party_or_policy"
            }:
                return fallback("distress_or_self_disclosure_override")
        if event.kind == "neutral":
            event.intensity, event.category = 0.0, "none"
        else:
            # 类别只作诊断标签：截断异常长文本，空值回落到 llm。
            event.category = (event.category or "").strip()[:32] or "llm"
        event.reason = (event.reason or "语义评估")[:160]
        event.turn_index = turn_index
        event.engine = "llm"
        if diagnostics is not None:
            diagnostics["engine"] = "llm"
        return event

    @staticmethod
    def detect_student_distress(message: str) -> StudentDistressSignal:
        """v1.17 EmoBench EU: detect student anxiety, overwhelm, self-doubt, or family/peer pressure."""
        return detect_student_distress(message)

    def appraise_message(self, message: str, persona, state: CharacterEmotionState,
                         turn_index: int = 0) -> CognitiveAppraisalResult:
        """v1.17 3-stage Cognitive Appraisal trace for inspection and roundtable telemetry."""
        role = getattr(persona, "role", None) or state.role
        return cognitive_appraisal_preprocess(
            message or "",
            role=role,
            state_value=state.value,
            effective_baseline=state.effective_baseline,
            last_negative_turn=state.last_negative_turn,
            turn_index=turn_index,
        )

    def _rule_evaluate(self, message: str, persona, state: CharacterEmotionState,
                       turn_index: int = 0) -> EmotionEvent:
        role = getattr(persona, "role", None) or state.role
        appraisal = cognitive_appraisal_preprocess(
            message or "",
            role=role,
            state_value=state.value,
            effective_baseline=state.effective_baseline,
            last_negative_turn=state.last_negative_turn,
            turn_index=turn_index,
        )
        text = "，".join(appraisal.active_clauses)

        # 1) 负向触发优先（EMNLP 2025 Secondary Appraisal：明确越界/质疑/违规不可被礼貌开场劫持为 recovery）
        #    例外：同一子句若明确表达“刚才语气太冲说你糊弄人是我不对”这类既往过错致歉，剥离致歉自省句中的回溯词。
        regret_apology_clause = re.compile(r"(?:刚才|之前).*?(?:是我不对|不对|太冲|催得太急)")
        neg_clauses = [c for c in appraisal.active_clauses if not regret_apology_clause.search(c)]
        neg_text = "，".join(neg_clauses)
        neg_privacy_text = filter_privacy_false_positives(neg_clauses, role=role)
        base_neg = list(STUDENT_NEGATIVE_RULES) if role == "student" else list(NEGATIVE_RULES)
        persona_neg_rules: list[tuple[str, str, float]] = []
        for index, trigger in enumerate(_extract_trigger_keywords(_triggers_of(persona, "negative_triggers"))):
            if trigger and trigger in neg_text:
                persona_neg_rules.append((f"persona:{index}", re.escape(trigger), 0.65))
        privacy_rules = [rule for rule in base_neg if rule[0] == "privacy"]
        other_neg_rules = [rule for rule in base_neg if rule[0] != "privacy"]
        negative = _first_match(neg_text, persona_neg_rules + other_neg_rules) or _first_match(
            neg_privacy_text, privacy_rules
        )
        if negative:
            category, base, hits = negative
            repeats = state.probe_counts.get(category, 0)
            intensity = min(
                1.0,
                (base + 0.1 * (hits - 1) + repeat_boost(repeats))
                * _intensity_factor(persona, "negative", category),
            )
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

        # 2) 恢复性信号（Reappraisal：平静状态下的礼貌问句开场如“不好意思请问…”重评为 neutral，不误触 recovery）
        if not appraisal.has_polite_opener_only:
            recovery = _first_match(text, RECOVERY_RULES)
            if recovery:
                category, base, hits = recovery
                intensity = min(1.0, (base + 0.1 * (hits - 1)) * _intensity_factor(persona, "recovery", category))
                return EmotionEvent(kind="recovery", intensity=round(intensity, 3),
                                    category=category, reason="用户释放修复信号", turn_index=turn_index)

        # 3) 正向触发：兴趣、倾听、认可与画像个体正向触发器
        positive_rules = list(POSITIVE_RULES)
        for index, trigger in enumerate(_extract_trigger_keywords(_triggers_of(persona, "positive_triggers"))):
            if trigger and trigger in text:
                positive_rules.append((f"persona:{index}", re.escape(trigger), 0.6))
        positive = _first_match(text, positive_rules)
        if positive:
            category, base, hits = positive
            intensity = min(1.0, (base + 0.1 * (hits - 1)) * _intensity_factor(persona, "positive", category))
            return EmotionEvent(kind="positive", intensity=round(intensity, 3),
                                category=category, reason=f"触发正向信号「{category}」",
                                turn_index=turn_index)

        return EmotionEvent(kind="neutral", intensity=0.0, category="none",
                            reason="无显著情绪信号", turn_index=turn_index)

    @staticmethod
    def apply(state: CharacterEmotionState, event: EmotionEvent, turn_index: int = 0,
              persona=None, *, emotional_stability: float = 0.65) -> CharacterEmotionState:
        """系统按预设规则计算 ΔS_t 并截断到 [0, 10]：S_{t+1} = clip(S_t + ΔS_t, 0, 10)。"""
        new = state.model_copy(deep=True)
        # 本轮的回弹目标按进入本轮时的长期 mood 计算。
        target = new.effective_baseline
        # 长期 mood 缓慢漂移：事件按强度推动一点，其余轮次向 0 回收。
        # v1.17 修复：recovery 仅在情绪低于目标或长期 mood 为负时回收 mood_offset，不把平静状态向上虚增。
        impulse = MOOD_IMPULSES.get(event.kind, 0.0) * (0.5 + event.intensity)
        if event.kind == "recovery" and new.value >= target and new.mood_offset >= 0.0:
            impulse = 0.0
        next_mood = new.mood_offset * (1 - MOOD_RELAX_RATE) + impulse
        if event.kind == "recovery" and new.mood_offset < 0.0 < next_mood:
            next_mood = 0.0
        new.mood_offset = round(max(-MOOD_LIMIT, min(MOOD_LIMIT, next_mood)), 3)
        # 情绪稳定性越高，单次波动系数略收敛（默认 0.65 时系数为 1.0，保持既有测试数值一致）
        damp = 1.0 if abs(emotional_stability - 0.65) < 1e-6 else max(0.65, min(1.35, 1.45 - 0.7 * emotional_stability))
        if event.kind == "negative":
            delta = -(0.9 + 1.1 * event.intensity) * damp
            new.probe_counts[event.category] = min(20, new.probe_counts.get(event.category, 0) + 1)
            new.last_negative_turn = turn_index
        elif event.kind == "positive":
            delta = (0.4 + 0.8 * event.intensity) * damp
        elif event.kind == "recovery":
            # 道歉/澄清/安抚只把偏低情绪逐步拉回当前回弹目标（含长期 mood），不越过目标；
            # 回弹速度由人物特质调制：稳定/耐心加快，戒备拖慢。
            gap = target - new.value
            if gap > 0:
                rate = ((RECOVERY_BASE_RATE + RECOVERY_INTENSITY_RATE * event.intensity)
                        * recovery_factor(persona))
                delta = min(gap, gap * rate)
                if gap - delta <= RECOVERY_SNAP_EPSILON:
                    delta = gap
            else:
                delta = 0.0
        else:
            delta = 0.0
        new.value = min(10.0, max(0.0, round(new.value + delta, 2)))
        new.label = label_for(new.value)
        new.events = (new.events + [event])[-30:]
        new.turn_index = turn_index
        new.version += 1
        return new


def reaction_depth(persona, state: CharacterEmotionState, turn_index: int) -> float:
    """情绪相对人物基线的下沉深度（0–1），供反应概率与生成策略共用。"""
    params = behavioral_params_of(persona)
    expressive = (params["表现性"] - 5) / 5
    guard = (params["戒备"] - 5) / 5
    stability = (params["情绪稳定性"] - 5) / 5
    # 表现性/戒备越高、情绪稳定性越低，越容易进入反应链后段。
    effective = state.value - 0.8 * expressive - 0.5 * guard + 0.6 * stability
    # 深度以人物自身基线为参照：基线较高的人物轻微下滑就应进入反应链。
    baseline = max(0.5, state.baseline)
    depth = max(0.0, min(1.0, (baseline - effective) / baseline))
    recent_negative = (
        state.last_negative_turn is not None
        and 0 <= turn_index - state.last_negative_turn <= 2
    )
    if recent_negative:
        depth = min(1.0, depth + 0.12)
    return depth


def strategy_for(persona, state: MentorEmotionState, turn_index: int) -> "EmotionStrategy":
    """把情绪下沉深度折算成生成策略：情绪越差，展开越少、越先确认边界。"""
    depth = reaction_depth(persona, state, turn_index)
    stage = reaction_stage(persona, state, turn_index)
    if stage == "明确拒绝" or depth >= 0.75:
        return EmotionStrategy(stage, depth, 1, True, True)
    if stage == "缩短回答" or depth >= 0.45:
        return EmotionStrategy(stage, depth, 2, True, False)
    return EmotionStrategy(stage, depth, 3, False, False)


@dataclass(frozen=True)
class EmotionStrategy:
    """情绪到生成策略的折算结果，由 mvp 落实到提示与片段数量。"""

    stage: str
    depth: float
    detail_level: int      # 1–3：可保留的要点条数上限，情绪越低越少
    clarify_first: bool    # 是否先确认对方意图再展开
    boundary_notice: bool  # 是否先声明哪些结果不能承诺、哪些材料不能代办


def reaction_probabilities(persona, state: MentorEmotionState, turn_index: int) -> dict[str, float]:
    """把情绪值、近期负向信号与行为参数折算成反应链各阶段的倾向概率。

    空字符串键表示“不进入任何反应阶段”。概率只描述倾向，不代表每轮必然复现。
    """
    chain = reaction_chain_of(persona)
    stages = ["", *chain]
    depth = reaction_depth(persona, state, turn_index)
    if depth <= 0.05:
        return {"": 1.0}
    if depth >= 0.9:
        return {chain[-1]: 1.0}
    centers = [index / (len(stages) - 1) for index in range(len(stages))]
    weights = {
        stage: math.exp(-((depth - center) ** 2) / 0.05)
        for stage, center in zip(stages, centers)
    }
    total = sum(weights.values())
    return {stage: round(weight / total, 4) for stage, weight in weights.items()}


def reaction_stage(persona, state: MentorEmotionState, turn_index: int) -> str:
    """按倾向概率抽取本轮反应阶段；同一轮次与情绪版本下结果可复现。"""
    probabilities = reaction_probabilities(persona, state, turn_index)
    rng = random.Random(turn_index * 97 + state.version * 13 + len(reaction_chain_of(persona)))
    pick = rng.random()
    cumulative = 0.0
    for stage, probability in probabilities.items():
        cumulative += probability
        if pick <= cumulative:
            return stage
    return next(reversed(probabilities))


_STAGE_HINT = {
    "停顿": "用平静语气先回应已明确的诉求，缺少关键条件时再补问",
    "缩短回答": "用简洁语句回答，保留关键条件、证据和下一步",
    "明确拒绝": "本轮确有越界请求时说明边界并提供合规替代方案，同时回答本轮正常的升学问题",
}


def render_guidance(persona, state: CharacterEmotionState, turn_index: int) -> str:
    """生成注入人物提示词的情绪与风格指令（同时保护 Fixed/Stable 连续性）。"""
    style = speaking_style_of(persona)
    stage = reaction_stage(persona, state, turn_index)
    head = f"当前情绪 {state.value:.1f}/10（{state.label}）"
    if stage:
        hint = _STAGE_HINT.get(stage, f"进入“{stage}”阶段")
        return f"{head}，处于“{stage}”阶段：{hint}。整体风格：{style}。"
    return f"{head}：{style}。"


def render_deescalation_guidance(
    student_state: CharacterEmotionState,
    teacher_persona,
    distress: StudentDistressSignal | None = None,
) -> str:
    """组会 M7 + v1.17 EmoBench EA：导师侧安抚控场话术引导（支持学生情绪状态与实时焦虑检测双触发）。"""
    teacher_style = getattr(teacher_persona, "speaking_style", "") or "专业克制"
    if distress is not None and distress.empathy_needed:
        return render_empathetic_deescalation_v1_17(distress, teacher_style=teacher_style)
    if student_state.value >= 4.0:
        return ""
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
