"""Empathy Trigger Gate, Causal Appraisal & Multi-Turn Emotional Continuity Engine.

Reproduces and synthesizes three landmark peer-reviewed frameworks alongside the existing
4D [喜, 怒, 哀, 惧] emotion model (`four_dim_emotion.py`):
  1. EPITOME (Sharma et al., EMNLP 2020, ACL 2020.emnlp-main.425):
     Communicative empathy decomposed into Emotional Reactions (ER), Interpretations (IP),
     and Explorations (EX) on a graded 0/1/2 scale.
  2. CEM: Commonsense-aware Empathetic Response Generation (Sabour, Zheng & Huang, AAAI 2022,
     arXiv:2109.05739):
     Separates affective resonance from cognitive/causal empathy (`trigger_event -> inferred_emotion
     -> cognitive_interpretation -> action_bridge`) so emotional phrasing is ALWAYS causally
     grounded in the student's concrete admissions situation rather than hollow platitudes.
  3. Affective Inertia & Causal Appraisal in Multi-Turn Dialogue (Scherer CPM; Lazarus & Folkman;
     Autoregressive Affective State Persistence, arXiv 2024–2025):
     Preserves smooth cross-turn emotional continuity (`0.58 ** gap` inertia decay, accelerated
     to `0.20` on explicit student relief) and non-redundant cross-mentor emotional handoff
     (`panel_index=0` lead causal acknowledgment -> `panel_index=1` cognitive bridge -> `panel_index>=2`
     action closure).

Core Gate Contract:
  - Explicit empathy indicator `empathy_score in [0.0, 1.0]` & binary gate `empathy_triggered`
    (default threshold `0.42`).
  - When `empathy_triggered == False` (calm, factual, informational, or mild comparison turns),
    mentor replies MUST proportionally reduce emotion words (`emotion_word_budget_ratio` drops
    to `0.12–0.42`, enforced both via prompt directives and the deterministic
    `attenuate_untriggered_emotion_words()` post-generation guard).
"""
from __future__ import annotations

import re
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field

ContinuityMode = Literal[
    "fresh_objective",
    "fresh_empathetic",
    "sustained_empathetic",
    "carryover_stabilizing",
    "relief_recovery",
]

# ---------------------------------------------------------------------------
# Lexicons for Empathy Detection, Relief Detection & Emotion-Word Measurement
# ---------------------------------------------------------------------------

# High-salience affective vulnerability / distress cues that legitimately trigger empathy
_STRONG_EMPATHY_CUES: tuple[str, ...] = (
    "崩溃", "绝望", "撑不住", "压力好大", "压力很大", "压力太大", "睡不着", "失眠",
    "太难了", "考不上怎么办", "完蛋了", "彻底慌了", "心里没底", "非常焦虑", "特别焦虑",
    "极度焦虑", "焦虑死了", "好焦虑", "很焦虑", "很害怕", "好害怕", "非常害怕",
    "很迷茫", "特别迷茫", "非常迷茫", "太迷茫", "委屈", "挫败", "受挫", "自我怀疑",
    "怀疑自己", "没信心", "信心崩了", "被否定", "二战失败", "失败了", "落榜",
    "烦死了", "气死了", "受不了", "不公平", "凭什么", "想放弃", "坚持不下去",
    "扛不住", "快崩了", "太累了", "精疲力竭", "心态崩了", "慌得不行", "特别怕",
)

_MODERATE_EMPATHY_CUES: tuple[str, ...] = (
    "焦虑", "害怕", "担心", "恐慌", "慌张", "迷茫", "失落", "难过", "沮丧",
    "压抑", "疲惫", "烦躁", "郁闷", "发愁", "头疼", "没把握", "不甘心", "愧疚",
    "愧对", "后悔", "害怕失败", "怕考不上", "怕落空", "怕来不及", "心理压力",
    "紧张", "忐忑", "无助", "孤独", "内耗", "煎熬",
)

_RELIEF_CUES_RE = re.compile(
    r"谢谢|感谢|清楚多了|明白多了|好多了|放心了|松了一口气|踏实多了|豁然开朗|有底了|不慌了|不焦虑了|很有帮助|太好了"
)

_FACTUAL_QUERY_RE = re.compile(
    r"考什么|哪些科目|科目代码|分数线|报录比|推免占比|招生目录|报名时间|考试时间|复试比例|区别|"
    r"怎么选|对比|哪个更|帮我拆|清单|时间表|时间线|学制|学费|怎么准备|考纲|真题|参考书|官网"
)

# Comprehensive Chinese emotion/affective word lexicon used to measure & proportionally attenuate
# emotion words in mentor replies when empathy is NOT triggered.
MENTOR_EMOTION_WORDS: tuple[str, ...] = (
    # Strong / comfort-platitude affective terms
    "焦虑", "恐慌", "慌张", "害怕", "恐惧", "担心", "担忧", "忧虑", "迷茫", "茫然",
    "失落", "难过", "伤心", "沮丧", "挫败", "灰心", "丧气", "崩溃", "绝望", "委屈",
    "压抑", "煎熬", "内耗", "疲惫", "烦躁", "郁闷", "不安", "忐忑", "无助", "紧张",
    "慌乱", "自责", "愧疚", "后悔", "心态", "情绪", "心情", "心理压力", "心理负担",
    "心累", "心慌", "发慌", "发愁", "难受", "痛心", "纠结", "犹豫不决",
    # Gratuitous cheerleading / emotional filler terms
    "放轻松", "放松", "别担心", "别怕", "别慌", "别焦虑", "不要灰心", "不要气馁",
    "加油", "祝你好运", "相信自己", "实现梦想", "稳住心态", "调整心态", "安慰", "抚慰",
    "共情", "心疼", "体谅", "不容易", "辛苦了", "挺让人担心", "感同身受",
)

_SORTED_EMOTION_WORDS = sorted(set(MENTOR_EMOTION_WORDS), key=lambda w: (-len(w), w))
_MENTOR_EMOTION_WORD_RE = re.compile("|".join(re.escape(w) for w in _SORTED_EMOTION_WORDS))

# Acausal emotional filler clauses that frequently leak into neutral replies
_ACAUSAL_EMOTION_CLAUSE_RES: tuple[re.Pattern[str], ...] = (
    re.compile(r"不用一次性把所有难题扛完[，,、]?\s*今天先落地上面第一步[，,、]?\s*压力会明显小很多[。！!]?"),
    re.compile(r"(?:非常|完全|很)?理解你(?:现在|目前|此刻)?(?:的)?(?:心情|感受|焦虑|担心|迷茫|压力|纠结)[，,。！!]?"),
    re.compile(r"(?:先|请)?(?:别|不要|不必)(?:太|过于|过度)?(?:灰心丧气|焦虑|担心|害怕|慌张|灰心|丧气|气馁|紧张|给自己太大压力)[，,。！!]?"),
    re.compile(r"(?:这|这种情况)?(?:确实)?挺让人(?:担心|焦虑|发愁|头疼|纠结)的[，,。！!]?"),
    re.compile(r"(?:在备考|准备)?过程中(?:请|要)?保持良好(?:的)?心态[，,。！!]?(?:避免过度焦虑和压力[，,。！!]?)?"),
    re.compile(r"保持(?:积极|乐观|积极乐观|良好|平稳)(?:的)?心态(?:很重要)?[哦噢呀~～，,。！!]?"),
    re.compile(r"(?:记得)?(?:保持良好的作息习惯[，,]?)?(?:适当|注意)?放松(?:一下)?自己(?:也很重要)?[哦噢呀~～，,。！!]?"),
    re.compile(r"(?:请|要)?(?:放轻松|放松心态|稳住心态|调整好心态|相信自己(?:一定能行)?)[，,。！!]?"),
    re.compile(r"(?:最后)?祝你(?:备考顺利|复试顺利|考研成功|成功上岸|早日上岸|实现(?:自己的)?梦想|好运)[哦噢~～，,。！!]?"),
    re.compile(r"(?:一起)?加油[哦噢呀~～！!。]*$"),
    re.compile(r"希望你能顺利度过这段难关[！!。]?"),
    re.compile(r"(?:压力|焦虑|负担)会明显小很多[，,。！!]?"),
    re.compile(r"(?:听起来你)?(?:现在|目前)?(?:感觉|显得)?很(?:挫败|迷茫|焦虑|委屈|辛苦)[，,。！!]?"),
)

# Neutral replacements for residual emotion-modifier phrases when untriggered
_NEUTRAL_PHRASE_SUBS: tuple[tuple[re.Pattern[str], str], ...] = (
    (re.compile(r"心理压力|心理负担"), "备考负荷"),
    (re.compile(r"焦虑情绪|负面情绪|情绪波动"), "节奏波动"),
    (re.compile(r"(?:焦虑|担忧|担心|迷茫|恐慌|紧张|不安|挫败)感"), "不确定性"),
    (re.compile(r"(?:感到|觉得|非常|特别|有些|有点)?(?:焦虑|担忧|担心|迷茫|恐慌|紧张|不安|纠结|沮丧|挫败|灰心丧气|灰心|丧气|气馁)"), "存在不确定性"),
    (re.compile(r"(?:保持良好|调整好?|稳住|放松)心态"), "保持稳定执行节奏"),
    (re.compile(r"心情|情绪"), "状态"),
)

# Causal admissions trigger patterns (CEM cognitive appraisal grounding)
_CAUSAL_TRIGGER_PATTERNS: tuple[tuple[str, re.Pattern[str], str, str], ...] = (
    (
        "二战/复读失利风险与沉没成本",
        re.compile(r"二战|三战|落榜|失利|失败|脱产|辞职"),
        "经历过结果落空或高沉没成本投入后，对再次失利产生警觉是完全合理的风险反应",
        "把目标拆成可验证的阶段分数线与硬性止损/保底节点，用确定数据替代不确定风险",
    ),
    (
        "院校背景差距与顶校竞争门槛",
        re.compile(r"双非|专科|大专|专升本|同等学力|跨考|清北|华五|985|211"),
        "面对明显的层次门槛与竞争信息差，对录用概率和复试筛选产生顾虑符合现实逻辑",
        "用客观院校分层、真实统考名额与三档梯度定位把模糊担忧转化为可核查的择校边界",
    ),
    (
        "绩点/排名短板与保研推免边际压力",
        re.compile(r"绩点|gpa|均分|排名|保研|推免|夏令营|预推免", re.I),
        "当核心量化指标卡在边缘线时，担心一招失误导致保研与考研两头落空是很自然的压力来源",
        "围绕当前学期校历明确保研入营红线与考研切换截止点，防止双线消耗",
    ),
    (
        "科研产出/套磁不确定性",
        re.compile(r"科研|论文|导师|套磁|实验室|复试|机试|项目|rag|拜入", re.I),
        "科研方向匹配与导师回复本身高度不透明，缺少反馈时容易放大对自身竞争力的怀疑",
        "用可量化的项目产出、精准课题匹配点和可核验联系节奏把主动权拉回自己手里",
    ),
    (
        "多路径并行（考研/出国/就业）的时间冲突",
        re.compile(r"出国|留学|就业|实习|秋招|工作|两手准备|双线|还是|权衡"),
        "同时面对两条机会成本都很高的路线，担心选错方向或精力分散是正常的决策负荷",
        "先统一比较两条路径的硬性时间节点与前置成本，再用可复用底座（英语/核心课/项目）降低试错代价",
    ),
    (
        "备考进度滞后与时间紧迫感",
        re.compile(r"来不及|时间不够|进度|计划|清单|复习|408|数学|英语|大三|大四"),
        "任务量庞大而复习窗口有限，缺少拆解时很容易被整体工作量压出无力感",
        "压缩为按周可验的最小可执行动作与明确优先级，先解决最高权重短板",
    ),
)

_ACTION_BRIDGE_RE = re.compile(
    r"建议|先|第一|下一步|核对|查看|拆成|梯度|保底|止损|时间|清单|目录|分数线|真题|核心课|项目|联系|准备|聚焦|切换|目标"
)


def _clamp01(v: float) -> float:
    return round(max(0.0, min(1.0, float(v))), 4)


# ---------------------------------------------------------------------------
# Typed Data Contracts
# ---------------------------------------------------------------------------


class EmpathyState(BaseModel):
    """Persistent multi-turn empathy & affective continuity ledger on SharedWorldModel."""

    model_config = ConfigDict(extra="forbid")

    score: float = Field(default=0.0, ge=0.0, le=1.0)
    last_triggered: bool = False
    dominant_cause: str = ""
    continuity_streak: int = 0
    last_tone_mode: str = "objective"
    turn_index: int = 0


class EPITOMEProfile(BaseModel):
    """EPITOME (Sharma et al., EMNLP 2020) 3-axis communicative empathy intensity (0=none, 1=weak, 2=strong)."""

    model_config = ConfigDict(extra="forbid")

    emotional_reactions: int = Field(default=0, ge=0, le=2)
    interpretations: int = Field(default=0, ge=0, le=2)
    explorations: int = Field(default=0, ge=0, le=2)


class CausalAppraisalChain(BaseModel):
    """CEM (Sabour et al., AAAI 2022) + Cognitive Appraisal causal bridge."""

    model_config = ConfigDict(extra="forbid")

    trigger_event: str = ""
    inferred_emotion: str = "平稳理性"
    cognitive_interpretation: str = ""
    action_bridge: str = ""


class EmpathyEvaluation(BaseModel):
    """Structured output of the Empathy Trigger Gate alongside 4D emotion metrics."""

    model_config = ConfigDict(extra="forbid")

    empathy_score: float = Field(ge=0.0, le=1.0)
    raw_empathy_score: float = Field(ge=0.0, le=1.0)
    carried_inertia: float = Field(ge=0.0, le=1.0)
    empathy_triggered: bool = False
    trigger_threshold: float = 0.42
    continuity_mode: ContinuityMode = "fresh_objective"
    emotion_word_budget_ratio: float = Field(ge=0.1, le=1.0)
    max_emotion_words_allowed: int = 0
    epitome: EPITOMEProfile = Field(default_factory=EPITOMEProfile)
    causal_chain: CausalAppraisalChain = Field(default_factory=CausalAppraisalChain)
    matched_empathy_cues: list[str] = Field(default_factory=list)
    factual_suppression_applied: bool = False
    state: EmpathyState = Field(default_factory=EmpathyState)


# ---------------------------------------------------------------------------
# Core Empathy Engine
# ---------------------------------------------------------------------------


class EmpathyEngine:
    """Computes empathy score, trigger gate, causal appraisal chain & multi-turn affective inertia."""

    TRIGGER_THRESHOLD: float = 0.42
    INERTIA_DECAY: float = 0.58
    RELIEF_DECAY: float = 0.20

    def evaluate(
        self,
        text: str,
        *,
        emotion_4d: dict[str, Any] | None = None,
        student_distress: Any = None,
        prev_state: EmpathyState | dict[str, Any] | None = None,
        context_memory: dict[str, Any] | None = None,
        turn_index: int = 1,
    ) -> EmpathyEvaluation:
        raw = (text or "").strip()
        e4d = emotion_4d if isinstance(emotion_4d, dict) else {}
        ctx = context_memory if isinstance(context_memory, dict) else {}

        prev_obj: EmpathyState | None = None
        if isinstance(prev_state, EmpathyState):
            prev_obj = prev_state
        elif isinstance(prev_state, dict) and prev_state:
            try:
                prev_obj = EmpathyState.model_validate(prev_state)
            except Exception:
                prev_obj = None

        # 1) Explicit distress & affective vulnerability cue detection
        matched_strong = [c for c in _STRONG_EMPATHY_CUES if c in raw]
        matched_mod = [
            c for c in _MODERATE_EMPATHY_CUES
            if c in raw and not any(c in s for s in matched_strong)
        ]
        matched_cues = list(dict.fromkeys([*matched_strong, *matched_mod]))[:8]

        cue_score = min(1.0, len(matched_strong) * 0.46 + len(matched_mod) * 0.26)
        distress_score = 0.0
        if student_distress is not None:
            if isinstance(student_distress, dict):
                distress_score = float(student_distress.get("score") or 0.0)
            else:
                distress_score = float(getattr(student_distress, "score", 0.0) or 0.0)

        # 2) 4D negative-axis elevation above baseline (anger/sadness/fear)
        scores_4d = e4d.get("scores") if isinstance(e4d.get("scores"), dict) else {}
        dom_4d = str(e4d.get("dominant") or "neutral")
        int_4d = float(e4d.get("intensity") or 0.0)
        neg_peak_dev = max(
            float(scores_4d.get("fear", 1.0)) - 1.0,
            float(scores_4d.get("sadness", 1.0)) - 1.0,
            float(scores_4d.get("anger", 1.0)) - 1.0,
            0.0,
        )
        four_d_neg_signal = _clamp01(neg_peak_dev / 4.5)
        if dom_4d in {"neutral", "joy"} and not matched_cues and distress_score < 0.30:
            four_d_neg_signal *= 0.35

        # 3) Factual/informational suppression: pure factual or objective comparison turns suppress false empathy triggers
        has_relief = bool(_RELIEF_CUES_RE.search(raw))
        is_factual = bool(_FACTUAL_QUERY_RE.search(raw))
        factual_suppression_applied = False

        raw_empathy = max(cue_score, 0.85 * distress_score, 0.72 * four_d_neg_signal)
        if matched_cues and four_d_neg_signal >= 0.35:
            raw_empathy = min(1.0, raw_empathy + 0.12)
        if has_relief and not matched_strong:
            raw_empathy *= 0.30
        elif is_factual and not matched_cues and distress_score < 0.25:
            raw_empathy = max(0.0, raw_empathy - 0.22)
            factual_suppression_applied = True
        raw_empathy = _clamp01(raw_empathy)

        # 4) Multi-turn Affective Inertia (emotional continuity across turns)
        carried_inertia = 0.0
        if prev_obj is not None and prev_obj.score > 0.02:
            gap = max(1, int(turn_index) - int(prev_obj.turn_index))
            decay_base = self.RELIEF_DECAY if (has_relief or dom_4d == "joy") else self.INERTIA_DECAY
            # If user had high empathy need previously and now asks a practical follow-up, carry smooth inertia
            carried_inertia = _clamp01(prev_obj.score * (decay_base ** gap))

        # Combine current raw signal with carried affective inertia (smooth transition without cliff-drop)
        if raw_empathy >= self.TRIGGER_THRESHOLD:
            empathy_score = _clamp01(max(raw_empathy, 0.78 * raw_empathy + 0.30 * carried_inertia))
        elif carried_inertia >= 0.38 and not has_relief and dom_4d != "joy":
            # Carryover stabilizing window: smoothly bridges from distressed Turn t-1 to practical Turn t
            empathy_score = _clamp01(0.55 * raw_empathy + 0.82 * carried_inertia)
        else:
            empathy_score = _clamp01(raw_empathy + 0.38 * carried_inertia)

        empathy_triggered = empathy_score >= self.TRIGGER_THRESHOLD

        # 5) Determine multi-turn continuity mode
        if has_relief and prev_obj is not None and prev_obj.last_triggered:
            continuity_mode: ContinuityMode = "relief_recovery"
        elif empathy_triggered:
            if prev_obj is not None and prev_obj.last_triggered:
                if raw_empathy < self.TRIGGER_THRESHOLD and carried_inertia >= 0.38:
                    continuity_mode = "carryover_stabilizing"
                else:
                    continuity_mode = "sustained_empathetic"
            else:
                continuity_mode = "fresh_empathetic"
        else:
            continuity_mode = "fresh_objective"

        # 6) Proportional emotion-word budget (strictly reduced when NOT triggered!)
        if not empathy_triggered:
            # Linearly scales in [0.12, 0.38] proportional to empathy_score/threshold -> 62%-88% reduction
            ratio = 0.12 + 0.26 * (empathy_score / self.TRIGGER_THRESHOLD)
            emotion_word_budget_ratio = round(min(0.40, max(0.12, ratio)), 3)
            max_emotion_words_allowed = 0 if empathy_score < 0.26 else 1
        else:
            ratio = 0.65 + 0.35 * empathy_score
            emotion_word_budget_ratio = round(min(1.0, max(0.65, ratio)), 3)
            max_emotion_words_allowed = 3 if empathy_score < 0.70 else 5

        # 7) EPITOME 3-axis intensity profile
        if not empathy_triggered:
            epitome = EPITOMEProfile(emotional_reactions=0, interpretations=0, explorations=0)
        elif continuity_mode == "carryover_stabilizing":
            # Turn 2 after distress: skip heavy ER exclamation, lean on IP (cognitive continuity) + EX
            epitome = EPITOMEProfile(emotional_reactions=1, interpretations=2, explorations=1)
        elif empathy_score >= 0.72:
            epitome = EPITOMEProfile(emotional_reactions=2, interpretations=2, explorations=1)
        else:
            epitome = EPITOMEProfile(emotional_reactions=1, interpretations=2, explorations=1)

        # 8) CEM Causal Appraisal Chain (solves weak emotional logic!)
        causal_chain = self._build_causal_chain(
            raw=raw,
            dom_4d=dom_4d,
            int_4d=int_4d,
            empathy_triggered=empathy_triggered,
            continuity_mode=continuity_mode,
            prev_cause=prev_obj.dominant_cause if prev_obj else "",
            context_memory=ctx,
        )

        # 9) Updated persistent multi-turn state
        new_streak = (
            (prev_obj.continuity_streak + 1)
            if (empathy_triggered and prev_obj is not None and prev_obj.last_triggered)
            else (1 if empathy_triggered else 0)
        )
        new_state = EmpathyState(
            score=empathy_score,
            last_triggered=empathy_triggered,
            dominant_cause=causal_chain.trigger_event or (prev_obj.dominant_cause if prev_obj else ""),
            continuity_streak=new_streak,
            last_tone_mode="empathetic_causal" if empathy_triggered else "objective_crisp",
            turn_index=int(turn_index),
        )

        return EmpathyEvaluation(
            empathy_score=empathy_score,
            raw_empathy_score=raw_empathy,
            carried_inertia=carried_inertia,
            empathy_triggered=empathy_triggered,
            trigger_threshold=self.TRIGGER_THRESHOLD,
            continuity_mode=continuity_mode,
            emotion_word_budget_ratio=emotion_word_budget_ratio,
            max_emotion_words_allowed=max_emotion_words_allowed,
            epitome=epitome,
            causal_chain=causal_chain,
            matched_empathy_cues=matched_cues,
            factual_suppression_applied=factual_suppression_applied,
            state=new_state,
        )

    def _build_causal_chain(
        self,
        *,
        raw: str,
        dom_4d: str,
        int_4d: float,
        empathy_triggered: bool,
        continuity_mode: ContinuityMode,
        prev_cause: str,
        context_memory: dict[str, Any],
    ) -> CausalAppraisalChain:
        dom_feeling_map = {
            "fear": "对竞争风险与不确定性的担忧",
            "sadness": "因受挫/落差引发的无力与低落",
            "anger": "对规则不公或信息不透明的不满急躁",
            "joy": "积极推进的投入感",
            "neutral": "平稳理性的决策评估",
        }
        inferred = dom_feeling_map.get(dom_4d, "平稳理性的决策评估")
        if empathy_triggered and dom_4d == "neutral":
            inferred = "面对升学不确定性的承压状态"

        search_blob = raw
        if context_memory:
            search_blob += " " + " ".join(
                str(context_memory.get(k) or "")
                for k in ("background_school", "school_tier", "major", "target_tier_groups", "target_schools")
            )

        for label, pat, interp, bridge in _CAUSAL_TRIGGER_PATTERNS:
            if pat.search(search_blob):
                return CausalAppraisalChain(
                    trigger_event=label,
                    inferred_emotion=inferred,
                    cognitive_interpretation=interp if empathy_triggered else "",
                    action_bridge=bridge,
                )

        if continuity_mode == "carryover_stabilizing" and prev_cause:
            return CausalAppraisalChain(
                trigger_event=prev_cause,
                inferred_emotion="延续上轮承压后的务实求解状态",
                cognitive_interpretation=f"承接你上轮围绕「{prev_cause}」的顾虑，本轮把情绪落到可执行抓手上",
                action_bridge="用分阶段可验证的行动节点逐步消解原有顾虑",
            )

        return CausalAppraisalChain(
            trigger_event="升学决策与备考执行不确定性" if empathy_triggered else "",
            inferred_emotion=inferred,
            cognitive_interpretation=(
                "面对关键升学节点的未知成本产生压力是正常认知反应" if empathy_triggered else ""
            ),
            action_bridge="直接以客观门槛、官方口径与分步核查清单消解不确定性",
        )


# ---------------------------------------------------------------------------
# Prompt Directive Renderer (Solves Continuity + Causal Logic + Word Suppression)
# ---------------------------------------------------------------------------


def render_empathy_mentor_directive(
    empathy_eval: EmpathyEvaluation | dict[str, Any] | None,
    *,
    panel_index: int = 0,
    panel_size: int = 3,
    round_index: int = 1,
) -> str:
    """Render per-mentor empathy directive enforcing EPITOME + CEM causal logic + panel continuity."""
    if not empathy_eval:
        return ""
    if isinstance(empathy_eval, dict):
        score = float(empathy_eval.get("empathy_score") or 0.0)
        triggered = bool(empathy_eval.get("empathy_triggered"))
        mode = str(empathy_eval.get("continuity_mode") or "fresh_objective")
        ratio = float(empathy_eval.get("emotion_word_budget_ratio") or 0.2)
        chain = empathy_eval.get("causal_chain") or {}
        trigger_event = str(chain.get("trigger_event") or "")
        interp = str(chain.get("cognitive_interpretation") or "")
        bridge = str(chain.get("action_bridge") or "")
    else:
        score = float(empathy_eval.empathy_score)
        triggered = bool(empathy_eval.empathy_triggered)
        mode = str(empathy_eval.continuity_mode)
        ratio = float(empathy_eval.emotion_word_budget_ratio)
        trigger_event = empathy_eval.causal_chain.trigger_event
        interp = empathy_eval.causal_chain.cognitive_interpretation
        bridge = empathy_eval.causal_chain.action_bridge

    if not triggered:
        pct = int(round(ratio * 100))
        if mode == "relief_recovery":
            return (
                f"共情门控=未触发(score={score:.2f}，情绪已平复)：严控情感词比例≤{pct}%，"
                "禁止回头安抚或复述焦虑词，直接用平实客观语气推进下一步事实与执行细节。"
            )
        return (
            f"共情门控=未触发(score={score:.2f}，理性信息提问)：情感词使用率必须同比压缩至≤{pct}%，"
            "严禁任何情感安慰、心理揣测、鸡汤或情绪化形容词（如“别焦虑/理解你的心情/压力会小很多/保持良好心态”），"
            "全程使用客观事实、门槛数据、院校逻辑与可执行动作。"
        )

    # Triggered -> enforce CEM causal chain + cross-mentor non-redundant continuity handoff
    if round_index >= 2:
        return (
            f"共情门控=已触发(score={score:.2f}，第{round_index}轮复议延续)：延续前序冷静务实的共情基调，"
            f"不要重复安慰套话，直接围绕「{trigger_event}」用确定性方案消除担忧（{bridge}）。"
        )

    if panel_index == 0:
        if mode == "carryover_stabilizing":
            return (
                f"共情门控=延续平稳期(score={score:.2f}，顺承上轮情绪)：首句自然承接学生上轮围绕「{trigger_event}」的顾虑（不夸大、不喊口号），"
                f"随后通过因果逻辑桥接（{bridge}）立刻展开客观事实与本轮可执行步骤。"
            )
        return (
            f"共情门控=已触发·主共情位(score={score:.2f}，EPITOME ER+IP)："
            f"用1句克制且有因果逻辑的话点出学生压力的真实根源「{trigger_event}」（{interp}），"
            f"随即用「{bridge}」无缝转入客观事实与具体方案，严禁空泛鸡汤。"
        )

    if panel_index == 1 and panel_size >= 3:
        return (
            f"共情门控=已触发·认知承接位(score={score:.2f}，EPITOME IP)："
            f"顺承前位导师已建立的同理心基调，绝对不要重复“理解你很焦虑”类安抚开场，也不要突然生硬说教；"
            f"直接从现实门槛与结构原因拆解「{trigger_event}」，用硬核判断帮学生把担忧落到实处。"
        )

    return (
        f"共情门控=已触发·行动收口位(score={score:.2f}，EPITOME EX+行动闭环)："
        f"承接前序共情逻辑而不重复情绪词，针对「{trigger_event}」给出边界清晰的止损线或最小可执行动作（{bridge}），"
        "让情绪在可掌控的行动方案中自然落地。"
    )


# ---------------------------------------------------------------------------
# Emotion-Word Counting & Proportional Attenuation Guard (Untriggered Turns)
# ---------------------------------------------------------------------------


def count_emotion_words(text: str) -> tuple[int, list[str]]:
    """Count occurrences and distinct tokens from MENTOR_EMOTION_WORDS in a mentor reply."""
    raw = (text or "").strip()
    if not raw:
        return 0, []
    matches = _MENTOR_EMOTION_WORD_RE.findall(raw)
    return len(matches), list(dict.fromkeys(matches))


def emotion_word_density(text: str) -> float:
    """Return emotion-word occurrences per 100 Chinese/alphanumeric characters."""
    raw = re.sub(r"\s+", "", text or "")
    if not raw:
        return 0.0
    cnt, _ = count_emotion_words(raw)
    return round((cnt / max(1, len(raw))) * 100.0, 4)


_HOLLOW_OPENER_RE = re.compile(
    r"^(?:(?:非常|完全|很)?理解你(?:现在|目前|此刻)?(?:的)?(?:心情|感受|焦虑|担心|迷茫|压力|纠结)[，,。！!\s]*)+"
)


def strip_hollow_empathy_openers(text: str) -> str:
    """Remove hollow stock empathy openers while preserving the LLM's genuine causal appraisal sentence."""
    original = (text or "").strip()
    if not original:
        return original
    cleaned = _HOLLOW_OPENER_RE.sub("", original).strip()
    cleaned = re.sub(r"希望你能顺利度过这段难关[！!。]?$", "", cleaned).strip()
    return cleaned if len(cleaned) >= 24 else original


def attenuate_untriggered_emotion_words(
    text: str,
    empathy_eval: EmpathyEvaluation | dict[str, Any] | None,
) -> tuple[str, dict[str, Any]]:
    """Proportionally reduce gratuitous emotion words when `empathy_triggered == False`.

    Preserves 100% of factual numbers, school names, exam codes, and citations while removing
    acausal comfort clauses and neutralizing excessive affective wording.
    """
    original = (text or "").strip()
    before_cnt, before_toks = count_emotion_words(original)
    stats: dict[str, Any] = {
        "empathy_triggered": True,
        "before_emotion_words": before_cnt,
        "after_emotion_words": before_cnt,
        "before_tokens": before_toks,
        "after_tokens": before_toks,
        "attenuated": False,
        "reduction_ratio": 0.0,
    }
    if not original or not empathy_eval:
        return original, stats

    if isinstance(empathy_eval, dict):
        triggered = bool(empathy_eval.get("empathy_triggered"))
        max_allowed = int(empathy_eval.get("max_emotion_words_allowed", 0))
    else:
        triggered = bool(empathy_eval.empathy_triggered)
        max_allowed = int(empathy_eval.max_emotion_words_allowed)

    stats["empathy_triggered"] = triggered
    if triggered or before_cnt <= max_allowed:
        return original, stats

    cleaned = original
    # Pass 1: Strip acausal comfort/platitude clauses cleanly
    for pat in _ACAUSAL_EMOTION_CLAUSE_RES:
        cleaned = pat.sub("", cleaned)

    # Pass 2: If still above proportional allowance, neutralize excess affective modifiers
    mid_cnt, _ = count_emotion_words(cleaned)
    if mid_cnt > max_allowed:
        for pat, repl in _NEUTRAL_PHRASE_SUBS:
            cleaned = pat.sub(repl, cleaned)
            cur_cnt, _ = count_emotion_words(cleaned)
            if cur_cnt <= max_allowed:
                break

    # Normalize punctuation artifacts from stripped clauses
    cleaned = re.sub(r"([，,。；;！？!?])\1+", r"\1", cleaned)
    cleaned = re.sub(r"^[，,、；;：:\s]+", "", cleaned)
    cleaned = re.sub(r"\s{2,}", " ", cleaned).strip()

    # Safety: never collapse a reply into empty/broken text
    if len(cleaned) < 20:
        cleaned = original

    after_cnt, after_toks = count_emotion_words(cleaned)
    reduction = round((before_cnt - after_cnt) / max(1, before_cnt), 4) if before_cnt > 0 else 0.0
    stats.update(
        {
            "after_emotion_words": after_cnt,
            "after_tokens": after_toks,
            "attenuated": cleaned != original,
            "reduction_ratio": max(0.0, reduction),
        }
    )
    return cleaned, stats


# ---------------------------------------------------------------------------
# Quantitative Evaluators for Emotional Continuity & Emotional Logic
# ---------------------------------------------------------------------------


def evaluate_emotional_continuity(turn_records: list[dict[str, Any]]) -> dict[str, Any]:
    """Measure multi-turn emotional continuity & cross-mentor smoothness on [0.0, 1.0].

    Each record expects:
      - `empathy_score`: float
      - `empathy_triggered`: bool
      - `has_relief`: bool (optional)
      - `mentor_replies`: list[str] (optional, replies within the same turn)
    """
    if not turn_records:
        return {"continuity_score": 1.0, "abrupt_drops": 0, "redundant_mentor_openers": 0}

    penalties = 0.0
    abrupt_drops = 0
    redundant_openers = 0
    transitions = max(1, len(turn_records) - 1)

    for idx in range(1, len(turn_records)):
        prev_r = turn_records[idx - 1]
        curr_r = turn_records[idx]
        prev_s = float(prev_r.get("empathy_score") or 0.0)
        curr_s = float(curr_r.get("empathy_score") or 0.0)
        relief = bool(curr_r.get("has_relief"))
        # Penalize cliff-drops (> 0.50 sudden drop without student relief)
        if prev_s >= 0.60 and (prev_s - curr_s) > 0.50 and not relief:
            abrupt_drops += 1
            penalties += 0.35 / transitions

    # Also evaluate within-turn inter-mentor continuity (no redundant empathy opener cloning)
    for rec in turn_records:
        replies = [str(x or "") for x in (rec.get("mentor_replies") or []) if str(x or "").strip()]
        if len(replies) >= 2:
            opener_hits = sum(
                1 for r in replies if re.search(r"理解你|感同身受|别太焦虑|不要灰心|压力会明显小很多", r[:45])
            )
            if opener_hits >= 2:
                redundant_openers += opener_hits - 1
                penalties += 0.18

    score = _clamp01(1.0 - penalties)
    return {
        "continuity_score": score,
        "abrupt_drops": abrupt_drops,
        "redundant_mentor_openers": redundant_openers,
    }


def evaluate_emotional_logic(
    reply_text: str,
    empathy_eval: EmpathyEvaluation | dict[str, Any],
) -> dict[str, Any]:
    """Measure causal emotional logic of a mentor reply on [0.0, 1.0].

    - When `empathy_triggered=True`: checks causal grounding (references student's trigger/context)
      + action bridge (connects emotion to concrete evidence/steps) + zero acausal platitudes.
    - When `empathy_triggered=False`: rewards crisp factual logic and penalizes gratuitous
      emotion words or acausal comfort clauses.
    """
    txt = (reply_text or "").strip()
    if isinstance(empathy_eval, dict):
        triggered = bool(empathy_eval.get("empathy_triggered"))
        chain = empathy_eval.get("causal_chain") or {}
        trigger_event = str(chain.get("trigger_event") or "")
        max_allowed = int(empathy_eval.get("max_emotion_words_allowed", 0))
    else:
        triggered = bool(empathy_eval.empathy_triggered)
        trigger_event = empathy_eval.causal_chain.trigger_event
        max_allowed = int(empathy_eval.max_emotion_words_allowed)

    emo_cnt, emo_toks = count_emotion_words(txt)
    has_platitude = any(pat.search(txt) for pat in _ACAUSAL_EMOTION_CLAUSE_RES)
    has_action_bridge = bool(_ACTION_BRIDGE_RE.search(txt))

    if not triggered:
        # Objective turn: emotional logic = disciplined restraint + actionable factual clarity
        excess = max(0, emo_cnt - max_allowed)
        score = 1.0 - min(0.65, excess * 0.22) - (0.35 if has_platitude else 0.0)
        if not has_action_bridge and len(txt) >= 30:
            score -= 0.10
        return {
            "logic_score": _clamp01(score),
            "empathy_triggered": False,
            "emotion_word_count": emo_cnt,
            "emotion_tokens": emo_toks,
            "has_acausal_platitude": has_platitude,
            "has_action_bridge": has_action_bridge,
        }

    # Triggered turn: emotional logic = causal trigger alignment + action bridge - platitude penalty
    cause_tokens = [tok for tok in re.findall(r"[\u4e00-\u9fff]{2,}", trigger_event) if tok not in {"与", "和", "的"}]
    causal_grounded = any(tok in txt for tok in cause_tokens) or bool(
        re.search(r"门槛|梯度|绩点|排名|时间|进度|二战|再战|考试失败|跨考|科研|导师|夏令营|保研|考研|复习|成本|风险|408|止损|保底|秋招", txt)
    )
    score = 0.20
    if causal_grounded:
        score += 0.40
    if has_action_bridge:
        score += 0.35
    if emo_cnt <= 5:
        score += 0.05
    if has_platitude:
        score -= 0.35
    return {
        "logic_score": _clamp01(score),
        "empathy_triggered": True,
        "causal_grounded": causal_grounded,
        "has_action_bridge": has_action_bridge,
        "has_acausal_platitude": has_platitude,
        "emotion_word_count": emo_cnt,
        "emotion_tokens": emo_toks,
    }


_DEFAULT_EMPATHY_ENGINE = EmpathyEngine()


def get_empathy_engine() -> EmpathyEngine:
    """Return shared EmpathyEngine singleton."""
    return _DEFAULT_EMPATHY_ENGINE
