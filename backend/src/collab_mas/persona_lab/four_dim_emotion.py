"""v1.22.1 4-Dimensional Emotion Trigger Engine (喜/怒/哀/惧 — Joy, Anger, Sadness, Fear).

Built via a two-stage "Forward Quantification -> Reverse Weight Regression" pipeline
(`pipelines/43_v1_22_1_train_4d_emotion_trigger.py`) over raw domestic admissions Q&A corpora:
  1. Forward quantification maps raw student questions and mentor answers to 4D [喜, 怒, 哀, 惧]
     continuous scores and builds an empirical Q-emotion -> A-response strategy mapping table.
  2. Reverse ridge regression learns signed (+ / -) 4D weight vectors for every extracted
     emotion token so each matched word explicitly adds to or subtracts from each of the 4 axes.
  3. At runtime, mentor tone guidance is driven directly by the triggered 4D emotion profile
     and Q->A mapping — completely eliminating fixed canned opening prefixes.
"""
from __future__ import annotations

import json
import re
from functools import lru_cache
from pathlib import Path
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field

EmotionDim = Literal["joy", "anger", "sadness", "fear"]
DominantEmotion = Literal["joy", "anger", "sadness", "fear", "neutral"]

DIMS: tuple[EmotionDim, ...] = ("joy", "anger", "sadness", "fear")
DIM_CN: dict[str, str] = {
    "joy": "喜",
    "anger": "怒",
    "sadness": "哀",
    "fear": "惧",
    "neutral": "平稳",
}
DEFAULT_BASELINE: dict[EmotionDim, float] = {
    "joy": 5.0,
    "anger": 1.0,
    "sadness": 1.0,
    "fear": 1.0,
}

DEFAULT_MODEL_PATH = (
    Path(__file__).resolve().parents[3] / "configs" / "emotion" / "v1_22_1_four_dim_emotion_model.json"
)

_NEGATION_PREFIX_RE = re.compile(
    r"(?:并?不|没(?:有|那么|太|啥)?|不算|谈不上|毫无|不再|(?<![特分告区个级类])别|并非)\s*$"
)
_INTENSIFIER_PREFIX_RE = re.compile(r"(?:非常|特别|极度|十分|太|很|超级|实在|真的|越来越|彻底|完全)\s*$")
_DAMPENER_PREFIX_RE = re.compile(r"(?:有点|有些|稍微|略微|一点点|轻微)\s*$")
_EXCLAMATION_RE = re.compile(r"[!！]{2,}")
_QUESTION_PRESSURE_RE = re.compile(r"[?？]{2,}")
# Mild decision-weighing words (e.g. "纠结于A还是B") indicate calm comparison rather than emotional distress
_MILD_DECISION_TOKENS = frozenset({"纠结", "犹豫", "拿不准", "不好选"})


class FourDimEmotionState(BaseModel):
    """Persistent multi-turn 4D emotion state on [0.0, 10.0] per axis."""

    model_config = ConfigDict(extra="forbid")

    joy: float = Field(default=5.0, ge=0.0, le=10.0)
    anger: float = Field(default=1.0, ge=0.0, le=10.0)
    sadness: float = Field(default=1.0, ge=0.0, le=10.0)
    fear: float = Field(default=1.0, ge=0.0, le=10.0)
    turn_index: int = 0

    def as_dict(self) -> dict[EmotionDim, float]:
        return {
            "joy": round(self.joy, 3),
            "anger": round(self.anger, 3),
            "sadness": round(self.sadness, 3),
            "fear": round(self.fear, 3),
        }

    def decayed(self, current_turn: int, *, baseline: dict[EmotionDim, float] | None = None, rate: float = 0.28) -> "FourDimEmotionState":
        base = baseline or DEFAULT_BASELINE
        gap = max(0, int(current_turn) - int(self.turn_index))
        if gap <= 0:
            return self.model_copy()
        keep = (1.0 - rate) ** gap
        return FourDimEmotionState(
            joy=round(base["joy"] + (self.joy - base["joy"]) * keep, 4),
            anger=round(base["anger"] + (self.anger - base["anger"]) * keep, 4),
            sadness=round(base["sadness"] + (self.sadness - base["sadness"]) * keep, 4),
            fear=round(base["fear"] + (self.fear - base["fear"]) * keep, 4),
            turn_index=int(self.turn_index),
        )


class TokenEmotionImpact(BaseModel):
    """Signed 4D contribution of a single matched emotion vocabulary token."""

    model_config = ConfigDict(extra="forbid")

    token: str
    negated: bool = False
    multiplier: float = 1.0
    joy: float = 0.0
    anger: float = 0.0
    sadness: float = 0.0
    fear: float = 0.0


class FourDimEmotionResult(BaseModel):
    """Structured output of the v1.22.1 4D emotion trigger evaluation."""

    model_config = ConfigDict(extra="forbid")

    model_version: str = "v1.22.1"
    scores: dict[EmotionDim, float]
    deltas: dict[EmotionDim, float]
    baseline: dict[EmotionDim, float]
    dominant: DominantEmotion
    dominant_cn: str
    intensity: float = Field(ge=0.0, le=1.0)
    triggered: bool = False
    token_impacts: list[TokenEmotionImpact] = Field(default_factory=list)
    qa_mapping: dict[str, Any] = Field(default_factory=dict)
    mentor_directive: str = ""
    state: FourDimEmotionState = Field(default_factory=FourDimEmotionState)


def _clamp10(v: float) -> float:
    return round(max(0.0, min(10.0, float(v))), 3)


def _fallback_model_payload() -> dict[str, Any]:
    """Minimal safe fallback if model artifact file is unavailable."""
    return {
        "schema": "zhiwu_4d_emotion_trigger_v1_22_1",
        "version": "v1.22.1",
        "baseline": dict(DEFAULT_BASELINE),
        "intercept": {"joy": 0.0, "anger": 0.0, "sadness": 0.0, "fear": 0.0},
        "token_weights": {
            "开心": {"joy": 1.8, "anger": -0.6, "sadness": -0.6, "fear": -0.4},
            "谢谢": {"joy": 1.6, "anger": -0.4, "sadness": -0.3, "fear": -0.3},
            "上岸": {"joy": 1.9, "anger": -0.3, "sadness": -0.6, "fear": -0.5},
            "焦虑": {"joy": -1.4, "anger": 0.2, "sadness": 1.2, "fear": 2.7},
            "害怕": {"joy": -1.8, "anger": -0.05, "sadness": 0.9, "fear": 2.5},
            "担心": {"joy": -1.4, "anger": 0.05, "sadness": 0.7, "fear": 2.3},
            "崩溃": {"joy": -1.5, "anger": 0.3, "sadness": 1.6, "fear": 1.2},
            "迷茫": {"joy": -1.8, "anger": 0.1, "sadness": 2.1, "fear": 1.3},
            "凭什么": {"joy": -0.6, "anger": 1.1, "sadness": 0.2, "fear": 0.05},
            "烦躁": {"joy": -0.7, "anger": 1.1, "sadness": 0.25, "fear": 0.35},
            "不公平": {"joy": -1.1, "anger": 1.0, "sadness": 0.45, "fear": 0.3},
        },
        "qa_emotion_mapping": {
            "joy": {
                "label": "喜 · 积极投入",
                "tone_mode": "encouraging_and_structured",
                "guidance": "学生情绪积极且目标感强，保持真诚肯定与清爽节奏，直接给出进阶核查项与可落地建议。",
            },
            "anger": {
                "label": "怒 · 质疑/烦躁",
                "tone_mode": "deescalate_calm_objective",
                "guidance": "学生存在不满、质疑或急躁情绪，先冷静降压、不争辩不说教，用公开客观事实与明确规则边界直接给结论。",
            },
            "sadness": {
                "label": "哀 · 失落/迷茫",
                "tone_mode": "warm_empathetic_minimal_step",
                "guidance": "学生处于失落、疲惫或迷茫状态，语气温和共情、肯定已有付出，先减压再给最小可执行第一步。",
            },
            "fear": {
                "label": "惧 · 焦虑/担忧风险",
                "tone_mode": "grounding_then_candid_risk_control",
                "guidance": "学生对竞争、时间或失利风险感到担忧，先客观拆解真实门槛消除未知感，再坦诚划清时间红线、保底梯度与止损标准。",
            },
            "neutral": {
                "label": "平稳 · 理性咨询",
                "tone_mode": "clear_candid_practical",
                "guidance": "学生处于理性平静咨询状态，直奔主题，结合具体背景给出务实对比、核心门槛与可执行计划。",
            },
        },
    }


class FourDimEmotionEngine:
    """Runtime 4D [喜, 怒, 哀, 惧] trigger engine loaded from the reverse-trained artifact."""

    def __init__(self, model_path: Path | str | None = None):
        self.model_path = Path(model_path) if model_path is not None else DEFAULT_MODEL_PATH
        if self.model_path.exists():
            payload = json.loads(self.model_path.read_text(encoding="utf-8"))
        else:
            payload = _fallback_model_payload()

        self.version: str = str(payload.get("version") or "v1.22.1")
        self.training_meta: dict[str, Any] = dict(payload.get("training") or {})
        raw_base = payload.get("baseline") or DEFAULT_BASELINE
        self.baseline: dict[EmotionDim, float] = {d: float(raw_base.get(d, DEFAULT_BASELINE[d])) for d in DIMS}
        raw_intercept = payload.get("intercept") or {}
        self.intercept: dict[EmotionDim, float] = {d: float(raw_intercept.get(d, 0.0)) for d in DIMS}
        self.qa_mapping: dict[str, dict[str, Any]] = dict(payload.get("qa_emotion_mapping") or {})

        raw_weights = payload.get("token_weights") or {}
        self.token_weights: dict[str, dict[EmotionDim, float]] = {}
        for tok, vec in raw_weights.items():
            t = str(tok).strip()
            if not t or not isinstance(vec, dict):
                continue
            self.token_weights[t] = {d: float(vec.get(d, 0.0)) for d in DIMS}

        # Longest tokens first so multi-character compounds ("不公平", "焦虑") win over short overlaps
        self._sorted_tokens: list[str] = sorted(self.token_weights.keys(), key=lambda x: (-len(x), x))
        escaped = [re.escape(tok) for tok in self._sorted_tokens]
        self._lexicon_re: re.Pattern[str] | None = (
            re.compile("|".join(escaped)) if escaped else None
        )

    def extract_token_impacts(self, text: str) -> list[TokenEmotionImpact]:
        """Match learned emotion vocabulary tokens and compute each word's signed (+/-) 4D impact."""
        raw = (text or "").strip()
        if not raw or self._lexicon_re is None:
            return []

        impacts: list[TokenEmotionImpact] = []
        seen_counts: dict[str, int] = {}
        for m in self._lexicon_re.finditer(raw):
            tok = m.group(0)
            weights = self.token_weights.get(tok)
            if not weights:
                continue
            # Repeat occurrences of the same token are damped so spam doesn't saturate scores
            occ = seen_counts.get(tok, 0)
            seen_counts[tok] = occ + 1
            repeat_scale = 1.0 if occ == 0 else (0.45 if occ == 1 else 0.2)

            prefix_window = raw[max(0, m.start() - 5) : m.start()]
            # If the token itself already starts with a negation ("不公平", "不确定"), do not double-negate
            negated = (not tok.startswith(("不", "没", "无"))) and bool(_NEGATION_PREFIX_RE.search(prefix_window))

            mult = repeat_scale
            if _INTENSIFIER_PREFIX_RE.search(prefix_window):
                mult *= 1.25
            elif _DAMPENER_PREFIX_RE.search(prefix_window):
                mult *= 0.72

            if negated:
                # Flip signed polarity with realistic damping (e.g. "不焦虑" lowers fear and nudges joy up)
                sign_mult = -0.65 * mult
                dj = round(weights["joy"] * sign_mult, 4)
                da = round(weights["anger"] * sign_mult, 4)
                ds = round(weights["sadness"] * sign_mult, 4)
                df = round(weights["fear"] * sign_mult, 4)
            else:
                dj = round(weights["joy"] * mult, 4)
                da = round(weights["anger"] * mult, 4)
                ds = round(weights["sadness"] * mult, 4)
                df = round(weights["fear"] * mult, 4)

            # Skip near-zero neutral function tokens so token_impacts stays crisp & interpretable
            if max(abs(dj), abs(da), abs(ds), abs(df)) < 0.08:
                continue

            impacts.append(
                TokenEmotionImpact(
                    token=tok,
                    negated=negated,
                    multiplier=round(mult, 3),
                    joy=dj,
                    anger=da,
                    sadness=ds,
                    fear=df,
                )
            )
        return impacts

    def score_text(
        self,
        text: str,
        *,
        prev_state: FourDimEmotionState | None = None,
        turn_index: int = 1,
    ) -> FourDimEmotionResult:
        """Compute 4D [喜, 怒, 哀, 惧] scores, deltas, dominant trigger, and Q->A response guidance."""
        raw = (text or "").strip()
        impacts = self.extract_token_impacts(raw)

        # Start from decayed previous turn state (or baseline on turn 1)
        if prev_state is not None:
            anchor = prev_state.decayed(turn_index, baseline=self.baseline)
            base_scores: dict[EmotionDim, float] = anchor.as_dict()
        else:
            base_scores = dict(self.baseline)

        raw_delta: dict[EmotionDim, float] = {d: 0.0 for d in DIMS}
        if impacts:
            for d in DIMS:
                raw_delta[d] = self.intercept[d] + sum(getattr(imp, d) for imp in impacts)

        # Mild punctuation arousal signal when emotion tokens are already present
        if _EXCLAMATION_RE.search(raw):
            if raw_delta["anger"] > 0.15:
                raw_delta["anger"] += 0.35
            elif raw_delta["joy"] > 0.2:
                raw_delta["joy"] += 0.25
            elif raw_delta["fear"] > 0.2:
                raw_delta["fear"] += 0.25
        if _QUESTION_PRESSURE_RE.search(raw):
            raw_delta["fear"] += 0.20
            if raw_delta["anger"] > 0.15:
                raw_delta["anger"] += 0.20

        # Proportional soft-bounding so relative dominance across 4D axes is always preserved
        max_pos = max((raw_delta[d] for d in DIMS), default=0.0)
        pos_scale = (5.5 / max_pos) if max_pos > 5.5 else 1.0
        min_neg = min((raw_delta[d] for d in DIMS), default=0.0)
        neg_scale = (4.5 / abs(min_neg)) if min_neg < -4.5 else 1.0
        deltas: dict[EmotionDim, float] = {
            d: round(raw_delta[d] * (pos_scale if raw_delta[d] >= 0 else neg_scale), 3)
            for d in DIMS
        }
        scores: dict[EmotionDim, float] = {
            d: _clamp10(base_scores[d] + deltas[d]) for d in DIMS
        }

        # Determine dominant emotion relative to baseline deviation
        deviations: dict[EmotionDim, float] = {
            "joy": scores["joy"] - self.baseline["joy"],
            "anger": scores["anger"] - self.baseline["anger"],
            "sadness": scores["sadness"] - self.baseline["sadness"],
            "fear": scores["fear"] - self.baseline["fear"],
        }
        neg_dims: tuple[EmotionDim, ...] = ("anger", "sadness", "fear")
        best_neg_dim = max(neg_dims, key=lambda d: deviations[d])
        best_neg_val = deviations[best_neg_dim]
        joy_val = deviations["joy"]

        dominant: DominantEmotion = "neutral"
        only_mild_decision = bool(impacts) and all(
            imp.token in _MILD_DECISION_TOKENS and not imp.negated and imp.multiplier <= 1.05
            for imp in impacts
        )
        if only_mild_decision and not _EXCLAMATION_RE.search(raw) and not _QUESTION_PRESSURE_RE.search(raw):
            # Calm option-weighing (e.g. "纠结出国还是考研") should NOT trigger sadness/fear therapy mode
            dominant = "neutral"
            scores["sadness"] = round(self.baseline["sadness"] + min(0.35, max(0.0, deviations["sadness"] * 0.2)), 3)
            scores["fear"] = round(self.baseline["fear"] + min(0.35, max(0.0, deviations["fear"] * 0.2)), 3)
            scores["joy"] = round(self.baseline["joy"] + max(-0.25, min(0.0, deviations["joy"] * 0.2)), 3)
            deltas["sadness"] = round(scores["sadness"] - base_scores["sadness"], 3)
            deltas["fear"] = round(scores["fear"] - base_scores["fear"], 3)
            deltas["joy"] = round(scores["joy"] - base_scores["joy"], 3)
            deviations["sadness"] = scores["sadness"] - self.baseline["sadness"]
            deviations["fear"] = scores["fear"] - self.baseline["fear"]
            deviations["joy"] = scores["joy"] - self.baseline["joy"]
            best_neg_val = max(deviations[d] for d in neg_dims)
            joy_val = deviations["joy"]
        elif best_neg_val >= 0.45 and best_neg_val >= joy_val:
            dominant = best_neg_dim
        elif joy_val >= 0.45:
            dominant = "joy"

        triggered = dominant != "neutral"
        peak_dev = max(best_neg_val, joy_val, 0.0)
        intensity = round(min(1.0, max(0.0, peak_dev / 4.0)), 3)

        qa_entry = dict(self.qa_mapping.get(dominant) or self.qa_mapping.get("neutral") or {})
        new_state = FourDimEmotionState(
            joy=scores["joy"],
            anger=scores["anger"],
            sadness=scores["sadness"],
            fear=scores["fear"],
            turn_index=int(turn_index),
        )
        directive = self.render_mentor_directive(
            dominant=dominant,
            scores=scores,
            intensity=intensity,
            qa_entry=qa_entry,
            panel_index=0,
            panel_size=1,
        )
        return FourDimEmotionResult(
            model_version=self.version,
            scores=scores,
            deltas=deltas,
            baseline=dict(self.baseline),
            dominant=dominant,
            dominant_cn=DIM_CN[dominant],
            intensity=intensity,
            triggered=triggered,
            token_impacts=impacts,
            qa_mapping=qa_entry,
            mentor_directive=directive,
            state=new_state,
        )

    def render_mentor_directive(
        self,
        *,
        dominant: DominantEmotion,
        scores: dict[EmotionDim, float],
        intensity: float,
        qa_entry: dict[str, Any] | None = None,
        panel_index: int = 0,
        panel_size: int = 3,
    ) -> str:
        """Build dynamic tone guidance from 4D scores & Q->A mapping — strictly NO canned opener phrases."""
        qa = qa_entry or self.qa_mapping.get(dominant) or self.qa_mapping.get("neutral") or {}
        base_guide = str(qa.get("guidance") or "").strip()
        score_brief = (
            f"喜={scores['joy']:.1f}/怒={scores['anger']:.1f}/"
            f"哀={scores['sadness']:.1f}/惧={scores['fear']:.1f}"
        )

        # Role position modulates substance (overview -> thresholds -> risk control), never injects stock openers
        if panel_size >= 2:
            if panel_index == 0:
                slot_focus = "侧重梳理核心方向与可行路线"
            elif panel_index == 1 and panel_size >= 3:
                slot_focus = "侧重核对院校梯度、现实门槛与成本账"
            else:
                slot_focus = "侧重指出潜在短板、时间红线与可执行止损标准"
        else:
            slot_focus = "直接回应核心诉求并给出可执行建议"

        if dominant == "anger":
            tone_note = "保持冷静克制、尊重学生质疑，用事实和规则边界直接回应"
        elif dominant == "sadness":
            if panel_index == 0 and intensity >= 0.55:
                tone_note = "语气温和平实、不居高临下，最多用半句自然接住处境后立刻给事实和最小可执行动作"
            elif panel_index >= 1:
                tone_note = "跳过情绪安抚与客套，直接基于客观门槛、院校梯度和可行步骤作答"
            else:
                tone_note = "语气客观务实、直奔主题，用清晰对比替代空泛安慰"
        elif dominant == "fear":
            if panel_index >= 1:
                tone_note = "跳过安抚客套，把真实风险、时间红线和保底梯度讲透以化解不确定性"
            else:
                tone_note = "用确定性的核查清单和数据标准替代空泛安慰，帮学生看清真实门槛"
        elif dominant == "joy":
            tone_note = "顺应积极状态，直截了当给出进阶提升点与关键风险提醒"
        else:
            tone_note = "自然直接、务实客观，像资深顾问一样直击重点，用第二人称“你”沟通"

        anti_canned = (
            "直接切入实质内容，禁止使用“挺让人担心的”“不要灰心丧气”“理解你现在的心情”“感觉很挫败”"
            "“实现自己的梦想”“先把节奏稳住”“思路展开”“顺着刚才的大方向”等廉价情感安慰或套话开场白。"
        )
        parts = [f"情绪触发({DIM_CN[dominant]}|{score_brief})：{tone_note}；{slot_focus}。"]
        # Only attach detailed Q->A emotional guidance to the first mentor when genuine emotion is high (or neutral)
        if base_guide and panel_index == 0:
            if dominant in {"sadness", "fear"} and intensity < 0.55:
                pass
            elif dominant == "sadness":
                parts.append("学生存在明显低落情绪，保持克制尊重即可，严禁堆砌廉价鸡汤，重点给出可落地第一步。")
            else:
                parts.append(base_guide)
        parts.append(anti_canned)
        return " ".join(parts)


@lru_cache(maxsize=2)
def get_four_dim_emotion_engine(model_path: str | None = None) -> FourDimEmotionEngine:
    """Cached singleton 4D emotion engine."""
    return FourDimEmotionEngine(model_path=model_path)
