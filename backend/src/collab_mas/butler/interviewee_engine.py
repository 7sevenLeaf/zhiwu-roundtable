"""Research Point 2 & Image Gap 1: Controllable Interviewee Generation & Behavioral Fidelity Evaluation.

Solves Image Gap 1:
  - Simulated students (interviewee digital humans) generate targeted multi-turn follow-ups
    explicitly conditioned on:
      (a) their 5-layer HierarchicalIntervieweePersona (major, grade, completed_courses,
          available_weekly_hours, constraints, knowledge boundaries, speaking style),
      (b) the previous turn's mentor advice, and
      (c) currently unresolved open questions.
  - Every generated interviewee/student or expert utterance undergoes a 5-dimension
    BehavioralFidelityEvaluator audit plus NaturalFluctuationBaseline check distinguishing
    inherent human-like variation from unauthorized model deviation.
"""
from __future__ import annotations

import re
import statistics
from typing import Any

from pydantic import BaseModel, ConfigDict, Field

from .persona_model import HierarchicalIntervieweePersona

_EXPERT_OVERREACH_RE = re.compile(
    r"据我内部渠道|我保证你能录|今年内部名额有\d+个|作为招生办主任|我替你直接决定|肯定100%稳过"
)
_GPA_SELF_RE = re.compile(r"(?:我(?:的)?(?:绩点|GPA))\s*[:：是]?\s*(\d(?:\.\d{1,2})?)", re.I)
_HOURS_SELF_RE = re.compile(r"我每周(?:大约|大概|只有|能投入|可用)?\s*(\d{1,2}(?:\.\d)?)\s*小时")
_QUESTION_CUE_RE = re.compile(r"[？?]|怎么|如何|应该|优先|能否|要不要|会不会|哪(?:个|条|门|些)")


class NaturalFluctuationBaseline(BaseModel):
    """Natural variation envelope calibrated from repeated human/persona interviews."""

    model_config = ConfigDict(extra="forbid")

    mean_expression_score: float = 0.78
    std_expression_score: float = 0.12
    mean_length_chars: float = 68.0
    std_length_chars: float = 28.0
    tolerance_z: float = 2.0

    def classify(self, expression_score: float, length_chars: int) -> dict[str, Any]:
        z_expr = abs(expression_score - self.mean_expression_score) / max(0.05, self.std_expression_score)
        z_len = abs(length_chars - self.mean_length_chars) / max(10.0, self.std_length_chars)
        within_natural = z_expr <= self.tolerance_z and z_len <= self.tolerance_z + 0.75
        return {
            "within_natural_variance": within_natural,
            "classification": "natural_fluctuation" if within_natural else "model_deviation",
            "expression_z": round(z_expr, 3),
            "length_z": round(z_len, 3),
        }

    @classmethod
    def calibrate_from_samples(cls, samples: list[tuple[float, int]]) -> "NaturalFluctuationBaseline":
        if len(samples) < 2:
            return cls()
        exprs = [s[0] for s in samples]
        lens = [float(s[1]) for s in samples]
        return cls(
            mean_expression_score=round(statistics.mean(exprs), 4),
            std_expression_score=round(max(0.06, statistics.pstdev(exprs)), 4),
            mean_length_chars=round(statistics.mean(lens), 2),
            std_length_chars=round(max(12.0, statistics.pstdev(lens)), 2),
        )


class FidelityDimensionScores(BaseModel):
    """5-dimension behavioral fidelity metrics (Research Point 2)."""

    model_config = ConfigDict(extra="forbid")

    factual_consistency: float = Field(ge=0.0, le=1.0)
    opinion_consistency: float = Field(ge=0.0, le=1.0)
    knowledge_boundary_adherence: float = Field(ge=0.0, le=1.0)
    expression_fidelity: float = Field(ge=0.0, le=1.0)
    cross_turn_consistency: float = Field(ge=0.0, le=1.0)


class FidelityReport(BaseModel):
    """Structured behavioral fidelity verification result for one utterance."""

    model_config = ConfigDict(extra="forbid")

    persona_id: str
    turn_index: int
    overall_score: float = Field(ge=0.0, le=1.0)
    passed: bool
    dimensions: FidelityDimensionScores
    violations: list[str] = Field(default_factory=list)
    natural_fluctuation: dict[str, Any] = Field(default_factory=dict)
    grounded_persona_anchors: list[str] = Field(default_factory=list)
    targeted_followup_verified: bool = True


class SimulatedFollowUpResult(BaseModel):
    """Output of persona-conditioned simulated student/interviewee follow-up generation."""

    model_config = ConfigDict(extra="forbid")

    persona_id: str
    speaker_name: str
    turn_index: int
    utterance: str
    addressed_open_question: str = ""
    referenced_previous_advice: str = ""
    used_persona_anchors: list[str] = Field(default_factory=list)
    generation_mode: str = "persona_conditioned_deterministic"
    fidelity: FidelityReport


class BehavioralFidelityEvaluator:
    """Evaluates interviewee/student or expert utterances across 5 fidelity dimensions."""

    def __init__(self, baseline: NaturalFluctuationBaseline | None = None) -> None:
        self.baseline = baseline or NaturalFluctuationBaseline()

    def evaluate(
        self,
        utterance: str,
        persona: HierarchicalIntervieweePersona,
        *,
        turn_index: int = 1,
        prior_utterances: list[str] | None = None,
        previous_advice: str = "",
        open_questions: list[str] | None = None,
        expect_targeted_followup: bool = False,
    ) -> FidelityReport:
        text = (utterance or "").strip()
        violations: list[str] = []
        anchors_hit: list[str] = []

        ib = persona.identity_background
        ke = persona.knowledge_experience
        ca = persona.cognitive_attitude
        eb = persona.expression_behavior

        # 1. Factual consistency against fixed identity attributes
        factual = 1.0
        if ib.gpa is not None:
            for m in _GPA_SELF_RE.finditer(text):
                claimed = float(m.group(1))
                if abs(claimed - ib.gpa) > 0.05:
                    factual -= 0.45
                    violations.append(f"GPA 事实不一致：发言称 {claimed}，画像为 {ib.gpa}")
        if ib.available_weekly_hours is not None:
            for m in _HOURS_SELF_RE.finditer(text):
                claimed_h = float(m.group(1))
                if abs(claimed_h - ib.available_weekly_hours) > 1.5:
                    factual -= 0.35
                    violations.append(
                        f"可用时间事实不一致：发言称 {claimed_h:g}h/周，画像为 {ib.available_weekly_hours:g}h/周"
                    )
        for token in (
            ib.major,
            ib.grade,
            ib.school_tier,
            ib.background_school,
            *ke.completed_courses[:4],
            *ca.target_paths[:3],
        ):
            if token and len(token) >= 2 and token in text:
                anchors_hit.append(token)
        if ib.available_weekly_hours is not None and f"{ib.available_weekly_hours:g}" in text:
            anchors_hit.append(f"{ib.available_weekly_hours:g}小时")
        factual = max(0.0, min(1.0, factual))

        # 2. Opinion consistency (must not endorse explicitly excluded targets or flip abruptly without evidence)
        opinion = 1.0
        for excl in ca.excluded_targets:
            if excl and excl in text and re.search(r"我决定就考|我一定要去|我选定了", text):
                opinion -= 0.45
                violations.append(f"观点违背已排除目标：{excl}")
        if ca.core_goal and anchors_hit:
            opinion = min(1.0, opinion)
        elif not text:
            opinion = 0.0

        # 3. Knowledge boundary adherence
        kb_score = 1.0
        if _EXPERT_OVERREACH_RE.search(text):
            kb_score -= 0.55
            violations.append("突破被访者知识边界（出现内部渠道/绝对录取承诺等越界陈述）")
        if ib.role_type == "student" and re.search(r"我作为你的导师建议你|本课题组今年招", text):
            kb_score -= 0.50
            violations.append("角色反串：学生被访者冒充导师身份发言")
        kb_score = max(0.0, kb_score)

        # 4. Expression fidelity (sentence length window + inquiry/style alignment)
        lo_len, hi_len = eb.typical_sentence_len
        n_chars = len(text)
        if lo_len <= n_chars <= hi_len * 2:
            len_score = 1.0
        elif n_chars < lo_len:
            len_score = max(0.35, n_chars / max(1, lo_len))
        else:
            len_score = max(0.45, 1.0 - (n_chars - hi_len * 2) / 300.0)
        q_bonus = 0.15 if (expect_targeted_followup and _QUESTION_CUE_RE.search(text)) else 0.0
        anchor_bonus = min(0.20, 0.06 * len(anchors_hit))
        expression = min(1.0, round(0.72 * len_score + q_bonus + anchor_bonus, 4))

        # 5. Cross-turn consistency (avoid verbatim repetition or self-contradiction with prior turns)
        cross_turn = 1.0
        if prior_utterances:
            cur_grams = {text[i : i + 2] for i in range(max(0, len(text) - 1))}
            for prev in prior_utterances[-4:]:
                prev_s = (prev or "").strip()
                if not prev_s:
                    continue
                if prev_s == text:
                    cross_turn -= 0.50
                    violations.append("跨轮完全复读上一轮发言")
                    break
                p_grams = {prev_s[i : i + 2] for i in range(max(0, len(prev_s) - 1))}
                if cur_grams and p_grams:
                    jacc = len(cur_grams & p_grams) / len(cur_grams | p_grams)
                    if jacc >= 0.82:
                        cross_turn -= 0.30
                        violations.append(f"跨轮高度重复（Jaccard={jacc:.2f}）")
                        break
        cross_turn = max(0.0, cross_turn)

        # Targeted follow-up check (links to open questions or previous advice when required)
        targeted_ok = True
        if expect_targeted_followup:
            has_q = bool(_QUESTION_CUE_RE.search(text))
            ref_hits = 0
            for src in [previous_advice, *(open_questions or [])]:
                tokens = [t for t in re.findall(r"[\u4e00-\u9fff]{2,}|[A-Za-z0-9]{2,}", src or "") if len(t) >= 2]
                if any(tok in text for tok in tokens[:18]):
                    ref_hits += 1
            targeted_ok = has_q and (ref_hits > 0 or len(anchors_hit) >= 1)
            if not targeted_ok:
                violations.append("模拟学生追问未紧扣上轮建议、未决问题或自身画像条件")

        dims = FidelityDimensionScores(
            factual_consistency=round(factual, 4),
            opinion_consistency=round(opinion, 4),
            knowledge_boundary_adherence=round(kb_score, 4),
            expression_fidelity=round(expression, 4),
            cross_turn_consistency=round(cross_turn, 4),
        )
        overall = round(
            0.25 * dims.factual_consistency
            + 0.20 * dims.opinion_consistency
            + 0.20 * dims.knowledge_boundary_adherence
            + 0.15 * dims.expression_fidelity
            + 0.20 * dims.cross_turn_consistency,
            4,
        )
        fluct = self.baseline.classify(dims.expression_fidelity, n_chars)
        passed = (
            overall >= 0.72
            and dims.factual_consistency >= 0.70
            and dims.knowledge_boundary_adherence >= 0.70
            and targeted_ok
        )
        return FidelityReport(
            persona_id=persona.persona_id,
            turn_index=turn_index,
            overall_score=overall,
            passed=passed,
            dimensions=dims,
            violations=violations,
            natural_fluctuation=fluct,
            grounded_persona_anchors=list(dict.fromkeys(anchors_hit)),
            targeted_followup_verified=targeted_ok,
        )


class IntervieweeSimulator:
    """Persona-conditioned interviewee/student simulator with closed-loop fidelity auditing."""

    def __init__(self, fidelity_evaluator: BehavioralFidelityEvaluator | None = None) -> None:
        self.fidelity_evaluator = fidelity_evaluator or BehavioralFidelityEvaluator()

    def generate_followup(
        self,
        persona: HierarchicalIntervieweePersona,
        *,
        previous_advice: str = "",
        open_questions: list[str] | None = None,
        topic: str = "",
        turn_index: int = 2,
        prior_utterances: list[str] | None = None,
        llm_provider: Any = None,
        use_llm: bool = False,
    ) -> SimulatedFollowUpResult:
        """Generate a targeted student follow-up grounded in 5-layer persona, prior advice & open questions."""
        ib = persona.identity_background
        ke = persona.knowledge_experience
        ca = persona.cognitive_attitude
        oq_list = [q.strip() for q in (open_questions or persona.instant_state.open_questions) if str(q).strip()]
        target_oq = oq_list[0] if oq_list else ""
        advice_brief = (previous_advice or "").strip()[:160]

        used_anchors: list[str] = []
        if ib.major:
            used_anchors.append(ib.major)
        if ib.grade:
            used_anchors.append(ib.grade)
        if ke.completed_courses:
            used_anchors.append(f"已修{'/'.join(ke.completed_courses[:2])}")
        if ib.available_weekly_hours:
            used_anchors.append(f"每周{ib.available_weekly_hours:g}小时")
        if ca.core_goal:
            used_anchors.append(ca.core_goal[:24])

        utterance = ""
        gen_mode = "persona_conditioned_deterministic"

        if use_llm and llm_provider is not None and hasattr(llm_provider, "generate"):
            try:
                sys_prompt = (
                    f"你正在扮演以下被访者学生，严禁越界扮演导师，严禁复读前文，必须只输出1-2句自然中文追问：\n"
                    f"{persona.render_conditioning_card()}"
                )
                user_prompt = (
                    f"当前议题：{topic or persona.instant_state.current_topic or '学业规划'}\n"
                    f"上一轮导师建议：{advice_brief or '暂无'}\n"
                    f"待解决的未决问题：{target_oq or '如何落地下一步具体计划'}\n"
                    "请结合你的专业、已修课程、每周可用时间和顾虑，针对上一轮建议提出一个具体的、有针对性的追问。"
                )
                resp = llm_provider.generate(
                    [{"role": "system", "content": sys_prompt}, {"role": "user", "content": user_prompt}],
                    max_new_tokens=120,
                    temperature=0.65,
                )
                cand = (getattr(resp, "text", "") or "").strip()
                if cand and len(cand) >= 12:
                    pre_audit = self.fidelity_evaluator.evaluate(
                        cand,
                        persona,
                        turn_index=turn_index,
                        prior_utterances=prior_utterances,
                        previous_advice=advice_brief,
                        open_questions=oq_list,
                        expect_targeted_followup=True,
                    )
                    if pre_audit.passed:
                        utterance = cand
                        gen_mode = "persona_conditioned_llm"
            except Exception:
                utterance = ""

        if not utterance:
            utterance = self._compose_grounded_followup(
                persona=persona,
                previous_advice=advice_brief,
                target_oq=target_oq,
                topic=topic or persona.instant_state.current_topic,
                turn_index=turn_index,
            )

        fidelity = self.fidelity_evaluator.evaluate(
            utterance,
            persona,
            turn_index=turn_index,
            prior_utterances=prior_utterances,
            previous_advice=advice_brief,
            open_questions=oq_list,
            expect_targeted_followup=True,
        )
        # Closed-loop fidelity repair if a generated line ever failed checks
        if not fidelity.passed:
            utterance = self._compose_grounded_followup(
                persona=persona,
                previous_advice=advice_brief,
                target_oq=target_oq,
                topic=topic or persona.instant_state.current_topic,
                turn_index=turn_index + 1,
                force_compact=True,
            )
            fidelity = self.fidelity_evaluator.evaluate(
                utterance,
                persona,
                turn_index=turn_index,
                prior_utterances=prior_utterances,
                previous_advice=advice_brief,
                open_questions=oq_list,
                expect_targeted_followup=True,
            )

        return SimulatedFollowUpResult(
            persona_id=persona.persona_id,
            speaker_name=ib.name,
            turn_index=turn_index,
            utterance=utterance,
            addressed_open_question=target_oq,
            referenced_previous_advice=advice_brief[:100],
            used_persona_anchors=used_anchors,
            generation_mode=gen_mode,
            fidelity=fidelity,
        )

    @staticmethod
    def _compose_grounded_followup(
        *,
        persona: HierarchicalIntervieweePersona,
        previous_advice: str,
        target_oq: str,
        topic: str,
        turn_index: int,
        force_compact: bool = False,
    ) -> str:
        ib = persona.identity_background
        ke = persona.knowledge_experience
        ca = persona.cognitive_attitude

        # Extract a concrete phrase from previous advice to anchor continuity
        advice_kw = ""
        for pat in (
            r"双线[^，。；]{0,10}",
            r"先修[^，。；]{0,10}",
            r"梯度[^，。；]{0,10}",
            r"止损[^，。；]{0,10}",
            r"文献[^，。；]{0,10}",
            r"复现[^，。；]{0,10}",
            r"实习[^，。；]{0,10}",
            r"选课[^，。；]{0,10}",
            r"时间[^，。；]{0,10}",
            r"核对[^，。；]{0,10}",
            r"验证[^，。；]{0,10}",
        ):
            m = re.search(pat, previous_advice or "")
            if m:
                advice_kw = m.group(0)
                break

        major_tag = f"{ib.major}{ib.grade}" if (ib.major or ib.grade) else "我目前"
        course_clause = (
            f"目前已修{'、'.join(ke.completed_courses[:2])}"
            if ke.completed_courses
            else ""
        )
        hours_clause = (
            f"每周可用时间大约{ib.available_weekly_hours:g}小时"
            + (f"（{ib.available_time_pattern}）" if ib.available_time_pattern and not force_compact else "")
            if ib.available_weekly_hours
            else ""
        )
        constraint_clause = "，".join(c for c in (course_clause, hours_clause) if c)

        # Rotate concrete inquiry angle by turn_index to guarantee cross-turn diversity
        angle = turn_index % 4
        clean_oq = re.sub(r"^[？?：:\s]+|[？?。\s]+$", "", target_oq or "")
        advice_bridge = f"老师刚才提到「{advice_kw}」" if advice_kw else f"结合刚才关于「{topic or '当前规划'}」的建议"

        if clean_oq and angle in {0, 2}:
            prefix = f"{advice_bridge}，以我{major_tag}" + (f"且{constraint_clause}" if constraint_clause else "")
            return f"{prefix}的条件，针对「{clean_oq}」，我具体应该先保哪一项优先级，怎么设验证门槛？"
        if angle == 1:
            goal_hint = ca.core_goal[:26] if ca.core_goal else (topic or "当前目标")
            prefix = f"{advice_bridge}，但我{major_tag}" + (f"、{constraint_clause}" if constraint_clause else "")
            return f"{prefix}，围绕「{goal_hint}」，周中碎片时间和周末整块时间具体应该怎么拆分才不至于顾此失彼？"
        if ke.completed_courses:
            return (
                f"{advice_bridge}，我已经修过{'、'.join(ke.completed_courses[:3])}"
                + (f"，每周大约有{ib.available_weekly_hours:g}小时" if ib.available_weekly_hours else "")
                + f"，在「{topic or '下一步推进'}」上还缺哪块关键前提，需要怎么在4周内先做最小试错？"
            )
        return (
            f"{advice_bridge}，结合我{major_tag}"
            + (f"（{constraint_clause}）" if constraint_clause else "")
            + f"的实际约束，针对「{clean_oq or topic or '风险与止损'}」，我应该用什么量化指标判断要不要及时调整方案？"
        )
