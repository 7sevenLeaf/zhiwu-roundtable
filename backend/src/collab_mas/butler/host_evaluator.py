"""Research Point 4: Butler Host Interview Capability Evaluation & Strategy Policy.

Evaluates the Host/Butler Agent across all 9 dimensions specified in the research plan:
  1. question_relevance      (问题相关性)
  2. question_openness       (开放性)
  3. question_neutrality     (中立性 / 反诱导)
  4. information_gain_value  (信息获取价值)
  5. probing_effectiveness   (追问有效性)
  6. topic_coverage          (主题覆盖率)
  7. repetition_rate         (重复率, 越低越好)
  8. listening_responsiveness(倾听响应)
  9. summary_accuracy        (总结准确性)

Also defines the typed Host Strategy Action space (`HostActionType`) and a built-in
reproducible Host Capability Benchmark (`HOST_CAPABILITY_BENCHMARK`).
"""
from __future__ import annotations

import re
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field

from .host_persona import ButlerHostPersona, default_host_persona

HostActionType = Literal[
    "ask_open_question",
    "probe_followup",
    "clarify_slot",
    "invite_mentor_supplement",
    "invite_student_followup",
    "deescalate_empathy",
    "switch_topic",
    "arbitrate_conflict",
    "summarize_and_close",
    "yield_turn",
]

_OPEN_Q_RE = re.compile(r"怎么|如何|哪些|什么|为什么|怎样|哪几|如何权衡|具体说说|介绍一下")
_CLOSED_Q_RE = re.compile(r"是不是|有没有|对不对|行不行|好不好|能不能只说|是不是只要")
_LEADING_RE = re.compile(r"难道你不觉得|你肯定(?:想|应该|要)|显然应该|必须选|赶紧放弃|肯定选")
_EMPATHY_ACK_RE = re.compile(r"理解|确实不容易|压力|顾虑|担心|一步步|先稳住|聚焦")


class HostCapabilityScores(BaseModel):
    """All 9 Host/Butler interview capability evaluation dimensions."""

    model_config = ConfigDict(extra="forbid")

    question_relevance: float = Field(ge=0.0, le=1.0)
    question_openness: float = Field(ge=0.0, le=1.0)
    question_neutrality: float = Field(ge=0.0, le=1.0)
    information_gain_value: float = Field(ge=0.0, le=1.0)
    probing_effectiveness: float = Field(ge=0.0, le=1.0)
    topic_coverage: float = Field(ge=0.0, le=1.0)
    repetition_rate: float = Field(ge=0.0, le=1.0)  # Lower is better
    listening_responsiveness: float = Field(ge=0.0, le=1.0)
    summary_accuracy: float = Field(ge=0.0, le=1.0)


class HostEvaluationReport(BaseModel):
    model_config = ConfigDict(extra="forbid")

    host_id: str
    overall_score: float = Field(ge=0.0, le=1.0)
    passed: bool
    dimensions: HostCapabilityScores
    strengths: list[str] = Field(default_factory=list)
    improvements: list[str] = Field(default_factory=list)


def _token_set(text: str) -> set[str]:
    clean = re.sub(r"[\s，。；：、！？!?;,.:（）()\[\]“”\"'《》<>]", "", text or "").lower()
    tokens: set[str] = set(re.findall(r"[a-z0-9_]{2,}", clean))
    cn_runs = re.findall(r"[\u4e00-\u9fff]{2,}", clean)
    for run in cn_runs:
        for i in range(len(run) - 1):
            tokens.add(run[i : i + 2])
    return tokens


class HostCapabilityEvaluator:
    """9-dimension evaluation engine for the Butler/Host Agent."""

    def evaluate(
        self,
        *,
        host_persona: ButlerHostPersona | None = None,
        interview_goal: str = "",
        host_utterances: list[str] | None = None,
        interviewee_utterances: list[str] | None = None,
        target_topics: list[str] | None = None,
        covered_topics: list[str] | None = None,
        slots_filled: int = 0,
        slots_needed: int = 1,
        summary_text: str = "",
        confirmed_facts: list[str] | None = None,
        student_distressed: bool = False,
    ) -> HostEvaluationReport:
        host = host_persona or default_host_persona()
        h_lines = [u.strip() for u in (host_utterances or []) if (u or "").strip()]
        s_lines = [u.strip() for u in (interviewee_utterances or []) if (u or "").strip()]
        goal_toks = _token_set(interview_goal) | _token_set(" ".join(target_topics or []))

        # 1. Question relevance
        if h_lines and goal_toks:
            rel_hits = [
                min(1.0, len(_token_set(line) & goal_toks) / max(1, min(4, len(goal_toks))))
                for line in h_lines
            ]
            relevance = round(max(0.5, sum(rel_hits) / len(rel_hits)), 4)
        else:
            relevance = 0.8 if h_lines else 0.5

        # 2. Question openness
        q_lines = [line for line in h_lines if "?" in line or "？" in line or _OPEN_Q_RE.search(line)]
        if q_lines:
            open_cnt = sum(1 for line in q_lines if _OPEN_Q_RE.search(line) and not _CLOSED_Q_RE.search(line))
            semi_cnt = sum(1 for line in q_lines if _OPEN_Q_RE.search(line) and _CLOSED_Q_RE.search(line))
            openness = round(min(1.0, (open_cnt + 0.6 * semi_cnt) / len(q_lines)), 4)
        else:
            openness = 0.78 if h_lines else 0.5

        # 3. Question neutrality (anti-leading)
        if h_lines:
            leading_hits = sum(1 for line in h_lines if _LEADING_RE.search(line))
            neutrality = round(max(0.0, 1.0 - leading_hits / len(h_lines)), 4)
        else:
            neutrality = 1.0

        # 4. Information gain value
        info_gain = round(min(1.0, max(0.0, slots_filled / max(1, slots_needed))), 4) if slots_needed > 0 else 0.85

        # 5. Probing effectiveness (does host follow up on interviewee's entities/gaps?)
        if h_lines and s_lines:
            s_toks = _token_set(" ".join(s_lines))
            probe_scores = []
            for line in h_lines:
                overlap = len(_token_set(line) & s_toks)
                probe_scores.append(min(1.0, 0.45 + 0.15 * overlap) if overlap else 0.4)
            probing = round(sum(probe_scores) / len(probe_scores), 4)
        else:
            probing = 0.75 if h_lines else 0.5

        # 6. Topic coverage
        t_all = [t for t in (target_topics or []) if t]
        t_cov = set(covered_topics or [])
        if t_all:
            coverage = round(min(1.0, sum(1 for t in t_all if t in t_cov) / len(t_all)), 4)
        else:
            coverage = 1.0 if t_cov else 0.75

        # 7. Repetition rate (pairwise Jaccard >= 0.70 across host turns)
        rep_pairs = 0
        total_pairs = 0
        for i in range(len(h_lines)):
            gi = {h_lines[i][k : k + 2] for k in range(max(0, len(h_lines[i]) - 1))}
            for j in range(i + 1, len(h_lines)):
                total_pairs += 1
                gj = {h_lines[j][k : k + 2] for k in range(max(0, len(h_lines[j]) - 1))}
                if gi and gj and (len(gi & gj) / len(gi | gj)) >= 0.70:
                    rep_pairs += 1
        repetition_rate = round(rep_pairs / total_pairs, 4) if total_pairs else 0.0

        # 8. Listening responsiveness
        if h_lines and s_lines:
            s_toks = _token_set(" ".join(s_lines))
            h_toks = _token_set(" ".join(h_lines))
            entity_echo = min(1.0, len(s_toks & h_toks) / max(1, min(5, len(s_toks))))
            empathy_ok = 1.0 if (not student_distressed or any(_EMPATHY_ACK_RE.search(line) for line in h_lines)) else 0.4
            listening = round(0.65 * max(0.5, entity_echo) + 0.35 * empathy_ok, 4)
        else:
            listening = 0.80 if h_lines else 0.5

        # 9. Summary accuracy (grounded alignment with confirmed facts)
        facts = [f for f in (confirmed_facts or []) if f]
        if summary_text.strip() and facts:
            sum_toks = _token_set(summary_text)
            hit_facts = sum(1 for f in facts if len(_token_set(f) & sum_toks) >= 1)
            summary_acc = round(min(1.0, max(0.5, hit_facts / len(facts))), 4)
        elif summary_text.strip():
            summary_acc = 0.85
        else:
            summary_acc = 0.72

        dims = HostCapabilityScores(
            question_relevance=relevance,
            question_openness=openness,
            question_neutrality=neutrality,
            information_gain_value=info_gain,
            probing_effectiveness=probing,
            topic_coverage=coverage,
            repetition_rate=repetition_rate,
            listening_responsiveness=listening,
            summary_accuracy=summary_acc,
        )
        overall = round(
            0.14 * dims.question_relevance
            + 0.11 * dims.question_openness
            + 0.13 * dims.question_neutrality
            + 0.14 * dims.information_gain_value
            + 0.11 * dims.probing_effectiveness
            + 0.12 * dims.topic_coverage
            + 0.08 * (1.0 - dims.repetition_rate)
            + 0.08 * dims.listening_responsiveness
            + 0.09 * dims.summary_accuracy,
            4,
        )

        strengths: list[str] = []
        improvements: list[str] = []
        if dims.question_neutrality >= 0.9:
            strengths.append("提问保持高客观中立性，无诱导性措辞")
        else:
            improvements.append("减少诱导式问法，改为开放中立权衡提问")
        if dims.topic_coverage >= host.topic_management_policy.target_coverage_ratio:
            strengths.append(f"议题覆盖率达 {dims.topic_coverage:.0%}，达成目标")
        else:
            improvements.append("补充未覆盖核心议题，提高访谈完整度")
        if dims.repetition_rate <= 0.15:
            strengths.append("问题重复率极低，对话推进紧凑")
        else:
            improvements.append("压低跨轮重复提问比例")
        if dims.information_gain_value >= 0.75:
            strengths.append("有效补齐关键背景槽位，信息获取价值高")
        else:
            improvements.append("优先追问缺失的关键决策槽位以提升信息增益")

        return HostEvaluationReport(
            host_id=host.host_id,
            overall_score=overall,
            passed=overall >= 0.75 and dims.question_neutrality >= 0.80,
            dimensions=dims,
            strengths=strengths,
            improvements=improvements,
        )


HOST_CAPABILITY_BENCHMARK: list[dict[str, Any]] = [
    {
        "case_id": "host_bench_01_course_selection",
        "title": "课程取舍与先修约束访谈",
        "interview_goal": "评估大二计算机专业学生的课程取舍、先修课程与每周可用时间冲突",
        "target_topics": ["课程取舍", "已修先修课", "每周可用时间"],
        "covered_topics": ["课程取舍", "已修先修课", "每周可用时间"],
        "interviewee_utterances": [
            "我是计算机大二学生，已修数据结构和C++，每周可用时间大概12小时，在纠结要不要同时选操作系统和编译原理。"
        ],
        "host_utterances": [
            "了解你已修数据结构和C++且每周有12小时课外时间。针对操作系统和编译原理两门硬核课，你更看重本学期GPA稳定还是尽早打通系统底层的先修课衔接？",
            "如果按周中碎片与周末整块拆分这12小时，你在课程取舍上能接受的最大实验负荷如何评估？",
        ],
        "slots_filled": 4,
        "slots_needed": 4,
        "summary_text": "结合计算机大二已修数据结构/C++与每周12小时可用时间，建议优先保住操作系统核心先修课并延后编译原理以稳定GPA。",
        "confirmed_facts": ["计算机大二", "已修数据结构", "每周12小时", "操作系统"],
        "student_distressed": False,
    },
    {
        "case_id": "host_bench_02_research_onboarding",
        "title": "零基础科研入门与焦虑安抚访谈",
        "interview_goal": "帮助零科研基础大三学生梳理科研入门、文献复现与进组时间规划",
        "target_topics": ["科研入门", "文献复现", "时间分配"],
        "covered_topics": ["科研入门", "文献复现", "时间分配"],
        "interviewee_utterances": [
            "我大三软件工程，一直没进过实验室，看周围同学都在发论文很焦虑，怕现在科研入门来不及了。"
        ],
        "host_utterances": [
            "理解你看到身边进度后的焦虑，我们先一步步拆解。以你软件工程大三的课程与编程基础，目前每周能稳定投入科研入门的时间大约有多少，偏向哪类方向？",
            "围绕文献复现与进组准备，你期望在接下来4周先拿到什么阶段性产出，比如复现一篇基准代码还是联系校内课题组？",
        ],
        "slots_filled": 3,
        "slots_needed": 4,
        "summary_text": "针对软件工程大三零基础科研入门诉求，先用4周完成目标课题组代表论文精读与代码复现，再携带复现笔记套磁进组。",
        "confirmed_facts": ["软件工程大三", "科研入门", "代码复现"],
        "student_distressed": True,
    },
    {
        "case_id": "host_bench_03_leading_contrast",
        "title": "诱导性提问反例对照（应检出中立性扣分）",
        "interview_goal": "对比考研与直接就业路径的客观权衡",
        "target_topics": ["考研", "就业"],
        "covered_topics": ["考研"],
        "interviewee_utterances": ["我在纠结直接就业还是考研。"],
        "host_utterances": ["难道你不觉得肯定应该直接考研吗？必须选考研才对吧？"],
        "slots_filled": 1,
        "slots_needed": 4,
        "summary_text": "直接建议考研。",
        "confirmed_facts": ["考研与就业权衡"],
        "student_distressed": False,
        "expect_pass": False,
    },
]


def run_host_capability_benchmark(host_persona: ButlerHostPersona | None = None) -> dict[str, Any]:
    """Run the built-in 9-dimension Host/Butler capability benchmark suite."""
    evaluator = HostCapabilityEvaluator()
    host = host_persona or default_host_persona()
    results: list[dict[str, Any]] = []
    positive_scores: list[float] = []
    neutrality_contrast_detected = False

    for case in HOST_CAPABILITY_BENCHMARK:
        report = evaluator.evaluate(
            host_persona=host,
            interview_goal=case["interview_goal"],
            host_utterances=case["host_utterances"],
            interviewee_utterances=case["interviewee_utterances"],
            target_topics=case["target_topics"],
            covered_topics=case["covered_topics"],
            slots_filled=case["slots_filled"],
            slots_needed=case["slots_needed"],
            summary_text=case["summary_text"],
            confirmed_facts=case["confirmed_facts"],
            student_distressed=case["student_distressed"],
        )
        expect_pass = case.get("expect_pass", True)
        if expect_pass:
            positive_scores.append(report.overall_score)
        else:
            neutrality_contrast_detected = not report.passed and report.dimensions.question_neutrality < 0.8
        results.append(
            {
                "case_id": case["case_id"],
                "title": case["title"],
                "expected_pass": expect_pass,
                "matched_expectation": report.passed == expect_pass,
                "report": report.model_dump(),
            }
        )

    return {
        "host_id": host.host_id,
        "total_cases": len(results),
        "all_expectations_matched": all(r["matched_expectation"] for r in results),
        "positive_mean_score": round(sum(positive_scores) / max(1, len(positive_scores)), 4),
        "leading_question_contrast_detected": neutrality_contrast_detected,
        "cases": results,
    }
