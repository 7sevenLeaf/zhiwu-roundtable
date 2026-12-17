"""生成后一致性校验（创新点②：记忆校验）。

覆盖四类问题：角色忠实度、事实连贯、证据冲突与动态状态漂移；
冲突按证据强度裁决：官方事实 > 用户确认 > 长期记忆 > 模型推断。
"""
from __future__ import annotations

import re
from typing import Dict, List, Optional, Sequence, Tuple

from pydantic import BaseModel, ConfigDict, Field

from ..substrate.layered_persona import SOURCE_STRENGTH, strength_of
from .protocols import ReplySegment
from .response_verifier import CONFLICT

# 只检查学生自身条件的复述，避免把“均分85才有竞争力”这类建议误判为漂移
DRIFT_RULES: Dict[str, Tuple[re.Pattern, float]] = {
    "gpa": (re.compile(r"你(?:的)?(?:绩点|GPA)\s*[:：]?\s*(\d(?:\.\d{1,2})?)", re.I), 0.01),
    "avg_score": (re.compile(r"你(?:的)?均分\s*[:：]?\s*(\d{2,3}(?:\.\d{1,2})?)"), 0.51),
    "rank_pct": (re.compile(r"你(?:的)?排名\s*(?:前)?\s*(100(?:\.0{1,2})?|\d{1,2}(?:\.\d{1,2})?)%"), 0.51),
}
CONTINUITY_BLOCKS = {
    "profile_mismatch": "user_confirmed",
    "fact_conflict": "official_fact",
    "citation_contradiction": "official_fact",
}
CONTINUITY_WARNS = {"hard_claim_unsupported", "citation_unsupported"}
SYSTEM_COORDINATOR_SPEAKERS = frozenset({"RoundtableSupervisor", "AdminSecretary"})
_NEG_EXCLUDE_CTX_RE = re.compile(r"(?:放弃|不考|不想考|不再考|已排除|排除|改考|换掉|转向|不再考虑|不要考|避开)")
_AFFIRM_REC_CTX_RE = re.compile(r"(?:建议|推荐|优先|冲刺|报考|选择|考虑|锁死|重点看|主攻|目标(?:定在|选))")


class ConsistencyIssue(BaseModel):
    model_config = ConfigDict(extra="forbid")
    kind: str
    severity: str  # block / warn
    detail: str
    evidence_strength: float = Field(default=0.4, ge=0.0, le=1.0)
    segment_index: int = -1


class ConsistencyReport(BaseModel):
    model_config = ConfigDict(extra="forbid")
    checked_segments: int = 0
    passed: bool = True
    issues: List[ConsistencyIssue] = Field(default_factory=list)

    def summary(self) -> Dict[str, object]:
        """面向 debug_meta/快照的紧凑视图，避免逐条重复大段文本。"""
        return {"passed": self.passed, "checked_segments": self.checked_segments,
                "blocked": sum(issue.severity == "block" for issue in self.issues),
                "issues": [issue.model_dump() for issue in self.issues[:8]]}


def resolve_conflict(claims: Sequence[Tuple[str, str]]) -> Tuple[str, float]:
    """按证据强度返回冲突中的胜出声明，强度相同保留先出现者。"""
    if not claims:
        return "", 0.0
    source, text = max(claims, key=lambda item: strength_of(item[0]))
    return text, strength_of(source)


def check_turn(segments: Sequence[ReplySegment], mentors: Dict[str, "object"], topic: Optional[str],
               world) -> ConsistencyReport:
    """校验一轮回复与已确认状态、导师职责和官方事实是否一致。"""
    report = ConsistencyReport(checked_segments=len(segments))
    for index, segment in enumerate(segments):
        flags = set(segment.verify_flags)
        if segment.speaker:
            if segment.speaker in SYSTEM_COORDINATOR_SPEAKERS:
                mentor = None
            else:
                mentor = mentors.get(segment.speaker)
                if mentor is None:
                    report.issues.append(ConsistencyIssue(
                        kind="role_fidelity", severity="block", detail="发言导师不在本轮候选集合",
                        evidence_strength=SOURCE_STRENGTH["official_fact"], segment_index=index))
                elif "mentor_scope" in flags:
                    report.issues.append(ConsistencyIssue(
                        kind="role_fidelity", severity="block", detail=f"{mentor.cn_name}发言超出知识边界",
                        evidence_strength=SOURCE_STRENGTH["official_fact"], segment_index=index))
        elif "mentor_scope" in flags:
            report.issues.append(ConsistencyIssue(
                kind="role_fidelity", severity="block", detail="发言超出导师知识边界",
                evidence_strength=SOURCE_STRENGTH["official_fact"], segment_index=index))

        for flag, source in CONTINUITY_BLOCKS.items():
            if flag in flags:
                report.issues.append(ConsistencyIssue(
                    kind="fact_continuity", severity="block",
                    detail=f"回复与已确认资料冲突（{flag}）",
                    evidence_strength=strength_of(source), segment_index=index))
        for flag in flags & CONTINUITY_WARNS:
            report.issues.append(ConsistencyIssue(
                kind="fact_continuity", severity="warn", detail=f"回复依据不足（{flag}）",
                evidence_strength=strength_of("model_inference"), segment_index=index))

        if CONFLICT.search(segment.text):
            report.issues.append(ConsistencyIssue(
                kind="evidence_conflict", severity="block", detail="回复与官方事实锚点冲突",
                evidence_strength=strength_of("official_fact"), segment_index=index))

        for field, (pattern, tolerance) in DRIFT_RULES.items():
            actual = getattr(world.profile, field, None)
            if actual is None:
                continue
            for match in pattern.finditer(segment.text):
                claimed = float(match.group(1))
                if abs(claimed - float(actual)) > tolerance:
                    report.issues.append(ConsistencyIssue(
                        kind="state_drift", severity="warn",
                        detail=f"回复称{field}={claimed}，已确认值为{actual}",
                        evidence_strength=strength_of("user_confirmed"), segment_index=index))

        # Check excluded/abandoned school recommendation drift against user-confirmed world.excluded_schools
        excluded_schools = list(getattr(world, "excluded_schools", None) or [])
        if excluded_schools and segment.speaker not in SYSTEM_COORDINATOR_SPEAKERS:
            for clause in re.split(r"[。！？!?；;\n]+", segment.text):
                if not clause.strip():
                    continue
                for es in excluded_schools[:10]:
                    if es and es in clause and _AFFIRM_REC_CTX_RE.search(clause) and not _NEG_EXCLUDE_CTX_RE.search(clause):
                        report.issues.append(ConsistencyIssue(
                            kind="fact_continuity",
                            severity="block",
                            detail=f"回复推荐了学生已明确排除的院校（{es}）",
                            evidence_strength=strength_of("user_confirmed"),
                            segment_index=index,
                        ))
                        break

    report.passed = not any(issue.severity == "block" for issue in report.issues)
    return report


def enforce(segments: List[ReplySegment], report: ConsistencyReport) -> ConsistencyReport:
    """阻断性问题把已核验片段降级为待确认，并补充可追溯说明。"""
    for issue in report.issues:
        if issue.severity != "block" or not 0 <= issue.segment_index < len(segments):
            continue
        segment = segments[issue.segment_index]
        if segment.verdict == "verified":
            segment.verdict = "unverified"
        segment.verify_note = "；".join(filter(None, [segment.verify_note, f"一致性校验：{issue.detail}"]))
    return report
