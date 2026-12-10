"""Local evidence and scope checks with explicit per-segment verdicts."""
import re
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field

from .claim_evidence import check_citation_faithfulness
from .protocols import ReplySegment

HARD = re.compile(r"(?<!\d)(?:408|306|396|20\d{2})(?!\d)|国家线|复试线|招生名额|报名日期|双一流|985|211|录取概率|保证")
CONFLICT = re.compile(r"五本院校|西方综合教育|南京大学[（(]南京理工大学")
INLINE_CITATION = re.compile(r"\[([A-Za-z0-9_.-]+|官方(?:资料|来源|公告)?|来源|证据(?:ID)?)\]")
SLOTS = {"院校层次": "school_tier", "年级": "grade", "专业": "major", "升学路径": "target_paths"}

# 阻断性缺陷参与置信门控；advisory 只表示"未被证据覆盖"，不阻止快速返回。
BLOCKING_FLAGS = frozenset({
    "mentor_scope", "profile_mismatch", "citation_unsupported",
    "hard_claim_unsupported", "fact_conflict", "citation_contradiction",
})
FLAG_NOTES = {
    "mentor_scope": "导师专长不覆盖该片段",
    "profile_mismatch": "画像条件与已确认资料不一致",
    "citation_unsupported": "引用未直接支持该片段",
    "citation_contradiction": "引用与片段否定/状态/主体/年份相矛盾",
    "hard_claim_unsupported": "缺少适用年份、院校或科目的一手依据",
    "fact_conflict": "识别到事实冲突",
    "advisory_unverified": "建议或推断仍需确认",
}


class DraftSegment(BaseModel):
    model_config = ConfigDict(extra="forbid")
    text: str = Field(min_length=1, max_length=800)
    topic: Literal[
        "positioning",
        "recommendation",
        "pathway",
        "preparation",
        "advisor",
        "course_selection",
        "research_onboarding",
        "practice_planning",
    ]
    evidence_refs: list[str] = Field(default_factory=list, max_length=8)
    profile_claims: dict[Literal["院校层次", "年级", "专业", "升学路径"], str] = Field(default_factory=dict)


def _norm(text):
    return re.sub(r"[\s，。；：、！？!?;,.:（）()\[\]“”\"'《》<>]", "", text)


def _bigrams(text):
    norm = _norm(text)
    return {norm[i:i + 2] for i in range(len(norm) - 1)}


def _anchors(text):
    return set(HARD.findall(text))


def _supports(text, source, min_overlap):
    """硬锚点必须全部出现在同一份依据中，且字面重合达到阈值，才认定有依据支撑。"""
    left, right = _norm(text), _norm(source)
    if not left or not right:
        return False
    if left in right:
        return True
    # 片段只是官方原文的一小段，可直接视为被支撑；反之只允许少量扩写。
    if right in left and len(left) <= len(right) * 1.4:
        return True
    if not _anchors(left) <= _anchors(right):
        return False
    left_bigrams, right_bigrams = _bigrams(left), _bigrams(right)
    if not left_bigrams or not right_bigrams:
        return False
    return len(left_bigrams & right_bigrams) / len(left_bigrams) >= min_overlap


def _citation_check(text, source, min_overlap):
    """字面重合通过后仍需通过否定/状态/主体/年份守卫，否则视为矛盾引用。"""
    if not _supports(text, source, min_overlap):
        return False, None
    verdict = check_citation_faithfulness(text, source)
    return verdict.supported, verdict.reason


def check_segment(draft, mentor, profile, current_id, evidence, facts, confidence):
    flags = []
    refs = [current_id]
    if not mentor.accepts(draft.topic):
        flags.append("mentor_scope")
    for slot, value in draft.profile_claims.items():
        current = getattr(profile, SLOTS[slot])
        if current is None or (value not in current if isinstance(current, list) else value != current):
            flags.append("profile_mismatch")
            break
    claim = INLINE_CITATION.sub("", draft.text)
    inline_refs = INLINE_CITATION.findall(draft.text)
    grounded = False
    for ref in dict.fromkeys([*draft.evidence_refs, *inline_refs]):
        if ref in facts:
            supported, contradiction = _citation_check(claim, facts[ref]["text"], 0.45)
        elif ref in evidence:
            supported, contradiction = _citation_check(claim, evidence[ref].mentor_response, 0.5)
        else:
            supported, contradiction = False, None
        if supported:
            grounded = True
            refs.append(ref)
            continue
        if contradiction:
            flags.append("citation_contradiction")
        if ref != current_id:
            flags.append("citation_unsupported")
    # Facts/证据可以证明其射程内的陈述，但不能证明由它外推的结论。
    if HARD.search(claim) and not grounded:
        flags.append("hard_claim_unsupported")
    if CONFLICT.search(claim):
        flags.append("fact_conflict")
    if not grounded:
        flags.append("advisory_unverified")
    flags = list(dict.fromkeys(flags))
    reasons = [FLAG_NOTES[flag] for flag in flags if flag in BLOCKING_FLAGS or not grounded]
    supported_refs = set(refs) - {current_id}
    text = INLINE_CITATION.sub(lambda m: m[0] if m[1] in supported_refs else "", draft.text).strip()
    return ReplySegment(text=text or "当前缺少可核验的答复内容。", verdict="unverified" if reasons else "verified",
                        confidence=confidence, evidence_refs=refs,
                        verify_note="；".join(reasons) if reasons else None, verify_flags=flags)
