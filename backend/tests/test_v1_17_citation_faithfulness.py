from types import SimpleNamespace

import pytest

from collab_mas.collaboration.claim_evidence import check_citation_faithfulness
from collab_mas.collaboration.response_verifier import DraftSegment, check_segment
from collab_mas.mvp import DomesticMVP
from collab_mas.substrate.world_model import StudentProfileState


def fake_retrieve(query, persona):
    return []


def _mentor():
    return DomesticMVP(registry=object(), retrieve=fake_retrieve).personas.mentors["CompetencyCoachingAgent"]


def _verify(text, source, ref="KB_TEST", current="UTT_test"):
    facts = {ref: {"id": ref, "text": source, "year": None, "url": ""}}
    return check_segment(
        DraftSegment(text=text, topic="preparation", evidence_refs=[ref]),
        _mentor(), StudentProfileState(), current, {}, facts, .9,
    )


@pytest.mark.parametrize("claim, source, category", [
    ("该专业的考生必须提交本科成绩单。", "该专业的考生无需提交本科成绩单。", "negation"),
    ("2027 年复试线已经公布。", "2027 年复试线尚未公布。", "state_tense"),
    ("明川学院要求考生提交本科成绩单。", "明川大学要求考生提交本科成绩单。", "entity"),
    ("2026 年该专业要求提交本科成绩单。", "2027 年该专业要求提交本科成绩单。", "year"),
])
def test_guard_flags_four_contradiction_families(claim, source, category):
    verdict = check_citation_faithfulness(claim, source)
    assert not verdict.supported
    assert verdict.category == category
    assert verdict.reason


@pytest.mark.parametrize("claim, source", [
    ("该专业的考生不用提交本科成绩单。", "该专业的考生无需提交本科成绩单。"),
    ("考生须提交本科成绩单。", "考生须提交本科成绩单，未按时提交视为放弃。"),
    ("并非无需提交本科成绩单。", "必须提交本科成绩单。"),
])
def test_guard_accepts_paraphrase_and_double_negation(claim, source):
    assert check_citation_faithfulness(claim, source).supported


def test_check_segment_blocks_contradictory_fact_reference():
    segment = _verify("该专业的考生必须提交本科成绩单。", "该专业的考生无需提交本科成绩单。")
    assert segment.verdict == "unverified"
    assert "citation_contradiction" in segment.verify_flags
    assert segment.evidence_refs == ["UTT_test"]
    assert "否定" in segment.verify_note


def test_check_segment_keeps_supported_paraphrase():
    segment = _verify("该专业的考生不用提交本科成绩单。", "该专业的考生无需提交本科成绩单。")
    assert segment.verdict == "verified"
    assert "KB_TEST" in segment.evidence_refs


def test_evidence_path_is_also_guarded():
    evidence = {"EV_1": SimpleNamespace(mentor_response="2027 年复试线尚未公布。")}
    segment = check_segment(
        DraftSegment(text="2027 年复试线已经公布。", topic="preparation", evidence_refs=["EV_1"]),
        _mentor(), StudentProfileState(), "UTT_evidence", evidence, {}, .9,
    )
    assert segment.verdict == "unverified"
    assert "citation_contradiction" in segment.verify_flags
    assert segment.evidence_refs == ["UTT_evidence"]
