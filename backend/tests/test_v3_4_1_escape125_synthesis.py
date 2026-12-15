"""v3.4.1 regression suite: rigorous synthesis of escape125 (7f26c69) + local v3.4.0.

Verifies every keep / refine / discard decision:
1. Negated switch polarity guard ("不想改考清华大学", "不打算换成浙江大学", "别换成南京大学")
   while preserving valid explicit reversal ("后来改考浙江大学了").
2. School-qualified degree negation preserving positively affirmed degrees across clauses
   ("不想考南京大学的学硕，想考东南大学的学硕") + short-alias school support ("南大的学硕").
3. Prefixed advisor extraction ("清华大学张伟导师") with ZERO false positives on modifiers,
   determiners, admin roles, or academic subjects ("哪些", "知名", "心仪", "招生", "青年", "数学").
4. Lifecycle growth: keep bounded duration expiry + once_only on academic states
   (ACA_RESEARCH_JOIN, ACA_KAOYAN_RETRY) while discarding EVT_UNEMPLOYMENT auto-expiry
   that caused a permanent zombie-unemployment deadlock for age > 35 personas.
5. Roundtable roster duplicate ID rejection without dead duplicate code.
"""
from __future__ import annotations

import pytest

from collab_mas.collaboration.query_decomposer import (
    decompose_compound_query,
    extract_advisors,
)
from collab_mas.persona_lab.lifecycle import (
    ACADEMIC_STAGE_EVENTS,
    GENERIC_LIFECYCLE_EVENTS,
    simulate_persona_growth,
)
from collab_mas.persona_lab.roundtable_modes import create_roundtable_roster
from collab_mas.persona_lab.schema import Persona


def test_v3_4_1_negated_switch_and_reversal_polarity() -> None:
    """Negating a switch verb must stay negated; positive switch/reversal still un-excludes."""
    negated_cases = [
        ("我不想改考清华大学", "清华大学"),
        ("决定不打算换成浙江大学了", "浙江大学"),
        ("我不再转考清华大学", "清华大学"),
        ("别换成南京大学", "南京大学"),
        ("改考后又不考清华大学了", "清华大学"),
        ("本来想改考南京大学，现在不考南京大学了", "南京大学"),
    ]
    for query, school in negated_cases:
        plan = decompose_compound_query(query)
        assert school not in plan.active_target_schools, f"Leak in active for: {query}"
        assert school in plan.negated_schools, f"Missing negation for: {query}"

    # Valid explicit reversal still clears prior exclusion (escape125 7f26c69 preserved)
    rev = decompose_compound_query("后来改考浙江大学了", prev_excluded_schools=["浙江大学"])
    assert rev.active_target_schools == ["浙江大学"]
    assert rev.negated_schools == []

    # Contrast double-negation reversal still affirms positive target
    double_neg = decompose_compound_query("虽然不想考但还是决定考南大")
    assert double_neg.active_target_schools == ["南京大学"]
    assert double_neg.negated_schools == []

    # Unpunctuated explicit switch retires prior school and targets new school
    sw = decompose_compound_query("原本想考南大改考清华")
    assert sw.active_target_schools == ["清华大学"]
    assert sw.negated_schools == ["南京大学"]


def test_v3_4_1_school_qualified_degree_negation_preserves_positive_degree() -> None:
    """School-qualified degree negation must not wipe out a positively requested same degree."""
    # Case 1: Different degree in target clause -> negated degree excluded
    p1 = decompose_compound_query("我不想考南京大学的学硕，想考东南大学的专硕")
    assert p1.degree_types == ["专硕"]
    assert p1.negated_degrees == ["学硕"]
    assert p1.active_target_schools == ["东南大学"]

    # Case 2: Same degree positively requested for another school -> must preserve 学硕!
    p2 = decompose_compound_query("我不想考南京大学的学硕，想考东南大学的学硕")
    assert p2.degree_types == ["学硕"]
    assert p2.negated_degrees == []
    assert p2.active_target_schools == ["东南大学"]
    assert p2.negated_schools == ["南京大学"]

    # Case 3: Short school alias ("南大的学硕") -> also recognized cleanly
    p3 = decompose_compound_query("我不想考南大的学硕，想考东南的专硕")
    assert p3.degree_types == ["专硕"]
    assert p3.negated_degrees == ["学硕"]
    assert p3.active_target_schools == ["东南大学"]

    # Case 4: Full university + college prefix
    p4 = decompose_compound_query("我不想考南京大学计算机学院的学硕，想考东南大学专硕")
    assert p4.degree_types == ["专硕"]
    assert p4.negated_degrees == ["学硕"]


def test_v3_4_1_prefixed_advisor_zero_false_positives() -> None:
    """Prefixed advisor extraction captures real names with 0 false positives on common modifiers."""
    assert extract_advisors("想报考清华大学张伟导师的课题组") == ["张伟"]
    assert extract_advisors("想报考清华大学计算机学院的张伟导师") == ["张伟"]
    assert extract_advisors("我想拜入东北大学张一川导师的门下") == ["张一川"]

    false_positive_queries = [
        "想了解一下南京大学的哪些导师比较温和",
        "请问清华大学知名教授有哪些",
        "想联系清华大学的心仪导师",
        "清华大学招生老师怎么联系",
        "北京大学青年教授好套磁吗",
        "清华大学数学老师怎么样",
        "复旦大学特聘教授招硕士吗",
        "浙江大学教务老师什么时候上班",
        "上海交通大学很多导师都做大模型吗",
        "清华大学退休教授还带学生吗",
    ]
    for q in false_positive_queries:
        assert extract_advisors(q) == [], f"False-positive advisor extracted for: {q}"


def test_v3_4_1_unemployment_no_zombie_state_and_bounded_academic_expiry() -> None:
    """Unemployment must not auto-expire into a zombie deadlock; bounded academic states still expire."""
    unemp_spec = next(e for e in GENERIC_LIFECYCLE_EVENTS if e.event_id == "EVT_UNEMPLOYMENT")
    assert unemp_spec.ends_after_duration is False

    bounded_academic = {
        e.event_id for e in ACADEMIC_STAGE_EVENTS if e.ends_after_duration and e.once_only
    }
    assert {"ACA_RESEARCH_JOIN", "ACA_KAOYAN_RETRY"}.issubset(bounded_academic)

    worker = Persona(
        persona_id="W_36",
        cluster_id=0,
        seed=1,
        role="student",
        synthetic_name="老王",
        cluster_name="职场簇",
        schema_fields=["Occupation"],
        fields={"Occupation": "全职工程师"},
        fixed_layer={"age": "36岁", "Occupation": "全职工程师"},
    )
    unemp_count = 0
    for seed in range(300):
        snaps = simulate_persona_growth(
            worker, start_year=2026, years=10, library_mode="generic_lifecycle", seed=seed
        )
        if any(any(ev.event_id == "EVT_UNEMPLOYMENT" for ev in s.events_occurred) for s in snaps):
            unemp_count += 1
        for snap in snaps:
            occ = snap.life_state.objective_fields.get("Occupation")
            states = snap.life_state.active_states
            # If still marked unemployed, STATE_UNEMPLOYED must remain active so EVT_REEMPLOY can fire!
            if occ == "待业求职中" and "STATE_RETIRED" not in states:
                assert "STATE_UNEMPLOYED" in states, f"Zombie unemployment state at seed={seed}, year={snap.year}"
    assert unemp_count > 50


def test_v3_4_1_roundtable_roster_duplicate_rejection() -> None:
    """Duplicate student or mentor IDs are rejected cleanly by the primary validation guard."""
    students = [
        Persona(
            persona_id=f"S{i}",
            cluster_id=0,
            seed=i,
            role="student",
            synthetic_name=f"学生{i}",
            cluster_name="考研计算机簇",
            schema_fields=["stage_goal"],
            fields={"stage_goal": "考研择校"},
        )
        for i in range(2)
    ]
    mentors = [
        Persona(
            persona_id=f"T{i}",
            cluster_id=0,
            seed=i,
            role="teacher",
            synthetic_name=f"导师{i}",
            cluster_name="择校定位簇",
            schema_fields=["advising_style"],
            fields={"advising_style": "严谨直接"},
        )
        for i in range(2)
    ]
    with pytest.raises(ValueError, match="学生画像 ID 不能重复"):
        create_roundtable_roster(students, mentors, ["S0", "S0"], ["T0"])
    with pytest.raises(ValueError, match="导师画像 ID 不能重复"):
        create_roundtable_roster(students, mentors, ["S0"], ["T0", "T0"])
    roster = create_roundtable_roster(students, mentors, ["S0", "S1"], ["T0", "T1"])
    assert roster["mode"] == "bystander_multi_agent"
    assert len(roster["students"]) == 2
    assert len(roster["mentors"]) == 2
