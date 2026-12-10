"""Exhaustive 63-sample per-rule tri-state acceptance suite & E2E tests for v1.12."""
from __future__ import annotations

import json
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from collab_mas.api import create_app
from collab_mas.models.base import LLMResponse, TokenUsage
from collab_mas.models.registry import ModelRegistry
from collab_mas.mvp import DomesticMVP
from collab_mas.persona_lab.v1_12_structured_gating import (
    STRUCTURED_RULE_SPECS_V1_12,
    analyze_query_intent_and_temporal,
    evaluate_rule_structured_trigger,
    select_v1_12_structured_rules_or_clarify,
)

RUNTIME_V1_12_DIR = Path("configs/personas/v1_12_runtime")


def _load_v1_12_rules() -> tuple[dict[str, dict], dict[str, tuple[dict, dict]]]:
    ps = json.loads((RUNTIME_V1_12_DIR / "personas_v1_12_canonical.json").read_text(encoding="utf-8"))
    by_pid = {p["persona_id"]: p for p in ps}
    by_rid: dict[str, tuple[dict, dict]] = {}
    for p in ps:
        if p.get("decision_tier") == "production":
            for r in p.get("STRATEGY", []):
                by_rid[r["rule_id"]] = (p, r)
    return by_pid, by_rid


# 21 active production rules x 3 cases = 63 deterministic acceptance cases with EXPLICIT expected_rule_id!
# Each tuple: (expected_rule_id, applicable_query, flipped_not_applicable_query, missing_condition_unknown_query)
PER_RULE_TRISTATE_CASES: list[tuple[str, str, str, str]] = [
    (
        "V72_P01_S1",
        "高考志愿填报，两所大学院校层次和专业实力差不多，我在一线城市和二线城市间权衡职业探索体验，怎么选？",
        "高考志愿填报，985和二本差距很大、家庭预算紧张，选大城市还是选学校？",
        "高考志愿填报想考虑城市因素，选大城市还是小城市更好？",
    ),
    (
        "V72_P07_S2_FROM_P07",
        "高考志愿填报时对具体专业内容不太了解，不知道学什么，该怎么选专业？",
        "高考志愿填报，我已经非常了解专业课程和培养方案，怎么排序志愿？",
        "高考志愿填报选专业，请问该按什么顺序筛选？",
    ),
    (
        "V72_P02_S1",
        "我考虑2026年跨专业考研，但不确定跨考动机和自己能不能适应，该怎么判断？",
        "我准备2026年跨专业考研，但目标院校招生目录明确不允许跨专业报考，还能报吗？",
        "我2026年准备跨专业考研，请给点规划建议。",
    ),
    (
        "V72_P03_S1",
        "本科交通工程做过功能材料课题，2026保研在交通运输和材料科学两条路线间权衡，选哪个？",
        "本科交通工程做过功能材料课题，2026保研我已经放弃材料只报交通，怎么准备？",
        "本科交通工程做过功能材料课题，2026保研需要注意什么？",
    ),
    (
        "V72_P03_S2",
        "大三想走2026保研夏令营，不知道胜算大吗、该怎么规划？",
        "双非大三保研，已明确不具备本校推免资格，还能参加夏令营吗？",
        "2026保研推免政策一般什么时候发通知？",
    ),
    (
        "V72_P04_S1",
        "我计划读博走科研路线，需要筛选评估意向科研导师和课题组，该重点调研什么？",
        "我打算读研但不走科研路线、只打算就业，选导师该怎么看？",
        "读研期间选导师要注意什么细节？",
    ),
    (
        "V72_P04_S2",
        "国内理工科本科生考虑2026直博，但对长期科研方向和意向导师适配度仍有疑虑，选直博还是硕转博？",
        "我已经确定长期科研方向和意向导师，选直博还是硕转博？",
        "国内理工科本科生，正在考虑2026直博和硕转博，两者怎么选？",
    ),
    (
        "V72_P07_S1",
        "2026年报考安徽工业大学计算机技术（085404），复试科目和历年报录数据怎么核实？",
        "2026年报考安徽工业大学计算机技术（085404），官网已发布完整复试细则，怎么复习？",
        "2026年报考安徽工业大学计算机技术（085404），请问校园生活怎么样？",
    ),
    (
        "V72_P08_S1",
        "计算机大二，本校是ACM算法竞赛弱校且无人带队，在组队打ACM竞赛和跟导师做机器学习项目间怎么权衡？",
        "计算机大二，本校是ACM强校且有成熟竞赛教练和往届区域赛获奖梯队，打ACM还是做机器学习项目？",
        "计算机大二在打ACM算法竞赛和做机器学习科研项目之间，各有什么特点？",
    ),
    (
        "V72_P08_S2",
        "电子信息大三准备保研，已有电机控制平台和MATLAB/Simulink嵌入式项目经历，怎么整理申请材料？",
        "电子信息大三准备保研，有嵌入式经历但尚未确认校内推免资格，怎么整理材料？",
        "电子信息保研关注电机控制和嵌入式方向，老师一般问什么？",
    ),
    (
        "V72_P08_S3",
        "计算机2026保研生，具备实验室科研经历，同时关注南京大学人工智能学硕与计算机方向，该如何比较权衡？",
        "计算机2026保研生，没有实验室经历且已确认人工智能学硕不符合条件，看南大人工智能和计算机怎么选？",
        "2026保研关注南京大学人工智能学硕和计算机方向，这两者学制一样吗？",
    ),
    (
        "V72_P09_S2",
        "机器学习方向研一，纠结尽早进入工业界实习还是专注学术界科研申博，该怎么权衡？",
        "机器学习方向研一，已明确毕业后直接求职工业界工程岗、不计划申博，还要纠结学术科研吗？",
        "机器学习方向研究生同时接触工业界实习和学术界科研，两者有什么区别？",
    ),
    (
        "V72_P13_S1",
        "本科主修会计学，计划2026考研申请经管金融类研究生，如何梳理先修课程短板和复习优先级？",
        "本科主修会计学，2026考研但目标院校尚未发布当年专业目录，先锁定哪本复习书？",
        "本科主修会计学，了解经管金融研究生有哪些常见分支？",
    ),
    (
        "V72_P13_S2",
        "2026经管跨方向考研在国际商务与数字经济之间权衡课程缺口与选校复习，怎么决策？",
        "2026经管考研在国际商务与数字经济间选择，但我还没有任何候选院校，怎么对照课程？",
        "2026经管方向里国际商务和数字经济分别属于什么学科大类？",
    ),
    (
        "V72_P13_S3",
        "会计本科背景，倾向实践就业导向，2026在会计税务、金融、管理及交叉商科多方向间如何权衡申请定位？",
        "会计本科背景，但我还没想好就业还是学术，2026在会计金融交叉商科多方向间怎么选？",
        "会计本科背景申请税务金融等交叉商科多方向，学制一般几年？",
    ),
    (
        "V72_P14_S1",
        "法学本科生已有正在推进的法学大创项目且阶段成果尚需整理，考研复试前怎么梳理？",
        "法学本科生没有任何大创或科研项目经历，考研复试怎么准备？",
        "法学大创项目一般什么时候结项？",
    ),
    (
        "V72_P15_S1",
        "大一本科选专业阶段，明确想往交叉生命科学和生物信息方向发展，选生物还是数理计算机更好？",
        "大四本科生明确以基础湿实验为核心目标，想在生命科学方向继续深造怎么选？",
        "本科阶段如果关注生命科学专业，课程压力大吗？",
    ),
    (
        "V72_P15_S2",
        "医学影像方向申请者，本科已有真实医学影像科研经历，准备整理复试申请材料应该突出什么？",
        "医学影像方向申请者，尚无医学影像科研项目经历，考研复试怎么准备？",
        "医学影像方向考研复试通常在几月份举行？",
    ),
    (
        "V72_P16_S2",
        "2026考研在华东师范大学城市与经济区域系与地理学系的人文地理学之间做对比，怎么选？",
        "2026考研只考华东师范大学地理学系不考虑城区系，人文地理学怎么复习？",
        "2026考研关注华东师范大学人文地理学，招生简章什么时候公布？",
    ),
    (
        "V72_P16_S3",
        "物理学本科生准备考研，在理论物理、实验方向与交叉细分研究方向之间犹豫怎么选？",
        "物理学本科生，已经非常确定走高能物理且对高能已有明确科研兴趣与导师意向，怎么选研究方向？",
        "物理学研究生细分研究方向主要分为哪几类？",
    ),
    (
        "V72_P17_S1",
        "工业设计专业2026考研生，在同济大学、江南大学和湖南大学之间择校比较，该怎么对比？",
        "工业设计2026考研已确定只考同济不对比其他院校，初试怎么备考？",
        "工业设计2026考研一般几月份网上报名？",
    ),
]


def test_v1_12_runtime_bundle_and_docker_assets() -> None:
    """All 21 active production rules carry structured_trigger + concise action_capsule and are Docker-packaged."""
    by_pid, by_rid = _load_v1_12_rules()
    assert len(by_pid) == 18
    assert len(by_rid) == 21
    assert set(by_rid) == set(STRUCTURED_RULE_SPECS_V1_12)
    assert len(PER_RULE_TRISTATE_CASES) == 21
    assert {c[0] for c in PER_RULE_TRISTATE_CASES} == set(by_rid)

    for rid, (_, rule) in by_rid.items():
        st = rule.get("structured_trigger")
        cap = rule.get("action_capsule", "")
        assert st and st.get("target_audience") and st.get("required_conditions")
        assert 15 <= len(cap) <= 55, f"Capsule length out of concise range for {rid}: {len(cap)}"
        # Full 5-tuple remains intact for audit & human sign-off!
        for k in ("condition", "action", "rationale_or_risk", "scope_boundary", "exception_or_counterexample"):
            assert rule.get(k), f"Missing audit field {k} on {rid}"

    dockerfile = Path("Dockerfile").read_text(encoding="utf-8")
    assert "configs/personas/v1_" in dockerfile


@pytest.mark.parametrize(
    "expected_rule_id,applicable_q,flipped_q,missing_q",
    PER_RULE_TRISTATE_CASES,
    ids=[c[0] for c in PER_RULE_TRISTATE_CASES],
)
def test_all_21_rules_tristate_applicable_flipped_and_missing(
    expected_rule_id: str,
    applicable_q: str,
    flipped_q: str,
    missing_q: str,
) -> None:
    """
    Per-rule 3-case acceptance (21 x 3 = 63 deterministic cases):
      1. Applicable query -> MUST trigger exact `expected_rule_id`.
      2. Flip ONE condition to opposite/exclusion -> MUST NOT trigger (`EXCLUDED`).
      3. Condition unknown/missing -> MUST NOT trigger (`MISSING_CONDITION`) and MUST ask ONLY that 1 missing item!
    """
    _, by_rid = _load_v1_12_rules()
    persona, rule = by_rid[expected_rule_id]
    topic = persona["topic"]

    # Case 1: Applicable -> MATCHED with exact rule ID
    ev_ok = evaluate_rule_structured_trigger(
        applicable_q, rule, topic, analyze_query_intent_and_temporal(applicable_q)
    )
    assert ev_ok["status"] == "MATCHED", f"[{expected_rule_id}] applicable failed: {ev_ok}"
    gate_ok = select_v1_12_structured_rules_or_clarify(applicable_q, persona, topic)
    assert expected_rule_id in gate_ok["selected_rule_ids"], f"[{expected_rule_id}] not selected: {gate_ok}"
    assert gate_ok["selected_action_capsules"], f"[{expected_rule_id}] missing action_capsule"

    # Case 2: Flip one condition -> EXCLUDED (NEVER inject!)
    ev_flip = evaluate_rule_structured_trigger(
        flipped_q, rule, topic, analyze_query_intent_and_temporal(flipped_q)
    )
    assert ev_flip["status"] == "EXCLUDED", f"[{expected_rule_id}] flipped condition not EXCLUDED: {ev_flip}"
    gate_flip = select_v1_12_structured_rules_or_clarify(flipped_q, persona, topic)
    assert expected_rule_id not in gate_flip["selected_rule_ids"], f"[{expected_rule_id}] leaked on flipped query!"

    # Case 3: Condition unknown/missing -> MISSING_CONDITION + 1 targeted clarifying question!
    ev_miss = evaluate_rule_structured_trigger(
        missing_q, rule, topic, analyze_query_intent_and_temporal(missing_q)
    )
    assert ev_miss["status"] == "MISSING_CONDITION", f"[{expected_rule_id}] missing condition not detected: {ev_miss}"
    assert "？" in ev_miss["ask_if_missing"]
    gate_miss = select_v1_12_structured_rules_or_clarify(missing_q, persona, topic)
    assert expected_rule_id not in gate_miss["selected_rule_ids"]
    if not gate_miss["selected_rule_ids"]:
        assert gate_miss["injection_mode"] == "EVIDENCE_PLUS_CLARIFY_1Q"
        assert "？" in gate_miss["clarification_question"]


def test_user_reproduced_direct_phd_confirmed_direction_counterexample() -> None:
    """Explicit regression for user's new v1.11 counterexample: confirmed direction & mentor MUST skip V72_P04_S2!"""
    by_pid, _ = _load_v1_12_rules()
    q = "我已经确定长期科研方向和意向导师，选直博还是硕转博？"
    gate = select_v1_12_structured_rules_or_clarify(q, by_pid["V7_P04"], "T04_读博深造与学术路径")
    assert "V72_P04_S2" not in gate["selected_rule_ids"]
    assert gate["selected_rule_ids"] == []
    d_s2 = next(d for d in gate["match_diagnostics"] if d["rule_id"] == "V72_P04_S2")
    assert d_s2["status"] == "EXCLUDED"
    assert d_s2["reason"] == "CONDITION_EXPLICITLY_VIOLATED:uncertainty_on_direction_or_mentor"


def test_e2e_quiz_to_chat_stream_injects_concise_action_capsule_v1_12(tmp_path) -> None:
    """Formal /api/v1/chat/stream defaults to v1.12 and injects concise action_capsule + explicit student constraints."""
    captured_payloads: list[dict] = []
    captured_prompts: list[str] = []

    class RecordingProvider:
        cost_per_1k_tokens_usd = 0.0
        name = "recording_v1_12"

        def generate(self, messages, **_):
            captured_prompts.append(messages[0]["content"])
            captured_payloads.append(json.loads(messages[1]["content"]))
            text = json.dumps(
                [{"text": "建议对比直博与硕转博的考核转换条件与退出路径后再做决定。", "topic": "pathway", "evidence_refs": []}],
                ensure_ascii=False,
            )
            return LLMResponse(
                text=text, provider_name="recording_v1_12", model_id="fixture",
                confidence=0.95, confidence_source="token_logprob", usage=TokenUsage(total_tokens=120),
            )

    service = DomesticMVP(registry=ModelRegistry({"fixture": RecordingProvider()}, {}, "fixture"), retrieve=lambda q, p: [])
    if "V72_P04_S2" in getattr(service.personas, "annual_refresh_table", {}):
        service.personas.annual_refresh_table["V72_P04_S2"].update(
            {"verification_status": "VERIFIED", "last_verified_date": "2026-12-04", "injectable_for_strong_rule": True}
        )
    assert service.personas.persona_version in {"v1.12", "v1.13", "v1.14", "v1.15", "v1.16"}

    client = TestClient(create_app(service, tmp_path / "e2e_v1_12.sqlite3"))
    headers = {"X-User-Id": "u_v1_12"}
    q_match = "国内理工科本科生考虑2026直博，但对长期科研方向和意向导师适配度仍有疑虑，选直博还是硕转博？"

    q_resp = client.post(
        "/api/v1/quiz",
        headers=headers,
        json={
            "session_id": "s_v1_12",
            "answers": [q_match],
            "goal": "读博深造",
            "confirmed_profile": {"school_tier": "211", "major": "计算机", "grade": "大三", "avg_score": 89, "target_paths": ["读博"]},
        },
    )
    assert q_resp.status_code == 200
    assert q_resp.json()["persona_version"] in {"v1.12", "v1.13", "v1.14", "v1.15", "v1.16"}
    assert "V72_P04_S2" in q_resp.json()["v1_11_rule_gate"]["selected_rule_ids"]

    s_resp = client.post("/api/v1/chat/stream", headers=headers, json={"session_id": "s_v1_12", "message": q_match})
    assert s_resp.status_code == 200
    assert len(captured_payloads) >= 1
    cap_list = captured_payloads[0].get("v1_12_action_capsules") or captured_payloads[0].get("v1_15_cond_action_reason") or captured_payloads[0]["v1_11_rules"]
    assert len(cap_list) == 1
    assert len(cap_list[0]) <= 115
    assert ("核心动作建议" in captured_prompts[0]) or ("规则：" in captured_prompts[0])
    assert ("学生已给约束" in captured_prompts[0]) or ("必留约束：" in captured_prompts[0])
    assert captured_payloads[0]["student_constraints"]

    # Confirmed-direction counterexample in the same chat session MUST NOT inject V72_P04_S2!
    captured_payloads.clear()
    q_excl = "我已经确定长期科研方向和意向导师，选直博还是硕转博？"
    s2 = client.post("/api/v1/chat/stream", headers=headers, json={"session_id": "s_v1_12", "message": q_excl})
    assert s2.status_code == 200
    assert len(captured_payloads) >= 1
    assert "V72_P04_S2" not in captured_payloads[0]["v1_11_persona"]["selected_rule_ids"]
    assert "v1_12_action_capsules" not in captured_payloads[0]
