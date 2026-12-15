"""v3.4.0 Tests:
  1. Strict Mentor Role-Boundary & Territory Specialization Engine (CAMEL + MetaGPT + Estornell NeurIPS 2024)
  2. LINE-style typing bubble (`mentor_typing_start`) & instant complete reveal (`mentor_reply_ready`)
     SSE events for BOTH local models AND external cloud models
  3. Role-boundary Self-Refine live rewrite when a mentor speaks generically or trespasses into sibling territory
"""
from __future__ import annotations

from pathlib import Path

from collab_mas.collaboration.role_boundary_engine import (
    audit_role_boundary,
    get_role_territory_contract,
    render_role_boundary_prompt,
)
from collab_mas.models import LLMResponse, ModelRegistry, TokenUsage
from collab_mas.mvp import DomesticMVP
from collab_mas.mvp_personas import PersonaDirectory
from collab_mas.substrate.causal_graph import SharedCausalGraph
from collab_mas.substrate.world_model import SharedWorldModel

PERSONAS_DIR = Path(__file__).resolve().parents[1] / "configs" / "personas"


def test_role_territory_contracts_distinct_for_all_four_mentors():
    personas = PersonaDirectory(PERSONAS_DIR)
    roles = [
        personas.mentors["PathwayStrategyAgent"],
        personas.mentors["AcademicPositioningAgent"],
        personas.mentors["CompetencyCoachingAgent"],
        personas.mentors["TopicSupervisorAgent"],
    ]
    domains = set()
    for role in roles:
        contract = get_role_territory_contract(role)
        assert contract.exclusive_domain not in domains
        domains.add(contract.exclusive_domain)
        assert len(contract.must_deliver) >= 2
        assert len(contract.forbidden_zones) >= 2
        prompt = render_role_boundary_prompt(role, panel_role_names=[r.cn_name for r in roles])
        assert "唯一专属领地" in prompt
        assert "绝对越界禁区" in prompt
        assert "严禁万金油普适废话" in prompt


def test_role_boundary_audit_catches_generic_filler_trespass_and_peer_overlap():
    personas = PersonaDirectory(PERSONAS_DIR)
    pos_role = personas.mentors["AcademicPositioningAgent"]
    coach_role = personas.mentors["CompetencyCoachingAgent"]
    prog_role = personas.mentors["TopicSupervisorAgent"]

    # 1) Generic boilerplate draft -> MUST fail audit with actionable critique!
    generic_text = (
        "建议你制定合理的复习计划，根据自身兴趣和职业规划做出选择，"
        "持续关注最新招生动态和政策变化，合理安排学习时间，全面提升自己的综合实力。"
    )
    audit_generic = audit_role_boundary(generic_text, coach_role)
    assert audit_generic.passed is False
    assert len(audit_generic.generic_fillers_found) >= 3
    assert audit_generic.boundary_compliance_score < 0.60
    assert any("普适套话" in issue for issue in audit_generic.critique_issues)

    # 2) Trespassing draft: TopicSupervisorAgent giving 3-tier school recommendations instead of calendar/materials
    trespass_text = "推荐冲刺档选华五、稳妥档选中坚985、保底档选双非，三档择校梯度这样搭最合理。"
    audit_trespass = audit_role_boundary(trespass_text, prog_role)
    assert audit_trespass.passed is False
    assert len(audit_trespass.trespassed_domains) >= 1
    assert any("越界抢答" in issue for issue in audit_trespass.critique_issues)

    # 3) Sharp, focused, non-overlapping role responses -> MUST pass with high sharpness!
    pos_sharp = (
        "东北大学985软件工程大二绩点3.2直接单押华五统考风险偏高，华五推免占比普遍超六成、统考名额高度集中。"
        "建议三档梯度：冲刺档盯华五中统考名额稳定的院系，稳妥档选中坚985，保底档选保护一志愿的211强校。"
    )
    coach_sharp = (
        "想在复试拉开差距，当前最核心是把408四门课的数据结构、操作系统与计组吃透，"
        "同时坚持刷LeetCode与CCF-CSP算法机试真题，进校内实验室做出一段带开源代码与实验指标的RAG科研项目，套磁时直接对标导师近期论文切入。"
    )
    prog_sharp = (
        "严格按大学校历排期：本学期期末前守住核心课绩点并建立目标院系目录核对表；"
        "暑假整块窗口集中完成简历、成绩单、个人陈述与套磁记录表交付；大三上期末出分后做硬性止损复盘，决定保研夏令营还是全切统考。"
    )
    a_pos = audit_role_boundary(pos_sharp, pos_role, peers=[])
    a_coach = audit_role_boundary(coach_sharp, coach_role, peers=[{"speaker_name": pos_role.cn_name, "text": pos_sharp}])
    a_prog = audit_role_boundary(
        prog_sharp,
        prog_role,
        peers=[
            {"speaker_name": pos_role.cn_name, "text": pos_sharp},
            {"speaker_name": coach_role.cn_name, "text": coach_sharp},
        ],
    )
    assert a_pos.passed is True and a_pos.overall_role_sharpness >= 0.85
    assert a_coach.passed is True and a_coach.overall_role_sharpness >= 0.85
    assert a_prog.passed is True and a_prog.overall_role_sharpness >= 0.85
    assert a_coach.inter_mentor_distinctiveness >= 0.85
    assert a_prog.inter_mentor_distinctiveness >= 0.85


def test_typing_start_and_instant_reply_ready_for_non_streaming_cloud_and_local_providers():
    """Verify BOTH non-streaming (cloud API style) & streaming providers emit mentor_typing_start -> mentor_reply_ready."""

    class _CloudStyleNonStreamProvider:
        name = "deepseek_mock"
        model_id = "deepseek-flash"
        family = "deepseek"
        cost_per_1k_tokens_usd = 0.0

        def __init__(self):
            self.calls = 0

        def generate(self, messages, **kwargs):
            self.calls += 1
            # Return crisp on-territory prose
            txt = (
                "双非一本计算机大三均分84面对985高推免占比，单押顶校统考名额风险大；"
                "建议冲刺档选统考名额稳定的211强校，稳妥档选保护一志愿的行业特色公办一本，保底档留本省招生大户。"
            )
            return LLMResponse(
                text=txt,
                provider_name=self.name,
                model_id=self.model_id,
                confidence=0.86,
                confidence_source="cloud_mock",
                usage=TokenUsage(total_tokens=90),
            )

    prov = _CloudStyleNonStreamProvider()
    service = DomesticMVP(
        registry=ModelRegistry({"deepseek_mock": prov}, {}, "deepseek_mock"),
        retrieve=lambda q, p: [],
    )
    world = SharedWorldModel(session_id="s_typing_cloud")
    world.mentor_ids = ["AcademicPositioningAgent"]
    world.profile.school_tier = "双非一本"
    world.profile.major = "计算机科学与技术"
    world.profile.grade = "大三"
    world.profile.avg_score = 84.0
    world.slot_evidence.update({"school_tier": "u", "major": "u", "grade": "u", "avg_score": "u"})

    events: list[tuple[str, dict]] = []
    res = service.run_roundtable_loop(
        "双非一本大三计算机，均分84，想考2027年硕士，怎么搭建择校梯度？",
        world,
        SharedCausalGraph(),
        "UTT_TYPING_1",
        emit=lambda k, d: events.append((k, d)),
        max_rounds=1,
    )
    names = [k for k, _ in events]
    assert "mentor_typing_start" in names
    assert "mentor_reply_ready" in names
    assert "role_boundary_audit" in names
    assert names.index("mentor_typing_start") < names.index("mentor_reply_ready")
    ready_payload = next(d for k, d in events if k == "mentor_reply_ready")
    assert ready_payload["role_id"] == "AcademicPositioningAgent"
    assert "三档" in ready_payload["text"] or "冲刺档" in ready_payload["text"]
    assert res.final_reply.strip() != ""


def test_role_boundary_self_refine_rewrites_generic_draft_live():
    """When a mentor outputs generic boilerplate, Role-Boundary Self-Refine forces a live domain-specific rewrite."""

    class _GenericThenSharpProvider:
        name = "stream_boundary_mock"
        model_id = "stream_boundary_mock"
        family = "qwen2.5"
        cost_per_1k_tokens_usd = 0.0

        def __init__(self):
            self.calls = 0

        def generate(self, messages, **kwargs):
            return self.generate_stream(messages, on_token=lambda _: None, **kwargs)

        def generate_stream(self, messages, on_token, **kwargs):
            self.calls += 1
            if self.calls == 1:
                text = "建议你制定合理的复习计划，根据自身兴趣和职业规划选择，持续关注最新动态和政策变化，全面提升综合实力。"
            else:
                text = (
                    "复试与科研层面，你必须先把408数据结构、操作系统和计组真题做透，"
                    "同步每天刷LeetCode与CCF-CSP算法机试，并在本学期进实验室产出一个带完整开源代码与消融指标的RAG项目用于套磁。"
                )
            for ch in text:
                on_token(ch)
            return LLMResponse(
                text=text,
                provider_name=self.name,
                model_id=self.model_id,
                confidence=0.84,
                confidence_source="stream_nucleus",
                usage=TokenUsage(total_tokens=95),
            )

    prov = _GenericThenSharpProvider()
    service = DomesticMVP(
        registry=ModelRegistry({"stream_boundary_mock": prov}, {}, "stream_boundary_mock"),
        retrieve=lambda q, p: [],
    )
    world = SharedWorldModel(session_id="s_boundary_refine")
    world.mentor_ids = ["CompetencyCoachingAgent"]
    world.profile.school_tier = "985"
    world.profile.major = "软件工程"
    world.profile.grade = "大二"
    world.slot_evidence.update({"school_tier": "u", "major": "u", "grade": "u"})

    events: list[tuple[str, dict]] = []
    res = service.run_roundtable_loop(
        "我东北大学软件工程大二，想冲刺计算机学硕复试和科研套磁，怎么补硬实力？",
        world,
        SharedCausalGraph(),
        "UTT_REFINE_BOUNDARY",
        emit=lambda k, d: events.append((k, d)),
        max_rounds=1,
    )
    assert prov.calls == 2
    assert any(k == "degraded" and d.get("stage") == "self_refine_critique" for k, d in events)
    assert "408" in res.final_reply and ("机试" in res.final_reply or "RAG" in res.final_reply)
    assert "制定合理的复习计划" not in res.final_reply
