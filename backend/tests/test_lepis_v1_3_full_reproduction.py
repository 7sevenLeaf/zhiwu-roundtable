"""LEPIS V4 全链路复现与 2026-12-03 组会结论专项验收测试。

覆盖三篇核心方案与组会 M1–M9 的全部关键不变量与公式：
- S1：转写清洗（保留风格去噪声）、隐私脱敏、完整问答分块、Direct/Inferred 标注；
- S2：完整 32 Component（31 活跃 + Name 排除）与学生/教师双层 Schema（必要核心 vs 60% 自适应）；
- S3：同人 + 跨人两级归并，守卫极性/时间条件/立场/社交对象防误合并（如「独自徒步」vs「与朋友徒步」、「过去」vs「现在」）；
- S4：主题归纳 + 四类审核（组件适配性、组内一致性、主题区分性、证据充分性）+ 低频高证保留 + 版本冻结；
- S5：2T 稀疏向量、零向量单独复核、Spherical K-means、数据驱动簇命名、三种覆盖率口径分离；
- S6/S7：精确共现 a_g(t,j)=#{同时支持}/n_g、权重 w=r·B(S)、最大余数配额、四步局部修复（换Code→换主题→减数量→留空，绝不强填冲突）、冻结选材目标；
- 组会 M2：性别冲突（男+女性特征）与年龄-子女/退休冲突拦截；合法权衡（性价比+安全预算、环保+暂不买电动车、过去A市→现居B市）不误判；
- S8：双向情绪状态机（学生+导师）、导师安抚控场触发 Recovery、观点演化个体化 Trade-off、跨年份/跨学业阶段成长与年度快照、快照衔接单次情绪、Fixed 不可变；
- 组会 M8/M9：模式一卡片、模式二用户档案动态匹配（不篡改群体画像）、模式三多师生圆桌 3+3 人数上限；
- S9：SV/DP.P（剔除规则约束项）/DP.R（冻结目标）/IPC（仅计可比对）/非重叠背景基线校准相似度 + 角色忠实度四维 + 模板 F 四组实验。
"""
from __future__ import annotations

import numpy as np
import pytest

from collab_mas.persona_lab import (
    ACADEMIC_STAGE_EVENTS,
    ACTIVE_31_COMPONENTS,
    COMPONENTS_32,
    STUDENT_SCHEMA_SPECS,
    TEACHER_SCHEMA_SPECS,
    CharacterEmotionState,
    ClusterStats,
    EmotionEvaluator,
    EvidenceRef,
    EvidenceType,
    InitialCode,
    InitialSessionContext,
    OpinionEvolutionEngine,
    OpinionState,
    Persona,
    PersonaClaim,
    Polarity,
    Theme,
    ThemeStatus,
    UniqueCode,
    anonymize_privacy,
    audit_and_revise_themes,
    audit_persona_conflicts,
    audit_personas_with_factscore_alce_veriscore_ragtruth,
    bootstrap_cluster_wise_stability,
    build_data_provenance_manifest,
    build_open_32_corpus,
    chunk_interview,
    claim_groundedness,
    classify_claim_veriscore,
    clean_transcript_text,
    compute_cluster_stats,
    create_roundtable_roster,
    decompose_chinese_atomic_claims,
    embedding_similarity_report,
    evaluate,
    export_v4_human_audit_pack,
    find_conflicts,
    handoff_snapshot_to_session,
    identify_sparse_persons,
    induce_themes,
    internal_consistency,
    is_compatible,
    list_curated_persona_cards,
    match_user_to_student_personas,
    merge_codes,
    profile_coverage,
    render_deescalation_guidance,
    run_incharacter_interview_eval,
    run_lepis_pipeline,
    run_template_f_suite,
    sample_persona,
    schema_validity,
    simulate_persona_growth,
    simulate_roundtable_session,
    status_matrix,
    verify_evidence_chain,
)


def _ic(
    cid: str,
    pid: str,
    comp: str,
    name: str,
    *,
    quote: str = "原始原话",
    polarity: Polarity = Polarity.SUPPORT,
    time_scope: str = "present",
    stance: str = "neutral",
    target_object: str = "",
    ev_type: EvidenceType = EvidenceType.DIRECT,
) -> InitialCode:
    return InitialCode(
        code_id=cid,
        component=comp,
        person_id=pid,
        name=name,
        description=name,
        polarity=polarity,
        time_scope=time_scope,
        stance=stance,
        target_object=target_object,
        evidence=EvidenceRef(
            person_id=pid,
            quote=quote,
            quote_id=f"Q_{cid}",
            interview_id=f"INT_{pid}",
            chunk_id="CH_0",
            turn_id=1,
            evidence_type=ev_type,
        ),
    )


def test_s1_cleaning_anonymization_and_chunking():
    raw = "喂喂能听到吗 嗯……其实我、我平时挺喜欢徒步的，手机号 13812345678，邮箱 test@example.com。"
    cleaned = anonymize_privacy(clean_transcript_text(raw))
    assert "喂喂能听到吗" not in cleaned
    assert "嗯……" in cleaned  # 保留停顿与语气线索
    assert "13812345678" not in cleaned and "[手机号已脱敏]" in cleaned
    assert "test@example.com" not in cleaned and "[邮箱已脱敏]" in cleaned

    chunks = chunk_interview(
        [
            {"turn_id": 0, "speaker": "主持人", "role": "interviewer", "text": "你周末一般做什么？"},
            {"turn_id": 1, "speaker": "小林", "role": "interviewee", "text": "我周末喜欢和朋友一起徒步。"},
        ],
        interview_id="INT_LIN",
    )
    assert len(chunks) == 1
    assert chunks[0]["chunk_id"] == "INT_LIN_CH00"
    assert len(chunks[0]["turns"]) == 2


def test_s2_32_component_catalog_and_dual_role_schemas():
    assert len(COMPONENTS_32) == 32
    assert len(ACTIVE_31_COMPONENTS) == 31
    assert "Name" not in ACTIVE_31_COMPONENTS
    assert any(s.key == "questioning_style" and s.required_core for s in STUDENT_SCHEMA_SPECS)
    assert any(s.key == "advising_style" and s.required_core for s in TEACHER_SCHEMA_SPECS)
    assert all(s.mapped_from_32 for s in STUDENT_SCHEMA_SPECS)
    assert all(s.mapped_from_32 for s in TEACHER_SCHEMA_SPECS)


def test_s3_two_stage_merge_guards_time_social_context_and_merges_synonyms():
    codes = [
        # 同人重复（应在一级同人归并中合并并保留全部证据）
        _ic("c1", "P1", "Like", "喜欢爬山", quote="开头：我喜欢爬山", target_object="与朋友"),
        _ic("c2", "P1", "Like", "爱好登山", quote="结尾：我爱好登山", target_object="与朋友"),
        # 跨人同义（应在二级跨人归并中合并）
        _ic("c3", "P2", "Like", "爱好登山", quote="我也爱好登山", target_object="与朋友"),
        # 社交对象不同（独自 vs 与朋友，严禁强行合并）
        _ic("c4", "P3", "Like", "喜欢爬山", quote="我喜欢独自爬山", target_object="独自"),
        # 时间条件不同（过去 vs 现在，严禁强行合并）
        _ic("c5", "P4", "Like", "喜欢爬山", quote="过去喜欢爬山", time_scope="past", target_object="与朋友"),
    ]
    uniques = merge_codes(codes)
    assert len(uniques) == 3
    merged_friends = next(u for u in uniques if u.target_object == "与朋友" and u.time_scope == "present")
    assert merged_friends.person_ids == ["P1", "P2"]
    assert merged_friends.intra_person_merged == 1
    assert len(merged_friends.evidence) == 3


def test_s4_four_category_audit_preserves_low_freq_and_flags_indirect_inference():
    codes = merge_codes([
        _ic("c1", "P1", "Like", "喜欢徒步", quote="我喜欢徒步"),
        _ic("c2", "P2", "Like", "喜欢看展", quote="我偶尔看小众画展"),  # 低频个体特征
        _ic("c3", "P1", "Openness", "愿意尝试新路线", quote="我会探索新路", ev_type=EvidenceType.INFERRED),
    ])
    code_dict = {c.unique_id: c for c in codes}
    raw_themes = induce_themes(codes)
    # 故意注入一个无证据空壳主题和一个跨组件错配 Code 测试审核纠偏
    hollow = Theme(theme_id="TH_HOLLOW", component="Like", name="空壳主题", underlying_code_ids=[])
    audited, report = audit_and_revise_themes(raw_themes + [hollow], code_dict, freeze_version="v2.0-frozen")
    assert all(t.theme_id != "TH_HOLLOW" for t in audited)
    assert all(t.review_status == "approved" and t.version == "v2.0-frozen" for t in audited)
    assert any(t.name == "喜欢看展" and t.is_low_freq_preserved for t in audited)
    assert any(t.component == "Openness" and t.needs_inference_review for t in audited)
    assert report["checks"]["evidence_sufficiency"] is True


def test_s5_s7_exact_cooccurrence_and_four_step_conflict_repair_never_forces_conflict():
    # 验证跨组件共现公式 a_g(t,j) = #{同时支持}/n_g
    t1 = Theme(theme_id="T_hike", component="Like", name="户外徒步", underlying_code_ids=["U1"], person_ids=["A", "B"])
    t2 = Theme(theme_id="T_camp", component="Goal", name="周末露营", underlying_code_ids=["U2"], person_ids=["A", "B"])
    t_conflict = Theme(theme_id="T_bad", component="Goal", name="全日制与非全日制", underlying_code_ids=["U_bad"], person_ids=["A", "B", "C"])
    codes = {
        "U1": UniqueCode(unique_id="U1", component="Like", canonical_name="全日制学生", description="全日制在读本科生",
                         member_code_ids=["i1"], person_ids=["A", "B"],
                         evidence=[EvidenceRef(person_id="A", quote="全日制本科")]),
        "U2": UniqueCode(unique_id="U2", component="Goal", canonical_name="周末露营", description="喜欢露营",
                         member_code_ids=["i2"], person_ids=["A", "B"],
                         evidence=[EvidenceRef(person_id="A", quote="周末露营")]),
        "U_bad": UniqueCode(unique_id="U_bad", component="Goal", canonical_name="非全日制", description="非全日制定向",
                            member_code_ids=["i3"], person_ids=["A", "B", "C"],
                            evidence=[EvidenceRef(person_id="A", quote="非全日制")]),
    }
    mat, table = status_matrix(["A", "B", "C", "ZERO"], [t1, t2], codes)
    retained, flagged = identify_sparse_persons(mat, ["A", "B", "C", "ZERO"])
    assert "ZERO" not in retained and len(flagged) == 2  # C 与 ZERO 均无支持位

    stats = compute_cluster_stats(np.array([0, 0, 0]), ["A", "B", "C"], table, [t1, t2], total_persons=3)
    assert stats[0].cooccurrence[("T_hike", "T_camp")] == pytest.approx(2 / 3)

    # 验证四步修复 Step 4 留空：当 Goal 组件唯一候选与已选「全日制」互斥时，必须留空而不是强行塞入冲突项！
    conflict_stats = ClusterStats(
        cluster_id=0,
        person_ids=["A", "B", "C"],
        proportion=1.0,
        support_rates={"T_hike": 1.0, "T_bad": 1.0},
        judgeable_rates={"T_hike": 1.0, "T_bad": 1.0},
        coverage_by_component={"Like": 1.0, "Goal": 1.0},
    )
    persona = sample_persona(
        conflict_stats,
        ["Like", "Goal"],
        {"Like": 1, "Goal": 1},
        [t1, t_conflict],
        {"T_hike": [codes["U1"]], "T_bad": [codes["U_bad"]]},
        persona_id="P_SAFE",
        seed=7,
    )
    assert "Like" in persona.fields
    assert "Goal" not in persona.fields  # 一致性优先于完整性：冲突项绝不被强行写入
    assert audit_persona_conflicts(persona)["passed"] is True


def test_meeting_m2_conflict_rules_and_valid_tradeoffs():
    # 组会 M2 反例 1：男性角色出现女性专属特征 -> 必须拦截
    assert find_conflicts(["性别：男，本科在读", "产假期间希望兼顾复习"])
    # 组会 M2 反例 2：十几岁/大二本科生谈自己孩子上学或退休 -> 必须拦截
    assert find_conflicts(["大二本科在读，19岁", "担心两个孩子上学影响备考"])
    # 方案三表 2.7.7 合法案例 -> 绝不误判为冲突！
    assert is_compatible(["平时购物重视性价比", "为了更安全耐用愿意增加预算"]) is True
    assert is_compatible(["过去居住在北京，现在居住在杭州"]) is True
    assert is_compatible(["重视环保理念", "受充电条件限制暂不购买电动车"]) is True
    assert is_compatible(["曾任全职教师，后来转行从事全职医生"]) is True


def test_s8_bidirectional_emotion_deescalation_and_opinion_tradeoff():
    student = Persona(
        persona_id="S1",
        cluster_id=0,
        seed=1,
        role="student",
        synthetic_name="林晨",
        fields={"stage_goal": "考研择校与冲刺上岸", "age_grade": "高年级本科(大三/大四,20-22岁)"},
        fixed_layer={"age_grade": "高年级本科(大三/大四,20-22岁)"},
        negative_triggers=["双非没希望", "基础太差"],
        reaction_chain=["停顿", "缩短回答", "明确拒绝"],
    )
    mentor = Persona(
        persona_id="T1",
        cluster_id=0,
        seed=2,
        role="teacher",
        synthetic_name="周副教授",
        fields={"advising_style": "温和随和"},
        fixed_layer={"title_rank": "副教授/硕导(教龄8-15年)"},
        speaking_style="温和随和",
        negative_triggers=["内部名额"],
    )

    # 1) 双向情绪：学生被痛点词触发情绪骤降 -> 导师收到安抚引导 -> 致歉恢复
    ev_eval = EmotionEvaluator()
    st = CharacterEmotionState(role="student", value=5.0, label="平静")
    e_neg = ev_eval.evaluate("双非没希望，基础太差肯定挂", student, st, turn_index=1)
    assert e_neg.kind == "negative"
    st = ev_eval.apply(st, e_neg, 1)
    assert st.value < 4.0
    assert "控场" in render_deescalation_guidance(st, mentor)

    e_rec = ev_eval.evaluate("抱歉，刚才说重了，我重新帮你拆解", student, st, turn_index=2)
    assert e_rec.kind == "recovery"
    st_after = ev_eval.apply(st, e_rec, 2)
    assert st_after.value > st.value

    # 2) 观点权衡 Trade-off（组会 M6）：单次无依据弱建议不漂移，多次有据论证跨过阈值才可控迁移
    op_engine = OpinionEvolutionEngine()
    op_state = OpinionState(initial_stance="考研", current_stance="考研", tradeoff_threshold=0.65)
    op_state, shift1 = op_engine.evaluate_turn(op_state, "要不你也可以看看找工作", turn_index=1, has_evidence=False)
    assert shift1 is None and op_state.current_stance == "考研"
    op_state, shift2 = op_engine.evaluate_turn(
        op_state,
        "结合报录比、时间成本和就业率数据对比，秋招实习拿Offer的确定性明显更高",
        turn_index=2,
        emotion_value=6.0,
        has_evidence=True,
    )
    assert shift2 is not None and op_state.current_stance == "就业"

    # 3) 完整圆桌会话与 Fixed 不可变检查
    rt = simulate_roundtable_session(
        student,
        [mentor],
        [
            {"speaker": "student", "text": "老师您好，请问能给我内部名额吗？"},
            {"speaker": "T1", "text": "抱歉，没有内部名额，我们按报录比和就业数据客观分析秋招实习方案。", "has_evidence": True},
        ],
    )
    assert rt["final_mentor_emotions"]["T1"]["value"] < 5.0
    assert rt["fixed_immutability_checks"]["student"]["ok"] is True
    assert rt["fixed_immutability_checks"]["mentors"]["T1"]["ok"] is True


def test_s8_cross_year_lifecycle_growth_and_snapshot_handoff():
    base = Persona(
        persona_id="OPEN_01",
        cluster_id=0,
        seed=42,
        role="generic",
        synthetic_name="林晨",
        fields={"Age": "26岁", "Occupation": "全职职场从业者"},
        fixed_layer={"Age": "26岁", "Occupation": "全职职场从业者"},
        stable_layer={"Worldview": "理性务实"},
        original_evidence_person_ids=["REAL_01"],
    )
    snaps = simulate_persona_growth(base, start_year=2026, years=4, library_mode="generic_lifecycle", seed=42)
    assert len(snaps) == 4
    assert [s.year for s in snaps] == [2027, 2028, 2029, 2030]
    assert [s.age for s in snaps] == [27, 28, 29, 30]
    assert all(s.consistency_check["passed"] for s in snaps)
    # 固定种子严格可复现
    snaps_repeat = simulate_persona_growth(base, start_year=2026, years=4, library_mode="generic_lifecycle", seed=42)
    assert [s.simulated_future_events for s in snaps] == [s.simulated_future_events for s in snaps_repeat]

    # 快照衔接单次情绪会话，且单次情绪绝不改写历史记录
    hist_before = list(snaps[-1].life_state.history_log)
    sess_p, sess_em = handoff_snapshot_to_session(snaps[-1], InitialSessionContext(day_mood="轻松"))
    assert sess_em.value == 5.0 and sess_em.initial_context.is_permanent is False
    assert snaps[-1].life_state.history_log == hist_before
    assert sess_p.persona_id == base.persona_id


def test_meeting_m8_m9_three_interaction_modes_and_caps():
    students = [
        Persona(persona_id=f"S{i}", cluster_id=0, seed=i, role="student", synthetic_name=f"学生{i}",
                cluster_name="考研计算机簇", schema_fields=["major_background", "stage_goal"],
                required_fields=["major_background", "stage_goal"],
                fields={"major_background": "计算机与电子信息类" if i == 0 else "经管金融", "stage_goal": "考研择校"})
        for i in range(4)
    ]
    mentors = [
        Persona(persona_id=f"T{i}", cluster_id=0, seed=i, role="teacher", synthetic_name=f"导师{i}",
                cluster_name="择校定位簇", schema_fields=["advising_style"], fields={"advising_style": "严谨直接"})
        for i in range(4)
    ]
    # 模式一：卡片导出
    cards = list_curated_persona_cards(students)
    assert len(cards) == 4 and cards[0]["synthetic_name"] == "学生0"

    # 模式二：动态匹配不修改底层群体画像
    snapshot_before = [s.model_dump() for s in students]
    matches = match_user_to_student_personas({"major": "计算机", "goal": "考研"}, students, top_k=3)
    assert matches[0]["persona_id"] == "S0"
    assert 0.0 <= matches[0]["match_percentage"] <= 100.0
    assert [s.model_dump() for s in students] == snapshot_before

    # 模式三：默认放开学生与导师人数上限（全部画像均可加入），仅在显式指定上限时校验
    roster = create_roundtable_roster(students, mentors, ["S0", "S1"], ["T0", "T1", "T2"])
    assert roster["mode"] == "bystander_multi_agent"
    assert roster["caps"]["unlimited"] is True
    full_roster = create_roundtable_roster(students, mentors, ["S0", "S1", "S2", "S3"], ["T0", "T1", "T2", "T3"])
    assert len(full_roster["students"]) == 4 and len(full_roster["mentors"]) == 4
    with pytest.raises(ValueError):
        create_roundtable_roster(students, mentors, ["S0", "S1", "S2", "S3"], ["T0"], max_students=3)
    with pytest.raises(ValueError):
        create_roundtable_roster(students, mentors, ["S0"], ["T0", "T1", "T2", "T3"], max_mentors=3)


def test_s9_exact_formulas_non_overlapping_baseline_and_template_f():
    # 验证 DP.P 剔除规则约束项、IPC 不误判跨时间/权衡项、非重叠背景基线校准
    p1 = Persona(
        persona_id="P1", cluster_id=0, seed=1, role="student",
        schema_fields=["Like", "Worldview"], fields={"Like": "喜欢徒步", "Worldview": "重视性价比与安全"},
        frozen_target_theme_ids=["T1", "T2"], theme_ids=["T1", "T2"],
        original_evidence_person_ids=["R1"],
        claims=[
            PersonaClaim(field="Like", text="喜欢徒步", theme_id="T1", unique_code_id="U1",
                         initial_code_id="i1", quote="我喜欢徒步", person_id="R1", support_type=EvidenceType.DIRECT),
            PersonaClaim(field="Name", text="林晨", theme_id="T_NAME", unique_code_id="U_N",
                         initial_code_id="iN", quote="", person_id="", is_rule_constrained=True),
            PersonaClaim(field="Worldview", text="平时购物重视性价比", theme_id="T2", unique_code_id="U2",
                         initial_code_id="i2", quote="我重视性价比", person_id="R1",
                         support_type=EvidenceType.INFERRED, condition="日常消费"),
        ],
    )
    p2 = Persona(
        persona_id="P2", cluster_id=0, seed=2, role="teacher",
        schema_fields=["Like", "Worldview"], fields={"Like": "喜欢阅读与写作", "Worldview": "注重长期学术积累"},
        frozen_target_theme_ids=["T3"], theme_ids=["T3"],
        knowledge_boundary=["以官网简章为准"], speaking_style="严谨直接",
        original_evidence_person_ids=["R2"],
        claims=[
            PersonaClaim(field="Like", text="喜欢阅读与写作", theme_id="T3", unique_code_id="U3",
                         initial_code_id="i3", quote="我平时喜欢阅读", person_id="R2", support_type=EvidenceType.DIRECT),
        ],
    )
    # 规则约束项（合成姓名无 quote）不计入 DP.P 分母 -> (1 + 0.8) / 2 = 0.9
    assert claim_groundedness([p1]) == pytest.approx(0.9)
    assert profile_coverage([p1]) == pytest.approx(1.0)
    assert internal_consistency([p1, p2]) == pytest.approx(1.0)

    # 非重叠来源用于估计背景基线 b_c（R1/R2 被排除，仅使用 R3/R4）
    source_codes = [
        _ic("s1", "R1", "Like", "喜欢徒步"),
        _ic("s2", "R3", "Like", "喜欢徒步与户外"),
        _ic("s3", "R4", "Like", "喜欢徒步和露营"),
    ]
    sim = embedding_similarity_report([p1, p2], source_codes=source_codes, embedder_mode="char_ngram")
    assert "Like" in sim["background_baselines"]
    assert sim["comparable_pairs"] == 1
    assert 0.0 <= sim["calibrated_similarity"] <= 1.0

    # 模板 F 全套实验可运行
    q1 = evaluate([p1], source_codes=source_codes)
    q2 = evaluate([p2], source_codes=source_codes)
    suite = run_template_f_suite([p1], [p2], student_quality=q1, teacher_quality=q2)
    assert suite["exp1_layered_vs_short_prompt"]["delta"]["factual_consistency"] > 0
    assert suite["exp2_memory_ablation"]["layered_memory"]["cross_turn_consistency"] == 1.0
    assert suite["exp3_scheduler_vs_fixed"]["dynamic_scheduler"]["deescalation_triggered"] is True


def test_open_32_component_end_to_end_pipeline():
    records = [
        {
            "person_id": f"OPEN_{i:02d}",
            "structured": {
                "Age": 26 + (i % 3),
                "Gender": "男" if i % 2 == 0 else "女",
                "Location": "杭州" if i < 6 else "北京",
                "Occupation": "软件工程师" if i < 6 else "产品经理",
                "Income": "中高收入档",
                "Education": "本科毕业",
            },
            "observations": [
                {"component": "Like", "name": "喜欢徒步" if i < 6 else "喜欢看展", "quote": "周末休闲偏好", "theme": "休闲偏好"},
                {"component": "Worldview", "name": "重视性价比" if i < 6 else "重视体验", "quote": "消费决策观", "theme": "消费决策观"},
                {"component": "Goal", "name": "技术成长" if i < 6 else "业务进阶", "quote": "三年规划", "theme": "职业目标"},
            ],
        }
        for i in range(12)
    ]
    corpus = build_open_32_corpus(records)
    rep = run_lepis_pipeline(corpus, role="generic", total_personas=4, seed=42, fixed_k=2, generate_synthetic_names=True)
    assert len(rep["personas"]) == 4
    assert rep["evidence_chain"]["ok"] is True
    assert all(a["passed"] for a in rep["conflict_audits"])
    assert rep["quality"]["SV"] == 1.0
    assert rep["quality"]["IPC"] == 1.0
    assert rep["quality"]["DP.R"] == 1.0


def test_ten_paper_audit_suite_and_v4_human_pack(tmp_path):
    # 1) Multilingual FActScore 中文原子分解
    atoms = decompose_chinese_atomic_claims("严守事实边界，不编造分数线；同时强调以目标院校官网简章为准。")
    assert len(atoms) == 2

    # 2) VeriScore 类型分类与策略合规
    strat_claim = PersonaClaim(
        field="guidance_experience",
        text="若学生跨考计算机，建议先核对408先修差距并拆解最小补足路径",
        theme_id="T1", unique_code_id="U1", initial_code_id="i1",
        quote="跨考计算机建议结合408先修基础评估差距并制定补课路径", person_id="TCH_1",
    )
    v_info = classify_claim_veriscore(strat_claim, role="teacher")
    assert v_info["claim_type"] == "STRATEGY" and v_info["strategy_status"] == "VALID"

    teacher = Persona(
        persona_id="TCH0-01", cluster_id=0, seed=1, role="teacher", synthetic_name="林规划导师",
        cluster_name="政策规划簇",
        schema_fields=["title_rank", "guidance_experience", "knowledge_boundary", "advising_style"],
        fields={
            "title_rank": "专职招生与升学规划导师",
            "guidance_experience": strat_claim.text,
            "knowledge_boundary": "不承诺录取结果，以目标院校官网招生简章为准",
            "advising_style": "语言规范准确，以官方政策条款为准绳",
        },
        fixed_layer={"title_rank": "专职招生与升学规划导师"},
        speaking_style="语言规范准确，以官方政策条款为准绳",
        knowledge_boundary=["不承诺录取结果，以目标院校官网招生简章为准"],
        negative_triggers=["内部名额", "保过"],
        original_evidence_person_ids=["TCH_1"],
        claims=[strat_claim],
    )
    student = Persona(
        persona_id="STU0-01", cluster_id=0, seed=2, role="student", synthetic_name="林晨",
        cluster_name="考研计算机簇",
        schema_fields=["age_grade", "stage_goal", "questioning_style"],
        fields={
            "age_grade": "高年级本科(大三/大四,20-22岁)",
            "stage_goal": "考研择校与冲刺上岸",
            "questioning_style": "逻辑清晰，擅长条件对比发问",
        },
        fixed_layer={"age_grade": "高年级本科(大三/大四,20-22岁)"},
        speaking_style="逻辑清晰，擅长条件对比发问",
        negative_triggers=["双非没希望", "基础太差"],
        original_evidence_person_ids=["STU_1"],
        claims=[
            PersonaClaim(
                field="stage_goal", text="核心目标为通过考研择校并顺利上岸",
                theme_id="T2", unique_code_id="U2", initial_code_id="i2",
                quote="我是大三学生，想考研择校上岸", person_id="STU_1",
            )
        ],
    )

    # 3) FActScore + ALCE + VeriScore + RAGTruth 联合审计
    aud = audit_personas_with_factscore_alce_veriscore_ragtruth([teacher, student], role_label="test")
    assert aud["factscore_atomic"]["claim_precision"] >= 0.85
    assert aud["alce_citation"]["citation_correctness"] >= 0.90
    assert aud["alce_citation"]["citation_completeness"] >= 0.80
    assert aud["veriscore_taxonomy"]["fact_as_strategy_rate"] == 0.0
    assert aud["all_engineering_gates_passed"] is True

    # 4) Hennig (2007) + von Luxburg (2010) Bootstrap 簇级 Jaccard 稳定性
    rng = np.random.default_rng(7)
    c0 = np.tile([1.0, 0.0, 0.0], (10, 1)) + rng.normal(0, 0.05, (10, 3))
    c1 = np.tile([0.0, 1.0, 0.0], (10, 1)) + rng.normal(0, 0.05, (10, 3))
    vecs = np.vstack([c0, c1])
    vecs = vecs / np.linalg.norm(vecs, axis=1, keepdims=True)
    labels = np.array([0] * 10 + [1] * 10)
    boot = bootstrap_cluster_wise_stability(vecs, labels, k=2, n_bootstrap=20, seed=42)
    assert boot["mean_cluster_jaccard"] >= 0.85
    assert boot["stable_clusters_ge_0.75"] == 2

    # 5) InCharacter 结构化多轮访谈评测
    ic = run_incharacter_interview_eval([teacher, student])
    assert ic["personas_evaluated"] == 2
    assert ic["all_boundary_passed"] is True
    assert ic["all_fixed_non_drift"] is True
    assert ic["mean_incharacter_score"] >= 0.85

    # 6) Data Provenance Initiative + SHA-256 + 显式 UNKNOWN
    dummy_src = tmp_path / "src.jsonl"
    dummy_src.write_text('{"ok": 1}\n', encoding="utf-8")
    prov = build_data_provenance_manifest([student], [teacher], [dummy_src])
    assert prov["sources"][0]["license_status"] == "UNKNOWN"
    assert len(prov["sources"][0]["sha256"]) == 64

    # 7) V4 全覆盖人工审核包导出（兼容 score_human_annotations.py）
    pack = export_v4_human_audit_pack([student], [teacher], tmp_path / "pack")
    assert pack["total_claims_exported"] == 2
    assert (tmp_path / "pack" / "v1_3_full_claims_audit.json").exists()
    assert (tmp_path / "pack" / "v1_3_full_claims_template.csv").exists()


def test_v1_22_5_bounded_academic_states_expire_and_duplicate_roster_rejected():
    """回归：有明确期限的持续态按 duration 到期结束；圆桌拒绝重复画像 ID。"""
    base = Persona(
        persona_id="STU0-01",
        cluster_id=0,
        seed=2,
        role="student",
        synthetic_name="林晨",
        cluster_name="考研计算机簇",
        schema_fields=["age_grade", "stage_goal"],
        fields={"age_grade": "高年级本科(大三/大四,20-22岁)", "stage_goal": "考研择校与冲刺上岸"},
        fixed_layer={"age_grade": "高年级本科(大三/大四,20-22岁)"},
        original_evidence_person_ids=["STU_1"],
    )
    checked = 0
    once_ids = {s.event_id for s in ACADEMIC_STAGE_EVENTS if s.once_only}
    assert once_ids  # 至少要覆盖科研进组 / 二战备考
    for seed in range(20):
        snaps = simulate_persona_growth(
            base, start_year=2026, years=6, library_mode="academic_stage", seed=seed
        )
        seen: dict[str, int] = {}
        for snap in snaps:
            for state in snap.life_state.active_states.values():
                if state.expected_end_year is not None:
                    checked += 1
                    assert snap.year < state.expected_end_year
            for event in snap.events_occurred:
                seen[event.event_id] = seen.get(event.event_id, 0) + 1
        assert all(seen.get(eid, 0) <= 1 for eid in once_ids)
    assert checked > 0  # 至少覆盖到科研训练/二战备考等有期限状态

    students = [
        Persona(persona_id=f"S{i}", cluster_id=0, seed=i, role="student", synthetic_name=f"学生{i}",
                cluster_name="考研计算机簇", schema_fields=["stage_goal"], fields={"stage_goal": "考研择校"})
        for i in range(2)
    ]
    mentors = [
        Persona(persona_id=f"T{i}", cluster_id=0, seed=i, role="teacher", synthetic_name=f"导师{i}",
                cluster_name="择校定位簇", schema_fields=["advising_style"], fields={"advising_style": "严谨直接"})
        for i in range(2)
    ]
    with pytest.raises(ValueError):
        create_roundtable_roster(students, mentors, ["S0", "S0"], ["T0"])
    with pytest.raises(ValueError):
        create_roundtable_roster(students, mentors, ["S0"], ["T0", "T0"])


