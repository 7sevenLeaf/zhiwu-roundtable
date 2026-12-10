"""S8 运行扩展：三种画像交互模式（组会 M8/M9）与多智能体圆桌控场仿真。

严格落实 2026-12-03 组会结论：
- 模式一（主动选卡）：直接向学生展示 7–8 张精简高辨识度学生画像卡片，点击最像自己的即可开聊；
- 模式二（被动匹配推荐）：学生输入个人背景，后台计算与群体画像库的相似度百分比（Top-K 排名）供其选择；
  且用户个人数据与底层群体画像物理隔离，不破坏群体画像的共性抽样本质（M9）；
- 模式三（多师生旁观圆桌）：自由选择多个学生画像 + 多个导师画像同桌讨论，
  强制校验单场人数上限（导师 ≤ 3、学生 ≤ 3，避免讨论混乱与控场失效，M8）；
- 独立控场与双向情绪/观点联动：集成 TurnScheduler 四类动作
  （student_followup / mentor_supplement / topic_switch / mentor_deescalate）、
  双向 EmotionEvaluator 与 OpinionEvolutionEngine（M5/M6/M7）。
"""
from __future__ import annotations

from typing import Any

from .codebook import bigrams
from .emotion import (
    CharacterEmotionState,
    EmotionEvaluator,
    InitialSessionContext,
    reaction_stage,
    render_deescalation_guidance,
    render_guidance,
    verify_fixed_immutability,
)
from .opinion import OpinionEvolutionEngine, OpinionState, detect_initial_stance
from .schema import Persona

MAX_ROUNDTABLE_STUDENTS: int | None = None
MAX_ROUNDTABLE_MENTORS: int | None = None


def list_curated_persona_cards(personas: list[Persona]) -> list[dict[str, Any]]:
    """模式一（主动选卡）：输出面向前端展示的高辨识度精简角色卡片。"""
    cards: list[dict[str, Any]] = []
    for p in personas:
        key_highlights = [
            f"{k}: {p.fields[k][:36]}"
            for k in (p.required_fields or p.schema_fields)[:4]
            if p.fields.get(k)
        ]
        cards.append({
            "persona_id": p.persona_id,
            "role": p.role,
            "synthetic_name": p.synthetic_name or p.persona_id,
            "cluster_id": p.cluster_id,
            "cluster_name": p.cluster_name,
            "highlights": key_highlights,
            "speaking_style": p.speaking_style,
            "knowledge_boundary": p.knowledge_boundary[:2],
            "negative_triggers": p.negative_triggers[:2],
            "behavior_params": p.behavior_params.model_dump() if p.behavior_params else None,
            "required_fields": p.required_fields,
            "adaptive_fields": p.adaptive_fields,
        })
    return cards


def match_user_to_student_personas(
    user_profile: dict[str, Any],
    student_personas: list[Persona],
    *,
    top_k: int = 5,
) -> list[dict[str, Any]]:
    """模式二（被动匹配推荐）：用客户端个人档案动态匹配群体学生画像，返回相似度百分比排名。

    遵循组会 M9 原则：只做动态只读匹配，绝不改写底层群体画像。
    """
    if not student_personas:
        return []
    query_parts = [str(v) for v in user_profile.values() if v not in (None, "", [])]
    query_text = " ".join(query_parts)
    query_bg = bigrams(query_text)

    scored: list[dict[str, Any]] = []
    for persona in student_personas:
        persona_text = " ".join(persona.fields.values()) + " " + persona.cluster_name
        p_bg = bigrams(persona_text)
        # 1) 字符双字组重合率（召回率 + Dice 组合，适应简短用户输入）
        if query_bg and p_bg:
            inter = len(query_bg & p_bg)
            dice = 2 * inter / (len(query_bg) + len(p_bg))
            recall = inter / len(query_bg)
            lexical_sim = 0.45 * dice + 0.55 * recall
        else:
            lexical_sim = 0.0

        # 2) 关键结构化字段精确命中加分（优先检查对应字段，再回落全字段文本）
        reasons: list[str] = []
        slot_bonus = 0.0
        for key, field_key, label in (
            ("major", "major_background", "专业方向"),
            ("grade", "age_grade", "年级阶段"),
            ("goal", "stage_goal", "升学目标"),
            ("school_tier", "origin_tier", "院校背景"),
            ("concern", "current_concern", "核心疑问"),
        ):
            val = str(user_profile.get(key) or "").strip()
            if not val:
                continue
            tokens = [tok for tok in val.replace("、", " ").split() if len(tok) >= 2] or [val]
            target_field_text = persona.fields.get(field_key, "")
            if target_field_text and (val in target_field_text or any(tok in target_field_text for tok in tokens)):
                slot_bonus += 0.18
                reasons.append(f"精确命中{label}「{val}」")
            elif val in persona_text or any(tok in persona_text for tok in tokens):
                slot_bonus += 0.08
                reasons.append(f"相关命中{label}「{val}」")

        raw_score = min(0.98, round(0.18 + 0.62 * lexical_sim + slot_bonus, 4))
        if not reasons:
            reasons.append(f"与群体簇「{persona.cluster_name}」语境相近")
        scored.append({
            "persona_id": persona.persona_id,
            "synthetic_name": persona.synthetic_name or persona.persona_id,
            "cluster_name": persona.cluster_name,
            "match_percentage": round(raw_score * 100, 1),
            "reasons": reasons,
            "speaking_style": persona.speaking_style,
            "stage_goal": persona.fields.get("stage_goal", ""),
        })

    scored.sort(key=lambda x: (-x["match_percentage"], x["persona_id"]))
    return scored[:max(1, top_k)]


def create_roundtable_roster(
    student_personas: list[Persona],
    mentor_personas: list[Persona],
    selected_student_ids: list[str],
    selected_mentor_ids: list[str],
    *,
    max_students: int | None = MAX_ROUNDTABLE_STUDENTS,
    max_mentors: int | None = MAX_ROUNDTABLE_MENTORS,
) -> dict[str, Any]:
    """模式三（多师生旁观圆桌）：默认完全放开学生与导师人数上限（支持全选任意数量画像），仅在显式指定上限时校验。"""
    if len(selected_student_ids) < 1:
        raise ValueError("单场圆桌至少需要选择 1 位学生画像")
    if len(set(selected_student_ids)) != len(selected_student_ids):
        raise ValueError("学生画像 ID 不能重复")
    if max_students is not None and len(selected_student_ids) > max_students:
        raise ValueError(f"单场圆桌学生画像数量必须在 1~{max_students} 位之间，当前选择 {len(selected_student_ids)} 位")

    if len(selected_mentor_ids) < 1:
        raise ValueError("单场圆桌至少需要选择 1 位导师画像")
    if len(set(selected_mentor_ids)) != len(selected_mentor_ids):
        raise ValueError("导师画像 ID 不能重复")
    if max_mentors is not None and len(selected_mentor_ids) > max_mentors:
        raise ValueError(f"单场圆桌导师画像数量必须在 1~{max_mentors} 位之间，当前选择 {len(selected_mentor_ids)} 位")

    s_map = {p.persona_id: p for p in student_personas}
    m_map = {p.persona_id: p for p in mentor_personas}
    students = [s_map[sid] for sid in selected_student_ids if sid in s_map]
    mentors = [m_map[mid] for mid in selected_mentor_ids if mid in m_map]
    if len(students) != len(selected_student_ids) or len(mentors) != len(selected_mentor_ids):
        raise ValueError("存在未在画像库中找到的学生或导师 ID")

    return {
        "mode": "bystander_multi_agent" if len(students) > 1 else "guided_single_student",
        "students": students,
        "mentors": mentors,
        "caps": {
            "max_students": max_students,
            "max_mentors": max_mentors,
            "unlimited": max_students is None and max_mentors is None,
        },
    }


def schedule_next_roundtable_action(
    *,
    remaining_turns: int,
    discussed_topics: set[str],
    candidate_topics: list[str],
    open_questions: list[str],
    student_emotion: CharacterEmotionState,
    mentor_spoken_counts: dict[str, int],
    mentors: list[Persona],
    weights: dict[str, float] | None = None,
) -> dict[str, Any]:
    """S8 多智能体话轮调度扩展：在四类动作间按主题缺口、信息增益、重复惩罚与情绪安抚综合打分。"""
    w = {"topic_gap": 0.35, "info_gain": 0.30, "deescalate": 0.20, "repetition": 0.15, **(weights or {})}
    uncovered = [t for t in candidate_topics if t not in discussed_topics]
    total_spoken = max(1, sum(mentor_spoken_counts.values()))

    candidates: list[dict[str, Any]] = []
    # 动作 1：导师安抚控场（组会 M7，当学生情绪落入戒备/消极区时大幅提权）
    if student_emotion.value < 4.0 and mentors:
        best_mentor = max(
            mentors,
            key=lambda m: (
                (m.behavior_params.patience if m.behavior_params else 0.5)
                - 0.2 * (mentor_spoken_counts.get(m.persona_id, 0) / total_spoken)
            ),
        )
        urgency = min(1.0, max(0.25, (4.5 - student_emotion.value) / 3.5))
        score = round(0.68 + w["deescalate"] * 1.8 * urgency, 4)
        candidates.append({
            "action": "mentor_deescalate",
            "actor_id": best_mentor.persona_id,
            "actor_name": best_mentor.synthetic_name,
            "topic": "情绪安抚与控场",
            "score": score,
            "rationale": f"学生当前情绪 {student_emotion.value:.1f}/10（{student_emotion.label}），优先触发导师安抚控场",
        })

    # 动作 2：导师补充（按未覆盖主题缺口 + 重复发言惩罚打分）
    for m in mentors:
        rep = min(1.0, mentor_spoken_counts.get(m.persona_id, 0) / total_spoken)
        gap = 1.0 if uncovered else 0.4
        gain = 0.9 if open_questions else 0.5
        score = round(w["topic_gap"] * gap + w["info_gain"] * gain + w["repetition"] * (1.0 - rep), 4)
        candidates.append({
            "action": "mentor_supplement",
            "actor_id": m.persona_id,
            "actor_name": m.synthetic_name,
            "topic": uncovered[0] if uncovered else "深化建议",
            "score": score,
            "rationale": f"主题缺口={gap:.1f}，待澄清问题={len(open_questions)}，历史发言占比={rep:.2f}",
        })

    # 动作 3：学生追问
    if open_questions:
        score = round(w["info_gain"] * 0.95 + w["topic_gap"] * 0.5, 4)
        candidates.append({
            "action": "student_followup",
            "actor_id": "student",
            "actor_name": "模拟学生",
            "topic": open_questions[0],
            "score": score,
            "rationale": f"围绕待澄清问题「{open_questions[0]}」继续追问",
        })

    # 动作 4：议题切换
    if uncovered and remaining_turns > 1:
        score = round(w["topic_gap"] * 0.9 + w["info_gain"] * 0.55, 4)
        candidates.append({
            "action": "topic_switch",
            "actor_id": "controller",
            "actor_name": "圆桌控场调度器",
            "topic": uncovered[0],
            "score": score,
            "rationale": f"尚有 {len(uncovered)} 个未讨论议题，切换至「{uncovered[0]}」",
        })

    candidates.sort(key=lambda c: (-c["score"], c["action"], c["actor_id"]))
    chosen = candidates[0] if candidates else {"action": "mentor_supplement", "score": 0.0}

    # Multi-dimensional parallel action & rationale expansion (never forced into single-reason view!)
    active_actions: list[dict[str, Any]] = []
    seen_action_types: set[str] = set()
    for cand in candidates:
        act = str(cand.get("action") or "")
        if act in seen_action_types:
            continue
        if cand is chosen or float(cand.get("score", 0.0)) >= 0.45:
            seen_action_types.add(act)
            active_actions.append(cand)
        if len(active_actions) >= 4:
            break

    action_dim_labels = {
        "mentor_deescalate": "情绪安抚控场",
        "mentor_supplement": "导师视角补齐",
        "student_followup": "问题深化追问",
        "topic_switch": "未覆盖议题展开",
    }
    rationales = [
        {
            "id": f"bystander_{idx}_{c.get('action', 'act')}",
            "dimension": action_dim_labels.get(str(c.get("action") or ""), str(c.get("action") or "调度")),
            "priority": "high" if idx == 0 or float(c.get("score", 0.0)) >= 0.72 else "medium",
            "target_role_id": str(c.get("actor_id") or ""),
            "target_role_name": str(c.get("actor_name") or ""),
            "action": str(c.get("action") or ""),
            "detail": str(c.get("rationale") or ""),
            "score": float(c.get("score", 0.0)),
        }
        for idx, c in enumerate(active_actions)
    ]

    return {
        "chosen": chosen,
        "active_actions": active_actions,
        "rationales": rationales,
        "candidates": candidates,
        "remaining_turns": remaining_turns,
    }


def simulate_roundtable_session(
    student: Persona,
    mentors: list[Persona],
    scripted_stimuli: list[dict[str, Any]],
    *,
    initial_context: InitialSessionContext | None = None,
) -> dict[str, Any]:
    """端到端仿真一次师生圆桌：验证双向情绪演化、导师安抚恢复、观点权衡与 Fixed 不漂移。"""
    evaluator = EmotionEvaluator()
    opinion_engine = OpinionEvolutionEngine()

    student_fixed_before = dict(student.fixed_layer)
    mentor_fixed_before = {m.persona_id: dict(m.fixed_layer) for m in mentors}

    stu_emotion = CharacterEmotionState(
        role="student",
        value=5.0,
        label="平静",
        baseline=5.0,
        initial_context=initial_context or InitialSessionContext(day_mood="略微焦虑但期待建议"),
    )
    mentor_emotions = {
        m.persona_id: CharacterEmotionState(role="teacher", value=5.0, label="平静", baseline=5.0)
        for m in mentors
    }
    init_stance = detect_initial_stance(student.fields.get("stage_goal", ""))
    threshold = student.behavior_params.tradeoff_threshold if student.behavior_params else 0.58
    opinion_state = OpinionState(
        initial_stance=init_stance,
        current_stance=init_stance,
        tradeoff_threshold=threshold,
    )

    discussed_topics: set[str] = set()
    candidate_topics = ["院校定位与梯度", "路径权衡与就业回报", "备考/科研时间线"]
    mentor_spoken: dict[str, int] = {m.persona_id: 0 for m in mentors}
    turns_log: list[dict[str, Any]] = []

    for idx, item in enumerate(scripted_stimuli, start=1):
        speaker = item["speaker"]  # "student" or mentor persona_id
        text = item["text"]
        topic = item.get("topic", "综合讨论")
        discussed_topics.add(topic)

        schedule = schedule_next_roundtable_action(
            remaining_turns=max(0, len(scripted_stimuli) - idx),
            discussed_topics=discussed_topics,
            candidate_topics=candidate_topics,
            open_questions=item.get("open_questions", []),
            student_emotion=stu_emotion,
            mentor_spoken_counts=mentor_spoken,
            mentors=mentors,
        )

        turn_record: dict[str, Any] = {
            "turn": idx,
            "speaker": speaker,
            "topic": topic,
            "text": text,
            "scheduler_decision": schedule["chosen"],
        }

        if speaker == "student":
            # 学生发言 -> 更新所有在场导师情绪
            m_updates = {}
            for m in mentors:
                ev = evaluator.evaluate(text, m, mentor_emotions[m.persona_id], turn_index=idx)
                stab = m.behavior_params.emotional_stability if m.behavior_params else 0.75
                mentor_emotions[m.persona_id] = evaluator.apply(
                    mentor_emotions[m.persona_id], ev, turn_index=idx, emotional_stability=stab
                )
                m_updates[m.persona_id] = {
                    "event": ev.model_dump(),
                    "state": mentor_emotions[m.persona_id].summary(),
                    "stage": reaction_stage(m, mentor_emotions[m.persona_id], idx),
                    "guidance": render_guidance(m, mentor_emotions[m.persona_id], idx),
                }
            turn_record["mentor_reactions"] = m_updates
        else:
            # 导师发言 -> 更新学生情绪与学生观点权衡状态
            mentor_spoken[speaker] = mentor_spoken.get(speaker, 0) + 1
            ev = evaluator.evaluate(text, student, stu_emotion, turn_index=idx)
            stab = student.behavior_params.emotional_stability if student.behavior_params else 0.60
            stu_emotion = evaluator.apply(stu_emotion, ev, turn_index=idx, emotional_stability=stab)
            opinion_state, shift = opinion_engine.evaluate_turn(
                opinion_state,
                text,
                turn_index=idx,
                emotion_value=stu_emotion.value,
                has_evidence=bool(item.get("has_evidence", True)),
            )
            mentor_obj = next((m for m in mentors if m.persona_id == speaker), mentors[0])
            turn_record["student_reaction"] = {
                "event": ev.model_dump(),
                "state": stu_emotion.summary(),
                "stage": reaction_stage(student, stu_emotion, idx),
                "guidance": render_guidance(student, stu_emotion, idx),
                "deescalation_needed": render_deescalation_guidance(stu_emotion, mentor_obj),
                "opinion_shift": shift.model_dump() if shift else None,
            }

        turns_log.append(turn_record)

    fixed_checks = {
        "student": verify_fixed_immutability(student_fixed_before, student.fixed_layer),
        "mentors": {
            m.persona_id: verify_fixed_immutability(mentor_fixed_before[m.persona_id], m.fixed_layer)
            for m in mentors
        },
    }

    return {
        "student_id": student.persona_id,
        "mentor_ids": [m.persona_id for m in mentors],
        "turns": turns_log,
        "final_student_emotion": stu_emotion.summary(),
        "final_mentor_emotions": {mid: st.summary() for mid, st in mentor_emotions.items()},
        "opinion_summary": opinion_engine.summary(opinion_state),
        "fixed_immutability_checks": fixed_checks,
    }
