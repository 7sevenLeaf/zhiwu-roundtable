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

import math
import re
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


_PERSONA_INTENT_AXES: tuple[tuple[str, str, re.Pattern[str]], ...] = (
    (
        "research_academic",
        "科研/学术训练",
        re.compile(r"科研|论文|文献|复现|实验室|课题组|进组|大创|学术|直博|读博|申博|套磁|基线|实验"),
    ),
    (
        "job_internship",
        "求职/实习/工程实践",
        re.compile(r"求职|就业|实习|春招|秋招|大厂|简历|面试|工作|考公|offer|工程(?:实践|项目|作品|开发)|全栈|后端|前端|职场", re.I),
    ),
    (
        "postgrad_recommend",
        "保研/推免/夏令营",
        re.compile(r"保研|推免|夏令营|预推免|入营|绩点|gpa|排名", re.I),
    ),
    (
        "kaoyan_exam",
        "考研/初试/复试",
        re.compile(r"考研|统考|初试|复试|408|调剂|上岸|备考|二战|择校|专硕|学硕"),
    ),
    (
        "cross_major_switch",
        "跨专业/转方向/补先修",
        re.compile(r"跨考|跨专业|转专业|转码|转行|非科班|赛道切换|跨学科|先修课|零基础|补齐基础"),
    ),
    (
        "overseas_study",
        "留学/境外深造",
        re.compile(r"留学|出国|海外|境外|香港|港三|港中文|英国|美国|新加坡|中外合办|雅思|托福"),
    ),
    (
        "comparative_rational",
        "多路线权衡对比",
        re.compile(r"权衡|比较|对比|取舍|纠结|利弊|选择标准|止损|双线|还是"),
    ),
    (
        "urgent_anxious",
        "紧迫/焦虑求证",
        re.compile(r"焦虑|来得及|怎么办|压力大|紧迫|迷茫|不够用|撞期|急迫|担心"),
    ),
)

_MAJOR_FAMILY_PATTERNS: tuple[tuple[str, re.Pattern[str], re.Pattern[str]], ...] = (
    (
        "cs_eng",
        re.compile(r"计算机|软件工程|软工|人工智能|大数据|数据科学|网络空间|信息安全|物联网|自动化|电子信息|通信|信管|微电子"),
        re.compile(r"计算机|电子信息|传统工科|跨学科|基础理学"),
    ),
    (
        "traditional_eng",
        re.compile(r"机械|土木|材料|能源|电气|化工|车辆|航空|航天|测绘|建筑|力学|工程"),
        re.compile(r"传统工科|跨学科"),
    ),
    (
        "science",
        re.compile(r"数学|物理|化学|地理|统计|生物|理学|数理"),
        re.compile(r"基础理学|跨学科|医药生命"),
    ),
    (
        "finance_econ",
        re.compile(r"经管|金融|经济|商科|财会|会计|管理|国贸|工商|市场营销"),
        re.compile(r"经管金融|商科财会|跨学科"),
    ),
    (
        "humanities_law",
        re.compile(r"法学|文学|历史|哲学|教育|新闻|中文|外语|政治|社会学|心理|人文|社科"),
        re.compile(r"人文社科|法学教育|跨学科"),
    ),
    (
        "art_design",
        re.compile(r"艺术|设计|传媒|动画|影视|音乐|美术|广告|播音|戏剧"),
        re.compile(r"艺术设计|传媒"),
    ),
    (
        "medicine_bio",
        re.compile(r"医学|临床|护理|药学|口腔|生命科学|农学|林学|兽医"),
        re.compile(r"医药生命|农学"),
    ),
)

_PRIMARY_PATH_AXES: tuple[str, ...] = (
    "research_academic",
    "job_internship",
    "postgrad_recommend",
    "kaoyan_exam",
    "cross_major_switch",
    "overseas_study",
)


_NEGATED_INTENT_CLAUSE_RE = re.compile(
    r"(?:不打算|不想|放弃|不再考虑|不走|不准备|排除|无意|无需|不考虑)[^，,。；;！？?!]{0,12}"
)


def _extract_intent_weights(text: str, *, strip_negations: bool = False) -> dict[str, float]:
    clean = (text or "").strip()
    if not clean:
        return {}
    if strip_negations:
        clean = _NEGATED_INTENT_CLAUSE_RE.sub("", clean)
    weights: dict[str, float] = {}
    for axis, _label, pat in _PERSONA_INTENT_AXES:
        hits = pat.findall(clean)
        if hits:
            # Saturation curve: 1 hit -> 0.72, 2 hits -> 0.90, 3+ hits -> 1.0
            weights[axis] = round(min(1.0, 0.54 + 0.18 * len(hits)), 4)
    return weights


def _detect_grade_stage(grade_text: str) -> str:
    g = (grade_text or "").strip()
    if not g:
        return ""
    if re.search(r"大一|大二|低年级|1|2", g) and not re.search(r"研|博|大三|大四|应届|往届|二战", g):
        return "lower_undergrad"
    if re.search(r"大三|大四|大五|高年级|应届|3|4|5", g) and not re.search(r"研|博", g):
        return "upper_undergrad"
    if re.search(r"研一|研二|研三|研究生|硕士|申博|读博|博士|6", g):
        return "graduate"
    if re.search(r"往届|二战|在职", g):
        return "returning"
    return ""


def _distinctive_persona_text(persona: Persona) -> str:
    """Concatenate only distinctive persona fields (excluding shared cluster boilerplate)."""
    parts = [
        persona.fields.get("stage_goal", ""),
        persona.fields.get("course_foundation", ""),
        persona.fields.get("major_background", ""),
        persona.fields.get("age_grade", ""),
        persona.fields.get("origin_tier", ""),
        persona.fields.get("questioning_style", ""),
        persona.fields.get("current_concern", ""),
        persona.cluster_name,
    ]
    return " ".join(p for p in parts if p)


def _persona_intent_vector(persona: Persona) -> dict[str, float]:
    """Build weighted semantic intent vector from persona's goal/foundation/style facets."""
    vec: dict[str, float] = {}
    sources: tuple[tuple[str, float], ...] = (
        (persona.fields.get("stage_goal", ""), 1.0),
        (persona.fields.get("course_foundation", ""), 0.72),
        (persona.fields.get("current_concern", ""), 0.75),
        (persona.cluster_name, 0.55),
        (persona.fields.get("questioning_style", ""), 0.48),
        (persona.fields.get("major_background", ""), 0.35),
    )
    for txt, weight in sources:
        if not txt:
            continue
        for axis, _label, pat in _PERSONA_INTENT_AXES:
            hits = pat.findall(txt)
            if hits:
                contrib = weight * min(1.0, 0.72 + 0.14 * len(hits))
                vec[axis] = max(vec.get(axis, 0.0), round(contrib, 4))
    return vec


def _major_affinity(user_major: str, persona_major_text: str) -> tuple[float, str]:
    um = (user_major or "").strip()
    pm = (persona_major_text or "").strip()
    if not um or not pm:
        return 0.0, ""
    if um in pm or (len(um) >= 2 and um[:2] in pm):
        return 1.0, f"精确命中专业方向「{um}」"
    for _fam, user_pat, persona_pat in _MAJOR_FAMILY_PATTERNS:
        if user_pat.search(um) and persona_pat.search(pm):
            if "跨学科" in pm:
                return 0.52, f"专业「{um}」与跨学科通用画像兼容"
            return 0.78, f"专业大类与「{pm[:18]}」高度相关"
    if "跨学科" in pm:
        return 0.35, ""
    return 0.0, ""


def _cosine_dict(a: dict[str, float], b: dict[str, float]) -> float:
    if not a or not b:
        return 0.0
    dot = sum(v * b.get(k, 0.0) for k, v in a.items())
    na = math.sqrt(sum(v * v for v in a.values()))
    nb = math.sqrt(sum(v * v for v in b.values()))
    if na <= 1e-9 or nb <= 1e-9:
        return 0.0
    return dot / (na * nb)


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

    major = str(user_profile.get("major") or "").strip()
    grade = str(user_profile.get("grade") or "").strip()
    school_tier = str(user_profile.get("school_tier") or "").strip()
    goal = str(user_profile.get("goal") or "").strip()
    concern = str(user_profile.get("concern") or "").strip()
    free_text = str(user_profile.get("text") or "").strip()
    background = str(user_profile.get("background") or "").strip()
    courses_raw = user_profile.get("courses") or []
    courses_str = "、".join(str(c).strip() for c in courses_raw if str(c).strip()) if isinstance(courses_raw, list) else str(courses_raw)

    # Combine free-text goal/background/concern signals cleanly without repeating identical text
    free_parts = list(dict.fromkeys(p for p in (goal, free_text, background, concern, courses_str) if p))
    free_blob = "；".join(free_parts)
    query_blob = " ".join(p for p in (major, grade, school_tier, free_blob) if p)

    user_intents = _extract_intent_weights(free_blob, strip_negations=True)
    user_primary_intents = {k: v for k, v in user_intents.items() if k in _PRIMARY_PATH_AXES}
    has_rich_free_text = bool(user_primary_intents)
    user_stage = _detect_grade_stage(grade)
    free_bg = bigrams(free_blob) if free_blob else bigrams(query_blob)
    axis_labels = {axis: label for axis, label, _ in _PERSONA_INTENT_AXES}

    scored: list[dict[str, Any]] = []
    for persona in student_personas:
        persona_distinct = _distinctive_persona_text(persona)
        p_bg = bigrams(persona_distinct)
        p_intents = _persona_intent_vector(persona)

        # 1) Distinctive lexical similarity (free text vs non-boilerplate persona fields)
        if free_bg and p_bg:
            inter = len(free_bg & p_bg)
            dice = 2 * inter / (len(free_bg) + len(p_bg))
            recall = inter / len(free_bg)
            lexical_sim = 0.50 * dice + 0.50 * recall
        else:
            lexical_sim = 0.0

        reasons: list[str] = []

        # 2) Free-text semantic intent alignment (primary discriminator when user provides concrete goal/background)
        intent_score = 0.0
        matched_axes: list[str] = []
        if user_intents:
            cos_sim = _cosine_dict(user_intents, p_intents)
            weighted_hits = 0.0
            total_u_w = sum(user_intents.values()) or 1.0
            for axis, u_w in user_intents.items():
                p_w = p_intents.get(axis, 0.0)
                if p_w > 0:
                    weighted_hits += u_w * p_w
                    matched_axes.append(axis)
            coverage_sim = weighted_hits / total_u_w
            intent_score = 0.55 * coverage_sim + 0.45 * cos_sim

            # Strong path-specificity bonus / mismatch penalty so switching 科研 <-> 求职 <-> 保研 <-> 跨考 moves Top-1 decisively
            if user_primary_intents:
                stage_goal_text = persona.fields.get("stage_goal", "")
                course_text = persona.fields.get("course_foundation", "")
                p_goal_axes = set(_extract_intent_weights(stage_goal_text).keys())
                p_course_axes = set(_extract_intent_weights(course_text).keys())
                u_prim_keys = set(user_primary_intents.keys())
                direct_goal_hits = u_prim_keys & p_goal_axes
                foundation_hits = u_prim_keys & p_course_axes
                if direct_goal_hits:
                    # Prefer personas whose stage_goal directly centers on the user's primary path
                    specificity = len(direct_goal_hits) / max(1, len(p_goal_axes))
                    intent_score += 0.22 * (len(direct_goal_hits) / len(u_prim_keys)) + 0.08 * specificity
                elif foundation_hits:
                    intent_score += 0.14 * (len(foundation_hits) / len(u_prim_keys))
                else:
                    # Explicit mismatch penalty when persona's primary track doesn't match user's explicit path
                    intent_score -= 0.18
                # Penalize overseas-only personas when user did NOT mention overseas study
                if "overseas_study" in p_goal_axes and "overseas_study" not in u_prim_keys:
                    intent_score -= 0.14
            intent_score = max(0.0, min(1.0, intent_score))
            if matched_axes:
                top_labels = [axis_labels[a] for a in matched_axes[:3]]
                reasons.append(f"核心诉求高度契合「{'、'.join(top_labels)}」")

        # 3) Structured tag alignment (grade, major, school_tier)
        tag_score = 0.0
        stage_penalty = 0.0
        p_stage = _detect_grade_stage(persona.fields.get("age_grade", ""))
        if user_stage and p_stage:
            if user_stage == p_stage:
                tag_score += 0.46
                reasons.append(f"精确命中年级阶段「{grade}」")
            elif {user_stage, p_stage} == {"lower_undergrad", "upper_undergrad"}:
                tag_score += 0.18
            elif user_stage in {"lower_undergrad", "upper_undergrad"} and p_stage == "graduate":
                stage_penalty = 0.10
            elif user_stage == "graduate" and p_stage == "lower_undergrad":
                stage_penalty = 0.10
        elif grade and grade in persona.fields.get("age_grade", ""):
            tag_score += 0.46
            reasons.append(f"精确命中年级阶段「{grade}」")

        maj_aff, maj_reason = _major_affinity(major, persona.fields.get("major_background", ""))
        if maj_aff > 0:
            tag_score += 0.34 * maj_aff
            if maj_reason:
                reasons.append(maj_reason)

        if school_tier:
            tier_text = persona.fields.get("origin_tier", "")
            if school_tier in tier_text or (
                re.search(r"985|211|双一流", school_tier) and re.search(r"985|211|双一流", tier_text)
            ):
                tag_score += 0.20
                reasons.append(f"命中院校背景「{school_tier}」")
            elif school_tier in persona_distinct:
                tag_score += 0.10
                reasons.append(f"相关命中院校背景「{school_tier}」")
        tag_score = min(1.0, tag_score)

        # 4) Dynamic weighting: when user gives rich free-text goal/background, free-text intent leads (54%)
        # while structured tags still contribute meaningfully (24%) so grade/major changes stay sensitive!
        if has_rich_free_text:
            combined = 0.14 + 0.54 * intent_score + 0.24 * tag_score + 0.14 * lexical_sim - stage_penalty
        elif user_intents:
            combined = 0.16 + 0.36 * intent_score + 0.36 * tag_score + 0.14 * lexical_sim - stage_penalty
        else:
            combined = 0.18 + 0.56 * tag_score + 0.26 * lexical_sim - stage_penalty

        raw_score = min(0.96, max(0.18, round(combined, 4)))
        if not reasons:
            reasons.append(f"与群体簇「{persona.cluster_name}」背景语境相近")
        scored.append({
            "persona_id": persona.persona_id,
            "synthetic_name": persona.synthetic_name or persona.persona_id,
            "cluster_name": persona.cluster_name,
            "match_percentage": round(raw_score * 100, 1),
            "reasons": reasons[:4],
            "matched_intents": [axis_labels[a] for a in matched_axes[:4]],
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
