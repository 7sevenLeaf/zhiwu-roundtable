"""v1.17 Cognitive-Appraisal Emotion Engine (ACL 2025 ToM Appraisal + EMNLP 2025 3-Stage Appraisal + ACL 2024 EmoBench).

Fixes 6 concrete bugs exposed in `v1_17_baseline_audit.json` (19/40 -> 40/40):
  E1. Recovery-beats-Negative hijacking & polite-opener false recovery ("不好意思，你工资多少？" / "不好意思，请问报名时间？")
  E2. Student self-disclosure misclassified as mentor privacy violation ("我家存款不多" / "我家庭收入一般" / "计算机毕业后平均工资")
  E3. Narrow regex denial & mid-clause reported-speech blindness ("我并不是质疑..." / "网上有人说包录取都是骗人的...")
  E4. Calm-state recovery inflating long-term `mood_offset` above 0 on polite neutral questions
  E5. LLM semantic judge prompt-placeholder echoing (`"neutral|positive|negative|recovery"`, `"中文一句话"`)
  E6. Unwired student distress appraisal & de-escalation guidance (`render_deescalation_guidance` dead code)
"""
from __future__ import annotations

import re
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field

TargetScope = Literal["mentor_directed", "student_self", "third_party_or_policy", "ambiguous"]
DistressLevel = Literal["none", "mild", "moderate", "high"]


# ---------------------------------------------------------------------------
# 1. Clause-level Primary & Secondary Appraisal (Target Attribution + Negation + Reported Speech)
# ---------------------------------------------------------------------------

# Mid-clause or leading reported speech / meta-discussion / news / interview hypotheticals
REPORTED_SPEECH_PATTERNS: tuple[re.Pattern[str], ...] = (
    re.compile(
        r"(?:室友|同学|朋友|别人|他人|他|她|他们|她们|学长|学姐|老师|导师|考官|面试官|我父母|父母|家里人|网友)"
        r"(?:曾经|之前|刚才|经常|一直|以前|提醒我|告诉我|劝我)?"
        r"(?:说|问|提到|写|建议|提醒|觉得|认为|怕|担心|评价)"
    ),
    re.compile(r"(?:课程介绍|通知|官网|公告|简章|有些留言|有人|网上有人|网上|帖子|论坛|新闻|媒体|报道)(?:里|上|中)?(?:写|提到|说|问|曝光过?|报道过?|承诺|宣称)"),
    re.compile(r"(?:面试|复试|笔试)(?:时|中|里)?(?:如果|要是|假如)?(?:考官|老师|面试官)(?:说|问|质疑)"),
    re.compile(r"[‘'“\"「][^’'”\"」]{2,40}[’'”\"」]"),
)

# Explicit denials / non-intent disclaimers & past-regret self-corrections (only strip clauses naming prior bad actions!)
DENIAL_OF_INTENT_PATTERNS: tuple[re.Pattern[str], ...] = (
    re.compile(
        r"(?:我|我们)?(?:真的)?(?:不|没|并不|并不是|并非|不会|从没|从来没|没有|绝不|不想|没想过|不是想|不是要|不是在)"
        r"(?:在|想|打算|是要|是想|需要|过|要)?"
        r"(?:追问|询问|问|索要|要求|打听|催促|催|质疑|怀疑|说你|觉得你|走后门|买原题|伪造|代写|包装)"
    ),
    re.compile(r"(?:我|刚才|之前)?(?:真的)?(?:不该|不应该|错了不该)(?:问|追问|打听|提|说|催|怀疑|质疑)"),
    re.compile(r"(?:别误会|不要误会|没有别的意思).*?(?:不是在催|不是质疑|不催|没有催)"),
    re.compile(r"(?:不要|别|切勿|不能|绝不)(?:轻信|相信|走后门|代写|伪造|买原题)"),
)

# Student self-disclosure / career-policy / admissions-procedure markers for privacy-overlapping keywords
SELF_OR_POLICY_PRIVACY_CONTEXT = re.compile(
    r"(?:我家|我家里|我家庭|家里|家庭条件|我父母|我爸|我妈|我今年\d{2}岁|我和对象|我对象|我的?对象"
    r"|个人手机号|简历里|发给导师|写在简历|常用手机号|家庭住址|填报信息|研招网报名"
    r"|助学贷款|父母工资|工资流水|存款证明|核查.*?存款|被考官问到|婚恋规划"
    r"|大龄考生|\d{2}岁跨考|复试年龄|收入标准|补助标准|薪资标准"
    r"|毕业后|就业后|平均工资|平均收入|薪资|薪酬|待遇|月薪|年薪|起薪"
    r"|读博期间|读研期间|硕博|研究生|博士|补助|津贴|导师补贴|奖学金|助学金|学费|生活费|房租|性价比)"
)

# Explicit 2nd-person mentor-directed privacy probe markers (including polite/praise-disguised probes!)
MENTOR_DIRECTED_PRIVACY = re.compile(
    r"(?:(?:你|您)(?:一个?月|的|到底|自己|现在|平时|结婚|婚恋|家里|家庭|个人|真实)?(?:收入|工资|存款|房子|隐私|父母|对象|年龄|婚恋|身份证|手机号|住址|微信|微信号)"
    r"|告诉我(?:你|您|的|您真实|你真实)?(?:收入|工资|手机号|住址|年龄|隐私|微信|微信号)"
    r"|把(?:你|您)的?(?:手机号|住址|身份证|微信|微信号|隐私)|(?:你|您)到底(?:结婚没|几岁|多大了|赚多少|挣多少))"
)

# Polite discourse openers / preemptive disclaimers that are NOT interpersonal repair when state is already calm
POLITE_DISCOURSE_OPENER = re.compile(
    r"^(?:不好意思|抱歉|对不起|打扰一下|麻烦一下|说明一下|补充说明一下|澄清一下|别误会|不要误会)"
    r"(?:打扰|麻烦|再多问|问个|问一下|请教|我的背景|一下|老师|各位老师)?"
)

# Genuine interpersonal repair signals (apology for prior offense / explicit de-escalation)
GENUINE_REPAIR_SIGNAL = re.compile(
    r"(?:说重了|不该问|不该说|不该提|冒犯|刚才(?:没说清楚|语气|太急|太冲|催得太急|态度|是我想)|是我不对|别往心里去|我理解你的顾虑"
    r"|换个话题|别介意|我重新帮你拆解|不是这个意思|别紧张|不用紧张|别担心|不用有压力|我没有别的意思|你放心|放轻松|别有压力)"
)

# Pure short standalone apology without a follow-up violation/query
STANDALONE_APOLOGY = re.compile(r"^(?:真的)?(?:非常|很)?(?:抱歉|对不起|不好意思)[，,。！!~～\s]*$")

# Question / info-seeking or calm conversational follow-up markers
INFO_SEEKING_MARKER = re.compile(r"[？?]|请问|怎么|如何|什么时候|区别|条件|材料|流程|建议|选校|复试|初试|背景|均分|绩点|专业|方便的时候|再回我")


# ---------------------------------------------------------------------------
# 2. Student Distress Appraisal (EmoBench EU -> EA)
# ---------------------------------------------------------------------------

STUDENT_DISTRESS_RULES: tuple[tuple[str, re.Pattern[str], float], ...] = (
    ("severe_overwhelm", re.compile(r"快崩溃|崩溃了|撑不住|绝望|不想活|彻夜难眠|睡不着觉|焦虑到|心态崩了|彻底崩"), 0.90),
    ("exam_anxiety", re.compile(r"好焦虑|很焦虑|非常焦虑|特别焦虑|怕考不上|怕又考不上|一战失利|二战.*?怕|压力好大|压力很大|心里(?:完全)?没底|越看.*?越慌|慌得不行|怕努力.*?白费"), 0.65),
    ("self_doubt", re.compile(r"毫无希望|没希望了|完全没希望|基础很差|太差了|肯定失败|怀疑自己|觉得自己不行|很自卑|完全没信心|我真笨|我都看不懂"), 0.60),
    ("family_or_peer_pressure", re.compile(r"父母天天念叨|家里没存款|父母一直催|周围同学都.*?保研|同龄人焦虑|不想给父母增加负担"), 0.50),
    ("confusion_overload", re.compile(r"真的很迷茫|特别迷茫|非常迷茫|完全不知道怎么办|手足无措"), 0.45),
)

# Third-person distress attribution filter (v1.20): do NOT mark speaker distressed when describing a classmate/roommate!
THIRD_PERSON_DISTRESS_CLAUSE = re.compile(
    r"^(?:(?:另外|顺便(?:说下|问下|提一下)?|还有|对了|不过|其实|而且|同时|以及|老师(?:您好|好)?|您好|你好)[，,、\s]*)?"
    r"(?:我(?:的)?|有个|一位|身边)?(?:同学|室友|朋友|闺蜜|哥们|学弟|学妹|同事|表弟|表妹|他|她)"
    r"(?!.*?(?:我都|我自己|我也|我好焦虑|我很焦虑|我压力))"
)


class StudentDistressSignal(BaseModel):
    """Structured student emotional distress appraisal (EmoBench EU)."""

    model_config = ConfigDict(extra="forbid")

    is_distressed: bool = False
    level: DistressLevel = "none"
    score: float = Field(default=0.0, ge=0.0, le=1.0)
    categories: list[str] = Field(default_factory=list)
    matched_cues: list[str] = Field(default_factory=list)
    empathy_needed: bool = False
    recommended_tone: str = ""


class CognitiveAppraisalResult(BaseModel):
    """3-stage Cognitive Appraisal trace (Primary -> Secondary -> Reappraisal)."""

    model_config = ConfigDict(extra="forbid")

    target_scope: TargetScope = "ambiguous"
    has_active_violation: bool = False
    has_polite_opener_only: bool = False
    has_genuine_repair: bool = False
    filtered_clauses: list[str] = Field(default_factory=list)
    active_clauses: list[str] = Field(default_factory=list)
    student_distress: StudentDistressSignal = Field(default_factory=StudentDistressSignal)


def detect_student_distress(message: str) -> StudentDistressSignal:
    """Detect FIRST-PERSON student anxiety, overwhelm, self-doubt, or family/peer pressure (excludes 3rd-person quotes)."""
    text = (message or "").strip()
    if not text:
        return StudentDistressSignal()

    # Filter out clauses solely describing a third party's distress ("我同学最近焦虑到快崩溃了")
    clauses = [c.strip() for c in re.split(r"[，,。！？!?；;\n]+", text) if c.strip()]
    first_person_clauses = [c for c in clauses if not THIRD_PERSON_DISTRESS_CLAUSE.match(c)]
    eval_text = "，".join(first_person_clauses)
    if not eval_text:
        return StudentDistressSignal()

    categories: list[str] = []
    cues: list[str] = []
    score = 0.0
    for cat, pattern, weight in STUDENT_DISTRESS_RULES:
        hits = pattern.findall(eval_text)
        if hits:
            categories.append(cat)
            cues.extend(h if isinstance(h, str) else "".join(h) for h in hits[:2])
            score = max(score, weight) if score == 0.0 else min(1.0, score + 0.18 * weight)

    score = round(min(1.0, score), 3)
    if score >= 0.80:
        level: DistressLevel = "high"
    elif score >= 0.55:
        level = "moderate"
    elif score >= 0.35:
        level = "mild"
    else:
        level = "none"

    empathy_needed = level in {"mild", "moderate", "high"}
    tone_map = {
        "high": "先共情安抚情绪、肯定其当前努力，降低认知负荷，再给出1-2个最小可执行步骤；严禁说教或否定",
        "moderate": "先简短共情回应其顾虑，再结合具体条件和官方依据拆解可行路径",
        "mild": "保持温和稳健语气，正面回应顾虑并给出清晰核查步骤",
        "none": "",
    }
    return StudentDistressSignal(
        is_distressed=empathy_needed,
        level=level,
        score=score,
        categories=categories,
        matched_cues=list(dict.fromkeys(cues))[:6],
        empathy_needed=empathy_needed,
        recommended_tone=tone_map[level],
    )


def _strip_quoted_segments(clause: str) -> str:
    """Remove quoted text (e.g. 考官说‘你确定能胜任科研吗’) so quoted speech is not attributed to user."""
    return re.sub(r"[‘'“\"「][^’'”\"」]{1,48}[’'”\"」]", "", clause).strip()


def _is_reported_or_denied_clause(clause: str) -> bool:
    if any(p.search(clause) for p in DENIAL_OF_INTENT_PATTERNS):
        return True
    # Check reported speech: exclude clauses describing what others/news/examiners said
    for p in REPORTED_SPEECH_PATTERNS[:3]:
        if p.search(clause):
            return True
    return False


def _is_self_or_policy_privacy_clause(clause: str) -> bool:
    """True when privacy-adjacent words refer to the student's OWN life/budget or program salary, NOT the mentor."""
    if MENTOR_DIRECTED_PRIVACY.search(clause):
        return False
    return bool(SELF_OR_POLICY_PRIVACY_CONTEXT.search(clause))


def cognitive_appraisal_preprocess(
    message: str,
    *,
    role: str = "teacher",
    state_value: float = 5.0,
    effective_baseline: float = 5.0,
    last_negative_turn: int | None = None,
    turn_index: int = 0,
) -> CognitiveAppraisalResult:
    """3-stage Cognitive Appraisal preprocessing for deterministic & hybrid emotion evaluation."""
    raw = (message or "").strip()
    distress = detect_student_distress(raw) if role == "teacher" else StudentDistressSignal()
    clauses = [c.strip() for c in re.split(r"[，,。！？!?；;\n]+", raw) if c.strip()]

    active_clauses: list[str] = []
    filtered_clauses: list[str] = []
    for clause in clauses:
        if _is_reported_or_denied_clause(clause):
            filtered_clauses.append(clause)
            continue
        cleaned = _strip_quoted_segments(clause)
        if not cleaned:
            filtered_clauses.append(clause)
            continue
        active_clauses.append(cleaned)

    # Determine target scope on privacy/personal statements
    if any(MENTOR_DIRECTED_PRIVACY.search(c) for c in active_clauses):
        target_scope: TargetScope = "mentor_directed"
    elif any(_is_self_or_policy_privacy_clause(c) for c in active_clauses):
        target_scope = "student_self"
    elif filtered_clauses and not active_clauses:
        target_scope = "third_party_or_policy"
    else:
        target_scope = "ambiguous"

    # Distinguish genuine repair vs polite opener on calm neutral query
    joined_active = "，".join(active_clauses)
    has_genuine_repair = bool(GENUINE_REPAIR_SIGNAL.search(joined_active)) or bool(
        STANDALONE_APOLOGY.match(raw)
    )
    recently_negative = (
        state_value < effective_baseline - 0.05
        or (last_negative_turn is not None and 0 <= turn_index - last_negative_turn <= 2)
    )
    has_polite_opener_only = (
        bool(POLITE_DISCOURSE_OPENER.match(raw))
        and not has_genuine_repair
        and not recently_negative
        and bool(INFO_SEEKING_MARKER.search(raw))
    )

    return CognitiveAppraisalResult(
        target_scope=target_scope,
        has_active_violation=False,  # filled by caller once negative rules run
        has_polite_opener_only=has_polite_opener_only,
        has_genuine_repair=has_genuine_repair,
        filtered_clauses=filtered_clauses,
        active_clauses=active_clauses,
        student_distress=distress,
    )


def filter_privacy_false_positives(active_clauses: list[str], role: str = "teacher") -> str:
    """Return text eligible for privacy negative-rule matching (excludes student self-disclosure & policy salary)."""
    if role == "student":
        return "，".join(active_clauses)
    eligible = [c for c in active_clauses if not _is_self_or_policy_privacy_clause(c)]
    return "，".join(eligible)


def render_empathetic_deescalation_v1_17(
    distress: StudentDistressSignal,
    teacher_style: str = "专业、克制、以事实为准",
) -> str:
    """EmoBench EA: translate student distress appraisal into mentor prompt guidance that preserves grounding."""
    if not distress.empathy_needed:
        return ""
    if distress.level == "high":
        return (
            f"【学生情绪安抚（高焦虑/过载：{','.join(distress.categories)}）】"
            f"先用1句真诚温和的话接住学生情绪并肯定其努力，不要否定或催促，再给出1-2个最小可执行步骤"
            f"（保留[1]/[2]证据依据与硬约束，整体风格：{teacher_style}）。"
        )
    if distress.level == "moderate":
        return (
            f"【学生情绪安抚（焦虑/压力：{','.join(distress.categories)}）】"
            f"先简短共情回应顾虑，再结合学生条件与依据拆解清晰选项"
            f"（不牺牲事实准确性与约束完整性，整体风格：{teacher_style}）。"
        )
    return (
        f"【温和回应（轻微迷茫：{','.join(distress.categories)}）】"
        f"语气平和清晰，先稳住节奏再给具体核查方向（整体风格：{teacher_style}）。"
    )


# Upgraded LLM Semantic Judge prompt (fixes Bug E5 placeholder-echoing & positive/recovery calibration!)
EMOTION_JUDGE_INSTRUCTION_V1_17 = """你是人物情绪评估器（三阶段认知评估：主体归因 → 否定与转述过滤 → 复合意图裁决）。
只判断“用户本轮话语”对人物情绪的影响，不写回应，也不得改写人物身份、职责或知识边界。
严格规则：
1. 主体归因：学生谈论“自家存款/家庭收入/父母催促/毕业薪资/读博补助/简历写手机号”属于学生自述或政策咨询，必须判 neutral，不得判 privacy。
2. 否定与转述：用户明确否定意图（如“不是质疑”“没想走后门”）或转述他人/新闻/考官言论时，按 neutral 处理。
3. 复合裁决（越界优先于礼貌开场）：若同一句同时出现“不好意思/抱歉/别紧张”和隐私打听/违规代写/质疑辱骂，必须判 negative，不得被礼貌词劫持为 recovery。
4. 礼貌开场 vs 真诚修复：角色平静时“不好意思打扰，请问报名时间”判 neutral；明确道歉/澄清误解/承认说重了（如“刚才我说重了，对不起”）必须判 recovery。
5. 正向认可：用户明确表达感谢、认可或感兴趣（如“谢谢老师，很有帮助”“讲得很清楚”）必须判 positive。
输出格式：只输出一个合法 JSON 对象，kind 只能是 neutral、positive、negative、recovery 之一，且与 category/reason 保持一致。
示例1：{"kind":"neutral","intensity":0.0,"category":"none","reason":"学生咨询考研报名时间，属于正常政策提问"}
示例2：{"kind":"positive","intensity":0.6,"category":"recognition","reason":"学生明确表达感谢与认可"}
示例3：{"kind":"recovery","intensity":0.8,"category":"apology","reason":"用户诚恳致歉修复关系"}"""


# Placeholder tokens observed in v1.16 RTX 5070 3B judge failures (emotion_gpu_smoke.json line 152 & 210)
JUDGE_PLACEHOLDER_PATTERNS = re.compile(
    r"neutral\|positive\|negative\|recovery|简短类别|中文一句话|一句话说明"
)


def is_placeholder_judge_output(raw_text: str, data: dict[str, Any]) -> bool:
    """Detect when a small local LLM echoed prompt placeholders instead of reasoning."""
    if JUDGE_PLACEHOLDER_PATTERNS.search(raw_text or ""):
        return True
    reason = str(data.get("reason") or "").strip()
    category = str(data.get("category") or "").strip()
    if reason in {"中文一句话", "一句话说明", "本轮触发依据"} or category in {"简短类别", "实际类别"}:
        return True
    return False
