"""v1.22.7 Real Chinese Higher-Education 7-Tier Hierarchy & Admissions Domain Realism Engine.

Provides objective, policy-grounded domain facts (NOT pre-written reply templates!) about:
  1. 7-tier Chinese university stratification (T1 清北 -> T2 华五 -> T3 985 -> T4 211/双一流
     -> T5 公办普通本科/双非一本 -> T6 民办本科/独立学院/普通二本 -> T7 高职高专/职业技术学院).
  2. Real eligibility & institutional rules:
     - Baoyan / Tuimian (推免资格: only ~433 MOE-approved universities; vocational/private colleges have NONE).
     - Master's degree authorization (职业技术学院/专科 have NO master's programs -> CANNOT "保底考本校"!).
     - Equivalent academic ability (同等学力: vocational graduates need 2+ years post-graduation OR
       统招专升本; 清北/华五/most 985 CS & SE programs DO NOT accept 同等学力 or impose core-journal + extra-exam bars).
     - Summer camp (夏令营) Bar, Pre-admission (预推免/九推), Exam (统考 408 / 一志愿保护 / 复试背景审视),
       and Advisor Outreach timing (套磁: pre-camp for 保研/申博 vs post-score-release for 考研!).
  3. Cross-tier gap diagnostics & factual critique checker for Self-Refine (Madaan et al., NeurIPS 2023).
"""
from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Any

from .query_decomposer import extract_clean_school_names

# Tier 1: 清北
TIER1_QINGBEI: frozenset[str] = frozenset({"清华大学", "北京大学"})

# Tier 2: 华五 + 国科大 + 人大
TIER2_HUAWU: frozenset[str] = frozenset({
    "复旦大学", "上海交通大学", "浙江大学", "南京大学", "中国科学技术大学",
    "中国科学院大学", "中国人民大学",
})

# Tier 3: Remaining Project-985 universities
TIER3_985: frozenset[str] = frozenset({
    "哈尔滨工业大学", "西安交通大学", "北京航空航天大学", "北京理工大学", "北京师范大学",
    "南开大学", "天津大学", "大连理工大学", "东北大学", "吉林大学", "同济大学",
    "华东师范大学", "东南大学", "厦门大学", "山东大学", "中国海洋大学", "武汉大学",
    "华中科技大学", "湖南大学", "中南大学", "中山大学", "华南理工大学", "四川大学",
    "电子科技大学", "重庆大学", "西北工业大学", "西北农林科技大学", "兰州大学",
    "中国农业大学", "中央民族大学", "国防科技大学",
})

# Tier 4: Project-211 / top 双一流 non-985
TIER4_211: frozenset[str] = frozenset({
    "北京邮电大学", "北京科技大学", "北京交通大学", "北京化工大学", "北京工业大学",
    "北京林业大学", "北京中医药大学", "北京外国语大学", "对外经济贸易大学", "中央财经大学",
    "中国政法大学", "中国传媒大学", "上海财经大学", "上海外国语大学", "上海大学", "东华大学",
    "华东理工大学", "苏州大学", "南京航空航天大学", "南京理工大学", "南京师范大学", "河海大学",
    "江南大学", "中国矿业大学", "中国药科大学", "南京农业大学", "合肥工业大学", "安徽大学",
    "福州大学", "南昌大学", "郑州大学", "武汉理工大学", "华中师范大学", "华中农业大学",
    "中南财经政法大学", "中国地质大学", "湖南师范大学", "暨南大学", "华南师范大学", "广西大学",
    "海南大学", "西南大学", "西南交通大学", "西南财经大学", "四川农业大学", "贵州大学",
    "云南大学", "西北大学", "西安电子科技大学", "陕西师范大学", "长安大学", "太原理工大学",
    "内蒙古大学", "辽宁大学", "大连海事大学", "东北师范大学", "东北林业大学", "东北农业大学",
    "哈尔滨工程大学", "延边大学", "青海大学", "宁夏大学", "新疆大学", "石河子大学",
    "西藏大学", "中国石油大学", "华北电力大学", "河北工业大学", "南方科技大学", "上海科技大学",
    "深圳大学",
})

# Tier 5: Well-known public undergrad universities with master's programs (双非强校/公办普通一本)
TIER5_PUBLIC_STRONG: frozenset[str] = frozenset({
    "杭州电子科技大学", "南京邮电大学", "重庆邮电大学", "西安邮电大学", "桂林电子科技大学",
    "广东工业大学", "浙江工业大学", "南京工业大学", "江苏大学", "燕山大学", "湘潭大学",
    "山西大学", "河北大学", "黑龙江大学", "河南大学", "首都师范大学", "上海理工大学",
    "上海海事大学", "青岛大学", "扬州大学", "宁波大学", "昆明理工大学", "长沙理工大学",
    "武汉科技大学", "福建师范大学", "东北财经大学", "江西财经大学", "浙江工商大学",
    "天津工业大学", "沈阳工业大学", "大连工业大学", "沈阳航空航天大学", "长春理工大学",
})

# Regex cues for Tier 7 (Vocational / Junior College / 高职高专) & Tier 6 (Independent / Private College)
_VOCATIONAL_RE = re.compile(
    r"职业技术学院|职业学院|高等专科学校|专科学校|医学高等专科|师范高等专科|技术学院$|大专|高职|职院|职技|技师学院|职业技术大学"
)
_PRIVATE_OR_INDEPENDENT_RE = re.compile(
    r"(?:民办|独立学院|三本)|(?:城市学院|工商学院|科技学院|信息工程学院|文理学院|经贸学院|外事学院|传媒学院|涉外经济学院|东软信息学院|锦城学院|天府学院)$"
)
_OVERSEAS_ELITE_RE = re.compile(
    r"耶鲁|哈佛|斯坦福|麻省理工|MIT|牛津|剑桥|普林斯顿|哥伦比亚大学|加州理工|CMU|卡内基梅隆|苏黎世联邦理工|帝国理工",
    re.I,
)
_EXPLICIT_UNDERGRAD_CLAIM_RE = re.compile(r"本科生|本科在读|职业本科|联办本科|专本贯通|全日制本科")
_CHEESY_COMFORT_CLICHE_RE = re.compile(
    r"挺让人担心的|不要灰心丧气|理解你现在的心情|感觉很挫败|很挫败也很迷茫|实现自己的梦想|保持良好心态|祝你好运|你并不孤单|相信自己一定可以"
)


@dataclass(frozen=True)
class UniversityTierInfo:
    tier_code: str          # T1_QINGBEI .. T7_VOCATIONAL
    tier_label: str         # Human-readable Chinese label (e.g. "高职专科/职业技术学院")
    rank: int               # 7 (top) down to 1 (vocational/junior college)
    has_baoyan: bool        # Whether the institution typically holds MOE 推免资格
    has_master_point: bool  # Whether the institution has master's programs (can serve as 本校保底)
    is_vocational: bool     # High vocational / junior college / 职业技术学院


def classify_university_tier(school_name: str, explicit_tier: str = "", raw_message: str = "") -> UniversityTierInfo:
    """Accurately classify any Chinese university / college / group into the 7-tier hierarchy."""
    s = (school_name or "").strip()
    exp = (explicit_tier or "").strip()
    claims_undergrad = bool(raw_message and _EXPLICIT_UNDERGRAD_CLAIM_RE.search(raw_message))

    # 1. Explicit vocational / junior college check ALWAYS wins over stale guesses!
    if s and _VOCATIONAL_RE.search(s):
        is_voc_uni = s.endswith("职业技术大学")
        if is_voc_uni:
            label = "职业本科（无传统985/211保研体系）"
            rank = 2
        elif claims_undergrad:
            label = "职业技术学院本科/联办本科（须核实学信网全日制本科学历与学位证）"
            rank = 2
        else:
            label = "高职专科/职业技术学院"
            rank = 1
        return UniversityTierInfo(
            tier_code="T7_VOCATIONAL",
            tier_label=label,
            rank=rank,
            has_baoyan=False,
            has_master_point=False,
            is_vocational=True,
        )
    if exp and re.search(r"大专|专科|高职|职院|职业技术", exp):
        return UniversityTierInfo(
            tier_code="T7_VOCATIONAL",
            tier_label="高职专科/职业技术学院",
            rank=1,
            has_baoyan=False,
            has_master_point=False,
            is_vocational=True,
        )

    # 2. Named university / target tier group lookup
    if s in TIER1_QINGBEI or s == "清北":
        return UniversityTierInfo("T1_QINGBEI", "清北（顶尖C9）", 7, True, True, False)
    if s in TIER2_HUAWU or s in {"华五", "C9"}:
        return UniversityTierInfo("T2_HUAWU", "华五/顶尖985", 6, True, True, False)
    if s in TIER3_985 or exp == "985" or s in {"中坚九校", "中坚985", "顶尖985", "985"}:
        return UniversityTierInfo("T3_985", "985高校", 5, True, True, False)
    if s in TIER4_211 or exp in {"211", "双一流"} or s in {"两电一邮", "211", "双一流"}:
        return UniversityTierInfo("T4_211", "211/双一流", 4, True, True, False)
    if s in TIER5_PUBLIC_STRONG or exp in {"双非一本", "一本"}:
        return UniversityTierInfo("T5_PUBLIC_UNDERGRAD", "公办普通本科（双非一本）", 3, True, True, False)
    if (s and _PRIVATE_OR_INDEPENDENT_RE.search(s)) or exp in {"民办", "民办本科", "独立学院", "二本", "三本"}:
        return UniversityTierInfo("T6_PRIVATE_ERBEN", "普通二本/民办或独立学院", 2, False, False, False)
    if s and s.endswith("学院") and "大学" not in s:
        # Regional "XX学院" (non-985/211) -> mostly Tier 6 ordinary/local undergraduate college (usually no/tiny baoyan)
        return UniversityTierInfo("T6_LOCAL_COLLEGE", "地方普通本科院校（多无或极少推免名额）", 2, False, False, False)
    if s and s.endswith("大学"):
        return UniversityTierInfo("T5_PUBLIC_UNDERGRAD", "公办普通本科（双非）", 3, True, True, False)
    if exp == "双非":
        return UniversityTierInfo("T5_PUBLIC_UNDERGRAD", "双非本科", 3, False, True, False)

    return UniversityTierInfo("UNKNOWN", exp or "未明确层次", 3, False, False, False)


def assess_tier_gap(
    bg_school: str,
    bg_tier_str: str,
    target_schools: list[str],
    target_groups: list[str],
    raw_message: str = "",
) -> dict[str, Any]:
    """Compute realistic institutional tier gap and policy barriers between student background and target."""
    bg_info = classify_university_tier(bg_school, bg_tier_str, raw_message=raw_message)
    bg_claims_undergrad = bool(raw_message and _EXPLICIT_UNDERGRAD_CLAIM_RE.search(raw_message))

    # Determine highest target rank
    target_name = ""
    target_info = UniversityTierInfo("UNKNOWN", "目标院校", 4, True, True, False)
    if _OVERSEAS_ELITE_RE.search(raw_message or ""):
        m = _OVERSEAS_ELITE_RE.search(raw_message or "")
        target_name = m.group(0) if m else "海外顶校"
        target_info = UniversityTierInfo("T1_OVERSEAS_ELITE", "世界顶尖名校（海外）", 7, True, True, False)
    elif target_groups:
        target_name = target_groups[0]
        target_info = classify_university_tier(target_name)
    elif target_schools:
        target_name = target_schools[0]
        target_info = classify_university_tier(target_name)

    gap = target_info.rank - bg_info.rank
    if bg_info.is_vocational and target_info.rank >= 5:
        feasibility = "extreme_unrealistic_gap"
    elif gap >= 4:
        feasibility = "extreme_unrealistic_gap"
    elif gap == 3:
        feasibility = "very_steep_stretch"
    elif gap == 2:
        feasibility = "moderate_stretch"
    elif gap == 1:
        feasibility = "reasonable_upgrade"
    else:
        feasibility = "aligned_or_safe"

    return {
        "bg_school": bg_school,
        "bg_tier_code": bg_info.tier_code,
        "bg_tier_label": bg_info.tier_label,
        "bg_rank": bg_info.rank,
        "bg_has_baoyan": bg_info.has_baoyan,
        "bg_has_master_point": bg_info.has_master_point,
        "bg_is_vocational": bg_info.is_vocational,
        "bg_claims_undergrad": bg_claims_undergrad,
        "target_name": target_name,
        "target_tier_code": target_info.tier_code,
        "target_tier_label": target_info.tier_label,
        "target_rank": target_info.rank,
        "tier_gap": gap,
        "feasibility": feasibility,
    }


def build_admissions_reality_facts(
    context_memory: dict[str, Any] | None,
    raw_message: str = "",
) -> tuple[str, dict[str, Any]]:
    """Produce concise, truthful domain-reality constraints for the LLM prompt (NOT canned prose!).

    Grounded in real Chinese MOE / CHSI / Zhihu admissions dynamics:
    7-tier hierarchy, 推免资格, 同等学力 barriers, 夏令营 Bar, 统考 408 & 复试歧视链, 套磁 timing.
    """
    ctx = context_memory if isinstance(context_memory, dict) else {}
    bg_school = str(ctx.get("background_school") or "").strip()
    bg_tier = str(ctx.get("school_tier") or "").strip()
    target_schools = [str(s) for s in (ctx.get("target_schools") or []) if s]
    target_groups = [str(g) for g in (ctx.get("target_tier_groups") or []) if g]
    gpa = ctx.get("gpa")
    grade = str(ctx.get("grade_detail") or ctx.get("grade") or "").strip()

    gap_info = assess_tier_gap(bg_school, bg_tier, target_schools, target_groups, raw_message)
    rules: list[str] = []

    if gap_info["bg_is_vocational"]:
        if gap_info.get("bg_claims_undergrad"):
            rules.append(
                f"1. 真实层次与学历核查：{bg_school or '该校'}通常以高职专科为主（绝非双非一本或985/211），不具备教育部传统推免/保研资格，也没有本校硕士点；"
                "但学生明确自述为本科生（可能是联办本科或职业本科），应先提醒其确认学信网学籍是否为全日制本科毕业证+学士学位证，切勿在未核实前直接武断命令其“先考专升本”或直接按“同等学力”否定。"
            )
            rules.append(
                "2. 报考资格分流：若学信网确认是全日制本科毕业，可直接以应届本科生身份参加统考考研（无需专升本或同等学力满2年）；"
                "若实际属于高职专科层次，才须先通过统招专升本拿全日制本科，或毕业满2年以同等学力报考（清北/华五绝大多数院系不招收同等学力）。"
            )
            if gap_info["feasibility"] == "extreme_unrealistic_gap":
                rules.append(
                    f"3. 极端跨度实话：即便具备全日制本科学历，从{bg_school or '职业技术学院'}本科直接冲{gap_info['target_name'] or '顶尖名校'}（跨度{gap_info['tier_gap']}档）"
                    "在统考竞争和复试背景审视上仍处于明显劣势，单押华五风险极高。建议用数据直白对比“考研务实梯度（公办双非/特色强校）”与“出国读研（核对院校List、GPA与总预算）”两条路。"
                )
        else:
            rules.append(
                f"1. 真实层次：{bg_school or '该校'}属于{gap_info['bg_tier_label']}（绝非双非一本或985/211），"
                "不具备教育部传统推免/保研资格，也没有本校硕士点（严禁说“保底考本校”或“在复试/推免是加分项”）。"
            )
            rules.append(
                "2. 报考资格红线：高职专科须先通过统招专升本拿到全日制本科学历，或毕业满2年以“同等学力”报考；"
                "清北/华五/绝大多数985计算机与软件院系不招收同等学力，或要求核心期刊论文+复试加试两门专业课+严苛英语门槛。"
            )
            if gap_info["feasibility"] == "extreme_unrealistic_gap":
                rules.append(
                    f"3. 极端跨度实话：从{gap_info['bg_tier_label']}直接冲{gap_info['target_name'] or '顶尖名校'}（跨度{gap_info['tier_gap']}档）"
                    "在现实招生中成功概率极低（复试背景审视与名额壁垒极大）。必须坦诚泼冷水并给出务实阶梯（先专升本/先考保护一志愿且接受跨背景的公办双非硕士点，再考虑读博或工作跃迁）。"
                )
    elif gap_info["feasibility"] == "extreme_unrealistic_gap":
        rules.append(
            f"1. 院校跨度实话：{bg_school or gap_info['bg_tier_label']}属于{gap_info['bg_tier_label']}，"
            f"与{gap_info['target_name'] or '顶尖名校'}跨度达{gap_info['tier_gap']}档：对方推免占比常超70%、统考名额稀少且复试对本科背景与科研要求极高，单押风险极大。"
        )
        if not gap_info["bg_has_baoyan"]:
            rules.append("2. 推免资格提醒：该层次院校绝大多数无推免资格或名额极少，不能按985路径幻想保研/夏令营优营。")
    elif gap_info["bg_rank"] == 5 and gap_info["target_rank"] >= 6:
        # 985 -> 清北/华五 (discipline-aware: do NOT inject 计算机/软件/408 for non-CS majors!)
        student_major = str(ctx.get("target_major") or ctx.get("major") or "").strip()
        is_cs_major = (not student_major) or bool(
            re.search(r"计算机|软件|人工智能|网安|网络安全|数据科学|大数据|408|机试|CS", student_major, re.I)
        )
        if is_cs_major:
            rules.append(
                f"1. 层次定位：{bg_school or '985本科'}有推免资格与本校保底硕士点；但{gap_info['target_name'] or '清北/华五'}计算机/软件推免占比极高（常60%-85%），"
                "统考留名额极少且多考408，夏令营硬卡专业排名前5%-10%与科研/竞赛。"
            )
        else:
            rules.append(
                f"1. 层次定位：{bg_school or '985本科'}有推免资格与本校保底硕士点；但{gap_info['target_name'] or '清北/华五'}{student_major}推免占比高、"
                "统考名额紧张且初试专业课与复试综合门槛严苛，夏令营通常看重靠前专业排名与对应科研/实践成果。"
            )
        if gpa is not None and float(gpa) < 3.5:
            rules.append(f"2. 绩点现状：当前绩点{float(gpa):g}距离清北/华五夏令营入营Bar仍有明显差距，{grade or '现阶段'}必须先把核心课绩点拉起来。")
    elif gap_info["bg_rank"] <= 3 and gap_info["target_rank"] >= 5:
        # 双非 -> 985
        rules.append(
            f"1. 跨档现实：双非本科冲{gap_info['target_name'] or '985'}时，保研夏令营初筛壁垒极高；"
            "若走统考，必须优先核查目标院系是否保护一志愿、复试差额比及对双非考生的历年录取友好度。"
        )

    # Topic-specific real Chinese admissions know-how (Zhihu/MOE/CHSI facts)
    msg = raw_message or ""
    if "华五" in target_groups or "华五" in msg:
        rules.append(
            "名词常识：“华五”指华东五校（复旦、上海交大、浙大、南大、中科大），绝不是“华中科技大学”或“华中五大名校”。"
        )
    if re.search(r"套磁", msg):
        rules.append(
            "套磁门道：保研/申博套磁需提前3-6个月附简历+成绩单+论文/GitHub精准联系导师；"
            "考研套磁在初试出分前导师几乎不回（不确定能否过线），有效窗口是初试高分出分后、复试名单前。"
        )
    negated_baoyan_msg = bool(
        re.search(
            r"(?:放弃|不打算|不想|不再考虑|无望|没戏|保不了)[^，。！？；;\n]{0,4}(?:保研|推免|夏令营|预推免)|(?:保研|推免)(?:放弃|没戏|无望|算了)|不保研",
            msg,
        )
    )
    if re.search(r"夏令营|保研|推免", msg) and not negated_baoyan_msg:
        rules.append(
            "保研/夏令营门道：前提是本校有教育部推免资格且专业排名进保研线；夏令营（6-8月）卡出身+Rank+六级+科研，预推免/九推（9-10月）用于捡漏补录。"
        )
    if re.search(r"同等学力|专升本|大专|专科|职业技术", msg) and not gap_info.get("bg_claims_undergrad"):
        rules.append(
            "专科/职院升学现实路径：优先统招专升本拿全日制本科再考研；若直接专科毕业满2年按同等学力考研，务必逐校核对招生简章“是否招收同等学力”及加试/论文附加要求。"
        )

    return ("\n".join(rules), gap_info)


def critique_mentor_draft(
    draft_text: str,
    *,
    context_memory: dict[str, Any] | None = None,
    raw_message: str = "",
    negated_intents: list[str] | None = None,
) -> list[str]:
    """Domain-grounded critic for Self-Refine (Madaan et al., NeurIPS 2023).

    Returns a list of concrete factual/logical violations that the LLM itself must fix on regeneration.
    Empty list => draft passes!
    """
    clean = (draft_text or "").strip()
    if not clean:
        return ["输出为空，请直接用自然中文给出有针对性的升学分析。"]

    ctx = context_memory if isinstance(context_memory, dict) else {}
    bg_school = str(ctx.get("background_school") or "").strip()
    bg_tier = str(ctx.get("school_tier") or "").strip()
    target_schools = [str(s) for s in (ctx.get("target_schools") or []) if s]
    target_groups = [str(g) for g in (ctx.get("target_tier_groups") or []) if g]
    excl_groups = [str(g) for g in (ctx.get("excluded_tier_groups") or []) if g]
    excl_schools = [str(s) for s in (ctx.get("excluded_schools") or []) if s]
    grade = str(ctx.get("grade") or "").strip()

    gap_info = assess_tier_gap(bg_school, bg_tier, target_schools, target_groups, raw_message)
    issues: list[str] = []

    # 1. Exact repetition loop (Holtzman et al., ICLR 2020)
    if re.search(r"([^\n。！？?!]{12,80}[。！？?!]?)\s*\1", clean):
        issues.append("出现整句重复复读，请删掉重复并精炼表达。")

    # 2. Vocational / Junior College absurd praise or false eligibility!
    if gap_info["bg_is_vocational"]:
        if re.search(r"明显加分项|显著加分|重要加分|双非一本|985|保底.{0,6}" + re.escape(bg_school or "本校"), clean):
            if not re.search(r"非双非一本|不是双非一本|不是985|没有硕士点|无保研", clean):
                issues.append(
                    f"严重常识错误：{bg_school or '该校'}属于高职专科/职业技术学院，绝不是双非一本，也没有硕士点，更不是华五/名校复试或推免的加分项！请坦诚指出层次差距、专升本/同等学力限制并给现实方案。"
                )
        if re.search(r"冲刺.{0,12}(?:华五|清北).{0,25}稳妥.{0,12}(?:985|中坚)", clean):
            issues.append("梯度设定荒谬：高职专科背景不能把中坚985当“稳妥档”，请给出真正现实的升学阶梯。")

    # 3. Identity contradiction (985 called 双非, 大二 called 大三)
    if gap_info["bg_rank"] >= 5 and re.search(r"(?:你是|属于|情况是)双非", clean):
        issues.append(f"身份冲突：{bg_school or '该生'}是{gap_info['bg_tier_label']}，不能称其为双非。")
    if grade == "大二" and re.search(r"(?:你是|目前在?|情况是|一本)大三", clean):
        issues.append("年级冲突：学生是大二而非大三。")

    # 4. Excluded/abandoned target group or school still recommended as active target
    for eg in excl_groups:
        if eg in clean and not re.search(rf"(?:放弃|不再考|不考|已排除|切换|改考|转向).{{0,8}}{re.escape(eg)}", clean):
            issues.append(f"记忆未更新：学生已明确放弃「{eg}」，严禁再把「{eg}」作为当前目标。")
    for es in excl_schools[:10]:
        if re.search(rf"(?:建议|报考|冲刺|选择|考虑).{{0,6}}{re.escape(es)}", clean) and not re.search(
            rf"(?:放弃|不再|排除).{{0,6}}{re.escape(es)}", clean
        ):
            issues.append(f"记忆冲突：学生已排除「{es}」，请勿推荐。")

    # 4b. Negated intent violation (e.g. student said 放弃保研 / 不打算读博, draft still recommends it!)
    neg_set = set(negated_intents or [])
    _neg_critique_rules = (
        ("不打算读博", re.compile(r"(?:建议|推荐|优先)(?:考虑)?[^，。！？；;\n]{0,12}(?:直博|读博|申博)")),
        ("不打算出国", re.compile(r"(?:建议|推荐|优先)(?:出国|留学|申请海外)")),
        ("放弃保研", re.compile(r"(?:建议|推荐|优先)(?:考虑)?[^，。！？；;\n]{0,12}(?:保研|推免|冲夏令营)")),
        ("放弃考研", re.compile(r"(?:建议|推荐|优先)(?:考虑)?[^，。！？；;\n]{0,12}(?:报名考研|走统考)")),
        ("不直接就业", re.compile(r"(?:建议|推荐|优先)(?:直接就业|先工作放弃升学)")),
    )
    for neg_lbl, bad_pat in _neg_critique_rules:
        if neg_lbl in neg_set and bad_pat.search(clean):
            issues.append(f"约束冲突：学生已明确「{neg_lbl}」，严禁继续推荐该已排除路径。")

    # 5. Prompt echo / broken instruction fragment / exam-paper hallucination
    if re.search(
        r"延续会话档案[:：]|据[^\u4e00-\u9fff]{0,6}简短事实|没有找到文档中的|docs编号|并在\s*[fa]\s*字段"
        r"|【学生真实档案】|【跨轮团队记忆视图】|【上轮圆桌纪要|【角色领地"
        r"|你刚才的回答存在以下硬伤|请严格坚守【|禁止重复刚才的错误|直接用自然口语化中文回复"
        r"|模拟考试题|单选题|多选题|参考答案[:：]",
        clean,
    ):
        issues.append("泄露了内部系统指令、模板残片或无关模拟考试内容，请直接用自然口语化中文回复学生。")

    # 6. Too short or truncated dangling end
    cjk_count = len(re.findall(r"[\u4e00-\u9fff]", clean))
    if cjk_count < 28:
        issues.append("回复过短且未展开有效分析，请结合学生具体背景给出 100–160 字实质建议。")
    if re.search(r"[：:,，、\(（\-—]\s*$", clean):
        issues.append("句子未说完就中断了，请完整收尾。")

    # 7. Cheesy therapy-speak / excessive emotional comfort clichés
    if _CHEESY_COMFORT_CLICHE_RE.search(clean):
        issues.append(
            "语气包含廉价情感安慰或鸡汤套话（如“挺让人担心的”“不要灰心丧气”“理解你现在的心情”“感觉很挫败”“实现自己的梦想”），请删掉安抚开场白，像专业升学顾问一样冷静、平实、直接给分析与建议。"
        )

    # 8. Contradicting an explicit undergraduate claim by unconditionally ordering 专升本/同等学力
    if (
        gap_info.get("bg_claims_undergrad")
        and re.search(r"先(?:参加|考|从|走)专升本|通过专升本|不接收同等学力|同等学力(?:的?学生|报考)", clean)
        and not re.search(r"(?:如果|若|倘若).{0,14}(?:专科|大专)|核实.{0,12}学信网|确认.{0,12}(?:全日制本科|本科学历|学位)", clean)
    ):
        issues.append(
            "事实偏差：学生已明确自述是本科生，请勿在未提醒核实学信网学历性质的情况下直接武断要求其“先参加专升本”或按“同等学力”拒掉，应先提醒核实是否为全日制本科+学位证，再针对考研与出国给出务实对比。"
        )

    # 9. Common abbreviation hallucination ("华五" mistaken for 华中科技大学 / 华中五大名校)
    if re.search(r"华中五大名校|华中科技大学.{0,8}华五|华五.{0,8}华中", clean):
        issues.append(
            "常识错误：“华五”指华东五校（复旦、上海交大、浙大、南大、中科大），绝不是“华中科技大学”或“华中五大名校”，请立即纠正。"
        )

    # 10. Off-target school drift (e.g. student asks about 南京大学, draft talks solely about 清华大学 without backup cue)
    if target_schools and not target_groups:
        draft_schools = set(extract_clean_school_names(clean))
        target_set = set(target_schools)
        allowed_schools = target_set | ({bg_school} if bg_school else set()) | set(extract_clean_school_names(raw_message))
        unexpected = sorted(draft_schools - allowed_schools)
        if unexpected and not (draft_schools & target_set) and not re.search(
            r"保底|兜底|备选|调剂|退一步|平替|同档|对比|参照|梯度", clean
        ):
            issues.append(
                f"目标院校跑偏：学生咨询的是「{'、'.join(target_schools[:2])}」，回复却转向未提及的「{'、'.join(unexpected[:2])}」，请严格围绕目标院校给出建议。"
            )

    return issues
