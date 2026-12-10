"""Strict Mentor Role-Boundary & Territory Specialization Engine (v3.4.0).

Grounded in:
  - CAMEL (Li et al., NeurIPS 2023): Role-playing inception prompting with strict division of labor
  - MetaGPT (Hong et al., ICLR 2024): Standard Operating Procedures (SOP) with exclusive per-role deliverables
  - Estornell & Liu (NeurIPS 2024): Anti-homogenization & inter-agent perspective diversity in multi-agent debate

Eliminates the "blurred/generic mentor" failure mode where distinct mentors sound interchangeable:
  1. Assigns every built-in & custom mentor an explicit Exclusive Territory, Mandatory Hard Deliverables,
     and Forbidden Overlap Zones (what belongs exclusively to other panelists).
  2. Audits every generated mentor draft for:
       - territory_focus_score       (presence of concrete own-domain concepts & hard deliverables)
       - boundary_compliance_score   (zero trespass into sibling mentors' domains + zero generic boilerplate)
       - inter_mentor_distinctiveness (1 - max bigram Jaccard overlap against prior panelists in the same round)
  3. Produces actionable critique instructions fed directly into Self-Refine so off-territory or
     overly generic drafts are rewritten live strictly within the mentor's specialized role.
"""
from __future__ import annotations

import re
from typing import Any

from pydantic import BaseModel, ConfigDict, Field


class RoleTerritoryContract(BaseModel):
    """Explicit division-of-labor contract for a mentor role."""

    model_config = ConfigDict(extra="forbid")

    role_id: str
    cn_name: str
    exclusive_domain: str
    signature_opening_lens: str
    must_deliver: list[str]
    forbidden_zones: list[str]
    own_domain_pattern: str
    trespass_patterns: dict[str, str] = Field(default_factory=dict)


class RoleBoundaryAudit(BaseModel):
    """Quantitative audit of a mentor reply's role sharpness, boundary compliance & distinctiveness."""

    model_config = ConfigDict(extra="forbid")

    role_id: str
    exclusive_domain: str
    territory_focus_score: float = Field(ge=0.0, le=1.0)
    boundary_compliance_score: float = Field(ge=0.0, le=1.0)
    inter_mentor_distinctiveness: float = Field(ge=0.0, le=1.0)
    overall_role_sharpness: float = Field(ge=0.0, le=1.0)
    own_domain_hits: list[str] = Field(default_factory=list)
    trespassed_domains: list[str] = Field(default_factory=list)
    generic_fillers_found: list[str] = Field(default_factory=list)
    peer_max_similarity: float = Field(default=0.0, ge=0.0, le=1.0)
    passed: bool = True
    critique_issues: list[str] = Field(default_factory=list)


# Generic "any-role-could-say-this" filler phrases that destroy persona specificity
_GENERIC_FILLER_PATTERNS: tuple[tuple[str, re.Pattern[str]], ...] = (
    ("制定合理的复习计划", re.compile(r"制定(?:详细|合理|科学|有效|适合自己)的(?:复习|学习|备考)计划")),
    ("关注最新动态和政策变化", re.compile(r"(?:持续|多|及时)?关注(?:最新|相关)?(?:的)?(?:考研|招生)?动态(?:和政策变化)?")),
    ("根据自身兴趣和职业规划", re.compile(r"根据(?:自己|自身)的?(?:兴趣|实际情况|需求)(?:和职业规划)?(?:选择|决定|调整)")),
    ("提升综合实力/应试技巧", re.compile(r"(?:全面)?提升(?:自己|自身)的?(?:综合实力|竞争力|学习效果|应试技巧)")),
    ("提前熟悉考试大纲和题型", re.compile(r"提前(?:开始)?(?:了解|熟悉)(?:相关课程|各科目的?考试大纲和题型)")),
    ("合理安排学习时间", re.compile(r"合理安排(?:学习|复习|备考)时间")),
    ("参加考研辅导班或学术交流", re.compile(r"参加(?:相关的)?考研辅导班|参加学术交流活动")),
)

_BUILTIN_CONTRACTS: dict[str, RoleTerritoryContract] = {
    "PathwayStrategyAgent": RoleTerritoryContract(
        role_id="PathwayStrategyAgent",
        cn_name="升学路径导师",
        exclusive_domain="升学赛道战略取舍、机会成本与路径切换底线",
        signature_opening_lens="只站在【赛道博弈与机会成本】视角下判断（不列择校名单、不教刷题、不排周计划）",
        must_deliver=[
            "直截了当给出主赛道与备选赛道的取舍判断（考研统考 vs 保研推免 vs 出国/就业 vs 专升本/同等学力）",
            "算清时间投入产出比、沉没成本，或学硕与专硕的结构性回报差异",
            "划定双线并行的精力红线，或从保研/考研/秋招切换的硬性触发条件",
        ],
        forbidden_zones=[
            "严禁罗列具体冲刺/稳妥/保底院校名单或单校报录比（那是院校与专业定位导师的专属职责）",
            "严禁展开讲408四门课学习顺序、算法机试刷题技巧或套磁邮件写法（那是科研与复试导师的专属职责）",
            "严禁编排第1-2周/第3-4周具体复习日程或报名材料清单（那是申请进度与材料导师的专属职责）",
        ],
        own_domain_pattern=(
            r"路径|赛道|考研|统考|保研|推免|学硕|专硕|直博|读博|出国|留学|就业|秋招|工作|"
            r"专升本|同等学力|机会成本|沉没成本|性价比|投入产出|双线|两手准备|取舍|切换|二战|脱产|跨考|回报"
        ),
        trespass_patterns={
            "AcademicPositioningAgent(院校梯度名单)": r"(?:冲刺|稳妥|保底)(?:一?档|院校)[:：]|三档(?:择校)?梯度[:：]",
            "CompetencyCoachingAgent(刷题与套磁细节)": r"LeetCode|CCF-CSP|PAT机试|套磁信(?:怎么写|模板)|数据结构.*?计组.*?操作系统",
            "TopicSupervisorAgent(逐周进度表)": r"第[1一2二3三4四5五6六][-—~到至][2二3三4四5五6六]周|材料清单(?:包括|需要)(?:简历|推荐信)",
        },
    ),
    "AcademicPositioningAgent": RoleTerritoryContract(
        role_id="AcademicPositioningAgent",
        cn_name="院校与专业定位导师",
        exclusive_domain="中国高校7档层次定位、招生门槛与三档院校梯度",
        signature_opening_lens="只站在【高校层次差距、招生名额现实与择校梯度】视角下判断（不谈宏观人生路线、不教刷题、不排日程）",
        must_deliver=[
            "基于学生真实院校档次与成绩，直白定位当前竞争力与目标层次的真实差距",
            "点出目标层次/院系的推免占比、统考名额规模、初试科目（408/自命题）与复试背景门槛",
            "给出具体可核查的三档梯度框架（冲刺 / 稳妥 / 保底）及一志愿保护/调剂风险",
        ],
        forbidden_zones=[
            "严禁长篇大论劝说考研还是就业/出国的人生路径取舍（那是升学路径导师的专属职责）",
            "严禁展开教学生如何复习408具体章节、刷算法机试或修改科研套磁信（那是科研与复试导师的专属职责）",
            "严禁按周编排学习时间表或列推荐信/成绩单提交清单（那是申请进度与材料导师的专属职责）",
        ],
        own_domain_pattern=(
            r"985|211|双非|专科|高职|华五|清北|C9|梯度|冲刺|稳妥|保底|门槛|推免占比|统考名额|"
            r"报录比|分数线|招生目录|一志愿|调剂|复试比|院系|层次|跨度|硕士点|保研资格|自命题|408|竞争"
        ),
        trespass_patterns={
            "CompetencyCoachingAgent(刷题与套磁细节)": r"刷.*?LeetCode|PAT机试|套磁邮件开头|开源代码仓库包装",
            "TopicSupervisorAgent(逐周进度表)": r"第[1一2二3三4四5五6六][-—~到至][2二3三4四5五6六]周|每天(?:保证)?学习\d+小时",
        },
    ),
    "CompetencyCoachingAgent": RoleTerritoryContract(
        role_id="CompetencyCoachingAgent",
        cn_name="科研与复试导师",
        exclusive_domain="硬核专业课突破、复试算法机试、科研项目产出与导师套磁",
        signature_opening_lens="只站在【硬核专业能力、算法机试、科研项目与套磁匹配】视角下拆解（不推荐择校梯度、不谈宏观路径、不排报名日程）",
        must_deliver=[
            "直击硬核能力短板：408核心科目/数学拉分抓手，或复试机试（数据结构/算法题型与代码熟练度）门槛",
            "给出具体科研项目、开源工程、论文或竞赛经历的补齐与包装动作（以及复试面试深挖防卡壳点）",
            "若涉及导师/夏令营，明确指出课题组方向匹配度验证与有效套磁切入点",
        ],
        forbidden_zones=[
            "严禁评判考研vs出国/就业的宏观人生路线（那是升学路径导师的专属职责）",
            "严禁给学生列出冲刺/稳妥/保底三档择校名单（那是院校与专业定位导师的专属职责）",
            "严禁按校历排报名时间表、推荐信/材料清单（那是申请进度与材料导师的专属职责）",
        ],
        own_domain_pattern=(
            r"408|数据结构|操作系统|计组|计网|算法|机试|刷题|LeetCode|CSP|PAT|科研|论文|项目|"
            r"实验室|开源|代码|工程|套磁|课题组|导师|研究方向|复试|面试|专业课|数学|英语|真题|"
            r"技术|RAG|模型|竞赛|ACM|西综|306|396|431|法硕|法考|案例|临床|病例|实务|技能|实验|文献|口语|作品集|答辩"
        ),
        trespass_patterns={
            "AcademicPositioningAgent(三档择校梯度)": r"冲刺.*?稳妥.*?保底|三档(?:择校)?梯度",
            "PathwayStrategyAgent(宏观路径取舍)": r"建议先考虑秋招就业|出国读研的机会成本|专升本与同等学力的路线选择",
        },
    ),
    "TopicSupervisorAgent": RoleTerritoryContract(
        role_id="TopicSupervisorAgent",
        cn_name="申请进度与材料导师",
        exclusive_domain="真实大学校历排期、申请材料清单与阶段止损节点",
        signature_opening_lens="只站在【真实大学校历窗口、交付材料清单与止损验收节点】视角下排期（不重新择校、不谈宏观路线、不讲技术题型）",
        must_deliver=[
            "严格贴合真实大学校历划分执行窗口（本学期期末前 vs 寒/暑假整块窗口 vs 夏令营/预推免/研招网报名硬截止月）",
            "列出本阶段必须交付的具体材料或可验收产出（简历/成绩单/目录核对表/模考分数记录）",
            "给出带明确日期或阶段结果的验收标准与止损切换线",
        ],
        forbidden_zones=[
            "严禁重新评判高校7档层次或推荐三档择校名单（那是院校与专业定位导师的专属职责）",
            "严禁泛泛比较考研vs出国/就业大方向（那是升学路径导师的专属职责）",
            "严禁展开讲具体算法刷题细节、408知识点或科研方法论（那是科研与复试导师的专属职责）",
        ],
        own_domain_pattern=(
            r"校历|期末前|期末|寒假|暑假|时间线|时间节点|截止|月份|阶段|清单|材料|简历|成绩单|"
            r"个人陈述|推荐信|验收|复盘|止损|节点|排期|日程|报名|预推免|夏令营|窗口|交付|核对表|进度"
        ),
        trespass_patterns={
            "AcademicPositioningAgent(三档择校梯度)": r"冲刺.*?稳妥.*?保底|三档(?:择校)?梯度",
            "CompetencyCoachingAgent(算法与技术细节)": r"LeetCode动态规划|计组流水线|操作系统死锁|论文实验消融",
        },
    ),
}
# Alias for compatibility with any caller referencing ApplicationProgressAgent
_BUILTIN_CONTRACTS["ApplicationProgressAgent"] = _BUILTIN_CONTRACTS["TopicSupervisorAgent"].model_copy(
    update={"role_id": "ApplicationProgressAgent"}
)


def _bigrams(text: str) -> set[str]:
    clean = re.sub(r"[\s，,。！？!?；;：:（）()\[\]【】“”\"'—\-]+", "", (text or "").lower())
    if len(clean) < 2:
        return set()
    return {clean[i : i + 2] for i in range(len(clean) - 1)}


def _bigram_jaccard(a: str, b: str) -> float:
    ba = _bigrams(a)
    bb = _bigrams(b)
    if not ba or not bb:
        return 0.0
    return len(ba & bb) / len(ba | bb)


_CS_MAJOR_RE = re.compile(
    r"计算机|软件|人工智能|网安|网络安全|网络空间安全|数据科学|大数据|408|机试|CS",
    re.I,
)


def _is_cs_discipline(student_major: str | None) -> bool:
    """Return True when discipline is CS-related or unspecified; False for explicit non-CS majors."""
    major = (student_major or "").strip()
    if not major:
        return True
    return bool(_CS_MAJOR_RE.search(major))


def get_role_territory_contract(role: Any, *, student_major: str | None = None) -> RoleTerritoryContract:
    """Resolve explicit territory contract for built-in or dynamically created custom mentors."""
    role_id = str(getattr(role, "role_id", role) or "").strip()
    if role_id in _BUILTIN_CONTRACTS:
        base = _BUILTIN_CONTRACTS[role_id]
        if not _is_cs_discipline(student_major):
            major_lbl = (student_major or "本专业").strip()
            if role_id == "CompetencyCoachingAgent":
                return base.model_copy(
                    update={
                        "exclusive_domain": f"{major_lbl}核心专业课突破、复试专业面试/实操、科研项目产出与导师套磁",
                        "signature_opening_lens": f"只站在【{major_lbl}核心专业能力、复试面试/实践考核、科研项目与套磁匹配】视角下拆解（不推荐择校梯度、不谈宏观路径、不排报名日程）",
                        "must_deliver": [
                            f"直击{major_lbl}硬核能力短板：初试核心专业课/公共课拉分抓手，或复试专业面试、案例/实操与文献问答门槛",
                            "给出具体科研项目、实践/临床/行业经历、论文或竞赛成果的补齐与包装动作（以及复试面试深挖防卡壳点）",
                            "若涉及导师/夏令营，明确指出课题组方向匹配度验证与有效套磁切入点",
                        ],
                    }
                )
            if role_id == "AcademicPositioningAgent":
                return base.model_copy(
                    update={
                        "must_deliver": [
                            base.must_deliver[0],
                            f"点出目标层次/院系{major_lbl}的推免占比、统考名额规模、初试专业课命题特点与复试背景门槛",
                            base.must_deliver[2],
                        ],
                    }
                )
        return base

    cn_name = str(getattr(role, "cn_name", role_id) or role_id)
    focus = str(getattr(role, "focus", "") or "专项升学建议").strip()
    kb_bounds = [str(x).strip() for x in (getattr(role, "knowledge_boundary", None) or []) if str(x).strip()]
    focus_tokens = [tok for tok in re.findall(r"[\u4e00-\u9fff]{2,}|[A-Za-z0-9_]{2,}", focus) if tok not in {"基于", "结合", "给出", "提供", "建议"}]
    own_pat = "|".join(re.escape(t) for t in list(dict.fromkeys(focus_tokens))[:12]) or r"具体|门槛|方案|核对"
    forbidden = [f"严禁越界触碰自身知识边界：{b}" for b in kb_bounds[:3]]
    forbidden.append("严禁输出任何角色都能说的泛泛套话（如制定合理复习计划、保持良好心态、多关注最新动态）")
    return RoleTerritoryContract(
        role_id=role_id,
        cn_name=cn_name,
        exclusive_domain=focus[:60],
        signature_opening_lens=f"严格聚焦【{focus[:40]}】这一专属切口，不替其他导师抢答",
        must_deliver=[
            f"直接围绕「{focus[:48]}」给出具体、可核验的专业判断",
            "至少落到 1 个本角色独有的量化指标、现实约束或具体执行抓手",
        ],
        forbidden_zones=forbidden,
        own_domain_pattern=own_pat,
        trespass_patterns={},
    )


def render_role_boundary_prompt(
    role: Any,
    *,
    peers: list[dict[str, Any]] | None = None,
    panel_role_names: list[str] | None = None,
    student_major: str | None = None,
) -> str:
    """Render a forceful, zero-overlap territory prompt block for a mentor."""
    contract = get_role_territory_contract(role, student_major=student_major)
    must_str = "；".join(contract.must_deliver)
    forbid_str = "；".join(contract.forbidden_zones)
    lines = [
        f"【角色边界硬约束 · {contract.cn_name}】",
        f"- 唯一专属领地：{contract.exclusive_domain}（{contract.signature_opening_lens}）。",
        f"- 本轮必须交付：{must_str}。",
        f"- 绝对越界禁区（交给同桌其他导师，你绝不碰）：{forbid_str}。",
        "- 严禁万金油普适废话：禁止写“制定合理复习计划”“根据自身兴趣和职业规划”“持续关注最新动态和政策变化”“提升综合实力”“合理安排学习时间”等任何导师都能套用的空话！",
    ]
    if panel_role_names and len(panel_role_names) >= 2:
        others = [n for n in panel_role_names if n != contract.cn_name]
        if others:
            lines.append(f"- 同桌分工提醒：{'、'.join(others[:4])}会分别覆盖各自模块，你只需把【{contract.exclusive_domain}】这一刀切深切透！")
    if peers:
        peer_names = [str(p.get("speaker_name") or p.get("mentor") or "").strip() for p in peers[-3:]]
        peer_names = [n for n in peer_names if n and n != contract.cn_name]
        if peer_names:
            lines.append(f"- 差异化切入：前序{'、'.join(dict.fromkeys(peer_names))}已发言，你的首句必须直接切入【{contract.exclusive_domain}】独有视角，严禁复述前序结论。")
    return "\n".join(lines)


def audit_role_boundary(
    text: str,
    role: Any,
    *,
    peers: list[dict[str, Any]] | None = None,
    student_major: str | None = None,
) -> RoleBoundaryAudit:
    """Audit a mentor draft for territory focus, boundary compliance & inter-mentor distinctiveness."""
    raw = (text or "").strip()
    contract = get_role_territory_contract(role, student_major=student_major)

    # 1) Own-domain focus hits
    own_hits = list(dict.fromkeys(re.findall(contract.own_domain_pattern, raw, flags=re.I)))
    territory_focus = round(min(1.0, len(own_hits) / 3.0), 4) if raw else 0.0

    # 2) Trespass into sibling mentors' forbidden territories
    trespassed: list[str] = []
    for target_label, pat in contract.trespass_patterns.items():
        if re.search(pat, raw, flags=re.I):
            trespassed.append(target_label)

    # 3) Generic universal filler detection
    fillers_found = [label for label, pat in _GENERIC_FILLER_PATTERNS if pat.search(raw)]

    compliance_penalty = min(0.70, len(trespassed) * 0.35) + min(0.60, len(fillers_found) * 0.25)
    boundary_compliance = round(max(0.0, 1.0 - compliance_penalty), 4)

    # 4) Inter-mentor distinctiveness (Estornell NeurIPS 2024 anti-homogenization)
    peer_texts = [
        str(p.get("text") or "").strip()
        for p in (peers or [])
        if isinstance(p, dict) and str(p.get("text") or "").strip()
    ]
    max_sim = max((_bigram_jaccard(raw, pt) for pt in peer_texts), default=0.0)
    distinctiveness = round(max(0.0, min(1.0, 1.0 - max_sim)), 4)

    overall = round(
        0.40 * territory_focus + 0.35 * boundary_compliance + 0.25 * distinctiveness,
        4,
    )

    critique_issues: list[str] = []
    if len(own_hits) < 2 and len(raw) >= 30:
        critique_issues.append(
            f"角色边界模糊：作为【{contract.cn_name}】，你的回答缺乏专属领域（{contract.exclusive_domain}）的硬核判断，"
            f"必须明确覆盖：{contract.must_deliver[0]}。"
        )
    if trespassed:
        critique_issues.append(
            f"越界抢答：你触碰了其他导师的专属模块（{'、'.join(trespassed)}），"
            f"请立刻删除越界内容，只保留【{contract.exclusive_domain}】视角！"
        )
    if fillers_found:
        critique_issues.append(
            f"普适套话过多：包含无针对性万金油表述（{'、'.join(fillers_found[:3])}），"
            "请替换为针对该学生背景与目标的具体硬核判断。"
        )
    if max_sim >= 0.34:
        critique_issues.append(
            f"与前序导师高度雷同（重合度 {max_sim:.2f}）：严禁重复前位导师观点，"
            f"必须彻底切换为【{contract.cn_name}】的专属切口（{contract.exclusive_domain}）。"
        )

    passed = (len(critique_issues) == 0) and overall >= 0.62
    return RoleBoundaryAudit(
        role_id=contract.role_id,
        exclusive_domain=contract.exclusive_domain,
        territory_focus_score=territory_focus,
        boundary_compliance_score=boundary_compliance,
        inter_mentor_distinctiveness=distinctiveness,
        overall_role_sharpness=overall,
        own_domain_hits=own_hits[:10],
        trespassed_domains=trespassed,
        generic_fillers_found=fillers_found,
        peer_max_similarity=round(max_sim, 4),
        passed=passed,
        critique_issues=critique_issues,
    )
