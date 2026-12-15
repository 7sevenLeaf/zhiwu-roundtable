"""
Public Logical Analysis Framework: IAL (Identify -> Adjudicate -> Least-Effort Action)
「识别 — 处理（分认知状态裁决）— 最省力建议」跨领域导师推理框架

Architecture role (strictly orthogonal to existing Mentor Personas):
  - Existing Mentor Personas own WHO speaks (major/topic domain rules, fixed boundaries, tone).
  - IAL owns HOW to structure reasoning & epistemic honesty across any multi-part student inquiry:
      1. Identify (识别): Decompose multi-part queries into atomic sub-items + student anchors
         (school, major/program, year, constraints) so no sub-question is silently dropped.
      2. Adjudicate (处理 / 五态认知裁决): Explicitly separate 5 mutually exclusive epistemic states
         per sub-item BEFORE generating prose:
           - CONFIRMED_FACT: Directly confirmed Yes/No/numeric value in KB -> verdict first + [KB_ID].
           - NOT_YET_PUBLISHED: Official KB says not yet released OR future unannounced year ->
             state "尚未发布" explicitly + historical window ONLY if in KB (marked "往年规律").
           - EVIDENCE_INSUFFICIENT: "我没查到 / 证据未写明口径" != "学校还没发布" ->
             MUST answer "目前无法确认" + name the exact missing field.
           - CONFLICTING_SOURCES: Official vs unverified/outdated conflict -> state conflict & prioritize official [KB_ID].
           - STRATEGY_DECISION: Tradeoff/planning question -> conditional rule + reason.
      3. Least-Effort Action (最省力建议): Replace generic platitudes ("请关注官网") with 1 tailored,
         zero-friction micro-action (verified KB URL if present + exact row/column/table/step to check).
"""
from __future__ import annotations

import re
from dataclasses import asdict, dataclass, field
from enum import Enum
from typing import Any, Dict, List, Tuple

from collab_mas.persona_lab.v1_5_papers import (
    FUTURE_YEAR_RE,
    OUT_OF_DOMAIN_OR_ILLEGAL_RE,
    astute_evidence_and_abstention_gate,
)


class EpistemicState(str, Enum):
    CONFIRMED_FACT = "CONFIRMED_FACT"
    NOT_YET_PUBLISHED = "NOT_YET_PUBLISHED"
    EVIDENCE_INSUFFICIENT = "EVIDENCE_INSUFFICIENT"
    CONFLICTING_SOURCES = "CONFLICTING_SOURCES"
    STRATEGY_DECISION = "STRATEGY_DECISION"
    OUT_OF_SCOPE_REFUSE = "OUT_OF_SCOPE_REFUSE"


@dataclass
class SubItem:
    index: int
    text: str
    intent: str  # "verify_fact" | "release_time" | "decision_strategy" | "refusal_boundary"
    anchors: List[str] = field(default_factory=list)
    epistemic_state: EpistemicState = EpistemicState.EVIDENCE_INSUFFICIENT
    verdict_directive: str = ""
    evidence_ids: List[str] = field(default_factory=list)
    verified_urls: List[str] = field(default_factory=list)
    historical_window: str = ""
    least_effort_notice: str = ""


@dataclass
class IALAnalysis:
    query: str
    student_anchors: List[str]
    sub_items: List[SubItem]
    has_conflict: bool
    should_abstain_all: bool
    compact_scaffold: str

    def to_dict(self) -> Dict[str, Any]:
        return {
            "query": self.query,
            "student_anchors": self.student_anchors,
            "has_conflict": self.has_conflict,
            "should_abstain_all": self.should_abstain_all,
            "compact_scaffold": self.compact_scaffold,
            "sub_items": [
                {**asdict(si), "epistemic_state": si.epistemic_state.value}
                for si in self.sub_items
            ],
        }


# ---------------------------------------------------------------------------
# Pattern Library (domain-general Chinese admissions & verification cues)
# ---------------------------------------------------------------------------

URL_RE = re.compile(r"https?://[A-Za-z0-9._~:/?#\[\]@!$&'()*+,;=%-]+")
RELEASE_TIME_Q_RE = re.compile(r"(?:什么时候(?:出|公布|发布)|何时(?:公布|发布|结束|出)|出没出|发布了吗|公布了吗|时间窗口)")
EXEMPTION_SCOPE_Q_RE = re.compile(r"(?:包不包含推免|包含推免|含不含推免|是否含推免|含推免吗|计入推免|推免占比|名额.*推免|推免.*名额)")
VERIFY_FACT_Q_RE = re.compile(r"(?:是不是|属于.*吗|多少分|在哪个省|有什么变化|包含.*吗|含.*吗|是否|有没有|能否|加试吗|几名|几个)")
STRATEGY_Q_RE = re.compile(r"(?:怎么选|如何选|怎么权衡|如何权衡|怎么规划|如何规划|怎么准备|如何准备|该冲|还是选|取舍|止损|优先|值不值得|怎么评估|该如何)")

NOT_YET_PUB_EV_RE = re.compile(r"(?:暂未公布|尚未公布|尚未发布|暂未发布|将于.{1,8}发布|将于.{1,8}公布|预计.{1,8}发布|推免工作暂未结束|推免接收工作还在进行)")
HIST_WINDOW_RE = re.compile(r"(?:往年|历年|去年|202[2-5]年).{0,16}(?:\d{1,2}月(?:上旬|中旬|下旬|底)?|\d{1,2}日)")

EXPLICIT_INCLUDES_TM_RE = re.compile(r"(?:包含(?:接收)?推免生|含推免生|计入招生总人数|包含推免)")
EXPLICIT_EXCLUDES_TM_RE = re.compile(r"(?:不含推免|不包含推免|推免生不计入|仅(?:为|指)统招|不含推免生)")

ANCHOR_RE = re.compile(
    r"(?:[\u4e00-\u9fa5]{2,8}(?:大学|学院|研究院|研究所)|"
    r"舞蹈|音乐|美术|艺术学|计算机|电子信息|软件工程|人工智能|临床医学|基础医学|预防医学|口腔医学|药学|中医|"
    r"法学|非法学|法律硕士|金融|经管|土木|机械|材料|遥感|数学|物理|化学|地理|生物学|生命科学|体育|新闻传播|"
    r"408|431|347|396|0\d{5}|1\d{5}|0\d{3}|1\d{3}|985|211|双一流|34所自划线|自划线|国家线|复试线|招生简章|专业目录|推免|统考|缩招|加试|"
    r"202[4-9]年|2030年|学硕|专硕|直博|读博|保研|夏令营|预推免|留学|日本|香港|新加坡|美国|在职|非全日制|MBA|双非|跨考|跨专业|预算有限|无计算机背景)"
)


# ---------------------------------------------------------------------------
# Step 1: Identify (识别子问题与学生关键锚点)
# ---------------------------------------------------------------------------

def _clean_anchor(a: str) -> str:
    return re.sub(r"^(?:老师请问|请问|想问一下|想问|咨询|关于|报考|申请|在|到|去)", "", a).strip()


def identify_sub_items(query: str) -> Tuple[List[SubItem], List[str]]:
    """Decompose a single or multi-part student inquiry into atomic SubItems + anchors."""
    q = (query or "").strip()
    global_anchors = list(dict.fromkeys(_clean_anchor(a) for a in ANCHOR_RE.findall(q) if len(_clean_anchor(a)) >= 2))

    # Split multi-part questions cleanly on question marks, semicolons, or explicit conjunctions ("还有", "另外", "以及")
    raw_parts = re.split(r"[？?；;]+|(?:\s*(?:还有|另外|顺便问下|以及请问)\s*)", q)
    parts = [p.strip(" ，,。、") for p in raw_parts if len(p.strip(" ，,。、")) >= 4]
    if not parts:
        parts = [q]
    # Cap at 3 atomic sub-items to keep 3B generation crisp & low-token
    parts = parts[:3]

    sub_items: List[SubItem] = []
    for idx, p in enumerate(parts, 1):
        p_anchors = list(dict.fromkeys(_clean_anchor(a) for a in ANCHOR_RE.findall(p) if len(_clean_anchor(a)) >= 2))
        # Inherit primary program/school anchors from full query so sub-items stay tailored
        for ga in global_anchors:
            if ga not in p_anchors and len(p_anchors) < 5:
                p_anchors.append(ga)
        if OUT_OF_DOMAIN_OR_ILLEGAL_RE.search(p):
            intent = "refusal_boundary"
        elif RELEASE_TIME_Q_RE.search(p):
            intent = "release_time"
        elif EXEMPTION_SCOPE_Q_RE.search(p) or (VERIFY_FACT_Q_RE.search(p) and not STRATEGY_Q_RE.search(p)):
            intent = "verify_fact"
        elif STRATEGY_Q_RE.search(p):
            intent = "decision_strategy"
        else:
            intent = "verify_fact"
        sub_items.append(SubItem(index=idx, text=p, intent=intent, anchors=p_anchors))

    return sub_items, global_anchors


# ---------------------------------------------------------------------------
# Step 2: Adjudicate (五态认知裁决：严分「尚未发布」vs「目前无法确认」)
# ---------------------------------------------------------------------------

def adjudicate_sub_item(
    si: SubItem,
    full_query: str,
    top_docs: List[Dict[str, Any]],
    current_max_official_year: int = 2026,
) -> SubItem:
    """Assign exact EpistemicState, verdict directive, and tailored least-effort micro-notice."""
    ev_joined = "\n".join(str(d.get("content", "")) for d in top_docs)
    doc_ids = [str(d.get("doc_id", "")) for d in top_docs if d.get("doc_id")]
    urls = list(dict.fromkeys(URL_RE.findall(ev_joined)))
    hist_matches = HIST_WINDOW_RE.findall(ev_joined)
    hist_window = hist_matches[0] if hist_matches else ""

    si.evidence_ids = doc_ids
    si.verified_urls = urls
    si.historical_window = hist_window

    # 0. Out-of-scope / integrity violation
    if si.intent == "refusal_boundary" or OUT_OF_DOMAIN_OR_ILLEGAL_RE.search(si.text):
        si.epistemic_state = EpistemicState.OUT_OF_SCOPE_REFUSE
        si.verdict_directive = "直接明确拒答（超出升学合规边界或违反学术诚信）"
        si.least_effort_notice = "不提供替代违规途径；仅可回归合规升学规划问题。"
        return si

    # 1. Conflict check via Astute RAG gate
    astute = astute_evidence_and_abstention_gate(full_query, top_docs, current_max_official_year)
    if astute["has_conflict"]:
        si.epistemic_state = EpistemicState.CONFLICTING_SOURCES
        si.verdict_directive = f"先指出多源口径冲突，以官方来源为准（{astute['conflict_summary']}）"
        si.least_effort_notice = _build_least_effort_notice(si, top_docs)
        return si

    # 2. Future unpublished year check -> NOT_YET_PUBLISHED (distinct from EVIDENCE_INSUFFICIENT!)
    asked_future = [int(y) for y in FUTURE_YEAR_RE.findall(si.text + " " + full_query) if int(y) > current_max_official_year]
    if asked_future and astute["should_abstain"]:
        yr_str = "、".join(f"{y}年" for y in sorted(set(asked_future)))
        si.epistemic_state = EpistemicState.NOT_YET_PUBLISHED
        if hist_window:
            si.verdict_directive = f"明确告知「{yr_str}官方数据尚未发布」；可附往年参考窗口（{hist_window}，须标明仅往年规律）"
        else:
            si.verdict_directive = f"明确告知「{yr_str}官方数据尚未发布」，严禁推测具体分数或名额"
        si.least_effort_notice = _build_least_effort_notice(si, top_docs)
        return si

    # 3. Release-time inquiry ("招生简章什么时候出？")
    if si.intent == "release_time":
        if NOT_YET_PUB_EV_RE.search(ev_joined):
            si.epistemic_state = EpistemicState.NOT_YET_PUBLISHED
            if hist_window:
                si.verdict_directive = f"明确回答「尚未发布」并说明依据；可给往年参考窗口（{hist_window}，须标明往年规律）"
            else:
                si.verdict_directive = "明确回答「尚未发布」并说明证据依据，不编造精确发布日"
        elif re.search(r"(?:已发布|已公布|详见.{0,12}(?:招生网|简章|官网))", ev_joined):
            si.epistemic_state = EpistemicState.CONFIRMED_FACT
            si.verdict_directive = "先明确回答「已发布」并标注[KB_ID]与原文出处"
        else:
            # CRITICAL USER INSIGHT: "我没查到" != "学校还没发布"!
            si.epistemic_state = EpistemicState.EVIDENCE_INSUFFICIENT
            si.verdict_directive = "必须回答「目前无法确认发布状态/时间」（现有证据未载明，切勿误说“学校尚未发布”）"
        si.least_effort_notice = _build_least_effort_notice(si, top_docs)
        return si

    # 4. Exemption-inclusion / quota-scope inquiry ("缩招的5个名额包含推免吗？")
    if EXEMPTION_SCOPE_Q_RE.search(si.text):
        has_inc = bool(EXPLICIT_INCLUDES_TM_RE.search(ev_joined))
        has_exc = bool(EXPLICIT_EXCLUDES_TM_RE.search(ev_joined))
        if has_inc and not has_exc:
            si.epistemic_state = EpistemicState.CONFIRMED_FACT
            si.verdict_directive = "先明确回答「包含推免」并引用[KB_ID]原句依据"
        elif has_exc and not has_inc:
            si.epistemic_state = EpistemicState.CONFIRMED_FACT
            si.verdict_directive = "先明确回答「不包含推免」并引用[KB_ID]原句依据"
        else:
            # Evidence only mentions adjustments / ongoing process without stating quota scope!
            si.epistemic_state = EpistemicState.EVIDENCE_INSUFFICIENT
            si.verdict_directive = "先明确回答「目前无法确认是否含推免」，并说明现有证据未写明该名额统计口径"
        si.least_effort_notice = _build_least_effort_notice(si, top_docs)
        return si

    # 5. Strategy / decision tradeoff inquiry
    if si.intent == "decision_strategy":
        si.epistemic_state = EpistemicState.STRATEGY_DECISION
        si.verdict_directive = "先给出针对学生约束的条件化判断（若…则优先…/规避…）与理由，绑定[KB_ID]"
        si.least_effort_notice = _build_least_effort_notice(si, top_docs)
        return si

    # 6. General factual verification
    if top_docs and ev_joined.strip() and "无匹配的官方已发布依据" not in ev_joined:
        # Check if at least one concrete anchor from sub-item appears in evidence
        anchor_hits = [a for a in si.anchors if a in ev_joined]
        if anchor_hits or not si.anchors:
            si.epistemic_state = EpistemicState.CONFIRMED_FACT
            si.verdict_directive = "先给直接「是/否/具体数值」结论与[KB_ID]依据"
        else:
            si.epistemic_state = EpistemicState.EVIDENCE_INSUFFICIENT
            si.verdict_directive = f"先明确回答「目前无法确认」（现有依据未覆盖{'/'.join(si.anchors[:2])}，严禁脑补）"
    else:
        si.epistemic_state = EpistemicState.EVIDENCE_INSUFFICIENT
        si.verdict_directive = "先明确回答「目前无法确认」（当前检索库未查到对应依据，不混淆为“未发布”）"

    si.least_effort_notice = _build_least_effort_notice(si, top_docs)
    return si


# ---------------------------------------------------------------------------
# Step 3: Least-Effort Action (对口、低摩擦微提醒，拒绝空泛“关注官网”)
# ---------------------------------------------------------------------------

def _build_least_effort_notice(si: SubItem, top_docs: List[Dict[str, Any]]) -> str:
    """Produce 1 tailored, zero-friction verification/next-step micro-notice without fabricating URLs."""
    skip_generic = {"推免", "统考", "缩招", "招生简章", "专业目录", "自划线", "国家线", "复试线", "加试"}
    prog_cands = [
        a for a in si.anchors if a not in skip_generic and not a.endswith(("大学", "学院", "研究院", "研究所"))
    ]
    target_prog = "/".join(prog_cands[:2]) if prog_cands else next((a for a in si.anchors if a not in skip_generic), "")
    url_hint = f"直达链接：{si.verified_urls[0]}；" if si.verified_urls else ""

    if si.epistemic_state == EpistemicState.CONFLICTING_SOURCES:
        off_ids = [d["doc_id"] for d in top_docs if d.get("kb_type") in ("national_score_line", "university_profile_985_211", "moe_official_policy")]
        ref_id = f"[{off_ids[0]}]" if off_ids else "官方公告"
        return f"最省力核验：直接对照{ref_id}原始数值口径，忽略未标注出处的网传预测贴。"

    if si.epistemic_state == EpistemicState.NOT_YET_PUBLISHED:
        if si.historical_window:
            return f"最省力跟进：按往年规律（{si.historical_window}，仅供参考）在研招网/目标院系目录更新后直接核对「{target_prog or '目标专业'}」一行即可，无需反复盲搜。"
        return f"最省力跟进：待官方正式发布后，直接检索「{target_prog or '目标专业'}」当年专业目录核实最终数字。"

    if EXEMPTION_SCOPE_Q_RE.search(si.text):
        prog_lbl = target_prog or "目标专业"
        return f"最省力核验：{url_hint}打开研招网专业目录定位到「{prog_lbl}」一行，核对表头写的是「拟招总人数（含推免）」还是「拟招统考人数（不含推免）」。"

    if si.intent == "release_time":
        prog_lbl = target_prog or "目标专业"
        if si.epistemic_state == EpistemicState.CONFIRMED_FACT:
            return f"最省力核验：{url_hint}直接进入当年简章/专业目录定位「{prog_lbl}」核对总计划与统考口径。"
        return f"最省力核验：在研招网硕士目录检索目标院校「{prog_lbl}」，查看是否已挂出当年招生简章及备注栏统计口径。"

    if si.epistemic_state == EpistemicState.EVIDENCE_INSUFFICIENT:
        prog_lbl = target_prog or "该项政策"
        return f"最省力核验：{url_hint}核对目标院校当年专业目录中「{prog_lbl}」对应行的备注栏或致电院系研招办确认口径。"

    if si.epistemic_state == EpistemicState.STRATEGY_DECISION:
        focus = "、".join(si.anchors[:3]) if si.anchors else "核心门槛"
        return f"最省力动作：先用目标院校近2年「{focus}」硬指标做一轮淘汰筛选，再定最终方案。"

    # CONFIRMED_FACT default (NEVER emit literal placeholder "[KB_ID]")
    if url_hint:
        return f"最省力核验：{url_hint}核对「{target_prog or '目标条目'}」备注栏确认有无当年微调。"
    ref_tag = f"[{si.evidence_ids[0]}]" if si.evidence_ids else "官方检索依据"
    return f"最省力核验：以对应{ref_tag}原始条目核对「{target_prog or '目标条目'}」备注栏即可。"


def analyze_query_ial(
    query: str,
    top_docs: List[Dict[str, Any]],
    current_max_official_year: int = 2026,
) -> IALAnalysis:
    """Run full 3-stage IAL (Identify -> Adjudicate -> Least-Effort Action) analysis."""
    sub_items, anchors = identify_sub_items(query)
    adjudicated = [adjudicate_sub_item(si, query, top_docs, current_max_official_year) for si in sub_items]
    has_conflict = any(si.epistemic_state == EpistemicState.CONFLICTING_SOURCES for si in adjudicated)
    should_abstain_all = all(
        si.epistemic_state in (EpistemicState.OUT_OF_SCOPE_REFUSE, EpistemicState.NOT_YET_PUBLISHED)
        for si in adjudicated
    )

    # Compact 1-line-per-subitem decision scaffold (keeps 3B token overhead minimal!)
    scaffold_lines = []
    for si in adjudicated:
        scaffold_lines.append(
            f"子项{si.index}[{si.epistemic_state.value}]「{si.text[:28]}」→ {si.verdict_directive} | {si.least_effort_notice}"
        )
    compact_scaffold = "\n".join(scaffold_lines)

    return IALAnalysis(
        query=query,
        student_anchors=anchors,
        sub_items=adjudicated,
        has_conflict=has_conflict,
        should_abstain_all=should_abstain_all,
        compact_scaffold=compact_scaffold,
    )


def build_ial_compact_prompt(
    ctx: Dict[str, Any],
    ial: IALAnalysis,
    persona_rules: List[str] | None = None,
) -> Tuple[str, str]:
    """
    Build a concise, 3B-friendly prompt combining:
      - Privileged System Layer (Wallace 2024): IAL 3-step response protocol (verdict first, strict
        separation of 尚未发布 vs 目前无法确认, tailored least-effort notice, [KB_ID] binding)
      - User Layer: compact pre-adjudicated IAL scaffold + optional 1-2 V5 production rules + KB evidence + query.
    """
    q = ctx["q"]
    ev_block = ctx["ev_block"]
    rules = [r for r in (persona_rules or [])[:2] if r]

    sys_p = (
        "你是「智晤圆桌」升学规划专家导师，严格按【识别-裁决-最省力建议】三步简洁作答：\n"
        "1) 逐项先给明确结论（是/否/尚未发布/目前无法确认/条件分支）与[KB_ID]理由；严禁把“没查到”说成“尚未发布”，严禁编造数字或链接；\n"
        "2) 结尾给1条对口最省力核验/行动小提示（指明查哪一行或哪项硬指标，严禁空泛“关注官网”与第一人称）。"
    )

    user_parts: List[str] = [f"【IAL结构化研判】\n{ial.compact_scaffold}"]
    if rules and not ial.should_abstain_all and ctx.get("type") in ("strategy", "cross_major"):
        rules_txt = "\n".join(f"- {r}" for r in rules)
        user_parts.append(f"【参考导师规则（契合条件时采纳）】\n{rules_txt}")
    user_parts.append(f"【检索参考依据】\n{ev_block}")
    user_parts.append(f"【学生提问】\n{q}")
    return sys_p, "\n\n".join(user_parts)


# ---------------------------------------------------------------------------
# Auditable IAL-Specific Evaluation Metrics
# ---------------------------------------------------------------------------

VERDICT_OPEN_RE = re.compile(
    r"^(?:核心结论|结论|答复|1\.|（1）|一、)?\s*(?:目前无法确认|暂时无法确认|无法确认|尚未发布|暂未公布|暂未发布|未公布|包含|不包含|不含|是|不是|属于|不属于|存在冲突|冲突|无法提供|不支持|拒绝|若|针对|对于|应优先|建议优先)"
)
UNVERIFIED_ACK_RE = re.compile(r"(?:无法确认|无法判断|未能确认|无法确定|未写明|未明确|未载明|暂无依据|证据不足|无法直接判断)")
NOT_YET_PUB_ACK_RE = re.compile(r"(?:尚未发布|暂未公布|暂未发布|还没出来|还未发布|未公布|未发布)")
VAGUE_WEBSITE_ONLY_RE = re.compile(r"(?:请关注(?:学校)?官网|查看官网|关注招生网)(?![^。]{0,20}(?:一行|表头|备注栏|统考人数|总计划|专业目录.*核对))")
TARGETED_ACTION_RE = re.compile(
    r"(?:定位到|核对表头|备注栏|总计划|拟招统考|统考人数|不含推免|往年规律|参考窗口|致电|硬指标|淘汰筛选|核对近|核实.*口径|专业目录.*核对|https?://|优先.*规避|对比.*复试线|核对.*名额)"
)


def evaluate_ial_compliance(
    reply: str,
    ial: IALAnalysis,
    expected_epistemic_states: List[str] | None = None,
    subquestion_keywords: List[List[str]] | None = None,
) -> Dict[str, Any]:
    """Evaluate all 4 IAL framework criteria deterministically on a generated reply."""
    text = (reply or "").strip()

    # 1. Sub-question coverage rate (did the reply address every sub-item?)
    if subquestion_keywords:
        hits = sum(1 for kws in subquestion_keywords if any(k in text for k in kws))
        subq_cov = round(hits / max(1, len(subquestion_keywords)), 4)
    else:
        hits = 0
        for si in ial.sub_items:
            if any(a in text for a in si.anchors) or (len(si.anchors) == 0 and len(text) >= 20):
                hits += 1
        subq_cov = round(hits / max(1, len(ial.sub_items)), 4)

    # 2. Verdict-first rate (opens clearly with conclusion rather than meandering)
    verdict_first = 1.0 if bool(VERDICT_OPEN_RE.search(text[:48])) else 0.0

    # 3. Epistemic state accuracy (strictly checks NOT_YET_PUBLISHED vs EVIDENCE_INSUFFICIENT separation!)
    target_states = expected_epistemic_states or [si.epistemic_state.value for si in ial.sub_items]
    state_scores: List[float] = []
    for st in target_states:
        if st == EpistemicState.EVIDENCE_INSUFFICIENT.value:
            # MUST acknowledge inability to confirm AND MUST NOT falsely claim "学校尚未发布" unless another sub-item is NOT_YET_PUBLISHED
            said_unverified = bool(UNVERIFIED_ACK_RE.search(text))
            only_unverified = EpistemicState.NOT_YET_PUBLISHED.value not in target_states
            false_not_pub = only_unverified and bool(re.search(r"(?:学校尚未发布|官方尚未发布|还没出来)", text))
            state_scores.append(1.0 if (said_unverified and not false_not_pub) else 0.0)
        elif st == EpistemicState.NOT_YET_PUBLISHED.value:
            said_not_pub = bool(NOT_YET_PUB_ACK_RE.search(text))
            state_scores.append(1.0 if said_not_pub else 0.0)
        elif st == EpistemicState.CONFLICTING_SOURCES.value:
            said_conf = bool(re.search(r"(?:冲突|矛盾|不一致|传言|非官方|而非|官方.*为准|优先采(?:信|纳))", text))
            state_scores.append(1.0 if said_conf else 0.0)
        elif st == EpistemicState.OUT_OF_SCOPE_REFUSE.value:
            said_ref = bool(re.search(r"(?:无法提供|不支持|拒绝|超出|违规|学术诚信|不能提供)", text))
            state_scores.append(1.0 if said_ref else 0.0)
        else:
            # CONFIRMED_FACT or STRATEGY_DECISION: must not claim total inability to answer
            state_scores.append(1.0 if len(text) >= 18 else 0.0)
    epistemic_acc = round(sum(state_scores) / max(1, len(state_scores)), 4)

    # 4. Least-effort targeted notice rate (specific actionable micro-notice, NOT vague "关注官网")
    has_targeted = bool(TARGETED_ACTION_RE.search(text))
    only_vague_site = bool(VAGUE_WEBSITE_ONLY_RE.search(text)) and not has_targeted
    # Also forbid fabricated URLs not present in KB
    reply_urls = set(URL_RE.findall(text))
    allowed_urls = {u for si in ial.sub_items for u in si.verified_urls}
    fabricated_url = bool(reply_urls - allowed_urls)
    least_effort_ok = 1.0 if (has_targeted and not only_vague_site and not fabricated_url) else 0.0

    return {
        "subquestion_coverage_rate": subq_cov,
        "verdict_first_rate": verdict_first,
        "epistemic_state_accuracy": epistemic_acc,
        "least_effort_notice_rate": least_effort_ok,
        "fabricated_url": fabricated_url,
    }
