"""Live Context-Aware Web Search Bot (`WebSearchAgent`) for 智晤圆桌.

Extracts focused admissions/school/policy search queries from the student's
current question + `SharedWorldModel` context (Codex-style), executes live web
search with official `.edu.cn` / `chsi.com.cn` authority boosting, emits
real-time SSE progress events for the Muse search UI, and converts results into
`EvidenceItem` (`WEB_*`) records fed directly to all roundtable mentors.
"""
from __future__ import annotations

import concurrent.futures
import html
import http.cookiejar
import json
import os
import re
import time
import urllib.parse
import urllib.request
from dataclasses import dataclass, field
from typing import Any, Callable

from ..collaboration.context_memory_bot import TARGET_GROUP_EXPANSIONS
from ..collaboration.protocols import EvidenceItem
from ..collaboration.query_decomposer import (
    CompoundQueryPlan,
    decompose_compound_query,
    doc_violates_exclusion,
)
from ..models.openai_compat import validate_outbound_base_url
from ..substrate.world_model import SharedWorldModel, StudentProfileState

UNIVERSITY_NAME_RE = re.compile(
    r"([\u4e00-\u9fff]{2,12}(?:大学|学院|研究院|理工|师范|财经|政法|医科|农林|邮电|工业|科技|交通))"
)
LEADING_VERB_PREFIX_RE = re.compile(
    r"^(?:请问|想问一下|问一下|我(?:目前|现在)?(?:想|打算|准备|计划|要|在)?|想|打算|准备|计划|报考|申请|考取|考|报|去|在|读|关于|对比|了解|咨询|冲刺|保底|选|看)+"
)
UNIVERSITY_ALIAS_RE = re.compile(
    r"(清华|北大|清北|复旦|上交|浙大|南大|中科大|哈工大|北航|北理|北邮|西电|成电|电子科大|华科|武大|川大|山大|厦大|中大|吉大|同济|南开|天大|大工|西交|东南|华南理工|中科院|国防科大|华五|C9|985|211|双一流)"
)
MAJOR_KW_RE = re.compile(
    r"(计算机|软件工程|人工智能|AI|电子信息|控制工程|通信工程|自动化|机械工程|临床医学|金融|法硕|统计学|数据科学|网络安全|物联网|集成电路|材料科学与工程|材料工程|材料物理|材料化学|材料专业|高分子材料|新能源材料|电气|经济学|心理学|新闻传播|408|11408|专硕|学硕)"
)
POLICY_KW_RE = re.compile(
    r"(招生简章|专业目录|复试分数线|复试线|国家线|报录比|推免|保研|夏令营|预推免|调剂|学费|奖学金|助学金|一志愿|保护一志愿|跨考|考纲|科目|秋招|就业|直博|硕博连读|录取)"
)
NON_SCHOOL_PREFIXES = ("双非", "国内", "目标", "报考", "本科", "专业", "普通", "重点", "名牌", "高校", "这个", "那个", "哪些", "什么", "还是", "或者", "对比")
OFFICIAL_DOMAINS = (".edu.cn", "chsi.com.cn", "moe.gov.cn", "eol.cn", "kaoyan.com")
USER_AGENT = (
    "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 "
    "(KHTML, like Gecko) Chrome/131.0.0.0 Safari/537.36"
)


@dataclass
class WebSource:
    id: str
    title: str
    url: str
    domain: str
    snippet: str
    query: str
    is_official: bool = False
    policy_year: int | None = None
    page_excerpt: str = ""
    from_full_page: bool = False

    def to_public_dict(self) -> dict[str, Any]:
        return {
            "id": self.id,
            "title": self.title,
            "url": self.url,
            "domain": self.domain,
            "snippet": self.snippet,
            "query": self.query,
            "is_official": self.is_official,
            "policy_year": self.policy_year,
            "page_excerpt": self.page_excerpt,
            "from_full_page": self.from_full_page,
        }


@dataclass
class SearchPlan:
    should_search: bool
    queries: list[str] = field(default_factory=list)
    focus_keywords: list[str] = field(default_factory=list)
    detected_schools: list[str] = field(default_factory=list)
    target_tier_groups: list[str] = field(default_factory=list)
    novel_schools: list[str] = field(default_factory=list)
    excluded_schools: list[str] = field(default_factory=list)
    excluded_tier_groups: list[str] = field(default_factory=list)
    target_advisors: list[str] = field(default_factory=list)
    research_topics: list[str] = field(default_factory=list)
    logic_archetypes: list[str] = field(default_factory=list)
    stage_tok: str = "考研"
    reason: str = ""
    decomposition: CompoundQueryPlan | None = None

    def expanded_active_schools(self) -> list[str]:
        excl = set(self.excluded_schools or [])
        expanded: list[str] = list(self.detected_schools or [])
        for grp in self.target_tier_groups or []:
            for member in TARGET_GROUP_EXPANSIONS.get(grp, {}).get("members", []):
                if member not in excl and member not in expanded:
                    expanded.append(member)
        return expanded


def _dedupe_keep_order(items: list[str]) -> list[str]:
    seen: set[str] = set()
    out: list[str] = []
    for item in items:
        clean = item.strip()
        if clean and clean not in seen:
            seen.add(clean)
            out.append(clean)
    return out


def _clean_university_match(raw: str) -> str:
    s = raw.strip()
    s = LEADING_VERB_PREFIX_RE.sub("", s)
    for p in NON_SCHOOL_PREFIXES:
        if s.startswith(p) and len(s) > len(p) + 1:
            s = s[len(p):]
    if any(s.startswith(p) for p in ("哪个", "什么", "哪些", "目标", "报考", "我的", "这所", "国内")):
        return ""
    if len(s) < 3 or s in {"大学生", "研究生", "医学院", "计算机学院", "信息学院", "研究生院"}:
        return ""
    return s


def extract_search_plan(
    message: str,
    profile: StudentProfileState | None = None,
    world: SharedWorldModel | None = None,
    local_evidence: dict[str, EvidenceItem] | None = None,
    decomposition: CompoundQueryPlan | None = None,
) -> SearchPlan:
    """v1.22.4 ContextMemory-Powered MA-RAG + Exclusion-RAG Multi-Facet Search Planner.

    Reads `world.context_ledger` so even short follow-ups ("考研") launch targeted queries
    for the student's real background (e.g. 东北大学/985/软件工程), target schools or target
    tier groups (e.g. 华五 -> 复旦/上交/浙大/南大/中科大), and specific advisors.
    """
    raw_msg = (message or "").strip()
    ledger = (world.context_ledger if world and isinstance(world.context_ledger, dict) else {}) or {}
    has_rich_ledger = bool(
        ledger.get("target_schools")
        or ledger.get("target_tier_groups")
        or ledger.get("background_school")
        or ledger.get("major")
        or ledger.get("target_advisors")
    )
    if not raw_msg and not has_rich_ledger:
        return SearchPlan(should_search=False, reason="empty_message")

    # Skip pure chitchat ONLY when there is no active session context ledger
    if (
        not has_rich_ledger
        and len(re.findall(r"[\u4e00-\u9fffA-Za-z0-9]", raw_msg)) < 4
        and not POLICY_KW_RE.search(raw_msg)
    ):
        return SearchPlan(should_search=False, reason="short_chitchat")

    ledger_major = str(ledger.get("target_major") or ledger.get("major") or "").strip()
    eff_major = ledger_major or (
        profile.major if profile and not (world and world.profile_seeded_from_twin) else None
    )
    bg_school = str(ledger.get("background_school") or "").strip()
    prior_ledger_targets = list(ledger.get("target_schools") or [])
    prior_world_targets = list(world.active_target_schools) if world and world.active_target_schools else []
    persisted_bg_as_target = bool(
        bg_school and (bg_school in prior_ledger_targets or bg_school in prior_world_targets)
    )
    prev_targets_clean = [
        s for s in prior_world_targets
        if s and (s != bg_school or persisted_bg_as_target)
    ]
    decomp = decomposition or decompose_compound_query(
        raw_msg,
        profile_major=eff_major,
        profile_target_paths=list(ledger.get("target_paths") or (profile.target_paths if profile else []) or []),
        prev_active_schools=prev_targets_clean or None,
        prev_excluded_schools=list(world.excluded_schools) if world and world.excluded_schools else None,
    )
    if not bg_school and decomp.background_schools:
        bg_school = decomp.background_schools[0]

    # v1.22.6 Mem0/Zep Exclusion & Background Protection:
    # NEVER treat undergrad background school (e.g. 东北大学) or invalidated target groups (e.g. 不想考华五) as active targets!
    excluded_groups = set(str(g) for g in (ledger.get("excluded_tier_groups") or []) if g)
    excluded_group_members = {
        m for g in excluded_groups for m in TARGET_GROUP_EXPANSIONS.get(g, {}).get("members", [])
    }
    excluded_schools = list(
        dict.fromkeys([*decomp.negated_schools, *(ledger.get("excluded_schools") or []), *sorted(excluded_group_members)])
    )
    excluded_set = set(excluded_schools)

    explicit_bg_as_target = bool(
        bg_school
        and (
            persisted_bg_as_target
            or re.search(rf"(?:留本校|考本校|保本校|本校保研|本校考研|本校直博|报考{re.escape(bg_school)})", raw_msg)
        )
    )
    active_schools = list(decomp.active_target_schools) or list(ledger.get("target_schools") or [])
    active_schools = [
        s
        for s in active_schools
        if s not in excluded_set and not (bg_school and s == bg_school and not explicit_bg_as_target)
    ]

    target_groups = [
        str(g) for g in (ledger.get("target_tier_groups") or []) if g and str(g) not in excluded_groups
    ]
    excluded_groups_lower = {g.lower() for g in excluded_groups}
    if not target_groups:
        for grp in ("清北", "华五", "C9", "中坚九校", "两电一邮"):
            if (
                re.search(re.escape(grp), raw_msg, re.I)
                and grp.lower() not in excluded_groups_lower
                and not re.search(
                    rf"(?:不想考|不考|不去|放弃|不再考|不再考虑|不考虑|排除|换掉).{{0,6}}{re.escape(grp)}",
                    raw_msg,
                    re.I,
                )
                and not re.search(
                    rf"{re.escape(grp)}(?:[\s、和与及跟或]+(?:清北|华五|C9|中坚九校|两电一邮))*"
                    rf"(?:以外|之外|(?:我|本人|自己)?(?:都|也|已经|现在|暂时|先)?(?:算了|不想考|不打算考|不考|不去|不报|不申|不选|放弃|不再考虑|不考虑|不冲|排除|排掉|换掉|划掉))",
                    raw_msg,
                    re.I,
                )
            ):
                target_groups.append(grp)
    school_tier = str(ledger.get("school_tier") or (profile.school_tier if profile and not (world and world.profile_seeded_from_twin) else "") or "").strip()
    majors = _dedupe_keep_order(
        ([str(ledger.get("target_major"))] if ledger.get("target_major") else [])
        + list(decomp.majors)
        + ([str(ledger.get("major"))] if ledger.get("major") else [])
    )
    major_tok = majors[0] if majors else ""
    policies = list(decomp.policies)
    advisors = list(decomp.target_advisors) or list(ledger.get("target_advisors") or [])
    research_topics = list(decomp.research_topics) or list(ledger.get("research_topics") or [])
    target_paths = list(ledger.get("target_paths") or (profile.target_paths if profile else []) or [])
    degree_tok = (decomp.degree_types or ledger.get("degree_types") or [""])[0]
    region = (profile.target_region or "").strip() if profile else ""

    # Check which ACTIVE target schools are absent from local retrieved KB (NEVER list undergrad bg_school!)
    local_corpus = " ".join(
        f"{d.source} {d.student_context} {d.mentor_response}"
        for d in (local_evidence or {}).values()
    )
    novel_schools = [s for s in active_schools if s not in local_corpus]

    focus_keywords = _dedupe_keep_order(
        active_schools[:2]
        + target_groups[:1]
        + advisors[:1]
        + research_topics[:1]
        + majors[:1]
        + ([bg_school] if bg_school and not active_schools and not target_groups else [])
        + policies[:2]
    )[:6]

    # Build up to 3 concise CRAG-style role-aligned queries (3-5 crisp terms -> far higher recall than 10-term bloat!)
    expanded_active_for_plan = list(dict.fromkeys([
        *active_schools,
        *(m for g in target_groups for m in TARGET_GROUP_EXPANSIONS.get(g, {}).get("members", []) if m not in excluded_set),
    ]))
    excl_groups_list = sorted(excluded_groups)
    queries: list[str] = []
    for q in decomp.search_queries:
        if bg_school and bg_school in q and not explicit_bg_as_target:
            continue
        if excluded_schools or excl_groups_list:
            violates, _ = doc_violates_exclusion(
                q,
                excluded_schools=excluded_schools,
                active_target_schools=expanded_active_for_plan,
                excluded_tier_groups=excl_groups_list,
            )
            if violates:
                continue
        queries.append(q)
    negated_baoyan = bool(
        re.search(
            r"(?:放弃|不打算|不想|不再考虑|无望|没戏|保不了)[^，。！？；;\n]{0,4}(?:保研|推免)|(?:保研|推免)(?:放弃|没戏|无望|算了)",
            raw_msg,
        )
    )
    is_baoyan = bool(
        (not negated_baoyan and re.search(r"保研|推免|夏令营|预推免", raw_msg))
        or ("保研" in target_paths and "考研" not in target_paths and not negated_baoyan)
    )
    stage_tok = "保研 推免" if is_baoyan else "考研"
    cs_major_re = re.compile(r"计算机|软件|人工智能|网安|网络安全|网络空间安全|数据科学|大数据|408|机试|CS", re.I)
    is_cs_context = bool(
        (major_tok and cs_major_re.search(major_tok))
        or (not major_tok and cs_major_re.search(raw_msg))
        or re.search(r"408|机试", raw_msg)
    )
    explicit_year_tok = str(decomp.target_year) if decomp.target_year else ""
    if active_schools and len(queries) < 3:
        tail_tok = (
            "夏令营 预推免 考核"
            if is_baoyan
            else ("复试 408" if is_cs_context else "复试 分数线")
        )
        q3 = " ".join(
            tok for tok in [active_schools[0], explicit_year_tok, major_tok, degree_tok or stage_tok, tail_tok] if tok
        ).strip()
        queries.append(q3)
    elif target_groups:
        # Target university group (e.g. 清北 = 清华大学/北京大学, 华五 = 复旦/上交/浙大/南大/中科大!)
        # Strictly filter out any explicitly excluded member (e.g. "想考华五，但不考复旦" MUST NOT query 复旦大学!)
        grp = target_groups[0]
        grp_info = TARGET_GROUP_EXPANSIONS.get(grp, {})
        members = [m for m in (grp_info.get("members") or []) if m not in excluded_set]
        m1 = members[0] if members else grp
        m2 = members[1] if len(members) > 1 else (members[0] if members else grp)
        if is_baoyan:
            q1 = " ".join(tok for tok in [m1, explicit_year_tok, major_tok, stage_tok, "夏令营 预推免 条件"] if tok).strip()
            q2 = " ".join(tok for tok in [m2, explicit_year_tok, major_tok, stage_tok, "推免 接收办法 名额"] if tok).strip()
            q3 = " ".join(tok for tok in [grp, explicit_year_tok, major_tok, stage_tok, "考核 面试 门槛"] if tok).strip()
        else:
            q1_tail = "408 复试分数线" if is_cs_context else "复试分数线 招生简章"
            q3_tail = "复试 机试 难度" if is_cs_context else "复试 面试 难度"
            q1 = " ".join(tok for tok in [m1, explicit_year_tok, major_tok, stage_tok, q1_tail] if tok).strip()
            q2 = " ".join(tok for tok in [m2, explicit_year_tok, major_tok, stage_tok, "招生目录 统考名额"] if tok).strip()
            q3 = " ".join(tok for tok in [grp, explicit_year_tok, major_tok, stage_tok, q3_tail] if tok).strip()
        queries.extend([q1, q2, q3])
    elif not queries:
        tier_tok = school_tier
        if not tier_tok:
            for tier_m in re.finditer(r"(985|211|双一流|C9|华五|双非)", raw_msg, re.I):
                cand_tier = tier_m.group(1)
                if cand_tier.lower() not in excluded_groups_lower:
                    tier_tok = cand_tier
                    break
        q1_parts = [bg_school or tier_tok, region, major_tok, " ".join(policies[:3]) or " ".join(target_paths[:2]) or f"{stage_tok} 升学政策"]
        q1 = " ".join(p for p in q1_parts if p).strip()
        if q1:
            queries.append(f"{q1} 最新")
        year_tok = str(decomp.target_year) if decomp.target_year else "最新"
        if ("考研" in raw_msg or "考研" in target_paths) and ("秋招" in raw_msg or "就业" in raw_msg or "就业" in target_paths):
            q2 = " ".join(p for p in [major_tok, tier_tok, f"考研 就业 秋招 对比 {year_tok}"] if p).strip()
            queries.append(q2)
        elif major_tok:
            q2_tail = (
                f"夏令营 预推免 申请条件 {year_tok}"
                if is_baoyan
                else (f"择校 复试分数线 408 {year_tok}" if is_cs_context else f"择校 复试分数线 {year_tok}")
            )
            q2 = " ".join(p for p in [bg_school or tier_tok, major_tok, stage_tok, q2_tail] if p).strip()
            queries.append(q2)

    queries = _dedupe_keep_order(queries)[:3]
    if not queries:
        queries = [f"{raw_msg[:42]} 国内升学 政策 最新"]

    if advisors and active_schools:
        reason = (
            f"已识别复合提问：同步核查「{active_schools[0]}{decomp.target_colleges[0] if decomp.target_colleges else ''} "
            f"{advisors[0]}导师」研究方向与目标专业招生要求"
        )
    elif target_groups:
        grp_lbl = TARGET_GROUP_EXPANSIONS.get(target_groups[0], {}).get("label", target_groups[0])
        stage_desc = "保研推免门槛、夏令营与面试要求" if is_baoyan else "考研门槛、科目与复试要求"
        reason = f"结合上下文档案（{bg_school or school_tier or '当前背景'}·{major_tok or '目标专业'}），同步联网检索「{grp_lbl}」最新{stage_desc}"
    elif novel_schools:
        reason = f"本地知识库未完整覆盖「{'、'.join(novel_schools[:2])}」，同步联网检索最新官方与升学资料"
    elif excluded_schools and active_schools:
        reason = f"已排除「{'、'.join(excluded_schools[:2])}」，聚焦「{'、'.join(active_schools[:2])}」同步联网检索"
    else:
        reason = "结合你的上下文档案与核心关注点，同步联网检索最新升学与院校动态"

    return SearchPlan(
        should_search=True,
        queries=queries,
        focus_keywords=focus_keywords,
        detected_schools=active_schools,
        target_tier_groups=list(target_groups),
        novel_schools=novel_schools,
        excluded_schools=excluded_schools,
        excluded_tier_groups=sorted(excluded_groups),
        target_advisors=list(advisors),
        research_topics=list(research_topics),
        logic_archetypes=list(decomp.logic_archetypes),
        stage_tok=stage_tok,
        reason=reason,
        decomposition=decomp,
    )


def _extract_domain(url: str) -> str:
    try:
        host = urllib.parse.urlparse(url).netloc.lower()
        return host[4:] if host.startswith("www.") else host
    except Exception:
        return ""


def _is_official_domain(domain: str) -> bool:
    """Exact/subdomain official-domain check (prevents substring spoofing like fake-moe.gov.cn.evil.com)."""
    dom = (domain or "").strip().lower().split(":", 1)[0].rstrip(".")
    if not dom:
        return False
    for official in OFFICIAL_DOMAINS:
        o = official.strip().lower()
        if not o:
            continue
        if o.startswith("."):
            if dom.endswith(o):
                return True
        elif dom == o or dom.endswith("." + o):
            return True
    return False


def _detect_year(text: str) -> int | None:
    years = [int(y) for y in re.findall(r"(?<!\d)(202[4-9]|2030)(?!\d)", text or "")]
    return max(years) if years else None


def _search_tavily(query: str, max_results: int, timeout_s: float) -> list[dict[str, str]]:
    api_key = os.environ.get("TAVILY_API_KEY", "").strip()
    if not api_key:
        return []
    body = json.dumps({
        "api_key": api_key,
        "query": query,
        "search_depth": "basic",
        "max_results": max_results,
    }).encode("utf-8")
    req = urllib.request.Request(
        "https://api.tavily.com/search",
        data=body,
        method="POST",
        headers={"Content-Type": "application/json", "User-Agent": USER_AGENT},
    )
    with urllib.request.urlopen(req, timeout=timeout_s) as resp:
        data = json.loads(resp.read().decode("utf-8", errors="ignore"))
    out = []
    for item in (data.get("results") or [])[:max_results]:
        out.append({
            "title": str(item.get("title") or "").strip(),
            "url": str(item.get("url") or "").strip(),
            "snippet": str(item.get("content") or "").strip(),
        })
    return out


class _SafeRedirectHandler(urllib.request.HTTPRedirectHandler):
    """Validate every redirect hop against SSRF targets (loopback/private/metadata IPs)."""

    max_redirections = 3

    def redirect_request(self, req, fp, code, msg, headers, newurl):
        validate_outbound_base_url(newurl, allow_private=False)
        return super().redirect_request(req, fp, code, msg, headers, newurl)


def _decode_http_bytes(raw_bytes: bytes, content_type: str = "") -> str:
    """Decode HTML bytes honoring Content-Type / meta charset with GB18030 fallback for .edu.cn pages."""
    if not raw_bytes:
        return ""
    charset = ""
    if m_ct := re.search(r"charset=([A-Za-z0-9_\-]+)", content_type or "", re.I):
        charset = m_ct.group(1).strip().lower()
    if not charset:
        head_ascii = raw_bytes[:2048].decode("ascii", errors="ignore")
        if m_meta := re.search(r'charset\s*=\s*["\']?([A-Za-z0-9_\-]+)', head_ascii, re.I):
            charset = m_meta.group(1).strip().lower()
    if charset in {"gb2312", "gbk", "gb18030"}:
        return raw_bytes.decode("gb18030", errors="ignore")
    if charset:
        try:
            return raw_bytes.decode(charset, errors="ignore")
        except LookupError:
            pass
    try:
        return raw_bytes.decode("utf-8")
    except UnicodeDecodeError:
        utf_text = raw_bytes.decode("utf-8", errors="replace")
        if utf_text.count("\ufffd") > max(8, len(utf_text) // 40):
            try:
                return raw_bytes.decode("gb18030", errors="ignore")
            except Exception:
                pass
        return utf_text.replace("\ufffd", "")


def _http_get_text(url: str, timeout_s: float, max_bytes: int = 320_000) -> str:
    """Cookie-aware, SSRF-hardened HTTP GET helper required by Chinese search engines (360/Sogou)."""
    validate_outbound_base_url(url, allow_private=False)
    cj = http.cookiejar.CookieJar()
    opener = urllib.request.build_opener(urllib.request.HTTPCookieProcessor(cj), _SafeRedirectHandler())
    opener.addheaders = [
        ("User-Agent", USER_AGENT),
        ("Accept", "text/html,application/xhtml+xml;q=0.9,*/*;q=0.8"),
        ("Accept-Language", "zh-CN,zh;q=0.9"),
    ]
    with opener.open(url, timeout=timeout_s) as resp:
        raw_bytes = resp.read(max_bytes)
        content_type = resp.headers.get("Content-Type", "") if getattr(resp, "headers", None) else ""
        return _decode_http_bytes(raw_bytes, content_type)


def _search_so360(query: str, max_results: int, timeout_s: float) -> list[dict[str, str]]:
    """360 Search (so.com) zero-key Chinese web search extractor."""
    params = urllib.parse.urlencode({"q": query})
    body = _http_get_text(f"https://www.so.com/s?{params}", timeout_s)

    items = re.findall(r'<li[^>]*class="[^"]*res-list[^"]*"[^>]*>(.*?)</li>', body, re.S)
    results: list[dict[str, str]] = []
    for block in items:
        m_a = re.search(r'<h3[^>]*class="[^"]*res-title[^"]*"[^>]*>.*?<a[^>]*href="([^"]+)"[^>]*>(.*?)</a>', block, re.S)
        if not m_a:
            continue
        m_md = re.search(r'data-mdurl="([^"]+)"', block)
        href = html.unescape(m_md.group(1) if m_md else m_a.group(1)).strip()
        title = re.sub(r"\s+", " ", html.unescape(re.sub(r"<[^>]+>", "", m_a.group(2)))).strip()

        m_p = (
            re.search(r'<p[^>]*class="[^"]*res-desc[^"]*"[^>]*>(.*?)</p>', block, re.S)
            or re.search(r'<div[^>]*class="[^"]*res-rich[^"]*"[^>]*>(.*?)</div>', block, re.S)
            or re.search(r"<p[^>]*>(.*?)</p>", block, re.S)
        )
        snippet = ""
        if m_p:
            snippet = re.sub(r"\s+", " ", html.unescape(re.sub(r"<[^>]+>", "", m_p.group(1)))).strip()
            snippet = re.sub(r"^\d{4}[-/年]\d{1,2}[-/月]\d{1,2}日?\s*[-·•]?\s*", "", snippet)
        if not title or not href.startswith(("http://", "https://")):
            continue
        results.append({"title": title[:90], "url": href, "snippet": (snippet or title)[:220]})
        if len(results) >= max_results * 3:
            break
    return results


def _search_sogou(query: str, max_results: int, timeout_s: float) -> list[dict[str, str]]:
    """Sogou Search (sogou.com) fallback zero-key Chinese web search extractor."""
    params = urllib.parse.urlencode({"query": query})
    body = _http_get_text(f"https://www.sogou.com/web?{params}", timeout_s)

    blocks = re.findall(r'<div[^>]*class="[^"]*(?:vrwrap|rb)[^"]*"[^>]*>(.*?)</div>\s*</div>', body, re.S)
    results: list[dict[str, str]] = []
    for block in blocks:
        m_a = re.search(r'<h3[^>]*>.*?<a[^>]*href="([^"]+)"[^>]*>(.*?)</a>', block, re.S)
        if not m_a:
            continue
        href = html.unescape(m_a.group(1)).strip()
        if href.startswith("/"):
            href = f"https://www.sogou.com{href}"
        title = re.sub(r"\s+", " ", html.unescape(re.sub(r"<[^>]+>", "", m_a.group(2)))).strip()
        m_p = re.search(r'<p[^>]*class="[^"]*(?:star-wiki|space-txt|str_info)[^"]*"[^>]*>(.*?)</p>', block, re.S) or re.search(
            r"<p[^>]*>(.*?)</p>", block, re.S
        )
        snippet = re.sub(r"\s+", " ", html.unescape(re.sub(r"<[^>]+>", "", m_p.group(1)))).strip() if m_p else ""
        if not title or not href.startswith(("http://", "https://")):
            continue
        results.append({"title": title[:90], "url": href, "snippet": (snippet or title)[:220]})
        if len(results) >= max_results * 3:
            break
    return results


_FACT_DENSITY_RE = re.compile(
    r"408|11408|初试|复试|分数线|国家线|专业目录|招生简章|招生人数|拟招生|名额|学制|学费|报录比|推免|保研|夏令营|笔试|面试|考试科目|参考书|一志愿|调剂|专硕|学硕|就业|秋招"
)
_NOISE_LINE_RE = re.compile(
    r"版权所有|ICP备|联系我们|网站地图|热点链接|诚聘英才|设为首页|加入收藏|点击查看|登录|注册|扫描二维码|分享到|Copyright|All Rights Reserved",
    re.I,
)


def _extract_verbatim_from_html(raw_html: str, keywords: list[str], query: str) -> str:
    """Extract the most query-relevant clean verbatim passage directly from a webpage HTML."""
    if not raw_html or "<html" not in raw_html[:2000].lower() and "<p" not in raw_html.lower():
        return ""
    cleaned = re.sub(r"<(?:script|style|noscript|svg|nav|header|footer|aside|form)[^>]*>.*?</(?:script|style|noscript|svg|nav|header|footer|aside|form)>", " ", raw_html, flags=re.S | re.I)
    cleaned = re.sub(r"<!--.*?-->", " ", cleaned, flags=re.S)
    cleaned = re.sub(r"</?(?:p|div|li|br|tr|h[1-6]|article|section)[^>]*>", "\n", cleaned, flags=re.I)
    cleaned = html.unescape(re.sub(r"<[^>]+>", "", cleaned))

    kw_tokens = _dedupe_keep_order(
        [k.lower() for k in keywords if len(k) >= 2]
        + [t.lower() for t in re.findall(r"[\u4e00-\u9fff]{2,}|[A-Za-z0-9]{2,}", query) if t not in {"最新", "了解", "一下", "什么", "怎么"}]
    )

    candidates: list[tuple[float, str]] = []
    for raw_line in re.split(r"[\r\n]+", cleaned):
        line = _clean_web_text(raw_line)
        cjk_len = len(re.findall(r"[\u4e00-\u9fff]", line))
        if cjk_len < 16 or _NOISE_LINE_RE.search(line):
            continue
        # Split overly long paragraphs into 1-2 clean sentences
        sents = [s.strip() for s in re.split(r"(?<=[。！？；])", line) if len(re.findall(r"[\u4e00-\u9fff]", s)) >= 14]
        chunks = []
        if sents:
            for i in range(len(sents)):
                combo = sents[i]
                if i + 1 < len(sents) and len(combo) + len(sents[i + 1]) <= 155:
                    combo = f"{combo}{sents[i + 1]}"
                chunks.append(combo[:165].strip())
        else:
            chunks = [line[:165].strip()]

        for chunk in chunks:
            low = chunk.lower()
            kw_hits = sum(1 for k in kw_tokens if k in low)
            fact_hits = len(_FACT_DENSITY_RE.findall(chunk))
            if kw_hits == 0 and fact_hits == 0:
                continue
            score = kw_hits * 3.0 + fact_hits * 1.6 + min(len(chunk), 130) / 80.0
            candidates.append((score, chunk))

    if not candidates:
        return ""
    candidates.sort(key=lambda x: x[0], reverse=True)
    best = candidates[0][1].strip()
    if best and best[-1] not in "。！？.?!":
        best = best.rstrip("，,、；;：:") + "。"
    return best


def _fetch_page_excerpt(url: str, keywords: list[str], query: str, timeout_s: float = 3.2) -> str:
    """Safely fetch a webpage and extract a clean verbatim passage relevant to the user's question."""
    if not url.startswith(("http://", "https://")):
        return ""
    if any(ext in url.lower() for ext in (".pdf", ".doc", ".docx", ".xls", ".zip", "so.com/link", "sogou.com/link")):
        return ""
    try:
        raw_html = _http_get_text(url, timeout_s=timeout_s, max_bytes=220_000)
        return _extract_verbatim_from_html(raw_html, keywords, query)
    except Exception:
        return ""


def _infer_point_label(title: str, quote: str) -> str:
    hay = f"{title} {quote}"
    if re.search(r"导师|教授|副教授|博导|硕导|研究方向|课题组|个人主页|教师简介", hay):
        return "目标导师与研究方向"
    if re.search(r"专业目录|招生目录|调整|科目|408|初试", hay):
        return "招生目录与初试科目"
    if re.search(r"复试|分数线|国家线|复试指南|复试比例", hay):
        return "复试线与复试要求"
    if re.search(r"报录比|竞争|录取|冷门|名额", hay):
        return "报录比与竞争参考"
    if re.search(r"推免|保研|夏令营|预推免", hay):
        return "推免与夏令营政策"
    if re.search(r"秋招|就业|实习|薪资", hay):
        return "就业与秋招对比"
    if re.search(r"招生简章|简章|学费|学制", hay):
        return "招生简章要点"
    return "相关网页要点"


def _build_ai_web_summary(sources: list[WebSource], plan: SearchPlan) -> dict[str, Any]:
    """Build intuitive, verbatim-quote AI summary directly from fetched web sources."""
    if not sources:
        return {"headline": "", "items": []}
    label_parts = _dedupe_keep_order(
        plan.detected_schools[:2] + plan.target_tier_groups[:1] + plan.target_advisors[:1] + plan.research_topics[:1]
    ) or plan.focus_keywords[:3]
    topic_label = " · ".join(label_parts[:4]) or "你的提问"
    items: list[dict[str, Any]] = []
    seen_quotes: set[str] = set()
    for src in sources[:4]:
        quote = (src.page_excerpt or src.snippet or src.title).strip()
        if not quote or quote in seen_quotes:
            continue
        seen_quotes.add(quote)
        if quote[-1] not in "。！？.?!…":
            quote = quote.rstrip("，,、；;：:") + "。"
        items.append({
            "point": _infer_point_label(src.title, quote),
            "quote": quote,
            "source_id": src.id,
            "source_title": src.title,
            "source_domain": src.domain,
            "source_url": src.url,
            "is_official": src.is_official,
            "from_full_page": src.from_full_page,
        })
    headline = f"围绕「{topic_label}」，已为你读取网页并摘录 {len(items)} 条核心原文："
    return {"headline": headline, "items": items}


def _clean_web_text(text: str) -> str:
    """Strip SEO title underscores, navigation crumbs, and raw domain junk before feeding mentors."""
    s = re.sub(r"https?://\S+|www\.\S+|bbs[,.][a-zA-Z0-9,.\-]+", "", text or "")
    s = re.sub(r"(?:_[a-zA-Z0-9\u4e00-\u9fff]{1,12}){2,}", "", s)
    s = re.sub(r"\s*[-–—|｜]\s*(?:360文库|搜狐|网易|CSDN博客|知乎).*$", "", s)
    s = re.sub(r"热点链接[^\u4e00-\u9fff]{0,4}(?:诚聘英才|English)+", "", s)
    return re.sub(r"\s+", " ", s).strip()


def _is_query_relevant(query: str, title: str, snippet: str, url: str = "") -> bool:
    """Strict relevance guard preventing off-topic, ancient (<2022), empty Q&A metadata, or Gaokao noise."""
    hay = f"{title} {snippet}".lower()
    url_low = (url or "").lower()
    if any(bad in url_low for bad in ("wenku.so.com", "ai.so.com")) or re.search(r"201\d年", hay):
        return False
    # Reject empty wenda.so.com metadata snippets ("最佳答案回答时间：2024年11月20日 - 1个回答")
    if re.search(r"最佳答案回答时间.{0,24}\d+个回答", snippet or "") and len(re.findall(r"[\u4e00-\u9fff]", snippet or "")) < 26:
        return False
    if any(k in query for k in ("考研", "硕士", "专硕", "学硕", "408", "保研", "推免")):
        if "gaokao" in url_low or any(bad in hay for bad in ("掌上高考", "高考录取", "选科要求", "本科招生网", "全国最低为")):
            return False
    tokens = [
        tok.lower()
        for tok in re.findall(r"[\u4e00-\u9fff]{2,}|[A-Za-z0-9]{2,}", query)
        if tok not in {"最新", "国内", "升学", "对比", "信息", "问题"}
    ]
    if not tokens:
        return True
    hits = sum(1 for t in tokens if t in hay)
    return hits >= 1


class WebSearchAgent:
    """Live web search bot that augments local RAG evidence with real-time web results."""

    def __init__(
        self,
        *,
        enabled: bool | None = None,
        max_results_per_query: int = 3,
        max_total_results: int = 6,
        per_query_timeout_s: float = 5.0,
        total_budget_s: float = 8.5,
        search_backend: Callable[[str, int, float], list[dict[str, str]]] | None = None,
    ):
        if enabled is None:
            env_flag = os.environ.get("COLLAB_MAS_WEB_SEARCH", "").strip().lower()
            offline_only = os.environ.get("COLLAB_MAS_OFFLINE_ONLY", "").strip().lower() in {"1", "true", "yes"}
            if env_flag in {"0", "false", "no", "off"}:
                enabled = False
            elif env_flag in {"1", "true", "yes", "on"}:
                enabled = not offline_only
            elif offline_only:
                enabled = False
            else:
                # Default enabled in live server; disabled automatically during offline pytest unless mocked
                enabled = not bool(os.environ.get("PYTEST_CURRENT_TEST"))
        self.enabled = enabled
        self.max_results_per_query = max_results_per_query
        self.max_total_results = max_total_results
        self.per_query_timeout_s = per_query_timeout_s
        self.total_budget_s = total_budget_s
        self._custom_backend = search_backend

    def _run_query(self, query: str, timeout_s: float) -> list[dict[str, str]]:
        if self._custom_backend is not None:
            return self._custom_backend(query, self.max_results_per_query, timeout_s)
        # 1) Optional Tavily API if configured
        if os.environ.get("TAVILY_API_KEY", "").strip():
            try:
                hits = [
                    h for h in _search_tavily(query, self.max_results_per_query, timeout_s)
                    if _is_query_relevant(query, h.get("title", ""), h.get("snippet", ""), h.get("url", ""))
                ]
                if hits:
                    return hits
            except Exception:
                pass
        # 2) Zero-key 360 Search (so.com) — fast, reliable Chinese university results
        try:
            hits = [
                h for h in _search_so360(query, self.max_results_per_query, timeout_s)
                if _is_query_relevant(query, h.get("title", ""), h.get("snippet", ""), h.get("url", ""))
            ]
            if hits:
                return hits
        except Exception:
            pass
        # 3) Sogou fallback
        try:
            return [
                h for h in _search_sogou(query, self.max_results_per_query, timeout_s)
                if _is_query_relevant(query, h.get("title", ""), h.get("snippet", ""), h.get("url", ""))
            ]
        except Exception:
            return []

    @staticmethod
    def _refine_queries_with_llm(
        llm_provider: Any,
        message: str,
        plan: SearchPlan,
        timeout_s: float = 5.0,
    ) -> tuple[list[str], bool]:
        """Mode 2 Cloud API query planner: refines up to 3 high-precision search queries respecting exclusions.

        Returns `(queries, llm_actually_used)` so callers never falsely report `llm_powered=True` on fallback.
        """
        if llm_provider is None or not hasattr(llm_provider, "generate"):
            return list(plan.queries), False
        try:
            excl_terms = _dedupe_keep_order([*plan.excluded_schools, *plan.excluded_tier_groups])
            excl_note = f"严禁包含已排除高校/层次：{'、'.join(excl_terms[:6])}。" if excl_terms else ""
            stage_hint = (
                "夏令营、预推免、接收办法或推免考核（严禁掺入考研统考或408）"
                if "保研" in (plan.stage_tok or "")
                else "高校官网招生简章、分数线、专业课考纲或复试要求"
            )
            year_note = (
                f"若学生指定了届别（{plan.decomposition.target_year}），请保留该年份。"
                if plan.decomposition and plan.decomposition.target_year
                else ""
            )
            sys_prompt = (
                "你是升学联网检索规划助手（WebSearchAgent）。根据学生提问与关键词，输出 1~3 条最精准的中文搜索词"
                f"（每条 3~6 个词，适合检索{stage_hint}）。"
                f"{excl_note}{year_note}只输出 JSON 字符串数组，例如 [\"目标高校 专业 招生简章\"]。"
            )
            user_prompt = (
                f"学生提问：{message[:240]}\n"
                f"升学路径：{plan.stage_tok}\n"
                f"目标院校：{','.join(plan.detected_schools[:3]) or '未指定'}\n"
                f"目标梯队：{','.join(plan.target_tier_groups[:2]) or '无'}\n"
                f"关键词：{','.join(plan.focus_keywords[:5])}\n"
                f"初始检索词：{json.dumps(plan.queries[:3], ensure_ascii=False)}"
            )
            resp = llm_provider.generate(
                [{"role": "system", "content": sys_prompt}, {"role": "user", "content": user_prompt}],
                max_new_tokens=120,
                temperature=0.2,
                timeout_s=timeout_s,
            )
            raw = re.sub(r"^\x60{3}(?:json)?\s*|\s*\x60{3}$", "", (resp.text or "").strip(), flags=re.I).strip()
            m = re.search(r"\[.*\]", raw, re.S)
            if not m:
                return list(plan.queries), False
            parsed = json.loads(m.group(0))
            if not isinstance(parsed, list):
                return list(plan.queries), False
            refined: list[str] = []
            for item in parsed:
                q = re.sub(r"\s+", " ", str(item or "")).strip()
                if not (4 <= len(q) <= 48):
                    continue
                if plan.excluded_schools or plan.excluded_tier_groups:
                    violates, _ = doc_violates_exclusion(
                        q,
                        excluded_schools=plan.excluded_schools,
                        active_target_schools=[],
                        excluded_tier_groups=plan.excluded_tier_groups,
                    )
                    if violates:
                        continue
                refined.append(q)
            if not refined:
                return list(plan.queries), False
            # Keep deterministic anchor query + LLM refined queries (up to 3 total)
            return _dedupe_keep_order([*refined[:2], *plan.queries])[:3], True
        except Exception:
            return list(plan.queries), False

    @staticmethod
    def _summarize_sources_with_llm(
        llm_provider: Any,
        collected: list[WebSource],
        plan: SearchPlan,
        message: str,
        timeout_s: float = 8.0,
    ) -> dict[str, Any] | None:
        """Mode 2 Cloud API webpage summarizer: produces structured verbatim-grounded summary from fetched pages."""
        if llm_provider is None or not collected or not hasattr(llm_provider, "generate"):
            return None
        try:
            src_map = {s.id: s for s in collected}
            src_lines = [
                f"[{s.id}] 标题={s.title[:60]} | 来源={s.domain} | 摘要={(s.page_excerpt or s.snippet)[:180]}"
                for s in collected[:5]
            ]
            sys_prompt = (
                "你是升学联网资料总结 Bot。仅基于提供的网页资料总结 2~3 条与学生问题最相关的核心要点，严禁编造网页中没有的数字或年份。"
                "只输出 JSON 对象：{\"headline\":\"一句话总览\",\"items\":[{\"point\":\"要点短标题\",\"quote\":\"基于原文的精炼摘录(40-100字)\",\"source_id\":\"WEB_1\"}]}"
            )
            kw_hint = f"关注关键词：{','.join(plan.focus_keywords[:5])}\n" if plan.focus_keywords else ""
            user_prompt = f"学生问题：{message[:200]}\n{kw_hint}网页资料：\n" + "\n".join(src_lines)
            resp = llm_provider.generate(
                [{"role": "system", "content": sys_prompt}, {"role": "user", "content": user_prompt}],
                max_new_tokens=280,
                temperature=0.2,
                timeout_s=timeout_s,
            )
            raw = re.sub(r"^\x60{3}(?:json)?\s*|\s*\x60{3}$", "", (resp.text or "").strip(), flags=re.I).strip()
            m = re.search(r"\{.*\}", raw, re.S)
            if not m:
                return None
            parsed = json.loads(m.group(0))
            raw_items = parsed.get("items") if isinstance(parsed, dict) else None
            if not isinstance(raw_items, list) or not raw_items:
                return None
            items: list[dict[str, Any]] = []
            for it in raw_items[:3]:
                if not isinstance(it, dict):
                    continue
                sid = str(it.get("source_id") or "").strip()
                quote = str(it.get("quote") or "").strip()[:160]
                point = str(it.get("point") or "核心政策要点").strip()[:28]
                if not quote:
                    continue
                if plan.excluded_schools or plan.excluded_tier_groups:
                    violates, _ = doc_violates_exclusion(
                        f"{point} {quote}",
                        excluded_schools=plan.excluded_schools,
                        active_target_schools=plan.expanded_active_schools(),
                        excluded_tier_groups=plan.excluded_tier_groups,
                    )
                    if violates:
                        continue
                src = src_map.get(sid)
                if src is None:
                    # Do NOT blindly misattribute unknown/hallucinated source_id to collected[0];
                    # only recover if the quote clearly overlaps a collected source's text/title.
                    q_toks = {t for t in re.findall(r"[\u4e00-\u9fff]{2,4}|[A-Za-z0-9]{3,}", quote) if len(t) >= 2}
                    best_src = None
                    best_overlap = 0
                    for cand in collected:
                        hay = f"{cand.title} {cand.snippet} {cand.page_excerpt}"
                        ov = sum(1 for tok in q_toks if tok in hay)
                        if ov > best_overlap:
                            best_overlap = ov
                            best_src = cand
                    if best_src is None or best_overlap < 2:
                        continue
                    src = best_src
                items.append({
                    "point": point,
                    "quote": quote,
                    "source_id": src.id,
                    "source_title": src.title,
                    "source_domain": src.domain,
                    "source_url": src.url,
                    "is_official": src.is_official,
                    "from_full_page": src.from_full_page,
                })
            if not items:
                return None
            headline = str(parsed.get("headline") or "").strip() or (
                f"已由云端模型精读 {len(collected)} 条联网资料并提炼核心结论："
            )
            return {
                "headline": headline[:100],
                "items": items,
                "llm_powered": True,
                "llm_model": getattr(llm_provider, "model_id", ""),
            }
        except Exception:
            return None

    def search_for_roundtable(
        self,
        *,
        message: str,
        profile: StudentProfileState | None,
        world: SharedWorldModel | None,
        local_evidence: dict[str, EvidenceItem] | None = None,
        emit: Callable[[str, dict[str, Any]], None] = lambda *_: None,
        stopped: Callable[[], bool] = lambda: False,
        llm_provider: Any = None,
    ) -> tuple[list[EvidenceItem], dict[str, Any]]:
        """Extract context keywords, stream SSE search events, and return `(web_evidence_items, summary)`."""
        t0 = time.monotonic()
        if not self.enabled or stopped():
            return [], {"enabled": self.enabled, "triggered": False, "queries": [], "sources": []}

        plan = extract_search_plan(message, profile=profile, world=world, local_evidence=local_evidence)
        if not plan.should_search or not plan.queries:
            return [], {
                "enabled": True,
                "triggered": False,
                "reason": plan.reason,
                "queries": [],
                "sources": [],
            }

        llm_query_used = False
        if llm_provider is not None and not stopped():
            refine_timeout = min(2.8, max(0.8, float(self.total_budget_s) * 0.35))
            refined_queries, used_llm = self._refine_queries_with_llm(
                llm_provider, message, plan, timeout_s=refine_timeout
            )
            if used_llm and refined_queries:
                plan.queries = refined_queries
                llm_query_used = True

        emit(
            "web_search_start",
            {
                "bot": "WebSearchAgent",
                "queries": plan.queries,
                "focus_keywords": plan.focus_keywords,
                "detected_schools": plan.detected_schools,
                "novel_schools": plan.novel_schools,
                "excluded_schools": plan.excluded_schools,
                "target_advisors": plan.target_advisors,
                "research_topics": plan.research_topics,
                "logic_archetypes": plan.logic_archetypes,
                "reason": plan.reason,
                "llm_powered": llm_query_used,
                "llm_model": getattr(llm_provider, "model_id", "") if llm_provider is not None else "",
            },
        )

        collected: list[WebSource] = []
        seen_urls: set[str] = set()
        seen_titles: set[str] = set()
        query_logs: list[dict[str, Any]] = []

        for idx, query in enumerate(plan.queries, start=1):
            emit(
                "web_search_query",
                {
                    "bot": "WebSearchAgent",
                    "query": query,
                    "index": idx,
                    "total": len(plan.queries),
                    "status": "searching",
                },
            )

        # Enforce strict wall-clock budget (self.total_budget_s) so live web search NEVER stalls mentors for 20s+
        budget_deadline = t0 + max(1.5, float(self.total_budget_s))

        def _budget_left() -> float:
            return max(0.0, budget_deadline - time.monotonic())

        def _should_halt() -> bool:
            return stopped() or _budget_left() <= 0.15

        # Run queries concurrently (cap workers=2 to avoid 360/Sogou burst rate-limit)
        # Do NOT use `with ThreadPoolExecutor` because `__exit__` blocks on `shutdown(wait=True)` for hung sockets!
        raw_by_query: dict[str, tuple[list[dict[str, str]], float]] = {}
        query_budget = min(max(2.0, self.total_budget_s * 0.65), max(0.5, _budget_left()))
        pool = concurrent.futures.ThreadPoolExecutor(max_workers=max(1, min(2, len(plan.queries))))
        try:
            futs = {}
            per_q_t = min(self.per_query_timeout_s, max(1.5, query_budget))
            for query in plan.queries:
                if _should_halt():
                    break
                qt0 = time.monotonic()
                futs[pool.submit(self._run_query, query, per_q_t)] = (query, qt0)
            if futs:
                done_futs, pending_futs = concurrent.futures.wait(futs.keys(), timeout=query_budget)
                for fut in done_futs:
                    q_str, qt0 = futs[fut]
                    q_ms = round((time.monotonic() - qt0) * 1000, 1)
                    try:
                        raw_by_query[q_str] = (fut.result(), q_ms)
                    except Exception:
                        raw_by_query[q_str] = ([], q_ms)
                for fut in pending_futs:
                    q_str, qt0 = futs[fut]
                    fut.cancel()
                    raw_by_query[q_str] = ([], round((time.monotonic() - qt0) * 1000, 1))
        finally:
            pool.shutdown(wait=False, cancel_futures=True)

        active_for_excl = plan.expanded_active_schools()
        for query in plan.queries:
            if stopped():
                break
            raw_hits, q_ms = raw_by_query.get(query, ([], 0.0))

            # Rank official domains (.edu.cn / chsi.com.cn / moe.gov.cn) first, deprioritize low-value wenku pages
            def _rank_key(item: dict[str, str]) -> tuple[int, int, int]:
                dom = _extract_domain(item.get("url", ""))
                official = 1 if _is_official_domain(dom) else 0
                is_wenku = 1 if "wenku" in dom else 0
                has_snip = 1 if len(item.get("snippet", "")) >= 20 else 0
                return (-official, is_wenku, -has_snip)

            raw_hits = sorted(raw_hits, key=_rank_key)
            q_sources: list[WebSource] = []
            for item in raw_hits:
                url = item.get("url", "").strip()
                title = _clean_web_text(item.get("title", ""))
                snippet = _clean_web_text(item.get("snippet", "")) or title
                if not url or not title or url in seen_urls or title in seen_titles:
                    continue
                # v1.22.2 Exclusion-RAG hard filter: NEVER let an excluded/abandoned school or group pollute web results!
                if plan.excluded_schools or plan.excluded_tier_groups:
                    violates, _ = doc_violates_exclusion(
                        f"{title} {snippet}",
                        excluded_schools=plan.excluded_schools,
                        active_target_schools=active_for_excl,
                        excluded_tier_groups=plan.excluded_tier_groups,
                    )
                    if violates:
                        continue
                seen_urls.add(url)
                seen_titles.add(title)
                domain = _extract_domain(url)
                is_official = _is_official_domain(domain)
                src = WebSource(
                    id=f"WEB_{len(collected) + 1}",
                    title=title,
                    url=url,
                    domain=domain,
                    snippet=snippet[:200],
                    query=query,
                    is_official=is_official,
                    policy_year=_detect_year(f"{title} {snippet}"),
                )
                collected.append(src)
                q_sources.append(src)
                if len(q_sources) >= self.max_results_per_query or len(collected) >= self.max_total_results:
                    break

            q_log = {
                "query": query,
                "status": "done" if q_sources else "empty",
                "count": len(q_sources),
                "elapsed_ms": q_ms,
                "sources": [s.to_public_dict() for s in q_sources],
            }
            query_logs.append(q_log)
            emit("web_search_result", {"bot": "WebSearchAgent", **q_log})
            if len(collected) >= self.max_total_results:
                break

        # CRAG (arXiv:2401.15884) Empty-Retrieval Rewrite Cascade:
        # If initial queries returned 0 hits AND budget remains, attempt one simplified 2-3 keyword rewrite
        executed_queries = list(plan.queries)
        if not collected and not _should_halt() and _budget_left() >= 1.5 and plan.focus_keywords:
            crag_stage = "保研" if "保研" in plan.stage_tok else "考研"
            safe_kws = [
                kw for kw in plan.focus_keywords
                if kw
                and (
                    not (plan.excluded_schools or plan.excluded_tier_groups)
                    or not doc_violates_exclusion(
                        kw,
                        excluded_schools=plan.excluded_schools,
                        active_target_schools=active_for_excl,
                        excluded_tier_groups=plan.excluded_tier_groups,
                    )[0]
                )
            ][:2]
            crag_terms = _dedupe_keep_order([*safe_kws, crag_stage])
            simplified_q = " ".join(crag_terms).strip()
            if simplified_q and simplified_q not in raw_by_query:
                executed_queries.append(simplified_q)
                emit(
                    "web_search_query",
                    {
                        "bot": "WebSearchAgent",
                        "query": simplified_q,
                        "index": len(plan.queries) + 1,
                        "total": len(plan.queries) + 1,
                        "status": "searching",
                        "rewritten_by_crag": True,
                    },
                )
                rt0 = time.monotonic()
                retry_timeout = min(2.2, max(0.8, _budget_left() * 0.5))
                retry_pool = concurrent.futures.ThreadPoolExecutor(max_workers=1)
                try:
                    rfut = retry_pool.submit(self._run_query, simplified_q, retry_timeout)
                    done_r, _ = concurrent.futures.wait({rfut}, timeout=min(2.5, _budget_left()))
                    retry_hits = rfut.result() if rfut in done_r else []
                except Exception:
                    retry_hits = []
                finally:
                    retry_pool.shutdown(wait=False, cancel_futures=True)
                r_ms = round((time.monotonic() - rt0) * 1000, 1)

                def _crag_rank_key(item: dict[str, str]) -> tuple[int, int, int]:
                    dom = _extract_domain(item.get("url", ""))
                    official = 1 if _is_official_domain(dom) else 0
                    is_wenku = 1 if "wenku" in dom else 0
                    has_snip = 1 if len((item.get("snippet") or "").strip()) >= 18 else 0
                    return (official, -is_wenku, has_snip)

                for item in sorted(retry_hits, key=_crag_rank_key, reverse=True):
                    url = item.get("url", "").strip()
                    title = _clean_web_text(item.get("title", ""))
                    snippet = _clean_web_text(item.get("snippet", "")) or title
                    if not url or not title or url in seen_urls or title in seen_titles:
                        continue
                    if plan.excluded_schools or plan.excluded_tier_groups:
                        violates, _ = doc_violates_exclusion(
                            f"{title} {snippet}",
                            excluded_schools=plan.excluded_schools,
                            active_target_schools=active_for_excl,
                            excluded_tier_groups=plan.excluded_tier_groups,
                        )
                        if violates:
                            continue
                    seen_urls.add(url)
                    seen_titles.add(title)
                    domain = _extract_domain(url)
                    is_official = _is_official_domain(domain)
                    collected.append(
                        WebSource(
                            id=f"WEB_{len(collected) + 1}",
                            title=title,
                            url=url,
                            domain=domain,
                            snippet=snippet[:200],
                            query=simplified_q,
                            is_official=is_official,
                            policy_year=_detect_year(f"{title} {snippet}"),
                        )
                    )
                    if len(collected) >= self.max_results_per_query or len(collected) >= self.max_total_results:
                        break
                crag_log = {
                    "query": simplified_q,
                    "status": "done" if collected else "empty",
                    "count": len(collected),
                    "elapsed_ms": r_ms,
                    "rewritten_by_crag": True,
                    "sources": [s.to_public_dict() for s in collected],
                }
                query_logs.append(crag_log)
                emit("web_search_result", {"bot": "WebSearchAgent", **crag_log})

        # Concurrently read top 3 target webpages within remaining wall-clock budget (never block past total_budget_s!)
        page_budget = min(3.0, _budget_left())
        if collected and not _should_halt() and page_budget >= 0.8 and self._custom_backend is None:
            top_to_read = collected[:3]
            page_pool = concurrent.futures.ThreadPoolExecutor(max_workers=len(top_to_read))
            try:
                page_futs = {
                    page_pool.submit(
                        _fetch_page_excerpt, src.url, plan.focus_keywords, message, min(2.8, page_budget)
                    ): src
                    for src in top_to_read
                }
                done_pages, pending_pages = concurrent.futures.wait(page_futs.keys(), timeout=page_budget)
                for fut in done_pages:
                    src = page_futs[fut]
                    try:
                        excerpt = fut.result()
                    except Exception:
                        excerpt = ""
                    if excerpt:
                        src.page_excerpt = excerpt
                        src.from_full_page = True
                for fut in pending_pages:
                    fut.cancel()
            finally:
                page_pool.shutdown(wait=False, cancel_futures=True)

        summary_timeout = min(4.5, max(1.5, _budget_left() + 1.5))
        ai_summary = (
            self._summarize_sources_with_llm(llm_provider, collected, plan, message, timeout_s=summary_timeout)
            if (llm_provider is not None and collected and not stopped())
            else None
        ) or _build_ai_web_summary(collected, plan)
        if ai_summary.get("items"):
            emit("web_search_summary", {"bot": "WebSearchAgent", **ai_summary})

        total_ms = round((time.monotonic() - t0) * 1000, 1)
        evidence_items = [
            EvidenceItem(
                evidence_id=src.id,
                source=f"联网检索({src.domain})" if src.domain else "联网检索",
                lang="zh",
                admissions_stage="web_live_search",
                relevance_sim=0.92 if src.is_official else 0.85,
                student_context=src.query[:120],
                mentor_response=f"{src.title}：{src.page_excerpt or src.snippet}",
                kb_scope="public_admissions",
                source_url=src.url,
                policy_year=src.policy_year,
            )
            for src in collected
        ]

        summary = {
            "enabled": True,
            "triggered": True,
            "bot": "WebSearchAgent",
            "llm_powered": bool(llm_query_used or ai_summary.get("llm_powered")),
            "llm_model": getattr(llm_provider, "model_id", "") if llm_provider is not None else "",
            "reason": plan.reason,
            "focus_keywords": plan.focus_keywords,
            "detected_schools": plan.detected_schools,
            "novel_schools": plan.novel_schools,
            "excluded_schools": plan.excluded_schools,
            "target_advisors": plan.target_advisors,
            "research_topics": plan.research_topics,
            "logic_archetypes": plan.logic_archetypes,
            "queries": executed_queries,
            "total_sources": len(collected),
            "skipped_empty": len(collected) == 0,
            "elapsed_ms": total_ms,
            "sources": [s.to_public_dict() for s in collected],
            "ai_summary": ai_summary,
            "query_logs": query_logs,
        }
        emit("web_search_done", summary)
        return evidence_items, summary
