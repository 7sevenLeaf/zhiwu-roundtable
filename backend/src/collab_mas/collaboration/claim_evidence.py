"""v1.17 引文忠实度守卫：子句对齐 + 否定极性 + 状态时态 + 主体/年份一致性。

``response_verifier._supports`` 只做字符二元组重合判定。否定、状态反转和
主体替换几乎不改变重合率，因此与依据相反的答复仍会被标为 ``verified``。
本模块在字面重合通过后追加一道确定性守卫：每类矛盾都返回可读原因，调用方
据此拒绝 grounding 并写入阻断标记。
"""

import re
from dataclasses import dataclass

# 否定标记按最长优先排列，findall 的非重叠扫描即可正确处理「不再要求」这类叠加。
NEGATION = re.compile(
    r"无需|无须|不必|不得|不需要|不用|不能|不可|不予|不允许|不可以|不再|"
    r"不要求|不含|不设|没有|并非|不是|禁止|尚未|还没有|还没|未(?!来)"
)
_STATE_MARKER_RE = re.compile(r"已经|已|尚未|还没有|还没|未(?!来)")
_ENTITY_VERB_PREFIX_RE = re.compile(
    r"^(?:想考|报考|考取|冲刺|申请|打算考|准备考|改为|改考|换成|转考|放弃|排除|不考|不去|不想考|就读于?|毕业于?|本科在?|来自|考|报|去|在|读|的|是|为|我|你|他|不|没)+"
)
STATE_VERBS = (
    "公布", "完成", "开始", "通过", "获得", "取消", "开通", "生效",
    "截止", "确定", "发布", "结束", "录取", "提交",
)
CLAUSE_SPLIT = re.compile(r"[，。；：、！？,.;!?\n]")
ENTITY = re.compile(r"[\u4e00-\u9fa5]{2,12}?(?:大学|学院|学校)")
YEAR = re.compile(r"(?<!\d)(20\d{2})(?!\d)")
# 泛指主体不作为实体比对依据，避免「重点大学 / 该学院」造成误伤。
ENTITY_STOP_PREFIXES = (
    "该", "本", "贵", "各", "某", "其他", "相关", "目标", "重点",
    "普通", "一般", "名牌", "国内", "国外", "所在", "这类", "此类",
)


@dataclass(frozen=True)
class FaithfulnessVerdict:
    supported: bool
    category: str | None = None
    reason: str | None = None


def _norm(text):
    return re.sub(r"\s+", "", text or "")


def _clauses(text):
    return [clause for clause in CLAUSE_SPLIT.split(_norm(text)) if len(clause) >= 2]


def _bigrams(text):
    return {text[i:i + 2] for i in range(len(text) - 1)}


def _dice(left, right):
    left_bigrams, right_bigrams = _bigrams(left), _bigrams(right)
    if not left_bigrams or not right_bigrams:
        return 0.0
    return 2 * len(left_bigrams & right_bigrams) / (len(left_bigrams) + len(right_bigrams))


def _strip_negation(text):
    return NEGATION.sub("", text)


def _strip_state_and_negation(text):
    return _STATE_MARKER_RE.sub("", NEGATION.sub("", text))


def _aligned(claim_core, source_core):
    """去掉否定词后仍指向同一命题，才认为两个子句可对齐。"""
    if len(claim_core) < 2 or len(source_core) < 2:
        return False
    if claim_core in source_core or source_core in claim_core:
        shorter = min(len(claim_core), len(source_core))
        longer = max(len(claim_core), len(source_core))
        if shorter / longer >= 0.45:
            return True
    return _dice(claim_core, source_core) >= 0.6


def _negation_conflict(claim, source):
    source_clauses = _clauses(source)
    for clause in _clauses(claim):
        claim_core = _strip_negation(clause)
        for matched in source_clauses:
            if not _aligned(claim_core, _strip_negation(matched)):
                continue
            if (len(NEGATION.findall(clause)) - len(NEGATION.findall(matched))) % 2:
                return f"否定极性冲突：「{clause}」相对依据「{matched}」"
    return None


def _state_conflict(claim, source):
    source_clauses = _clauses(source)
    for clause in _clauses(claim):
        claim_core = _strip_state_and_negation(clause)
        for matched in source_clauses:
            if not _aligned(claim_core, _strip_state_and_negation(matched)):
                continue
            for verb in STATE_VERBS:
                done = re.compile(r"已(?:经)?\s*" + verb)
                pending = re.compile(r"(?:尚未|还没|还没有|未(?!来))\s*" + verb)
                claim_done, claim_pending = bool(done.search(clause)), bool(pending.search(clause))
                source_done, source_pending = bool(done.search(matched)), bool(pending.search(matched))
                if claim_done and source_pending and not claim_pending and not source_done:
                    return f"状态时态反转：「{clause}」的{verb}已完成，而依据为「{matched}」"
                if claim_pending and source_done and not claim_done and not source_pending:
                    return f"状态时态反转：「{clause}」的{verb}尚未完成，而依据为「{matched}」"
    return None


def _entities(text):
    found = []
    for entity in ENTITY.findall(text or ""):
        cleaned = _ENTITY_VERB_PREFIX_RE.sub("", entity)
        if len(cleaned) < 4 or cleaned.startswith(ENTITY_STOP_PREFIXES):
            continue
        found.append(cleaned)
    return found


def _entity_conflict(claim, source):
    claim_entities = _entities(claim)
    source_entities = _entities(source)
    if not claim_entities or not source_entities:
        return None
    compatible = any(
        left in right or right in left
        for left in claim_entities
        for right in source_entities
    )
    if compatible:
        return None
    return f"主体不一致：{claim_entities} 与依据 {source_entities}"


def _year_conflict(claim, source):
    claim_years, source_years = set(YEAR.findall(claim or "")), set(YEAR.findall(source or ""))
    if claim_years and source_years and not claim_years & source_years:
        return f"年份冲突：{sorted(claim_years)} 与依据 {sorted(source_years)}"
    return None


def check_citation_faithfulness(claim, source):
    """返回陈述与依据之间是否存在否定、状态、主体或年份矛盾。"""
    detectors = (
        ("state_tense", _state_conflict),
        ("negation", _negation_conflict),
        ("entity", _entity_conflict),
        ("year", _year_conflict),
    )
    for category, detector in detectors:
        reason = detector(claim, source)
        if reason:
            return FaithfulnessVerdict(supported=False, category=category, reason=reason)
    return FaithfulnessVerdict(supported=True)
