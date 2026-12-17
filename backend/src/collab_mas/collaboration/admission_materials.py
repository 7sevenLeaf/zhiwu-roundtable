"""Answer scoped admissions material requirements from official excerpts."""

import re
from urllib.parse import urlsplit

from .protocols import EvidenceItem

_MATERIAL = r"本科成绩单|成绩单|学籍在线验证报告|学历证书|学位证书|身份证复印件"
_REQUIREMENT = re.compile(
    rf"(?P<scope>[^，,。；！？;!?]*?)"
    rf"(?:是否(?:必须|需要|要)?|必须|需要|要)(?:上传|提供|提交|携带)(?P<material>{_MATERIAL})"
    rf"\s*(?:吗|么|[？?]|[。；;]|$)"
)
_LOOKUP = re.compile(
    r"(?:哪里|哪儿|在哪|何处|怎么|如何)(?:可以|能|去|找到|查阅|查询|查看|查|看)*"
    r"(?:当届|当年|最新的?|公布的?)?(?:报考|报名|申请|复试|资格审查)材料(?:清单|要求)"
)
MATERIAL_LOOKUP_GUIDANCE = (
    "请到目标院校的研究生招生网，打开报考当届的招生简章或复试通知，"
    "查看目标专业的报名材料或资格审查清单，并核对你的报考类别。"
)


def asks_where_to_check_materials(query: str) -> bool:
    question = query.strip().rstrip("。！？!?")
    return bool(not re.search(r"[。；;！？!?]", question)
                and _LOOKUP.search(question)
                and re.search(r"(?:清单|要求)(?:吗|呢)?$", question))


def material_requirement(query: str) -> tuple[str, str] | None:
    match = _REQUIREMENT.fullmatch(query.strip().rstrip("。！？!?"))
    if match is None:
        return None
    return match["scope"].strip(), match["material"]


def official_material_excerpt(
    scope: str, material: str, evidence: list[EvidenceItem],
) -> tuple[EvidenceItem, str] | None:
    # An exact scope in the official title or passage avoids applying another program's rule.
    scope = re.sub(r"\s+", "", scope)
    years = set(re.findall(r"20\d{2}", scope))
    if len(years) != 1 or not re.search(r"(?:大学|学院|研究院)", scope):
        return None
    year = int(next(iter(years)))
    matching = []
    for doc in evidence:
        if doc.kb_scope != "public_admissions" or doc.policy_year != year or not doc.source_url:
            continue
        try:
            url = urlsplit(doc.source_url)
        except ValueError:
            continue
        host = url.hostname or ""
        if url.scheme != "https" or not (host.endswith(".edu.cn") or host.endswith(".chsi.com.cn")):
            continue
        if scope != re.sub(r"\s+", "", doc.student_context).rstrip("：:"):
            continue
        passage = doc.mentor_response.strip()
        if re.search(rf"(?:须|必须|应|需要|无需|不必|不用|不需要|免于)(?:上传|提供|提交|携带)[^，；。！？]{{0,12}}{material}", passage):
            # Keep adjacent conditions and exceptions attached to the requirement.
            matching.append((doc, passage))
    if len({sentence for _, sentence in matching}) == 1:
        return matching[0]
    return None
