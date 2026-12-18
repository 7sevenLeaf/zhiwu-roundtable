"""Validation and presentation helpers for the live laboratory roundtable."""
from __future__ import annotations

import re
from typing import Any

_WEEKLY_HOURS = re.compile(r"(?:每周|一周|一星期)[^。！？\n]{0,15}?([0-9.]+|[一二两三四五六七八九十半]+)\s*(?:个)?(?:小时|h)", re.I)
_CJK_HOURS = {"一": 1, "二": 2, "两": 2, "三": 3, "四": 4, "五": 5, "六": 6, "七": 7, "八": 8, "九": 9, "十": 10, "半": 0.5}
_RESOURCE_PATTERNS = {
    "实验室": re.compile(r"没有实验室|无实验室|(?:去不?了|不能去|无法进入)实验室|(?:不用|无需|不依赖)实验室"),
    "付费资源": re.compile(r"不(?:付费|花钱)|没有预算|零预算"),
    "GPU": re.compile(r"(?:没有|没有可用的|无)(?:显卡|GPU|算力)", re.I),
}
_TOPIC_RE = re.compile(r"科研|实验|实验室|论文|保研|推免|夏令营|复试|实习|求职|就业|面试|工程|项目|跨考|留学|考研|课程|时间|院校")
_CLARIFICATION = re.compile(r"请(?:你)?(?:问|先补充|提供|告诉|确认)|想(?:先)?确认|需要你先")
_ACTION = re.compile(r"建议|可以先|优先|先完成|请先(?:核对|查阅|完成|比较)|需要先(?:学习|验证|准备)|停损|止损|验收")
_OFF_TOPIC = re.compile(r"做手工|看电影|做菜|听音乐|烹饪|画画")
_UNANSWERED = re.compile(r"待确认|未解决|需要补充|尚不明确|尚未确定|还需厘清")


def extract_constraints(text: str) -> dict[str, Any]:
    result: dict[str, Any] = {}
    for raw in _WEEKLY_HOURS.findall(text):
        value = _CJK_HOURS.get(raw)
        if value is None:
            try:
                value = float(raw)
            except ValueError:
                if raw.startswith("十") and len(raw) == 2 and raw[1] in _CJK_HOURS:
                    value = 10 + _CJK_HOURS[raw[1]]
                elif raw.endswith("十") and len(raw) == 2 and raw[0] in _CJK_HOURS:
                    value = 10 * _CJK_HOURS[raw[0]]
                else:
                    continue
        if 0 < value <= 80:
            result["weeklyHours"] = value
            result["hoursOverridden"] = True
    excluded = [label for label, pattern in _RESOURCE_PATTERNS.items() if pattern.search(text)]
    if excluded:
        result["excludedResources"] = excluded
    return result


def update_constraints(current: dict[str, Any], text: str) -> None:
    updates = extract_constraints(text)
    if "excludedResources" in updates:
        updates["excludedResources"] = list(dict.fromkeys([
            *current.get("excludedResources", []), *updates["excludedResources"],
        ]))
    current.update(updates)


def constraint_conditions(config: dict[str, Any], effective: dict[str, Any]) -> list[str]:
    hours = effective.get("weeklyHours", config["weeklyHours"])
    return [
        f"每周可投入 {hours:g} 小时",
        *(f"不依赖{resource}" for resource in effective.get("excludedResources", [])),
    ]


def generation_message(text: str, config: dict[str, Any], effective: dict[str, Any]) -> str:
    if not effective:
        return text
    latest = "，".join(constraint_conditions(config, effective))
    return f"{text}\n学生最新约束（覆盖此前资料）：{latest}。请围绕最新问题，给出可执行任务与验收结果。"


def feedback_issue(text: str, effective: dict[str, Any]) -> str | None:
    if _CLARIFICATION.search(text[:60]) and not _ACTION.search(text):
        return "clarification"
    if _OFF_TOPIC.search(text):
        return "off_topic"
    stated_hours = extract_constraints(text).get("weeklyHours")
    if effective.get("hoursOverridden") and stated_hours and stated_hours > effective["weeklyHours"]:
        return "old_budget"
    if "实验室" in effective.get("excludedResources", []) and re.search(r"去实验室|进入实验室|使用实验室|到实验室", text):
        return "excluded_resource"
    return None


def highlights(text: str) -> dict[str, Any]:
    parts = [m for m in re.finditer(r"[^。！？\n]+[。！？]?", text) if len(m.group().strip()) >= 8][:2]
    if not parts:
        return {}
    return {
        "headline": parts[0].group().strip()[:100],
        "highlights": [m.group().strip()[:110] for m in parts],
        "highlightSpans": [
            {"start": len(text[:m.start()].encode("utf-16-le")) // 2,
             "end": len(text[:m.end()].encode("utf-16-le")) // 2,
             "text": m.group(), "kind": "key_point"}
            for m in parts
        ],
    }


def recommend_teachers(roles: list[dict[str, Any]], profile: dict[str, Any]) -> list[dict[str, Any]]:
    text = " ".join(str(profile.get(attr, "")) for attr in ("goal", "background", "courses"))
    cues = set(_TOPIC_RE.findall(text))
    result = []
    for role in roles:
        if role["type"] != "teacher":
            continue
        specialty = role["expertise"]
        shared = sorted(cues.intersection(_TOPIC_RE.findall(specialty + role.get("knowledgeBoundary", ""))))
        reason = (f"你提到{'、'.join(shared)}，这位导师可以从{specialty}角度回应。"
                  if shared else f"按当前学业阶段提供补充视角。该导师负责{specialty}，背景中尚无明确的直接匹配。")
        result.append({"id": role["id"], "name": role["name"], "expertise": specialty,
                       "reason": reason, "score": min(0.98, 0.5 + 0.12 * len(shared))})
    return sorted(result, key=lambda item: item["score"], reverse=True)


def recommend_questions(profile: dict[str, Any]) -> list[str]:
    major = str(profile.get("major") or "本专业")
    hours = profile.get("weeklyHours") or 8
    goal = str(profile.get("goal") or "").strip(" 。！？!?　")
    goal_parts = [s.strip() for s in re.split(r"[。！？；\n]+", goal) if s.strip()]
    goal_text = "。".join(goal_parts)
    opening = (f"我的目标是「{goal_text}」。每周有 {hours:g} 小时，第一周应该先做什么？"
               if goal_text else f"我目前学习{major}，每周有 {hours:g} 小时，怎样确定未来四周的优先级？")
    return [opening, f"结合{major}的基础，哪些任务应该优先验证，哪些可以延后？",
            "如何用一个可检查的成果判断当前方向是否值得继续？",
            "还有哪些条件和资料需要先核实？"]


def has_unresolved_questions(board: dict[str, Any], replies: list[dict[str, Any]]) -> bool:
    return bool(board.get("disagreement") or board.get("open") or any(
        _CLARIFICATION.search(str(reply.get("text", ""))) or
        _UNANSWERED.search(str(reply.get("text", ""))) or
        _OFF_TOPIC.search(str(reply.get("text", "")))
        for reply in replies
    ))
