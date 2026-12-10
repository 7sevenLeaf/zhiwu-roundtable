"""跨年份人设成长（对应方案 doc2 §3.5）。

模型：
    X_y            客观状态（年龄 / 教育 / 职业 / 婚育 / 居住地 / 收入 …）
    E_y ~ Pθ(·|X_y, y)   有限事件库上的逐年抽样
    X_{y+1} = F(X_y, E_y)  状态转移，持续事件跨年不重置

约束：
- 每年用派生种子独立抽样，同一 seed 下结果可复现；
- 允许某一年完全没有事件；
- 持续型事件写入 ``active_states``，在结束前不会重复触发；
- 年度 LLM 只允许更新人际 / 技能 / 目标等描述，Stable 性格与偏好默认保留；
- 保存 event_log、active_states、参数版本、seed、年度 Persona JSON 与状态快照；
- 结果附 ``event_parameters``（概率来源标注）与 ``consistency``（逐年一致性检查），
  概率目前为人工先验，标注来源避免被误当成访谈证据。
"""
from __future__ import annotations

import copy
import random
from dataclasses import dataclass
from typing import Any, Callable

PARAM_VERSION = "life-events-v1"

# 事件概率的来源标注：当前为人工先验，尚未用访谈数据校准。
PRIOR_SOURCE = "prior:人工先验，未用访谈校准"

# 客观状态允许出现的字段，用于逐年快照的字段白名单检查。
STATE_FIELDS: frozenset[str] = frozenset({
    "age", "education", "occupation", "marital", "children",
    "location", "income", "active_states", "history",
})

# 事件条件：(字段, 操作符, 目标值)，操作符支持 eq / ne / in / ge / le / lt。
Requirement = tuple[str, str, Any]

CITY_POOL = ["北京", "上海", "广州", "深圳", "杭州", "成都", "武汉", "南京", "西安", "长沙"]

DEFAULT_INITIAL_STATE: dict[str, Any] = {
    "age": 22,
    "education": "本科在读",
    "occupation": "应届",
    "marital": "未婚",
    "children": 0,
    "location": "待定",
    "income": 0,
}

# 年度可更新的组件：只覆盖人际、技能与目标等描述。
UPDATABLE_COMPONENTS: frozenset[str] = frozenset({
    "public_context", "intimate_context", "conflict_context",
    "positive_relationship", "negative_relationship", "neutral_relationship",
    "skills", "goal",
})

# 显式保护：Stable 性格、偏好、道德与世界观不得被年度更新改写。
STABLE_PROTECTED: frozenset[str] = frozenset({
    "big_five_openness", "big_five_conscientiousness", "big_five_extraversion",
    "big_five_agreeableness", "big_five_neuroticism",
    "like", "hate", "positive_traits", "negative_traits",
    "morality", "worldview",
    "negative_triggers", "positive_triggers", "reaction_chain",
})

OBJECTIVE_COMPONENTS: tuple[str, ...] = ("age", "education", "occupation", "location", "income")


@dataclass(frozen=True)
class LifeEvent:
    """一个可抽样的人生事件。

    annual_probability 是满足条件后的年条件概率；duration_years=0 表示瞬时事件，
    大于 0 时写入 active_states，直到结束年份才执行 end_changes。
    """

    key: str
    label: str
    category: str
    annual_probability: float
    duration_years: int = 0
    requires: tuple[Requirement, ...] = ()
    start_changes: tuple[tuple[str, str], ...] = ()
    end_changes: tuple[tuple[str, str], ...] = ()
    income_set_range: tuple[int, int] | None = None
    income_delta_range: tuple[int, int] | None = None
    exclusive_with: tuple[str, ...] = ()
    after: tuple[str, ...] = ()
    version: str = PARAM_VERSION
    # 概率与条件的来源标注，便于区分“先验占位”和“访谈校准”。
    source: str = PRIOR_SOURCE


LIFE_EVENTS: tuple[LifeEvent, ...] = (
    LifeEvent(
        "graduate", "毕业", "education", 0.9,
        requires=(("education", "eq", "本科在读"),),
        start_changes=(("education", "本科"), ("occupation", "待业")),
    ),
    LifeEvent(
        "further_education", "继续深造", "education", 0.18, duration_years=3,
        requires=(("education", "in", "本科|硕士"), ("occupation", "in", "待业|应届")),
        start_changes=(("education", "硕士在读"), ("occupation", "学生")),
        end_changes=(("education", "硕士"), ("occupation", "待业")),
        exclusive_with=("start_job", "unemployment", "retire"),
    ),
    LifeEvent(
        "start_job", "入职", "career", 0.45,
        requires=(("occupation", "in", "待业|学生|应届"),),
        start_changes=(("occupation", "在职"),),
        income_set_range=(6000, 12000),
        exclusive_with=("further_education", "retire"),
    ),
    LifeEvent(
        "change_job", "换工作", "career", 0.16,
        requires=(("occupation", "eq", "在职"),),
        income_delta_range=(-2000, 5000),
        exclusive_with=("unemployment", "retire"),
    ),
    LifeEvent(
        "unemployment", "失业", "career", 0.06, duration_years=2,
        requires=(("occupation", "eq", "在职"),),
        start_changes=(("occupation", "待业"),),
        end_changes=(("occupation", "在职"),),
        income_set_range=(0, 0),
        exclusive_with=("change_job", "retire", "further_education"),
    ),
    LifeEvent(
        "retire", "退休", "career", 0.5,
        requires=(("age", "ge", 60), ("occupation", "ne", "退休")),
        start_changes=(("occupation", "退休"),),
        income_set_range=(3000, 5000),
        exclusive_with=("start_job", "change_job", "unemployment", "further_education"),
    ),
    LifeEvent(
        "marriage", "结婚", "family", 0.12,
        requires=(("marital", "eq", "未婚"), ("age", "ge", 23)),
        start_changes=(("marital", "已婚"),),
        exclusive_with=("childbirth",),
    ),
    LifeEvent(
        "childbirth", "生育", "family", 0.28,
        requires=(("marital", "eq", "已婚"), ("children", "lt", 2), ("age", "le", 45)),
        start_changes=(("children", "inc"),),
        exclusive_with=("marriage",),
    ),
    LifeEvent(
        "relocate", "居住地变化", "life", 0.09,
        start_changes=(("location", "random_city"),),
    ),
    LifeEvent(
        "income_shift", "收入显著变化", "career", 0.12,
        requires=(("occupation", "eq", "在职"),),
        income_delta_range=(-3000, 8000),
    ),
)

LIFE_EVENT_MAP: dict[str, LifeEvent] = {event.key: event for event in LIFE_EVENTS}

Updater = Callable[[dict, int, dict, list[dict]], dict | None]


def _matches(state: dict, requires: tuple[Requirement, ...]) -> bool:
    for field, op, target in requires:
        value = state.get(field)
        if op == "eq" and value != target:
            return False
        if op == "ne" and value == target:
            return False
        if op == "in" and str(value) not in str(target).split("|"):
            return False
        if op == "ge" and not (isinstance(value, (int, float)) and value >= target):
            return False
        if op == "le" and not (isinstance(value, (int, float)) and value <= target):
            return False
        if op == "lt" and not (isinstance(value, (int, float)) and value < target):
            return False
    return True


def _eligible(event: LifeEvent, state: dict, event_map: dict[str, LifeEvent]) -> bool:
    active = state["active_states"]
    if event.key in active:
        return False
    for other in active:
        other_event = event_map[other]
        if other in event.exclusive_with or event.key in other_event.exclusive_with:
            return False
    if not _matches(state, event.requires):
        return False
    if event.after and not any(entry["key"] in event.after for entry in state["history"]):
        return False
    return True


def _apply_fields(state: dict, changes: tuple[tuple[str, str], ...],
                  rng: random.Random) -> dict[str, dict]:
    applied: dict[str, dict] = {}
    for field, target in changes:
        before = state.get(field)
        if field == "location" and target == "random_city":
            options = [city for city in CITY_POOL if city != before] or CITY_POOL
            after: Any = rng.choice(options)
        elif field == "children" and target == "inc":
            after = int(before or 0) + 1
        else:
            after = target
        state[field] = after
        if before != after:
            applied[field] = {"from": before, "to": after}
    return applied


def _apply_income(state: dict, event: LifeEvent, rng: random.Random) -> dict[str, dict]:
    before = int(state.get("income") or 0)
    if event.income_set_range is not None:
        after = rng.randint(*event.income_set_range)
    elif event.income_delta_range is not None:
        after = max(0, before + rng.randint(*event.income_delta_range))
    else:
        return {}
    after = max(0, after)
    state["income"] = after
    return {"income": {"from": before, "to": after}} if after != before else {}


def _log(state: dict, log: list[dict], year: int, event: LifeEvent,
         phase: str, changes: dict[str, dict], seed: int) -> dict:
    entry = {
        "year": year,
        "seed": seed,
        "key": event.key,
        "label": event.label,
        "category": event.category,
        "phase": phase,
        "version": event.version,
        "duration_years": event.duration_years,
        "source": event.source,
        "changes": changes,
    }
    log.append(entry)
    state["history"].append({
        "year": year, "key": event.key, "phase": phase, "changes": changes,
    })
    return entry


def _end_active_states(state: dict, year: int, log: list[dict], seed: int,
                       rng: random.Random, event_map: dict[str, LifeEvent]) -> None:
    for key in list(state["active_states"]):
        info = state["active_states"][key]
        info["remaining"] -= 1
        if info["remaining"] > 0:
            continue
        event = event_map[key]
        changes = _apply_fields(state, event.end_changes, rng)
        changes.update(_apply_income(state, event, rng))
        _log(state, log, year, event, "end", changes, seed)
        del state["active_states"][key]


def _public_state(state: dict) -> dict:
    return {key: copy.deepcopy(value) for key, value in state.items() if key != "history"}


def _sync_objective_components(persona: dict, state: dict, year: int) -> None:
    components = dict(persona.get("components") or {})
    for key in OBJECTIVE_COMPONENTS:
        components[key] = str(state.get(key, ""))
    persona["components"] = components
    persona["life_year"] = year


def _apply_updates(persona: dict, updates: Any, year: int) -> tuple[dict, dict]:
    applied: dict[str, str] = {}
    rejected: dict[str, str] = {}
    if updates is None:
        return applied, rejected
    if not isinstance(updates, dict):
        return applied, {"_payload": "updater 必须返回 dict 或 None"}
    components = dict(persona.get("components") or {})
    for key, value in updates.items():
        if key in STABLE_PROTECTED:
            rejected[key] = "Stable 层受保护，年度更新不可改写"
            continue
        if key not in UPDATABLE_COMPONENTS:
            rejected[key] = "不在年度更新白名单内"
            continue
        if not isinstance(value, str) or not value.strip():
            rejected[key] = "取值必须是非空字符串"
            continue
        text = value.strip()[:200]
        components[key] = text
        applied[key] = text
    persona["components"] = components
    persona["last_annual_update"] = {"year": year, "applied": applied, "rejected": rejected}
    return applied, rejected


def _event_parameters(events: tuple[LifeEvent, ...]) -> list[dict]:
    """把事件库参数摊平成可追溯清单，标注每项概率的来源。"""
    return [
        {"key": event.key, "label": event.label, "category": event.category,
         "annual_probability": event.annual_probability,
         "duration_years": event.duration_years,
         "source": event.source, "version": event.version}
        for event in events
    ]


def check_consistency(snapshots: list[dict], event_log: list[dict], years: int) -> dict:
    """逐年检查演化结果是否自洽，返回可序列化的违规清单。

    检查项：快照数量与年份连续、年龄每年严格 +1、收入/子女非负、
    状态字段在允许集合内、Stable 组件跨年不变、持续事件成对开始/结束。
    """
    violations: list[dict] = []
    if len(snapshots) != years:
        violations.append({"code": "snapshot_count", "expected": years,
                           "actual": len(snapshots)})

    previous_year: int | None = None
    previous_age: int | None = None
    stable_reference: dict | None = None
    for snapshot in snapshots:
        year = snapshot.get("year")
        state = snapshot.get("state") or {}
        if previous_year is not None and year != previous_year + 1:
            violations.append({"code": "year_not_continuous", "year": year,
                               "previous": previous_year})
        previous_year = year

        age = state.get("age")
        if not isinstance(age, int) or age <= 0:
            violations.append({"code": "invalid_age", "year": year, "age": age})
        elif previous_age is not None and age != previous_age + 1:
            violations.append({"code": "age_jump", "year": year, "age": age,
                               "previous": previous_age})
        if isinstance(age, int):
            previous_age = age
        if int(state.get("income") or 0) < 0:
            violations.append({"code": "negative_income", "year": year})
        if int(state.get("children") or 0) < 0:
            violations.append({"code": "negative_children", "year": year})
        unknown = set(state) - STATE_FIELDS
        if unknown:
            violations.append({"code": "unknown_state_field", "year": year,
                               "fields": sorted(unknown)})

        components = (snapshot.get("persona") or {}).get("components") or {}
        stable = {key: value for key, value in components.items() if key in STABLE_PROTECTED}
        if stable_reference is None:
            stable_reference = stable
        elif stable != stable_reference:
            violations.append({"code": "stable_component_mutated", "year": year})

    open_events: set[str] = set()
    for entry in event_log:
        key, phase = entry.get("key"), entry.get("phase")
        if phase == "start" and int(entry.get("duration_years") or 0) > 0:
            if key in open_events:
                violations.append({"code": "duplicate_active_event",
                                   "year": entry.get("year"), "event": key})
            open_events.add(key)
        elif phase == "end":
            if key not in open_events:
                violations.append({"code": "orphan_end_event",
                                   "year": entry.get("year"), "event": key})
            open_events.discard(key)

    return {"ok": not violations, "checked_years": len(snapshots),
            "violations": violations[:10], "total_violations": len(violations)}


def evolve_persona(
    persona_dict: dict,
    years: int,
    seed: int,
    updater: Updater | None = None,
    *,
    initial_state: dict | None = None,
    start_year: int = 0,
    events: tuple[LifeEvent, ...] | None = None,
) -> dict:
    """按年份推进人物状态，返回事件日志、快照与最终状态。

    ``events`` 默认使用内置事件库；测试或特殊人群可注入自定义事件集。
    ``updater(persona, year, state, year_events)`` 是可选的年度 LLM 钩子，
    返回值只有白名单内的组件会被采纳。
    """
    if years < 0:
        raise ValueError("years 不能为负数")
    event_pool = events if events is not None else LIFE_EVENTS
    event_map = {event.key: event for event in event_pool}

    persona = copy.deepcopy(persona_dict)
    state: dict[str, Any] = copy.deepcopy(DEFAULT_INITIAL_STATE)
    if initial_state:
        state.update(copy.deepcopy(initial_state))
    state.setdefault("active_states", {})
    state.setdefault("history", [])

    event_log: list[dict] = []
    snapshots: list[dict] = []

    for step in range(1, years + 1):
        year = start_year + step
        year_seed = (seed * 1_000_003 + year * 7919) % (2**32)
        rng = random.Random(year_seed)

        state["age"] = int(state.get("age", 0)) + 1
        _end_active_states(state, year, event_log, year_seed, rng, event_map)

        year_events: list[dict] = []
        for event in event_pool:
            if not _eligible(event, state, event_map):
                continue
            if rng.random() >= event.annual_probability:
                continue
            changes = _apply_fields(state, event.start_changes, rng)
            changes.update(_apply_income(state, event, rng))
            entry = _log(state, event_log, year, event, "start", changes, year_seed)
            year_events.append(entry)
            if event.duration_years > 0:
                state["active_states"][event.key] = {
                    "remaining": max(0, event.duration_years - 1),
                    "started_year": year,
                    "label": event.label,
                    "version": event.version,
                }

        _sync_objective_components(persona, state, year)
        applied: dict[str, str] = {}
        rejected: dict[str, str] = {}
        if updater is not None:
            try:
                updates = updater(copy.deepcopy(persona), year, _public_state(state), year_events)
            except Exception as exc:  # 年度更新失败不应中断整段演化
                rejected = {"_updater_error": str(exc)[:160]}
                updates = None
            applied, extra_rejected = _apply_updates(persona, updates, year)
            rejected.update(extra_rejected)

        snapshots.append({
            "year": year,
            "seed": year_seed,
            "persona": copy.deepcopy(persona),
            "state": _public_state(state),
            "events": list(year_events),
            "applied_updates": applied,
            "rejected_updates": rejected,
        })

    return {
        "seed": seed,
        "start_year": start_year,
        "years": years,
        "param_version": PARAM_VERSION,
        "event_parameters": _event_parameters(event_pool),
        "consistency": check_consistency(snapshots, event_log, years),
        "event_log": event_log,
        "active_states": copy.deepcopy(state["active_states"]),
        "history": copy.deepcopy(state["history"]),
        "final_state": copy.deepcopy(state),
        "snapshots": snapshots,
    }
