"""Contract-aligned Dynamic Butler Live API adapter for the `zhiwu-roundtable` frontend.

Implements the complete `/api/v1` contract expected by `https://github.com/7sevenLeaf/zhiwu-roundtable`
(`src/services/live.ts`, `src/domain/catalog.ts`, `src/domain/interview.ts`, `src/domain/validateInterview.ts`,
`TechStack.md`, `BACKEND_TODO.md`, and `scripts/smoke_real.py`), plus all advisor meeting enhancements —
powered exclusively by our latest v4.0.0 Butler Host Agent (`ButlerHostAgent`) architecture and
unchanged backend personas:

Core `zhiwu-roundtable` Contract (100% Zod v4 compatible):
  - `GET  /api/v1/catalog`                        (200) — live presets, backend mentor/student roles & field rules
  - `POST /api/v1/access-sessions`                (201) — persistent anonymous Bearer access token
  - `POST /api/v1/sessions`                   (202/200) — idempotent creation (1 student + 1..5 distinct teachers, 409 on conflict)
  - `GET  /api/v1/sessions/{id}`                  (200) — consistent snapshot + dynamic Butler turn advancement (read-only when paused)
  - `POST /api/v1/sessions/{id}/resume`           (202) — optimistic-lock unpause / retry failed / step advance (409 on mismatch)
  - `GET  /api/v1/sessions/{id}/result`           (200) — analysis report, highlights, RAG policy documents & evidenceIndex (409 if incomplete)
  - `GET  /api/v1/sessions/{id}/evidence/{evId}`  (200) — channel-safe evidence detail (404 if missing/unauthorized)
  - `GET  /api/v1/sessions/{id}/export`           (200) — downloadable JSON with Content-Disposition & restricted-export projection

Advisor Meeting & `BACKEND_TODO.md` Enhancements (strictly additive & backward-compatible):
  - Cloud Per-Turn Persistence & Record Management:
      * `GET    /api/v1/sessions`                       — list cloud-persisted sessions owned by current user/token
      * `GET    /api/v1/sessions/{id}/turns`            — read normalized per-turn persisted cloud records (`live_session_turns`)
      * `PATCH  /api/v1/sessions/{id}`                  — rename title / pin session
      * `DELETE /api/v1/sessions/{id}`                  — delete a single cloud session & its turn records
      * `DELETE /api/v1/sessions`                       — privacy wipe all cloud sessions for current subject
  - "我的" Account, Privacy/Security Settings & Plan Quota Reservation:
      * `POST  /api/v1/auth/register`                   — lightweight registration + automatic guest session migration
      * `POST  /api/v1/auth/login`                      — login issuing Bearer `rt-live-...` token
      * `GET   /api/v1/me` / `PATCH /api/v1/me`         — profile, privacy/security toggles, plan tier & cloud stats
  - Anti-Drift Pause -> Intervene (Follow-up) -> Resume Loop:
      * `POST  /api/v1/sessions/{id}/pause`             — freeze auto-advancement before user intervention
      * `POST  /api/v1/sessions/{id}/followup`          — mid-session user intervention + optional explicit `nextRoleId`
  - 3D Interaction Edges, Lightweight Polarity Emotion Bar (backed by 4D Emotion Engine), Backend Highlight Spans & RAG-First Policy Docs:
      * Per-turn `replyToRoleId`, `replyToTurnId`, `interactionEdge`, `suggestedGesture`
      * Per-turn `emotion` (`polarity`, `barPosition`, `level`, `label`, `dominantDim`, `scores4d`) + `snapshot.emotionSummary`
      * Per-turn & Result `headline`, `highlights`, `highlightSpans`, `reportSummary`, `documentEvidence`
  - Recommendations & Butler Telemetry:
      * `POST /api/v1/recommendations/teachers` · `POST /api/v1/recommendations/questions`
      * `GET  /api/v1/sessions/{id}/butler-trace`
"""
from __future__ import annotations

import copy
import hashlib
import hmac
import json
import logging
import os
import re
import secrets
import sqlite3
import threading
import time
import uuid
from collections import OrderedDict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Literal

import requests
from fastapi import APIRouter, Header, HTTPException, Request
from fastapi.responses import JSONResponse
from pydantic import BaseModel, ConfigDict, Field

from .butler.host_engine import ButlerHostAgent
from .butler.interaction_state_graph import InteractionStateGraph
from .butler.persona_model import (
    CognitiveAttitudeLayer,
    ExpressionBehaviorLayer,
    HierarchicalIntervieweePersona,
    IdentityBackgroundLayer,
    InstantStateLayer,
    KnowledgeExperienceLayer,
)
from .butler.pomdp_planner import InterviewBeliefState
from .butler.traceable_memory import TraceableMemoryManager, TraceableMemoryStore
from .models.openai_compat import validate_outbound_base_url
from .ops import request_id_var
from .persona_lab.four_dim_emotion import FourDimEmotionState, get_four_dim_emotion_engine
from .substrate.causal_graph import SharedCausalGraph
from .substrate.world_model import SharedWorldModel

logger = logging.getLogger(__name__)


class LiveInterviewConfig(BaseModel):
    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True)

    major: str = Field(min_length=1, max_length=60)
    grade: int = Field(ge=1, le=6)
    goal: str = Field(min_length=1, max_length=300)
    weeklyHours: float = Field(gt=0, le=80)
    maxTurns: int = Field(ge=2, le=12)
    courses: list[str] | None = None
    background: str | None = None
    constraints: list[str] | None = None
    depth: Literal["brief", "standard", "deep", "简短", "标准", "深入"] | None = None
    adaptiveConvergence: bool = False
    modelProvider: str | None = None
    modelId: str | None = None
    enableThinking: bool = False
    showThinkingSummary: bool | None = None


class CreateLiveSessionRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    caseId: str | None = Field(default=None, min_length=1)
    title: str | None = Field(default=None, max_length=80)
    config: LiveInterviewConfig
    roleIds: list[str] = Field(min_length=2, max_length=6)


class ResumeLiveSessionRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    expectedVersion: int = Field(ge=1)


class PauseLiveSessionRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    expectedVersion: int | None = Field(default=None, ge=1)
    reason: str | None = Field(default=None, max_length=200)


class UpdateLiveSessionRequest(BaseModel):
    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True)

    title: str | None = Field(default=None, min_length=1, max_length=80)
    pinned: bool | None = None


class FollowupLiveSessionRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    message: str = Field(min_length=1, max_length=800)
    expectedVersion: int | None = Field(default=None, ge=1)
    nextRoleId: str | None = Field(default=None, max_length=80)
    targetRoleId: str | None = Field(default=None, max_length=80)


class AuthRegisterRequest(BaseModel):
    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True)

    username: str = Field(min_length=2, max_length=40, pattern=r"^[A-Za-z0-9_.\-@]+$")
    password: str = Field(min_length=6, max_length=128)
    displayName: str | None = Field(default=None, max_length=40)


class AuthLoginRequest(BaseModel):
    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True)

    username: str = Field(min_length=2, max_length=40)
    password: str = Field(min_length=1, max_length=128)


class PrivacySettingsPatch(BaseModel):
    model_config = ConfigDict(extra="forbid")

    cloudSyncEnabled: bool | None = None
    autoDeidentifyExport: bool | None = None
    allowAnalytics: bool | None = None


class SecuritySettingsPatch(BaseModel):
    model_config = ConfigDict(extra="forbid")

    requirePauseBeforeFollowup: bool | None = None
    strictCitationGuard: bool | None = None


class UpdateMeRequest(BaseModel):
    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True)

    displayName: str | None = Field(default=None, min_length=1, max_length=40)
    avatarUrl: str | None = Field(default=None, max_length=300)
    privacySettings: PrivacySettingsPatch | None = None
    securitySettings: SecuritySettingsPatch | None = None


class RecommendationRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    major: str = Field(default="", max_length=80)
    grade: int | str = Field(default=3)
    weeklyHours: float = Field(default=12.0, gt=0, le=168)
    goal: str = Field(default="", max_length=400)
    background: str = Field(default="", max_length=400)
    courses: list[str] = Field(default_factory=list, max_length=20)
    constraints: list[str] = Field(default_factory=list, max_length=20)
    topK: int = Field(default=4, ge=1, le=12)


_DEPTH_SOFT_CAP: dict[str, int] = {
    "brief": 4,
    "简短": 4,
    "standard": 6,
    "标准": 6,
    "deep": 8,
    "深入": 8,
}

_PUBLIC_CONFIG_FIELDS = (
    "major",
    "grade",
    "goal",
    "weeklyHours",
    "maxTurns",
    "courses",
    "background",
    "constraints",
)

_DEFAULT_PRIVACY_SETTINGS: dict[str, Any] = {
    "cloudSyncEnabled": True,
    "autoDeidentifyExport": True,
    "allowAnalytics": False,
}

_DEFAULT_SECURITY_SETTINGS: dict[str, Any] = {
    "requirePauseBeforeFollowup": True,
    "strictCitationGuard": True,
}

_DEFAULT_QUOTA_BY_TIER: dict[str, dict[str, Any]] = {
    "free": {
        "dailySessionsLimit": 20,
        "maxTeachersPerSession": 5,
        "cloudRetentionDays": 90,
        "voiceTranscribeEnabled": True,
    },
    "pro": {
        "dailySessionsLimit": 200,
        "maxTeachersPerSession": 5,
        "cloudRetentionDays": 365,
        "voiceTranscribeEnabled": True,
    },
}

_HIGHLIGHT_PATTERNS: tuple[tuple[str, re.Pattern[str]], ...] = (
    (
        "metric",
        re.compile(
            r"(?:每周\s*\d+(?:\.\d+)?\s*小时|\d+\s*(?:周|个月|天|学分|门)|(?:前\s*)?\d+(?:\.\d+)?%|GPA\s*\d+(?:\.\d+)?|408|985|211)",
            re.I,
        ),
    ),
    (
        "action",
        re.compile(
            r"(?:建议(?:优先|先)?[^，。；！？]{4,28}|先完成[^，。；！？]{4,24}|按[“\"]?[^”\"，。；！？]{4,22}[”\"]?拆分[^，。；！？]{2,18})",
        ),
    ),
    (
        "condition",
        re.compile(
            r"(?:基于你已修的[^，。；！？]{2,22}|适用于[^，。；！？]{3,22}|在每周[^，。；！？]{3,20}下)",
        ),
    ),
    (
        "warning",
        re.compile(
            r"(?:具体门槛须以[^，。；！？]{4,26}|以(?:本校|目标院校|官网)[^，。；！？]{3,24}为准|止损(?:切换)?指标)",
        ),
    ),
)

_POLICY_DOC_RE = re.compile(
    r"简章|培养方案|规章|制度|政策|办法|目录|分数线|复试|推免|保研|竞赛|分级|官网|官方|招生|学分|先修",
)


def _sha256(value: str) -> str:
    return hashlib.sha256(value.encode("utf-8")).hexdigest()


def _hash_password(password: str, *, salt_hex: str | None = None) -> str:
    salt = bytes.fromhex(salt_hex) if salt_hex else secrets.token_bytes(16)
    dk = hashlib.pbkdf2_hmac("sha256", password.encode("utf-8"), salt, 120_000)
    return f"pbkdf2_sha256$120000${salt.hex()}${dk.hex()}"


def _verify_password(password: str, stored_hash: str) -> bool:
    parts = (stored_hash or "").split("$")
    if len(parts) != 4 or parts[0] != "pbkdf2_sha256":
        return False
    try:
        iters = int(parts[1])
        salt = bytes.fromhex(parts[2])
        expected = bytes.fromhex(parts[3])
    except ValueError:
        return False
    dk = hashlib.pbkdf2_hmac("sha256", password.encode("utf-8"), salt, iters)
    return hmac.compare_digest(dk, expected)


def _public_config(config: LiveInterviewConfig) -> dict[str, Any]:
    """Serialize strictly the `InterviewConfig` fields expected by `zhiwu-roundtable/src/domain/interview.ts`."""
    raw = config.model_dump(exclude_none=True)
    return {k: raw[k] for k in _PUBLIC_CONFIG_FIELDS if k in raw}


def _resolve_depth_policy(config: LiveInterviewConfig, teacher_count: int = 2) -> tuple[bool, int, int]:
    """Return (adaptive_enabled, min_turns_before_converge, soft_turn_cap) for brief/standard/deep depths."""
    max_t = int(config.maxTurns)
    adaptive = bool(config.adaptiveConvergence or config.depth is not None)
    if not adaptive:
        return False, max_t, max_t
    t_cnt = max(1, int(teacher_count))
    depth_raw = str(config.depth or "standard").strip().lower()
    if depth_raw in {"brief", "简短"}:
        min_turns = min(max_t, max(3, t_cnt + 2))
        soft_cap = min(max_t, max(4, t_cnt + 2))
    elif depth_raw in {"deep", "深入"}:
        min_turns = min(max_t, max(7, t_cnt + 5))
        soft_cap = min(max_t, max(8, t_cnt + 6))
    else:
        min_turns = min(max_t, max(5, t_cnt + 3))
        soft_cap = min(max_t, max(6, t_cnt + 4))
    return True, min_turns, max(min_turns, soft_cap)


def _resolve_soft_turn_cap(config: LiveInterviewConfig, teacher_count: int = 2) -> tuple[bool, int]:
    """Backward-compatible wrapper returning (adaptive_enabled, effective_soft_cap)."""
    adaptive, _min_t, soft_cap = _resolve_depth_policy(config, teacher_count=teacher_count)
    return adaptive, soft_cap


_CN_NUM_MAP: dict[str, float] = {
    "零": 0.0,
    "一": 1.0,
    "二": 2.0,
    "两": 2.0,
    "三": 3.0,
    "四": 4.0,
    "五": 5.0,
    "六": 6.0,
    "七": 7.0,
    "八": 8.0,
    "九": 9.0,
    "十": 10.0,
}

_WEEKLY_HOURS_PATTERNS: tuple[re.Pattern[str], ...] = (
    re.compile(
        r"每周(?:只?有|仅|最多|改为|改到|调整为|缩减(?:为|到)?|限制(?:为|在)?|按|大约|大概|约|可投入|可用|能投入|只有)?\s*"
        r"(\d+(?:\.\d+)?|[一二两三四五六七八九十]{1,2}(?:个)?半?)\s*(?:个)?(?:小时|h|H)"
    ),
    re.compile(r"(\d+(?:\.\d+)?)\s*(?:h|H|小时)\s*/\s*周"),
    re.compile(r"(?:总计|总共|合计)?不超过\s*(\d+(?:\.\d+)?|[一二两三四五六七八九十]{1,2}(?:个)?半?)\s*(?:个)?(?:小时|h|H)"),
)

_EXCLUDED_RESOURCE_RULES: tuple[tuple[str, re.Pattern[str], re.Pattern[str], re.Pattern[str]], ...] = (
    (
        "实验室",
        re.compile(r"(?:无|没有|没|缺少|不具备|无法使用|不用|不依赖|零)\s*实验室(?:资源|条件|环境|设备)?"),
        re.compile(r"(?:去|进|在|进入|使用|借助|利用|依托|申请|联系)[^，,。；;！？\n]{0,6}实验室"),
        re.compile(r"(?:无|没有|无需|不依赖|不用|零|不进|非)实验室"),
    ),
    (
        "课题组/导师带教",
        re.compile(r"(?:不能进组|进不了组|无课题组|没有课题组|没有导师带|无导师指导|不进实验室|不进组)"),
        re.compile(r"(?:立刻进组|直接进组|加入课题组|在课题组完成|跟课题组做实验)"),
        re.compile(r"(?:无需进组|不进组|无课题组|暂不进组|没有课题组)"),
    ),
    (
        "GPU/高端算力",
        re.compile(r"(?:无|没有|缺少|零)\s*(?:gpu|显卡|算力|服务器)", re.I),
        re.compile(r"(?:使用本地\s*gpu|多卡训练|租用高端显卡|在服务器集群训练)", re.I),
        re.compile(r"(?:无\s*gpu|无需\s*gpu|不用显卡|零算力|免费\s*colab|cpu\s*即可)", re.I),
    ),
    (
        "付费预算/经费",
        re.compile(r"(?:零预算|无预算|没有预算|没有经费|零成本|不花钱|没钱报班)"),
        re.compile(r"(?:购买付费课程|报付费辅导班|采购付费设备|花钱买)"),
        re.compile(r"(?:零预算|零成本|免费|不花钱|开源免费)"),
    ),
)

_OFF_TOPIC_DRIFT_RE = re.compile(
    r"做手工|手工艺|折纸|做菜|烹饪|食谱|做饭|烘焙|做蛋糕|奶茶配方|旅游攻略|打卡景点|穿搭建议|化妆教程|美妆|减肥食谱|健身操|瑜伽课|养猫|养狗|星座运势|追剧推荐|游戏攻略|讲个笑话"
)

_ACADEMIC_DOMAIN_CUE_RE = re.compile(
    r"科研|论文|文献|复现|基线|实验|工程|项目|代码|仓库|GitHub|开发|课程|先修|数据结构|操作系统|算法|绩点|GPA|排名|"
    r"考研|保研|推免|夏令营|复试|初试|408|择校|院校|简章|培养方案|实习|求职|秋招|春招|面试|简历|任务|周|小时|成果|产出|交付|止损|路径|方向|计划|清单|专业",
    re.I,
)

_CLARIFICATION_ASK_RE = re.compile(
    r"请提供(?:你|您)的|请提供[^，。；！？]{0,16}(?:大学|学校|院校|专业|绩点|详细信息|信息|背景|情况)|"
    r"请(?:先)?(?:告知|告诉|补充|说明)(?:我|一下)?(?:你|您)的|"
    r"请问(?:你|您)(?:目前|现在)?(?:在读|就读|是|的)?(?:哪所|什么|绩点|GPA|排名|学校|大学|专业)|"
    r"方便(?:透露|说明|提供)(?:一下)?(?:你|您)的",
    re.I,
)

_ACTIONABLE_ADVICE_CUE_RE = re.compile(
    r"(?:建议(?:优先|先|按|将|把|采用)?|第[一1二2三3四4][步项周]|"
    r"(?:\d+(?:\.\d+)?\s*(?:小时|h))|"
    r"可检查(?:成果|产出|交付)|验收标准|交付物|最小闭环|止损(?:标准|指标|线)|"
    r"先完成|先复现|先核对|拆分为|拆解为|行动清单|优先级)",
    re.I,
)

_ROUTINE_POLICY_CHECK_RE = re.compile(
    r"官方最新培养方案|招生简章|官网为准|当届官网|时间节点核实|4\s*周复盘|阶段复盘"
)

_HOURS_ITEM_RE = re.compile(r"(\d+(?:\.\d+)?)\s*(?:个)?(?:小时|h|H)(?!\s*/\s*周)")


def _parse_cn_number(raw: str) -> float | None:
    s = (raw or "").strip().replace("个", "")
    if not s:
        return None
    try:
        return float(s)
    except ValueError:
        pass
    half = 0.5 if s.endswith("半") else 0.0
    if half:
        s = s[:-1]
    if not s:
        return 0.5
    if s in _CN_NUM_MAP:
        return _CN_NUM_MAP[s] + half
    if len(s) == 2 and s[0] == "十" and s[1] in _CN_NUM_MAP:
        return 10.0 + _CN_NUM_MAP[s[1]] + half
    if len(s) == 2 and s[1] == "十" and s[0] in _CN_NUM_MAP:
        return _CN_NUM_MAP[s[0]] * 10.0 + half
    if len(s) == 3 and s[1] == "十" and s[0] in _CN_NUM_MAP and s[2] in _CN_NUM_MAP:
        return _CN_NUM_MAP[s[0]] * 10.0 + _CN_NUM_MAP[s[2]] + half
    return None


def _extract_latest_constraints(text: str) -> dict[str, Any]:
    """Parse latest weekly hour budget, excluded resources & schedule constraints from user message."""
    raw = (text or "").strip()
    parsed_hours: float | None = None
    for pat in _WEEKLY_HOURS_PATTERNS:
        m = pat.search(raw)
        if m:
            val = _parse_cn_number(m.group(1))
            if val is not None and 0.5 <= val <= 80.0:
                parsed_hours = round(val, 2)
                break

    excluded: list[str] = []
    for res_name, excl_pat, _pos_pat, _neg_pat in _EXCLUDED_RESOURCE_RULES:
        if excl_pat.search(raw):
            excluded.append(res_name)

    extra: list[str] = []
    if re.search(r"仅周末|只有周末", raw):
        extra.append("仅周末可用")
    elif m_wknd := re.search(r"周末(?:有|只有|整块)?\s*(\d+(?:\.\d+)?)\s*(?:个)?(?:小时|h)", raw, re.I):
        extra.append(f"周末整块 {m_wknd.group(1)} 小时")
    if m_span := re.search(r"(?:只有|仅|未来|前)?\s*([一二两三四五六1-8])\s*周(?:内)?", raw):
        extra.append(f"周期限制：{m_span.group(1)}周")
    if re.search(r"第一周|第1周|首周", raw):
        extra.append("需给出第一周具体可执行任务")
    if re.search(r"第四周|第4周", raw):
        extra.append("需明确第四周选择/止损标准")
    if re.search(r"零论文|零科研|无科研基础|零基础", raw):
        extra.append("零科研/论文基础起步")
    for neg_pat, neg_label in (
        (r"不(?:打算|想|考虑)读博", "不考虑读博"),
        (r"不(?:打算|想|考虑)出国|放弃留学", "不考虑出国留学"),
        (r"不(?:打算|想|考虑)考研", "不考虑考研"),
    ):
        if re.search(neg_pat, raw):
            extra.append(neg_label)

    return {
        "weekly_hours": parsed_hours,
        "excluded_resources": list(dict.fromkeys(excluded)),
        "extra_constraints": list(dict.fromkeys(extra)),
        "has_overrides": bool(parsed_hours is not None or excluded or extra),
    }


def _init_effective_constraints(config: LiveInterviewConfig) -> dict[str, Any]:
    """Initialize effective session constraint state from initial config (never mutates public config)."""
    init_blob = "；".join(
        p for p in (config.goal, config.background or "", *list(config.constraints or [])) if p
    )
    parsed = _extract_latest_constraints(init_blob)
    return {
        "weekly_hours": float(config.weeklyHours),
        "hours_overridden": False,
        "excluded_resources": list(parsed["excluded_resources"]),
        "extra_constraints": list(dict.fromkeys([*(config.constraints or []), *parsed["extra_constraints"]])),
        "latest_followup_message": "",
        "latest_override_turn_seq": None,
        "confirmed_updates": [],
    }


def _is_stale_weekly_hours_entry(entry: str, active_hours: float) -> bool:
    """Return True if a constraint tag states a weekly-hours value different from active_hours (or redundant)."""
    s = (entry or "").strip()
    if not s:
        return False
    for pat in _WEEKLY_HOURS_PATTERNS:
        m = pat.search(s)
        if m:
            val = _parse_cn_number(m.group(1))
            if val is not None and abs(val - float(active_hours)) >= 0.05:
                return True
            # Also drop pure weekly-hours tag like "每周4小时" since active weeklyHours is rendered explicitly
            if len(s) <= 12:
                return True
    return False


def _merge_effective_constraints(rec: dict[str, Any], message: str, *, turn_seq: int) -> str:
    """Persist latest user constraints from follow-up without mutating historical `rec['config']`."""
    eff = rec.setdefault("effective_constraints", _init_effective_constraints(rec["config_obj"]))
    parsed = _extract_latest_constraints(message)
    updates: list[str] = []

    if parsed["weekly_hours"] is not None:
        old_h = float(eff.get("weekly_hours") or rec["config_obj"].weeklyHours)
        new_h = float(parsed["weekly_hours"])
        eff["weekly_hours"] = new_h
        if abs(new_h - float(rec["config_obj"].weeklyHours)) >= 0.05:
            eff["hours_overridden"] = True
        # Prune stale pre-meeting weekly-hours entries (e.g. "每周8小时") from extra_constraints!
        eff["extra_constraints"] = [
            c for c in (eff.get("extra_constraints") or []) if not _is_stale_weekly_hours_entry(c, new_h)
        ]
        updates.append(f"每周可用时间更新为 {new_h:g} 小时（原 {old_h:g} 小时）")
        rec["world"].profile.available_weekly_hours = new_h
        rec["interviewee"].identity_background.available_weekly_hours = new_h

    for res_name in parsed["excluded_resources"]:
        if res_name not in eff["excluded_resources"]:
            eff["excluded_resources"].append(res_name)
        updates.append(f"排除资源：无{res_name}")

    active_h = float(eff.get("weekly_hours") or rec["config_obj"].weeklyHours)
    for item in parsed["extra_constraints"]:
        if eff.get("hours_overridden") and _is_stale_weekly_hours_entry(item, active_h):
            continue
        if item not in eff["extra_constraints"]:
            eff["extra_constraints"].append(item)

    eff["latest_followup_message"] = message.strip()
    eff["latest_override_turn_seq"] = turn_seq
    if updates:
        eff.setdefault("confirmed_updates", []).extend(updates)
        merged_constraints = list(
            dict.fromkeys(
                [
                    *(f"无{r}" for r in eff["excluded_resources"]),
                    *eff["extra_constraints"],
                ]
            )
        )
        rec["world"].profile.key_constraints = merged_constraints
        rec["interviewee"].identity_background.constraints = merged_constraints
    return "；".join(dict.fromkeys(updates))


def _get_effective_weekly_hours(rec: dict[str, Any]) -> float:
    eff = rec.get("effective_constraints") or {}
    val = eff.get("weekly_hours")
    if val is not None:
        return float(val)
    return float(rec["config_obj"].weeklyHours)


def _get_excluded_resources(rec: dict[str, Any]) -> list[str]:
    eff = rec.get("effective_constraints") or {}
    return [str(x) for x in (eff.get("excluded_resources") or []) if str(x).strip()]


def _get_effective_constraints_list(rec: dict[str, Any]) -> list[str]:
    eff = rec.get("effective_constraints") or {}
    return [str(x) for x in (eff.get("extra_constraints") or []) if str(x).strip()]


def _is_clarification_question(text: str) -> bool:
    """Detect pure information-solicitation / clarification turns that are NOT actionable advice."""
    clean = re.sub(r"\s+", " ", (text or "")).strip()
    if not clean:
        return True
    has_action = bool(_ACTIONABLE_ADVICE_CUE_RE.search(clean)) and len(clean) >= 32
    if _CLARIFICATION_ASK_RE.search(clean) and not has_action:
        return True
    sents = [s.strip() for s in re.split(r"(?<=[。！？!?；;])", clean) if s.strip()]
    if sents:
        q_sents = [s for s in sents if s.endswith(("?", "？")) or _CLARIFICATION_ASK_RE.search(s)]
        if len(q_sents) == len(sents) and not has_action:
            return True
        if len(q_sents) >= 1 and len(clean) <= 56 and not has_action:
            return True
    return False


def _is_off_topic_reply(text: str, *, goal: str = "", major: str = "") -> bool:
    """Detect off-topic hallucinations (crafts, cooking, idle chat) unrelated to student planning."""
    clean = re.sub(r"\s+", " ", (text or "")).strip()
    if not clean:
        return True
    if _OFF_TOPIC_DRIFT_RE.search(clean):
        return True
    if _ACADEMIC_DOMAIN_CUE_RE.search(clean):
        return False
    # Allow if text clearly references tokens from the user's goal or major
    anchor_toks = {t for t in re.findall(r"[\u4e00-\u9fff]{2,}", f"{goal} {major}")}
    if anchor_toks and any(tok in clean for tok in anchor_toks):
        return False
    return True


def _violates_effective_constraints(
    text: str,
    *,
    eff_hours: float,
    orig_hours: float,
    hours_overridden: bool,
    excluded_resources: list[str],
) -> list[str]:
    """Verify reply honors latest weekly hour budget & excluded resources."""
    issues: list[str] = []
    clean = (text or "").strip()
    if not clean:
        return ["empty_reply"]

    # 1) Check stale original weekly hours leaked after user lowered/changed budget
    if hours_overridden and abs(eff_hours - orig_hours) >= 0.25:
        stale_h_pat = re.compile(
            rf"(?<!原)(?<!会前)(?<!调整前)(?<!从)(?:每周|周均|按)\s*{orig_hours:g}\s*(?:个)?(?:小时|h|H)|"
            rf"(?<!原){orig_hours:g}\s*(?:h|H|小时)\s*/\s*周"
        )
        if stale_h_pat.search(clean):
            issues.append(f"stale_weekly_hours:{orig_hours:g}h")

    # 2) Check any stated weekly budget exceeding effective hours
    for m in re.finditer(r"每周(?:投入|安排|约|需要|花|用|仅|共|总计)?\s*(\d+(?:\.\d+)?)\s*(?:个)?(?:小时|h|H)", clean):
        mentioned = float(m.group(1))
        if mentioned > eff_hours + 0.25:
            issues.append(f"weekly_budget_exceeded:{mentioned:g}h>{eff_hours:g}h")
            break

    # 3) Check summed itemized task hours in numbered/bulleted plans
    task_hours: list[float] = []
    for line in re.split(r"[\n；;。]", clean):
        line_s = line.strip()
        if not line_s:
            continue
        if re.search(r"每周|总计|合计|上限|不超过|原\s*\d", line_s):
            continue
        if re.search(r"(?:^[（(]?[1-6一二三四五六][）)、.\s]|任务|步骤|模块|阶段|第[一二三四1-4]|周中|周末)", line_s):
            line_matches = [float(x) for x in _HOURS_ITEM_RE.findall(line_s)]
            if line_matches:
                task_hours.append(sum(line_matches))
    if len(task_hours) >= 2 and sum(task_hours) > eff_hours + 0.25:
        issues.append(f"task_sum_exceeded:{sum(task_hours):g}h>{eff_hours:g}h")

    # 4) Check excluded resource violations (positive recommendation without negation)
    for res_name, _excl_pat, pos_pat, neg_pat in _EXCLUDED_RESOURCE_RULES:
        if res_name not in excluded_resources:
            continue
        for clause in re.split(r"[，,。；;！？\n]+", clean):
            if pos_pat.search(clause) and not neg_pat.search(clause):
                issues.append(f"excluded_resource_used:{res_name}")
                break

    return issues


def _is_blocking_open_question(question: str) -> bool:
    """Distinguish blocking unresolved core questions / clarifications from routine post-meeting checks."""
    q = (question or "").strip()
    if not q:
        return False
    if _ROUTINE_POLICY_CHECK_RE.search(q) and not re.search(r"针对实时追问|未回答|请提供|尚缺|分歧", q):
        return False
    return True


def _split_hour_budget(total_hours: float) -> tuple[float, float, float]:
    """Split weekly hour budget into 3 executable sub-blocks whose exact sum equals total_hours."""
    total = max(1.0, round(float(total_hours) * 2.0) / 2.0)
    h1 = max(0.5, round(total * 0.35 * 2.0) / 2.0)
    h2 = max(0.5, round(total * 0.40 * 2.0) / 2.0)
    h3 = round(total - h1 - h2, 2)
    if h3 < 0.5:
        h3 = 0.5
        rem = max(0.5, round(total - h3, 2))
        h1 = max(0.5, round(rem * 0.45 * 2.0) / 2.0)
        h2 = max(0.0, round(total - h1 - h3, 2))
    return h1, h2, h3


def _build_role_grounded_mentor_reply(
    rec: dict[str, Any],
    speaker: dict[str, Any],
    *,
    user_query: str,
    is_followup: bool = False,
    is_last: bool = False,
    peer_summary: str = "",
) -> str:
    """Generate role-differentiated, constraint-exact, high-density actionable mentor advice."""
    config: LiveInterviewConfig = rec["config_obj"]
    grade_cn: str = rec["grade_cn"]
    courses: list[str] = rec["courses"]
    eff_hours = _get_effective_weekly_hours(rec)
    excluded = _get_excluded_resources(rec)
    extra_cons = _get_effective_constraints_list(rec)
    h1, h2, h3 = _split_hour_budget(eff_hours)
    total_h = round(h1 + h2 + h3, 2)

    role_id = str(speaker.get("id") or "")
    course_txt = f"结合你已修的{'、'.join(courses[:3])}，" if courses else f"结合你{config.major}{grade_cn}当前基础，"
    no_lab = "实验室" in excluded
    no_lab_note = (
        "（完全无需实验室资源，仅用个人电脑与公开开源工具即可独立完成）"
        if no_lab
        else (f"（严格避开{'、'.join(excluded)}限制）" if excluded else "")
    )
    focus_clause = _extract_clean_focus_phrase(user_query or config.goal)
    constraint_prefix = (
        f"按你最新确认的每周 {eff_hours:g} 小时预算"
        + (f"与无{'/'.join(excluded)}条件" if excluded else "")
        if is_followup or (rec.get("effective_constraints") or {}).get("hours_overridden") or excluded
        else f"在每周 {eff_hours:g} 小时预算下"
    )
    peer_bridge = f"承接前序导师的观点，我从{speaker['expertise']}补齐关键落点：" if peer_summary else ""

    if role_id == "CompetencyCoachingAgent":
        task1 = (
            f"1）文献/需求速读与选题锁定（{h1:g}小时）：在 Google Scholar/arXiv 精读 1 篇与{config.major}核心课衔接紧密的近两年顶会短文（或选定 1 个高星开源工程议题），写清核心方法与输入输出；"
            if no_lab
            else f"1）精读定位与基线锁定（{h1:g}小时）：{course_txt}选定 1 篇代表性论文或核心工程模块，梳理问题定义与评测指标；"
        )
        task2 = (
            f"2）轻量独立复现/最小原型（{h2:g}小时）：在个人电脑或免费 Colab 跑通开源基线仓库（或完成 1 个带单测的核心功能接口），不依赖实验室设备；"
            if no_lab
            else f"2）最小闭环实操验证（{h2:g}小时）：独立跑通开源基线或完成可运行的核心代码模块，并记录关键指标与报错排查过程；"
        )
        task3 = (
            f"3）复盘与可展示交付物整理（{h3:g}小时）：输出 1 份结构化复现笔记/README（含运行截图、性能指标与 2 个可改进点），总计 {total_h:g} 小时严格不超过每周 {eff_hours:g} 小时。"
        )
        return (
            f"{peer_bridge}从科研能力与实操验证视角给出明确判断：{constraint_prefix}{no_lab_note}，"
            f"围绕「{focus_clause}」最稳妥的做法是先用第一周跑通一个“零门槛可检验小闭环”，不要空想路线。"
            f"具体第一周任务拆分（合计 {total_h:g} 小时）：{task1}{task2}{task3}"
            f"可检查成果：1 份带实验/运行结果的 GitHub 仓库或 Markdown 复现报告，作为后续是否继续深挖科研或转向工程的客观依据。"
        )

    if role_id == "PathwayStrategyAgent":
        return (
            f"{peer_bridge}从路线权衡与止损策略视角直接给结论：{constraint_prefix}{no_lab_note}，"
            f"{course_txt}不宜同时铺开多条重投入战线，建议围绕「{focus_clause}」采用“先轻量试水、第 4 周凭证据定主线”的双轨验证。"
            f"本周按总计 {total_h:g} 小时（不超过 {eff_hours:g} 小时）执行对比：1）用 {h1:g} 小时对比目标路线（科研入门 vs 工程实践/升学求职）的真实产出门槛与时间回报；"
            f"2）用 {h2:g} 小时优先投入回报更确定的核心任务，独立产出 1 个可运行/可复核样本；"
            f"3）用 {h3:g} 小时写下个人《第 4 周选择与止损标准表》（明确若 4 周内完成基线复现且兴趣稳定则主攻科研，否则果断转向可写进简历的工程作品）。"
            f"可检查成果：1 份含主次优先级、每周工时账本与量化止损阈值的路线对比决策表。"
        )

    if role_id == "AcademicPositioningAgent":
        return (
            f"{peer_bridge}从院校定位与硬门槛核查视角给你泼一盆清醒的冷水并划清底线：{constraint_prefix}{no_lab_note}，"
            f"{course_txt}在推进「{focus_clause}」前，必须先校准{config.major}{grade_cn}阶段的硬指标边界，避免方向跑偏。"
            f"本周严格控制在 {total_h:g} 小时内完成 3 项定位核查：1）用 {h1:g} 小时对照本校培养方案与目标院校/方向最新公开要求，核对先修学分、绩点排名与核心课门槛；"
            f"2）用 {h2:g} 小时对标往届同专业去向（保研/考研/工程实习），标记自身最突出的 1 项长板与最急需补齐的 1 项短板；"
            f"3）用 {h3:g} 小时沉淀《专业竞争力定位与核验清单》，列出需以官网当届公告为准的 3 项硬口径。"
            f"可检查成果：1 份覆盖先修课、绩点底线与目标梯度定位的对标表（总耗时 {total_h:g} 小时 ≤ {eff_hours:g} 小时）。"
        )

    if role_id == "TopicSupervisorAgent":
        return (
            f"{peer_bridge}从周级排期与进度控场视角直接落地排程：{constraint_prefix}{no_lab_note}，"
            f"把「{focus_clause}」压缩进“周中碎片+周末整块”的刚性节奏里，总计 {total_h:g} 小时绝不超支。"
            f"第一周刚性日程：1）周中两次碎片时段（共 {h1:g} 小时）：梳理任务边界、整理参考资料与核查清单；"
            f"2）周末整块专注时段（{h2:g} 小时）：独立完成核心实操交付（代码/笔记/方案草稿），全程零外部设备依赖；"
            f"3）周日晚复盘验收（{h3:g} 小时）：逐项勾选完成度，记录超时原因并动态微调第 2 周排期。"
            f"可检查成果：1 份带起止时间与勾选状态的《第一周执行打卡表》及对应阶段产出文件。"
        )

    # Custom / other mentor persona fallback (still rich, structured & constraint-exact)
    extra_hint = f"（兼顾{'、'.join(extra_cons[:2])}）" if extra_cons else ""
    return (
        f"{peer_bridge}从{speaker['expertise']}视角出发：{constraint_prefix}{no_lab_note}{extra_hint}，"
        f"{course_txt}针对「{focus_clause}」，建议第一周严格在 {total_h:g} 小时（不超过 {eff_hours:g} 小时）内完成最小闭环验证："
        f"1）先用 {h1:g} 小时拆解核心目标与前置条件；2）再用 {h2:g} 小时独立完成 1 项可运行/可审阅的核心实操产出；"
        f"3）最后用 {h3:g} 小时整理复盘文档与阶段止损标准。"
        f"可检查成果：1 份附带工时记录与关键结论的阶段验收清单；具体升学或培养门槛须以当届官方公布为准。"
    )


def _validate_and_repair_mentor_reply(
    candidate: str,
    rec: dict[str, Any],
    speaker: dict[str, Any],
    *,
    user_query: str,
    is_followup: bool = False,
    is_last: bool = False,
    peer_summary: str = "",
) -> tuple[str, list[str]]:
    """Validate LLM mentor reply against topic relevance, clarification evasion, and latest constraints.

    Returns (final_text, repair_reasons). Preserves valid on-topic compliant replies intact.
    """
    raw = re.sub(r"\s+", " ", (candidate or "")).strip()
    config: LiveInterviewConfig = rec["config_obj"]
    eff = rec.get("effective_constraints") or {}
    eff_hours = _get_effective_weekly_hours(rec)
    excluded = _get_excluded_resources(rec)
    hours_overridden = bool(eff.get("hours_overridden"))

    reasons: list[str] = []
    if not raw:
        reasons.append("empty")
    else:
        if _is_off_topic_reply(raw, goal=f"{config.goal} {user_query}", major=config.major):
            reasons.append("off_topic")
        if _is_clarification_question(raw):
            reasons.append("clarification_only")
        constraint_issues = _violates_effective_constraints(
            raw,
            eff_hours=eff_hours,
            orig_hours=float(config.weeklyHours),
            hours_overridden=hours_overridden,
            excluded_resources=excluded,
        )
        reasons.extend(constraint_issues)
        if is_followup and (hours_overridden or excluded):
            # In a constraint-override follow-up, ensure the reply actually acknowledges the budget or deliverables
            if hours_overridden and not re.search(rf"{eff_hours:g}\s*(?:个)?(?:小时|h|H)|不超过", raw):
                reasons.append("missing_updated_hours_acknowledgement")
            if excluded and not any(
                re.search(rf"(?:无|无需|不依赖|不用|零|个人电脑|开源|公开|独立){re.escape(r[:2])}|不依赖实验室|无需实验室|无实验室", raw)
                for r in excluded
            ) and not re.search(r"个人电脑|开源|公开|独立完成|在线|本地", raw):
                reasons.append("missing_resource_constraint_adaptation")

    if not reasons:
        return raw, []

    repaired = _build_role_grounded_mentor_reply(
        rec,
        speaker,
        user_query=user_query,
        is_followup=is_followup,
        is_last=is_last,
        peer_summary=peer_summary,
    )
    return repaired, reasons


def _generate_followup_mentor_reply(
    rec: dict[str, Any],
    service: Any,
    speaker: dict[str, Any],
    followup_msg: str,
    *,
    is_last: bool = False,
    peer_summary: str = "",
) -> tuple[str, list[str]]:
    """Generate a mentor reply to a user follow-up with strict latest-constraint override + validation."""
    config: LiveInterviewConfig = rec["config_obj"]
    eff_hours = _get_effective_weekly_hours(rec)
    excluded = _get_excluded_resources(rec)
    courses = rec["courses"]
    grade_cn = rec["grade_cn"]

    # Build strict override prompt prioritizing user's latest constraints over pre-meeting config
    excl_line = f"已明确排除/不可用资源：{'、'.join(excluded)}（严禁推荐依赖这些资源的任务！）" if excluded else "无额外资源排除。"
    system_prompt = (
        f"你是{speaker['name']}（专长：{speaker['expertise']}；边界：{speaker.get('knowledgeBoundary', '')}）。\n"
        "【最高优先级硬规则】用户最新追问约束绝对优先于会前初始条件！\n"
        f"- 最新每周可用时间上限：{eff_hours:g} 小时（所有任务工时总和严禁超过 {eff_hours:g} 小时，禁止沿用会前旧时长！）\n"
        f"- {excl_line}\n"
        "- 禁止跑题闲聊（如手工/做菜等无关内容），禁止用“请提供你的大学详细信息”等反问敷衍拒答。\n"
        "- 必须紧扣你的导师角色，直接输出：1) 明确判断；2) 按小时拆分的可执行任务（总计不超过上限）；3) 明确可检查阶段成果。"
    )
    user_prompt = (
        f"学生基础：{config.major}{grade_cn}"
        + (f"，已修课程：{'、'.join(courses[:4])}" if courses else "")
        + f"；会前目标：{config.goal}\n"
        + f"【用户最新追问（最高优先级）】{followup_msg}\n"
        + f"请以{speaker['name']}身份直接给出不超过 {eff_hours:g} 小时、严格遵守最新资源限制的高价值可执行答复："
    )

    candidate = ""
    registry = getattr(service, "registry", None)
    if registry is not None and hasattr(registry, "get"):
        try:
            chosen_prov_name = config.modelProvider or config.modelId
            prov = registry.get(chosen_prov_name) if chosen_prov_name else registry.get()
            # Only call already-loaded local model or fast cloud provider so unit tests never cold-load HF weights!
            is_cloud = hasattr(prov, "base_url") and bool(getattr(prov, "api_key", ""))
            is_loaded_local = getattr(prov, "_mod", None) is not None
            is_custom_stub = not hasattr(prov, "_ensure_loaded") and callable(getattr(prov, "generate", None))
            if is_cloud or is_loaded_local or is_custom_stub:
                resp = prov.generate(
                    [
                        {"role": "system", "content": system_prompt},
                        {"role": "user", "content": user_prompt},
                    ],
                    max_new_tokens=240,
                    temperature=0.35,
                    timeout_s=8.0,
                )
                candidate = str(getattr(resp, "text", "") or "").strip()
        except Exception:
            candidate = ""

    return _validate_and_repair_mentor_reply(
        candidate,
        rec,
        speaker,
        user_query=followup_msg,
        is_followup=True,
        is_last=is_last,
        peer_summary=peer_summary,
    )


_PAIRED_DELIMITERS: tuple[tuple[str, str], ...] = (
    ("（", "）"),
    ("(", ")"),
    ("「", "」"),
    ("“", "”"),
    ("《", "》"),
    ("【", "】"),
)


def _close_or_trim_unbalanced_delimiters(text: str) -> str:
    """Ensure summarized text NEVER contains unclosed brackets/quotes or dangling trailing particles."""
    s = (text or "").strip()
    if not s:
        return ""
    for open_ch, close_ch in _PAIRED_DELIMITERS:
        while s.count(open_ch) > s.count(close_ch):
            pos = s.rfind(open_ch)
            if pos >= 0:
                s = s[:pos]
            else:
                break
        while s.count(close_ch) > s.count(open_ch) and s.startswith(close_ch):
            s = s[1:]
    return s.rstrip("，,；;：:、/+\\-— 的在和与并仅按或及")


def _summarize_at_semantic_boundary(text: str, max_len: int = 64) -> str:
    """Summarize text strictly along intact sentence/clause boundaries with balanced delimiters."""
    clean = re.sub(r"\s+", " ", (text or "")).strip()
    if not clean:
        return ""
    if len(clean) <= max_len:
        return _close_or_trim_unbalanced_delimiters(clean)

    # Remove verbose parenthetical asides first so core thesis stays intact without dangling parens
    compact = re.sub(r"（[^）]{10,}）", "", clean)
    compact = re.sub(r"\([^)]{14,}\)", "", compact)
    compact = re.sub(r"([，,；;。])\1+", r"\1", compact).strip()
    if len(compact) <= max_len:
        return _close_or_trim_unbalanced_delimiters(compact)

    # Prefer intact sentences first, then intact clauses separated by comma/semicolon
    sents = [s.strip() for s in re.split(r"(?<=[。！？!?])", compact) if s.strip()]
    first_sent = sents[0] if sents else compact
    if len(first_sent) <= max_len:
        return _close_or_trim_unbalanced_delimiters(first_sent)

    clauses = [c.strip() for c in re.split(r"(?<=[；;，,])", first_sent) if c.strip()]
    acc = ""
    for cl in clauses:
        cand = f"{acc}{cl}"
        if len(cand) <= max_len:
            acc = cand
        else:
            break
    if acc and len(acc) >= 12:
        return _close_or_trim_unbalanced_delimiters(acc)

    # Last resort: break on conjunction/punctuation before max_len, never mid-delimiter
    window = first_sent[:max_len]
    for sep in ("。", "；", "，", "：", "、", "并", "且", "以及", "或"):
        idx = window.rfind(sep)
        if idx >= max(10, max_len // 3):
            window = window[:idx]
            break
    return _close_or_trim_unbalanced_delimiters(window)


def _extract_clean_focus_phrase(text: str, max_len: int = 44) -> str:
    """Extract a grammatically complete core clause without nested quotes or mid-word truncation."""
    clean = re.sub(r"\s+", " ", (text or "")).strip().rstrip("。！？!?；;，, ")
    if not clean:
        return "当前学业与升学规划目标"
    # Strip meta-quote lead-ins from simulated student turns so we never produce nested `「老师刚才提到「...`
    clean = re.sub(r"^(?:老师(?:刚才|之前)?提到(?:的)?|承接(?:上轮|刚才)(?:老师)?(?:的)?|针对上轮)[^，,。；;？?]{0,28}[，,：:]\s*", "", clean)
    clean = clean.replace("「", "“").replace("」", "”").replace("『", "“").replace("』", "”")
    clean = re.sub(r"[“”]", "", clean).strip()
    if not clean:
        return "当前学业与升学规划目标"
    if len(clean) <= max_len:
        return _close_or_trim_unbalanced_delimiters(clean)
    # Prefer the first substantive goal clause over leading constraint clauses
    clauses = [c.strip() for c in re.split(r"[。！？!?；;\n]+", clean) if c.strip()]
    sub_clauses: list[str] = []
    for cl in clauses:
        parts = [p.strip() for p in re.split(r"[，,]+", cl) if p.strip()]
        sub_clauses.extend(parts)
    # Pick best non-constraint clause that carries a goal/verb cue
    goal_parts = [
        p
        for p in sub_clauses
        if not re.fullmatch(r"(?:我)?(?:只有|仅有|每周|目前|现在|大[一二三四五]|研[一二])[^，。]{0,16}", p)
        and len(p) >= 4
    ]
    picked = ""
    for p in (goal_parts or sub_clauses):
        cand = f"{picked}，{p}" if picked else p
        if len(cand) <= max_len:
            picked = cand
        elif not picked:
            picked = _summarize_at_semantic_boundary(p, max_len=max_len)
            break
        else:
            break
    return _close_or_trim_unbalanced_delimiters(picked) or _summarize_at_semantic_boundary(clean, max_len=max_len)


def _parse_goal_components(goal: str, background: str = "") -> dict[str, Any]:
    """Semantically decompose a long user goal into intact primary goal, constraints, and deliverable asks."""
    raw_goal = re.sub(r"\s+", " ", (goal or "")).strip()
    raw_bg = re.sub(r"\s+", " ", (background or "")).strip()
    default_goal = "当前阶段升学与实践路径规划"
    if not raw_goal and not raw_bg:
        return {
            "primary_goal": default_goal,
            "constraints": [],
            "deliverables": [],
            "full_goal": default_goal,
        }

    # If user hasn't typed a goal yet (e.g. Step 3 initial load with only background filled), derive intact topic from background!
    effective_source = raw_goal if len(raw_goal) >= 2 else raw_bg

    # Split along intact clause boundaries (never fixed character slice!)
    sentences = [s.strip() for s in re.split(r"[。！？!?；;\n]+", effective_source) if s.strip()]
    clauses: list[str] = []
    for sent in sentences:
        parts = [p.strip() for p in re.split(r"[，,]+", sent) if p.strip()]
        clauses.extend(parts)

    constraint_clauses: list[str] = []
    deliverable_clauses: list[str] = []
    primary_clauses: list[str] = []

    constraint_pat = re.compile(
        r"^(?:我)?(?:只有|仅有|每周|目前|现在|但|不过|而且只有|大[一二三四五]|研[一二]|零基础|零科研|无实验室|没有实验室|仅周末|资源有限)"
    )
    deliverable_pat = re.compile(
        r"^(?:请)?(?:给出|列出|制定|规划|提供|帮我定|明确|说明|排定).*(?:任务|标准|清单|方案|计划|步骤|时间表|节点|建议)"
    )

    for cl in clauses:
        clean_cl = re.sub(r"^(?:请|希望|想要|我想|帮我|请问|请帮我)", "", cl).strip()
        if constraint_pat.search(cl) and not re.search(r"比较|对比|权衡|选择|冲刺|争取|申请|准备|切入|规划", cl):
            constraint_clauses.append(cl)
        elif deliverable_pat.search(cl):
            deliverable_clauses.append(clean_cl or cl)
        else:
            primary_clauses.append(clean_cl or cl)

    if not primary_clauses:
        primary_clauses = deliverable_clauses[:1] or clauses[:1]
        if primary_clauses and deliverable_clauses and primary_clauses[0] == deliverable_clauses[0]:
            deliverable_clauses = deliverable_clauses[1:]

    # Join intact clauses cleanly (preserve full meaning without mid-phrase chopping; NEVER return empty!)
    primary_goal = "，".join(primary_clauses[:2]).strip("，,。 ")
    if len(primary_goal) < 2:
        primary_goal = _extract_clean_focus_phrase(effective_source, max_len=36).strip("，,。 ")
    if len(primary_goal) < 2:
        primary_goal = default_goal
    # Also extract background constraints if useful
    if raw_bg:
        bg_parsed = _extract_latest_constraints(raw_bg)
        for ex in bg_parsed["excluded_resources"]:
            lbl = f"无{ex}"
            if lbl not in constraint_clauses:
                constraint_clauses.append(lbl)

    return {
        "primary_goal": primary_goal,
        "constraints": list(dict.fromkeys(constraint_clauses)),
        "deliverables": list(dict.fromkeys(deliverable_clauses)),
        "full_goal": (raw_goal or primary_goal).rstrip("。！？!? "),
    }


def _has_traceable_source(ev_item: Any) -> bool:
    """Return True only when an EvidenceItem carries a genuinely traceable document source & excerpt."""
    excerpt = str(getattr(ev_item, "mentor_response", "") or "").strip()
    if len(excerpt) < 8:
        return False
    url = _safe_https_url(getattr(ev_item, "source_url", None))
    ev_id = str(getattr(ev_item, "evidence_id", "") or "").strip()
    src = str(getattr(ev_item, "source", "") or "").strip()
    if url:
        return True
    if ev_id.startswith(("KB_", "CNG_", "RAG_", "FACT_")) and src:
        return True
    return False


def _is_evidence_topically_relevant(ev_item: Any, query_text: str, major: str = "") -> bool:
    """Ensure attached policy/KB evidence topically supports the student's question (blocks e.g. 306 medicine for CS)."""
    q_blob = f"{query_text} {major}".lower()
    ev_blob = (
        f"{getattr(ev_item, 'evidence_id', '')} {getattr(ev_item, 'source', '')} "
        f"{getattr(ev_item, 'student_context', '')} {getattr(ev_item, 'mentor_response', '')} "
        f"{getattr(ev_item, 'admissions_stage', '')}"
    ).lower()
    # Block obvious cross-discipline mismatch (e.g., 306 Clinical Medicine attached to CS/SE)
    if ("306" in ev_blob or "临床医学" in ev_blob or "护理" in ev_blob or "中医" in ev_blob) and not re.search(
        r"306|医学|临床|护理|中医|药学|口腔|生物|农学", q_blob
    ):
        return False
    if ("408" in ev_blob and "计算机学科专业基础" in ev_blob) and not re.search(
        r"408|计算机|软件|软工|人工智能|大数据|数据科学|网安|信息|跨考|考研", q_blob
    ):
        return False
    # Check meaningful semantic overlap
    q_toks = set(re.findall(r"[\u4e00-\u9fff]{2,}|408|306|985|211|gpa", q_blob))
    ev_toks = set(re.findall(r"[\u4e00-\u9fff]{2,}|408|306|985|211|gpa", ev_blob))
    if q_toks & ev_toks:
        return True
    sim = float(getattr(ev_item, "relevance_sim", 0.0) or 0.0)
    return sim >= 0.78


def _format_repair_reason_cn(code: str) -> str:
    """Translate internal validation/repair codes into reader-friendly Chinese (never expose raw English codes)."""
    raw = (code or "").strip().lower()
    if raw in {"empty", "empty_reply"}:
        return "补全结构化可执行方案"
    if raw == "off_topic":
        return "纠偏跑题内容回归核心目标"
    if raw == "clarification_only":
        return "由纯反问转为直接可执行建议"
    if raw.startswith(("stale_weekly_hours", "weekly_budget_exceeded", "task_sum_exceeded")):
        return "对齐最新周工时上限"
    if raw.startswith("excluded_resource_used"):
        return "移除受限资源依赖"
    if raw == "missing_updated_hours_acknowledgement":
        return "明确落实最新周工时约束"
    if raw == "missing_resource_constraint_adaptation":
        return "适配最新无受限资源方案"
    return "按最新约束完成合规校准"


def _format_repair_note_cn(codes: list[str]) -> str:
    if not codes:
        return ""
    labels = list(dict.fromkeys(_format_repair_reason_cn(c) for c in codes))[:2]
    return f"（已按最新约束校准：{'、'.join(labels)}）"


def _evaluate_convergence_readiness(rec: dict[str, Any], decision: Any) -> tuple[bool, list[str]]:
    """Prove genuine multi-mentor consensus before allowing early convergence or '核心观点已收敛'."""
    turns: list[dict[str, Any]] = rec["turns"]
    teachers: list[dict[str, Any]] = rec["teachers"]
    student_id = rec["student"]["id"]
    spoken_counts: dict[str, int] = rec["spoken_counts"]
    config: LiveInterviewConfig = rec["config_obj"]
    eff = rec.get("effective_constraints") or {}
    eff_hours = _get_effective_weekly_hours(rec)
    excluded = _get_excluded_resources(rec)
    hours_overridden = bool(eff.get("hours_overridden"))
    blockers: list[str] = []

    if not turns:
        return False, ["尚无已确认话轮"]

    last_turn = turns[-1]
    if last_turn["roleId"] == student_id:
        blockers.append("最新话轮为学生提问/追问，导师尚未给出完整回应")

    unspoken = [t["name"] for t in teachers if spoken_counts.get(t["id"], 0) < 1]
    if unspoken:
        blockers.append(f"仍有导师尚未发言：{'、'.join(unspoken)}")

    for t in teachers:
        t_turns = [turn for turn in turns if turn["roleId"] == t["id"]]
        if not t_turns:
            continue
        latest_t_text = t_turns[-1]["text"]
        if _is_clarification_question(latest_t_text):
            blockers.append(f"{t['name']}最新发言仍为信息澄清提问，核心任务尚未形成结论")
        elif _is_off_topic_reply(latest_t_text, goal=config.goal, major=config.major):
            blockers.append(f"{t['name']}最新发言偏离核心目标")
        else:
            c_issues = _violates_effective_constraints(
                latest_t_text,
                eff_hours=eff_hours,
                orig_hours=float(config.weeklyHours),
                hours_overridden=hours_overridden,
                excluded_resources=excluded,
            )
            if c_issues:
                cn_issues = list(dict.fromkeys(_format_repair_reason_cn(c) for c in c_issues))[:2]
                blockers.append(f"{t['name']}最新建议未严格满足最新确认约束（{'、'.join(cn_issues)}）")

        has_actionable = any(
            not _is_clarification_question(turn["text"])
            and not _is_off_topic_reply(turn["text"], goal=config.goal, major=config.major)
            for turn in t_turns
        )
        if not has_actionable:
            blockers.append(f"{t['name']}尚未产出可执行建议")

    # Check if latest user manual follow-up has not been substantively answered
    override_seq = eff.get("latest_override_turn_seq")
    if override_seq is not None:
        post_mentor_turns = [
            turn for turn in turns if int(turn["seq"]) > int(override_seq) and turn["roleId"] != student_id
        ]
        if not post_mentor_turns:
            blockers.append("用户最新追问尚无导师回应")

    # Check blocking open questions (excluding routine official-announcement verification reminders)
    cur_open_qs = list(last_turn["progressAfter"].get("openQuestions") or [])
    blocking_oqs = [q for q in cur_open_qs if _is_blocking_open_question(q)]
    if blocking_oqs:
        blockers.append(f"仍有 {len(blocking_oqs)} 项核心待决问题未消解")

    # Check interaction state graph open conflicts
    state_graph = rec.get("state_graph")
    if state_graph is not None and hasattr(state_graph, "open_conflicts"):
        try:
            open_confs = state_graph.open_conflicts()
            if open_confs:
                blockers.append(f"存在 {len(open_confs)} 项导师分歧尚未仲裁")
        except Exception:
            pass

    return (len(blockers) == 0), blockers


def _extract_highlight_spans(text: str, *, limit: int = 5) -> list[dict[str, Any]]:
    """Extract non-overlapping character highlight spans for backend-driven UI highlighting."""
    if not text:
        return []
    candidates: list[tuple[int, int, str, str]] = []
    for kind, pattern in _HIGHLIGHT_PATTERNS:
        for m in pattern.finditer(text):
            seg = m.group(0).strip()
            if len(seg) >= 2:
                candidates.append((m.start(), m.end(), kind, seg))
    candidates.sort(key=lambda x: (x[0], -(x[1] - x[0])))
    selected: list[dict[str, Any]] = []
    last_end = -1
    for start, end, kind, seg in candidates:
        if start < last_end:
            continue
        selected.append({"text": seg, "start": start, "end": end, "kind": kind})
        last_end = end
        if len(selected) >= limit:
            break
    return selected


def _extract_headline_and_highlights(text: str) -> tuple[str, list[str], list[dict[str, Any]]]:
    """Extract concise headline, takeaway bullets, and exact character highlight spans along semantic boundaries."""
    clean = re.sub(r"\s+", " ", (text or "")).strip()
    if not clean:
        return "", [], []
    sents = [s.strip() for s in re.split(r"(?<=[。！？!?；;])", clean) if s.strip()]
    headline = _summarize_at_semantic_boundary(sents[0] if sents else clean, max_len=64)
    highlights: list[str] = []
    for s in sents:
        summarized = _summarize_at_semantic_boundary(s, max_len=110)
        if len(summarized) >= 8 and summarized not in highlights:
            highlights.append(summarized)
        if len(highlights) >= 2:
            break
    if not highlights and headline:
        highlights = [headline]
    spans = _extract_highlight_spans(text)
    return headline, highlights, spans


def _evaluate_turn_emotion(
    text: str,
    *,
    prev_state: FourDimEmotionState | None,
    turn_index: int,
) -> tuple[dict[str, Any], FourDimEmotionState]:
    """Run real 4D emotion engine ([喜, 怒, 哀, 惧]) and project a simple positive/negative polarity bar."""
    engine = get_four_dim_emotion_engine()
    res = engine.score_text(text, prev_state=prev_state, turn_index=turn_index)
    scores = res.scores
    joy = float(scores.get("joy", 5.0))
    neg = max(float(scores.get("anger", 1.0)), float(scores.get("sadness", 1.0)), float(scores.get("fear", 1.0)))
    # Polarity in [-1.0, 1.0]: >0 positive (joy dominates), <0 negative (anger/sadness/fear dominates)
    raw_polarity = ((joy - 5.0) - (neg - 1.0) * 1.15) / 5.0
    polarity = round(max(-1.0, min(1.0, raw_polarity)), 3)
    bar_position = round((polarity + 1.0) / 2.0, 3)  # 0.0 (left=negative) .. 0.5 (neutral) .. 1.0 (right=positive)
    if polarity >= 0.16:
        level, label = "positive", "积极"
    elif polarity <= -0.16:
        level, label = "negative", "消极"
    else:
        level, label = "neutral", "平稳"
    payload = {
        "polarity": polarity,
        "barPosition": bar_position,
        "level": level,
        "label": label,
        "dominantDim": res.dominant,
        "scores4d": {k: round(float(v), 2) for k, v in scores.items()},
    }
    return payload, res.state


def _build_thinking_summary(
    speaker: dict[str, Any],
    config: LiveInterviewConfig,
    courses: list[str],
    action: str,
    *,
    effective_hours: float | None = None,
    excluded_resources: list[str] | None = None,
) -> str:
    """Build a concise, role-differentiated thinking summary reflecting the latest effective constraints."""
    eff_h = float(effective_hours) if effective_hours is not None else float(config.weeklyHours)
    course_hint = f"及已修{'/'.join(courses[:2])}" if courses else ""
    excl_hint = f"（已排除{'/'.join(excluded_resources[:2])}依赖）" if excluded_resources else ""
    role_lens = {
        "AcademicPositioningAgent": "核对专业门槛、先修衔接与院校梯度底线",
        "PathwayStrategyAgent": "对比多条路线的投入产出比与第4周止损切换线",
        "CompetencyCoachingAgent": "拆解可独立完成的最小验证任务与可展示成果",
        "TopicSupervisorAgent": "按周中碎片与周末整块排定工时不超支的执行表",
    }.get(str(speaker.get("id") or ""), f"从{speaker['expertise']}维度评估可行性与优先级")
    action_hint = (
        f"收束最终行动清单（{role_lens}）"
        if action in {"converge_finalize", "summarize_close"}
        else role_lens
    )
    return (
        f"{speaker['name']}正在结合{config.major}每周{eff_h:g}小时约束{excl_hint}{course_hint}，"
        f"{action_hint}。"
    )


def _error_response(
    status_code: int,
    message: str,
    *,
    code: str | None = None,
    field_errors: dict[str, str] | None = None,
) -> JSONResponse:
    rid = request_id_var.get()
    err_code = code or {
        400: "INVALID_REQUEST",
        401: "UNAUTHORIZED",
        403: "FORBIDDEN",
        404: "NOT_FOUND",
        409: "CONFLICT",
        422: "VALIDATION_ERROR",
        429: "RATE_LIMITED",
        500: "INTERNAL_ERROR",
        503: "UNAVAILABLE",
    }.get(status_code, "ERROR")
    payload: dict[str, Any] = {
        "code": err_code,
        "message": message,
        "requestId": rid,
    }
    if field_errors:
        payload["fieldErrors"] = field_errors
    return JSONResponse(
        status_code=status_code,
        content={
            "code": err_code.lower(),
            "detail": message,
            "request_id": rid,
            "error": payload,
        },
    )


def _safe_https_url(url: str | None) -> str | None:
    u = (url or "").strip()
    return u if u.startswith("https://") else None


def _sanitize_evidence_item(item: dict[str, Any], *, for_export: bool = False) -> dict[str, Any]:
    """Ensure every Evidence item strictly complies with `evidenceSchema` and `readExport` invariants."""
    status = str(item.get("status") or "pending")
    export_status = item.get("exportStatus")
    if for_export and export_status == "restricted":
        status = "restricted"
    if status not in {"available", "pending", "restricted"}:
        status = "pending"

    out: dict[str, Any] = {
        "id": str(item["id"]),
        "status": status,
    }
    if export_status in {"available", "pending", "restricted"}:
        out["exportStatus"] = export_status

    label = str(item.get("label") or "").strip()
    locator = str(item.get("locator") or "").strip()
    if label:
        out["label"] = label[:120]
    if locator:
        out["locator"] = locator[:240]

    if status == "available":
        if not out.get("label"):
            out["label"] = "检索依据摘录"
        if not out.get("locator"):
            out["locator"] = f"证据编号：{out['id']}"
        excerpt = str(item.get("excerpt") or "").strip()
        safe_url = _safe_https_url(item.get("sourceUrl"))
        if excerpt:
            out["excerpt"] = excerpt[:1600]
        if safe_url:
            out["sourceUrl"] = safe_url
        if not out.get("excerpt") and not out.get("sourceUrl"):
            out["excerpt"] = out["locator"]
    return out


class _LivePersistence:
    """Server-side cloud-ready persistence for accounts, tokens, sessions, and per-turn records."""

    def __init__(self, db_path: Path | None) -> None:
        self.db_path = db_path
        self.cloud_sync_url = (os.environ.get("COLLAB_MAS_CLOUD_SYNC_URL") or "").strip()
        self.cloud_sync_token = (os.environ.get("COLLAB_MAS_CLOUD_SYNC_TOKEN") or "").strip()
        self.storage_mode = (
            "cloud_synced_sqlite"
            if (self.db_path is not None and self.cloud_sync_url)
            else ("server_sqlite_wal" if self.db_path is not None else "in_memory")
        )
        if self.db_path is not None:
            self._init_schema()

    def _connect(self) -> sqlite3.Connection:
        assert self.db_path is not None
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        conn = sqlite3.connect(str(self.db_path), timeout=10.0)
        conn.execute("PRAGMA journal_mode=WAL")
        conn.execute("PRAGMA busy_timeout=5000")
        return conn

    def _init_schema(self) -> None:
        with self._connect() as conn:
            conn.executescript(
                """
                CREATE TABLE IF NOT EXISTS live_access_tokens (
                    token_hash TEXT PRIMARY KEY,
                    account_id TEXT,
                    created_at REAL NOT NULL
                );
                CREATE TABLE IF NOT EXISTS live_accounts (
                    account_id TEXT PRIMARY KEY,
                    username TEXT UNIQUE,
                    password_hash TEXT,
                    display_name TEXT NOT NULL,
                    avatar_url TEXT DEFAULT '',
                    plan_tier TEXT NOT NULL DEFAULT 'free',
                    quota_json TEXT NOT NULL,
                    privacy_json TEXT NOT NULL,
                    security_json TEXT NOT NULL,
                    created_at REAL NOT NULL,
                    updated_at REAL NOT NULL
                );
                CREATE TABLE IF NOT EXISTS live_idempotency (
                    token_hash TEXT NOT NULL,
                    idem_key TEXT NOT NULL,
                    request_hash TEXT NOT NULL,
                    session_id TEXT NOT NULL,
                    created_at REAL NOT NULL,
                    PRIMARY KEY (token_hash, idem_key)
                );
                CREATE TABLE IF NOT EXISTS live_sessions (
                    session_id TEXT PRIMARY KEY,
                    owner_hash TEXT NOT NULL,
                    account_id TEXT,
                    title TEXT DEFAULT '',
                    pinned INTEGER NOT NULL DEFAULT 0,
                    status TEXT NOT NULL DEFAULT 'running',
                    paused INTEGER NOT NULL DEFAULT 0,
                    turns_count INTEGER NOT NULL DEFAULT 0,
                    max_turns INTEGER NOT NULL DEFAULT 4,
                    payload_json TEXT NOT NULL,
                    created_at REAL NOT NULL DEFAULT 0,
                    updated_at REAL NOT NULL
                );
                CREATE TABLE IF NOT EXISTS live_session_turns (
                    session_id TEXT NOT NULL,
                    seq INTEGER NOT NULL,
                    turn_id TEXT NOT NULL,
                    role_id TEXT NOT NULL,
                    topic TEXT NOT NULL,
                    text TEXT NOT NULL,
                    action TEXT NOT NULL,
                    reply_to_role_id TEXT DEFAULT '',
                    emotion_json TEXT NOT NULL,
                    highlights_json TEXT NOT NULL,
                    evidence_ids_json TEXT NOT NULL,
                    payload_json TEXT NOT NULL,
                    created_at REAL NOT NULL,
                    PRIMARY KEY (session_id, seq)
                );
                CREATE INDEX IF NOT EXISTS idx_live_sessions_owner ON live_sessions(owner_hash, updated_at DESC);
                CREATE INDEX IF NOT EXISTS idx_live_sessions_account ON live_sessions(account_id, updated_at DESC);
                CREATE INDEX IF NOT EXISTS idx_live_turns_session ON live_session_turns(session_id, seq);
                """
            )
            # Safe schema evolution for databases created before meeting enhancements
            tok_cols = {r[1] for r in conn.execute("PRAGMA table_info(live_access_tokens)")}
            if "account_id" not in tok_cols:
                conn.execute("ALTER TABLE live_access_tokens ADD COLUMN account_id TEXT")
            sess_cols = {r[1] for r in conn.execute("PRAGMA table_info(live_sessions)")}
            for col_name, col_def in (
                ("account_id", "TEXT"),
                ("title", "TEXT DEFAULT ''"),
                ("pinned", "INTEGER NOT NULL DEFAULT 0"),
                ("status", "TEXT NOT NULL DEFAULT 'running'"),
                ("paused", "INTEGER NOT NULL DEFAULT 0"),
                ("turns_count", "INTEGER NOT NULL DEFAULT 0"),
                ("max_turns", "INTEGER NOT NULL DEFAULT 4"),
                ("created_at", "REAL NOT NULL DEFAULT 0"),
            ):
                if col_name not in sess_cols:
                    conn.execute(f"ALTER TABLE live_sessions ADD COLUMN {col_name} {col_def}")

    def _mirror_to_cloud_async(self, event_type: str, payload: dict[str, Any]) -> None:
        if not self.cloud_sync_url:
            return
        if os.environ.get("COLLAB_MAS_OFFLINE_ONLY", "").strip().lower() in {"1", "true", "yes"}:
            return

        def _send() -> None:
            try:
                safe_url = validate_outbound_base_url(self.cloud_sync_url)
                headers = {"Content-Type": "application/json"}
                if self.cloud_sync_token:
                    headers["Authorization"] = f"Bearer {self.cloud_sync_token}"
                requests.post(
                    f"{safe_url}/sync/{event_type}",
                    json=payload,
                    headers=headers,
                    timeout=5,
                )
            except Exception:
                logger.debug("cloud mirror sync skipped/failed for %s", event_type, exc_info=True)

        threading.Thread(target=_send, daemon=True).start()

    def save_token(self, token_hash: str, *, account_id: str | None = None) -> None:
        if self.db_path is None:
            return
        try:
            with self._connect() as conn:
                conn.execute(
                    "INSERT OR REPLACE INTO live_access_tokens(token_hash, account_id, created_at) VALUES (?, ?, ?)",
                    (token_hash, account_id, time.time()),
                )
        except Exception:
            logger.debug("failed to persist live token", exc_info=True)

    def get_token_account(self, token_hash: str) -> tuple[bool, str | None]:
        if self.db_path is None:
            return False, None
        try:
            with self._connect() as conn:
                row = conn.execute(
                    "SELECT account_id FROM live_access_tokens WHERE token_hash = ?",
                    (token_hash,),
                ).fetchone()
                if row is None:
                    return False, None
                return True, (str(row[0]) if row[0] else None)
        except Exception:
            return False, None

    def create_account(
        self,
        *,
        account_id: str,
        username: str | None,
        password_hash: str | None,
        display_name: str,
        plan_tier: str = "free",
    ) -> dict[str, Any]:
        now = time.time()
        quota = copy.deepcopy(_DEFAULT_QUOTA_BY_TIER.get(plan_tier, _DEFAULT_QUOTA_BY_TIER["free"]))
        privacy = copy.deepcopy(_DEFAULT_PRIVACY_SETTINGS)
        security = copy.deepcopy(_DEFAULT_SECURITY_SETTINGS)
        acct = {
            "accountId": account_id,
            "isGuest": username is None,
            "username": username,
            "displayName": display_name,
            "avatarUrl": "",
            "planTier": plan_tier,
            "quota": quota,
            "privacySettings": privacy,
            "securitySettings": security,
            "createdAt": datetime.fromtimestamp(now, timezone.utc).isoformat(),
            "updatedAt": datetime.fromtimestamp(now, timezone.utc).isoformat(),
        }
        if self.db_path is not None:
            with self._connect() as conn:
                conn.execute(
                    """
                    INSERT INTO live_accounts(
                        account_id, username, password_hash, display_name, avatar_url,
                        plan_tier, quota_json, privacy_json, security_json, created_at, updated_at
                    ) VALUES (?, ?, ?, ?, '', ?, ?, ?, ?, ?, ?)
                    """,
                    (
                        account_id,
                        username,
                        password_hash,
                        display_name,
                        plan_tier,
                        json.dumps(quota, ensure_ascii=False),
                        json.dumps(privacy, ensure_ascii=False),
                        json.dumps(security, ensure_ascii=False),
                        now,
                        now,
                    ),
                )
        return acct

    def get_account(self, account_id: str) -> dict[str, Any] | None:
        if self.db_path is None:
            return None
        try:
            with self._connect() as conn:
                row = conn.execute(
                    """
                    SELECT account_id, username, display_name, avatar_url, plan_tier,
                           quota_json, privacy_json, security_json, created_at, updated_at
                    FROM live_accounts WHERE account_id = ?
                    """,
                    (account_id,),
                ).fetchone()
            if not row:
                return None
            return {
                "accountId": str(row[0]),
                "isGuest": row[1] is None,
                "username": str(row[1]) if row[1] else None,
                "displayName": str(row[2]),
                "avatarUrl": str(row[3] or ""),
                "planTier": str(row[4] or "free"),
                "quota": json.loads(row[5]),
                "privacySettings": json.loads(row[6]),
                "securitySettings": json.loads(row[7]),
                "createdAt": datetime.fromtimestamp(float(row[8]), timezone.utc).isoformat(),
                "updatedAt": datetime.fromtimestamp(float(row[9]), timezone.utc).isoformat(),
            }
        except Exception:
            return None

    def get_account_by_username(self, username: str) -> tuple[dict[str, Any], str] | None:
        if self.db_path is None:
            return None
        try:
            with self._connect() as conn:
                row = conn.execute(
                    """
                    SELECT account_id, username, password_hash, display_name, avatar_url, plan_tier,
                           quota_json, privacy_json, security_json, created_at, updated_at
                    FROM live_accounts WHERE username = ?
                    """,
                    (username,),
                ).fetchone()
            if not row:
                return None
            acct = {
                "accountId": str(row[0]),
                "isGuest": False,
                "username": str(row[1]),
                "displayName": str(row[3]),
                "avatarUrl": str(row[4] or ""),
                "planTier": str(row[5] or "free"),
                "quota": json.loads(row[6]),
                "privacySettings": json.loads(row[7]),
                "securitySettings": json.loads(row[8]),
                "createdAt": datetime.fromtimestamp(float(row[9]), timezone.utc).isoformat(),
                "updatedAt": datetime.fromtimestamp(float(row[10]), timezone.utc).isoformat(),
            }
            return acct, str(row[2] or "")
        except Exception:
            return None

    def update_account(self, account_id: str, patch: dict[str, Any]) -> dict[str, Any] | None:
        acct = self.get_account(account_id)
        if acct is None:
            return None
        if "displayName" in patch and patch["displayName"] is not None:
            acct["displayName"] = patch["displayName"]
        if "avatarUrl" in patch and patch["avatarUrl"] is not None:
            acct["avatarUrl"] = patch["avatarUrl"]
        if "privacySettings" in patch and isinstance(patch["privacySettings"], dict):
            acct["privacySettings"].update({k: v for k, v in patch["privacySettings"].items() if v is not None})
        if "securitySettings" in patch and isinstance(patch["securitySettings"], dict):
            acct["securitySettings"].update({k: v for k, v in patch["securitySettings"].items() if v is not None})
        now = time.time()
        acct["updatedAt"] = datetime.fromtimestamp(now, timezone.utc).isoformat()
        if self.db_path is not None:
            with self._connect() as conn:
                conn.execute(
                    """
                    UPDATE live_accounts
                    SET display_name = ?, avatar_url = ?, privacy_json = ?, security_json = ?, updated_at = ?
                    WHERE account_id = ?
                    """,
                    (
                        acct["displayName"],
                        acct["avatarUrl"],
                        json.dumps(acct["privacySettings"], ensure_ascii=False),
                        json.dumps(acct["securitySettings"], ensure_ascii=False),
                        now,
                        account_id,
                    ),
                )
        return acct

    def bind_guest_sessions_to_account(self, owner_hash: str, account_id: str) -> None:
        if self.db_path is None:
            return
        try:
            with self._connect() as conn:
                conn.execute(
                    "UPDATE live_sessions SET account_id = ? WHERE owner_hash = ? AND (account_id IS NULL OR account_id = '')",
                    (account_id, owner_hash),
                )
                conn.execute(
                    "UPDATE live_access_tokens SET account_id = ? WHERE token_hash = ?",
                    (account_id, owner_hash),
                )
        except Exception:
            logger.debug("failed to migrate guest sessions", exc_info=True)

    def save_idempotency(self, token_hash: str, idem_key: str, request_hash: str, session_id: str) -> None:
        if self.db_path is None:
            return
        try:
            with self._connect() as conn:
                conn.execute(
                    "INSERT OR REPLACE INTO live_idempotency(token_hash, idem_key, request_hash, session_id, created_at) "
                    "VALUES (?, ?, ?, ?, ?)",
                    (token_hash, idem_key, request_hash, session_id, time.time()),
                )
        except Exception:
            logger.debug("failed to persist live idempotency", exc_info=True)

    def get_idempotency(self, token_hash: str, idem_key: str) -> tuple[str, str] | None:
        if self.db_path is None:
            return None
        try:
            with self._connect() as conn:
                row = conn.execute(
                    "SELECT request_hash, session_id FROM live_idempotency WHERE token_hash = ? AND idem_key = ?",
                    (token_hash, idem_key),
                ).fetchone()
                return (str(row[0]), str(row[1])) if row else None
        except Exception:
            return None

    def save_session(self, rec: dict[str, Any]) -> None:
        now = time.time()
        rec["updated_at"] = now
        if not rec.get("created_at"):
            rec["created_at"] = now
        if self.db_path is None:
            return
        try:
            serializable = {
                "id": rec["id"],
                "case_id": rec.get("case_id"),
                "title": rec.get("title") or "",
                "pinned": bool(rec.get("pinned", False)),
                "owner_hash": rec["owner_hash"],
                "account_id": rec.get("account_id"),
                "status": rec["status"],
                "stage": rec["stage"],
                "paused": bool(rec.get("paused", False)),
                "paused_at": rec.get("paused_at"),
                "failure": rec["failure"],
                "config": rec["config"],
                "config_full": rec["config_obj"].model_dump(exclude_none=True),
                "grade_cn": rec["grade_cn"],
                "courses": rec["courses"],
                "roles": rec["roles"],
                "student": rec["student"],
                "teachers": rec["teachers"],
                "max_turns": rec["max_turns"],
                "adaptive_convergence": rec["adaptive_convergence"],
                "min_turns_for_convergence": int(rec.get("min_turns_for_convergence") or rec["soft_turn_cap"]),
                "soft_turn_cap": rec["soft_turn_cap"],
                "effective_constraints": rec.get("effective_constraints") or _init_effective_constraints(rec["config_obj"]),
                "converged": rec["converged"],
                "convergence_note": rec["convergence_note"],
                "turns": rec["turns"],
                "version": rec["version"],
                "evidence": rec["evidence"],
                "evidence_meta": rec.get("evidence_meta") or {},
                "mentor_texts": rec["mentor_texts"],
                "pending_prompt": rec.get("pending_prompt"),
                "agenda": rec["agenda"],
                "spoken_counts": rec["spoken_counts"],
                "recent_actions": rec["recent_actions"],
                "prior_student_lines": rec["prior_student_lines"],
                "last_advice": rec["last_advice"],
                "butler_trace": rec["butler_trace"],
                "result": rec["result"],
                "emotion_state": rec["emotion_state"].model_dump(),
                "emotion_trajectory": rec.get("emotion_trajectory") or [],
                "created_at": rec["created_at"],
                "updated_at": rec["updated_at"],
                "interviewee": rec["interviewee"].model_dump(),
                "memory_store": rec["memory_mgr"].store.model_dump(),
                "state_graph": rec["state_graph"].model_dump(),
            }
            payload = json.dumps(serializable, ensure_ascii=False)
            with self._connect() as conn:
                conn.execute(
                    """
                    INSERT OR REPLACE INTO live_sessions(
                        session_id, owner_hash, account_id, title, pinned, status, paused,
                        turns_count, max_turns, payload_json, created_at, updated_at
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    (
                        rec["id"],
                        rec["owner_hash"],
                        rec.get("account_id"),
                        rec.get("title") or "",
                        1 if rec.get("pinned") else 0,
                        rec["status"],
                        1 if rec.get("paused") else 0,
                        len(rec["turns"]),
                        int(rec["max_turns"]),
                        payload,
                        float(rec["created_at"]),
                        now,
                    ),
                )
                # Persist EVERY individual confirmed turn into normalized `live_session_turns`
                for turn in rec["turns"]:
                    conn.execute(
                        """
                        INSERT OR REPLACE INTO live_session_turns(
                            session_id, seq, turn_id, role_id, topic, text, action,
                            reply_to_role_id, emotion_json, highlights_json,
                            evidence_ids_json, payload_json, created_at
                        ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                        """,
                        (
                            rec["id"],
                            int(turn["seq"]),
                            str(turn["id"]),
                            str(turn["roleId"]),
                            str(turn["topic"]),
                            str(turn["text"]),
                            str(turn["decision"]["action"]),
                            str(turn.get("replyToRoleId") or ""),
                            json.dumps(turn.get("emotion") or {}, ensure_ascii=False),
                            json.dumps(turn.get("highlights") or [], ensure_ascii=False),
                            json.dumps(turn["decision"].get("evidenceIds") or [], ensure_ascii=False),
                            json.dumps(turn, ensure_ascii=False),
                            now,
                        ),
                    )
            self._mirror_to_cloud_async(
                "session_turn",
                {
                    "sessionId": rec["id"],
                    "status": rec["status"],
                    "version": rec["version"],
                    "turnsCount": len(rec["turns"]),
                    "latestTurn": rec["turns"][-1] if rec["turns"] else None,
                },
            )
        except Exception:
            logger.debug("failed to persist live session", exc_info=True)

    def load_session(self, session_id: str, service: Any) -> dict[str, Any] | None:
        if self.db_path is None:
            return None
        try:
            with self._connect() as conn:
                row = conn.execute(
                    "SELECT payload_json FROM live_sessions WHERE session_id = ?",
                    (session_id,),
                ).fetchone()
            if not row:
                return None
            data = json.loads(row[0])
            config_obj = LiveInterviewConfig.model_validate(data["config_full"])
            butler = getattr(service, "butler_host", None) or ButlerHostAgent()
            eff_constraints = data.get("effective_constraints") or _init_effective_constraints(config_obj)
            world = SharedWorldModel(session_id=data["id"])
            world.profile.major = config_obj.major
            world.profile.grade = data["grade_cn"]
            world.profile.completed_courses = list(data["courses"])
            world.profile.available_weekly_hours = float(eff_constraints.get("weekly_hours") or config_obj.weeklyHours)
            world.profile.key_constraints = list(
                dict.fromkeys(
                    [
                        *(f"无{r}" for r in (eff_constraints.get("excluded_resources") or [])),
                        *(eff_constraints.get("extra_constraints") or config_obj.constraints or []),
                    ]
                )
            )
            world.mentor_ids = [t["id"] for t in data["teachers"]]
            interviewee = HierarchicalIntervieweePersona.model_validate(data["interviewee"])
            mem_store = TraceableMemoryStore.model_validate(data["memory_store"])
            mem_mgr = TraceableMemoryManager(store=mem_store)
            state_graph = InteractionStateGraph.model_validate(data["state_graph"])
            raw_emo = data.get("emotion_state")
            emotion_state = (
                FourDimEmotionState.model_validate(raw_emo) if isinstance(raw_emo, dict) else FourDimEmotionState()
            )
            return {
                "id": data["id"],
                "case_id": data.get("case_id"),
                "title": str(data.get("title") or ""),
                "pinned": bool(data.get("pinned", False)),
                "owner_hash": data["owner_hash"],
                "account_id": data.get("account_id"),
                "status": data["status"],
                "stage": data["stage"],
                "paused": bool(data.get("paused", False)),
                "paused_at": data.get("paused_at"),
                "failure": data["failure"],
                "config": data["config"],
                "config_obj": config_obj,
                "grade_cn": data["grade_cn"],
                "courses": data["courses"],
                "roles": data["roles"],
                "student": data["student"],
                "teachers": data["teachers"],
                "max_turns": int(data["max_turns"]),
                "adaptive_convergence": bool(data["adaptive_convergence"]),
                "min_turns_for_convergence": int(data.get("min_turns_for_convergence") or data["soft_turn_cap"]),
                "soft_turn_cap": int(data["soft_turn_cap"]),
                "effective_constraints": eff_constraints,
                "converged": bool(data["converged"]),
                "convergence_note": str(data.get("convergence_note") or ""),
                "turns": data["turns"],
                "version": int(data["version"]),
                "evidence": data["evidence"],
                "evidence_meta": data.get("evidence_meta") or {},
                "mentor_texts": data["mentor_texts"],
                "pending_prompt": data.get("pending_prompt"),
                "agenda": data["agenda"],
                "world": world,
                "butler": butler,
                "interviewee": interviewee,
                "memory_mgr": mem_mgr,
                "state_graph": state_graph,
                "spoken_counts": data["spoken_counts"],
                "recent_actions": data["recent_actions"],
                "prior_student_lines": data["prior_student_lines"],
                "last_advice": data["last_advice"],
                "butler_trace": data["butler_trace"],
                "result": data["result"],
                "emotion_state": emotion_state,
                "emotion_trajectory": data.get("emotion_trajectory") or [],
                "created_at": float(data.get("created_at") or time.time()),
                "updated_at": float(data.get("updated_at") or time.time()),
            }
        except Exception:
            logger.debug("failed to restore live session %s", session_id, exc_info=True)
            return None

    def list_sessions(self, *, owner_hash: str, account_id: str | None) -> list[dict[str, Any]]:
        if self.db_path is None:
            return []
        try:
            with self._connect() as conn:
                if account_id:
                    rows = conn.execute(
                        """
                        SELECT session_id, title, pinned, status, paused, turns_count, max_turns,
                               payload_json, created_at, updated_at
                        FROM live_sessions
                        WHERE account_id = ? OR owner_hash = ?
                        ORDER BY pinned DESC, updated_at DESC
                        """,
                        (account_id, owner_hash),
                    ).fetchall()
                else:
                    rows = conn.execute(
                        """
                        SELECT session_id, title, pinned, status, paused, turns_count, max_turns,
                               payload_json, created_at, updated_at
                        FROM live_sessions
                        WHERE owner_hash = ?
                        ORDER BY pinned DESC, updated_at DESC
                        """,
                        (owner_hash,),
                    ).fetchall()
            out: list[dict[str, Any]] = []
            for r in rows:
                data = json.loads(r[7])
                out.append(
                    {
                        "id": str(r[0]),
                        "title": str(r[1] or data.get("config", {}).get("goal", "")[:28]),
                        "pinned": bool(r[2]),
                        "status": str(r[3]),
                        "paused": bool(r[4]),
                        "turnsCount": int(r[5]),
                        "maxTurns": int(r[6]),
                        "config": data.get("config"),
                        "roles": data.get("roles"),
                        "createdAt": datetime.fromtimestamp(float(r[8] or r[9]), timezone.utc).isoformat(),
                        "updatedAt": datetime.fromtimestamp(float(r[9]), timezone.utc).isoformat(),
                    }
                )
            return out
        except Exception:
            return []

    def list_session_turns(self, session_id: str) -> list[dict[str, Any]]:
        if self.db_path is None:
            return []
        try:
            with self._connect() as conn:
                rows = conn.execute(
                    "SELECT payload_json, created_at FROM live_session_turns WHERE session_id = ? ORDER BY seq ASC",
                    (session_id,),
                ).fetchall()
            out: list[dict[str, Any]] = []
            for payload_raw, created_ts in rows:
                item = json.loads(payload_raw)
                item["persistedAt"] = datetime.fromtimestamp(float(created_ts), timezone.utc).isoformat()
                out.append(item)
            return out
        except Exception:
            return []

    def delete_session(self, session_id: str) -> bool:
        if self.db_path is None:
            return False
        try:
            with self._connect() as conn:
                conn.execute("DELETE FROM live_session_turns WHERE session_id = ?", (session_id,))
                cur = conn.execute("DELETE FROM live_sessions WHERE session_id = ?", (session_id,))
                return cur.rowcount > 0
        except Exception:
            return False

    def delete_all_sessions(self, *, owner_hash: str, account_id: str | None) -> int:
        if self.db_path is None:
            return 0
        try:
            with self._connect() as conn:
                if account_id:
                    sids = [
                        r[0]
                        for r in conn.execute(
                            "SELECT session_id FROM live_sessions WHERE account_id = ? OR owner_hash = ?",
                            (account_id, owner_hash),
                        ).fetchall()
                    ]
                else:
                    sids = [
                        r[0]
                        for r in conn.execute(
                            "SELECT session_id FROM live_sessions WHERE owner_hash = ?",
                            (owner_hash,),
                        ).fetchall()
                    ]
                for sid in sids:
                    conn.execute("DELETE FROM live_session_turns WHERE session_id = ?", (sid,))
                    conn.execute("DELETE FROM live_sessions WHERE session_id = ?", (sid,))
                return len(sids)
        except Exception:
            return 0


def _build_catalog(service: Any) -> dict[str, Any]:
    student_role = {
        "id": "stu-default",
        "type": "student",
        "name": "本科生（本人）",
        "expertise": "个人已修课程、学习节奏与每周可用时间约束",
        "knowledgeBoundary": "熟悉自身已修课程、可用时间与兴趣偏好，但不掌握各高校未公开具体招生门槛。",
    }
    teacher_roles: list[dict[str, Any]] = []
    seen_expertise: set[str] = set()
    mentors_map = getattr(getattr(service, "personas", None), "mentors", None) or {}
    for role_id, card in mentors_map.items():
        expertise = str(getattr(card, "focus", None) or getattr(card, "title", None) or role_id).strip()
        if expertise in seen_expertise:
            expertise = f"{expertise}（{getattr(card, 'cn_name', role_id)}）"
        seen_expertise.add(expertise)
        kb_list = getattr(card, "knowledge_boundary", None) or []
        kb_text = "；".join(str(x) for x in kb_list) if isinstance(kb_list, list) and kb_list else ""
        boundary = (
            f"聚焦{expertise}方向评估（边界：{kb_text}）。"
            if kb_text
            else f"聚焦{expertise}方向评估，不代做最终决定或编造未公开分数线。"
        )
        teacher_roles.append(
            {
                "id": str(role_id),
                "type": "teacher",
                "name": str(getattr(card, "cn_name", role_id)),
                "expertise": expertise,
                "knowledgeBoundary": boundary,
            }
        )
    if len(teacher_roles) < 2:
        teacher_roles = [
            {
                "id": "AcademicPositioningAgent",
                "type": "teacher",
                "name": "院校与专业定位导师",
                "expertise": "择校定位与梯度评估",
                "knowledgeBoundary": "聚焦院校梯度与招录门槛评估，不编造未公开分数线。",
            },
            {
                "id": "PathwayStrategyAgent",
                "type": "teacher",
                "name": "升学路径导师",
                "expertise": "考研保研与就业路径权衡",
                "knowledgeBoundary": "聚焦时间节奏与双线风控规划，不替代本人决策。",
            },
        ]
    t1, t2 = teacher_roles[0]["id"], teacher_roles[1]["id"]
    t3 = teacher_roles[2]["id"] if len(teacher_roles) >= 3 else t2
    t4 = teacher_roles[3]["id"] if len(teacher_roles) >= 4 else t1
    return {
        "presets": [
            {
                "id": "preset-admissions-positioning",
                "title": "升学目标定位与梯度评估",
                "config": {
                    "major": "计算机科学与技术",
                    "grade": 3,
                    "goal": "每周可用时间有限，对比冲刺985与稳妥211升学路径的可行性",
                    "weeklyHours": 12,
                    "maxTurns": 4,
                    "courses": ["数据结构", "操作系统", "概率论"],
                },
                "roleIds": [student_role["id"], t1, t2],
            },
            {
                "id": "preset-course-selection",
                "title": "课程取舍与先修学分规划",
                "config": {
                    "major": "软件工程",
                    "grade": 2,
                    "goal": "大二下学期高难度专业选修课与保GPA冲突，结合已修课程与每周可用时间如何做课程取舍",
                    "weeklyHours": 10,
                    "maxTurns": 4,
                    "courses": ["数据结构", "C++程序设计", "离散数学"],
                },
                "roleIds": [student_role["id"], t1, t4 if t4 != t1 else t2],
            },
            {
                "id": "preset-research-onboarding",
                "title": "本科生科研入门与进组规划",
                "config": {
                    "major": "人工智能",
                    "grade": 3,
                    "goal": "零科研基础想在一学期内完成文献精读、代码复现并争取进组，结合已修课程与每周时间如何起步",
                    "weeklyHours": 10,
                    "maxTurns": 4,
                    "courses": ["概率论", "线性代数", "机器学习"],
                },
                "roleIds": [student_role["id"], t3 if t3 != t2 else t1, t2],
            },
            {
                "id": "preset-practice-planning",
                "title": "实习实践安排与学业双线平衡",
                "config": {
                    "major": "软件工程",
                    "grade": 3,
                    "goal": "大三上学期在考研备考与暑期工程实习、竞赛实践之间如何分配每周可用时间并控制风险",
                    "weeklyHours": 12,
                    "maxTurns": 4,
                    "courses": ["操作系统", "数据库系统", "计算机网络"],
                },
                "roleIds": [student_role["id"], t2, t3 if t3 != t2 else t1],
            },
        ],
        "roles": [student_role, *teacher_roles],
        "fields": {
            "major": {"required": True, "minLength": 1, "maxLength": 60},
            "grade": {"required": True, "min": 1, "max": 6},
            "goal": {"required": True, "minLength": 2, "maxLength": 300},
            "weeklyHours": {"required": True, "min": 1, "max": 80},
            "maxTurns": {"required": True, "min": 2, "max": 12},
            "courses": {"required": False, "maxLength": 20},
            "background": {"required": False, "maxLength": 400},
            "constraints": {"required": False, "maxLength": 20},
        },
    }


def _mentor_radar_scores(service: Any, role_id: str) -> dict[str, float]:
    mentors_map = getattr(getattr(service, "personas", None), "mentors", None) or {}
    card = mentors_map.get(role_id)
    scores = getattr(card, "radar_scores", None)
    return dict(scores) if isinstance(scores, dict) else {}


def _classify_evidence_meta(ev_item: Any, *, sanitized: dict[str, Any]) -> dict[str, Any]:
    src = str(getattr(ev_item, "source", "") or sanitized.get("label") or "")
    url = _safe_https_url(getattr(ev_item, "source_url", None) or sanitized.get("sourceUrl"))
    text_blob = f"{src} {sanitized.get('locator', '')} {sanitized.get('excerpt', '')}"
    is_policy = bool(_POLICY_DOC_RE.search(text_blob))
    if url and any(dom in url for dom in (".edu.cn", ".gov.cn", "chsi.com.cn")):
        source_category = "official_web"
        authority_level = "official"
    elif is_policy:
        source_category = "policy_doc"
        authority_level = "verified_kb"
    else:
        source_category = "rag_kb"
        authority_level = "verified_kb"
    return {
        "sourceCategory": source_category,
        "authorityLevel": authority_level,
        "isPolicyDoc": is_policy,
    }


def _init_dynamic_live_session(
    service: Any,
    session_id: str,
    config: LiveInterviewConfig,
    roles: list[dict[str, Any]],
    *,
    case_id: str | None = None,
    title: str | None = None,
) -> dict[str, Any]:
    """Initialize a live session with Turn 1 grounded in ButlerHostAgent + RAG-first DomesticMVP."""
    ordered_roles = [copy.deepcopy(r) for r in roles]
    student = next(r for r in ordered_roles if r["type"] == "student")
    teachers = [r for r in ordered_roles if r["type"] == "teacher"]
    ordered_roles = [student, *teachers]
    if config.background and config.background.strip():
        student["expertise"] = config.background.strip()[:120]

    max_turns = int(config.maxTurns)
    grade_cn = {1: "大一", 2: "大二", 3: "大三", 4: "大四", 5: "大五", 6: "研一"}.get(config.grade, f"大{config.grade}")
    courses = [c.strip() for c in (config.courses or []) if c and c.strip()]
    constraints = [c.strip() for c in (config.constraints or []) if c and c.strip()]
    session_title = (title or "").strip() or config.goal.strip()[:36]

    butler = getattr(service, "butler_host", None) or ButlerHostAgent()
    world = SharedWorldModel(session_id=session_id)
    world.profile.major = config.major
    world.profile.grade = grade_cn
    world.profile.completed_courses = list(courses)
    world.profile.available_weekly_hours = float(config.weeklyHours)
    world.profile.key_constraints = list(constraints)
    world.mentor_ids = [t["id"] for t in teachers]

    prompt = (
        f"我是{config.major}{grade_cn}学生，每周可投入{config.weeklyHours:g}小时。"
        + (f"已修课程：{'、'.join(courses)}。" if courses else "")
        + f"核心目标：{config.goal}"
        + (f"；补充背景：{config.background}" if config.background else "")
        + (f"；限制条件：{'、'.join(constraints)}" if constraints else "")
    )
    sec_assessment = butler.security_guard.inspect_input(prompt, actor_id=student["id"])

    mem_mgr = TraceableMemoryManager()
    if sec_assessment.memory_write_allowed:
        mem_mgr.write(
            tier="long_term_fact",
            slot_key="major",
            value=config.major,
            text=f"专业背景：{config.major}",
            owner_id=student["id"],
            subject_id=student["id"],
            source="user_confirmed",
            source_ref="t1",
            turn_index=1,
            salience=0.95,
        )
        mem_mgr.write(
            tier="long_term_fact",
            slot_key="available_weekly_hours",
            value=float(config.weeklyHours),
            text=f"每周可用时间：{config.weeklyHours:g}小时",
            owner_id=student["id"],
            subject_id=student["id"],
            source="user_confirmed",
            source_ref="t1",
            turn_index=1,
            salience=0.92,
        )
        if courses:
            mem_mgr.write(
                tier="long_term_fact",
                slot_key="completed_courses",
                value=courses,
                text=f"已修课程：{'、'.join(courses)}",
                owner_id=student["id"],
                subject_id=student["id"],
                source="user_confirmed",
                source_ref="t1",
                turn_index=1,
                salience=0.90,
            )

    interviewee = HierarchicalIntervieweePersona(
        persona_id=student["id"],
        identity_background=IdentityBackgroundLayer(
            name=student["name"],
            role_type="student",
            major=config.major,
            grade=grade_cn,
            available_weekly_hours=float(config.weeklyHours),
            constraints=constraints,
        ),
        knowledge_experience=KnowledgeExperienceLayer(
            completed_courses=courses,
            experiences=[config.background] if config.background else [],
            knowledge_boundaries=[student["knowledgeBoundary"]],
        ),
        cognitive_attitude=CognitiveAttitudeLayer(
            core_goal=config.goal,
            current_stance=config.goal[:40],
        ),
        expression_behavior=ExpressionBehaviorLayer(),
        instant_state=InstantStateLayer(
            current_topic="明确诉求",
            open_questions=[
                f"每周 {config.weeklyHours:g} 小时中周中碎片与周末整块时间如何分配？",
                f"结合已修课程与当前目标「{config.goal[:24]}」，最小可行验证门槛如何设定？",
            ],
            turn_index=1,
        ),
    )

    state_graph = InteractionStateGraph(session_id=session_id)

    course_note = f"，已修{'、'.join(courses[:4])}" if courses else ""
    constraint_note = f"，主要限制是{'、'.join(constraints[:3])}" if constraints else ""
    open_q_after_t1 = [f"每周 {config.weeklyHours:g} 小时中连续整块时间与碎片时间占比如何？"]
    t1_text = (
        f"我是{config.major}{grade_cn}学生{course_note}，每周约有 {config.weeklyHours:g} 小时可用{constraint_note}，"
        f"想重点讨论：{config.goal}。"
    )
    t1_headline, t1_highlights, t1_spans = _extract_headline_and_highlights(t1_text)
    t1_emotion, emo_state = _evaluate_turn_emotion(prompt, prev_state=None, turn_index=1)
    t1 = {
        "id": "t1",
        "seq": 1,
        "roleId": student["id"],
        "topic": "明确诉求",
        "text": t1_text,
        "headline": t1_headline,
        "highlights": t1_highlights,
        "highlightSpans": t1_spans,
        "replyToRoleId": None,
        "replyToTurnId": None,
        "interactionEdge": None,
        "suggestedGesture": "raising_hand",
        "emotion": t1_emotion,
        "decision": {
            "action": "open",
            "reason": "由学生陈述专业年级、已修课程、每周可用时间预算与核心目标，管家建立访谈基准状态。",
            "evidenceIds": [],
        },
        "progressAfter": {
            "currentTopic": "明确诉求",
            "coveredTopics": ["明确诉求"],
            "openQuestions": open_q_after_t1,
            "remainingTurns": max_turns - 1,
        },
        "stateChanges": [],
    }
    state_graph.ingest_turn(
        turn_index=1,
        topic="明确诉求",
        student_id=student["id"],
        student_message=t1_text,
        open_questions=open_q_after_t1,
    )

    agenda = list(
        dict.fromkeys(
            [
                *(t["expertise"] for t in teachers),
                "约束深化与时间形态匹配",
                "行动收敛与可核验清单",
            ]
        )
    )
    adaptive_enabled, min_turns_for_convergence, soft_turn_cap = _resolve_depth_policy(
        config, teacher_count=len(teachers)
    )
    effective_constraints = _init_effective_constraints(config)
    spoken_counts: dict[str, int] = {student["id"]: 1, **{t["id"]: 0 for t in teachers}}
    now_ts = time.time()

    return {
        "id": session_id,
        "case_id": case_id,
        "title": session_title,
        "pinned": False,
        "status": "running",
        "stage": "turn",
        "paused": False,
        "paused_at": None,
        "failure": None,
        "config": _public_config(config),
        "config_obj": config,
        "grade_cn": grade_cn,
        "courses": courses,
        "roles": ordered_roles,
        "student": student,
        "teachers": teachers,
        "max_turns": max_turns,
        "adaptive_convergence": adaptive_enabled,
        "min_turns_for_convergence": min_turns_for_convergence,
        "soft_turn_cap": soft_turn_cap,
        "effective_constraints": effective_constraints,
        "converged": False,
        "convergence_note": "",
        "turns": [t1],
        "version": 1,
        "evidence": [],
        "evidence_meta": {},
        "mentor_texts": {},
        "pending_prompt": prompt if sec_assessment.allowed else None,
        "agenda": agenda,
        "world": world,
        "butler": butler,
        "interviewee": interviewee,
        "memory_mgr": mem_mgr,
        "state_graph": state_graph,
        "spoken_counts": spoken_counts,
        "recent_actions": ["open"],
        "prior_student_lines": [t1_text],
        "last_advice": "",
        "emotion_state": emo_state,
        "emotion_trajectory": [{"seq": 1, "roleId": student["id"], **t1_emotion}],
        "created_at": now_ts,
        "updated_at": now_ts,
        "butler_trace": {
            "dynamic_scheduling_enabled": True,
            "security_events": [e.model_dump() for e in sec_assessment.events],
            "action_decisions": [],
            "fidelity_reports": [],
            "topology_snapshots": [],
        },
        "result": None,
    }


def _ensure_evidence_item(
    rec: dict[str, Any],
    *,
    ev_id: str,
    label: str,
    locator: str,
    excerpt: str = "",
    source_url: str | None = None,
    status: str = "pending",
    source_category: str = "unverified_check",
    authority_level: str = "pending_verification",
    is_policy_doc: bool = False,
) -> str:
    for existing in rec["evidence"]:
        if existing["id"] == ev_id:
            return ev_id
    safe_url = _safe_https_url(source_url)
    clean_excerpt = (excerpt or "").strip()
    # Hard honesty guard (P1-4): only mark 'available' when verified source + excerpt/URL actually exist!
    can_be_available = (
        status == "available"
        and authority_level in {"official", "verified_kb"}
        and bool(clean_excerpt)
        and (bool(safe_url) or ev_id.split("-", 2)[-1].startswith(("KB_", "CNG_", "RAG_", "FACT_")))
    )
    eff_status = "available" if can_be_available else ("restricted" if status == "restricted" else "pending")
    eff_category = source_category if eff_status == "available" else (
        source_category if eff_status == "restricted" else "unverified_check"
    )
    eff_authority = authority_level if eff_status == "available" else (
        "restricted_kb" if eff_status == "restricted" else "pending_verification"
    )
    eff_is_policy = bool(is_policy_doc) if eff_status == "available" else False

    raw_item: dict[str, Any] = {
        "id": ev_id,
        "status": eff_status,
        "exportStatus": eff_status,
        "label": label[:80],
        "locator": locator[:160],
    }
    if eff_status == "available":
        raw_item["excerpt"] = clean_excerpt[:360]
        if safe_url:
            raw_item["sourceUrl"] = safe_url
    item = _sanitize_evidence_item(raw_item)
    rec["evidence"].append(item)
    rec.setdefault("evidence_meta", {})[ev_id] = {
        "sourceCategory": eff_category,
        "authorityLevel": eff_authority,
        "isPolicyDoc": eff_is_policy,
    }
    return ev_id


def _prepare_mentor_replies(rec: dict[str, Any], service: Any, prompt: str) -> None:
    """Run retrieval and generation only when advancing past the student's opening turn."""
    session_id = rec["id"]
    config = rec["config_obj"]
    world = rec["world"]
    mentor_texts: dict[str, str] = {}
    grounded_ev_items: list[dict[str, Any]] = []
    evidence_meta: dict[str, dict[str, Any]] = {}
    seen_ev: set[str] = set()

    def _collect_ev(ev_item: Any) -> None:
        ev_id_raw = str(getattr(ev_item, "evidence_id", "") or "").strip()
        src = str(getattr(ev_item, "source", "") or "").strip()
        excerpt = str(getattr(ev_item, "mentor_response", "") or "").strip()
        kb_scope = str(getattr(ev_item, "kb_scope", "public_admissions") or "public_admissions")
        full_id = f"{session_id}-{ev_id_raw}" if ev_id_raw else ""
        if not full_id or not excerpt or full_id in seen_ev:
            return
        if not _has_traceable_source(ev_item):
            return
        if not _is_evidence_topically_relevant(ev_item, f"{prompt} {config.goal}", major=config.major):
            return
        seen_ev.add(full_id)
        is_public = kb_scope == "public_admissions" or src == "官方招生政策"
        raw_ev: dict[str, Any] = {
            "id": full_id,
            "status": "available" if is_public else "restricted",
            "exportStatus": "available" if is_public else "restricted",
            "label": src or "官方升学知识库依据",
            "locator": f"来源：{src or ev_id_raw}（{getattr(ev_item, 'admissions_stage', 'general')}）",
        }
        if is_public:
            raw_ev["excerpt"] = excerpt[:360]
            safe_url = _safe_https_url(getattr(ev_item, "source_url", None))
            if safe_url:
                raw_ev["sourceUrl"] = safe_url
        sanitized = _sanitize_evidence_item(raw_ev)
        grounded_ev_items.append(sanitized)
        if sanitized["status"] == "available":
            evidence_meta[full_id] = _classify_evidence_meta(ev_item, sanitized=sanitized)
        else:
            evidence_meta[full_id] = {
                "sourceCategory": "rag_kb",
                "authorityLevel": "restricted_kb",
                "isPolicyDoc": False,
            }

    # 1) RAG-first retrieval from controllable local knowledge base (prioritized over noisy web snippets)
    if callable(getattr(service, "retrieve", None)):
        try:
            rag_hits = service.retrieve(prompt, None) or []
            for ev_item in list(rag_hits)[:4]:
                _collect_ev(ev_item)
        except Exception:
            pass
        if not grounded_ev_items:
            for teacher in rec.get("teachers") or []:
                try:
                    scoped_hits = service.retrieve(prompt, teacher["id"]) or []
                    for ev_item in list(scoped_hits)[:2]:
                        _collect_ev(ev_item)
                except Exception:
                    continue

    try:
        loop_kwargs: dict[str, Any] = {
            "deadline": time.monotonic() + 5.5,
            "max_rounds": 1,
        }
        chosen_provider = config.modelProvider or config.modelId
        if chosen_provider:
            loop_kwargs["model_provider"] = chosen_provider
        res = service.run_roundtable_loop(
            prompt,
            world,
            SharedCausalGraph(),
            f"{session_id}-u1",
            **loop_kwargs,
        )
        for seg in getattr(res, "segments", None) or []:
            spk = str(getattr(seg, "speaker", "") or "")
            txt = str(getattr(seg, "text", "") or "").strip()
            if spk and txt and spk not in mentor_texts:
                mentor_texts[spk] = txt
        for ev_item in (getattr(res, "evidence_used", None) or [])[:6]:
            _collect_ev(ev_item)
    except Exception:
        mentor_texts = {}

    rec["mentor_texts"] = mentor_texts
    rec["evidence"] = grounded_ev_items
    rec["evidence_meta"] = evidence_meta


def _advance_live_turn(
    rec: dict[str, Any],
    service: Any,
    *,
    forced_speaker_id: str | None = None,
    is_followup_response: bool = False,
) -> None:
    """Dynamically schedule and execute the NEXT single turn via ButlerHostAgent across all 1..5 teachers."""
    turns: list[dict[str, Any]] = rec["turns"]
    max_turns: int = int(rec["max_turns"])
    if rec.get("status") == "completed" or rec.get("converged") or len(turns) >= max_turns:
        if rec.get("result") is None:
            _finalize_live_result(rec)
        return

    prompt = rec.pop("pending_prompt", None)
    if prompt:
        _prepare_mentor_replies(rec, service, prompt)

    seq = len(turns) + 1
    remaining = max_turns - seq
    is_last = seq == max_turns
    prev_turn = turns[-1]
    prev_progress = prev_turn["progressAfter"]
    covered: list[str] = list(prev_progress["coveredTopics"])
    open_qs: list[str] = list(prev_progress["openQuestions"])

    butler: ButlerHostAgent = rec["butler"]
    student: dict[str, Any] = rec["student"]
    teachers: list[dict[str, Any]] = rec["teachers"]
    config: LiveInterviewConfig = rec["config_obj"]
    grade_cn: str = rec["grade_cn"]
    courses: list[str] = rec["courses"]
    interviewee: HierarchicalIntervieweePersona = rec["interviewee"]
    mem_mgr: TraceableMemoryManager = rec["memory_mgr"]
    state_graph: InteractionStateGraph = rec["state_graph"]
    spoken_counts: dict[str, int] = rec["spoken_counts"]

    eff_hours = _get_effective_weekly_hours(rec)
    excluded_resources = _get_excluded_resources(rec)
    excl_suffix = f"（在无{'/'.join(excluded_resources)}前提下）" if excluded_resources else ""

    last_role_type = "student" if prev_turn["roleId"] == student["id"] else "mentor"
    belief = InterviewBeliefState(
        turn_index=seq,
        current_topic=str(prev_progress.get("currentTopic") or ""),
        target_topics=list(rec["agenda"]),
        covered_topics=covered,
        open_questions=open_qs,
        remaining_turns=remaining + 1,
        total_turns_budget=max_turns,
        remaining_time_ratio=max(0.1, (remaining + 1) / max(1, max_turns)),
        recent_actions=list(rec["recent_actions"][-4:]),
        last_speaker_role=last_role_type,
        has_simulated_student=True,
    )
    mentor_dicts = [
        {
            "role_id": t["id"],
            "cn_name": t["name"],
            "radar_scores": _mentor_radar_scores(service, t["id"]),
        }
        for t in teachers
    ]
    decision = butler.action_scheduler.decide_next_action(
        belief=belief,
        mentors=mentor_dicts,
        spoken_counts=spoken_counts,
        student_id=student["id"],
        student_name=student["name"],
        round_index=seq,
    )
    topology = butler.topology_optimizer.optimize(
        student_id=student["id"],
        mentors=mentor_dicts,
        topic=decision.target_topic,
        round_index=seq,
    )
    rec["butler_trace"]["action_decisions"].append(decision.model_dump())
    rec["butler_trace"]["topology_snapshots"].append(topology.model_dump())

    unspoken_teachers = [t for t in teachers if spoken_counts.get(t["id"], 0) == 0]
    want_student = (
        forced_speaker_id is None
        and not is_followup_response
        and not is_last
        and decision.chosen_action == "student_followup"
        and last_role_type == "mentor"
        and (remaining >= max(1, len(unspoken_teachers)))
    )

    final_open_qs = [
        f"需结合{config.major}官方最新培养方案/招生简章核实具体门槛，并按每周 {eff_hours:g} 小时{excl_suffix}完成 4 周复盘。"
    ]

    if want_student:
        fu = butler.generate_simulated_interviewee_followup(
            interviewee,
            previous_advice=rec["last_advice"],
            open_questions=open_qs,
            topic=decision.target_topic or str(prev_progress.get("currentTopic") or ""),
            turn_index=seq,
            prior_utterances=rec["prior_student_lines"],
        )
        rec["prior_student_lines"].append(fu.utterance)
        rec["butler_trace"]["fidelity_reports"].append(fu.fidelity.model_dump())
        interviewee.update_dynamic_field(
            "current_topic",
            decision.target_topic or f"追问深化（第{seq}轮）",
            source="user_confirmed",
            evidence_ref=f"t{seq}",
            turn_index=seq,
        )
        topic_lbl = f"画像追问深化（第{seq}轮）"
        if topic_lbl not in covered:
            covered.append(topic_lbl)
        fu_focus = _extract_clean_focus_phrase(fu.utterance, max_len=32)
        next_open = [f"针对学生追问「{fu_focus}」，在每周 {eff_hours:g} 小时下具体执行优先级与量化止损指标是什么？"]
        mem_rec, _ = mem_mgr.write(
            tier="short_term_session",
            slot_key="available_time_pattern",
            value="周中碎片+周末整块双节奏",
            text=f"第{seq}轮学生追问补充时间/课程约束：{fu.utterance[:120]}",
            owner_id=student["id"],
            subject_id=student["id"],
            source="user_confirmed",
            source_ref=f"t{seq}",
            turn_index=seq,
            confidence=0.85,
            salience=0.82,
        )
        fu_headline, fu_highlights, fu_spans = _extract_headline_and_highlights(fu.utterance)
        turn_emo, new_emo_state = _evaluate_turn_emotion(
            fu.utterance,
            prev_state=rec.get("emotion_state"),
            turn_index=seq,
        )
        rec["emotion_state"] = new_emo_state
        rec.setdefault("emotion_trajectory", []).append({"seq": seq, "roleId": student["id"], **turn_emo})
        turn_obj = {
            "id": f"t{seq}",
            "seq": seq,
            "roleId": student["id"],
            "topic": topic_lbl,
            "text": fu.utterance,
            "headline": fu_headline,
            "highlights": fu_highlights,
            "highlightSpans": fu_spans,
            "replyToRoleId": prev_turn["roleId"],
            "replyToTurnId": prev_turn["id"],
            "interactionEdge": {
                "fromRoleId": student["id"],
                "toRoleId": prev_turn["roleId"],
                "relation": "clarifies",
            },
            "suggestedGesture": "raising_hand",
            "emotion": turn_emo,
            "decision": {
                "action": "ask",
                "reason": (
                    f"[管家动态调度 action=student_followup, score={decision.candidates[0].total_score:.2f}, "
                    f"忠实度={fu.fidelity.overall_score:.2f}] {decision.rationale}"
                ),
                "evidenceIds": [],
            },
            "progressAfter": {
                "currentTopic": topic_lbl,
                "coveredTopics": covered,
                "openQuestions": final_open_qs if is_last else next_open,
                "remainingTurns": remaining,
            },
            "stateChanges": [
                {
                    "roleId": student["id"],
                    "field": "追问与时间形态约束",
                    "before": f"每周 {eff_hours:g} 小时",
                    "after": f"每周 {eff_hours:g} 小时{excl_suffix}（已结合上轮建议细化优先级约束）",
                    "basisTurnId": f"t{seq}",
                    "evidenceIds": [],
                    "confidence": mem_rec.confidence,
                }
            ],
        }
        spoken_counts[student["id"]] = spoken_counts.get(student["id"], 0) + 1
        rec["recent_actions"].append("student_followup")
        state_graph.ingest_turn(
            turn_index=seq,
            topic=topic_lbl,
            student_id=student["id"],
            student_message=fu.utterance,
            open_questions=next_open,
        )
    else:
        teacher_by_id = {t["id"]: t for t in teachers}
        if forced_speaker_id and forced_speaker_id in teacher_by_id:
            speaker = teacher_by_id[forced_speaker_id]
        elif unspoken_teachers and (
            remaining < len(unspoken_teachers)
            or decision.chosen_speaker_id not in teacher_by_id
            or spoken_counts.get(decision.chosen_speaker_id, 0) > 0
        ):
            speaker = unspoken_teachers[0]
        elif decision.chosen_speaker_id in teacher_by_id:
            speaker = teacher_by_id[decision.chosen_speaker_id]
        else:
            speaker = min(teachers, key=lambda t: spoken_counts.get(t["id"], 0))

        # P1-4: Prefer real traceable RAG evidence; when none exists, emit an HONEST status='pending' check prompt!
        verified_ev_pool = [e for e in rec["evidence"] if e.get("status") in {"available", "restricted"}]
        ev_id = ""
        if verified_ev_pool:
            idx_ev = (seq - 2) % len(verified_ev_pool)
            ev_id = verified_ev_pool[idx_ev]["id"]
        if not ev_id:
            ev_id = _ensure_evidence_item(
                rec,
                ev_id=f"{rec['id']}-ev-{seq}",
                label=f"{speaker['expertise']} · 待核实官方口径",
                locator=(
                    f"核查提示：当前未检索到可直接定位的官方政策原文，请结合{config.major}·{grade_cn}·每周{eff_hours:g}h"
                    + (f"·无{'/'.join(excluded_resources)}" if excluded_resources else "")
                    + "核对本校/目标院校当届培养方案或招生简章。"
                ),
                status="pending",
                source_category="unverified_check",
                authority_level="pending_verification",
                is_policy_doc=False,
            )

        last_stu_q = rec["prior_student_lines"][-1] if rec["prior_student_lines"] else config.goal
        peer_summary = rec.get("last_advice", "") if prev_turn["roleId"] != student["id"] else ""
        repair_reasons: list[str] = []

        if is_followup_response:
            # P1-1: Never reuse stale pre-followup text; generate with explicit latest-constraint override + validation!
            mentor_reply, repair_reasons = _generate_followup_mentor_reply(
                rec,
                service,
                speaker,
                last_stu_q,
                is_last=is_last,
                peer_summary=peer_summary,
            )
        elif spoken_counts.get(speaker["id"], 0) == 0 and rec["mentor_texts"].get(speaker["id"]):
            # Validate initial generated reply against off-topic / clarification / latest constraint compliance
            mentor_reply, repair_reasons = _validate_and_repair_mentor_reply(
                rec["mentor_texts"][speaker["id"]],
                rec,
                speaker,
                user_query=last_stu_q,
                is_followup=False,
                is_last=is_last,
                peer_summary=peer_summary,
            )
        else:
            mentor_reply = _build_role_grounded_mentor_reply(
                rec,
                speaker,
                user_query=last_stu_q,
                is_followup=bool((rec.get("effective_constraints") or {}).get("latest_override_turn_seq")),
                is_last=is_last,
                peer_summary=peer_summary,
            )

        zod_action = "switch_topic" if decision.chosen_action == "switch_topic" and not is_last else "supplement"
        topic_lbl = (
            "行动收敛"
            if is_last
            else (
                "追问定向回应"
                if is_followup_response
                else (decision.target_topic if zod_action == "switch_topic" and decision.target_topic else speaker["expertise"])
            )
        )
        if topic_lbl not in covered:
            covered.append(topic_lbl)

        # Determine open questions honestly after this mentor turn
        will_all_teachers_have_spoken = all(
            (spoken_counts.get(t["id"], 0) + (1 if t["id"] == speaker["id"] else 0)) >= 1
            for t in teachers
        )
        min_turns_req = int(rec.get("min_turns_for_convergence") or rec.get("soft_turn_cap") or max_turns)
        reply_is_clarification = _is_clarification_question(mentor_reply)
        if reply_is_clarification:
            next_open = [f"{speaker['name']}待核实：{mentor_reply[:90]}"]
        elif is_last or (
            bool(rec.get("adaptive_convergence"))
            and not is_followup_response
            and forced_speaker_id is None
            and will_all_teachers_have_spoken
            and seq >= min_turns_req
        ):
            next_open = list(final_open_qs)
        else:
            next_open = [
                f"在每周 {eff_hours:g} 小时{excl_suffix}与当前已修课程前提下，如何细化第一周可检查成果与第 4 周止损标准？"
            ]

        t_headline, t_highlights, t_spans = _extract_headline_and_highlights(mentor_reply)
        thinking_summary = _build_thinking_summary(
            speaker,
            config,
            courses,
            decision.chosen_action,
            effective_hours=eff_hours,
            excluded_resources=excluded_resources,
        )
        turn_emo, _ = _evaluate_turn_emotion(
            mentor_reply,
            prev_state=rec.get("emotion_state"),
            turn_index=seq,
        )
        relation = (
            "summarizes"
            if is_last
            else ("supports" if prev_turn["roleId"] != student["id"] else "responds_to")
        )
        repair_note = _format_repair_note_cn(repair_reasons)
        other_teacher_names = [t["name"] for t in teachers if t["id"] != speaker["id"]]
        if forced_speaker_id and forced_speaker_id == speaker["id"]:
            excl_clause = f"、无{'/'.join(excluded_resources)}" if excluded_resources else ""
            decision_reason = (
                f"用户定向点名「{speaker['name']}」回应追问，已按最新生效约束（每周 {eff_hours:g} 小时{excl_clause}）"
                f"由其从{speaker['expertise']}视角直接作答{repair_note}。"
            )
        elif speaker["id"] != decision.chosen_speaker_id or any(
            other_name in str(decision.rationale or "") for other_name in other_teacher_names
        ):
            decision_reason = (
                f"管家动态平衡调度「{speaker['name']}」切入补充（视角：{speaker['expertise']}，"
                f"覆盖当前议题「{topic_lbl}」）{repair_note}。"
            )
        else:
            decision_reason = (
                f"管家动态调度「{speaker['name']}」发言（综合评分={decision.candidates[0].total_score:.2f}）："
                f"{decision.rationale}{repair_note}"
            )
        turn_obj = {
            "id": f"t{seq}",
            "seq": seq,
            "roleId": speaker["id"],
            "topic": topic_lbl,
            "text": mentor_reply,
            "headline": t_headline,
            "highlights": t_highlights,
            "highlightSpans": t_spans,
            "thinkingSummary": thinking_summary,
            "replyToRoleId": prev_turn["roleId"],
            "replyToTurnId": prev_turn["id"],
            "interactionEdge": {
                "fromRoleId": speaker["id"],
                "toRoleId": prev_turn["roleId"],
                "relation": relation,
            },
            "suggestedGesture": "speaking",
            "emotion": turn_emo,
            "decision": {
                "action": zod_action,
                "reason": decision_reason,
                "evidenceIds": [ev_id],
            },
            "progressAfter": {
                "currentTopic": topic_lbl,
                "coveredTopics": covered,
                "openQuestions": next_open,
                "remainingTurns": remaining,
            },
            "stateChanges": [],
        }
        spoken_counts[speaker["id"]] = spoken_counts.get(speaker["id"], 0) + 1
        rec["last_advice"] = mentor_reply
        rec["recent_actions"].append(decision.chosen_action)
        mem_mgr.write(
            tier="episodic_event",
            slot_key=f"turn_{seq}_{speaker['id']}",
            value=mentor_reply[:120],
            text=f"{speaker['name']}第{seq}轮建议：{mentor_reply[:200]}",
            owner_id=speaker["id"],
            subject_id=student["id"],
            source="mentor_statement",
            source_ref=ev_id,
            turn_index=seq,
            confidence=0.80,
            salience=0.78,
        )
        ev_is_verified = any(e["id"] == ev_id and e.get("status") == "available" for e in rec["evidence"])
        state_graph.ingest_turn(
            turn_index=seq,
            topic=topic_lbl,
            student_id=student["id"],
            segments=[
                {
                    "speaker": speaker["id"],
                    "speaker_name": speaker["name"],
                    "text": mentor_reply,
                    "evidence_refs": [ev_id],
                    "verdict": "verified" if ev_is_verified else "unverified",
                    "confidence": 0.82 if ev_is_verified else 0.65,
                }
            ],
            open_questions=next_open,
        )

    turns.append(turn_obj)
    rec["version"] = int(rec["version"]) + 1

    # P1-2: Depth-respecting & genuine-consensus-proven convergence gate!
    # Keep `progressAfter.remainingTurns === config.maxTurns - turn.seq` for validateInterview.ts!
    min_turns_req = int(rec.get("min_turns_for_convergence") or rec.get("soft_turn_cap") or max_turns)
    soft_cap = int(rec.get("soft_turn_cap") or max_turns)
    consensus_ready, consensus_blockers = _evaluate_convergence_readiness(rec, decision)
    should_converge = (
        bool(rec.get("adaptive_convergence"))
        and forced_speaker_id is None
        and not is_followup_response
        and turn_obj["roleId"] != student["id"]
        and len(turns) >= min_turns_req
        and len(turns) < max_turns
        and (
            len(turns) >= soft_cap
            or decision.chosen_action in {"converge_finalize", "summarize_close"}
        )
        and consensus_ready
    )
    if should_converge:
        rec["converged"] = True
        rec["convergence_note"] = (
            f"各位导师已完成交叉评估并达成可执行共识（覆盖 {len(covered)} 项关键议题，无未决澄清或分歧，于第 {len(turns)}/{max_turns} 轮收敛结束）。"
        )
        rec["stage"] = "finalize"
        _finalize_live_result(rec)
    elif len(turns) >= max_turns:
        rec["converged"] = False
        if consensus_blockers:
            rec["convergence_note"] = (
                f"已达当前轮次上限（第 {len(turns)}/{max_turns} 轮），已完成 {len(covered)} 项议题初步梳理，"
                f"但仍有 {len(consensus_blockers)} 项待解决项（{consensus_blockers[0]}），尚未完全收敛。"
            )
        else:
            rec["convergence_note"] = (
                f"已按预设轮次完成全部讨论（共 {len(turns)}/{max_turns} 轮，覆盖 {len(covered)} 项关键议题），各位导师已输出分阶段可执行建议。"
            )
        rec["stage"] = "finalize"
        _finalize_live_result(rec)


def _finalize_live_result(rec: dict[str, Any]) -> None:
    """Build final contract-aligned analysis report, highlights, policy documents & verifiability audit."""
    turns: list[dict[str, Any]] = rec["turns"]
    teachers: list[dict[str, Any]] = rec["teachers"]
    config: LiveInterviewConfig = rec["config_obj"]
    courses: list[str] = rec["courses"]
    butler: ButlerHostAgent = rec["butler"]
    ev_meta: dict[str, dict[str, Any]] = rec.setdefault("evidence_meta", {})

    eff = rec.get("effective_constraints") or {}
    eff_hours = _get_effective_weekly_hours(rec)
    excluded_resources = _get_excluded_resources(rec)
    hours_overridden = bool(eff.get("hours_overridden"))
    raw_extra = _get_effective_constraints_list(rec)
    extra_constraints = [
        c for c in raw_extra if not (hours_overridden and _is_stale_weekly_hours_entry(c, eff_hours))
    ]
    override_seq = eff.get("latest_override_turn_seq")

    # P1-3: Extract any mentor clarification questions into openQuestions (NEVER into recommendations!)
    final_oqs = list(turns[-1]["progressAfter"].get("openQuestions") or [])
    teacher_id_set = {t["id"] for t in teachers}
    teacher_name_map = {t["id"]: t["name"] for t in teachers}
    for t in turns:
        if t["roleId"] in teacher_id_set and _is_clarification_question(t.get("text", "")):
            q_entry = f"待核实（{teacher_name_map.get(t['roleId'], t['roleId'])}提问）：{t['text'].strip()[:100]}"
            if q_entry not in final_oqs and not any(t["text"].strip()[:24] in existing for existing in final_oqs):
                final_oqs.append(q_entry)
    # Keep snapshot.progress.openQuestions strictly equal to result.openQuestions (`validateInterview.ts#L60`)!
    turns[-1]["progressAfter"]["openQuestions"] = list(final_oqs)

    # P1-3: Build recommendations strictly from on-topic, actionable, non-clarification mentor turns
    recommendations: list[dict[str, Any]] = []
    for idx, teacher in enumerate(teachers, start=1):
        t_turns = [t for t in turns if t["roleId"] == teacher["id"]]
        if not t_turns:
            continue

        # Partition turns: reject pure clarification questions and off-topic replies!
        valid_turns = [
            t
            for t in t_turns
            if not _is_clarification_question(t.get("text", ""))
            and not _is_off_topic_reply(
                t.get("text", ""),
                goal=f"{config.goal} {eff.get('latest_followup_message', '')}",
                major=config.major,
            )
        ]
        if not valid_turns:
            # All utterances by this mentor were clarification questions or off-topic -> do NOT list junk as recommendation!
            continue

        # Prefer turns compliant with latest effective constraints (and prefer post-followup turns)
        compliant_turns = [
            t
            for t in valid_turns
            if not _violates_effective_constraints(
                t.get("text", ""),
                eff_hours=eff_hours,
                orig_hours=float(config.weeklyHours),
                hours_overridden=hours_overridden,
                excluded_resources=excluded_resources,
            )
        ]
        if compliant_turns:
            chosen_turn = compliant_turns[-1]
            rec_text = _summarize_at_semantic_boundary(chosen_turn["text"].strip(), max_len=320)
        else:
            # Anchor turnId on the latest valid turn by this teacher, and align text with latest confirmed constraints
            chosen_turn = valid_turns[-1]
            if override_seq is not None and int(chosen_turn["seq"]) < int(override_seq):
                rec_text = _summarize_at_semantic_boundary(
                    _build_role_grounded_mentor_reply(
                        rec,
                        teacher,
                        user_query=str(eff.get("latest_followup_message") or config.goal),
                        is_followup=True,
                        is_last=True,
                    ),
                    max_len=320,
                )
            else:
                rec_text = _summarize_at_semantic_boundary(chosen_turn["text"].strip(), max_len=320)

        ev_ids = list(chosen_turn["decision"].get("evidenceIds") or [])
        if not ev_ids and rec["evidence"]:
            ev_ids = [rec["evidence"][0]["id"]]

        # Applicable conditions MUST reflect latest confirmed user constraints (never stale 8h after override to 4h!)
        conds = [
            f"适用于{config.major}{rec['grade_cn']}学生",
            (
                f"按最新确认约束：每周可稳定投入 {eff_hours:g} 小时"
                if hours_overridden
                else f"每周可稳定投入 {eff_hours:g} 小时"
            ),
        ]
        if excluded_resources:
            conds.append(f"资源限制：无{'、'.join(excluded_resources)}（不依赖外部实验室/受限资源）")
        if courses:
            conds.append(f"基于已修课程：{'、'.join(courses[:3])}")
        for extra_c in extra_constraints[:2]:
            if extra_c not in " ".join(conds):
                conds.append(extra_c)

        rec_headline, rec_highlights, rec_spans = _extract_headline_and_highlights(rec_text)
        pending_checks = ["核对目标高校或本校最新官方培养方案/招生简章与时间节点"]
        if any(e["id"] in ev_ids and e.get("status") != "available" for e in rec["evidence"]):
            pending_checks.insert(0, "本条建议暂缺直接定位的官方原文，执行前请以本校/目标院校官网公告复核")

        recommendations.append(
            {
                "id": f"{rec['id']}-rec-{idx}",
                "roleId": teacher["id"],
                "turnId": chosen_turn["id"],
                "headline": rec_headline,
                "highlights": rec_highlights,
                "highlightSpans": rec_spans,
                "text": rec_text,
                "conditions": conds,
                "kind": "role_opinion",
                "evidenceIds": ev_ids,
                "pendingChecks": pending_checks,
            }
        )

    # Ensure complete evidence closure across turns & recommendations
    sanitized_evidence: list[dict[str, Any]] = []
    seen_ev_ids: set[str] = set()
    cited_by_turns: dict[str, list[str]] = {}
    for t in turns:
        ref_ids = [
            *(t.get("decision", {}).get("evidenceIds") or []),
            *(eid for sc in (t.get("stateChanges") or []) for eid in (sc.get("evidenceIds") or [])),
        ]
        for ref in ref_ids:
            cited_by_turns.setdefault(ref, [])
            if t["id"] not in cited_by_turns[ref]:
                cited_by_turns[ref].append(t["id"])

    for ev in rec["evidence"]:
        clean_ev = _sanitize_evidence_item(ev)
        if clean_ev["id"] not in seen_ev_ids:
            seen_ev_ids.add(clean_ev["id"])
            sanitized_evidence.append(clean_ev)
    for ref in cited_by_turns:
        if ref not in seen_ev_ids:
            seen_ev_ids.add(ref)
            sanitized_evidence.append(
                _sanitize_evidence_item(
                    {
                        "id": ref,
                        "status": "pending",
                        "exportStatus": "pending",
                        "label": "待核实引用资料",
                        "locator": f"引用编号：{ref}",
                    }
                )
            )
            ev_meta.setdefault(
                ref,
                {
                    "sourceCategory": "unverified_check",
                    "authorityLevel": "pending_verification",
                    "isPolicyDoc": False,
                },
            )
    rec["evidence"] = sanitized_evidence

    # P1-4: Aggregate authoritative RAG/policy documents honestly (NEVER tag pending check prompts as verified_kb!)
    document_evidence: list[dict[str, Any]] = []
    rag_count = 0
    web_count = 0
    pending_count = 0
    for ev in sanitized_evidence:
        ev_status = ev["status"]
        if ev_status == "available":
            meta = ev_meta.get(ev["id"]) or {
                "sourceCategory": "policy_doc" if _POLICY_DOC_RE.search(str(ev.get("label", ""))) else "rag_kb",
                "authorityLevel": "verified_kb",
                "isPolicyDoc": bool(_POLICY_DOC_RE.search(str(ev.get("label", "")))),
            }
            cat = meta["sourceCategory"]
            if cat == "official_web":
                web_count += 1
            else:
                rag_count += 1
            auth_level = meta["authorityLevel"]
            is_pol = bool(meta.get("isPolicyDoc", False))
        elif ev_status == "restricted":
            cat = "rag_kb"
            auth_level = "restricted_kb"
            is_pol = False
        else:
            pending_count += 1
            cat = "unverified_check"
            auth_level = "pending_verification"
            is_pol = False

        doc_card: dict[str, Any] = {
            "id": ev["id"],
            "title": ev.get("label") or ("待核实参考提示" if ev_status == "pending" else "知识库参考依据"),
            "status": ev_status,
            "sourceCategory": cat,
            "authorityLevel": auth_level,
            "isPolicyDoc": is_pol,
            "locator": ev.get("locator") or "",
            "citedByTurnIds": cited_by_turns.get(ev["id"], []),
        }
        if ev_status == "available":
            if ev.get("excerpt"):
                doc_card["excerpt"] = ev["excerpt"]
            if ev.get("sourceUrl"):
                doc_card["sourceUrl"] = ev["sourceUrl"]
        document_evidence.append(doc_card)

    ev_catalog = {e["id"]: e for e in rec["evidence"]}
    verif = butler.verifiability_evaluator.evaluate(
        advice_items=recommendations,
        evidence_catalog=ev_catalog,
        student_profile={
            "major": config.major,
            "grade": rec["grade_cn"],
            "completed_courses": courses,
            "available_weekly_hours": eff_hours,
        },
        student_goal=str(eff.get("latest_followup_message") or config.goal),
    )
    rec["butler_trace"]["verifiability"] = verif.model_dump()
    rec["butler_trace"]["memory_summary"] = rec["memory_mgr"].store.summary()
    rec["butler_trace"]["state_graph_metrics"] = rec["state_graph"].coordination_metrics()

    summary_headline = (
        recommendations[0]["headline"]
        if recommendations
        else f"已围绕「{_extract_clean_focus_phrase(config.goal, max_len=36)}」整理当前待核实要点"
    )
    summary_highlights = [r["headline"] for r in recommendations if r.get("headline")][:4]
    summary_spans = _extract_highlight_spans(summary_headline)
    rec["result"] = {
        "sessionId": rec["id"],
        "headline": summary_headline,
        "highlights": summary_highlights,
        "highlightSpans": summary_spans,
        "effectiveConstraints": {
            "weeklyHours": eff_hours,
            "excludedResources": excluded_resources,
            "extraConstraints": extra_constraints,
            "hoursOverridden": hours_overridden,
        },
        "reportSummary": {
            "coreThesis": summary_headline,
            "keyActions": summary_highlights,
            "riskAlerts": final_oqs,
            "verifiedEvidenceCount": sum(1 for e in sanitized_evidence if e["status"] == "available"),
            "pendingEvidenceCount": pending_count,
            "ragKnowledgeCount": rag_count,
            "officialWebCount": web_count,
        },
        "documentEvidence": document_evidence,
        "recommendations": recommendations,
        "openQuestions": final_oqs,
        "evidenceIndex": copy.deepcopy(rec["evidence"]),
    }
    rec["status"] = "completed"
    rec["stage"] = "done"
    rec["paused"] = False
    rec["paused_at"] = None
    rec["failure"] = None


def _render_snapshot(rec: dict[str, Any], *, storage_mode: str = "server_sqlite_wal") -> dict[str, Any]:
    turns = rec["turns"]
    status = str(rec.get("status") or "running")
    converged = bool(rec.get("converged"))
    if status != "failed":
        done = status == "completed" or converged or len(turns) >= int(rec["max_turns"])
        status = "completed" if done else status
    else:
        done = False

    if status == "completed":
        stage = "done"
        end_reason: str | None = "topics_resolved" if converged else "turn_limit"
        failure = None
    elif status == "failed":
        failure = copy.deepcopy(rec.get("failure")) or {
            "code": "TURN_GENERATION_FAILED",
            "message": "生成本轮讨论时发生异常，可点击继续重试。",
            "stage": "turn",
            "retryable": True,
        }
        stage = str(failure.get("stage") or "turn")
        end_reason = None
    else:
        stage = str(rec.get("stage") or "turn")
        if stage == "done":
            stage = "turn"
        end_reason = None
        failure = None

    traj = rec.get("emotion_trajectory") or []
    current_emo = traj[-1] if traj else (turns[-1].get("emotion") if turns else None)

    snap: dict[str, Any] = {
        "schemaVersion": "1.0",
        "id": rec["id"],
        "title": rec.get("title") or rec["config"]["goal"][:36],
        "mode": "live",
        "status": status,
        "paused": bool(rec.get("paused", False)) and status == "running",
        "pausedAt": rec.get("paused_at") if (rec.get("paused") and status == "running") else None,
        "storageMode": storage_mode,
        "version": int(rec["version"]),
        "stage": stage,
        "config": copy.deepcopy(rec["config"]),
        "roles": copy.deepcopy(rec["roles"]),
        "progress": copy.deepcopy(turns[-1]["progressAfter"]),
        "turns": copy.deepcopy(turns),
        "emotionSummary": {
            "current": copy.deepcopy(current_emo),
            "trajectory": copy.deepcopy(traj[-12:]),
        },
        "endReason": end_reason,
        "failure": failure,
    }
    if rec.get("convergence_note"):
        snap["convergenceNote"] = rec["convergence_note"]
    return snap


def create_roundtable_live_router(service: Any, *, store: Any = None) -> tuple[APIRouter, Any, Any]:
    router = APIRouter(prefix="/api/v1", tags=["zhiwu-roundtable-live"])
    # New sessions and access tokens must not queue behind an unrelated model inference.
    # When both locks are needed, acquire the existing session lock first.
    index_lock = threading.RLock()
    lock = threading.RLock()
    raw_store_path = getattr(store, "path", None)
    db_path = Path(raw_store_path) if raw_store_path and str(raw_store_path) != ":memory:" else None
    persistence = _LivePersistence(db_path)

    token_hashes: OrderedDict[str, str | None] = OrderedDict()  # token_hash -> account_id | None
    in_memory_accounts: dict[str, dict[str, Any]] = {}
    in_memory_usernames: dict[str, tuple[str, str]] = {}  # username -> (account_id, password_hash)
    sessions: OrderedDict[str, dict[str, Any]] = OrderedDict()
    idempotency_map: OrderedDict[tuple[str, str], tuple[str, str]] = OrderedDict()

    def _require_auth(authorization: str | None) -> tuple[str, str | None]:
        if not authorization or not authorization.lower().startswith("bearer "):
            raise HTTPException(status_code=401, detail="missing_live_token")
        tok = authorization.split(" ", 1)[1].strip()
        if not tok:
            raise HTTPException(status_code=401, detail="missing_live_token")
        tok_hash = _sha256(tok)
        with index_lock:
            if tok_hash in token_hashes:
                acct_id = token_hashes[tok_hash]
                token_hashes.move_to_end(tok_hash)
                return tok_hash, acct_id
            found, acct_id = persistence.get_token_account(tok_hash)
            if found:
                token_hashes[tok_hash] = acct_id
                while len(token_hashes) > 2048:
                    token_hashes.popitem(last=False)
                return tok_hash, acct_id
        raise HTTPException(status_code=401, detail="invalid_live_token")

    def _owns_record(rec: dict[str, Any], owner_hash: str, account_id: str | None) -> bool:
        if secrets.compare_digest(str(rec.get("owner_hash", "")), owner_hash):
            return True
        if account_id and rec.get("account_id") and secrets.compare_digest(str(rec["account_id"]), account_id):
            return True
        return False

    def _get_owned_session(session_id: str, owner_hash: str, account_id: str | None) -> dict[str, Any] | None:
        with index_lock:
            rec = sessions.get(session_id)
            if rec is None:
                rec = persistence.load_session(session_id, service)
                if rec is not None:
                    sessions[session_id] = rec
                    while len(sessions) > 512:
                        sessions.popitem(last=False)
        if rec is None or not _owns_record(rec, owner_hash, account_id):
            return None
        return rec

    def _ensure_profile_for_subject(owner_hash: str, account_id: str | None) -> dict[str, Any]:
        eff_id = account_id or f"guest-{owner_hash[:12]}"
        acct = in_memory_accounts.get(eff_id) or persistence.get_account(eff_id)
        if acct is None:
            acct = persistence.create_account(
                account_id=eff_id,
                username=None,
                password_hash=None,
                display_name="圆桌访客",
                plan_tier="free",
            )
            in_memory_accounts[eff_id] = acct
        return copy.deepcopy(acct)

    def _safe_step(
        rec: dict[str, Any],
        *,
        forced_speaker_id: str | None = None,
        is_followup_response: bool = False,
    ) -> None:
        """Advance one Butler turn or finalize, converting unexpected failures into retryable failed state."""
        try:
            if rec.get("stage") == "finalize" and rec.get("result") is None:
                _finalize_live_result(rec)
                rec["version"] = int(rec["version"]) + 1
            else:
                _advance_live_turn(
                    rec,
                    service,
                    forced_speaker_id=forced_speaker_id,
                    is_followup_response=is_followup_response,
                )
        except Exception as exc:
            logger.exception("live session %s turn execution failed", rec.get("id"))
            fail_stage = "finalize" if rec.get("stage") == "finalize" else "turn"
            rec["status"] = "failed"
            rec["stage"] = fail_stage
            rec["paused"] = False
            rec["paused_at"] = None
            rec["failure"] = {
                "code": "TURN_GENERATION_FAILED",
                "message": f"本轮管家推演发生异常（{type(exc).__name__}），请点击继续重试。",
                "stage": fail_stage,
                "retryable": True,
            }
            rec["version"] = int(rec["version"]) + 1
        persistence.save_session(rec)

    @router.get("/catalog")
    def get_live_catalog():
        return _build_catalog(service)

    @router.post("/access-sessions", status_code=201)
    def create_access_session():
        tok = f"rt-live-{secrets.token_urlsafe(24)}"
        tok_hash = _sha256(tok)
        with index_lock:
            token_hashes[tok_hash] = None
            while len(token_hashes) > 2048:
                token_hashes.popitem(last=False)
        persistence.save_token(tok_hash, account_id=None)
        return {"accessToken": tok}

    # ------------------------------------------------------------------
    # "我的" Account, Privacy/Security Settings & Commercial Plan Hooks
    # ------------------------------------------------------------------
    @router.post("/auth/register", status_code=201)
    def register_account(
        req: AuthRegisterRequest,
        authorization: str | None = Header(default=None),
    ):
        with lock, index_lock:
            uname = req.username.lower()
            if uname in in_memory_usernames or persistence.get_account_by_username(uname) is not None:
                return _error_response(409, "该用户名已被注册，请更换后重试。", code="USERNAME_EXISTS")
            acct_id = f"acc-{uuid.uuid4().hex[:12]}"
            pw_hash = _hash_password(req.password)
            acct = persistence.create_account(
                account_id=acct_id,
                username=uname,
                password_hash=pw_hash,
                display_name=(req.displayName or req.username)[:40],
                plan_tier="free",
            )
            in_memory_accounts[acct_id] = acct
            in_memory_usernames[uname] = (acct_id, pw_hash)

            # Optional seamless migration of existing guest Bearer token sessions
            if authorization and authorization.lower().startswith("bearer "):
                try:
                    guest_hash, _ = _require_auth(authorization)
                    persistence.bind_guest_sessions_to_account(guest_hash, acct_id)
                    token_hashes[guest_hash] = acct_id
                    for s in sessions.values():
                        if secrets.compare_digest(str(s.get("owner_hash", "")), guest_hash) and not s.get("account_id"):
                            s["account_id"] = acct_id
                            persistence.save_session(s)
                except HTTPException:
                    pass

            tok = f"rt-live-{secrets.token_urlsafe(24)}"
            tok_hash = _sha256(tok)
            token_hashes[tok_hash] = acct_id
            persistence.save_token(tok_hash, account_id=acct_id)
            return {"accessToken": tok, "account": acct, "storageMode": persistence.storage_mode}

    @router.post("/auth/login")
    def login_account(req: AuthLoginRequest):
        with lock, index_lock:
            uname = req.username.lower()
            acct: dict[str, Any] | None = None
            stored_hash = ""
            if uname in in_memory_usernames:
                aid, stored_hash = in_memory_usernames[uname]
                acct = in_memory_accounts.get(aid) or persistence.get_account(aid)
            else:
                found = persistence.get_account_by_username(uname)
                if found:
                    acct, stored_hash = found
                    in_memory_accounts[acct["accountId"]] = acct
                    in_memory_usernames[uname] = (acct["accountId"], stored_hash)
            if acct is None or not _verify_password(req.password, stored_hash):
                return _error_response(401, "用户名或密码不正确。", code="INVALID_CREDENTIALS")
            tok = f"rt-live-{secrets.token_urlsafe(24)}"
            tok_hash = _sha256(tok)
            token_hashes[tok_hash] = acct["accountId"]
            persistence.save_token(tok_hash, account_id=acct["accountId"])
            return {"accessToken": tok, "account": copy.deepcopy(acct), "storageMode": persistence.storage_mode}

    @router.get("/me")
    def get_my_profile(authorization: str | None = Header(default=None)):
        try:
            owner_hash, account_id = _require_auth(authorization)
        except HTTPException:
            return _error_response(401, "本机访谈凭据已失效，请重新开始。", code="UNAUTHORIZED")
        with lock, index_lock:
            acct = _ensure_profile_for_subject(owner_hash, account_id)
            cloud_list = persistence.list_sessions(owner_hash=owner_hash, account_id=account_id)
            if not cloud_list:
                cloud_list = [s for s in sessions.values() if _owns_record(s, owner_hash, account_id)]
            return {
                "account": acct,
                "cloudRecordCount": len(cloud_list),
                "storageMode": persistence.storage_mode,
            }

    @router.patch("/me")
    def update_my_profile(
        req: UpdateMeRequest,
        authorization: str | None = Header(default=None),
    ):
        try:
            owner_hash, account_id = _require_auth(authorization)
        except HTTPException:
            return _error_response(401, "本机访谈凭据已失效，请重新开始。", code="UNAUTHORIZED")
        with lock:
            acct = _ensure_profile_for_subject(owner_hash, account_id)
            patch = req.model_dump(exclude_none=True)
            updated = persistence.update_account(acct["accountId"], patch)
            if updated is None:
                if "displayName" in patch:
                    acct["displayName"] = patch["displayName"]
                if "avatarUrl" in patch:
                    acct["avatarUrl"] = patch["avatarUrl"]
                if "privacySettings" in patch:
                    acct["privacySettings"].update(patch["privacySettings"])
                if "securitySettings" in patch:
                    acct["securitySettings"].update(patch["securitySettings"])
                updated = acct
            in_memory_accounts[updated["accountId"]] = updated
            return {"account": copy.deepcopy(updated), "storageMode": persistence.storage_mode}

    # ------------------------------------------------------------------
    # Cloud Per-Turn Record Listing, Management & Privacy Wipe
    # ------------------------------------------------------------------
    @router.get("/sessions")
    def list_live_sessions(authorization: str | None = Header(default=None)):
        """List all cloud-persisted roundtable sessions owned by the current user/token."""
        try:
            owner_hash, account_id = _require_auth(authorization)
        except HTTPException:
            return _error_response(401, "本机访谈凭据已失效，请重新开始。", code="UNAUTHORIZED")
        with lock, index_lock:
            rows = persistence.list_sessions(owner_hash=owner_hash, account_id=account_id)
            if not rows and db_path is None:
                mem_rows = [s for s in sessions.values() if _owns_record(s, owner_hash, account_id)]
                mem_rows.sort(key=lambda s: (1 if s.get("pinned") else 0, float(s.get("updated_at") or 0)), reverse=True)
                rows = [
                    {
                        "id": s["id"],
                        "title": s.get("title") or s["config"]["goal"][:36],
                        "pinned": bool(s.get("pinned", False)),
                        "status": s["status"],
                        "paused": bool(s.get("paused", False)),
                        "turnsCount": len(s["turns"]),
                        "maxTurns": int(s["max_turns"]),
                        "config": copy.deepcopy(s["config"]),
                        "roles": copy.deepcopy(s["roles"]),
                        "createdAt": datetime.fromtimestamp(float(s.get("created_at") or time.time()), timezone.utc).isoformat(),
                        "updatedAt": datetime.fromtimestamp(float(s.get("updated_at") or time.time()), timezone.utc).isoformat(),
                    }
                    for s in mem_rows
                ]
            return {
                "storageMode": persistence.storage_mode,
                "total": len(rows),
                "sessions": rows,
            }

    @router.delete("/sessions")
    def delete_all_live_sessions(authorization: str | None = Header(default=None)):
        """Privacy one-click wipe of all cloud-persisted sessions owned by current user/token."""
        try:
            owner_hash, account_id = _require_auth(authorization)
        except HTTPException:
            return _error_response(401, "本机访谈凭据已失效，请重新开始。", code="UNAUTHORIZED")
        with lock, index_lock:
            deleted_db = persistence.delete_all_sessions(owner_hash=owner_hash, account_id=account_id)
            mem_ids = [sid for sid, rec in sessions.items() if _owns_record(rec, owner_hash, account_id)]
            for sid in mem_ids:
                sessions.pop(sid, None)
            deleted = max(deleted_db, len(mem_ids))
            return {"deleted": deleted, "storageMode": persistence.storage_mode}

    @router.post("/sessions", status_code=202)
    def create_live_session(
        req: CreateLiveSessionRequest,
        request: Request,
        authorization: str | None = Header(default=None),
    ):
        try:
            owner_hash, account_id = _require_auth(authorization)
        except HTTPException:
            return _error_response(401, "本机访谈凭据已失效，请重新开始。", code="UNAUTHORIZED")

        idem_key = (request.headers.get("Idempotency-Key") or "").strip()
        req_fingerprint = _sha256(
            json.dumps(req.model_dump(exclude_none=True), ensure_ascii=False, sort_keys=True)
        )
        if idem_key:
            with index_lock:
                cached = idempotency_map.get((owner_hash, idem_key))
                if cached is None:
                    cached = persistence.get_idempotency(owner_hash, idem_key)
                    if cached is not None:
                        idempotency_map[(owner_hash, idem_key)] = cached
            if cached is not None:
                prev_hash, prev_sid = cached
                if prev_hash != req_fingerprint:
                    return _error_response(
                        409,
                        "同一幂等键不能用于不同的访谈配置。",
                        code="IDEMPOTENCY_CONFLICT",
                    )
                with lock:
                    existing = _get_owned_session(prev_sid, owner_hash, account_id)
                    if existing is not None:
                        return JSONResponse(
                            _render_snapshot(existing, storage_mode=persistence.storage_mode),
                            status_code=200,
                            headers={"Idempotency-Replayed": "true"},
                        )

        catalog = _build_catalog(service)
        role_by_id = {r["id"]: r for r in catalog["roles"]}
        if len(set(req.roleIds)) != len(req.roleIds):
            return _error_response(
                422,
                "同一角色不能重复加入圆桌。",
                code="VALIDATION_ERROR",
                field_errors={"roleIds": "同一角色不能重复加入圆桌。"},
            )
        resolved = [role_by_id[rid] for rid in req.roleIds if rid in role_by_id]
        if len(resolved) != len(req.roleIds):
            return _error_response(
                422,
                "角色选择包含未知角色，请刷新场景目录后重试。",
                code="VALIDATION_ERROR",
                field_errors={"roleIds": "包含未知角色编号。"},
            )
        students = [r for r in resolved if r["type"] == "student"]
        teachers = [r for r in resolved if r["type"] == "teacher"]
        if len(students) != 1 or not (1 <= len(teachers) <= 5):
            return _error_response(
                422,
                "场次需要一位学生和一至五位不同的教师。",
                code="VALIDATION_ERROR",
                field_errors={"roleIds": "场次需要一位学生和一至五位不同的教师。"},
            )

        session_id = f"rt-{uuid.uuid4().hex[:12]}"
        rec = _init_dynamic_live_session(
            service,
            session_id,
            req.config,
            [students[0], *teachers],
            case_id=req.caseId,
            title=req.title,
        )
        rec["owner_hash"] = owner_hash
        rec["account_id"] = account_id
        with index_lock:
            sessions[session_id] = rec
            while len(sessions) > 512:
                sessions.popitem(last=False)
            if idem_key:
                idempotency_map[(owner_hash, idem_key)] = (req_fingerprint, session_id)
                while len(idempotency_map) > 1024:
                    idempotency_map.popitem(last=False)
        persistence.save_session(rec)
        if idem_key:
            persistence.save_idempotency(owner_hash, idem_key, req_fingerprint, session_id)
        return JSONResponse(
            _render_snapshot(rec, storage_mode=persistence.storage_mode),
            status_code=202,
            headers={"Idempotency-Replayed": "false"},
        )

    def get_live_session_payload(session_id: str, authorization: str | None, *, advance: bool = True):
        try:
            owner_hash, account_id = _require_auth(authorization)
        except HTTPException:
            return _error_response(401, "本机访谈凭据已失效，请重新开始。", code="UNAUTHORIZED")
        with lock:
            rec = _get_owned_session(session_id, owner_hash, account_id)
            if rec is None:
                return _error_response(404, "当前访谈或资料无法访问。", code="NOT_FOUND")
            # CRITICAL: When paused for human intervention, NEVER advance turns automatically!
            if (
                advance
                and not rec.get("paused")
                and rec.get("status") in {"queued", "running"}
                and not rec.get("converged")
                and len(rec["turns"]) < int(rec["max_turns"])
            ):
                rec["status"] = "running"
                _safe_step(rec)
            return _render_snapshot(rec, storage_mode=persistence.storage_mode)

    @router.get("/sessions/{session_id}")
    def get_live_session(session_id: str, authorization: str | None = Header(default=None)):
        return get_live_session_payload(session_id, authorization)

    @router.get("/sessions/{session_id}/turns")
    def get_live_session_turns(session_id: str, authorization: str | None = Header(default=None)):
        """Return normalized per-turn persisted cloud records for this session."""
        try:
            owner_hash, account_id = _require_auth(authorization)
        except HTTPException:
            return _error_response(401, "本机访谈凭据已失效，请重新开始。", code="UNAUTHORIZED")
        with lock:
            rec = _get_owned_session(session_id, owner_hash, account_id)
            if rec is None:
                return _error_response(404, "当前访谈或资料无法访问。", code="NOT_FOUND")
            persisted = persistence.list_session_turns(session_id)
            turns_out = persisted if persisted else copy.deepcopy(rec["turns"])
            return {
                "sessionId": session_id,
                "storageMode": persistence.storage_mode,
                "totalTurns": len(turns_out),
                "turns": turns_out,
            }

    @router.patch("/sessions/{session_id}")
    def update_live_session(
        session_id: str,
        req: UpdateLiveSessionRequest,
        authorization: str | None = Header(default=None),
    ):
        """Rename or pin a cloud-persisted roundtable session."""
        try:
            owner_hash, account_id = _require_auth(authorization)
        except HTTPException:
            return _error_response(401, "本机访谈凭据已失效，请重新开始。", code="UNAUTHORIZED")
        with lock:
            rec = _get_owned_session(session_id, owner_hash, account_id)
            if rec is None:
                return _error_response(404, "当前访谈或资料无法访问。", code="NOT_FOUND")
            if req.title is not None:
                rec["title"] = req.title
            if req.pinned is not None:
                rec["pinned"] = bool(req.pinned)
            persistence.save_session(rec)
            return {
                "id": session_id,
                "title": rec["title"],
                "pinned": bool(rec.get("pinned", False)),
                "updatedAt": datetime.fromtimestamp(float(rec["updated_at"]), timezone.utc).isoformat(),
            }

    @router.delete("/sessions/{session_id}")
    def delete_live_session(session_id: str, authorization: str | None = Header(default=None)):
        """Delete a single cloud-persisted roundtable session and all its turn rows."""
        try:
            owner_hash, account_id = _require_auth(authorization)
        except HTTPException:
            return _error_response(401, "本机访谈凭据已失效，请重新开始。", code="UNAUTHORIZED")
        with lock, index_lock:
            rec = _get_owned_session(session_id, owner_hash, account_id)
            if rec is None:
                return _error_response(404, "当前访谈或资料无法访问。", code="NOT_FOUND")
            sessions.pop(session_id, None)
            persistence.delete_session(session_id)
            return {"deleted": True, "sessionId": session_id}

    @router.post("/sessions/{session_id}/pause")
    def pause_live_session(
        session_id: str,
        req: PauseLiveSessionRequest | None = None,
        authorization: str | None = Header(default=None),
    ):
        """Freeze live turn advancement so the user can calmly input a follow-up without topic drift."""
        try:
            owner_hash, account_id = _require_auth(authorization)
        except HTTPException:
            return _error_response(401, "本机访谈凭据已失效，请重新开始。", code="UNAUTHORIZED")
        with lock:
            rec = _get_owned_session(session_id, owner_hash, account_id)
            if rec is None:
                return _error_response(404, "当前访谈或资料无法访问。", code="NOT_FOUND")
            if req and req.expectedVersion is not None and int(rec["version"]) != int(req.expectedVersion):
                return _error_response(409, "场次版本已更新，请同步最新快照。", code="VERSION_CONFLICT")
            if rec.get("status") == "completed":
                return _error_response(409, "当前访谈已完成，可直接发起追问。", code="SESSION_COMPLETED")
            if not rec.get("paused"):
                rec["paused"] = True
                rec["paused_at"] = datetime.now(timezone.utc).isoformat()
                rec["version"] = int(rec["version"]) + 1
                persistence.save_session(rec)
            return _render_snapshot(rec, storage_mode=persistence.storage_mode)

    @router.post("/sessions/{session_id}/resume", status_code=202)
    def resume_live_session(
        session_id: str,
        req: ResumeLiveSessionRequest,
        authorization: str | None = Header(default=None),
    ):
        try:
            owner_hash, account_id = _require_auth(authorization)
        except HTTPException:
            return _error_response(401, "本机访谈凭据已失效，请重新开始。", code="UNAUTHORIZED")
        with lock:
            rec = _get_owned_session(session_id, owner_hash, account_id)
            if rec is None:
                return _error_response(404, "当前访谈或资料无法访问。", code="NOT_FOUND")
            if int(rec["version"]) != int(req.expectedVersion):
                return _error_response(409, "场次版本已更新，请同步最新快照。", code="VERSION_CONFLICT")
            status = rec.get("status")
            if status == "completed":
                return _error_response(409, "当前访谈已完成，无需恢复。", code="SESSION_COMPLETED")
            if status == "failed":
                failure = rec.get("failure") or {}
                if not failure.get("retryable", False):
                    return _error_response(409, "当前失败状态不可重试，请重新发起访谈。", code="NOT_RETRYABLE")
                rec["status"] = "running"
                rec["failure"] = None
            rec["paused"] = False
            rec["paused_at"] = None
            _safe_step(rec)
            return JSONResponse(_render_snapshot(rec, storage_mode=persistence.storage_mode), status_code=202)

    @router.post("/sessions/{session_id}/followup")
    def followup_live_session(
        session_id: str,
        req: FollowupLiveSessionRequest,
        authorization: str | None = Header(default=None),
    ):
        """Inject a mid-session human intervention (while paused/running/completed) and optionally target `nextRoleId`."""
        try:
            owner_hash, account_id = _require_auth(authorization)
        except HTTPException:
            return _error_response(401, "本机访谈凭据已失效，请重新开始。", code="UNAUTHORIZED")
        with lock:
            rec = _get_owned_session(session_id, owner_hash, account_id)
            if rec is None:
                return _error_response(404, "当前访谈或资料无法访问。", code="NOT_FOUND")
            if req.expectedVersion is not None and int(rec["version"]) != int(req.expectedVersion):
                return _error_response(409, "场次版本已更新，请同步最新快照。", code="VERSION_CONFLICT")
            teacher_ids = {t["id"] for t in rec["teachers"]}
            requested_role_id = req.nextRoleId or req.targetRoleId
            if requested_role_id and requested_role_id not in teacher_ids:
                err_field = "nextRoleId" if req.nextRoleId else "targetRoleId"
                return _error_response(
                    422,
                    "指定的下一位发言老师不在本场圆桌角色中。",
                    code="VALIDATION_ERROR",
                    field_errors={err_field: "指定的下一位发言老师不在本场圆桌角色中。"},
                )

            msg = req.message.strip()
            if not msg:
                return _error_response(
                    422,
                    "追问内容不能为空。",
                    code="VALIDATION_ERROR",
                    field_errors={"message": "追问内容不能为空。"},
                )

            sec = rec["butler"].security_guard.inspect_input(msg, actor_id=rec["student"]["id"])
            if not sec.allowed:
                rec["butler_trace"].setdefault("security_events", []).extend(
                    e.model_dump() for e in sec.events
                )
                return _error_response(
                    422,
                    sec.refusal_message or "输入触发安全边界，请调整提问内容。",
                    code="SECURITY_BLOCKED",
                )

            # Unpause & maintain `config.maxTurns` / `remainingTurns` invariant cleanly
            # Note: NEVER mutate `rec["config"]["weeklyHours"]` or historical constraints so frontend `keepsConfirmedState` stays valid!
            rec["converged"] = False
            rec["convergence_note"] = ""
            rec["status"] = "running"
            rec["stage"] = "turn"
            rec["paused"] = False
            rec["paused_at"] = None
            rec["failure"] = None
            rec["result"] = None
            if len(rec["turns"]) + 2 > int(rec["max_turns"]):
                new_max = len(rec["turns"]) + 2
                rec["max_turns"] = new_max
                rec["config"]["maxTurns"] = new_max
                for existing_turn in rec["turns"]:
                    existing_turn["progressAfter"]["remainingTurns"] = new_max - int(existing_turn["seq"])

            turns: list[dict[str, Any]] = rec["turns"]
            seq = len(turns) + 1
            student = rec["student"]
            prev_turn = turns[-1]
            prev_progress = prev_turn["progressAfter"]
            covered = list(prev_progress["coveredTopics"])
            topic_lbl = f"人工介入追问（第{seq}轮）"
            if topic_lbl not in covered:
                covered.append(topic_lbl)

            # P1-1: Extract & persist latest confirmed constraints overriding pre-meeting defaults in effective state!
            prev_eff_hours = _get_effective_weekly_hours(rec)
            constraint_delta = _merge_effective_constraints(rec, msg, turn_seq=seq)
            new_eff_hours = _get_effective_weekly_hours(rec)
            new_excluded = _get_excluded_resources(rec)

            fu_headline, fu_highlights, fu_spans = _extract_headline_and_highlights(msg)
            fu_emo, new_emo_state = _evaluate_turn_emotion(
                msg,
                prev_state=rec.get("emotion_state"),
                turn_index=seq,
            )
            rec["emotion_state"] = new_emo_state
            rec.setdefault("emotion_trajectory", []).append({"seq": seq, "roleId": student["id"], **fu_emo})
            fu_focus = _extract_clean_focus_phrase(msg, max_len=36)
            next_open = [f"针对实时追问「{fu_focus}」，在最新约束下的具体可执行任务与可检查成果是什么？"]
            rec["prior_student_lines"].append(msg)
            rec["spoken_counts"][student["id"]] = rec["spoken_counts"].get(student["id"], 0) + 1
            rec["recent_actions"].append("user_followup")
            if sec.memory_write_allowed:
                rec["memory_mgr"].write(
                    tier="short_term_session",
                    slot_key=f"user_followup_{seq}",
                    value=msg[:120],
                    text=f"第{seq}轮用户人工介入纠正/追问：{msg[:200]}",
                    owner_id=student["id"],
                    subject_id=student["id"],
                    source="user_confirmed",
                    source_ref=f"t{seq}",
                    turn_index=seq,
                    confidence=0.95,
                    salience=0.92,
                )
                if constraint_delta:
                    rec["memory_mgr"].write(
                        tier="long_term_fact",
                        slot_key="available_weekly_hours",
                        value=new_eff_hours,
                        text=f"第{seq}轮用户确认最新约束：{constraint_delta}",
                        owner_id=student["id"],
                        subject_id=student["id"],
                        source="user_confirmed",
                        source_ref=f"t{seq}",
                        turn_index=seq,
                        confidence=0.98,
                        salience=0.98,
                    )
                rec["interviewee"].update_dynamic_field(
                    "current_topic",
                    topic_lbl,
                    source="user_confirmed",
                    evidence_ref=f"t{seq}",
                    turn_index=seq,
                )
            rec["state_graph"].ingest_turn(
                turn_index=seq,
                topic=topic_lbl,
                student_id=student["id"],
                student_message=msg,
                open_questions=next_open,
            )
            state_changes = [
                {
                    "roleId": student["id"],
                    "field": "人工介入纠正与诉求更新",
                    "before": prev_turn["topic"],
                    "after": msg[:80],
                    "basisTurnId": f"t{seq}",
                    "evidenceIds": [],
                    "confidence": 0.95,
                }
            ]
            if constraint_delta:
                state_changes.append(
                    {
                        "roleId": student["id"],
                        "field": "最新生效约束覆盖",
                        "before": f"每周 {prev_eff_hours:g} 小时",
                        "after": (
                            f"每周 {new_eff_hours:g} 小时"
                            + (f"；排除资源：{'、'.join(new_excluded)}" if new_excluded else "")
                        ),
                        "basisTurnId": f"t{seq}",
                        "evidenceIds": [],
                        "confidence": 0.98,
                    }
                )
            turns.append(
                {
                    "id": f"t{seq}",
                    "seq": seq,
                    "roleId": student["id"],
                    "topic": topic_lbl,
                    "text": msg,
                    "headline": fu_headline,
                    "highlights": fu_highlights,
                    "highlightSpans": fu_spans,
                    "replyToRoleId": prev_turn["roleId"],
                    "replyToTurnId": prev_turn["id"],
                    "interactionEdge": {
                        "fromRoleId": student["id"],
                        "toRoleId": prev_turn["roleId"],
                        "relation": "clarifies",
                    },
                    "suggestedGesture": "raising_hand",
                    "emotion": fu_emo,
                    "decision": {
                        "action": "ask",
                        "reason": (
                            f"用户在讨论中途介入追问并指定 {requested_role_id} 回应"
                            + (f"（最新约束已覆盖生效：{constraint_delta}）" if constraint_delta else "。")
                            if requested_role_id
                            else "用户在讨论中途人工介入补充真实情况，管家已即时同步最新生效约束并重排议程。"
                        ),
                        "evidenceIds": [],
                    },
                    "progressAfter": {
                        "currentTopic": topic_lbl,
                        "coveredTopics": covered,
                        "openQuestions": next_open,
                        "remainingTurns": int(rec["max_turns"]) - seq,
                    },
                    "stateChanges": state_changes,
                }
            )
            rec["version"] = int(rec["version"]) + 1
            _safe_step(rec, forced_speaker_id=requested_role_id, is_followup_response=True)
            return _render_snapshot(rec, storage_mode=persistence.storage_mode)

    @router.post("/recommendations/teachers")
    def recommend_teachers(req: RecommendationRequest):
        """P2-1: Rank Butler backend mentor personas with clearly differentiated, signal-grounded reasons."""
        catalog = _build_catalog(service)
        teachers = [r for r in catalog["roles"] if r.get("type") == "teacher"]
        grade_str = (
            {1: "大一", 2: "大二", 3: "大三", 4: "大四", 5: "大五", 6: "研一"}.get(req.grade, f"大{req.grade}")
            if isinstance(req.grade, int)
            else str(req.grade or "当前阶段")
        )
        major_str = (req.major or "本专业").strip()
        free_text_blob = " ".join(p for p in (req.goal, req.background, *req.constraints) if p).strip()
        query_blob = " ".join(
            [major_str, grade_str, free_text_blob, *req.courses]
        ).lower()
        from .mvp_personas import detect_topic

        detected_topic = detect_topic(query_blob)

        # Distinct per-mentor capability profiles so each mentor's recommendation reason is unmistakable!
        mentor_profiles: dict[str, dict[str, Any]] = {
            "AcademicPositioningAgent": {
                "unique_role": "门槛定位与院校口径核查",
                "unique_value": "帮你先校准院校梯度、保研/考研硬门槛与先修学分底线，避免方向跑偏",
                "cues": (
                    (r"择校|选校|定位|985|211|双非|院校|学校层次", "院校梯度定位", 0.13),
                    (r"保研|推免|夏令营|预推免|绩点|gpa|排名", "保研竞争力与绩点门槛", 0.12),
                    (r"选课|先修|学分|课程取舍|培养方案", "选课与先修学分评估", 0.12),
                    (r"考研|初试|408|报考条件|专业目录", "报考资格与院校口径", 0.10),
                    (r"跨考|转专业|跨方向", "跨方向资格核查", 0.09),
                ),
                "matched_tpl": "命中你的「{cues}」诉求，擅长{unique_value}，与侧重执行或科研实操的导师形成底层门槛校验互补。",
            },
            "PathwayStrategyAgent": {
                "unique_role": "多路线权衡与止损决策",
                "unique_value": "横向拆解两条冲突路径（如科研 vs 工程、考研 vs 实习）的投入产出比与第 4 周止损线",
                "cues": (
                    (r"比较|对比|权衡|取舍|纠结|选择标准|选哪个|还是", "多路线对比与选择标准", 0.15),
                    (r"科研.*工程|工程.*科研|科研.*实习|考研.*就业|保研.*实习", "双轨路径权衡", 0.14),
                    (r"实习|求职|就业|秋招|春招|工程实践", "工程实践与职业回报评估", 0.11),
                    (r"跨考|读博|直博|专硕|学硕|升学路径|双线|止损|风险", "路径风险与止损设计", 0.11),
                    (r"四周|第[四4]周|阶段标准", "阶段节点路线定型", 0.10),
                ),
                "matched_tpl": "直接对应你的「{cues}」核心纠结，擅长{unique_value}，帮你用量化阈值决定主次优先级。",
            },
            "CompetencyCoachingAgent": {
                "unique_role": "科研入门实操与能力作品打磨",
                "unique_value": "基于已修基础拆出可独立完成的文献精读、代码复现、工程作品或复试展示成果",
                "cues": (
                    (r"科研|论文|文献|复现|基线|课题|实验室|进组|套磁|大创", "科研入门与最小闭环复现", 0.15),
                    (r"工程|项目|代码|作品|全栈|开发|开源|算法", "可展示工程作品打磨", 0.12),
                    (r"复试|面试|简历|导师沟通|竞赛", "复试面试与成果呈现", 0.12),
                    (r"第一周|第1周|起步|零基础|任务", "首周最小实操产出", 0.10),
                ),
                "matched_tpl": "紧扣你的「{cues}」实操需求，擅长{unique_value}，确保在有限条件下产出可检验成果。",
            },
            "TopicSupervisorAgent": {
                "unique_role": "周级工时排期与进度交付控场",
                "unique_value": "把复杂目标压缩进每周可用时长，拆出第一周到第四周的打卡清单与材料截止节点",
                "cues": (
                    (r"每周|小时|h/周|四周|第一周|第四周|时间|进度|排期|安排|计划|节奏", "紧时间预算与周级排期", 0.15),
                    (r"任务|清单|材料|简章|报名|节点|ddl|拖延|复盘|验收", "可执行任务清单与进度核验", 0.13),
                    (r"无实验室|资源有限|仅周末|碎片", "受限资源下的刚性日程设计", 0.11),
                    (r"选课|课程|学分", "学期课业与进度协调", 0.09),
                ),
                "matched_tpl": "契合你的「{cues}」执行约束，擅长{unique_value}，防止计划脱离每周 {hrs} 小时上限。",
            },
        }

        hrs_str = f"{req.weeklyHours:g}"
        scored: list[dict[str, Any]] = []
        for idx, t in enumerate(teachers):
            tid = str(t["id"])
            exp = str(t.get("expertise") or "")
            name = str(t.get("name") or "")
            prof = mentor_profiles.get(tid)
            radar = _mentor_radar_scores(service, tid)
            radar_val = float(radar.get(detected_topic, 68.0)) / 100.0 if detected_topic else (
                sum(float(v) for v in radar.values()) / (100.0 * max(1, len(radar))) if radar else 0.68
            )
            score = 0.40 + radar_val * 0.30
            matched_signals: list[str] = []

            if prof:
                for pat, sig_label, weight in prof["cues"]:
                    if re.search(pat, query_blob, re.I):
                        score += weight
                        matched_signals.append(sig_label)
                unique_role = prof["unique_role"]
                unique_value = prof["unique_value"]
            else:
                # Custom / additional mentor persona matching from its own expertise & boundary
                unique_role = exp or "定制方向辅导"
                unique_value = f"聚焦{exp}维度补充差异化实操视角"
                for kw, lbl in (
                    ("科研", "科研训练"),
                    ("论文", "论文产出"),
                    ("工程", "工程实践"),
                    ("实习", "实习求职"),
                    ("保研", "保研规划"),
                    ("考研", "考研规划"),
                    ("跨考", "跨方向转型"),
                    ("复试", "复试准备"),
                ):
                    if kw in query_blob and kw in f"{exp} {name}".lower():
                        score += 0.12
                        matched_signals.append(lbl)

            # Grade & weekly-hours structural fit adjustment (distinct per mentor)
            if isinstance(req.grade, int):
                if req.grade <= 2 and tid in {"CompetencyCoachingAgent", "PathwayStrategyAgent"}:
                    score += 0.04
                elif req.grade >= 3 and tid in {"AcademicPositioningAgent", "TopicSupervisorAgent"}:
                    score += 0.04
            if req.weeklyHours <= 8 and tid == "TopicSupervisorAgent":
                score += 0.05
                if "紧时间预算与周级排期" not in matched_signals:
                    matched_signals.append(f"每周 {hrs_str} 小时紧预算排期")
            if req.courses and tid == "CompetencyCoachingAgent":
                score += 0.03

            matched_signals = list(dict.fromkeys(matched_signals))
            if len(matched_signals) >= 2:
                signal_level = "rich"
            elif len(matched_signals) == 1:
                signal_level = "moderate"
            else:
                signal_level = "limited"

            if matched_signals:
                cues_text = "、".join(matched_signals[:3])
                if prof:
                    reason = prof["matched_tpl"].format(
                        cues=cues_text,
                        unique_value=unique_value,
                        hrs=hrs_str,
                    )
                else:
                    reason = f"命中你的「{cues_text}」诉求，由{name}提供「{unique_role}」专属视角，结合每周 {hrs_str} 小时给出落地路径。"
            else:
                # Transparent low-signal disclosure (P2-1 requirement!)
                course_note = f"·已修{'/'.join(req.courses[:2])}" if req.courses else ""
                reason = (
                    f"当前自由描述未指明细分关键词，基于你【{grade_str}·{major_str}·每周{hrs_str}h{course_note}】的阶段特征，"
                    f"推荐{name}补齐「{unique_role}」视角——{unique_value}。"
                )

            # Slight deterministic tie-break so identical scores don't collapse
            score = round(min(0.98, max(0.46, score - idx * 0.004)), 2)
            scored.append(
                {
                    "id": tid,
                    "name": name,
                    "expertise": exp,
                    "score": score,
                    "reason": reason,
                    "matchedSignals": matched_signals[:4],
                    "uniqueRole": unique_role,
                    "signalSufficiency": signal_level,
                }
            )
        scored.sort(key=lambda x: (-x["score"], x["id"]))
        return {"teachers": scored[: req.topK]}

    @router.post("/recommendations/questions")
    def recommend_questions(req: RecommendationRequest):
        """P2-2: Generate 4 complete, non-truncated, multi-angle opening questions preserving primary goal & conditions."""
        major = (req.major or "本专业").strip()
        grade_str = (
            {1: "大一", 2: "大二", 3: "大三", 4: "大四", 5: "大五", 6: "研一"}.get(req.grade, f"大{req.grade}")
            if isinstance(req.grade, int)
            else str(req.grade or "当前阶段")
        )
        hrs = f"{req.weeklyHours:g}"
        course_part = f"已修{'、'.join(req.courses[:2])}的基础上，" if req.courses else ""
        parsed_goal = _parse_goal_components(req.goal, req.background)
        primary_goal = parsed_goal["primary_goal"]
        goal_constraints = list(dict.fromkeys([*req.constraints, *parsed_goal["constraints"]]))
        deliverables = parsed_goal["deliverables"]

        # Keep intact conditions cleanly separated from primary goal (NEVER [:28] truncation!)
        extra_cond_items = [c for c in goal_constraints if not re.search(rf"每周\s*{re.escape(hrs)}\s*小时", c)]
        cond_clause = f"（附加条件：{'、'.join(extra_cond_items[:2])}）" if extra_cond_items else ""
        deliverable_clause = f"，并明确「{'、'.join(deliverables[:2])}」" if deliverables else "，应如何排定前 4 周优先级与第一周可执行任务"

        q1 = (
            f"作为{major}{grade_str}学生，在{course_part}每周仅 {hrs} 小时可用{cond_clause}，"
            f"围绕「{primary_goal}」{deliverable_clause}？"
        )
        if deliverables:
            q2 = (
                f"针对「{primary_goal}」，在每周 {hrs} 小时预算下第一周应该先完成哪项低成本最小验证，"
                f"产出什么可检查成果才算有效推进？"
            )
        else:
            q2 = (
                f"针对{major}{grade_str}阶段与「{primary_goal}」，目前应该优先冲刺科研入门/代码复现，"
                f"还是先打磨可写进简历的工程项目与核心课程基础？"
            )
        q3 = (
            f"如何在每周 {hrs} 小时内按“周中碎片+周末整块”拆分节奏{cond_clause}，"
            f"并设定清晰的第 4 周选择标准、阶段止损线与备选切换方案？"
        )
        q4 = (
            f"围绕{major}方向的「{primary_goal}」，对照本校或目标院校的最新官方培养方案与招生口径，"
            f"我现在最先需要核验哪 3 项硬门槛与时间节点？"
        )
        return {"questions": [q1, q2, q3, q4]}

    @router.get("/sessions/{session_id}/orchestrator")
    def get_live_orchestrator_trace(session_id: str, authorization: str | None = Header(default=None)):
        """Read-only OrchestratorTrace projection for live stage control & ResultPage scheduling replay card."""
        try:
            owner_hash, account_id = _require_auth(authorization)
        except HTTPException:
            return _error_response(401, "本机访谈凭据已失效，请重新开始。", code="UNAUTHORIZED")
        with lock:
            rec = _get_owned_session(session_id, owner_hash, account_id)
            if rec is None:
                return _error_response(404, "当前访谈或资料无法访问。", code="NOT_FOUND")
            turns: list[dict[str, Any]] = rec["turns"]
            teachers: list[dict[str, Any]] = rec["teachers"]
            role_name_by_id = {r["id"]: r["name"] for r in rec["roles"]}
            student_id = rec["student"]["id"]
            btrace = rec.get("butler_trace") or {}
            topo_snaps = list(btrace.get("topology_snapshots") or [])
            topology = str(
                (topo_snaps[-1].get("topology_mode") if topo_snaps and isinstance(topo_snaps[-1], dict) else None)
                or "butler_centralized_star"
            )
            status = str(rec.get("status") or "running")
            converged = bool(rec.get("converged"))
            end_reason: str | None = (
                ("topics_resolved" if converged else "turn_limit") if status == "completed" else None
            )
            traj = list(rec.get("emotion_trajectory") or [])
            emotion_escalated = any(
                isinstance(e, dict) and (e.get("level") == "negative" or float(e.get("polarity") or 0.0) <= -0.16)
                for e in traj
            )

            routing_log: list[dict[str, Any]] = []
            speaker_gate_log: list[dict[str, Any]] = []
            wave_idx = 0
            for t in turns:
                seq = int(t.get("seq") or 1)
                rid = str(t.get("roleId") or "")
                dec = t.get("decision") or {}
                action = str(dec.get("action") or "supplement")
                reason = str(dec.get("reason") or "")
                prev_rid = str(t.get("replyToRoleId") or "butler_host")
                routing_log.append(
                    {
                        "step": seq,
                        "round": seq,
                        "node": rid,
                        "from": prev_rid,
                        "to": rid,
                        "target": rid,
                        "goto": rid,
                        "action": action,
                        "topic": str(t.get("topic") or ""),
                        "rationale": reason,
                        "reason": reason,
                    }
                )
                if rid != student_id:
                    wave_idx += 1
                    is_supp = str(t.get("topic") or "") == "追问定向回应" or action == "supplement"
                    skipped = [tr["id"] for tr in teachers if tr["id"] != rid]
                    decisions_list = [
                        {
                            "roleId": tr["id"],
                            "name": tr["name"],
                            "shouldSpeak": tr["id"] == rid,
                            "priority": 1 if tr["id"] == rid else (idx_p + 2),
                            "reason": (
                                reason[:120]
                                if tr["id"] == rid
                                else f"本轮由 {role_name_by_id.get(rid, rid)} 优先切入，保持视角分工不重复。"
                            ),
                        }
                        for idx_p, tr in enumerate(teachers)
                    ]
                    turn_emo = t.get("emotion") if isinstance(t.get("emotion"), dict) else {}
                    speaker_gate_log.append(
                        {
                            "wave": wave_idx,
                            "round": seq,
                            "passIndex": wave_idx,
                            "isSupplement": is_supp,
                            "source": "butler_pomdp_scheduler",
                            "messagePreview": str(t.get("headline") or t.get("text") or "")[:64],
                            "speakers": [rid],
                            "skippedRoleIds": skipped,
                            "decisions": decisions_list,
                            "emotionEscalated": bool(
                                turn_emo.get("level") == "negative" or float(turn_emo.get("polarity") or 0.0) <= -0.16
                            ),
                        }
                    )

            elapsed_ms = round(
                max(0.0, (float(rec.get("updated_at") or time.time()) - float(rec.get("created_at") or time.time())) * 1000.0),
                1,
            )
            return {
                "sessionId": session_id,
                "topology": topology,
                "endReason": end_reason,
                "converged": converged,
                "convergenceReason": str(rec.get("convergence_note") or ""),
                "interrupted": bool(rec.get("paused", False)),
                "checkpointId": f"{session_id}-v{int(rec.get('version') or 1)}",
                "steps": len(turns),
                "routingLog": routing_log,
                "speakerGateLog": speaker_gate_log,
                "emotionEscalated": emotion_escalated,
                "elapsedMs": elapsed_ms,
            }

    @router.get("/sessions/{session_id}/butler-trace")
    def get_live_butler_trace(session_id: str, authorization: str | None = Header(default=None)):
        """Expose full per-turn Butler action scores, fidelity reports, topology & memory trace for Live sessions."""
        try:
            owner_hash, account_id = _require_auth(authorization)
        except HTTPException:
            return _error_response(401, "本机访谈凭据已失效，请重新开始。", code="UNAUTHORIZED")
        with lock:
            rec = _get_owned_session(session_id, owner_hash, account_id)
            if rec is None:
                return _error_response(404, "当前访谈或资料无法访问。", code="NOT_FOUND")
            return {
                "sessionId": session_id,
                "turnsExecuted": len(rec["turns"]),
                "maxTurns": rec["max_turns"],
                "butlerTrace": rec["butler_trace"],
                "memoryRecords": [r.model_dump() for r in rec["memory_mgr"].store.records],
                "stateGraph": rec["state_graph"].coordination_metrics(),
            }

    @router.get("/sessions/{session_id}/result")
    def get_live_session_result(session_id: str, authorization: str | None = Header(default=None)):
        try:
            owner_hash, account_id = _require_auth(authorization)
        except HTTPException:
            return _error_response(401, "本机访谈凭据已失效，请重新开始。", code="UNAUTHORIZED")
        with lock:
            rec = _get_owned_session(session_id, owner_hash, account_id)
            if rec is None:
                return _error_response(404, "当前访谈或资料无法访问。", code="NOT_FOUND")
            if rec.get("status") != "completed" or rec.get("result") is None:
                return _error_response(409, "访谈尚未完成，请继续推进话轮。", code="SESSION_NOT_COMPLETED")
            return copy.deepcopy(rec["result"])

    @router.get("/sessions/{session_id}/evidence/{evidence_id}")
    def get_live_evidence(
        session_id: str,
        evidence_id: str,
        authorization: str | None = Header(default=None),
    ):
        try:
            owner_hash, account_id = _require_auth(authorization)
        except HTTPException:
            return _error_response(401, "本机访谈凭据已失效，请重新开始。", code="UNAUTHORIZED")
        with lock:
            rec = _get_owned_session(session_id, owner_hash, account_id)
            if rec is None:
                return _error_response(404, "当前访谈或资料无法访问。", code="NOT_FOUND")
            ev = next((e for e in rec["evidence"] if e["id"] == evidence_id), None)
            if ev is None:
                return _error_response(404, "当前访谈或资料无法访问。", code="NOT_FOUND")
            return _sanitize_evidence_item(ev, for_export=False)

    def export_live_session_payload(session_id: str, authorization: str | None):
        try:
            owner_hash, account_id = _require_auth(authorization)
        except HTTPException:
            return _error_response(401, "本机访谈凭据已失效，请重新开始。", code="UNAUTHORIZED")
        with lock:
            rec = _get_owned_session(session_id, owner_hash, account_id)
            if rec is None:
                return _error_response(404, "当前访谈或资料无法访问。", code="NOT_FOUND")
            if rec.get("status") != "completed" or rec.get("result") is None:
                return _error_response(409, "只能导出本场已完成的访谈。", code="SESSION_NOT_COMPLETED")
            snap = _render_snapshot(rec, storage_mode=persistence.storage_mode)
            session_meta = {k: v for k, v in snap.items() if k not in {"schemaVersion", "roles", "turns"}}
            exported_evidence = [_sanitize_evidence_item(e, for_export=True) for e in rec["evidence"]]
            exported_result = copy.deepcopy(rec["result"])
            exported_result["evidenceIndex"] = copy.deepcopy(exported_evidence)
            source: dict[str, Any] = {"synthetic": True, "mode": "live"}
            if rec.get("case_id"):
                source["caseId"] = rec["case_id"]
            payload = {
                "schemaVersion": snap["schemaVersion"],
                "exportedAt": datetime.now(timezone.utc).isoformat(),
                "source": source,
                "session": session_meta,
                "roles": snap["roles"],
                "turns": snap["turns"],
                "result": exported_result,
                "evidence": exported_evidence,
            }
            safe_name = re.sub(r"[^A-Za-z0-9._-]", "_", session_id).strip("._") or "interview"
            return JSONResponse(
                payload,
                status_code=200,
                media_type="application/json; charset=utf-8",
                headers={"Content-Disposition": f'attachment; filename="{safe_name}.json"'},
            )

    @router.get("/sessions/{session_id}/export")
    def export_live_session(session_id: str, authorization: str | None = Header(default=None)):
        return export_live_session_payload(session_id, authorization)

    return router, get_live_session_payload, export_live_session_payload
