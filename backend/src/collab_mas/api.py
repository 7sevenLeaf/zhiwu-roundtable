"""Domestic admissions API. The upstream identity proxy sets X-User-Id."""
import asyncio
import hashlib
import json
import logging
import os
import re
import time
from concurrent.futures import CancelledError
from contextlib import asynccontextmanager
from pathlib import Path
from secrets import compare_digest
from threading import Event
from typing import Annotated, Any, Literal
from urllib.parse import quote

from anyio import CancelScope
from fastapi import Depends, FastAPI, Header, HTTPException, Request, Response
from fastapi.exceptions import RequestValidationError
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, HTMLResponse, JSONResponse, StreamingResponse
from pydantic import AfterValidator, BaseModel, ConfigDict, Field, StringConstraints
from starlette.exceptions import HTTPException as StarletteHTTPException

from .collaboration.active_clarification import build_clarification_widget_catalog
from .collaboration.context_memory_bot import ContextMemoryBot
from .collaboration.mentor_recommender import recommend_mentors_for_dialogue
from .collaboration.protocols import ReplySegment, TurnResult
from .collaboration.query_decomposer import decompose_compound_query
from .collaboration.response_weight import ResponseWeightEvaluator
from .demo_ui import DEMO_UI_HTML
from .models.openai_compat import (
    OpenAICompatProvider,
    fetch_remote_models,
    normalize_openai_base_url,
    validate_outbound_base_url,
)
from .models.registry import load_dotenv_if_present
from .mvp import DomesticMVP
from .ops import (
    ConcurrencyLimiter,
    Metrics,
    RateLimiter,
    RequestGuardMiddleware,
    configure_json_logging,
    decode_jwt,
    error_body,
    request_id_var,
)
from .persona_lab.curated_catalog import CuratedPersonaCatalog
from .persona_lab.empathy_engine import EmpathyState, get_empathy_engine
from .persona_lab.four_dim_emotion import FourDimEmotionState, get_four_dim_emotion_engine
from .persona_lab.v1_17_emotion_appraisal import detect_student_distress
from .plugins import PluginHookContext, get_plugin_manager
from .storage import SQLiteSessionStore
from .substrate.layered_persona import student_persona
from .substrate.world_model import StudentProfileState, StudentTwin

logger = logging.getLogger(__name__)


def request_user(
    request: Request,
    user_id: Annotated[str, Header(alias="X-User-Id", max_length=120)] = "",
    proxy_token: Annotated[str, Header(alias="X-MVP-Proxy-Token")] = "",
    authorization: Annotated[str, Header(alias="Authorization")] = "",
) -> str:
    """优先校验 JWT 用户令牌；保留可信网关注入身份作为部署兼容路径。"""
    user_id = user_id.strip()
    gateway = request.app.state.proxy_token
    if gateway and compare_digest(proxy_token.encode(), gateway.encode()):
        if not user_id:
            raise HTTPException(400, "用户标识不能为空")
        return user_id
    secret = getattr(request.app.state, "jwt_secret", "")
    token = authorization[7:].strip() if authorization.startswith("Bearer ") else ""
    if secret:
        if not token:
            raise HTTPException(401, "需要登录令牌")
        try:
            return decode_jwt(token, secret)["sub"]
        except ValueError:
            raise HTTPException(401, "登录令牌无效或已过期")
    if gateway:
        raise HTTPException(401, "需要可信网关身份")
    if not user_id:
        raise HTTPException(401, "缺少用户标识或登录令牌")
    return user_id


def request_optional_user(
    request: Request,
    user_id: Annotated[str, Header(alias="X-User-Id", max_length=120)] = "",
    proxy_token: Annotated[str, Header(alias="X-MVP-Proxy-Token")] = "",
    authorization: Annotated[str, Header(alias="Authorization")] = "",
) -> str:
    """生产模式（配置了 JWT 或网关令牌）强制鉴权；本地单机模式允许匿名只读访问。"""
    if getattr(request.app.state, "jwt_secret", "") or getattr(request.app.state, "proxy_token", ""):
        return request_user(request, user_id=user_id, proxy_token=proxy_token, authorization=authorization)
    return user_id.strip() or "anonymous"


def request_admin(
    request: Request,
    user_id: Annotated[str, Header(alias="X-User-Id", max_length=120)] = "",
    proxy_token: Annotated[str, Header(alias="X-MVP-Proxy-Token")] = "",
    authorization: Annotated[str, Header(alias="Authorization")] = "",
    admin_token: Annotated[str, Header(alias="X-Admin-Token")] = "",
) -> str:
    """全局配置变更鉴权：生产模式要求管理员令牌或管理员 JWT 角色，本地模式兼容普通开发会话。"""
    expected_admin_token = getattr(request.app.state, "admin_token", "")
    if expected_admin_token and admin_token and compare_digest(admin_token.encode(), expected_admin_token.encode()):
        return user_id.strip() or "admin"

    secret = getattr(request.app.state, "jwt_secret", "")
    gateway = getattr(request.app.state, "proxy_token", "")
    admin_users = getattr(request.app.state, "admin_users", frozenset())

    if expected_admin_token or secret or (gateway and admin_users):
        if gateway and proxy_token and compare_digest(proxy_token.encode(), gateway.encode()):
            uid = user_id.strip()
            if not uid:
                raise HTTPException(400, "用户标识不能为空")
            if not expected_admin_token and (not admin_users or uid in admin_users):
                return uid
            raise HTTPException(403, "需要管理员权限")
        if secret:
            token = authorization[7:].strip() if authorization.startswith("Bearer ") else ""
            if not token:
                raise HTTPException(401, "需要登录令牌")
            try:
                claims = decode_jwt(token, secret)
            except ValueError:
                raise HTTPException(401, "登录令牌无效或已过期")
            sub = str(claims["sub"])
            if (
                str(claims.get("role") or "").lower() == "admin"
                or claims.get("is_admin") is True
                or (admin_users and sub in admin_users)
            ):
                return sub
            raise HTTPException(403, "需要管理员权限")
        if gateway and admin_users:
            raise HTTPException(401, "需要可信网关身份")
        raise HTTPException(403, "需要管理员令牌")

    return request_user(request, user_id=user_id, proxy_token=proxy_token, authorization=authorization)


def _require_non_blank(val: str) -> str:
    if not val.strip():
        raise ValueError("消息内容不能为空")
    return val


User = Annotated[str, Depends(request_user)]
OptionalUser = Annotated[str, Depends(request_optional_user)]
AdminUser = Annotated[str, Depends(request_admin)]
UtteranceText = Annotated[str, StringConstraints(max_length=1200, strip_whitespace=False)]
NonEmptyUtteranceText = Annotated[
    str,
    StringConstraints(max_length=1200, strip_whitespace=False),
    AfterValidator(_require_non_blank),
]


class SessionRequest(BaseModel):
    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True)
    session_id: str = Field(min_length=1, max_length=120)
    confirmed_profile: StudentProfileState | None = None
    cleared_profile_fields: list[str] = Field(default_factory=list, max_length=20)
    goal: str | None = Field(default=None, min_length=1, max_length=240)


class QuizRequest(SessionRequest):
    answers: list[Annotated[str, Field(max_length=100)]] = Field(default_factory=list, max_length=20)
    mentor_ids: list[str] | None = Field(default=None, min_length=1)


class TurnRequest(SessionRequest):
    message: NonEmptyUtteranceText
    mentor_id: str | None = None
    mentor_ids: list[str] | None = Field(default=None, min_length=1)
    student_persona_ids: list[str] | None = Field(default=None, min_length=1)
    model_provider: str | None = Field(default=None, max_length=80)


class RoundtableLoopRequest(SessionRequest):
    """4-role Multi-Agent Roundtable Loop request (unbounded or custom rounds, 1x-4x weight & empathy gate)."""

    message: NonEmptyUtteranceText
    mentor_id: str | None = None
    mentor_ids: list[str] | None = Field(default=None, min_length=1)
    student_persona_ids: list[str] | None = Field(default=None, min_length=1)
    max_rounds: int | None = Field(default=None, ge=0, le=500)
    strict_rounds: bool = False
    scheduler_mode: Literal["dynamic", "fixed"] = "dynamic"
    model_provider: str | None = Field(default=None, max_length=80)


class SessionBootstrapRequest(BaseModel):
    """New-project structured memory intake + multi-select topics + automatic key-info pre-fetch."""

    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True)
    session_id: str = Field(min_length=1, max_length=120)
    background_school: str = Field(default="", max_length=80)
    school_tier: str = Field(default="", max_length=40)
    major: str = Field(default="", max_length=80)
    gpa: float | str | None = None
    rank_pct: float | str | None = None
    grade_detail: str = Field(default="", max_length=40)
    target_schools: list[str] = Field(default_factory=list, max_length=8)
    selected_topics: list[str] = Field(default_factory=list, max_length=12)
    completed_courses: list[str] = Field(default_factory=list, max_length=20)
    available_weekly_hours: float | None = Field(default=None, gt=0.0, le=100.0)
    available_time_pattern: str = Field(default="", max_length=80)
    run_prefetch: bool = True


class SessionMemoryUpdateRequest(BaseModel):
    """Structured in-chat clarification widget writeback (iPhone wheel pickers + text boxes)."""

    model_config = ConfigDict(extra="forbid")
    session_id: str = Field(min_length=1, max_length=120)
    fields: dict[str, Any] = Field(default_factory=dict)


class MentorRecommendRequest(BaseModel):
    """Recommend unseated mentors whose expertise & style match the student's current dialogue."""

    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True)
    message: NonEmptyUtteranceText
    seated_mentor_ids: list[str] = Field(default_factory=list)
    top_k: int = Field(default=3, ge=1, le=10)
    include_seated: bool = False


class PersonaMatchRequest(BaseModel):
    """Mode 2 (被动匹配推荐): Read-only Top-K student persona matching without mutating group personas."""

    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True)
    major: str = Field(default="", max_length=100)
    grade: int | str = Field(default="")
    school_tier: str = Field(default="", max_length=60)
    goal: str = Field(default="", max_length=300)
    concern: str = Field(default="", max_length=400)
    text: str = Field(default="", max_length=400)
    background: str = Field(default="", max_length=400)
    weeklyHours: float | None = Field(default=None, gt=0, le=168)
    courses: list[str] = Field(default_factory=list, max_length=20)
    top_k: int | None = Field(default=None, ge=1, le=100)
    topK: int | None = Field(default=None, ge=1, le=100)


class BystanderRoundtableRequest(BaseModel):
    """Mode 3 (多师生旁观圆桌): Unlocked student & mentor counts + customizable rounds."""

    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True)
    student_ids: list[str] = Field(min_length=1, max_length=50)
    mentor_ids: list[str] = Field(min_length=1, max_length=50)
    topic: str = Field(default="考研与就业路径权衡", min_length=1, max_length=160)
    initial_mood: str = Field(default="期待清晰对比但略有焦虑", max_length=120)
    rounds: int = Field(default=2, ge=1, le=200)
    use_llm: bool = False
    model_provider: str | None = Field(default=None, max_length=80)


class ModelProviderConfigRequest(BaseModel):
    """Configure or register ANY official or third-party relay OpenAI-compatible API."""

    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True)
    provider_name: str = Field(default="deepseek_chat", min_length=1, max_length=80)
    api_key: str | None = Field(default=None, max_length=300)
    base_url: str | None = Field(default=None, max_length=300)
    model_id: str | None = Field(default=None, max_length=120)
    family: str | None = Field(default=None, max_length=60)
    label: str | None = Field(default=None, max_length=120)
    api_type: Literal["official", "relay"] | None = None
    supports_logprobs: bool | None = None
    reasoning_effort: str | None = Field(default=None, max_length=20)
    cost_per_1k_tokens_usd: float | None = Field(default=None, ge=0.0, le=10.0)
    timeout_s: float | None = Field(default=None, ge=1.0, le=300.0)
    activate: bool = True
    override_all_roles: bool = True


class DeepSeekConfigRequest(BaseModel):
    """Dedicated quick-configuration contract for DeepSeek API (Flash-only default)."""

    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True)
    api_key: str | None = Field(default=None, max_length=300)
    model_id: str = Field(default="deepseek-flash", min_length=1, max_length=120)
    base_url: str = Field(default="https://api.deepseek.com/v1", min_length=1, max_length=300)
    provider_name: str | None = Field(default=None, max_length=80)
    timeout_s: float = Field(default=45.0, ge=1.0, le=300.0)
    activate: bool = True
    override_all_roles: bool = True


class ModelRemoteListRequest(BaseModel):
    """Fetch remote model IDs (`GET /models`) from any official or third-party relay endpoint."""

    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True)
    provider_name: str | None = Field(default=None, max_length=80)
    api_key: str | None = Field(default=None, max_length=300)
    base_url: str | None = Field(default=None, max_length=300)
    timeout_s: float = Field(default=10.0, ge=1.0, le=60.0)


class ModelActiveRequest(BaseModel):
    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True)
    provider_name: str = Field(min_length=1, max_length=80)
    override_all_roles: bool = True


class ModelModeSwitchRequest(BaseModel):
    """Switch between Mode 1 (local_free 3B) and Mode 2 (cloud_api wired into ALL bots)."""

    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True)
    mode: Literal["local_free", "cloud_api"]
    provider_name: str | None = Field(default=None, max_length=80)
    api_key: str | None = Field(default=None, max_length=300)
    base_url: str | None = Field(default=None, max_length=300)
    model_id: str | None = Field(default=None, max_length=120)
    bot_overrides: dict[str, str] | None = None


class ModelTestRequest(BaseModel):
    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True)
    provider_name: str | None = Field(default=None, max_length=80)
    api_key: str | None = Field(default=None, max_length=300)
    base_url: str | None = Field(default=None, max_length=300)
    model_id: str | None = Field(default=None, max_length=120)
    timeout_s: float = Field(default=15.0, ge=1.0, le=120.0)


class PersonaGrowthRequest(BaseModel):
    """Doc 2/3 §3.5: Cross-year / academic-stage annual snapshot growth simulation."""

    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True)
    persona_id: str = Field(min_length=1, max_length=80)
    start_year: int = Field(default=2026, ge=2020, le=2035)
    years: int = Field(default=3, ge=1, le=6)
    library_mode: Literal["academic_stage", "generic_lifecycle"] = "academic_stage"
    seed: int = Field(default=42, ge=0, le=999999)


class PersonaCreateRequest(BaseModel):
    """Dynamically create a new mentor (teacher) or student persona at runtime."""

    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True)
    role: Literal["student", "teacher", "mentor"]
    name: str = Field(min_length=1, max_length=80)
    persona_id: str | None = Field(default=None, max_length=80)
    cluster_name: str = Field(default="", max_length=120)
    focus: str = Field(default="", max_length=240)
    speaking_style: str = Field(default="", max_length=240)
    fields: dict[str, str] = Field(default_factory=dict)
    knowledge_boundary: list[str] = Field(default_factory=list, max_length=10)
    negative_triggers: list[str] = Field(default_factory=list, max_length=10)
    positive_triggers: list[str] = Field(default_factory=list, max_length=10)
    emotional_baseline: float = Field(default=5.5, ge=0.0, le=10.0)


class PersonaUpdateRequest(BaseModel):
    """Update an existing dynamically added custom persona."""

    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True)
    name: str | None = Field(default=None, min_length=1, max_length=80)
    cluster_name: str | None = Field(default=None, max_length=120)
    focus: str | None = Field(default=None, max_length=240)
    speaking_style: str | None = Field(default=None, max_length=240)
    fields: dict[str, str] | None = None
    knowledge_boundary: list[str] | None = Field(default=None, max_length=10)
    negative_triggers: list[str] | None = Field(default=None, max_length=10)
    positive_triggers: list[str] | None = Field(default=None, max_length=10)
    emotional_baseline: float | None = Field(default=None, ge=0.0, le=10.0)


class Emotion4DScoreRequest(BaseModel):
    """v1.22.1 4D [喜, 怒, 哀, 惧] emotion trigger scoring request."""

    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True)
    text: str = Field(min_length=1, max_length=1200)
    prev_state: FourDimEmotionState | None = None
    turn_index: int = Field(default=1, ge=1, le=1000)


class QueryDecomposeRequest(BaseModel):
    """v1.22.2 MA-RAG + Exclusion-RAG compound query decomposition request."""

    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True)
    message: str = Field(min_length=1, max_length=1200)
    profile_major: str | None = None
    prev_active_schools: list[str] = Field(default_factory=list, max_length=10)
    prev_excluded_schools: list[str] = Field(default_factory=list, max_length=10)


class EmpathyEvalRequest(BaseModel):
    """v3.3.0 Empathy Trigger Gate + 4D emotion + causal appraisal evaluation request."""

    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True)
    text: str = Field(min_length=1, max_length=1200)
    prev_emotion_4d: FourDimEmotionState | None = None
    prev_empathy_state: EmpathyState | None = None
    context_memory: dict[str, object] = Field(default_factory=dict)
    turn_index: int = Field(default=1, ge=1, le=1000)


class ResponseWeightRequest(BaseModel):
    """v3.3.0 TALE-based 1x–4x response weight & context budget inspection request."""

    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True)
    role_id: str = Field(default="AcademicPositioningAgent", min_length=1, max_length=80)
    query: str = Field(min_length=1, max_length=1200)
    topic: str | None = None
    round_index: int = Field(default=1, ge=1)
    panel_index: int = Field(default=0, ge=0)
    evidence_count: int = Field(default=3, ge=0, le=50)
    facts_count: int = Field(default=2, ge=0, le=50)
    open_conflicts_count: int = Field(default=0, ge=0, le=20)
    tier_gap_level: int = Field(default=0, ge=0, le=7)
    empathy_score: float = Field(default=0.0, ge=0.0, le=1.0)
    empathy_triggered: bool = False
    history_turns_available: int = Field(default=0, ge=0, le=50)


class InterruptRequest(SessionRequest):
    turn_id: str = Field(min_length=1, max_length=80)
    message: UtteranceText = ""


class TwinRequest(BaseModel):
    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True)
    profile: StudentProfileState | None = None
    cleared_fields: list[str] = Field(default_factory=list, max_length=20)
    goal: str | None = Field(default=None, min_length=1, max_length=240)


def twin_payload(twin: StudentTwin):
    """数据分身快照，附带陪伴式问候与下一步建议。"""
    payload = twin.snapshot()
    if twin.turn_count == 0:
        payload["greeting"] = "你好，我是你的升学数据分身。先告诉我你的目标，我会一直帮你记录进展。"
    elif payload["streak"] > 1:
        payload["greeting"] = f"你已经连续 {payload['streak']} 天更新升学档案，继续保持。"
    else:
        payload["greeting"] = "欢迎回来，我记录着你上次的进展。"
    # 双层画像：stable 取长期档案，dynamic 取当前议题与待补信息
    payload["persona"] = student_persona(
        twin.user_id, twin.profile.model_dump(exclude_none=True),
        focus_topic=payload["dynamic_state"]["focus_topic"],
        current_goal=payload["dynamic_state"]["current_goal"],
        pending_slots=payload["dynamic_state"]["pending_slots"],
        key_points=payload["dynamic_state"]["key_points"],
        version=twin.turn_count).model_dump()
    return payload


def seed_world(world, twin):
    """新会话从数据分身恢复已确认画像，实现跨会话连续陪伴。"""
    if world.version or world.profile.coverage_score() or world.mentor_ids:
        return
    if twin.profile.coverage_score() > 0:
        world.profile = twin.profile.model_copy(deep=True)
        world.profile_seeded_from_twin = True
    if twin.goals:
        world.session_goal = twin.goals[-1]
    world.milestones_covered = list(dict.fromkeys([*twin.milestones, *world.milestones_covered]))
    world.open_questions = list(twin.open_questions)


def export_source_type(segment):
    """导出时区分官方事实、有依据的观点与模型推断。"""
    refs = [str(ref) for ref in segment.get("evidence_refs") or []]
    if any(ref.startswith("KB_") for ref in refs):
        return "fact"
    if segment.get("verdict") == "verified":
        return "opinion"
    return "inference"


def confirmed(world, req, ident, from_message=None):
    updates = dict(from_message or {})
    incoming_confirmed = False
    valid_profile_fields = set(StudentProfileState.model_fields.keys())
    explicit_clears = {
        str(f).strip()
        for f in (getattr(req, "cleared_profile_fields", None) or [])
        if str(f).strip() in valid_profile_fields
    }
    if req.confirmed_profile is not None:
        raw_incoming = req.confirmed_profile.model_dump(exclude_unset=True)
        for k, v in raw_incoming.items():
            if isinstance(v, str) and v.strip() == "":
                explicit_clears.add(k)
        incoming = {k: v for k, v in raw_incoming.items() if v is not None and k not in explicit_clears}
        last_applied = world.last_confirmed_profile_snapshot
        if not isinstance(last_applied, dict):
            last_applied = {}
        # Skip ONLY when the client blindly resends the exact same unchanged snapshot turn after turn;
        # any modified or freshly re-submitted confirmed_profile (including reverting a field to an earlier value)
        # MUST be honored!
        is_exact_stale_resend = bool(incoming) and not explicit_clears and incoming == last_applied
        if not is_exact_stale_resend:
            for k, v in incoming.items():
                updates[k] = v
                incoming_confirmed = True
        next_snap = {**last_applied, **incoming}
        for ck in explicit_clears:
            next_snap.pop(ck, None)
        world.last_confirmed_profile_snapshot = next_snap
    elif not explicit_clears:
        # Once a turn arrives without confirmed_profile, reset the stale-resend guard so a future
        # explicit structured confirmation (even reverting to an earlier value) is never skipped.
        world.last_confirmed_profile_snapshot = {}
    else:
        last_applied = world.last_confirmed_profile_snapshot if isinstance(world.last_confirmed_profile_snapshot, dict) else {}
        world.last_confirmed_profile_snapshot = {k: v for k, v in last_applied.items() if k not in explicit_clears}

    list_profile_fields = {"target_paths", "key_constraints"}
    for ck in explicit_clears:
        if ck not in updates:
            updates[ck] = [] if ck in list_profile_fields else None
            incoming_confirmed = True

    if updates:
        if incoming_confirmed and world.profile_seeded_from_twin:
            # Wipe unconfirmed stale StudentTwin fields once the user submits an explicit confirmed_profile
            old_dump = world.profile.model_dump()
            values = {k: v for k, v in old_dump.items() if k in world.slot_evidence}
            world.profile_seeded_from_twin = False
        else:
            values = world.profile.model_dump()
        values.update(updates)
        world.profile = StudentProfileState.model_validate(values)
        world.slot_evidence.update(dict.fromkeys(updates, ident))
        # Keep context_ledger synchronized with mid-session confirmed_profile / interrupt / quiz edits & clears
        # (prevents split-brain when profile_id != turn utterance_id).
        if isinstance(world.context_ledger, dict):
            ledger_updated = dict(world.context_ledger)
            for lk in ("school_tier", "major", "grade", "gpa", "avg_score", "rank_pct", "target_paths"):
                if lk in explicit_clears:
                    if lk == "target_paths":
                        ledger_updated[lk] = []
                    elif lk in {"gpa", "avg_score", "rank_pct"}:
                        ledger_updated[lk] = None
                    else:
                        ledger_updated[lk] = ""
                        if lk == "grade":
                            ledger_updated["grade_detail"] = ""
                elif lk in updates and updates[lk] not in (None, "", []):
                    ledger_updated[lk] = list(updates[lk])[:4] if lk == "target_paths" else updates[lk]
                    if lk == "grade":
                        old_gd = str(ledger_updated.get("grade_detail") or "")
                        if old_gd and not old_gd.startswith(str(updates[lk])):
                            ledger_updated["grade_detail"] = str(updates[lk])
            world.context_ledger = ledger_updated
    if req.goal is not None:
        world.session_goal = req.goal
        world.slot_evidence["session_goal"] = ident
        world.last_on_task_query = ""
    world.version += 1


def _fingerprint(payload) -> str:
    return hashlib.sha256(json.dumps(payload, sort_keys=True, ensure_ascii=False,
                                     default=str).encode()).hexdigest()


def replay_response(store, user, key, endpoint, payload, *, ttl: float | None = None):
    """命中未过期的幂等键时直接重放已落库响应；同键不同请求体返回 409。"""
    if not key:
        return None
    try:
        cached = store.idem_get(user, key, ttl=ttl)
    except TypeError:
        cached = store.idem_get(user, key)
    if cached is None:
        return None
    if cached["endpoint"] != endpoint or cached["request_hash"] != _fingerprint(payload):
        raise HTTPException(409, "Idempotency-Key 已用于不同请求")
    return JSONResponse(json.loads(cached["body"]), headers={"Idempotency-Replayed": "true"})


def create_app(service=None, store=None, *, mode="adaptive", proxy_token=None, jwt_secret=None,
               admin_token=None, cors_origins=None,
               rate_limit_per_min=None, max_concurrency=None, log_json=None,
               request_timeout=None, max_body_bytes=None, shutdown_grace=None,
               cleanup_interval=None, idempotency_ttl=None, retention_days=None):
    if service is None and not os.getenv("PYTEST_CURRENT_TEST"):
        load_dotenv_if_present()
    service = service or DomesticMVP()
    store = store if store is not None and not isinstance(store, (str, Path)) else SQLiteSessionStore(
        store or os.environ.get("COLLAB_MAS_MVP_DB", "artifacts/mvp/runtime.sqlite3")
    )
    running = {}
    deadline_seconds = service.cfg["deadline_s"]
    curated_catalog = CuratedPersonaCatalog()

    def _valid_mentor_map():
        return getattr(service.personas, "all_mentors", service.personas.mentors)

    def _validate_mentor_ids(ids: list[str] | None):
        if ids is None:
            return
        pool = _valid_mentor_map()
        if not ids or len(set(ids)) != len(ids) or not set(ids) <= set(pool.keys()):
            raise HTTPException(422, "请至少选择有效且不重复的导师")

    def _validate_model_provider(provider_name: str | None):
        if not provider_name:
            return None
        provs = getattr(service.registry, "providers", None)
        if not isinstance(provs, dict) or provider_name not in provs:
            raise HTTPException(422, f"未知或未配置的模型提供商：{provider_name}")
        return provider_name

    def _resolve_student_personas(ids: list[str] | None) -> list[dict]:
        if not ids:
            return []
        if len(set(ids)) != len(ids):
            raise HTTPException(422, "学生画像 ID 不能重复")
        try:
            personas = curated_catalog.get_students_by_ids(ids)
        except ValueError as exc:
            raise HTTPException(422, str(exc)) from exc
        return [
            {
                "persona_id": p.persona_id,
                "synthetic_name": p.synthetic_name,
                "cluster_name": p.cluster_name,
                "speaking_style": p.speaking_style,
                "stage_goal": p.fields.get("stage_goal", ""),
                "major_background": p.fields.get("major_background", ""),
                "origin_tier": p.fields.get("origin_tier", ""),
            }
            for p in personas
        ]

    max_body = (int(os.environ.get("COLLAB_MAS_MAX_BODY_BYTES", "1048576"))
                if max_body_bytes is None else max_body_bytes)
    timeout_s = (float(os.environ.get("COLLAB_MAS_REQUEST_TIMEOUT", "60") or 0)
                 if request_timeout is None else request_timeout)
    grace = float(os.environ.get("COLLAB_MAS_SHUTDOWN_GRACE", "5")) if shutdown_grace is None else shutdown_grace
    interval = float(os.environ.get("COLLAB_MAS_CLEANUP_INTERVAL", "3600")) if cleanup_interval is None else cleanup_interval
    idem_ttl = float(os.environ.get("COLLAB_MAS_IDEMPOTENCY_TTL", "86400")) if idempotency_ttl is None else idempotency_ttl
    retention = ((float(os.environ.get("COLLAB_MAS_RETENTION_DAYS", "30")) * 86400)
                 if retention_days is None else retention_days * 86400)

    def maintenance():
        """清理过期幂等键和超出保留期的旧记录；存储实现可自定义清理策略。"""
        cleanup = getattr(store, "cleanup", None)
        if cleanup is None:
            return None
        try:
            return cleanup(idempotency_ttl=idem_ttl, retention=retention)
        except Exception:
            logger.exception("data cleanup failed")

    @asynccontextmanager
    async def lifespan(application):
        application.state.shutting_down = False
        await asyncio.to_thread(maintenance)
        task = None
        if interval > 0:
            async def maintain():
                while True:
                    await asyncio.sleep(interval)
                    await asyncio.to_thread(maintenance)

            task = asyncio.create_task(maintain())
        try:
            yield
        finally:
            # 优雅停机：先标记不健康，再通知所有进行中的回合结束，最后等待在途请求收尾。
            application.state.shutting_down = True
            for stop in list(running.values()):
                stop.set()
            deadline = time.monotonic() + grace
            while concurrency.total and time.monotonic() < deadline:
                await asyncio.sleep(0.05)
            if task is not None:
                task.cancel()
                try:
                    await task
                except asyncio.CancelledError:
                    pass
            logger.info("graceful shutdown complete")

    app = FastAPI(title="国内升学规划 MVP", lifespan=lifespan)
    app.state.shutting_down = False
    app.state.proxy_token = os.environ.get("COLLAB_MAS_MVP_PROXY_TOKEN", "") if proxy_token is None else proxy_token
    app.state.jwt_secret = os.environ.get("COLLAB_MAS_JWT_SECRET", "") if jwt_secret is None else jwt_secret
    app.state.admin_token = os.environ.get("COLLAB_MAS_ADMIN_TOKEN", "") if admin_token is None else admin_token
    raw_admin_users = os.environ.get("COLLAB_MAS_ADMIN_USERS", "")
    app.state.admin_users = frozenset(u.strip() for u in raw_admin_users.split(",") if u.strip())
    metrics = Metrics()
    app.state.metrics = metrics
    limiter = RateLimiter(int(os.environ.get("COLLAB_MAS_RATE_LIMIT_PER_MIN", "120"))
                          if rate_limit_per_min is None else rate_limit_per_min)
    concurrency = ConcurrencyLimiter(int(os.environ.get("COLLAB_MAS_MAX_CONCURRENCY", "16"))
                                     if max_concurrency is None else max_concurrency)
    app.add_middleware(RequestGuardMiddleware, limiter=limiter, concurrency=concurrency,
                       metrics=metrics, jwt_secret=app.state.jwt_secret,
                       proxy_token=app.state.proxy_token,
                       max_body_bytes=max_body, timeout_seconds=timeout_s)
    if cors_origins is None:
        raw_cors = os.environ.get("COLLAB_MAS_CORS_ORIGINS", "").strip()
        allowed_origins = (
            [o.strip() for o in raw_cors.split(",") if o.strip()]
            if raw_cors
            else [
                "http://localhost:5178",
                "http://127.0.0.1:5178",
                "http://localhost:5173",
                "http://127.0.0.1:5173",
                "http://localhost:8000",
                "http://127.0.0.1:8000",
                "capacitor://localhost",
                "http://localhost",
                "https://localhost",
            ]
        )
    else:
        allowed_origins = list(cors_origins)
    cors_origin_regex = (
        r"^https?://(localhost|127\.0\.0\.1|\[::1\])(:\d+)?$"
        if (cors_origins is None and not os.environ.get("COLLAB_MAS_CORS_ORIGINS", "").strip())
        else None
    )
    app.add_middleware(
        CORSMiddleware,
        allow_origins=allowed_origins,
        allow_origin_regex=cors_origin_regex,
        allow_credentials=("*" not in allowed_origins),
        allow_methods=["*"],
        allow_headers=["*"],
        expose_headers=["X-Request-Id", "Idempotency-Replayed", "Content-Disposition"],
    )
    json_logs = (os.environ.get("COLLAB_MAS_LOG_JSON", "").lower() in {"1", "true", "yes"}
                 if log_json is None else log_json)
    if json_logs:
        configure_json_logging()

    def error_response(
        status: int,
        detail,
        code: str | None = None,
        request: Request | None = None,
        field_errors: dict[str, str] | None = None,
    ):
        rid = request_id_var.get()
        if rid == "-" and request is not None:
            rid = str(request.scope.get("collab_mas_request_id") or "-")
        payload = error_body(detail, status, code, field_errors=field_errors)
        payload["request_id"] = rid
        if isinstance(payload.get("error"), dict):
            payload["error"]["requestId"] = rid
        return JSONResponse(payload, status_code=status, headers={"X-Request-Id": rid})

    @app.exception_handler(StarletteHTTPException)
    async def http_exception_handler(request, exc):
        response = error_response(exc.status_code, exc.detail, request=request)
        if exc.headers:
            response.headers.update(exc.headers)
        return response

    @app.exception_handler(RequestValidationError)
    async def validation_exception_handler(request, exc):
        errors = exc.errors()
        detail = errors[0].get("msg", "请求参数不合法") if errors else "请求参数不合法"
        field_errors: dict[str, str] = {}
        for err in errors:
            parts = [str(part) for part in err.get("loc", ()) if part not in {"body", "query", "path"}]
            key = ".".join(parts) or "request"
            field_errors[key] = str(err.get("msg", "请求参数不合法"))
        return error_response(
            422,
            detail,
            code="validation_error",
            request=request,
            field_errors=field_errors or None,
        )

    @app.exception_handler(Exception)
    async def unhandled_exception_handler(request, exc):
        logger.exception("unhandled error", exc_info=exc)
        return error_response(500, "服务器内部错误", code="internal_error", request=request)

    @app.get("/healthz")
    def healthz():
        if app.state.shutting_down:
            return JSONResponse({"status": "shutting_down"}, status_code=503)
        try:
            check = getattr(store, "healthy", None)
            if check:
                check()
        except Exception:
            return JSONResponse({"status": "degraded", "db": "down"}, status_code=503)
        model_info = service.registry.mode_status() if hasattr(service.registry, "mode_status") else (
            service.registry.active_info() if hasattr(service.registry, "active_info") else {}
        )
        return {
            "status": "ok",
            "db": "ok",
            "contract": "zhiwu-roundtable/v1",
            "architecture_version": "4.0.0",
            "host_is_butler": True,
            "mode": mode,
            "schema_version": getattr(store, "schema_version", None),
            "runtime_mode": model_info.get("runtime_mode", "local_free"),
            "active_provider": model_info.get("active_provider"),
            "active_model_id": model_info.get("active_model_id"),
            "is_cloud_model": model_info.get("is_cloud", False),
            "all_bots_cloud_wired": model_info.get("all_bots_cloud_wired", False),
        }

    # ------------------------------------------------------------------
    # Backend Model API Management:
    #   Mode 1 (local_free): local free 3B model
    #   Mode 2 (cloud_api):  cloud API (DeepSeek / OpenAI-compat) wired into ALL bots
    # ------------------------------------------------------------------
    @app.get("/api/v1/models/mode")
    def get_model_mode(_user: OptionalUser):
        """Return current Mode 1 (local_free 3B) / Mode 2 (cloud_api all-bot) status & per-bot bindings."""
        if hasattr(service.registry, "mode_status"):
            return service.registry.mode_status()
        return {"runtime_mode": "local_free", "all_bots_cloud_wired": False, "bot_bindings": {}}

    @app.post("/api/v1/models/mode")
    def switch_model_mode(req: ModelModeSwitchRequest, _user: AdminUser):
        """Switch between Mode 1 (local_free 3B) and Mode 2 (cloud_api wired into ALL bots)."""
        if not hasattr(service.registry, "set_runtime_mode"):
            raise HTTPException(400, "当前运行实例不支持双模式切换")
        target_cloud = req.provider_name
        if req.mode == "cloud_api" and req.api_key:
            target_cloud = target_cloud or (
                "deepseek_reasoner"
                if req.model_id and "reasoner" in req.model_id.lower()
                else "deepseek_chat"
            )
            try:
                service.registry.configure_openai_compat(
                    target_cloud,
                    api_key=req.api_key,
                    base_url=req.base_url or "https://api.deepseek.com/v1",
                    model_id=req.model_id or ("deepseek-reasoner" if "reasoner" in target_cloud else "deepseek-chat"),
                    activate=True,
                    override_all_roles=True,
                )
            except ValueError as exc:
                raise HTTPException(422, str(exc)) from exc
            if hasattr(service, "reset_breaker"):
                service.reset_breaker(target_cloud)
        try:
            status = service.registry.set_runtime_mode(
                req.mode,
                cloud_provider=target_cloud if req.mode == "cloud_api" else None,
                local_provider=req.provider_name if req.mode == "local_free" else None,
                bot_overrides=req.bot_overrides,
            )
        except ValueError as exc:
            raise HTTPException(422, str(exc)) from exc
        if hasattr(service, "reset_breaker") and status.get("active_provider"):
            service.reset_breaker(str(status["active_provider"]))
        return {
            "status": "mode_updated",
            **status,
            "registry": service.registry.list_providers(),
        }

    @app.get("/api/v1/models")
    def list_selectable_models(_user: OptionalUser):
        """Deduplicated, clearly labeled model list for frontend dropdowns (no duplicate Qwen2.5-0.5B entries)."""
        if hasattr(service.registry, "list_selectable_models"):
            return service.registry.list_selectable_models()
        if hasattr(service.registry, "list_providers"):
            reg = service.registry.list_providers()
            seen: set[tuple[str, str]] = set()
            models: list[dict[str, Any]] = []
            for p in reg.get("providers") or []:
                if not p.get("available"):
                    continue
                mid = str(p.get("model_id") or p.get("name") or "")
                key = (str(p.get("backend") or "local_hf"), mid.replace("\\", "/").lower())
                if key in seen:
                    continue
                seen.add(key)
                short = mid.replace("\\", "/").split("/")[-1]
                tag = "云端 API" if p.get("is_cloud") else "本地 Transformers"
                models.append(
                    {
                        "id": str(p["name"]),
                        "provider": str(p["name"]),
                        "modelId": mid,
                        "label": f"{tag} · {short}",
                        "backend": str(p.get("backend") or "local_hf"),
                        "sourceTag": tag,
                        "isCloud": bool(p.get("is_cloud")),
                        "available": True,
                        "active": bool(p.get("active")),
                        "note": str(p.get("availability_note") or "可用"),
                    }
                )
            return {
                "defaultModelId": str(reg.get("active_provider") or (models[0]["id"] if models else "")),
                "activeProvider": str(reg.get("active_provider") or ""),
                "activeModelId": str(reg.get("active_model_id") or ""),
                "runtimeMode": str(reg.get("runtime_mode") or "local_free"),
                "models": models,
                "unavailableModels": [],
            }
        return {"defaultModelId": "", "activeProvider": "", "activeModelId": "", "runtimeMode": "local_free", "models": [], "unavailableModels": []}

    @app.get("/api/v1/models/providers")
    def list_model_providers(_user: OptionalUser):
        """List all configured & template backend LLM providers (DeepSeek, Qwen Cloud, OpenAI, Local)."""
        if hasattr(service.registry, "list_providers"):
            return service.registry.list_providers()
        return {"active_provider": "custom", "active_model_id": "custom", "override_all_roles": False, "providers": []}

    @app.post("/api/v1/models/providers")
    def configure_model_provider(req: ModelProviderConfigRequest, _user: AdminUser):
        """Dynamically configure and optionally activate ANY official or third-party relay OpenAI-compatible API."""
        if not hasattr(service.registry, "configure_openai_compat"):
            raise HTTPException(400, "当前运行实例不支持动态配置模型提供商")
        try:
            slot = service.registry.configure_openai_compat(
                req.provider_name,
                api_key=req.api_key,
                base_url=req.base_url,
                model_id=req.model_id,
                family=req.family,
                label=req.label,
                api_type=req.api_type,
                supports_logprobs=req.supports_logprobs,
                reasoning_effort=req.reasoning_effort,
                cost_per_1k_tokens_usd=req.cost_per_1k_tokens_usd,
                timeout_s=req.timeout_s,
                activate=req.activate,
                override_all_roles=req.override_all_roles,
            )
        except ValueError as exc:
            raise HTTPException(422, str(exc)) from exc
        if hasattr(service, "reset_breaker"):
            service.reset_breaker(req.provider_name)
        return {
            "status": "configured",
            "provider": slot,
            "registry": service.registry.list_providers(),
        }

    @app.delete("/api/v1/models/providers/{provider_name}")
    def delete_model_provider(provider_name: str, _user: AdminUser):
        """Remove a configured cloud or third-party relay API provider."""
        if not hasattr(service.registry, "remove_provider"):
            raise HTTPException(400, "当前运行实例不支持删除模型提供商")
        try:
            reg = service.registry.remove_provider(provider_name)
        except KeyError as exc:
            raise HTTPException(404, str(exc)) from exc
        except ValueError as exc:
            raise HTTPException(422, str(exc)) from exc
        if hasattr(service, "reset_breaker"):
            service.reset_breaker(provider_name)
        return {"status": "deleted", "provider_name": provider_name, "registry": reg}

    @app.post("/api/v1/models/remote-models")
    def discover_remote_models(req: ModelRemoteListRequest, _user: AdminUser):
        """Fetch live model IDs (`GET {base_url}/models`) from any official or relay API."""
        req_api_key = (req.api_key or "").strip()
        req_base_url = normalize_openai_base_url(req.base_url or "")
        api_key = req_api_key
        base_url = req_base_url
        if req.provider_name:
            provs = getattr(service.registry, "providers", None)
            existing = provs.get(req.provider_name) if isinstance(provs, dict) else None
            if isinstance(existing, OpenAICompatProvider):
                existing_url = normalize_openai_base_url(existing.base_url)
                if req_base_url and req_base_url != existing_url and not req_api_key:
                    raise HTTPException(422, "修改 Base URL 时必须显式提供新的 API Key，禁止复用服务端已保存密钥")
                base_url = base_url or existing_url
                if not api_key and base_url == existing_url:
                    api_key = existing.api_key
        if not api_key or not base_url:
            raise HTTPException(422, "请先填写 Base URL 和 API Key 再拉取可用模型列表")
        try:
            base_url = validate_outbound_base_url(base_url)
        except ValueError as exc:
            raise HTTPException(422, str(exc)) from exc
        return fetch_remote_models(base_url, api_key, timeout_s=req.timeout_s)

    @app.post("/api/v1/models/providers/deepseek")
    def configure_deepseek_provider(req: DeepSeekConfigRequest, _user: AdminUser):
        """Dedicated quick-setup endpoint for DeepSeek API (Flash-only default: deepseek-flash)."""
        if not hasattr(service.registry, "configure_openai_compat"):
            raise HTTPException(400, "当前运行实例不支持动态配置模型提供商")
        target_name = req.provider_name or "deepseek_chat"
        try:
            slot = service.registry.configure_openai_compat(
                target_name,
                api_key=req.api_key,
                base_url=req.base_url,
                model_id=req.model_id,
                family="deepseek",
                label=f"DeepSeek ({req.model_id})",
                api_type="official" if "api.deepseek.com" in req.base_url.lower() else "relay",
                supports_logprobs=False,
                reasoning_effort="low" if "flash" in req.model_id.lower() else None,
                timeout_s=req.timeout_s,
                activate=req.activate,
                override_all_roles=req.override_all_roles,
            )
        except ValueError as exc:
            raise HTTPException(422, str(exc)) from exc
        if hasattr(service, "reset_breaker"):
            service.reset_breaker(target_name)
        return {
            "status": "configured",
            "provider": slot,
            "registry": service.registry.list_providers(),
        }

    @app.post("/api/v1/models/active")
    def switch_active_model(req: ModelActiveRequest, _user: AdminUser):
        """Switch active backend provider at runtime (e.g. deepseek_chat <-> qwen_local_small)."""
        if not hasattr(service.registry, "set_active_provider"):
            raise HTTPException(400, "当前运行实例不支持切换模型提供商")
        try:
            active = service.registry.set_active_provider(
                req.provider_name, override_all_roles=req.override_all_roles
            )
        except KeyError as exc:
            raise HTTPException(404, str(exc)) from exc
        if hasattr(service, "reset_breaker"):
            service.reset_breaker(req.provider_name)
        return {
            "status": "switched",
            **active,
            "registry": service.registry.list_providers(),
        }

    @app.post("/api/v1/models/test")
    def test_model_provider(req: ModelTestRequest, _user: AdminUser):
        """Test connectivity & latency for a configured provider or ad-hoc DeepSeek/OpenAI-compatible credentials."""
        if req.api_key:
            try:
                base_url = validate_outbound_base_url((req.base_url or "https://api.deepseek.com/v1").strip())
            except ValueError as exc:
                raise HTTPException(422, str(exc)) from exc
            model_id = (req.model_id or "deepseek-chat").strip()
            temp_provider = OpenAICompatProvider(
                name=req.provider_name or "deepseek_test",
                model_id=model_id,
                family="deepseek" if "deepseek" in (model_id + base_url).lower() else "openai_compat",
                base_url=base_url,
                api_key=req.api_key.strip(),
                supports_logprobs=("reasoner" not in model_id.lower()),
                timeout_s=req.timeout_s,
            )
            return temp_provider.test_connection(timeout_s=req.timeout_s)
        provs = getattr(service.registry, "providers", None)
        if not isinstance(provs, dict) or not provs:
            raise HTTPException(400, "当前无可用模型提供商")
        target_name = req.provider_name or (
            service.registry.active_info().get("active_provider")
            if hasattr(service.registry, "active_info")
            else next(iter(provs))
        )
        prov = provs.get(target_name)
        if prov is None:
            raise HTTPException(404, f"模型提供商未配置：{target_name}")
        if isinstance(prov, OpenAICompatProvider):
            req_url = normalize_openai_base_url(req.base_url or "")
            existing_url = normalize_openai_base_url(prov.base_url)
            if req_url and req_url != existing_url:
                raise HTTPException(422, "修改 Base URL 时必须显式提供新的 API Key，禁止复用服务端已保存密钥")
            req_mid = (req.model_id or "").strip()
            if req_mid and req_mid != prov.model_id:
                temp_provider = OpenAICompatProvider(
                    name=prov.name,
                    model_id=req_mid,
                    family="deepseek" if "deepseek" in (req_mid + existing_url).lower() else prov.family,
                    base_url=existing_url,
                    api_key=prov.api_key,
                    supports_logprobs=("reasoner" not in req_mid.lower() and prov.supports_logprobs),
                    timeout_s=req.timeout_s,
                    reasoning_effort=prov.reasoning_effort,
                )
                return temp_provider.test_connection(timeout_s=req.timeout_s)
        if hasattr(prov, "test_connection"):
            return prov.test_connection(timeout_s=req.timeout_s)
        return {
            "ok": True,
            "provider_name": getattr(prov, "name", target_name),
            "model_id": getattr(prov, "model_id", target_name),
            "family": getattr(prov, "family", "local"),
            "base_url": "",
            "latency_ms": 0.0,
            "sample_reply": "local_provider_ready",
            "usage": None,
            "error": "",
        }

    @app.get("/api/v1/mentors")
    def list_all_mentors(_user: OptionalUser):
        """List every selectable roundtable mentor (core + curated personas) with zero upper selection cap."""
        mentors = (
            service.personas.list_all_mentors()
            if hasattr(service.personas, "list_all_mentors")
            else [m.model_dump(exclude={"provider"}) for m in service.personas.mentors.values()]
        )
        return {
            "count": len(mentors),
            "unlimited": True,
            "mentors": mentors,
        }

    @app.post("/api/v1/mentors/recommend")
    def recommend_mentors_api(req: MentorRecommendRequest, _user: OptionalUser):
        """Analyze user dialogue content and recommend best-matching unseated mentors with parallel reasons."""
        mentors = (
            service.personas.list_all_mentors()
            if hasattr(service.personas, "list_all_mentors")
            else [m.model_dump(exclude={"provider"}) for m in service.personas.mentors.values()]
        )
        decomp = decompose_compound_query(req.message)
        from .persona_lab.four_dim_emotion import get_four_dim_emotion_engine

        emo_4d = get_four_dim_emotion_engine().score_text(req.message).model_dump()
        return recommend_mentors_for_dialogue(
            req.message,
            available_mentors=mentors,
            seated_mentor_ids=req.seated_mentor_ids,
            emotion_4d=emo_4d,
            query_decomposition=decomp.model_dump(),
            top_k=req.top_k,
            include_seated=req.include_seated,
        )

    @app.get("/metrics")
    def metrics_view():
        gauges = {"collab_mas_inflight_requests": concurrency.total}
        gauges.update({f"collab_mas_service_{name}": value
                       for name, value in getattr(service, "stats", {}).items()})
        return Response(metrics.render(gauges), media_type="text/plain; version=0.0.4")

    @app.get("/api/v1/sessions/{session_id}")
    def session_snapshot(
        session_id: str,
        request: Request,
        authorization: str | None = Header(default=None),
    ):
        if authorization and authorization.lower().startswith("bearer rt-live-"):
            return get_live_session_fn(session_id, authorization)
        user = request_user(
            request,
            user_id=request.headers.get("X-User-Id", ""),
            proxy_token=request.headers.get("X-MVP-Proxy-Token", ""),
            authorization=authorization or "",
        )
        key = (user, session_id)
        if hasattr(store, "exists") and not store.exists(key):
            raise HTTPException(404, "会话不存在")
        world, graph, generation = store.snapshot(key)
        return {"world": world.model_dump(), "decisions": graph.model_dump(), "active_turn_id": generation,
                "memory": [unit.model_dump() for unit in world.memory_units[-10:]],
                "consistency": world.consistency_log[-5:]}

    @app.get("/api/v1/session/intake-catalog")
    def session_intake_catalog(_user: OptionalUser):
        """Return typed wheel/text field specifications for new-project intake & in-chat clarification."""
        catalog = build_clarification_widget_catalog()
        return {
            "widgets": {k: v.model_dump() for k, v in catalog.items()},
            "default_topics": [
                "考研择校与三档梯度",
                "保研推免与夏令营",
                "考研/保研/出国/就业路径权衡",
                "408/数学/复试机试备考",
                "科研项目与导师套磁",
                "真实校历排期与材料清单",
                "跨考/二战/专升本风险评估",
                "课程取舍与学分规划",
                "本科生科研入门与进组",
                "实践安排与实习平衡",
            ],
        }

    @app.post("/api/v1/session/bootstrap")
    def bootstrap_session(req: SessionBootstrapRequest, user: User):
        """Write new-project structured memory (school/major/GPA/rank/term/courses/hours + topics) & auto pre-fetch evidence."""
        key = (user, req.session_id)
        intake_payload = {
            "background_school": req.background_school,
            "school_tier": req.school_tier,
            "major": req.major,
            "gpa": req.gpa,
            "rank_pct": req.rank_pct,
            "grade_detail": req.grade_detail,
            "target_schools": req.target_schools,
            "selected_topics": req.selected_topics,
            "completed_courses": req.completed_courses,
            "available_weekly_hours": req.available_weekly_hours,
            "available_time_pattern": req.available_time_pattern,
        }
        with store.transaction() as db:
            if store.active_turn(db, key, max(deadline_seconds + 30, 420)):
                raise HTTPException(409, "当前会话已有进行中的回合，请先打断或等待完成后再初始化")
            world, graph, _ = store.load(db, key)
            ident = store.append(db, key, "session_bootstrap", req.model_dump_json())
            mem_bot = ContextMemoryBot()
            snap = mem_bot.apply_structured_intake(world=world, intake=intake_payload, utterance_id=ident)
            world.profile_seeded_from_twin = False
            world.last_confirmed_profile_snapshot = {
                **(world.last_confirmed_profile_snapshot or {}),
                **world.profile.model_dump(exclude_none=True),
            }
            if req.selected_topics:
                world.session_goal = "、".join(req.selected_topics[:4])[:220]
            if hasattr(service, "butler_host"):
                from .butler.traceable_memory import sync_world_profile_to_traceable_memory

                mgr = service.butler_host.memory_manager_for_world(world)
                sync_world_profile_to_traceable_memory(
                    mgr,
                    profile=world.profile,
                    context_ledger=world.context_ledger,
                    utterance_id=ident,
                    turn_index=world.turn_count,
                    source="user_confirmed",
                )
                world.traceable_memory = mgr.store.model_dump()
            store.save(db, key, world, graph, None)
            store.merge_twin(db, user, world, "bootstrap", "完成新建圆桌背景档案与议题确认")

        web_summary: dict[str, Any] = {"enabled": True, "triggered": False, "queries": [], "sources": [], "ai_summary": ""}
        prefetched_sources: list[dict[str, Any]] = []
        if req.run_prefetch and (req.background_school or req.major or req.selected_topics or req.target_schools):
            bg_prefix = f"本科在{req.background_school}" if req.background_school else ""
            target_part = f"目标{'、'.join(req.target_schools[:3])}" if req.target_schools else ""
            seed_parts = [
                bg_prefix,
                req.major,
                req.grade_detail,
                target_part,
                " ".join(req.selected_topics[:4]),
            ]
            seed_query = " ".join(p for p in seed_parts if p).strip()
            if seed_query and hasattr(service, "web_search_bot"):
                try:
                    search_llm = service._bot_provider("search_bot") if hasattr(service, "_bot_provider") else None
                    w_items, w_meta = service.web_search_bot.search_for_roundtable(
                        message=seed_query,
                        profile=world.profile,
                        world=world,
                        local_evidence={},
                        llm_provider=search_llm,
                    )
                    web_summary = w_meta or web_summary
                    for pf_idx, w_doc in enumerate(w_items[:6], start=1):
                        prefetched_sources.append({
                            "evidence_id": f"WEB_PREFETCH_{pf_idx}",
                            "source": w_doc.source,
                            "admissions_stage": w_doc.admissions_stage,
                            "relevance_sim": w_doc.relevance_sim,
                            "student_context": (w_doc.student_context or seed_query)[:120],
                            "mentor_response": w_doc.mentor_response[:420],
                            "source_url": w_doc.source_url,
                            "policy_year": w_doc.policy_year,
                        })
                    with store.transaction() as db:
                        world_cur, graph_cur, cur_gen = store.load(db, key)
                        world_cur.prefetched_evidence = prefetched_sources
                        world_cur.version += 1
                        store.save(db, key, world_cur, graph_cur, cur_gen)
                except Exception as exc:
                    logger.warning("Session bootstrap prefetch skipped: %s", exc)
                    web_summary["error"] = type(exc).__name__

        plugin_results = get_plugin_manager().invoke_hook(
            "on_session_bootstrap",
            PluginHookContext(
                session_id=req.session_id,
                user_id=user,
                payload={"context_memory": snap.model_dump(), "selected_topics": req.selected_topics},
            ),
        )
        raw_ai_summary = web_summary.get("ai_summary")
        if isinstance(raw_ai_summary, dict):
            ai_summary_text = str(raw_ai_summary.get("headline") or "").strip()
        else:
            ai_summary_text = str(raw_ai_summary or "").strip()
        return {
            "status": "bootstrapped",
            "session_id": req.session_id,
            "context_memory": snap.model_dump(),
            "profile": world.profile.model_dump(exclude_none=True),
            "selected_topics": list(req.selected_topics),
            "prefetched_sources": prefetched_sources,
            "web_search": web_summary,
            "ai_summary": ai_summary_text,
            "plugin_hooks": plugin_results,
        }

    @app.post("/api/v1/session/memory")
    def update_session_memory(req: SessionMemoryUpdateRequest, user: User):
        """Apply structured in-chat clarification widget answers into ContextMemoryBot & SharedWorldModel."""
        key = (user, req.session_id)
        with store.transaction() as db:
            if store.active_turn(db, key, max(deadline_seconds + 30, 420)):
                raise HTTPException(409, "当前会话已有进行中的回合，请先打断或等待完成后再更新记忆")
            world, graph, _ = store.load(db, key)
            ident = store.append(db, key, "clarification_widget_memory", req.model_dump_json())
            mem_bot = ContextMemoryBot()
            snap = mem_bot.apply_structured_intake(world=world, intake=req.fields, utterance_id=ident)
            world.profile_seeded_from_twin = False
            world.last_confirmed_profile_snapshot = {
                **(world.last_confirmed_profile_snapshot or {}),
                **world.profile.model_dump(exclude_none=True),
            }
            # Keep clarification_pending alive if an original pending_goal_query is awaiting merge on the next turn.
            if not (world.pending_goal_query or "").strip():
                world.clarification_pending = False
            store.save(db, key, world, graph, None)
            store.merge_twin(db, user, world, "memory_widget", "通过快捷组件补充了关键升学信息")
        plugin_results = get_plugin_manager().invoke_hook(
            "on_memory_updated",
            PluginHookContext(
                session_id=req.session_id,
                user_id=user,
                payload={"context_memory": snap.model_dump(), "fields": req.fields},
            ),
        )
        return {
            "status": "updated",
            "session_id": req.session_id,
            "context_memory": snap.model_dump(),
            "profile": world.profile.model_dump(exclude_none=True),
            "plugin_hooks": plugin_results,
        }

    @app.get("/api/v1/plugins")
    def list_plugins(_user: OptionalUser):
        """Return registered plugins & extensible plugin interface contract (empty by default)."""
        return get_plugin_manager().snapshot()

    @app.get("/api/v1/student")
    def student(user: User):
        """返回跨会话的学生数据分身：画像、里程碑、连续活跃与下一步建议。"""
        if hasattr(store, "snapshot_twin"):
            twin = store.snapshot_twin(user)
        else:
            with store.transaction() as db:
                twin = store.load_twin(db, user)
        return twin_payload(twin)

    @app.patch("/api/v1/student")
    def update_student(req: TwinRequest, user: User):
        """允许学生手动补充或修正数据分身，不依赖某一次会话。"""
        with store.transaction() as db:
            twin = store.load_twin(db, user)
            valid_profile_fields = set(StudentProfileState.model_fields.keys())
            list_profile_fields = {"target_paths", "key_constraints"}
            explicit_clears = {
                str(f).strip()
                for f in (req.cleared_fields or [])
                if str(f).strip() in valid_profile_fields
            }
            if req.profile is not None or explicit_clears:
                values = twin.profile.model_dump()
                if req.profile is not None:
                    raw_prof = req.profile.model_dump(exclude_unset=True)
                    for k, v in raw_prof.items():
                        if isinstance(v, str) and v.strip() == "":
                            explicit_clears.add(k)
                        elif v is not None:
                            values[k] = v
                for ck in explicit_clears:
                    values[ck] = [] if ck in list_profile_fields else None
                twin.profile = StudentProfileState.model_validate(values)
            if req.goal is not None:
                twin.goals = list(dict.fromkeys([*twin.goals, req.goal]))[-10:]
            twin.remember("profile", "profile", "手动更新了升学档案")
            store.save_twin(db, twin)
        return twin_payload(twin)

    @app.get("/api/v1/student/timeline")
    def student_timeline(user: User, limit: int = 20):
        limit = max(1, min(limit, 50))
        if hasattr(store, "snapshot_twin"):
            twin = store.snapshot_twin(user)
        else:
            with store.transaction() as db:
                twin = store.load_twin(db, user)
        return {"turn_count": twin.turn_count,
                "memory": [item.model_dump() for item in twin.memory[-limit:]]}

    @app.get("/api/v1/sessions/{session_id}/utterances/{utterance_id}")
    def utterance(session_id: str, utterance_id: str, user: User):
        result = store.resolve_utterance((user, session_id), utterance_id)
        if result is None:
            raise HTTPException(404, "记录不存在")
        return {"utterance_id": utterance_id, **result}

    @app.post("/api/v1/quiz")
    def quiz(req: QuizRequest, user: User,
             idempotency_key: Annotated[str, Header(alias="Idempotency-Key", max_length=120)] = ""):
        cached = replay_response(store, user, idempotency_key, "quiz", req.model_dump(), ttl=idem_ttl)
        if cached is not None:
            return cached
        key = (user, req.session_id)
        values = list(req.answers)
        if req.goal:
            values.append(req.goal)
        if req.confirmed_profile:
            if req.confirmed_profile.major:
                values.append(req.confirmed_profile.major)
            if req.confirmed_profile.school_tier:
                values.append(req.confirmed_profile.school_tier)
            values.extend(req.confirmed_profile.target_paths)
        profile, recommendations, v71_info = service.personas.quiz_with_v71(values)
        selected = req.mentor_ids or recommendations
        mentor_pool = _valid_mentor_map()
        if not selected or len(set(selected)) != len(selected) or not set(selected) <= set(mentor_pool.keys()):
            raise HTTPException(422, "请至少选择一位有效导师，且不能重复")
        with store.transaction() as db:
            world, graph, _ = store.load(db, key)
            seed_world(world, store.load_twin(db, user))
            if store.active_turn(db, key, max(deadline_seconds + 30, 420)):
                raise HTTPException(409, "请先打断当前回合")
            ident = store.append(db, key, "quiz", req.model_dump_json())
            confirmed(world, req, ident)
            world.mentor_ids = selected
            store.save(db, key, world, graph, None)
            store.merge_twin(db, user, world, "quiz", f"完成入学测评，选择导师：{'、'.join(selected)}")
        response = {"profile": profile.model_dump() if profile else None,
                    "persona_version": v71_info.get("persona_version", "legacy_yaml"),
                    "v1_11_persona": v71_info.get("v1_11_persona"),
                    "v1_11_rule_gate": v71_info.get("v1_11_rule_gate"),
                    "intent_temporal": v71_info.get("intent_temporal"),
                    "v71_persona": v71_info.get("v71_persona"),
                    "v71_rule_gate": v71_info.get("v71_rule_gate"),
                    "recommended_mentors": recommendations, "selected_mentors": selected,
                    "mentor_cards": [mentor_pool[m].model_dump(exclude={"provider"}) for m in selected],
                    "utterance_id": ident, "coverage": world.profile.coverage_score(),
                    "missing_required_slots": world.profile.missing_required_slots()}
        if idempotency_key:
            store.idem_put(user, idempotency_key, "quiz", _fingerprint(req.model_dump()), response)
            return JSONResponse(response, headers={"Idempotency-Replayed": "false"})
        return response

    @app.get("/api/v1/sessions/{session_id}/export")
    def export_session(
        session_id: str,
        request: Request,
        authorization: str | None = Header(default=None),
    ):
        """导出可追溯的结构化样本，逐条标注事实、观点与推断（兼容 zhiwu-roundtable Live 导出契约）。"""
        if authorization and authorization.lower().startswith("bearer rt-live-"):
            return export_live_session_fn(session_id, authorization)
        user = request_user(
            request,
            user_id=request.headers.get("X-User-Id", ""),
            proxy_token=request.headers.get("X-MVP-Proxy-Token", ""),
            authorization=authorization or "",
        )
        key = (user, session_id)
        if hasattr(store, "exists") and not store.exists(key):
            raise HTTPException(404, "会话不存在")
        world, _, _ = store.snapshot(key)
        records = store.results(key)
        if not hasattr(store, "exists") and world.scenario is None and not records:
            raise HTTPException(404, "会话不存在或暂无可导出结果")
        profile = world.profile.model_dump(exclude_none=True)
        decisions = {entry.get("round"): entry for entry in world.scheduler_log}
        lines = []
        for result in records:
            utterance = store.resolve_utterance(key, result.get("utterance_id") or "") or {}
            round_no = result.get("turn_index")
            decision = decisions.get(round_no) or {}
            for index, segment in enumerate(result.get("segments") or []):
                lines.append({
                    "sample_id": f"{session_id}-{round_no}-{index}",
                    "scenario_id": world.scenario.scenario_id if world.scenario else session_id,
                    "round": round_no,
                    "question": utterance.get("text", ""),
                    "speaker": segment.get("speaker"),
                    "speaker_name": segment.get("speaker_name"),
                    "role_type": "mentor" if segment.get("speaker") else "system",
                    "text": segment.get("text", ""),
                    "source_type": export_source_type(segment),
                    "verdict": segment.get("verdict"),
                    "confidence": segment.get("confidence"),
                    "evidence_refs": segment.get("evidence_refs") or [],
                    "verify_note": segment.get("verify_note", ""),
                    "scheduler_rationale": decision.get("rationale", ""),
                    "profile": profile,
                })
        body = "".join(json.dumps(line, ensure_ascii=False) + "\n" for line in lines)
        ascii_name = re.sub(r"[^A-Za-z0-9._-]", "_", session_id).strip("._") or "session"
        utf8_name = quote(f"{session_id}.jsonl", safe="")
        disposition = f"attachment; filename=\"{ascii_name}.jsonl\"; filename*=UTF-8''{utf8_name}"
        return Response(body, media_type="application/x-ndjson",
                        headers={"Content-Disposition": disposition})

    @app.post("/api/v1/chat/interrupt")
    def interrupt(req: InterruptRequest, user: User):
        key = (user, req.session_id)
        with store.transaction() as db:
            world, graph, generation = store.load(db, key)
            if generation != req.turn_id:
                raise HTTPException(409, "回合已结束或不存在")
            ident = store.append(db, key, "interrupt", req.model_dump_json())
            confirmed(world, req, ident, service.confirmed_from_text(req.message))
            topic, anchor = service.classify(req.message, world)
            if anchor:
                world.last_on_task_query = anchor[-600:]
                world.slot_evidence["last_on_task_query"] = ident
            store.save(db, key, world, graph, None)
            store.merge_twin(db, user, world, "interrupt", "在回合中补充了升学信息")
        if (stop := running.get(generation)) is not None:
            stop.set()
        return {"status": "interrupted", "utterance_id": ident, "topic": topic,
                "coverage": world.profile.coverage_score(), "missing_required_slots": world.profile.missing_required_slots()}

    @app.post("/api/v1/chat/stream")
    def stream(req: TurnRequest, user: User):
        panel_scale = max(1, len(req.mentor_ids or []))
        eff_timeout = deadline_seconds if panel_scale <= 1 else max(deadline_seconds, min(300, panel_scale * 15))
        deadline = time.monotonic() + eff_timeout
        key = (user, req.session_id)
        mentor_pool = _valid_mentor_map()
        if req.mentor_id and req.mentor_id not in mentor_pool:
            raise HTTPException(422, "未知导师")
        _validate_mentor_ids(req.mentor_ids)
        _validate_model_provider(req.model_provider)
        student_personas = _resolve_student_personas(req.student_persona_ids)
        with store.transaction() as db:
            world, graph, _ = store.load(db, key)
            twin = store.load_twin(db, user)
            seed_world(world, twin)
            ident = store.append(db, key, "message", req.message)
            inferred = service.confirmed_from_text(req.message)
            if inferred:
                confirmed(world, req.model_copy(update={"confirmed_profile": None, "goal": None}), ident, inferred)
            if req.confirmed_profile is not None or req.goal is not None:
                profile_id = store.append(db, key, "confirmed_profile", req.model_dump_json(exclude={"message"}))
                confirmed(world, req, profile_id)
            if req.mentor_ids:
                world.mentor_ids = list(req.mentor_ids)
            world.turn_count += 1
            # 回合占用下沉到存储层：多进程下同样互斥，租约 TTL 不小于本回合有效超时上限。
            if not store.claim(db, key, world, graph, ident, ttl=eff_timeout + 60):
                raise HTTPException(409, "当前会话已有进行中的回合")
            stop = Event()
            running[ident] = stop

        async def events():
            loop = asyncio.get_running_loop()
            queue = asyncio.Queue()

            def emit(kind, data):
                if not stop.is_set():
                    loop.call_soon_threadsafe(queue.put_nowait, (kind, data))

            async def run():
                if stop.is_set():
                    raise CancelledError()
                return await asyncio.to_thread(service.run, req.message, world, graph, ident,
                                               req.mentor_id, emit, stop.is_set, mode=mode,
                                               deadline=deadline, long_term_memory=twin.units,
                                               model_provider=req.model_provider,
                                               student_personas=student_personas)

            def frame(kind, data):
                return f"event: {kind}\ndata: {json.dumps(data, ensure_ascii=False)}\n\n"

            def interrupted_done():
                return frame(
                    "done",
                    {
                        "turn_id": ident,
                        "session_id": req.session_id,
                        "stop_reason": "interrupted",
                        "interrupted": True,
                        "final_reply": "",
                        "final_confidence": 0.0,
                        "segments": [],
                    },
                )

            def _build_timeout_result(observed_rounds: int, observed_calls: int, started_at: float) -> TurnResult:
                # PDF N-1 / N-2 / N-3: attribute to requested mentor first, track real stats, and persist to DB.
                speaker_id = (
                    req.mentor_id
                    or (req.mentor_ids[0] if req.mentor_ids else None)
                    or (world.mentor_ids[0] if world.mentor_ids else None)
                    or ("PathwayStrategyAgent" if "PathwayStrategyAgent" in mentor_pool else next(iter(mentor_pool), None))
                )
                speaker_obj = mentor_pool.get(speaker_id) if speaker_id else None
                speaker_name = getattr(speaker_obj, "cn_name", None) or speaker_id or "升学规划导师"
                notice = (
                    "本轮响应时间已达上限，系统已停止等待并保存当前超时记录。"
                    "建议缩小单轮问题范围、减少并行导师数量或切换云端模型后继续追问。"
                )
                seg = ReplySegment(
                    text=notice,
                    speaker=speaker_id,
                    speaker_name=speaker_name,
                    evidence_refs=[ident],
                    verdict="unverified",
                    confidence=0.25,
                    verify_note="turn_timeout_fallback",
                )
                return TurnResult(
                    session_id=req.session_id,
                    turn_index=world.turn_count,
                    escalation_level=max(1, observed_rounds),
                    intent_kind=world.active_topic or "pathway",
                    drift_probability=0.0,
                    supervisor_intervened=True,
                    final_reply=notice,
                    final_confidence=0.25,
                    stop_reason="timeout",
                    rounds_executed=max(1, observed_rounds),
                    llm_calls_used=max(1, observed_calls),
                    tokens_used=0,
                    latency_ms=round((time.monotonic() - started_at) * 1000.0, 2),
                    structural_continuity=True,
                    segments=[seg],
                    utterance_id=ident,
                    evidence_used=[],
                    world_model_version=world.version,
                    debug_meta={"timeout_fallback": True},
                )

            work = asyncio.create_task(run())

            def consume(task):
                if not task.cancelled():
                    task.exception()

            work.add_done_callback(consume)
            stream_started = time.monotonic()
            observed_rounds = 1
            observed_calls = 0
            try:
                yield frame("started", {"turn_id": ident})
                while not work.done() or not queue.empty():
                    if stop.is_set():
                        yield frame("interrupted", {"turn_id": ident})
                        yield interrupted_done()
                        return
                    if time.monotonic() >= deadline and not work.done():
                        stop.set()
                        try:
                            await asyncio.wait_for(asyncio.shield(work), timeout=0.35)
                        except BaseException:
                            pass
                        timeout_res = _build_timeout_result(observed_rounds, observed_calls, stream_started)
                        committed = await asyncio.to_thread(store.commit_timeout, key, ident, timeout_res)
                        done_data = timeout_res.model_dump()
                        done_data["turn_id"] = ident
                        done_data["persisted"] = bool(committed)
                        yield frame("timeout", {"turn_id": ident, "persisted": bool(committed)})
                        for seg in timeout_res.segments:
                            yield frame("segment", seg.model_dump())
                        yield frame("done", done_data)
                        return
                    try:
                        kind, data = await asyncio.wait_for(
                            queue.get(), timeout=max(.001, min(.10, deadline - time.monotonic()))
                        )
                    except asyncio.TimeoutError:
                        continue
                    if stop.is_set():
                        yield frame("interrupted", {"turn_id": ident})
                        yield interrupted_done()
                        return
                    if kind in {"mentor_typing_start", "mentor_token_start", "mentor_draft", "mentor"}:
                        observed_calls += 1
                    elif kind == "discussion_round_start":
                        observed_rounds = max(observed_rounds, int((data or {}).get("round", 1) or 1))
                    yield frame(kind, data)
                result = work.result()
                if stop.is_set() or not await asyncio.to_thread(store.commit_result, key, ident, world, graph, result):
                    yield frame("interrupted", {"turn_id": ident})
                    yield interrupted_done()
                    return
                metrics.inc("collab_mas_turns_completed_total")
                for segment in result.segments:
                    yield frame("segment", segment.model_dump())
                yield frame("done", result.model_dump())
            except CancelledError:
                # 客户端断连时 Starlette 会取消流任务，交给 finally 停掉后台生成。
                raise
            except Exception:
                metrics.inc("collab_mas_turns_failed_total")
                logger.exception("MVP turn failed")
                yield frame("error", {"turn_id": ident, "message": "此回合暂时无法完成"})
                yield frame(
                    "done",
                    {
                        "turn_id": ident,
                        "session_id": req.session_id,
                        "stop_reason": "error",
                        "error": True,
                        "final_reply": "",
                        "final_confidence": 0.0,
                        "segments": [],
                    },
                )
            finally:
                stop.set()
                running.pop(ident, None)
                with CancelScope(shield=True):
                    await asyncio.to_thread(store.cancel, key, ident)

        return StreamingResponse(events(), media_type="text/event-stream",
                                 headers={"Cache-Control": "no-store", "X-Accel-Buffering": "no"})

    @app.post("/api/v1/roundtable/loop")
    def roundtable_loop(
        req: RoundtableLoopRequest,
        user: User,
        idempotency_key: Annotated[str, Header(alias="Idempotency-Key", max_length=120)] = "",
    ):
        """4-role MAS Roundtable Loop (unlocked mentor count, student personas, custom rounds & cloud API)."""
        cached = replay_response(store, user, idempotency_key, "roundtable_loop", req.model_dump(), ttl=idem_ttl)
        if cached is not None:
            return cached
        key = (user, req.session_id)
        mentor_pool = _valid_mentor_map()
        if req.mentor_id and req.mentor_id not in mentor_pool:
            raise HTTPException(422, "未知导师")
        _validate_mentor_ids(req.mentor_ids)
        _validate_model_provider(req.model_provider)
        student_personas = _resolve_student_personas(req.student_persona_ids)
        with store.transaction() as db:
            world, graph, _ = store.load(db, key)
            twin = store.load_twin(db, user)
            seed_world(world, twin)
            ident = store.append(db, key, "message", req.message)
            inferred = service.confirmed_from_text(req.message)
            if inferred:
                confirmed(world, req.model_copy(update={"confirmed_profile": None, "goal": None}), ident, inferred)
            if req.confirmed_profile is not None or req.goal is not None:
                profile_id = store.append(
                    db, key, "confirmed_profile", req.model_dump_json(exclude={"message", "max_rounds", "strict_rounds", "scheduler_mode"})
                )
                confirmed(world, req, profile_id)
            if req.mentor_ids:
                world.mentor_ids = list(req.mentor_ids)
            world.turn_count += 1
            eff_timeout_est = min(360, max(deadline_seconds, 120, max(1, len(world.mentor_ids or [])) * 35))
            lease_ttl = eff_timeout_est + 60
            if not store.claim(db, key, world, graph, ident, ttl=lease_ttl):
                raise HTTPException(409, "当前会话已有进行中的回合")
            stop = Event()
            running[ident] = stop
        deadline = time.monotonic() + eff_timeout_est
        try:
            result = service.run_roundtable_loop(
                req.message,
                world,
                graph,
                ident,
                preferred=req.mentor_id,
                cancelled=stop.is_set,
                deadline=deadline,
                max_rounds=req.max_rounds,
                strict_rounds=req.strict_rounds,
                scheduler_mode=req.scheduler_mode,
                model_provider=req.model_provider,
                student_personas=student_personas,
            )
        except CancelledError:
            store.cancel(key, ident)
            raise HTTPException(409, "回合已被打断")
        except Exception:
            metrics.inc("collab_mas_turns_failed_total")
            store.cancel(key, ident)
            raise
        finally:
            stop.set()
            running.pop(ident, None)
        if not store.commit_result(key, ident, world, graph, result):
            raise HTTPException(409, "回合已失效")
        metrics.inc("collab_mas_turns_completed_total")
        response = {
            "turn_id": ident,
            "session_id": req.session_id,
            "rounds_executed": result.rounds_executed,
            "stop_reason": result.stop_reason,
            "supervisor_intervened": result.supervisor_intervened,
            "final_reply": result.final_reply,
            "final_confidence": result.final_confidence,
            "segments": [s.model_dump() for s in result.segments],
            "runtime_mode": result.debug_meta.get("runtime_mode"),
            "active_model": result.debug_meta.get("active_model"),
            "bot_llm_trace": result.debug_meta.get("bot_llm_trace"),
            "supervisor_synthesis": result.debug_meta.get("supervisor_synthesis") or "",
            "student_personas": result.debug_meta.get("student_personas") or [],
            "web_search": result.debug_meta.get("web_search"),
            "followup_suggestions": result.debug_meta.get("followup_suggestions") or [],
            "clarification_widgets": result.debug_meta.get("clarification_widgets") or [],
            "mentor_recommendations": result.debug_meta.get("mentor_recommendations"),
            "roundtable_v1_17": result.debug_meta.get("roundtable_v1_17"),
            "emotion_quality": result.debug_meta.get("emotion_quality"),
            "emotion_4d": result.debug_meta.get("emotion_4d"),
            "empathy_gate": result.debug_meta.get("empathy_gate"),
            "empathy_continuity": result.debug_meta.get("empathy_continuity"),
            "response_budgets": result.debug_meta.get("response_budgets") or [],
            "unbounded_rounds": bool(result.debug_meta.get("unbounded_rounds", False)),
            "query_decomposition": result.debug_meta.get("query_decomposition"),
            "context_memory": result.debug_meta.get("context_memory"),
            "butler": result.debug_meta.get("butler"),
        }
        if idempotency_key:
            store.idem_put(user, idempotency_key, "roundtable_loop", _fingerprint(req.model_dump()), response)
            return JSONResponse(response, headers={"Idempotency-Replayed": "false"})
        return response

    @app.post("/api/v1/roundtable/loop/stream")
    def roundtable_loop_stream(req: RoundtableLoopRequest, user: User):
        """Real-time SSE streaming for the 4-role MAS Roundtable Loop (unlocked rounds, mentors & student personas)."""
        panel_scale = max(1, len(req.mentor_ids or []))
        eff_timeout = min(360, max(deadline_seconds, 120, panel_scale * 35))
        deadline = time.monotonic() + eff_timeout
        key = (user, req.session_id)
        mentor_pool = _valid_mentor_map()
        if req.mentor_id and req.mentor_id not in mentor_pool:
            raise HTTPException(422, "未知导师")
        _validate_mentor_ids(req.mentor_ids)
        _validate_model_provider(req.model_provider)
        student_personas = _resolve_student_personas(req.student_persona_ids)
        with store.transaction() as db:
            world, graph, _ = store.load(db, key)
            twin = store.load_twin(db, user)
            seed_world(world, twin)
            ident = store.append(db, key, "message", req.message)
            inferred = service.confirmed_from_text(req.message)
            if inferred:
                confirmed(world, req.model_copy(update={"confirmed_profile": None, "goal": None}), ident, inferred)
            if req.confirmed_profile is not None or req.goal is not None:
                profile_id = store.append(
                    db, key, "confirmed_profile", req.model_dump_json(exclude={"message", "max_rounds", "strict_rounds", "scheduler_mode"})
                )
                confirmed(world, req, profile_id)
            if req.mentor_ids:
                world.mentor_ids = list(req.mentor_ids)
            world.turn_count += 1
            if not store.claim(db, key, world, graph, ident, ttl=eff_timeout + 60):
                raise HTTPException(409, "当前会话已有进行中的回合")
            stop = Event()
            running[ident] = stop

        async def events():
            loop = asyncio.get_running_loop()
            queue: asyncio.Queue = asyncio.Queue()

            def emit(kind, data):
                if not stop.is_set():
                    loop.call_soon_threadsafe(queue.put_nowait, (kind, data))

            async def run():
                if stop.is_set():
                    raise CancelledError()
                return await asyncio.to_thread(
                    service.run_roundtable_loop,
                    req.message,
                    world,
                    graph,
                    ident,
                    preferred=req.mentor_id,
                    emit=emit,
                    cancelled=stop.is_set,
                    deadline=deadline,
                    max_rounds=req.max_rounds,
                    strict_rounds=req.strict_rounds,
                    scheduler_mode=req.scheduler_mode,
                    model_provider=req.model_provider,
                    student_personas=student_personas,
                )

            def frame(kind, data):
                return f"event: {kind}\ndata: {json.dumps(data, ensure_ascii=False)}\n\n"

            def interrupted_done():
                return frame(
                    "done",
                    {
                        "turn_id": ident,
                        "session_id": req.session_id,
                        "stop_reason": "interrupted",
                        "interrupted": True,
                        "final_reply": "",
                        "final_confidence": 0.0,
                        "segments": [],
                    },
                )

            def _build_loop_timeout_result(observed_rounds: int, observed_calls: int, started_at: float) -> TurnResult:
                notice = (
                    "圆桌讨论时间已达上限，系统已停止等待并保存当前超时记录。"
                    "建议适当减少讨论轮次、导师人数或切换云端模型后继续。"
                )
                # Use RoundtableSupervisor system speaker so Mentor 0's already-completed bubble is NEVER overwritten.
                seg = ReplySegment(
                    text=notice,
                    speaker="RoundtableSupervisor",
                    speaker_name="圆桌系统提醒",
                    evidence_refs=[ident],
                    verdict="unverified",
                    confidence=0.25,
                    verify_note="roundtable_timeout_fallback",
                )
                return TurnResult(
                    session_id=req.session_id,
                    turn_index=world.turn_count,
                    escalation_level=max(1, observed_rounds),
                    intent_kind=world.active_topic or "pathway",
                    drift_probability=0.0,
                    supervisor_intervened=True,
                    final_reply=notice,
                    final_confidence=0.25,
                    stop_reason="timeout",
                    rounds_executed=max(1, observed_rounds),
                    llm_calls_used=max(1, observed_calls),
                    tokens_used=0,
                    latency_ms=round((time.monotonic() - started_at) * 1000.0, 2),
                    structural_continuity=True,
                    segments=[seg],
                    utterance_id=ident,
                    evidence_used=[],
                    world_model_version=world.version,
                    debug_meta={"timeout_fallback": True},
                )

            work = asyncio.create_task(run())
            work.add_done_callback(lambda t: None if t.cancelled() else t.exception())
            stream_started = time.monotonic()
            observed_rounds = 1
            observed_calls = 0
            try:
                yield frame("started", {"turn_id": ident, "architecture": "v1.20_4role_roundtable_loop"})
                while not work.done() or not queue.empty():
                    if stop.is_set():
                        yield frame("interrupted", {"turn_id": ident})
                        yield interrupted_done()
                        return
                    if time.monotonic() >= deadline and not work.done():
                        stop.set()
                        try:
                            await asyncio.wait_for(asyncio.shield(work), timeout=0.35)
                        except BaseException:
                            pass
                        timeout_res = _build_loop_timeout_result(observed_rounds, observed_calls, stream_started)
                        committed = await asyncio.to_thread(store.commit_timeout, key, ident, timeout_res)
                        done_data = timeout_res.model_dump()
                        done_data["turn_id"] = ident
                        done_data["persisted"] = bool(committed)
                        yield frame("timeout", {"turn_id": ident, "persisted": bool(committed)})
                        for seg in timeout_res.segments:
                            yield frame("segment", seg.model_dump())
                        yield frame("done", done_data)
                        return
                    try:
                        kind, data = await asyncio.wait_for(
                            queue.get(), timeout=max(0.001, min(0.10, deadline - time.monotonic()))
                        )
                    except asyncio.TimeoutError:
                        continue
                    if stop.is_set():
                        yield frame("interrupted", {"turn_id": ident})
                        yield interrupted_done()
                        return
                    if kind in {"mentor_typing_start", "mentor_token_start", "mentor_draft", "mentor"}:
                        observed_calls += 1
                    elif kind == "discussion_round_start":
                        observed_rounds = max(observed_rounds, int((data or {}).get("round", 1) or 1))
                    yield frame(kind, data)
                result = work.result()
                if stop.is_set() or not await asyncio.to_thread(store.commit_result, key, ident, world, graph, result):
                    yield frame("interrupted", {"turn_id": ident})
                    yield interrupted_done()
                    return
                metrics.inc("collab_mas_turns_completed_total")
                for segment in result.segments:
                    yield frame("segment", segment.model_dump())
                yield frame("done", result.model_dump())
            except CancelledError:
                raise
            except Exception:
                metrics.inc("collab_mas_turns_failed_total")
                logger.exception("Roundtable loop SSE failed")
                yield frame("error", {"turn_id": ident, "message": "圆桌循环回合暂时无法完成"})
                yield frame(
                    "done",
                    {
                        "turn_id": ident,
                        "session_id": req.session_id,
                        "stop_reason": "error",
                        "error": True,
                        "final_reply": "",
                        "final_confidence": 0.0,
                        "segments": [],
                    },
                )
            finally:
                stop.set()
                running.pop(ident, None)
                with CancelScope(shield=True):
                    await asyncio.to_thread(store.cancel, key, ident)

        return StreamingResponse(
            events(),
            media_type="text/event-stream",
            headers={"Cache-Control": "no-store", "X-Accel-Buffering": "no"},
        )

    # ------------------------------------------------------------------
    # LEPIS 3-Mode Interactive Prototype, Growth & Quality Routes
    # ------------------------------------------------------------------
    @app.get("/", response_class=HTMLResponse)
    def interactive_demo_page():
        """Serve built zhiwu-roundtable SPA when ZHIWU_SERVE_FRONTEND_DIST is configured, else built-in demo UI."""
        dist_env = (os.getenv("ZHIWU_SERVE_FRONTEND_DIST") or "").strip()
        if dist_env:
            dist_dir = Path(dist_env).resolve()
            index_file = dist_dir / "index.html"
            if index_file.is_file():
                return FileResponse(index_file)
        return HTMLResponse(
            DEMO_UI_HTML,
            headers={
                "Content-Security-Policy": (
                    "default-src 'self'; script-src 'self' 'unsafe-inline'; style-src 'self' 'unsafe-inline'; "
                    "img-src 'self' data:; connect-src 'self'; object-src 'none'; base-uri 'self'; frame-ancestors 'none'"
                ),
                "X-Content-Type-Options": "nosniff",
                "X-Frame-Options": "DENY",
            },
        )

    @app.get("/api/v1/personas/cards")
    def personas_cards(_user: OptionalUser):
        """Mode 1 (主动选卡): All built-in + dynamically added student cards & mentor cards (unlimited)."""
        return curated_catalog.get_cards()

    @app.get("/api/v1/personas/custom")
    def list_custom_personas(_user: OptionalUser):
        """List all dynamically added custom student & mentor personas."""
        return curated_catalog.list_custom_personas()

    @app.post("/api/v1/personas")
    def create_persona(req: PersonaCreateRequest, _user: AdminUser):
        """Dynamically add a new student or mentor persona anytime (syncs both catalog & live roundtable)."""
        norm_role: Literal["student", "teacher"] = "teacher" if req.role in {"teacher", "mentor"} else "student"
        try:
            persona = curated_catalog.add_persona(
                role=norm_role,
                name=req.name,
                persona_id=req.persona_id,
                cluster_name=req.cluster_name,
                focus=req.focus,
                speaking_style=req.speaking_style,
                fields=req.fields,
                knowledge_boundary=req.knowledge_boundary,
                negative_triggers=req.negative_triggers,
                positive_triggers=req.positive_triggers,
                emotional_baseline=req.emotional_baseline,
            )
            if norm_role == "teacher" and hasattr(service.personas, "build_custom_mentor_persona"):
                mentor_obj = service.personas.build_custom_mentor_persona(
                    name=persona.synthetic_name,
                    role_id=persona.persona_id,
                    focus=req.focus or persona.cluster_name,
                    cluster_name=persona.cluster_name,
                    speaking_style=persona.speaking_style,
                    knowledge_boundary=persona.knowledge_boundary,
                    negative_triggers=persona.negative_triggers,
                    positive_triggers=persona.positive_triggers,
                    emotional_baseline=req.emotional_baseline,
                )
                try:
                    service.personas.add_or_update_custom_mentor(mentor_obj)
                except ValueError:
                    curated_catalog.remove_persona(persona.persona_id)
                    raise
        except ValueError as exc:
            raise HTTPException(422, str(exc)) from exc
        return {
            "status": "created",
            "role": norm_role,
            "persona_id": persona.persona_id,
            "persona": {
                "persona_id": persona.persona_id,
                "role": persona.role,
                "synthetic_name": persona.synthetic_name,
                "cluster_name": persona.cluster_name,
                "speaking_style": persona.speaking_style,
                "knowledge_boundary": persona.knowledge_boundary,
                "negative_triggers": persona.negative_triggers,
                "fields": persona.fields,
                "is_custom": True,
            },
            "cards": curated_catalog.get_cards(),
            "mentors": service.personas.list_all_mentors() if hasattr(service.personas, "list_all_mentors") else [],
        }

    @app.patch("/api/v1/personas/{persona_id}")
    def update_persona(persona_id: str, req: PersonaUpdateRequest, _user: AdminUser):
        """Update an existing dynamically added custom persona."""
        try:
            updated = curated_catalog.update_persona(
                persona_id,
                name=req.name,
                cluster_name=req.cluster_name,
                focus=req.focus,
                speaking_style=req.speaking_style,
                fields=req.fields,
                knowledge_boundary=req.knowledge_boundary,
                negative_triggers=req.negative_triggers,
                positive_triggers=req.positive_triggers,
                emotional_baseline=req.emotional_baseline,
            )
            if updated.role == "teacher" and hasattr(service.personas, "build_custom_mentor_persona"):
                existing_mentor = _valid_mentor_map().get(updated.persona_id)
                preserved_baseline = (
                    req.emotional_baseline
                    if req.emotional_baseline is not None
                    else (
                        float(getattr(existing_mentor, "emotional_baseline", 5.5))
                        if existing_mentor is not None
                        else round(float(updated.behavior_params.emotional_stability) * 10.0, 2)
                    )
                )
                mentor_obj = service.personas.build_custom_mentor_persona(
                    name=updated.synthetic_name,
                    role_id=updated.persona_id,
                    focus=req.focus or updated.fields.get("guidance_focus") or updated.cluster_name,
                    cluster_name=updated.cluster_name,
                    speaking_style=updated.speaking_style,
                    knowledge_boundary=updated.knowledge_boundary,
                    negative_triggers=updated.negative_triggers,
                    positive_triggers=updated.positive_triggers,
                    emotional_baseline=preserved_baseline,
                )
                service.personas.add_or_update_custom_mentor(mentor_obj)
        except KeyError as exc:
            raise HTTPException(404, str(exc)) from exc
        except ValueError as exc:
            raise HTTPException(422, str(exc)) from exc
        return {
            "status": "updated",
            "persona_id": updated.persona_id,
            "cards": curated_catalog.get_cards(),
            "mentors": service.personas.list_all_mentors() if hasattr(service.personas, "list_all_mentors") else [],
        }

    @app.delete("/api/v1/personas/{persona_id}")
    def delete_persona(persona_id: str, _user: AdminUser):
        """Delete a dynamically added custom student or mentor persona (built-in personas are protected)."""
        try:
            removed_role = curated_catalog.remove_persona(persona_id)
        except KeyError as exc:
            raise HTTPException(404, str(exc)) from exc
        except ValueError as exc:
            raise HTTPException(422, str(exc)) from exc
        if removed_role == "teacher" and hasattr(service.personas, "remove_custom_mentor"):
            try:
                service.personas.remove_custom_mentor(persona_id)
            except (KeyError, ValueError):
                pass
        return {
            "status": "deleted",
            "persona_id": persona_id,
            "role": removed_role,
            "cards": curated_catalog.get_cards(),
            "mentors": service.personas.list_all_mentors() if hasattr(service.personas, "list_all_mentors") else [],
        }

    @app.post("/api/v1/personas/match")
    def personas_match(req: PersonaMatchRequest, _user: OptionalUser):
        """Mode 2 (被动匹配推荐): Top-K similarity percentage ranking with strict group-persona isolation."""
        grade_val = req.grade
        if isinstance(grade_val, int):
            grade_str = {1: "大一", 2: "大二", 3: "大三", 4: "大四", 5: "大五", 6: "研一"}.get(
                grade_val, f"大{grade_val}"
            )
        else:
            grade_str = str(grade_val or "")
        concern_parts = [p for p in (req.concern, req.text, req.background) if p]
        if req.courses:
            concern_parts.append("已修课程：" + "、".join(req.courses))
        if req.weeklyHours is not None:
            concern_parts.append(f"每周可用{req.weeklyHours:g}小时")
        profile = {
            "major": req.major,
            "grade": grade_str,
            "school_tier": req.school_tier,
            "goal": req.goal or req.text,
            "text": req.text,
            "background": req.background,
            "courses": list(req.courses or []),
            "weekly_hours": req.weeklyHours,
            "concern": "；".join(concern_parts),
        }
        top_k = int(req.top_k or req.topK or 5)
        return curated_catalog.match_student(profile, top_k=top_k)

    @app.post("/api/v1/roundtable/bystander")
    def roundtable_bystander(req: BystanderRoundtableRequest, _user: User):
        """Mode 3 (旁观者多师生圆桌): Fully unlocked student & mentor counts + customizable rounds + optional LLM."""
        _validate_model_provider(req.model_provider)
        llm_provider = None
        if req.use_llm and hasattr(service.registry, "get"):
            try:
                llm_provider = (
                    service.registry.get(req.model_provider, ignore_override=True)
                    if req.model_provider
                    else service.registry.get()
                )
            except TypeError:
                llm_provider = service.registry.get(req.model_provider)
        try:
            return curated_catalog.run_bystander_roundtable(
                req.student_ids,
                req.mentor_ids,
                topic=req.topic,
                initial_mood=req.initial_mood,
                rounds=req.rounds,
                llm_provider=llm_provider,
                use_llm=req.use_llm,
            )
        except ValueError as exc:
            raise HTTPException(422, str(exc)) from exc

    @app.post("/api/v1/personas/growth")
    def personas_growth(req: PersonaGrowthRequest, _user: User):
        """Doc 2/3 §3.5: Annual growth snapshots with persistent states, consistency check & session handoff."""
        try:
            return curated_catalog.run_growth_simulation(
                req.persona_id,
                start_year=req.start_year,
                years=req.years,
                library_mode=req.library_mode,
                seed=req.seed,
            )
        except ValueError as exc:
            raise HTTPException(404, str(exc)) from exc

    @app.get("/api/v1/personas/quality-audit")
    def personas_quality_audit(_user: OptionalUser):
        """S9 Live 5-metric quality gate (SV/DP.P/DP.R/IPC/Div) + 4D role fidelity + Template F."""
        return curated_catalog.get_quality_audit()

    @app.post("/api/v1/emotion/score-4d")
    def score_emotion_4d(req: Emotion4DScoreRequest, _user: OptionalUser):
        """v1.22.1 Evaluate 4D [喜, 怒, 哀, 惧] emotion scores, signed per-word (+/-) impacts & Q->A response policy."""
        engine = get_four_dim_emotion_engine()
        res = engine.score_text(req.text, prev_state=req.prev_state, turn_index=req.turn_index)
        return res.model_dump()

    @app.post("/api/v1/query/decompose")
    def decompose_query_api(req: QueryDecomposeRequest, _user: OptionalUser):
        """v1.22.2 MA-RAG + Exclusion-RAG multi-intent query decomposition & entity polarity separation."""
        plan = decompose_compound_query(
            req.message,
            profile_major=req.profile_major,
            prev_active_schools=req.prev_active_schools,
            prev_excluded_schools=req.prev_excluded_schools,
        )
        return plan.model_dump()

    @app.post("/api/v1/emotion/empathy-eval")
    def evaluate_empathy_api(req: EmpathyEvalRequest, _user: OptionalUser):
        """v3.3.0 Evaluate 4D emotion + Empathy Trigger Gate + Causal Appraisal Chain + emotion-word budget."""
        e4d_res = get_four_dim_emotion_engine().score_text(
            req.text, prev_state=req.prev_emotion_4d, turn_index=req.turn_index
        )
        distress = detect_student_distress(req.text)
        emp_res = get_empathy_engine().evaluate(
            req.text,
            emotion_4d=e4d_res.model_dump(),
            student_distress=distress,
            prev_state=req.prev_empathy_state,
            context_memory=req.context_memory,
            turn_index=req.turn_index,
        )
        return {
            "emotion_4d": e4d_res.model_dump(),
            "empathy_gate": emp_res.model_dump(),
        }

    @app.post("/api/v1/budget/weight")
    def evaluate_response_weight_api(req: ResponseWeightRequest, _user: OptionalUser):
        """v3.3.0 Evaluate TALE-based response weight & 1x–4x dynamic context/generation budget."""
        decomp = decompose_compound_query(req.query)
        plan = ResponseWeightEvaluator().evaluate(
            role_id=req.role_id,
            query=req.query,
            topic=req.topic,
            round_index=req.round_index,
            panel_index=req.panel_index,
            evidence_count=req.evidence_count,
            facts_count=req.facts_count,
            open_conflicts_count=req.open_conflicts_count,
            query_decomposition=decomp.model_dump(),
            tier_gap_level=req.tier_gap_level,
            empathy_score=req.empathy_score,
            empathy_triggered=req.empathy_triggered,
            history_turns_available=req.history_turns_available,
        )
        return plan.model_dump()

    from .butler_api import create_butler_router
    from .roundtable_live_api import create_roundtable_live_router
    from .speech_api import create_speech_router

    live_router, get_live_session_fn, export_live_session_fn = create_roundtable_live_router(service, store=store)
    app.include_router(live_router)
    app.include_router(create_speech_router())
    app.include_router(
        create_butler_router(
            service=service,
            store=store,
            dep_user=request_user,
            dep_optional_user=request_optional_user,
            dep_admin=request_admin,
        )
    )

    # Optional single-origin SPA asset hosting when ZHIWU_SERVE_FRONTEND_DIST points to a Vite dist/ directory
    dist_env = (os.getenv("ZHIWU_SERVE_FRONTEND_DIST") or "").strip()
    if dist_env:
        dist_root = Path(dist_env).resolve()
        if (dist_root / "index.html").is_file():
            @app.get("/{full_path:path}", include_in_schema=False)
            def serve_frontend_spa(full_path: str):
                if full_path.startswith(("api/", "healthz", "metrics", "docs", "openapi.json")):
                    raise HTTPException(404, "Not Found")
                candidate = (dist_root / full_path).resolve()
                try:
                    candidate.relative_to(dist_root)
                except ValueError as exc:
                    raise HTTPException(404, "Not Found") from exc
                if candidate.is_file():
                    return FileResponse(candidate)
                return FileResponse(dist_root / "index.html")

    return app
