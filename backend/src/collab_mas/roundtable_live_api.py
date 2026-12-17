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
    enableThinking: bool = False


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


def _resolve_soft_turn_cap(config: LiveInterviewConfig) -> tuple[bool, int]:
    """Return (adaptive_enabled, effective_soft_cap) honoring brief/standard/deep depth."""
    adaptive = bool(config.adaptiveConvergence or config.depth is not None)
    if not adaptive:
        return False, int(config.maxTurns)
    cap = _DEPTH_SOFT_CAP.get(str(config.depth or "standard"), int(config.maxTurns))
    return True, max(3, min(int(config.maxTurns), cap))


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
    """Extract concise headline, takeaway bullets, and exact character highlight spans."""
    clean = re.sub(r"\s+", " ", (text or "")).strip()
    if not clean:
        return "", [], []
    sents = [s.strip() for s in re.split(r"(?<=[。！？!?；;])", clean) if s.strip()]
    headline = (sents[0] if sents else clean)[:64].rstrip("，,；; ")
    highlights: list[str] = []
    for s in sents:
        if len(s) >= 8 and s not in highlights:
            highlights.append(s[:110])
        if len(highlights) >= 2:
            break
    if not highlights:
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
) -> str:
    """Build a concise 1-sentence thinking summary displayed under the mentor orb loader."""
    course_hint = f"及已修{'/'.join(courses[:2])}" if courses else ""
    action_hint = (
        "收束行动清单与止损标准"
        if action in {"converge_finalize", "summarize_close"}
        else "评估可行性、风险与优先级"
    )
    return (
        f"{speaker['name']}正在结合{config.major}每周{config.weeklyHours:g}小时约束{course_hint}，"
        f"从{speaker['expertise']}视角{action_hint}。"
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
                "soft_turn_cap": rec["soft_turn_cap"],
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
            world = SharedWorldModel(session_id=data["id"])
            world.profile.major = config_obj.major
            world.profile.grade = data["grade_cn"]
            world.profile.completed_courses = list(data["courses"])
            world.profile.available_weekly_hours = float(config_obj.weeklyHours)
            world.profile.key_constraints = list(config_obj.constraints or [])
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
                "soft_turn_cap": int(data["soft_turn_cap"]),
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
    adaptive_enabled, soft_turn_cap = _resolve_soft_turn_cap(config)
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
        "soft_turn_cap": soft_turn_cap,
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
    excerpt: str,
    source_url: str | None = None,
    source_category: str = "policy_doc",
    authority_level: str = "verified_kb",
    is_policy_doc: bool = True,
) -> str:
    for existing in rec["evidence"]:
        if existing["id"] == ev_id:
            return ev_id
    item = _sanitize_evidence_item(
        {
            "id": ev_id,
            "status": "available",
            "exportStatus": "available",
            "label": label[:80],
            "locator": locator[:160],
            "excerpt": excerpt[:360],
            "sourceUrl": source_url,
        }
    )
    rec["evidence"].append(item)
    rec.setdefault("evidence_meta", {})[ev_id] = {
        "sourceCategory": source_category,
        "authorityLevel": authority_level,
        "isPolicyDoc": is_policy_doc,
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
        evidence_meta[full_id] = _classify_evidence_meta(ev_item, sanitized=sanitized)

    # 1) RAG-first retrieval from controllable local knowledge base (prioritized over noisy web snippets)
    if callable(getattr(service, "retrieve", None)):
        try:
            rag_hits = service.retrieve(prompt, None) or []
            for ev_item in list(rag_hits)[:4]:
                _collect_ev(ev_item)
        except Exception:
            pass

    try:
        loop_kwargs: dict[str, Any] = {
            "deadline": time.monotonic() + 5.5,
            "max_rounds": 1,
        }
        if config.modelProvider:
            loop_kwargs["model_provider"] = config.modelProvider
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


def _advance_live_turn(rec: dict[str, Any], service: Any, *, forced_speaker_id: str | None = None) -> None:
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
        and not is_last
        and decision.chosen_action == "student_followup"
        and last_role_type == "mentor"
        and (remaining >= max(1, len(unspoken_teachers)))
    )

    final_open_qs = [
        f"需结合{config.major}官方最新培养方案/招生简章核实具体门槛，并按每周 {config.weeklyHours:g} 小时完成 4 周复盘。"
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
        next_open = [f"针对学生追问「{fu.utterance[:26]}…」，具体执行优先级与量化止损指标是什么？"]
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
                    "before": f"每周 {config.weeklyHours:g} 小时",
                    "after": f"每周 {config.weeklyHours:g} 小时（已结合上轮建议细化优先级约束）",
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

        ev_id = ""
        if rec["evidence"]:
            idx_ev = (seq - 2) % len(rec["evidence"])
            ev_id = rec["evidence"][idx_ev]["id"]
        if not ev_id:
            ev_id = _ensure_evidence_item(
                rec,
                ev_id=f"{rec['id']}-ev-{seq}",
                label=f"{speaker['expertise']}规章与培养方案核查",
                locator=f"学生条件：{config.major}·{grade_cn}·{config.weeklyHours:g}h/周"
                + (f"·已修{'/'.join(courses[:2])}" if courses else ""),
                excerpt=(
                    rec["mentor_texts"].get(speaker["id"])
                    or f"结合{config.major}{grade_cn}、每周{config.weeklyHours:g}小时约束与目标「{config.goal[:36]}」，"
                    f"从{speaker['expertise']}维度建议按4周验证周期推进并核对官方最新培养方案与招生简章。"
                ),
            )

        mentor_reply = ""
        if spoken_counts.get(speaker["id"], 0) == 0 and rec["mentor_texts"].get(speaker["id"]):
            mentor_reply = rec["mentor_texts"][speaker["id"]]
        else:
            last_stu_q = rec["prior_student_lines"][-1] if rec["prior_student_lines"] else config.goal
            course_part = f"基于你已修的{'、'.join(courses[:3])}基础，" if courses else ""
            if is_last:
                mentor_reply = (
                    f"从{speaker['expertise']}视角收束总结：{course_part}在每周 {config.weeklyHours:g} 小时预算下，"
                    f"针对你关心的「{last_stu_q[:32]}」，建议按“周中碎片打基础+周末整块出产出”拆分未来 4 周清单，"
                    f"并以阶段性摸底或作业/复现完成率作为止损切换指标；具体门槛须以本校或目标院校当届官网为准。"
                )
            else:
                mentor_reply = (
                    f"从{speaker['expertise']}视角回应你的问题：{course_part}结合{config.major}{grade_cn}与每周 {config.weeklyHours:g} 小时约束，"
                    f"针对「{last_stu_q[:34]}」建议先完成 2 周最小闭环验证，确认投入产出比与先修衔接后再锁定下一阶段梯度。"
                )

        zod_action = "switch_topic" if decision.chosen_action == "switch_topic" and not is_last else "supplement"
        topic_lbl = (
            "行动收敛"
            if is_last
            else (decision.target_topic if zod_action == "switch_topic" and decision.target_topic else speaker["expertise"])
        )
        if topic_lbl not in covered:
            covered.append(topic_lbl)
        next_open = (
            final_open_qs
            if is_last
            else [f"在每周 {config.weeklyHours:g} 小时与当前已修课程前提下，如何设置阶段止损与备选路径？"]
        )

        t_headline, t_highlights, t_spans = _extract_headline_and_highlights(mentor_reply)
        thinking_summary = _build_thinking_summary(speaker, config, courses, decision.chosen_action)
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
                "reason": (
                    f"[管家动态调度 action={decision.chosen_action}, topology={topology.topology_mode}, "
                    f"score={decision.candidates[0].total_score:.2f}] {decision.rationale}"
                ),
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
                    "verdict": "verified",
                    "confidence": 0.82,
                }
            ],
            open_questions=next_open,
        )

    turns.append(turn_obj)
    rec["version"] = int(rec["version"]) + 1

    # Adaptive convergence & early termination when depth/adaptiveConvergence is enabled
    # Keep `progressAfter.remainingTurns === config.maxTurns - turn.seq` for validateInterview.ts!
    all_teachers_spoke = all(spoken_counts.get(t["id"], 0) >= 1 for t in teachers)
    soft_cap = int(rec.get("soft_turn_cap") or max_turns)
    should_converge = (
        bool(rec.get("adaptive_convergence"))
        and forced_speaker_id is None
        and turn_obj["roleId"] != student["id"]
        and all_teachers_spoke
        and len(turns) >= max(3, len(teachers) + 1)
        and len(turns) < max_turns
        and (
            len(turns) >= soft_cap
            or decision.chosen_action in {"converge_finalize", "summarize_close"}
            or len(covered) >= max(3, len(teachers) + 1)
        )
    )
    if should_converge:
        rec["converged"] = True
        rec["convergence_note"] = (
            f"各位导师核心观点已收敛（覆盖 {len(covered)} 项关键议题，于第 {len(turns)}/{max_turns} 轮提前收敛结束）。"
        )
        rec["stage"] = "finalize"
        _finalize_live_result(rec)
    elif len(turns) >= max_turns:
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

    recommendations: list[dict[str, Any]] = []
    for idx, teacher in enumerate(teachers, start=1):
        t_turn = next((t for t in reversed(turns) if t["roleId"] == teacher["id"]), None)
        if not t_turn:
            continue
        ev_ids = list(t_turn["decision"].get("evidenceIds") or [])
        if not ev_ids and rec["evidence"]:
            ev_ids = [rec["evidence"][0]["id"]]
        conds = [
            f"适用于{config.major}大{config.grade}学生",
            f"每周可稳定投入 {config.weeklyHours:g} 小时",
        ]
        if courses:
            conds.append(f"基于已修课程：{'、'.join(courses[:3])}")
        rec_text = t_turn["text"][:200]
        rec_headline, rec_highlights, rec_spans = _extract_headline_and_highlights(rec_text)
        recommendations.append(
            {
                "id": f"{rec['id']}-rec-{idx}",
                "roleId": teacher["id"],
                "turnId": t_turn["id"],
                "headline": rec_headline,
                "highlights": rec_highlights,
                "highlightSpans": rec_spans,
                "text": rec_text,
                "conditions": conds,
                "kind": "role_opinion",
                "evidenceIds": ev_ids,
                "pendingChecks": ["核对目标高校或本校最新官方培养方案/招生简章与时间节点"],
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
                        "label": "待核实引用资料",
                        "locator": f"引用编号：{ref}",
                    }
                )
            )
    rec["evidence"] = sanitized_evidence

    # Aggregate authoritative RAG/policy documents for ResultPage evidence panel
    document_evidence: list[dict[str, Any]] = []
    rag_count = 0
    web_count = 0
    for ev in sanitized_evidence:
        meta = ev_meta.get(ev["id"]) or {
            "sourceCategory": "policy_doc" if _POLICY_DOC_RE.search(str(ev.get("label", ""))) else "rag_kb",
            "authorityLevel": "verified_kb",
            "isPolicyDoc": True,
        }
        cat = meta["sourceCategory"]
        if cat == "official_web":
            web_count += 1
        else:
            rag_count += 1
        doc_card: dict[str, Any] = {
            "id": ev["id"],
            "title": ev.get("label") or "知识库参考依据",
            "status": ev["status"],
            "sourceCategory": cat,
            "authorityLevel": meta["authorityLevel"],
            "isPolicyDoc": bool(meta.get("isPolicyDoc", True)),
            "locator": ev.get("locator") or "",
            "citedByTurnIds": cited_by_turns.get(ev["id"], []),
        }
        if ev["status"] == "available":
            if ev.get("excerpt"):
                doc_card["excerpt"] = ev["excerpt"]
            if ev.get("sourceUrl"):
                doc_card["sourceUrl"] = ev["sourceUrl"]
        document_evidence.append(doc_card)

    final_oqs = list(turns[-1]["progressAfter"]["openQuestions"])
    ev_catalog = {e["id"]: e for e in rec["evidence"]}
    verif = butler.verifiability_evaluator.evaluate(
        advice_items=recommendations,
        evidence_catalog=ev_catalog,
        student_profile={
            "major": config.major,
            "grade": rec["grade_cn"],
            "completed_courses": courses,
            "available_weekly_hours": config.weeklyHours,
        },
        student_goal=config.goal,
    )
    rec["butler_trace"]["verifiability"] = verif.model_dump()
    rec["butler_trace"]["memory_summary"] = rec["memory_mgr"].store.summary()
    rec["butler_trace"]["state_graph_metrics"] = rec["state_graph"].coordination_metrics()

    summary_headline = (
        recommendations[0]["headline"]
        if recommendations
        else f"已围绕「{config.goal[:28]}」完成多导师评估与行动收敛"
    )
    summary_highlights = [r["headline"] for r in recommendations if r.get("headline")][:4]
    summary_spans = _extract_highlight_spans(summary_headline)
    rec["result"] = {
        "sessionId": rec["id"],
        "headline": summary_headline,
        "highlights": summary_highlights,
        "highlightSpans": summary_spans,
        "reportSummary": {
            "coreThesis": summary_headline,
            "keyActions": summary_highlights,
            "riskAlerts": final_oqs,
            "verifiedEvidenceCount": sum(1 for e in sanitized_evidence if e["status"] == "available"),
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

    def _safe_step(rec: dict[str, Any], *, forced_speaker_id: str | None = None) -> None:
        """Advance one Butler turn or finalize, converting unexpected failures into retryable failed state."""
        try:
            if rec.get("stage") == "finalize" and rec.get("result") is None:
                _finalize_live_result(rec)
                rec["version"] = int(rec["version"]) + 1
            else:
                _advance_live_turn(rec, service, forced_speaker_id=forced_speaker_id)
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
            if req.nextRoleId and req.nextRoleId not in teacher_ids:
                return _error_response(
                    422,
                    "指定的下一位发言老师不在本场圆桌角色中。",
                    code="VALIDATION_ERROR",
                    field_errors={"nextRoleId": "指定的下一位发言老师不在本场圆桌角色中。"},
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
            fu_headline, fu_highlights, fu_spans = _extract_headline_and_highlights(msg)
            fu_emo, new_emo_state = _evaluate_turn_emotion(
                msg,
                prev_state=rec.get("emotion_state"),
                turn_index=seq,
            )
            rec["emotion_state"] = new_emo_state
            rec.setdefault("emotion_trajectory", []).append({"seq": seq, "roleId": student["id"], **fu_emo})
            next_open = [f"针对实时追问「{msg[:28]}」，具体建议与下一步动作是什么？"]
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
                            f"用户在讨论中途介入追问并指定 {req.nextRoleId} 回应。"
                            if req.nextRoleId
                            else "用户在讨论中途人工介入补充真实情况，管家已即时同步记忆并重排议程。"
                        ),
                        "evidenceIds": [],
                    },
                    "progressAfter": {
                        "currentTopic": topic_lbl,
                        "coveredTopics": covered,
                        "openQuestions": next_open,
                        "remainingTurns": int(rec["max_turns"]) - seq,
                    },
                    "stateChanges": [
                        {
                            "roleId": student["id"],
                            "field": "人工介入纠正与诉求更新",
                            "before": prev_turn["topic"],
                            "after": msg[:80],
                            "basisTurnId": f"t{seq}",
                            "evidenceIds": [],
                            "confidence": 0.95,
                        }
                    ],
                }
            )
            rec["version"] = int(rec["version"]) + 1
            _safe_step(rec, forced_speaker_id=req.nextRoleId)
            return _render_snapshot(rec, storage_mode=persistence.storage_mode)

    @router.post("/recommendations/teachers")
    def recommend_teachers(req: RecommendationRequest):
        """Rank Butler backend mentor personas by profile, courses, goal & persona radar scores."""
        catalog = _build_catalog(service)
        teachers = [r for r in catalog["roles"] if r.get("type") == "teacher"]
        query_blob = " ".join(
            [req.major, str(req.grade), req.goal, req.background, *req.courses]
        ).lower()
        from .mvp_personas import detect_topic

        detected_topic = detect_topic(query_blob)
        scored: list[dict[str, Any]] = []
        for idx, t in enumerate(teachers):
            exp = str(t.get("expertise") or "")
            name = str(t.get("name") or "")
            hay = f"{exp} {name} {t.get('knowledgeBoundary', '')}".lower()
            radar = _mentor_radar_scores(service, t["id"])
            radar_val = float(radar.get(detected_topic, 65.0)) / 100.0 if detected_topic else 0.65
            score = 0.42 + radar_val * 0.36 - idx * 0.015
            matched_cues: list[str] = []
            for kw, label in (
                ("考研", "考研规划"),
                ("保研", "保研推免"),
                ("定位", "院校定位"),
                ("择校", "择校梯度"),
                ("科研", "科研入门"),
                ("论文", "科研产出"),
                ("实习", "实习就业"),
                ("秋招", "秋招就业"),
                ("课程", "课程取舍"),
                ("选课", "选课规划"),
                ("时间", "时间节奏"),
                ("复试", "复试备考"),
                ("路径", "升学路径"),
            ):
                if kw in query_blob and kw in hay:
                    score += 0.10
                    matched_cues.append(label)
            if req.major and req.major.lower() in hay:
                score += 0.08
                matched_cues.append(req.major)
            score = round(min(0.99, max(0.45, score)), 2)
            reason = (
                f"与你的{'、'.join(list(dict.fromkeys(matched_cues))[:3])}诉求高度匹配，擅长{exp}。"
                if matched_cues
                else f"可从{exp}维度补充关键视角，结合每周 {req.weeklyHours:g} 小时约束给出可执行建议。"
            )
            scored.append(
                {
                    "id": t["id"],
                    "name": name,
                    "expertise": exp,
                    "score": score,
                    "reason": reason,
                }
            )
        scored.sort(key=lambda x: x["score"], reverse=True)
        return {"teachers": scored[: req.topK]}

    @router.post("/recommendations/questions")
    def recommend_questions(req: RecommendationRequest):
        """Generate 3-4 personalized opening questions grounded in student profile & constraints."""
        major = (req.major or "本专业").strip()
        grade_str = (
            {1: "大一", 2: "大二", 3: "大三", 4: "大四", 5: "大五", 6: "研一"}.get(req.grade, f"大{req.grade}")
            if isinstance(req.grade, int)
            else str(req.grade or "当前阶段")
        )
        hrs = f"{req.weeklyHours:g}"
        course_part = f"已修{'、'.join(req.courses[:2])}的基础上，" if req.courses else ""
        goal_hint = req.goal.strip()[:28] if req.goal.strip() else "升学与能力提升"
        questions = [
            f"作为{major}{grade_str}学生，在{course_part}每周仅 {hrs} 小时可用，围绕「{goal_hint}」应如何排定前 4 周优先级？",
            f"针对{major}方向，目前阶段应该优先冲刺科研/项目产出，还是先夯实核心课程与备考基础？",
            f"如何在每周 {hrs} 小时内设计“周中碎片+周末整块”节奏，并设定明确的阶段止损与备选方案？",
            "对照目标院校或项目的最新官方口径，我现在最先需要核验哪 3 项硬门槛与时间节点？",
        ]
        return {"questions": questions}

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
