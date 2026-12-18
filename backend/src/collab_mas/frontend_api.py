"""Vue / Capacitor 前端契约、服务端模式（Server Mode）与真实圆桌引擎的兼容服务。

保留 collab_mas.api 与 roundtable.server 的既有接口，本模块实现：
1. TechStack.md 中的全部 /api/v1 契约（100% 向后兼容）：
   目录、匿名凭据、幂等创建、逐轮快照、恢复、结果、证据和导出。
2. Server Mode（带服务器的选项）：
   - SQLite WAL 统一持久化用户账号、跨设备项目与历史会话、StudentProfileState、
     跨会话 StudentTwin、MemoryUnit 与 LayeredPersona（Fixed / Stable / Adaptive）。
   - 本地量化 Qwen4 服务状态探测与零 DeepSeek 外呼保障。
   - 只读 LEPIS V4 群体画像目录与 M9 物理隔离动态相似度匹配。
"""
from __future__ import annotations

import copy
import hashlib
import json
import logging
import os
import re
import secrets
import sys
import threading
import uuid
from concurrent.futures import ThreadPoolExecutor
from contextlib import asynccontextmanager
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Literal

from fastapi import FastAPI, Header, HTTPException, Query, Request
from fastapi.exceptions import RequestValidationError
from fastapi.middleware.cors import CORSMiddleware
from fastapi.middleware.gzip import GZipMiddleware
from fastapi.responses import FileResponse, JSONResponse, Response
from pydantic import BaseModel, ConfigDict, Field
from starlette.exceptions import HTTPException as StarletteHTTPException

from .models.openai_compat import OpenAICompatProvider
from .models.registry import (
    DEFAULT_LOCAL_QWEN_MODEL,
    build_local_qwen_provider,
    is_server_mode,
    resolve_local_qwen_base_url,
)
from .orchestrator_bridge import RoundtableOrchestratorBridge
from .server_store import LepisPersonaCatalog, ServerStore
from . import roundtable_quality as quality

BACKEND_ROOT = Path(__file__).resolve().parents[2]
if str(BACKEND_ROOT) not in sys.path:
    sys.path.insert(0, str(BACKEND_ROOT))

from roundtable.engine import (  # noqa: E402
    MODEL_ID as ROUNDTABLE_LOCAL_HF_MODEL,
)
from roundtable.engine import (  # noqa: E402
    RoundtableEngine,
    clean_reply,
    extract_grades,
)

logger = logging.getLogger(__name__)


class InterviewConfigModel(BaseModel):
    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True)

    major: str = Field(min_length=1, max_length=40)
    grade: int = Field(ge=1, le=5)
    goal: str = Field(min_length=1, max_length=200)
    weeklyHours: float = Field(gt=0, le=40)
    maxTurns: int = Field(ge=2, le=8)
    courses: list[str] | None = None
    background: str | None = None
    constraints: list[str] | None = None
    depth: Literal["brief", "standard", "deep", "简短", "标准", "深入"] | None = None
    enableThinking: bool | None = None
    modelProvider: str | None = None


class CreateSessionModel(BaseModel):
    model_config = ConfigDict(extra="forbid")

    caseId: str | None = Field(default=None, min_length=1)
    projectId: str | None = Field(default=None, min_length=1, max_length=120)
    config: InterviewConfigModel
    roleIds: list[str] = Field(min_length=2, max_length=6)
    orchestratorEnabled: bool | None = None
    orchestratorTopology: str | None = Field(default=None, max_length=32)


class OrchestratorConfigModel(BaseModel):
    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True)

    enabled: bool | None = None
    topology: str | None = Field(default=None, max_length=32)


class ResumeModel(BaseModel):
    expectedVersion: int = Field(ge=1)


class PauseModel(BaseModel):
    expectedVersion: int | None = Field(default=None, ge=1)
    reason: str | None = Field(default=None, max_length=200)


class FollowupModel(PauseModel):
    model_config = ConfigDict(str_strip_whitespace=True)
    message: str = Field(min_length=1, max_length=1000)
    nextRoleId: str | None = Field(default=None, max_length=100)


class RecommendationProfile(BaseModel):
    model_config = ConfigDict(str_strip_whitespace=True)
    major: str = Field(default="", max_length=80)
    grade: int | str = 2
    weeklyHours: float = Field(default=8, gt=0, le=80)
    goal: str = Field(default="", max_length=1500)
    background: str = Field(default="", max_length=3000)
    text: str = Field(default="", max_length=3000)
    courses: list[str] = Field(default_factory=list, max_length=25)
    constraints: list[str] = Field(default_factory=list, max_length=25)
    topK: int = Field(default=5, ge=1, le=20)


class InterviewPaused(Exception):
    """Stop at a publication boundary and keep confirmed turns."""


class SupplementModel(BaseModel):
    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True)

    text: str = Field(min_length=1, max_length=1000)


class RegisterUserModel(BaseModel):
    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True)

    username: str = Field(min_length=2, max_length=64)
    password: str = Field(min_length=4, max_length=128)
    displayName: str | None = Field(default=None, max_length=64)


class LoginUserModel(BaseModel):
    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True)

    username: str = Field(min_length=1, max_length=64)
    password: str = Field(min_length=1, max_length=128)


class ProfileUpdateModel(BaseModel):
    model_config = ConfigDict(extra="allow", str_strip_whitespace=True)

    displayName: str | None = Field(default=None, max_length=64)
    profile: dict[str, Any] | None = None
    goal: str | None = Field(default=None, max_length=240)
    courses: list[str] | None = None
    background: str | None = Field(default=None, max_length=1000)
    constraints: list[str] | None = None
    weeklyHours: float | None = Field(default=None, gt=0, le=80)
    preferredRoleIds: list[str] | None = None
    layeredPersona: dict[str, Any] | None = None
    memoryNote: str | None = Field(default=None, max_length=300)
    customPersonas: list[dict[str, Any]] | None = None


class ProjectUpsertModel(BaseModel):
    model_config = ConfigDict(extra="allow", str_strip_whitespace=True)

    id: str | None = Field(default=None, max_length=120)
    mode: str = Field(default="live", max_length=16)
    title: str = Field(min_length=1, max_length=120)
    pinned: bool = False
    description: str = Field(default="", max_length=1000)
    config: dict[str, Any] = Field(default_factory=dict)
    roleIds: list[str] = Field(default_factory=list)
    sessionIds: list[str] = Field(default_factory=list)
    customPersonas: list[dict[str, Any]] = Field(default_factory=list)
    notes: str = Field(default="", max_length=4000)
    status: str = Field(default="active", max_length=32)
    updatedAt: float | None = None
    liveStatus: str | None = None
    liveTurns: int | None = None
    liveMaxTurns: int | None = None
    liveRoles: list[dict[str, Any]] | None = None


def _digest(value: str) -> str:
    return hashlib.sha256(value.encode("utf-8")).hexdigest()


def _resolve_session_workers(override: int | None = None) -> int:
    if override is not None:
        raw = int(override)
    else:
        env_raw = os.environ.get("ZHIWU_SESSION_WORKERS", "").strip()
        try:
            raw = int(env_raw) if env_raw else 16
        except ValueError:
            raw = 16
    return max(1, min(64, raw))


def _etag_matches(if_none_match: str, etag: str) -> bool:
    """RFC 7232 weak ETag comparison supporting `*` and comma-separated header lists."""
    if not if_none_match or not etag:
        return False
    target = etag.strip()
    if target.startswith("W/"):
        target = target[2:].strip()
    for part in if_none_match.split(","):
        token = part.strip()
        if not token:
            continue
        if token == "*":
            return True
        if token.startswith("W/"):
            token = token[2:].strip()
        if token == target:
            return True
    return False


_FILE_SHA256_LOCK = threading.Lock()
_FILE_SHA256_CACHE: dict[tuple[str, int, int], str] = {}


def _cached_file_sha256(path: Path) -> str:
    st = path.stat()
    key = (str(path), int(st.st_mtime_ns), int(st.st_size))
    with _FILE_SHA256_LOCK:
        cached = _FILE_SHA256_CACHE.get(key)
        if cached is not None:
            return cached
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1024 * 1024), b""):
            h.update(chunk)
    digest = h.hexdigest()
    with _FILE_SHA256_LOCK:
        _FILE_SHA256_CACHE[key] = digest
    return digest


def _resolve_client_exe_path() -> Path | None:
    raw = os.environ.get("ZHIWU_CLIENT_EXE_PATH", "").strip()
    if not raw:
        return None
    candidate = Path(raw).expanduser().resolve()
    return candidate if candidate.is_file() else None


def _grade_text(grade: int) -> str:
    return ("大一", "大二", "大三", "大四", "研一")[grade - 1]


def _opening(config: dict[str, Any]) -> str:
    courses = "、".join(config.get("courses") or [])
    background = (config.get("background") or "").strip()
    constraints = "、".join(config.get("constraints") or [])
    parts = [
        f"我是{config['major']}专业{_grade_text(config['grade'])}学生，每周大约能投入{config['weeklyHours']:g}小时。",
        f"我希望讨论：{config['goal']}",
    ]
    if courses:
        parts.append(f"已修或正在学习{courses}。")
    if background:
        parts.append(background if background.endswith(("。", "！", "？")) else background + "。")
    if constraints:
        parts.append(f"我的限制条件是{constraints}。")
    parts.append("希望老师给出可以验证的下一步建议。")
    return "".join(parts)


def _evidence_public(item: dict[str, Any]) -> dict[str, Any]:
    """把检索记录投影为前端证据；授权未确认的语料只暴露受限元数据。"""
    ident = str(item.get("pair_id") or item.get("kb_doc_id") or _digest(json.dumps(item, ensure_ascii=False)))
    public = item.get("kb_scope") == "public_admissions" or item.get("source") == "官方招生政策"
    label = str(item.get("source") or "研招网公开招生单位答疑")
    if public:
        payload: dict[str, Any] = {
            "id": ident,
            "status": "available",
            "exportStatus": "available",
            "label": label,
            "locator": str(item.get("student_context") or item.get("question") or ident)[:240],
            "excerpt": str(item.get("mentor_response") or item.get("answer") or "")[:1600],
        }
        url = str(item.get("source_url") or "")
        if url.startswith("https://") and payload["excerpt"].strip():
            payload["sourceUrl"] = url
            return payload
        return {
            "id": ident, "status": "pending", "exportStatus": "pending",
            "label": label, "locator": f"资料编号 {ident}；原文来源待核实",
        }
    return {
        "id": ident,
        "status": "restricted",
        "exportStatus": "restricted",
        "label": label,
        "locator": f"资料编号 {ident}；公开转载与导出授权待项目组复核",
    }


def _orchestrator_status() -> dict[str, Any]:
    return RoundtableOrchestratorBridge().status()


class RoundtableAdapter:
    """把逐事件圆桌引擎包装成逐话轮调用，内部仍使用真实 Supervisor 与模型。"""

    def __init__(self, engine: Any | None = None):
        self.engine = engine or RoundtableEngine()

    @property
    def personas(self) -> list[Any]:
        return self.engine.personas

    def new_session(self, anchor: str, teacher_ids: list[str]) -> Any:
        return self.engine.create_session(anchor, teacher_ids)

    def restore_session(self, record: "InterviewRecord") -> Any:
        session = self.new_session(_opening(record.config), [r["id"] for r in record.roles if r["type"] == "teacher"])
        for turn in record.turns:
            if turn["roleId"] == record.roles[0]["id"]:
                self.accept_student(session, turn["text"])
            else:
                role = next(r for r in record.roles if r["id"] == turn["roleId"])
                session.log.append({
                    "role": "teacher", "persona_id": role["id"], "name": role["name"],
                    "title": role["expertise"], "text": turn["text"], "weight": 0.5,
                })
        session.last_turn = [entry for entry in session.log if entry.get("role") == "teacher"][-1:]
        return session

    def accept_student(self, session: Any, message: str) -> None:
        """复用 chat() 的学生记忆逻辑，但不提前生成教师回复。"""
        message = message.strip()
        session.facts.append(message)
        session.facts = session.facts[-6:]
        session.last_on_task = message
        memories = self.engine.memory_bot.extract(message, session.turn + 1)
        session.memories = self.engine.memory_bot.merge(session.memories, memories)
        session.log.append({"role": "student", "text": message})
        session.turn += 1

    def student_followup(self, session: Any, config: dict[str, Any], previous: str) -> str:
        system = (
            "你是圆桌中的学生，只根据自己的真实背景和上一段教师发言提出一个简短具体的追问。"
            "不要扮演教师，不要给建议，不要编造经历、院校或数字，直接输出一句中文问题。"
        )
        user = (
            f"学生背景：{config['major']}，{_grade_text(config['grade'])}，每周可用{config['weeklyHours']:g}小时。\n"
            f"核心困惑：{config['goal']}\n上一轮各位导师发言摘要：\n{previous[:900]}\n"
            "请围绕如何落实建议或比较不同路径，提出下一句追问："
        )
        raw, _ = self.engine.generate(system, user, max_new_tokens=70)
        text = clean_reply(raw, None, limit=110)
        text = re.sub(r"^学生\s*[:：]", "", text).strip()
        if len(text) < 6:
            text = f"如果每周只有{config['weeklyHours']:g}小时，我应该先验证哪一个步骤？"
        if not text.endswith(("？", "?")):
            text = text.rstrip("。！!") + "？"
        return text

    def speak(self, session: Any, persona_id: str, message: str, speaker_idx: int = 0) -> tuple[dict, list[dict]]:
        """生成一位教师的一次发言，并返回该教师实际使用的检索证据。"""
        persona = self.engine.by_id[persona_id]
        msg_vec = self.engine.embedder.encode([message])[0]
        blend = 0.75 * msg_vec + 0.25 * session.anchor_vec if session.turn > 1 else msg_vec
        norm = float((blend ** 2).sum() ** 0.5)
        active_vec = blend / norm if norm > 1e-6 else msg_vec
        grades = extract_grades(session.anchor + " " + " ".join(session.facts))
        evidence = self.engine._retrieve(message + " " + session.anchor, k=2, student_grades=grades)
        selected = self.engine._pick_persona_evidence(persona, evidence, set())
        context = "\n".join([
            session.anchor,
            *session.facts,
            *(f"{m['key']}：{m['value']}" for m in session.memories),
            *(e["question"] + e["answer"] for e in evidence),
        ])
        prior = [entry for entry in session.log if entry.get("role") == "teacher"]
        sub_round = 1 + sum(entry.get("persona_id") == persona_id for entry in prior)
        peers = [entry for entry in prior if entry.get("persona_id") != persona_id]
        peer = peers[-1] if peers and sub_round > 1 else None
        reply = self.engine._speak(
            session, persona, message, selected, prior, context,
            active_vec=active_vec, student_grades=grades, speaker_idx=speaker_idx,
            sub_round=sub_round, peer=peer,
        )
        reply, selected = self._review_followup(persona, message, reply, selected)
        session.spoke_at[persona_id] = session.turn
        session.log.append({"role": "teacher", **reply})
        session.last_turn = [reply]
        self.engine._update_board(session, message, [reply])
        return reply, selected

    def _review_followup(self, persona: Any, message: str, reply: dict, evidence: list[dict]) -> tuple[dict, list[dict]]:
        if "学生最新约束（覆盖此前资料）：" not in message:
            return reply, evidence
        constraints = quality.extract_constraints(message)
        issue = quality.feedback_issue(reply["text"], constraints)
        if issue not in {"off_topic", "old_budget", "excluded_resource"}:
            return reply, evidence
        raw, _ = self.engine.generate(
            f"你是{persona.name}，专长为{persona.title}。直接回答学生最新问题，先给任务、再给验收方法。"
            "遵守最新时间和资源限制，避免未经核实的政策或条件。",
            message,
            max_new_tokens=225,
        )
        corrected = clean_reply(raw, persona, limit=360)
        if not corrected or quality.feedback_issue(corrected, constraints):
            raise ValueError("导师回应未满足学生最新约束。")
        updated = {**reply, "text": corrected}
        if "_vec" in reply:
            updated["_vec"] = self.engine.embedder.encode([corrected])[0]
        return updated, []

    def prepare_parallel_context(
        self,
        session: Any,
        message: str,
        teacher_ids: list[str],
    ) -> dict[str, Any]:
        """为并行扇出（Simultaneous-Talk）预计算只读快照与正交检索证据切片，避免并发写冲突与同质复述。"""
        msg_vec = self.engine.embedder.encode([message])[0]
        blend = 0.75 * msg_vec + 0.25 * session.anchor_vec if session.turn > 1 else msg_vec
        norm = float((blend ** 2).sum() ** 0.5)
        active_vec = blend / norm if norm > 1e-6 else msg_vec
        grades = extract_grades(session.anchor + " " + " ".join(session.facts))
        evidence = self.engine._retrieve(
            message + " " + session.anchor,
            k=max(2, len(teacher_ids)),
            student_grades=grades,
        )
        used_ev_idx: set[int] = set()
        per_teacher_evidence: dict[str, list[dict]] = {}
        for tid in teacher_ids:
            persona = self.engine.by_id[tid]
            per_teacher_evidence[tid] = self.engine._pick_persona_evidence(persona, evidence, used_ev_idx)

        context = "\n".join([
            session.anchor,
            *list(session.facts),
            *(f"{m['key']}：{m['value']}" for m in list(session.memories)),
            *(e["question"] + e["answer"] for e in evidence),
        ])
        prior_snapshot = [dict(entry) for entry in session.log if entry.get("role") == "teacher"]
        return {
            "active_vec": active_vec,
            "grades": grades,
            "per_teacher_evidence": per_teacher_evidence,
            "prior_snapshot": prior_snapshot,
            "context": context,
        }

    def speak_isolated(
        self,
        session: Any,
        persona_id: str,
        message: str,
        *,
        prepared: dict[str, Any],
        speaker_idx: int = 0,
    ) -> tuple[dict, list[dict]]:
        """在并发 worker 中基于只读快照独立生成单名教师观点，不修改共享 session 状态。"""
        persona = self.engine.by_id[persona_id]
        selected = list(prepared["per_teacher_evidence"].get(persona_id, []))
        prior = prepared["prior_snapshot"]
        sub_round = 1 + sum(entry.get("persona_id") == persona_id for entry in prior)
        peers = [entry for entry in prior if entry.get("persona_id") != persona_id]
        peer = peers[-1] if peers and sub_round > 1 else None
        reply = self.engine._speak(
            session,
            persona,
            message,
            selected,
            prior,
            prepared["context"],
            active_vec=prepared["active_vec"],
            student_grades=prepared["grades"],
            speaker_idx=speaker_idx,
            sub_round=sub_round,
            peer=peer,
        )
        return self._review_followup(persona, message, reply, selected)

    def commit_parallel_replies(
        self,
        session: Any,
        message: str,
        replies: list[dict],
    ) -> dict[str, Any]:
        """在确定性汇聚屏障中按序写入并行教师回复并触发 ReConcile 群体共识与收敛指标计算。"""
        for reply in replies:
            pid = reply.get("persona_id")
            if pid:
                session.spoke_at[pid] = session.turn
            session.log.append({"role": "teacher", **reply})
        session.last_turn = list(replies)
        self.engine._update_board(session, message, replies)
        if replies and all("_vec" in r for r in replies):
            metric = self.engine._metrics(session, replies)
            session.metrics.append(metric)
            return metric
        return {}


@dataclass
class InterviewRecord:
    id: str
    access_id: str
    case_id: str | None
    config: dict[str, Any]
    roles: list[dict[str, Any]]
    status: str = "queued"
    version: int = 1
    stage: str = "turn"
    progress: dict[str, Any] = field(default_factory=dict)
    turns: list[dict[str, Any]] = field(default_factory=list)
    end_reason: str | None = None
    failure: dict[str, Any] | None = None
    evidence: dict[str, dict[str, Any]] = field(default_factory=dict)
    result: dict[str, Any] | None = None
    last_student: str = ""
    owner_id: str | None = None
    user_id: str | None = None
    project_id: str | None = None
    orchestrator_enabled: bool | None = None
    orchestrator_topology: str | None = None
    orchestrator_trace: dict[str, Any] | None = None
    current_round: int = 0
    completed_rounds: int = 0
    pending_supplements: list[str] = field(default_factory=list)
    paused_at: str | None = None
    next_role_id: str | None = None
    followup_only: bool = False
    effective_constraints: dict[str, Any] = field(default_factory=dict)
    worker_active: bool = field(default=False, init=False, repr=False)
    engine_session: Any = field(default=None, repr=False)
    _lock: threading.RLock = field(default_factory=threading.RLock, init=False, repr=False)

    @property
    def effective_owner(self) -> str:
        return self.owner_id or self.access_id

    def generation_prompt(self, message: str) -> str:
        return quality.generation_message(message, self.config, self.effective_constraints)

    def effective_config(self) -> dict[str, Any]:
        return {**self.config, "weeklyHours": self.effective_constraints.get("weeklyHours", self.config["weeklyHours"])}

    def snapshot(self) -> dict[str, Any]:
        return copy.deepcopy({
            "schemaVersion": "1.0",
            "id": self.id,
            "mode": "live",
            "status": self.status,
            "version": self.version,
            "stage": self.stage,
            "config": {key: value for key, value in self.config.items() if value is not None},
            "roles": self.roles,
            "progress": self.progress,
            "turns": self.turns,
            "endReason": self.end_reason,
            "failure": self.failure,
            **({"paused": True, "pausedAt": self.paused_at} if self.paused_at else {}),
        })

    def persisted(self) -> dict[str, Any]:
        data: dict[str, Any] = {
            "snapshot": self.snapshot(),
            "accessId": self.access_id,
            "caseId": self.case_id,
            "evidence": list(self.evidence.values()),
            "result": self.result,
            "lastStudent": self.last_student,
            "currentRound": self.current_round,
            "completedRounds": self.completed_rounds,
            "nextRoleId": self.next_role_id,
            "followupOnly": self.followup_only,
            "effectiveConstraints": self.effective_constraints,
        }
        if self.pending_supplements:
            data["pendingSupplements"] = list(self.pending_supplements)
        if self.owner_id:
            data["ownerId"] = self.owner_id
        if self.user_id:
            data["userId"] = self.user_id
        if self.project_id:
            data["projectId"] = self.project_id
        if self.orchestrator_enabled is not None:
            data["orchestratorEnabled"] = self.orchestrator_enabled
        if self.orchestrator_topology:
            data["orchestratorTopology"] = self.orchestrator_topology
        if self.orchestrator_trace is not None:
            data["orchestratorTrace"] = copy.deepcopy(self.orchestrator_trace)
        return data

    @classmethod
    def restore(cls, data: dict[str, Any]) -> "InterviewRecord":
        snap = data["snapshot"]
        progress = snap.get("progress") or {}
        turns = snap.get("turns") or []
        restored_completed = int(
            data.get("completedRounds", progress.get("completedRounds", 0)) or 0
        )
        restored_current = int(
            data.get(
                "currentRound",
                progress.get(
                    "currentRound",
                    max((int(t.get("round") or 0) for t in turns), default=0),
                ),
            )
            or 0
        )
        restored_pending = [
            str(item).strip()
            for item in (data.get("pendingSupplements") or [])
            if str(item).strip()
        ]
        return cls(
            id=snap["id"], access_id=data["accessId"], case_id=data.get("caseId"),
            config=snap["config"], roles=snap["roles"], status=snap["status"],
            version=snap["version"], stage=snap["stage"], progress=progress,
            turns=turns, end_reason=snap["endReason"], failure=snap["failure"],
            evidence={item["id"]: item for item in data.get("evidence", [])},
            result=data.get("result"), last_student=data.get("lastStudent", ""),
            owner_id=data.get("ownerId"), user_id=data.get("userId"),
            project_id=data.get("projectId"),
            orchestrator_enabled=data.get("orchestratorEnabled"),
            orchestrator_topology=data.get("orchestratorTopology"),
            orchestrator_trace=data.get("orchestratorTrace"),
            current_round=restored_current,
            completed_rounds=restored_completed,
            pending_supplements=restored_pending,
            paused_at=snap.get("pausedAt"),
            next_role_id=data.get("nextRoleId"),
            followup_only=bool(data.get("followupOnly", False)),
            effective_constraints=copy.deepcopy(data.get("effectiveConstraints") or {}),
        )


class InterviewService:
    def __init__(
        self,
        adapter: Any | None = None,
        storage_path: Path | None = None,
        *,
        server_store: ServerStore | None = None,
        server_db_path: Path | None = None,
        lepis_catalog: LepisPersonaCatalog | None = None,
        orchestrator_bridge: RoundtableOrchestratorBridge | None = None,
        max_workers: int | None = None,
    ):
        self.adapter = adapter or RoundtableAdapter()
        env_server_db = os.environ.get("ZHIWU_SERVER_DB", "").strip()
        storage_is_sqlite = storage_path is not None and str(storage_path).lower().endswith(
            (".sqlite", ".sqlite3", ".db")
        )
        self.server_mode_active = bool(
            is_server_mode()
            or server_store is not None
            or server_db_path is not None
            or storage_is_sqlite
            or env_server_db
        )
        self.use_sqlite_sessions = bool(
            server_store is not None
            or server_db_path is not None
            or storage_is_sqlite
            or (self.server_mode_active and storage_path is None)
        )

        if storage_path is not None:
            self.storage_path = Path(storage_path)
        elif self.use_sqlite_sessions:
            self.storage_path = Path(
                server_db_path
                or env_server_db
                or (BACKEND_ROOT / "artifacts" / "frontend" / "zhiwu_server.sqlite3")
            )
        else:
            self.storage_path = Path(
                os.environ.get("COLLAB_MAS_FRONTEND_DB", BACKEND_ROOT / "artifacts" / "frontend" / "sessions.json")
            )

        if server_store is not None:
            self.server_store = server_store
        elif server_db_path is not None:
            self.server_store = ServerStore(server_db_path)
        elif storage_is_sqlite or self.use_sqlite_sessions:
            self.server_store = ServerStore(self.storage_path)
        else:
            self.server_store = ServerStore(self.storage_path.with_suffix(".sqlite3"))

        self.lepis_catalog = lepis_catalog or LepisPersonaCatalog()
        checkpoint_db_path = self.server_store.path.with_name(
            f"{self.server_store.path.stem}_orchestrator.sqlite3"
        )
        self.orchestrator_bridge = orchestrator_bridge or RoundtableOrchestratorBridge(
            checkpoint_db_path=checkpoint_db_path
        )
        self.lock = threading.RLock()
        self._json_save_lock = threading.RLock()
        self.records: dict[str, InterviewRecord] = {}
        self.tokens: set[str] = set()
        self.idempotency: dict[str, dict[str, str]] = {}
        self.max_workers = _resolve_session_workers(max_workers)
        self.executor = ThreadPoolExecutor(max_workers=self.max_workers, thread_name_prefix="zhiwu-roundtable")
        self._load()

    def _load(self) -> None:
        if self.use_sqlite_sessions:
            try:
                self.tokens = self.server_store.list_token_hashes()
                self.idempotency = self.server_store.load_all_idempotency()
                for item in self.server_store.load_all_sessions():
                    record = InterviewRecord.restore(item)
                    if record.status in {"queued", "running"} and not record.paused_at:
                        record.status = "failed"
                        record.failure = {
                            "code": "service_restarted",
                            "message": "服务已重新启动，可继续本场访谈。",
                            "stage": record.stage,
                            "retryable": True,
                        }
                        record.version += 1
                        self.server_store.save_session(
                            record.id,
                            owner_id=record.effective_owner,
                            user_id=record.user_id,
                            access_id=record.access_id,
                            case_id=record.case_id,
                            status=record.status,
                            version=record.version,
                            persisted_payload=record.persisted(),
                        )
                    self.records[record.id] = record
            except Exception:
                logger.exception("无法读取 SQLite 服务端会话持久化库")
            return

        if not self.storage_path.exists():
            return
        try:
            data = json.loads(self.storage_path.read_text(encoding="utf-8"))
            self.tokens = set(data.get("tokens", []))
            self.idempotency = data.get("idempotency", {})
            for item in data.get("sessions", []):
                record = InterviewRecord.restore(item)
                if record.status in {"queued", "running"} and not record.paused_at:
                    record.status = "failed"
                    record.failure = {
                        "code": "service_restarted",
                        "message": "服务已重新启动，可继续本场访谈。",
                        "stage": record.stage,
                        "retryable": True,
                    }
                    record.version += 1
                self.records[record.id] = record
        except Exception:
            logger.exception("无法读取前端会话持久化文件")

    def _save_record_locked(self, record: InterviewRecord) -> None:
        """Persist a single record (caller holds `record._lock`; never requires global `self.lock` in SQLite mode)."""
        if self.use_sqlite_sessions:
            self.server_store.save_session(
                record.id,
                owner_id=record.effective_owner,
                user_id=record.user_id,
                access_id=record.access_id,
                case_id=record.case_id,
                status=record.status,
                version=record.version,
                persisted_payload=record.persisted(),
            )
            return
        self._save_locked()

    def _save_locked(self) -> None:
        if self.use_sqlite_sessions:
            with self.lock:
                records_list = list(self.records.values())
            for record in records_list:
                with record._lock:
                    self.server_store.save_session(
                        record.id,
                        owner_id=record.effective_owner,
                        user_id=record.user_id,
                        access_id=record.access_id,
                        case_id=record.case_id,
                        status=record.status,
                        version=record.version,
                        persisted_payload=record.persisted(),
                    )
            return
        with self._json_save_lock:
            with self.lock:
                tokens_snap = sorted(self.tokens)
                idem_snap = copy.deepcopy(self.idempotency)
                records_snap = list(self.records.values())
            self.storage_path.parent.mkdir(parents=True, exist_ok=True)
            payload = {
                "tokens": tokens_snap,
                "idempotency": idem_snap,
                "sessions": [record.persisted() for record in records_snap],
            }
            temporary = self.storage_path.with_suffix(".tmp")
            temporary.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
            temporary.replace(self.storage_path)

    def shutdown(self) -> None:
        self.executor.shutdown(wait=False, cancel_futures=False)

    # ---- Server Info & Diagnostics ------------------------------------------

    def server_info(self, *, probe: bool = True) -> dict[str, Any]:
        qwen_url = resolve_local_qwen_base_url()
        engine = getattr(self.adapter, "engine", None)
        injected_llm = getattr(engine, "_llm", None) if engine is not None else None

        if isinstance(injected_llm, OpenAICompatProvider):
            probe_res = (
                injected_llm.probe_health(timeout_s=0.8)
                if probe
                else {
                    "healthy": False,
                    "status": "unchecked",
                    "baseUrl": injected_llm.base_url,
                    "modelId": injected_llm.model_id,
                    "availableModels": [],
                    "detail": "",
                    "latencyMs": 0.0,
                }
            )
            model_info = {
                "provider": injected_llm.name,
                "backend": "openai_compat",
                "modelId": injected_llm.model_id,
                "baseUrl": injected_llm.base_url,
                "deepseekDisabled": True,
                **probe_res,
            }
        elif qwen_url:
            probe_provider = build_local_qwen_provider(name="qwen_local_server", base_url=qwen_url)
            probe_res = (
                probe_provider.probe_health(timeout_s=0.8)
                if probe
                else {
                    "healthy": False,
                    "status": "unchecked",
                    "baseUrl": probe_provider.base_url,
                    "modelId": probe_provider.model_id,
                    "availableModels": [],
                    "detail": "",
                    "latencyMs": 0.0,
                }
            )
            model_info = {
                "provider": "qwen_local_server",
                "backend": "openai_compat",
                "modelId": probe_provider.model_id,
                "baseUrl": probe_provider.base_url,
                "deepseekDisabled": True,
                **probe_res,
            }
        else:
            model_info = {
                "provider": "local_hf",
                "backend": "local_hf",
                "modelId": ROUNDTABLE_LOCAL_HF_MODEL or DEFAULT_LOCAL_QWEN_MODEL,
                "baseUrl": "",
                "deepseekDisabled": not bool(os.environ.get("DEEPSEEK_API_KEY", "").strip()),
                "healthy": True,
                "status": "local_hf",
                "availableModels": [],
                "detail": "Set ZHIWU_LOCAL_QWEN_BASE_URL to enable local quantized Qwen4 Server Mode.",
                "latencyMs": 0.0,
            }

        storage_info = {
            "backend": "sqlite_wal" if self.use_sqlite_sessions else "json_hybrid",
            "path": str(self.server_store.path),
            "healthy": self.server_store.healthy(),
            "schemaVersion": self.server_store.schema_version,
        }
        orchestrator_info = self.orchestrator_bridge.status()
        with self.lock:
            all_records = list(self.records.values())
        active_sessions = sum(1 for r in all_records if r.status == "running")
        queued_sessions = sum(1 for r in all_records if r.status == "queued")
        mode_name = "server" if (self.server_mode_active or bool(qwen_url)) else "local"
        return {
            "mode": mode_name,
            "serverMode": mode_name == "server",
            "contract": "zhiwu-roundtable/v1",
            "model": model_info,
            "llm": model_info,
            "storage": storage_info,
            "orchestrator": orchestrator_info,
            "concurrency": {
                "sessionWorkers": self.max_workers,
                "activeSessions": active_sessions,
                "queuedSessions": queued_sessions,
            },
            "features": {
                "userAuth": True,
                "persistentProfiles": True,
                "persistentProjects": True,
                "lepisPersonas": True,
                "m9PhysicalIsolation": True,
                "livePause": True,
                "targetedFollowup": True,
            },
        }

    # ---- Catalog & Tokens ---------------------------------------------------

    def catalog(self) -> dict[str, Any]:
        student = {
            "id": "stu-default", "type": "student", "name": "林同学", "expertise": "本科在读",
            "knowledgeBoundary": "只陈述本人已确认的课程、经历、时间安排与真实困惑",
        }
        teachers = [{
            "id": p.id, "type": "teacher", "name": f"{p.name} · {p.title}", "expertise": p.title,
            "knowledgeBoundary": p.boundary,
        } for p in self.adapter.personas]
        fields = {
            "major": {"required": True, "minLength": 1, "maxLength": 40},
            "grade": {"required": True, "min": 1, "max": 5},
            "goal": {"required": True, "minLength": 2, "maxLength": 200},
            "weeklyHours": {"required": True, "min": 1, "max": 40},
            "maxTurns": {"required": True, "min": 2, "max": 8},
            "courses": {"required": False},
            "background": {"required": False},
            "constraints": {"required": False},
        }
        presets = [
            {
                "id": "preset-research-career", "title": "科研入门还是工程实践",
                "config": {"major": "软件工程", "grade": 2, "goal": "每周可用时间有限，比较科研入门和工程实践该怎么选", "weeklyHours": 8, "maxTurns": 4},
                "roleIds": ["stu-default", "T05_research", "T09_career"],
            },
            {
                "id": "preset-grad-career", "title": "准备保研还是先找实习",
                "config": {"major": "计算机科学与技术", "grade": 3, "goal": "大三上学期在保研夏令营和暑期实习之间做取舍", "weeklyHours": 12, "maxTurns": 4},
                "roleIds": ["stu-default", "T02_recommendation", "T09_career"],
            },
            {
                "id": "preset-cross-major", "title": "跨方向切入大模型应用",
                "config": {"major": "信息管理", "grade": 2, "goal": "非计算机专业如何利用课余时间建立 AI 工程与研究基础", "weeklyHours": 10, "maxTurns": 4},
                "roleIds": ["stu-default", "T04_cross", "T05_research"],
            },
        ]
        return {"presets": presets, "roles": [student, *teachers], "fields": fields}

    def issue_token(self) -> str:
        if self.use_sqlite_sessions:
            token, token_hash = self.server_store.issue_anonymous_token()
            with self.lock:
                self.tokens.add(token_hash)
            return token
        token = secrets.token_urlsafe(32)
        token_hash = _digest(token)
        with self.lock:
            self.tokens.add(token_hash)
        self._save_locked()
        self.server_store.register_anonymous_token_hash(token_hash)
        return token

    def resolve_auth(self, authorization: str) -> dict[str, Any]:
        if not authorization.startswith("Bearer "):
            raise HTTPException(401, "请先建立实时访问凭据。")
        raw_token = authorization[7:].strip()
        if not raw_token:
            raise HTTPException(401, "访问凭据无效或已过期。")
        resolved = self.server_store.resolve_token(raw_token)
        if resolved is not None:
            return {
                "accessId": resolved["tokenHash"],
                "ownerId": resolved["ownerId"],
                "userId": resolved["userId"],
                "user": resolved["user"],
                "tokenKind": resolved["tokenKind"],
            }
        access = _digest(raw_token)
        if access in self.tokens:
            return {
                "accessId": access,
                "ownerId": access,
                "userId": None,
                "user": None,
                "tokenKind": "anonymous",
            }
        raise HTTPException(401, "访问凭据无效或已过期。")

    def access_id(self, authorization: str) -> str:
        return self.resolve_auth(authorization)["ownerId"]

    def require_user(self, authorization: str) -> dict[str, Any]:
        auth = self.resolve_auth(authorization)
        if not auth["userId"] or not auth["user"]:
            raise HTTPException(401, "请先注册或登录账号以使用服务端个人档案与项目同步。")
        return auth

    def owned(self, session_id: str, owner_id: str) -> InterviewRecord:
        record = self.records.get(session_id)
        if record is None or secrets.compare_digest(record.effective_owner, owner_id) is False:
            raise HTTPException(404, "当前访谈不存在或无权访问。")
        return record

    # ---- Session Lifecycle (with Automatic Server-Mode Twin Sync) -----------

    def _seed_engine_session_from_twin(self, engine_session: Any, user_id: str) -> None:
        if not user_id or engine_session is None or not hasattr(engine_session, "memories"):
            return
        seeded = self.server_store.seed_memories_for_user(user_id)
        if not seeded:
            return
        engine = getattr(self.adapter, "engine", None)
        if engine is not None and hasattr(engine, "memory_bot"):
            engine_session.memories = engine.memory_bot.merge(seeded, list(engine_session.memories))
        else:
            existing = list(engine_session.memories)
            seen_keys = {m.get("key") for m in existing if isinstance(m, dict)}
            engine_session.memories = [*[m for m in seeded if m["key"] not in seen_keys], *existing]

    def create(
        self,
        body: CreateSessionModel,
        auth_or_access: dict[str, Any] | str,
        key: str,
    ) -> tuple[InterviewRecord, bool]:
        if isinstance(auth_or_access, str):
            owner_id = auth_or_access
            access_id = auth_or_access
            user_id = None
        else:
            owner_id = auth_or_access["ownerId"]
            access_id = auth_or_access["accessId"]
            user_id = auth_or_access["userId"]

        roles = self.catalog()["roles"]
        selected = [next((role for role in roles if role["id"] == ident), None) for ident in body.roleIds]
        if any(role is None for role in selected) or len(set(body.roleIds)) != len(body.roleIds):
            raise HTTPException(422, "角色选择包含重复或未知角色。")
        students = [role for role in selected if role and role["type"] == "student"]
        teachers = [role for role in selected if role and role["type"] == "teacher"]
        if len(students) != 1 or not 1 <= len(teachers) <= 5:
            raise HTTPException(422, "每场需要一位学生和一至五位不同教师。")
        if not key:
            raise HTTPException(400, "缺少 Idempotency-Key。")
        if body.orchestratorTopology is not None and self.orchestrator_bridge.is_available():
            try:
                self.orchestrator_bridge.resolve_topology(body.orchestratorTopology)
            except ValueError as exc:
                raise HTTPException(422, str(exc)) from exc
        selected = [students[0], *teachers]
        config = body.config.model_dump(exclude_none=True)
        if provider := config.get("modelProvider"):
            if provider != self.server_info(probe=False)["model"]["provider"]:
                raise HTTPException(422, "所选模型未接入当前圆桌服务，请重新选择。")
        fingerprint = _digest(json.dumps(body.model_dump(), ensure_ascii=False, sort_keys=True))
        idem_key = f"{owner_id}:{key}"

        with self.lock:
            previous = self.idempotency.get(idem_key)
            if previous is None and self.use_sqlite_sessions:
                previous = self.server_store.idem_get(idem_key)
                if previous:
                    self.idempotency[idem_key] = previous
            if previous:
                if previous["requestHash"] != fingerprint:
                    raise HTTPException(409, "同一幂等键不能用于不同配置。")
                return self.records[previous["sessionId"]], False

            session_id = f"live-{uuid.uuid4().hex[:12]}"
            record = InterviewRecord(
                id=session_id,
                access_id=access_id,
                owner_id=owner_id,
                user_id=user_id,
                project_id=body.projectId,
                case_id=body.caseId,
                config=config,
                roles=copy.deepcopy(selected),
                progress={
                    "currentTopic": "明确诉求", "coveredTopics": [],
                    "openQuestions": [], "remainingTurns": config["maxTurns"],
                    "currentRound": 0, "completedRounds": 0,
                },
                orchestrator_enabled=body.orchestratorEnabled,
                orchestrator_topology=body.orchestratorTopology,
            )
            self.records[session_id] = record
            self.idempotency[idem_key] = {"requestHash": fingerprint, "sessionId": session_id}

        with record._lock:
            record.engine_session = self.adapter.new_session(_opening(config), [role["id"] for role in teachers])
            if user_id:
                self._seed_engine_session_from_twin(record.engine_session, user_id)
            if user_id:
                self.server_store.sync_session_to_user_twin(
                    user_id,
                    session_id,
                    config=config,
                    kind="profile",
                    summary=f"发起圆桌访谈：{config['goal'][:100]}",
                )
                if body.projectId:
                    self.server_store.attach_session_to_project(user_id, body.projectId, session_id)
            if self.use_sqlite_sessions:
                self.server_store.idem_put(idem_key, fingerprint, session_id)
            self._save_record_locked(record)
        self.executor.submit(self._run, session_id)
        return record, True

    def add_supplement(self, record: InterviewRecord, text: str) -> dict[str, Any]:
        cleaned = text.strip()
        if not cleaned:
            raise HTTPException(422, "补充信息不能为空。")
        with record._lock:
            if record.status not in {"queued", "running"}:
                raise HTTPException(409, "当前访谈已结束，无法在轮中补充信息。")
            record.pending_supplements.append(cleaned)
            quality.update_constraints(record.effective_constraints, cleaned)
            record.version += 1
            self._save_record_locked(record)
            return {
                "accepted": True,
                "sessionId": record.id,
                "round": record.current_round or 1,
                "pendingSupplements": len(record.pending_supplements),
            }

    def pause(self, record: InterviewRecord, expected_version: int | None) -> InterviewRecord:
        with record._lock:
            if expected_version is not None and record.version != expected_version:
                raise HTTPException(409, "访谈版本已变化，请重新读取。")
            if record.status not in {"queued", "running"}:
                raise HTTPException(409, "当前访谈无法暂停。")
            if not record.paused_at:
                record.paused_at = datetime.now(timezone.utc).isoformat()
                record.version += 1
                self._save_record_locked(record)
            return record

    def followup(self, record: InterviewRecord, body: FollowupModel) -> InterviewRecord:
        with record._lock:
            if body.expectedVersion is not None and record.version != body.expectedVersion:
                raise HTTPException(409, "访谈版本已变化，请重新读取。")
            if record.status not in {"queued", "running", "completed"}:
                raise HTTPException(409, "请先恢复当前访谈。")
            teachers = {role["id"] for role in record.roles if role["type"] == "teacher"}
            if body.nextRoleId and body.nextRoleId not in teachers:
                raise HTTPException(422, "指定导师未参加本场圆桌。")
            must_start = record.status == "completed" or bool(record.paused_at)
            if record.status == "completed":
                record.followup_only = True
                record.result = None
                record.end_reason = None
                record.stage = "turn"
            record.next_role_id = body.nextRoleId
            record.pending_supplements.append(body.message)
            quality.update_constraints(record.effective_constraints, body.message)
            record.paused_at = None
            if must_start:
                record.status = "queued"
            record.version += 1
            self._save_record_locked(record)
            if must_start and not record.worker_active:
                self.executor.submit(self._run, record.id)
            return record

    def resume(self, record: InterviewRecord, expected_version: int) -> InterviewRecord:
        with record._lock:
            if record.version != expected_version:
                raise HTTPException(409, "访谈版本已变化，请重新读取。")
            retryable = record.status == "failed" and record.failure and record.failure.get("retryable")
            if not record.paused_at and not retryable:
                raise HTTPException(409, "当前访谈不需要恢复。")
            record.paused_at = None
            record.status = "queued"
            record.failure = None
            record.version += 1
            self._save_record_locked(record)
            if not record.worker_active:
                self.executor.submit(self._run, record.id)
            return record

    @staticmethod
    def _require_running(record: InterviewRecord) -> None:
        if record.paused_at or (record.worker_active and record.status != "running"):
            raise InterviewPaused()

    def _session(self, record: InterviewRecord) -> Any:
        self._require_running(record)
        if record.engine_session is None:
            record.engine_session = self.adapter.restore_session(record)
            if record.user_id:
                self._seed_engine_session_from_twin(record.engine_session, record.user_id)
        return record.engine_session

    def _choose_teacher(self, record: InterviewRecord) -> dict[str, Any]:
        teachers = [role for role in record.roles if role["type"] == "teacher"]
        spoken = {turn["roleId"] for turn in record.turns if turn["roleId"] != record.roles[0]["id"]}
        candidates = [role for role in teachers if role["id"] not in spoken] or teachers
        personas = {p.id: p for p in self.adapter.personas}
        message = record.last_student or record.config["goal"]

        def score(role: dict[str, Any]) -> tuple[int, int]:
            persona = personas[role["id"]]
            hits = sum(1 for keyword in persona.keywords if keyword.lower() in message.lower())
            return hits, -teachers.index(role)

        return max(candidates, key=score)

    def _append_turn(
        self,
        record: InterviewRecord,
        role: dict[str, Any],
        text: str,
        decision: dict[str, Any],
        topic: str,
        state_changes: list[dict] | None = None,
        *,
        round_num: int | None = None,
        is_supplement: bool = False,
    ) -> None:
        self._require_running(record)
        seq = len(record.turns) + 1
        turn_id = f"turn-{seq}"
        session = self._session(record)
        open_questions = list(dict.fromkeys(session.board.get("open", [])))[:3]
        max_rounds = int(record.config["maxTurns"])
        if round_num is not None and round_num >= 1:
            active_round = min(max_rounds, int(round_num))
        elif record.current_round >= 1:
            active_round = min(max_rounds, int(record.current_round))
        else:
            active_round = min(max_rounds, max(1, int(record.completed_rounds) + 1))
        record.current_round = active_round
        completed_rounds = max(0, min(max_rounds, int(record.completed_rounds)))
        remaining_rounds = max(0, max_rounds - completed_rounds)
        progress = {
            "currentTopic": topic,
            "coveredTopics": list(dict.fromkeys([*record.progress.get("coveredTopics", []), topic])),
            "openQuestions": open_questions,
            "remainingTurns": remaining_rounds,
            "currentRound": active_round,
            "completedRounds": completed_rounds,
        }
        if role["type"] == "teacher" and record.next_role_id == role["id"] and not record.pending_supplements:
            record.next_role_id = None
            decision = {**decision, "reason": f"学生指定由{role['name']}接续回应。"}
        turn = {
            **quality.highlights(text),
            **({"thinkingSummary": decision["reason"]} if record.config.get("enableThinking") else {}),
            "id": turn_id,
            "seq": seq,
            "roleId": role["id"],
            "round": active_round,
            "isSupplement": bool(is_supplement),
            "topic": topic,
            "text": text,
            "decision": decision,
            "progressAfter": copy.deepcopy(progress),
            "stateChanges": state_changes or [],
        }
        record.turns.append(turn)
        record.progress = progress
        record.version += 1
        self._save_record_locked(record)

        if record.user_id and role["type"] == "student":
            try:
                self.server_store.sync_session_to_user_twin(
                    record.user_id,
                    record.id,
                    config=record.config,
                    memories=list(getattr(session, "memories", []) or []),
                    open_questions=open_questions,
                    student_utterance=text,
                    kind="turn",
                    summary=text[:180],
                    increment_turn=True,
                )
            except Exception:
                logger.exception("同步学生话轮到服务端 StudentTwin 失败：%s", record.id)

    def _complete_round(self, record: InterviewRecord, round_num: int) -> None:
        """Finalize Round `round_num` ONLY when its teacher pass ends with zero pending supplements."""
        self._require_running(record)
        max_rounds = int(record.config["maxTurns"])
        done_round = max(record.completed_rounds, min(max_rounds, int(round_num)))
        record.current_round = done_round
        record.completed_rounds = done_round
        record.progress = {
            **record.progress,
            "currentRound": done_round,
            "completedRounds": done_round,
            "remainingTurns": max(0, max_rounds - done_round),
        }
        if record.turns:
            record.turns[-1]["progressAfter"] = copy.deepcopy(record.progress)
        record.version += 1
        self._save_record_locked(record)

    def _should_use_orchestrator(self, record: InterviewRecord) -> bool:
        if not self.orchestrator_bridge.is_available():
            return False
        if record.orchestrator_enabled is not None:
            return bool(record.orchestrator_enabled)
        if record.orchestrator_topology:
            return True
        return self.orchestrator_bridge.is_enabled()

    def _run(self, session_id: str) -> None:
        with self.lock:
            record = self.records[session_id]
        admitted = False
        try:
            with record._lock:
                if record.status != "queued" or record.paused_at or record.worker_active:
                    return
                record.worker_active = True
                admitted = True
                record.status = "running"
                record.stage = "turn"
                record.version += 1
                self._save_record_locked(record)
                use_orchestrator = self._should_use_orchestrator(record)

            end_reason = "turn_limit"
            if record.followup_only:
                self._run_completed_followup(record)
                end_reason = "topics_resolved" if record.completed_rounds < record.config["maxTurns"] else "turn_limit"
            elif use_orchestrator:
                run_res = self.orchestrator_bridge.run_session(
                    record=record,
                    adapter=self.adapter,
                    get_session_cb=self._session,
                    append_turn_cb=self._append_turn,
                    evidence_public_cb=_evidence_public,
                    opening_cb=_opening,
                    grade_text_cb=_grade_text,
                    record_lock=record._lock,
                    complete_round_cb=self._complete_round,
                    topology_override=record.orchestrator_topology,
                )
                with record._lock:
                    self._require_running(record)
                    record.orchestrator_trace = run_res.public_trace()
                    self._save_record_locked(record)
                end_reason = run_res.end_reason or "turn_limit"
            else:
                self._run_legacy_poker_rounds(record)
            with record._lock:
                self._require_running(record)
                record.stage = "finalize"
                record.version += 1
                self._save_record_locked(record)
                self._finalize(record, end_reason=end_reason)
        except Exception:
            with record._lock:
                if record.paused_at or record.status == "queued":
                    record.engine_session = None
                    return
                logger.exception("前端实时圆桌生成失败：%s", session_id)
                record.status = "failed"
                record.failure = {
                    "code": "generation_failed",
                    "message": "模型或检索暂时不可用，请检查模型资源后继续本场访谈。",
                    "stage": record.stage,
                    "retryable": True,
                }
                record.version += 1
                self._save_record_locked(record)
        finally:
            if admitted:
                with record._lock:
                    record.worker_active = False
                    if record.status == "queued" and not record.paused_at:
                        self.executor.submit(self._run, record.id)

    def _run_completed_followup(self, record: InterviewRecord) -> None:
        with record._lock:
            self._require_running(record)
            session = self._session(record)
            if record.pending_supplements:
                message = "\n".join(record.pending_supplements)
                record.pending_supplements.clear()
                self.adapter.accept_student(session, message)
                record.last_student = message
                self._append_turn(
                    record, record.roles[0], message,
                    {"action": "ask", "reason": "学生在结案后追加问题。", "evidenceIds": []},
                    "追加追问", is_supplement=True,
                )
            role = next((r for r in record.roles if r["id"] == record.next_role_id), None)
            role = role or self._choose_teacher(record)
            prompt = record.generation_prompt(record.last_student)
        reply, used = self.adapter.speak(session, role["id"], prompt)
        with record._lock:
            self._require_running(record)
            items = [_evidence_public(item) for item in used]
            record.evidence.update({item["id"]: item for item in items})
            self._append_turn(
                record, role, reply["text"],
                {"action": "supplement", "reason": "回应学生最新追问。", "evidenceIds": [item["id"] for item in items]},
                "追问回应",
            )
            record.followup_only = False

    def _run_legacy_poker_rounds(self, record: InterviewRecord) -> None:
        """Legacy execution path implementing exact Poker-Round & Mid-Round Supplement semantics."""
        student_role = record.roles[0]
        teachers = [r for r in record.roles if r["type"] == "teacher"]
        teacher_by_id = {r["id"]: r for r in teachers}
        max_rounds = int(record.config["maxTurns"])

        def _drain_supplements_in_round(round_num: int) -> bool:
            with record._lock:
                if not record.pending_supplements:
                    return False
                session = self._session(record)
                pending = list(record.pending_supplements)
                record.pending_supplements.clear()
                sup_text = "\n".join(s.strip() for s in pending if s and s.strip())
                if not sup_text:
                    return False
                self.adapter.accept_student(session, sup_text)
                record.last_student = sup_text
                decision = {
                    "action": "supplement",
                    "reason": (
                        f"学生在第 {round_num} 轮中补充了新信息（不增加轮数），"
                        "导师团将从第一位重新评估并依次发言。"
                    ),
                    "evidenceIds": [],
                }
                self._append_turn(
                    record,
                    student_role,
                    sup_text,
                    decision,
                    "补充信息",
                    [],
                    round_num=round_num,
                    is_supplement=True,
                )
                return True

        while True:
            with record._lock:
                self._require_running(record)
                if record.completed_rounds >= max_rounds:
                    break
                cur_round = record.completed_rounds + 1
                round_has_student = any(
                    t["roleId"] == student_role["id"] and int(t.get("round") or 0) == cur_round
                    for t in record.turns
                )
                record.current_round = cur_round
                config_copy = record.effective_config()
                session = self._session(record)
                prev_teachers = [
                    t
                    for t in record.turns
                    if t["roleId"] != student_role["id"] and int(t.get("round") or 0) == (cur_round - 1)
                ]
                if not prev_teachers:
                    prev_teachers = [t for t in record.turns if t["roleId"] != student_role["id"]][-len(teachers):]
                previous_summary = "\n".join(
                    f"【{teacher_by_id.get(t['roleId'], {}).get('name', t['roleId'])}】"
                    f"{str(t.get('text') or '').strip()[:150]}"
                    for t in prev_teachers
                )
                seq_next = len(record.turns) + 1

            # 1. Start Round `cur_round` with Student's question (idempotent on crash-recovery resume).
            if not round_has_student:
                text = (
                    _opening(config_copy)
                    if (cur_round == 1 and seq_next == 1)
                    else self.adapter.student_followup(session, config_copy, previous_summary)
                )
                with record._lock:
                    self.adapter.accept_student(self._session(record), text)
                    record.last_student = text
                    record.current_round = cur_round
                    decision = {
                        "action": "open" if cur_round == 1 else "ask",
                        "reason": (
                            "主智能体开启第 1 轮：安排学生先建立真实背景与讨论基准。"
                            if cur_round == 1
                            else f"主智能体开启第 {cur_round} 轮：根据第 {cur_round - 1} 轮全部导师建议安排学生追问可执行细节。"
                        ),
                        "evidenceIds": [],
                    }
                    changes = []
                    if cur_round == 1 and seq_next == 1:
                        changes = [{
                            "roleId": student_role["id"], "field": "专业与年级", "before": None,
                            "after": f"{record.config['major']} · {_grade_text(record.config['grade'])}",
                            "basisTurnId": f"turn-{seq_next}", "evidenceIds": [], "confidence": 1.0,
                        }]
                    self._append_turn(
                        record,
                        student_role,
                        text,
                        decision,
                        "明确诉求" if cur_round == 1 else "学生追问",
                        changes,
                        round_num=cur_round,
                        is_supplement=False,
                    )

            # 2. Inner pass loop: re-sweep clockwise from Teacher #1 whenever a mid-round supplement arrives!
            pass_idx = 0
            while True:
                _drain_supplements_in_round(cur_round)
                pass_idx += 1
                with record._lock:
                    turns_copy = list(record.turns)
                    last_stu_seq = 0
                    last_stu_text = record.last_student or record.config["goal"]
                    last_stu_is_sup = False
                    for t in reversed(turns_copy):
                        if t["roleId"] == student_role["id"]:
                            last_stu_seq = int(t["seq"])
                            last_stu_text = str(t["text"])
                            last_stu_is_sup = bool(t.get("isSupplement", False))
                            break
                    already_spoke = {
                        t["roleId"]
                        for t in turns_copy
                        if int(t["seq"]) > last_stu_seq and t["roleId"] != student_role["id"]
                    }
                    last_teacher = next(
                        (t["roleId"] for t in reversed(turns_copy) if t["roleId"] != student_role["id"]),
                        "",
                    )
                    round_stu_msgs = [
                        str(t["text"])
                        for t in turns_copy
                        if t["roleId"] == student_role["id"] and int(t.get("round") or 1) == cur_round
                    ]
                    gate_message = (
                        "\n【学生本轮补充】".join(round_stu_msgs)
                        if len(round_stu_msgs) > 1
                        else last_stu_text
                    )

                gate = RoundtableOrchestratorBridge._evaluate_speaker_gate(
                    teachers=teachers,
                    turns=turns_copy,
                    student_id=student_role["id"],
                    message=gate_message,
                    adapter=self.adapter,
                    last_teacher_id=last_teacher,
                    wave_index=pass_idx,
                    round_num=cur_round,
                    pass_index=pass_idx,
                    is_supplement=last_stu_is_sup,
                )
                decisions_by_id = {d["roleId"]: d for d in gate["decisions"]}
                target = record.next_role_id
                speakers = [target] if target in teacher_by_id else gate["speakers"]
                queue = [rid for rid in speakers if rid not in already_spoke]

                interrupted_by_supplement = False
                for tid in queue:
                    with record._lock:
                        if record.pending_supplements:
                            interrupted_by_supplement = True
                            break
                        session = self._session(record)
                        last_student = record.generation_prompt(record.last_student or record.config["goal"])
                        speaker_idx = len(record.turns) % 2
                    role = teacher_by_id[tid]
                    reply, used = self.adapter.speak(session, tid, last_student, speaker_idx=speaker_idx)
                    evidence_ids = []
                    with record._lock:
                        for item in used:
                            public = _evidence_public(item)
                            record.evidence[public["id"]] = public
                            evidence_ids.append(public["id"])
                        gate_why = (decisions_by_id.get(tid) or {}).get("reason") or "与当前话题相关"
                        decision = {
                            "action": "switch_topic" if (gate.get("emotionEscalated") and tid == "T10_wellbeing") else "supplement",
                            "reason": (
                                f"发言评估通过：{gate_why}；主智能体按顺时针座次调度{role['name']}；"
                                "Supervisor 已校验角色边界与发言归属。"
                            ),
                            "evidenceIds": evidence_ids,
                        }
                        self._append_turn(
                            record,
                            role,
                            reply["text"],
                            decision,
                            role["expertise"],
                            None,
                            round_num=cur_round,
                            is_supplement=False,
                        )
                        if record.pending_supplements:
                            interrupted_by_supplement = True
                            break

                if interrupted_by_supplement:
                    continue

                with record._lock:
                    if record.pending_supplements:
                        continue
                    self._complete_round(record, cur_round)
                    break

    def _finalize(self, record: InterviewRecord, *, end_reason: str = "turn_limit") -> None:
        student_id = record.roles[0]["id"]
        recommendations = []
        open_questions = list(record.progress.get("openQuestions", []))
        latest_supplement = max(
            (t["seq"] for t in record.turns if t["roleId"] == student_id and t.get("isSupplement")),
            default=0,
        )
        for index, turn in enumerate(turn for turn in record.turns if turn["roleId"] != student_id):
            issue = quality.feedback_issue(turn["text"], record.effective_constraints)
            if issue == "clarification":
                open_questions.append(turn["text"])
            if issue or (record.effective_constraints and turn["seq"] < latest_supplement):
                continue
            recommendations.append({
                **quality.highlights(turn["text"]),
                "id": f"{record.id}-rec-{index + 1}",
                "roleId": turn["roleId"], "turnId": turn["id"], "text": turn["text"],
                "conditions": [
                    f"当前目标：{record.config['goal']}",
                    *quality.constraint_conditions(record.config, record.effective_constraints),
                ],
                "kind": "role_opinion",
                "evidenceIds": turn["decision"]["evidenceIds"],
                "pendingChecks": list(record.progress["openQuestions"]),
            })
        record.progress["openQuestions"] = list(dict.fromkeys(open_questions))
        if record.turns:
            record.turns[-1]["progressAfter"] = copy.deepcopy(record.progress)
        record.result = {
            "effectiveConstraints": copy.deepcopy(record.effective_constraints),
            "sessionId": record.id,
            "recommendations": recommendations,
            "openQuestions": list(record.progress["openQuestions"]),
            "evidenceIndex": copy.deepcopy(list(record.evidence.values())),
        }
        record.status = "completed"
        record.stage = "done"
        record.end_reason = end_reason if end_reason in {"turn_limit", "topics_resolved"} else "turn_limit"
        record.failure = None
        record.version += 1
        self._save_record_locked(record)

        if record.user_id:
            try:
                session = record.engine_session
                self.server_store.sync_session_to_user_twin(
                    record.user_id,
                    record.id,
                    config=record.config,
                    memories=list(getattr(session, "memories", []) or []) if session is not None else [],
                    open_questions=list(record.progress["openQuestions"]),
                    recommendations=recommendations,
                    kind="turn",
                    summary=f"完成圆桌访谈（{len(recommendations)} 条导师建议）：{record.config['goal'][:80]}",
                    increment_turn=False,
                )
            except Exception:
                logger.exception("同步圆桌最终结果到服务端 StudentTwin 失败：%s", record.id)

        # Release live numpy vectors / session memory once finalized so multi-user RAM stays bounded.
        finished_session = record.engine_session
        record.engine_session = None
        if finished_session is not None:
            engine = getattr(self.adapter, "engine", None)
            sessions_map = getattr(engine, "sessions", None)
            sess_id = getattr(finished_session, "id", None)
            if isinstance(sessions_map, dict) and sess_id in sessions_map:
                sessions_map.pop(sess_id, None)

    def export(self, record: InterviewRecord) -> dict[str, Any]:
        if record.status != "completed" or not record.result:
            raise HTTPException(409, "访谈尚未完成。")
        snapshot = record.snapshot()
        return {
            "schemaVersion": "1.0",
            "exportedAt": datetime.now(timezone.utc).isoformat(),
            "source": {
                "synthetic": True, "mode": "live",
                **({"caseId": record.case_id} if record.case_id else {}),
            },
            "session": {key: value for key, value in snapshot.items() if key not in {"schemaVersion", "roles", "turns"}},
            "roles": snapshot["roles"],
            "turns": snapshot["turns"],
            "result": record.result,
            "evidence": copy.deepcopy(list(record.evidence.values())),
        }


def create_app(
    service: InterviewService | None = None,
    *,
    frontend_dist: Path | str | None = None,
) -> FastAPI:
    service = service or InterviewService()

    raw_dist = (
        str(frontend_dist).strip()
        if frontend_dist is not None
        else os.environ.get("ZHIWU_SERVE_FRONTEND_DIST", "").strip()
    )
    spa_dist_dir: Path | None = None
    spa_index_html: Path | None = None
    if raw_dist:
        candidate_dir = Path(raw_dist).expanduser().resolve()
        candidate_index = candidate_dir / "index.html"
        if candidate_dir.is_dir() and candidate_index.is_file():
            spa_dist_dir = candidate_dir
            spa_index_html = candidate_index
        else:
            logger.warning("ZHIWU_SERVE_FRONTEND_DIST 无效或缺少 index.html：%s", candidate_dir)

    @asynccontextmanager
    async def lifespan(_app: FastAPI):
        yield
        service.shutdown()

    app = FastAPI(title="智晤圆桌 · 前后端统一实时服务", version="1.1.0", lifespan=lifespan)
    app.state.service = service
    app.state.frontend_dist = spa_dist_dir
    origins = [item.strip() for item in os.environ.get(
        "COLLAB_MAS_CORS_ORIGINS",
        "http://127.0.0.1:5173,http://localhost:5173,http://127.0.0.1:7100,http://localhost:7100",
    ).split(",") if item.strip()]
    app.add_middleware(GZipMiddleware, minimum_size=512)
    app.add_middleware(
        CORSMiddleware,
        allow_origins=origins,
        allow_origin_regex=(
            r"^https?://(localhost|127\.0\.0\.1|\[::1\]|"
            r"10\.\d{1,3}\.\d{1,3}\.\d{1,3}|"
            r"172\.(?:1[6-9]|2\d|3[0-1])\.\d{1,3}\.\d{1,3}|"
            r"192\.168\.\d{1,3}\.\d{1,3})(:\d+)?$"
        ),
        allow_methods=["GET", "POST", "PUT", "PATCH", "DELETE", "OPTIONS"],
        allow_headers=["Accept", "Authorization", "Content-Type", "Idempotency-Key", "If-None-Match"],
        expose_headers=["Content-Disposition", "Idempotency-Replayed", "ETag", "X-File-SHA256"],
        max_age=600,
    )

    @app.exception_handler(StarletteHTTPException)
    async def http_error(_request: Request, exc: StarletteHTTPException):
        return JSONResponse({"error": {"message": str(exc.detail)}}, status_code=exc.status_code)

    @app.exception_handler(RequestValidationError)
    async def validation_error(_request: Request, exc: RequestValidationError):
        fields = {".".join(str(part) for part in error["loc"] if part not in {"body"}): error["msg"]
                  for error in exc.errors()}
        return JSONResponse({"error": {"message": "提交内容未通过校验。", "fieldErrors": fields}}, status_code=422)

    @app.exception_handler(Exception)
    async def internal_error(_request: Request, exc: Exception):
        logger.exception("统一实时服务未处理异常", exc_info=exc)
        return JSONResponse({"error": {"message": "服务暂时不可用，请稍后重试。"}}, status_code=500)

    @app.get("/healthz")
    def healthz():
        return {
            "status": "ok",
            "contract": "zhiwu-roundtable/v1",
            "mode": "server" if service.server_mode_active else "local",
            "sessions": len(service.records),
            "storageHealthy": service.server_store.healthy(),
        }

    # ---- Server-Mode Status & Read-Only LEPIS V4 Catalog --------------------

    # Cached immutable JSON payloads & ETags for heavy read-only endpoints (/personas/lepis, /catalog)
    _lepis_cache_lock = threading.Lock()
    _lepis_cache: dict[str, Any] = {"bytes": None, "etag": None}
    _catalog_cache_lock = threading.Lock()
    _catalog_cache: dict[str, Any] = {"key": None, "bytes": None, "etag": None}

    @app.get("/api/v1/server/info")
    def server_info(probe: bool = Query(default=True)):
        payload = service.server_info(probe=probe)
        features = dict(payload.get("features") or {})
        features["singleOriginSpa"] = spa_dist_dir is not None
        features["strictJsonSchema"] = True
        features["clientDownload"] = _resolve_client_exe_path() is not None
        payload["features"] = features
        return payload

    @app.get("/api/v1/client/download")
    def download_thin_client():
        exe_path = _resolve_client_exe_path()
        if exe_path is None:
            raise HTTPException(404, "客户端安装包暂未配置。")
        sha256 = _cached_file_sha256(exe_path)
        headers = {
            "Content-Disposition": (
                'attachment; filename="zhiwu-roundtable-client.exe"; '
                "filename*=UTF-8''%E6%99%BA%E6%99%A4%E5%9C%86%E6%A1%8C%E5%AE%A2%E6%88%B7%E7%AB%AF.exe"
            ),
            "X-File-SHA256": sha256,
            "Cache-Control": "no-cache",
        }
        return FileResponse(exe_path, media_type="application/octet-stream", headers=headers)

    @app.get("/api/v1/server/orchestrator")
    def get_orchestrator_config():
        return service.orchestrator_bridge.status()

    @app.post("/api/v1/server/orchestrator")
    def update_orchestrator_config(body: OrchestratorConfigModel):
        try:
            return service.orchestrator_bridge.configure(enabled=body.enabled, topology=body.topology)
        except ValueError as exc:
            raise HTTPException(422, str(exc)) from exc
        except RuntimeError as exc:
            raise HTTPException(503, str(exc)) from exc

    @app.get("/api/v1/personas/lepis")
    def lepis_personas(if_none_match: str = Header(default="", alias="If-None-Match")):
        with _lepis_cache_lock:
            if _lepis_cache["bytes"] is None:
                raw = json.dumps(
                    service.lepis_catalog.readonly_payload(),
                    ensure_ascii=False,
                    separators=(",", ":"),
                ).encode("utf-8")
                _lepis_cache["bytes"] = raw
                _lepis_cache["etag"] = f'W/"lepis-{hashlib.sha256(raw).hexdigest()[:16]}"'
            cached_bytes: bytes = _lepis_cache["bytes"]
            etag: str = _lepis_cache["etag"]

        resp_headers = {"ETag": etag, "Cache-Control": "public, max-age=300"}
        if _etag_matches(if_none_match, etag):
            return Response(status_code=304, headers=resp_headers)
        return Response(content=cached_bytes, media_type="application/json", headers=resp_headers)

    # ---- Server-Mode Multi-User Auth, Profiles & Projects -------------------

    @app.post("/api/v1/users/register", status_code=201)
    def register_user(body: RegisterUserModel):
        try:
            user, raw_token = service.server_store.register_user(
                body.username, body.password, display_name=body.displayName
            )
        except ValueError as exc:
            if str(exc) == "username_exists":
                raise HTTPException(409, "该用户名已被注册。") from exc
            raise HTTPException(400, str(exc)) from exc
        return {"accessToken": raw_token, "tokenType": "Bearer", "user": user}

    @app.post("/api/v1/users/login")
    def login_user(body: LoginUserModel):
        result = service.server_store.login_user(body.username, body.password)
        if result is None:
            raise HTTPException(401, "用户名或密码错误。")
        user, raw_token = result
        return {"accessToken": raw_token, "tokenType": "Bearer", "user": user}

    @app.post("/api/v1/users/logout")
    def logout_user(authorization: str = Header(default="", alias="Authorization")):
        if authorization.startswith("Bearer "):
            service.server_store.revoke_token(authorization[7:].strip())
        return {"loggedOut": True}

    @app.get("/api/v1/users/me")
    def get_current_user(authorization: str = Header(default="", alias="Authorization")):
        auth = service.require_user(authorization)
        return {"user": auth["user"], "serverMode": service.server_mode_active}

    @app.get("/api/v1/users/me/profile")
    def get_my_profile(authorization: str = Header(default="", alias="Authorization")):
        auth = service.require_user(authorization)
        return service.server_store.get_user_profile(auth["userId"], lepis_catalog=service.lepis_catalog)

    @app.put("/api/v1/users/me/profile")
    def update_my_profile(
        body: ProfileUpdateModel,
        authorization: str = Header(default="", alias="Authorization"),
    ):
        auth = service.require_user(authorization)
        try:
            return service.server_store.update_user_profile(
                auth["userId"],
                display_name=body.displayName,
                profile_updates=body.profile,
                goal=body.goal,
                courses=body.courses,
                background=body.background,
                constraints=body.constraints,
                weekly_hours=body.weeklyHours,
                preferred_role_ids=body.preferredRoleIds,
                layered_updates=body.layeredPersona,
                memory_note=body.memoryNote,
                custom_personas=body.customPersonas,
                lepis_catalog=service.lepis_catalog,
            )
        except Exception as exc:
            raise HTTPException(422, f"个人画像校验失败：{exc}") from exc

    @app.get("/api/v1/users/me/projects")
    def list_my_projects(authorization: str = Header(default="", alias="Authorization")):
        auth = service.require_user(authorization)
        projects = service.server_store.list_projects(auth["userId"])
        return {"projects": projects, "total": len(projects)}

    @app.post("/api/v1/users/me/projects")
    def create_or_update_project(
        body: ProjectUpsertModel,
        authorization: str = Header(default="", alias="Authorization"),
    ):
        auth = service.require_user(authorization)
        try:
            project, created = service.server_store.upsert_project(
                auth["userId"], body.model_dump(exclude_none=True)
            )
        except PermissionError as exc:
            raise HTTPException(404, "项目不存在或无权访问。") from exc
        return JSONResponse({"project": project, **project}, status_code=201 if created else 200)

    @app.delete("/api/v1/users/me/projects/{project_id}")
    def delete_my_project(
        project_id: str,
        authorization: str = Header(default="", alias="Authorization"),
    ):
        auth = service.require_user(authorization)
        deleted = service.server_store.delete_project(auth["userId"], project_id)
        if not deleted:
            raise HTTPException(404, "项目不存在或无权访问。")
        return {"deleted": True, "projectId": project_id}

    @app.get("/api/v1/users/me/sessions")
    def list_my_sessions(authorization: str = Header(default="", alias="Authorization")):
        auth = service.require_user(authorization)
        sessions = service.server_store.list_user_sessions(auth["userId"])
        return {"sessions": sessions, "total": len(sessions)}

    # ---- Existing /api/v1 Roundtable Contract (100% Backward Compatible) ----

    @app.get("/api/v1/models")
    def model_options():
        info = service.server_info(probe=False)["model"]
        ident = info["provider"]
        tag = "实验室本地服务" if info["backend"] == "openai_compat" else "本地模型"
        return {
            "defaultModelId": ident, "activeProvider": ident, "activeModelId": info["modelId"],
            "runtimeMode": "server" if info["backend"] == "openai_compat" else "local_free",
            "models": [{
                "id": ident, "provider": ident, "modelId": info["modelId"],
                "label": f"{tag} · {info['modelId']}", "backend": info["backend"],
                "sourceTag": tag, "isCloud": False, "available": True, "active": True,
            }],
            "unavailableModels": [],
        }

    @app.post("/api/v1/personas/match")
    def match_personas(body: RecommendationProfile):
        profile = body.model_dump()
        profile["grade"] = _grade_text(body.grade) if isinstance(body.grade, int) else body.grade
        profile["weekly_hours"] = body.weeklyHours
        profile["concern"] = "；".join(filter(None, [body.text, body.background]))
        return {"matches": service.lepis_catalog.match_student_profile(profile, top_k=body.topK)}

    @app.post("/api/v1/recommendations/teachers")
    def recommend_teachers(body: RecommendationProfile):
        return {"teachers": quality.recommend_teachers(service.catalog()["roles"], body.model_dump())[:body.topK]}

    @app.post("/api/v1/recommendations/questions")
    def recommend_questions(body: RecommendationProfile):
        return {"questions": quality.recommend_questions(body.model_dump())[:body.topK]}

    @app.get("/api/v1/catalog")
    def catalog(if_none_match: str = Header(default="", alias="If-None-Match")):
        persona_key = tuple(p.id for p in service.adapter.personas)
        with _catalog_cache_lock:
            if _catalog_cache["key"] != persona_key or _catalog_cache["bytes"] is None:
                raw = json.dumps(
                    service.catalog(),
                    ensure_ascii=False,
                    separators=(",", ":"),
                ).encode("utf-8")
                _catalog_cache["key"] = persona_key
                _catalog_cache["bytes"] = raw
                _catalog_cache["etag"] = f'W/"catalog-{hashlib.sha256(raw).hexdigest()[:16]}"'
            cached_bytes: bytes = _catalog_cache["bytes"]
            etag: str = _catalog_cache["etag"]

        resp_headers = {"ETag": etag, "Cache-Control": "public, max-age=300"}
        if _etag_matches(if_none_match, etag):
            return Response(status_code=304, headers=resp_headers)
        return Response(content=cached_bytes, media_type="application/json", headers=resp_headers)

    @app.post("/api/v1/access-sessions", status_code=201)
    def access_session():
        return {"accessToken": service.issue_token()}

    @app.post("/api/v1/sessions")
    def create_session(
        body: CreateSessionModel,
        authorization: str = Header(default="", alias="Authorization"),
        idempotency_key: str = Header(default="", alias="Idempotency-Key", max_length=120),
    ):
        auth = service.resolve_auth(authorization)
        record, created = service.create(body, auth, idempotency_key)
        with record._lock:
            snapshot = record.snapshot()
            etag = f'W/"{record.id}-v{record.version}"'
        return JSONResponse(
            snapshot, status_code=202 if created else 200,
            headers={
                "Idempotency-Replayed": "false" if created else "true",
                "ETag": etag,
                "Cache-Control": "no-cache",
            },
        )

    @app.get("/api/v1/sessions/{session_id}")
    def get_session(
        session_id: str,
        authorization: str = Header(default="", alias="Authorization"),
        if_none_match: str = Header(default="", alias="If-None-Match"),
    ):
        owner_id = service.access_id(authorization)
        with service.lock:
            record = service.owned(session_id, owner_id)
        with record._lock:
            etag = f'W/"{record.id}-v{record.version}"'
            if _etag_matches(if_none_match, etag):
                return Response(status_code=304, headers={"ETag": etag, "Cache-Control": "no-cache"})
            snapshot = record.snapshot()
        return JSONResponse(snapshot, headers={"ETag": etag, "Cache-Control": "no-cache"})

    @app.get("/api/v1/sessions/{session_id}/orchestrator")
    def get_session_orchestrator_trace(session_id: str, authorization: str = Header(default="", alias="Authorization")):
        owner_id = service.access_id(authorization)
        with service.lock:
            record = service.owned(session_id, owner_id)
        with record._lock:
            trace = record.orchestrator_trace or service.orchestrator_bridge.get_session_trace(session_id)
            if trace is not None:
                return copy.deepcopy(trace)
            return {
                "topology": "legacy",
                "endReason": record.end_reason,
                "converged": False,
                "interrupted": False,
                "steps": len(record.turns),
                "routingLog": [],
            }

    @app.post("/api/v1/sessions/{session_id}/supplement", status_code=202)
    def supplement_session(
        session_id: str,
        body: SupplementModel,
        authorization: str = Header(default="", alias="Authorization"),
    ):
        owner_id = service.access_id(authorization)
        with service.lock:
            record = service.owned(session_id, owner_id)
        payload = service.add_supplement(record, body.text)
        return JSONResponse(payload, status_code=202)

    @app.post("/api/v1/sessions/{session_id}/pause")
    def pause_session(session_id: str, body: PauseModel, authorization: str = Header(default="")):
        owner_id = service.access_id(authorization)
        with service.lock:
            record = service.owned(session_id, owner_id)
        with record._lock:
            return service.pause(record, body.expectedVersion).snapshot()

    @app.post("/api/v1/sessions/{session_id}/followup", status_code=202)
    def followup_session(session_id: str, body: FollowupModel, authorization: str = Header(default="")):
        owner_id = service.access_id(authorization)
        with service.lock:
            record = service.owned(session_id, owner_id)
        with record._lock:
            return service.followup(record, body).snapshot()

    @app.post("/api/v1/sessions/{session_id}/resume", status_code=202)
    def resume_session(session_id: str, body: ResumeModel, authorization: str = Header(default="", alias="Authorization")):
        owner_id = service.access_id(authorization)
        with service.lock:
            record = service.owned(session_id, owner_id)
        resumed = service.resume(record, body.expectedVersion)
        with resumed._lock:
            return resumed.snapshot()

    @app.get("/api/v1/sessions/{session_id}/result")
    def get_result(session_id: str, authorization: str = Header(default="", alias="Authorization")):
        owner_id = service.access_id(authorization)
        with service.lock:
            record = service.owned(session_id, owner_id)
        with record._lock:
            if record.status != "completed" or not record.result:
                raise HTTPException(409, "访谈尚未完成。")
            return copy.deepcopy(record.result)

    @app.get("/api/v1/sessions/{session_id}/evidence/{evidence_id}")
    def get_evidence(session_id: str, evidence_id: str, authorization: str = Header(default="", alias="Authorization")):
        owner_id = service.access_id(authorization)
        with service.lock:
            record = service.owned(session_id, owner_id)
        with record._lock:
            evidence = record.evidence.get(evidence_id)
            if evidence is None:
                raise HTTPException(404, "资料不存在或无权访问。")
            return copy.deepcopy(evidence)

    @app.get("/api/v1/sessions/{session_id}/export")
    def export_session(session_id: str, authorization: str = Header(default="", alias="Authorization")):
        owner_id = service.access_id(authorization)
        with service.lock:
            record = service.owned(session_id, owner_id)
        with record._lock:
            body = service.export(record)
        return JSONResponse(body, headers={"Content-Disposition": f'attachment; filename="{session_id}.json"'})

    # ---- Optional Single-Origin Production SPA Serving ----------------------
    # Strictly registered last and explicitly excludes backend prefixes so
    # /api/*, /healthz, /metrics, /docs, /redoc, /openapi.json are NEVER shadowed.
    if spa_dist_dir is not None and spa_index_html is not None:
        _reserved_roots = frozenset({"api", "healthz", "metrics", "docs", "redoc", "openapi.json"})
        _static_asset_roots = frozenset({"assets", "draco", "models", "licenses"})
        _static_exts = frozenset({
            ".js", ".mjs", ".css", ".map", ".wasm", ".glb", ".gltf",
            ".png", ".jpg", ".jpeg", ".webp", ".gif", ".svg", ".ico",
            ".woff", ".woff2", ".ttf", ".eot", ".json", ".txt", ".xml",
        })

        @app.get("/{full_path:path}", include_in_schema=False)
        def serve_frontend_spa(full_path: str):
            rel = full_path.lstrip("/")
            first_seg = rel.split("/", 1)[0] if rel else ""
            if first_seg in _reserved_roots:
                raise HTTPException(404, "Not Found")

            if rel:
                candidate = (spa_dist_dir / rel).resolve()
                if not candidate.is_relative_to(spa_dist_dir):
                    raise HTTPException(404, "Not Found")
                if candidate.is_file():
                    if first_seg == "assets":
                        return FileResponse(
                            candidate,
                            headers={"Cache-Control": "public, max-age=31536000, immutable"},
                        )
                    return FileResponse(candidate)
                if first_seg in _static_asset_roots or candidate.suffix.lower() in _static_exts:
                    raise HTTPException(404, "Not Found")

            return FileResponse(
                spa_index_html,
                media_type="text/html; charset=utf-8",
                headers={"Cache-Control": "no-cache"},
            )

    return app
