"""Vue / Capacitor 前端契约与真实圆桌引擎的兼容服务。

保留 collab_mas.api 与 roundtable.server 的既有接口，本模块单独实现 TechStack.md
中的 /api/v1 契约：目录、匿名凭据、幂等创建、逐轮快照、恢复、结果、证据和导出。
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
from typing import Any

from fastapi import FastAPI, Header, HTTPException, Request
from fastapi.exceptions import RequestValidationError
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
from pydantic import BaseModel, ConfigDict, Field
from starlette.exceptions import HTTPException as StarletteHTTPException

BACKEND_ROOT = Path(__file__).resolve().parents[2]
if str(BACKEND_ROOT) not in sys.path:
    sys.path.insert(0, str(BACKEND_ROOT))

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


class CreateSessionModel(BaseModel):
    model_config = ConfigDict(extra="forbid")

    caseId: str | None = Field(default=None, min_length=1)
    config: InterviewConfigModel
    roleIds: list[str] = Field(min_length=2, max_length=6)


class ResumeModel(BaseModel):
    expectedVersion: int = Field(ge=1)


def _digest(value: str) -> str:
    return hashlib.sha256(value.encode("utf-8")).hexdigest()


def _grade_text(grade: int) -> str:
    return ("大一", "大二", "大三", "大四", "大五")[grade - 1]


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
        if url.startswith("https://"):
            payload["sourceUrl"] = url
        return payload
    return {
        "id": ident,
        "status": "restricted",
        "exportStatus": "restricted",
        "label": label,
        "locator": f"资料编号 {ident}；公开转载与导出授权待项目组复核",
    }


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
            f"核心困惑：{config['goal']}\n上一位教师发言：{previous[-360:]}\n"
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
        session.spoke_at[persona_id] = session.turn
        session.log.append({"role": "teacher", **reply})
        session.last_turn = [reply]
        self.engine._update_board(session, message, [reply])
        return reply, selected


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
    engine_session: Any = field(default=None, repr=False)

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
        })

    def persisted(self) -> dict[str, Any]:
        return {
            "snapshot": self.snapshot(),
            "accessId": self.access_id,
            "caseId": self.case_id,
            "evidence": list(self.evidence.values()),
            "result": self.result,
            "lastStudent": self.last_student,
        }

    @classmethod
    def restore(cls, data: dict[str, Any]) -> "InterviewRecord":
        snap = data["snapshot"]
        return cls(
            id=snap["id"], access_id=data["accessId"], case_id=data.get("caseId"),
            config=snap["config"], roles=snap["roles"], status=snap["status"],
            version=snap["version"], stage=snap["stage"], progress=snap["progress"],
            turns=snap["turns"], end_reason=snap["endReason"], failure=snap["failure"],
            evidence={item["id"]: item for item in data.get("evidence", [])},
            result=data.get("result"), last_student=data.get("lastStudent", ""),
        )


class InterviewService:
    def __init__(self, adapter: Any | None = None, storage_path: Path | None = None):
        self.adapter = adapter or RoundtableAdapter()
        self.storage_path = storage_path or Path(
            os.environ.get("COLLAB_MAS_FRONTEND_DB", BACKEND_ROOT / "artifacts" / "frontend" / "sessions.json")
        )
        self.lock = threading.RLock()
        self.records: dict[str, InterviewRecord] = {}
        self.tokens: set[str] = set()
        self.idempotency: dict[str, dict[str, str]] = {}
        self.executor = ThreadPoolExecutor(max_workers=1, thread_name_prefix="zhiwu-roundtable")
        self._load()

    def _load(self) -> None:
        if not self.storage_path.exists():
            return
        try:
            data = json.loads(self.storage_path.read_text(encoding="utf-8"))
            self.tokens = set(data.get("tokens", []))
            self.idempotency = data.get("idempotency", {})
            for item in data.get("sessions", []):
                record = InterviewRecord.restore(item)
                if record.status in {"queued", "running"}:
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

    def _save_locked(self) -> None:
        self.storage_path.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "tokens": sorted(self.tokens),
            "idempotency": self.idempotency,
            "sessions": [record.persisted() for record in self.records.values()],
        }
        temporary = self.storage_path.with_suffix(".tmp")
        temporary.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
        temporary.replace(self.storage_path)

    def shutdown(self) -> None:
        self.executor.shutdown(wait=False, cancel_futures=False)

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
        token = secrets.token_urlsafe(32)
        with self.lock:
            self.tokens.add(_digest(token))
            self._save_locked()
        return token

    def access_id(self, authorization: str) -> str:
        if not authorization.startswith("Bearer "):
            raise HTTPException(401, "请先建立实时访问凭据。")
        access = _digest(authorization[7:].strip())
        if access not in self.tokens:
            raise HTTPException(401, "访问凭据无效或已过期。")
        return access

    def owned(self, session_id: str, access_id: str) -> InterviewRecord:
        record = self.records.get(session_id)
        if record is None or secrets.compare_digest(record.access_id, access_id) is False:
            raise HTTPException(404, "当前访谈不存在或无权访问。")
        return record

    def create(self, body: CreateSessionModel, access_id: str, key: str) -> tuple[InterviewRecord, bool]:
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
        selected = [students[0], *teachers]
        config = body.config.model_dump(exclude_none=True)
        fingerprint = _digest(json.dumps(body.model_dump(), ensure_ascii=False, sort_keys=True))
        idem_key = f"{access_id}:{key}"
        with self.lock:
            previous = self.idempotency.get(idem_key)
            if previous:
                if previous["requestHash"] != fingerprint:
                    raise HTTPException(409, "同一幂等键不能用于不同配置。")
                return self.records[previous["sessionId"]], False
            session_id = f"live-{uuid.uuid4().hex[:12]}"
            record = InterviewRecord(
                id=session_id, access_id=access_id, case_id=body.caseId,
                config=config, roles=copy.deepcopy(selected),
                progress={
                    "currentTopic": "明确诉求", "coveredTopics": [],
                    "openQuestions": [], "remainingTurns": config["maxTurns"],
                },
            )
            record.engine_session = self.adapter.new_session(_opening(config), [role["id"] for role in teachers])
            self.records[session_id] = record
            self.idempotency[idem_key] = {"requestHash": fingerprint, "sessionId": session_id}
            self._save_locked()
            self.executor.submit(self._run, session_id)
            return record, True

    def resume(self, record: InterviewRecord, expected_version: int) -> InterviewRecord:
        with self.lock:
            if record.version != expected_version:
                raise HTTPException(409, "访谈版本已变化，请重新读取。")
            if record.status != "failed" or not record.failure or not record.failure["retryable"]:
                raise HTTPException(409, "当前访谈不需要恢复。")
            record.status = "queued"
            record.failure = None
            record.version += 1
            if record.engine_session is None:
                record.engine_session = self.adapter.restore_session(record)
            self._save_locked()
            self.executor.submit(self._run, record.id)
            return record

    def _session(self, record: InterviewRecord) -> Any:
        if record.engine_session is None:
            record.engine_session = self.adapter.restore_session(record)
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

    def _append_turn(self, record: InterviewRecord, role: dict[str, Any], text: str,
                     decision: dict[str, Any], topic: str, state_changes: list[dict] | None = None) -> None:
        seq = len(record.turns) + 1
        turn_id = f"turn-{seq}"
        session = self._session(record)
        open_questions = list(dict.fromkeys(session.board.get("open", [])))[:3]
        progress = {
            "currentTopic": topic,
            "coveredTopics": list(dict.fromkeys([*record.progress["coveredTopics"], topic])),
            "openQuestions": open_questions,
            "remainingTurns": record.config["maxTurns"] - seq,
        }
        turn = {
            "id": turn_id, "seq": seq, "roleId": role["id"], "topic": topic, "text": text,
            "decision": decision, "progressAfter": progress, "stateChanges": state_changes or [],
        }
        record.turns.append(turn)
        record.progress = progress
        record.version += 1
        self._save_locked()

    def _run(self, session_id: str) -> None:
        try:
            with self.lock:
                record = self.records[session_id]
                if record.status != "queued":
                    return
                record.status = "running"
                record.stage = "turn"
                record.version += 1
                self._save_locked()
            while True:
                with self.lock:
                    record = self.records[session_id]
                    if len(record.turns) >= record.config["maxTurns"]:
                        break
                    seq = len(record.turns) + 1
                    student_turn = seq == 1 or (seq % 2 == 1 and seq < record.config["maxTurns"])
                    role = record.roles[0] if student_turn else self._choose_teacher(record)
                    previous = next((turn["text"] for turn in reversed(record.turns)
                                     if turn["roleId"] != record.roles[0]["id"]), "")
                if student_turn:
                    text = _opening(record.config) if seq == 1 else self.adapter.student_followup(
                        self._session(record), record.config, previous,
                    )
                    with self.lock:
                        self.adapter.accept_student(self._session(record), text)
                        record.last_student = text
                        decision = {
                            "action": "open" if seq == 1 else "ask",
                            "reason": "主智能体安排学生先建立真实背景与讨论基准。" if seq == 1
                            else "主智能体根据教师上一轮建议，安排学生追问可执行细节。",
                            "evidenceIds": [],
                        }
                        changes = []
                        if seq == 1:
                            changes = [{
                                "roleId": role["id"], "field": "专业与年级", "before": None,
                                "after": f"{record.config['major']} · {_grade_text(record.config['grade'])}",
                                "basisTurnId": f"turn-{seq}", "evidenceIds": [], "confidence": 1.0,
                            }]
                        self._append_turn(record, role, text, decision, "明确诉求" if seq == 1 else "学生追问", changes)
                else:
                    reply, used = self.adapter.speak(
                        self._session(record), role["id"], record.last_student,
                        speaker_idx=len(record.turns) % 2,
                    )
                    evidence_ids = []
                    with self.lock:
                        for item in used:
                            public = _evidence_public(item)
                            record.evidence[public["id"]] = public
                            evidence_ids.append(public["id"])
                        decision = {
                            "action": "supplement",
                            "reason": f"主智能体按当前问题相关度与未发言优先原则调度{role['name']}；Supervisor 已校验角色边界与发言归属。",
                            "evidenceIds": evidence_ids,
                        }
                        self._append_turn(record, role, reply["text"], decision, role["expertise"])
            with self.lock:
                record.stage = "finalize"
                record.version += 1
                self._save_locked()
                self._finalize(record)
        except Exception:
            logger.exception("前端实时圆桌生成失败：%s", session_id)
            with self.lock:
                record = self.records[session_id]
                record.status = "failed"
                record.failure = {
                    "code": "generation_failed",
                    "message": "模型或检索暂时不可用，请检查模型资源后继续本场访谈。",
                    "stage": record.stage,
                    "retryable": True,
                }
                record.version += 1
                self._save_locked()

    def _finalize(self, record: InterviewRecord) -> None:
        student_id = record.roles[0]["id"]
        recommendations = []
        for index, turn in enumerate(turn for turn in record.turns if turn["roleId"] != student_id):
            recommendations.append({
                "id": f"{record.id}-rec-{index + 1}",
                "roleId": turn["roleId"], "turnId": turn["id"], "text": turn["text"],
                "conditions": [
                    f"当前目标：{record.config['goal']}",
                    f"每周可投入 {record.config['weeklyHours']:g} 小时",
                ],
                "kind": "role_opinion",
                "evidenceIds": turn["decision"]["evidenceIds"],
                "pendingChecks": list(record.progress["openQuestions"]),
            })
        record.result = {
            "sessionId": record.id,
            "recommendations": recommendations,
            "openQuestions": list(record.progress["openQuestions"]),
            "evidenceIndex": copy.deepcopy(list(record.evidence.values())),
        }
        record.status = "completed"
        record.stage = "done"
        record.end_reason = "turn_limit"
        record.failure = None
        record.version += 1
        self._save_locked()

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


def create_app(service: InterviewService | None = None) -> FastAPI:
    service = service or InterviewService()

    @asynccontextmanager
    async def lifespan(_app: FastAPI):
        yield
        service.shutdown()

    app = FastAPI(title="智晤圆桌 · 前后端统一实时服务", version="1.0.0", lifespan=lifespan)
    origins = [item.strip() for item in os.environ.get(
        "COLLAB_MAS_CORS_ORIGINS",
        "http://127.0.0.1:5173,http://localhost:5173,http://127.0.0.1:7100,http://localhost:7100",
    ).split(",") if item.strip()]
    app.add_middleware(
        CORSMiddleware,
        allow_origins=origins,
        allow_origin_regex=r"^https?://(localhost|127\.0\.0\.1)(:\d+)?$",
        allow_methods=["GET", "POST", "OPTIONS"],
        allow_headers=["Accept", "Authorization", "Content-Type", "Idempotency-Key"],
        expose_headers=["Content-Disposition", "Idempotency-Replayed"],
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
        return {"status": "ok", "contract": "zhiwu-roundtable/v1", "sessions": len(service.records)}

    @app.get("/api/v1/catalog")
    def catalog():
        return service.catalog()

    @app.post("/api/v1/access-sessions", status_code=201)
    def access_session():
        return {"accessToken": service.issue_token()}

    @app.post("/api/v1/sessions")
    def create_session(
        body: CreateSessionModel,
        authorization: str = Header(default="", alias="Authorization"),
        idempotency_key: str = Header(default="", alias="Idempotency-Key", max_length=120),
    ):
        record, created = service.create(body, service.access_id(authorization), idempotency_key)
        with service.lock:
            snapshot = record.snapshot()
        return JSONResponse(
            snapshot, status_code=202 if created else 200,
            headers={"Idempotency-Replayed": "false" if created else "true"},
        )

    @app.get("/api/v1/sessions/{session_id}")
    def get_session(session_id: str, authorization: str = Header(default="", alias="Authorization")):
        with service.lock:
            return service.owned(session_id, service.access_id(authorization)).snapshot()

    @app.post("/api/v1/sessions/{session_id}/resume", status_code=202)
    def resume_session(session_id: str, body: ResumeModel, authorization: str = Header(default="", alias="Authorization")):
        with service.lock:
            record = service.owned(session_id, service.access_id(authorization))
            return service.resume(record, body.expectedVersion).snapshot()

    @app.get("/api/v1/sessions/{session_id}/result")
    def get_result(session_id: str, authorization: str = Header(default="", alias="Authorization")):
        with service.lock:
            record = service.owned(session_id, service.access_id(authorization))
            if record.status != "completed" or not record.result:
                raise HTTPException(409, "访谈尚未完成。")
            return copy.deepcopy(record.result)

    @app.get("/api/v1/sessions/{session_id}/evidence/{evidence_id}")
    def get_evidence(session_id: str, evidence_id: str, authorization: str = Header(default="", alias="Authorization")):
        with service.lock:
            record = service.owned(session_id, service.access_id(authorization))
            evidence = record.evidence.get(evidence_id)
            if evidence is None:
                raise HTTPException(404, "资料不存在或无权访问。")
            return copy.deepcopy(evidence)

    @app.get("/api/v1/sessions/{session_id}/export")
    def export_session(session_id: str, authorization: str = Header(default="", alias="Authorization")):
        with service.lock:
            record = service.owned(session_id, service.access_id(authorization))
            body = service.export(record)
        return JSONResponse(body, headers={"Content-Disposition": f'attachment; filename="{session_id}.json"'})

    return app
