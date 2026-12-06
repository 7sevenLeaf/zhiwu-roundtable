"""Domestic admissions API. The upstream identity proxy sets X-User-Id."""
import asyncio
import hashlib
import json
import logging
import os
import time
from concurrent.futures import CancelledError
from contextlib import asynccontextmanager
from pathlib import Path
from secrets import compare_digest
from threading import Event
from typing import Annotated, Literal

from anyio import CancelScope
from fastapi import Depends, FastAPI, Header, HTTPException, Request, Response
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse, StreamingResponse
from pydantic import BaseModel, ConfigDict, Field, StringConstraints
from starlette.exceptions import HTTPException as StarletteHTTPException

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
from .simulated_student import SimulatedStudent
from .storage import SQLiteSessionStore
from .substrate.layered_persona import student_persona
from .substrate.world_model import InterviewScenario, StudentProfileState, StudentTwin

# 圆桌议题推进到里程碑的映射，用于仿真访谈自动安排下一问
MILESTONE_BY_TOPIC = {
    "positioning": "positioning",
    "recommendation": "positioning",
    "pathway": "pathway",
    "preparation": "timeline",
    "advisor": "timeline",
}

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


User = Annotated[str, Depends(request_user)]
UtteranceText = Annotated[str, StringConstraints(max_length=1200, strip_whitespace=False)]


class SessionRequest(BaseModel):
    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True)
    session_id: str = Field(min_length=1, max_length=120)
    confirmed_profile: StudentProfileState | None = None
    goal: str | None = Field(default=None, min_length=1, max_length=240)


class QuizRequest(SessionRequest):
    answers: list[Annotated[str, Field(max_length=100)]] = Field(default_factory=list, max_length=20)
    mentor_ids: list[str] | None = Field(default=None, min_length=1, max_length=20)


class TurnRequest(SessionRequest):
    message: UtteranceText
    mentor_id: str | None = None


class ScenarioRequest(SessionRequest):
    """仿真访谈情境：可选导师、轮次与调度模式，默认动态调度。"""
    label: str = Field(default="", max_length=80)
    answers: list[Annotated[str, Field(max_length=100)]] = Field(default_factory=list, max_length=20)
    mentor_ids: list[str] | None = Field(default=None, min_length=1, max_length=20)
    max_turns: int = Field(default=3, ge=1, le=6)
    scheduler_mode: Literal["dynamic", "fixed"] = "dynamic"


class InterruptRequest(SessionRequest):
    turn_id: str = Field(min_length=1, max_length=80)
    message: UtteranceText = ""


class TwinRequest(BaseModel):
    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True)
    profile: StudentProfileState | None = None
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
    world.profile = twin.profile.model_copy(deep=True)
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
    if req.confirmed_profile is not None:
        updates.update(req.confirmed_profile.model_dump(exclude_unset=True))
    if updates:
        values = world.profile.model_dump()
        values.update(updates)
        world.profile = StudentProfileState.model_validate(values)
        world.slot_evidence.update(dict.fromkeys(updates, ident))
    if req.goal is not None:
        world.session_goal = req.goal
        world.slot_evidence["session_goal"] = ident
        world.last_on_task_query = ""
    world.version += 1


def _fingerprint(payload) -> str:
    return hashlib.sha256(json.dumps(payload, sort_keys=True, ensure_ascii=False,
                                     default=str).encode()).hexdigest()


def replay_response(store, user, key, endpoint, payload):
    """命中幂等键时直接重放已落库响应；同键不同请求体返回 409。"""
    if not key:
        return None
    cached = store.idem_get(user, key)
    if cached is None:
        return None
    if cached["endpoint"] != endpoint or cached["request_hash"] != _fingerprint(payload):
        raise HTTPException(409, "Idempotency-Key 已用于不同请求")
    return JSONResponse(json.loads(cached["body"]), headers={"Idempotency-Replayed": "true"})


def create_app(service=None, store=None, *, mode="adaptive", proxy_token=None, jwt_secret=None,
               rate_limit_per_min=None, max_concurrency=None, log_json=None,
               request_timeout=None, max_body_bytes=None, shutdown_grace=None,
               cleanup_interval=None, idempotency_ttl=None, retention_days=None):
    service = service or DomesticMVP()
    store = store if store is not None and not isinstance(store, (str, Path)) else SQLiteSessionStore(
        store or os.environ.get("COLLAB_MAS_MVP_DB", "artifacts/mvp/runtime.sqlite3")
    )
    running = {}
    deadline_seconds = service.cfg["deadline_s"]
    sim_student = SimulatedStudent()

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
    metrics = Metrics()
    app.state.metrics = metrics
    limiter = RateLimiter(int(os.environ.get("COLLAB_MAS_RATE_LIMIT_PER_MIN", "60"))
                          if rate_limit_per_min is None else rate_limit_per_min)
    concurrency = ConcurrencyLimiter(int(os.environ.get("COLLAB_MAS_MAX_CONCURRENCY", "4"))
                                     if max_concurrency is None else max_concurrency)
    app.add_middleware(RequestGuardMiddleware, limiter=limiter, concurrency=concurrency,
                       metrics=metrics, jwt_secret=app.state.jwt_secret,
                       max_body_bytes=max_body, timeout_seconds=timeout_s)
    json_logs = (os.environ.get("COLLAB_MAS_LOG_JSON", "").lower() in {"1", "true", "yes"}
                 if log_json is None else log_json)
    if json_logs:
        configure_json_logging()

    def error_response(status: int, detail, code: str | None = None):
        return JSONResponse(error_body(detail, status, code), status_code=status,
                            headers={"X-Request-Id": request_id_var.get()})

    @app.exception_handler(StarletteHTTPException)
    async def http_exception_handler(_request, exc):
        response = error_response(exc.status_code, exc.detail)
        if exc.headers:
            response.headers.update(exc.headers)
        return response

    @app.exception_handler(RequestValidationError)
    async def validation_exception_handler(_request, exc):
        errors = exc.errors()
        detail = errors[0].get("msg", "请求参数不合法") if errors else "请求参数不合法"
        return error_response(422, detail, code="validation_error")

    @app.exception_handler(Exception)
    async def unhandled_exception_handler(_request, exc):
        logger.exception("unhandled error", exc_info=exc)
        return error_response(500, "服务器内部错误", code="internal_error")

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
        return {"status": "ok", "db": "ok", "mode": mode,
                "schema_version": getattr(store, "schema_version", None)}

    @app.get("/metrics")
    def metrics_view():
        gauges = {"collab_mas_inflight_requests": concurrency.total}
        gauges.update({f"collab_mas_service_{name}": value
                       for name, value in getattr(service, "stats", {}).items()})
        return Response(metrics.render(gauges), media_type="text/plain; version=0.0.4")

    @app.get("/api/v1/sessions/{session_id}")
    def session_snapshot(session_id: str, user: User):
        world, graph, generation = store.snapshot((user, session_id))
        return {"world": world.model_dump(), "decisions": graph.model_dump(), "active_turn_id": generation,
                "memory": [unit.model_dump() for unit in world.memory_units[-10:]],
                "consistency": world.consistency_log[-5:]}

    @app.get("/api/v1/student")
    def student(user: User):
        """返回跨会话的学生数据分身：画像、里程碑、连续活跃与下一步建议。"""
        with store.transaction() as db:
            twin = store.load_twin(db, user)
        return twin_payload(twin)

    @app.patch("/api/v1/student")
    def update_student(req: TwinRequest, user: User):
        """允许学生手动补充或修正数据分身，不依赖某一次会话。"""
        with store.transaction() as db:
            twin = store.load_twin(db, user)
            if req.profile is not None:
                values = twin.profile.model_dump()
                values.update(req.profile.model_dump(exclude_unset=True, exclude_none=True))
                twin.profile = StudentProfileState.model_validate(values)
            if req.goal is not None:
                twin.goals = list(dict.fromkeys([*twin.goals, req.goal]))[-10:]
            twin.remember("profile", "profile", "手动更新了升学档案")
            store.save_twin(db, twin)
        return twin_payload(twin)

    @app.get("/api/v1/student/timeline")
    def student_timeline(user: User, limit: int = 20):
        limit = max(1, min(limit, 50))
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
        cached = replay_response(store, user, idempotency_key, "quiz", req.model_dump())
        if cached is not None:
            return cached
        key = (user, req.session_id)
        values = list(req.answers)
        if req.confirmed_profile:
            values.extend(req.confirmed_profile.target_paths)
        profile, recommendations = service.personas.quiz(values)
        selected = req.mentor_ids or recommendations
        if not selected or len(set(selected)) != len(selected) or not set(selected) <= service.personas.mentors.keys():
            raise HTTPException(422, "请至少选择一位有效导师，且不能重复")
        with store.transaction() as db:
            world, graph, _ = store.load(db, key)
            seed_world(world, store.load_twin(db, user))
            if store.active_turn(db, key, deadline_seconds + 30):
                raise HTTPException(409, "请先打断当前回合")
            ident = store.append(db, key, "quiz", req.model_dump_json())
            confirmed(world, req, ident)
            world.mentor_ids = selected
            store.save(db, key, world, graph, None)
            store.merge_twin(db, user, world, "quiz", f"完成入学测评，选择导师：{'、'.join(selected)}")
        response = {"profile": profile.model_dump() if profile else None,
                    "recommended_mentors": recommendations, "selected_mentors": selected,
                    "mentor_cards": [service.personas.mentors[m].model_dump(exclude={"provider"}) for m in selected],
                    "utterance_id": ident, "coverage": world.profile.coverage_score(),
                    "missing_required_slots": world.profile.missing_required_slots()}
        if idempotency_key:
            store.idem_put(user, idempotency_key, "quiz", _fingerprint(req.model_dump()), response)
            return JSONResponse(response, headers={"Idempotency-Replayed": "false"})
        return response

    @app.post("/api/v1/simulate")
    def simulate(req: ScenarioRequest, user: User,
                 idempotency_key: Annotated[str, Header(alias="Idempotency-Key", max_length=120)] = ""):
        """硅基学生自动提问的仿真访谈：同一情境连续跑多轮并落库。"""
        cached = replay_response(store, user, idempotency_key, "simulate", req.model_dump())
        if cached is not None:
            return cached
        key = (user, req.session_id)
        values = [*req.answers, *(req.confirmed_profile.target_paths if req.confirmed_profile else [])]
        _, recommendations = service.personas.quiz(values)
        with store.transaction() as db:
            world, graph, _ = store.load(db, key)
            twin = store.load_twin(db, user)
            seed_world(world, twin)
            if store.active_turn(db, key, deadline_seconds + 30):
                raise HTTPException(409, "请先打断当前回合")
            selected = req.mentor_ids or world.mentor_ids or recommendations
            if not selected or len(set(selected)) != len(selected) or not set(selected) <= set(service.personas.mentors):
                raise HTTPException(422, "请至少选择一位有效导师，且不能重复")
            ident = store.append(db, key, "scenario", req.model_dump_json())
            confirmed(world, req, ident)
            world.mentor_ids = selected
            world.scenario = InterviewScenario(scenario_id=req.session_id, label=req.label or "仿真访谈",
                                               max_turns=req.max_turns, scheduler_mode=req.scheduler_mode)
            store.save(db, key, world, graph, None)
            store.merge_twin(db, user, world, "scenario", f"创建仿真情境：{world.scenario.label}")

        turns = []
        for _ in range(req.max_turns):
            with store.transaction() as db:
                world, graph, _ = store.load(db, key)
                question = sim_student.ask(world)
                ident = store.append(db, key, "message", question["question"])
                world.turn_count += 1
                if not store.claim(db, key, world, graph, ident, ttl=deadline_seconds + 30):
                    raise HTTPException(409, "当前会话已有进行中的回合")
            try:
                result = service.run(question["question"], world, graph, ident, None, mode=mode,
                                     scheduler_mode=req.scheduler_mode, long_term_memory=twin.units)
            except Exception:
                store.cancel(key, ident)
                raise
            milestone = MILESTONE_BY_TOPIC.get(result.intent_kind)
            if milestone and milestone not in world.milestones_covered:
                world.milestones_covered.append(milestone)
            if not store.commit_result(key, ident, world, graph, result):
                raise HTTPException(409, "回合已失效")
            metrics.inc("collab_mas_turns_completed_total")
            turns.append({
                "turn_id": ident,
                "round": result.turn_index,
                "question": question,
                "stop_reason": result.stop_reason,
                "final_reply": result.final_reply,
                "scheduler": world.scheduler_log[-1] if world.scheduler_log else None,
            })
        response = {"session_id": req.session_id,
                    "scenario": world.scenario.model_dump() if world.scenario else None,
                    "turns": turns}
        if idempotency_key:
            store.idem_put(user, idempotency_key, "simulate", _fingerprint(req.model_dump()), response)
            return JSONResponse(response, headers={"Idempotency-Replayed": "false"})
        return response

    @app.get("/api/v1/sessions/{session_id}/export")
    def export_session(session_id: str, user: User):
        """导出可追溯的结构化样本，逐条标注事实、观点与推断。"""
        key = (user, session_id)
        world, _, _ = store.snapshot(key)
        records = store.results(key)
        if world.scenario is None and not records:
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
        return Response(body, media_type="application/x-ndjson",
                        headers={"Content-Disposition": f'attachment; filename="{session_id}.jsonl"'})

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
        deadline = time.monotonic() + deadline_seconds
        key = (user, req.session_id)
        if req.mentor_id and req.mentor_id not in service.personas.mentors:
            raise HTTPException(422, "未知导师")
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
            world.turn_count += 1
            # 回合占用下沉到存储层：多进程下同样互斥，超过租约的僵尸回合可被接管。
            if not store.claim(db, key, world, graph, ident, ttl=deadline_seconds + 30):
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
                                               deadline=deadline, long_term_memory=twin.units)

            def frame(kind, data):
                return f"event: {kind}\ndata: {json.dumps(data, ensure_ascii=False)}\n\n"

            work = asyncio.create_task(run())

            def consume(task):
                if not task.cancelled():
                    task.exception()

            work.add_done_callback(consume)
            try:
                yield frame("started", {"turn_id": ident})
                while not work.done() or not queue.empty():
                    if stop.is_set():
                        yield frame("interrupted", {"turn_id": ident})
                        return
                    if time.monotonic() >= deadline and not work.done():
                        stop.set()
                        yield frame("timeout", {"turn_id": ident})
                        return
                    try:
                        kind, data = await asyncio.wait_for(
                            queue.get(), timeout=max(.001, min(.10, deadline - time.monotonic()))
                        )
                    except asyncio.TimeoutError:
                        continue
                    if stop.is_set():
                        yield frame("interrupted", {"turn_id": ident})
                        return
                    yield frame(kind, data)
                result = work.result()
                if stop.is_set() or not await asyncio.to_thread(store.commit_result, key, ident, world, graph, result):
                    yield frame("interrupted", {"turn_id": ident})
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
            finally:
                stop.set()
                running.pop(ident, None)
                with CancelScope(shield=True):
                    await asyncio.to_thread(store.cancel, key, ident)

        return StreamingResponse(events(), media_type="text/event-stream",
                                 headers={"Cache-Control": "no-store", "X-Accel-Buffering": "no"})

    return app
