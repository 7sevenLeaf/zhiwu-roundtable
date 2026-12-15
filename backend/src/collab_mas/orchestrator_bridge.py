"""Strictly one-way host adapter bridging `collab_mas` to the independent `agent_orchestrator` package.

Design invariants:
  1. Zero reverse coupling: `agent_orchestrator` NEVER imports `collab_mas` or `roundtable`.
     This module is the sole bridge (`collab_mas -> agent_orchestrator`).
  2. Graceful degradation: if `agent_orchestrator` is uninstalled, unavailable, or disabled via
     `ZHIWU_ORCHESTRATOR_ENABLED=false`, this module raises ZERO `ImportError` and reports
     `available=False` / `enabled=False`, allowing `InterviewService` to run 100% on its legacy path.
  3. Complete persona & contract preservation:
     - All turns persist through the host's `_append_turn` callback (preserving `StudentTwin`
       seeding & commit-back, `MemoryBot`, `Supervisor`, `FActScore`, and evidence authorization).
     - `/api/v1` session snapshots remain 100% compliant with `src/domain/interview.ts` Zod schemas
       (`endReason` strictly in `{"turn_limit", "topics_resolved"}`, `decision.action` strictly in
       `{"open", "ask", "supplement", "switch_topic"}`, `remainingTurns >= 0`).
  4. Full Pregel BSP capabilities:
     - All 4 built-in topologies (`supervisor`, `selector`, `parallel_fanout`, `swarm`) via
       `OrchestratorHostFacade` + `PluginRegistry` runtime hot-swapping.
     - True concurrent isolated Simultaneous-Talk `Send` fan-out (`parallel_fanout`) + deterministic
       ReConcile consensus barrier aggregation.
     - Emotion/stress de-escalation boost (routing anxious/stressed students to `T10_wellbeing`).
     - Early convergence termination (`endReason="topics_resolved"`) before `maxTurns`.
     - Durable SQLite WAL checkpointing with crash-recovery resume (zero duplicate turns) and
       HITL `Interrupt` + `Command(resume=...)` pause/resume hooks.
"""
from __future__ import annotations

import copy
import importlib
import json
import logging
import os
import re
import sys
import threading
import time
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from .models.openai_compat import OpenAICompatProvider
from .models.registry import is_server_mode

logger = logging.getLogger(__name__)

VALID_TOPOLOGIES: tuple[str, ...] = ("supervisor", "selector", "parallel_fanout", "swarm")
DEFAULT_TOPOLOGY = "supervisor"
DEFAULT_CONVERGE_THRESHOLD = 0.85

SPEAKER_GATE_RESPONSE_FORMAT: dict[str, Any] = {
    "type": "json_schema",
    "json_schema": {
        "name": "roundtable_speaker_gate",
        "strict": True,
        "schema": {
            "type": "object",
            "properties": {
                "decisions": {
                    "type": "array",
                    "items": {
                        "type": "object",
                        "properties": {
                            "role_id": {"type": "string"},
                            "should_speak": {"type": "boolean"},
                            "priority": {"type": "integer"},
                            "reason": {"type": "string"},
                        },
                        "required": ["role_id", "should_speak", "priority", "reason"],
                        "additionalProperties": False,
                    },
                }
            },
            "required": ["decisions"],
            "additionalProperties": False,
        },
    },
}

_EMOTION_DISTRESS_RE = re.compile(
    r"(焦虑|崩溃|压力(?:很大|太大|山大)|失眠|拖延|迷茫|学不下去|心态(?:崩|炸|不好)|"
    r"害怕失败|好累|倦怠|内耗|自我怀疑|撑不住|抑郁|情绪)",
    re.IGNORECASE,
)


def _env_truthy(name: str, default: bool = False) -> bool:
    raw = os.environ.get(name, "").strip().lower()
    if not raw:
        return default
    return raw in {"1", "true", "yes", "on"}


def _import_orchestrator() -> Any | None:
    """Dynamically load `agent_orchestrator` without failing if uninstalled or masked in `sys.modules`."""
    if "agent_orchestrator" in sys.modules and sys.modules["agent_orchestrator"] is None:
        return None
    try:
        return importlib.import_module("agent_orchestrator")
    except Exception:
        return None


def is_orchestrator_module_available() -> bool:
    return _import_orchestrator() is not None


def detect_student_distress(text: str) -> bool:
    """Detect emotional distress / burnout / anxiety signals for wellbeing routing."""
    return bool(text and _EMOTION_DISTRESS_RE.search(text))


@dataclass
class OrchestrationRunResult:
    """Structured outcome returned to `InterviewService` after an orchestrated run."""

    topology: str
    end_reason: str | None
    converged: bool = False
    convergence_reason: str = ""
    interrupted: bool = False
    interrupts: list[dict[str, Any]] = field(default_factory=list)
    checkpoint_id: str | None = None
    steps: int = 0
    routing_log: list[dict[str, Any]] = field(default_factory=list)
    parallel_batches: list[dict[str, Any]] = field(default_factory=list)
    speaker_gate_log: list[dict[str, Any]] = field(default_factory=list)
    emotion_escalated: bool = False
    elapsed_ms: float = 0.0

    def public_trace(self) -> dict[str, Any]:
        return {
            "topology": self.topology,
            "endReason": self.end_reason,
            "converged": self.converged,
            "convergenceReason": self.convergence_reason,
            "interrupted": self.interrupted,
            "interrupts": copy.deepcopy(self.interrupts),
            "checkpointId": self.checkpoint_id,
            "steps": self.steps,
            "routingLog": copy.deepcopy(self.routing_log),
            "parallelBatches": copy.deepcopy(self.parallel_batches),
            "speakerGateLog": copy.deepcopy(self.speaker_gate_log),
            "emotionEscalated": self.emotion_escalated,
            "elapsedMs": round(self.elapsed_ms, 2),
        }


class RoundtableOrchestratorBridge:
    """Pluggable host facade mounting `agent_orchestrator` onto `InterviewService`."""

    def __init__(
        self,
        *,
        checkpoint_db_path: Path | str | None = None,
        enabled: bool | None = None,
        topology: str | None = None,
        converge_threshold: float | None = None,
    ) -> None:
        self._lock = threading.RLock()
        self.checkpoint_db_path = Path(checkpoint_db_path) if checkpoint_db_path is not None else None
        self._enabled_pref: bool = (
            _env_truthy("ZHIWU_ORCHESTRATOR_ENABLED", default=False)
            if enabled is None
            else bool(enabled)
        )
        raw_topo = (
            (topology or os.environ.get("ZHIWU_ORCHESTRATOR_TOPOLOGY", DEFAULT_TOPOLOGY)).strip()
            or DEFAULT_TOPOLOGY
        )
        self._topology: str = raw_topo if raw_topo in VALID_TOPOLOGIES else DEFAULT_TOPOLOGY
        env_thresh = os.environ.get("ZHIWU_ORCHESTRATOR_CONVERGE_THRESHOLD", "").strip()
        if converge_threshold is not None:
            self._converge_threshold = float(converge_threshold)
        elif env_thresh:
            try:
                self._converge_threshold = float(env_thresh)
            except ValueError:
                self._converge_threshold = DEFAULT_CONVERGE_THRESHOLD
        else:
            self._converge_threshold = DEFAULT_CONVERGE_THRESHOLD

        self._facade: Any | None = None
        self._checkpointer: Any | None = None
        self._traces: dict[str, dict[str, Any]] = {}
        self._init_runtime_if_available()

    def _init_runtime_if_available(self) -> Any | None:
        ao = _import_orchestrator()
        if ao is None:
            self._facade = None
            return None
        if self._facade is None:
            registry = ao.create_default_registry()
            if self._topology not in registry:
                self._topology = DEFAULT_TOPOLOGY
            self._facade = ao.OrchestratorHostFacade(
                registry=registry,
                active_plugin=self._topology,
                enabled=self._enabled_pref,
            )
        return ao

    def _get_checkpointer(self, ao: Any) -> Any:
        with self._lock:
            if self._checkpointer is not None:
                return self._checkpointer
            if self.checkpoint_db_path is not None:
                self.checkpoint_db_path.parent.mkdir(parents=True, exist_ok=True)
                self._checkpointer = ao.SQLiteCheckpointStore(self.checkpoint_db_path)
            else:
                self._checkpointer = ao.InMemoryCheckpointStore()
            return self._checkpointer

    def is_available(self) -> bool:
        return _import_orchestrator() is not None

    def is_enabled(self, session_override: bool | None = None) -> bool:
        with self._lock:
            if not self.is_available():
                return False
            if session_override is not None:
                return bool(session_override)
            return bool(self._enabled_pref)

    def resolve_topology(self, session_topology: str | None = None) -> str:
        with self._lock:
            candidate = (session_topology or self._topology).strip()
            ao = self._init_runtime_if_available()
            if ao is None or self._facade is None:
                return "legacy"
            if candidate not in self._facade.registry:
                raise ValueError(
                    f"未知编排拓扑 '{candidate}'，可选值：{', '.join(self.list_plugin_names())}"
                )
            return candidate

    def list_plugin_names(self) -> list[str]:
        with self._lock:
            ao = self._init_runtime_if_available()
            if ao is None or self._facade is None:
                return []
            return [item["name"] for item in self._facade.registry.list_plugins()]

    def configure(
        self,
        *,
        enabled: bool | None = None,
        topology: str | None = None,
    ) -> dict[str, Any]:
        """Toggle orchestrator on/off or hot-swap topology at runtime without restarting the server."""
        with self._lock:
            ao = self._init_runtime_if_available()
            if ao is None or self._facade is None:
                if enabled is True:
                    raise RuntimeError("agent_orchestrator 模块未安装或不可用，无法启用编排器。")
                if enabled is False:
                    self._enabled_pref = False
                return self.status()

            if topology is not None:
                topo = topology.strip()
                if topo not in self._facade.registry:
                    raise ValueError(
                        f"未知编排拓扑 '{topo}'，可选值：{', '.join(self.list_plugin_names())}"
                    )
                self._topology = topo
                if enabled is None:
                    if self._enabled_pref:
                        self._facade.hot_swap(topo)
                    else:
                        self._facade._active_plugin = topo  # preserve disabled state until enabled
                elif enabled:
                    self._facade.hot_swap(topo)
                    self._enabled_pref = True
                else:
                    self._facade._active_plugin = topo
                    self._facade.disable()
                    self._enabled_pref = False
            elif enabled is not None:
                self._enabled_pref = bool(enabled)
                if self._enabled_pref:
                    self._facade.enable(self._topology)
                else:
                    self._facade.disable()

            return self.status()

    def status(self) -> dict[str, Any]:
        with self._lock:
            ao = self._init_runtime_if_available()
            available = ao is not None and self._facade is not None
            plugin_details: list[dict[str, str]] = (
                self._facade.registry.list_plugins() if available and self._facade is not None else []
            )
            plugin_names = [item["name"] for item in plugin_details]
            active = bool(available and self._enabled_pref)
            return {
                "available": available,
                "enabled": active,
                "topology": self._topology if active else "legacy",
                "configuredTopology": self._topology,
                "plugins": plugin_names,
                "available_topologies": plugin_names,
                "pluginDetails": plugin_details,
                "engine": "agent_orchestrator (LangGraph Pregel BSP)" if available else "legacy",
                "checkpointBackend": (
                    "sqlite_wal"
                    if available and self.checkpoint_db_path is not None
                    else ("memory" if available else "none")
                ),
                "checkpointPath": str(self.checkpoint_db_path) if (available and self.checkpoint_db_path) else "",
            }

    def get_session_trace(self, session_id: str) -> dict[str, Any] | None:
        with self._lock:
            trace = self._traces.get(session_id)
            return copy.deepcopy(trace) if trace is not None else None

    def get_checkpoint(self, session_id: str) -> Any | None:
        ao = _import_orchestrator()
        if ao is None:
            return None
        return self._get_checkpointer(ao).get_latest(session_id)

    def get_checkpoint_history(self, session_id: str) -> list[Any]:
        ao = _import_orchestrator()
        if ao is None:
            return []
        return self._get_checkpointer(ao).list_history(session_id)

    # -----------------------------------------------------------------------
    # Teacher Scoring, Emotion De-escalation & Convergence Evaluation
    # -----------------------------------------------------------------------

    @staticmethod
    def _rank_teachers(
        *,
        teachers: list[dict[str, Any]],
        turns: list[dict[str, Any]],
        student_id: str,
        message: str,
        adapter: Any,
        last_teacher_id: str = "",
        allow_repeat: bool = True,
    ) -> tuple[list[dict[str, Any]], bool]:
        """Rank teachers by un-spoken fairness, keyword match, E5 semantic similarity, and distress boost."""
        spoken_counts: dict[str, int] = {t["id"]: 0 for t in teachers}
        for turn in turns:
            rid = turn.get("roleId")
            if rid in spoken_counts:
                spoken_counts[rid] += 1

        personas_by_id = {p.id: p for p in getattr(adapter, "personas", [])}
        distress = detect_student_distress(message)
        emotion_escalated = False

        # Optional E5 semantic similarity if RoundtableEngine embedder is available.
        sem_scores: dict[str, float] = {}
        engine = getattr(adapter, "engine", None)
        if engine is not None and hasattr(engine, "embedder") and hasattr(engine, "persona_vecs"):
            try:
                msg_vec = engine.embedder.encode([message])[0]
                for idx, persona in enumerate(engine.personas):
                    if persona.id in spoken_counts:
                        sem_scores[persona.id] = float(engine.persona_vecs[idx] @ msg_vec)
            except Exception:
                sem_scores = {}

        candidates = list(teachers)
        if not allow_repeat and len(teachers) > 1 and last_teacher_id:
            non_repeat = [t for t in teachers if t["id"] != last_teacher_id]
            if non_repeat:
                candidates = non_repeat

        msg_lower = message.lower()

        def score(role: dict[str, Any]) -> tuple[float, int]:
            rid = role["id"]
            persona = personas_by_id.get(rid)
            keywords = getattr(persona, "keywords", []) if persona is not None else []
            kw_hits = sum(1 for kw in keywords if kw.lower() in msg_lower)
            unspoken_bonus = 3.0 if spoken_counts.get(rid, 0) == 0 else max(0.0, 1.0 - 0.5 * spoken_counts[rid])
            sem = sem_scores.get(rid, 0.0)
            distress_bonus = 0.0
            if distress and rid == "T10_wellbeing" and rid != last_teacher_id:
                distress_bonus = 6.0
            repeat_penalty = -1.5 if (rid == last_teacher_id and len(teachers) > 1) else 0.0
            total = unspoken_bonus + (1.2 * kw_hits) + (2.0 * sem) + distress_bonus + repeat_penalty
            return total, -teachers.index(role)

        ranked = sorted(candidates, key=score, reverse=True)
        if distress and ranked and ranked[0]["id"] == "T10_wellbeing":
            emotion_escalated = True
        return ranked, emotion_escalated

    @classmethod
    def _evaluate_speaker_gate(
        cls,
        *,
        teachers: list[dict[str, Any]],
        turns: list[dict[str, Any]],
        student_id: str,
        message: str,
        adapter: Any,
        last_teacher_id: str = "",
        wave_index: int = 1,
    ) -> dict[str, Any]:
        """Explicitly judge for EVERY seated teacher: '当前对话用不用我来说话?'

        Uses a single fast native `response_format=json_schema` call when an OpenAI-compatible
        server LLM (e.g. local quantized Qwen4) is wired onto the engine, falling back cleanly
        to deterministic keyword + E5 semantic relevance gating for mock/offline adapters.
        Always preserves:
          - Every seated teacher gets an explicit `{roleId, name, shouldSpeak, priority, reason}`.
          - Distress guardrail (`T10_wellbeing` promoted to priority 1 when anxiety/stress detected).
          - Zero-speaker guardrail (at least 1 highest-relevance teacher speaks per student turn).
        """
        ranked, emotion_escalated = cls._rank_teachers(
            teachers=teachers,
            turns=turns,
            student_id=student_id,
            message=message,
            adapter=adapter,
            last_teacher_id=last_teacher_id,
            allow_repeat=True,
        )
        rank_pos = {role["id"]: idx for idx, role in enumerate(ranked)}
        teacher_by_id = {role["id"]: role for role in teachers}
        personas_by_id = {p.id: p for p in getattr(adapter, "personas", [])}
        distress = detect_student_distress(message)

        decisions_map: dict[str, dict[str, Any]] = {}
        source = "heuristic_gate"

        # 1. Single-call LLM Speaker Gate (when OpenAICompatProvider with JSON schema is active).
        engine = getattr(adapter, "engine", None)
        llm = getattr(engine, "_llm", None) if engine is not None else None
        if llm is None and engine is not None and is_server_mode():
            try:
                llm = engine.llm
            except Exception:
                llm = None
        if isinstance(llm, OpenAICompatProvider) and getattr(llm, "supports_json_schema", False):
            roster_lines: list[str] = []
            for role in teachers:
                rid = role["id"]
                persona = personas_by_id.get(rid)
                kws = "、".join((getattr(persona, "keywords", []) or [])[:6])
                boundary = role.get("knowledgeBoundary") or getattr(persona, "boundary", "")
                roster_lines.append(
                    f"- role_id={rid} | {role['name']} | 专长：{role.get('expertise', '')} | "
                    f"边界：{boundary[:60]} | 关键词：{kws}"
                )
            prior_teacher_turns = [t for t in turns if t.get("roleId") != student_id]
            prior_summary = (
                "；".join(
                    f"{teacher_by_id.get(t['roleId'], {}).get('name', t['roleId'])}：{str(t.get('text', ''))[:42]}"
                    for t in prior_teacher_turns[-3:]
                )
                if prior_teacher_turns
                else "尚未有导师发言"
            )
            system_prompt = (
                "你是多导师圆桌的发言资格评审器。请站在在座每一位导师各自的专长与边界立场，"
                "明确判断针对学生当前这句发言，「当前对话到底用不用这位老师来说话」。\n"
                "判定规则：\n"
                "1. 必须为在座的每一位导师都输出一条决策（role_id 原样返回，不得遗漏）。\n"
                "2. 只有当学生的问题真正涉及该导师的专长、或该导师能补充必要且独特的现实约束时，"
                "才设 should_speak=true，并按紧迫性与相关度给出 priority（1 最优先，依次递增）。\n"
                "3. 若当前对话未涉及某位导师的领域（例如大二学生只问课程项目或就业、未提及读博/跨考/复试/套磁），"
                "必须果断设 should_speak=false，不要硬凑无关发言，并在 reason 中用 15 字内说明为何暂不发言。\n"
                "4. 若学生流露明显焦虑/崩溃/压力大且心态导师在场，心态导师必须 should_speak=true 且 priority=1。\n"
                "5. 至少保证 1 位最相关导师 should_speak=true。严格输出 JSON。"
            )
            user_prompt = (
                f"学生当前发言：\n{message[:500]}\n\n"
                f"此前导师发言摘要：{prior_summary}\n\n"
                f"在座全部导师：\n" + "\n".join(roster_lines)
            )
            try:
                resp = llm.generate(
                    [
                        {"role": "system", "content": system_prompt},
                        {"role": "user", "content": user_prompt},
                    ],
                    max_new_tokens=512,
                    temperature=0.0,
                    top_p=0.9,
                    response_format=SPEAKER_GATE_RESPONSE_FORMAT,
                    reasoning_effort="off",
                    timeout_s=30.0,
                )
                parsed = json.loads((resp.text or "").strip())
                raw_decisions = parsed.get("decisions") if isinstance(parsed, dict) else None
                if isinstance(raw_decisions, list) and raw_decisions:
                    valid_hits = 0
                    for item in raw_decisions:
                        if not isinstance(item, dict):
                            continue
                        rid = str(item.get("role_id") or "").strip()
                        if rid not in teacher_by_id:
                            continue
                        valid_hits += 1
                        should = bool(item.get("should_speak", False))
                        try:
                            prio = int(item.get("priority", 99))
                        except (TypeError, ValueError):
                            prio = 99
                        reason = str(item.get("reason") or "").strip()[:80]
                        if not reason:
                            reason = "与当前学生问题高度相关，需要发言" if should else "当前话题未涉及该领域，暂不发言"
                        decisions_map[rid] = {
                            "roleId": rid,
                            "name": teacher_by_id[rid]["name"],
                            "shouldSpeak": should,
                            "priority": max(1, prio),
                            "reason": reason,
                        }
                    if valid_hits > 0:
                        source = "llm_gate"
                        for role in teachers:
                            rid = role["id"]
                            if rid not in decisions_map:
                                decisions_map[rid] = {
                                    "roleId": rid,
                                    "name": role["name"],
                                    "shouldSpeak": False,
                                    "priority": 90 + rank_pos.get(rid, 0),
                                    "reason": "本轮未列入优先发言名单，暂不发言",
                                }
            except Exception as exc:
                logger.debug("LLM 发言举手评审退回启发式门控：%s", exc)
                decisions_map = {}

        # 2. Deterministic Keyword + E5 Semantic Heuristic Fallback (for unit tests / offline adapters).
        if not decisions_map:
            source = "heuristic_gate"
            msg_lower = message.lower()
            kw_matches: dict[str, list[str]] = {}
            for role in teachers:
                rid = role["id"]
                persona = personas_by_id.get(rid)
                kws = getattr(persona, "keywords", []) if persona is not None else []
                kw_matches[rid] = [kw for kw in kws if kw.lower() in msg_lower]

            sem_scores: dict[str, float] = {}
            embedder_ok = False
            if engine is not None and hasattr(engine, "embedder") and hasattr(engine, "persona_vecs"):
                embedder_ok = bool(getattr(engine.embedder, "ok", False))
                if embedder_ok:
                    try:
                        msg_vec = engine.embedder.encode([message])[0]
                        for idx, persona in enumerate(engine.personas):
                            if persona.id in teacher_by_id:
                                sem_scores[persona.id] = float(engine.persona_vecs[idx] @ msg_vec)
                    except Exception:
                        sem_scores = {}
                        embedder_ok = False

            any_kw = any(bool(v) for v in kw_matches.values())
            max_sem = max(sem_scores.values()) if sem_scores else 0.0
            sem_spread = (max_sem - min(sem_scores.values())) if len(sem_scores) >= 2 else 0.0

            for idx, role in enumerate(ranked):
                rid = role["id"]
                hits = kw_matches.get(rid, [])
                sem = sem_scores.get(rid, 0.0)
                if distress and rid == "T10_wellbeing":
                    should = True
                    reason = "检测到学生焦虑/压力信号，需优先情绪疏导"
                elif any_kw:
                    if hits:
                        should = True
                        reason = f"命中学生关注点（{'、'.join(hits[:3])}），需要发言"
                    elif embedder_ok and sem >= max_sem - 0.03:
                        should = True
                        reason = f"语义高度相关（{sem:.2f}），补充互补视角"
                    else:
                        should = False
                        reason = "当前对话未涉及该导师核心领域，暂不发言"
                elif embedder_ok and len(teachers) >= 3 and sem_spread >= 0.025:
                    if sem >= max_sem - 0.035:
                        should = True
                        reason = f"语义匹配当前诉求（{sem:.2f}），需要发言"
                    else:
                        should = False
                        reason = f"语义相关度较低（{sem:.2f}），暂不发言"
                else:
                    should = True
                    reason = "综合议题相关度评估需要补充该方向视角"
                decisions_map[rid] = {
                    "roleId": rid,
                    "name": role["name"],
                    "shouldSpeak": should,
                    "priority": idx + 1,
                    "reason": reason,
                }

        # 3. Mandatory Guardrails: Distress Promotion & Zero-Speaker Protection.
        if distress and "T10_wellbeing" in decisions_map:
            decisions_map["T10_wellbeing"]["shouldSpeak"] = True
            decisions_map["T10_wellbeing"]["priority"] = 0
            if "情绪" not in decisions_map["T10_wellbeing"]["reason"] and "焦虑" not in decisions_map["T10_wellbeing"]["reason"]:
                decisions_map["T10_wellbeing"]["reason"] = "检测到学生焦虑/压力信号，优先情绪疏导"
            emotion_escalated = True

        ordered = sorted(
            decisions_map.values(),
            key=lambda d: (0 if d["shouldSpeak"] else 1, d["priority"], rank_pos.get(d["roleId"], 99)),
        )
        if not any(d["shouldSpeak"] for d in ordered) and ordered:
            top_id = ranked[0]["id"]
            decisions_map[top_id]["shouldSpeak"] = True
            decisions_map[top_id]["priority"] = 1
            decisions_map[top_id]["reason"] = "兜底保留最相关导师回应学生核心问题"
            ordered = sorted(
                decisions_map.values(),
                key=lambda d: (0 if d["shouldSpeak"] else 1, d["priority"], rank_pos.get(d["roleId"], 99)),
            )

        # Re-normalize sequential priority numbers for readability.
        for idx, item in enumerate(ordered, start=1):
            item["priority"] = idx

        speakers = [d["roleId"] for d in ordered if d["shouldSpeak"]]
        skipped = [d for d in ordered if not d["shouldSpeak"]]
        return {
            "wave": wave_index,
            "source": source,
            "messagePreview": message[:80],
            "speakers": speakers,
            "skippedRoleIds": [d["roleId"] for d in skipped],
            "decisions": ordered,
            "emotionEscalated": emotion_escalated,
        }

    def _evaluate_convergence(
        self,
        *,
        record: Any,
        session: Any,
        adapter: Any,
        recent_replies: list[dict[str, Any]],
        teachers: list[dict[str, Any]],
    ) -> tuple[bool, str]:
        """Determine whether roundtable perspectives have converged early (before `maxTurns`)."""
        max_turns = int(record.config["maxTurns"])
        if len(record.turns) >= max_turns:
            return False, ""

        student_id = record.roles[0]["id"]
        teacher_turns = [t for t in record.turns if t["roleId"] != student_id]
        distinct_spoken = {t["roleId"] for t in teacher_turns}
        min_distinct = min(2, len(teachers))

        # Never terminate before at least 1 student turn + min(2, len(teachers)) distinct teachers.
        if len(distinct_spoken) < min_distinct or len(record.turns) < (1 + min_distinct):
            return False, ""

        board = getattr(session, "board", None) or {}
        disagreement = list(board.get("disagreement") or [])
        open_items = list(board.get("open") or [])
        consensus_items = list(board.get("consensus") or [])

        engine = getattr(adapter, "engine", None)
        # 1. ReConcile native multi-reply metrics when vectors are available.
        if (
            engine is not None
            and hasattr(engine, "_metrics")
            and len(recent_replies) >= 2
            and all("_vec" in r for r in recent_replies)
        ):
            try:
                metric = engine._metrics(session, recent_replies)
                if metric.get("converged"):
                    return True, f"ReConcile 加权一致度 {metric['agreement']:.2f} 达成共识"
                if (
                    float(metric.get("agreement", 0.0)) >= self._converge_threshold
                    and int(metric.get("role_flips", 0)) == 0
                    and not disagreement
                    and not open_items
                ):
                    return True, f"多导师一致度 {metric['agreement']:.2f} ≥ {self._converge_threshold:.2f} 且无未决问题"
            except Exception:
                logger.debug("跳过 ReConcile 收敛计算", exc_info=True)

        # 2. Board + embedding agreement fallback across the last 2 distinct teacher turns.
        if disagreement or open_items:
            return False, ""

        if consensus_items and len(distinct_spoken) >= len(teachers) and len(teacher_turns) >= 2:
            return True, "全部参与导师已形成共识且无分歧与待确认项"

        if engine is not None and hasattr(engine, "embedder") and len(teacher_turns) >= 2:
            try:
                last_two = teacher_turns[-2:]
                vecs = engine.embedder.encode([last_two[0]["text"], last_two[1]["text"]])
                sim = float(vecs[0] @ vecs[1])
                if sim >= self._converge_threshold:
                    return True, f"多导师语义一致度 {sim:.2f} ≥ {self._converge_threshold:.2f} 且无未决项"
            except Exception:
                pass

        return False, ""

    # -----------------------------------------------------------------------
    # Main Orchestrated Roundtable Execution
    # -----------------------------------------------------------------------

    def run_session(
        self,
        *,
        record: Any,
        adapter: Any,
        get_session_cb: Callable[[Any], Any],
        append_turn_cb: Callable[
            [Any, dict[str, Any], str, dict[str, Any], str, list[dict[str, Any]] | None],
            None,
        ],
        evidence_public_cb: Callable[[dict[str, Any]], dict[str, Any]],
        opening_cb: Callable[[dict[str, Any]], str],
        grade_text_cb: Callable[[int], str],
        record_lock: threading.RLock,
        topology_override: str | None = None,
        interrupt_before: Sequence[str] = (),
        interrupt_after: Sequence[str] = (),
        resume_command: Any | None = None,
        dynamic_hitl_gate: Callable[[dict[str, Any]], Any] | None = None,
    ) -> OrchestrationRunResult:
        """Execute a roundtable session through the active pluggable topology graph."""
        t0 = time.perf_counter()
        ao = self._init_runtime_if_available()
        if ao is None or self._facade is None:
            raise RuntimeError("agent_orchestrator is unavailable")

        topology = self.resolve_topology(topology_override)
        checkpointer = self._get_checkpointer(ao)

        student_role = record.roles[0]
        teachers = [role for role in record.roles if role["type"] == "teacher"]
        teacher_by_id = {role["id"]: role for role in teachers}
        max_turns = int(record.config["maxTurns"])

        # Shared mutable execution trackers kept local to this run (safe across threads via `run_lock`).
        run_lock = threading.RLock()
        recent_teacher_replies: list[dict[str, Any]] = []
        parallel_batches: list[dict[str, Any]] = []
        speaker_gate_log: list[dict[str, Any]] = []
        prepared_batches: dict[str, dict[str, Any]] = {}
        emotion_flags = {"escalated": False}
        convergence_info = {"converged": False, "reason": ""}
        wave_state: dict[str, Any] = {
            "student_turn_seq": 0,
            "queue": [],
            "decisions_by_id": {},
            "skipped_labels": [],
            "wave_index": 0,
        }

        def _refresh_wave_gate_if_needed(*, force: bool = False) -> dict[str, Any] | None:
            """Run explicit per-teacher '当前对话用不用我来说话' gate once per student message."""
            with record_lock:
                turns_copy = list(record.turns)
                last_stu_seq = 0
                last_stu_text = record.last_student or record.config["goal"]
                for t in reversed(turns_copy):
                    if t["roleId"] == student_role["id"]:
                        last_stu_seq = int(t["seq"])
                        last_stu_text = str(t["text"])
                        break
                already_spoke_in_wave = {
                    t["roleId"]
                    for t in turns_copy
                    if int(t["seq"]) > last_stu_seq and t["roleId"] != student_role["id"]
                }
                last_teacher = next(
                    (t["roleId"] for t in reversed(turns_copy) if t["roleId"] != student_role["id"]),
                    "",
                )

            if last_stu_seq <= 0:
                return None

            with run_lock:
                if not force and wave_state["student_turn_seq"] == last_stu_seq:
                    return None
                next_wave_idx = wave_state["wave_index"] + 1

            gate = self._evaluate_speaker_gate(
                teachers=teachers,
                turns=turns_copy,
                student_id=student_role["id"],
                message=last_stu_text,
                adapter=adapter,
                last_teacher_id=last_teacher,
                wave_index=next_wave_idx,
            )
            if gate.get("emotionEscalated"):
                emotion_flags["escalated"] = True

            remaining_queue = [
                rid for rid in gate["speakers"] if rid not in already_spoke_in_wave
            ]
            skipped_labels = [
                f"{d['name'].split('·')[0].strip()}（{d['reason'][:18]}）"
                for d in gate["decisions"]
                if not d["shouldSpeak"]
            ]
            with run_lock:
                wave_state["student_turn_seq"] = last_stu_seq
                wave_state["queue"] = list(remaining_queue)
                wave_state["decisions_by_id"] = {d["roleId"]: d for d in gate["decisions"]}
                wave_state["skipped_labels"] = skipped_labels
                wave_state["wave_index"] = next_wave_idx
                speaker_gate_log.append(gate)
            return gate

        def _pop_wave_teacher(allowed_ids: set[str] | None = None) -> tuple[str | None, dict[str, Any] | None]:
            with run_lock:
                queue: list[str] = wave_state["queue"]
                for idx, rid in enumerate(queue):
                    if allowed_ids is None or rid in allowed_ids:
                        queue.pop(idx)
                        return rid, wave_state["decisions_by_id"].get(rid)
                return None, None

        def _remove_from_wave(role_id: str) -> None:
            with run_lock:
                wave_state["queue"] = [rid for rid in wave_state["queue"] if rid != role_id]

        def _wave_queue_len() -> int:
            with run_lock:
                return len(wave_state["queue"])

        def _format_gate_reason(role_id: str, base_reason: str) -> str:
            with run_lock:
                dec = wave_state["decisions_by_id"].get(role_id)
                skipped = list(wave_state["skipped_labels"])
            parts: list[str] = []
            if dec and dec.get("reason"):
                parts.append(f"发言评估通过：{dec['reason']}")
            parts.append(base_reason)
            if skipped:
                parts.append(f"本轮评估暂不发言：{'、'.join(skipped[:3])}")
            return "；".join(parts)

        # ---- Shared Host Turn Helpers --------------------------------------

        def _exec_student_turn(injected_followup: str | None = None) -> dict[str, Any]:
            with record_lock:
                seq = len(record.turns) + 1
                if seq > max_turns:
                    return {"skipped": True}
                # Idempotency guard: if a node re-runs after HITL interrupt or crash recovery and the
                # latest committed turn is already the student turn, never duplicate a consecutive student turn.
                if record.turns and record.turns[-1]["roleId"] == student_role["id"]:
                    return {"active_agent": "student"}
                previous = next(
                    (turn["text"] for turn in reversed(record.turns) if turn["roleId"] != student_role["id"]),
                    "",
                )
                session = get_session_cb(record)
                config_copy = copy.deepcopy(record.config)

            if injected_followup and injected_followup.strip():
                text = injected_followup.strip()
            elif seq == 1:
                text = opening_cb(config_copy)
            else:
                text = adapter.student_followup(session, config_copy, previous)

            with record_lock:
                session = get_session_cb(record)
                adapter.accept_student(session, text)
                record.last_student = text
                decision = {
                    "action": "open" if seq == 1 else "ask",
                    "reason": (
                        f"编排器（{topology}）安排学生先建立真实背景与讨论基准。"
                        if seq == 1
                        else f"编排器（{topology}）结合上轮多导师建议，调度学生追问可执行细节。"
                    ),
                    "evidenceIds": [],
                }
                changes: list[dict[str, Any]] = []
                if seq == 1:
                    changes = [
                        {
                            "roleId": student_role["id"],
                            "field": "专业与年级",
                            "before": None,
                            "after": f"{record.config['major']} · {grade_text_cb(record.config['grade'])}",
                            "basisTurnId": f"turn-{seq}",
                            "evidenceIds": [],
                            "confidence": 1.0,
                        }
                    ]
                append_turn_cb(
                    record,
                    student_role,
                    text,
                    decision,
                    "明确诉求" if seq == 1 else "学生追问",
                    changes,
                )
            return {
                "messages": [{"role": "student", "role_id": student_role["id"], "text": text}],
                "active_agent": "student",
            }

        def _exec_teacher_turn(
            teacher_id: str,
            *,
            reason_prefix: str,
            action: str = "supplement",
        ) -> dict[str, Any]:
            role = teacher_by_id[teacher_id]
            with record_lock:
                if len(record.turns) >= max_turns:
                    return {"active_agent": teacher_id}
                session = get_session_cb(record)
                last_student = record.last_student or record.config["goal"]
                speaker_idx = len(record.turns) % 2

            reply, used = adapter.speak(session, teacher_id, last_student, speaker_idx=speaker_idx)

            evidence_ids: list[str] = []
            with record_lock:
                for item in used:
                    public = evidence_public_cb(item)
                    record.evidence[public["id"]] = public
                    evidence_ids.append(public["id"])
                decision = {
                    "action": action if action in {"open", "ask", "supplement", "switch_topic"} else "supplement",
                    "reason": reason_prefix,
                    "evidenceIds": evidence_ids,
                }
                append_turn_cb(record, role, reply["text"], decision, role["expertise"], None)

            with run_lock:
                recent_teacher_replies.append(reply)

            return {
                "messages": [{"role": "teacher", "role_id": teacher_id, "text": reply["text"]}],
                "active_agent": teacher_id,
            }

        def _check_converged() -> tuple[bool, str]:
            with record_lock:
                session = get_session_cb(record)
                with run_lock:
                    replies_snapshot = list(recent_teacher_replies[-len(teachers):])
                conv, reason = self._evaluate_convergence(
                    record=record,
                    session=session,
                    adapter=adapter,
                    recent_replies=replies_snapshot,
                    teachers=teachers,
                )
            if conv:
                with run_lock:
                    convergence_info["converged"] = True
                    convergence_info["reason"] = reason
            return conv, reason

        def _maybe_apply_hitl(state: dict[str, Any], phase_label: str) -> dict[str, Any]:
            """Optional dynamic HITL interrupt gate invoked before teacher delegation."""
            if dynamic_hitl_gate is None:
                return {}
            prompt_payload = dynamic_hitl_gate(
                {
                    "session_id": record.id,
                    "topology": topology,
                    "phase": phase_label,
                    "turns_so_far": len(record.turns),
                    "last_student": record.last_student,
                    "state": state,
                }
            )
            if prompt_payload is None:
                return {}
            human_input = ao.interrupt(prompt_payload)
            if isinstance(human_input, dict):
                followup = str(human_input.get("followup") or "").strip()
                if followup:
                    with record_lock:
                        record.last_student = followup
                return human_input
            return {"resume": human_input}

        # ---- Build Topology-Specific Pregel Graph via PluginRegistry -------

        plugin = self._facade.registry.get(topology)
        graph: Any

        if topology == "supervisor":
            def supervisor_router(state: dict[str, Any], _agent_names: list[str]) -> Any:
                with record_lock:
                    n_turns = len(record.turns)
                    last_student = record.last_student or record.config["goal"]
                    turns_copy = list(record.turns)
                if n_turns >= max_turns:
                    return ao.Command(
                        update={"end_reason": "turn_limit"},
                        goto=ao.END,
                        rationale=f"达到预设话轮上限 {max_turns}",
                    )
                if n_turns == 0:
                    return ao.Command(
                        goto="student",
                        rationale="首轮建立学生档案并评估在座导师是否需要发言",
                    )

                # Ensure every seated teacher has been explicitly evaluated on the latest student turn.
                _refresh_wave_gate_if_needed()

                remaining = max_turns - n_turns
                has_queued_teachers = _wave_queue_len() > 0

                # Check early convergence ONLY after the current wave of raised-hand teachers completes.
                if not has_queued_teachers:
                    conv, conv_reason = _check_converged()
                    if conv:
                        return ao.Command(
                            update={"converged": True, "end_reason": "topics_resolved"},
                            goto=ao.END,
                            rationale=conv_reason,
                        )
                    # All teachers who needed to speak for this student turn have spoken.
                    # If >=2 turns remain, hand back to student for a follow-up (which re-runs the gate);
                    # if only 1 turn remains, pick a closing teacher rather than ending on a student question.
                    last_role_id = turns_copy[-1]["roleId"] if turns_copy else ""
                    if remaining >= 2 and last_role_id != student_role["id"]:
                        return ao.Command(
                            goto="student",
                            rationale="本波次相关导师已全部发言完毕，安排学生基于多方观点追问",
                        )

                hitl_override = _maybe_apply_hitl(state, "before_teacher")
                preferred = str(hitl_override.get("preferred_role_id") or "").strip()
                if preferred in teacher_by_id:
                    _remove_from_wave(preferred)
                    return ao.Command(
                        goto=preferred,
                        rationale=f"人工介入指定由 {teacher_by_id[preferred]['name']} 发言",
                    )

                chosen_id, gate_dec = _pop_wave_teacher()
                if chosen_id is not None:
                    chosen = teacher_by_id[chosen_id]
                    with run_lock:
                        skipped_cnt = len(wave_state["skipped_labels"])
                    if emotion_flags["escalated"] and chosen_id == "T10_wellbeing":
                        rationale = f"检测到学生焦虑/压力信号，举手评估优先调度 {chosen['name']} 情绪疏导"
                    else:
                        why = gate_dec["reason"] if gate_dec else "与当前话题相关"
                        rationale = (
                            f"举手评估（{len(teachers) - skipped_cnt}/{len(teachers)} 位需发言）："
                            f"调度 {chosen['name']}（{why}）"
                        )
                    return ao.Command(goto=chosen["id"], rationale=rationale)

                # Fallback for closing turn when remaining == 1 after wave completion.
                with record_lock:
                    last_student = record.last_student or record.config["goal"]
                    turns_copy = list(record.turns)
                last_teacher = next(
                    (t["roleId"] for t in reversed(turns_copy) if t["roleId"] != student_role["id"]),
                    "",
                )
                ranked, escalated = self._rank_teachers(
                    teachers=teachers,
                    turns=turns_copy,
                    student_id=student_role["id"],
                    message=last_student,
                    adapter=adapter,
                    last_teacher_id=last_teacher,
                    allow_repeat=False,
                )
                if escalated:
                    emotion_flags["escalated"] = True
                chosen = ranked[0]
                return ao.Command(
                    goto=chosen["id"],
                    rationale=f"末轮收束：调度 {chosen['name']} 给出最终补充建议",
                )

            agents_map: dict[str, Callable[[dict[str, Any]], Any]] = {
                "student": lambda _state: _exec_student_turn(),
            }
            for t_role in teachers:
                tid = t_role["id"]
                tname = t_role["name"]

                def _make_sup_teacher(role_id: str, role_name: str) -> Callable[[dict[str, Any]], Any]:
                    def _node(_state: dict[str, Any]) -> dict[str, Any]:
                        act = "switch_topic" if (emotion_flags["escalated"] and role_id == "T10_wellbeing") else "supplement"
                        reason_text = _format_gate_reason(
                            role_id,
                            f"Pregel Supervisor 调度{role_name}发言，Supervisor 已校验角色边界与发言归属。",
                        )
                        return _exec_teacher_turn(
                            role_id,
                            reason_prefix=reason_text,
                            action=act,
                        )
                    return _node

                agents_map[tid] = _make_sup_teacher(tid, tname)

            graph = plugin.build(
                supervisor_fn=supervisor_router,
                agents=agents_map,
                max_rounds=max_turns + 4,
                checkpointer=checkpointer,
                interrupt_before=interrupt_before,
                interrupt_after=interrupt_after,
            )

        elif topology == "selector":
            def termination_predicate(_state: dict[str, Any]) -> bool:
                if _wave_queue_len() > 0:
                    return False
                conv, _ = _check_converged()
                return conv

            def selector_fn(state: dict[str, Any], candidates: list[str]) -> Any:
                with record_lock:
                    n_turns = len(record.turns)
                    last_student = record.last_student or record.config["goal"]
                    turns_copy = list(record.turns)
                if n_turns >= max_turns:
                    return ao.Command(update={"end_reason": "turn_limit"}, goto=ao.END)
                if n_turns == 0 and "student" in candidates:
                    return ("student", "首轮由学生建立诉求并触发在座导师举手评估")

                _refresh_wave_gate_if_needed()

                remaining = max_turns - n_turns
                if _wave_queue_len() == 0:
                    if remaining >= 2 and "student" in candidates:
                        return ("student", "本波次相关导师已完成发言，轮转学生追问")

                hitl_override = _maybe_apply_hitl(state, "before_teacher")
                preferred = str(hitl_override.get("preferred_role_id") or "").strip()
                if preferred in candidates and preferred in teacher_by_id:
                    _remove_from_wave(preferred)
                    return (preferred, f"人工介入指定 {teacher_by_id[preferred]['name']}")

                allowed_teacher_ids = {cid for cid in candidates if cid in teacher_by_id}
                chosen_id, gate_dec = _pop_wave_teacher(allowed_ids=allowed_teacher_ids or None)
                if chosen_id is not None:
                    chosen = teacher_by_id[chosen_id]
                    why = gate_dec["reason"] if gate_dec else "与当前话题相关"
                    return (
                        chosen["id"],
                        f"Selector 举手评估选中 {chosen['name']}（{why}）",
                    )

                with record_lock:
                    last_student = record.last_student or record.config["goal"]
                    turns_copy = list(record.turns)
                teacher_cands = [teacher_by_id[cid] for cid in candidates if cid in teacher_by_id]
                if not teacher_cands:
                    teacher_cands = list(teachers)
                last_teacher = next(
                    (t["roleId"] for t in reversed(turns_copy) if t["roleId"] != student_role["id"]),
                    "",
                )
                ranked, escalated = self._rank_teachers(
                    teachers=teacher_cands,
                    turns=turns_copy,
                    student_id=student_role["id"],
                    message=last_student,
                    adapter=adapter,
                    last_teacher_id=last_teacher,
                    allow_repeat=False,
                )
                if escalated:
                    emotion_flags["escalated"] = True
                chosen = ranked[0]
                return (
                    chosen["id"],
                    f"SelectorGroupChat 末轮补充（防连麦）选中 {chosen['name']}",
                )

            agents_map = {"student": lambda _state: _exec_student_turn()}
            for t_role in teachers:
                tid = t_role["id"]
                tname = t_role["name"]

                def _make_sel_teacher(role_id: str, role_name: str) -> Callable[[dict[str, Any]], Any]:
                    def _node(_state: dict[str, Any]) -> dict[str, Any]:
                        reason_text = _format_gate_reason(
                            role_id,
                            f"SelectorGroupChat 编排器按防连麦与发言必要性评估调度{role_name}；"
                            "Supervisor 已校验角色边界与发言归属。",
                        )
                        return _exec_teacher_turn(
                            role_id,
                            reason_prefix=reason_text,
                        )
                    return _node

                agents_map[tid] = _make_sel_teacher(tid, tname)

            graph = plugin.build(
                selector_fn=selector_fn,
                agents=agents_map,
                termination_fn=termination_predicate,
                max_rounds=max_turns + 4,
                allow_consecutive_repeat=False,
                checkpointer=checkpointer,
                interrupt_before=interrupt_before,
                interrupt_after=interrupt_after,
            )

        elif topology == "parallel_fanout":
            def planner_fn(state: dict[str, Any]) -> Any:
                with record_lock:
                    n_turns = len(record.turns)
                    last_role_id = record.turns[-1]["roleId"] if record.turns else None
                if n_turns >= max_turns:
                    return ao.Command(update={"end_reason": "turn_limit"}, goto=ao.END)

                # Turn 1 opening OR inter-wave student followup when >=2 turns remain (idempotent on HITL/crash replay).
                if n_turns == 0:
                    _exec_student_turn()
                elif (
                    (max_turns - n_turns) >= 2
                    and int(state.get("round", 0)) >= 1
                    and last_role_id != student_role["id"]
                ):
                    _exec_student_turn()

                _refresh_wave_gate_if_needed()
                hitl_override = _maybe_apply_hitl(state, "before_parallel_fanout")

                with record_lock:
                    n_turns = len(record.turns)
                    remaining = max_turns - n_turns
                    if remaining <= 0:
                        return ao.Command(update={"end_reason": "turn_limit"}, goto=ao.END)
                    last_student = record.last_student or record.config["goal"]
                    turns_copy = list(record.turns)
                    session = get_session_cb(record)

                with run_lock:
                    gate_queue = list(wave_state["queue"])
                if gate_queue:
                    ranked = [teacher_by_id[rid] for rid in gate_queue if rid in teacher_by_id]
                else:
                    ranked, escalated = self._rank_teachers(
                        teachers=teachers,
                        turns=turns_copy,
                        student_id=student_role["id"],
                        message=last_student,
                        adapter=adapter,
                        allow_repeat=True,
                    )
                    if escalated:
                        emotion_flags["escalated"] = True

                preferred = str(hitl_override.get("preferred_role_id") or "").strip()
                if preferred in teacher_by_id:
                    ranked = [teacher_by_id[preferred], *[t for t in ranked if t["id"] != preferred]]

                # Fan out all teachers who raised their hand (up to 5 & remaining turn budget).
                fanout_k = max(1, min(len(ranked), remaining, 5))
                chosen = ranked[:fanout_k]
                with run_lock:
                    chosen_ids = {r["id"] for r in chosen}
                    wave_state["queue"] = [rid for rid in wave_state["queue"] if rid not in chosen_ids]

                # Pre-allocate disjoint RAG evidence & frozen prior snapshot (ChatEval Simultaneous-Talk).
                # Keep non-JSON numpy arrays outside Send payloads so SQLite checkpoints stay 100% JSON-safe.
                batch_id = f"batch-{int(state.get('round', 0)) + 1}-{len(turns_copy)}"
                use_isolated = False
                if hasattr(adapter, "prepare_parallel_context"):
                    with record_lock:
                        prepared_ctx = adapter.prepare_parallel_context(
                            session, last_student, [r["id"] for r in chosen]
                        )
                    with run_lock:
                        prepared_batches[batch_id] = prepared_ctx
                    use_isolated = True

                sends = []
                for slot_idx, role in enumerate(chosen):
                    sends.append(
                        ao.Send(
                            "worker",
                            {
                                "slot_idx": slot_idx,
                                "role_id": role["id"],
                                "message": last_student,
                                "use_isolated": use_isolated,
                                "batch_id": batch_id,
                            },
                        )
                    )
                return sends

            def worker_fn(payload: dict[str, Any]) -> dict[str, Any]:
                w_t0 = time.perf_counter()
                role_id = payload["role_id"]
                slot_idx = int(payload["slot_idx"])
                message = str(payload["message"])
                batch_id = str(payload.get("batch_id") or "")

                with record_lock:
                    session = get_session_cb(record)

                if payload.get("use_isolated") and hasattr(adapter, "speak_isolated"):
                    with run_lock:
                        prepared_ctx = prepared_batches.get(batch_id)
                    if prepared_ctx is None and hasattr(adapter, "prepare_parallel_context"):
                        with record_lock:
                            prepared_ctx = adapter.prepare_parallel_context(session, message, [role_id])
                    reply, used = adapter.speak_isolated(
                        session,
                        role_id,
                        message,
                        prepared=prepared_ctx,
                        speaker_idx=slot_idx,
                    )
                else:
                    # Fallback for custom/fake adapters without `speak_isolated`.
                    reply, used = adapter.speak(session, role_id, message, speaker_idx=slot_idx)

                # Strip non-serializable numpy vectors before checkpointing; keep vector in local cache.
                vec = reply.get("_vec")
                serializable_reply = {k: v for k, v in reply.items() if k != "_vec"}
                if vec is not None:
                    with run_lock:
                        recent_teacher_replies.append(reply)

                return {
                    "parallel_outputs": [
                        {
                            "slot_idx": slot_idx,
                            "role_id": role_id,
                            "reply": serializable_reply,
                            "used_evidence": used,
                            "elapsed_ms": round((time.perf_counter() - w_t0) * 1000.0, 2),
                            "message": message,
                            "isolated": bool(payload.get("use_isolated")),
                        }
                    ]
                }

            def aggregator_fn(state: dict[str, Any]) -> Any:
                outputs = sorted(
                    list(state.get("parallel_outputs") or []),
                    key=lambda item: int(item.get("slot_idx", 0)),
                )
                if not outputs:
                    return ao.Command(update={"end_reason": "turn_limit"}, goto=ao.END)

                message = str(outputs[0].get("message") or record.last_student or record.config["goal"])

                # Re-attach any cached `_vec` entries for ReConcile consensus metrics.
                with run_lock:
                    vec_by_id = {
                        r.get("persona_id"): r
                        for r in recent_teacher_replies[-len(outputs):]
                        if isinstance(r, dict) and "_vec" in r
                    }
                batch_replies_full = [
                    vec_by_id.get(item["role_id"], item["reply"]) for item in outputs
                ]

                metric: dict[str, Any] = {}
                if outputs[0].get("isolated") and hasattr(adapter, "commit_parallel_replies"):
                    with record_lock:
                        session = get_session_cb(record)
                        metric = adapter.commit_parallel_replies(session, message, batch_replies_full) or {}
                else:
                    with run_lock:
                        for item in outputs:
                            if item["role_id"] not in vec_by_id:
                                recent_teacher_replies.append(item["reply"])

                # Deterministically commit each teacher turn in slot order within maxTurns budget.
                committed_roles: list[str] = []
                with record_lock:
                    for item in outputs:
                        if len(record.turns) >= max_turns:
                            break
                        role = teacher_by_id[item["role_id"]]
                        evidence_ids: list[str] = []
                        for ev in item.get("used_evidence") or []:
                            public = evidence_public_cb(ev)
                            record.evidence[public["id"]] = public
                            evidence_ids.append(public["id"])
                        agree_tag = (
                            f"（ReConcile 一致度 {metric['agreement']:.2f}）"
                            if "agreement" in metric
                            else ""
                        )
                        decision = {
                            "action": "supplement",
                            "reason": _format_gate_reason(
                                role["id"],
                                f"Pregel 并行扇出（Send Simultaneous-Talk）独立生成{role['name']}观点，"
                                f"经共识汇聚屏障校验{agree_tag}。",
                            ),
                            "evidenceIds": evidence_ids,
                        }
                        append_turn_cb(
                            record,
                            role,
                            item["reply"]["text"],
                            decision,
                            role["expertise"],
                            None,
                        )
                        committed_roles.append(role["id"])
                    remaining_after = max_turns - len(record.turns)

                parallel_batches.append(
                    {
                        "round": int(state.get("round", 1)),
                        "roles": committed_roles,
                        "workerLatenciesMs": [item["elapsed_ms"] for item in outputs],
                        "agreement": metric.get("agreement"),
                        "distinctness": metric.get("distinctness"),
                    }
                )

                if remaining_after <= 0:
                    return ao.Command(
                        update={
                            "converged": False,
                            "end_reason": "turn_limit",
                            "consensus": {"roles": committed_roles, "metrics": metric},
                        },
                        goto=ao.END,
                        rationale=f"达到预设话轮上限 {max_turns}",
                    )

                conv, conv_reason = _check_converged()
                if conv:
                    return ao.Command(
                        update={
                            "converged": True,
                            "end_reason": "topics_resolved",
                            "consensus": {"roles": committed_roles, "metrics": metric, "reason": conv_reason},
                        },
                        goto=ao.END,
                        rationale=conv_reason,
                    )

                return ao.Command(
                    update={
                        "converged": False,
                        "consensus": {"roles": committed_roles, "metrics": metric},
                    },
                    goto="planner",
                    rationale="继续下一轮学生追问与并行讨论",
                )

            graph = plugin.build(
                planner_fn=planner_fn,
                worker_fn=worker_fn,
                aggregator_fn=aggregator_fn,
                max_rounds=max(2, max_turns),
                max_concurrency=max(2, min(5, len(teachers))),
                checkpointer=checkpointer,
                interrupt_before=interrupt_before,
                interrupt_after=interrupt_after,
            )

        elif topology == "swarm":
            def student_peer(state: dict[str, Any]) -> Any:
                with record_lock:
                    if len(record.turns) >= max_turns:
                        return ao.Command(update={"end_reason": "turn_limit"}, goto=ao.END)
                out = _exec_student_turn()
                with record_lock:
                    if len(record.turns) >= max_turns:
                        return ao.Command(update={**out, "end_reason": "turn_limit"}, goto=ao.END)
                    last_student = record.last_student or record.config["goal"]
                    turns_copy = list(record.turns)

                _refresh_wave_gate_if_needed()
                hitl_override = _maybe_apply_hitl(state, "before_swarm_handoff")
                preferred = str(hitl_override.get("preferred_role_id") or "").strip()
                if preferred in teacher_by_id:
                    _remove_from_wave(preferred)
                    return ao.Command(
                        update=out,
                        goto=preferred,
                        rationale=f"人工介入交接给 {teacher_by_id[preferred]['name']}",
                    )

                target_id, gate_dec = _pop_wave_teacher()
                if target_id is not None:
                    target = teacher_by_id[target_id]
                    why = gate_dec["reason"] if gate_dec else "与当前问题高度相关"
                    return ao.Command(
                        update=out,
                        goto=target["id"],
                        rationale=f"Swarm 举手评估交接给 {target['name']}（{why}）",
                    )

                ranked, escalated = self._rank_teachers(
                    teachers=teachers,
                    turns=turns_copy,
                    student_id=student_role["id"],
                    message=last_student,
                    adapter=adapter,
                    allow_repeat=True,
                )
                if escalated:
                    emotion_flags["escalated"] = True
                target = ranked[0]
                return ao.Command(
                    update=out,
                    goto=target["id"],
                    rationale=f"Swarm 学生节点直接交接给最匹配导师 {target['name']}",
                )

            agents_map = {"student": student_peer}
            for t_role in teachers:
                tid = t_role["id"]
                tname = t_role["name"]

                def _make_swarm_teacher(role_id: str, role_name: str) -> Callable[[dict[str, Any]], Any]:
                    def _peer(_state: dict[str, Any]) -> Any:
                        with record_lock:
                            if len(record.turns) >= max_turns:
                                return ao.Command(update={"end_reason": "turn_limit"}, goto=ao.END)
                        _refresh_wave_gate_if_needed()
                        _remove_from_wave(role_id)
                        out = _exec_teacher_turn(
                            role_id,
                            reason_prefix=_format_gate_reason(
                                role_id,
                                f"Swarm 去中心化交接路由至{role_name}进行互补视角分析；"
                                "Supervisor 已校验角色边界与发言归属。",
                            ),
                            action="switch_topic" if len(record.turns) >= 2 else "supplement",
                        )
                        with record_lock:
                            n_turns = len(record.turns)
                            remaining = max_turns - n_turns
                            turns_copy = list(record.turns)
                            last_student = record.last_student or record.config["goal"]
                        if remaining <= 0:
                            return ao.Command(update={**out, "end_reason": "turn_limit"}, goto=ao.END)

                        # Hand off strictly to remaining teachers who voted should_speak=True in this wave.
                        next_id, next_dec = _pop_wave_teacher(allowed_ids={t["id"] for t in teachers if t["id"] != role_id})
                        if next_id is not None:
                            nxt = teacher_by_id[next_id]
                            why = next_dec["reason"] if next_dec else "互补视角"
                            return ao.Command(
                                update=out,
                                goto=nxt["id"],
                                rationale=f"{role_name} 交接给本轮举手导师 {nxt['name']}（{why}）",
                            )

                        conv, conv_reason = _check_converged()
                        if conv:
                            return ao.Command(
                                update={**out, "converged": True, "end_reason": "topics_resolved"},
                                goto=ao.END,
                                rationale=conv_reason,
                            )

                        if remaining >= 2:
                            return ao.Command(
                                update=out,
                                goto="student",
                                rationale=f"本波次相关导师已发言完毕，{role_name} 交回学生追问",
                            )

                        ranked_all, _ = self._rank_teachers(
                            teachers=teachers,
                            turns=turns_copy,
                            student_id=student_role["id"],
                            message=last_student,
                            adapter=adapter,
                            last_teacher_id=role_id,
                            allow_repeat=False,
                        )
                        return ao.Command(
                            update=out,
                            goto=ranked_all[0]["id"],
                            rationale=f"{role_name} 交接最终补充给 {ranked_all[0]['name']}",
                        )

                    return _peer

                agents_map[tid] = _make_swarm_teacher(tid, tname)

            graph = plugin.build(
                agents=agents_map,
                entry_agent="student",
                max_handoffs=max_turns + 4,
                checkpointer=checkpointer,
                interrupt_before=interrupt_before,
                interrupt_after=interrupt_after,
            )
        else:
            raise ValueError(f"不支持的编排拓扑：{topology}")

        # ---- Invoke or Resume Graph via SQLite WAL Checkpointer ------------

        existing_ckpt = checkpointer.get_latest(record.id)
        if resume_command is not None:
            invoke_input: Any = (
                resume_command
                if isinstance(resume_command, ao.Command)
                else ao.Command(resume=resume_command)
            )
        elif existing_ckpt is not None and (existing_ckpt.next_tasks or existing_ckpt.pending_interrupts):
            # Resume directly from the last committed superstep without duplicating confirmed turns!
            invoke_input = None
        else:
            invoke_input = {
                "context": {
                    "session_id": record.id,
                    "topology": topology,
                    "goal": record.config["goal"],
                    "max_turns": max_turns,
                }
            }

        session_budget = ao.BudgetPolicy(
            max_steps=max(24, max_turns * 4 + 8),
            max_wall_time_s=float(
                os.environ.get("ZHIWU_ORCHESTRATOR_MAX_WALL_S", "").strip()
                or max(240.0, max_turns * 45.0)
            ),
        )
        exec_result = graph.invoke(invoke_input, thread_id=record.id, budget=session_budget)
        elapsed_ms = (time.perf_counter() - t0) * 1000.0

        state = exec_result.values
        if exec_result.status == "interrupted":
            interrupts_out = [
                {
                    "interruptId": intr.interrupt_id,
                    "node": intr.node,
                    "when": intr.when,
                    "value": intr.value,
                }
                for intr in exec_result.interrupts
            ]
            run_res = OrchestrationRunResult(
                topology=topology,
                end_reason=None,
                converged=False,
                interrupted=True,
                interrupts=interrupts_out,
                checkpoint_id=exec_result.checkpoint_id,
                steps=exec_result.steps_executed,
                routing_log=list(state.get("routing_log") or []),
                parallel_batches=parallel_batches,
                speaker_gate_log=speaker_gate_log,
                emotion_escalated=emotion_flags["escalated"],
                elapsed_ms=elapsed_ms,
            )
        else:
            converged = bool(state.get("converged") or convergence_info["converged"])
            # Strictly map to Zod-valid `endReason` ('turn_limit' | 'topics_resolved')!
            with record_lock:
                turns_count = len(record.turns)
            if converged and turns_count < max_turns:
                end_reason = "topics_resolved"
            elif state.get("end_reason") == "topics_resolved" and turns_count < max_turns:
                end_reason = "topics_resolved"
                converged = True
            else:
                end_reason = "turn_limit"
                converged = False

            run_res = OrchestrationRunResult(
                topology=topology,
                end_reason=end_reason,
                converged=converged,
                convergence_reason=convergence_info["reason"],
                interrupted=False,
                checkpoint_id=exec_result.checkpoint_id,
                steps=exec_result.steps_executed,
                routing_log=list(state.get("routing_log") or []),
                parallel_batches=parallel_batches,
                speaker_gate_log=speaker_gate_log,
                emotion_escalated=emotion_flags["escalated"],
                elapsed_ms=elapsed_ms,
            )

        with self._lock:
            self._traces[record.id] = run_res.public_trace()
        return run_res
