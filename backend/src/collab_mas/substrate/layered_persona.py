"""分层人格表征与记忆单元（创新点②：分层表征与记忆校验）。

固定/稳定层沿用导师与学生画像配置，动态层由每轮证据增量更新；
记忆单元统一承载来源、强度与替代关系，供短期会话层与长期分身层共用。
"""
from __future__ import annotations

import time
from typing import Any, Dict, List, Literal, Optional
from uuid import uuid4

from pydantic import BaseModel, ConfigDict, Field

# 证据强度：官方事实 > 用户确认 > 长期记忆 > 模型推断
SourceType = Literal["official_fact", "user_confirmed", "long_term_memory", "model_inference"]
SOURCE_STRENGTH: Dict[str, float] = {
    "official_fact": 1.0,
    "user_confirmed": 0.8,
    "long_term_memory": 0.6,
    "model_inference": 0.4,
}


def strength_of(source: str) -> float:
    """把证据来源映射为可比较的强度，未知来源按模型推断处理。"""
    return SOURCE_STRENGTH.get(source, SOURCE_STRENGTH["model_inference"])


class StateEvidence(BaseModel):
    """一次状态变更的证据链：轮次、原话、置信度与理由。"""

    model_config = ConfigDict(extra="forbid")
    round: int = 0
    utterance_id: str = ""
    source_text: str = ""
    confidence: float = Field(default=0.4, ge=0.0, le=1.0)
    reason: str = ""

    @classmethod
    def from_utterance(cls, utterance_id: str, text: str, *, round_no: int = 0,
                       source: SourceType = "user_confirmed", reason: str = "") -> "StateEvidence":
        return cls(round=round_no, utterance_id=utterance_id or "", source_text=(text or "")[:200],
                   confidence=strength_of(source), reason=reason)


class MemoryUnit(BaseModel):
    """可追溯的记忆单元：短期会话层与长期学生分身共用同一结构。"""

    model_config = ConfigDict(extra="forbid")
    id: str = Field(default_factory=lambda: "MEM_" + uuid4().hex[:12])
    scope: Literal["session", "student", "mentor"] = "session"
    role_id: Optional[str] = None
    kind: str = "turn"  # topic / pending / speech / quiz / turn / interrupt / profile
    text: str = Field(min_length=1, max_length=400)
    source: SourceType = "model_inference"
    turn: int = 0
    confidence: float = Field(default=0.4, ge=0.0, le=1.0)
    salience: float = Field(default=0.5, ge=0.0, le=1.0)
    created_at: float = Field(default_factory=time.time)
    last_used_at: Optional[float] = None
    supersedes: List[str] = Field(default_factory=list)

    def mark_used(self, now: Optional[float] = None) -> "MemoryUnit":
        self.last_used_at = time.time() if now is None else now
        return self


class StudentDynamicState(BaseModel):
    """学生动态层：当前议题、待确认信息与最近要点，随会话演进。"""

    model_config = ConfigDict(extra="forbid")
    focus_topic: str = ""
    current_goal: str = ""
    pending_slots: List[str] = Field(default_factory=list)
    key_points: List[str] = Field(default_factory=list)


class TeacherDynamicState(BaseModel):
    """导师动态层：情绪、最近议题与上轮立场，不改变固定层职责。"""

    model_config = ConfigDict(extra="forbid")
    role_id: str
    emotion: float = Field(default=5.0, ge=0.0, le=10.0)
    last_topic: str = ""
    last_stance: str = ""


class LayeredPersona(BaseModel):
    """双层画像：stable 来自配置/长期档案，dynamic 由本轮证据更新。"""

    model_config = ConfigDict(extra="forbid")
    owner_id: str
    kind: Literal["student", "teacher"]
    stable: Dict[str, Any] = Field(default_factory=dict)
    dynamic: Dict[str, Any] = Field(default_factory=dict)
    evidence: List[StateEvidence] = Field(default_factory=list)
    version: int = 0
    updated_at: float = Field(default_factory=time.time)

    def apply_evidence(self, evidence: StateEvidence, updates: Dict[str, Any]) -> "LayeredPersona":
        """动态层随证据增量更新并记录证据链，冲突裁决交给一致性校验。"""
        self.dynamic.update({key: value for key, value in updates.items() if value not in (None, "")})
        self.evidence = [*self.evidence, evidence][-10:]
        self.version += 1
        self.updated_at = time.time()
        return self


def student_persona(user_id: str, stable: Dict[str, Any], *, focus_topic: str = "",
                    current_goal: str = "", pending_slots: Optional[List[str]] = None,
                    key_points: Optional[List[str]] = None, evidence: Optional[List[StateEvidence]] = None,
                    version: int = 0) -> LayeredPersona:
    dynamic = StudentDynamicState(focus_topic=focus_topic, current_goal=current_goal,
                                  pending_slots=list(pending_slots or []),
                                  key_points=list(key_points or []))
    return LayeredPersona(owner_id=user_id, kind="student", stable=dict(stable),
                          dynamic=dynamic.model_dump(), evidence=list(evidence or []), version=version)


def teacher_persona(role_id: str, stable: Dict[str, Any], *, emotion: float = 5.0,
                    last_topic: str = "", last_stance: str = "",
                    evidence: Optional[List[StateEvidence]] = None, version: int = 0) -> LayeredPersona:
    dynamic = TeacherDynamicState(role_id=role_id, emotion=emotion,
                                  last_topic=last_topic, last_stance=last_stance)
    return LayeredPersona(owner_id=role_id, kind="teacher", stable=dict(stable),
                          dynamic=dynamic.model_dump(), evidence=list(evidence or []), version=version)
