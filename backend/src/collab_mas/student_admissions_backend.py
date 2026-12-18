"""Evidence-first backend for student-to-faculty admissions retrieval."""
from __future__ import annotations

import re
from dataclasses import dataclass
from pathlib import Path
from threading import Lock
from typing import Any, Callable

import numpy as np

from .retrieval.student_faculty_store import RetrievalHit, StudentFacultyStore

ADMISSIONS_RE = re.compile(r"graduate|grad school|phd|master|admission|application|undergrad|本科|大学生|硕士|博士|读研|考研|保研|推免|申请|升学|导师|研究生|夏令营|科研|推荐信|套磁|复试|调剂|论文|GRE|GPA|托福|雅思", re.I)


@dataclass
class BackendSession:
    session_id: str
    goal: str = ""
    last_query: str = ""
    turns: int = 0


class StudentAdmissionsBackend:
    """Session-aware retrieval facade with evidence and profile provenance."""

    def __init__(self, data_dir: str | Path, *, embed_query: Callable[[str], np.ndarray], generator=None):
        self.store = StudentFacultyStore(data_dir)
        self.embed_query = embed_query
        self.generator = generator
        self._sessions: dict[str, BackendSession] = {}
        self._lock = Lock()

    def session(self, session_id: str = "default", goal: str = "") -> BackendSession:
        if not session_id.strip():
            raise ValueError("session_id cannot be empty")
        with self._lock:
            state = self._sessions.setdefault(session_id, BackendSession(session_id, goal.strip()))
            if goal.strip():
                state.goal = goal.strip()
            return state

    def query(self, message: str, *, session_id: str = "default", goal: str = "", teacher: str | None = None, top_k: int = 5) -> dict[str, Any]:
        text = str(message or "").strip()
        if len(text) > 1200:
            raise ValueError("message exceeds 1200 characters")
        state = self.session(session_id, goal)
        if not text:
            return self._clarification(state, "请说明你目前的在读阶段和想解决的升学问题。")
        if not ADMISSIONS_RE.search(text) and not state.goal:
            return self._clarification(state, "当前数据集只覆盖大学生升学去向。请补充你想申请的硕士、博士或其他升学方向。")
        anchor = text if len(re.sub(r"\W+", "", text)) >= 18 or not state.last_query else f"{state.goal}。前一问：{state.last_query}。本轮追问：{text}"
        vector = np.asarray(self.embed_query(anchor), dtype="float32")
        hits = self.store.search(vector, top_k=top_k, teacher=teacher)
        state.last_query, state.turns = text, state.turns + 1
        result = {"status": "retrieved" if hits else "no_match", "session_id": state.session_id, "goal": state.goal,
                  "turn": state.turns, "query": text, "effective_query": anchor,
                  "student_profile_candidates": self._profiles(hits, "student_profile"),
                  "teacher_profile_candidates": self._profiles(hits, "teacher_profile"),
                  "evidence": [self._serialize(hit) for hit in hits], "answer": None,
                  "answer_mode": "evidence_only"}
        if self.generator and hits:
            result["answer"] = self.generator(anchor, hits, state)
            result["answer_mode"] = "generated_with_source_evidence"
        return result

    @staticmethod
    def _profiles(hits: list[RetrievalHit], field: str) -> list[dict[str, Any]]:
        counts: dict[str, int] = {}
        for hit in hits:
            value = getattr(hit, field)
            counts[value] = counts.get(value, 0) + 1
        return [{"profile": key, "evidence_count": value} for key, value in sorted(counts.items(), key=lambda item: (-item[1], item[0]))]

    @staticmethod
    def _serialize(hit: RetrievalHit) -> dict[str, Any]:
        return hit.__dict__.copy()

    @staticmethod
    def _clarification(state: BackendSession, prompt: str) -> dict[str, Any]:
        return {"status": "clarify", "session_id": state.session_id, "goal": state.goal, "turn": state.turns,
                "query": "", "effective_query": "", "student_profile_candidates": [], "teacher_profile_candidates": [],
                "evidence": [], "answer": prompt, "answer_mode": "clarification"}
