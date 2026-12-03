"""Traceable retrieval over reviewed undergraduate-to-faculty admissions dialogues."""
from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np


@dataclass(frozen=True)
class RetrievalHit:
    pair_id: str
    score: float
    student_profile: str
    teacher_profile: str
    question_title: str
    student_question: str
    teacher_answer: str
    teacher: str
    teacher_profile_url: str
    faculty_evidence_url: str
    question_url: str
    answer_url: str
    question_date: str
    answer_date: str
    license_question: str | None
    license_answer: str | None


class StudentFacultyStore:
    """Immutable indexed store for the reviewed student-to-faculty records."""

    def __init__(self, root: str | Path):
        self.root = Path(root).resolve()
        self.rows = self._read_jsonl(self.root / "升学师生问答.jsonl")
        index = self._read_jsonl(self.root / "画像索引.jsonl")
        self.student_vectors = np.load(self.root / "student_embeddings.npy", allow_pickle=False).astype("float32")
        self.teacher_vectors = np.load(self.root / "teacher_embeddings.npy", allow_pickle=False).astype("float32")
        self.profiles = json.loads((self.root / "画像标签.json").read_text(encoding="utf-8-sig"))
        self._validate(index)
        self.index = {item["pair_id"]: item for item in index}
        self._profile_by_role = {
            "student": {cluster["cluster"]: cluster for cluster in self.profiles["student"]},
            "teacher": {cluster["cluster"]: cluster for cluster in self.profiles["teacher"]},
        }

    @staticmethod
    def _read_jsonl(path: Path) -> list[dict[str, Any]]:
        with path.open(encoding="utf-8-sig") as stream:
            return [json.loads(line) for line in stream if line.strip()]

    def _validate(self, index: list[dict[str, Any]]) -> None:
        ids = [row["pair_id"] for row in self.rows]
        if ids != [item["pair_id"] for item in index] or len(ids) != len(set(ids)):
            raise ValueError("Student-faculty row and index order differ")
        shape = (len(self.rows), 768)
        if self.student_vectors.shape != shape or self.teacher_vectors.shape != shape:
            raise ValueError("Student-faculty embedding shape mismatch")
        for matrix in (self.student_vectors, self.teacher_vectors):
            if not np.isfinite(matrix).all() or not np.allclose(np.linalg.norm(matrix, axis=1), 1.0, atol=1e-4):
                raise ValueError("Student-faculty embeddings are invalid")

    @property
    def size(self) -> int:
        return len(self.rows)

    @property
    def faculty_count(self) -> int:
        return len({row["teacher_user_id"] for row in self.rows})

    def _hit(self, row_index: int, score: float) -> RetrievalHit:
        row = self.rows[row_index]
        mapping = self.index[row["pair_id"]]
        return RetrievalHit(
            pair_id=row["pair_id"], score=round(float(score), 4),
            student_profile=self._profile_by_role["student"][mapping["student_cluster"]]["profile_name"],
            teacher_profile=self._profile_by_role["teacher"][mapping["teacher_cluster"]]["profile_name"],
            question_title=row["question_title"], student_question=row["question"], teacher_answer=row["answer"],
            teacher=row["teacher"], teacher_profile_url=row["teacher_profile"],
            faculty_evidence_url=row["teacher_affiliation_evidence"], question_url=row["question_url"],
            answer_url=row["answer_url"], question_date=row["question_date"], answer_date=row["answer_date"],
            license_question=row["question_license"], license_answer=row["answer_license"],
        )

    def search(self, query_vector: np.ndarray, top_k: int = 5, teacher: str | None = None) -> list[RetrievalHit]:
        vector = np.array(query_vector, dtype="float32", copy=True).reshape(-1)
        if vector.shape != (768,):
            raise ValueError("Query vector must have 768 dimensions")
        vector /= max(float(np.linalg.norm(vector)), 1e-12)
        order = np.argsort(-(self.student_vectors @ vector))
        hits, seen_titles = [], set()
        for index in order:
            row = self.rows[int(index)]
            if teacher and row["teacher"] != teacher:
                continue
            title = row["question_title"].casefold()
            if title in seen_titles:
                continue
            seen_titles.add(title)
            hits.append(self._hit(int(index), self.student_vectors[int(index)] @ vector))
            if len(hits) >= max(1, min(top_k, 10)):
                break
        return hits
