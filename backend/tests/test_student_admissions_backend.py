import numpy as np
import pytest

from collab_mas.student_admissions_backend import StudentAdmissionsBackend

DATA = "可用数据/大学生升学师生画像"


def embed(_text):
    return np.load(DATA + "/student_embeddings.npy", mmap_mode="r")[0]


def test_store_and_profiles_are_traceable():
    backend = StudentAdmissionsBackend(DATA, embed_query=embed)
    result = backend.query("我正在申请数学博士，推荐信和研究经历应该怎么准备？", goal="申请博士")
    assert result["status"] == "retrieved"
    assert result["evidence"]
    first = result["evidence"][0]
    assert first["pair_id"].startswith("ASE_")
    assert first["question_url"].startswith("https://academia.stackexchange.com/")
    assert first["teacher_profile_url"].startswith("https://academia.stackexchange.com/users/")
    assert result["student_profile_candidates"]
    assert result["teacher_profile_candidates"]


def test_session_followup_and_scope_guard():
    backend = StudentAdmissionsBackend(DATA, embed_query=embed)
    first = backend.query("我想申请计算机博士", session_id="s1", goal="申请计算机博士")
    second = backend.query("那推荐信呢？", session_id="s1")
    assert first["turn"] == 1
    assert second["turn"] == 2
    assert "前一问" in second["effective_query"]
    clarification = backend.query("我想买一双跑鞋", session_id="s2")
    assert clarification["status"] == "clarify"


def test_teacher_filter():
    backend = StudentAdmissionsBackend(DATA, embed_query=embed)
    result = backend.query("申请博士应该怎么准备", goal="申请博士", teacher="Jeff Erickson")
    assert result["evidence"]
    assert all(item["teacher"] == "Jeff Erickson" for item in result["evidence"])
