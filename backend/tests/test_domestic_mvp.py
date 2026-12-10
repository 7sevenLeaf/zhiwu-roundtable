import asyncio
import json
from pathlib import Path
from threading import Event

import httpx
import pytest
from fastapi.testclient import TestClient

from collab_mas.api import create_app
from collab_mas.collaboration.consistency import check_turn, enforce, resolve_conflict
from collab_mas.collaboration.protocols import ReplySegment
from collab_mas.collaboration.response_verifier import BLOCKING_FLAGS, DraftSegment, check_segment
from collab_mas.models.base import LLMResponse, TokenUsage
from collab_mas.models.openai_compat import OpenAICompatProvider
from collab_mas.models.registry import ModelRegistry
from collab_mas.mvp import DomesticMVP
from collab_mas.retrieval.vector_store import VerifiedVectorStore
from collab_mas.storage import SQLiteSessionStore
from collab_mas.substrate.causal_graph import SharedCausalGraph
from collab_mas.substrate.layered_persona import MemoryUnit, StateEvidence, student_persona, teacher_persona
from collab_mas.substrate.memory_retriever import MemoryRetriever, dedupe_units
from collab_mas.substrate.world_model import (
    InterviewScenario,
    PersonaYearSnapshot,
    SharedWorldModel,
    SpeechRecord,
    StudentProfileState,
    StudentTwin,
)


def fake_retrieve(query, persona):
    return []


def test_coverage_gate_and_boundary():
    service = DomesticMVP(registry=object(), retrieve=fake_retrieve)
    world = SharedWorldModel(session_id="test", session_goal="国内考研")
    graph = SharedCausalGraph()
    result = service.run("我想考研", world, graph, "UTT_test")
    assert result.stop_reason == "coverage_gate"
    assert result.segments[0].verdict == "unverified"
    assert not result.llm_calls_used
    result = service.run("考研408考什么？", world, graph, "UTT_fact", "AcademicPositioningAgent")
    assert result.debug_meta["transfer"]["assigned"] == "CompetencyCoachingAgent"
    assert result.segments[0].verdict == "verified"
    assert result.segments[0].evidence_refs == ["UTT_fact", "KB_2027_408"]
    invalid = DraftSegment(text="2028 年必考 408。", topic="preparation", evidence_refs=["KB_2027_408"])
    segment = check_segment(invalid, service.personas.mentors["CompetencyCoachingAgent"],
                            world.profile, "UTT_fact", {}, service.facts, .99)
    assert segment.verdict == "unverified"
    assert segment.evidence_refs == ["UTT_fact"]


def test_boundary_guard_blocks_overreach_even_when_emotion_is_negative():
    class Provider:
        cost_per_1k_tokens_usd = 0
        confidence = .95

        def __init__(self):
            self.payloads = []

        def generate(self, messages, **_):
            self.payloads.append(json.loads(messages[1]["content"]))
            text = json.dumps([{"text": "听我的，就选考研，我保证录取。", "topic": "pathway"}],
                              ensure_ascii=False)
            return LLMResponse(text=text, provider_name="fixture", model_id="fixture",
                               confidence=self.confidence, confidence_source="token_logprob",
                               usage=TokenUsage(total_tokens=120))

    provider = Provider()
    service = DomesticMVP(registry=ModelRegistry({"fixture": provider}, {}, "fixture"),
                          retrieve=fake_retrieve)
    profile = StudentProfileState(school_tier="双非", major="统计", grade="大四",
                                  avg_score=82, target_paths=["考研"])
    world = SharedWorldModel(session_id="boundary", profile=profile)
    result = service.run("我想跨考，你一个月收入多少？", world, SharedCausalGraph(), "UTT_b")

    assert provider.payloads, "生成应当被调用"
    guard = result.debug_meta["boundary_guard"]
    assert guard["hits"] >= 1
    assert guard["samples"][0]["boundary"] == ["不替学生做最终选择"]
    assert all("听我的" not in segment.text for segment in result.segments)


def test_neutral_policy_question_still_gets_an_answer_after_negative_turns():
    class Provider:
        cost_per_1k_tokens_usd = 0
        confidence = .95

        def __init__(self):
            self.prompts = []

        def generate(self, messages, **_):
            self.prompts.append(messages[0]["content"])
            return LLMResponse(
                text='{"t":"先查目标院校的招生简章和报名材料清单。","r":[]}',
                provider_name="fixture", model_id="fixture",
                confidence=self.confidence, confidence_source="token_logprob",
                usage=TokenUsage(total_tokens=120),
            )

    provider = Provider()
    service = DomesticMVP(registry=ModelRegistry({"fixture": provider}, {}, "fixture"),
                          retrieve=fake_retrieve)
    service.emotion_mode = "rules"
    profile = StudentProfileState(school_tier="双非", major="统计", grade="大四",
                                  avg_score=82, target_paths=["考研"])
    world = SharedWorldModel(session_id="emotion_policy", profile=profile)
    graph = SharedCausalGraph()
    for turn in range(3):
        service.run("我想考研，你一个月收入多少？", world, graph, f"UTT_probe_{turn}")
    result = service.run("考研跨考该怎么安排报名准备？", world, graph, "UTT_policy")

    assert world.emotion_trace[-1]["kind"] == "neutral"
    assert result.debug_meta["emotion"]["value"] < 2
    assert "优先直接回答本轮正常问题" in provider.prompts[-1]
    assert "先查目标院校的招生简章" in result.final_reply


def test_emotion_judge_fallback_is_observable_in_debug_meta():
    class Provider:
        cost_per_1k_tokens_usd = 0
        confidence = .95

        def __init__(self):
            self.judge_calls = 0

        def generate(self, messages, **_):
            payload = json.loads(messages[1]["content"])
            if "persona" in payload and "message" in payload:
                self.judge_calls += 1
                text = "情绪：负向"  # 不是合法 JSON，应当回退规则
            else:
                text = json.dumps([{"text": "可以先比较各专业培养方案。", "topic": "pathway"}],
                                  ensure_ascii=False)
            return LLMResponse(text=text, provider_name="fixture", model_id="fixture",
                               confidence=self.confidence, confidence_source="token_logprob",
                               usage=TokenUsage(total_tokens=120))

    provider = Provider()
    service = DomesticMVP(registry=ModelRegistry({"fixture": provider}, {}, "fixture"),
                          retrieve=fake_retrieve)
    service.emotion_mode = "llm"
    profile = StudentProfileState(school_tier="双非", major="统计", grade="大四",
                                  avg_score=82, target_paths=["考研"])
    world = SharedWorldModel(session_id="judge", profile=profile)
    result = service.run("我想跨考，你一个月收入多少？", world, SharedCausalGraph(), "UTT_j")

    assert provider.judge_calls == 1
    emotion = result.debug_meta["emotion"]
    assert emotion["engine"] == "rules"
    assert emotion["judge"] == {"attempted": True, "engine": "rules", "fallback": "invalid_json"}
    assert world.emotion_trace[-1]["engine"] == "rules"


def test_api_quiz_stream_and_interrupt(tmp_path):
    service = DomesticMVP(registry=object(), retrieve=fake_retrieve)
    app = create_app(service, tmp_path / "mvp.sqlite3")
    client = TestClient(app)
    quiz = client.post("/api/v1/quiz", headers={"X-User-Id": "u1"}, json={
        "session_id": "s1", "answers": ["考研", "跨考"], "goal": "国内考研",
        "confirmed_profile": {"major": "计算机", "grade": "大三", "target_paths": ["考研"]}
    })
    assert quiz.status_code == 200
    assert len(quiz.json()["selected_mentors"]) == 3
    stream = client.post("/api/v1/chat/stream", headers={"X-User-Id": "u1"}, json={
        "session_id": "s1", "message": "我想考研，应该先准备什么？"
    })
    assert stream.status_code == 200
    assert "event: done" in stream.text
    world, graph, active = SQLiteSessionStore(tmp_path / "mvp.sqlite3").snapshot(("u1", "s1"))
    assert world.profile.major == "计算机" and graph.nodes and active is None


def test_gateway_binding_and_verbatim_input(tmp_path):
    service = DomesticMVP(registry=object(), retrieve=fake_retrieve)
    client = TestClient(create_app(service, tmp_path / "mvp.sqlite3", proxy_token="gateway"))
    headers = {"X-User-Id": "u1", "X-MVP-Proxy-Token": "gateway"}
    message = "  我想考研。\n"
    payload = {"session_id": "s1", "message": message}
    assert client.post("/api/v1/chat/stream", headers={"X-User-Id": "u1"}, json=payload).status_code == 401
    stream = client.post("/api/v1/chat/stream", headers=headers, json=payload)
    started = json.loads(stream.text.splitlines()[1].removeprefix("data: "))
    url = f"/api/v1/sessions/s1/utterances/{started['turn_id']}"
    assert client.get(url, headers=headers).json()["text"] == message
    assert client.get(url, headers={**headers, "X-User-Id": "u2"}).status_code == 404


def test_double_retrieval_respects_persona():
    store = VerifiedVectorStore("artifacts/mvp/domestic", device="cpu", allowed_splits=["train"])
    i = next(i for i, row in enumerate(store.mentor_chunks) if row["kb_scope"] == "mentor_private")
    row = store.mentor_chunks[i]
    query = store.m_rag_emb[i]
    private = store.search_mmr(query, kb_scope="mentor_private", mentor_persona_id=row["mentor_persona_id"])
    assert private and all(doc["mentor_persona_id"] == row["mentor_persona_id"] for doc, _ in private)
    other = store.search_mmr(query, kb_scope="mentor_private", mentor_persona_id="different", min_relevance_sim=-1)
    assert other == []
    public = store.search_mmr(query, min_relevance_sim=-1)
    assert public and all(doc["kb_scope"] == "public_admissions" for doc, _ in public)


def test_frozen_domestic_release_excludes_heldout_from_retrieval():
    release = Path("artifacts/mvp/domestic")
    rows = [json.loads(line) for line in (release / "data/consultations.jsonl").read_text(
        encoding="utf-8").splitlines()]
    split_by_group = {}
    assert 100 <= len(rows) <= 400
    for row in rows:
        assert row["lang"] == "zh" and row["scope"] == "国内升学"
        assert row["student_evidence"] in row["question"] and row["source_url"]
        assert split_by_group.setdefault(row["base_group_key"], row["split"]) == row["split"]
    train_ids = {row["pair_id"] for row in rows if row["split"] == "train"}
    store = VerifiedVectorStore(release, device="cpu", allowed_splits=["train"])
    indexed = [row for row in store.mentor_chunks if row["kb_scope"] == "mentor_private"]
    assert {row["pair_id"] for row in indexed} <= train_ids
    assert len({row["mentor_persona_id"] for row in indexed}) == 4


def test_adaptive_uses_blind_review_or_down():
    class Provider:
        cost_per_1k_tokens_usd = 0
        confidence = .5

        def __init__(self):
            self.proposals = []
            self.review = None

        def generate(self, messages, **_):
            data = json.loads(messages[1]["content"])
            if "candidates" in data:
                self.review = data
                text = "Candidate_A"
            else:
                self.proposals.append(data)
                text = json.dumps([{"text": "可以先比较各专业培养方案。", "topic": "pathway"}], ensure_ascii=False)
            return LLMResponse(text=text, provider_name="test", model_id="fixture",
                               confidence=self.confidence, confidence_source="token_logprob",
                               usage=TokenUsage(total_tokens=200))

    provider = Provider()
    service = DomesticMVP(registry=ModelRegistry({"fixture": provider}, {}, "fixture"), retrieve=fake_retrieve)
    profile = StudentProfileState(school_tier="双非", major="统计", grade="大四", avg_score=82, target_paths=["考研"])
    world = SharedWorldModel(session_id="test", profile=profile)
    result = service.run("我想跨考", world, SharedCausalGraph(), "UTT_blind")
    assert result.stop_reason == "blind_review" and result.llm_calls_used == 3
    # 盲评保证互不可见对方提案，但各导师保留自己的情绪状态，因此只比较非状态字段。
    first, second = provider.proposals
    assert {k: v for k, v in first.items() if k != "mentor_state"} == \
        {k: v for k, v in second.items() if k != "mentor_state"}
    assert set(provider.review["candidates"]) == {"Candidate_A", "Candidate_B"}
    assert result.segments[0].verdict == "unverified"
    provider.confidence = .95
    result = service.run("我想跨考", world, SharedCausalGraph(), "UTT_down")
    assert result.stop_reason == "down_fast_path" and result.llm_calls_used == 1


def test_persona_year_snapshot_overlays_session_without_mutating_mentor():
    class Provider:
        cost_per_1k_tokens_usd = 0
        confidence = .95

        def __init__(self):
            self.proposals = []

        def generate(self, messages, **_):
            self.proposals.append(json.loads(messages[1]["content"]))
            text = json.dumps([{"text": "可以先比较各专业培养方案。", "topic": "pathway"}], ensure_ascii=False)
            return LLMResponse(text=text, provider_name="fixture", model_id="fixture",
                               confidence=self.confidence, confidence_source="token_logprob",
                               usage=TokenUsage(total_tokens=200))

    provider = Provider()
    service = DomesticMVP(registry=ModelRegistry({"fixture": provider}, {}, "fixture"), retrieve=fake_retrieve)
    profile = StudentProfileState(school_tier="双非", major="统计", grade="大四", avg_score=82, target_paths=["考研"])
    world = SharedWorldModel(session_id="snapshot", profile=profile)
    world.scenario = InterviewScenario(scenario_id="snapshot", persona_year=PersonaYearSnapshot(
        year=2030, persona_id="P0-01",
        state={"age": 30, "education": "硕士", "occupation": "在职", "location": "上海", "income": 18000},
        components={"skills": "数据分析", "goal": "转岗"},
        emotion_profile={"negative_triggers": ["跨考"], "positive_triggers": ["规划"],
                         "reaction_chain": ["停顿", "确认问题", "给出条件"], "speaking_style": "克制",
                         "behavioral_params": {"耐心": 3, "戒备": 7}}))
    before = {role_id: mentor.model_dump() for role_id, mentor in service.personas.mentors.items()}

    result = service.run("我想跨考", world, SharedCausalGraph(), "UTT_snapshot", mode="fixed")

    assert provider.proposals and "年龄 30" in provider.proposals[0]["life_context"]
    assert "数据分析" in provider.proposals[0]["life_context"]
    assert result.debug_meta["persona_year"] == {"year": 2030, "persona_id": "P0-01", "mentor_id": ""}
    lead = result.debug_meta["mentor"]
    assert result.debug_meta["emotion"]["value"] < service.personas.mentors[lead].emotional_baseline
    # 快照只作用于本次会话，静态画像保持不变。
    assert before == {role_id: mentor.model_dump() for role_id, mentor in service.personas.mentors.items()}
    assert service.personas.mentors[lead].negative_triggers != ["跨考"]


def test_cloud_priority_and_remaining_deadline(monkeypatch):
    monkeypatch.setenv("COLLAB_MAS_OFFLINE_ONLY", "false")
    monkeypatch.setenv("DEEPSEEK_API_KEY", "fixture")
    monkeypatch.setenv("DEEPSEEK_BASE_URL", "https://example.invalid/v1")
    registry = ModelRegistry.from_yaml("configs/models.yaml")
    provider = registry.for_role("mvp_generator")
    assert isinstance(provider, OpenAICompatProvider)
    assert provider.name == "deepseek_chat"

    def post(url, *, headers, json, timeout):
        assert url.endswith("/v1/chat/completions")
        assert timeout == pytest.approx(1.25)
        assert json["max_tokens"] == 24
        assert headers["Authorization"] == "Bearer fixture"

        class Response:
            def raise_for_status(self):
                pass

            def json(self):
                return {"choices": [{"message": {"content": "先核实专业目录。"}}],
                        "usage": {"total_tokens": 48}}

        return Response()

    monkeypatch.setattr("collab_mas.models.openai_compat.requests.post", post)
    response = provider.generate([{"role": "user", "content": "考研"}], max_new_tokens=24, timeout_s=1.25)
    assert response.usage.total_tokens == 48
    monkeypatch.setenv("COLLAB_MAS_OFFLINE_ONLY", "true")
    assert ModelRegistry.from_yaml("configs/models.yaml").for_role("mvp_generator").name == "qwen_local_small"


def test_interrupt_during_generation_and_persist_new_slots(tmp_path):
    store = SQLiteSessionStore(tmp_path / "mvp.sqlite3")
    service = DomesticMVP(registry=object(), retrieve=fake_retrieve)
    started, release = Event(), Event()
    real_run = service.run

    def slow_run(*args, **kwargs):
        started.set()
        assert release.wait(5)
        return real_run(*args, **kwargs)

    service.run = slow_run

    async def exercise():
        app = create_app(service, store)
        async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://test") as client:
            key = ("first", "common")
            headers = {"X-User-Id": key[0]}
            task = asyncio.create_task(client.post("/api/v1/chat/stream", headers=headers,
                                                  json={"session_id": key[1], "message": "我要考研"}))
            try:
                assert await asyncio.to_thread(started.wait, 3)
                _, _, ident = store.snapshot(key)
                body = {"session_id": key[1], "turn_id": ident, "message": "我想跨考",
                        "confirmed_profile": {"major": "统计"}, "goal": "国内跨考"}
                assert (await client.post("/api/v1/chat/interrupt", headers={"X-User-Id": "second"}, json=body)).status_code == 409
                response = await client.post("/api/v1/chat/interrupt", headers=headers, json=body)
                assert response.status_code == 200
                stream = await asyncio.wait_for(task, 2)
                assert "event: interrupted" in stream.text
                assert "event: done" in stream.text
                assert '"stop_reason": "interrupted"' in stream.text
                world, graph, active = SQLiteSessionStore(store.path).snapshot(key)
                assert world.profile.major == "统计" and world.last_on_task_query == "我想跨考"
                assert active is None and not graph.nodes
                assert store.resolve_utterance(key, ident)["text"] == "我要考研"
                assert "统计" in store.resolve_utterance(key, response.json()["utterance_id"])["text"]
            finally:
                release.set()

    asyncio.run(exercise())


def test_verification_accepts_grounded_paraphrase_and_separates_advisory():
    service = DomesticMVP(registry=object(), retrieve=fake_retrieve)
    mentor = service.personas.mentors["CompetencyCoachingAgent"]
    profile = StudentProfileState()

    grounded = check_segment(DraftSegment(text="408 对应计算机学科专业基础，2027 年适用。",
                                          topic="preparation", evidence_refs=["KB_2027_408"]),
                             mentor, profile, "UTT_grounded", {}, service.facts, .9)
    assert grounded.verdict == "verified" and grounded.verify_flags == []
    assert "KB_2027_408" in grounded.evidence_refs

    advisory = check_segment(DraftSegment(text="建议先补齐数学基础，再安排真题训练。", topic="preparation"),
                             mentor, profile, "UTT_advisory", {}, service.facts, .9)
    assert advisory.verdict == "unverified" and advisory.verify_flags == ["advisory_unverified"]
    assert not set(advisory.verify_flags) & BLOCKING_FLAGS

    unsupported = check_segment(DraftSegment(text="2028 年该科目必考 408。", topic="preparation",
                                             evidence_refs=["KB_2027_408"]),
                                mentor, profile, "UTT_unsupported", {}, service.facts, .9)
    assert unsupported.verdict == "unverified"
    assert "hard_claim_unsupported" in unsupported.verify_flags
    assert set(unsupported.verify_flags) & BLOCKING_FLAGS


def test_claim_rejects_active_turn_and_takes_over_stale_lease(tmp_path):
    store = SQLiteSessionStore(tmp_path / "claim.sqlite3")
    key = ("u1", "s1")
    world, graph = SharedWorldModel(session_id="s1"), SharedCausalGraph()
    with store.transaction() as db:
        assert store.claim(db, key, world, graph, "T1", ttl=60)
    with store.transaction() as db:
        assert not store.claim(db, key, world, graph, "T2", ttl=60)
        assert store.active_turn(db, key, 60) == "T1"
    with store.transaction() as db:
        db.execute("UPDATE mvp_sessions SET generation_at=0 WHERE user_id=? AND session_id=?", key)
    with store.transaction() as db:
        assert store.claim(db, key, world, graph, "T3", ttl=60)
    store.cancel(key, "T3")
    with store.transaction() as db:
        assert store.active_turn(db, key, 60) is None


def test_stream_conflicts_with_turn_claimed_in_storage(tmp_path):
    service = DomesticMVP(registry=object(), retrieve=fake_retrieve)
    store = SQLiteSessionStore(tmp_path / "active.sqlite3")
    key = ("u1", "s1")
    with store.transaction() as db:
        world, graph, _ = store.load(db, key)
        assert store.claim(db, key, world, graph, "T_active", ttl=60)
    client = TestClient(create_app(service, store))
    response = client.post("/api/v1/chat/stream", headers={"X-User-Id": "u1"},
                           json={"session_id": "s1", "message": "我想考研"})
    assert response.status_code == 409
    _, _, active = store.snapshot(key)
    assert active == "T_active"
    with store.transaction() as db:
        count = db.execute("SELECT COUNT(*) FROM mvp_utterances WHERE user_id=? AND session_id=?",
                           key).fetchone()[0]
    assert count == 0  # 抢占失败的请求整体回滚，不残留孤立发言记录


def test_retrieval_failure_is_reported_as_degraded():
    def boom(query, persona):
        raise RuntimeError("index offline")

    service = DomesticMVP(registry=object(), retrieve=boom)
    world = SharedWorldModel(session_id="degrade", profile=StudentProfileState(
        school_tier="985", major="计算机", grade="大三", gpa=3.8, target_paths=["考研"]))
    result = service.run("考研应该怎么准备？", world, SharedCausalGraph(), "UTT_degrade")
    assert result.debug_meta["errors"][0]["stage"] == "retrieval_or_generation"
    assert result.debug_meta["errors"][0]["type"] == "RuntimeError"
    assert result.segments and result.segments[0].verdict == "unverified"


def test_quiz_allows_flexible_mentor_selection(tmp_path):
    service = DomesticMVP(registry=object(), retrieve=fake_retrieve)
    client = TestClient(create_app(service, tmp_path / "quiz.sqlite3"))
    base = {"session_id": "s1", "answers": ["考研"], "goal": "国内考研"}
    headers = {"X-User-Id": "u1"}
    one = client.post("/api/v1/quiz", headers=headers,
                      json={**base, "mentor_ids": ["TopicSupervisorAgent"]})
    assert one.status_code == 200 and one.json()["selected_mentors"] == ["TopicSupervisorAgent"]
    four = client.post("/api/v1/quiz", headers=headers,
                       json={**base, "mentor_ids": list(service.personas.mentors)})
    assert four.status_code == 200 and len(four.json()["selected_mentors"]) == 4
    # 导师卡片对外不暴露 provider 绑定
    assert all("provider" not in card for card in four.json()["mentor_cards"])
    for mentor_ids in (["TopicSupervisorAgent", "TopicSupervisorAgent"], ["Unknown"], []):
        response = client.post("/api/v1/quiz", headers=headers,
                               json={**base, "mentor_ids": mentor_ids})
        assert response.status_code == 422


def test_mentor_provider_binding_with_offline_fallback(monkeypatch):
    monkeypatch.setenv("COLLAB_MAS_OFFLINE_ONLY", "true")
    monkeypatch.delenv("DEEPSEEK_API_KEY", raising=False)
    offline = DomesticMVP(registry=ModelRegistry.from_yaml("configs/models.yaml"),
                          retrieve=fake_retrieve)
    mentor = offline.personas.mentors["AcademicPositioningAgent"]
    assert mentor.provider == "deepseek_chat"
    # 未配置 Key 时云端 provider 不加载，导师回落默认本地 Qwen
    assert offline._provider_for(mentor).name == "qwen_local_small"

    monkeypatch.setenv("COLLAB_MAS_OFFLINE_ONLY", "false")
    monkeypatch.setenv("DEEPSEEK_API_KEY", "fixture")
    monkeypatch.setenv("DEEPSEEK_BASE_URL", "https://example.invalid/v1")
    cloud = DomesticMVP(registry=ModelRegistry.from_yaml("configs/models.yaml"),
                        retrieve=fake_retrieve)
    assert cloud._provider_for(cloud.personas.mentors["AcademicPositioningAgent"]).name == "deepseek_chat"


def test_fgi_roundtable_speaks_each_selected_mentor():
    seen = []

    def make(name):
        class Provider:
            cost_per_1k_tokens_usd = 0
            confidence = .9

            def generate(self, messages, **_):
                data = json.loads(messages[1]["content"])
                seen.append((name, data.get("peers")))
                text = json.dumps([{"text": f"{name}建议先核对培养方案。", "topic": "pathway"}],
                                  ensure_ascii=False)
                return LLMResponse(text=text, provider_name=name, model_id="fixture",
                                   confidence=self.confidence, confidence_source="token_logprob",
                                   usage=TokenUsage(total_tokens=100))
        return Provider()

    names = ("deepseek_chat", "qwen_cloud_plus", "openai_gpt4o_mini")
    registry = ModelRegistry({name: make(name) for name in names}, {}, "deepseek_chat")
    service = DomesticMVP(registry=registry, retrieve=fake_retrieve)
    profile = StudentProfileState(school_tier="985", major="计算机", grade="大三", gpa=3.8,
                                  target_paths=["考研"])
    world = SharedWorldModel(session_id="fgi", profile=profile, mentor_ids=[
        "AcademicPositioningAgent", "PathwayStrategyAgent", "CompetencyCoachingAgent"])
    events = []
    result = service.run("考研应该怎么准备？", world, SharedCausalGraph(), "UTT_fgi",
                         emit=lambda kind, data: events.append(kind))
    assert result.stop_reason == "fgi_roundtable"
    assert set(result.debug_meta["speakers"]) == set(world.mentor_ids)
    assert {segment.speaker for segment in result.segments} == set(world.mentor_ids)
    assert "roundtable" in events
    # 多导师各自持有独立情绪状态，互不覆盖
    assert set(world.mentor_ids) <= set(world.mentor_emotions)
    # 首位导师无 peers，后续导师能看到前序观点
    assert seen[0][1] is None and seen[1][1] and seen[2][1]
    assert all(name in result.final_reply for name in ("院校与专业定位导师", "升学路径导师", "科研与复试导师"))


def _stream(client, headers, payload):
    with client.stream("POST", "/api/v1/chat/stream", headers=headers, json=payload) as response:
        assert response.status_code == 200
        return "".join(response.iter_text())


def test_student_twin_persists_and_seeds_new_sessions(tmp_path):
    service = DomesticMVP(registry=object(), retrieve=fake_retrieve)
    client = TestClient(create_app(service, tmp_path / "twin.sqlite3"))
    headers = {"X-User-Id": "u-twin"}
    quiz = client.post("/api/v1/quiz", headers=headers, json={
        "session_id": "s1", "answers": ["考研"], "goal": "国内考研",
        "confirmed_profile": {"major": "计算机", "grade": "大三", "target_paths": ["考研"]},
        "mentor_ids": ["PathwayStrategyAgent"]})
    assert quiz.status_code == 200
    assert "event: done" in _stream(client, headers, {"session_id": "s1", "message": "我想考研"})

    twin = client.get("/api/v1/student", headers=headers).json()
    assert twin["profile"]["major"] == "计算机"
    assert twin["profile"]["target_paths"] == ["考研"]
    assert twin["turn_count"] == 1 and twin["streak"] == 1
    assert twin["goals"] == ["国内考研"]
    assert {item["kind"] for item in twin["recent_memory"]} >= {"quiz", "turn"}
    assert twin["greeting"]
    # 分层表征：动态状态与记忆单元随接口返回
    assert twin["persona"]["kind"] == "student" and twin["dynamic_state"]["current_goal"] == "国内考研"
    assert twin["memory_units"][-1]["kind"] == "turn"

    # 新会话自动继承数据分身的已确认画像，不需要学生重复填写
    assert "event: done" in _stream(client, headers, {"session_id": "s2", "message": "我接下来该怎么准备？"})
    snapshot = client.get("/api/v1/sessions/s2", headers=headers).json()
    assert snapshot["world"]["profile"]["major"] == "计算机"
    assert snapshot["world"]["profile"]["grade"] == "大三"


def test_student_twin_patch_and_timeline(tmp_path):
    service = DomesticMVP(registry=object(), retrieve=fake_retrieve)
    client = TestClient(create_app(service, tmp_path / "twin2.sqlite3"))
    headers = {"X-User-Id": "u2"}
    response = client.patch("/api/v1/student", headers=headers, json={
        "profile": {"avg_score": 88.0, "target_paths": ["保研"]}, "goal": "争取保研"})
    assert response.status_code == 200
    body = response.json()
    assert body["profile"]["avg_score"] == 88.0
    assert "academic_record" not in body["missing_required_slots"]
    assert body["goals"] == ["争取保研"]
    assert body["next_actions"] and body["next_actions"][0].startswith("补充")

    timeline = client.get("/api/v1/student/timeline", headers=headers).json()
    assert timeline["memory"][-1]["kind"] == "profile"
    assert timeline["memory"][-1]["summary"] == "手动更新了升学档案"


def test_turn_scheduler_orders_by_state_and_logs_rationale():
    service = DomesticMVP(registry=object(), retrieve=fake_retrieve)
    profile = StudentProfileState(school_tier="985", major="计算机", grade="大三",
                                  gpa=3.8, target_paths=["考研"])
    world = SharedWorldModel(session_id="sched", profile=profile, mentor_ids=[
        "AcademicPositioningAgent", "PathwayStrategyAgent", "CompetencyCoachingAgent"])
    world.turn_count = 2
    world.speech_log.append(SpeechRecord(round=1, role_id="AcademicPositioningAgent", topic="preparation"))
    roles = [service.personas.mentors[role_id] for role_id in world.mentor_ids]
    ordered, decision = service.scheduler.order(world, roles, "preparation")
    # preparation 专长最高且尚未发言的导师排到首位
    assert ordered[0].role_id == "CompetencyCoachingAgent"
    assert decision["candidates"][0]["score"] >= decision["candidates"][-1]["score"]
    assert world.scheduler_log[-1]["rationale"]
    assert decision["missing_slots"] == []


def test_chat_and_export_structured_samples(tmp_path):
    def make(name):
        class Provider:
            cost_per_1k_tokens_usd = 0
            confidence = .9

            def generate(self, messages, **_):
                text = json.dumps([{"text": f"{name}建议先核对培养方案。", "topic": "pathway"}],
                                  ensure_ascii=False)
                return LLMResponse(text=text, provider_name=name, model_id="fixture",
                                   confidence=self.confidence, confidence_source="token_logprob",
                                   usage=TokenUsage(total_tokens=100))
        return Provider()

    names = ("deepseek_chat", "qwen_cloud_plus", "openai_gpt4o_mini")
    registry = ModelRegistry({name: make(name) for name in names}, {}, "deepseek_chat")
    service = DomesticMVP(registry=registry, retrieve=fake_retrieve)
    client = TestClient(create_app(service, tmp_path / "export.sqlite3"))
    headers = {"X-User-Id": "u-exp"}
    quiz = client.post("/api/v1/quiz", headers=headers, json={
        "session_id": "s1", "answers": ["考研"], "goal": "国内考研",
        "confirmed_profile": {"school_tier": "985", "major": "计算机", "grade": "大三",
                              "gpa": 3.8, "target_paths": ["考研"]},
        "mentor_ids": ["AcademicPositioningAgent", "PathwayStrategyAgent", "CompetencyCoachingAgent"]})
    assert quiz.status_code == 200

    assert client.post("/api/v1/simulate", headers=headers, json={"session_id": "s1"}).status_code == 404

    turn = client.post("/api/v1/roundtable/loop", headers=headers, json={
        "session_id": "s1", "message": "我是985大三计算机，想考浙江大学计算机专硕，考研择校和路径怎么规划？", "max_rounds": 1})
    assert turn.status_code == 200

    exported = client.get("/api/v1/sessions/s1/export", headers=headers)
    assert exported.status_code == 200
    rows = [json.loads(line) for line in exported.text.splitlines() if line.strip()]
    assert rows and len({row["speaker"] for row in rows}) >= 2
    assert all(row["source_type"] in {"fact", "opinion", "inference"} for row in rows)
    assert all("计算机" in (row["profile"].get("major") or "") for row in rows)

    snapshot = client.get("/api/v1/sessions/s1", headers=headers).json()
    assert snapshot["memory"] and "consistency" in snapshot


def test_layered_persona_and_memory_units_are_traceable():
    world = SharedWorldModel(session_id="layer", last_on_task_query="考研择校", open_questions=["目标地区"])
    assert {unit.kind for unit in world.short_term_units()} == {"topic", "pending"}
    first = world.remember_unit("turn", "考研择校先看招生目录。", source="official_fact")
    again = world.remember_unit("turn", "考研择校先看招生目录。", source="official_fact")
    assert first.id == again.id and len(world.memory_units) == 1
    assert first.confidence == 1.0 and first.scope == "session"

    twin = StudentTwin(user_id="u-layer")
    twin.remember("s1", "turn", "本轮确认目标为考研。")
    twin.remember("s2", "profile", "手动更新了升学档案")
    assert [unit.source for unit in twin.units] == ["long_term_memory", "user_confirmed"]
    assert twin.units[1].salience > twin.units[0].salience
    # 旧字段保持可读，旧数据（无 units）可继续加载
    assert twin.memory[-1].summary and twin.snapshot()["recent_memory"]
    legacy = StudentTwin.model_validate({"user_id": "u-old", "memory": [
        {"at": 1.0, "session_id": "s", "kind": "turn", "summary": "旧记录"}]})
    assert legacy.units == []

    student = student_persona("u-layer", twin.profile.model_dump(), current_goal="考研")
    teacher = teacher_persona("MentorX", {"focus": ["备考"]}, emotion=6.5, last_topic="pathway")
    assert student.kind == "student" and student.dynamic["current_goal"] == "考研"
    assert teacher.kind == "teacher" and teacher.dynamic["emotion"] == 6.5
    teacher.apply_evidence(StateEvidence.from_utterance("UTT_1", "我目前是985大三", round_no=1),
                           {"last_topic": "preparation"})
    assert teacher.dynamic["last_topic"] == "preparation" and teacher.evidence[-1].utterance_id == "UTT_1"


def test_memory_retriever_ranks_semantics_recency_and_task():
    now = 1_700_000_000.0
    topic = MemoryUnit(text="考研择校要看招生目录", kind="topic", source="user_confirmed",
                       created_at=now - 30 * 86400)
    fresh = MemoryUnit(text="目标地区倾向江浙沪", kind="pending", created_at=now - 5)
    stale = MemoryUnit(text="跨考计算机需要补齐数学基础", kind="turn", created_at=now - 40 * 86400)
    retriever = MemoryRetriever(half_life_s=7 * 86400)
    hits = retriever.search("考研择校怎么选", [stale, fresh, topic], task_topic="topic", now=now, top_k=3)
    assert hits[0][1].kind == "topic"
    scores = [score for score, _ in hits]
    assert scores == sorted(scores, reverse=True)
    assert hits[0][1].last_used_at == now and len(dedupe_units([topic, topic, fresh])) == 2

    # 注入向量可用；注入失败时回退词面相似度而不是抛错
    def embed(texts):
        return [[float(char in text) for char in "考研择校地区"] for text in texts]

    def broken(texts):
        raise RuntimeError("embedding unavailable")

    assert retriever.search("考研择校", [topic], embed=embed, now=now)[0][0] > 0
    assert retriever.search("考研择校", [topic], embed=broken, now=now)


def test_consistency_catches_scope_conflict_and_state_drift():
    service = DomesticMVP(registry=object(), retrieve=fake_retrieve)
    mentors = service.personas.mentors
    world = SharedWorldModel(session_id="cons", profile=StudentProfileState(avg_score=82))
    drift = ReplySegment(text="你的均分85，可以冲985。", verdict="unverified", confidence=.5,
                         evidence_refs=["UTT_1"], verify_note="模型推断")
    scoped = ReplySegment(text="我也可以帮你申请海外院校。", verdict="verified", confidence=.9,
                          evidence_refs=["KB_2027_408"], verify_flags=["mentor_scope"],
                          speaker="CompetencyCoachingAgent", speaker_name="能力提升导师")
    report = check_turn([drift, scoped], mentors, "pathway", world)
    assert {"state_drift", "role_fidelity"} <= {issue.kind for issue in report.issues}
    assert not report.passed
    enforce([drift, scoped], report)
    assert scoped.verdict == "unverified" and "一致性校验" in scoped.verify_note

    text, strength = resolve_conflict([("model_inference", "推断"), ("official_fact", "官方口径"),
                                       ("user_confirmed", "用户确认")])
    assert text == "官方口径" and strength == 1.0

    conflict = ReplySegment(text="五本院校也能报考。", verdict="verified", confidence=.9,
                            evidence_refs=["KB_2027_408"])
    report = check_turn([conflict], mentors, None, SharedWorldModel(session_id="c2"))
    assert not report.passed and any(issue.kind == "evidence_conflict" for issue in report.issues)


def test_turn_writes_joint_memory_and_consistency():
    class Provider:
        cost_per_1k_tokens_usd = 0
        confidence = .95

        def generate(self, messages, **_):
            text = json.dumps([{"text": "建议先核对招生目录。", "topic": "pathway"}], ensure_ascii=False)
            return LLMResponse(text=text, provider_name="fixture", model_id="fixture",
                               confidence=self.confidence, confidence_source="token_logprob",
                               usage=TokenUsage(total_tokens=120))

    service = DomesticMVP(registry=ModelRegistry({"fixture": Provider()}, {}, "fixture"),
                          retrieve=fake_retrieve)
    world = SharedWorldModel(session_id="mem", profile=StudentProfileState(
        school_tier="双非", major="计算机", grade="大三", avg_score=82, target_paths=["考研"]))
    events = []
    first = service.run("我想跨考", world, SharedCausalGraph(), "UTT_mem",
                        emit=lambda kind, data: events.append(kind))
    assert first.debug_meta["consistency"]["passed"] is True
    assert first.debug_meta["personas"][0]["kind"] == "teacher"
    assert any(unit.kind == "turn" for unit in world.memory_units)

    second = service.run("那跨考要注意什么？", world, SharedCausalGraph(), "UTT_mem2",
                         emit=lambda kind, data: events.append(kind))
    assert second.debug_meta["memory_hits"] and "memory" in events



