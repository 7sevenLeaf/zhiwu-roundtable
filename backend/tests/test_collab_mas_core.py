"""
Comprehensive Unit & Contract Tests for collab_mas Core Architecture.
Verifies every paper-derived invariant deterministically in <2s without external API calls.
"""
from __future__ import annotations

import json
import os
import tempfile

import numpy as np
import pytest

from collab_mas.collaboration import CollaborationOrchestrator, SessionContext
from collab_mas.gating import ConfidenceGate, ConsensusDetector, IntentGuard, calibrate_wilson_threshold
from collab_mas.models.base import LLMProvider, LLMResponse, TokenUsage
from collab_mas.models.registry import BlindAnonymizer, ModelRegistry
from collab_mas.retrieval import ManifestIntegrityError, VerifiedVectorStore
from collab_mas.substrate import (
    BatonArbitration,
    CuratedDiversifiedMemoryRouter,
    MemoryTrace,
    RankedReasoningMemory,
    SharedCausalGraph,
    SharedEnergyPool,
    SharedWorldModel,
    WorldPatch,
)


class MockDeterministicProvider(LLMProvider):
    """Programmable mock LLM for deterministic unit testing of Level 0 / 1 / 2 flows."""

    def __init__(self, name: str, script_fn):
        super().__init__(name=name, model_id=f"mock-{name}", family=f"fam-{name}")
        self.script_fn = script_fn
        self.call_count = 0

    def generate(self, messages, max_new_tokens=200, temperature=0.0, top_p=0.9, **kwargs):
        self.call_count += 1
        text, conf = self.script_fn(messages, self.call_count)
        return LLMResponse(
            text=text,
            provider_name=self.name,
            model_id=self.model_id,
            model_family=self.family,
            confidence=conf,
            confidence_source="token_logprob",
            usage=TokenUsage(prompt_tokens=60, completion_tokens=50, total_tokens=110),
            latency_ms=12.0,
            cost_usd=0.0,
        )


def test_world_model_invariants_and_baton_atomic_rollback():
    wm = SharedWorldModel(session_id="s1", session_goal="临床医学考研规划")
    cg = SharedCausalGraph()
    baton = BatonArbitration(wm, cg)

    # Valid commit succeeds
    r1 = baton.commit(
        holder="Extractor",
        patch=WorldPatch(author_agent="Extractor", turn_index=1, profile_updates={"gpa": 3.4, "major": "临床医学"}),
        candidate_reply="1. 临床专硕具备四证合一规培优势；2. 西医综合306建议先攻克生理生化病理。",
    )
    assert r1.committed is True
    assert baton.world_model.version == 1
    assert baton.world_model.profile.gpa == 3.4

    # Hallucinated reply MUST be atomically rejected without mutating version!
    r2 = baton.commit(
        holder="BadAgent",
        patch=WorldPatch(author_agent="BadAgent", turn_index=2, profile_updates={"school_tier": "双非"}),
        candidate_reply="你可以考五本院校的西方综合教育专业。",
    )
    assert r2.committed is False
    assert "Factual invariant violation" in r2.violation_reason
    assert baton.world_model.version == 1
    assert baton.world_model.profile.school_tier is None


def test_causal_graph_provenance_and_downstream_invalidation():
    cg = SharedCausalGraph()
    n_fact = cg.add_node("fact", "User", "GPA=3.2", turn_index=1)
    n_prop = cg.add_node("proposal", "AcademicPositioningAgent", "冲刺港理工", parent_ids=[n_fact.node_id])
    n_fin = cg.add_node("final_answer", "Aggregator", "最终方案", parent_ids=[n_prop.node_id])

    assert cg.check_provenance_integrity() == 1.0
    inv = cg.invalidate_downstream(n_fact.node_id)
    assert set(inv) == {n_prop.node_id, n_fin.node_id}
    assert cg.nodes[n_fin.node_id].status == "invalidated"


def test_energy_pool_circuit_breakers():
    pool = SharedEnergyPool(max_tokens=300, max_llm_calls=2, max_rounds=1)
    assert pool.can_start_round() is True
    pool.record_round()
    assert pool.can_start_round() is False
    assert pool.exhaustion_reason == "max_rounds_reached"

    pool2 = SharedEnergyPool(max_tokens=300, max_llm_calls=2, max_rounds=5)
    pool2.record_llm_call(tokens=250, latency_ms=10)
    assert pool2.can_spend(est_calls=1, est_tokens=100) is False
    assert pool2.exhaustion_reason == "max_tokens_reached"


def test_rem_moa_ranked_memory_and_diversified_routing():
    mem = RankedReasoningMemory()
    mem.append_layer([
        MemoryTrace(trace_id="T1", layer=1, agent_role="A1", model_id="m1", content="High quality trace", confidence=0.92, reviewer_score=9.0, reviewer_rationale="强"),
        MemoryTrace(trace_id="T2", layer=1, agent_role="A2", model_id="m2", content="Medium trace", confidence=0.75, reviewer_score=6.5, reviewer_rationale="中"),
        MemoryTrace(trace_id="T3", layer=1, agent_role="A3", model_id="m3", content="Low trace with flaw", confidence=0.40, reviewer_score=3.0, reviewer_rationale="弱"),
    ])
    router = CuratedDiversifiedMemoryRouter()
    r_top = [t.trace_id for t in router.route(mem, "top", k_ref=2)]
    r_bot = [t.trace_id for t in router.route(mem, "bot", k_ref=2)]
    r_con = [t.trace_id for t in router.route(mem, "con", k_ref=2)]

    assert r_top == ["T1", "T2"]
    assert r_bot == ["T3", "T2"]
    assert r_con == ["T1", "T3"]
    assert len({tuple(r_top), tuple(r_bot), tuple(r_con)}) == 3  # Strictly diversified within layer!


def test_blind_anonymizer_round_trip():
    anon = BlindAnonymizer(seed=7)
    items = ["model_qwen", "model_deepseek", "model_claude"]
    blind_list, mapping = anon.anonymize(items)
    assert len(blind_list) == 3
    for lbl, val in blind_list:
        assert lbl.startswith("Candidate_")
        assert items[mapping[lbl]] == val


def test_down_wilson_threshold_calibration():
    # High-confidence samples (>0.75) are already accurate; low-confidence benefit from debate
    confs = [0.92, 0.88, 0.85, 0.82, 0.62, 0.58, 0.50, 0.45]
    single_ok = [True, True, True, True, False, False, False, False]
    collab_ok = [True, True, True, True, True, True, True, True]
    res = calibrate_wilson_threshold(confs, single_ok, collab_ok)
    assert 0.65 <= res["optimal_threshold"] <= 0.80
    assert res["val_accuracy"] == 1.0
    assert res["val_skip_rate"] >= 0.45


def test_session_aware_intent_guard_fixes_audit_p1_6():
    guard = IntentGuard(drift_threshold=0.50)

    # 1. Empty input handled cleanly
    e_res = guard.analyze("   ", SharedWorldModel(session_id="s0"))
    assert e_res.kind == "empty" and e_res.should_intervene is True

    # 2. Same short follow-up "那南京呢？" resolves DIFFERENTLY under two different session goals!
    wm_cs = SharedWorldModel(session_id="s_cs", session_goal="计算机考研择校定位", last_on_task_query="双非计算机考研985推荐", turn_count=1)
    wm_med = SharedWorldModel(session_id="s_med", session_goal="临床医学专硕规培选校", last_on_task_query="临床专硕哪几所性价比高", turn_count=1)
    r_cs = guard.analyze("那南京呢？", wm_cs)
    r_med = guard.analyze("那南京呢？", wm_med)
    assert r_cs.kind == "contextual_followup" and r_med.kind == "contextual_followup"
    assert r_cs.effective_query != r_med.effective_query
    assert "计算机考研择校定位" in r_cs.effective_query
    assert "临床医学专硕规培选校" in r_med.effective_query

    # 3. Mixed intent strips off-topic tail cleanly while keeping admissions question!
    r_mix = guard.analyze("我想跨考计算机怎么补数学基础？顺便问一下猫能不能吃鸡胸肉？", wm_cs)
    assert r_mix.kind == "mixed_intent"
    assert r_mix.should_intervene is False
    assert "跨考计算机" in r_mix.effective_query
    assert "鸡胸肉" not in r_mix.effective_query


def test_orchestrator_down_fast_path_vs_level2_factual_repair():
    # Build mock registry where initial fast proposer produces a hallucination ("西方综合教育")
    # so ConfidenceGate MUST escalate to Level 2 TreeOfConcerns + ConstructiveRefiner and fix it!
    def bad_then_good_script(messages, call_idx):
        sys_txt = messages[0]["content"]
        if "终审综合导师" in sys_txt:
            return ("1. 定位建议：临床专硕四证合一更契合三甲临床就业；2. 西医综合306按生理、生化、病理及内外科学分模块刷题；3. 5-8月完成一轮，9-11月真题二刷。", 0.91)
        if "盲审评审员" in sys_txt:
            return ("Candidate_A: 8 | 准确覆盖306科目\nCandidate_B: 4 | 出现西方综合错误\nCandidate_C: 7 | 结构较完整", 0.85)
        if "审查员" in sys_txt:
            return ("NONE", 0.85)
        if "辩护代理" in sys_txt:
            return ("SUSTAIN 确实存在事实错误。", 0.85)
        if call_idx == 1:
            return ("建议复习西方综合教育课程，可以报考五本院校。", 0.95)  # High confidence BUT breaks factual invariant!
        return ("1. 临床专硕具备规培优势；2. 西医综合306抓紧生理生化病理真题；3. 按月推进复习计划。", 0.82)

    mock_p = MockDeterministicProvider("mock_qwen", bad_then_good_script)
    reg = ModelRegistry(providers={"mock_qwen": mock_p}, role_routing={}, default_provider="mock_qwen")
    orch = CollaborationOrchestrator(
        registry=reg,
        proposer_personas=[
            {"role_id": "P1", "cn_name": "定位导师", "focus": "定位", "memory_route": "top"},
            {"role_id": "P2", "cn_name": "路径导师", "focus": "路径", "memory_route": "con"},
            {"role_id": "P3", "cn_name": "备考导师", "focus": "备考", "memory_route": "bot"},
        ],
        skeptic_personas=[
            {"lens_id": "factuality_policy", "cn_name": "事实审查员", "constraint": "查事实"},
        ],
        collab_cfg={
            "gating": {"confidence_threshold": 0.78, "consensus_threshold": 0.99, "drift_threshold": 0.50},
            "collaboration": {"n_proposers": 3, "max_debate_rounds": 2, "max_concern_tree_depth": 1, "enable_vote_first": False, "enable_concern_tree": True},
            "energy_pool": {"max_tokens_per_turn": 4500, "max_llm_calls_per_turn": 12},
        },
    )
    sess = SessionContext("test_med", "临床医学考研与西医综合306备考")
    res = orch.run_turn(sess, "我每天晚上复习西医综合306，该怎么安排？", mode="adaptive_full")
    # Even though L0 had 0.95 confidence, factual invariant forced escalation & clean repair!
    assert res.escalation_level == 2
    assert "西方综合教育" not in res.final_reply
    assert "五本" not in res.final_reply
    assert "306" in res.final_reply
    assert res.structural_continuity == 1.0


def test_vector_store_manifest_sha256_fails_fast_on_tamper():
    with tempfile.TemporaryDirectory() as tmp:
        os.makedirs(os.path.join(tmp, "data"))
        os.makedirs(os.path.join(tmp, "embeddings"))
        m_fp = os.path.join(tmp, "data", "mentor_chunks.jsonl")
        c_fp = os.path.join(tmp, "data", "anti_drift_control_bank.jsonl")
        open(m_fp, "w", encoding="utf-8").write(json.dumps({"pair_id": "P1", "lang": "zh", "source": "s", "admissions_stage": "考研", "student_context": "q", "mentor_response": "a"}) + "\n")
        open(c_fp, "w", encoding="utf-8").write(json.dumps({"control_id": "C1", "lang": "zh", "bridge_utterance": "b"}) + "\n")
        np.save(os.path.join(tmp, "embeddings", "mentor_rag_emb.npy"), np.ones((1, 8), dtype=np.float16))
        np.save(os.path.join(tmp, "embeddings", "control_rag_emb.npy"), np.ones((1, 8), dtype=np.float16))
        with open(os.path.join(tmp, "manifest.json"), "w", encoding="utf-8") as f:
            json.dump({"files": {"data/mentor_chunks.jsonl": {"sha256": "0000deadbeef"}}}, f)

        with pytest.raises(ManifestIntegrityError):
            VerifiedVectorStore(tmp, device="cpu", verify_manifest=True)
