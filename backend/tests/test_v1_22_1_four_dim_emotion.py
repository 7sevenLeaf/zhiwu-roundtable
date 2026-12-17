"""v1.22.1 tests: Trained 4D [喜/怒/哀/惧] Emotion Trigger, zero canned mentor openers, and API/SSE integration."""
from __future__ import annotations

import json
from pathlib import Path

from fastapi.testclient import TestClient

from collab_mas.api import create_app
from collab_mas.collaboration.mas_roundtable_v1_17 import (
    StudentInputPacket,
    _polish_roundtable_segments_progressive,
    build_grounded_complete_mentor_reply,
    emotion_4d_tone_directive,
)
from collab_mas.collaboration.protocols import EvidenceItem, ReplySegment
from collab_mas.models.base import LLMResponse, TokenUsage
from collab_mas.models.registry import ModelRegistry
from collab_mas.mvp import DomesticMVP
from collab_mas.persona_lab.four_dim_emotion import (
    DEFAULT_MODEL_PATH,
    FourDimEmotionEngine,
    FourDimEmotionState,
)
from collab_mas.substrate.world_model import StudentProfileState

BANNED_CANNED_OPENERS = (
    "先把节奏稳住",
    "思路展开",
    "顺着刚才的大方向",
    "前面先帮你理了大方向",
    "前面两位老师已经把方向和定位讲得很清楚了",
)


def test_v1_22_1_trained_artifact_exists_and_high_accuracy():
    assert DEFAULT_MODEL_PATH.exists(), f"Missing trained 4D emotion artifact: {DEFAULT_MODEL_PATH}"
    payload = json.loads(DEFAULT_MODEL_PATH.read_text(encoding="utf-8"))
    assert payload["version"] == "v1.22.1"
    assert payload["dimensions"] == ["joy", "anger", "sadness", "fear"]
    assert payload["training"]["total_raw_dialogues"] >= 3000
    assert payload["training"]["vocab_size"] >= 80
    assert payload["training"]["test_dominant_accuracy"] >= 0.85

    weights = payload["token_weights"]
    # Verify learned signed (+/-) weights across all 4 axes
    assert weights["焦虑"]["fear"] > 1.0 and weights["焦虑"]["joy"] < -0.5
    assert weights["谢谢"]["joy"] > 0.8 and weights["谢谢"]["fear"] < 0.0
    assert weights["崩溃"]["sadness"] > 0.8 and weights["崩溃"]["joy"] < -0.5
    assert weights["不公平"]["anger"] > 0.3 and weights["不公平"]["joy"] < -0.5


def test_v1_22_1_four_dim_signed_scoring_and_qa_mapping():
    engine = FourDimEmotionEngine()

    # 1) Fear-dominant input raises fear & lowers joy
    r_fear = engine.score_text("双非大三计算机，马上考研了我非常焦虑，特别害怕二战失利")
    assert r_fear.triggered is True
    assert r_fear.dominant == "fear"
    assert r_fear.dominant_cn == "惧"
    assert r_fear.deltas["fear"] > 1.5
    assert r_fear.deltas["joy"] < -1.0
    assert any(imp.token == "焦虑" and imp.fear > 0 and imp.joy < 0 for imp in r_fear.token_impacts)
    assert r_fear.qa_mapping.get("tone_mode") == "grounding_then_candid_risk_control"

    # 2) Joy-dominant input raises joy & reduces negative dimensions
    r_joy = engine.score_text("太开心了，今天收到夏令营入营通知，谢谢老师指导，感觉上岸很有希望！")
    assert r_joy.triggered is True
    assert r_joy.dominant == "joy"
    assert r_joy.dominant_cn == "喜"
    assert r_joy.deltas["joy"] > 1.5
    assert r_joy.deltas["fear"] < 0.0
    assert r_joy.scores["joy"] > engine.baseline["joy"]

    # 3) Anger-dominant input raises anger
    r_anger = engine.score_text("凭什么这样卡背景，这也太不公平了吧，让人很烦躁！")
    assert r_anger.triggered is True
    assert r_anger.dominant == "anger"
    assert r_anger.dominant_cn == "怒"
    assert r_anger.deltas["anger"] > 0.8
    assert r_anger.qa_mapping.get("tone_mode") == "deescalate_calm_objective"

    # 4) Sadness-dominant input raises sadness
    r_sad = engine.score_text("二战失利后真的太迷茫了，整个人快崩溃了，感觉很绝望")
    assert r_sad.triggered is True
    assert r_sad.dominant == "sadness"
    assert r_sad.dominant_cn == "哀"
    assert r_sad.deltas["sadness"] > 1.5
    assert r_sad.qa_mapping.get("tone_mode") == "warm_empathetic_minimal_step"

    # 5) Negation flips token polarity ("不焦虑")
    r_neg = engine.score_text("我现在不焦虑了，心态比较稳")
    neg_imp = next((imp for imp in r_neg.token_impacts if imp.token == "焦虑"), None)
    assert neg_imp is not None and neg_imp.negated is True
    assert neg_imp.fear < 0 and neg_imp.joy > 0


def test_v1_22_1_multiturn_decay_and_state_continuity():
    engine = FourDimEmotionEngine()
    turn1 = engine.score_text("非常焦虑害怕考不上", turn_index=1)
    assert turn1.scores["fear"] > 4.0

    # Neutral follow-up two turns later naturally decays fear back toward baseline
    turn3 = engine.score_text("想查一下计算机专硕初试科目", prev_state=turn1.state, turn_index=3)
    assert turn3.scores["fear"] < turn1.scores["fear"]
    assert turn3.scores["fear"] >= engine.baseline["fear"]


def test_v1_22_1_zero_canned_openers_in_polish_and_fallback():
    class _Role:
        def __init__(self, role_id: str, cn_name: str):
            self.role_id = role_id
            self.cn_name = cn_name

    profile = StudentProfileState(
        school_tier="双非一本",
        grade="大三",
        major="计算机",
        avg_score=84.0,
        target_paths=["考研", "就业"],
    )
    engine = FourDimEmotionEngine()
    emo = engine.score_text("双非一本大三计算机，均分84，很焦虑不知道考研还是秋招").model_dump()

    for idx, (rid, cname) in enumerate(
        [
            ("PathwayStrategyAgent", "升学路径导师"),
            ("AcademicPositioningAgent", "院校与专业定位导师"),
            ("CompetencyCoachingAgent", "科研与复试导师"),
        ]
    ):
        txt, _ = build_grounded_complete_mentor_reply(
            role=_Role(rid, cname),
            query="双非一本大三计算机，均分84，对比考研211与直接秋招",
            profile=profile,
            docs_map={},
            panel_index=idx,
            panel_size=3,
            emotion_4d=emo,
        )
        for banned in BANNED_CANNED_OPENERS:
            assert banned not in txt, f"Found banned canned opener '{banned}' in fallback: {txt}"

    # Polishing segments must NEVER inject canned prefixes and must strip legacy ones if echoed
    raw_segs = [
        ReplySegment(
            speaker="PathwayStrategyAgent",
            speaker_name="升学路径导师",
            text="同学你好，先把节奏稳住，你的情况很清晰——建议先按 7:3 切分考研和秋招精力。",
            verdict="verified",
            confidence=0.9,
            evidence_refs=["KB_TEST_1"],
        ),
        ReplySegment(
            speaker="AcademicPositioningAgent",
            speaker_name="院校与专业定位导师",
            text="顺着刚才的大方向，我从更务实的门槛角度给你把细节核对清楚：先核对目标院校专业课考纲。",
            verdict="verified",
            confidence=0.9,
            evidence_refs=["KB_TEST_2"],
        ),
        ReplySegment(
            speaker="CompetencyCoachingAgent",
            speaker_name="科研与复试导师",
            text="前面已经把思路展开了，但这里我必须把话说得严肃一点：8 月底必须做一次全真复盘止损。",
            verdict="verified",
            confidence=0.9,
            evidence_refs=["KB_TEST_3"],
        ),
    ]
    packet = StudentInputPacket(utterance_id="u1", raw_message="双非大三计算机考研还是秋招")
    polished = _polish_roundtable_segments_progressive(raw_segs, packet)
    assert len(polished) == 3
    for seg in polished:
        for banned in BANNED_CANNED_OPENERS:
            assert banned not in seg.text, f"Found banned canned opener '{banned}' after polish: {seg.text}"

    # Dynamic 4D directive explicitly forbids canned openers
    directive = emotion_4d_tone_directive(emo, panel_index=0, panel_size=3)
    assert "情绪触发(惧|" in directive
    assert "禁止使用" in directive


def test_v1_22_1_api_score_4d_and_roundtable_loop_integration(tmp_path: Path):
    class _FixtureProvider:
        cost_per_1k_tokens_usd = 0.0

        def generate(self, messages, **_):
            txt = json.dumps(
                {
                    "f": "据[1]，211 计算机考研与秋招双线推进时应提前核对目标院系专业课考纲并设定阶段复盘[1]。",
                    "a": "结合你双非一本大三计算机均分84的背景，建议先按 7:3 划分主次并在 8 月底做一次进度复盘。",
                    "r": ["1"],
                },
                ensure_ascii=False,
            )
            return LLMResponse(
                text=txt,
                provider_name="fixture",
                model_id="fixture",
                confidence=0.91,
                confidence_source="token_logprob",
                usage=TokenUsage(total_tokens=90),
            )

    doc = EvidenceItem(
        evidence_id="KB_EMO_01",
        source="升学指导",
        lang="zh",
        admissions_stage="pathway",
        relevance_sim=0.92,
        student_context="考研与秋招",
        mentor_response="211 计算机考研与秋招双线推进时应提前核对目标院系专业课考纲并设定阶段复盘。",
        kb_scope="public_admissions",
        policy_year=2026,
    )
    service = DomesticMVP(
        registry=ModelRegistry({"fixture": _FixtureProvider()}, {}, "fixture"),
        retrieve=lambda q, p: [doc],
    )
    app = create_app(service=service, store=tmp_path / "test_v1_22_1.sqlite3")
    with TestClient(app) as client:
        # 1) Direct 4D scoring endpoint
        resp = client.post(
            "/api/v1/emotion/score-4d",
            json={"text": "非常焦虑，担心双非跨考计算机竞争太大考不上", "turn_index": 1},
        )
        assert resp.status_code == 200
        body = resp.json()
        assert body["model_version"] == "v1.22.1"
        assert body["dominant"] == "fear"
        assert body["dominant_cn"] == "惧"
        assert set(body["scores"].keys()) == {"joy", "anger", "sadness", "fear"}
        assert len(body["token_impacts"]) >= 2

        # 2) Roundtable loop JSON returns emotion_4d and zero canned openers
        rt = client.post(
            "/api/v1/roundtable/loop",
            headers={"X-User-Id": "u_emotion_4d"},
            json={
                "session_id": "s_emotion_4d",
                "message": "双非一本大三计算机，均分84，很担心考研211和直接秋招怎么选",
                "confirmed_profile": {
                    "school_tier": "双非一本",
                    "major": "计算机",
                    "grade": "大三",
                    "avg_score": 84.0,
                    "target_paths": ["考研", "就业"],
                },
                "mentor_ids": ["PathwayStrategyAgent", "AcademicPositioningAgent", "CompetencyCoachingAgent"],
                "max_rounds": 1,
            },
        )
        assert rt.status_code == 200
        data = rt.json()
        assert isinstance(data.get("emotion_4d"), dict)
        assert data["emotion_4d"]["dominant"] == "fear"
        assert data["emotion_4d"]["scores"]["fear"] > 2.0
        for banned in BANNED_CANNED_OPENERS:
            assert banned not in data["final_reply"]
            for seg in data["segments"]:
                assert banned not in seg["text"]

        # 3) SSE stream emits emotion_4d event
        sse = client.post(
            "/api/v1/roundtable/loop/stream",
            headers={"X-User-Id": "u_emotion_4d"},
            json={
                "session_id": "s_emotion_4d_sse",
                "message": "非常焦虑害怕考不上211计算机，也怕错过秋招",
                "confirmed_profile": {
                    "school_tier": "双非一本",
                    "major": "计算机",
                    "grade": "大三",
                    "avg_score": 84.0,
                    "target_paths": ["考研", "就业"],
                },
                "mentor_ids": ["PathwayStrategyAgent", "AcademicPositioningAgent"],
                "max_rounds": 1,
            },
        )
        assert sse.status_code == 200
        events = [line.removeprefix("event: ").strip() for line in sse.text.splitlines() if line.startswith("event: ")]
        assert "emotion_4d" in events
