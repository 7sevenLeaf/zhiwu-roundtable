"""Tests for Task 1 (Backend Model API & DeepSeek) and Task 2 (Custom Rounds, Unlocked Mentors & Student Personas)."""
from __future__ import annotations

import json

from fastapi.testclient import TestClient

from collab_mas.api import create_app
from collab_mas.collaboration.mas_roundtable_v1_17 import RoundtableSupervisor, StudentInputPacket
from collab_mas.collaboration.protocols import EvidenceItem
from collab_mas.collaboration.turn_scheduler import TurnScheduler
from collab_mas.models.base import LLMResponse, TokenUsage
from collab_mas.models.openai_compat import OpenAICompatProvider
from collab_mas.models.registry import ModelRegistry
from collab_mas.mvp import DomesticMVP
from collab_mas.mvp_personas import MentorPersona
from collab_mas.persona_lab.roundtable_modes import create_roundtable_roster
from collab_mas.persona_lab.schema import Persona
from collab_mas.retrieval.web_search_bot import WebSearchAgent
from collab_mas.substrate.world_model import SharedWorldModel


def _stub_doc() -> EvidenceItem:
    return EvidenceItem(
        evidence_id="KB_TEST_01",
        source="研招网公开资料",
        lang="zh",
        admissions_stage="pathway",
        relevance_sim=0.92,
        student_context="双非计算机考研与秋招就业权衡",
        mentor_response="建议同步对比当届招生目录、报录比与秋招实习周期，保留双线止损方案。",
        kb_scope="public_admissions",
        policy_year=2026,
    )


def _make_stub_provider(name: str = "qwen_local_small", model_id: str = "Qwen/Qwen2.5-0.5B-Instruct"):
    class StubLocal:
        def __init__(self):
            self.name = name
            self.model_id = model_id
            self.family = "qwen2.5"
            self.cost_per_1k_tokens_usd = 0.0
            self.calls = 0

        def generate(self, messages, **_):
            self.calls += 1
            txt = json.dumps(
                {
                    "f": "据[1]，建议同步对比当届招生目录与秋招实习周期[1]。",
                    "a": f"（第{self.calls}次发言）结合你双非一本计算机大三背景，建议制定每周双线止损计划并核对目标院校目录。",
                    "r": ["1"],
                },
                ensure_ascii=False,
            )
            return LLMResponse(
                text=txt,
                provider_name=self.name,
                model_id=self.model_id,
                confidence=0.90,
                confidence_source="token_logprob",
                usage=TokenUsage(total_tokens=90),
            )

    return StubLocal()


def test_deepseek_loads_with_key_only_default_base_url(monkeypatch):
    """Setting only DEEPSEEK_API_KEY (without DEEPSEEK_BASE_URL) auto-activates DeepSeek Flash with official default URL."""
    monkeypatch.setenv("COLLAB_MAS_OFFLINE_ONLY", "false")
    monkeypatch.setenv("DEEPSEEK_API_KEY", "sk-test-deepseek-12345678")
    monkeypatch.delenv("DEEPSEEK_BASE_URL", raising=False)
    monkeypatch.delenv("DEEPSEEK_MODEL", raising=False)
    monkeypatch.delenv("QWEN_API_KEY", raising=False)
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)

    registry = ModelRegistry.from_yaml("configs/models.yaml")
    assert "deepseek_chat" in registry.providers
    ds = registry.providers["deepseek_chat"]
    assert isinstance(ds, OpenAICompatProvider)
    assert ds.base_url == "https://api.deepseek.com/v1"
    assert ds.model_id == "deepseek-flash"
    assert registry.for_role("mvp_generator").name == "deepseek_chat"


def test_backend_model_api_deepseek_configure_test_switch_and_stream(tmp_path, monkeypatch):
    """End-to-end test of /api/v1/models/* endpoints + DeepSeek invocation without leaking raw API keys."""
    stub_local = _make_stub_provider()
    registry = ModelRegistry({"qwen_local_small": stub_local}, {}, "qwen_local_small")
    service = DomesticMVP(registry=registry, retrieve=lambda q, p: [_stub_doc()])
    app = create_app(service=service, store=tmp_path / "models.sqlite3")
    headers = {"X-User-Id": "u_mobile_test"}

    posted_requests: list[dict] = []

    def fake_post(url, *, headers, json, timeout, stream=False):  # noqa: A002
        posted_requests.append({"url": url, "auth": headers["Authorization"], "json": json, "stream": stream})

        class FakeResp:
            def __enter__(self):
                return self

            def __exit__(self, *args):
                return False

            def raise_for_status(self):
                pass

            def json(self):
                return {
                    "choices": [{"message": {"content": "OK，DeepSeek 连接正常，建议结合当届招生简章对比考研与秋招。"}}],
                    "usage": {"prompt_tokens": 20, "completion_tokens": 25, "total_tokens": 45},
                }

            def iter_lines(self, decode_unicode=True):
                chunks = [
                    'data: {"choices":[{"delta":{"content":"结合你双非一本计算机背景，"}}]}',
                    'data: {"choices":[{"delta":{"content":"建议先核对目标院校当届招生简章并同步投递保底实习。"}}]}',
                    "data: [DONE]",
                ]
                yield from chunks

        return FakeResp()

    monkeypatch.setattr("collab_mas.models.openai_compat.requests.post", fake_post)

    with TestClient(app) as client:
        # 1) Initial provider list shows DeepSeek templates ready to configure
        r_list = client.get("/api/v1/models/providers")
        assert r_list.status_code == 200
        data = r_list.json()
        assert data["active_provider"] == "qwen_local_small"
        names = [p["name"] for p in data["providers"]]
        assert "deepseek_chat" in names

        # 2) Test ad-hoc DeepSeek connectivity before saving
        r_test = client.post(
            "/api/v1/models/test",
            headers=headers,
            json={
                "provider_name": "deepseek_chat",
                "api_key": "sk-live-secret-987654",
                "base_url": "https://api.deepseek.com/v1",
                "model_id": "deepseek-chat",
            },
        )
        assert r_test.status_code == 200
        assert r_test.json()["ok"] is True
        assert "OK" in r_test.json()["sample_reply"]

        # 3) Configure & activate DeepSeek via dedicated endpoint (masks API key in response!)
        r_ds = client.post(
            "/api/v1/models/providers/deepseek",
            headers=headers,
            json={
                "api_key": "sk-live-secret-987654",
                "model_id": "deepseek-chat",
                "base_url": "https://api.deepseek.com/v1",
                "activate": True,
                "override_all_roles": True,
            },
        )
        assert r_ds.status_code == 200
        ds_body = r_ds.json()
        assert ds_body["provider"]["active"] is True
        assert ds_body["provider"]["api_key_masked"] == "sk-l***7654"
        assert "sk-live-secret-987654" not in json.dumps(ds_body)

        # 4) /healthz reflects active DeepSeek cloud model
        r_hz = client.get("/healthz")
        assert r_hz.status_code == 200
        assert r_hz.json()["active_provider"] == "deepseek_chat"
        assert r_hz.json()["active_model_id"] == "deepseek-chat"
        assert r_hz.json()["is_cloud_model"] is True

        # 5) Roundtable loop now routes EVERY mentor through DeepSeek!
        posted_requests.clear()
        r_loop = client.post(
            "/api/v1/roundtable/loop",
            headers=headers,
            json={
                "session_id": "s_ds",
                "message": "双非一本大三计算机，均分84，想对比考研211与直接秋招就业的风险与时间分配。",
                "mentor_ids": ["AcademicPositioningAgent", "PathwayStrategyAgent", "CompetencyCoachingAgent"],
                "max_rounds": 1,
            },
        )
        assert r_loop.status_code == 200
        loop_data = r_loop.json()
        assert loop_data["active_model"]["provider_name"] == "deepseek_chat"
        assert len(posted_requests) >= 3
        assert all(req["url"] == "https://api.deepseek.com/v1/chat/completions" for req in posted_requests)

        # 6) Switch back to local Qwen at runtime
        r_sw = client.post(
            "/api/v1/models/active",
            headers=headers,
            json={"provider_name": "qwen_local_small", "override_all_roles": True},
        )
        assert r_sw.status_code == 200
        assert r_sw.json()["active_provider"] == "qwen_local_small"


def test_unlocked_ten_mentors_ten_students_and_custom_rounds(tmp_path):
    """Task 2: If there are 10 personas, all 10 mentors & all 10 students can join, plus custom rounds > 4."""
    # A) Unit verification: 10 synthetic mentors in RoundtableSupervisor.plan_panel -> ALL 10 preserved!
    ten_mentors = [
        MentorPersona(
            role_id=f"Mentor_{i:02d}",
            cn_name=f"第{i}位导师",
            focus="升学路径与规划对比",
            memory_route="con",
            radar_scores={"pathway": 90},
            allowed_topics=["pathway"],
            blocked_topics=["foreign", "integrity"],
            knowledge_boundary=["不承诺录取结果"],
        )
        for i in range(1, 11)
    ]
    ten_ids = [m.role_id for m in ten_mentors]
    world = SharedWorldModel(session_id="ten_test", mentor_ids=ten_ids)
    packet = StudentInputPacket(utterance_id="U1", raw_message="考研与就业权衡", topic="pathway", effective_query="考研与就业权衡")
    panel, _ = RoundtableSupervisor().plan_panel(packet, ten_mentors, world, TurnScheduler(), scheduler_mode="fixed")
    assert len(panel) == 10
    assert [m.role_id for m in panel] == ten_ids

    # B) Unit verification: 10 synthetic students x 10 synthetic mentors in create_roundtable_roster -> ALL 10 preserved!
    ten_stu = [
        Persona(persona_id=f"STU_{i:02d}", cluster_id=0, seed=i, role="student", synthetic_name=f"学生{i}", schema_fields=["stage_goal"], fields={"stage_goal": "考研"})
        for i in range(1, 11)
    ]
    ten_tea = [
        Persona(persona_id=f"TCH_{i:02d}", cluster_id=0, seed=i, role="teacher", synthetic_name=f"导师{i}", schema_fields=["style"], fields={"style": "客观"})
        for i in range(1, 11)
    ]
    roster = create_roundtable_roster(ten_stu, ten_tea, [p.persona_id for p in ten_stu], [p.persona_id for p in ten_tea])
    assert len(roster["students"]) == 10
    assert len(roster["mentors"]) == 10
    assert roster["caps"]["unlimited"] is True

    # C) End-to-end API verification: ALL 9 backend mentors (4 core + 5 curated), ALL 8 student personas, custom 6 rounds!
    stub = _make_stub_provider()
    service = DomesticMVP(registry=ModelRegistry({"qwen_local_small": stub}, {}, "qwen_local_small"), retrieve=lambda q, p: [_stub_doc()])
    app = create_app(service=service, store=tmp_path / "unlocked.sqlite3")
    headers = {"X-User-Id": "u_unlocked"}

    with TestClient(app) as client:
        # /api/v1/mentors exposes all 9 selectable mentors (4 core + 5 curated)
        r_m = client.get("/api/v1/mentors")
        assert r_m.status_code == 200
        mentors_payload = r_m.json()
        assert mentors_payload["unlimited"] is True
        assert mentors_payload["count"] == 9
        all_mentor_ids = [m["role_id"] for m in mentors_payload["mentors"]]

        # /api/v1/personas/cards exposes all 8 students & 5 curated teachers with unlimited=True
        cards = client.get("/api/v1/personas/cards").json()
        all_student_ids = [c["persona_id"] for c in cards["student_cards"]]
        all_curated_mentor_ids = [c["persona_id"] for c in cards["mentor_cards"]]
        assert len(all_student_ids) == 8
        assert len(all_curated_mentor_ids) == 5

        # Roundtable loop with ALL 9 mentors + ALL 8 student personas + custom 6 rounds (strict_rounds=True)!
        r_loop = client.post(
            "/api/v1/roundtable/loop",
            headers=headers,
            json={
                "session_id": "s_full_9m_8s_6r",
                "message": "双非一本大三计算机，均分84，想对比考研211与直接秋招就业的风险与时间分配。",
                "mentor_ids": all_mentor_ids,
                "student_persona_ids": all_student_ids,
                "max_rounds": 6,
                "strict_rounds": True,
                "scheduler_mode": "fixed",
            },
        )
        assert r_loop.status_code == 200
        res = r_loop.json()
        assert res["rounds_executed"] == 6
        assert len(res["roundtable_v1_17"]["panel_roles"]) == 9
        assert len(res["student_personas"]) == 8

        # Bystander roundtable with ALL 8 students x ALL 5 curated mentors x custom 5 rounds!
        r_by = client.post(
            "/api/v1/roundtable/bystander",
            headers=headers,
            json={
                "student_ids": all_student_ids,
                "mentor_ids": all_curated_mentor_ids,
                "topic": "考研与就业路径权衡",
                "rounds": 5,
            },
        )
        assert r_by.status_code == 200
        by = r_by.json()
        assert len(by["sessions"]) == 8
        assert len(by["participants"]["mentors"]) == 5
        assert by["rounds_requested"] == 5
        # 5 rounds * (1 student + 5 mentors) = 30 turns per student session
        assert len(by["sessions"][0]["turns"]) == 30

        # Built-in demo UI exposes DeepSeek & custom rounds controls
        r_ui = client.get("/")
        assert r_ui.status_code == 200
        assert "DeepSeek" in r_ui.text and "rtRounds" in r_ui.text and "selectAll" in r_ui.text


def test_mode1_local_free_uses_3b_and_guards_cloud_without_key(tmp_path, monkeypatch):
    """Mode 1 (local_free): explicitly uses local 3B model and requires no cloud API key."""
    monkeypatch.setenv("COLLAB_MAS_OFFLINE_ONLY", "true")
    monkeypatch.delenv("DEEPSEEK_API_KEY", raising=False)
    monkeypatch.delenv("QWEN_API_KEY", raising=False)
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)

    registry = ModelRegistry.from_yaml("configs/models.yaml")
    assert "qwen_local_3b" in registry.providers
    service = DomesticMVP(registry=registry, retrieve=lambda q, p: [_stub_doc()])
    app = create_app(service=service, store=tmp_path / "mode1.sqlite3")
    headers = {"X-User-Id": "u_mode1"}

    with TestClient(app) as client:
        # Activate Mode 1 explicitly -> picks qwen_local_3b (local 3B model)
        r_m1 = client.post("/api/v1/models/mode", headers=headers, json={"mode": "local_free"})
        assert r_m1.status_code == 200
        m1 = r_m1.json()
        assert m1["runtime_mode"] == "local_free"
        assert m1["active_provider"] == "qwen_local_3b"
        assert m1["all_bots_cloud_wired"] is False
        expected_mentor_mode = "local_3b" if m1["local_3b_available"] else "local_small"
        assert m1["bot_bindings"]["mentors"]["mode"] == expected_mentor_mode
        assert m1["bot_bindings"]["supervisor"]["mode"] == "local_rules"
        assert m1["bot_bindings"]["search_bot"]["mode"] == "local_rules"
        assert m1["bot_bindings"]["summary_bot"]["mode"] == "local_rules"
        if m1["local_3b_available"]:
            assert "3B" in m1["active_model_id"]

        # Attempting Mode 2 without any API key returns 422 cleanly
        r_fail = client.post("/api/v1/models/mode", headers=headers, json={"mode": "cloud_api"})
        assert r_fail.status_code == 422


def test_mode2_cloud_api_wires_all_bots_supervisor_search_summary_followup_mentors(tmp_path, monkeypatch):
    """Mode 2 (cloud_api): verifies DeepSeek API actually drives Mentors, Supervisor, SearchBot, SummaryBot & FollowUpBot."""
    stub_local = _make_stub_provider("qwen_local_3b", "models/Qwen2.5-3B-Instruct")
    registry = ModelRegistry({"qwen_local_3b": stub_local}, {}, "qwen_local_3b")
    service = DomesticMVP(registry=registry, retrieve=lambda q, p: [_stub_doc()])
    # Deterministic custom search backend so WebSearchAgent executes both LLM query planning & LLM webpage summary offline!
    service.web_search_bot = WebSearchAgent(
        enabled=True,
        search_backend=lambda q, _n, _t: [
            {
                "title": "南京大学计算机学院硕士招生简章与复试线说明",
                "url": "https://cs.nju.edu.cn/admissions/2026",
                "snippet": "南京大学计算机专硕初试统考408，复试注重机试算法与科研项目经历，请以当届官网公告为准。",
            }
        ],
    )
    app = create_app(service=service, store=tmp_path / "mode2_all_bots.sqlite3")
    headers = {"X-User-Id": "u_mode2_all"}

    called_roles: list[str] = []

    def fake_post(url, *, headers, json, timeout, stream=False):  # noqa: A002
        sys_txt = (json.get("messages") or [{}])[0].get("content", "")
        if "联网检索规划助手" in sys_txt:
            called_roles.append("search_bot_query")
            content = '["南京大学 计算机专硕 408 复试线", "南京大学 计算机 招生简章"]'
        elif "联网资料总结 Bot" in sys_txt:
            called_roles.append("search_bot_summary")
            content = '{"headline":"已精读南京大学官网招生要点：","items":[{"point":"408与复试要求","quote":"初试统考408，复试注重机试与项目经历。","source_id":"WEB_1"}]}'
        elif "行政秘书总结 Bot" in sys_txt:
            called_roles.append("summary_bot_secretary")
            content = "本轮导师围绕南京大学计算机专硕408备考与复试机试达成共识，建议先夯实408基础并核对当届官网简章。"
        elif "收敛监管者" in sys_txt and "总控收敛监管者" not in sys_txt:
            called_roles.append("supervisor_converge")
            content = '{"action":"CONVERGE_SYNTHESIZE","rationale":"三位导师已从定位、路径与复试角度充分互补且无分歧，满足收敛条件。","next_round_directive":""}'
        elif "总控收敛监管者" in sys_txt:
            called_roles.append("supervisor_synthesis")
            content = "综合三位导师建议：先按当届南京大学官网目录锁定408复习节奏，同时在寒暑假补齐机试算法与核心项目经历。"
        elif "幕后总结与追问推荐 Bot" in sys_txt:
            called_roles.append("followup_bot")
            content = '{"context_summary":"已梳理南京大学计算机专硕408与复试要点。","suggestions":["南京大学计算机专硕近三年复试机试难度如何准备？","双非背景冲南京大学408每天时间怎么分配更稳妥？","有哪些适合保底的江浙沪211计算机院校推荐？"]}'
        elif "你是智晤升学圆桌的【" in sys_txt:
            called_roles.append("mentor_agent")
            content = "结合你双非一本计算机大三背景，冲南京大学计算机专硕408竞争较激烈，建议先按当届官网招生目录核对科目要求，同时同步准备一所稳妥的211院校作为梯度保底。"
        elif "情绪" in sys_txt and "JSON" in sys_txt:
            called_roles.append("emotion_judge")
            content = '{"kind":"neutral","delta":0.0,"category":"normal","reason":"正常咨询"}'
        else:
            called_roles.append("other")
            content = "结合你双非一本计算机大三背景，建议先核对目标院校当届招生目录。"

        class FakeResp:
            def __enter__(self):
                return self

            def __exit__(self, *args):
                return False

            def raise_for_status(self):
                pass

            def json(self):
                return {
                    "choices": [{"message": {"content": content}}],
                    "usage": {"prompt_tokens": 30, "completion_tokens": 30, "total_tokens": 60},
                }

            def iter_lines(self, decode_unicode=True):
                yield f'data: {{"choices":[{{"delta":{{"content":{content!r}}}}}]}}'.replace("'", '"')
                yield "data: [DONE]"

        # Use proper json.dumps for SSE delta chunk
        sse_chunk = f"data: {json_module.dumps({'choices': [{'delta': {'content': content}}]}, ensure_ascii=False)}"

        class CleanFakeResp(FakeResp):
            def iter_lines(self, decode_unicode=True):
                yield sse_chunk
                yield "data: [DONE]"

        return CleanFakeResp()

    import json as json_module

    monkeypatch.setattr("collab_mas.models.openai_compat.requests.post", fake_post)

    with TestClient(app) as client:
        # Enable Mode 2 with DeepSeek in a single call
        r_m2 = client.post(
            "/api/v1/models/mode",
            headers=headers,
            json={
                "mode": "cloud_api",
                "provider_name": "deepseek_chat",
                "api_key": "sk-mode2-allbots-9999",
                "base_url": "https://api.deepseek.com/v1",
                "model_id": "deepseek-chat",
            },
        )
        assert r_m2.status_code == 200
        m2 = r_m2.json()
        assert m2["runtime_mode"] == "cloud_api"
        assert m2["all_bots_cloud_wired"] is True
        for bot_key in ("mentors", "supervisor", "search_bot", "summary_bot", "followup_bot", "emotion_judge", "reviewer"):
            assert m2["bot_bindings"][bot_key]["is_cloud"] is True
            assert m2["bot_bindings"][bot_key]["model_id"] == "deepseek-chat"

        # Execute full roundtable loop and verify EVERY bot actually invoked DeepSeek!
        r_loop = client.post(
            "/api/v1/roundtable/loop",
            headers=headers,
            json={
                "session_id": "s_mode2_all",
                "message": "我是双非一本大三计算机，均分84，想考南京大学计算机专硕408，怎么规划复习和保底？",
                "mentor_ids": ["AcademicPositioningAgent", "PathwayStrategyAgent", "CompetencyCoachingAgent"],
                "max_rounds": 1,
            },
        )
        assert r_loop.status_code == 200
        out = r_loop.json()
        assert out["runtime_mode"] == "cloud_api"
        assert out["supervisor_synthesis"]
        assert out["bot_llm_trace"]["supervisor"]["llm_called"] is True
        assert out["bot_llm_trace"]["search_bot"]["llm_called"] is True
        assert out["bot_llm_trace"]["summary_bot"]["llm_called"] is True
        assert out["bot_llm_trace"]["followup_bot"]["llm_called"] is True
        assert "search_bot_query" in called_roles
        assert "search_bot_summary" in called_roles
        assert "mentor_agent" in called_roles
        assert "summary_bot_secretary" in called_roles
        assert "supervisor_converge" in called_roles
        assert "supervisor_synthesis" in called_roles
        assert "followup_bot" in called_roles


def test_settings_relay_api_add_discover_and_delete(tmp_path, monkeypatch):
    """Settings modal backend: add any third-party relay API (auto-normalizing /chat/completions), discover models, delete."""
    stub_local = _make_stub_provider("qwen_local_3b", "models/Qwen2.5-3B-Instruct")
    registry = ModelRegistry({"qwen_local_3b": stub_local}, {}, "qwen_local_3b")
    service = DomesticMVP(registry=registry, retrieve=lambda q, p: [_stub_doc()])
    app = create_app(service=service, store=tmp_path / "relay.sqlite3")
    headers = {"X-User-Id": "u_relay"}

    def fake_get(url, *, headers, timeout):
        assert url == "https://relay.example.invalid/v1/models"
        assert headers["Authorization"] == "Bearer sk-relay-demo-1234"

        class FakeGetResp:
            def raise_for_status(self):
                pass

            def json(self):
                return {"data": [{"id": "deepseek-flash"}, {"id": "gpt-4o-mini"}, {"id": "gemini-2.5-flash"}]}

        return FakeGetResp()

    monkeypatch.setattr("collab_mas.models.openai_compat.requests.get", fake_get)

    with TestClient(app) as client:
        # 1) Add a custom third-party relay API with a pasted /chat/completions suffix
        r_add = client.post(
            "/api/v1/models/providers",
            headers=headers,
            json={
                "provider_name": "oneapi_relay",
                "label": "我的中转站",
                "api_type": "relay",
                "base_url": "https://relay.example.invalid/v1/chat/completions",
                "api_key": "sk-relay-demo-1234",
                "model_id": "gemini-2.5-flash",
                "activate": True,
                "override_all_roles": True,
            },
        )
        assert r_add.status_code == 200
        added = r_add.json()["provider"]
        assert added["base_url"] == "https://relay.example.invalid/v1"
        assert added["api_type"] == "relay"
        assert added["active"] is True

        # 2) Discover remote models from the relay endpoint
        r_rem = client.post(
            "/api/v1/models/remote-models",
            headers=headers,
            json={"provider_name": "oneapi_relay"},
        )
        assert r_rem.status_code == 200
        assert r_rem.json()["ok"] is True
        assert "gemini-2.5-flash" in r_rem.json()["models"]

        # 3) Delete the custom relay API -> cleanly falls back to local 3B (Mode 1)
        r_del = client.delete("/api/v1/models/providers/oneapi_relay", headers=headers)
        assert r_del.status_code == 200
        assert r_del.json()["registry"]["runtime_mode"] == "local_free"
        assert r_del.json()["registry"]["active_provider"] == "qwen_local_3b"


def test_dynamic_add_update_delete_roles_across_all_modes(tmp_path):
    """Architecture upgrade: dynamically add new mentor & student roles at runtime and use them immediately everywhere."""
    stub = _make_stub_provider()
    service = DomesticMVP(registry=ModelRegistry({"qwen_local_small": stub}, {}, "qwen_local_small"), retrieve=lambda q, p: [_stub_doc()])
    app = create_app(service=service, store=tmp_path / "dyn_roles.sqlite3")
    headers = {"X-User-Id": "u_dyn_roles"}

    with TestClient(app) as client:
        # Baseline counts
        assert client.get("/api/v1/mentors").json()["count"] == 9
        base_cards = client.get("/api/v1/personas/cards").json()
        assert len(base_cards["student_cards"]) == 8
        assert len(base_cards["mentor_cards"]) == 5

        # 1) Dynamically add a brand-new mentor role
        r_m = client.post(
            "/api/v1/personas",
            headers=headers,
            json={
                "role": "teacher",
                "name": "张教授 · AI顶会科研",
                "cluster_name": "人工智能科研与直博规划",
                "focus": "专注顶会论文写作、夏令营套磁与直博评估",
                "speaking_style": "犀利务实，直指科研短板",
                "knowledge_boundary": ["不承诺录取结果", "不代写论文"],
            },
        )
        assert r_m.status_code == 200
        new_mentor_id = r_m.json()["persona_id"]
        assert client.get("/api/v1/mentors").json()["count"] == 10
        assert len(client.get("/api/v1/personas/cards").json()["mentor_cards"]) == 6

        # 2) Dynamically add a brand-new student role
        r_s = client.post(
            "/api/v1/personas",
            headers=headers,
            json={
                "role": "student",
                "name": "王明 · 跨考人工智能",
                "cluster_name": "跨考AI与秋招保底",
                "focus": "跨考985人工智能专硕并保留算法岗保底",
                "speaking_style": "务实高效，关注量化时间线",
                "fields": {
                    "age_grade": "大三",
                    "major_background": "数学与应用数学",
                    "origin_tier": "211",
                    "stage_goal": "跨考人工智能专硕",
                },
            },
        )
        assert r_s.status_code == 200
        new_student_id = r_s.json()["persona_id"]
        assert len(client.get("/api/v1/personas/cards").json()["student_cards"]) == 9

        # 3) Immediately use BOTH newly added roles in live Roundtable Loop (all 10 mentors + new student!)
        all_10_mentors = [m["role_id"] for m in client.get("/api/v1/mentors").json()["mentors"]]
        assert len(all_10_mentors) == 10 and new_mentor_id in all_10_mentors
        r_loop = client.post(
            "/api/v1/roundtable/loop",
            headers=headers,
            json={
                "session_id": "s_dyn_10m",
                "message": "我是211数学大三，均分86，想跨考985人工智能专硕同时对比直博与秋招就业保底，怎么规划？",
                "mentor_ids": all_10_mentors,
                "student_persona_ids": [new_student_id],
                "max_rounds": 1,
                "scheduler_mode": "fixed",
            },
        )
        assert r_loop.status_code == 200
        assert len(r_loop.json()["roundtable_v1_17"]["panel_roles"]) == 10
        assert new_mentor_id in r_loop.json()["roundtable_v1_17"]["panel_roles"]
        assert r_loop.json()["student_personas"][0]["persona_id"] == new_student_id

        # 4) Immediately use BOTH newly added roles in Bystander Roundtable & Growth Simulation
        r_by = client.post(
            "/api/v1/roundtable/bystander",
            headers=headers,
            json={"student_ids": [new_student_id], "mentor_ids": [new_mentor_id], "topic": "跨考人工智能与直博权衡", "rounds": 2},
        )
        assert r_by.status_code == 200
        assert r_by.json()["sessions"][0]["student_id"] == new_student_id
        assert r_by.json()["participants"]["mentors"][0]["persona_id"] == new_mentor_id

        r_gr = client.post(
            "/api/v1/personas/growth",
            headers=headers,
            json={"persona_id": new_student_id, "start_year": 2026, "years": 2},
        )
        assert r_gr.status_code == 200
        assert len(r_gr.json()["snapshots"]) == 2

        # 5) Update & Delete custom roles cleanly; built-in roles remain protected (422)
        r_upd = client.patch(f"/api/v1/personas/{new_mentor_id}", headers=headers, json={"name": "张教授 · 大模型科研"})
        assert r_upd.status_code == 200
        assert any(m["cn_name"] == "张教授 · 大模型科研" for m in r_upd.json()["mentors"])

        assert client.delete("/api/v1/personas/STU0-01", headers=headers).status_code == 422
        assert client.delete(f"/api/v1/personas/{new_mentor_id}", headers=headers).status_code == 200
        assert client.delete(f"/api/v1/personas/{new_student_id}", headers=headers).status_code == 200
        assert client.get("/api/v1/mentors").json()["count"] == 9
        assert len(client.get("/api/v1/personas/cards").json()["student_cards"]) == 8



