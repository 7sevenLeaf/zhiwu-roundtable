"""Regression tests for single-origin SPA serving (`ZHIWU_SERVE_FRONTEND_DIST`) and Qwen4 token caps."""
from __future__ import annotations

import json
import sys
from pathlib import Path
from types import SimpleNamespace
from typing import Any

from fastapi.testclient import TestClient

BACKEND = Path(__file__).resolve().parents[1]
if str(BACKEND) not in sys.path:
    sys.path.insert(0, str(BACKEND))

from collab_mas.collaboration.moa_layer import (  # noqa: E402
    DEFAULT_COLLAB_MAX_NEW_TOKENS,
    ensure_clean_sentence_ending,
    resolve_max_new_tokens,
)
from collab_mas.collaboration.orchestrator import CollaborationOrchestrator, SessionContext  # noqa: E402
from collab_mas.frontend_api import InterviewService, create_app  # noqa: E402
from collab_mas.models.base import LLMProvider, LLMResponse, TokenUsage  # noqa: E402
from collab_mas.models.registry import ModelRegistry  # noqa: E402


class _MinimalAdapter:
    def __init__(self) -> None:
        self.personas = [
            SimpleNamespace(**item)
            for item in json.loads((BACKEND / "roundtable" / "personas.json").read_text(encoding="utf-8"))
        ]

    def new_session(self, anchor: str, teacher_ids: list[str]) -> SimpleNamespace:
        return SimpleNamespace(anchor=anchor, teacher_ids=teacher_ids, board={"open": []}, facts=[], memories=[], log=[])

    def restore_session(self, record: Any) -> SimpleNamespace:
        return self.new_session(record.config["goal"], [r["id"] for r in record.roles if r["type"] == "teacher"])


class _RecordingProvider(LLMProvider):
    """Captures exact `max_new_tokens` passed across single_baseline, L0, L1 MoA, and L2 Refiner."""

    def __init__(self, script_fn) -> None:
        super().__init__(name="qwen_local_server", model_id="qwen4-35b-a3b-iq2s", family="qwen4_local")
        self.script_fn = script_fn
        self.recorded_max_tokens: list[tuple[str, int]] = []
        self.calls = 0

    def generate(self, messages, max_new_tokens=200, temperature=0.0, top_p=0.9, **kwargs) -> LLMResponse:
        self.calls += 1
        sys_txt = str(messages[0].get("content") or "") if messages else ""
        usr_txt = str(messages[-1].get("content") or "") if messages else ""
        if "终审综合导师" in sys_txt:
            stage = "refiner"
        elif "Candidate_X" in sys_txt or "盲审评审员" in usr_txt:
            stage = "reviewer"
        elif "审查员" in sys_txt or "批判" in sys_txt:
            stage = "skeptic"
        elif "辩护" in sys_txt:
            stage = "advocate"
        elif "多智能体导师团" in sys_txt:
            stage = "moa_proposer"
        elif "正在手机端小程序中辅导学生" in sys_txt:
            stage = "single_baseline"
        elif "你是手机端升学规划导师" in sys_txt:
            stage = "fast_path"
        else:
            stage = "other"
        self.recorded_max_tokens.append((stage, int(max_new_tokens)))
        text, conf = self.script_fn(stage, self.calls)
        return LLMResponse(
            text=text,
            provider_name=self.name,
            model_id=self.model_id,
            model_family=self.family,
            confidence=conf,
            confidence_source="heuristic",
            usage=TokenUsage(prompt_tokens=60, completion_tokens=80, total_tokens=140),
            latency_ms=10.0,
            cost_usd=0.0,
        )


def _make_fake_dist(tmp_path: Path) -> Path:
    dist = tmp_path / "dist"
    (dist / "assets").mkdir(parents=True)
    (dist / "models").mkdir(parents=True)
    (dist / "index.html").write_text(
        "<!doctype html><html><body><div id='app'>ZHIWU_SPA_OK</div></body></html>",
        encoding="utf-8",
    )
    (dist / "assets" / "app.js").write_text("console.log('zhiwu');", encoding="utf-8")
    (dist / "models" / "room.glb").write_bytes(b"glTF-binary-stub")
    (tmp_path / "secret.txt").write_text("TOP_SECRET_OUTSIDE_DIST", encoding="utf-8")
    return dist


# ---------------------------------------------------------------------------
# 1. Single-Origin SPA Serving (`ZHIWU_SERVE_FRONTEND_DIST`)
# ---------------------------------------------------------------------------


def test_single_origin_spa_serving_and_strict_api_isolation(tmp_path, monkeypatch):
    dist = _make_fake_dist(tmp_path)
    monkeypatch.setenv("ZHIWU_SERVE_FRONTEND_DIST", str(dist))

    svc = InterviewService(_MinimalAdapter(), server_db_path=tmp_path / "spa.sqlite3")
    with TestClient(create_app(svc)) as client:
        # Root serves index.html with no-cache
        root = client.get("/")
        assert root.status_code == 200
        assert "text/html" in root.headers["content-type"]
        assert "ZHIWU_SPA_OK" in root.text
        assert root.headers.get("cache-control") == "no-cache"

        # Client-side SPA routes fall back to index.html
        for route in ("/projects", "/setup", "/interview/live-abc123"):
            resp = client.get(route)
            assert resp.status_code == 200
            assert "text/html" in resp.headers["content-type"]
            assert "ZHIWU_SPA_OK" in resp.text

        # Static assets under /assets/* and /models/* serve actual files
        js_resp = client.get("/assets/app.js")
        assert js_resp.status_code == 200
        assert "console.log('zhiwu')" in js_resp.text

        glb_resp = client.get("/models/room.glb")
        assert glb_resp.status_code == 200
        assert glb_resp.content == b"glTF-binary-stub"

        # Missing static assets return 404 JSON (never HTML!)
        missing_js = client.get("/assets/does-not-exist.js")
        assert missing_js.status_code == 404
        assert "application/json" in missing_js.headers["content-type"]

        # Path traversal cannot escape dist/
        escape = client.get("/%2e%2e/secret.txt")
        assert escape.status_code == 404
        assert "TOP_SECRET_OUTSIDE_DIST" not in escape.text

        # Backend API, healthz, docs, openapi.json are NEVER shadowed!
        info = client.get("/api/v1/server/info?probe=false")
        assert info.status_code == 200
        assert "application/json" in info.headers["content-type"]
        assert info.json()["features"]["singleOriginSpa"] is True

        health = client.get("/healthz")
        assert health.status_code == 200
        assert health.json()["status"] == "ok"

        openapi = client.get("/openapi.json")
        assert openapi.status_code == 200
        assert "paths" in openapi.json()

        docs = client.get("/docs")
        assert docs.status_code == 200
        assert "Swagger" in docs.text or "swagger" in docs.text

        # Unknown /api/* and /metrics routes MUST return 404 JSON (never SPA index.html!)
        bad_api = client.get("/api/v1/nonexistent")
        assert bad_api.status_code == 404
        assert "application/json" in bad_api.headers["content-type"]
        assert "ZHIWU_SPA_OK" not in bad_api.text
        assert bad_api.json()["error"]["message"] == "Not Found"

        metrics_miss = client.get("/metrics")
        assert metrics_miss.status_code == 404
        assert "application/json" in metrics_miss.headers["content-type"]

        # Campus LAN RFC1918 origin passes CORS while public untrusted HTTP origin is rejected
        lan_cors = client.options(
            "/api/v1/catalog",
            headers={"Origin": "http://172.16.33.129:8000", "Access-Control-Request-Method": "GET"},
        )
        assert lan_cors.status_code == 200
        assert lan_cors.headers.get("access-control-allow-origin") == "http://172.16.33.129:8000"

        ext_cors = client.options(
            "/api/v1/catalog",
            headers={"Origin": "http://evil.example.com", "Access-Control-Request-Method": "GET"},
        )
        assert "access-control-allow-origin" not in ext_cors.headers


def test_spa_disabled_by_default_when_env_unset(tmp_path, monkeypatch):
    monkeypatch.delenv("ZHIWU_SERVE_FRONTEND_DIST", raising=False)
    svc = InterviewService(_MinimalAdapter(), server_db_path=tmp_path / "nospa.sqlite3")
    with TestClient(create_app(svc)) as client:
        assert client.get("/").status_code == 404
        info = client.get("/api/v1/server/info?probe=false").json()
        assert info["features"]["singleOriginSpa"] is False


# ---------------------------------------------------------------------------
# 2. Qwen4 Token Cap Upgrades & Env Controls
# ---------------------------------------------------------------------------


def test_qwen4_token_caps_and_env_overrides(monkeypatch):
    monkeypatch.delenv("COLLAB_MAS_MAX_NEW_TOKENS", raising=False)
    monkeypatch.delenv("ZHIWU_MAX_NEW_TOKENS_SCALE", raising=False)
    monkeypatch.setenv("ZHIWU_LOCAL_QWEN_BASE_URL", "http://127.0.0.1:18080/v1")

    assert resolve_max_new_tokens() == DEFAULT_COLLAB_MAX_NEW_TOKENS == 448

    # Markdown tables ending in `|` stay clean without appending stray Chinese period
    md_table = "| 院校 | 风险 |\n|---|---|\n| 华科 | 稳妥 |"
    assert ensure_clean_sentence_ending(md_table) == md_table

    def script(stage: str, call_idx: int):
        if stage == "refiner":
            return ("1. 定位清晰；2. 路径合理；3. 按月推进复习计划。", 0.92)
        if stage == "reviewer":
            return ("Candidate_A: 8 | 完整\nCandidate_B: 7 | 清晰\nCandidate_C: 6 | 可行", 0.85)
        if stage == "skeptic":
            return ("NONE", 0.85)
        if stage == "advocate":
            return ("SUSTAIN 修正事实。", 0.85)
        if stage == "fast_path":
            # Trigger Level 1 + Level 2 escalation via banned factual error so all stages run!
            return ("可以报考五本院校。", 0.90)
        if stage == "moa_proposer":
            # Keep factual flaw in L1 draft so DualModeJudge forces ConstructiveRefiner to run!
            return ("1. 计算机考研可以考虑五本院校定位；2. 对比学硕专硕成本；3. 5-8月刷完基础题。", 0.80)
        return ("1. 计算机考研按冲稳保分档；2. 对比学硕专硕成本；3. 5-8月刷完基础题。", 0.80)

    def run_all_stages() -> list[tuple[str, int]]:
        prov = _RecordingProvider(script)
        reg = ModelRegistry(
            providers={"qwen_local_server": prov},
            role_routing={},
            default_provider="qwen_local_server",
            server_mode=True,
        )
        orch = CollaborationOrchestrator(
            registry=reg,
            proposer_personas=[
                {"role_id": "P1", "cn_name": "定位导师", "focus": "定位", "memory_route": "top"},
                {"role_id": "P2", "cn_name": "路径导师", "focus": "路径", "memory_route": "con"},
                {"role_id": "P3", "cn_name": "备考导师", "focus": "备考", "memory_route": "bot"},
            ],
            skeptic_personas=[{"lens_id": "factuality", "cn_name": "事实审查员", "constraint": "事实"}],
            collab_cfg={
                "gating": {"confidence_threshold": 0.78, "consensus_threshold": 0.99, "drift_threshold": 0.50},
                "collaboration": {
                    "n_proposers": 3,
                    "max_debate_rounds": 2,
                    "max_concern_tree_depth": 1,
                    "enable_vote_first": False,
                    "enable_concern_tree": True,
                },
                "energy_pool": {"max_tokens_per_turn": 6000, "max_llm_calls_per_turn": 12},
            },
        )
        sess_base = SessionContext("s-base", "计算机考研规划")
        orch.run_turn(sess_base, "我是双非计算机大三，考研怎么规划？", mode="single_baseline")
        sess_full = SessionContext("s-full", "计算机考研规划")
        orch.run_turn(sess_full, "我是双非计算机大三，考研怎么规划？", mode="adaptive_full")
        return prov.recorded_max_tokens

    # Default Server Mode -> 448 across single_baseline, fast_path, moa_proposer, and refiner!
    calls_default = dict(run_all_stages())
    assert calls_default["single_baseline"] == 448
    assert calls_default["fast_path"] == 448
    assert calls_default["moa_proposer"] == 448
    assert calls_default["refiner"] == 448

    # Explicit COLLAB_MAS_MAX_NEW_TOKENS override
    monkeypatch.setenv("COLLAB_MAS_MAX_NEW_TOKENS", "512")
    calls_override = dict(run_all_stages())
    assert calls_override["single_baseline"] == 512
    assert calls_override["fast_path"] == 512
    assert calls_override["moa_proposer"] == 512
    assert calls_override["refiner"] == 512

    # Multiplicative ZHIWU_MAX_NEW_TOKENS_SCALE
    monkeypatch.delenv("COLLAB_MAS_MAX_NEW_TOKENS", raising=False)
    monkeypatch.setenv("ZHIWU_MAX_NEW_TOKENS_SCALE", "1.5")
    assert resolve_max_new_tokens(448) == 672
