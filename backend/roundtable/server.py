"""圆桌会谈 Web 服务。启动：python roundtable/server.py  然后打开 http://127.0.0.1:7860"""
from __future__ import annotations

import json
from pathlib import Path

from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse, StreamingResponse
from pydantic import BaseModel

try:
    from .engine import RoundtableEngine, strip_private
except ImportError:  # 兼容直接运行 `python roundtable/server.py`
    from engine import RoundtableEngine, strip_private

STATIC = Path(__file__).resolve().parent / "static"
app = FastAPI(title="升学圆桌会谈")
engine = RoundtableEngine()


class TextIn(BaseModel):
    text: str


class ChatIn(BaseModel):
    text: str
    teacher_rounds: int = 1
    speakers_per_round: int | None = None


class SessionIn(BaseModel):
    text: str
    persona_ids: list[str] | None = None


def _session(sid: str):
    s = engine.sessions.get(sid)
    if not s:
        raise HTTPException(404, "会话不存在")
    return s


def _ndjson(events):
    for ev in events:
        yield json.dumps(strip_private(ev), ensure_ascii=False, default=str) + "\n"


@app.get("/")
def index():
    return FileResponse(STATIC / "index.html")


@app.get("/api/personas")
def personas():
    return [p.public() for p in engine.personas]


@app.post("/api/match")
def match(body: TextIn):
    return engine.match(body.text)


@app.post("/api/session")
def create_session(body: SessionIn):
    s = engine.create_session(body.text, body.persona_ids)
    return {
        "id": s.id,
        "anchor": s.anchor,
        "panel": [p.public() for p in s.panel],
        "supervisor": {"id": "supervisor", "weight": engine.supervisor.weight},
    }


@app.post("/api/session/{sid}/chat")
def chat(sid: str, body: ChatIn):
    s = _session(sid)

    def run():
        try:
            yield from engine.chat(
                s,
                body.text,
                teacher_rounds=body.teacher_rounds,
                speakers_per_round=body.speakers_per_round,
            )
        except Exception as exc:  # 把错误送到前端
            yield {"type": "error", "text": f"{type(exc).__name__}: {exc}"}

    return StreamingResponse(_ndjson(run()), media_type="application/x-ndjson")


@app.post("/api/session/{sid}/anchor")
def set_anchor(sid: str, body: TextIn):
    s = _session(sid)
    engine.reset_anchor(s, body.text)
    return {"anchor": s.anchor, "board": s.board, "memories": s.memories}


@app.post("/api/session/{sid}/summary")
def summary(sid: str):
    return engine.summarize(_session(sid))


@app.get("/api/session/{sid}/memory")
def memory(sid: str):
    """返回已由记忆 bot 从学生原话抽取的关键信息，便于前端调试模型链路。"""
    s = _session(sid)
    return {"items": s.memories}


if __name__ == "__main__":
    import os

    import uvicorn

    port = int(os.environ.get("ROUNDTABLE_PORT", "7860"))
    print("预热模型中……", flush=True)
    engine.llm  # 启动时加载 Qwen，避免首轮卡顿
    print(f"打开 http://127.0.0.1:{port}", flush=True)
    uvicorn.run(app, host="127.0.0.1", port=port)
