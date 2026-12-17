"""对正在运行的真实服务执行端到端冒烟验收，不使用任何模型替身。"""
from __future__ import annotations

import argparse
import json
import time
from urllib.error import HTTPError
from urllib.request import Request, urlopen


def call(base, path, *, method="GET", body=None, token=None, key=None):
    headers = {"Accept": "application/json"}
    data = None
    if body is not None:
        data = json.dumps(body, ensure_ascii=False).encode("utf-8")
        headers["Content-Type"] = "application/json"
    if token:
        headers["Authorization"] = f"Bearer {token}"
    if key:
        headers["Idempotency-Key"] = key
    try:
        with urlopen(Request(base + path, data=data, headers=headers, method=method), timeout=15) as response:
            return response.status, json.loads(response.read().decode("utf-8"))
    except HTTPError as error:
        detail = error.read().decode("utf-8", errors="replace")
        raise RuntimeError(f"{method} {path} -> {error.code}: {detail}") from error


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--base", default="http://127.0.0.1:8000/api/v1")
    parser.add_argument("--turns", type=int, choices=range(2, 9), default=4, help="讨论轮次预算")
    parser.add_argument("--timeout", type=int, default=1800)
    args = parser.parse_args()
    base = args.base.rstrip("/")

    status, access = call(base, "/access-sessions", method="POST", body={})
    assert status == 201 and access["accessToken"]
    token = access["accessToken"]
    _, catalog = call(base, "/catalog")
    student_id = next(role["id"] for role in catalog["roles"] if role["type"] == "student")
    teacher_ids = [role["id"] for role in catalog["roles"] if role["type"] == "teacher"][:2]
    assert len(teacher_ids) >= 1
    role_ids = [student_id, *teacher_ids]
    payload = {
        "config": {
            "major": "软件工程", "grade": 2,
            "goal": "每周时间有限，比较科研入门和工程实践该怎么选",
            "weeklyHours": 8, "maxTurns": args.turns,
            "courses": ["数据结构", "操作系统"],
            "background": "完成过课程项目，希望获得可执行的阶段建议。",
            "constraints": ["周中时间较零散"],
        },
        "roleIds": role_ids,
    }
    _, snapshot = call(base, "/sessions", method="POST", body=payload, token=token,
                       key=f"real-smoke-{time.time_ns()}")
    session_id = snapshot["id"]
    print(f"已创建真实场次：{session_id}", flush=True)
    deadline = time.monotonic() + args.timeout
    last_version = 0
    while time.monotonic() < deadline:
        _, snapshot = call(base, f"/sessions/{session_id}", token=token)
        if snapshot["version"] != last_version:
            print(f"状态={snapshot['status']} 阶段={snapshot['stage']} "
                  f"已完成轮次={snapshot['progress'].get('completedRounds', 0)}/{args.turns} "
                  f"发言数={len(snapshot['turns'])} 版本={snapshot['version']}", flush=True)
            last_version = snapshot["version"]
        if snapshot["status"] == "failed":
            raise RuntimeError(f"真实生成失败：{snapshot['failure']}")
        if snapshot["status"] == "completed":
            break
        time.sleep(2)
    else:
        raise TimeoutError("真实访谈未在限定时间内完成")

    turns = snapshot["turns"]
    completed_rounds = snapshot["progress"]["completedRounds"]
    assert 1 <= completed_rounds <= args.turns and completed_rounds <= len(turns)
    if snapshot["endReason"] == "turn_limit":
        assert completed_rounds == args.turns
        assert snapshot["progress"]["remainingTurns"] == 0
    assert [turn["seq"] for turn in turns] == list(range(1, len(turns) + 1))
    assert all(turn["text"].strip() for turn in snapshot["turns"])
    _, result = call(base, f"/sessions/{session_id}/result", token=token)
    assert result["recommendations"]
    assert result["openQuestions"] == snapshot["progress"]["openQuestions"]
    for evidence in result["evidenceIndex"]:
        call(base, f"/sessions/{session_id}/evidence/{evidence['id']}", token=token)
    _, exported = call(base, f"/sessions/{session_id}/export", token=token)
    assert exported["session"]["id"] == session_id
    assert exported["turns"] == turns
    assert exported["result"] == result
    print(json.dumps({
        "ok": True, "sessionId": session_id, "turns": len(snapshot["turns"]),
        "recommendations": len(result["recommendations"]), "evidence": len(result["evidenceIndex"]),
        "speakers": sorted({turn["roleId"] for turn in snapshot["turns"]}),
    }, ensure_ascii=False, indent=2), flush=True)


if __name__ == "__main__":
    main()
