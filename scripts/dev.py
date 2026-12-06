"""同时启动真实后端与 Vite，并在任一进程退出时清理另一进程。"""
from __future__ import annotations

import os
from pathlib import Path
import shutil
import signal
import subprocess
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
BACKEND = ROOT / "backend"
PYTHON = ROOT / ".venv" / ("Scripts/python.exe" if os.name == "nt" else "bin/python")
VITE = ROOT / "node_modules" / "vite" / "bin" / "vite.js"


def main() -> int:
    if not PYTHON.exists():
        print("缺少项目 Python 环境，请先按 README 创建 .venv 并安装 ./backend[dev]。", flush=True)
        return 1
    node = shutil.which("node")
    if not node or not VITE.exists():
        print("缺少 Node.js 或前端依赖，请先运行 npm ci。", flush=True)
        return 1

    env = os.environ.copy()
    env["PYTHONPATH"] = str(BACKEND / "src")
    env["PYTHONUNBUFFERED"] = "1"
    env.setdefault("COLLAB_MAS_OFFLINE_ONLY", "true")
    env.setdefault("ROUNDTABLE_LOCAL_FILES_ONLY", "false")
    env.setdefault("HF_ENDPOINT", "https://hf-mirror.com")
    env.setdefault("HF_HUB_DISABLE_XET", "1")
    env.setdefault("HF_HUB_DOWNLOAD_TIMEOUT", "60")
    env.setdefault("VITE_API_BASE_URL", "http://127.0.0.1:8000/api/v1")

    backend = subprocess.Popen([
        str(PYTHON), "-m", "uvicorn", "collab_mas.frontend_api:create_app", "--factory",
        "--host", "127.0.0.1", "--port", "8000",
    ], cwd=BACKEND, env=env)
    frontend = subprocess.Popen([
        node, str(VITE), "--host", "127.0.0.1", *sys.argv[1:],
    ], cwd=ROOT, env=env)
    processes = [backend, frontend]
    stopping = False

    def stop(*_args):
        nonlocal stopping
        if stopping:
            return
        stopping = True
        for process in reversed(processes):
            if process.poll() is None:
                process.terminate()
        for process in processes:
            if process.poll() is None:
                try:
                    process.wait(timeout=8)
                except subprocess.TimeoutExpired:
                    process.kill()
                    process.wait(timeout=3)

    signal.signal(signal.SIGINT, lambda *_: stop())
    signal.signal(signal.SIGTERM, lambda *_: stop())
    print("真实后端：http://127.0.0.1:8000/healthz", flush=True)
    print("前端即将启动；首次生成会准备本地模型，请保持网络连接。", flush=True)
    try:
        while not stopping:
            code = frontend.poll()
            if code is not None:
                stop()
                return code
            code = backend.poll()
            if code is not None:
                stop()
                return code or 1
            time.sleep(0.4)
    except KeyboardInterrupt:
        stop()
    finally:
        stop()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
