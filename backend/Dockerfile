# syntax=docker/dockerfile:1
FROM python:3.12-slim

# 预取 E5 与 Qwen 权重，镜像自包含、可直接离线运行；设为 false 时改为挂载 HF 缓存。
ARG PRELOAD_MODELS=true

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    HF_HOME=/models \
    COLLAB_MAS_OFFLINE_ONLY=true \
    COLLAB_MAS_DATA_DIR=/data \
    COLLAB_MAS_MVP_DB=/data/runtime.sqlite3

WORKDIR /app

RUN apt-get update \
    && apt-get install -y --no-install-recommends ca-certificates \
    && rm -rf /var/lib/apt/lists/* \
    && groupadd --system app \
    && useradd --system --gid app --home-dir /app app \
    && mkdir -p /data /models \
    && chown app:app /data /models

COPY pyproject.toml README.md ./
COPY src ./src
COPY configs ./configs
COPY --chown=app:app artifacts/mvp ./artifacts/mvp

RUN python -m pip install --upgrade pip \
    && python -m pip install --index-url https://download.pytorch.org/whl/cpu torch \
    && python -m pip install -e . \
    && python -c "import json; from pathlib import Path; p=Path('configs/personas/v1_16_runtime/personas_v1_16_canonical.json'); data=json.loads(p.read_text(encoding='utf-8')); t=json.loads(Path('configs/personas/v1_16_runtime/annual_verification_refresh_table.json').read_text(encoding='utf-8')); assert len(data)==18 and all(x.get('persona_version')=='v1.16' for x in data) and len(t['rules'])==11, 'v1.16 runtime persona bundle missing or invalid'"

RUN if [ "$PRELOAD_MODELS" = "true" ]; then \
        python -c "import json; from pathlib import Path; from huggingface_hub import snapshot_download; m=json.loads(Path('artifacts/mvp/domestic/manifest.json').read_text(encoding='utf-8')); snapshot_download(m['embedding_model'], revision=m['embedding_revision']); snapshot_download('Qwen/Qwen2.5-0.5B-Instruct')" \
        && chown -R app:app /models; \
    fi

USER app

EXPOSE 8000

HEALTHCHECK --interval=30s --timeout=5s --start-period=60s --retries=3 \
    CMD python -c "import urllib.request; urllib.request.urlopen('http://127.0.0.1:8000/healthz', timeout=3)"

# SQLite 与进程内限流器均为单进程语义，生产环境保持 workers=1。
CMD ["python", "-m", "uvicorn", "collab_mas.api:create_app", "--factory", "--host", "0.0.0.0", "--port", "8000", "--workers", "1", "--timeout-graceful-shutdown", "20"]
