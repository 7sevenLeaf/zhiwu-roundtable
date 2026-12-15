"""Mobile Speech-to-Text (ASR) router for `zhiwu-roundtable` mobile clients.

Supports three upload formats with ZERO extra runtime dependencies (no python-multipart required):
  1. `multipart/form-data` (`file` field + optional `language` / `prompt`)
  2. Raw audio binary (`audio/mp4`, `audio/m4a`, `audio/mpeg`, `audio/wav`, `audio/webm`, `audio/ogg`, `application/octet-stream`)
  3. JSON payload (`{"audioBase64": "...", "filename": "voice.m4a", "mimeType": "audio/mp4", "language": "zh"}`)

Proxies to any OpenAI-compatible `/audio/transcriptions` endpoint (Whisper, SiliconFlow SenseVoice,
DashScope OpenAI-compat, Groq Whisper, or self-hosted Faster-Whisper) configured via:
  - `COLLAB_MAS_ASR_BASE_URL` (fallback: `OPENAI_BASE_URL` / `https://api.openai.com/v1`)
  - `COLLAB_MAS_ASR_API_KEY`  (fallback: `OPENAI_API_KEY`)
  - `COLLAB_MAS_ASR_MODEL`    (default: `whisper-1`)
"""
from __future__ import annotations

import base64
import binascii
import json
import os
import time
from email.parser import BytesParser
from email.policy import default as email_default_policy
from pathlib import Path
from typing import Any

import requests
from fastapi import APIRouter, Request
from fastapi.responses import JSONResponse

from .models.openai_compat import validate_outbound_base_url
from .ops import request_id_var

MAX_AUDIO_BYTES = 15 * 1024 * 1024  # 15 MB
ALLOWED_AUDIO_EXTENSIONS = (".m4a", ".mp3", ".wav", ".webm", ".ogg", ".aac", ".flac", ".mp4")
MIME_TO_EXT = {
    "audio/mp4": ".m4a",
    "audio/x-m4a": ".m4a",
    "audio/m4a": ".m4a",
    "audio/mpeg": ".mp3",
    "audio/mp3": ".mp3",
    "audio/wav": ".wav",
    "audio/x-wav": ".wav",
    "audio/webm": ".webm",
    "audio/ogg": ".ogg",
    "audio/aac": ".aac",
    "audio/flac": ".flac",
}


def _speech_error(status_code: int, code: str, message: str, extra: dict[str, Any] | None = None) -> JSONResponse:
    rid = request_id_var.get()
    err_obj: dict[str, Any] = {"code": code, "message": message, "requestId": rid}
    if extra:
        err_obj.update(extra)
    return JSONResponse(
        status_code=status_code,
        content={
            "code": code.lower(),
            "detail": message,
            "request_id": rid,
            "error": err_obj,
        },
    )


def _resolve_asr_config() -> dict[str, str]:
    api_key = (os.environ.get("COLLAB_MAS_ASR_API_KEY") or os.environ.get("OPENAI_API_KEY") or "").strip()
    base_url = (
        os.environ.get("COLLAB_MAS_ASR_BASE_URL")
        or os.environ.get("OPENAI_BASE_URL")
        or "https://api.openai.com/v1"
    ).strip()
    model = (os.environ.get("COLLAB_MAS_ASR_MODEL") or "whisper-1").strip()
    provider = "custom_asr" if os.environ.get("COLLAB_MAS_ASR_API_KEY") else ("openai_whisper" if api_key else "unconfigured")
    return {
        "api_key": api_key,
        "base_url": base_url,
        "model": model,
        "provider": provider,
    }


def _parse_multipart_audio(content_type: str, raw_body: bytes) -> tuple[bytes, str, str, str, str]:
    """Parse multipart/form-data with stdlib email.parser (no python-multipart needed)."""
    header = f"Content-Type: {content_type}\r\nMIME-Version: 1.0\r\n\r\n".encode("latin-1", "ignore")
    msg = BytesParser(policy=email_default_policy).parsebytes(header + raw_body)
    if not msg.is_multipart():
        raise ValueError("无效的 multipart/form-data 请求体。")
    audio_bytes = b""
    filename = "voice.m4a"
    mime_type = "audio/mp4"
    language = "zh"
    prompt = ""
    for part in msg.iter_parts():
        disp = part.get_content_disposition()
        if disp != "form-data":
            continue
        name = part.get_param("name", header="content-disposition") or ""
        payload = part.get_payload(decode=True) or b""
        if name in {"file", "audio"}:
            audio_bytes = payload
            filename = part.get_filename() or filename
            mime_type = part.get_content_type() or mime_type
        elif name == "language":
            language = payload.decode("utf-8", "ignore").strip() or language
        elif name == "prompt":
            prompt = payload.decode("utf-8", "ignore").strip()
    return audio_bytes, filename, mime_type, language, prompt


def _transcribe_via_openai_compat(
    *,
    audio_bytes: bytes,
    filename: str,
    mime_type: str,
    language: str,
    prompt: str,
    cfg: dict[str, str],
) -> dict[str, Any]:
    validated_base = validate_outbound_base_url(cfg["base_url"])
    endpoint = f"{validated_base}/audio/transcriptions"
    headers = {"Authorization": f"Bearer {cfg['api_key']}"}
    form_data: dict[str, str] = {"model": cfg["model"]}
    if language:
        form_data["language"] = language
    if prompt:
        form_data["prompt"] = prompt[:240]
    started = time.perf_counter()
    resp = requests.post(
        endpoint,
        headers=headers,
        data=form_data,
        files={"file": (filename, audio_bytes, mime_type)},
        timeout=30,
    )
    elapsed_ms = round((time.perf_counter() - started) * 1000.0, 1)
    if resp.status_code >= 400:
        detail = resp.text[:240]
        raise RuntimeError(f"ASR 上游服务返回 HTTP {resp.status_code}: {detail}")
    data = resp.json()
    text = str(data.get("text") or "").strip()
    return {
        "text": text,
        "language": str(data.get("language") or language or "zh"),
        "provider": cfg["provider"],
        "model": cfg["model"],
        "durationMs": elapsed_ms,
    }


def create_speech_router() -> APIRouter:
    router = APIRouter(prefix="/api/v1/speech", tags=["mobile-speech-asr"])

    @router.get("/status")
    def speech_status():
        """Inspect cloud ASR readiness, accepted audio formats, and mobile fallback hints."""
        cfg = _resolve_asr_config()
        offline_only = os.environ.get("COLLAB_MAS_OFFLINE_ONLY", "").strip().lower() in {"1", "true", "yes"}
        configured = bool(cfg["api_key"]) and not offline_only
        return {
            "configured": configured,
            "offlineOnly": offline_only,
            "provider": cfg["provider"] if configured else "unconfigured",
            "model": cfg["model"] if configured else None,
            "acceptedFormats": list(ALLOWED_AUDIO_EXTENSIONS),
            "maxBytes": MAX_AUDIO_BYTES,
            "clientFallback": "web_speech_or_native",
        }

    @router.post("/transcribe")
    async def transcribe_speech(request: Request):
        """Transcribe uploaded mobile voice recordings to Chinese/multilingual text."""
        content_type = (request.headers.get("content-type") or "").strip()
        ct_lower = content_type.lower()
        raw_body = await request.body()
        if not raw_body:
            return _speech_error(422, "EMPTY_AUDIO", "音频内容不能为空。")
        if len(raw_body) > MAX_AUDIO_BYTES:
            return _speech_error(413, "AUDIO_TOO_LARGE", "音频文件超过 15MB 限制，请分段录音后重试。")

        filename = (request.headers.get("x-audio-filename") or "voice.m4a").strip()
        language = (request.headers.get("x-audio-language") or "zh").strip()
        prompt = ""
        mime_type = "audio/mp4"
        audio_bytes = b""

        try:
            if ct_lower.startswith("application/json"):
                parsed = json.loads(raw_body.decode("utf-8"))
                if not isinstance(parsed, dict):
                    return _speech_error(422, "INVALID_PAYLOAD", "JSON 请求体格式不正确。")
                b64_raw = str(parsed.get("audioBase64") or "").strip()
                if b64_raw.startswith("data:") and "," in b64_raw:
                    header_meta, b64_raw = b64_raw.split(",", 1)
                    if ";" in header_meta:
                        mime_type = header_meta[5:].split(";", 1)[0] or mime_type
                if not b64_raw:
                    return _speech_error(422, "EMPTY_AUDIO", "缺少 audioBase64 字段。")
                try:
                    audio_bytes = base64.b64decode(b64_raw, validate=True)
                except (binascii.Error, ValueError):
                    return _speech_error(422, "INVALID_BASE64", "audioBase64 编码无效。")
                filename = str(parsed.get("filename") or filename).strip() or "voice.m4a"
                mime_type = str(parsed.get("mimeType") or mime_type).strip() or "audio/mp4"
                language = str(parsed.get("language") or language).strip() or "zh"
                prompt = str(parsed.get("prompt") or "").strip()
            elif ct_lower.startswith("multipart/form-data"):
                audio_bytes, filename, mime_type, language, prompt = _parse_multipart_audio(content_type, raw_body)
            elif ct_lower.startswith("audio/") or ct_lower.startswith("application/octet-stream"):
                audio_bytes = raw_body
                mime_type = ct_lower.split(";", 1)[0]
                if mime_type in MIME_TO_EXT and not any(filename.lower().endswith(e) for e in ALLOWED_AUDIO_EXTENSIONS):
                    filename = f"voice{MIME_TO_EXT[mime_type]}"
            else:
                return _speech_error(
                    415,
                    "UNSUPPORTED_MEDIA_TYPE",
                    "请使用 multipart/form-data、audio/* 二进制或 application/json (audioBase64) 上传音频。",
                )
        except ValueError as exc:
            return _speech_error(422, "INVALID_AUDIO_REQUEST", str(exc))

        if not audio_bytes:
            return _speech_error(422, "EMPTY_AUDIO", "未解析到有效音频字节流。")
        if len(audio_bytes) > MAX_AUDIO_BYTES:
            return _speech_error(413, "AUDIO_TOO_LARGE", "音频文件超过 15MB 限制。")

        ext = Path(filename).suffix.lower()
        if ext and ext not in ALLOWED_AUDIO_EXTENSIONS:
            return _speech_error(
                422,
                "UNSUPPORTED_AUDIO_FORMAT",
                f"暂不支持的音频格式 {ext}，支持：{', '.join(ALLOWED_AUDIO_EXTENSIONS)}。",
            )

        offline_only = os.environ.get("COLLAB_MAS_OFFLINE_ONLY", "").strip().lower() in {"1", "true", "yes"}
        cfg = _resolve_asr_config()
        if offline_only:
            return _speech_error(
                503,
                "ASR_OFFLINE_MODE",
                "当前后端处于离线安全模式（COLLAB_MAS_OFFLINE_ONLY=true），已禁用外网语音转写；请关闭离线模式并配置 ASR API，或由手机端原生语音识别兜底。",
                extra={"clientFallback": "web_speech_or_native"},
            )
        if not cfg["api_key"]:
            return _speech_error(
                503,
                "ASR_NOT_CONFIGURED",
                "服务端尚未配置语音转文字 API 凭据（COLLAB_MAS_ASR_API_KEY 或 OPENAI_API_KEY），请配置后重试或使用手机端原生语音输入。",
                extra={"clientFallback": "web_speech_or_native"},
            )

        try:
            return _transcribe_via_openai_compat(
                audio_bytes=audio_bytes,
                filename=filename,
                mime_type=mime_type,
                language=language,
                prompt=prompt,
                cfg=cfg,
            )
        except ValueError as exc:
            return _speech_error(422, "INVALID_ASR_URL", str(exc))
        except Exception as exc:
            return _speech_error(
                502,
                "ASR_UPSTREAM_FAILED",
                f"语音转文字上游调用失败：{exc}",
                extra={"clientFallback": "web_speech_or_native"},
            )

    return router
