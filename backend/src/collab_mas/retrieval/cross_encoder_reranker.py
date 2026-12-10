"""v1.21 RankRAG (NeurIPS 2024) + Power of Noise (SIGIR 2024) Cross-Encoder Reranker.

Scores `(query, candidate_doc)` pairs with local `models/bge-reranker-base` when present
(and enabled), or falls back deterministically to a zero-dependency Chinese bigram/entity
overlap scorer when running in lightweight offline CI without model weights.
"""
from __future__ import annotations

import math
import os
import re
from pathlib import Path
from threading import Lock
from typing import Any, Callable, Sequence

ROOT = Path(__file__).resolve().parents[3]
DEFAULT_RERANKER_DIR = ROOT / "models" / "bge-reranker-base"

_LOCK = Lock()
_CACHED_BACKEND: tuple[Any, Any, str] | None = None
_LOAD_ATTEMPTED = False

TOKEN_RE = re.compile(r"[\u4e00-\u9fff]{2}|[a-z0-9]{2,}", re.I)


def _lexical_relevance_logit(query: str, text: str) -> float:
    """Zero-dependency deterministic fallback score mapped roughly onto a logit scale [-3, +6]."""
    q_toks = set(TOKEN_RE.findall((query or "").lower()))
    d_toks = set(TOKEN_RE.findall((text or "").lower()))
    if not q_toks or not d_toks:
        return -2.5
    overlap = len(q_toks & d_toks)
    recall = overlap / max(1, min(len(q_toks), 16))
    # Map recall in [0, 1] -> [-2.5, +5.5]
    return round(-2.5 + 8.0 * min(1.0, recall), 4)


def _load_bge_reranker(model_dir: Path | None = None) -> tuple[Any, Any, str] | None:
    global _CACHED_BACKEND, _LOAD_ATTEMPTED
    if os.getenv("COLLAB_MAS_ENABLE_RERANKER", "1").strip().lower() in {"0", "false", "off", "no"}:
        return None
    if _LOAD_ATTEMPTED:
        return _CACHED_BACKEND
    with _LOCK:
        if _LOAD_ATTEMPTED:
            return _CACHED_BACKEND
        _LOAD_ATTEMPTED = True
        target = model_dir or DEFAULT_RERANKER_DIR
        if not target.exists() or not (target / "config.json").exists():
            return None
        try:
            import torch
            from transformers import AutoModelForSequenceClassification, AutoTokenizer

            forced_dev = os.getenv("COLLAB_MAS_RERANKER_DEVICE", "").strip().lower()
            if forced_dev in {"cuda", "cpu"}:
                device = forced_dev
            elif torch.cuda.is_available() and torch.cuda.get_device_properties(0).total_memory >= 12 * (1024**3):
                device = "cuda"
            else:
                # Keep <=8GB laptop GPUs 100% free for the 3B LLM so zero Qwen layers spill to CPU!
                device = "cpu"
            tok = AutoTokenizer.from_pretrained(str(target), local_files_only=True)
            mdl = AutoModelForSequenceClassification.from_pretrained(
                str(target), local_files_only=True
            ).eval()
            if device == "cuda":
                mdl = mdl.half().to(device)
            else:
                mdl = mdl.to(device)
            _CACHED_BACKEND = (tok, mdl, device)
        except Exception:
            _CACHED_BACKEND = None
        return _CACHED_BACKEND


def score_query_doc_pairs(
    query: str,
    doc_texts: Sequence[str],
    *,
    scorer: Callable[[str, Sequence[str]], Sequence[float]] | None = None,
    use_neural: bool = True,
) -> tuple[list[float], str]:
    """Return `(logits, backend_name)` for each candidate document."""
    if not doc_texts:
        return [], "empty"
    if scorer is not None:
        return [float(x) for x in scorer(query, doc_texts)], "custom"
    if use_neural:
        loaded = _load_bge_reranker()
        if loaded is not None:
            import torch

            tok, mdl, device = loaded
            pairs = [(query[:280], (txt or "")[:360]) for txt in doc_texts]
            enc = tok(
                pairs,
                padding=True,
                truncation=True,
                max_length=512,
                return_tensors="pt",
            ).to(device)
            with torch.inference_mode():
                logits = mdl(**enc).logits.view(-1).detach().cpu().tolist()
            return [round(float(v), 4) for v in logits], f"bge-reranker-base:{device}"
    return [_lexical_relevance_logit(query, txt) for txt in doc_texts], "lexical_fallback"


def sigmoid(x: float) -> float:
    if x >= 0:
        z = math.exp(-x)
        return 1.0 / (1.0 + z)
    z = math.exp(x)
    return z / (1.0 + z)
