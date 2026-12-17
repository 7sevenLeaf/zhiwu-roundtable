"""
EvidencePacker — Bridges Embedding Encoder + VerifiedVectorStore -> Typed EvidenceItem list.
Detects query language dynamically (fixes P1-6: English queries do NOT get forced Chinese lang_boost!).
"""
from __future__ import annotations

import os

os.environ.setdefault("USE_TF", "0")
os.environ.setdefault("TRANSFORMERS_NO_TF", "1")

import re
from pathlib import Path
from typing import List

import numpy as np
import torch
import torch.nn.functional as F
from transformers import AutoModel, AutoTokenizer

from ..collaboration.protocols import EvidenceItem
from .vector_store import VerifiedVectorStore

_CJK_RE = re.compile(r"[\u4e00-\u9fff]")


class EvidencePacker:
    def __init__(
        self,
        store: VerifiedVectorStore,
        embedding_model: str = "intfloat/multilingual-e5-base",
        local_files_only: bool = True,
        min_relevance_sim: float = 0.72,
    ):
        self.store = store
        self.device = store.device
        self.min_relevance_sim = min_relevance_sim
        embedding_model = self._resolve_local_model(embedding_model)
        self.embedding_model = embedding_model
        self.tok = AutoTokenizer.from_pretrained(embedding_model, local_files_only=local_files_only)
        self.mod = AutoModel.from_pretrained(
            embedding_model,
            local_files_only=local_files_only,
            dtype=torch.bfloat16 if self.device == "cuda" else torch.float32,
        ).to(self.device)
        self.mod.eval()

    @staticmethod
    def _resolve_local_model(model_name: str) -> str:
        """Discover a local model directory or HF cache snapshot offline before falling back to repo id."""
        candidate = Path(model_name)
        if candidate.is_dir():
            return str(candidate)
        if "/" in model_name:
            hub_key = f"models--{model_name.replace('/', '--')}"
            cache_roots: list[Path] = []
            env_hub = os.environ.get("HF_HUB_CACHE", "").strip()
            env_home = os.environ.get("HF_HOME", "").strip()
            if env_hub:
                cache_roots.append(Path(env_hub))
            if env_home:
                cache_roots.append(Path(env_home) / "hub")
            cache_roots.append(Path.home() / ".cache" / "huggingface" / "hub")
            for hub_root in cache_roots:
                repo_root = hub_root / hub_key
                ref = repo_root / "refs" / "main"
                if ref.is_file():
                    snapshot = repo_root / "snapshots" / ref.read_text(encoding="utf-8").strip()
                    if snapshot.is_dir():
                        return str(snapshot)
                snaps_dir = repo_root / "snapshots"
                if snaps_dir.is_dir():
                    snaps = sorted((p for p in snaps_dir.iterdir() if p.is_dir()), reverse=True)
                    if snaps:
                        return str(snaps[0])
        return model_name

    @torch.inference_mode()
    def embed_texts(self, texts: List[str], prefix: str = "query: ") -> np.ndarray:
        batch = [prefix + t for t in texts]
        enc = self.tok(batch, padding=True, truncation=True, max_length=200, return_tensors="pt").to(self.device)
        h = self.mod(**enc).last_hidden_state
        m = enc["attention_mask"].unsqueeze(-1).to(h.dtype)
        v = F.normalize((h * m).sum(1) / m.sum(1).clamp(min=1e-9), p=2, dim=-1).float()
        return v.cpu().numpy()

    def retrieve_evidence(self, query: str, top_k: int = 3) -> List[EvidenceItem]:
        is_zh = len(_CJK_RE.findall(query)) >= 2
        qv = torch.from_numpy(self.embed_texts([query], prefix="query: ")[0])
        hits = self.store.search_mmr(
            qv,
            prefer_zh=is_zh,
            top_k=top_k,
            min_relevance_sim=self.min_relevance_sim,
        )
        items: List[EvidenceItem] = []
        for rec, sim in hits:
            items.append(
                EvidenceItem(
                    evidence_id=rec["pair_id"],
                    source=rec["source"],
                    lang=rec["lang"],
                    admissions_stage=rec["admissions_stage"],
                    relevance_sim=sim,
                    student_context=rec["student_context"][:200],
                    mentor_response=rec["mentor_response"][:280],
                )
            )
        return items

    def retrieve_bridge_text(self, session_goal: str) -> str:
        is_zh = len(_CJK_RE.findall(session_goal)) >= 2
        qv = torch.from_numpy(self.embed_texts([session_goal], prefix="query: ")[0])
        hit = self.store.search_control_bridge(qv, prefer_zh=is_zh, min_relevance_sim=0.78)
        return hit["bridge_utterance"] if hit else ""

    def retrieve_scoped(self, query: str, persona: str) -> list[EvidenceItem]:
        vector = torch.from_numpy(self.embed_texts([query])[0])
        hits = self.store.search_mmr(vector, top_k=2, min_relevance_sim=self.min_relevance_sim)
        hits += self.store.search_mmr(vector, top_k=2, min_relevance_sim=self.min_relevance_sim,
                                      kb_scope="mentor_private", mentor_persona_id=persona)
        return [EvidenceItem(
            evidence_id=row.get("kb_doc_id", row["pair_id"]), source=row["source"], lang=row["lang"],
            admissions_stage=row["admissions_stage"], relevance_sim=score,
            student_context=row["student_context"][:280], mentor_response=row["mentor_response"][:400],
            kb_scope=row["kb_scope"], mentor_persona_id=row.get("mentor_persona_id"),
            source_url=row.get("source_url"), policy_year=row.get("policy_year"),
        ) for row, score in hits]
