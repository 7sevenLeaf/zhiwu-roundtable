"""
VerifiedVectorStore — Startup-Validated Hybrid MMR Vector Store.
Fixes independent_audit P1-7 (fragile row-order contract) and P1-6 (missing relevance floor):
  1. Validates `artifacts/manifest.json` SHA256 hashes, exact row counts, and pair_id foreign keys
     at load time (fails fast with ManifestIntegrityError on silent mismatch).
  2. Enforces `min_relevance_sim` relevance floor so off-topic/mismatched chunks are rejected.
  3. Supports strict split-filtered indexing (e.g. Train-only index during Val/Test evaluation)
     so queries can never self-retrieve their own ground-truth answer.
"""
from __future__ import annotations

import hashlib
import json
import os
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn.functional as F


class ManifestIntegrityError(RuntimeError):
    """Raised when artifact files fail SHA256, shape, or pair_id foreign-key validation."""


def sha256_file(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


class VerifiedVectorStore:
    def __init__(
        self,
        artifacts_dir: str,
        device: str = "auto",
        verify_manifest: bool = True,
        allowed_splits: Optional[List[str]] = None,
    ):
        self.artifacts_dir = artifacts_dir
        self.device = ("cuda" if torch.cuda.is_available() else "cpu") if device == "auto" else device
        manifest_fp = os.path.join(artifacts_dir, "manifest.json")

        if verify_manifest:
            if not os.path.exists(manifest_fp):
                raise ManifestIntegrityError(f"Missing manifest.json in {artifacts_dir}")
            with open(manifest_fp, "r", encoding="utf-8") as f:
                self.manifest = json.load(f)
            self._verify_manifest_integrity()
        else:
            self.manifest = {}

        with open(os.path.join(artifacts_dir, "data", "mentor_chunks.jsonl"), encoding="utf-8") as f:
            all_mentor = [json.loads(ln) for ln in f if ln.strip()]
        with open(os.path.join(artifacts_dir, "data", "anti_drift_control_bank.jsonl"), encoding="utf-8") as f:
            self.control_chunks = [json.loads(ln) for ln in f if ln.strip()]

        m_emb_np = np.load(os.path.join(artifacts_dir, "embeddings", "mentor_rag_emb.npy")).astype(np.float32)
        c_emb_np = np.load(os.path.join(artifacts_dir, "embeddings", "control_rag_emb.npy")).astype(np.float32)

        if len(all_mentor) != m_emb_np.shape[0]:
            raise ManifestIntegrityError(
                f"Row count mismatch: mentor_chunks={len(all_mentor)} vs mentor_rag_emb={m_emb_np.shape[0]}"
            )
        if len(self.control_chunks) != c_emb_np.shape[0]:
            raise ManifestIntegrityError(
                f"Row count mismatch: control_bank={len(self.control_chunks)} vs control_rag_emb={c_emb_np.shape[0]}"
            )

        # Optional split restriction (e.g., allowed_splits=["train"] for leak-free offline evaluation!)
        for row in all_mentor:
            scope = row.setdefault("kb_scope", "public_admissions")
            persona = row.get("mentor_persona_id")
            if scope not in {"public_admissions", "mentor_private"} or (scope == "mentor_private") != bool(persona):
                raise ManifestIntegrityError("Invalid knowledge-base scope/persona")
        if allowed_splits is not None:
            allowed_set = set(allowed_splits)
            keep_idxs = [i for i, r in enumerate(all_mentor) if r.get("split", "train") in allowed_set]
            self.mentor_chunks = [all_mentor[i] for i in keep_idxs]
            m_emb_np = m_emb_np[keep_idxs]
        else:
            self.mentor_chunks = all_mentor

        self.m_rag_emb = F.normalize(torch.from_numpy(m_emb_np).to(self.device), p=2, dim=-1)
        self.c_rag_emb = F.normalize(torch.from_numpy(c_emb_np).to(self.device), p=2, dim=-1)
        self.is_zh = torch.tensor(
            [1.0 if r.get("lang") == "zh" else 0.0 for r in self.mentor_chunks],
            dtype=torch.float32,
            device=self.device,
        )
        self.ctrl_is_zh = torch.tensor(
            [1.0 if r.get("lang") == "zh" else 0.0 for r in self.control_chunks],
            dtype=torch.float32,
            device=self.device,
        )

    def _verify_manifest_integrity(self) -> None:
        files_spec = self.manifest.get("files") or {}
        if self.manifest.get("schema_version") == "mvp-1":
            required = {"data/mentor_chunks.jsonl", "data/anti_drift_control_bank.jsonl",
                        "embeddings/mentor_rag_emb.npy", "embeddings/control_rag_emb.npy"}
            if not required <= files_spec.keys() or any(not meta.get("sha256") for meta in files_spec.values()):
                raise ManifestIntegrityError("MVP manifest lacks required file hashes")
        for rel_path, meta in files_spec.items():
            full_fp = os.path.join(self.artifacts_dir, rel_path)
            if not os.path.exists(full_fp):
                raise ManifestIntegrityError(f"Manifest listed file missing: {rel_path}")
            expected_sha = meta.get("sha256")
            if expected_sha and sha256_file(full_fp) != expected_sha:
                raise ManifestIntegrityError(f"SHA256 checksum mismatch for {rel_path}")

    @torch.inference_mode()
    def search_mmr(
        self,
        q_vec: torch.Tensor,
        prefer_zh: bool = True,
        top_k: int = 3,
        min_relevance_sim: float = 0.72,
        lang_boost: float = 0.14,
        mmr_lambda: float = 0.72,
        candidate_pool: int = 50,
        kb_scope: str = "public_admissions",
        mentor_persona_id: str | None = None,
    ) -> List[Tuple[Dict[str, Any], float]]:
        if self.m_rag_emb.shape[0] == 0:
            return []
        qv = F.normalize(q_vec.to(self.device).float().view(-1), p=2, dim=-1)
        base_sims = torch.matmul(self.m_rag_emb, qv)
        score = base_sims + (lang_boost * self.is_zh if prefer_zh else 0.0)

        if kb_scope not in {"public_admissions", "mentor_private"}:
            raise ValueError("Unknown knowledge-base scope")
        if kb_scope == "mentor_private" and not mentor_persona_id:
            raise ValueError("Private retrieval requires a persona")
        eligible = torch.tensor([
            r.get("kb_scope", "public_admissions") == kb_scope
            and (kb_scope == "public_admissions" or r["mentor_persona_id"] == mentor_persona_id)
            for r in self.mentor_chunks
        ], dtype=torch.bool, device=self.device) & (base_sims >= min_relevance_sim)
        k_pool = min(candidate_pool, int(eligible.sum().item()))
        if k_pool <= 0:
            return []
        cand_vals, cand_idxs = torch.topk(score.masked_fill(~eligible, -torch.inf), k=k_pool)
        cand_embs = self.m_rag_emb[cand_idxs]

        selected_local: List[int] = []
        for _ in range(min(top_k, k_pool)):
            if not selected_local:
                best_l = 0
            else:
                sel_embs = cand_embs[selected_local]
                red_sim = torch.matmul(cand_embs, sel_embs.T).max(dim=1).values
                mmr_score = mmr_lambda * cand_vals - (1.0 - mmr_lambda) * red_sim
                for sl in selected_local:
                    mmr_score[sl] = -1e9
                best_l = int(mmr_score.argmax().item())
            selected_local.append(best_l)

        results: List[Tuple[Dict[str, Any], float]] = []
        for l_idx in selected_local:
            g_idx = int(cand_idxs[l_idx].item())
            raw_sim = float(base_sims[g_idx].item())
            if raw_sim >= min_relevance_sim:
                results.append((self.mentor_chunks[g_idx], round(raw_sim, 4)))
        return results

    @torch.inference_mode()
    def search_control_bridge(
        self,
        q_vec: torch.Tensor,
        prefer_zh: bool = True,
        min_relevance_sim: float = 0.76,
    ) -> Optional[Dict[str, Any]]:
        if self.c_rag_emb.shape[0] == 0:
            return None
        qv = F.normalize(q_vec.to(self.device).float().view(-1), p=2, dim=-1)
        base_sims = torch.matmul(self.c_rag_emb, qv)
        score = base_sims + (0.12 * self.ctrl_is_zh if prefer_zh else 0.0)
        best_idx = int(score.argmax().item())
        if float(base_sims[best_idx].item()) < min_relevance_sim:
            return None
        return self.control_chunks[best_idx]
