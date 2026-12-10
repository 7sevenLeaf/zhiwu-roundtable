"""Image Gap 5: Structured Deliverable Dataset Builder (De-Identification, Authorization, Spot-Check & Splits).

Upgrades raw session JSONL export into a reusable, deliverable dataset preparation pipeline
that explicitly aligns:
  - Roles & turn trajectories (`roles`, `turns`)
  - Advice items <-> original evidence sources & verifiability scores (`advice_evidence_links`)
  - Multi-agent scheduler action scores & rationales (`scheduler_decisions`)
  - Traceable versioned memory & conflicts (`memory_traces`, `memory_conflicts`)
  - Behavioral fidelity & drift audits (`fidelity_audits`, `drift_audits`)
  - Human verification annotation slots (`human_verification`)
and wraps the collection with:
  - Automatic PII de-identification (`deidentification_report`)
  - Explicit authorization & compliance manifest (`authorization`)
  - Deterministic seeded spot-check audit (`spot_check`)
  - Leakage-free session-grouped `train / val / test` splits (`splits`)
"""
from __future__ import annotations

import hashlib
import random
import re
import time
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field

_PHONE_RE = re.compile(r"(?<!\d)1[3-9]\d{9}(?!\d)")
_EMAIL_RE = re.compile(r"[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}")
_IDCARD_RE = re.compile(r"(?<!\d)\d{17}[\dXx](?!\d)")
_STUDENT_ID_RE = re.compile(r"(?:学号|工号|考号)\s*[:：]?\s*([A-Za-z0-9]{6,16})")
_SELF_NAME_RE = re.compile(r"(?:我叫|本人姓名(?:是|为)?|我是学生)\s*([\u4e00-\u9fff]{2,4})")


def deidentify_text(text: str) -> tuple[str, dict[str, int]]:
    """Scrub PII (phone, email, national ID, student ID, explicit personal name) from text."""
    raw = text or ""
    counts = {"phone": 0, "email": 0, "id_card": 0, "student_id": 0, "personal_name": 0}

    def _sub(rx: re.Pattern[str], repl: str, key: str, s: str) -> str:
        s_new, n = rx.subn(repl, s)
        counts[key] += n
        return s_new

    out = _sub(_PHONE_RE, "[PHONE_REDACTED]", "phone", raw)
    out = _sub(_EMAIL_RE, "[EMAIL_REDACTED]", "email", out)
    out = _sub(_IDCARD_RE, "[IDCARD_REDACTED]", "id_card", out)
    out = _sub(_STUDENT_ID_RE, "学号:[STUDENT_ID_REDACTED]", "student_id", out)
    out = _sub(_SELF_NAME_RE, "我叫[NAME_REDACTED]", "personal_name", out)
    return out, counts


def _has_residual_pii(text: str) -> bool:
    return bool(_PHONE_RE.search(text) or _EMAIL_RE.search(text) or _IDCARD_RE.search(text))


class HumanVerificationSlot(BaseModel):
    model_config = ConfigDict(extra="forbid")

    status: Literal["pending_review", "verified", "rejected"] = "pending_review"
    annotator_id: str = ""
    advice_supported: bool | None = None
    conditions_complete: bool | None = None
    persona_faithful: bool | None = None
    scheduler_reasonable: bool | None = None
    notes: str = ""


class StructuredInterviewSample(BaseModel):
    """Single reusable structured dataset sample aligning roles, advice, evidence, scheduling & audits."""

    model_config = ConfigDict(extra="forbid")

    sample_id: str
    session_id: str
    domain_pack_id: str = "academic_planning"
    host_id: str = "academic_steward_host"
    scenario: str = ""
    roles: list[dict[str, Any]] = Field(default_factory=list)
    turns: list[dict[str, Any]] = Field(default_factory=list)
    advice_evidence_links: list[dict[str, Any]] = Field(default_factory=list)
    scheduler_decisions: list[dict[str, Any]] = Field(default_factory=list)
    memory_traces: list[dict[str, Any]] = Field(default_factory=list)
    memory_conflicts: list[dict[str, Any]] = Field(default_factory=list)
    fidelity_audits: list[dict[str, Any]] = Field(default_factory=list)
    drift_audits: list[dict[str, Any]] = Field(default_factory=list)
    verifiability_summary: dict[str, Any] = Field(default_factory=dict)
    human_verification: HumanVerificationSlot = Field(default_factory=HumanVerificationSlot)
    deidentified: bool = True
    split: Literal["train", "val", "test"] = "train"
    created_at: float = Field(default_factory=time.time)


class DatasetAuthorizationManifest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    authorization_type: str = "synthetic_and_consented_research"
    personal_data_scrubbed: bool = True
    allowed_uses: list[str] = Field(
        default_factory=lambda: ["academic_research", "evaluation_benchmark", "controlled_sft_with_review"]
    )
    restricted_uses: list[str] = Field(
        default_factory=lambda: ["re_identification", "unreviewed_commercial_redistribution"]
    )
    compliance_statement: str = (
        "所有样本均经过自动去标识化处理（脱敏手机号、邮箱、证件号、学号与姓名），"
        "外部公开证据仅保留可溯源摘录与来源标识，训练前须通过人工核验抽检门控。"
    )


class DatasetSpotCheckReport(BaseModel):
    model_config = ConfigDict(extra="forbid")

    seed: int = 42
    total_samples: int = 0
    checked_count: int = 0
    checked_sample_ids: list[str] = Field(default_factory=list)
    schema_complete_rate: float = 0.0
    evidence_closure_rate: float = 0.0
    scheduler_rationale_coverage: float = 0.0
    zero_pii_leak_rate: float = 1.0
    passed: bool = True


class DatasetPackage(BaseModel):
    model_config = ConfigDict(extra="forbid")

    dataset_version: str = "butler_structured_dataset_v4.0"
    built_at: float = Field(default_factory=time.time)
    authorization: DatasetAuthorizationManifest = Field(default_factory=DatasetAuthorizationManifest)
    deidentification_report: dict[str, int] = Field(default_factory=dict)
    spot_check: DatasetSpotCheckReport = Field(default_factory=DatasetSpotCheckReport)
    split_ratios: dict[str, float] = Field(default_factory=lambda: {"train": 0.7, "val": 0.15, "test": 0.15})
    split_counts: dict[str, int] = Field(default_factory=dict)
    splits: dict[str, list[StructuredInterviewSample]] = Field(
        default_factory=lambda: {"train": [], "val": [], "test": []}
    )


class StructuredDatasetBuilder:
    """Converts persisted sessions or Butler transcripts into deliverable structured dataset packages."""

    def build_sample_from_session(
        self,
        *,
        session_id: str,
        world_dict: dict[str, Any],
        turn_results: list[dict[str, Any]] | None = None,
        human_verification: dict[str, Any] | None = None,
    ) -> tuple[StructuredInterviewSample, dict[str, int]]:
        """Assemble one fully linked, de-identified structured sample from a session snapshot."""
        total_pii = {"phone": 0, "email": 0, "id_card": 0, "student_id": 0, "personal_name": 0}

        def _clean(val: str) -> str:
            cleaned, cnt = deidentify_text(val)
            for k, v in cnt.items():
                total_pii[k] += v
            return cleaned

        turns: list[dict[str, Any]] = []
        advice_links: list[dict[str, Any]] = []
        roles_seen: dict[str, dict[str, Any]] = {
            "student": {"role_id": "student", "role_type": "student", "name": "被访学生"},
            str(world_dict.get("butler_host_id") or "academic_steward_host"): {
                "role_id": str(world_dict.get("butler_host_id") or "academic_steward_host"),
                "role_type": "host_butler",
                "name": "管家主持人",
            },
        }

        for t_idx, res in enumerate(turn_results or [], start=1):
            ev_map = {
                str(e.get("evidence_id") or ""): e
                for e in (res.get("evidence_used") or [])
                if isinstance(e, dict) and e.get("evidence_id")
            }
            segs = res.get("segments") or []
            for s_idx, seg in enumerate(segs):
                if not isinstance(seg, dict):
                    continue
                spk = str(seg.get("speaker") or "mentor")
                spk_name = str(seg.get("speaker_name") or spk)
                roles_seen.setdefault(spk, {"role_id": spk, "role_type": "mentor", "name": spk_name})
                cleaned_txt = _clean(str(seg.get("text") or ""))
                refs = [str(r) for r in (seg.get("evidence_refs") or [])]
                turns.append(
                    {
                        "turn_index": int(res.get("turn_index") or t_idx),
                        "segment_index": s_idx,
                        "role_id": spk,
                        "role_name": spk_name,
                        "topic": str(res.get("intent_kind") or world_dict.get("active_topic") or ""),
                        "text": cleaned_txt,
                        "verdict": str(seg.get("verdict") or "unverified"),
                        "confidence": float(seg.get("confidence") or 0.0),
                        "evidence_refs": refs,
                    }
                )
                matched_ev = [
                    {
                        "evidence_id": r,
                        "source": str(ev_map[r].get("source") or ""),
                        "source_url": str(ev_map[r].get("source_url") or ""),
                        "excerpt": _clean(str(ev_map[r].get("mentor_response") or ""))[:180],
                    }
                    for r in refs
                    if r in ev_map
                ]
                advice_links.append(
                    {
                        "turn_index": int(res.get("turn_index") or t_idx),
                        "role_id": spk,
                        "advice_text": cleaned_txt[:220],
                        "evidence_refs": refs,
                        "original_evidence": matched_ev,
                        "verdict": str(seg.get("verdict") or "unverified"),
                    }
                )

        # Also incorporate history summaries if turn_results were empty
        if not turns:
            for idx, item in enumerate(world_dict.get("history_summaries") or [], start=1):
                if not isinstance(item, dict):
                    continue
                turns.append(
                    {
                        "turn_index": idx,
                        "role_id": "student",
                        "text": _clean(str(item.get("user") or "")),
                    }
                )
                turns.append(
                    {
                        "turn_index": idx,
                        "role_id": "host_butler",
                        "text": _clean(str(item.get("assistant") or "")),
                    }
                )

        tmem = world_dict.get("traceable_memory") if isinstance(world_dict.get("traceable_memory"), dict) else {}
        mem_records = [
            {**r, "text": _clean(str(r.get("text") or ""))}
            for r in (tmem.get("records") or [])
            if isinstance(r, dict)
        ]
        mem_conflicts = list(tmem.get("conflicts") or [])
        sched_decisions = list(world_dict.get("action_decision_log") or world_dict.get("scheduler_log") or [])
        fidelity_audits = list(world_dict.get("fidelity_reports") or [])
        drift_audits = list(world_dict.get("drift_audit_log") or [])

        # Pull latest verifiability summary if recorded in last turn's butler debug_meta
        verif_summary: dict[str, Any] = {}
        if turn_results:
            last_dbg = (turn_results[-1].get("debug_meta") or {}).get("butler") or {}
            if isinstance(last_dbg.get("verifiability"), dict):
                verif_summary = dict(last_dbg["verifiability"])

        hv = HumanVerificationSlot.model_validate(human_verification) if human_verification else HumanVerificationSlot()
        sample_id = f"SMP_{hashlib.sha256(session_id.encode('utf-8')).hexdigest()[:10]}"
        sample = StructuredInterviewSample(
            sample_id=sample_id,
            session_id=session_id,
            domain_pack_id=str(world_dict.get("domain_pack_id") or "academic_planning"),
            host_id=str(world_dict.get("butler_host_id") or "academic_steward_host"),
            scenario=str(world_dict.get("active_topic") or world_dict.get("active_stage") or ""),
            roles=list(roles_seen.values()),
            turns=turns,
            advice_evidence_links=advice_links,
            scheduler_decisions=sched_decisions,
            memory_traces=mem_records,
            memory_conflicts=mem_conflicts,
            fidelity_audits=fidelity_audits,
            drift_audits=drift_audits,
            verifiability_summary=verif_summary,
            human_verification=hv,
            deidentified=True,
        )
        return sample, total_pii

    def build_package(
        self,
        sessions: list[dict[str, Any]],
        *,
        train_ratio: float = 0.70,
        val_ratio: float = 0.15,
        spot_check_ratio: float = 0.25,
        seed: int = 42,
    ) -> DatasetPackage:
        """Build a full deliverable dataset package with deterministic session-grouped train/val/test split."""
        agg_pii = {"phone": 0, "email": 0, "id_card": 0, "student_id": 0, "personal_name": 0}
        samples: list[StructuredInterviewSample] = []

        for s in sessions:
            sid = str(s.get("session_id") or f"sess_{len(samples) + 1}")
            world_dict = s.get("world") if isinstance(s.get("world"), dict) else {}
            results = s.get("results") if isinstance(s.get("results"), list) else []
            hv = s.get("human_verification") if isinstance(s.get("human_verification"), dict) else None
            smp, pii_cnt = self.build_sample_from_session(
                session_id=sid,
                world_dict=world_dict,
                turn_results=results,
                human_verification=hv,
            )
            for k, v in pii_cnt.items():
                agg_pii[k] += v
            samples.append(smp)

        # Deterministic session-grouped split (guarantees zero cross-split session leakage)
        splits: dict[str, list[StructuredInterviewSample]] = {"train": [], "val": [], "test": []}
        n = len(samples)
        if n == 1:
            samples[0].split = "train"
            splits["train"].append(samples[0])
        elif n == 2:
            samples[0].split = "train"
            samples[1].split = "test"
            splits["train"].append(samples[0])
            splits["test"].append(samples[1])
        else:
            for smp in samples:
                h_val = int(hashlib.sha256(f"{seed}:{smp.session_id}".encode("utf-8")).hexdigest()[:8], 16) / 0xFFFFFFFF
                if h_val < train_ratio:
                    bucket: Literal["train", "val", "test"] = "train"
                elif h_val < train_ratio + val_ratio:
                    bucket = "val"
                else:
                    bucket = "test"
                smp.split = bucket
                splits[bucket].append(smp)
            # Ensure non-empty val & test when >= 3 samples exist
            if n >= 3 and not splits["val"] and len(splits["train"]) > 1:
                moved = splits["train"].pop()
                moved.split = "val"
                splits["val"].append(moved)
            if n >= 3 and not splits["test"] and len(splits["train"]) > 1:
                moved = splits["train"].pop()
                moved.split = "test"
                splits["test"].append(moved)

        # Seeded spot-check audit
        rng = random.Random(seed)
        check_n = min(n, max(1, int(round(n * spot_check_ratio)))) if n else 0
        checked = rng.sample(samples, check_n) if check_n else []

        schema_ok = 0
        ev_closed = 0
        sched_ok = 0
        pii_clean = 0
        for smp in checked:
            if smp.roles and smp.turns:
                schema_ok += 1
            if not smp.advice_evidence_links or all(
                bool(link.get("evidence_refs")) for link in smp.advice_evidence_links
            ):
                ev_closed += 1
            if smp.scheduler_decisions and all(
                bool(d.get("rationale") or d.get("rationales")) for d in smp.scheduler_decisions
            ):
                sched_ok += 1
            blob = smp.model_dump_json()
            if not _has_residual_pii(blob):
                pii_clean += 1

        denom = max(1, len(checked))
        spot = DatasetSpotCheckReport(
            seed=seed,
            total_samples=n,
            checked_count=len(checked),
            checked_sample_ids=[s.sample_id for s in checked],
            schema_complete_rate=round(schema_ok / denom, 4) if checked else 1.0,
            evidence_closure_rate=round(ev_closed / denom, 4) if checked else 1.0,
            scheduler_rationale_coverage=round(sched_ok / denom, 4) if checked else 1.0,
            zero_pii_leak_rate=round(pii_clean / denom, 4) if checked else 1.0,
            passed=(not checked) or (pii_clean == len(checked) and schema_ok == len(checked)),
        )

        return DatasetPackage(
            deidentification_report=agg_pii,
            spot_check=spot,
            split_ratios={
                "train": round(train_ratio, 3),
                "val": round(val_ratio, 3),
                "test": round(max(0.0, 1.0 - train_ratio - val_ratio), 3),
            },
            split_counts={k: len(v) for k, v in splits.items()},
            splits=splits,
        )
