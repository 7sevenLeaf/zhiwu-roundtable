"""Research Points 5 & 6 + Image Gap 2: Traceable Hierarchical Memory, Versioning, Forgetting & Conflict Resolution.

Implements:
  - 5-tier hierarchical memory organization:
      short_term_session | long_term_fact | episodic_event | opinion_stance | task_memory
  - Full per-record traceability:
      memory_id, source, source_ref, turn_index, timestamp, valid_from, valid_until,
      confidence, salience, owner_id, subject_id, version, supersedes, superseded_by,
      status (verified | candidate | conflicted | superseded | forgotten), conflict_with, review_note
  - Explicit lifecycle operations: write, update, merge, forget, detect_conflicts, resolve_conflict
  - Strict anti-overwrite rule: uncertain or weaker-source conflicting facts remain in
    `candidate` / `conflicted` status with an explicit `MemoryConflictRecord` for review
    rather than silently overwriting already verified facts.
  - Joint dynamic retrieval combining semantic relevance, exponential time decay, salience,
    interview-task relevance, and evidence confidence — strictly enforced by RBAC owner ACL.
"""
from __future__ import annotations

import re
import time
from typing import Any, Iterable, Literal
from uuid import uuid4

from pydantic import BaseModel, ConfigDict, Field

MemoryTier = Literal[
    "short_term_session",
    "long_term_fact",
    "episodic_event",
    "opinion_stance",
    "task_memory",
]

MemoryStatus = Literal[
    "verified",
    "candidate",
    "conflicted",
    "superseded",
    "forgotten",
]

MemorySourceKind = Literal[
    "official_fact",
    "user_confirmed",
    "long_term_memory",
    "mentor_statement",
    "model_inference",
]

SOURCE_PRIORITY: dict[str, float] = {
    "official_fact": 1.00,
    "user_confirmed": 0.85,
    "mentor_statement": 0.72,
    "long_term_memory": 0.65,
    "model_inference": 0.40,
}

# Slots where a single entity should hold one canonical current value (others can coexist)
SINGLE_VALUE_SLOTS: frozenset[str] = frozenset(
    {
        "school_tier",
        "background_school",
        "major",
        "grade",
        "gpa",
        "avg_score",
        "rank_pct",
        "available_weekly_hours",
        "available_time_pattern",
        "current_stance",
    }
)


def _norm_val(val: Any) -> str:
    if isinstance(val, list):
        return ",".join(sorted(str(x).strip().lower() for x in val if str(x).strip()))
    return str(val if val is not None else "").strip().lower()


def _bigrams(text: str) -> set[str]:
    clean = re.sub(r"[\s，。；：、！？!?;,.:（）()\[\]“”\"'《》<>]", "", text or "").lower()
    if len(clean) < 2:
        return {clean} if clean else set()
    return {clean[i : i + 2] for i in range(len(clean) - 1)}


class TraceableMemoryRecord(BaseModel):
    """Single traceable, versioned memory unit (Image Gap 2 & Research Points 5–6)."""

    model_config = ConfigDict(extra="forbid")

    memory_id: str = Field(default_factory=lambda: f"TMEM_{uuid4().hex[:10]}")
    tier: MemoryTier = "long_term_fact"
    slot_key: str = "general"
    value: Any = ""
    text: str = Field(min_length=1, max_length=500)
    owner_id: str = "student"  # Who owns access rights ("student", "host_butler", mentor role_id, or "shared")
    subject_id: str = "student"  # Entity this memory is about
    source: MemorySourceKind = "user_confirmed"
    source_ref: str = ""  # utterance_id or evidence_id
    turn_index: int = 0
    timestamp: float = Field(default_factory=time.time)
    valid_from: float = Field(default_factory=time.time)
    valid_until: float | None = None
    confidence: float = Field(default=0.8, ge=0.0, le=1.0)
    salience: float = Field(default=0.7, ge=0.0, le=1.0)
    version: int = 1
    supersedes: list[str] = Field(default_factory=list)
    superseded_by: str | None = None
    status: MemoryStatus = "verified"
    conflict_with: list[str] = Field(default_factory=list)
    access_count: int = 0
    last_accessed_at: float | None = None
    review_note: str = ""


class MemoryConflictRecord(BaseModel):
    """Explicit auditable conflict record linking competing memory versions."""

    model_config = ConfigDict(extra="forbid")

    conflict_id: str = Field(default_factory=lambda: f"MCONF_{uuid4().hex[:8]}")
    subject_id: str
    slot_key: str
    existing_memory_id: str
    existing_value: Any = ""
    existing_source: str = ""
    existing_confidence: float = 0.0
    incoming_memory_id: str
    incoming_value: Any = ""
    incoming_source: str = ""
    incoming_confidence: float = 0.0
    detected_turn: int = 0
    detected_at: float = Field(default_factory=time.time)
    resolution_policy: str = "pending_review"  # auto_superseded | retained_candidate_for_review | resolved_manual
    status: Literal["open", "resolved"] = "open"
    winning_memory_id: str | None = None
    review_note: str = ""


class MemoryOperationLog(BaseModel):
    """Audit event for every write / update / merge / forget / conflict resolution."""

    model_config = ConfigDict(extra="forbid")

    op_id: str = Field(default_factory=lambda: f"MOP_{uuid4().hex[:8]}")
    operation: Literal["write", "update", "merge", "forget", "conflict_detected", "conflict_resolved"]
    memory_id: str
    slot_key: str = ""
    turn_index: int = 0
    timestamp: float = Field(default_factory=time.time)
    detail: str = ""


class TraceableMemoryStore(BaseModel):
    """Serializable container persisted inside SharedWorldModel."""

    model_config = ConfigDict(extra="forbid")

    records: list[TraceableMemoryRecord] = Field(default_factory=list)
    conflicts: list[MemoryConflictRecord] = Field(default_factory=list)
    operations: list[MemoryOperationLog] = Field(default_factory=list)

    def active_records(self) -> list[TraceableMemoryRecord]:
        return [r for r in self.records if r.status in {"verified", "candidate", "conflicted"}]

    def open_conflicts(self) -> list[MemoryConflictRecord]:
        return [c for c in self.conflicts if c.status == "open"]

    def summary(self) -> dict[str, Any]:
        by_tier: dict[str, int] = {}
        by_status: dict[str, int] = {}
        for r in self.records:
            by_tier[r.tier] = by_tier.get(r.tier, 0) + 1
            by_status[r.status] = by_status.get(r.status, 0) + 1
        return {
            "total_records": len(self.records),
            "active_records": len(self.active_records()),
            "by_tier": by_tier,
            "by_status": by_status,
            "open_conflicts": len(self.open_conflicts()),
            "total_conflicts": len(self.conflicts),
            "recent_operations": [op.model_dump() for op in self.operations[-10:]],
        }


class TraceableMemoryManager:
    """Manages hierarchical memory write/update/merge/forget, conflict resolution & joint retrieval."""

    def __init__(
        self,
        store: TraceableMemoryStore | None = None,
        *,
        half_life_s: float = 14 * 24 * 3600,
    ) -> None:
        self.store = store if store is not None else TraceableMemoryStore()
        self.half_life_s = max(60.0, float(half_life_s))

    def _log(self, operation: Any, memory_id: str, slot_key: str, turn_index: int, detail: str) -> None:
        self.store.operations.append(
            MemoryOperationLog(
                operation=operation,
                memory_id=memory_id,
                slot_key=slot_key,
                turn_index=turn_index,
                detail=detail[:240],
            )
        )
        if len(self.store.operations) > 200:
            self.store.operations = self.store.operations[-200:]

    def _find_by_id(self, memory_id: str) -> TraceableMemoryRecord | None:
        for rec in self.store.records:
            if rec.memory_id == memory_id:
                return rec
        return None

    def write(
        self,
        *,
        tier: MemoryTier,
        slot_key: str,
        value: Any,
        text: str,
        owner_id: str = "student",
        subject_id: str = "student",
        source: MemorySourceKind = "user_confirmed",
        source_ref: str = "",
        turn_index: int = 0,
        confidence: float | None = None,
        salience: float = 0.7,
        valid_until: float | None = None,
        review_note: str = "",
    ) -> tuple[TraceableMemoryRecord, MemoryConflictRecord | None]:
        """Write or version-update a traceable memory record with conflict & candidate gating."""
        now = time.time()
        clean_text = (text or f"{slot_key}={value}").strip()[:500]
        eff_conf = (
            max(0.0, min(1.0, float(confidence)))
            if confidence is not None
            else SOURCE_PRIORITY.get(source, 0.4)
        )
        incoming_strength = SOURCE_PRIORITY.get(source, 0.4) * 0.65 + eff_conf * 0.35

        # 1. Exact duplicate / reinforcement -> merge instead of duplicating
        norm_new = _norm_val(value)
        for existing in self.store.records:
            if (
                existing.status in {"verified", "candidate"}
                and existing.subject_id == subject_id
                and existing.slot_key == slot_key
                and _norm_val(existing.value) == norm_new
                and norm_new != ""
            ):
                merged = self.merge(
                    existing.memory_id,
                    additional_text=clean_text,
                    source=source,
                    source_ref=source_ref,
                    turn_index=turn_index,
                    confidence=eff_conf,
                )
                return merged, None

        # 2. Conflict check for single-value slots or explicit polarity contradictions
        conflicting = self.detect_conflicts(subject_id=subject_id, slot_key=slot_key, incoming_value=value)
        if conflicting:
            primary_existing = conflicting[-1]
            existing_strength = (
                SOURCE_PRIORITY.get(primary_existing.source, 0.4) * 0.65 + primary_existing.confidence * 0.35
            )
            # Decide: versioned auto-supersede ONLY if incoming source is >= existing AND confident (>=0.75)
            can_auto_supersede = (
                SOURCE_PRIORITY.get(source, 0.4) >= SOURCE_PRIORITY.get(primary_existing.source, 0.4)
                and incoming_strength >= existing_strength - 0.05
                and eff_conf >= 0.75
            )
            if can_auto_supersede:
                new_rec = TraceableMemoryRecord(
                    tier=tier,
                    slot_key=slot_key,
                    value=value,
                    text=clean_text,
                    owner_id=owner_id,
                    subject_id=subject_id,
                    source=source,
                    source_ref=source_ref,
                    turn_index=turn_index,
                    timestamp=now,
                    valid_from=now,
                    valid_until=valid_until,
                    confidence=eff_conf,
                    salience=salience,
                    version=primary_existing.version + 1,
                    supersedes=[primary_existing.memory_id],
                    status="verified",
                    review_note=review_note or f"由第{turn_index}轮更高/同等强度证据版本化覆盖旧值",
                )
                primary_existing.status = "superseded"
                primary_existing.superseded_by = new_rec.memory_id
                primary_existing.valid_until = now
                self.store.records.append(new_rec)
                conflict = MemoryConflictRecord(
                    subject_id=subject_id,
                    slot_key=slot_key,
                    existing_memory_id=primary_existing.memory_id,
                    existing_value=primary_existing.value,
                    existing_source=primary_existing.source,
                    existing_confidence=primary_existing.confidence,
                    incoming_memory_id=new_rec.memory_id,
                    incoming_value=value,
                    incoming_source=source,
                    incoming_confidence=eff_conf,
                    detected_turn=turn_index,
                    resolution_policy="auto_superseded",
                    status="resolved",
                    winning_memory_id=new_rec.memory_id,
                    review_note=f"依据证据强度({source} >= {primary_existing.source})版本化更新为 v{new_rec.version}",
                )
                self.store.conflicts.append(conflict)
                self._log(
                    "update",
                    new_rec.memory_id,
                    slot_key,
                    turn_index,
                    f"版本化更新 {slot_key}: {primary_existing.value} -> {value} (supersedes {primary_existing.memory_id})",
                )
                self._trim()
                return new_rec, conflict

            # Uncertain or weaker source -> NEVER overwrite verified fact! Retain as candidate + open conflict!
            cand_rec = TraceableMemoryRecord(
                tier=tier,
                slot_key=slot_key,
                value=value,
                text=clean_text,
                owner_id=owner_id,
                subject_id=subject_id,
                source=source,
                source_ref=source_ref,
                turn_index=turn_index,
                timestamp=now,
                valid_from=now,
                valid_until=valid_until,
                confidence=eff_conf,
                salience=salience,
                version=primary_existing.version + 1,
                status="candidate",
                conflict_with=[primary_existing.memory_id],
                review_note=review_note or "与已验证记忆存在冲突且证据强度不足，保留为候选待复核",
            )
            if cand_rec.memory_id not in primary_existing.conflict_with:
                primary_existing.conflict_with.append(cand_rec.memory_id)
            self.store.records.append(cand_rec)
            conflict = MemoryConflictRecord(
                subject_id=subject_id,
                slot_key=slot_key,
                existing_memory_id=primary_existing.memory_id,
                existing_value=primary_existing.value,
                existing_source=primary_existing.source,
                existing_confidence=primary_existing.confidence,
                incoming_memory_id=cand_rec.memory_id,
                incoming_value=value,
                incoming_source=source,
                incoming_confidence=eff_conf,
                detected_turn=turn_index,
                resolution_policy="retained_candidate_for_review",
                status="open",
                winning_memory_id=None,
                review_note="保留既有已验证记忆，新信息置为 candidate 待用户或管家复核",
            )
            self.store.conflicts.append(conflict)
            self._log(
                "conflict_detected",
                cand_rec.memory_id,
                slot_key,
                turn_index,
                f"冲突拦截 {slot_key}: 已有={primary_existing.value}({primary_existing.source}) vs 新候补={value}({source})",
            )
            self._trim()
            return cand_rec, conflict

        # 3. Brand new record -> uncertain inferences enter as `candidate`, strong sources as `verified`
        init_status: MemoryStatus = "verified" if (source in {"official_fact", "user_confirmed"} or eff_conf >= 0.65) else "candidate"
        rec = TraceableMemoryRecord(
            tier=tier,
            slot_key=slot_key,
            value=value,
            text=clean_text,
            owner_id=owner_id,
            subject_id=subject_id,
            source=source,
            source_ref=source_ref,
            turn_index=turn_index,
            timestamp=now,
            valid_from=now,
            valid_until=valid_until,
            confidence=eff_conf,
            salience=salience,
            version=1,
            status=init_status,
            review_note=review_note or ("直接确认入库" if init_status == "verified" else "低置信候选状态，待进一步核验"),
        )
        self.store.records.append(rec)
        self._log("write", rec.memory_id, slot_key, turn_index, f"写入[{tier}/{init_status}] {slot_key}={str(value)[:60]}")
        self._trim()
        return rec, None

    def detect_conflicts(
        self,
        *,
        subject_id: str,
        slot_key: str,
        incoming_value: Any,
    ) -> list[TraceableMemoryRecord]:
        """Detect active records that contradict the incoming value for the same subject & slot."""
        norm_in = _norm_val(incoming_value)
        if not norm_in:
            return []
        hits: list[TraceableMemoryRecord] = []
        for rec in self.store.records:
            if rec.status != "verified" or rec.subject_id != subject_id or rec.slot_key != slot_key:
                continue
            norm_ex = _norm_val(rec.value)
            if not norm_ex or norm_ex == norm_in:
                continue
            if slot_key in SINGLE_VALUE_SLOTS:
                hits.append(rec)
            elif slot_key in {"target_schools", "excluded_schools", "negated_intents"}:
                # Polarity conflict across target vs excluded
                continue
        # Cross-slot polarity conflict: target_schools vs excluded_schools
        if slot_key == "target_schools":
            for rec in self.store.records:
                if rec.status == "verified" and rec.subject_id == subject_id and rec.slot_key == "excluded_schools":
                    if _norm_val(rec.value) and _norm_val(rec.value) in norm_in:
                        hits.append(rec)
        elif slot_key == "excluded_schools":
            for rec in self.store.records:
                if rec.status == "verified" and rec.subject_id == subject_id and rec.slot_key == "target_schools":
                    if _norm_val(rec.value) and norm_in in _norm_val(rec.value):
                        hits.append(rec)
        return hits

    def merge(
        self,
        memory_id: str,
        *,
        additional_text: str = "",
        source: MemorySourceKind = "user_confirmed",
        source_ref: str = "",
        turn_index: int = 0,
        confidence: float | None = None,
    ) -> TraceableMemoryRecord:
        """Merge corroborating evidence into an existing record, boosting confidence and preserving provenance."""
        rec = self._find_by_id(memory_id)
        if rec is None:
            raise KeyError(f"未找到记忆单元：{memory_id}")
        eff_conf = confidence if confidence is not None else SOURCE_PRIORITY.get(source, 0.5)
        # Bayesian-like confidence reinforcement capped at 0.99
        rec.confidence = round(min(0.99, 1.0 - (1.0 - rec.confidence) * (1.0 - 0.5 * eff_conf)), 4)
        if SOURCE_PRIORITY.get(source, 0.0) > SOURCE_PRIORITY.get(rec.source, 0.0):
            rec.source = source
        if source_ref and source_ref not in rec.source_ref:
            rec.source_ref = ",".join(filter(None, [rec.source_ref, source_ref]))[:160]
        if rec.status == "candidate" and rec.confidence >= 0.72:
            rec.status = "verified"
        if additional_text and additional_text not in rec.text and len(rec.text) + len(additional_text) < 480:
            rec.text = f"{rec.text}；{additional_text}"
        rec.version += 1
        rec.timestamp = time.time()
        rec.review_note = f"第{turn_index}轮多源合并增强（置信度={rec.confidence:.2f}）"
        self._log("merge", rec.memory_id, rec.slot_key, turn_index, rec.review_note)
        return rec

    def resolve_conflict(
        self,
        conflict_id: str,
        *,
        decision: Literal["accept_new", "keep_existing", "merge"],
        reviewer: str = "host_butler",
        note: str = "",
        turn_index: int = 0,
    ) -> MemoryConflictRecord:
        """Explicitly review and resolve an open memory conflict with full audit trail."""
        conflict = next((c for c in self.store.conflicts if c.conflict_id == conflict_id), None)
        if conflict is None:
            raise KeyError(f"未找到冲突记录：{conflict_id}")
        existing = self._find_by_id(conflict.existing_memory_id)
        incoming = self._find_by_id(conflict.incoming_memory_id)
        now = time.time()

        if decision == "accept_new":
            if existing is not None:
                existing.status = "superseded"
                existing.superseded_by = conflict.incoming_memory_id
                existing.valid_until = now
            if incoming is not None:
                incoming.status = "verified"
                incoming.supersedes = list(dict.fromkeys([*incoming.supersedes, conflict.existing_memory_id]))
                incoming.review_note = note or f"由 {reviewer} 复核采纳新版本"
            conflict.winning_memory_id = conflict.incoming_memory_id
        elif decision == "keep_existing":
            if incoming is not None:
                incoming.status = "forgotten"
                incoming.review_note = note or f"由 {reviewer} 复核驳回候选冲突"
            if existing is not None:
                existing.status = "verified"
                existing.review_note = note or f"由 {reviewer} 复核保留已验证版本"
            conflict.winning_memory_id = conflict.existing_memory_id
        else:  # merge
            if existing is not None and incoming is not None:
                merged_val = (
                    list(dict.fromkeys([*(existing.value if isinstance(existing.value, list) else [existing.value]),
                                        *(incoming.value if isinstance(incoming.value, list) else [incoming.value])]))
                )
                existing.value = merged_val
                existing.text = f"{existing.text} / 补充：{incoming.text}"[:500]
                existing.version += 1
                existing.status = "verified"
                existing.review_note = note or f"由 {reviewer} 合并双方记忆"
                incoming.status = "superseded"
                incoming.superseded_by = existing.memory_id
            conflict.winning_memory_id = conflict.existing_memory_id

        conflict.status = "resolved"
        conflict.resolution_policy = f"resolved_manual:{decision}"
        conflict.review_note = note or f"{reviewer} 执行 {decision}"
        self._log(
            "conflict_resolved",
            conflict.winning_memory_id or conflict.existing_memory_id,
            conflict.slot_key,
            turn_index,
            f"冲突 {conflict_id} 已由 {reviewer} 裁决：{decision}",
        )
        return conflict

    def forget(
        self,
        *,
        memory_id: str | None = None,
        min_retention_score: float = 0.22,
        now: float | None = None,
        turn_index: int = 0,
        reason: str = "selective_decay_forgetting",
    ) -> list[str]:
        """Selective forgetting by explicit ID or time-decay × salience × validity (preserving audit tombstone)."""
        ts = time.time() if now is None else now
        forgotten_ids: list[str] = []

        if memory_id:
            rec = self._find_by_id(memory_id)
            if rec is None:
                raise KeyError(f"未找到记忆单元：{memory_id}")
            rec.status = "forgotten"
            rec.valid_until = ts
            rec.review_note = reason
            forgotten_ids.append(rec.memory_id)
            self._log("forget", rec.memory_id, rec.slot_key, turn_index, f"显式遗忘：{reason}")
            return forgotten_ids

        for rec in self.store.records:
            if rec.status in {"forgotten", "superseded"}:
                continue
            # Never auto-forget high-salience verified core identity facts unless explicitly expired
            expired = rec.valid_until is not None and ts > rec.valid_until
            age_s = max(0.0, ts - rec.timestamp)
            decay = 0.5 ** (age_s / self.half_life_s)
            access_boost = min(0.25, 0.05 * rec.access_count)
            retention = 0.45 * decay + 0.35 * rec.salience + 0.20 * rec.confidence + access_boost
            protected_core = rec.tier == "long_term_fact" and rec.status == "verified" and rec.salience >= 0.80
            if expired or (not protected_core and retention < min_retention_score):
                rec.status = "forgotten"
                rec.review_note = f"{reason}(retention={retention:.3f}, expired={expired})"
                forgotten_ids.append(rec.memory_id)
                self._log("forget", rec.memory_id, rec.slot_key, turn_index, rec.review_note)

        return forgotten_ids

    def retrieve(
        self,
        query: str,
        *,
        task_topic: str = "",
        requester_role: str = "host_butler",
        allowed_owners: Iterable[str] | None = None,
        tiers: Iterable[MemoryTier] | None = None,
        include_candidates: bool = False,
        top_k: int = 6,
        now: float | None = None,
    ) -> list[dict[str, Any]]:
        """Joint dynamic retrieval: semantic × time_decay × salience × task_relevance × confidence + ACL."""
        ts = time.time() if now is None else now
        allowed_set = set(allowed_owners) if allowed_owners is not None else None
        tier_set = set(tiers) if tiers is not None else None
        valid_statuses = {"verified", "candidate"} if include_candidates else {"verified"}

        q_grams = _bigrams(query)
        t_grams = _bigrams(task_topic)
        scored: list[tuple[float, TraceableMemoryRecord, dict[str, float]]] = []

        for rec in self.store.records:
            if rec.status not in valid_statuses:
                continue
            if rec.valid_until is not None and ts > rec.valid_until:
                continue
            if tier_set is not None and rec.tier not in tier_set:
                continue
            # Strict cross-role memory isolation (Research Point 8)
            if requester_role != "host_butler":
                if allowed_set is not None and rec.owner_id not in allowed_set and rec.owner_id != "shared":
                    continue
                if allowed_set is None and rec.owner_id not in {requester_role, "student", "shared"}:
                    continue

            r_grams = _bigrams(f"{rec.slot_key} {rec.text}")
            sem = (len(q_grams & r_grams) / len(q_grams | r_grams)) if (q_grams and r_grams) else 0.0
            age_s = max(0.0, ts - rec.timestamp)
            decay = 0.5 ** (age_s / self.half_life_s)
            task_rel = (
                1.0
                if (task_topic and (task_topic in rec.text or task_topic == rec.slot_key or bool(t_grams & r_grams)))
                else 0.25
            )
            trust = 0.6 * rec.confidence + 0.4 * SOURCE_PRIORITY.get(rec.source, 0.4)
            total = (
                0.34 * sem
                + 0.18 * decay
                + 0.18 * rec.salience
                + 0.15 * task_rel
                + 0.15 * trust
            )
            scored.append(
                (
                    round(total, 4),
                    rec,
                    {
                        "semantic": round(sem, 4),
                        "time_decay": round(decay, 4),
                        "salience": round(rec.salience, 4),
                        "task_relevance": round(task_rel, 4),
                        "evidence_trust": round(trust, 4),
                    },
                )
            )

        scored.sort(key=lambda item: (-item[0], -item[1].turn_index))
        hits: list[dict[str, Any]] = []
        for score, rec, breakdown in scored[: max(1, top_k)]:
            rec.access_count += 1
            rec.last_accessed_at = ts
            hits.append(
                {
                    "score": score,
                    "breakdown": breakdown,
                    "record": rec.model_dump(),
                }
            )
        return hits

    def _trim(self, max_records: int = 160) -> None:
        if len(self.store.records) <= max_records:
            return
        # Prefer trimming forgotten/superseded records first while preserving active verified ones
        active = [r for r in self.store.records if r.status in {"verified", "candidate", "conflicted"}]
        inactive = [r for r in self.store.records if r.status in {"forgotten", "superseded"}]
        keep_inactive = max(20, max_records - len(active))
        self.store.records = [*inactive[-keep_inactive:], *active[-max_records:]][-max_records:]


def sync_world_profile_to_traceable_memory(
    manager: TraceableMemoryManager,
    *,
    profile: Any,
    context_ledger: dict[str, Any] | None = None,
    utterance_id: str = "",
    turn_index: int = 0,
    source: MemorySourceKind = "user_confirmed",
) -> list[dict[str, Any]]:
    """Synchronize confirmed student profile & ledger slots into TraceableMemoryStore."""
    events: list[dict[str, Any]] = []
    ledger = context_ledger if isinstance(context_ledger, dict) else {}

    slot_pairs: list[tuple[str, Any, str, float]] = [
        ("school_tier", getattr(profile, "school_tier", None) or ledger.get("school_tier"), "院校层次", 0.92),
        ("background_school", ledger.get("background_school"), "本科院校", 0.92),
        ("major", getattr(profile, "major", None) or ledger.get("major"), "专业背景", 0.92),
        ("grade", getattr(profile, "grade", None) or ledger.get("grade_detail") or ledger.get("grade"), "年级阶段", 0.88),
        ("gpa", getattr(profile, "gpa", None) if getattr(profile, "gpa", None) is not None else ledger.get("gpa"), "绩点GPA", 0.90),
        ("avg_score", getattr(profile, "avg_score", None), "均分", 0.88),
        ("rank_pct", getattr(profile, "rank_pct", None) if getattr(profile, "rank_pct", None) is not None else ledger.get("rank_pct"), "专业排名百分比", 0.90),
        ("completed_courses", getattr(profile, "completed_courses", None) or ledger.get("completed_courses"), "已修核心课程", 0.86),
        ("available_weekly_hours", getattr(profile, "available_weekly_hours", None) or ledger.get("available_weekly_hours"), "每周可用时间(小时)", 0.88),
        ("available_time_pattern", getattr(profile, "available_time_pattern", None) or ledger.get("available_time_pattern"), "可用时间形态", 0.80),
        ("target_paths", getattr(profile, "target_paths", None) or ledger.get("target_paths"), "意向升学/学业路径", 0.86),
    ]

    for key, val, cn_label, salience in slot_pairs:
        if val in (None, "", []):
            continue
        txt_val = "、".join(str(x) for x in val) if isinstance(val, list) else str(val)
        rec, conflict = manager.write(
            tier="long_term_fact",
            slot_key=key,
            value=val,
            text=f"{cn_label}：{txt_val}",
            owner_id="student",
            subject_id="student",
            source=source,
            source_ref=utterance_id,
            turn_index=turn_index,
            salience=salience,
        )
        events.append(
            {
                "memory_id": rec.memory_id,
                "slot_key": key,
                "status": rec.status,
                "version": rec.version,
                "conflict": conflict.model_dump() if conflict else None,
            }
        )
    return events
