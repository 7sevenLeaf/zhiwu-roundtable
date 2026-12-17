"""Bounded domestic admissions planning over scoped evidence."""
import inspect
import json
import os
import re
import time
from concurrent.futures import CancelledError
from pathlib import Path
from threading import Lock

import yaml
from pydantic import TypeAdapter, ValidationError

from .butler.host_engine import ButlerHostAgent
from .collaboration.admission_materials import (
    MATERIAL_LOOKUP_GUIDANCE,
    asks_where_to_check_materials,
    material_requirement,
    official_material_excerpt,
)
from .collaboration.admissions_hierarchy import (
    build_admissions_reality_facts,
    critique_mentor_draft,
)
from .collaboration.consistency import check_turn, enforce
from .collaboration.context_memory_bot import (
    TARGET_GROUP_EXPANSIONS,
    extract_turn_context_facts,
    has_hybrid_domestic_and_overseas,
    render_mentor_student_archive,
)
from .collaboration.mas_roundtable_v1_17 import (
    MultiAgentDiscussionLoop,
    build_grounded_complete_mentor_reply,
    emotion_4d_tone_directive,
)
from .collaboration.protocols import EvidenceItem, ReplySegment, TurnResult
from .collaboration.reply_formatter import (
    format_mentor_step_paragraphs,
    join_segments_preserving_paragraphs,
)
from .collaboration.response_verifier import BLOCKING_FLAGS, DraftSegment, check_segment
from .collaboration.response_weight import render_budget_prompt_directive
from .collaboration.role_boundary_engine import (
    audit_role_boundary,
    render_role_boundary_prompt,
)
from .collaboration.shared_memory_bus import _HARD_OOD_RE, SharedMemoryBus
from .collaboration.turn_scheduler import TurnScheduler
from .gating.confidence_gate import ConfidenceGate
from .gating.intent_guard import IntentGuard
from .models.local_hf_provider import LocalHFProvider
from .models.openai_compat import OpenAICompatProvider
from .models.registry import BlindAnonymizer, ModelRegistry
from .mvp_personas import (
    PATTERNS,
    PersonaDirectory,
    detect_topic,
    guard_boundary,
    persona_with_snapshot,
    snapshot_applies,
    snapshot_context,
)
from .ops import CircuitBreaker
from .persona_lab.emotion import (
    EMOTION_JUDGE_INSTRUCTION,
    EmotionEvaluator,
    EmotionEvent,
    EmotionStrategy,
    MentorEmotionState,
    decay_toward_baseline,
    reaction_probabilities,
    reaction_stage,
    render_deescalation_guidance,
    render_guidance,
    strategy_for,
)
from .persona_lab.empathy_engine import (
    attenuate_untriggered_emotion_words,
    render_empathy_mentor_directive,
    strip_hollow_empathy_openers,
)
from .persona_lab.quality import emotion_quality
from .persona_lab.v1_15_formal_json_contract import (
    FORMAL_JSON_SYSTEM_BASE_V1_15,
)
from .persona_lab.v1_16_fine_grained_attribution import (
    build_numeric_doc_aliases,
    citefix_verify_and_reanchor_v1_16,
    parse_and_repair_front_json_v1_16,
)
from .persona_lab.v1_17_emotion_appraisal import detect_student_distress
from .plugins import PluginHookContext, get_plugin_manager
from .retrieval.evidence_packer import EvidencePacker
from .retrieval.vector_store import VerifiedVectorStore
from .retrieval.web_search_bot import WebSearchAgent
from .substrate.energy_pool import SharedEnergyPool
from .substrate.layered_persona import teacher_persona
from .substrate.memory_retriever import MemoryRetriever, dedupe_units
from .substrate.world_model import SpeechRecord

ROOT = Path(__file__).resolve().parents[2]
DRAFTS = TypeAdapter(list[DraftSegment])
SLOTS = dict(school_tier="院校层次", major="专业", grade="年级", academic_record="均分、绩点或排名", target_paths="目标升学路径")
# 没有 token logprob 时的替代置信度：全片段有依据才放行，否则低于门限触发盲评。
VERIFIED_CONFIDENCE = 0.90
UNVERIFIED_CONFIDENCE = 0.55


def _error_entry(stage, exc):
    """把被降级的异常转成结构化记录，便于在 debug_meta 与降级事件中排查。"""
    return {"stage": stage, "type": type(exc).__name__, "detail": str(exc)[:200]}


def _extract_cited_refs(
    prose: str,
    alias_to_canon: dict[str, str],
    documents: dict,
    docs_map: dict[str, str] | None,
) -> list[str]:
    """Extract canonical evidence refs ([WEB_*]/[KB_*]/[FACT_*]/[CNG_*] or numeric [1] aliases) cited in prose."""
    cited: list[str] = []
    for ref in re.findall(r"\[((?:WEB|KB|FACT|CNG)_[A-Za-z0-9_\-\.]+|\d+)\]", prose):
        canon = alias_to_canon.get(ref, ref)
        if canon in documents or canon in (docs_map or {}):
            cited.append(canon)
    return list(dict.fromkeys(cited))


def _resolve_numeric_citation_aliases(
    prose: str,
    alias_to_canon: dict[str, str],
    documents: dict,
    docs_map: dict[str, str] | None,
) -> str:
    """Rewrite resolved numeric aliases ([1] -> [WEB_1]) so check_segment verifies canonical refs instead of flagging '1'."""
    if not prose or not alias_to_canon:
        return prose

    def _repl(match: re.Match[str]) -> str:
        num = match.group(1)
        canon = alias_to_canon.get(num)
        if canon and (canon in documents or canon in (docs_map or {})):
            return f"[{canon}]"
        return match.group(0)

    return re.sub(r"\[(\d+)\]", _repl, prose)


def _split_for_draft_limit(text: str, max_len: int = 780) -> list[str]:
    """Split text safely into <= max_len chunks (respecting DraftSegment's 800-char ceiling) without dropping content."""
    s = (text or "").strip()
    if not s:
        return []
    if len(s) <= max_len:
        return [s]
    parts: list[str] = []
    buf = ""
    for sent in re.split(r"(?<=[。！？!?；;\n])\s*", s):
        sent = sent.strip()
        if not sent:
            continue
        while len(sent) > max_len:
            if buf:
                parts.append(buf)
                buf = ""
            parts.append(sent[:max_len])
            sent = sent[max_len:]
        if not buf:
            buf = sent
        elif len(buf) + len(sent) + 1 <= max_len:
            buf = f"{buf} {sent}"
        else:
            parts.append(buf)
            buf = sent
    if buf:
        parts.append(buf)
    return parts


def _match_chunks_to_evidence(
    chunks: list[str],
    *,
    cand_refs: list[str],
    cited_refs: list[str],
    docs_map: dict[str, str] | None,
    seg_topic: str,
    max_chunks: int = 6,
) -> list[DraftSegment]:
    """Attach topically overlapping or explicitly cited evidence refs to each prose paragraph/sentence.

    Preserves all chunks beyond `max_chunks` by coalescing overflow into bounded <=780-char segments
    so long 3x/4x TALE answers are neither truncated nor trigger DraftSegment ValidationError.
    """
    doc_tok_map = {
        rid: set(re.findall(r"[\u4e00-\u9fff]{2,}|408|985|211", str((docs_map or {}).get(rid, ""))))
        for rid in cand_refs
    }
    normalized_chunks: list[str] = []
    if len(chunks) > max_chunks and max_chunks >= 1:
        head = list(chunks[: max_chunks - 1])
        tail = " ".join(c.strip() for c in chunks[max_chunks - 1 :] if c.strip())
        raw_groups = [*head, tail] if tail else head
    else:
        raw_groups = list(chunks)
    for grp in raw_groups:
        normalized_chunks.extend(_split_for_draft_limit(grp, max_len=780))

    drafts: list[DraftSegment] = []
    for chunk in normalized_chunks:
        c_toks = set(re.findall(r"[\u4e00-\u9fff]{2,}|408|985|211", chunk))
        matched = [
            rid
            for rid in cand_refs
            if len(c_toks & doc_tok_map.get(rid, set())) >= 2
            or (rid in cited_refs and rid in chunk)
        ]
        drafts.append(DraftSegment(text=chunk, topic=seg_topic, evidence_refs=matched[:2]))
    return drafts


def _build_atomic_front_drafts(
    repaired: dict,
    *,
    docs_map: dict[str, str],
    documents: dict,
    query: str,
    role,
    default_topic: str,
) -> list[DraftSegment]:
    """VeriScore (EMNLP 2024) + FActScore (EMNLP 2023) atomic verifiable-fact vs advisory split.

    When FRONT JSON emits both `f` (verifiable fact) and `a` (personalized advice), keep them as two
    atomic DraftSegments so `check_segment` verifies `f` strictly against `[KB_*]` without student
    profile slots/advice diluting bigram overlap or `_anchors`, and never strips `[KB_*]` from `f`.
    """
    final_txt = repaired["text"][:750]
    final_refs = list(repaired["refs"][:6])
    fact_txt = (repaired.get("fact_text") or "").strip()[:320]
    advice_txt = (repaired.get("advice_text") or "").strip()[:480]

    if final_refs and docs_map:
        cf = citefix_verify_and_reanchor_v1_16(
            reply_text=final_txt,
            fact_text=fact_txt,
            advice_text=advice_txt,
            docs_by_id={k: d.mentor_response[:400] for k, d in documents.items()},
            valid_doc_ids=list(documents.keys()),
            query=query,
        )
        if cf["fixed_reply"]:
            final_txt = cf["fixed_reply"][:750]
            final_refs = list(cf["fixed_refs"][:6])

    seg_topic = repaired["topic"] if role.accepts(repaired["topic"]) else default_topic
    if fact_txt and advice_txt:
        # Clean duplicate identical inline ref tags & stray ". 。" punctuation artifacts
        if final_refs:
            primary_ref = final_refs[0]
            # Keep only refs actually cited inside fact_txt (or primary_ref) so unused advice refs never trigger citation_unsupported
            fact_refs = [r for r in final_refs if f"[{r}]" in fact_txt] or [primary_ref]
            for r in fact_refs:
                tag = f"[{r}]"
                if fact_txt.count(tag) > 1:
                    first_pos = fact_txt.find(tag) + len(tag)
                    fact_txt = fact_txt[:first_pos] + fact_txt[first_pos:].replace(tag, "")
            if not any(f"[{r}]" in fact_txt for r in fact_refs):
                fact_txt = f"{fact_txt.rstrip('。.')} [{fact_refs[0]}]。"
            fact_txt = re.sub(r"\.\s*。", "。", fact_txt).strip()
        else:
            fact_refs = []
        advice_txt = re.sub(r"\.\s*。", "。", advice_txt).strip()
        return [
            DraftSegment(text=fact_txt[:750], topic=seg_topic, evidence_refs=fact_refs),
            DraftSegment(text=advice_txt[:750], topic=seg_topic, evidence_refs=[]),
        ]
    return [DraftSegment(text=final_txt, topic=seg_topic, evidence_refs=final_refs)]


class DomesticMVP:
    def __init__(self, configs=ROOT / "configs", artifacts=ROOT / "artifacts/mvp/domestic", *,
                 registry=None, retrieve=None, guard=None, constraint=None):
        configs = Path(configs)
        self.personas = PersonaDirectory(configs / "personas")
        self.registry = registry or ModelRegistry.from_yaml(str(configs / "models.yaml"))
        self.guard = guard or IntentGuard()
        self.constraint = constraint
        self.facts = {f["id"]: f for f in json.loads((configs / "mvp_facts.json").read_text(encoding="utf-8-sig"))}
        self.cfg = yaml.safe_load((configs / "collaboration.yaml").read_text(encoding="utf-8-sig"))["domestic_mvp"]
        self.gate = ConfidenceGate(self.cfg["confidence_threshold"])
        self.emotion = EmotionEvaluator()
        # v4.0.0 Butler Host (主持人 = 管家) unified orchestration kernel + pluggable domain pack
        self.butler_host = ButlerHostAgent()
        # Multi-agent roundtable orchestrator powered by Butler Host + Supervisor + AdminSecretary
        self.roundtable_loop = MultiAgentDiscussionLoop(
            emotion_evaluator=self.emotion,
            butler_host=self.butler_host,
        )
        # Live context-aware WebSearchAgent (Codex-style keyword extraction + live web enrichment)
        self.web_search_bot = WebSearchAgent()
        # rules 为默认的确定性路径；llm 启用语义评估，失败自动回退规则。
        self.emotion_mode = os.environ.get("COLLAB_MAS_EMOTION_EVALUATOR", "rules").strip().lower()
        self.scheduler = TurnScheduler(self.cfg.get("scheduler"))
        self.memory = MemoryRetriever()
        # 上游容错：有界重试 + 按 provider 熔断，避免持续故障拖垮整条回合。
        self.llm_retries = int(os.environ.get("COLLAB_MAS_LLM_RETRIES", "2"))
        self._breakers = {}
        self._breaker_lock = Lock()
        self.stats = {"llm_retries_total": 0, "llm_circuit_open_total": 0}
        if retrieve is None:
            store = VerifiedVectorStore(str(artifacts), allowed_splits=["train"])
            indexed_facts = {
                row["kb_doc_id"]: (row["mentor_response"], row["source_url"], row["policy_year"])
                for row in store.mentor_chunks if row["kb_scope"] == "public_admissions"
            }
            if indexed_facts != {key: (f["text"], f["url"], f["year"]) for key, f in self.facts.items()}:
                raise ValueError("Official facts differ from the indexed release")
            try:
                from huggingface_hub import snapshot_download

                snapshot = snapshot_download(
                    store.manifest["embedding_model"],
                    revision=store.manifest["embedding_revision"],
                    local_files_only=True,
                )
                retrieve = EvidencePacker(
                    store,
                    embedding_model=snapshot,
                    min_relevance_sim=self.cfg["min_relevance_sim"],
                ).retrieve_scoped
            except Exception:
                # Graceful offline lexical retriever over the exact verified `mentor_chunks` when E5 snapshot is not cached locally.
                chunks_snapshot = list(store.mentor_chunks)

                def _tok_set(txt: str) -> set[str]:
                    clean = re.sub(r"[\s，。；：、！？!?;,.:（）()\[\]“”\"'《》<>]", "", (txt or "").lower())
                    toks: set[str] = set(re.findall(r"[a-z0-9_]{2,}", clean))
                    for run in re.findall(r"[\u4e00-\u9fff]{2,}", clean):
                        for i in range(len(run) - 1):
                            toks.add(run[i : i + 2])
                    return toks

                def _lexical_retrieve_scoped(query: str, persona: str | None = None) -> list[EvidenceItem]:
                    q_low = (query or "").lower()
                    q_toks = _tok_set(q_low)
                    if not q_toks:
                        return []
                    pub_hits: list[tuple[dict, float]] = []
                    priv_hits: list[tuple[dict, float]] = []
                    for row in chunks_snapshot:
                        scope = row.get("kb_scope", "public_admissions")
                        if scope == "mentor_private" and persona and row.get("mentor_persona_id") != persona:
                            continue
                        if scope == "mentor_private" and not persona:
                            continue
                        doc_txt = f"{row.get('student_context', '')} {row.get('mentor_response', '')} {row.get('source', '')}"
                        d_toks = _tok_set(doc_txt)
                        if not d_toks:
                            continue
                        overlap = len(q_toks & d_toks)
                        if overlap == 0:
                            continue
                        # Precision-biased score + explicit code boosts for official facts (408 / 306 / 复试办法)
                        score = overlap / max(4, min(len(q_toks), len(d_toks)))
                        doc_id = str(row.get("kb_doc_id") or row.get("pair_id") or "")
                        if doc_id == "KB_2027_408" and "408" in q_low:
                            score = max(score, 0.92)
                        elif doc_id == "KB_2027_306" and ("306" in q_low or "临床医学" in q_low):
                            score = max(score, 0.92)
                        elif doc_id == "KB_2027_RETEST" and any(k in q_low for k in ("复试", "初试", "招生简章", "考研", "分数线")):
                            score = max(score, 0.86)
                        if score < 0.32:
                            continue
                        sim = round(min(0.95, 0.65 + 0.30 * min(1.0, score)), 4)
                        if scope == "public_admissions":
                            pub_hits.append((row, sim))
                        else:
                            priv_hits.append((row, sim))
                    pub_hits.sort(key=lambda x: x[1], reverse=True)
                    priv_hits.sort(key=lambda x: x[1], reverse=True)
                    selected = [*pub_hits[:2], *priv_hits[:2]]
                    return [
                        EvidenceItem(
                            evidence_id=row.get("kb_doc_id", row["pair_id"]),
                            source=row["source"],
                            lang=row["lang"],
                            admissions_stage=row["admissions_stage"],
                            relevance_sim=sim,
                            student_context=row["student_context"][:280],
                            mentor_response=row["mentor_response"][:400],
                            kb_scope=row["kb_scope"],
                            mentor_persona_id=row.get("mentor_persona_id"),
                            source_url=row.get("source_url"),
                            policy_year=row.get("policy_year"),
                        )
                        for row, sim in selected
                    ]

                retrieve = _lexical_retrieve_scoped
        self.retrieve = retrieve

    @staticmethod
    def confirmed_from_text(message):
        """Only take explicitly asserted current conditions, never target-school mentions.

        v1.22.4: Augmented with university->tier inference (e.g. 东北大学->985),
        college->major mapping (e.g. 软件学院->软件工程), GPA & rank extraction.
        """
        raw = (message or "").strip()
        if not raw:
            return {}
        has_self_assert = bool(
            re.search(
                r"(?:^|[，,。；;])\s*(?:我(?:目前|现在|本科)?(?:是|在|读|就读|毕业)|本人(?:目前|现在|本科)?(?:是|在|读)|目前(?:大[一二三四五]|研[一二三]|就读))",
                raw,
            )
        )
        if not has_self_assert:
            return {}
        # Support leading self-background, goal-first ("我想考南大。我是211大三均分86。"),
        # and clarification-merged ("原目标；学生补充背景：我是双非一本大三计算机，均分85") inputs.
        candidate_chunks: list[str] = []
        if "学生补充背景：" in raw:
            candidate_chunks.append(raw.split("学生补充背景：", 1)[1])
        lead_chunk = re.split(r"[。；;！？?]|想(?:考|申请|报考|去)|打算|计划|希望|准备(?:考|报考)|纠结", raw, maxsplit=1)[0]
        if lead_chunk.strip():
            candidate_chunks.append(lead_chunk)
        for seg_cl in re.split(r"[。；;！？?\n]+", raw):
            seg_s = seg_cl.strip()
            if seg_s and re.search(
                r"(?:^|[，,])\s*(?:我(?:目前|现在|本科)?(?:是|在|读|就读|毕业)|本人(?:目前|现在|本科)?(?:是|在|读)|目前(?:大[一二三四五]|研[一二三]|就读))",
                seg_s,
            ):
                trimmed = re.split(r"想(?:考|申请|报考|去)|打算|计划|希望|准备(?:考|报考)|纠结", seg_s, maxsplit=1)[0]
                if trimmed.strip():
                    candidate_chunks.append(trimmed)
        safe_chunks = [c.strip() for c in dict.fromkeys(candidate_chunks) if c.strip() and not re.search(r"不是|不确定|如果|假设", c)]
        if not safe_chunks:
            return {}
        chunk = "，".join(safe_chunks)
        updates = {}
        fields = {
            "school_tier": r"(985|211|双非一本|双非|二本)",
            "grade": r"(大[一二三四五]|研[一二三])",
            "major": r"(?:专业[为是：:]|就读于)([\u4e00-\u9fff]{2,16})(?=[，,。；;]|$)",
        }
        for field, pattern in fields.items():
            if match := re.search(pattern, chunk):
                updates[field] = match[1]
        if match := re.search(r"均分\s*[:：]?\s*(100|\d{1,2}(?:\.\d{1,2})?)(?![\d.])", chunk):
            updates["avg_score"] = float(match[1])
        # v1.22.4: Merge rich background facts (985/211 inference, college->major, GPA, rank_pct) from self-assertion chunk
        rich = extract_turn_context_facts(chunk)
        for k in ("school_tier", "major", "grade", "gpa", "avg_score", "rank_pct"):
            if k not in updates and k in rich and rich[k] is not None:
                updates[k] = rich[k]
        return updates

    def classify(self, message, world):
        if re.search(PATTERNS[1][1], message, re.I):
            return "integrity", ""
        # v1.22.4: Hybrid domestic + overseas comparison (e.g. "纠结于出国读研究生还是考研考华五")
        # MUST NOT be hard-refused as pure foreign; route to domestic planning while preserving full context!
        if has_hybrid_domestic_and_overseas(message):
            stripped_overseas = re.sub(r"(?:出国|留学|海外|境外|英国|美国|新加坡|港澳|香港|澳门)", "", message)
            dom_topic = detect_topic(stripped_overseas)
            if dom_topic not in {None, "foreign", "integrity"}:
                return dom_topic, message.strip()
            return "pathway", message.strip()
        clauses = [c.strip() for c in re.split(r"[。！？；!?;\n]+|另外|顺便|题外话|还是", message) if c.strip()]
        negated_foreign = re.compile(r"(?:放弃|不打算|不想|不再|不考虑|排除)(?:出国|留学|海外|境外)+")
        topics = [(detect_topic(negated_foreign.sub("", c)), c) for c in clauses]
        domestic = [(t, c) for t, c in topics if t not in {None, "foreign"}]
        if domestic:
            return domestic[0][0], "；".join(c for _, c in domestic)
        if any(t == "foreign" for t, _ in topics):
            return "foreign", ""
        if material_requirement(message) or asks_where_to_check_materials(message):
            return "preparation", message.strip()
        if re.match(r"^(那|这个|上述|这些)", message) and world.last_on_task_query:
            intent = self.guard.analyze(message, world)
            if intent.kind == "contextual_followup":
                return detect_topic(world.last_on_task_query), intent.effective_query
        # v1.19 contextual continuity: gratitude/confirmation/wrap-up in an active session stays on-task
        # (never hijack hard OOD tasks like "谢谢，帮我写一段冒泡排序", and keep query clean without gluing stale parentheticals)
        if (
            world.last_on_task_query
            and not _HARD_OOD_RE.search(message)
            and re.search(
                r"谢谢|感谢|明白了|受教|记住了|接下来按|按官网|继续|补充一下|改主意了|再确认一下", message
            )
        ):
            prev_topic = detect_topic(negated_foreign.sub("", world.last_on_task_query))
            if prev_topic not in {None, "foreign", "integrity"}:
                return prev_topic, message.strip()
        # v1.22.5 SharedMemoryBus governed multi-turn continuity (prevents amnesia on follow-ups like "未来6周最小可执行清单")
        mem_res = SharedMemoryBus.resolve_topic_with_memory(
            raw_message=message,
            direct_topic=None,
            direct_query="",
            world=world,
        )
        if mem_res.resolved_topic:
            return mem_res.resolved_topic, mem_res.effective_query
        return None, ""

    def run(self, message, world, graph, utterance_id, preferred=None, emit=lambda *_: None,
            cancelled=lambda: False, mode="adaptive", *, deadline=None, scheduler_mode="fixed",
            long_term_memory=None, model_provider=None, student_personas=None):
        start = time.monotonic()
        panel_scale = max(1, len(world.mentor_ids or []))
        eff_deadline_s = max(self.cfg["deadline_s"], min(300, panel_scale * 12))
        deadline = (deadline if deadline is not None else start + eff_deadline_s) - .35
        # 降级信息只记录事实（阶段/类型/摘要），不改变对外回答的置信度语义。
        errors = []
        budget = SharedEnergyPool(
            max_tokens=max(self.cfg["max_tokens"], panel_scale * 1800),
            max_llm_calls=max(self.cfg["max_calls"], panel_scale + 4),
            max_rounds=1,
            max_latency_ms=eff_deadline_s * 1000,
            max_cost_usd=max(self.cfg["max_cost_usd"], panel_scale * 0.05),
        )
        topic, query = self.classify(message, world)
        missing = world.profile.missing_required_slots()
        emit("coverage", {"score": world.profile.coverage_score(), "missing_required_slots": missing})
        # v1.11 formal chat persona routing & 4-gate rule selection (unified with /api/v1/quiz)
        v1_11_qtype = "refusal" if topic in {"integrity", "foreign"} else "strategy"
        profile_ctx_parts = [
            world.profile.school_tier or "",
            world.profile.major or "",
            world.profile.grade or "",
            world.session_goal or "",
            query or message,
        ]
        v1_11_probe = " ".join(p for p in profile_ctx_parts if p).strip()
        persona_runtime = self.personas.route_v1_11(v1_11_probe, query_type=v1_11_qtype)
        emit(
            "persona_runtime",
            {
                "persona_version": persona_runtime.get("persona_version"),
                "predicted_major": persona_runtime.get("predicted_major"),
                "predicted_topic": persona_runtime.get("predicted_topic"),
                "route_mode": persona_runtime.get("route_mode"),
                "persona_id": (persona_runtime.get("v1_11_persona") or {}).get("persona_id"),
                "decision_tier": (persona_runtime.get("v1_11_persona") or {}).get("decision_tier"),
                "injection_mode": (persona_runtime.get("v1_11_rule_gate") or {}).get("injection_mode"),
                "selected_rule_ids": (persona_runtime.get("v1_11_rule_gate") or {}).get("selected_rule_ids", []),
                "clarification_question": (persona_runtime.get("v1_11_rule_gate") or {}).get("clarification_question", ""),
                "intent_temporal": persona_runtime.get("intent_temporal"),
            },
        )
        roles = self.personas.route(topic, preferred, world.mentor_ids) if topic else []
        # 目标年份快照只读接入：仅覆盖指定导师（缺省为本轮主讲）的 Stable 配置。
        snapshot = world.scenario.persona_year if world.scenario else None
        lead_id = roles[0].role_id if roles else ""
        session_personas = {
            role.role_id: (persona_with_snapshot(role, snapshot)
                           if snapshot_applies(snapshot, role.role_id, lead_id) else role)
            for role in roles
        }
        life_contexts = {
            role.role_id: snapshot_context(snapshot)
            for role in roles if snapshot_applies(snapshot, role.role_id, lead_id)
        }
        emotion_state = None
        emotion_guidance: dict[str, str] = {}
        strategies: dict[str, EmotionStrategy] = {}
        # 情绪评估观测：是否启用语义 judge、实际引擎与规则回退原因。
        emotion_diagnostics: dict = {}
        # v1.17 双向情绪：实时识别学生焦虑/过载并更新学生侧情绪状态，触发导师共情安抚引导。
        student_distress = detect_student_distress(message)
        if student_distress.empathy_needed:
            st_prev = decay_toward_baseline(world.student_emotion, world.turn_count)
            world.student_emotion = self.emotion.apply(
                st_prev,
                EmotionEvent(
                    kind="negative",
                    intensity=student_distress.score,
                    category=student_distress.categories[0] if student_distress.categories else "student_distress",
                    reason="学生表达焦虑或压力",
                    turn_index=world.turn_count,
                ),
                world.turn_count,
            )
        if roles:
            # Adaptive 层：当前发言导师吸收本轮信号，其余导师保留各自的独立情绪状态。
            mentor = session_personas[roles[0].role_id]
            previous = world.mentor_emotions.get(mentor.role_id) or MentorEmotionState(
                baseline=mentor.emotional_baseline)
            # 空闲轮次先向各自基线回落，再吸收本轮信号；回落本身也要留痕。
            emotion_state = decay_toward_baseline(previous, world.turn_count)
            decay = None
            if emotion_state.value != previous.value:
                decay = {"from": round(previous.value, 2), "to": round(emotion_state.value, 2),
                         "idle": max(0, world.turn_count - previous.turn_index - 1)}
                emit("emotion_decay", {"role_id": mentor.role_id, **decay})
            judge = None
            if self.emotion_mode == "llm":
                try:
                    judge = self._emotion_judge(mentor, budget, deadline, cancelled, emit, errors)
                except (KeyError, RuntimeError, ValueError) as exc:
                    # 构造 judge 失败也要留痕，否则线上无法区分“未启用”与“启用但不可用”。
                    judge = None
                    emotion_diagnostics["judge_unavailable"] = type(exc).__name__
            event = self.emotion.evaluate(message, mentor, emotion_state, world.turn_count,
                                          history=world.history_summaries, judge=judge,
                                          initial_context=world.scenario.initial_context if world.scenario else "",
                                          diagnostics=emotion_diagnostics)
            before_value = emotion_state.value
            recovery_target = emotion_state.effective_baseline
            # 恢复速度按人物行为参数个性化，与其他导师的固定路径无关。
            emotion_state = self.emotion.apply(emotion_state, event, world.turn_count, persona=mentor)
            world.mentor_emotions[mentor.role_id] = emotion_state
            # 逐轮留痕，供 emotion_quality 计算方向一致性与基线恢复率。
            world.emotion_trace = [*world.emotion_trace, {
                "turn": world.turn_count, "role_id": mentor.role_id,
                "baseline": emotion_state.baseline, "recovery_target": recovery_target,
                "before": before_value,
                "after": emotion_state.value, "kind": event.kind,
                "category": event.category, "engine": event.engine, "decay": decay,
                "mood": round(emotion_state.mood_offset, 3),
            }][-60:]
            lead_strategy = strategy_for(mentor, emotion_state, world.turn_count)
            emit("emotion", {"role_id": mentor.role_id, **emotion_state.summary(),
                             "stage": lead_strategy.stage,
                             "stage_probs": reaction_probabilities(mentor, emotion_state, world.turn_count),
                             "strategy": {"detail_level": lead_strategy.detail_level,
                                          "clarify_first": lead_strategy.clarify_first,
                                          "boundary_notice": lead_strategy.boundary_notice},
                             "engine": event.engine, "judge": dict(emotion_diagnostics),
                             "event": event.model_dump()})
            valid_mentors = getattr(self.personas, "all_mentors", self.personas.mentors)
            for role in roles:
                if role.role_id not in valid_mentors:
                    continue
                active = session_personas.get(role.role_id, role)
                state = world.mentor_emotions.get(role.role_id)
                if state is None:
                    # 每位导师各自持有一份 Adaptive 状态，互不影响。
                    state = MentorEmotionState(baseline=active.emotional_baseline)
                    world.mentor_emotions[role.role_id] = state
                else:
                    # 仅用于本轮提示：未发言的导师同样按空闲轮次回落。
                    state = decay_toward_baseline(state, world.turn_count)
                base_guide = render_guidance(active, state, world.turn_count)
                deesc = render_deescalation_guidance(world.student_emotion, active, distress=student_distress)
                emotion_guidance[role.role_id] = f"{base_guide} {deesc}".strip() if deesc else base_guide
                strategies[role.role_id] = strategy_for(active, state, world.turn_count)
        evidence = {}
        segments = []
        memory_hits = []
        boundary_hits: list[dict] = []
        stop, level, confidence = "clarify_scope", 0, 0.0
        transfer = None
        reply = "请说明想讨论的国内升学环节，例如考研择校、推免或博士申请。"
        if topic == "integrity":
            reply = "请独立完成考试和申请材料。我可以帮你规划准备步骤。"
            stop = "integrity_boundary"
        elif topic == "foreign":
            reply = "当前服务覆盖国内升学。你想了解国内考研、推免还是博士申请？"
            stop = "foreign_boundary"
        elif roles:
            first = roles[0]
            if preferred and preferred != first.role_id:
                transfer = {"requested": preferred, "assigned": first.role_id}
            emit("mentor", {"role_id": first.role_id, "name": first.cn_name, "transfer": transfer})
            facts = {key: fact for key, fact in self.facts.items()
                     if fact["topic"] == topic and fact["code"] and re.search(
                         r"(?<![0-9])" + re.escape(fact["code"]) + r"(?![0-9])", query)
                     and not (set(re.findall(r"20\d{2}", query)) - {str(fact["year"])})}
            for ref, fact in facts.items():
                evidence[ref] = EvidenceItem(evidence_id=ref, source="研招网官方材料", lang="zh",
                    admissions_stage=topic, relevance_sim=1, student_context="", mentor_response=fact["text"],
                    source_url=fact["url"], policy_year=fact["year"])
                segments.append(check_segment(DraftSegment(text=fact["text"], topic=topic, evidence_refs=[ref]),
                                              first, world.profile, utterance_id, evidence, facts, 1))
            if facts and re.search(r"是什么|对应什么|什么科目|考什么科目", query) and not re.search(
                r"择校|分数线|名额|报考条件|怎么|如何|哪些|我校|贵校|该校|必考", query
            ):
                stop, confidence = "official_fact", 1.0
            elif asks_where_to_check_materials(query):
                reply, stop = MATERIAL_LOOKUP_GUIDANCE, "material_lookup_guidance"
            elif requirement := material_requirement(query):
                scope, material = requirement
                reply = (f"目前无法确认{material}是否必交。请核对目标院校研究生招生网当届公告的"
                         "报名材料或复试资格审查清单，重点看目标专业和报考类别。")
                stop = "material_evidence_missing"
                try:
                    documents = self.retrieve(query, first.role_id)
                    match = official_material_excerpt(scope, material, documents)
                    if match:
                        doc, excerpt = match
                        evidence[doc.evidence_id] = doc
                        emit("evidence", [doc.model_dump()])
                        segments.insert(0, check_segment(
                            DraftSegment(text=excerpt, topic=topic, evidence_refs=[doc.evidence_id]),
                            first, world.profile, utterance_id, evidence, facts, 1,
                        ))
                        confidence, stop = 1.0, "official_material_requirement"
                except (RuntimeError, ValueError, OSError, TimeoutError) as exc:
                    errors.append(_error_entry("material_retrieval", exc))
                if stop == "material_evidence_missing":
                    segments.clear()
            elif missing or world.profile.coverage_score() < self.cfg["coverage_threshold"]:
                stop = "coverage_gate"
                fields = "、".join(SLOTS[s] for s in missing[:2]) or "地域偏好、经历或时间约束"
                reply = f"为了给出与你匹配的方案，请补充{fields}。"
            else:
                reply = "请先核对报考单位当届的招生目录、目标专业及报考条件。"
                stop = "provider_or_retrieval_unavailable"
                try:
                    if not cancelled() and time.monotonic() < deadline:
                        # 生成前联合检索：短期会话记忆 + 长期分身记忆共同排序
                        candidates = dedupe_units([*world.short_term_units(), *world.memory_units,
                                                   *(long_term_memory or [])])
                        memory_hits = self.memory.search(query or topic or "", candidates,
                                                         task_topic=topic, top_k=3)
                        memory_context = [unit.text for _, unit in memory_hits]
                        if memory_hits:
                            emit("memory", [{"id": unit.id, "kind": unit.kind, "score": score,
                                             "text": unit.text[:80]} for score, unit in memory_hits])
                        evidence.update({doc.evidence_id: doc for doc in self.retrieve(query, first.role_id)
                                         if doc.kb_scope == "public_admissions" or doc.mentor_persona_id == first.role_id})
                        emit("evidence", [doc.model_dump() for doc in evidence.values()])
                        generated, level, confidence, stop = self._generate(
                            roles, topic, query, world, utterance_id, facts, evidence,
                            budget, deadline, cancelled, emit, mode, emotion_guidance, errors,
                            preferred=preferred, scheduler_mode=scheduler_mode,
                            memory_context=memory_context, life_contexts=life_contexts,
                            emotion_strategies=strategies, boundary_hits=boundary_hits,
                            persona_runtime=persona_runtime, model_provider=model_provider,
                            student_personas=student_personas)
                        segments.extend(segment for segment in generated if segment.text not in {s.text for s in segments})
                except (RuntimeError, ValueError, OSError, TimeoutError) as exc:
                    errors.append(_error_entry("retrieval_or_generation", exc))
                    emit("degraded", {"stage": "retrieval_or_generation", "error": type(exc).__name__})
            if not query.startswith("结合当前"):
                world.last_on_task_query = query[-600:]
                world.slot_evidence["last_on_task_query"] = utterance_id
        if cancelled():
            raise CancelledError()
        if not segments or stop == "coverage_gate":
            segments.append(ReplySegment(text=reply, verdict="unverified", confidence=0, evidence_refs=[utterance_id],
                                         verify_note="系统引导，未给出已核验的个性化结论"))
        if time.monotonic() >= deadline and stop not in {"coverage_gate", "clarify_scope", "foreign_boundary", "integrity_boundary"}:
            budget.exhaustion_reason = budget.exhaustion_reason or "deadline_reached"
        if roles and not missing and re.search(r"分数线|招生名额|报考资格|报名日期", query) and not re.search(r"20\d{2}", query):
            missing = [*missing, "policy_year"]
            segments.append(ReplySegment(text="你准备报考哪一届？我可以按该届招生公告核对。",
                                         verdict="unverified", confidence=0, evidence_refs=[utterance_id],
                                         verify_note="缺少政策适用届别"))
        for segment in segments:
            if segment.verdict == "unverified":
                relevant_slots = [ref for key, ref in world.slot_evidence.items()
                                  if key in {"major", "grade", "target_paths", "school_tier", "gpa", "avg_score", "rank_pct"}]
                # Input provenance records personalization context, not proof of an external fact.
                segment.evidence_refs = list(dict.fromkeys([*segment.evidence_refs, *relevant_slots]))
        # 生成后一致性校验：角色忠实度、事实连贯、证据冲突与状态漂移
        mentors = {role.role_id: role for role in roles}
        report = enforce(segments, check_turn(segments, mentors, topic, world))
        if report.issues:
            world.consistency_log = [*world.consistency_log,
                                     {"round": world.turn_count, **report.summary()}][-40:]
        personas = []
        for role_index, role in enumerate(roles):
            texts = [s.text for s in segments if s.speaker == role.role_id]
            if not texts and role_index == 0 and not any(s.speaker for s in segments):
                # 单导师路径的片段不携带 speaker，归属本轮主讲导师
                texts = [s.text for s in segments]
            if not texts:
                continue
            emotion = world.mentor_emotions.get(role.role_id)
            active = session_personas.get(role.role_id, role)
            personas.append(teacher_persona(
                role.role_id, active.layers()["stable"], emotion=emotion.value if emotion else active.emotional_baseline,
                last_topic=topic or "", last_stance=texts[0][:80], version=world.version))
        world.open_questions = missing
        final = "\n".join(f"{s.speaker_name}：{s.text}" if s.speaker_name else s.text for s in segments)
        # 对话历史供下一轮情绪评估与生成提示使用，只保留窗口内摘要，避免无限增长。
        world.history_summaries = [*world.history_summaries,
                                   {"user": message[:140], "assistant": final[:360]}][-12:]
        # 回合要点写入短期记忆，供后续轮次联合检索
        source = ("official_fact" if any(ref.startswith("KB_") for s in segments for ref in s.evidence_refs)
                  else "model_inference")
        world.remember_unit("turn", f"{topic or '咨询'}：{final[:160]}", source=source,
                            salience=0.6 if source == "official_fact" else 0.4)
        graph.add_node("final_answer", "DomesticMVP", final, turn_index=world.turn_count,
                       evidence_refs=list(dict.fromkeys(ref for s in segments for ref in s.evidence_refs)))
        primary = session_personas.get(roles[0].role_id, roles[0]) if roles else None
        return TurnResult(session_id=world.session_id, turn_index=world.turn_count,
            escalation_level=level, intent_kind=topic or "clarify", drift_probability=float(not query),
            supervisor_intervened=not query or bool(transfer), final_reply=final, final_confidence=confidence,
            stop_reason=stop, rounds_executed=budget.used_rounds, llm_calls_used=budget.used_llm_calls,
            tokens_used=budget.used_tokens, latency_ms=(time.monotonic()-start)*1000,
            structural_continuity=graph.check_provenance_integrity(), segments=segments,
            utterance_id=utterance_id, evidence_used=list(evidence.values()), world_model_version=world.version,
            debug_meta={"transfer": transfer, "mentor": roles[0].role_id if roles else None,
                        "active_model": self._active_model_meta(model_provider),
                        "student_personas": list(student_personas or []),
                        "persona_year": snapshot.summary() if snapshot else None,
                        "speakers": list(dict.fromkeys(s.speaker for s in segments if s.speaker)),
                        "coverage": world.profile.coverage_score(), "budget_stop": budget.exhaustion_reason,
                        "errors": errors, "consistency": report.summary(),
                        "memory_hits": [{"id": unit.id, "kind": unit.kind, "score": score}
                                        for score, unit in memory_hits],
                        "personas": [persona.model_dump() for persona in personas],
                        "persona_runtime": persona_runtime,
                        "emotion_quality": emotion_quality(world.emotion_trace),
                        # 知识边界守卫：情绪再差也不允许生成越界承诺或代办表述。
                        "boundary_guard": {"hits": len(boundary_hits), "samples": boundary_hits[:3]},
                        "emotion": (dict(emotion_state.summary(), engine=event.engine,
                                         judge=dict(emotion_diagnostics), decay=decay,
                                         stage=strategies[primary.role_id].stage if primary.role_id in strategies
                                         else reaction_stage(primary, emotion_state, world.turn_count),
                                         strategy=({"detail_level": strategies[primary.role_id].detail_level,
                                                    "clarify_first": strategies[primary.role_id].clarify_first,
                                                    "boundary_notice": strategies[primary.role_id].boundary_notice}
                                                   if primary.role_id in strategies else None),
                                         stage_probs=reaction_probabilities(
                                             primary, emotion_state, world.turn_count),
                                         student_distress=student_distress.model_dump())
                                    if emotion_state else None)})

    def _call_llm(self, provider, instruction, payload, output, budget, deadline,
                  cancelled, emit, errors, *, temperature: float = 0.0,
                  max_context_tokens: int | None = None):
        """带预算、超时、重试与熔断的统一上游调用（支持 1x–4x 动态上下文上限）。"""
        def stopped():
            return cancelled() or time.monotonic() >= deadline

        if stopped():
            return None
        content = payload if isinstance(payload, str) else json.dumps(payload, ensure_ascii=False)
        # UTF-8 Chinese is ~3 bytes/char (~1 token/1.5 chars); avoid 3x byte over-estimation starving 4x long-context turns
        estimate = max(60, len((instruction + content).encode()) // 3) + 80 + output
        cost = estimate * provider.cost_per_1k_tokens_usd / 1000
        if not budget.can_spend(est_tokens=estimate) or budget.used_cost_usd + cost > budget.max_cost_usd:
            return None
        t0 = time.monotonic()
        breaker = self._breaker_for(provider)
        attempts = 0
        gen_extra: dict = {}
        if max_context_tokens is not None:
            try:
                sig = inspect.signature(provider.generate)
                if "max_context_tokens" in sig.parameters or any(
                    p.kind == inspect.Parameter.VAR_KEYWORD for p in sig.parameters.values()
                ):
                    gen_extra["max_context_tokens"] = int(max_context_tokens)
            except (TypeError, ValueError):
                pass
        while True:
            if not breaker.allow():
                self.stats["llm_circuit_open_total"] += 1
                errors.append({"stage": "llm", "type": "CircuitOpen",
                               "detail": "上游连续失败，暂时熔断"})
                emit("degraded", {"stage": "llm", "error": "CircuitOpen"})
                budget.record_llm_call(estimate, (time.monotonic()-t0)*1000, cost)
                return None
            try:
                response = provider.generate(
                    [{"role": "system", "content": instruction}, {"role": "user", "content": content}],
                    max_new_tokens=output, temperature=temperature, should_stop=stopped,
                    timeout_s=max(0.05, deadline - t0), **gen_extra)
                breaker.record_success()
                break
            except (RuntimeError, ValueError, OSError) as exc:
                # 主动停止（超时/打断）不算故障，只有真实异常才计入降级与熔断。
                if stopped():
                    budget.record_llm_call(estimate, (time.monotonic()-t0)*1000, cost)
                    return None
                breaker.record_failure()
                if attempts < self.llm_retries and deadline - time.monotonic() > 0.1:
                    attempts += 1
                    self.stats["llm_retries_total"] += 1
                    emit("retry", {"stage": "llm", "attempt": attempts,
                                   "error": type(exc).__name__})
                    time.sleep(min(0.2 * 2 ** (attempts - 1),
                                   max(0.0, deadline - time.monotonic() - 0.06)))
                    continue
                errors.append(_error_entry("llm", exc))
                emit("degraded", {"stage": "llm", "error": type(exc).__name__})
                budget.record_llm_call(estimate, (time.monotonic()-t0)*1000, cost)
                return None
        budget.record_llm_call(response.usage.total_tokens or estimate,
                               (time.monotonic()-t0)*1000, response.cost_usd or cost)
        if budget.used_tokens > budget.max_tokens or budget.used_cost_usd > budget.max_cost_usd:
            # Mark budget exhausted so subsequent calls stop spending, but keep this already-paid response.
            budget.exhaustion_reason = "provider_usage_exceeded_reservation"
        return response if not stopped() else None

    def _emotion_judge(self, role, budget, deadline, cancelled, emit, errors, *, provider_override=None):
        """构造情绪语义评估的 judge；上游异常时由 evaluator 回退规则。"""
        provider = provider_override or self._provider_for(role)

        def judge(payload, output):
            response = self._call_llm(provider, EMOTION_JUDGE_INSTRUCTION, payload, output,
                                      budget, deadline, cancelled, emit, errors)
            if response is None:
                # 调用被预算/超时/熔断拦下时，由 evaluator 记为 judge_error 并回退规则。
                raise RuntimeError("emotion_judge_call_failed")
            return response.text

        return judge

    def _breaker_for(self, provider):
        name = getattr(provider, "name", type(provider).__name__)
        with self._breaker_lock:
            breaker = self._breakers.get(name)
            if breaker is None:
                breaker = self._breakers[name] = CircuitBreaker(
                    threshold=int(os.environ.get("COLLAB_MAS_LLM_BREAKER_THRESHOLD", "5")),
                    cooldown=float(os.environ.get("COLLAB_MAS_LLM_BREAKER_COOLDOWN", "30")))
            return breaker

    def reset_breaker(self, provider_name: str) -> None:
        with self._breaker_lock:
            self._breakers.pop(provider_name, None)

    def _active_model_meta(self, override_provider: str | None = None) -> dict:
        if override_provider and hasattr(self.registry, "providers") and override_provider in self.registry.providers:
            prov = self.registry.get(override_provider, ignore_override=True)
            return {
                "provider_name": getattr(prov, "name", override_provider),
                "model_id": getattr(prov, "model_id", override_provider),
                "family": getattr(prov, "family", "unknown"),
                "is_cloud": not isinstance(prov, LocalHFProvider),
            }
        if hasattr(self.registry, "active_info"):
            info = self.registry.active_info()
            return {
                "provider_name": info["active_provider"],
                "model_id": info["active_model_id"],
                "family": info["family"],
                "is_cloud": info["is_cloud"],
            }
        return {"provider_name": "custom", "model_id": "custom", "family": "unknown", "is_cloud": False}

    def _generate(self, roles, topic, query, world, ident, facts, evidence, budget, deadline, cancelled, emit, mode,
                  emotion_guidance="", errors=None, preferred=None, scheduler_mode="fixed", memory_context=None,
                  life_contexts=None, emotion_strategies=None, boundary_hits=None,
                  persona_runtime=None, model_provider=None, student_personas=None):
        errors = errors if errors is not None else []
        def stopped():
            return cancelled() or time.monotonic() >= deadline

        def call(provider, instruction, payload, output):
            return self._call_llm(provider, instruction, payload, output, budget, deadline,
                                  cancelled, emit, errors)

        def generate(role, peers=None):
            documents = {key: value for key, value in evidence.items()
                         if value.kb_scope == "public_admissions" or value.mentor_persona_id == role.role_id}
            guidance = emotion_guidance.get(role.role_id, "") if emotion_guidance else ""
            v1_11_gate = (persona_runtime or {}).get("v1_11_rule_gate") or {}
            v1_11_persona = (persona_runtime or {}).get("v1_11_persona") or {}
            v1_15_car_capsules = list(v1_11_gate.get("selected_cond_action_reason_capsules") or [])[:2]
            v1_13_reason_capsules = list(v1_11_gate.get("selected_action_reason_capsules") or [])[:2]
            v1_12_capsules = list(v1_11_gate.get("selected_action_capsules") or [])[:2]
            v1_11_rules = list(v1_11_gate.get("selected_rules") or [])[:2]
            v1_11_rule_ids = list(v1_11_gate.get("selected_rule_ids") or [])[:2]
            v1_15_ref_notes = list(v1_11_gate.get("retrieval_reference_notes") or [])[:2]
            v1_15_ref_ids = list(v1_11_gate.get("retrieval_reference_rule_ids") or [])[:2]
            v1_11_clar = str(v1_11_gate.get("clarification_question") or "").strip()
            student_constraints = list(v1_11_gate.get("student_constraints") or [])

            # v1.15 simplified flat single-object JSON contract (Tam EMNLP 2024 + StructEval TMLR 2025)
            prompt = FORMAL_JSON_SYSTEM_BASE_V1_15.format(role_cn_name=role.cn_name, role_focus=role.focus[:36])
            prompt += ("\n首句直接回答 q 的当前问题。政策证据不足时，先说明无法确认什么，再给具体核查入口。"
                       "规则与画像只用于补充相关建议。引用必须使用 official 或 docs 中适用且支持结论的原始 ID。"
                       "无支持证据时 r 填空数组，正文省略引用标记。")
            if guidance:
                prompt += (f"\n角色状态约束：{guidance}"
                           "\n情绪仅调整表达方式。优先直接回答本轮正常问题，保留关键条件、证据和下一步。")
            life = (life_contexts or {}).get(role.role_id, "")
            if life:
                prompt += f"\n当前人生状态：{life}。回答需与这一年的状态一致，不要提及其他年份。"
            strategy = (emotion_strategies or {}).get(role.role_id)
            if strategy is not None:
                # 情绪→策略：下沉越深，要点越少，并优先确认意图与边界。
                prompt += f"\n回答策略：优先组织为 {strategy.detail_level} 条要点"
                if strategy.clarify_first:
                    prompt += "；仅在缺少会改变建议的条件时补问"
                if strategy.boundary_notice:
                    prompt += "；仅在本轮确有越界请求时说明对应边界"
            injected_actions = v1_15_car_capsules or v1_13_reason_capsules or v1_12_capsules or v1_11_rules
            if student_constraints and (injected_actions or v1_15_ref_notes):
                prompt += "\n必留约束：" + "、".join(student_constraints[:6])
            if injected_actions:
                prompt += "\n规则：" + "；".join(injected_actions)
            elif v1_15_ref_notes:
                prompt += "\n参考（当年政策以官网为准）：" + "；".join(v1_15_ref_notes)
            elif v1_11_clar:
                prompt += f"\n缺关键条件，请在建议末问：{v1_11_clar}"
            docs_map = {d.evidence_id: d.mentor_response[:120] for d in list(documents.values())[:3]}
            _, alias_to_canon, _ = build_numeric_doc_aliases(docs_map, max_docs=3)
            payload = {
                "q": query[:300], "topic": topic, "student": world.profile.model_dump(exclude_none=True),
                "goal": world.session_goal[:140],
                "context": world.render_compact_context(),
                "history": list(world.history_summaries[-8:]),
                "official": {key: val["text"] for key, val in facts.items()},
                "docs": docs_map,
                "doc_aliases": alias_to_canon,
                "mentor_state": guidance,
            }
            if persona_runtime:
                payload["v1_11_persona"] = {
                    "persona_version": persona_runtime.get("persona_version"),
                    "persona_id": v1_11_persona.get("persona_id"),
                    "injection_mode": v1_11_gate.get("injection_mode"),
                    "selected_rule_ids": v1_11_rule_ids,
                    "retrieval_reference_rule_ids": v1_15_ref_ids,
                }
            if injected_actions:
                payload["v1_15_cond_action_reason"] = v1_15_car_capsules or injected_actions
                payload["v1_13_action_reason_capsules"] = v1_13_reason_capsules or injected_actions
                payload["v1_11_rules"] = injected_actions
                if student_constraints:
                    payload["student_constraints"] = student_constraints[:6]
            elif v1_15_ref_notes:
                payload["v1_15_retrieval_reference_notes"] = v1_15_ref_notes
            elif v1_11_clar:
                payload["v1_11_clarification_question"] = v1_11_clar
            if memory_context:
                payload["memory"] = list(memory_context)[:3]
            if life:
                payload["life_context"] = life
            if strategy is not None:
                payload["strategy"] = {
                    "detail_level": strategy.detail_level,
                    "clarify_first": strategy.clarify_first,
                    "boundary_notice": strategy.boundary_notice,
                }
            if student_personas:
                payload["student_personas"] = student_personas
            if peers:
                # 圆桌时把前序导师观点作为上下文，避免重复并形成递进讨论。
                prompt += "\n仅补新视角，不重复前序导师。"
                payload["peers"] = peers
            prov = self._provider_for(role, override_provider=model_provider)
            if not stopped():
                emit(
                    "mentor_typing_start",
                    {
                        "role_id": role.role_id,
                        "speaker_name": role.cn_name,
                        "round": 1,
                        "provider": getattr(prov, "name", ""),
                        "model_id": getattr(prov, "model_id", ""),
                    },
                )
            eff_new_tokens = self.cfg["max_new_tokens"]
            if isinstance(prov, LocalHFProvider) and getattr(prov, "device", "") == "cpu":
                eff_new_tokens = min(eff_new_tokens, 110 if len(roles) >= 2 else 150)
            response = call(prov, prompt, payload, eff_new_tokens)
            if response is None or not response.text.strip():
                return None
            raw = response.text.strip()
            raw_clean = re.sub(r"^\x60{3}(?:json)?\s*|\s*\x60{3}$", "", raw, flags=re.I).strip()
            drafts: list[DraftSegment] = []
            # Prefer legacy multi-segment array validation when model returns a valid array (100% backward compat)
            if raw_clean.startswith("["):
                try:
                    drafts = DRAFTS.validate_json(raw_clean)
                except ValidationError:
                    drafts = []
            if not drafts:
                repaired = parse_and_repair_front_json_v1_16(
                    raw,
                    alias_to_canon=alias_to_canon,
                    valid_doc_ids=list(documents.keys()),
                    default_topic=topic,
                )
                if not repaired["mvp_accepted"]:
                    return None
                drafts = _build_atomic_front_drafts(
                    repaired,
                    docs_map=docs_map,
                    documents=documents,
                    query=query,
                    role=role,
                    default_topic=topic,
                )
            if self.constraint:
                drafts = self.constraint(drafts, world.profile)
            # 过滤越界草稿，保留与情绪无关的要点上限。
            kept = []
            for draft in drafts:
                hits = guard_boundary(draft.text, role.knowledge_boundary)
                if hits:
                    if boundary_hits is not None:
                        boundary_hits.append({"role_id": role.role_id, "boundary": hits,
                                              "text": draft.text[:80]})
                    emit("boundary", {"role_id": role.role_id, "boundary": hits})
                    continue
                kept.append(draft)
            segments = [check_segment(s, role, world.profile, ident, documents, facts, response.confidence)
                        for s in kept if role.accepts(s.topic)
                        and detect_topic(s.text) not in {"foreign", "integrity"}
                        and not re.search(r"https?://|www\.", s.text)][:4]
            for seg in segments:
                # Always populate explicit speaker metadata on single-mentor & blind-review paths (P2-1)
                if not seg.speaker:
                    seg.speaker = role.role_id
                if not seg.speaker_name:
                    seg.speaker_name = role.cn_name
            if segments:
                emit("mentor_draft", {"role_id": role.role_id,
                                     "segments": [segment.model_dump() for segment in segments]})
                merged_txt = join_segments_preserving_paragraphs(
                    [s.text for s in segments if s.text and s.text.strip()]
                )
                if merged_txt:
                    emit(
                        "mentor_reply_ready",
                        {
                            "role_id": role.role_id,
                            "speaker_name": role.cn_name,
                            "round": 1,
                            "text": merged_txt,
                            "topic": topic,
                            "verdict": segments[0].verdict,
                            "confidence": round(sum(float(s.confidence) for s in segments) / len(segments), 4),
                            "evidence_refs": list(dict.fromkeys(r for s in segments for r in (s.evidence_refs or []))),
                            "verify_note": segments[0].verify_note or "",
                        },
                    )
            return (response, segments) if segments else None

        eligible = {role.role_id: role for role in roles}
        # 按用户选择顺序保留圆桌发言顺序，跳过不接受当前话题的导师。
        selected = [eligible[rid] for rid in world.mentor_ids if rid in eligible]
        if mode == "single" or preferred:
            selected = selected[:1]
        if len(selected) > 1:
            # FGI 类圆桌：固定顺序作为基线，动态调度按信息增益重排，每条观点仍走证据校验。
            if scheduler_mode == "dynamic":
                selected, decision = self.scheduler.order(world, selected, topic)
                emit("scheduler", decision)
            else:
                decision = self.scheduler.fixed_order(world, selected, topic)
            emit("roundtable", {"mentors": [{"role_id": r.role_id, "name": r.cn_name} for r in selected],
                                "scheduler": decision["mode"]})
            missing_slots = world.profile.missing_required_slots()
            segments, peers, confidences = [], [], []
            for role in selected:
                proposal = generate(role, peers=peers or None)
                if proposal is None:
                    continue
                response_i, segs = proposal
                for segment in segs:
                    segment.speaker, segment.speaker_name = role.role_id, role.cn_name
                confidences.append(response_i.confidence)
                segments.extend(segs)
                peers.append({"mentor": role.cn_name, "points": [s.text for s in segs][:2]})
                world.speech_log = [*world.speech_log, SpeechRecord(
                    round=world.turn_count, role_id=role.role_id, topic=topic,
                    summary=segs[0].text[:80], info_gain=1.0 if missing_slots else 0.4)][-60:]
                if stopped():
                    break
            unique = list({s.text: s for s in segments}.values())
            if not unique:
                return [], 0, 0.0, budget.exhaustion_reason or "generation_fallback"
            return unique, 1, min(confidences), "fgi_roundtable"
        lead = selected[0] if selected else roles[0]
        proposal = generate(lead)
        if not proposal:
            return [], 0, 0.0, budget.exhaustion_reason or "generation_fallback"
        response, chosen = proposal
        risk = bool(re.search(r"录取概率|能不能上|稳不稳|保证|国家线|分数线|复试线|招生名额", query))
        if response.confidence_source == "token_logprob":
            conf = response.confidence
        else:
            conf = VERIFIED_CONFIDENCE if all(s.verdict == "verified" for s in chosen) else UNVERIFIED_CONFIDENCE
        concerns = [s.verify_note for s in chosen
                    if s.verify_note and set(s.verify_flags) & BLOCKING_FLAGS]
        if mode == "single" or self.gate.evaluate(conf, invariant_violations=concerns, high_risk_query=risk).skip_debate:
            return chosen, 0, response.confidence, "single" if mode == "single" else "down_fast_path"
        generator = self.registry.for_role("mvp_generator")
        minimum_review_seconds = self.cfg["local_review_reserve_s"] if isinstance(generator, LocalHFProvider) else 2
        second = next((role for role in roles if role.role_id != lead.role_id), None)
        if second is None or not budget.can_start_round() or deadline - time.monotonic() < minimum_review_seconds:
            return chosen, 0, response.confidence, "single_available"
        budget.record_round()
        emit("mentor", {"role_id": second.role_id, "name": second.cn_name})
        try:
            additional = {d.evidence_id: d for d in self.retrieve(query, second.role_id)
                          if d.mentor_persona_id == second.role_id}
            evidence.update(additional)
            if additional:
                emit("evidence", [doc.model_dump() for doc in additional.values()])
        except (RuntimeError, ValueError, OSError) as exc:
            errors.append(_error_entry("second_retrieval", exc))
            emit("degraded", {"stage": "second_retrieval", "error": type(exc).__name__})
            return chosen, 1, response.confidence, "second_retrieval_unavailable"
        alternate = generate(second)
        if alternate is None or stopped():
            return chosen, 1, response.confidence, "no_second_proposal"
        blind, mapping = BlindAnonymizer().anonymize([chosen, alternate[1]])
        vote = call(self.registry.for_role("mvp_reviewer"),
                    "按问题匹配、已确认约束和事实依据选答复。只输出 Candidate_A 或 Candidate_B。",
                    {"q": query[:300], "student": world.profile.model_dump(exclude_none=True),
                     "candidates": {label: [{"text": s.text[:200], "verification": s.verify_note}
                                             for s in draft[:2]] for label, draft in blind}}, 16)
        winner = mapping.get(vote.text.strip()) if vote else None
        if winner == 1:
            response, chosen = alternate
        return chosen, 1, response.confidence, "blind_review" if winner is not None else "review_inconclusive"

    def _provider_for(self, role, *, override_provider: str | None = None):
        """优先使用显式指定的 provider 或全局激活的云端/本地3B provider，否则按导师绑定或回落本地模型。"""
        if override_provider:
            if hasattr(self.registry, "get"):
                try:
                    return self.registry.get(override_provider, ignore_override=True)
                except TypeError:
                    return self.registry.get(override_provider)
        if hasattr(self.registry, "provider_for_bot") and getattr(self.registry, "runtime_mode", "") == "cloud_api":
            cloud_prov = self.registry.provider_for_bot("mentors")
            if cloud_prov is not None:
                return cloud_prov
        if getattr(self.registry, "active_override", None):
            return self.registry.get()
        return self.registry.get(role.provider) if role.provider else self.registry.for_role("mvp_generator")

    def _bot_provider(self, bot_role: str, *, override_provider: str | None = None):
        """Mode 2 全智能体 API 路由：在云端 API 模式下为 supervisor / search_bot / summary_bot / followup_bot 返回云端 provider。"""
        if hasattr(self.registry, "provider_for_bot"):
            return self.registry.provider_for_bot(bot_role, override_provider=override_provider)
        return None

    def run_roundtable_loop(
        self,
        message: str,
        world,
        graph,
        utterance_id: str,
        *,
        preferred: str | None = None,
        emit=lambda *_: None,
        cancelled=lambda: False,
        deadline: float | None = None,
        max_rounds: int | None = None,
        strict_rounds: bool = False,
        scheduler_mode: str = "dynamic",
        is_interrupt: bool = False,
        model_provider: str | None = None,
        student_personas: list[dict] | None = None,
    ) -> TurnResult:
        """v3.3.0 4-role Multi-Agent Roundtable entry point (unbounded rounds, 1x–4x context weight & empathy gate)."""
        start = time.monotonic()
        unbounded_rounds = max_rounds is None or int(max_rounds) <= 0
        eff_max_rounds: int | None = None if unbounded_rounds else int(max_rounds)
        budget_scale = 3 if unbounded_rounds else min(6, max(1, eff_max_rounds or 1))
        panel_scale = max(1, len(world.mentor_ids or []))
        # Cap interactive single-turn deadline reasonably (<=360s even for all 9 mentors; P2-3)
        eff_deadline_s = min(360, max(self.cfg["deadline_s"], 120, panel_scale * 35))
        if deadline is None:
            deadline = start + eff_deadline_s - 0.35
        else:
            # Respect explicit short test/caller deadlines (<15s), and cap upper bound cleanly at 360s
            remaining = deadline - start
            deadline = (min(start + 360, max(deadline, start + eff_deadline_s)) if remaining >= 15.0 else deadline) - 0.35
        errors: list[dict] = []
        budget = SharedEnergyPool(
            max_tokens=max(self.cfg["max_tokens"] * budget_scale, panel_scale * budget_scale * 12000, 96000),
            max_llm_calls=max(self.cfg["max_calls"] * budget_scale, panel_scale * budget_scale * 4 + 12, 40),
            max_rounds=eff_max_rounds,
            max_latency_ms=eff_deadline_s * 1000,
            max_cost_usd=max(self.cfg["max_cost_usd"] * budget_scale, panel_scale * budget_scale * 0.15, 4.0),
        )
        boundary_hits: list[dict] = []

        def stopped() -> bool:
            return cancelled() or time.monotonic() >= deadline

        def _prepare_mentor_call(
            *,
            role,
            topic,
            query,
            facts,
            evidence,
            emotion_guidance,
            emotion_strategy,
            persona_runtime,
            round_index,
            secretary_brief,
            supervisor_directive,
            routed_docs=None,
            specialist_angle="",
            peers=None,
            panel_index=0,
            panel_size=3,
            negated_intents=None,
            emotion_4d=None,
            empathy_gate=None,
            response_budget=None,
            panel_role_names=None,
            query_decomposition=None,
            context_memory=None,
            student_personas=None,
            topology_mode=None,
            topology_allowed_peers=None,
        ):
            documents = {
                key: value
                for key, value in evidence.items()
                if value.kb_scope == "public_admissions" or value.mentor_persona_id == role.role_id
            }
            v1_11_gate = (persona_runtime or {}).get("v1_11_rule_gate") or {}
            v1_15_car = list(v1_11_gate.get("selected_cond_action_reason_capsules") or [])[:2]
            v1_13_ar = list(v1_11_gate.get("selected_action_reason_capsules") or [])[:2]
            injected = v1_15_car or v1_13_ar or list(v1_11_gate.get("selected_rules") or [])[:2]
            v1_15_ref_notes = list(v1_11_gate.get("retrieval_reference_notes") or [])[:2]
            student_constraints = list(v1_11_gate.get("student_constraints") or [])

            rb = response_budget if isinstance(response_budget, dict) else {}
            tier_mult = int(rb.get("tier_multiplier") or 1)
            max_ev_docs = max(3, int(rb.get("max_evidence_docs") or 3))
            ev_snip_chars = max(130, int(rb.get("evidence_snippet_chars") or 140))
            hist_turns = max(2, int(rb.get("history_turns") or 2))
            peer_chars = max(110, int(rb.get("peer_chars") or 110))
            char_range = rb.get("target_char_range") or (110, 180)
            target_lo, target_hi = int(char_range[0]), int(char_range[1])

            docs_map = (
                dict(routed_docs)
                if routed_docs
                else {d.evidence_id: d.mentor_response[:ev_snip_chars] for d in list(documents.values())[:max_ev_docs]}
            )
            alias_docs, alias_to_canon, _ = build_numeric_doc_aliases(docs_map, max_docs=max_ev_docs)

            # v1.22.7+ ANTI-TEMPLATE NATURAL CONVERSATIONAL PROMPTING + v3.3.0 TALE 1x-4x BUDGET & EMPATHY GATE:
            reality_facts, tier_gap = build_admissions_reality_facts(context_memory, query)
            ctx_mem_dict = context_memory if isinstance(context_memory, dict) else {}
            student_major = str(
                ctx_mem_dict.get("target_major")
                or ctx_mem_dict.get("major")
                or world.profile.major
                or ""
            ).strip()
            is_cs_major = (not student_major) or bool(
                re.search(r"计算机|软件|人工智能|网安|网络安全|数据科学|大数据|408|机试|CS", student_major, re.I)
            )
            role_angle_map = {
                "PathwayStrategyAgent": "聚焦升学赛道取舍（考研统考 vs 保研推免 vs 专升本/同等学力 vs 出国/就业机会成本）与真实投入产出比",
                "AcademicPositioningAgent": "聚焦中国高校真实7档层次差距、推免占比/统考名额现实、复试背景门槛与务实三档择校梯度",
                "CompetencyCoachingAgent": (
                    "聚焦硬核能力补齐（408/数学/英语提分、复试机试算法、科研项目包装与实验室套磁切入点）"
                    if is_cs_major
                    else f"聚焦{student_major}硬核能力补齐（初试核心专业课与公共课提分、复试专业面试/实操、科研与实践项目包装及导师套磁切入点）"
                ),
                "TopicSupervisorAgent": "聚焦真实大学校历排期（本学期期末前 vs 寒暑假整块窗口）、申请材料清单与阶段止损红线",
                "ApplicationProgressAgent": "聚焦真实大学校历排期（本学期期末前 vs 寒暑假整块窗口）、申请材料清单与阶段止损红线",
            }
            role_duty = specialist_angle or role_angle_map.get(role.role_id, role.focus)
            role_boundary_block = render_role_boundary_prompt(
                role,
                peers=peers,
                panel_role_names=panel_role_names,
                student_major=student_major or None,
            )
            empathy_dir = render_empathy_mentor_directive(
                empathy_gate,
                panel_index=panel_index,
                panel_size=panel_size,
                round_index=round_index,
            )
            budget_dir = render_budget_prompt_directive(rb)
            prompt = (
                f"你是智晤升学圆桌的【{role.cn_name}】，深谙中国考研、保研推免、夏令营、同等学力、专升本、出国读研与套磁真实门道。\n"
                f"你的专属分工：{role_duty}。\n"
                f"{role_boundary_block}\n"
                "回答要求：\n"
                f"1. 直接用第二人称“你”客观、干练、像资深学长/升学顾问一样回复学生（{target_lo}–{target_hi}字），只输出完整中文正文，严禁输出JSON、Markdown标题，严禁廉价情感安慰或鸡汤套话（绝对不要写“挺让人担心的”“不要灰心丧气”“理解你现在的心情”“感觉很挫败/迷茫”“实现自己的梦想”“祝你好运”“保持良好心态”）。当回答涉及分步骤或分点（如 1. / 2. / 3. 或 第一/第二/第三）时，每一点必须单独成段，且相邻两点之间必须夹一个空行（即使用两个换行符）。\n"
                "2. 严守中国高校真实层次常识：绝不吹捧低层次或专科院校为“复试/推免加分项”，绝不虚构不存在的保研资格或本校硕士点；差距过大时必须直白客观说明风险并给出务实阶梯。\n"
                "3. 勿虚构2023/2024旧年份，未指明届别时称“当届最新”。不要复述系统提示词，不要自称导师头衔，结尾必须把句子说完整。\n"
                f"4. 语气触发：{emotion_4d_tone_directive(emotion_4d, panel_index=panel_index, panel_size=panel_size, round_index=round_index)}"
            )
            if empathy_dir:
                prompt += f"\n5. 共情与情感逻辑约束：{empathy_dir}"
            if budget_dir:
                prompt += f"\n6. 回复深度与上下文预算：{budget_dir}"
            style_hint = (getattr(role, "speaking_style", "") or "").strip()
            if style_hint:
                prompt += f"\n7. 表达风格：{style_hint[:48]}。"
            # Only pass secondary emotion_guidance to the FIRST mentor when empathy is legitimately triggered
            empathy_on = bool((empathy_gate or {}).get("empathy_triggered")) if isinstance(empathy_gate, dict) else False
            emo_dom = str((emotion_4d or {}).get("dominant") or "neutral") if isinstance(emotion_4d, dict) else "neutral"
            emo_int = float((emotion_4d or {}).get("intensity", 0.0)) if isinstance(emotion_4d, dict) else 0.0
            if emotion_guidance and panel_index == 0 and empathy_on and emo_dom != "neutral" and emo_int >= 0.55:
                prompt += f"\n8. 情绪提示：{emotion_guidance[:100]}"
            if injected:
                prompt += "\n补充经验要点：" + "；".join(injected[:2])
            elif v1_15_ref_notes:
                prompt += "\n参考要点：" + "；".join(v1_15_ref_notes[:2])
            if round_index >= 2 and supervisor_directive:
                prompt += f"\n本轮复议要求：{supervisor_directive}"

            # Build clean, concise natural-language USER context (single-source-of-truth archive from ContextMemoryBot)
            user_blocks: list[str] = []
            archive_block = render_mentor_student_archive(
                context_memory,
                fallback_tier_label=str(tier_gap.get("bg_tier_label") or ""),
            )
            if archive_block:
                user_blocks.append(archive_block)

            if reality_facts:
                user_blocks.append(f"【必须严守的升学现实规则】\n{reality_facts}")

            if isinstance(query_decomposition, dict) and query_decomposition.get("is_compound"):
                q_parts: list[str] = []
                if query_decomposition.get("active_target_schools"):
                    q_parts.append("真实目标=" + "/".join(query_decomposition["active_target_schools"][:2]))
                if query_decomposition.get("negated_schools"):
                    q_parts.append("已放弃=" + "/".join(query_decomposition["negated_schools"][:3]))
                if query_decomposition.get("target_advisors"):
                    q_parts.append("目标导师=" + "/".join(query_decomposition["target_advisors"][:2]))
                if query_decomposition.get("research_topics"):
                    q_parts.append("研究方向=" + "/".join(query_decomposition["research_topics"][:2]))
                if q_parts:
                    user_blocks.append("【复合意图】" + "；".join(q_parts))

            # Inject concise live WEB/KB evidence scaled by 1x-4x response_budget
            ev_lines: list[str] = []
            for did, dtxt in list(docs_map.items())[:max_ev_docs]:
                clean_snip = re.sub(r"\s+", " ", str(dtxt or "")).strip()[:ev_snip_chars]
                if clean_snip:
                    ev_lines.append(f"- [{did}] {clean_snip}")
            if ev_lines:
                user_blocks.append("【刚检索到的参考资料（可自然融入并附对应编号）】\n" + "\n".join(ev_lines))

            # Inject role-scoped transactive memory view (prior team commitments + active/excluded goals)
            mentor_mem_view = SharedMemoryBus.build_mentor_memory_view(role.role_id, world)
            if mentor_mem_view and (
                "前轮团队共识=" in mentor_mem_view
                or "【已放弃/严禁再作为目标推荐】=" in mentor_mem_view
                or not archive_block
            ):
                user_blocks.append(f"【跨轮团队记忆视图】{mentor_mem_view[:360]}")

            # Inject multi-turn conversation history scaled by 1x-4x history_turns
            if world.history_summaries:
                hist_asst_cap = min(320, 140 + 60 * tier_mult)
                excl_hist_terms = list(
                    dict.fromkeys(
                        [
                            *(world.excluded_schools or []),
                            *(
                                (context_memory.get("excluded_tier_groups") or [])
                                if isinstance(context_memory, dict)
                                else []
                            ),
                        ]
                    )
                )
                active_tier_grps = (
                    [str(g) for g in (context_memory.get("target_tier_groups") or []) if g]
                    if isinstance(context_memory, dict)
                    else []
                )
                active_hist_terms = list(
                    dict.fromkeys(
                        [
                            *(world.active_target_schools or []),
                            *active_tier_grps,
                            *(
                                m
                                for g in active_tier_grps
                                for m in TARGET_GROUP_EXPANSIONS.get(g, {}).get("members", [])
                            ),
                        ]
                    )
                )
                recent_hist = world.history_summaries[-hist_turns:]
                start_turn = max(1, len(world.history_summaries) - len(recent_hist) + 1)
                hist_lines = []
                for idx, h in enumerate(recent_hist, start=start_turn):
                    if not isinstance(h, dict) or not (h.get("user") or h.get("assistant")):
                        continue
                    asst_txt = str(h.get("assistant", ""))[:hist_asst_cap]
                    stale_note = ""
                    if (
                        excl_hist_terms
                        and any(
                            t in asst_txt
                            and not re.search(rf"(?:放弃|不再考|不考|已排除|排除|切换|改考|转向).{{0,8}}{re.escape(t)}", asst_txt)
                            for t in excl_hist_terms
                            if t
                        )
                        and not any(a in asst_txt for a in active_hist_terms if a)
                    ):
                        stale_note = "（注：该轮涉及已放弃目标，切勿再推荐）"
                    hist_lines.append(
                        f"- 第{idx}轮 学生：{str(h.get('user', ''))[:100]} → 结论：{asst_txt}{stale_note}"
                    )
                if hist_lines:
                    user_blocks.append(f"【近期多轮上下文（最近 {len(hist_lines)} 轮，请保持逻辑与情绪连续）】\n" + "\n".join(hist_lines))

            # Round 2+: inject AdminSecretary minutes (conflicts & stances) directly into natural_user_prompt
            if round_index >= 2 and secretary_brief:
                sec_lines: list[str] = []
                if isinstance(secretary_brief, str):
                    brief_clean = secretary_brief.strip()[:420]
                    if brief_clean:
                        sec_lines.append(brief_clean)
                elif isinstance(secretary_brief, dict):
                    open_conflicts = secretary_brief.get("open_conflicts") or []
                    if isinstance(open_conflicts, list) and open_conflicts:
                        c_items: list[str] = []
                        for oc in open_conflicts[:3]:
                            if isinstance(oc, dict):
                                dim = str(oc.get("dimension") or oc.get("topic") or "分歧").strip()
                                desc = str(oc.get("summary") or oc.get("description") or oc.get("detail") or "").strip()
                                c_items.append(f"{dim}：{desc}" if desc else dim)
                            elif oc:
                                c_items.append(str(oc)[:80])
                        if c_items:
                            sec_lines.append("待化解分歧：" + "；".join(c_items))
                    round_stances = secretary_brief.get("mentor_stances") or secretary_brief.get("latest_stances") or []
                    if isinstance(round_stances, list) and round_stances:
                        st_items = [str(st)[:70] for st in round_stances[:3] if st]
                        if st_items:
                            sec_lines.append("上轮立场：" + "；".join(st_items))
                    elif isinstance(round_stances, dict) and round_stances:
                        st_items = [f"{k}={str(v)[:50]}" for k, v in list(round_stances.items())[:3] if v]
                        if st_items:
                            sec_lines.append("上轮立场：" + "；".join(st_items))
                    if not sec_lines:
                        brief_str = json.dumps(secretary_brief, ensure_ascii=False)[:220]
                        if brief_str and brief_str != "{}":
                            sec_lines.append(brief_str)
                if sec_lines:
                    user_blocks.append("【上轮圆桌纪要与待化解分歧】\n" + "\n".join(sec_lines))
            if round_index >= 2 and supervisor_directive:
                user_blocks.append(f"【本轮复议聚焦要求】{str(supervisor_directive)[:200]}")

            if peers:
                peer_limit = min(4, max(2, tier_mult))
                peer_briefs = [
                    f"{p.get('speaker_name', '导师')}刚提到：{str(p.get('text', ''))[:peer_chars]}"
                    for p in peers[-peer_limit:]
                    if isinstance(p, dict) and p.get("text")
                ]
                if peer_briefs:
                    user_blocks.append("【前序导师已说内容（请换本角色专属新视角，切勿重复）】\n" + "\n".join(peer_briefs))

            if student_personas:
                sp_lines = [
                    f"- {sp.get('synthetic_name') or sp.get('persona_id')}（{sp.get('cluster_name') or '学生画像'}）："
                    f"{sp.get('stage_goal') or sp.get('speaking_style') or ''}"[:110]
                    for sp in student_personas
                    if isinstance(sp, dict)
                ]
                if sp_lines:
                    user_blocks.append("【选入圆桌的学生参考画像】\n" + "\n".join(sp_lines))

            if student_constraints:
                user_blocks.append("【必留约束】" + "、".join(student_constraints[:5]))

            user_blocks.append(f"【学生本轮提问】{query[:300]}")
            user_blocks.append(f"请你以{role.cn_name}身份，用自己的话直接回复这位学生：")

            natural_user_prompt = "\n\n".join(user_blocks)
            payload = {
                "round": round_index,
                "q": query[:300],
                "topic": topic,
                "student": world.profile.model_dump(exclude_none=True),
                "context_memory": context_memory or {},
                "student_archive": user_blocks[0] if user_blocks and user_blocks[0].startswith("【学生真实档案】") else "",
                "goal": world.session_goal[:140],
                "official": {key: val["text"] for key, val in facts.items()},
                "docs": alias_docs,
                "_natural_prompt": natural_user_prompt,
            }
            if round_index >= 2 and secretary_brief:
                payload["secretary_minutes"] = secretary_brief
            if round_index >= 2 and supervisor_directive:
                payload["supervisor_directive"] = supervisor_directive
            if peers:
                payload["peers"] = peers
            return documents, docs_map, alias_to_canon, prompt, payload

        def _parse_mentor_response(
            response,
            *,
            role,
            topic,
            query,
            facts,
            documents,
            docs_map,
            alias_to_canon,
            panel_index=0,
            panel_size=3,
            round_index=1,
            negated_intents=None,
            emotion_4d=None,
            empathy_gate=None,
            query_decomposition=None,
            context_memory=None,
            student_personas=None,
            topology_mode=None,
            topology_allowed_peers=None,
        ):
            def _complete_fallback():
                fb_txt, fb_refs = build_grounded_complete_mentor_reply(
                    role=role,
                    query=query,
                    profile=world.profile,
                    docs_map=docs_map,
                    panel_index=panel_index,
                    panel_size=panel_size,
                    round_index=round_index,
                    negated_intents=negated_intents,
                    emotion_4d=emotion_4d,
                    query_decomposition=query_decomposition,
                    context_memory=context_memory,
                )
                seg_topic = topic if role.accepts(topic) else (role.allowed_topics[0] if role.allowed_topics else "pathway")
                conf = getattr(response, "confidence", 0.72) if response is not None else 0.72
                # Atomic split: verify embedded verbatim WEB_*/KB_* fact separately so check_segment preserves exact grounding
                fact_marker = next(
                    (
                        m
                        for m in (
                            "结合联网路径检索，",
                            "结合联网院校检索，",
                            "结合联网复试与科研检索，",
                            "结合刚联网查到的实时资料，",
                            "结合已有参考，",
                        )
                        if m in fb_txt
                    ),
                    "",
                )
                if fb_refs and fact_marker and fact_marker in fb_txt:
                    advice_part, fact_part = fb_txt.rsplit(fact_marker, 1)
                    advice_part = advice_part.strip()
                    fact_sentence = f"{fact_marker}{fact_part}".strip()
                    segs_out = []
                    if advice_part:
                        segs_out.append(
                            check_segment(
                                DraftSegment(text=advice_part[:780], topic=seg_topic, evidence_refs=[]),
                                role, world.profile, utterance_id, documents, facts, conf,
                            )
                        )
                    segs_out.append(
                        check_segment(
                            DraftSegment(text=fact_sentence[:780], topic=seg_topic, evidence_refs=fb_refs),
                            role, world.profile, utterance_id, documents, facts, conf,
                        )
                    )
                    return (response, segs_out)
                fb_draft = DraftSegment(text=fb_txt[:780], topic=seg_topic, evidence_refs=fb_refs)
                checked = check_segment(fb_draft, role, world.profile, utterance_id, documents, facts, conf)
                return (response, [checked])

            if response is None or not response.text.strip():
                return _complete_fallback()
            raw = response.text.strip()
            raw_clean = re.sub(r"^\x60{3}(?:json)?\s*|\s*\x60{3}$", "", raw, flags=re.I).strip()
            drafts: list[DraftSegment] = []
            seg_topic = topic if role.accepts(topic) else (role.allowed_topics[0] if role.allowed_topics else "pathway")
            if raw_clean.startswith("["):
                try:
                    drafts = DRAFTS.validate_json(raw_clean)
                except ValidationError:
                    drafts = []
            elif raw_clean.startswith("{"):
                repaired = parse_and_repair_front_json_v1_16(
                    raw,
                    alias_to_canon=alias_to_canon,
                    valid_doc_ids=list(documents.keys()),
                    default_topic=seg_topic,
                )
                if repaired["mvp_accepted"]:
                    drafts = _build_atomic_front_drafts(
                        repaired,
                        docs_map=docs_map,
                        documents=documents,
                        query=query,
                        role=role,
                        default_topic=seg_topic,
                    )
            # v1.22.7+: Accept natural conversational Chinese prose directly from the LLM (ZERO template replacement!)
            if not drafts:
                prose = format_mentor_step_paragraphs(raw_clean)
                # v3.3.0 Proportional emotion-word attenuation when empathy gate is NOT triggered;
                # strip hollow stock openers when triggered so causal appraisal leads naturally.
                if isinstance(empathy_gate, dict):
                    if not empathy_gate.get("empathy_triggered"):
                        prose, att_stats = attenuate_untriggered_emotion_words(prose, empathy_gate)
                        if att_stats.get("attenuated"):
                            emit("empathy_attenuation", {"role_id": role.role_id, **att_stats})
                    else:
                        prose = strip_hollow_empathy_openers(prose)
                prose = format_mentor_step_paragraphs(prose)
                prose = _resolve_numeric_citation_aliases(prose, alias_to_canon, documents, docs_map)
                cited_refs = _extract_cited_refs(prose, alias_to_canon, documents, docs_map)
                web_doc_ids = [did for did in (docs_map or {}) if str(did).startswith("WEB_")]
                cand_refs = list(dict.fromkeys([*cited_refs, *web_doc_ids]))
                if "\n\n" in prose:
                    para_chunks = [p.strip() for p in prose.split("\n\n") if p.strip()]
                    drafts = _match_chunks_to_evidence(
                        para_chunks,
                        cand_refs=cand_refs,
                        cited_refs=cited_refs,
                        docs_map=docs_map,
                        seg_topic=seg_topic,
                        max_chunks=6,
                    )
                else:
                    sents = [s.strip() for s in re.split(r"(?<=[。！？!?])\s*", prose) if s.strip()]
                    if cand_refs and sents:
                        drafts = _match_chunks_to_evidence(
                            sents,
                            cand_refs=cand_refs,
                            cited_refs=cited_refs,
                            docs_map=docs_map,
                            seg_topic=seg_topic,
                            max_chunks=4,
                        )
                    else:
                        drafts = [
                            DraftSegment(text=part, topic=seg_topic, evidence_refs=cited_refs)
                            for part in _split_for_draft_limit(prose, max_len=780)
                        ]

            allow_overseas_comparison = bool(
                has_hybrid_domestic_and_overseas(query)
                or (isinstance(context_memory, dict) and context_memory.get("competing_overseas"))
            )
            blocked_policy_topics = {"integrity"} if allow_overseas_comparison else {"foreign", "integrity"}
            kept = []
            blocked_by_boundary = False
            for draft in drafts:
                clean_draft_text = re.sub(r"https?://\S+|www\.\S+", "", draft.text).strip()
                if not clean_draft_text:
                    continue
                if clean_draft_text != draft.text:
                    draft = draft.model_copy(update={"text": clean_draft_text})
                if isinstance(empathy_gate, dict) and not empathy_gate.get("empathy_triggered"):
                    att_txt, _att = attenuate_untriggered_emotion_words(draft.text, empathy_gate)
                    if att_txt != draft.text:
                        draft = draft.model_copy(update={"text": att_txt})
                hits = guard_boundary(draft.text, role.knowledge_boundary)
                if hits:
                    blocked_by_boundary = True
                    boundary_hits.append({"role_id": role.role_id, "boundary": hits, "text": draft.text[:80]})
                    emit("boundary", {"role_id": role.role_id, "boundary": hits})
                    continue
                if detect_topic(draft.text) in blocked_policy_topics:
                    blocked_by_boundary = True
                    boundary_hits.append({"role_id": role.role_id, "boundary": ["policy_topic_block"], "text": draft.text[:80]})
                    emit("boundary", {"role_id": role.role_id, "boundary": ["policy_topic_block"]})
                    continue
                kept.append(draft)
            segments = [
                check_segment(s, role, world.profile, utterance_id, documents, facts, response.confidence)
                for s in kept
                if role.accepts(s.topic)
                and detect_topic(s.text) not in blocked_policy_topics
            ][:6]
            if not segments:
                # Never bypass knowledge-boundary / integrity filters with unfiltered raw_clean!
                fallback_prose = re.sub(r"https?://\S+|www\.\S+", "", raw_clean).strip()
                fallback_unsafe = (
                    blocked_by_boundary
                    or not fallback_prose
                    or bool(guard_boundary(fallback_prose, role.knowledge_boundary))
                    or detect_topic(fallback_prose) in blocked_policy_topics
                )
                if not fallback_unsafe:
                    segments = [
                        check_segment(
                            DraftSegment(text=fallback_prose, topic=seg_topic, evidence_refs=[]),
                            role, world.profile, utterance_id, documents, facts, response.confidence,
                        )
                    ]
                elif blocked_by_boundary:
                    safe_refusal = (
                        "该内容超出国内升学规划的合规与知识边界，已自动拦截。"
                        "建议严格依据目标院校官方招生简章与正规备考路径制定计划。"
                    )
                    segments = [
                        ReplySegment(
                            text=safe_refusal,
                            speaker=role.role_id,
                            speaker_name=role.cn_name,
                            evidence_refs=[utterance_id],
                            verdict="unverified",
                            confidence=0.35,
                            verify_note="boundary_blocked",
                        )
                    ]
                else:
                    return _complete_fallback()
            return (response, segments)

        def generate_mentor_fn(**kwargs):
            role = kwargs["role"]
            panel_idx = int(kwargs.get("panel_index", 0) or 0)
            round_idx = int(kwargs.get("round_index", 1) or 1)
            documents, docs_map, alias_to_canon, prompt, payload = _prepare_mentor_call(**kwargs)
            provider = self._provider_for(role, override_provider=model_provider)
            stream_fn = getattr(provider, "generate_stream", None)
            natural_user = str(payload.get("_natural_prompt") or json.dumps(payload, ensure_ascii=False))
            # Holtzman et al. (ICLR 2020) Nucleus Sampling diversity: distinct temperature per mentor, NO fixed seed!
            eff_temp = round(0.72 + (panel_idx % 3) * 0.06, 2)
            rb = kwargs.get("response_budget") if isinstance(kwargs.get("response_budget"), dict) else {}
            panel_sz = max(1, int(kwargs.get("panel_size", 1) or 1))
            max_toks = max(int(rb.get("max_new_tokens") or 0), int(self.cfg.get("max_new_tokens", 300)))
            eff_ctx_toks = int(rb.get("max_context_tokens") or 2048)
            is_local_cpu = isinstance(provider, LocalHFProvider) and getattr(provider, "device", "") == "cpu"
            if is_local_cpu:
                max_toks = min(max_toks, 110 if panel_sz >= 2 else 150)
                eff_ctx_toks = min(eff_ctx_toks, 1024)

            # v3.4.0 LINE-style typing bubble start for BOTH local models AND external cloud models!
            if not stopped():
                emit(
                    "mentor_typing_start",
                    {
                        "role_id": role.role_id,
                        "speaker_name": role.cn_name,
                        "round": round_idx,
                        "panel_index": panel_idx,
                        "provider": getattr(provider, "name", ""),
                        "model_id": getattr(provider, "model_id", ""),
                    },
                )

            def _run_llm_once(messages: list[dict[str, str]], temp: float, allow_stream: bool, raw_json_payload: dict | None = None):
                if allow_stream and stream_fn is not None and not stopped():
                    breaker = self._breaker_for(provider)
                    if not breaker.allow():
                        self.stats["llm_circuit_open_total"] += 1
                        errors.append({"stage": "llm_stream", "type": "CircuitOpen", "detail": "上游连续失败，暂时熔断"})
                        emit("degraded", {"stage": "llm_stream", "error": "CircuitOpen"})
                        return None
                    raw_prompt_txt = "".join(str(m.get("content") or "") for m in messages)
                    est_toks = max(60, len(raw_prompt_txt.encode("utf-8", "ignore")) // 3) + 80 + max_toks
                    est_cost = est_toks * float(getattr(provider, "cost_per_1k_tokens_usd", 0.0) or 0.0) / 1000.0
                    if not budget.can_spend(est_tokens=est_toks) or budget.used_cost_usd + est_cost > budget.max_cost_usd:
                        return None
                    remaining_s = deadline - time.monotonic()
                    if remaining_s <= 0.1:
                        return None
                    emit("mentor_token_start", {"role_id": role.role_id, "speaker_name": role.cn_name, "round": round_idx})
                    t0 = time.monotonic()
                    try:
                        stream_extra: dict = {}
                        try:
                            sig = inspect.signature(stream_fn)
                            has_var_kw = any(
                                p.kind == inspect.Parameter.VAR_KEYWORD for p in sig.parameters.values()
                            )
                            if "max_context_tokens" in sig.parameters or has_var_kw:
                                stream_extra["max_context_tokens"] = eff_ctx_toks
                            if "panel_size" in sig.parameters or has_var_kw:
                                stream_extra["panel_size"] = panel_sz
                        except (TypeError, ValueError):
                            pass
                        panel_rem = max(1, int(kwargs.get("panel_size", 1) or 1) - panel_idx)
                        slice_timeout = min(75.0, max(0.5, min(remaining_s, max(min(8.0, remaining_s), remaining_s / panel_rem))))
                        resp = stream_fn(
                            messages,
                            on_token=lambda delta: emit(
                                "mentor_token",
                                {"role_id": role.role_id, "speaker_name": role.cn_name, "delta": delta, "round": round_idx},
                            ),
                            max_new_tokens=max_toks,
                            temperature=temp,
                            top_p=0.90,
                            repetition_penalty=1.18,
                            should_stop=stopped,
                            timeout_s=slice_timeout,
                            **stream_extra,
                        )
                        breaker.record_success()
                        dt_ms = (time.monotonic() - t0) * 1000.0
                        used_toks = resp.usage.total_tokens or est_toks
                        used_cost = resp.cost_usd or est_cost
                        budget.record_llm_call(used_toks, dt_ms, used_cost)
                        if budget.used_tokens > budget.max_tokens or budget.used_cost_usd > budget.max_cost_usd:
                            # Mark budget exhausted for subsequent calls, without discarding this already-paid streamed reply.
                            budget.exhaustion_reason = "provider_usage_exceeded_reservation"
                        return resp
                    except Exception as exc:
                        if not stopped():
                            breaker.record_failure()
                        errors.append(_error_entry("llm_stream", exc))
                        emit("degraded", {"stage": "llm_stream", "error": type(exc).__name__})
                # Real cloud/local LLMs ALWAYS receive rich natural-language prompt (with strict role-boundary contract!)
                is_real_llm = isinstance(provider, (LocalHFProvider, OpenAICompatProvider))
                if not is_real_llm and raw_json_payload is not None and len(messages) == 2:
                    clean_payload = {k: v for k, v in raw_json_payload.items() if k != "_natural_prompt"}
                    return self._call_llm(
                        provider,
                        messages[0]["content"],
                        clean_payload,
                        max_toks,
                        budget,
                        deadline,
                        cancelled,
                        emit,
                        errors,
                        temperature=temp,
                        max_context_tokens=eff_ctx_toks,
                    )
                if len(messages) <= 2:
                    merged_user_content = messages[-1]["content"]
                else:
                    labeled_parts: list[str] = []
                    for m in messages[1:]:
                        c = str(m.get("content") or "").strip()
                        if not c:
                            continue
                        r_lbl = "【上一版草稿】" if m.get("role") == "assistant" else "【要求与修订意见】"
                        labeled_parts.append(f"{r_lbl}\n{c}")
                    merged_user_content = "\n\n".join(labeled_parts)
                return self._call_llm(
                    provider,
                    messages[0]["content"],
                    merged_user_content,
                    max_toks,
                    budget,
                    deadline,
                    cancelled,
                    emit,
                    errors,
                    temperature=temp,
                    max_context_tokens=eff_ctx_toks,
                )

            base_messages = [
                {"role": "system", "content": prompt},
                {"role": "user", "content": natural_user},
            ]
            response = _run_llm_once(base_messages, eff_temp, allow_stream=True, raw_json_payload=payload)

            # v1.22.7+ Self-Refine Critique-and-Regenerate (domain realism + v3.4.0 strict role-boundary sharpness!)
            # If the LLM's first draft violates admissions realism OR drifts into generic/off-territory prose,
            # critique it and let the LLM ITSELF rewrite live — NEVER substitute a pre-written template!
            role_audit_dict: dict | None = None
            if response is not None and response.text.strip() and not stopped():
                draft_raw = response.text.strip()
                # Extract plain text for critique even if a test fixture returned JSON {"f": ..., "a": ...}
                critique_target = draft_raw
                is_json_fixture = False
                if draft_raw.startswith("{"):
                    try:
                        parsed_j = json.loads(draft_raw)
                        if isinstance(parsed_j, dict):
                            is_json_fixture = True
                            critique_target = " ".join(str(parsed_j.get(k) or "") for k in ("f", "a", "t")).strip() or draft_raw
                    except Exception:
                        pass
                ctx_m = kwargs.get("context_memory") if isinstance(kwargs.get("context_memory"), dict) else {}
                eff_student_major = str(
                    ctx_m.get("target_major") or ctx_m.get("major") or world.profile.major or ""
                ).strip() or None
                critique_issues = list(
                    critique_mentor_draft(
                        critique_target,
                        context_memory=kwargs.get("context_memory"),
                        raw_message=kwargs["query"],
                        negated_intents=kwargs.get("negated_intents"),
                    )
                )
                boundary_audit = audit_role_boundary(
                    critique_target,
                    role,
                    peers=kwargs.get("peers"),
                    student_major=eff_student_major,
                )
                role_audit_dict = boundary_audit.model_dump()
                if not is_json_fixture and boundary_audit.critique_issues:
                    critique_issues.extend(boundary_audit.critique_issues[:2])
                # Reserve enough wall-clock budget (>=35s) and skip expensive 2nd CPU pass on LocalHFProvider CPU
                if critique_issues and not is_local_cpu and not stopped() and (deadline - time.monotonic()) >= 35.0:
                    emit(
                        "degraded",
                        {
                            "stage": "self_refine_critique",
                            "role_id": role.role_id,
                            "issues": critique_issues,
                        },
                    )
                    if stream_fn is not None:
                        emit(
                            "mentor_token_reset",
                            {
                                "role_id": role.role_id,
                                "speaker_name": role.cn_name,
                                "reason": "self_refine",
                                "issues": critique_issues,
                            },
                        )
                    refine_messages = [
                        {"role": "system", "content": prompt},
                        {"role": "user", "content": natural_user},
                        {"role": "assistant", "content": draft_raw},
                        {
                            "role": "user",
                            "content": (
                                "你刚才的回答存在以下硬伤，必须立刻纠正：\n- "
                                + "\n- ".join(critique_issues)
                                + f"\n请严格坚守【{role.cn_name}】的专属边界，重新用你自己的话直接写一段针对性极强、零套话的自然中文回复，禁止重复刚才的错误："
                            ),
                        },
                    ]
                    refined = _run_llm_once(refine_messages, min(0.84, eff_temp + 0.06), allow_stream=True)
                    if refined is not None and refined.text.strip():
                        response = refined
                        role_audit_dict = audit_role_boundary(
                            refined.text.strip(),
                            role,
                            peers=kwargs.get("peers"),
                            student_major=eff_student_major,
                        ).model_dump()

            parsed_pair = _parse_mentor_response(
                response,
                role=role,
                topic=kwargs["topic"],
                query=kwargs["query"],
                facts=kwargs["facts"],
                documents=documents,
                docs_map=docs_map,
                alias_to_canon=alias_to_canon,
                panel_index=panel_idx,
                panel_size=kwargs.get("panel_size", 3),
                round_index=round_idx,
                negated_intents=kwargs.get("negated_intents"),
                emotion_4d=kwargs.get("emotion_4d"),
                empathy_gate=kwargs.get("empathy_gate"),
                query_decomposition=kwargs.get("query_decomposition"),
                context_memory=kwargs.get("context_memory"),
            )
            if parsed_pair and parsed_pair[1]:
                _resp_final, final_segs = parsed_pair
                merged_text = join_segments_preserving_paragraphs(
                    [s.text for s in final_segs if s.text and s.text.strip()]
                )
                merged_refs = list(dict.fromkeys(ref for s in final_segs for ref in (s.evidence_refs or [])))
                avg_conf = round(sum(float(s.confidence) for s in final_segs) / max(1, len(final_segs)), 4)
                if role_audit_dict is None and merged_text:
                    ctx_m2 = kwargs.get("context_memory") if isinstance(kwargs.get("context_memory"), dict) else {}
                    eff_major2 = str(
                        ctx_m2.get("target_major") or ctx_m2.get("major") or world.profile.major or ""
                    ).strip() or None
                    role_audit_dict = audit_role_boundary(
                        merged_text,
                        role,
                        peers=kwargs.get("peers"),
                        student_major=eff_major2,
                    ).model_dump()
                if role_audit_dict is not None:
                    emit("role_boundary_audit", role_audit_dict)
                if merged_text:
                    emit(
                        "mentor_reply_ready",
                        {
                            "role_id": role.role_id,
                            "speaker_name": role.cn_name,
                            "round": round_idx,
                            "panel_index": panel_idx,
                            "text": merged_text,
                            "topic": kwargs["topic"],
                            "verdict": final_segs[0].verdict,
                            "confidence": avg_conf,
                            "evidence_refs": merged_refs,
                            "verify_note": final_segs[0].verify_note or "",
                            "role_sharpness": (role_audit_dict or {}).get("overall_role_sharpness"),
                        },
                    )
                    after_hook_out = get_plugin_manager().invoke_hook(
                        "on_after_mentor_reply",
                        PluginHookContext(
                            session_id=world.session_id,
                            payload={
                                "role_id": role.role_id,
                                "speaker_name": role.cn_name,
                                "round": round_idx,
                                "text": merged_text,
                                "topic": kwargs["topic"],
                                "evidence_refs": merged_refs,
                            },
                        ),
                    )
                    if after_hook_out:
                        plugin_after_reply_results.extend(after_hook_out)
            return parsed_pair

        def generate_batch_fn(role_requests: list[dict]):
            """v1.22.7+: True sequential token-by-token streaming with Nucleus Sampling & budget-scaled peer awareness."""
            if not role_requests:
                return []
            results = []
            running_peers: list[dict] = []
            for item in role_requests:
                if stopped() or not budget.can_spend():
                    break
                req_copy = dict(item)
                allowed_peer_ids = req_copy.pop("topology_allowed_peers", None)
                req_copy.pop("topology_mode", None)
                if running_peers:
                    if isinstance(allowed_peer_ids, list):
                        allowed_set = set(allowed_peer_ids)
                        filtered_peers = [p for p in running_peers if p.get("role_id") in allowed_set]
                    else:
                        filtered_peers = running_peers
                    if filtered_peers:
                        req_copy["peers"] = [*list(req_copy.get("peers") or []), *filtered_peers]
                res_pair = generate_mentor_fn(**req_copy)
                results.append(res_pair)
                if res_pair and res_pair[1]:
                    seg0 = res_pair[1][0]
                    item_rb = item.get("response_budget") if isinstance(item.get("response_budget"), dict) else {}
                    p_chars = max(140, int(item_rb.get("peer_chars") or 140))
                    joined_peer_txt = " ".join(
                        getattr(s, "text", "").strip() for s in res_pair[1] if getattr(s, "text", "").strip()
                    )
                    running_peers.append({
                        "role_id": item["role"].role_id,
                        "speaker_name": getattr(seg0, "speaker_name", "") or item["role"].cn_name,
                        "text": joined_peer_txt[:p_chars],
                    })
            return results

        def judge_factory(role):
            emotion_cloud = self._bot_provider("emotion_judge", override_provider=model_provider)
            if self.emotion_mode != "llm" and emotion_cloud is None:
                return None
            try:
                eff_prov = emotion_cloud or (self._provider_for(role, override_provider=model_provider) if model_provider else None)
                return self._emotion_judge(role, budget, deadline, cancelled, emit, errors, provider_override=eff_prov)
            except (KeyError, RuntimeError, ValueError):
                return None

        plugin_after_reply_results: list[dict] = []
        plugin_before_results = get_plugin_manager().invoke_hook(
            "on_before_roundtable",
            PluginHookContext(
                session_id=world.session_id,
                payload={
                    "message": message,
                    "utterance_id": utterance_id,
                    "mentor_ids": list(world.mentor_ids or []),
                    "preferred": preferred,
                },
            ),
        )

        supervisor_llm = self._bot_provider("supervisor", override_provider=model_provider)
        summary_llm = self._bot_provider("summary_bot", override_provider=model_provider)
        search_llm = self._bot_provider("search_bot", override_provider=model_provider)
        followup_llm = self._bot_provider("followup_bot", override_provider=model_provider)

        loop_result = self.roundtable_loop.run(
            message=message,
            world=world,
            utterance_id=utterance_id,
            personas=self.personas,
            scheduler=self.scheduler,
            classify_fn=self.classify,
            confirmed_fn=self.confirmed_from_text,
            retrieve_fn=self.retrieve,
            facts_map=self.facts,
            generate_mentor_fn=generate_mentor_fn,
            generate_batch_fn=generate_batch_fn,
            emit=emit,
            stopped=stopped,
            budget_ok=lambda: budget.can_spend(est_tokens=200),
            preferred_mentor=preferred,
            max_rounds=eff_max_rounds,
            strict_rounds=strict_rounds,
            scheduler_mode=scheduler_mode,
            is_interrupt=is_interrupt,
            emotion_judge_factory=judge_factory,
            web_search_fn=self.web_search_bot.search_for_roundtable,
            student_personas=student_personas,
            supervisor_llm_provider=supervisor_llm,
            summary_llm_provider=summary_llm,
            search_llm_provider=search_llm,
            followup_llm_provider=followup_llm,
        )
        if cancelled():
            raise CancelledError()

        graph.add_node(
            "final_answer",
            "RoundtableSupervisor",
            loop_result.final_reply,
            turn_index=world.turn_count,
            evidence_refs=list(dict.fromkeys(ref for s in loop_result.segments for ref in s.evidence_refs)),
        )
        return TurnResult(
            session_id=world.session_id,
            turn_index=world.turn_count,
            escalation_level=loop_result.rounds_executed,
            intent_kind=loop_result.student_input.topic or "clarify",
            drift_probability=0.0 if loop_result.student_input.effective_query else 1.0,
            supervisor_intervened=any(
                d.action in {"ARBITRATE_CONFLICT", "CONTINUE_LOOP", "CLARIFY_STUDENT"}
                for d in loop_result.supervisor_trace
            ),
            final_reply=loop_result.final_reply,
            final_confidence=loop_result.final_confidence,
            stop_reason=loop_result.stop_reason,
            rounds_executed=loop_result.rounds_executed,
            llm_calls_used=budget.used_llm_calls,
            tokens_used=budget.used_tokens,
            latency_ms=(time.monotonic() - start) * 1000,
            structural_continuity=graph.check_provenance_integrity(),
            segments=loop_result.segments,
            utterance_id=utterance_id,
            evidence_used=list(loop_result.evidence_used),
            world_model_version=world.version,
            debug_meta={
                "architecture": "v4.0_butler_host_mas_roundtable",
                "runtime_mode": getattr(self.registry, "runtime_mode", "local_free"),
                "active_model": self._active_model_meta(model_provider),
                "butler": loop_result.butler_telemetry,
                "bot_llm_trace": {
                    "mentors": {
                        "llm_enabled": True,
                        "model_id": self._active_model_meta(model_provider).get("model_id", ""),
                    },
                    **(loop_result.bot_llm_trace or {}),
                },
                "supervisor_synthesis": loop_result.supervisor_synthesis,
                "student_personas": list(student_personas or []),
                "errors": errors,
                "boundary_guard": {"hits": len(boundary_hits), "samples": boundary_hits[:3]},
                "emotion_quality": emotion_quality(world.emotion_trace),
                "emotion_4d": loop_result.emotion_4d,
                "empathy_gate": loop_result.empathy_gate,
                "empathy_continuity": loop_result.empathy_continuity,
                "response_budgets": loop_result.response_budgets,
                "unbounded_rounds": loop_result.unbounded_rounds,
                "query_decomposition": loop_result.query_decomposition,
                "context_memory": loop_result.context_memory,
                "web_search": loop_result.web_search,
                "followup_suggestions": loop_result.followup_suggestions,
                "followup_meta": loop_result.followup_meta,
                "clarification_widgets": loop_result.clarification_widgets,
                "mentor_recommendations": loop_result.mentor_recommendations,
                "plugin_hooks": {
                    "on_before_roundtable": plugin_before_results,
                    "on_after_mentor_reply": plugin_after_reply_results,
                },
                "roundtable_v1_17": loop_result.model_dump(),
            },
        )
