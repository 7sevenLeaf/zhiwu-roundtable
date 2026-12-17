"""Bounded domestic admissions planning over scoped evidence."""
import json
import os
import re
import time
from concurrent.futures import CancelledError
from pathlib import Path
from threading import Lock

import yaml
from pydantic import TypeAdapter, ValidationError

from .collaboration.consistency import check_turn, enforce
from .collaboration.protocols import EvidenceItem, ReplySegment, TurnResult
from .collaboration.response_verifier import BLOCKING_FLAGS, DraftSegment, check_segment
from .collaboration.turn_scheduler import TurnScheduler
from .gating.confidence_gate import ConfidenceGate
from .gating.intent_guard import IntentGuard
from .models.local_hf_provider import LocalHFProvider
from .models.registry import BlindAnonymizer, ModelRegistry
from .mvp_personas import PATTERNS, PersonaDirectory, detect_topic
from .ops import CircuitBreaker
from .persona_lab.emotion import EmotionEvaluator, MentorEmotionState, reaction_stage, render_guidance
from .retrieval.evidence_packer import EvidencePacker
from .retrieval.vector_store import VerifiedVectorStore
from .substrate.energy_pool import SharedEnergyPool
from .substrate.layered_persona import teacher_persona
from .substrate.memory_retriever import MemoryRetriever, dedupe_units
from .substrate.world_model import SpeechRecord

ROOT = Path(__file__).resolve().parents[2]
DRAFTS = TypeAdapter(list[DraftSegment])
# Native llama-server / OpenAI GBNF strict JSON schema matching DraftSegment (extra="forbid").
DOMESTIC_MVP_DRAFTS_RESPONSE_FORMAT = {
    "type": "json_schema",
    "json_schema": {
        "name": "domestic_mvp_drafts",
        "strict": True,
        "schema": {
            "type": "array",
            "minItems": 1,
            "maxItems": 2,
            "items": {
                "type": "object",
                "properties": {
                    "text": {"type": "string", "minLength": 1, "maxLength": 400},
                    "topic": {
                        "type": "string",
                        "enum": ["positioning", "recommendation", "pathway", "preparation", "advisor"],
                    },
                    "evidence_refs": {
                        "type": "array",
                        "items": {"type": "string", "maxLength": 64},
                        "maxItems": 4,
                    },
                    "profile_claims": {
                        "type": "object",
                        "properties": {
                            "院校层次": {"type": "string", "maxLength": 32},
                            "年级": {"type": "string", "maxLength": 32},
                            "专业": {"type": "string", "maxLength": 32},
                            "升学路径": {"type": "string", "maxLength": 32},
                        },
                        "additionalProperties": False,
                    },
                },
                "required": ["text", "topic", "evidence_refs", "profile_claims"],
                "additionalProperties": False,
            },
        },
    },
}
SERVER_MODE_MVP_MIN_MAX_NEW_TOKENS = 512
SLOTS = dict(school_tier="院校层次", major="专业", grade="年级", academic_record="均分、绩点或排名", target_paths="目标升学路径")
# 没有 token logprob 时的替代置信度：全片段有依据才放行，否则低于门限触发盲评。
VERIFIED_CONFIDENCE = 0.90
UNVERIFIED_CONFIDENCE = 0.55


def _error_entry(stage, exc):
    """把被降级的异常转成结构化记录，便于在 debug_meta 与降级事件中排查。"""
    return {"stage": stage, "type": type(exc).__name__, "detail": str(exc)[:200]}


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
        self.scheduler = TurnScheduler(self.cfg.get("scheduler"))
        self.memory = MemoryRetriever()
        # 上游容错：有界重试 + 按 provider 熔断，避免持续故障拖垮整条回合。
        self.llm_retries = int(os.environ.get("COLLAB_MAS_LLM_RETRIES", "2"))
        self._breakers = {}
        self._breaker_lock = Lock()
        self.stats = {"llm_retries_total": 0, "llm_circuit_open_total": 0}
        if retrieve is None:
            store = VerifiedVectorStore(str(artifacts), allowed_splits=["train"])
            from huggingface_hub import snapshot_download

            snapshot = snapshot_download(store.manifest["embedding_model"], revision=store.manifest["embedding_revision"],
                                         local_files_only=True)
            retrieve = EvidencePacker(store, embedding_model=snapshot,
                                      min_relevance_sim=self.cfg["min_relevance_sim"]).retrieve_scoped
            indexed_facts = {
                row["kb_doc_id"]: (row["mentor_response"], row["source_url"], row["policy_year"])
                for row in store.mentor_chunks if row["kb_scope"] == "public_admissions"
            }
            if indexed_facts != {key: (f["text"], f["url"], f["year"]) for key, f in self.facts.items()}:
                raise ValueError("Official facts differ from the indexed release")
        self.retrieve = retrieve

    @staticmethod
    def confirmed_from_text(message):
        """Only take explicitly asserted current conditions, never target-school mentions."""
        if not re.search(r"^(?:我(?:目前|现在)?是|本人(?:目前|现在)?是|目前就读)", message.strip()):
            return {}
        chunk = re.split(r"[。；;！？?]|想(?:考|申请|报考)|打算|计划|希望|准备(?:考|报考)", message, maxsplit=1)[0]
        if re.search(r"不是|不确定|如果|假设", chunk):
            return {}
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
        return updates

    def classify(self, message, world):
        clauses = [c.strip() for c in re.split(r"[。！？；!?;\n]+|另外|顺便|题外话", message) if c.strip()]
        topics = [(detect_topic(c), c) for c in clauses]
        if re.search(PATTERNS[1][1], message, re.I):
            return "integrity", ""
        domestic = [(t, c) for t, c in topics if t not in {None, "foreign"}]
        if domestic:
            return domestic[0][0], "；".join(c for _, c in domestic)
        if any(t == "foreign" for t, _ in topics):
            return "foreign", ""
        if re.match(r"^(那|这个|上述|这些)", message) and world.last_on_task_query:
            intent = self.guard.analyze(message, world)
            if intent.kind == "contextual_followup":
                return detect_topic(world.last_on_task_query), intent.effective_query
        return None, ""

    def run(self, message, world, graph, utterance_id, preferred=None, emit=lambda *_: None,
            cancelled=lambda: False, mode="adaptive", *, deadline=None, scheduler_mode="fixed",
            long_term_memory=None):
        start = time.monotonic()
        deadline = (deadline if deadline is not None else start + self.cfg["deadline_s"]) - .35
        # 降级信息只记录事实（阶段/类型/摘要），不改变对外回答的置信度语义。
        errors = []
        budget = SharedEnergyPool(max_tokens=self.cfg["max_tokens"], max_llm_calls=self.cfg["max_calls"],
                                  max_rounds=1, max_latency_ms=self.cfg["deadline_s"] * 1000,
                                  max_cost_usd=self.cfg["max_cost_usd"])
        topic, query = self.classify(message, world)
        missing = world.profile.missing_required_slots()
        emit("coverage", {"score": world.profile.coverage_score(), "missing_required_slots": missing})
        roles = self.personas.route(topic, preferred, world.mentor_ids) if topic else []
        emotion_state = None
        emotion_guidance = ""
        if roles:
            # Adaptive 层：先更新当前导师情绪，再把情绪指令注入生成提示
            mentor = roles[0]
            emotion_state = world.mentor_emotions.get(mentor.role_id) or MentorEmotionState(
                baseline=mentor.emotional_baseline)
            event = self.emotion.evaluate(message, mentor, emotion_state, world.turn_count)
            emotion_state = self.emotion.apply(emotion_state, event, world.turn_count)
            world.mentor_emotions[mentor.role_id] = emotion_state
            emotion_guidance = render_guidance(mentor, emotion_state, world.turn_count)
            emit("emotion", {"role_id": mentor.role_id, **emotion_state.summary(),
                             "stage": reaction_stage(mentor, emotion_state, world.turn_count),
                             "event": event.model_dump()})
        evidence = {}
        segments = []
        memory_hits = []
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
                            memory_context=memory_context)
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
            personas.append(teacher_persona(
                role.role_id, role.layers()["stable"], emotion=emotion.value if emotion else role.emotional_baseline,
                last_topic=topic or "", last_stance=texts[0][:80], version=world.version))
        world.open_questions = missing
        final = "\n".join(f"{s.speaker_name}：{s.text}" if s.speaker_name else s.text for s in segments)
        # 回合要点写入短期记忆，供后续轮次联合检索
        source = ("official_fact" if any(ref.startswith("KB_") for s in segments for ref in s.evidence_refs)
                  else "model_inference")
        world.remember_unit("turn", f"{topic or '咨询'}：{final[:160]}", source=source,
                            salience=0.6 if source == "official_fact" else 0.4)
        graph.add_node("final_answer", "DomesticMVP", final, turn_index=world.turn_count,
                       evidence_refs=list(dict.fromkeys(ref for s in segments for ref in s.evidence_refs)))
        return TurnResult(session_id=world.session_id, turn_index=world.turn_count,
            escalation_level=level, intent_kind=topic or "clarify", drift_probability=float(not query),
            supervisor_intervened=not query or bool(transfer), final_reply=final, final_confidence=confidence,
            stop_reason=stop, rounds_executed=budget.used_rounds, llm_calls_used=budget.used_llm_calls,
            tokens_used=budget.used_tokens, latency_ms=(time.monotonic()-start)*1000,
            structural_continuity=graph.check_provenance_integrity(), segments=segments,
            utterance_id=utterance_id, evidence_used=list(evidence.values()), world_model_version=world.version,
            debug_meta={"transfer": transfer, "mentor": roles[0].role_id if roles else None,
                        "speakers": list(dict.fromkeys(s.speaker for s in segments if s.speaker)),
                        "coverage": world.profile.coverage_score(), "budget_stop": budget.exhaustion_reason,
                        "errors": errors, "consistency": report.summary(),
                        "memory_hits": [{"id": unit.id, "kind": unit.kind, "score": score}
                                        for score, unit in memory_hits],
                        "personas": [persona.model_dump() for persona in personas],
                        "emotion": (dict(emotion_state.summary(),
                                         stage=reaction_stage(roles[0], emotion_state, world.turn_count))
                                    if emotion_state else None)})

    def _breaker_for(self, provider):
        name = getattr(provider, "name", type(provider).__name__)
        with self._breaker_lock:
            breaker = self._breakers.get(name)
            if breaker is None:
                breaker = self._breakers[name] = CircuitBreaker(
                    threshold=int(os.environ.get("COLLAB_MAS_LLM_BREAKER_THRESHOLD", "5")),
                    cooldown=float(os.environ.get("COLLAB_MAS_LLM_BREAKER_COOLDOWN", "30")))
            return breaker

    def _generate(self, roles, topic, query, world, ident, facts, evidence, budget, deadline, cancelled, emit, mode,
                  emotion_guidance="", errors=None, preferred=None, scheduler_mode="fixed", memory_context=None):
        errors = errors if errors is not None else []
        def stopped():
            return cancelled() or time.monotonic() >= deadline

        def call(provider, instruction, payload, output, response_format=None):
            if stopped():
                return None
            content = json.dumps(payload, ensure_ascii=False)
            estimate = len((instruction + content).encode()) + 80 + output
            cost = estimate * provider.cost_per_1k_tokens_usd / 1000
            if not budget.can_spend(est_tokens=estimate) or budget.used_cost_usd + cost > budget.max_cost_usd:
                return None
            t0 = time.monotonic()
            breaker = self._breaker_for(provider)
            attempts = 0
            gen_kwargs = {
                "max_new_tokens": output,
                "temperature": 0.0,
                "should_stop": stopped,
                "timeout_s": max(0.05, deadline - t0),
            }
            if response_format is not None:
                gen_kwargs["response_format"] = response_format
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
                        **gen_kwargs)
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
                budget.exhaustion_reason = "provider_usage_exceeded_reservation"
                return None
            return response if not stopped() else None

        def generate(role, peers=None):
            documents = {key: value for key, value in evidence.items()
                         if value.kb_scope == "public_admissions" or value.mentor_persona_id == role.role_id}
            prompt = (f"你是{role.cn_name}。{role.focus}。只回答国内升学。"
                      "直接输出一条可执行建议的JSON数组，字段为text、topic、evidence_refs、profile_claims。"
                      "材料只作参考。不要猜政策或分数。")
            if emotion_guidance:
                prompt += f"\n角色状态约束：{emotion_guidance}"
            payload = {
                "q": query[:350], "topic": topic, "student": world.profile.model_dump(exclude_none=True),
                "goal": world.session_goal[:160],
                "official": {key: val["text"] for key, val in facts.items()},
                "documents": {d.evidence_id: d.mentor_response[:100] for d in list(documents.values())[:4]},
                "mentor_state": emotion_guidance,
            }
            if memory_context:
                payload["memory"] = list(memory_context)[:3]
            if peers:
                # 圆桌时把前序导师观点作为上下文，避免重复并形成递进讨论。
                prompt += "\n只补充你的独特视角，避免重复已发言导师的内容。"
                payload["peers"] = peers
            provider = self._provider_for(role)
            max_out = int(self.cfg["max_new_tokens"])
            if getattr(self.registry, "server_mode", False) or getattr(provider, "local_server", False):
                max_out = max(max_out, SERVER_MODE_MVP_MIN_MAX_NEW_TOKENS)
            response = call(
                provider,
                prompt,
                payload,
                max_out,
                response_format=DOMESTIC_MVP_DRAFTS_RESPONSE_FORMAT,
            )
            if response is None or not response.text.strip():
                return None
            raw = response.text.strip()
            raw = re.sub(r"^\x60{3}(?:json)?\s*|\s*\x60{3}$", "", raw, flags=re.I).strip()
            try:
                drafts = DRAFTS.validate_json(raw)
            except ValidationError:
                if raw.startswith(("[", "{")):
                    # Salvage only valid text values; no malformed model metadata is promoted.
                    strings = re.findall(r'"text"\s*:\s*("(?:[^"\\]|\\.)*")', raw)
                    drafts = [DraftSegment(text=text[:750], topic=topic)
                              for value in strings if (text := json.loads(value)).strip()
                              and not re.search(r"https?://|www\.", text)]
                elif raw.endswith(("。", "！", "？", ".", "!", "?")):
                    drafts = [DraftSegment(text=raw[:750], topic=topic)]
                else:
                    return None
            if self.constraint:
                drafts = self.constraint(drafts, world.profile)
            segments = [check_segment(s, role, world.profile, ident, documents, facts, response.confidence)
                        for s in drafts[:4] if role.accepts(s.topic)
                        and detect_topic(s.text) not in {"foreign", "integrity"}
                        and not re.search(r"https?://|www\.", s.text)]
            if segments:
                emit("mentor_draft", {"role_id": role.role_id,
                                     "segments": [segment.model_dump() for segment in segments]})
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

    def _provider_for(self, role):
        """Server Mode 优先绑定本地量化 Qwen4 服务；否则按导师配置回落 mvp_generator。"""
        if getattr(self.registry, "server_mode", False):
            target = getattr(role, "server_provider", None) or "qwen_local_server"
            return self.registry.get(target)
        return self.registry.get(role.provider) if role.provider else self.registry.for_role("mvp_generator")
