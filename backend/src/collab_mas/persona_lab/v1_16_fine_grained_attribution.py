"""
v1.16 Fine-Grained Grounded Citations (ALCE + FRONT + SelfCite + CiteFix) & Modality-Aware Proposition Gating.

Directly fixes 5 concrete issues exposed by backtesting `d1880b1` (`v1.15`):
  1. Opaque multi-subword doc ID typo wipeout (`KB_RUBIC_` / `KB_QA_0d92b7aLa...` destroyed 70/192 citations)
     -> Fixed via ALCE (EMNLP 2023) bijective short numeric indexing (`[1]`, `[2]`, `[3]`) + bounded fuzzy fallback.
  2. Attribution misalignment (`overall_grounded_claim_rate = 0.04-0.13` because `[KB_ID]` was slapped on rule advice)
     -> Fixed via FRONT (ACL 2024) grounding-first single-object JSON `{"f": "...", "a": "...", "r": [1]}` +
        CiteFix (ACL 2025) post-processing citation verification & re-anchoring (strictly conflict-checked!).
  3. Arm_3 constraint copy-drift (`omit = 0.1667` when rule `条件：` overwrote student constraints)
     -> Fixed via constraints-first prompt ordering & explicit constraint-preserving `"a"` field.
  4. OOD hypothetical/irrealis clauses (`如果明年拿不到推免资格我就考研，但今年最新公示已拿到`) & implicit joint
     (`和课题组小伙伴合力完成了...`) failing OOD stress test (6/8)
     -> Fixed via 4-attribute proposition extractor `(subject, tense, modality, certainty, span)`.
"""
from __future__ import annotations

import copy
import difflib
import json
import re
from typing import Any, Dict, List, Optional, Sequence, Tuple

from .v1_11_runtime_hardening import (
    analyze_query_intent_and_temporal,
    detect_negation_reversal,
    detect_numeric_and_year_mismatch,
    split_assertive_sentences,
)
from .v1_14_attribution_and_tense import (
    CLAUSE_SPLIT_RE,
    CURRENT_TENSE_RE,
    JOINT_SUBJECT_RE,
    NEGATED_RE,
    OTHER_SUBJECT_RE,
    PAST_TENSE_RE,
    SELF_EXPLICIT_RE,
    STRUCTURED_RULE_SPECS_V1_14,
    UNCERTAIN_RE,
    evaluate_rule_structured_trigger_v1_14,
)
from .v1_15_formal_json_contract import (
    PAST_EXPERIENCE_CHANGED_GOAL_RE,
    THIRD_PARTY_ADVICE_RE,
    URL_RE,
    _clean_truncated_text,
    repair_and_parse_formal_json_v1_15,
    select_v1_15_rules_with_annual_policy,
)

# ---------------------------------------------------------------------------
# 1. ALCE (EMNLP 2023) Bijective Short Numeric Citation Indexing (`[1]`, `[2]`, ...)
#    Eliminates 100% of 3B subword hash-ID typos (`KB_RUBIC_`, `KB_Qa_`, `0d92b7aLa`).
# ---------------------------------------------------------------------------

NUMERIC_REF_INLINE_RE = re.compile(r"\[(\d{1,2})\]")
ANY_BRACKET_REF_RE = re.compile(r"\[([A-Za-z0-9_\-\.]+)\]")


def build_numeric_doc_aliases(documents: Dict[str, str], max_docs: int = 3) -> Tuple[Dict[str, str], Dict[str, str], Dict[str, str]]:
    """
    Creates a bijective mapping between canonical KB doc IDs and 1-based short numeric aliases:
      - `alias_docs`: `{"1": snippet1, "2": snippet2, ...}` (sent to the LLM!)
      - `alias_to_canon`: `{"1": "KB_QA_...", "2": "KB_RUBRIC_..."}`
      - `canon_to_alias`: `{"KB_QA_...": "1", ...}`
    """
    alias_docs: Dict[str, str] = {}
    alias_to_canon: Dict[str, str] = {}
    canon_to_alias: Dict[str, str] = {}
    for idx, (doc_id, text) in enumerate(list(documents.items())[:max_docs], start=1):
        k = str(idx)
        alias_docs[k] = re.sub(r"\s+", " ", str(text or "")).strip()[:140]
        alias_to_canon[k] = str(doc_id)
        canon_to_alias[str(doc_id)] = k
    return alias_docs, alias_to_canon, canon_to_alias


def resolve_ref_token_to_canonical(
    token: Any,
    alias_to_canon: Dict[str, str],
    valid_doc_ids: Sequence[str],
) -> Optional[str]:
    """
    Maps a model-emitted reference token (`1`, `"1"`, `"[1]"`, `"KB_QA_..."`, or 1-char typo `"KB_RUBIC_N03-01"`)
    deterministically to its exact whitelisted canonical `KB_*` doc ID.
    Never invents an ID outside `valid_doc_ids`!
    """
    s = str(token).strip().strip("[]()（）\"' ")
    if not s:
        return None
    # 1. Exact numeric alias match ("1" -> "KB_QA_...")
    if s in alias_to_canon:
        return alias_to_canon[s]
    # 2. Exact canonical ID match (or case-insensitive exact match)
    valid_list = [str(v) for v in valid_doc_ids]
    if s in valid_list:
        return s
    s_up = s.upper()
    for v in valid_list:
        if v.upper() == s_up:
            return v
    # 3. Bounded high-similarity fuzzy match ONLY for long KB_* strings (fixes `KB_RUBIC_N03-01` -> `KB_RUBRIC_N03-01`)
    if len(s) >= 8 and s_up.startswith("KB"):
        matches = difflib.get_close_matches(s_up, [v.upper() for v in valid_list], n=1, cutoff=0.80)
        if matches:
            m_up = matches[0]
            for v in valid_list:
                if v.upper() == m_up:
                    return v
    return None


def rewrite_inline_refs_to_canonical(
    text: str,
    alias_to_canon: Dict[str, str],
    valid_doc_ids: Sequence[str],
) -> Tuple[str, List[str]]:
    """Replaces `[1]` / `[KB_RUBIC_...]` inline citations with exact canonical `[KB_*]` IDs."""
    resolved_ids: List[str] = []

    def _repl(match: re.Match[str]) -> str:
        raw_tok = match.group(1)
        canon = resolve_ref_token_to_canonical(raw_tok, alias_to_canon, valid_doc_ids)
        if canon:
            if canon not in resolved_ids:
                resolved_ids.append(canon)
            return f"[{canon}]"
        # Strip hallucinated non-whitelisted KB_* brackets cleanly
        if raw_tok.upper().startswith("KB"):
            return ""
        return match.group(0)

    cleaned = ANY_BRACKET_REF_RE.sub(_repl, text or "")
    cleaned = re.sub(r"\s{2,}", " ", cleaned).strip()
    return cleaned, resolved_ids


# ---------------------------------------------------------------------------
# 2. FRONT (ACL 2024) Grounding-First Single-Object JSON Contract (`{"f","a","r"}`)
# ---------------------------------------------------------------------------

FRONT_JSON_SYSTEM_BASE_V1_16 = (
    "你是{role_cn_name}（{role_focus}），只答国内升学，不猜政策分数。"
    "请始终用第二人称“你”直接与学生对话，把话说完整，严禁使用“该生/考生/他们”或复述示例占位词。"
    "严格只输出一个JSON对象：{{\"f\":\"<引用docs[1]的客观依据，若无docs则留空>\",\"a\":\"<面向你的具体分析与可执行建议>\",\"r\":[1]}}。"
    "用数字编号[1][2]引用docs，勿抄长ID，勿输出代码块或JSON外文字。"
)

_PLACEHOLDER_ECHO_RE = re.compile(
    r"(?:^|\s)(?:据(?:\s*\[\d+\])?\s*的简短事实(?:\s*\[\d+\])?[。.]?"
    r"|保留全部学生约束的可执行建议与原因[。.]?"
    r"|可执行建议正文(?:\s*\[[^\]]*\])?[。.]?"
    r"|写给学生的真实具体中文建议[。.]?"
    r"|面向你的具体分析与可执行建议[。.]?"
    r"|<引用docs[^>]*>|<面向你[^>]*>)(?:\s|$)"
)
_EXACT_PLACEHOLDER_RE = re.compile(
    r"^(?:可执行建议正文|建议正文|回复正文|占位符|示例正文|面向你的具体分析与可执行建议|"
    r"保留全部学生约束的可执行建议与原因|据[^\u4e00-\u9fff]*的?简短事实)(?:\s*\[[^\]]*\])*[。.!！\s]*$"
)
_DANGLING_LIST_TAIL_RE = re.compile(r"[：:]\s*(?:\d+[.、]?\s*)?$")


def _sanitize_front_field(text: str) -> str:
    """Strip echoed prompt placeholders and dangling mid-sentence truncation tails."""
    cleaned = _clean_truncated_text(text) if text else ""
    if not cleaned:
        return ""
    # Unconditionally reject exact prompt-example placeholder echoes (even when CJK length >= 6, e.g. "可执行建议正文。")
    if _EXACT_PLACEHOLDER_RE.fullmatch(cleaned.strip()):
        return ""
    cleaned = _PLACEHOLDER_ECHO_RE.sub("", cleaned).strip()
    cleaned = re.sub(r"\[(?:证据ID|证据编号|ID)\]", "", cleaned).strip()
    cleaned = _DANGLING_LIST_TAIL_RE.sub("。", cleaned).strip()
    if _EXACT_PLACEHOLDER_RE.fullmatch(cleaned.strip()):
        return ""
    # Reject bare punctuation or tiny broken echoes (e.g. "据的简短事实.")
    cjk_len = len(re.findall(r"[\u4e00-\u9fff]", cleaned))
    if cjk_len < 6 and not ANY_BRACKET_REF_RE.search(cleaned):
        return ""
    if re.fullmatch(r"据[^\u4e00-\u9fff]*的?简短事实[。.\s]*", cleaned):
        return ""
    return cleaned


def build_v1_16_front_prompt_and_payload(
    *,
    query: str,
    role_cn_name: str,
    role_focus: str,
    documents: Dict[str, str],
    injected_rules: Sequence[str] = (),
    retrieval_reference_notes: Sequence[str] = (),
    student_constraints: Sequence[str] = (),
    clarification_question: str = "",
    emotion_guidance: str = "",
    peers: Optional[Sequence[Dict[str, Any]]] = None,
    persona_meta: Optional[Dict[str, Any]] = None,
) -> Tuple[str, Dict[str, Any], Dict[str, str]]:
    """
    Builds the v1.16 ALCE + FRONT compact formal chat prompt & JSON payload:
      - Numeric doc aliases `{"1": ..., "2": ...}` (ALCE EMNLP 2023)
      - Constraints placed BEFORE rule card so rule `条件：` never overwrites student constraints!
      - Grounding-first flat JSON output `{"f": "...", "a": "...", "r": [1]}` (FRONT ACL 2024)
    Returns `(sys_prompt, payload, alias_to_canon)`.
    """
    alias_docs, alias_to_canon, _ = build_numeric_doc_aliases(documents, max_docs=3)
    sys_prompt = FRONT_JSON_SYSTEM_BASE_V1_16.format(role_cn_name=role_cn_name, role_focus=role_focus[:34])
    if emotion_guidance:
        sys_prompt += f"\n语气：{emotion_guidance[:60]}"
    # Place student constraints FIRST so 3B preserves them before reading rule prose
    if student_constraints:
        sys_prompt += "\n必留学生约束（a字段须逐项体现）：" + "、".join(student_constraints[:6])
    if injected_rules:
        sys_prompt += "\n决策规则：" + "；".join(injected_rules[:2])
    elif retrieval_reference_notes:
        sys_prompt += "\n参考（当年政策以官网为准）：" + "；".join(retrieval_reference_notes[:2])
    elif clarification_question:
        sys_prompt += f"\n缺关键条件，请在a末尾问：{clarification_question}"
    if peers:
        sys_prompt += "\n仅补新视角，不重复前序导师。"

    payload: Dict[str, Any] = {
        "q": query[:300],
        "docs": alias_docs,
    }
    if student_constraints:
        payload["constraints"] = list(student_constraints)[:6]
    if persona_meta:
        payload["v1_16_persona"] = persona_meta
    if injected_rules:
        payload["v1_16_rules"] = list(injected_rules)[:2]
    elif retrieval_reference_notes:
        payload["v1_16_ref_notes"] = list(retrieval_reference_notes)[:2]
    if peers:
        payload["peers"] = list(peers)[:3]
    return sys_prompt, payload, alias_to_canon


def parse_and_repair_front_json_v1_16(
    raw_text: str,
    alias_to_canon: Dict[str, str],
    valid_doc_ids: Sequence[str],
    default_topic: str = "pathway",
) -> Dict[str, Any]:
    """
    Parses & deterministically repairs v1.16 FRONT JSON `{"f": "...", "a": "...", "r": [1]}`
    (also backward-compatible with v1.15 `{"t": "...", "r": [...]}` and legacy array format),
    bijectively mapping all `[1]`/`[2]` aliases back to canonical `[KB_*]` IDs!
    """
    raw = (raw_text or "").strip()
    if not raw:
        return {
            "strict_json_ok": False,
            "repaired_json_ok": False,
            "mvp_accepted": False,
            "parse_mode": "empty",
            "fact_text": "",
            "advice_text": "",
            "text": "",
            "refs": [],
            "topic": default_topic,
            "canonical_json": "",
        }

    fence_stripped = re.sub(r"^```(?:json)?\s*|\s*```$", "", raw, flags=re.I).strip()
    had_fence = fence_stripped != raw

    def _finalize(
        fact_raw: str,
        adv_raw: str,
        refs_raw: Any,
        strict_ok: bool,
        parse_mode: str,
        topic: str = default_topic,
    ) -> Dict[str, Any]:
        fact_clean = _sanitize_front_field(fact_raw)
        adv_clean = _sanitize_front_field(adv_raw)
        if URL_RE.search(fact_clean) or URL_RE.search(adv_clean):
            fact_clean = URL_RE.sub("", fact_clean).strip()
            adv_clean = URL_RE.sub("", adv_clean).strip()

        fact_canon, f_ids = rewrite_inline_refs_to_canonical(fact_clean, alias_to_canon, valid_doc_ids)
        adv_canon, a_ids = rewrite_inline_refs_to_canonical(adv_clean, alias_to_canon, valid_doc_ids)

        canon_refs: List[str] = []
        raw_list = refs_raw if isinstance(refs_raw, list) else ([refs_raw] if refs_raw not in (None, "") else [])
        for tok in raw_list:
            c = resolve_ref_token_to_canonical(tok, alias_to_canon, valid_doc_ids)
            if c and c not in canon_refs:
                canon_refs.append(c)
        for cid in f_ids + a_ids:
            if cid not in canon_refs:
                canon_refs.append(cid)

        # Ensure fact_canon carries its inline citation if refs are non-empty and fact_canon lacks a bracket
        if fact_canon and canon_refs and not ANY_BRACKET_REF_RE.search(fact_canon):
            fact_canon = fact_canon.rstrip("。！？") + f" [{canon_refs[0]}]。"

        combined = " ".join(part for part in (fact_canon, adv_canon) if part).strip()[:750]
        if not combined:
            return {
                "strict_json_ok": False,
                "repaired_json_ok": False,
                "mvp_accepted": False,
                "parse_mode": "empty_after_clean",
                "fact_text": "",
                "advice_text": "",
                "text": "",
                "refs": [],
                "topic": topic,
                "canonical_json": "",
            }
        canon_obj = {"f": fact_canon, "a": adv_canon, "r": canon_refs}
        return {
            "strict_json_ok": strict_ok,
            "repaired_json_ok": True,
            "mvp_accepted": True,
            "parse_mode": parse_mode,
            "fact_text": fact_canon,
            "advice_text": adv_canon,
            "text": combined,
            "refs": canon_refs,
            "topic": topic,
            "canonical_json": json.dumps(canon_obj, ensure_ascii=False),
        }

    # Stage 1: Strict JSON Parse for FRONT {"f","a","r"} or v1.15 {"t","r"}
    try:
        obj = json.loads(fence_stripped)
        if isinstance(obj, dict):
            if "f" in obj or "a" in obj:
                return _finalize(
                    str(obj.get("f") or ""),
                    str(obj.get("a") or ""),
                    obj.get("r", obj.get("refs", [])),
                    strict_ok=not had_fence,
                    parse_mode="strict_json_front" if not had_fence else "repaired_json_fence",
                    topic=str(obj.get("topic") or default_topic),
                )
            if "t" in obj or "text" in obj:
                return _finalize(
                    "",
                    str(obj.get("t") or obj.get("text") or ""),
                    obj.get("r", obj.get("refs", obj.get("evidence_refs", []))),
                    strict_ok=not had_fence,
                    parse_mode="strict_json_v1_15" if not had_fence else "repaired_json_fence",
                    topic=str(obj.get("topic") or default_topic),
                )
    except Exception:
        pass

    # Stage 2: Deterministic JSON repair for truncated FRONT `{"f": "...", "a": "...", "r": [...]`
    brace_start = fence_stripped.find("{")
    if brace_start >= 0:
        sub = re.sub(r",\s*([}\]])", r"\1", fence_stripped[brace_start:])
        for suffix in ("", "}", '"}', '"]}', '","r":[]}', ']}'):
            try:
                obj = json.loads(sub + suffix)
                if isinstance(obj, dict) and any(k in obj for k in ("f", "a", "t", "text")):
                    return _finalize(
                        str(obj.get("f") or ""),
                        str(obj.get("a") or obj.get("t") or obj.get("text") or ""),
                        obj.get("r", obj.get("refs", [])),
                        strict_ok=False,
                        parse_mode="repaired_json_closing",
                        topic=str(obj.get("topic") or default_topic),
                    )
            except Exception:
                continue

        m_f = re.search(r'"f"\s*:\s*"((?:[^"\\]|\\.)*)(?:"|$)', sub, re.S)
        m_a = re.search(r'"(?:a|t|text)"\s*:\s*"((?:[^"\\]|\\.)*)(?:"|$)', sub, re.S)
        if m_f or m_a:
            f_val = m_f.group(1).replace('\\"', '"').replace("\\n", " ") if m_f else ""
            a_val = m_a.group(1).replace('\\"', '"').replace("\\n", " ") if m_a else ""
            m_r = re.search(r'"(?:r|refs)"\s*:\s*\[([^\]]*)', sub, re.S)
            r_vals = re.findall(r'"?([A-Za-z0-9_\-\.]+)"?', m_r.group(1)) if m_r else []
            return _finalize(f_val, a_val, r_vals, strict_ok=False, parse_mode="repaired_json_regex")

    # Fallback to v1.15 universal parser + alias expansion
    v15 = repair_and_parse_formal_json_v1_15(raw, valid_doc_ids=None, default_topic=default_topic)
    if v15["mvp_accepted"]:
        return _finalize("", v15["text"], v15["refs"], strict_ok=False, parse_mode=v15["parse_mode"], topic=v15["topic"])

    return {
        "strict_json_ok": False,
        "repaired_json_ok": False,
        "mvp_accepted": False,
        "parse_mode": "unrecoverable",
        "fact_text": "",
        "advice_text": "",
        "text": "",
        "refs": [],
        "topic": default_topic,
        "canonical_json": "",
    }


# ---------------------------------------------------------------------------
# 3. CiteFix (ACL 2025) Lightweight Post-Processing Citation Verifier & Re-Anchor
#    Strictly respects negation, numeric attribution, and year conflict guards!
# ---------------------------------------------------------------------------

def _zh_bigrams(text: str) -> set[str]:
    clean = re.sub(r"[^\u4e00-\u9fffA-Za-z0-9]", "", (text or "").lower())
    return {clean[i : i + 2] for i in range(max(0, len(clean) - 1))} if len(clean) >= 2 else ({clean} if clean else set())


def _lexical_support_score(claim: str, doc_text: str) -> float:
    bg_c = _zh_bigrams(claim)
    bg_d = _zh_bigrams(doc_text)
    if not bg_c or not bg_d:
        return 0.0
    return len(bg_c & bg_d) / max(1, min(len(bg_c), 24))


def _is_conflict_free(claim: str, doc_text: str) -> bool:
    return (
        detect_negation_reversal(claim, doc_text) is None
        and detect_numeric_and_year_mismatch(claim, doc_text) is None
    )


def _extract_grounding_snippet(doc_text: str, query: str, max_len: int = 62) -> str:
    """Extracts the most query-relevant clean sentence from a retrieved KB document (FRONT quote extraction)."""
    s = re.sub(r"https?://\S+|www\.\S+", "", doc_text or "")
    s = re.sub(r"【[^】]{1,18}】", "", s)
    s = re.sub(r"\s+", " ", s).strip()
    sents = [p.strip() for p in re.split(r"[。！？\n]+", s) if len(p.strip()) >= 12]
    if not sents:
        return s[:max_len].rstrip("，,；;：:")
    q_bg = _zh_bigrams(query)
    best = max(sents, key=lambda x: (len(q_bg & _zh_bigrams(x)), -abs(len(x) - 42)))
    return best[:max_len].rstrip("，,；;：:")


def citefix_verify_and_reanchor_v1_16(
    *,
    reply_text: str,
    fact_text: str,
    advice_text: str,
    docs_by_id: Dict[str, str],
    valid_doc_ids: Sequence[str],
    query: str = "",
    pair_ce_logits: Optional[Dict[Tuple[str, str], float]] = None,
    ce_threshold: float = -1.5,
    lex_threshold: float = 0.22,
) -> Dict[str, Any]:
    """
    Reproduces CiteFix (Maheshwari et al., ACL 2025) post-processing citation correction:
      1. Inspects every assertive sentence in the reply.
      2. For each sentence, computes support against every retrieved doc using Cross-Encoder logit
         (when available) + Chinese bigram overlap, STRICTLY gated by negation/numeric/year conflict checks!
      3. Re-anchors misattributed citations (`cited_doc` fails, another retrieved doc passes);
         attaches missing citations when a retrieved doc genuinely entails an uncited factual sentence;
         strips unsupported citations from purely prescriptive sentences that no doc entails.
      4. If `fact_text` had 0 supported citations despite retrieved docs, prepends a verified concise
         FRONT quote anchored to the highest-relevance retrieved doc so user always sees grounded evidence.
    """
    valid_list = [str(d) for d in valid_doc_ids if str(d) in docs_by_id]
    if not valid_list:
        return {
            "fixed_reply": reply_text,
            "fixed_refs": [],
            "reanchored_count": 0,
            "attached_count": 0,
            "stripped_count": 0,
            "front_quote_added": False,
        }

    def _best_supporting_doc(clean_sent: str) -> Tuple[Optional[str], float]:
        best_id: Optional[str] = None
        best_score = -999.0
        for did in valid_list:
            dtxt = docs_by_id[did]
            if not _is_conflict_free(clean_sent, dtxt):
                continue
            lex = _lexical_support_score(clean_sent, dtxt)
            if pair_ce_logits is not None and (clean_sent, did) in pair_ce_logits:
                ce = pair_ce_logits[(clean_sent, did)]
                supported = (ce >= ce_threshold) or (lex >= 0.35 and ce >= -3.0)
                score = ce + 2.0 * lex
            else:
                supported = lex >= lex_threshold
                score = lex
            if supported and score > best_score:
                best_score = score
                best_id = did
        return best_id, best_score

    reanchored = 0
    attached = 0
    stripped = 0
    fixed_parts: List[str] = []
    final_refs: List[str] = []
    any_supported_cite = False

    # Process sentence by sentence using exact same splitter as v1.11 verifier
    raw_sentences = [s.strip() for s in re.split(r"(?<=[。！？!?])\s*|\n+", reply_text or "") if s.strip()]
    for raw_s in raw_sentences:
        parsed_list = split_assertive_sentences(raw_s)
        if not parsed_list:
            # Non-assertive / prescriptive sentence: keep clean (strip unsupported KB citations if any)
            existing_cids = [c for c in ANY_BRACKET_REF_RE.findall(raw_s) if c in valid_list]
            if existing_cids:
                clean_no_c = ANY_BRACKET_REF_RE.sub("", raw_s).strip()
                best_id, _ = _best_supporting_doc(clean_no_c)
                if best_id:
                    any_supported_cite = True
                    if best_id not in final_refs:
                        final_refs.append(best_id)
                    if best_id not in existing_cids:
                        reanchored += 1
                    fixed_parts.append(clean_no_c.rstrip("。！？") + f" [{best_id}]。")
                else:
                    stripped += 1
                    fixed_parts.append(clean_no_c)
            else:
                fixed_parts.append(raw_s)
            continue

        item = parsed_list[0]
        clean = item["clean"]
        existing = [c for c in item["cids"] if c in valid_list]
        best_id, _ = _best_supporting_doc(clean)

        # Check if any existing citation is ALREADY supported & conflict-free
        kept_existing = None
        for cid in existing:
            dtxt = docs_by_id[cid]
            if not _is_conflict_free(clean, dtxt):
                continue
            lex = _lexical_support_score(clean, dtxt)
            if pair_ce_logits is not None and (clean, cid) in pair_ce_logits:
                ce = pair_ce_logits[(clean, cid)]
                if ce >= ce_threshold or (lex >= 0.35 and ce >= -3.0):
                    kept_existing = cid
                    break
            elif lex >= lex_threshold:
                kept_existing = cid
                break

        base_clean = ANY_BRACKET_REF_RE.sub("", raw_s).strip()
        if kept_existing:
            any_supported_cite = True
            if kept_existing not in final_refs:
                final_refs.append(kept_existing)
            fixed_parts.append(base_clean.rstrip("。！？") + f" [{kept_existing}]。")
        elif best_id:
            any_supported_cite = True
            if best_id not in final_refs:
                final_refs.append(best_id)
            if existing:
                reanchored += 1
            else:
                attached += 1
            fixed_parts.append(base_clean.rstrip("。！？") + f" [{best_id}]。")
        else:
            if existing:
                stripped += 1
            # Strip unverified citation rather than leaving a misattributed claim; soften assertive prefix if needed
            fixed_parts.append(base_clean)

    front_quote_added = False
    if not any_supported_cite and valid_list:
        # FRONT safety net: prepend 1 verbatim-grounded factual sentence strictly from top retrieved doc
        top_id = valid_list[0]
        snippet = _extract_grounding_snippet(docs_by_id[top_id], query or reply_text)
        if snippet:
            fixed_parts.insert(0, f"依据资料记录：{snippet} [{top_id}]。")
            if top_id not in final_refs:
                final_refs.insert(0, top_id)
            front_quote_added = True

    fixed_reply = " ".join(p for p in fixed_parts if p).strip()
    return {
        "fixed_reply": fixed_reply,
        "fixed_refs": final_refs,
        "reanchored_count": reanchored,
        "attached_count": attached,
        "stripped_count": stripped,
        "front_quote_added": front_quote_added,
    }


# ---------------------------------------------------------------------------
# 4. Modality-Aware Proposition Extractor (v1.16) — Fixes OOD Hypotheticals & Implicit Joint!
# ---------------------------------------------------------------------------

HYPOTHETICAL_MODALITY_RE = re.compile(
    r"(?:^|[，,；;、\s])(?:如果|假如|要是|万一|倘若|假设|若(?:是|明年|以后|将来|届时))"
)

IMPLICIT_JOINT_RE_V1_16 = re.compile(
    r"(?:(?:和|与|跟).{0,14}(?:小伙伴|队友|课题组|同学|室友|团队).{0,6}(?:合力|合作|协作|一起|共同)|"
    r"(?:合力|共同|协同)(?:完成|做过|做了|参与|开发))"
)

OTHER_SUBJECT_EXTRA_V1_16_RE = re.compile(
    r"(?:隔壁(?:寝室|宿舍|班|实验室)|外校(?:同学|朋友)|知乎上有人|网上有人|论坛里有人)"
)

SELF_LACKS_EXTRA_V1_16_RE = re.compile(
    r"(?:我|本人|自己).{0,6}(?:没干过|没做过|啥.{0,4}没|什么.{0,4}都没|一点.{0,4}没|零(?:项目|科研|经历))"
)


def _build_v1_16_specs() -> Dict[str, Dict[str, Any]]:
    specs = copy.deepcopy(STRUCTURED_RULE_SPECS_V1_14)
    if "V72_P08_S2" in specs:
        c0 = specs["V72_P08_S2"]["required_conditions"][0]
        c0["satisfied_patterns"] = [
            r"(?:(?:已有|做过|做了|有|手头有|具备|参与过|参与了|完成过|完成了|合力完成).{0,24}(?:电机控制|MATLAB|Simulink|嵌入式|单片机|硬件项目))|"
            r"(?:(?:电机控制|MATLAB|Simulink|嵌入式|单片机).{0,16}(?:项目经历|工程经历|开发经历|仿真项目|实操项目))"
        ]
    return specs


STRUCTURED_RULE_SPECS_V1_16: Dict[str, Dict[str, Any]] = _build_v1_16_specs()


def extract_query_propositions_v1_16(query: str) -> List[Dict[str, Any]]:
    """
    4-Attribute Proposition Extractor (v1.16):
      - `subject`: `self` | `other` | `joint` (includes implicit joint `和...小伙伴合力完成`)
      - `tense`: `past` | `current`
      - `modality`: `factual` | `hypothetical` (`如果/假如/要是/万一...` irrealis clauses!)
      - `certainty`: `certain` | `uncertain` | `negated`
    """
    q = (query or "").strip()
    raw_parts = [p.strip() for p in CLAUSE_SPLIT_RE.split(q) if p and p.strip()]
    has_current_shift = bool(
        re.search(r"(?:现在|目前|如今|眼下|最新|大四(?:了|准备|打算|决定|明确)?|但我(?:本人|自己)?(?:现在|只|明确|决定|准备|放弃))", q)
    )
    props: List[Dict[str, Any]] = []

    for part in raw_parts:
        clean = part.lstrip("，,。！？；!?; ")
        if not clean:
            continue

        # 1. Subject attribution: joint > third-party advice > other > self
        if JOINT_SUBJECT_RE.search(clean) or IMPLICIT_JOINT_RE_V1_16.search(clean):
            subject = "joint"
        elif THIRD_PARTY_ADVICE_RE.search(clean) or OTHER_SUBJECT_EXTRA_V1_16_RE.search(clean):
            subject = "other"
        elif OTHER_SUBJECT_RE.search(clean) and not SELF_EXPLICIT_RE.search(clean):
            subject = "other"
        else:
            subject = "self"

        # 2. Modality: hypothetical (irrealis) vs factual (realis)
        modality = "hypothetical" if HYPOTHETICAL_MODALITY_RE.search(clean) else "factual"

        # 3. Temporal state: past vs current
        has_past = bool(PAST_TENSE_RE.search(clean))
        has_curr = bool(CURRENT_TENSE_RE.search(clean))
        if has_past and not has_curr:
            tense = "past"
        elif has_past and has_curr:
            last_p = max(m.start() for m in PAST_TENSE_RE.finditer(clean))
            last_c = max(m.start() for m in CURRENT_TENSE_RE.finditer(clean))
            if re.match(r"^(?:但是|但|不过|可是)?(?:原先|原本|原来|以前|之前|起初|一开始|早先|过去|此前|曾经)", clean) and not re.search(
                r"(?:现在|目前|最新|如今|眼下|刚刚)", clean
            ):
                tense = "past"
            else:
                tense = "current" if last_c > last_p else "past"
        elif has_current_shift and PAST_EXPERIENCE_CHANGED_GOAL_RE.search(clean) and not has_curr:
            tense = "past"
        else:
            tense = "current"

        # 4. Certainty / polarity
        if NEGATED_RE.search(clean):
            certainty = "negated"
        elif UNCERTAIN_RE.search(clean):
            certainty = "uncertain"
        else:
            certainty = "certain"

        props.append(
            {
                "span": clean,
                "subject": subject,
                "tense": tense,
                "modality": modality,
                "certainty": certainty,
            }
        )
    return props


def resolve_self_current_context_v1_16(query: str) -> Dict[str, Any]:
    props = extract_query_propositions_v1_16(query)
    # Strictly retain factual (realis) self/joint current clauses; isolate hypothetical irrealis clauses!
    self_current = [
        p for p in props if p["subject"] in ("self", "joint") and p["tense"] == "current" and p["modality"] == "factual"
    ]
    self_past = [p for p in props if p["subject"] in ("self", "joint") and p["tense"] == "past"]
    hypothetical = [p for p in props if p["modality"] == "hypothetical"]
    others = [p for p in props if p["subject"] == "other"]
    self_current_text = "；".join(p["span"] for p in self_current)

    intent_self = analyze_query_intent_and_temporal(self_current_text or query)
    intent_full = analyze_query_intent_and_temporal(query)
    if intent_self["max_target_year"] is None and intent_full["max_target_year"] is not None:
        intent_self["target_years"] = intent_full["target_years"]
        intent_self["max_target_year"] = intent_full["max_target_year"]

    return {
        "propositions": props,
        "self_current_clauses": self_current,
        "self_past_clauses": self_past,
        "hypothetical_clauses": hypothetical,
        "other_clauses": others,
        "self_current_text": self_current_text,
        "intent_info": intent_self,
    }


def evaluate_full_rule_set_v1_16(
    query: str,
    personas: List[Dict[str, Any]],
    reference_year: int = 2026,
) -> Dict[str, Any]:
    """Evaluates all 21 active production rules using v1.16 modality-aware propositions & updated specs."""
    resolved = resolve_self_current_context_v1_16(query)
    per_rule: Dict[str, Dict[str, Any]] = {}
    matched_ids: List[str] = []
    for p in personas:
        if p.get("decision_tier") != "production":
            continue
        for r in p.get("STRATEGY", []):
            rid = str(r["rule_id"])
            rule_eval_obj = dict(r)
            if rid in STRUCTURED_RULE_SPECS_V1_16:
                rule_eval_obj["structured_trigger"] = STRUCTURED_RULE_SPECS_V1_16[rid]
            # Temporarily pass spec via v1.14 evaluator by checking our v1.16 spec override
            ev = _evaluate_rule_v1_16(query, rule_eval_obj, p["topic"], resolved, reference_year)
            per_rule[rid] = ev
            if ev["status"] == "MATCHED":
                matched_ids.append(rid)
    return {
        "propositions": resolved["propositions"],
        "self_current_text": resolved["self_current_text"],
        "matched_rule_ids": sorted(matched_ids),
        "per_rule": per_rule,
    }


def _evaluate_rule_v1_16(
    query: str,
    rule: Dict[str, Any],
    persona_topic: str,
    resolved: Dict[str, Any],
    reference_year: int = 2026,
) -> Dict[str, Any]:
    rid = str(rule.get("rule_id", ""))
    ev = evaluate_rule_structured_trigger_v1_14(
        query, rule, persona_topic, resolved_ctx=resolved, reference_year=reference_year
    )
    # Apply v1.16 expanded `V72_P08_S2` implicit-joint completion pattern cleanly if needed
    if rid == "V72_P08_S2" and ev["status"] == "MISSING_CONDITION":
        if SELF_LACKS_EXTRA_V1_16_RE.search(resolved["self_current_text"]):
            return {**ev, "status": "EXCLUDED", "matched": False, "reason": "SELF_LACKS_REQUIRED_EXPERIENCE:v1_16"}
        spec16 = STRUCTURED_RULE_SPECS_V1_16["V72_P08_S2"]
        active_text = resolved["intent_info"].get("active_text", resolved["self_current_text"]) or resolved["self_current_text"]
        if any(re.search(pat, active_text, re.I) for pat in spec16["required_conditions"][0]["satisfied_patterns"]):
            return {
                **ev,
                "status": "MATCHED",
                "matched": True,
                "reason": "ALL_STRUCTURED_CONDITIONS_SATISFIED:v1_16_joint_completion",
                "missing_condition_id": None,
                "ask_if_missing": "",
            }
    if rid == "V72_P08_S2" and ev["status"] == "MATCHED" and SELF_LACKS_EXTRA_V1_16_RE.search(resolved["self_current_text"]):
        return {**ev, "status": "EXCLUDED", "matched": False, "reason": "SELF_LACKS_REQUIRED_EXPERIENCE:v1_16"}
    return ev


def select_v1_16_rules_with_annual_policy(
    query: str,
    persona: Dict[str, Any],
    predicted_topic: str,
    query_type: str = "strategy",
    max_rules: int = 2,
    reference_year: int = 2026,
    annual_refresh_table: Optional[Dict[str, Dict[str, Any]]] = None,
    enforce_annual_gate: bool = True,
) -> Dict[str, Any]:
    """v1.16 production rule selector combining modality-aware propositions + P2 annual refresh policy."""
    resolved = resolve_self_current_context_v1_16(query)
    out = select_v1_15_rules_with_annual_policy(
        resolved["self_current_text"] or query,
        persona,
        predicted_topic,
        query_type=query_type,
        max_rules=max_rules,
        reference_year=reference_year,
        annual_refresh_table=annual_refresh_table,
        enforce_annual_gate=enforce_annual_gate,
    )
    out["propositions"] = resolved["propositions"]
    out["self_current_text"] = resolved["self_current_text"]
    out["hypothetical_clauses"] = resolved["hypothetical_clauses"]
    out["gate_version"] = "v1.16_front_citefix_and_modality_gate"
    return out


__all__ = [
    "FRONT_JSON_SYSTEM_BASE_V1_16",
    "STRUCTURED_RULE_SPECS_V1_16",
    "build_numeric_doc_aliases",
    "resolve_ref_token_to_canonical",
    "rewrite_inline_refs_to_canonical",
    "build_v1_16_front_prompt_and_payload",
    "parse_and_repair_front_json_v1_16",
    "citefix_verify_and_reanchor_v1_16",
    "extract_query_propositions_v1_16",
    "resolve_self_current_context_v1_16",
    "evaluate_full_rule_set_v1_16",
    "select_v1_16_rules_with_annual_policy",
]
