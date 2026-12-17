"""
v1.15 Formal Chat Single-Object JSON Contract, Deterministic Stage-2 Repair,
Condition+Action+Reason Rule Capsules, Enhanced Attribution, and Annual Refresh Gate.

Grounded in 4 downloaded 2024-2025 high-impact papers (`docs/papers/v1_15_structured_output/`):
  1. Tam et al. (EMNLP 2024, arXiv:2408.02442) — Let Me Speak Freely? (simplify JSON schema to avoid format tax)
  2. Dong et al. (MLSys 2025, arXiv:2411.15100) — XGrammar (prefix-guided / constrained structured decoding)
  3. Geng et al. (2025, arXiv:2501.10868) — JSONSchemaBench (joint evaluation of schema compliance & content quality)
  4. Yang et al. (TMLR 2025, arXiv:2505.20139) — StructEval (flat object short-key schema + explicit syntax/path checks)
"""
from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

from .v1_11_runtime_hardening import (
    analyze_query_intent_and_temporal,
)
from .v1_13_counterfactual_and_capsules import (
    ACTION_PLUS_REASON_CAPSULES_V1_13,
)
from .v1_14_attribution_and_tense import (
    ANNUAL_RULE_EVERGREEN_VS_OFFICIAL_V1_14,
    CLAUSE_SPLIT_RE,
    CURRENT_TENSE_RE,
    JOINT_SUBJECT_RE,
    NEGATED_RE,
    OTHER_SUBJECT_RE,
    PAST_TENSE_RE,
    SELF_EXPLICIT_RE,
    UNCERTAIN_RE,
    evaluate_rule_structured_trigger_v1_14,
    select_v1_14_structured_rules_or_clarify,
)

# ---------------------------------------------------------------------------
# 1. Condition + Core Action + Key Reason/Risk Rule Capsules (All 21 Active Rules)
#    Full 5-tuple stays in audit/provenance layer; runtime injects compact 3-part card.
# ---------------------------------------------------------------------------

COND_ACTION_REASON_CAPSULES_V1_15: Dict[str, str] = {
    "V72_P01_S1": "条件：两校层次专业相近且重视实习视野｜动作：在同等条件下优先一二线城市，再核对课程与生活成本｜理由：大城市提供更密实习与行业信息，避免仅凭印象错选。",
    "V72_P02_S1": "条件：考虑2026跨专业考研且不确定适应度｜动作：先核目标校跨考限制与大纲，拿真题试学一周测差距｜理由：先试错可避免复习数月才发现专业课断层或跨考受限。",
    "V72_P03_S1": "条件：交通与材料保研双线权衡且有科研经历｜动作：并排核对两方向当年推免门槛、先修课与个人贡献｜理由：双线对照可在确认前留出退路，防学科受限踏空。",
    "V72_P03_S2": "条件：保研咨询中院校层次/排名口径或推免资格未明｜动作：先核实本校当年推免资格状态与有效排名百分比口径｜理由：不同院校推免率差异大，排名不等于稳拿资格。",
    "V72_P04_S1": "条件：有读博意向且已明确科研志趣｜动作：按发表记录、在读去向与资助制度逐项尽调意向导师｜理由：直博/读博周期长，只看名气忽略课题组生态易致中途受阻。",
    "V72_P04_S2": "条件：对长期科研方向或意向导师适配度任一仍有疑虑｜动作：将先硕后博/硕转博纳入对比，核对目标院系当年转博与退出文件｜理由：直博中途转向成本高，先硕保留低成本退出权。",
    "V72_P07_S1": "条件：2026报考安徽工业大学085404需核复试与报录｜动作：直接联系该校研招官渠，逐项核对当年复试科目、是否上机及同口径报录比｜理由：历年口径与机试会变动，凭往届传闻备考易踩坑。",
    "V72_P07_S2_FROM_P07": "条件：备考408或计算机自命题且基础不均｜动作：按真题错因拆解数据结构/计组/OS/计网四科短板并定周刷题复盘表｜理由：盲目通读教材效率低，以真题暴露薄弱模块提分更稳。",
    "V72_P08_S1": "条件：计算机低年级且本校ACM竞赛氛围与梯队薄弱｜动作：评估拿奖投入产出比，尽早联系导师进组做机器学习/科研项目｜理由：弱校单打ACM获奖周期长，科研项目对保研复试转化更稳。",
    "V72_P08_S2": "条件：已获推免资格且本人具备电机控制/MATLAB/Simulink嵌入式项目｜动作：按问题—本人方案—量化指标三段重构项目，附代码与仿真证据｜理由：只罗列项目名称难证深度，量化个人贡献才能打动面试导师。",
    "V72_P08_S3": "条件：已获推免资格且有AI实验室经历，比较南大AI学硕与计算机｜动作：先核当年两方向推免接收条件与限报规则，按实验衔接度集中打磨｜理由：盲目海投分散精力，精准匹配实验室方向通过率更高。",
    "V72_P09_S2": "条件：AI/机器学习方向仍在工业界实习与学术申博间犹豫｜动作：安排一段高含金量研究型实习或课题组合作，设定评估节点再定去向｜理由：空想难以判断适配度，实操验证能显著降低路径误判风险。",
    "V72_P13_S1": "条件：2026跨考或转方向商科需补先修短板｜动作：对照当年目标项目目录与成绩单，按数学/经济/财管/英语短板排序补齐｜理由：泛泛复习会耗尽时间，先补核心先修缺口才能过复试门槛。",
    "V72_P13_S2": "条件：2026考研在国际商务与数字经济间比较选型｜动作：先锁2–3所候选校，并排对照当年官方大纲、核心课与先修缺口后再定复习｜理由：各校自命题差异大，不看当年大纲盲目备考易偏题。",
    "V72_P13_S3": "条件：会计本科已明确实践或学术偏好，权衡多商科方向｜动作：先核各项目当年培养方案与研究方法要求，按会计可迁移技能排序申请｜理由：不同商科项目对实践/学术侧重不同，错配会削弱本科优势。",
    "V72_P14_S1": "条件：理工跨法学/社科或法律硕士择校｜动作：先确认非法学/法学报考身份限制，按城市实习资源与院校法学口碑分层择校｜理由：法硕身份门槛刚性且重实务地域，误判资格或地域将影响执业起点。",
    "V72_P15_S1": "条件：本科低年级对生物信息/计算生物等交叉方向感兴趣｜动作：在保持本专业GPA同时系统补修数理统计与Python/生信基础并跟做小课题｜理由：交叉生命科学高度依赖定量与编程工具，仅靠湿实验背景难以竞争。",
    "V72_P15_S2": "条件：交叉方向或临床/基础医学深造权衡｜动作：分别列出规培/科研年限与毕业去向，向在读师兄师姐核实工作强度后再定轨｜理由：不同培养轨道时间成本与职业出口差异大，盲目跨轨极难回头。",
    "V72_P16_S2": "条件：2026比较华东师大城区系与地理学系人文地理方向｜动作：横向核对两系当年招生目录、培养方案与导师方向，就业坚持同届同口径比较｜理由：单平台零散传闻偏差大，唯有同口径官方材料可作择系依据。",
    "V72_P16_S3": "条件：物理学本科尚未锁定具体细分研究方向｜动作：先旁听凝聚态/交叉/理论组会并研读近三年综述，大三前做一次短期轮转｜理由：物理各分支方法论差异悬殊，未体验直接锁定易致读研动力不足。",
    "V72_P17_S1": "条件：2026设计类考研比较同济/江南/湖南等院校｜动作：先按当年初复试科目与作品集要求初筛，再以同届同地域就业样本辅助对比｜理由：设计考研对作品集风格与手绘/快题口径敏感，跨校盲目备考风险高。",
}

# ---------------------------------------------------------------------------
# 2. P2 Annual Verification Refresh Table (All 11 Annual-Sensitive Active Rules)
#    Policy: Unverified annual rules are DEMOTED to retrieval-reference-only;
#    they CANNOT enter strong rule injection until verified against official catalog.
# ---------------------------------------------------------------------------

ANNUAL_OFFICIAL_URL_HINTS: Dict[str, str] = {
    "V72_P02_S1": "https://yz.chsi.com.cn/zsml/ (研招网当年招生专业目录—跨考限制与初试科目)",
    "V72_P03_S1": "目标院校研究生院官网当年接收推免生办法与学科目录",
    "V72_P03_S2": "本科所在高校教务处当年推荐优秀应届本科毕业生免试攻读研究生工作细则",
    "V72_P04_S2": "目标院系当年硕博连读/硕转博选拔与分流退出实施细则",
    "V72_P07_S1": "https://graduate.ahut.edu.cn/ (安徽工业大学研究生院当年招生专业目录与复试方案)",
    "V72_P08_S3": "https://grawww.nju.edu.cn/ (南京大学研究生院当年推免接收办法与限报说明)",
    "V72_P13_S1": "https://yz.chsi.com.cn/zsml/ (目标院校当年商科硕士招生目录与自命题书目)",
    "V72_P13_S2": "各候选院校研究生院当年国际商务/数字经济官方考试大纲",
    "V72_P13_S3": "各候选院校商学院当年培养方案与招生简章",
    "V72_P16_S2": "https://yjszs.ecnu.edu.cn/ (华东师范大学研招网当年城区系与地理学系目录及培养方案)",
    "V72_P17_S1": "同济大学/江南大学/湖南大学研究生招生网当年设计类初复试科目与作品集要求",
}


def build_default_annual_refresh_table(reference_year: int = 2026) -> List[Dict[str, Any]]:
    """
    Constructs the structured P2 Annual Verification Refresh Table for all 11
    `annual_verification_required` production rules.
    Default status is `PENDING_ANNUAL_CHECK` (`injectable_for_strong_rule=False`),
    enforcing retrieval-reference-only until human/official verification is logged.
    """
    rows: List[Dict[str, Any]] = []
    for rid, spec in ANNUAL_RULE_EVERGREEN_VS_OFFICIAL_V1_14.items():
        rows.append(
            {
                "rule_id": rid,
                "applicable_year": int(reference_year),
                "official_source_url": ANNUAL_OFFICIAL_URL_HINTS.get(rid, "PENDING_OFFICIAL_URL"),
                "last_verified_date": None,
                "expiring_fields": list(spec["annual_official_check_fields"]),
                "evergreen_decision_steps": spec["evergreen_decision_steps"],
                "verification_status": "PENDING_ANNUAL_CHECK",
                "injectable_for_strong_rule": False,
                "fallback_policy": "RETRIEVAL_REFERENCE_ONLY",
                "table_version": "v1.15",
            }
        )
    return rows


def load_annual_refresh_table(path: Optional[Path] = None) -> Dict[str, Dict[str, Any]]:
    """Loads annual refresh table keyed by rule_id (falls back to built-in default table)."""
    if path is not None and path.exists():
        data = json.loads(path.read_text(encoding="utf-8"))
        rows = data.get("rules", data) if isinstance(data, dict) else data
        return {str(r["rule_id"]): r for r in rows}
    return {str(r["rule_id"]): r for r in build_default_annual_refresh_table()}


# ---------------------------------------------------------------------------
# 3. P0 Simplified Single-Object Formal JSON Prompt + Stage-2 Deterministic Repair
# ---------------------------------------------------------------------------

KB_REF_INLINE_RE = re.compile(r"\[([A-Za-z0-9_\-\.]+)\]")
URL_RE = re.compile(r"https?://|www\.", re.I)

# Short, flat single-object JSON contract (Tam EMNLP 2024 + StructEval TMLR 2025)
# Never put copyable placeholder phrases like "可执行建议正文" inside the JSON template (P0-1 fix for 0.5B/3B SLMs!)
FORMAL_JSON_SYSTEM_BASE_V1_15 = (
    "你是{role_cn_name}（{role_focus}），只答国内升学，不猜政策分数。"
    "严格只输出一个JSON对象，包含两个键：t（写给学生的真实具体中文建议，引用证据时在句末附对应ID）与 r（引用的证据ID字符串数组）。"
    "禁止照抄提示词里的字段说明或占位短语，不要输出数组、Markdown代码块或任何JSON外文字。"
)


def build_v1_15_formal_prompt_and_payload(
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
) -> Tuple[str, Dict[str, Any]]:
    """
    Builds the compact v1.15 formal chat system prompt and minimal JSON payload:
      - Single flat JSON object output (`{"t": "...", "r": ["KB_ID"]}`)
      - Non-duplicated rule injection (`条件｜动作｜理由`)
      - Explicit student constraints retention checklist
      - Unverified annual rules passed strictly as `ref_notes` (never strong rule!)
    """
    sys_prompt = FORMAL_JSON_SYSTEM_BASE_V1_15.format(role_cn_name=role_cn_name, role_focus=role_focus[:36])
    if emotion_guidance:
        sys_prompt += f"\n语气：{emotion_guidance[:60]}"
    if injected_rules:
        sys_prompt += "\n规则：" + "；".join(injected_rules[:2])
    elif retrieval_reference_notes:
        sys_prompt += "\n参考（当年政策以官网为准）：" + "；".join(retrieval_reference_notes[:2])
    elif clarification_question:
        sys_prompt += f"\n缺关键条件，请在建议末问：{clarification_question}"
    if student_constraints:
        sys_prompt += "\n必留约束：" + "、".join(student_constraints[:6])
    if peers:
        sys_prompt += "\n仅补新视角，不重复前序导师。"

    compact_docs = {str(k): str(v).replace("\n", " ")[:120] for k, v in list(documents.items())[:3]}
    payload: Dict[str, Any] = {
        "q": query[:300],
        "docs": compact_docs,
    }
    if student_constraints:
        payload["constraints"] = list(student_constraints)[:6]
    if persona_meta:
        payload["v1_15_persona"] = persona_meta
    if injected_rules:
        payload["v1_15_rules"] = list(injected_rules)[:2]
    elif retrieval_reference_notes:
        payload["v1_15_ref_notes"] = list(retrieval_reference_notes)[:2]
    if peers:
        payload["peers"] = list(peers)[:3]
    return sys_prompt, payload


def _sanitize_refs(raw_refs: Any, text: str, valid_doc_ids: Optional[Sequence[str]] = None) -> List[str]:
    valid_set = set(valid_doc_ids) if valid_doc_ids is not None else None
    found: List[str] = []
    if isinstance(raw_refs, list):
        for item in raw_refs:
            s = str(item).strip().strip("[]")
            if s and (valid_set is None or s in valid_set) and s not in found:
                found.append(s)
    elif isinstance(raw_refs, str) and raw_refs.strip():
        s = raw_refs.strip().strip("[]")
        if valid_set is None or s in valid_set:
            found.append(s)
    # Also deterministically recover inline `[KB_ID]` citations from `text` if whitelisted
    for cid in KB_REF_INLINE_RE.findall(text or ""):
        if (valid_set is None or cid in valid_set) and cid not in found:
            found.append(cid)
    return found


def _clean_truncated_text(text: str) -> str:
    t = (text or "").strip()
    t = re.sub(r"\\n", "\n", t)
    t = re.sub(r"\s+", " ", t).strip()
    # Trim dangling half-bracket citation like "[KB_QA_123"
    t = re.sub(r"\[[A-Za-z0-9_\-]{0,20}$", "", t).strip()
    if t and t[-1] not in ("。", "！", "？", ".", "!", "?", "]", "）", ")"):
        # If truncated mid-sentence after a complete sentence, keep cleanly up to last clause boundary if long enough
        last_end = max(t.rfind("。"), t.rfind("？"), t.rfind("！"))
        if last_end >= max(30, int(len(t) * 0.55)):
            t = t[: last_end + 1]
        else:
            t = t.rstrip("，,、：:；;\"'") + "。"
    return t[:750]


def _extract_obj_fields(obj: Dict[str, Any]) -> Tuple[str, Any, Optional[str]]:
    text = str(obj.get("t") or obj.get("text") or obj.get("advice") or obj.get("answer") or "").strip()
    refs = obj.get("r") if "r" in obj else (obj.get("refs") if "refs" in obj else obj.get("evidence_refs", []))
    topic = obj.get("topic")
    return text, refs, str(topic) if topic else None


def repair_and_parse_formal_json_v1_15(
    raw_text: str,
    valid_doc_ids: Optional[Sequence[str]] = None,
    default_topic: str = "pathway",
) -> Dict[str, Any]:
    """
    Two-Stage Formal JSON Parser + Deterministic Repair Engine (v1.15):
      - Stage 1 (`strict_json`): raw text (or clean fenced JSON) directly parses via `json.loads`
        as either the v1.15 single object `{"t"/"text": str, "r"/"refs": list}` OR legacy array `[...]`.
      - Stage 2 (`repaired_json`): deterministic repair for truncated strings/braces, smart quotes,
        trailing commas, embedded JSON objects inside prose, or prose-to-JSON wrapping (`prose_repaired_json`).
      - Always returns a canonical valid JSON string (`canonical_json`), extracted `text`, whitelisted `refs`,
        and transparent `strict_json_ok` / `repaired_json_ok` / `parse_mode` flags!
    """
    raw = (raw_text or "").strip()
    if not raw:
        return {
            "strict_json_ok": False,
            "repaired_json_ok": False,
            "mvp_accepted": False,
            "parse_mode": "empty",
            "text": "",
            "refs": [],
            "topic": default_topic,
            "canonical_json": "",
        }

    # Strip optional markdown code fences
    fence_stripped = re.sub(r"^```(?:json)?\s*|\s*```$", "", raw, flags=re.I).strip()
    had_fence = fence_stripped != raw

    # --- Stage 1: Strict JSON Parse ---
    try:
        parsed = json.loads(fence_stripped)
        if isinstance(parsed, dict):
            txt, raw_refs, top = _extract_obj_fields(parsed)
            if txt and not URL_RE.search(txt):
                refs = _sanitize_refs(raw_refs, txt, valid_doc_ids)
                # Ensure text carries at least one inline ref if refs were listed separately
                canon_obj = {"t": txt[:750], "r": refs}
                return {
                    "strict_json_ok": not had_fence,
                    "repaired_json_ok": True,
                    "mvp_accepted": True,
                    "parse_mode": "strict_json" if not had_fence else "repaired_json_fence",
                    "text": txt[:750],
                    "refs": refs,
                    "topic": top or default_topic,
                    "canonical_json": json.dumps(canon_obj, ensure_ascii=False),
                }
        elif isinstance(parsed, list) and parsed and isinstance(parsed[0], dict):
            texts: List[str] = []
            all_refs: List[str] = []
            first_topic = default_topic
            for item in parsed[:4]:
                if not isinstance(item, dict):
                    continue
                txt, raw_refs, top = _extract_obj_fields(item)
                if txt and not URL_RE.search(txt):
                    texts.append(txt[:750])
                    if top:
                        first_topic = top
                    for r in _sanitize_refs(raw_refs, txt, valid_doc_ids):
                        if r not in all_refs:
                            all_refs.append(r)
            if texts:
                joined = "\n".join(texts)[:750]
                canon_obj = {"t": joined, "r": all_refs}
                return {
                    "strict_json_ok": not had_fence,
                    "repaired_json_ok": True,
                    "mvp_accepted": True,
                    "parse_mode": "strict_json_legacy_array" if not had_fence else "repaired_json_fence",
                    "text": joined,
                    "refs": all_refs,
                    "topic": first_topic,
                    "canonical_json": json.dumps(canon_obj, ensure_ascii=False),
                }
    except Exception:
        pass

    # --- Stage 2: Deterministic JSON Repair ---
    cand = fence_stripped
    # 2a. Extract first `{...}` block if surrounded by commentary
    brace_start = cand.find("{")
    if brace_start >= 0:
        sub = cand[brace_start:]
        # Normalize common LLM JSON syntax glitches: trailing commas before `}` or `]`
        sub_norm = re.sub(r",\s*([}\]])", r"\1", sub)
        # Try closing unclosed brackets/quotes deterministically
        for suffix in ("", "}", '"}', '"]}', '","r":[]}', ']}'):
            try:
                obj = json.loads(sub_norm + suffix)
                if isinstance(obj, dict):
                    txt, raw_refs, top = _extract_obj_fields(obj)
                    txt_clean = _clean_truncated_text(txt)
                    if txt_clean and not URL_RE.search(txt_clean):
                        refs = _sanitize_refs(raw_refs, txt_clean, valid_doc_ids)
                        return {
                            "strict_json_ok": False,
                            "repaired_json_ok": True,
                            "mvp_accepted": True,
                            "parse_mode": "repaired_json_closing",
                            "text": txt_clean,
                            "refs": refs,
                            "topic": top or default_topic,
                            "canonical_json": json.dumps({"t": txt_clean, "r": refs}, ensure_ascii=False),
                        }
            except Exception:
                continue

        # 2b. Deterministic key-value regex extraction from truncated JSON object
        m_txt = re.search(
            r'"(?:t|text|advice|answer)"\s*:\s*"((?:[^"\\]|\\.)*)(?:"|$)',
            sub,
            re.S,
        )
        if m_txt:
            raw_val = m_txt.group(1)
            try:
                decoded = json.loads(f'"{raw_val}"')
            except Exception:
                decoded = raw_val.replace('\\"', '"').replace("\\n", "\n")
            txt_clean = _clean_truncated_text(decoded)
            if txt_clean and not URL_RE.search(txt_clean):
                # Extract refs list if present
                m_refs = re.search(r'"(?:r|refs|evidence_refs)"\s*:\s*\[([^\]]*)', sub, re.S)
                raw_refs_list: List[str] = []
                if m_refs:
                    raw_refs_list = re.findall(r'"([^"]+)"', m_refs.group(1))
                refs = _sanitize_refs(raw_refs_list, txt_clean, valid_doc_ids)
                return {
                    "strict_json_ok": False,
                    "repaired_json_ok": True,
                    "mvp_accepted": True,
                    "parse_mode": "repaired_json_regex",
                    "text": txt_clean,
                    "refs": refs,
                    "topic": default_topic,
                    "canonical_json": json.dumps({"t": txt_clean, "r": refs}, ensure_ascii=False),
                }

    # 2c. Deterministic prose-to-JSON fallback wrapper (rejects URLs & empty junk)
    prose_clean = _clean_truncated_text(fence_stripped)
    if len(prose_clean) >= 8 and not URL_RE.search(prose_clean):
        refs = _sanitize_refs([], prose_clean, valid_doc_ids)
        return {
            "strict_json_ok": False,
            "repaired_json_ok": True,
            "mvp_accepted": True,
            "parse_mode": "prose_wrapped_json",
            "text": prose_clean,
            "refs": refs,
            "topic": default_topic,
            "canonical_json": json.dumps({"t": prose_clean, "r": refs}, ensure_ascii=False),
        }

    return {
        "strict_json_ok": False,
        "repaired_json_ok": False,
        "mvp_accepted": False,
        "parse_mode": "unrecoverable",
        "text": "",
        "refs": [],
        "topic": default_topic,
        "canonical_json": "",
    }


# ---------------------------------------------------------------------------
# 4. P1 Enhanced Attribution & Temporal Proposition Extractor (v1.15)
#    Explicitly handles third-party advice ("别人建议我读博", "家长让我考研")
#    and past-experience + changed-goal scenarios!
# ---------------------------------------------------------------------------

THIRD_PARTY_ADVICE_RE = re.compile(
    r"(?:别人|他人|室友|同学|朋友|学长|学姐|师兄|师姐|父母|家长|家里|老师|辅导员|亲戚)"
    r"(?:都|一直|老是|总)?(?:建议|劝|让|希望|叫|鼓励|推荐)我"
)

PAST_EXPERIENCE_CHANGED_GOAL_RE = re.compile(
    r"(?:大一|大二|之前|以前|原先|曾经|早先|上学期).{0,20}(?:做过|打过|参加过|参与过|想过|打算过|考虑过)"
)


def extract_query_propositions_v1_15(query: str) -> List[Dict[str, Any]]:
    """
    Enhanced v1.15 proposition extractor:
      - Handles third-party advice directed at self (`别人建议我读博`, `家长让我考研`) as `subject="other"`
        so external suggestions never override the student's own active goal!
      - Marks past-grade experience clauses (`我大二做过...`) cleanly as `tense="past"` when a current
        contrasting goal/state clause (`现在/目前/大四/最新...`) exists in the same query.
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
        if JOINT_SUBJECT_RE.search(clean):
            subject = "joint"
        elif THIRD_PARTY_ADVICE_RE.search(clean):
            subject = "other"
        elif OTHER_SUBJECT_RE.search(clean) and not SELF_EXPLICIT_RE.search(clean):
            subject = "other"
        else:
            subject = "self"

        # 2. Temporal state: past vs current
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

        # 3. Certainty / polarity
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
                "certainty": certainty,
            }
        )
    return props


def resolve_self_current_context_v1_15(query: str) -> Dict[str, Any]:
    props = extract_query_propositions_v1_15(query)
    self_current = [p for p in props if p["subject"] in ("self", "joint") and p["tense"] == "current"]
    self_past = [p for p in props if p["subject"] in ("self", "joint") and p["tense"] == "past"]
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
        "other_clauses": others,
        "self_current_text": self_current_text,
        "intent_info": intent_self,
    }


def evaluate_full_rule_set_v1_15(
    query: str,
    personas: List[Dict[str, Any]],
    reference_year: int = 2026,
) -> Dict[str, Any]:
    """Evaluates all 21 active production rules using the enhanced v1.15 proposition extractor."""
    resolved = resolve_self_current_context_v1_15(query)
    per_rule: Dict[str, Dict[str, Any]] = {}
    matched_ids: List[str] = []
    for p in personas:
        if p.get("decision_tier") != "production":
            continue
        for r in p.get("STRATEGY", []):
            ev = evaluate_rule_structured_trigger_v1_14(
                query, r, p["topic"], resolved_ctx=resolved, reference_year=reference_year
            )
            per_rule[r["rule_id"]] = ev
            if ev["status"] == "MATCHED":
                matched_ids.append(r["rule_id"])
    return {
        "propositions": resolved["propositions"],
        "self_current_text": resolved["self_current_text"],
        "matched_rule_ids": sorted(matched_ids),
        "per_rule": per_rule,
    }


def select_v1_15_rules_with_annual_policy(
    query: str,
    persona: Dict[str, Any],
    predicted_topic: str,
    query_type: str = "strategy",
    max_rules: int = 2,
    reference_year: int = 2026,
    annual_refresh_table: Optional[Dict[str, Dict[str, Any]]] = None,
    enforce_annual_gate: bool = True,
) -> Dict[str, Any]:
    """
    v1.15 Production Rule Selector:
      1. Runs v1.15 enhanced subject-attribution + temporal-state proposition gating.
      2. Emits `selected_cond_action_reason_capsules` (`条件｜动作｜理由` 3-part format).
      3. Enforces P2 Annual Refresh Table Policy:
         Any matched rule with `annual_verification_required=True` whose refresh-table entry is NOT
         verified (`injectable_for_strong_rule=False` or `verification_status != "VERIFIED"`) is
         DEMOTED out of strong rule injection into `retrieval_reference_rules` (`RETRIEVAL_REFERENCE_ONLY_UNVERIFIED_ANNUAL`).
    """
    resolved = resolve_self_current_context_v1_15(query)
    # Run v1.14 gating logic using our v1.15-resolved self_current_text
    base = select_v1_14_structured_rules_or_clarify(
        resolved["self_current_text"] or query,
        persona,
        predicted_topic,
        query_type=query_type,
        max_rules=max_rules,
        reference_year=reference_year,
    )
    # Ensure full proposition trace from raw query is preserved
    base["propositions"] = resolved["propositions"]
    base["self_current_text"] = resolved["self_current_text"]
    base["gate_version"] = "v1.15_formal_json_and_annual_gate"

    refresh_map = annual_refresh_table if annual_refresh_table is not None else load_annual_refresh_table()
    strat_by_id = {str(r["rule_id"]): r for r in persona.get("STRATEGY", [])}

    strong_ids: List[str] = []
    strong_rules: List[str] = []
    strong_action_caps: List[str] = []
    strong_ar_caps: List[str] = []
    strong_car_caps: List[str] = []
    ref_ids: List[str] = []
    ref_notes: List[str] = []

    for idx, rid in enumerate(base.get("selected_rule_ids", [])):
        rule_obj = strat_by_id.get(rid, {})
        is_annual = bool(rule_obj.get("annual_verification_required", False)) or rid in refresh_map
        entry = refresh_map.get(rid)
        annual_ok = True
        if enforce_annual_gate and is_annual:
            annual_ok = bool(
                entry
                and entry.get("injectable_for_strong_rule") is True
                and entry.get("verification_status") == "VERIFIED"
                and entry.get("last_verified_date")
            )

        if annual_ok:
            strong_ids.append(rid)
            if idx < len(base.get("selected_rules", [])):
                strong_rules.append(base["selected_rules"][idx])
            if idx < len(base.get("selected_action_capsules", [])):
                strong_action_caps.append(base["selected_action_capsules"][idx])
            if idx < len(base.get("selected_action_reason_capsules", [])):
                strong_ar_caps.append(base["selected_action_reason_capsules"][idx])
            car = COND_ACTION_REASON_CAPSULES_V1_15.get(
                rid, ACTION_PLUS_REASON_CAPSULES_V1_13.get(rid, "")
            )
            if car:
                strong_car_caps.append(car)
        else:
            ref_ids.append(rid)
            evergreen = (
                (entry or {}).get("evergreen_decision_steps")
                or rule_obj.get("evergreen_decision_steps")
                or ACTION_PLUS_REASON_CAPSULES_V1_13.get(rid, "")
            )
            fields = (entry or {}).get("expiring_fields") or rule_obj.get("annual_official_check_fields") or []
            note = f"[年度待核参考 {rid}] {evergreen}"
            if fields:
                note += f"（须先核当年官网：{'、'.join(fields[:2])}）"
            ref_notes.append(note)

    out = dict(base)
    out["selected_rule_ids"] = strong_ids
    out["selected_rules"] = strong_rules
    out["selected_action_capsules"] = strong_action_caps
    out["selected_action_reason_capsules"] = strong_ar_caps
    out["selected_cond_action_reason_capsules"] = strong_car_caps
    out["retrieval_reference_rule_ids"] = ref_ids
    out["retrieval_reference_notes"] = ref_notes
    out["annual_gate_enforced"] = enforce_annual_gate

    if not strong_ids and ref_ids:
        out["injection_mode"] = "RETRIEVAL_REFERENCE_ONLY_UNVERIFIED_ANNUAL"
    elif strong_ids and ref_ids:
        out["injection_mode"] = "MIXED_STRONG_AND_ANNUAL_REFERENCE"

    return out


__all__ = [
    "COND_ACTION_REASON_CAPSULES_V1_15",
    "ANNUAL_OFFICIAL_URL_HINTS",
    "FORMAL_JSON_SYSTEM_BASE_V1_15",
    "build_default_annual_refresh_table",
    "load_annual_refresh_table",
    "build_v1_15_formal_prompt_and_payload",
    "repair_and_parse_formal_json_v1_15",
    "extract_query_propositions_v1_15",
    "resolve_self_current_context_v1_15",
    "evaluate_full_rule_set_v1_15",
    "select_v1_15_rules_with_annual_policy",
]
