"""Silent Background Follow-Up Suggestion Bot (`FollowUpSuggestionBot`).

Runs invisibly after the roundtable mentors finish speaking in each turn:
  - Summarizes the full turn context (student question, confirmed profile,
    AdminSecretary minutes, open questions, live web-searched schools, and
    mentor replies).
  - Produces 3-4 crisp, natural, click-to-ask follow-up directions (similar to
    modern mobile AI follow-up prompt pills).
  - Strictly invisible to end-users as an agent/bot (no bot bubble, no bot
    identity in Client Mode); its internal context summary is exposed only in
    Admin Mode telemetry/CoT.
"""
from __future__ import annotations

import json
import re
from typing import Any

from ..substrate.world_model import SharedWorldModel
from .protocols import ReplySegment
from .query_decomposer import extract_clean_school_names


def _clean_dedupe(items: list[str], *, asked: set[str], limit: int = 4) -> list[str]:
    out: list[str] = []
    seen: set[str] = set()
    for raw in items:
        s = re.sub(r"\s+", " ", (raw or "").strip())
        if not s or len(s) < 8:
            continue
        if len(s) > 54:
            # Truncate cleanly BEFORE deduplicating against `asked`, preferring clause boundary over mid-word cut
            cut = s[:53]
            for sep in ("，", ",", "、", "；", ";", " "):
                pos = cut.rfind(sep)
                if pos >= 26:
                    cut = cut[:pos]
                    break
            s = cut.rstrip("，,、；;：:？?") + "？"
        elif s[-1] not in "？?":
            s = s.rstrip("。.,，；;：:") + "？"
        norm = re.sub(r"[\s，,。？！?!]+", "", s)
        if norm in seen or any(norm == a or (len(a) > 8 and (norm in a or a in norm)) for a in asked):
            continue
        seen.add(norm)
        out.append(s)
        if len(out) >= limit:
            break
    return out


class FollowUpSuggestionBot:
    """Silent context-summarizing bot that proposes next-step follow-up directions after each turn."""

    def generate(
        self,
        *,
        raw_message: str,
        world: SharedWorldModel,
        segments: list[ReplySegment],
        open_questions: list[str] | None = None,
        web_search: dict[str, Any] | None = None,
        negated_intents: list[str] | None = None,
        query_decomposition: dict[str, Any] | None = None,
        context_memory: dict[str, Any] | None = None,
        max_suggestions: int = 4,
        llm_provider: Any = None,
    ) -> dict[str, Any]:
        profile = world.profile
        negated = set(negated_intents or [])
        ws = web_search or {}
        decomp = query_decomposition or {}
        ctx = context_memory or world.context_ledger or {}

        excluded_schools: list[str] = list(
            dict.fromkeys([
                *(decomp.get("negated_schools") or []),
                *(ctx.get("excluded_schools") or []),
                *(ws.get("excluded_schools") or []),
                *(world.excluded_schools or []),
            ])
        )
        excluded_groups: list[str] = [str(g) for g in (ctx.get("excluded_tier_groups") or []) if g]
        excluded_set = set(excluded_schools)
        excluded_group_set = set(excluded_groups)
        excluded_group_lower = {g.lower() for g in excluded_groups}
        bg_school = str(ctx.get("background_school") or "").strip()
        explicit_bg_target = bool(
            bg_school
            and (
                bg_school in (ctx.get("target_schools") or [])
                or bg_school in (world.active_target_schools or [])
                or re.search(rf"(?:留本校|考本校|保本校|本校保研|本校考研|报考{re.escape(bg_school)})", raw_message)
            )
        )

        # ONLY active target schools (strictly disjoint from excluded_schools AND un-confirmed background_school!
        # Do NOT promote incidental ws.novel_schools/detected_schools when the student has no active target school.)
        active_schools = [
            s
            for s in (
                decomp.get("active_target_schools")
                or ctx.get("target_schools")
                or world.active_target_schools
                or []
            )
            if s
            and s not in {"985", "211", "双一流", "C9", "华五", "清北"}
            and s not in excluded_set
            and not (bg_school and s == bg_school and not explicit_bg_target)
        ]
        school = active_schools[0] if active_schools else ""
        target_groups = [str(g) for g in (ctx.get("target_tier_groups") or []) if g and str(g) not in excluded_group_set]
        target_group = target_groups[0] if target_groups else ""
        college = (decomp.get("target_colleges") or [""])[0] or str(ctx.get("college") or "")
        degree = (decomp.get("degree_types") or ctx.get("degree_types") or [""])[0]
        advisor = (decomp.get("target_advisors") or ctx.get("target_advisors") or ws.get("target_advisors") or [""])[0]
        research_topics = list(decomp.get("research_topics") or ctx.get("research_topics") or ws.get("research_topics") or [])
        research = research_topics[0] if research_topics else ""
        bg_major = str(ctx.get("major") or "").strip()
        target_major = str(ctx.get("target_major") or "").strip()
        major = (
            target_major
            or bg_major
            or (decomp.get("majors") or [""])[0]
            or (profile.major or "").strip()
            or (
                m.group(1) if (m := re.search(r"(计算机|软件工程|人工智能|电子信息|机械|金融|法硕|临床医学)", raw_message)) else ""
            )
        )
        tier = bg_school or str(ctx.get("school_tier") or "").strip() or (profile.school_tier or "").strip()
        grade_detail = str(ctx.get("grade_detail") or ctx.get("grade") or profile.grade or "").strip()
        is_early_undergrad = any(g in grade_detail for g in ("大一", "大二"))
        time_hint = (profile.time_constraint or "").strip()
        mentor_blob = " ".join(s.text for s in segments)
        combined = f"{raw_message} {mentor_blob}"

        asked_norm = {
            re.sub(r"[\s，,。？！?!]+", "", raw_message),
            *(re.sub(r"[\s，,。？！?!]+", "", str(h.get("user") or "")) for h in (world.history_summaries or [])),
        }

        candidates: list[str] = []
        angles: list[str] = []

        # 0a) Target group (e.g. 清北 / 华五 / C9) specific follow-ups grounded in real college calendar!
        target_paths = list(ctx.get("target_paths") or (profile.target_paths if profile else []) or [])
        is_employment_only = "就业" in target_paths and "保研" not in target_paths and "考研" not in target_paths
        is_baoyan_only = (
            not is_employment_only
            and (
                ("保研" in target_paths and "考研" not in target_paths and "放弃保研" not in negated)
                or ("放弃考研" in negated and "放弃保研" not in negated and "保研" in target_paths)
            )
        )
        if target_group and not school:
            is_cs_major = bool(
                re.search(r"计算机|软件|人工智能|网安|数据科学|408|机试", f"{major} {bg_major} {raw_message}")
            )
            if is_baoyan_only:
                candidates.append(f"以我{bg_school or tier}{bg_major or major}{grade_detail}的背景，申{target_group}{major or ''}夏令营和预推免哪些院系入营概率更稳？")
                if is_early_undergrad:
                    candidates.append(f"针对我{grade_detail}期末前和寒假窗口，拉高绩点排名与补齐{target_group}保研科研/竞赛背景怎么分工？")
                    candidates.append(f"冲{target_group}{major or ''}推免面试和导师考核门槛高，{grade_detail}现在最值得先补哪两项硬指标？")
                else:
                    candidates.append(f"申{target_group}{major or ''}夏令营如何搭“冲刺/稳妥/保底”三档投递梯度？")
            else:
                candidates.append(f"以我{bg_school or tier}{bg_major or major}{grade_detail}的背景，冲{target_group}{major or ''}哪些具体院系统考名额相对稳妥？")
                if is_early_undergrad:
                    if is_cs_major:
                        candidates.append(f"针对我{grade_detail}期末前和寒假窗口，拉高绩点与打好{target_group}{major or ''}408底座怎么分工？")
                        candidates.append(f"冲{target_group}{major or ''}复试机试和科研门槛极高，{grade_detail}现在最值得先补哪两项硬指标？")
                    else:
                        candidates.append(f"针对我{grade_detail}期末前和寒假窗口，拉高绩点与打好{target_group}{major or ''}核心专业课底座怎么分工？")
                        candidates.append(f"冲{target_group}{major or ''}复试专业面试和科研门槛高，{grade_detail}现在最值得先补哪两项硬指标？")
                else:
                    candidates.append(f"冲{target_group}{major or ''}如何搭“冲刺/稳妥/保底”三档梯度，避免单押一校踏空？")
            angles.extend(["target_group_ladder", "academic_calendar_split"])

        # 0) Advisor + Research-Fit specific follow-ups (highest relevance for compound advisor queries!)
        if advisor:
            if research:
                candidates.append(f"给{school}{advisor}导师发套磁信，怎么把我的 {research} 研究经历写得更有说服力？")
                angles.append("advisor_research_outreach")
            else:
                candidates.append(f"联系{school}{advisor}导师前，需要重点研读哪类近 3 年论文和课题信息？")
                angles.append("advisor_paper_review")
        if research and school:
            candidates.append(f"冲{school}{college}{degree}，我目前的 {research} 工作在复试面试中容易被追问哪些问题？")
            angles.append("research_defense_prep")

        # 1) School-specific deep follow-ups when a concrete ACTIVE university was discussed/searched
        if school:
            if len(active_schools) >= 2:
                candidates.append(f"{school}和{active_schools[1]}在考试科目、报录竞争和就业认可度上怎么权衡？")
                angles.append("school_comparison")
            else:
                candidates.append(f"以我目前背景，冲{school}{college}{degree}和稳妥保底院校怎么搭三档梯度？")
                angles.append("school_tier_ladder")
            if re.search(r"408|科目|专业课|初试|学硕|专硕", combined):
                candidates.append(f"准备{school}{college or major}{degree}专业课，每周时间怎么分给数学和专业课？")
                angles.append("study_schedule")
            if re.search(r"复试|项目|科研|面试", combined):
                candidates.append(f"{school}{college}复试更看重哪些项目或科研经历，我现在怎么补短板？")
                angles.append("retest_preparation")

        # 2) Trade-off / dual-track (考研 vs 秋招就业) follow-ups — only when user actually discussed 秋招/就业!
        if re.search(r"考研|211|985", combined) and re.search(r"秋招|就业|找工作", raw_message):
            candidates.append("如果按 7:3 兼顾考研和秋招，具体一周的学习和投递计划怎么排？")
            candidates.append("到了 8 月底做止损评估时，有哪些量化指标决定保就业还是继续冲考研？")
            candidates.append("我想先做一个能同时用于秋招简历和考研复试的项目，选什么方向最稳妥？")
            angles.extend(["dual_track_schedule", "stoploss_criteria", "dual_use_project"])

        # 3) Baoyan / Summer camp follow-ups
        if re.search(r"保研|推免|夏令营", combined):
            candidates.append("保研边缘怎么同步准备夏令营套磁和考研保底，避免两边踏空？")
            candidates.append("给目标导师发套磁信和整理简历，最核心要突出哪三项亮点？")
            angles.extend(["baoyan_backup", "mentor_outreach"])

        # 4) Cross-major follow-ups
        if re.search(r"跨考|转专业", combined):
            candidates.append("跨考前先用 4 周试学哪些核心课，能最快判断自己适不适合？")
            angles.append("cross_major_trial")

        # 5) Missing profile slot follow-ups (natural, helpful)
        missing = profile.missing_required_slots()
        if "academic_record" in missing and "均分" not in raw_message and "绩点" not in raw_message:
            candidates.append("如果我补充一下均分和排名，能不能帮我进一步细化院校梯度？")
            angles.append("profile_academic_record")
        elif not time_hint:
            if is_early_undergrad:
                candidates.append(f"按我{grade_detail}本学期期末前与寒假窗口，绩点提分和科研/算法底座该怎么排优先级？")
                angles.append("academic_calendar_plan")
            else:
                candidates.append("按我每周大概 12 小时可用时间，接下来 6 周先完成哪三项可量化复习任务？")
                angles.append("six_week_action_plan")

        # 6) Open questions from AdminSecretary minutes
        for oq in (open_questions or [])[:2]:
            clean_oq = re.sub(r"^待核实[:：]?", "", str(oq or "")).strip()
            if 8 <= len(clean_oq) <= 36:
                candidates.append(f"关于「{clean_oq}」，我具体应该怎么核对和判断？")
                angles.append("secretary_open_question")

        # 7) General high-value fallback angles (strictly respecting negated_intents & real academic calendar)
        if not school:
            if is_early_undergrad:
                candidates.append(f"结合我{tier or '目前'}{bg_major or major or ''}情况，本学期期末前和寒假分别该抓哪两件核心事？")
            else:
                candidates.append(f"结合我{tier or '目前'}{major or ''}的情况，帮我拆一份接下来 6 周复习与模考检验节点？")
        if "不打算读博" not in negated and "直博" not in combined and len(candidates) < 4:
            candidates.append("专硕和学硕在就业认可度、实习时间和备考难度上怎么选更划算？")
        candidates.append("如果把目标定在稳妥上岸，现阶段最容易踩的 3 个坑是什么？")

        llm_powered = False
        llm_context_summary = ""
        llm_suggestions: list[str] = []
        if llm_provider is not None and hasattr(llm_provider, "generate"):
            try:
                excl_items = list(dict.fromkeys([*excluded_schools, *excluded_groups]))
                neg_items = list(negated)
                sys_prompt = (
                    "你是升学规划对话的幕后总结与追问推荐 Bot。根据本轮学生提问和多位导师回复，"
                    "输出一句简洁上下文总结，并生成 3~4 条自然、具体、学生可以直接点击继续追问的问题（每条 12~42 字，以问号结尾）。"
                    + (f"严禁提及已排除院校/群体：{'、'.join(excl_items[:6])}。" if excl_items else "")
                    + (f"严禁违反学生约束：{'、'.join(neg_items[:4])}。" if neg_items else "")
                    + "只输出 JSON：{\"context_summary\":\"...\",\"suggestions\":[\"问题1？\",\"问题2？\",\"问题3？\"]}"
                )
                user_prompt = (
                    f"学生问题：{raw_message[:220]}\n"
                    f"导师本轮要点：{mentor_blob[:420]}\n"
                    f"待核实问题：{'；'.join(str(x) for x in (open_questions or [])[:3]) or '无'}"
                )
                resp = llm_provider.generate(
                    [{"role": "system", "content": sys_prompt}, {"role": "user", "content": user_prompt}],
                    max_new_tokens=260,
                    temperature=0.4,
                    timeout_s=8.0,
                )
                raw_out = re.sub(r"^\x60{3}(?:json)?\s*|\s*\x60{3}$", "", (resp.text or "").strip(), flags=re.I).strip()
                m = re.search(r"\{.*\}", raw_out, re.S)
                if m:
                    parsed = json.loads(m.group(0))
                    if isinstance(parsed, dict):
                        llm_context_summary = str(parsed.get("context_summary") or "").strip()[:180]
                        raw_sugs = parsed.get("suggestions")
                        if isinstance(raw_sugs, list):
                            llm_suggestions = [str(x).strip() for x in raw_sugs if str(x).strip()]
                        if llm_suggestions or llm_context_summary:
                            llm_powered = True
            except Exception:
                llm_powered = False

        all_candidates = [*llm_suggestions, *candidates]

        # Strictly filter out any suggestion violating negated_intents or mentioning excluded/abandoned schools/groups
        if "不打算读博" in negated:
            all_candidates = [c for c in all_candidates if not re.search(r"读博|直博|申博|考博|博士", c)]
        if "不打算出国" in negated:
            all_candidates = [c for c in all_candidates if not re.search(r"出国|留学", c)]
        if "放弃保研" in negated:
            all_candidates = [c for c in all_candidates if not re.search(r"保研|推免|夏令营|预推免", c)]
        if "放弃考研" in negated:
            all_candidates = [c for c in all_candidates if not re.search(r"考研|统考|408|初试", c)]
        if "不直接就业" in negated:
            all_candidates = [c for c in all_candidates if not re.search(r"直接就业|秋招|先工作|找工作", c)]
        if excluded_schools:
            all_candidates = [
                c
                for c in all_candidates
                if not any(s in excluded_set for s in extract_clean_school_names(c))
                and not any(es in c for es in excluded_set)
            ]
        if excluded_group_lower:
            all_candidates = [c for c in all_candidates if not any(eg in c.lower() for eg in excluded_group_lower)]
        # Also guard LLM context_summary against leaking excluded schools or groups
        if llm_context_summary and (
            any(s in excluded_set for s in extract_clean_school_names(llm_context_summary))
            or any(es in llm_context_summary for es in excluded_set)
            or any(eg in llm_context_summary.lower() for eg in excluded_group_lower)
        ):
            llm_context_summary = ""

        suggestions = _clean_dedupe(all_candidates, asked=asked_norm, limit=max_suggestions)
        llm_sug_set = set(llm_suggestions)
        topic_focus = " · ".join(x for x in [school, advisor, research] if x) or major or raw_message[:18]
        context_summary = llm_context_summary or (
            f"上下文汇总：主题围绕「{topic_focus}」，"
            f"综合 {len(segments)} 位导师发言与 {len(ws.get('sources') or [])} 条联网参考，"
            f"静默生成 {len(suggestions)} 个高价值追问方向。"
        )
        matched_angles = [
            "llm_followup" if any(s.rstrip("？?") == ls.rstrip("？?") for ls in llm_sug_set) else (angles[idx] if idx < len(angles) else "contextual_followup")
            for idx, s in enumerate(suggestions)
        ]
        return {
            "bot": "FollowUpSuggestionBot",
            "hidden_from_client": True,
            "llm_powered": llm_powered,
            "llm_model": getattr(llm_provider, "model_id", "") if llm_powered else "",
            "context_summary": context_summary,
            "angles": matched_angles,
            "suggestions": suggestions,
        }
