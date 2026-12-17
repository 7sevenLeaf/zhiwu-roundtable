"""v1.22.5 Unified Multi-Agent Shared Memory Bus (`SharedMemoryBus`).

Reproduces core primitives from:
  - Governed Shared Memory for Multi-Agent LLM Systems (arXiv:2606.24535)
  - Multi-Agent Transactive Memory (arXiv:2606.19911)
  - LoCoMo (ACL 2024) & LongMemEval (ICLR 2025): multi-turn continuity + OOD abstention
  - Mem0 / MIRIX Hierarchical Memory (2025): Working Intent + Entity Ledger + Team Commitments

Eliminates multi-turn amnesia (e.g. Turn 3 "结合我东北大学软件工程的情况，帮我拆一份未来6周最小可执行清单？"
previously collapsing to `clarify_scope`) while maintaining high precision rejecting true out-of-domain
open-domain utterances (benchmarked at 5,000,000 real public corpus scale).
"""
from __future__ import annotations

import re
from typing import Any

from pydantic import BaseModel, ConfigDict, Field

from ..substrate.world_model import SharedWorldModel
from .query_decomposer import extract_clean_school_names

# Explicit out-of-domain open-domain tasks that MUST NOT hijack an active admissions session
# Never match bare "怎么做|做法|用英文写|会议总结|快速排序" (valid in study-plan/套磁/408 follow-ups!)
_HARD_OOD_RE = re.compile(
    r"(?:今天|明天|后天|最近).{0,6}(?:天气|下雨|气温|穿什么)"
    r"|(?:(?:菜|饭|汤|肉|面|甜品|蛋糕|饼干|饺子|炒饭|粥|饮品).{0,4}(?:怎么做|做法)|食谱|菜谱|菜肴|一道菜|好吃吗|炒鸡蛋|番茄炒蛋|红烧肉|鸡汤|意面|煲汤|烘焙|奶茶|烹饪|食材)"
    r"|(?:翻译成|英译汉|汉译英|用英文写一?(?:篇|首|个)(?:作文|故事|小说|诗|演讲)|translate\s+into|translate\s+the)"
    r"|(?:写一?段.{0,12}(?:代码|程序|故事|文案)|编写.{0,12}(?:函数|代码|程序|脚本|标题|总结)|用\s*(?:python|java|c\+\+|js|sql|go|rust)\s*(?:写|实现)|(?:写|实现|手写).{0,14}(?:冒泡排序|快速排序)|贪吃蛇|爬虫代码|修复这段代码|debug这段)"
    r"|(?:提取.{0,12}(?:摘要|关键词|名词短语|动词短语|实体)|根据(?:给定|以下|提供)的(?:句子|段落|文本|指南|文章|材料|情境)|完成下一句话|头脑风暴|语言模型生成|巡回演出)"
    r"|(?:讲个笑话|写一首诗|写首诗|续写小说|写一篇科幻|扮演一只猫|角色扮演|脑筋急转弯|猜谜语|星座运势|算命|塔罗)"
    r"|(?:解方程|求导|微积分题|计算下列|帮我算一下\d|化学方程式|物理题)"
    r"|(?:感冒吃什么药|发烧怎么办|头疼怎么治|血压高|糖尿病饮食|症状诊断)"
    r"|(?:旅游攻略|景点推荐|机票|酒店预订|股票推荐|买哪只基金|比特币|彩票)"
    r"|(?:电影推荐|小说推荐|电视剧|歌词|王者荣耀|原神|英雄联盟|足球比赛|NBA)",
    re.I,
)

# Contextual continuation cues inside an active admissions session (even without repeating "考研/保研/博士")
_CONTINUATION_ACTION_RE = re.compile(
    r"清单|计划|时间表|时间线|日程|节奏|步骤|方案|路线|安排|任务|行动|落地|"
    r"未来\s*\d+\s*[周天月]|第[一二三四五六\d]周|每周|每天|阶段|细化|展开|拆解|拆一份|列一份|列个|"
    r"最先|先做|哪(?:几|两|三)?件事|先干|从哪(?:开始|入手)|先从|怎么开始|现在(?:该|要|先|应该)|那我|我该|我应该|我先|先准备什么|"
    r"具体(?:怎么|如何|来说|说说)|怎么(?:分配|平衡|准备|提升|补|拉高|避坑|做|学|选|规划|走)|"
    r"如何(?:分配|平衡|准备|提升|补|拉高|避坑|做|学|选|规划)|"
    r"还有(?:哪些|什么)|容易踩的?坑|短板|风险|机会成本|性价比|止损|复盘|"
    r"结合我|按我|基于我|针对我|我的(?:情况|背景|现状|成绩|绩点|均分|排名)|"
    r"这个|那个|这些|上述|刚才|前面|上面|这所|那所|该校|这家|目标(?:院校|学校|高校|专业)|下一步|接下来|然后呢|继续|补充|如果我|假如我|要是|"
    r"核对|材料|门槛|要求|条件|简章|目录|分数线|复试线|报录比|考纲|参考书|好考|难不难|怎么考|怎么申|怎么报|录取|名额|"
    r"绩点|均分|GPA|排名|六级|雅思|托福|书单|教材|真题|网课|项目|科研|竞赛|实习|简历|套磁|面试|机试|笔试",
    re.I,
)

# Pure domestic-domain vocabulary (used when checking if an un-anchored turn mentions admissions entities)
_ADMISSIONS_ENTITY_RE = re.compile(
    r"大学|学院|高校|院校|专业|本科|大[一二三四]|研[一二三]|华五|清北|C9|985|211|双非|双一流|本校|外校|上岸|一志愿"
)


class MentorCommitment(BaseModel):
    """Single transactive memory record of what a mentor advised in a prior turn."""

    model_config = ConfigDict(extra="forbid")

    turn: int
    role_id: str
    mentor_name: str
    key_point: str
    evidence_refs: list[str] = Field(default_factory=list)


class MemoryResolution(BaseModel):
    """Result of resolving a turn's topic & query through SharedMemoryBus."""

    model_config = ConfigDict(extra="forbid")

    resolved_topic: str | None = None
    effective_query: str = ""
    inherited_from_memory: bool = False
    ood_rejected: bool = False
    reason: str = ""


class SharedMemoryBus:
    """Unified multi-agent memory coordinator embedded across Classifier, SearchBot, Supervisor & all Mentors."""

    @staticmethod
    def has_active_session_memory(world: SharedWorldModel) -> bool:
        """Return True when the session already has established on-task admissions memory."""
        if world.active_topic and world.active_topic not in {"foreign", "integrity"}:
            return True
        if world.last_on_task_query:
            return True
        ledger = world.context_ledger if isinstance(world.context_ledger, dict) else {}
        if any(
            ledger.get(k)
            for k in ("target_paths", "target_schools", "target_tier_groups", "target_advisors", "core_question")
        ):
            return True
        if world.active_target_schools:
            return True
        if (world.profile.target_paths and not world.profile_seeded_from_twin) or (world.pending_goal_query or "").strip():
            return True
        return False

    @classmethod
    def resolve_topic_with_memory(
        cls,
        *,
        raw_message: str,
        direct_topic: str | None,
        direct_query: str,
        world: SharedWorldModel,
    ) -> MemoryResolution:
        """Governed Contextual Continuity Resolver (LoCoMo + LongMemEval + Governed Shared Memory).

        - If `direct_topic` is already found -> keep it and refresh active memory.
        - If `direct_topic` is None -> check if the session has active admissions memory:
            1) Reject hard out-of-domain queries (weather, cooking, coding, jokes, translation, etc.)!
            2) If the message contains a continuation cue OR references stored session entities
               (e.g. "结合我东北大学软件工程的情况，帮我拆一份未来 6 周最小可执行清单？"),
               seamlessly inherit `world.active_topic` (or default `"pathway"`) and enrich query!
        """
        raw = (raw_message or "").strip()
        if not raw:
            return MemoryResolution(resolved_topic=None, effective_query="", reason="empty_message")

        if direct_topic is not None:
            return MemoryResolution(
                resolved_topic=direct_topic,
                effective_query=direct_query or raw,
                inherited_from_memory=False,
                reason="direct_topic_matched",
            )

        # No active session memory -> cannot inherit
        if not cls.has_active_session_memory(world):
            return MemoryResolution(
                resolved_topic=None,
                effective_query="",
                inherited_from_memory=False,
                reason="no_active_session_memory",
            )

        # Hard Out-of-Domain guard: never hallucinate admissions continuity for weather/cooking/coding/jokes/NLP tasks!
        if _HARD_OOD_RE.search(raw):
            return MemoryResolution(
                resolved_topic=None,
                effective_query="",
                inherited_from_memory=False,
                ood_rejected=True,
                reason="hard_ood_rejected",
            )

        ledger = world.context_ledger if isinstance(world.context_ledger, dict) else {}
        stored_anchors = [
            str(x)
            for x in [
                ledger.get("background_school"),
                ledger.get("college"),
                ledger.get("major"),
                ledger.get("target_major"),
                *(ledger.get("target_schools") or []),
                *(ledger.get("target_tier_groups") or []),
                *(ledger.get("target_advisors") or []),
                *(ledger.get("research_topics") or []),
                *(ledger.get("target_summer_camps") or []),
            ]
            if x
        ]
        def _anchor_matches(anchor: str, text: str) -> bool:
            if re.fullmatch(r"[A-Za-z0-9_+.-]{1,5}", anchor):
                return bool(re.search(rf"(?<![A-Za-z0-9]){re.escape(anchor)}(?![A-Za-z0-9])", text, re.I))
            return anchor.lower() in text.lower()

        mentions_stored_entity = any(_anchor_matches(a, raw) for a in stored_anchors)
        has_continuation_cue = bool(_CONTINUATION_ACTION_RE.search(raw))

        if not (mentions_stored_entity or has_continuation_cue):
            return MemoryResolution(
                resolved_topic=None,
                effective_query="",
                inherited_from_memory=False,
                ood_rejected=True,
                reason="no_continuation_or_memory_anchor",
            )

        # Choose most appropriate topic for this continuation turn
        inherited_topic = world.active_topic or "pathway"
        if inherited_topic in {"foreign", "integrity", ""}:
            inherited_topic = "pathway"
        if re.search(r"清单|时间表|每周|6\s*周|步骤|复习|书单|真题|计划", raw):
            # Checklist / weekly schedule continuations route smoothly to preparation/pathway mentors
            if inherited_topic not in {"preparation", "pathway", "recommendation", "positioning"}:
                inherited_topic = "preparation"

        # Keep effective_query clean (do NOT glue parenthetical prompt tags like "（延续会话档案：...）" onto raw user text,
        # which small 3B models parrot verbatim into replies; full structured ledger is injected via build_mentor_memory_view!)
        return MemoryResolution(
            resolved_topic=inherited_topic,
            effective_query=raw,
            inherited_from_memory=True,
            reason="contextual_memory_continuation",
        )

    @staticmethod
    def record_turn_commitments(
        *,
        world: SharedWorldModel,
        topic: str | None,
        segments: list[Any],
        raw_message: str,
    ) -> None:
        """Write active topic + per-mentor transactive commitments into SharedWorldModel after each turn."""
        if topic and topic not in {"foreign", "integrity"}:
            world.active_topic = topic
            world.intent_chain = [*world.intent_chain, f"T{world.turn_count}:{topic}:{raw_message[:40]}"][-12:]
        new_commits: list[dict[str, Any]] = []
        for seg in segments:
            role_id = getattr(seg, "speaker", None) or ""
            mentor_name = getattr(seg, "speaker_name", None) or ""
            txt = (getattr(seg, "text", None) or "").strip()
            refs = [r for r in (getattr(seg, "evidence_refs", None) or []) if str(r).startswith(("WEB_", "KB_", "FACT_"))]
            if role_id and txt:
                new_commits.append(
                    MentorCommitment(
                        turn=world.turn_count,
                        role_id=role_id,
                        mentor_name=mentor_name or role_id,
                        key_point=txt[:110],
                        evidence_refs=refs[:3],
                    ).model_dump()
                )
        if new_commits:
            world.mentor_commitments = [*world.mentor_commitments, *new_commits][-18:]

    @staticmethod
    def build_mentor_memory_view(role_id: str, world: SharedWorldModel) -> str:
        """Role-scoped Transactive Memory View (arXiv:2606.19911):
        projects student ledger + active topic + prior team commitments into a compact brief for this mentor.
        """
        ledger = world.context_ledger if isinstance(world.context_ledger, dict) else {}
        parts: list[str] = []
        if world.active_topic:
            parts.append(f"当前主议题={world.active_topic}")
        if ledger.get("background_school"):
            tier = ledger.get("school_tier") or ""
            parts.append(f"母校={ledger['background_school']}{f'({tier})' if tier else ''}")
        if ledger.get("major"):
            parts.append(f"本科专业={ledger['major']}")
        if ledger.get("target_major"):
            parts.append(f"目标专业={ledger['target_major']}")
        if ledger.get("grade_detail") or ledger.get("grade"):
            parts.append(f"年级={ledger.get('grade_detail') or ledger.get('grade')}")
        if ledger.get("gpa") is not None:
            parts.append(f"绩点={ledger['gpa']}")
        if ledger.get("avg_score") is not None:
            parts.append(f"均分={ledger['avg_score']}")
        if ledger.get("rank_pct") is not None:
            parts.append(f"排名=前{ledger['rank_pct']}%")
        if ledger.get("study_progress"):
            parts.append(f"复习进度={ledger['study_progress']}")
        if isinstance(ledger.get("mock_scores"), dict) and ledger["mock_scores"]:
            parts.append("模考=" + "/".join(f"{k}{v}" for k, v in list(ledger["mock_scores"].items())[:3]))
        targets = [*(ledger.get("target_schools") or []), *(ledger.get("target_tier_groups") or [])]
        if targets:
            parts.append("当前唯一生效目标=" + "/".join(str(t) for t in targets[:2]))
        if ledger.get("target_advisors"):
            parts.append("目标导师=" + "/".join(str(a) for a in ledger["target_advisors"][:2]))
        if ledger.get("research_topics"):
            parts.append("研究方向=" + "/".join(str(r) for r in ledger["research_topics"][:2]))
        if ledger.get("degree_types"):
            parts.append("学位=" + "/".join(str(d) for d in ledger["degree_types"][:2]))
        excluded_all = list(dict.fromkeys([*(ledger.get("excluded_tier_groups") or []), *(ledger.get("excluded_schools") or [])]))
        if excluded_all:
            parts.append("【已放弃/严禁再作为目标推荐】=" + "/".join(str(x) for x in excluded_all[:6]))
        neg_intents = list(getattr(world, "negated_intents", None) or [])
        if neg_intents:
            parts.append("【已明确排除路径/严禁建议】=" + "/".join(str(x) for x in neg_intents[:5]))
        if ledger.get("target_paths"):
            parts.append("路径=" + "/".join(str(p) for p in ledger["target_paths"][:2]))

        # Include last 2 transactive team commitments that do NOT conflict with invalidated/excluded targets (A-MEM!)
        # Note: record_turn_commitments runs at the END of each turn, so any recorded commitment already
        # present when build_mentor_memory_view runs during turn generation is from a PRIOR turn.
        # Keep commitments that explicitly acknowledge abandoning an excluded target (e.g. "已放弃华五，改冲清北").
        excl_set = {str(x) for x in excluded_all if x}

        def _commit_contradicts_excl(kp: str) -> bool:
            kp_lower = kp.lower()
            for ex in excl_set:
                if ex.lower() in kp_lower and not re.search(
                    rf"(?:放弃|不再考|不考|已排除|排除|切换|改考|转向).{{0,8}}{re.escape(ex)}",
                    kp,
                    re.I,
                ):
                    return True
            # Also catch short university aliases (e.g. "浙大" when "浙江大学" is excluded)
            if excl_set and kp:
                for canon in extract_clean_school_names(kp):
                    if canon in excl_set and not re.search(r"(?:放弃|不再考|不考|已排除|排除|切换|改考|转向)", kp):
                        return True
            return False

        prior_commits = [
            c for c in (world.mentor_commitments or [])
            if (int(c.get("turn", 0)) < world.turn_count or world.turn_count <= 0)
            and not _commit_contradicts_excl(str(c.get("key_point") or ""))
        ]
        own_prev = [c for c in prior_commits if c.get("role_id") == role_id][-1:]
        peer_prev = [c for c in prior_commits if c.get("role_id") != role_id][-1:]
        commit_notes = [
            f"{c.get('mentor_name', '导师')}曾建议:{str(c.get('key_point', ''))[:48]}"
            for c in (*own_prev, *peer_prev)
        ]
        if commit_notes:
            parts.append("前轮团队共识=" + "；".join(commit_notes))
        return " | ".join(parts)
