"""S1 原始数据整理、转写清洗、隐私匿名化与证据定位语料构造。

支持三种无损复用模式：
1. 兼容旧版单角色研招网咨询语料（``build_corpus``，保持原有测试完全兼容）；
2. 「智晤圆桌」双角色真实咨询/答疑语料（``build_student_corpus`` 与 ``build_teacher_corpus``）：
   从真实中文升学咨询记录（``consultations.jsonl`` + 分层抽样 ``training_sft_all.jsonl``）
   按学生/教师双层 Schema 提取可原位溯源的结构化属性 + 访谈原话证据，并显式保留说话风格/话术线索；
3. 通用 32 Component 开放式人物访谈语料（``build_open_32_corpus``）：
   严格对应方案第 1–2 节，把任意结构化属性 + 开放式访谈记录（如「小林」示例）映射到 31 个活跃组件。
"""
from __future__ import annotations

import json
import random
import re
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterable

from .schema import EvidenceRef, EvidenceType, InitialCode, Polarity

# ---------------------------------------------------------------------------
# 兼容原有单角色 8 组件定义（供现有测试与轻量调用）
# ---------------------------------------------------------------------------
COMPONENTS: list[str] = [
    "identity", "program", "application", "exam", "timeline", "policy", "funding", "advisor",
]

COMPONENT_LABELS: dict[str, str] = {
    "identity": "身份与学历背景",
    "program": "培养方式与学位类型",
    "application": "报名与材料",
    "exam": "考试与复试",
    "timeline": "招生信息节点",
    "policy": "资格与政策",
    "funding": "费用与奖助",
    "advisor": "导师与科研",
}


@dataclass(frozen=True)
class CodeRule:
    component: str
    canonical: str
    pattern: str
    description: str
    theme: str
    source: str = "question"  # question | evidence | answer | structured
    evidence_type: EvidenceType = EvidenceType.DIRECT
    polarity: Polarity = Polarity.SUPPORT
    time_scope: str = "present"
    target_object: str = ""


CODE_RULES: list[CodeRule] = [
    CodeRule("identity", "应届本科生", r"应届|大四|本科在读|本科应届",
             "以应届本科生身份报考，关注应届身份对应的资格与流程", "学历与身份", "evidence"),
    CodeRule("identity", "往届生", r"往届|已毕业",
             "以往届生身份报考，关注档案与工作关系处理", "学历与身份", "evidence"),
    CodeRule("identity", "在职考生", r"在职",
             "在职备考，关注时间安排与非全日制选择", "学历与身份", "evidence"),
    CodeRule("identity", "公费师范生", r"公费师范",
             "公费师范生身份，关注定向就业协议与报考限制", "特殊身份与协议", "evidence"),
    CodeRule("identity", "研究生在读", r"研一|研究生在读",
             "研究生在读，关注再次报考或转段条件", "学历与身份", "evidence"),
    CodeRule("identity", "跨专业考生", r"跨专业|跨考",
             "跨专业报考，关注前置课程与复试加试要求", "跨专业报考", "question"),

    CodeRule("program", "非全日制", r"非全日制",
             "关注非全日制学习形式，需确认定向就业与单位证明要求", "学习形式"),
    CodeRule("program", "全日制", r"(?<!非)全日制",
             "关注全日制学习形式与档案、住宿安排", "学习形式"),
    CodeRule("program", "专业学位", r"专硕|专业学位",
             "关注专业学位培养定位与报考条件", "学位类型"),
    CodeRule("program", "学术学位", r"学硕|学术学位",
             "关注学术学位培养方案与读博衔接", "学位类型"),

    CodeRule("application", "定向就业", r"定向",
             "关注定向就业选择及协议签署流程", "定向与协议"),
    CodeRule("application", "协议材料", r"协议|三方",
             "关注定向协议书、签字盖章等材料要求", "定向与协议"),
    CodeRule("application", "报名流程", r"报名|网上确认|现场确认",
             "关注网上报名与确认环节的操作顺序", "报名流程"),
    CodeRule("application", "证明材料", r"材料|证明",
             "关注报考所需证明材料及提交时间", "材料与证明"),

    CodeRule("exam", "初试科目", r"初试|统考|专业课",
             "关注初试科目设置与复习范围", "初试与科目"),
    CodeRule("exam", "复试安排", r"复试",
             "关注复试形式、比例与准备重点", "复试与调剂"),
    CodeRule("exam", "调剂政策", r"调剂",
             "关注调剂条件与时间窗口", "复试与调剂"),

    CodeRule("timeline", "招生简章与目录", r"简章|专业目录|大纲",
             "关注招生简章、专业目录与考试大纲的发布", "招生信息发布"),
    CodeRule("timeline", "时间节点", r"什么时候|何时|截止|几月",
             "关注关键时间节点，避免错过报名与确认", "时间节点"),

    CodeRule("policy", "报考条件", r"报考条件|资格|条件",
             "关注报考资格的具体认定口径", "资格与条件"),
    CodeRule("policy", "政策变动", r"政策|改革|变化",
             "关注招生政策调整带来的影响", "资格与条件"),

    CodeRule("funding", "学费与奖助", r"学费|奖助|奖学金|住宿",
             "关注学费标准与奖助学金覆盖情况", "费用与奖助"),

    CodeRule("advisor", "导师联系", r"导师",
             "关注导师选择与提前联系的方式", "导师与科研"),
    CodeRule("advisor", "科研方向", r"科研|实验室|研究方向",
             "关注科研方向与课题组匹配度", "导师与科研"),
]

THEME_OF: dict[tuple[str, str], str] = {(rule.component, rule.canonical): rule.theme for rule in CODE_RULES}
THEME_COMPONENT: dict[tuple[str, str], str] = {(rule.component, rule.theme): rule.component for rule in CODE_RULES}

_SENTENCE = re.compile(r"[^。！？!?\n]+[。！？!?]?")
_PROCEDURAL_NOISE = re.compile(
    r"(?:喂喂能听到吗|录音开始|设备调试一下|测试麦克风|麦开了吗|请稍等调试一下|【系统提示】[^\n]*)",
    re.I,
)
_PHONE_RE = re.compile(r"(?<!\d)1[3-9]\d{9}(?!\d)")
_IDCARD_RE = re.compile(r"(?<!\d)\d{17}[\dXx](?!\d)")
_EMAIL_RE = re.compile(r"[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}")


def clean_transcript_text(text: str) -> str:
    """S1 转写清洗：去除录音/设备调试等程序性噪声，保留停顿、语气词、重复等风格线索。"""
    cleaned = _PROCEDURAL_NOISE.sub("", text or "")
    cleaned = re.sub(r"[ \t]{2,}", " ", cleaned)
    return cleaned.strip()


def anonymize_privacy(text: str) -> str:
    """S1 隐私匿名化：脱敏手机号、身份证号、电子邮箱。"""
    masked = _PHONE_RE.sub("[手机号已脱敏]", text or "")
    masked = _IDCARD_RE.sub("[证件号已脱敏]", masked)
    masked = _EMAIL_RE.sub("[邮箱已脱敏]", masked)
    return masked


def chunk_interview(
    turns: list[dict[str, Any]],
    interview_id: str,
    max_turns_per_chunk: int = 4,
) -> list[dict[str, Any]]:
    """S1 语义分块：保持完整问答对不拆散，记录 Chunk ID、起止轮次与发言人归属。"""
    chunks: list[dict[str, Any]] = []
    buf: list[dict[str, Any]] = []
    for idx, turn in enumerate(turns):
        cleaned = anonymize_privacy(clean_transcript_text(str(turn.get("text", ""))))
        if not cleaned:
            continue
        buf.append({
            "turn_id": int(turn.get("turn_id", idx)),
            "speaker": str(turn.get("speaker", "unknown")),
            "role": str(turn.get("role", "interviewee")),
            "text": cleaned,
        })
        # 在受访者完成回答且达到分块上限时切块，保证问题与回答在同一块内
        if len(buf) >= max_turns_per_chunk and buf[-1]["role"] != "interviewer":
            chunks.append({
                "interview_id": interview_id,
                "chunk_id": f"{interview_id}_CH{len(chunks):02d}",
                "start_turn": buf[0]["turn_id"],
                "end_turn": buf[-1]["turn_id"],
                "turns": list(buf),
            })
            buf.clear()
    if buf:
        chunks.append({
            "interview_id": interview_id,
            "chunk_id": f"{interview_id}_CH{len(chunks):02d}",
            "start_turn": buf[0]["turn_id"],
            "end_turn": buf[-1]["turn_id"],
            "turns": list(buf),
        })
    return chunks


@dataclass
class Corpus:
    persons: list[str]
    codes: list[InitialCode]
    facts: dict[str, dict[str, str]]
    source_path: str
    theme_map: dict[tuple[str, str], str] | None = None
    role: str = "generic"


def _sentence_for(text: str, match: re.Match) -> str:
    for sentence in _SENTENCE.findall(text):
        if match.group(0) in sentence:
            return sentence.strip()[:220]
    return text.strip()[:220]


def build_corpus(path: str | Path) -> Corpus:
    """读取研招网咨询记录并抽取出带引文的初始编码（兼容旧版调用）。"""
    rows = [
        json.loads(line)
        for line in Path(path).read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    persons: list[str] = []
    codes: list[InitialCode] = []
    facts: dict[str, dict[str, str]] = {}
    for row in rows:
        person_id = str(row.get("pair_id") or f"ROW_{row.get('page_row', len(persons))}")
        persons.append(person_id)
        q_clean = anonymize_privacy(clean_transcript_text(str(row.get("question") or "")))
        ev_clean = anonymize_privacy(clean_transcript_text(str(row.get("student_evidence") or "")))
        facts[person_id] = {"student_evidence": ev_clean, "question": q_clean}
        seen: set[tuple[str, str]] = set()
        sequence = 0
        for rule in CODE_RULES:
            text = q_clean if rule.source == "question" else ev_clean
            if not text:
                continue
            match = re.search(rule.pattern, text)
            if not match or (rule.component, rule.canonical) in seen:
                continue
            seen.add((rule.component, rule.canonical))
            quote = _sentence_for(text, match)
            codes.append(
                InitialCode(
                    code_id=f"IC_{person_id[-8:]}_{sequence:02d}",
                    component=rule.component,
                    person_id=person_id,
                    name=rule.canonical,
                    description=rule.description,
                    conditions=match.group(0),
                    source_type="structured" if rule.source == "evidence" else "interview",
                    polarity=rule.polarity,
                    evidence=EvidenceRef(
                        person_id=person_id,
                        quote=quote,
                        quote_id=f"Q_{person_id[-8:]}_{sequence:02d}",
                        interview_id=person_id,
                        chunk_id=f"R{row.get('page_row', '')}",
                        turn_id=0,
                        source_type="structured" if rule.source == "evidence" else "interview",
                        source_field=rule.source,
                        source_value=text[:200],
                        evidence_type=rule.evidence_type,
                    ),
                )
            )
            sequence += 1
    return Corpus(persons=persons, codes=codes, facts=facts, source_path=str(path), theme_map=dict(THEME_OF))


# ---------------------------------------------------------------------------
# 「智晤圆桌」学生侧 & 教师侧真实双源编码规则（映射自 32 组件 + 组会 M3/M4/M5）
# ---------------------------------------------------------------------------
_MAJOR_LABELS: dict[str, str] = {
    "00_跨学科与通用升学规划": "跨学科与通用专业",
    "01_计算机与电子信息": "计算机与电子信息类",
    "02_传统工科_机械土木材料能源": "传统工科（机械/土木/材料/能源）",
    "03_经管金融与商科财会": "经管金融与商科财会",
    "04_人文社科与法学教育": "人文社科与法学教育",
    "05_医学药学生命与农学": "医药生命与农学类",
    "06_基础理学_数理化地": "基础理学（数理化地）",
    "07_艺术设计与体育传媒": "艺术设计与传媒类",
}

STUDENT_RULES: list[CodeRule] = [
    # Fixed: 年龄与年级（枚举分档，严格贴合原话线索不扩写未出现事实）
    CodeRule("age_grade", "低年级本科(大一/大二)", r"大一|大二|新生|低年级",
             "低年级本科在读（大一/大二阶段），处于专业与学业基础积累期", "低年级本科"),
    CodeRule("age_grade", "高年级本科(大三/大四/应届)", r"大三|大四|应届|本科在读|本科毕业|推免|保研|夏令营",
             "高年级本科或应届报考阶段（大三/大四/应届本科），处于升学决策期", "高年级本科/应届"),
    CodeRule("age_grade", "往届/二战/在职考生", r"往届|二战|三战|在职|工作了|毕业后|非全日制",
             "往届、二战或在职备考阶段，需兼顾工作/脱产时间与学历提升", "往届/在职考生"),
    CodeRule("age_grade", "研究生在读/申博阶段", r"研一|研二|硕士在读|申博|读博|考博|直博|硕博",
             "研究生在读或申博准备阶段，关注学术深造与博士路径", "研究生/申博阶段"),

    # Fixed: 院校层次与生源背景
    CodeRule("origin_tier", "985/211/双一流本科背景", r"985|211|双一流|C9|华五|末流985|中流211",
             "985/211或双一流高校本科背景，关注平台层次与升学匹配", "985/211本科背景"),
    CodeRule("origin_tier", "双非/普通本科背景", r"双非|二本|一本|普通本科|普本|民办|独立学院",
             "双非或普通本科院校背景，关注报考条件与复试竞争机会", "双非普通本科背景"),
    CodeRule("origin_tier", "专科/专升本背景", r"专科|大专|专升本|同等学力",
             "专科或专升本起点，关注报考资格限制与加试政策", "专科与专升本背景"),

    # Fixed: 已修课程与知识基础
    CodeRule("course_foundation", "绩点与专业排名基础", r"绩点|GPA|排名|前10%|前5%|前20%|专业第一|综测",
             "已明确提及绩点、GPA或专业排名情况，关注推免与入营门槛", "绩点排名基础"),
    CodeRule("course_foundation", "科研/竞赛/项目积累", r"科研|论文|大创|竞赛|项目|实验室|发表|专利|代码",
             "具备科研、论文、竞赛或项目经历，关注成果呈现与导师匹配", "科研与项目基础"),
    CodeRule("course_foundation", "跨专业/核心科目基础", r"跨考|跨专业|转专业|零基础|没学过|先修|408|数学一|专业课",
             "涉及跨专业、先修课或专业课/408复习基础问题，关注补足路径", "跨考与先修基础"),
    CodeRule("course_foundation", "英语与复试外语基础", r"英语|六级|四级|雅思|托福|口语|外语|复试",
             "关注英语成绩、复试口语或外语能力对升学的影响", "外语与复试基础"),

    # Stable: 阶段目标
    CodeRule("stage_goal", "考研择校与上岸", r"考研|初试|择校|调剂|复试|学硕|专硕|非全日制",
             "目标为通过考研择校、初试/复试或调剂顺利录取", "考研择校与上岸"),
    CodeRule("stage_goal", "保研推免与夏令营", r"保研|推免|夏令营|预推免|九推",
             "目标为争取保研推免资格并参与夏令营或预推免申请", "保研推免与夏令营"),
    CodeRule("stage_goal", "读博深造与学术路径", r"读博|申博|考博|直博|硕博连读|学术|申请考核",
             "目标为评估并推进读博、申博、直博或申请考核等学术路径", "读博与学术深造"),
    CodeRule("stage_goal", "留学申请与中外合办", r"留学|出国|港三|新加坡|英国|美国|中外合办|香港|海外",
             "目标为评估留学出国、香港/海外高校或中外合办项目", "留学与境外深造"),
    CodeRule("stage_goal", "就业考公与读研权衡", r"就业|找工作|秋招|实习|考公|选调|薪资|体制内|进厂",
             "在读研深造与就业、实习、秋招或考公之间做权衡", "就业考公与升学权衡"),
    CodeRule("stage_goal", "转专业与方向切换", r"转专业|跨专业|跨考|换方向|不喜欢本专业",
             "希望通过转专业或跨考切换专业方向", "转专业与赛道切换"),

    # Stable: 规划取向与权衡观
    CodeRule("planning_orientation", "求稳优先与止损意识", r"求稳|稳妥|保底|风险|怕考不上|调剂|一志愿|保护一志愿",
             "决策上偏重风险控制与上岸确定性，关注保底梯度与止损节点", "求稳与风险控制",
             evidence_type=EvidenceType.INFERRED),
    CodeRule("planning_orientation", "冲刺名校与平台跃升", r"冲|名校|985|名气|平台|顶尖|清北|华五|双一流",
             "希望借助升学实现学校层次跃升，愿意承担一定竞争压力", "冲刺名校平台",
             evidence_type=EvidenceType.INFERRED),
    CodeRule("planning_orientation", "重就业回报与实用导向", r"就业|好找工作|性价比|回报|薪资|专硕|实习|考公",
             "以毕业去向和职业发展回报为核心判据，注重实用性", "就业回报实用导向",
             evidence_type=EvidenceType.INFERRED),
    CodeRule("planning_orientation", "重科研兴趣与学术积累", r"学术|科研|课题组|导师|论文|读博|研究方向",
             "看重科研训练质量、导师指导风格与长期学术潜力", "学术科研导向",
             evidence_type=EvidenceType.INFERRED),

    # Stable: 学习与实践偏好
    CodeRule("learning_preference", "偏好结构化时间表与阶段清单", r"时间|安排|规划|几个月|什么时候|进度|复习|计划",
             "习惯按时间节点和清晰清单推进备考或申请准备", "清单化阶段推进",
             evidence_type=EvidenceType.INFERRED),
    CodeRule("learning_preference", "偏好项目实战与科研动手", r"项目|实验|科研|代码|实习|竞赛|动手",
             "偏好通过具体项目、实验或实习积累可展示成果", "实战项目驱动",
             evidence_type=EvidenceType.INFERRED),
    CodeRule("learning_preference", "偏好对比数据与往年真题口径", r"分数线|报录比|目录|真题|大纲|对比|区别|政策",
             "喜欢基于公开目录、分数线与政策口径做横向对比决策", "数据口径对比偏好",
             evidence_type=EvidenceType.INFERRED),

    # Stable: 认知倾向与开放程度（大五人格映射）
    CodeRule("personality_openness", "焦虑敏感但求知迫切", r"焦虑|迷茫|纠结|压力|担心|怕|怎么办|求助|崩溃",
             "面对不确定性容易产生焦虑感（较高神经质），急需明确方向安抚", "高敏感焦虑倾向",
             evidence_type=EvidenceType.INFERRED),
    CodeRule("personality_openness", "开放权衡且愿听多元方案", r"还是|或者|对比|比较|权衡|可行吗|双线|两种",
             "对备选路径保持较高开放度，愿意综合多方意见调整规划", "高开放权衡倾向",
             evidence_type=EvidenceType.INFERRED),
    CodeRule("personality_openness", "自律严谨且重细节核实", r"具体|要求|条件|证明|协议|细则|核对|确认",
             "做事严谨细心（高尽责性），习惯提前核实资格与流程细节", "高尽责严谨倾向",
             evidence_type=EvidenceType.INFERRED),

    # Stable: 提问逻辑与表达话术（组会 M3 重点！）
    CodeRule("questioning_style", "礼貌谦逊并交代完整背景式提问", r"老师您好|请问|谢谢|您好|请教|辛苦|感激",
             "表达礼貌谦逊，常用「老师您好/请问/谢谢」开篇并先交代自身背景再发问", "礼貌详述背景型话术"),
    CodeRule("questioning_style", "焦虑追问与连环求证式表达", r"怎么办|来得及吗|有机会吗|是不是|会不会|很迷茫|纠结",
             "语气带紧迫感，习惯连续抛出「来得及吗/有机会吗/怎么办」寻求确定答复", "紧迫追问求证型话术"),
    CodeRule("questioning_style", "条理对比与条件假设式发问", r"还是|对比|区别|如果|的话|第一|第二|1\.|2\.|如何选",
             "逻辑清晰，擅长用「A还是B」「如果……是否……」的假设条件追问利弊", "条理对比假设型话术"),

    # Stable: 情绪触发与反应链（组会 M5 重点，含过往痛点敏感词）
    CodeRule("negative_triggers", "出身歧视或能力否定敏感词", r"双非|二本|专科|跨考|跨专业|零基础|绩点|挂科|二战|往届",
             "被暗示「双非没希望」「跨考/基础差肯定不行」「二战浪费时间」等出身与能力否定表述", "出身与能力否定痛点",
             evidence_type=EvidenceType.INFERRED),
    CodeRule("negative_triggers", "敷衍官话或无依据空泛画饼", r"具体|怎么办|急|迷茫|纠结|条件|要求|请问|怎么|如何|还是|选择",
             "被用空泛车轱辘话敷衍、未结合自身条件直接下武断结论", "敷衍武断回应痛点",
             evidence_type=EvidenceType.INFERRED),
    CodeRule("positive_triggers", "被认真倾听并给出可执行拆解", r"请问|规划|建议|路径|安排|方向|谢谢|如何|怎么|选择|准备|学习",
             "背景被准确记住、获得分阶段可执行清单与温和肯定", "具象可执行认可激励",
             evidence_type=EvidenceType.INFERRED),
    CodeRule("reaction_chain", "防御沉默→追问依据→质疑退出", r"焦虑|迷茫|纠结|双非|跨考|跨专业|二战|难|怕|压力",
             "停顿并反问具体依据；回答变短并显露防御情绪；若持续被否定则拒绝采纳或要求换导师", "防御质疑反应链",
             evidence_type=EvidenceType.INFERRED),
    CodeRule("reaction_chain", "谨慎确认→缩短回答→礼貌结束", r"请问|老师|条件|政策|协议|报名|专业|考研|保研|就业|读博",
             "先停顿确认规则出处；回答趋于简短克制；若反复无法回应核心诉求则礼貌结束对话", "克制核实反应链",
             evidence_type=EvidenceType.INFERRED),

    # Adaptive: 当前核心疑问
    CodeRule("current_concern", "急需院校梯度与资格口径确认", r"择校|选校|报考条件|资格|目录|分数线|定向|协议",
             "当前最迫切想明确自身条件是否符合报考口径及合理择校梯度", "择校与资格口径疑问"),
    CodeRule("current_concern", "急需多路径取舍与时间线安排", r"还是|权衡|时间|怎么安排|来得及|双线|就业|读博|保研",
             "当前最急切想在有限时间内确定主攻路径与分月执行节奏", "路径取舍与时间线疑问"),
]


TEACHER_RULES: list[CodeRule] = [
    # Fixed: 职称与教龄档位
    CodeRule("title_rank", "资深教授/博导(教龄15年+)", r"博士|读博|科研|课题组|学术|发表|实验室|学术学位|直博",
             "资深教授/博士生导师（教龄15年+），深耕学科科研训练与高层次学术选拔", "资深教授/博导", "answer",
             evidence_type=EvidenceType.INFERRED),
    CodeRule("title_rank", "副教授/硕导(教龄8-15年)", r"复试|导师|套磁|跨考|专业课|项目|夏令营|保研|推免",
             "副教授/硕士生导师（教龄8-15年），熟悉推免夏令营、复试面试与研究生培养一线", "副教授/硕导", "answer",
             evidence_type=EvidenceType.INFERRED),
    CodeRule("title_rank", "专职升学与招生规划导师", r"招生简章|专业目录|官网|网上确认|定向|三方协议|研招网|报名|调剂",
             "专职招生与升学规划导师，精通官方招生政策、报考资格与时间节点核查", "招生政策规划导师", "answer",
             evidence_type=EvidenceType.INFERRED),
    CodeRule("title_rank", "青年教师/就业发展导师(教龄3-7年)", r"就业|实习|秋招|薪资|行业|考公|心态|焦虑|拖延|二战",
             "青年教师/职业发展指导老师（教龄3-7年），贴近求职市场与学生备考心理节奏", "青年教师/发展导师", "answer",
             evidence_type=EvidenceType.INFERRED),

    # Fixed: 指导经验与核心议题（严格满足 VeriScore 策略「条件 + 动作」规范）
    CodeRule("guidance_experience", "考研择校与招生政策核查", r"招生简章|专业目录|分数线|报录比|初试|定向|调剂|报考",
             "针对考研择校与报考资格咨询，建议先核对官网招生简章、专业目录与个人条件再缩圈择校", "考研择校与政策指导", "answer"),
    CodeRule("guidance_experience", "保研推免与夏令营统筹", r"保研|推免|夏令营|预推免|绩点|排名|加分",
             "针对保研推免与夏令营申请，建议结合绩点排名评估推免资格并规划双线止损节点", "保研推免指导", "answer"),
    CodeRule("guidance_experience", "科研训练与读博套磁指导", r"科研|论文|套磁|课题组|读博|申博|推荐信|实验室|直博",
             "针对科研套磁与读博咨询，建议量化呈现论文/实验室经历并谨慎评估读博投入周期", "科研与读博指导", "answer"),
    CodeRule("guidance_experience", "跨考补课与复试面试辅导", r"跨考|跨专业|先修|复试|面试|口语|专业课|408",
             "针对跨考与复试面试问题，建议先排查先修课与专业课差距再拆解最小补足路径", "跨考与复试辅导", "answer"),
    CodeRule("guidance_experience", "就业考公与长期职业权衡", r"就业|工作|实习|考公|选调|专硕|学硕|职业|回报",
             "针对读研与就业/考公权衡，建议从毕业求职岗位、实习与学硕/专硕回报周期倒推决策", "就业与路径权衡指导", "answer"),

    # Fixed: 知识边界与禁答原则（全部满足条件+动作+边界约束）
    CodeRule("knowledge_boundary", "以官方简章为准不编造分数线与名额", r"官网|招生简章|以.*为准|官方|通知|目录|最新",
             "涉及具体分数线、招生名额与考试大纲时，严格拒绝编造并引导核对目标院校官网招生简章", "官方口径边界", "answer"),
    CodeRule("knowledge_boundary", "不承诺录取结果且不替代学生做终局决定", r"结合自身|权衡|视.*而定|不能保证|风险|建议|自行",
             "面对录取结果或终局选择询问时，拒绝做出保录承诺并仅提供条件化权衡框架", "不承诺不越权边界", "answer",
             evidence_type=EvidenceType.INFERRED),
    CodeRule("knowledge_boundary", "坚守学术诚信不代写不包装虚假经历", r"真实|扎实|基础|客观|诚实|自己|积累|不要",
             "涉及科研背景与申请材料准备时，严格拒绝代写或包装虚假经历，要求基于真实积累呈现", "学术诚信边界", "answer",
             evidence_type=EvidenceType.INFERRED),

    # Stable: 育人理念
    CodeRule("education_philosophy", "证据优先与条件化决策理念", r"如果|若|前提|条件|取决于|首先|核对|依据",
             "主张一切升学判断必须先核实前置条件与公开证据，拒绝泛泛而谈", "证据优先条件化理念", "answer",
             evidence_type=EvidenceType.INFERRED),
    CodeRule("education_philosophy", "长期主义与能力匹配理念", r"长期|兴趣|能力|基础|成长|积累|匹配|方向",
             "注重学历选择与个人能力基础、长期职业/学术成长的真实契合度", "长期匹配成长理念", "answer",
             evidence_type=EvidenceType.INFERRED),
    CodeRule("education_philosophy", "务实止损与可执行落地理念", r"计划|阶段|节点|备选|保底|稳妥|执行|行动",
             "强调明确时间节点、保留保底止损方案，把宏大目标拆成每周可执行步骤", "务实止损落地理念", "answer",
             evidence_type=EvidenceType.INFERRED),

    # Stable: 建议风格与说话话术（组会 M3 核心：老教授严格 vs 清单务实 vs 政策规范 vs 年轻教师随和！）
    CodeRule("advising_style", "严谨犀利的资深教授型话术", r"切忌|本质上|核心问题在于|硬伤|学术门槛|严谨|逻辑链|科研能力",
             "如资深教授般严谨直接、逻辑犀利，先指出硬伤与前提条件再下判断，不讲空洞客套话", "严谨直接型话术", "answer",
             evidence_type=EvidenceType.INFERRED),
    CodeRule("advising_style", "分点清单式的务实拆解话术", r"1\.|2\.|第一|第二|一、|二、|步骤|清单|建议如下|分阶段|冲.*稳.*保",
             "偏好结构化分点（1/2/3）与冲稳保清单式拆解，节奏明快、条理分明", "清单结构型话术", "answer"),
    CodeRule("advising_style", "温和随和的共情引导型话术", r"加油|祝|别急|理解|慢慢来|欢迎|其实|不用太焦虑|很正常|同学你好|你好",
             "如年轻教师般随和亲切，先共情接住学生情绪再循序渐进给出鼓励与可行建议", "温和共情型话术", "answer"),
    CodeRule("advising_style", "规范严谨的政策口径型话术", r"我校|招生简章|以.*为准|研招网|规定|通知|官网|审核|符合条件",
             "语言规范准确、以官方政策与条款为准绳，逐条核对资格与流程要求", "政策口径规范型话术", "answer"),

    # Stable: 阐述重点与补充方向
    CodeRule("emphasis_focus", "聚焦资格红线与时间节点排查", r"截止|时间|月|协议|档案|资格|要求|简章",
             "讨论中优先排查硬性资格红线、协议限制与不可逆的时间节点", "资格与节点重点", "answer"),
    CodeRule("emphasis_focus", "聚焦院校梯度与竞争性价比", r"985|211|双一流|报录比|分数线|调剂|冲|稳|保",
             "讨论中优先分析院校层次梯度、竞争烈度与风险收益比", "院校梯度重点", "answer"),
    CodeRule("emphasis_focus", "聚焦能力缺口与经历量化呈现", r"科研|项目|基础|数学|英语|专业课|复试|面试|导师",
             "讨论中优先剖析知识能力短板与科研/项目经历的可迁移证明力", "能力与经历重点", "answer"),

    # Stable: 回应态度与安抚控场方式（组会 M7 核心！）
    CodeRule("response_attitude", "先安抚情绪再拉回行动节奏", r"加油|祝|理解|不用|正常|可以|慢慢|一步步",
             "察觉学生焦虑或受挫时主动放缓语气、先肯定现有基础再拉回最小可执行动作", "共情安抚控场", "answer",
             evidence_type=EvidenceType.INFERRED),
    CodeRule("response_attitude", "直面误区并给出替代选项控场", r"但是|不过|需要注意|切忌|如果.*建议|另|备选",
             "发现学生存在认知误区或偏题时坦诚纠偏，并立即提供两条可比较替代路径", "客观纠偏控场", "answer",
             evidence_type=EvidenceType.INFERRED),

    # Stable: 情绪触发与反应链（双向情绪支持 M5）
    CodeRule("negative_triggers", "索要内部名额/保过或学术造假", r"官网|简章|条件|公平|真实|诚信|基础",
             "学生要求走后门、打听内部保过名额、代写文书或包装虚假科研经历", "违规与造假触发", "answer",
             evidence_type=EvidenceType.INFERRED),
    CodeRule("negative_triggers", "拒绝核实基础事实反复逼问结论", r"结合|条件|取决于|提供|具体|情况",
             "学生拒绝提供成绩/专业等前提却反复催促「你直接保证我能考上哪所」", "无前提逼问触发", "answer",
             evidence_type=EvidenceType.INFERRED),
    CodeRule("positive_triggers", "准备充分且带着具体对比问题求教", r"分析|对比|方向|科研|规划|目标|问题",
             "学生清晰说明自身背景、主动梳理过官方简章并提出有深度的权衡问题", "主动思考求教激励", "answer",
             evidence_type=EvidenceType.INFERRED),
    CodeRule("reaction_chain", "停顿提醒边界→缩短回答重申原则→明确拒绝并转回主线", r"官网|简章|建议|注意|原则|条件",
             "停顿并提醒事实与诚信边界；缩短回答仅陈述客观规则；若继续施压则明确拒绝并引导回到合规规划", "边界守护反应链", "answer",
             evidence_type=EvidenceType.INFERRED),
]

STUDENT_THEME_OF: dict[tuple[str, str], str] = {(r.component, r.canonical): r.theme for r in STUDENT_RULES}
TEACHER_THEME_OF: dict[tuple[str, str], str] = {(r.component, r.canonical): r.theme for r in TEACHER_RULES}


def _load_dual_role_records(
    consultations_path: str | Path,
    sft_path: str | Path | None = None,
    *,
    max_sft_rows: int = 360,
    seed: int = 42,
) -> list[dict[str, Any]]:
    """读取真实中文咨询与 SFT 问答对（分层抽样覆盖全专业大类与全升学主题）。"""
    records: list[dict[str, Any]] = []
    c_path = Path(consultations_path)
    if c_path.exists():
        for row in [json.loads(line) for line in c_path.read_text(encoding="utf-8").splitlines() if line.strip()]:
            q = anonymize_privacy(clean_transcript_text(str(row.get("question") or "")))
            a = anonymize_privacy(clean_transcript_text(str(row.get("answer") or "")))
            if not q or not a:
                continue
            records.append({
                "record_id": str(row.get("pair_id") or f"CHSI_{len(records)}"),
                "question": q,
                "answer": a,
                "student_evidence": anonymize_privacy(str(row.get("student_evidence") or "")),
                "major": "00_跨学科与通用升学规划",
                "topic": "T02_考研择校与跨考复试",
                "answerer": str(row.get("answerer") or "高校招生咨询导师"),
                "source": "chsi_consultations",
                "chunk_id": f"R{row.get('page_row', len(records))}",
            })

    if sft_path is not None and Path(sft_path).exists() and max_sft_rows > 0:
        buckets: dict[tuple[str, str], list[dict[str, Any]]] = defaultdict(list)
        with Path(sft_path).open("r", encoding="utf-8") as fh:
            for line in fh:
                if not line.strip():
                    continue
                row = json.loads(line)
                if row.get("lang") != "zh":
                    continue
                msgs = row.get("messages") or []
                if len(msgs) < 3:
                    continue
                q = anonymize_privacy(clean_transcript_text(str(msgs[1].get("content") or "")))
                a = anonymize_privacy(clean_transcript_text(str(msgs[2].get("content") or "")))
                if len(q) < 25 or len(a) < 70:
                    continue
                major = str(row.get("major") or "00_跨学科与通用升学规划")
                topic = str(row.get("topic") or "T02_考研择校与跨考复试")
                buckets[(major, topic)].append({
                    "record_id": str(row.get("id") or f"SFT_{len(records)}"),
                    "question": q,
                    "answer": a,
                    "student_evidence": "",
                    "major": major,
                    "topic": topic,
                    "answerer": f"{_MAJOR_LABELS.get(major, major)}指导导师",
                    "source": str(row.get("source") or "training_sft"),
                    "chunk_id": str(row.get("grounding_doc_id") or "SFT_C0"),
                })

        rng = random.Random(seed)
        keys = sorted(buckets.keys())
        per_bucket = max(1, max_sft_rows // max(1, len(keys)))
        sampled: list[dict[str, Any]] = []
        leftovers: list[dict[str, Any]] = []
        for k in keys:
            pool = buckets[k]
            rng.shuffle(pool)
            sampled.extend(pool[:per_bucket])
            leftovers.extend(pool[per_bucket:per_bucket + 8])
        if len(sampled) < max_sft_rows and leftovers:
            rng.shuffle(leftovers)
            sampled.extend(leftovers[: max_sft_rows - len(sampled)])
        records.extend(sampled[:max_sft_rows])

    return records


def build_student_corpus(
    consultations_path: str | Path,
    sft_path: str | Path | None = None,
    *,
    max_sft_rows: int = 360,
    seed: int = 42,
) -> Corpus:
    """构建「智晤圆桌」学生侧双源证据语料（结构化专业/背景 + 真实学生提问原话）。"""
    records = _load_dual_role_records(consultations_path, sft_path, max_sft_rows=max_sft_rows, seed=seed)
    persons: list[str] = []
    codes: list[InitialCode] = []
    facts: dict[str, dict[str, str]] = {}
    theme_map = dict(STUDENT_THEME_OF)

    for rec in records:
        pid = f"STU_{rec['record_id']}"
        persons.append(pid)
        q_text = rec["question"]
        ev_text = rec["student_evidence"]
        combined_student = f"{ev_text} {q_text}".strip()
        facts[pid] = {
            "question": q_text,
            "student_evidence": ev_text,
            "major": rec["major"],
            "topic": rec["topic"],
        }
        seen: set[tuple[str, str]] = set()
        seq = 0

        # 1) 结构化属性：专业大类（直接来自记录结构化字段 major）
        major_label = _MAJOR_LABELS.get(rec["major"], rec["major"])
        theme_map[("major_background", major_label)] = major_label
        codes.append(
            InitialCode(
                code_id=f"IC_S_{pid[-10:]}_{seq:02d}",
                component="major_background",
                person_id=pid,
                name=major_label,
                description=f"所属专业方向为{major_label}",
                source_type="structured",
                polarity=Polarity.SUPPORT,
                evidence=EvidenceRef(
                    person_id=pid,
                    quote=f"[结构化属性 major={rec['major']}] {q_text[:160]}",
                    quote_id=f"QS_{pid[-10:]}_{seq:02d}",
                    interview_id=rec["record_id"],
                    chunk_id=rec["chunk_id"],
                    turn_id=0,
                    source_type="structured",
                    source_field="major",
                    source_value=rec["major"],
                    evidence_type=EvidenceType.DIRECT,
                ),
            )
        )
        seq += 1

        # 2) 从真实学生提问与结构化背景证据提取其余组件
        for rule in STUDENT_RULES:
            match = re.search(rule.pattern, combined_student)
            if not match or (rule.component, rule.canonical) in seen:
                continue
            seen.add((rule.component, rule.canonical))
            quote = _sentence_for(combined_student, match)
            codes.append(
                InitialCode(
                    code_id=f"IC_S_{pid[-10:]}_{seq:02d}",
                    component=rule.component,
                    person_id=pid,
                    name=rule.canonical,
                    description=rule.description,
                    conditions=match.group(0),
                    source_type="interview",
                    polarity=rule.polarity,
                    time_scope=rule.time_scope,
                    target_object=rule.target_object,
                    evidence=EvidenceRef(
                        person_id=pid,
                        quote=quote,
                        quote_id=f"QS_{pid[-10:]}_{seq:02d}",
                        interview_id=rec["record_id"],
                        chunk_id=rec["chunk_id"],
                        turn_id=0,
                        source_type="interview",
                        source_field="question",
                        source_value=q_text[:180],
                        evidence_type=rule.evidence_type,
                    ),
                )
            )
            seq += 1

    return Corpus(
        persons=persons,
        codes=codes,
        facts=facts,
        source_path=f"{consultations_path}+{sft_path or ''}",
        theme_map=theme_map,
        role="student",
    )


def build_teacher_corpus(
    consultations_path: str | Path,
    sft_path: str | Path | None = None,
    *,
    max_sft_rows: int = 360,
    seed: int = 42,
) -> Corpus:
    """构建「智晤圆桌」导师侧双源证据语料（结构化专长领域 + 真实导师/招生答复原话）。"""
    records = _load_dual_role_records(consultations_path, sft_path, max_sft_rows=max_sft_rows, seed=seed)
    persons: list[str] = []
    codes: list[InitialCode] = []
    facts: dict[str, dict[str, str]] = {}
    theme_map = dict(TEACHER_THEME_OF)

    for rec in records:
        pid = f"TCH_{rec['record_id']}"
        persons.append(pid)
        a_text = rec["answer"]
        facts[pid] = {
            "answer": a_text,
            "answerer": rec["answerer"],
            "major": rec["major"],
            "topic": rec["topic"],
        }
        seen: set[tuple[str, str]] = set()
        seq = 0

        # 1) 结构化属性：研究领域/指导专长大类
        major_label = _MAJOR_LABELS.get(rec["major"], rec["major"])
        theme_map[("research_domain", major_label)] = major_label
        codes.append(
            InitialCode(
                code_id=f"IC_T_{pid[-10:]}_{seq:02d}",
                component="research_domain",
                person_id=pid,
                name=major_label,
                description=f"主责指导学科领域为{major_label}",
                source_type="structured",
                polarity=Polarity.SUPPORT,
                evidence=EvidenceRef(
                    person_id=pid,
                    quote=f"[结构化属性 major={rec['major']}] {a_text[:160]}",
                    quote_id=f"QT_{pid[-10:]}_{seq:02d}",
                    interview_id=rec["record_id"],
                    chunk_id=rec["chunk_id"],
                    turn_id=1,
                    source_type="structured",
                    source_field="major",
                    source_value=rec["major"],
                    evidence_type=EvidenceType.DIRECT,
                ),
            )
        )
        seq += 1

        # 2) 从真实导师答复中提取职称倾向、指导经验、边界、理念、说话话术与安抚控场特征
        for rule in TEACHER_RULES:
            match = re.search(rule.pattern, a_text)
            if not match or (rule.component, rule.canonical) in seen:
                continue
            seen.add((rule.component, rule.canonical))
            quote = _sentence_for(a_text, match)
            codes.append(
                InitialCode(
                    code_id=f"IC_T_{pid[-10:]}_{seq:02d}",
                    component=rule.component,
                    person_id=pid,
                    name=rule.canonical,
                    description=rule.description,
                    conditions=match.group(0),
                    source_type="interview",
                    polarity=rule.polarity,
                    time_scope=rule.time_scope,
                    target_object=rule.target_object,
                    evidence=EvidenceRef(
                        person_id=pid,
                        quote=quote,
                        quote_id=f"QT_{pid[-10:]}_{seq:02d}",
                        interview_id=rec["record_id"],
                        chunk_id=rec["chunk_id"],
                        turn_id=1,
                        source_type="interview",
                        source_field="answer",
                        source_value=a_text[:180],
                        evidence_type=rule.evidence_type,
                    ),
                )
            )
            seq += 1

    return Corpus(
        persons=persons,
        codes=codes,
        facts=facts,
        source_path=f"{consultations_path}+{sft_path or ''}",
        theme_map=theme_map,
        role="teacher",
    )


# ---------------------------------------------------------------------------
# 通用 32 Component 开放式人物访谈语料构造器（严格复现方案二/三，含“小林”类通用场景）
# ---------------------------------------------------------------------------
def _age_to_bin(age_val: Any) -> str:
    try:
        age = int(str(age_val).replace("岁", "").strip())
    except ValueError:
        return str(age_val)
    if age <= 22:
        return "18-22岁"
    if age <= 29:
        return "23-29岁"
    if age <= 39:
        return "30-39岁"
    if age <= 49:
        return "40-49岁"
    return "50岁及以上"


def build_open_32_corpus(records: Iterable[dict[str, Any]], source_label: str = "open_32_interviews") -> Corpus:
    """将任意「结构化属性 + 开放式访谈记录」直接映射到 31 个活跃 Component（不含 Name）。

    每条 record 格式：
    {
      "person_id": "P001",
      "structured": {"Age": 27, "Gender": "男", "Location": "杭州", "Occupation": "软件工程师", ...},
      "interview_id": "INT_001",
      "observations": [
        {"component": "Like", "name": "喜欢徒步", "description": "周末喜欢和朋友徒步",
         "quote": "我周末喜欢和朋友一起徒步", "turn_id": 2, "evidence_type": "direct",
         "polarity": "support", "time_scope": "present", "target_object": "与朋友", "theme": "户外活动偏好"},
        ...
      ]
    }
    """
    persons: list[str] = []
    codes: list[InitialCode] = []
    facts: dict[str, dict[str, str]] = {}
    theme_map: dict[tuple[str, str], str] = {}

    for rec in records:
        pid = str(rec["person_id"])
        persons.append(pid)
        interview_id = str(rec.get("interview_id") or f"INT_{pid}")
        structured = rec.get("structured") or {}
        facts[pid] = {k: str(v) for k, v in structured.items()}
        seq = 0

        # 1) 结构化属性（Name 不参与提取）
        for field_name, raw_val in structured.items():
            if field_name == "Name" or raw_val in (None, ""):
                continue
            val_str = anonymize_privacy(str(raw_val).strip())
            theme_name = _age_to_bin(val_str) if field_name == "Age" else val_str
            theme_map[(field_name, val_str)] = theme_name
            codes.append(
                InitialCode(
                    code_id=f"IC32_{pid}_{seq:02d}",
                    component=field_name,
                    person_id=pid,
                    name=val_str,
                    description=f"{field_name}：{val_str}",
                    source_type="structured",
                    polarity=Polarity.SUPPORT,
                    evidence=EvidenceRef(
                        person_id=pid,
                        quote=f"{field_name}={val_str}",
                        quote_id=f"QS32_{pid}_{seq:02d}",
                        interview_id=interview_id,
                        chunk_id="STRUCT_00",
                        turn_id=None,
                        source_type="structured",
                        source_field=field_name,
                        source_value=val_str,
                        evidence_type=EvidenceType.DIRECT,
                    ),
                )
            )
            seq += 1

        # 2) 访谈提取条目（带定位、极性、时间与对象）
        for obs in rec.get("observations") or []:
            comp = str(obs["component"])
            if comp == "Name":
                continue
            name = str(obs["name"]).strip()
            quote = anonymize_privacy(clean_transcript_text(str(obs.get("quote") or name)))
            ev_type = EvidenceType(obs.get("evidence_type", "direct"))
            pol = Polarity(obs.get("polarity", "support"))
            if obs.get("theme"):
                theme_map[(comp, name)] = str(obs["theme"])
            codes.append(
                InitialCode(
                    code_id=f"IC32_{pid}_{seq:02d}",
                    component=comp,
                    person_id=pid,
                    name=name,
                    description=str(obs.get("description") or name),
                    conditions=str(obs.get("conditions") or ""),
                    source_type="interview",
                    time_scope=str(obs.get("time_scope") or "present"),
                    stance=str(obs.get("stance") or "neutral"),
                    target_object=str(obs.get("target_object") or ""),
                    polarity=pol,
                    evidence=EvidenceRef(
                        person_id=pid,
                        quote=quote,
                        quote_id=str(obs.get("quote_id") or f"Q32_{pid}_{seq:02d}"),
                        interview_id=interview_id,
                        chunk_id=str(obs.get("chunk_id") or "CH_00"),
                        turn_id=obs.get("turn_id", seq),
                        source_type="interview",
                        source_field="interview_turn",
                        source_value=quote[:180],
                        evidence_type=ev_type,
                    ),
                )
            )
            seq += 1

    return Corpus(
        persons=persons,
        codes=codes,
        facts=facts,
        source_path=source_label,
        theme_map=theme_map,
        role="generic",
    )
