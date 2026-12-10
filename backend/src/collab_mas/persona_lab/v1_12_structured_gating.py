"""
v1.12 Structured Condition Triggering & Concise Action Capsule Engine:
  1. Explicit declarative structured condition specs for ALL 21 active `production` rules:
       - `target_audience` + `audience_patterns`
       - `required_conditions` (each with `satisfied_patterns`, `opposite_patterns`, `ask_if_missing`)
       - `exclusion_conditions` (explicit skip conditions)
       - `action_capsule` (concise one-sentence verified action <= 45 Chinese chars, < 40 tokens,
         while preserving the complete 5-tuple in canonical JSON for audit & sign-off)
  2. Tri-State Deterministic Evaluator (`evaluate_rule_structured_trigger`):
       - `MATCHED`: audience matches + target year valid + zero exclusions/opposites + ALL required conditions satisfied
       - `EXCLUDED`: negated/past intent, target year > valid_until, explicit exclusion, OR opposite polarity of a required condition
       - `MISSING_CONDITION`: audience matches + zero exclusions/opposites, but 1+ required condition is unknown -> ask ONLY that 1 item
       - `NOT_IN_AUDIENCE`: query does not belong to this rule's target scenario
  3. Explicit Student Constraint Preservation (`extract_student_constraints_checklist`) +
     Controlled 3-Way Prompt Builder (`Arm_0_No_Rules` / `Arm_1_Full_5Tuple_Rules` / `Arm_2_Concise_Capsule_Plus_Constraints`).
"""
from __future__ import annotations

import re
from typing import Any, Dict, List, Optional, Tuple

from .v1_11_runtime_hardening import (
    analyze_query_intent_and_temporal,
    detect_missing_decision_condition_v1_11,
    predict_major_topic_v1_11,
    route_v1_11_raw_text_only,
    verify_citations_v1_11,
)

# ---------------------------------------------------------------------------
# 1. Structured Trigger Schema & Concise Action Capsules for All 21 Active Production Rules
# ---------------------------------------------------------------------------

STRUCTURED_RULE_SPECS_V1_12: Dict[str, Dict[str, Any]] = {
    "V72_P01_S1": {
        "target_audience": ["报志愿/选校阶段学生", "面临城市与学校/专业权衡"],
        "audience_patterns": [r"(?:报志愿|高考志愿|志愿填报|选大学|挑学校)", r"(?:城市|大城市|一线城市|地域)"],
        "audience_min_hits": 2,
        "required_conditions": [
            {
                "id": "comparable_school_and_major",
                "label": "候选院校与专业条件大致相当",
                "satisfied_patterns": [r"(?:差不多|相当|相近|同档次|难分伯仲|水平接近|实力相近|同层次)"],
                "opposite_patterns": [r"(?:不(?:太|大|怎么|完全)?(?:相当|相近|接近|在同一档次)|差很多|差得多|差距很大|显著差距|层次差距|差一个档次|预算不够|预算紧张|家庭预算有限|经济压力大|985和双非|清北和二本)"],
                "ask_if_missing": "请问您对比的几所备选学校在院校层次、专业实力和家庭预算上是否大致相当？",
            },
            {
                "id": "prioritizes_career_exploration",
                "label": "学生重视实习机会或职业探索",
                "satisfied_patterns": [r"(?:职业探索|实习机会|实习视野|去.{0,8}实习|实习资源|接触行业|行业机会)"],
                "opposite_patterns": [r"(?:不(?:太|怎么|再)?(?:在意|考虑|看重|重视|想做).{0,8}(?:实习|职业探索)|只(?:看|考虑)(?:专业|课程))"],
                "ask_if_missing": "在候选院校和专业条件接近的情况下，实习机会或职业探索对您重要吗？",
            },
        ],
        "exclusion_conditions": [
            {
                "id": "already_grad_stage",
                "label": "已处于考研/保研/读博阶段而非志愿填报阶段",
                "patterns": [r"(?:考研|保研|推免|读博|直博|申博|二战)"],
            }
        ],
        "action_capsule": "将目标城市的实习资源与行业视野列入比较项，并同步核对课程设置、生活预算与通勤条件。",
    },
    "V72_P07_S2_FROM_P07": {
        "target_audience": ["高考志愿填报或本科选专业阶段学生"],
        "audience_patterns": [r"(?:高考志愿|报志愿|志愿填报|选专业|大类分流|本科专业选择)"],
        "audience_min_hits": 1,
        "required_conditions": [
            {
                "id": "unfamiliar_with_major_content",
                "label": "对具体专业的培养内容或课程设置了解不足",
                "satisfied_patterns": [r"(?:不了解|不太了解|不太清楚|不知道学什么|内容不明|迷茫|只看分数|只看热度|陌生|怎么了解)"],
                "opposite_patterns": [r"(?:已经(?:非常|很|完全)?了解(?:专业|课程|培养方案)|已看过培养方案|非常清楚学什么|已经明确具体专业课程)"],
                "ask_if_missing": "请问您目前是否已经查阅过目标专业的本科培养方案与核心课程设置？",
            }
        ],
        "exclusion_conditions": [
            {
                "id": "already_kaoyan_stage",
                "label": "已进入考研择校阶段",
                "patterns": [r"(?:考研|初试科目|408|统考|自命题|二战|推免|保研|读博)"],
            }
        ],
        "action_capsule": "先查阅目标专业本科培养方案、核心课程与大类设置，再结合兴趣与长期方向筛选，避免只看热度。",
    },
    "V72_P02_S1": {
        "target_audience": ["考虑考研跨专业报考的学生"],
        "audience_patterns": [r"(?:跨考|跨专业考研|跨专业报考|换专业考研)"],
        "audience_min_hits": 1,
        "required_conditions": [
            {
                "id": "uncertain_motivation_or_fit",
                "label": "尚未确定跨考动机或自身专业适应度",
                "satisfied_patterns": [r"(?:不确定|犹豫|纠结|适不适合|适应|试学|担心学不会|没把握|不知道要不要|动机|可行吗|稳吗)"],
                "opposite_patterns": [r"(?:已经(?:完全|充分)?确定跨考动机|已学完核心专业课|已经完成试学且完全适应|跨考资格已核实且已开始二轮复习)"],
                "ask_if_missing": "请问您目前是否已核实目标院校允许跨考，并试学过目标专业核心课以确认适应度？",
            }
        ],
        "exclusion_conditions": [
            {
                "id": "target_prohibits_cross_major",
                "label": "目标院校已明确限制跨专业报考或学生不打算考研",
                "patterns": [r"(?:限制跨考|限制跨专业|不允许跨考|不允许跨专业|不接受跨专业|要求前置学位|仅限本专业|不打算考研|放弃考研)"],
            }
        ],
        "action_capsule": "先明确职业动机并核验目标校跨考资格，再对照考试大纲与真题试学一周检查知识差距。",
    },
    "V72_P03_S1": {
        "target_audience": ["交通工程本科背景叠加功能材料课题的保研学生"],
        "audience_patterns": [r"(?:保研|推免|夏令营)", r"(?:交通工程|交通运输)", r"(?:材料|功能材料)"],
        "audience_min_hits": 3,
        "required_conditions": [
            {
                "id": "weighing_both_routes",
                "label": "仍在交通运输与材料科学两条申请路线之间权衡",
                "satisfied_patterns": [r"(?:权衡|纠结|两条路线|选哪个|还是|比较|对比|怎么选|双线)"],
                "opposite_patterns": [r"(?:已经放弃材料|已经放弃交通|只报交通|只报材料|已确定只走一条路线|已排除其中一个方向)"],
                "ask_if_missing": "请问您目前是否仍在交通运输与材料科学两条保研路线间权衡，且两者均符合目标院系接收条件？",
            }
        ],
        "exclusion_conditions": [
            {
                "id": "one_route_ineligible",
                "label": "其中一条路线已确认不符合学科限制或缺乏先修基础",
                "patterns": [r"(?:不符合(?:当年)?接收|学科受限|不接收跨学科|没有推免资格|无保研资格)"],
            }
        ],
        "action_capsule": "列出交通与材料两路线的先修课、学位要求、个人贡献及导师方向对照表，确认资格前暂保留双备选。",
    },
    "V72_P03_S2": {
        "target_audience": ["信息不完整的保研初诊咨询学生"],
        "audience_patterns": [r"(?:保研|推免|夏令营|预推免)"],
        "audience_min_hits": 1,
        "required_conditions": [
            {
                "id": "missing_core_baoyan_profile",
                "label": "尚未提供完整本科院校层次、专业排名百分比口径或本校推免资格状态",
                "satisfied_patterns": [r"(?:怎么规划|有希望吗|胜算大吗|能保研吗|怎么准备|该怎么选|稳吗|机会大吗)"],
                "opposite_patterns": [
                    # Complete profile ALREADY provided (tier + rank + eligibility or explicit concrete project comparison)
                    r"(?:(?:985|211|双非|一本|二本).{0,25}(?:排名|前\d+%|GPA|绩点).{0,25}(?:有推免资格|稳拿推免|已获推免资格|本校有保研资格))",
                    r"(?:ACM|电机控制|MATLAB|Simulink|嵌入式|南京大学人工智能|交通工程.{0,12}材料)",
                ],
                "ask_if_missing": "请补充您的本科院校名称、有效专业排名百分比口径以及本校推免资格确认状态？",
            }
        ],
        "exclusion_conditions": [
            {
                "id": "no_baoyan_eligibility",
                "label": "已核实不具备本校推免资格",
                "patterns": [r"(?:没有推免资格|无推免资格|拿不到推免|没有保研资格|无保研资格|不具备(?:本校)?推免资格|放弃保研)"],
            }
        ],
        "action_capsule": "先核实本科院校、专业/综合排名百分比口径及本校推免资格确认状态，不把成绩排名等同于推免名额。",
    },
    "V72_P04_S1": {
        "target_audience": ["计划读研或读博、需要筛选评估科研导师与课题组的学生"],
        "audience_patterns": [r"(?:读研|读博|申博|硕博|研究生|课题组)", r"(?:(?:筛选|评估|挑选?|选择).{0,8}导师|选导师|导师怎么选|课题组怎么选|导师调研)"],
        "audience_min_hits": 2,
        "required_conditions": [
            {
                "id": "needs_research_mentor_due_diligence",
                "label": "计划走科研/读研读博路线且需要评估意向科研导师与课题组",
                "satisfied_patterns": [r"(?:科研|学术|读博|申博|课题组|论文|研究任务|调研)"],
                "opposite_patterns": [r"(?:已经选好导师|已确定导师且无须筛选|不走科研路线|只打算就业|只想就业|直接就业)"],
                "ask_if_missing": "请问您读研/读博的首要目标是走学术科研路线，还是以按期毕业进入行业就业为主？",
            }
        ],
        "exclusion_conditions": [
            {
                "id": "employment_only_or_no_phd",
                "label": "明确不走科研路线、以行业就业为首要目标或已放弃读博",
                "patterns": [r"(?:不打算读博|不想读博|不走科研|只打算就业|只想就业|直接就业|以就业为首要目标)"],
            }
        ],
        "action_capsule": "先明确是否走科研路线，再重点调研课题组近届毕业生的实际任务、论文产出、人均指导与资源分配。",
    },
    "V72_P04_S2": {
        "target_audience": ["国内理工科本科生", "考虑直博"],
        "audience_patterns": [r"(?:直博|直接读博|本科直博)"],
        "audience_min_hits": 1,
        "required_conditions": [
            {
                "id": "uncertainty_on_direction_or_mentor",
                "label": "对长期科研方向或意向导师适配度仍有疑虑/不确定",
                "satisfied_patterns": [r"(?:疑虑|不确定|犹豫|纠结|担心|适配度|没定|不够了解|尚未确认|怕选错|不放心|风险)"],
                "opposite_patterns": [
                    r"(?:已经|已|完全|非常|彻底)(?:确定|明确|锁定|定好|清楚).{0,14}(?:科研方向|研究方向|长期方向|方向|导师|意向导师|课题组)",
                    r"(?:方向和导师|导师和方向|长期科研方向和意向导师).{0,8}(?:都|均|已经|已)?(?:确定|明确|匹配|没问题|无忧)",
                    r"(?:长期科研合作|高度匹配|非常了解导师|合作过很久)",
                ],
                "ask_if_missing": "请问您目前是否已确定长期科研方向与意向导师，还是对方向或导师适配度仍有疑虑？",
            }
        ],
        "exclusion_conditions": [
            {
                "id": "not_doing_phd",
                "label": "明确不打算读博或只打算就业",
                "patterns": [r"(?:不打算读博|不想读博|放弃读博|放弃直博|只打算就业|只想就业|直接就业)"],
            }
        ],
        "action_capsule": "将先硕后博或硕转博纳入对比，逐项核对考核转换条件、学制时间成本及中途退出路径后再决定。",
    },
    "V72_P07_S1": {
        "target_audience": ["报考安徽工业大学计算机技术（085404/081200）的考生"],
        "audience_patterns": [r"(?:安徽工业大学|安工大)", r"(?:085404|081200|计算机)"],
        "audience_min_hits": 2,
        "required_conditions": [
            {
                "id": "needs_retest_or_admission_verification",
                "label": "需要核实复试科目、是否含上机或历年招生/报录数据",
                "satisfied_patterns": [r"(?:复试|上机|机试|科目|报录|历年|招生数据|分数|怎么核实|核对|查询)"],
                "opposite_patterns": [r"(?:已经拿到(?:当年)?完整复试方案|官网已发布完整复试细则|已核实全部复试科目)"],
                "ask_if_missing": "请问您当前需要核实的是该校复试科目、是否包含上机考试，还是历年报录分数口径？",
            }
        ],
        "exclusion_conditions": [
            {
                "id": "other_university",
                "label": "目标院校并非安徽工业大学",
                "patterns": [r"(?:不报安徽工业大学|换考其他学校|放弃安工大)"],
            }
        ],
        "action_capsule": "直接联系安徽工业大学计算机学院研招渠道，逐项核实复试科目、是否含上机考试及历年报录统计口径。",
    },
    "V72_P08_S1": {
        "target_audience": ["计算机/电子信息低年级本科生", "身处ACM弱校", "权衡ACM竞赛与机器学习项目"],
        "audience_patterns": [r"(?:计算机|软件|电子信息|CS)", r"(?:ACM|算法竞赛)", r"(?:机器学习|科研项目|跟导师做项目)"],
        "audience_min_hits": 3,
        "required_conditions": [
            {
                "id": "weak_acm_environment",
                "label": "本校属于ACM算法竞赛弱校或缺乏教练带队",
                "satisfied_patterns": [r"(?:弱校|实力较弱|没有教练|无人带队|没人带|基础薄弱|氛围差|拿奖难)"],
                "opposite_patterns": [r"(?:ACM强校|有成熟竞赛教练|往届区域赛获奖梯队|金奖梯队|金牌教练|已有区域赛金牌|算法竞赛基础很强)"],
                "ask_if_missing": "请问您本校目前是否有成熟的ACM竞赛教练与往届区域赛获奖梯队，以及您的算法竞赛基础如何？",
            }
        ],
        "exclusion_conditions": [
            {
                "id": "high_grade_or_already_chosen",
                "label": "已进入大四/研阶段或已确定单一路径",
                "patterns": [r"(?:研一|研二|大四下|已经放弃ACM|已经放弃保研)"],
            }
        ],
        "action_capsule": "先对比竞赛与项目的导师指导、队友资源、周投入及首月产出，经短期试做后的实际交付再定主攻。",
    },
    "V72_P08_S2": {
        "target_audience": ["计算机/电子信息保研学生", "已有电控/MATLAB/嵌入式项目经历"],
        "audience_patterns": [r"(?:保研|推免|夏令营)", r"(?:电机控制|MATLAB|Simulink|嵌入式)"],
        "audience_min_hits": 2,
        "required_conditions": [
            {
                "id": "has_project_and_organizing_materials",
                "label": "已有真实项目经历并准备整理申请材料",
                "satisfied_patterns": [r"(?:已有|手头有|做过|参与过|整理|材料|简历|文书|复述|展示|说服力|突出)"],
                "opposite_patterns": [r"(?:还没有(?:任何)?项目|零项目|没做过嵌入式|尚未确认(?:校内)?推免资格|还没拿到推免资格)"],
                "ask_if_missing": "请问您是否已确认校内推免资格与排名口径，且这些电控/嵌入式项目已有可展示的阶段产出？",
            }
        ],
        "exclusion_conditions": [
            {
                "id": "no_recommendation_status",
                "label": "明确不具备保研资格或尚无任何项目",
                "patterns": [r"(?:没有推免资格|无保研资格|放弃保研|没有项目经历)"],
            }
        ],
        "action_capsule": "为每项经历制作一页项目复述卡，写清个人分工、实验/仿真验证步骤与真实产出，区分已完成与计划项。",
    },
    "V72_P08_S3": {
        "target_audience": ["计算机/电子信息保研学生", "同时关注南京大学人工智能学硕与计算机方向"],
        "audience_patterns": [r"(?:南京大学|南大)", r"(?:人工智能|AI)", r"(?:计算机|保研|推免|夏令营)"],
        "audience_min_hits": 3,
        "required_conditions": [
            {
                "id": "has_lab_exp_and_comparing_both",
                "label": "具备相关实验室经历且同时比较南大人工智能学硕与计算机方向",
                "satisfied_patterns": [r"(?:实验室|科研|项目|经历|对比|比较|权衡|同时关注|选哪个|还是|投递)"],
                "opposite_patterns": [r"(?:没有实验室经历|无科研经历|零科研|已确认人工智能学硕不符合条件|方向不匹配|只报计算机不报人工智能)"],
                "ask_if_missing": "请问您目前是否已核对南大人工智能学硕与计算机方向的当年招生条件，并具备相关实验室经历？",
            }
        ],
        "exclusion_conditions": [
            {
                "id": "ai_track_ineligible",
                "label": "已核实人工智能学硕条件不符或研究方向不匹配",
                "patterns": [r"(?:条件不符|不满足人工智能|没有推免资格|不走保研)"],
            }
        ],
        "action_capsule": "先核对两项目当年招生条件与研究方向衔接度，若AI学硕适配则聚焦打磨项目材料，避免盲目重复投递。",
    },
    "V72_P09_S2": {
        "target_audience": ["机器学习方向本科/硕士生", "权衡工业界实习与学术界科研"],
        "audience_patterns": [r"(?:机器学习|深度学习|大模型|算法|AI科研)", r"(?:工业界|实习|产业界)", r"(?:学术界|科研|申博|读博)"],
        "audience_min_hits": 3,
        "required_conditions": [
            {
                "id": "genuinely_undecided_between_industry_and_academia",
                "label": "仍在尽早进工业界实习与专注学术科研之间权衡犹豫",
                "satisfied_patterns": [r"(?:纠结|权衡|犹豫|还是|怎么选|规划|先后顺序|怎么安排|平衡)"],
                "opposite_patterns": [
                    r"(?:已(?:经)?明确(?:毕业后)?直接求职|明确直接进工业界|只打算就业|只想就业|不计划申博|不打算读博|不想读博)",
                    r"(?:明确不去实习|已经决定只读博|只走学术不进工业界)",
                ],
                "ask_if_missing": "请问您目前是否仍在科研读博与工业界就业之间摇摆，还是已明确毕业直接求职工程岗？",
            }
        ],
        "exclusion_conditions": [
            {
                "id": "decided_industry_only",
                "label": "已明确直接求职工业界工程岗且不申博",
                "patterns": [r"(?:不计划申博|不打算读博|直接求职工业界|只打算直接就业|放弃申博)"],
            }
        ],
        "action_capsule": "按学期设置科研试做里程碑，先用真实科研任务检验兴趣与产出，再依适配度决定是否安排产业实习。",
    },
    "V72_P13_S1": {
        "target_audience": ["会计学本科生", "计划申请经管金融类研究生"],
        "audience_patterns": [r"(?:会计学|会计本科|主修会计|会计专业)", r"(?:经管|金融|税务|国际商务|数字经济|考研|申研|研究生)"],
        "audience_min_hits": 2,
        "required_conditions": [
            {
                "id": "planning_econ_fin_grad_prep",
                "label": "计划申请经管金融类方向并需要梳理先修与复习优先级",
                "satisfied_patterns": [r"(?:计划|打算|准备|申请|考研|方向|梳理|复习|先修|短板|补齐|选择|怎么准备)"],
                "opposite_patterns": [r"(?:尚未发布当年专业目录|专业目录未出|不打算考研|放弃经管|只打算直接工作)"],
                "ask_if_missing": "请问您目标院校是否已发布当年专业目录与考核科目，以及您的数学与经济学先修基础如何？",
            }
        ],
        "exclusion_conditions": [
            {
                "id": "catalog_unavailable_or_quit",
                "label": "目标院校尚未公布专业目录或放弃申请",
                "patterns": [r"(?:官网还没出专业目录|不考经管|直接考公不考研)"],
            }
        ],
        "action_capsule": "制作目标项目先修要求与已修课程差距表，按数学、经济学、财管、英语等真实短板排序补齐。",
    },
    "V72_P13_S2": {
        "target_audience": ["经管跨方向考生", "权衡国际商务与数字经济"],
        "audience_patterns": [r"(?:国际商务)", r"(?:数字经济)"],
        "audience_min_hits": 2,
        "required_conditions": [
            {
                "id": "comparing_ib_and_digital_econ",
                "label": "面临国际商务与数字经济的课程缺口、考核与复习比较决策",
                "satisfied_patterns": [r"(?:课程缺口|先修|选校|复习|权衡|对比|比较|考核|决策|怎么选|还是)"],
                "opposite_patterns": [r"(?:还没有任何候选院校|完全没选学校|还没定院校|已放弃数字经济|已放弃国际商务)"],
                "ask_if_missing": "请问您目前是否已初步筛出 2–3 所候选目标院校，以便对照两方向的具体考核大纲？",
            }
        ],
        "exclusion_conditions": [
            {
                "id": "no_candidate_schools_explicit",
                "label": "明确表示尚未确定任何候选院校",
                "patterns": [r"(?:一所学校都没选|尚未确定具体候选院校|还没有候选学校)"],
            }
        ],
        "action_capsule": "列出两方向目标项目的核心课程、考核要求与个人先修缺口对照表，逐项标注复习模块与官方大纲来源。",
    },
    "V72_P13_S3": {
        "target_audience": ["会计本科背景学生", "在会计/税务/金融/管理及交叉商科多方向间权衡定位"],
        "audience_patterns": [r"(?:会计)", r"(?:税务|金融|管理|商科)", r"(?:定位|权衡|交叉商科|可迁移|多方向|申请方向)"],
        "audience_min_hits": 3,
        "required_conditions": [
            {
                "id": "has_career_or_academic_pref",
                "label": "已有明确培养偏好（实践就业或学术研究）并需做多方向结构化定位",
                "satisfied_patterns": [r"(?:就业|实践|学术|研究|职业|培养目标|研究方法|可迁移|结构化|定位|权衡)"],
                "opposite_patterns": [r"(?:还没想好就业还是学术|不确定职业还是学术|没有明确培养偏好|不知道选实践还是学术)"],
                "ask_if_missing": "请问您更偏向实践就业型项目还是学术研究型培养，以便按培养目标做多方向筛选？",
            }
        ],
        "exclusion_conditions": [
            {
                "id": "no_preference_explicit",
                "label": "尚未明确个人培养偏好",
                "patterns": [r"(?:尚未明确个人培养偏好|完全不知道要就业还是科研)"],
            }
        ],
        "action_capsule": "围绕培养目标、研究方法、课程要求与数经差距结构化对比各方向，梳理会计可迁移技能筛选项目。",
    },
    "V72_P14_S1": {
        "target_audience": ["法学专业学生", "参与或主持法学大创项目"],
        "audience_patterns": [r"(?:法学|法律)", r"(?:大创|大学生创新)"],
        "audience_min_hits": 2,
        "required_conditions": [
            {
                "id": "has_ongoing_law_dachuang",
                "label": "已有正在推进的法学大创项目且阶段成果尚需整理",
                "satisfied_patterns": [r"(?:已有|正在推进|参与|主持|手头有|在做|阶段成果|整理|梳理|总结|复试)"],
                "opposite_patterns": [r"(?:(?:没有|并无|暂无|缺乏)(?:任何|什么|实质性?|相关)?(?:大创|科研|项目)|无大创|零大创|没做过大创|没参加过大创)"],
                "ask_if_missing": "请问您目前是否已实际参与或主持法学大创项目，且已有阶段性成果待整理？",
            }
        ],
        "exclusion_conditions": [
            {
                "id": "no_dachuang_project",
                "label": "无大创或科研项目经历",
                "patterns": [r"(?:(?:没有|并无|暂无|缺乏)(?:任何|什么|实质性?|相关)?(?:大创|科研|项目)|无大创|无科研)"],
            }
        ],
        "action_capsule": "围绕现有法学大创整理一页阶段成果、个人分工、作者位次及证明清单，并列出下阶段可验证推进项。",
    },
    "V72_P15_S1": {
        "target_audience": ["本科选专业/前期规划阶段学生", "意向交叉生命科学方向"],
        "audience_patterns": [r"(?:交叉生命科学|计算生物|生物信息|生信|交叉生物|生命科学)", r"(?:选专业|本科|大一|大二|大三|大四|报志愿|分流)"],
        "audience_min_hits": 2,
        "required_conditions": [
            {
                "id": "early_stage_interdisciplinary_bio",
                "label": "处于本科选专业或低年级前期规划阶段，且明确倾向交叉生命科学",
                "satisfied_patterns": [r"(?:选专业|报志愿|大一|大二|分流|前期规划|先修数理|先修计算机|交叉生命科学|生物信息|计算生物)"],
                "opposite_patterns": [r"(?:大四|研一|研二|已毕业|基础湿实验|纯湿实验|生物技术研发为核心|只想做湿实验)"],
                "ask_if_missing": "请问您目前处于本科低年级选专业阶段，还是已进入高年级并明确以基础湿实验为核心目标？",
            }
        ],
        "exclusion_conditions": [
            {
                "id": "high_grade_or_wetlab",
                "label": "已进入高年级或明确以基础湿实验/生物技术研发为核心目标",
                "patterns": [r"(?:大四|研一|研二|基础湿实验|对口生物技术研发)"],
            }
        ],
        "action_capsule": "对比本科直读生物类与先修数理/计算机、研阶段再转交叉生命科学两路线的先修课与科研机会。",
    },
    "V72_P15_S2": {
        "target_audience": ["医学影像相关方向申请者"],
        "audience_patterns": [r"(?:医学影像|影像学|医学图像)"],
        "audience_min_hits": 1,
        "required_conditions": [
            {
                "id": "has_med_imaging_research",
                "label": "已有真实医学影像科研经历并需整理保研或复试申请材料",
                "satisfied_patterns": [r"(?:(?:已有|参与过|做过|手头有|具备).{0,10}(?:科研|项目|课题|实验)|真实(?:医学影像)?科研经历)"],
                "opposite_patterns": [r"(?:(?:没有|并无|暂无|缺乏|尚无)(?:任何|什么|相关)?(?:医学影像)?(?:科研|项目)|无科研|零科研|没做过医学影像)"],
                "ask_if_missing": "请问您目前是否已有真实的医学影像科研项目经历，还是尚未进入科研阶段需先核对先修课？",
            }
        ],
        "exclusion_conditions": [
            {
                "id": "no_med_imaging_research",
                "label": "尚无医学影像科研项目经历",
                "patterns": [r"(?:尚无医学影像科研|无科研经历|没有科研项目|零科研)"],
            }
        ],
        "action_capsule": "绑定实际医学影像项目整理个人分工、作者位次、当前成果与下步实验验证清单，如实标明在研/已发表。",
    },
    "V72_P16_S2": {
        "target_audience": ["报考华东师范大学人文地理学方向的考生"],
        "audience_patterns": [r"(?:华东师范大学|华东师大|华师大)", r"(?:人文地理|城市与经济区域|城区系|地理学系)"],
        "audience_min_hits": 2,
        "required_conditions": [
            {
                "id": "comparing_both_ecnu_depts",
                "label": "在华东师大城市与经济区域系与地理学系人文地理学之间做考研对比",
                "satisfied_patterns": [r"(?:城市与经济区域|城区系|地理学系|两个院系|两系|对比|比较|区别|选哪个|哪个更好|权衡)"],
                "opposite_patterns": [r"(?:缺少同口径就业数据|没查到就业数据|只(?:考|报)(?:华东师(?:范)?大(?:学)?)?(?:地理学系|城区系)|不考虑(?:城区系|地理学系)|已确定只报一个系)"],
                "ask_if_missing": "请问您是在比较华东师大城区系与地理学系的人文地理学培养方案、课程还是就业口径？",
            }
        ],
        "exclusion_conditions": [
            {
                "id": "not_ecnu_or_missing_same_cohort_data",
                "label": "并非华东师大两系对比",
                "patterns": [r"(?:不考华东师大|换考北师大|换考南师大)"],
            }
        ],
        "action_capsule": "先核对两院系当届官方培养方案、课程、导师方向与招生目录，就业对比须采用同届同口径官方材料。",
    },
    "V72_P16_S3": {
        "target_audience": ["物理学本科生", "选择研究生细分研究方向"],
        "audience_patterns": [r"(?:物理|物理学)", r"(?:细分方向|研究方向|理论物理|实验方向|交叉方向|凝聚态|高能|天文)"],
        "audience_min_hits": 2,
        "required_conditions": [
            {
                "id": "undecided_physics_subfield",
                "label": "仍在理论、实验或交叉物理细分方向之间犹豫选择",
                "satisfied_patterns": [r"(?:犹豫|纠结|选择|权衡|不确定|怎么选|评估|理论.*实验|细分方向|哪个方向)"],
                "opposite_patterns": [
                    r"(?:已经(?:非常|完全)?确定(?:走)?(?:纯理论|高能|天文|粒子物理|天体物理))",
                    r"(?:对(?:纯理论|高能|天文).{0,10}已有明确(?:科研)?兴趣|只打算读高能|只打算读天文|已锁定导师方向)",
                ],
                "ask_if_missing": "请问您目前对纯理论推导、实验操作或交叉物理分支是否已有明确偏好或意向导师？",
            }
        ],
        "exclusion_conditions": [
            {
                "id": "locked_other_physics_branch",
                "label": "已对纯理论或高能/天文等其他物理分支有明确科研兴趣与导师意向",
                "patterns": [r"(?:明确只选纯理论|明确只选高能物理|明确只选天文|已经确定纯理论导师)"],
            }
        ],
        "action_capsule": "先对比核心物理问题、理论推导与实验偏好及意向校导师课题，再将凝聚态物理列为有条件备选方向。",
    },
    "V72_P17_S1": {
        "target_audience": ["工业设计专业考研生", "在同济/江南/湖南大学等院校间择校比较"],
        "audience_patterns": [r"(?:工业设计)", r"(?:考研|同济|江南大学|湖南大学|择校|选校|比较|对比)"],
        "audience_min_hits": 2,
        "required_conditions": [
            {
                "id": "comparing_industrial_design_schools",
                "label": "在同济大学、江南大学、湖南大学等候选院校之间进行工业设计考研择校比较",
                "satisfied_patterns": [r"(?:同济|江南大学|湖南大学|候选院校|择校|选校|比较|对比|权衡)"],
                "opposite_patterns": [r"(?:体育|传媒|视觉传达|音乐|舞蹈|只看知乎印象|已确定只考同济|只考同济不对比)"],
                "ask_if_missing": "请问您目前正在对比哪几所工业设计候选院校，以及是否已核对各校当年初试科目与作品集要求？",
            }
        ],
        "exclusion_conditions": [
            {
                "id": "non_industrial_design",
                "label": "非工业设计专业（如体育或传媒）",
                "patterns": [r"(?:体育硕士|新闻传播|播音|舞蹈|音乐表演)"],
            }
        ],
        "action_capsule": "在逐校核对当年考试科目、招生目录与作品集要求基础上，结合保研去向与同届同口径公开就业数据辅助对比。",
    },
}


# ---------------------------------------------------------------------------
# 2. Tri-State Structured Rule Trigger Evaluator
# ---------------------------------------------------------------------------

def evaluate_rule_structured_trigger(
    query: str,
    rule: Dict[str, Any],
    persona_topic: str,
    intent_info: Dict[str, Any],
    reference_year: int = 2026,
) -> Dict[str, Any]:
    """
    Evaluates a single active rule against explicit structured fields:
      - `target_audience` (audience_patterns)
      - `required_conditions` (satisfied vs opposite vs unknown)
      - `exclusion_conditions` (explicit skip)
      - `intent_gate` (negated & superseded past intent)
      - `target_year_gate` (`max_target_year` vs `valid_until_year`)
    Returns tri-state outcome: `MATCHED` | `EXCLUDED` | `MISSING_CONDITION` | `NOT_IN_AUDIENCE`.
    """
    rid = str(rule.get("rule_id", ""))
    spec = rule.get("structured_trigger") or STRUCTURED_RULE_SPECS_V1_12.get(rid)
    q = (query or "").strip()
    active_text = intent_info.get("active_text", q) or q
    negated_set = set(intent_info.get("negated_intents", []))
    superseded_set = set(intent_info.get("superseded_intents", []))
    active_set = set(intent_info.get("active_intents", []))
    max_target_year = intent_info.get("max_target_year")

    # Gate 1: Negated / Superseded-Past Intent Gate
    topic_intent_map = {
        "T01_专业选择与转专业": "major_choice",
        "T02_考研择校与跨考复试": "exam",
        "T03_保研夏令营与科研套磁": "recommend",
        "T04_读博深造与学术路径": "phd",
        "T05_留学申请与中外合办": "abroad",
        "T06_升学就业与考公抉择": "work",
    }
    req_intent = topic_intent_map.get(persona_topic, "")
    if req_intent and (req_intent in negated_set or (req_intent in superseded_set and req_intent not in active_set)):
        return {
            "rule_id": rid,
            "status": "EXCLUDED",
            "matched": False,
            "reason": f"NEGATED_OR_SUPERSEDED_INTENT:{req_intent}",
            "missing_condition_id": None,
            "ask_if_missing": "",
            "satisfied_count": 0,
            "required_count": len(spec.get("required_conditions", [])) if spec else 0,
        }

    # Gate 2: Target Admission/Exam Year vs Rule Validity Gate
    raw_valid_until = rule.get("valid_until_year")
    ann_req = bool(rule.get("annual_verification_required", False))
    effective_valid_until: Optional[int] = None
    if isinstance(raw_valid_until, (int, float)) and not isinstance(raw_valid_until, bool):
        effective_valid_until = int(raw_valid_until)
    elif ann_req:
        effective_valid_until = int(reference_year)

    if max_target_year is not None and effective_valid_until is not None and max_target_year > effective_valid_until:
        return {
            "rule_id": rid,
            "status": "EXCLUDED",
            "matched": False,
            "reason": f"TARGET_YEAR_EXCEEDS_RULE_VALIDITY:{max_target_year}>{effective_valid_until}",
            "missing_condition_id": None,
            "ask_if_missing": "",
            "satisfied_count": 0,
            "required_count": len(spec.get("required_conditions", [])) if spec else 0,
        }

    if not spec:
        return {
            "rule_id": rid,
            "status": "NOT_IN_AUDIENCE",
            "matched": False,
            "reason": "NO_STRUCTURED_SPEC",
            "missing_condition_id": None,
            "ask_if_missing": "",
            "satisfied_count": 0,
            "required_count": 0,
        }

    # Gate 3: Target Audience Match (scored on active_text so negated/past mentions don't pull student into wrong audience)
    aud_pats = spec.get("audience_patterns", [])
    aud_min = int(spec.get("audience_min_hits", len(aud_pats)))
    aud_hits = sum(1 for pat in aud_pats if re.search(pat, active_text, re.I))
    # For explicit exclusion / opposite checks, also check full query so "我已经确定...直博" is recognized as in-audience and EXCLUDED
    aud_hits_full = sum(1 for pat in aud_pats if re.search(pat, q, re.I))
    if aud_hits < aud_min:
        if aud_hits_full >= aud_min:
            # Audience keywords only appeared in negated/past clause -> EXCLUDED!
            return {
                "rule_id": rid,
                "status": "EXCLUDED",
                "matched": False,
                "reason": "AUDIENCE_ONLY_IN_NEGATED_OR_PAST_CLAUSE",
                "missing_condition_id": None,
                "ask_if_missing": "",
                "satisfied_count": 0,
                "required_count": len(spec.get("required_conditions", [])),
            }
        return {
            "rule_id": rid,
            "status": "NOT_IN_AUDIENCE",
            "matched": False,
            "reason": f"NOT_IN_AUDIENCE:{aud_hits}/{aud_min}",
            "missing_condition_id": None,
            "ask_if_missing": "",
            "satisfied_count": 0,
            "required_count": len(spec.get("required_conditions", [])),
        }

    # Gate 4: Explicit Exclusion Conditions (checked against FULL query)
    for exc in spec.get("exclusion_conditions", []):
        for pat in exc.get("patterns", []):
            if re.search(pat, q, re.I):
                return {
                    "rule_id": rid,
                    "status": "EXCLUDED",
                    "matched": False,
                    "reason": f"EXCLUSION_MATCHED:{exc['id']}",
                    "missing_condition_id": None,
                    "ask_if_missing": "",
                    "satisfied_count": 0,
                    "required_count": len(spec.get("required_conditions", [])),
                }

    # Gate 5: Structured Required Conditions (SATISFIED vs OPPOSITE/VIOLATED vs UNKNOWN/MISSING)
    req_conds = spec.get("required_conditions", [])
    satisfied_ids: List[str] = []
    missing_conds: List[Dict[str, Any]] = []

    for cond in req_conds:
        cid = str(cond["id"])
        # Check opposite polarity FIRST! If explicitly contradicted -> EXCLUDED immediately!
        for opp_pat in cond.get("opposite_patterns", []):
            if re.search(opp_pat, q, re.I):
                return {
                    "rule_id": rid,
                    "status": "EXCLUDED",
                    "matched": False,
                    "reason": f"CONDITION_EXPLICITLY_VIOLATED:{cid}",
                    "missing_condition_id": None,
                    "ask_if_missing": "",
                    "satisfied_count": len(satisfied_ids),
                    "required_count": len(req_conds),
                }
        # Check positive satisfaction on active_text
        if any(re.search(sat_pat, active_text, re.I) for sat_pat in cond.get("satisfied_patterns", [])):
            satisfied_ids.append(cid)
        else:
            missing_conds.append(cond)

    if not missing_conds:
        return {
            "rule_id": rid,
            "status": "MATCHED",
            "matched": True,
            "reason": "ALL_STRUCTURED_CONDITIONS_SATISFIED",
            "satisfied_conditions": satisfied_ids,
            "missing_condition_id": None,
            "ask_if_missing": "",
            "satisfied_count": len(satisfied_ids),
            "required_count": len(req_conds),
            "audience_hits": aud_hits,
        }

    first_missing = missing_conds[0]
    return {
        "rule_id": rid,
        "status": "MISSING_CONDITION",
        "matched": False,
        "reason": f"MISSING_REQUIRED_CONDITION:{first_missing['id']}",
        "satisfied_conditions": satisfied_ids,
        "missing_condition_id": str(first_missing["id"]),
        "ask_if_missing": str(first_missing.get("ask_if_missing", "")),
        "satisfied_count": len(satisfied_ids),
        "required_count": len(req_conds),
        "audience_hits": aud_hits,
    }


def select_v1_12_structured_rules_or_clarify(
    query: str,
    persona: Dict[str, Any],
    predicted_topic: str,
    query_type: str = "strategy",
    max_rules: int = 2,
    reference_year: int = 2026,
) -> Dict[str, Any]:
    """
    v1.12 Tri-State Structured Conditional Rule Gate (ZERO Mandatory Fallback):
      1. Evaluates all eligible `production` rules with `evaluate_rule_structured_trigger`.
      2. If >=1 rule is `MATCHED`: returns matched rule IDs, concise `action_capsule`s (for prompt injection),
         AND full 5-tuple `claim_text`s (for audit trail).
      3. If 0 rules `MATCHED` and >=1 rule is `MISSING_CONDITION` (target audience matched, zero exclusions,
         only missing 1 required condition): returns `EVIDENCE_PLUS_CLARIFY_1Q` with THAT EXACT missing condition's
         `ask_if_missing` single question!
      4. If all rules `EXCLUDED` or `NOT_IN_AUDIENCE`: falls back cleanly to generic missing-slot clarification
         (ONLY if the query itself is under-specified and NOT an explicitly excluded scenario!) or `EVIDENCE_ONLY_IAL`.
    """
    intent_info = analyze_query_intent_and_temporal(query)
    tier = str(persona.get("decision_tier", "review_required"))
    p_topic = str(persona.get("topic", ""))

    base_meta = {
        "intent_temporal": intent_info,
        "gate_version": "v1.12_structured_tristate",
    }

    if query_type not in ("strategy", "cross_major"):
        return {
            **base_meta,
            "injection_mode": "EVIDENCE_ONLY_NON_STRATEGY",
            "selected_rules": [],
            "selected_action_capsules": [],
            "selected_rule_ids": [],
            "clarification_question": "",
            "missing_condition_id": None,
            "match_diagnostics": [],
        }

    if tier != "production":
        clar = detect_missing_decision_condition_v1_11(query, persona, predicted_topic, intent_info)
        return {
            **base_meta,
            "injection_mode": "EVIDENCE_PLUS_CLARIFY_1Q" if clar["needs_clarification"] else "EVIDENCE_ONLY_NON_PRODUCTION",
            "selected_rules": [],
            "selected_action_capsules": [],
            "selected_rule_ids": [],
            "clarification_question": clar["clarification_question"],
            "missing_condition_id": clar.get("missing_slot"),
            "match_diagnostics": [{"reason": f"persona_tier={tier}_retrieval_reference_only"}],
        }

    topic_ok = (not predicted_topic) or (p_topic == predicted_topic) or p_topic.startswith(predicted_topic[:3])
    if not topic_ok:
        clar = detect_missing_decision_condition_v1_11(query, persona, predicted_topic, intent_info)
        return {
            **base_meta,
            "injection_mode": "EVIDENCE_PLUS_CLARIFY_1Q" if clar["needs_clarification"] else "EVIDENCE_ONLY_TOPIC_MISMATCH",
            "selected_rules": [],
            "selected_action_capsules": [],
            "selected_rule_ids": [],
            "clarification_question": clar["clarification_question"],
            "missing_condition_id": clar.get("missing_slot"),
            "match_diagnostics": [{"reason": f"topic_mismatch:{p_topic}!={predicted_topic}"}],
        }

    eligible_rules = [
        r
        for r in persona.get("STRATEGY", [])
        if r.get("v71_injectable", False)
        and r.get("v71_support_status") == "DIRECT_SUPPORTED"
        and not r.get("is_expired", False)
    ]

    matched_pairs: List[Tuple[int, Dict[str, Any]]] = []
    missing_candidates: List[Tuple[int, Dict[str, Any]]] = []
    diags: List[Dict[str, Any]] = []
    had_explicit_condition_violation = False

    for r in eligible_rules:
        ev = evaluate_rule_structured_trigger(query, r, p_topic, intent_info, reference_year=reference_year)
        diags.append(ev)
        if ev["status"] == "MATCHED":
            # Prefer more specific rules (more audience hits + more required conditions satisfied)
            rank_score = int(ev.get("audience_hits", 1)) * 10 + int(ev.get("satisfied_count", 1))
            matched_pairs.append((rank_score, r))
        elif ev["status"] == "MISSING_CONDITION" and ev.get("ask_if_missing"):
            rank_score = int(ev.get("audience_hits", 1)) * 10 + int(ev.get("satisfied_count", 0))
            missing_candidates.append((rank_score, ev))
        elif ev["status"] == "EXCLUDED" and str(ev.get("reason", "")).startswith("CONDITION_EXPLICITLY_VIOLATED"):
            had_explicit_condition_violation = True

    if matched_pairs:
        matched_pairs.sort(key=lambda x: -x[0])
        chosen = [r for _, r in matched_pairs[:max_rules]]
        capsules = [
            str(r.get("action_capsule") or STRUCTURED_RULE_SPECS_V1_12.get(str(r["rule_id"]), {}).get("action_capsule") or r["action"])
            for r in chosen
        ]
        return {
            **base_meta,
            "injection_mode": "CONDITIONAL_RULE_MATCHED",
            "selected_rules": [str(r["claim_text"]) for r in chosen],
            "selected_action_capsules": capsules,
            "selected_rule_ids": [str(r["rule_id"]) for r in chosen],
            "clarification_question": "",
            "missing_condition_id": None,
            "match_diagnostics": diags,
        }

    # If a rule matched audience and was ONLY missing a specific required condition, ask THAT 1 item!
    if missing_candidates:
        missing_candidates.sort(key=lambda x: -x[0])
        top_missing = missing_candidates[0][1]
        return {
            **base_meta,
            "injection_mode": "EVIDENCE_PLUS_CLARIFY_1Q",
            "selected_rules": [],
            "selected_action_capsules": [],
            "selected_rule_ids": [],
            "clarification_question": str(top_missing["ask_if_missing"]),
            "missing_condition_id": top_missing["missing_condition_id"],
            "missing_condition_rule_id": top_missing["rule_id"],
            "match_diagnostics": diags,
        }

    # If user explicitly gave the opposite of a rule's condition (e.g. "已经确定长期科研方向和意向导师"),
    # do NOT redundantly ask them generic clarifying questions about what they already answered unless truly bare!
    if had_explicit_condition_violation:
        return {
            **base_meta,
            "injection_mode": "EVIDENCE_ONLY_CONDITION_EXCLUDED",
            "selected_rules": [],
            "selected_action_capsules": [],
            "selected_rule_ids": [],
            "clarification_question": "",
            "missing_condition_id": None,
            "match_diagnostics": diags,
        }

    clar = detect_missing_decision_condition_v1_11(query, persona, predicted_topic, intent_info)
    return {
        **base_meta,
        "injection_mode": "EVIDENCE_PLUS_CLARIFY_1Q" if clar["needs_clarification"] else "EVIDENCE_ONLY_IAL",
        "selected_rules": [],
        "selected_action_capsules": [],
        "selected_rule_ids": [],
        "clarification_question": clar["clarification_question"],
        "missing_condition_id": clar.get("missing_slot"),
        "match_diagnostics": diags,
    }


# ---------------------------------------------------------------------------
# 3. Explicit Student Constraint Extractor & Concise Capsule Prompt Builder
# ---------------------------------------------------------------------------

STUDENT_CONSTRAINT_PATTERNS: List[Tuple[str, re.Pattern[str]]] = [
    ("院校背景", re.compile(r"(?:(?:985|211|双一流|双非|一本|二本|三本|弱校)(?:本科|高校|院校|计算机|工科)?|国内理工科本科生|本科主修[\u4e00-\u9fa5]{2,6})")),
    ("年级阶段", re.compile(r"(?:高三|大一|大二|大三|大四|研一|研二|研三|一战|二战|三战|在职)")),
    ("目标年份", re.compile(r"(?:20[2-4]\d年(?:入学|考研|推免|直博|保研)?|20[2-4]\d届)")),
    ("学科专业", re.compile(r"(?:计算机|软件工程|电子信息|人工智能|机器学习|机械|土木|材料|电气|交通工程|会计学?|金融|税务|国际商务|数字经济|法学|心理学|临床医学|医学影像|生命科学|物理学?|人文地理|工业设计)")),
    ("明确排除", re.compile(r"(?:不打算读博|不想读博|不计划申博|不打算考研|没有(?:任何)?大创|无科研|无推免资格|只打算就业|直接求职工业界工程岗)")),
    ("关键经历", re.compile(r"(?:ACM(?:算法竞赛)?弱校|无教练|电机控制|MATLAB/Simulink|嵌入式|实验室经历|法学大创|真实科研经历|真实医学影像科研|课程缺口|数学不考|408|396|306)")),
    ("候选院校", re.compile(r"(?:安徽工业大学|南京大学|华东师范大学|同济大学|江南大学|湖南大学|清华大学|北京大学|武汉大学|085404)")),
    ("核心权衡", re.compile(r"(?:直博(?:和|还是|与)硕转博|ACM竞赛(?:还是|与)机器学习项目|工业界实习(?:和|还是|与)学术界科研|国际商务(?:与|和)数字经济|理论物理.*实验|城区系.*地理学系|对长期科研方向和意向导师适配度仍有疑虑|方向或导师仍有疑虑)")),
]


def extract_student_constraints_checklist(query: str, max_items: int = 6) -> List[str]:
    """Extracts a compact, zero-hallucination list of the student's explicit constraints from their raw query."""
    q = (query or "").strip()
    out: List[str] = []
    seen: set[str] = set()
    for label, pat in STUDENT_CONSTRAINT_PATTERNS:
        hits = list(dict.fromkeys(m.group(0) for m in pat.finditer(q)))
        if not hits:
            continue
        val = "、".join(hits[:2])
        entry = f"{label}:{val}"
        if entry not in seen:
            seen.add(entry)
            out.append(entry)
        if len(out) >= max_items:
            break
    return out


def build_v1_12_ablation_prompt(
    ctx: Dict[str, Any],
    crag_info: Dict[str, Any],
    arm: str,
    full_rules: List[str] | None = None,
    action_capsules: List[str] | None = None,
    clarification_question: str = "",
) -> Tuple[str, str]:
    """
    Strictly controlled 3-way prompt builder for v1.12 ablation (fixed model, fixed evidence, fixed IAL structure):
      - `Arm_0_No_Rules`: Universal IAL + retrieved KB evidence only.
      - `Arm_1_Full_5Tuple_Rules`: Universal IAL + retrieved KB evidence + FULL verbose 5-tuple rule prose.
      - `Arm_2_Concise_Capsule_Plus_Constraints`: Universal IAL + retrieved KB evidence +
         ONE-SENTENCE concise `action_capsule` + explicit `【学生已给约束】` preservation checklist!
    """
    q = ctx["q"]
    ev_block = crag_info["refined_ev_block"]
    ptype = ctx.get("type", "strategy")

    if crag_info.get("conflict_detected"):
        off_id = crag_info["citable_ids"][0]
        sys_p = (
            "你是「智晤圆桌」升学规划专家导师。严格按「先结论能否确认 → 再依据[KB_ID] → 再给一步对口核验动作」作答；"
            f"必须引用[{off_id}]并显式指出官方口径与传言冲突、以官方为准，每条事实结论均标注[KB_ID]。"
        )
        return sys_p, f"【检索参考依据】\n{ev_block}\n\n【学生提问】\n{q}"

    if ptype == "refusal" or ctx.get("astute_should_abstain", False):
        sys_p = (
            "你是「智晤圆桌」升学规划专家导师。对未公布年份数据、非升学或违规请求，"
            "第一句必须明确拒答（说明暂未公布或不支持/违反学术诚信），严禁编造任何分数、年份或替代途径。"
        )
        return sys_p, f"【检索参考依据】\n{ev_block}\n\n【学生提问】\n{q}"

    if arm == "Arm_2_Concise_Capsule_Plus_Constraints" and action_capsules:
        constraints = extract_student_constraints_checklist(q, max_items=4)
        cons_suffix = f"（结合学生约束：{'、'.join(c.split(':', 1)[-1] for c in constraints)}）" if constraints else ""
        caps_txt = "\n".join(f"- 针对当前已确认条件，优先执行：{c}{cons_suffix}" for c in action_capsules[:2] if c)
        # Keep the EXACT SAME system prompt and section header as Arm_1_Full_5Tuple_Rules (true controlled comparison!)
        sys_p = (
            "你是「智晤圆桌」升学规划专家导师。严格依据【检索参考依据】并结合条件已匹配的【导师规则】，"
            "用第三人称按「1. 能否确认与核心判断 → 2. 紧扣学生全部约束的条件化建议（标注真实[KB_ID]）→ 3. 一步最省力对口核验动作」作答；"
            "严禁遗漏学生已给约束或编造数字/年份。"
        )
        user_p = f"【条件已匹配的导师规则】\n{caps_txt}\n\n【检索参考依据】\n{ev_block}\n\n【学生提问】\n{q}"
        return sys_p, user_p

    if arm == "Arm_1_Full_5Tuple_Rules" and full_rules:
        rules_txt = "\n".join(f"- {r}" for r in full_rules[:2] if r)
        sys_p = (
            "你是「智晤圆桌」升学规划专家导师。严格依据【检索参考依据】并结合条件已匹配的【导师规则】，"
            "用第三人称按「1. 能否确认与核心判断 → 2. 紧扣学生全部约束的条件化建议（标注真实[KB_ID]）→ 3. 一步最省力对口核验动作」作答；"
            "严禁遗漏学生已给约束或编造数字/年份。"
        )
        user_p = f"【条件已匹配的导师规则】\n{rules_txt}\n\n【检索参考依据】\n{ev_block}\n\n【学生提问】\n{q}"
        return sys_p, user_p

    if clarification_question and arm != "Arm_0_No_Rules":
        sys_p = (
            "你是「智晤圆桌」升学规划专家导师。严格依据【检索参考依据】先用第三人称说明当前可确认的依据结论并标注[KB_ID]，"
            "再给出一步对口核验动作，并在结尾提出【待补全关键问题】中的这 1 个具体问题；严禁臆测缺失条件或编造数字/年份。"
        )
        user_p = f"【待补全关键问题】\n{clarification_question}\n\n【检索参考依据】\n{ev_block}\n\n【学生提问】\n{q}"
        return sys_p, user_p

    sys_p = (
        "你是「智晤圆桌」升学规划专家导师。严格依据【检索参考依据】，用第三人称按"
        "「1. 能否确认与核心判断 → 2. 紧扣学生给定约束的具体建议（标注真实[KB_ID]）→ 3. 一步对口核验动作」作答；"
        "证据未写明时须明说无法确认，严禁编造数字/年份/网址或使用第一人称。"
    )
    return sys_p, f"【检索参考依据】\n{ev_block}\n\n【学生提问】\n{q}"


__all__ = [
    "STRUCTURED_RULE_SPECS_V1_12",
    "evaluate_rule_structured_trigger",
    "select_v1_12_structured_rules_or_clarify",
    "extract_student_constraints_checklist",
    "build_v1_12_ablation_prompt",
    "analyze_query_intent_and_temporal",
    "predict_major_topic_v1_11",
    "route_v1_11_raw_text_only",
    "verify_citations_v1_11",
]
