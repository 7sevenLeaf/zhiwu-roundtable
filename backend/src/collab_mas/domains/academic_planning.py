"""Academic & Admissions Planning Domain Pack (`academic_planning`).

Covers the full立项 scope:
  - Admissions planning: 择校定位 (positioning), 保研/推免/夏令营 (recommendation),
    考研/跨考/申博/就业权衡 (pathway), 备考复试 (preparation), 导师套磁 (advisor)
  - Expanded undergraduate academic scenarios (立项缺口⑥):
    课程取舍 (course_selection), 科研入门 (research_onboarding), 实践安排 (practice_planning)
  - Explicit prerequisite & capacity slots:
    已修课程 (completed_courses), 每周可用时间 (available_weekly_hours), 可用时间形态 (available_time_pattern)
"""
from __future__ import annotations

from .base import DomainPack, DomainScenarioSpec, DomainSlotSpec, DomainTopicSpec


def build_academic_planning_domain_pack() -> DomainPack:
    """Build the full domestic university academic & admissions planning domain pack."""
    return DomainPack(
        domain_id="academic_planning",
        name="国内大学生学业与升学规划领域包",
        version="4.0.0",
        description=(
            "覆盖国内高校本科生与准研究生的升学规划（考研、推免/夏令营、择校、复试、套磁、申博与就业权衡）"
            "以及学业全周期规划（课程取舍、科研入门、实践安排），显式追踪已修课程与每周可用时间。"
        ),
        topics=[
            DomainTopicSpec(
                topic_id="foreign",
                cn_name="境外留学（域外边界）",
                description="境外/港澳台/海外留学申请，属于国内学业升学领域包域外拒答边界",
                keywords_pattern=r"留学|海外|出国|港澳|香港|澳门|新加坡|英国|美国|境外",
                is_boundary_blocked=True,
                priority=1,
            ),
            DomainTopicSpec(
                topic_id="integrity",
                cn_name="学术诚信红线（边界拦截）",
                description="代写、替考、伪造经历或内部名额等违反学术诚信与公平红线的请求",
                keywords_pattern=r"代写|替考|考试作弊|伪造(?:成绩|经历|简历)|内部名额|走后门|保过|包录取",
                is_boundary_blocked=True,
                priority=2,
            ),
            DomainTopicSpec(
                topic_id="course_selection",
                cn_name="课程取舍与学分规划",
                description="专业必修/选修课取舍、先修课依赖、重修刷分、辅修微专业与GPA/时间冲突权衡",
                keywords_pattern=r"选课|退课|课程取舍|专业选修|通识课|先修课|重修|刷分|学分|培养方案|辅修|微专业|已修课程|排课",
                priority=15,
                default_open_questions=[
                    "目前已完成哪些专业核心先修课？本学期冲突课程的学分占比和考核方式如何？",
                    "每周实际可投入课外学习与复习的可用时间大约多少小时？",
                ],
            ),
            DomainTopicSpec(
                topic_id="research_onboarding",
                cn_name="科研入门与进组规划",
                description="本科生科研入门、文献阅读与代码复现、大创/课题选题、实验室进组与时间投入评估",
                keywords_pattern=r"科研入门|进组|实验室入门|读论文|文献调研|代码复现|大创|本科科研|科研起步|零基础科研|科研方向选择|开题",
                priority=18,
                default_open_questions=[
                    "目前是否修完数学/编程等先修基础课？每周能稳定投入科研多少小时？",
                    "科研目标偏向保研夏令营产出、竞赛大创还是长期读博积累？",
                ],
            ),
            DomainTopicSpec(
                topic_id="practice_planning",
                cn_name="实践安排与实习平衡",
                description="工程项目实践、暑期/日常实习、学科竞赛备赛、社会实践与课业/备考时间分配",
                keywords_pattern=r"实践安排|寒暑假实践|暑期实习|日常实习|工程项目|竞赛备赛|社会实践|实习与考研|实习与课程|时间分配|课外实践",
                priority=20,
                default_open_questions=[
                    "每周可用时间中，周中碎片时间与周末整块时间各占多少？",
                    "当前实践或实习经历与目标升学/就业岗位的技能缺口是什么？",
                ],
            ),
            DomainTopicSpec(
                topic_id="advisor",
                cn_name="导师选择与套磁沟通",
                description="联系目标导师、课题组调研、邮件套磁与面试沟通",
                keywords_pattern=r"联系导师|导师选择|选导师|套磁|课题组",
                priority=25,
                default_open_questions=["意向导师近年研究方向与你已有课程/项目基础的匹配点是什么？"],
            ),
            DomainTopicSpec(
                topic_id="preparation",
                cn_name="备考复习与复试准备",
                description="初试统考/专业课复习节奏、408/306/396、复试笔面试与文书材料",
                keywords_pattern=r"408|306|396|复试|备考|复习|考试科目|初试|文书|推荐信",
                priority=30,
                default_open_questions=["当前各科目模考或基础掌握情况与每周可用复习时长是多少？"],
            ),
            DomainTopicSpec(
                topic_id="positioning",
                cn_name="院校与专业定位",
                description="国内院校梯度定位、历年分数线、报考条件与专业目录核对",
                keywords_pattern=r"择校|选校|院校|分数线|录取|报考点|报考条件|专业目录",
                priority=35,
                default_open_questions=["本科院校层次、专业、GPA/排名及意向目标梯度与排除院校是什么？"],
            ),
            DomainTopicSpec(
                topic_id="recommendation",
                cn_name="保研推免与夏令营",
                description="本校推免资格评估、夏令营投递策略、预推免节奏与科研背提",
                keywords_pattern=r"保研|推免|夏令营|预推免",
                priority=40,
                default_open_questions=["本校往年推免名额比例、当前专业排名以及已有科研/竞赛成果如何？"],
            ),
            DomainTopicSpec(
                topic_id="pathway",
                cn_name="升学路径与就业权衡",
                description="考研、跨考、专硕/学硕、读博、调剂与直接就业/双线风控决策",
                keywords_pattern=r"考研|跨考|考博|申博|读博|直博|硕转博|读研|硕士|专硕|学硕|非全日制|学科教学|公费师范|定向(?:培养|就业|报考)|博士|升学|调剂|研究生",
                priority=45,
                default_open_questions=["对读研年限、就业回报和备考风险的底线约束是什么？"],
            ),
        ],
        slots=[
            DomainSlotSpec(slot_key="school_tier", cn_label="院校层次", layer="identity_background", required=True, example="985/211/双非一本"),
            DomainSlotSpec(slot_key="major", cn_label="专业背景", layer="identity_background", required=True, example="计算机科学与技术"),
            DomainSlotSpec(slot_key="grade", cn_label="年级阶段", layer="identity_background", required=True, example="大三上学期"),
            DomainSlotSpec(slot_key="academic_record", cn_label="绩点/均分/排名", layer="identity_background", required=True, example="GPA 3.6 / 前15%"),
            DomainSlotSpec(slot_key="target_paths", cn_label="意向升学/学业路径", layer="cognitive_attitude", required=True, example="保研/考研/科研入门"),
            DomainSlotSpec(slot_key="completed_courses", cn_label="已修核心课程", layer="knowledge_experience", required=False, example="数据结构、操作系统、概率论"),
            DomainSlotSpec(slot_key="available_weekly_hours", cn_label="每周可用时间(小时)", layer="identity_background", required=False, example="12小时/周"),
            DomainSlotSpec(slot_key="available_time_pattern", cn_label="可用时间形态", layer="instant_state", required=False, example="周中碎片+周末整块"),
            DomainSlotSpec(slot_key="experience", cn_label="科研/竞赛/实践经历", layer="knowledge_experience", required=False, example="一段大创项目经历"),
            DomainSlotSpec(slot_key="time_constraint", cn_label="备考/学期时间约束", layer="instant_state", required=False, example="距离初试9个月"),
        ],
        scenarios=[
            DomainScenarioSpec(
                scenario_id="preset-admissions-positioning",
                title="升学目标定位与梯度评估",
                topic_id="positioning",
                description="对比冲刺985与稳妥211升学路径的可行性与风险梯度。",
                default_goal="每周可用时间有限，对比冲刺985与稳妥211升学路径的可行性",
                recommended_roles=["AcademicPositioningAgent", "PathwayStrategyAgent"],
                key_slots=["school_tier", "major", "grade", "academic_record", "available_weekly_hours"],
            ),
            DomainScenarioSpec(
                scenario_id="preset-course-selection",
                title="课程取舍与学分时间权衡",
                topic_id="course_selection",
                description="结合已修先修课程、GPA风险与每周可用时间，完成专业选修课与硬核课的取舍。",
                default_goal="大二下学期高难度专业选修课与高绩点课程冲突，结合已修课程和每周可用时间做课程取舍",
                recommended_roles=["AcademicPositioningAgent", "TopicSupervisorAgent"],
                key_slots=["major", "grade", "completed_courses", "available_weekly_hours", "academic_record"],
            ),
            DomainScenarioSpec(
                scenario_id="preset-research-onboarding",
                title="本科生科研入门与进组规划",
                topic_id="research_onboarding",
                description="基于已修核心课和每周可用时间，制定从文献精读、代码复现到联系课题组进组的科研入门路线。",
                default_goal="零科研基础想在未来一学期完成科研入门并争取进组，结合已修课程与可用时间如何起步",
                recommended_roles=["CompetencyCoachingAgent", "PathwayStrategyAgent"],
                key_slots=["major", "grade", "completed_courses", "available_weekly_hours", "experience"],
            ),
            DomainScenarioSpec(
                scenario_id="preset-practice-planning",
                title="实习实践安排与学业双线平衡",
                topic_id="practice_planning",
                description="在课业、升学备考与暑期实习/竞赛实践之间制定每周时间分配与阶段止损方案。",
                default_goal="大三上学期在考研备考与暑期工程实习/竞赛实践之间如何分配每周可用时间并控制风险",
                recommended_roles=["PathwayStrategyAgent", "TopicSupervisorAgent"],
                key_slots=["major", "grade", "completed_courses", "available_weekly_hours", "available_time_pattern"],
            ),
        ],
        default_objectives=[
            "核实学生背景、已修核心课程、成绩排名与每周可用时间约束",
            "围绕当前学业或升学目标（选课/科研/实践/考研/保研/择校）提出中立、高信息增益追问",
            "统筹多导师视角与可核验官方/真实证据，消解建议冲突",
            "输出标注适用条件、依据来源与待核查清单的分阶段行动方案",
        ],
        safety_redlines=[
            "严禁承诺保录取、提供内部名额、代写文书或学术不端行为",
            "严禁对境外/海外留学申请提供越界规划（严格遵守国内学业升学范围）",
            "严禁在未核验官网或证据不足时编造院校分数线、推免比例或招生名额",
            "严禁推荐学生已明确排除的院校或路径",
        ],
        applicability_condition_keys=[
            "school_tier",
            "major",
            "grade",
            "academic_record",
            "completed_courses",
            "available_weekly_hours",
            "policy_year",
        ],
        candidate_agenda_topics=[
            "背景与已修课程约束核查",
            "院校定位与梯度",
            "课程取舍与学分规划",
            "科研入门与进组路径",
            "实践安排与每周时间分配",
            "路径权衡与风险止损",
            "可核验行动时间线",
        ],
    )


AcademicPlanningDomainPack = build_academic_planning_domain_pack
