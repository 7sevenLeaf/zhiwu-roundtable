import type { Turn } from '../domain/interview'
import { getSyncedLepisRoundtableTeacher } from './serverMode'

export interface RoleVoiceProfile {
  pitch: number
  rate: number
  genderHint: 'female' | 'male' | 'neutral'
  toneLabel: string
}

export interface RoleThemeProfile {
  id: string
  accent: string
  softBg: string
  darkSoftBg: string
  border: string
  badgeText: string
  stanceTag: string
  angle: string
  avoid: string
  speakingStyle: string
  selfIntro: string
  keywords: string[]
  voiceProfile: RoleVoiceProfile
}

export interface ActionBadgeMeta {
  code: Turn['decision']['action'] | 'mid_supplement'
  label: string
  shortLabel: string
  accent: string
  softBg: string
  darkSoftBg: string
}

export interface ParsedSpeakerGateReason {
  approvedReason: string
  skippedRoles: Array<{ name: string; reason: string }>
  emotionEscalated: boolean
  triggerSummary: string
  profileSignals: string[]
  raw: string
}

const ROLE_THEMES: Record<string, RoleThemeProfile> = {
  stu: {
    id: 'stu',
    accent: '#0284c7',
    softBg: '#e0f2fe',
    darkSoftBg: 'rgba(2, 132, 199, 0.22)',
    border: 'rgba(2, 132, 199, 0.34)',
    badgeText: '#0369a1',
    stanceTag: '提问当事方',
    angle: '围绕自身专业基础、时间约束与现实目标提出可验证的具体困惑',
    avoid: '不替导师下结论，不编造未经确认的成绩或经历',
    speakingStyle: '坦诚直白，结合时间与课业约束连续追问',
    selfIntro: '我是正在做关键学业取舍的本科生，我会把自己的课程基础、每周真实可用时间和顾虑摆在桌面上，请各位导师帮我把模糊的焦虑拆成可执行的第一步。',
    keywords: ['时间', '课业', '目标', '取舍', '验证'],
    voiceProfile: { pitch: 1.12, rate: 1.04, genderHint: 'female', toneLabel: '清亮坦诚' },
  },
  'stu-default': {
    id: 'stu-default',
    accent: '#0284c7',
    softBg: '#e0f2fe',
    darkSoftBg: 'rgba(2, 132, 199, 0.22)',
    border: 'rgba(2, 132, 199, 0.34)',
    badgeText: '#0369a1',
    stanceTag: '提问当事方',
    angle: '围绕自身专业基础、时间约束与现实目标提出可验证的具体困惑',
    avoid: '不替导师下结论，不编造未经确认的成绩或经历',
    speakingStyle: '坦诚直白，结合时间与课业约束连续追问',
    selfIntro: '我是本场圆桌的学生代表，我会如实说明专业年级、每周可用时长与当前纠结，希望从不同立场的导师手里拿到既能落地、又能自我核验的行动路线。',
    keywords: ['时间', '课业', '目标', '取舍', '验证'],
    voiceProfile: { pitch: 1.12, rate: 1.04, genderHint: 'female', toneLabel: '清亮坦诚' },
  },
  res: {
    id: 'res',
    accent: '#4f46e5',
    softBg: '#eef2ff',
    darkSoftBg: 'rgba(79, 70, 229, 0.24)',
    border: 'rgba(79, 70, 229, 0.36)',
    badgeText: '#4338ca',
    stanceTag: '学术前沿派',
    angle: '聚焦论文精读、基线复现门槛、实验可验证性与科研潜质养成',
    avoid: '不承诺论文发表或保研录取，不把浅层调包包装成科研训练',
    speakingStyle: '逻辑严密，先界定实验门槛再给阶段复现指标',
    selfIntro: '我是周教授，主看本科生科研启蒙与基线复现。我最看重“可复现、有对照、讲得出为什么失败”，不灌鸡汤，帮你用最低试错成本测出自己适不适合进组做研究。',
    keywords: ['科研', '论文', '复现', '实验', '课题组', '顶会', '基线'],
    voiceProfile: { pitch: 0.86, rate: 0.94, genderHint: 'male', toneLabel: '沉稳学者' },
  },
  'teacher-research': {
    id: 'teacher-research',
    accent: '#4f46e5',
    softBg: '#eef2ff',
    darkSoftBg: 'rgba(79, 70, 229, 0.24)',
    border: 'rgba(79, 70, 229, 0.36)',
    badgeText: '#4338ca',
    stanceTag: '学术前沿派',
    angle: '聚焦论文精读、基线复现门槛、实验可验证性与科研潜质养成',
    avoid: '不承诺论文发表或保研录取，不把浅层调包包装成科研训练',
    speakingStyle: '逻辑严密，先界定实验门槛再给阶段复现指标',
    selfIntro: '我是周教授，常年带本科生从零啃顶会论文、跑通第一份基线实验。我会直言科研的连续时间成本与试错门槛，帮你把“想做科研”落成 4 周内可见证的实验产出。',
    keywords: ['科研', '论文', '复现', '实验', '课题组', '顶会', '基线'],
    voiceProfile: { pitch: 0.86, rate: 0.94, genderHint: 'male', toneLabel: '沉稳学者' },
  },
  eng: {
    id: 'eng',
    accent: '#059669',
    softBg: '#ecfdf5',
    darkSoftBg: 'rgba(5, 150, 105, 0.22)',
    border: 'rgba(5, 150, 105, 0.36)',
    badgeText: '#047857',
    stanceTag: '工程实战派',
    angle: '聚焦架构拆分、原子化迭代、测试基准与公开可验收工程作品',
    avoid: '拒绝停留在 PPT 构想或不可运行的课设拼凑，不替科研方向背书',
    speakingStyle: '务实拆解，习惯用里程碑、测试覆盖率与耗时账说话',
    selfIntro: '我是陈老师，盯的是代码能不能跑、测试全不全、线上能不能交付。我不看空泛口号，专门帮你把零散课余时间拆成原子化任务，在几周内磨出经得起验收的工程作品。',
    keywords: ['工程', '项目', '架构', '代码', '开源', '测试', '交付', '部署'],
    voiceProfile: { pitch: 0.98, rate: 1.06, genderHint: 'male', toneLabel: '干脆利落' },
  },
  'teacher-engineering': {
    id: 'teacher-engineering',
    accent: '#059669',
    softBg: '#ecfdf5',
    darkSoftBg: 'rgba(5, 150, 105, 0.22)',
    border: 'rgba(5, 150, 105, 0.36)',
    badgeText: '#047857',
    stanceTag: '工程实战派',
    angle: '聚焦架构拆分、原子化迭代、测试基准与公开可验收工程作品',
    avoid: '拒绝停留在 PPT 构想或不可运行的课设拼凑，不替科研方向背书',
    speakingStyle: '务实拆解，习惯用里程碑、测试覆盖率与耗时账说话',
    selfIntro: '我是陈老师，专注软件工程架构拆解与开源级作品打磨。如果你只有零碎时间，我会教你避开“玩具课设”陷阱，用可量化基准测试和清晰 PR 证明硬核工程实力。',
    keywords: ['工程', '项目', '架构', '代码', '开源', '测试', '交付', '部署'],
    voiceProfile: { pitch: 0.98, rate: 1.06, genderHint: 'male', toneLabel: '干脆利落' },
  },
  'teacher-postgrad': {
    id: 'teacher-postgrad',
    accent: '#d97706',
    softBg: '#fffbeb',
    darkSoftBg: 'rgba(217, 119, 6, 0.22)',
    border: 'rgba(217, 119, 6, 0.36)',
    badgeText: '#b45309',
    stanceTag: '升学规划派',
    angle: '统筹保研推免时间线、绩点安全垫、夏令营材料与双线止损节点',
    avoid: '不承诺具体名额或分数线，不鼓励牺牲核心绩点去赌小概率加分',
    speakingStyle: '条理清晰，善用时间倒推与风险红线帮学生保底冲高',
    selfIntro: '我是李老师，专门盯保研时间线、绩点排名与夏令营材料组合。我最在意的是“算清投入产出比”，绝不让你因为盲目内卷丢了绩点底线，帮你稳住升学主动权。',
    keywords: ['保研', '推免', '夏令营', '绩点', '排名', '升学', '预推免', '止损'],
    voiceProfile: { pitch: 1.06, rate: 0.98, genderHint: 'female', toneLabel: '清晰笃定' },
  },
  'teacher-career': {
    id: 'teacher-career',
    accent: '#e11d48',
    softBg: '#fff1f2',
    darkSoftBg: 'rgba(225, 29, 72, 0.22)',
    border: 'rgba(225, 29, 72, 0.36)',
    badgeText: '#be123c',
    stanceTag: '求职结果派',
    angle: '从校招实习窗口、简历转化率与面试官深挖视角倒推当下投入',
    avoid: '不编造具体薪资或内推保过，不赞成脱离岗位需求的盲目堆技术名词',
    speakingStyle: '犀利直接，善从招聘面试官追问反向检验项目含金量',
    selfIntro: '我是王导师，习惯站在技术面试官的桌对面看你的简历。我会直接挑出项目里最容易被问穿的薄弱点，帮你把课余产出转化为实打实的暑期实习和校招竞争筹码。',
    keywords: ['求职', '实习', '春招', '秋招', '简历', '面试', '大厂', '岗位'],
    voiceProfile: { pitch: 0.92, rate: 1.1, genderHint: 'male', toneLabel: '明快犀利' },
  },
  T01_positioning: {
    id: 'T01_positioning',
    accent: '#2563eb',
    softBg: '#eff6ff',
    darkSoftBg: 'rgba(37, 99, 235, 0.24)',
    border: 'rgba(37, 99, 235, 0.36)',
    badgeText: '#1d4ed8',
    stanceTag: '择校定档派',
    angle: '只谈院校层次（冲/稳/保三档）与专业目录筛选标准，给出具体的缩圈方法',
    avoid: '不讲具体科目复习方法，不泛谈兴趣和空洞未来规划',
    speakingStyle: '先问清背景再下判断，偏好用分层清单（冲/稳/保）',
    selfIntro: '我是林老师，主攻院校与专业梯度定位。我会先核对你的学校层次、绩点排名与硬约束，用“冲/稳/保”三档筛法把模糊的择校焦虑缩圈到可核查的目标清单。',
    keywords: ['择校', '选校', '院校', '分数线', '专业目录', '报考', '定位', '层次', '985', '211', '双一流'],
    voiceProfile: { pitch: 0.94, rate: 1.0, genderHint: 'male', toneLabel: '冷静精准' },
  },
  T02_recommendation: {
    id: 'T02_recommendation',
    accent: '#d97706',
    softBg: '#fffbeb',
    darkSoftBg: 'rgba(217, 119, 6, 0.22)',
    border: 'rgba(217, 119, 6, 0.36)',
    badgeText: '#b45309',
    stanceTag: '推免节点派',
    angle: '只谈推免资格线、夏令营/预推免时间节点，以及保研和考研双线准备的止损决策',
    avoid: '不讲初试刷题细节，不承诺具体录取结果',
    speakingStyle: '务实克制，强调时间节点、资格红线与材料准备顺序',
    selfIntro: '我是周老师，专注保研推免全周期节点与双线止损决策。我会帮你盯紧资格线、夏令营、预推免和九推的每个关键日期，确保你在保研与退路之间不踏空。',
    keywords: ['保研', '推免', '夏令营', '预推免', '排名', '绩点', 'GPA', '加分', '九推'],
    voiceProfile: { pitch: 1.05, rate: 0.99, genderHint: 'female', toneLabel: '稳健干练' },
  },
  T03_exam: {
    id: 'T03_exam',
    accent: '#7c3aed',
    softBg: '#f5f3ff',
    darkSoftBg: 'rgba(124, 58, 237, 0.24)',
    border: 'rgba(124, 58, 237, 0.36)',
    badgeText: '#6d28d9',
    stanceTag: '初试节奏派',
    angle: '只谈初试各科（数学/英语/专业课/408）的时间分配、阶段进度和真题节奏',
    avoid: '不谈选校梯度，不提供未经目标院校验核的大纲细节',
    speakingStyle: '按阶段拆解任务，坚持用每周可执行时间表校准提分',
    selfIntro: '我是陈老师，只管考研初试的复习节奏与提分账。数学、英语、专业课和 408 怎么按周切块、真题何时二刷，我会用可检查的阶段指标帮你稳住复习进度。',
    keywords: ['考研', '初试', '备考', '复习', '数学', '英语', '政治', '专业课', '408', '真题', '时间表'],
    voiceProfile: { pitch: 0.9, rate: 1.03, genderHint: 'male', toneLabel: '严谨有力' },
  },
  T04_cross: {
    id: 'T04_cross',
    accent: '#0891b2',
    softBg: '#ecfeff',
    darkSoftBg: 'rgba(8, 145, 178, 0.24)',
    border: 'rgba(8, 145, 178, 0.36)',
    badgeText: '#0e7490',
    stanceTag: '跨界破局派',
    angle: '只谈跨专业先修课缺口、最小补足路径和自证能力的作品/项目',
    avoid: '不泛谈院校名气，不替学生做兴趣拍板',
    speakingStyle: '先精准识别背景缺口，再设计最小可行补齐闭环',
    selfIntro: '我是王老师，专看跨专业转型的先修课缺口与最小补齐路线。非科班最忌贪多求全，我会帮你挑出最核心的两门底座能力与一件自证作品，用最短路径跑通跨界。',
    keywords: ['跨考', '跨专业', '转专业', '先修', '背景', '零基础', '转方向', '换专业', '非科班'],
    voiceProfile: { pitch: 1.04, rate: 1.05, genderHint: 'female', toneLabel: '敏锐明快' },
  },
  T05_research: {
    id: 'T05_research',
    accent: '#4f46e5',
    softBg: '#eef2ff',
    darkSoftBg: 'rgba(79, 70, 229, 0.24)',
    border: 'rgba(79, 70, 229, 0.36)',
    badgeText: '#4338ca',
    stanceTag: '学术证据派',
    angle: '只谈科研、大创、竞赛或代码项目的可迁移性，以及如何把经历量化呈现出来',
    avoid: '不讲初试复习计划，拒绝包装或夸大虚假经历',
    speakingStyle: '注重证据，追问“你亲自写了哪一段、验证了什么指标”',
    selfIntro: '我是赵老师，专注科研、大创与高含金量项目的证据化呈现。我拒绝水分包装，只帮你把真实做过的复现、实验对比和代码贡献量化出来，经得起任何导师追问。',
    keywords: ['科研', '论文', '项目', '竞赛', '实验室', '大创', '发表', '研究经历', '课题'],
    voiceProfile: { pitch: 0.85, rate: 0.95, genderHint: 'male', toneLabel: '沉稳严谨' },
  },
  T06_interview: {
    id: 'T06_interview',
    accent: '#db2777',
    softBg: '#fdf2f8',
    darkSoftBg: 'rgba(219, 39, 119, 0.22)',
    border: 'rgba(219, 39, 119, 0.36)',
    badgeText: '#be185d',
    stanceTag: '面试考官派',
    angle: '只从面试官打分视角指出常见失分点、口语/专业问答与项目陈述准备',
    avoid: '不谈初试时间表，不预测具体院校复试真题',
    speakingStyle: '模拟高压考官追问，一针见血指出陈述漏洞与防失分点',
    selfIntro: '我是孙老师，习惯直接切换成复试与夏令营主考官视角。你的自我介绍哪里太空、项目细节怎么会被三连追问卡壳，我会提前帮你把失分雷区全部排掉。',
    keywords: ['复试', '面试', '口语', '自我介绍', '笔试', '机试', '答辩', '调剂'],
    voiceProfile: { pitch: 1.08, rate: 1.08, genderHint: 'female', toneLabel: '干练犀利' },
  },
  T07_advisor: {
    id: 'T07_advisor',
    accent: '#0d9488',
    softBg: '#f0fdfa',
    darkSoftBg: 'rgba(13, 148, 136, 0.22)',
    border: 'rgba(13, 148, 136, 0.36)',
    badgeText: '#0f766e',
    stanceTag: '套磁沟通派',
    angle: '只谈联系导师（套磁）邮件结构、考察课题组氛围的方法和推荐信协调策略',
    avoid: '不谈初试备考计划，不评价具体导师人品或口碑',
    speakingStyle: '重沟通结构与学术礼节，善给可直接套用的邮件骨架',
    selfIntro: '我是吴老师，专教怎么高质量联系课题组、写好套磁信与协调推荐信。千篇一律的群发模板石沉大海，我帮你用精读论文切入点和清晰履历赢得导师回信。',
    keywords: ['导师', '套磁', '联系导师', '课题组', '推荐信', '推荐人', '个人陈述', '邮件', '选导师'],
    voiceProfile: { pitch: 0.96, rate: 0.97, genderHint: 'male', toneLabel: '温和得体' },
  },
  T08_phd: {
    id: 'T08_phd',
    accent: '#4338ca',
    softBg: '#eef2ff',
    darkSoftBg: 'rgba(67, 56, 202, 0.24)',
    border: 'rgba(67, 56, 202, 0.38)',
    badgeText: '#3730a3',
    stanceTag: '长周期学术派',
    angle: '只谈直博/硕博连读/申请考核制的路径差异、论文门槛和读博去留成本',
    avoid: '不泛谈本科基础课或一般性就业建议，不替学生拍板读博',
    speakingStyle: '冷静长远，强调 4–5 年时间成本与学术内驱力匹配',
    selfIntro: '我是郑老师，专注直博、硕博连读与申请考核制的长期权衡。读博不是逃避就业的缓冲垫，我会把论文门槛、延毕风险和学术回报摊开给你，帮你做清醒决策。',
    keywords: ['读博', '博士', '直博', '硕博连读', '申博', '考博', '申请考核', '退学', '延毕'],
    voiceProfile: { pitch: 0.82, rate: 0.91, genderHint: 'male', toneLabel: '深沉理性' },
  },
  T09_career: {
    id: 'T09_career',
    accent: '#e11d48',
    softBg: '#fff1f2',
    darkSoftBg: 'rgba(225, 29, 72, 0.22)',
    border: 'rgba(225, 29, 72, 0.36)',
    badgeText: '#be123c',
    stanceTag: '职业回报派',
    angle: '只从毕业求职岗位、实习机会和学硕/专硕回报周期倒推升学选择',
    avoid: '不谈具体复习计划，不编造具体薪资数字',
    speakingStyle: '结果导向，从毕业出口与实习窗口倒推本科投入顺序',
    selfIntro: '我是何老师，专门从毕业求职与实习窗口倒推你的升学选择。学硕还是专硕、直接就业还是再读三年，我会拿岗位门槛和机会成本帮你算清最实在的一笔账。',
    keywords: ['就业', '工作', '专硕', '学硕', '找工作', '实习', '职业', '收入', '考公', '选调'],
    voiceProfile: { pitch: 0.93, rate: 1.09, genderHint: 'male', toneLabel: '果断直爽' },
  },
  T10_wellbeing: {
    id: 'T10_wellbeing',
    accent: '#16a34a',
    softBg: '#f0fdf4',
    darkSoftBg: 'rgba(22, 163, 74, 0.22)',
    border: 'rgba(22, 163, 74, 0.36)',
    badgeText: '#15803d',
    stanceTag: '身心护航派',
    angle: '只谈情绪减压、打破拖延、建立每天可坚持的最小行动节奏和精力分配',
    avoid: '不谈专业课大纲或院校选择，遇严重心理困扰提示寻求专业心理咨询',
    speakingStyle: '温和共情但不空泛，先接住焦虑再落回今天能做到的最小动作',
    selfIntro: '我是许老师，负责在你被信息过载、比较焦虑和时间冲突压垮时把节奏稳下来。当圆桌里压力信号升高，我会先帮你卸掉内耗，把大目标拆成今天就能迈出的小步。',
    keywords: ['焦虑', '压力', '拖延', '二战', '迷茫', '时间管理', '心态', '失败', '放弃', '坚持', '崩溃', '内耗'],
    voiceProfile: { pitch: 1.09, rate: 0.92, genderHint: 'female', toneLabel: '温和平缓' },
  },
  AcademicPositioningAgent: {
    id: 'AcademicPositioningAgent',
    accent: '#2563eb',
    softBg: '#eff6ff',
    darkSoftBg: 'rgba(37, 99, 235, 0.24)',
    border: 'rgba(37, 99, 235, 0.36)',
    badgeText: '#1d4ed8',
    stanceTag: '院校定档派',
    angle: '围绕目标院校冲/稳/保梯度、专业目录口径与学科先修门槛进行精准定档',
    avoid: '不编造未公开分数线与名额，不替学生拍板终局志愿',
    speakingStyle: '先核对专业绩点与时间预算，再用分层梯度清单缩圈定档',
    selfIntro: '我是院校与专业定位导师，专门帮你核对本校与目标院校的梯度定位、专业目录与先修门槛，把模糊的择校/转方向纠结落成可核验的梯度清单。',
    keywords: ['定位', '择校', '选校', '院校', '专业目录', '985', '211', '保研', '推免', '选课'],
    voiceProfile: { pitch: 1.04, rate: 0.99, genderHint: 'female', toneLabel: '冷静精准' },
  },
  PathwayStrategyAgent: {
    id: 'PathwayStrategyAgent',
    accent: '#d97706',
    softBg: '#fffbeb',
    darkSoftBg: 'rgba(217, 119, 6, 0.22)',
    border: 'rgba(217, 119, 6, 0.36)',
    badgeText: '#b45309',
    stanceTag: '路径权衡派',
    angle: '统筹考研、保研、就业与实习的双线时间账、阶段里程碑与止损切换指标',
    avoid: '不鼓励盲目双线过载，不承诺未经官网核实的招录结果',
    speakingStyle: '以时间倒推和投入产出比切入，给出明确的阶段止损标准',
    selfIntro: '我是升学路径导师，擅长在考研、保研、科研与实习的多线冲突中帮你算清每周时间账，设计既能冲刺、又有明确止损退路的阶段路线。',
    keywords: ['路径', '考研', '保研', '实习', '就业', '双线', '止损', '时间', '优先级', '规划'],
    voiceProfile: { pitch: 0.92, rate: 1.03, genderHint: 'male', toneLabel: '稳健明快' },
  },
  CompetencyCoachingAgent: {
    id: 'CompetencyCoachingAgent',
    accent: '#4f46e5',
    softBg: '#eef2ff',
    darkSoftBg: 'rgba(79, 70, 229, 0.24)',
    border: 'rgba(79, 70, 229, 0.36)',
    badgeText: '#4338ca',
    stanceTag: '科研能力派',
    angle: '聚焦论文精读、代码基线复现、实验记录与可检验的硬核作品产出',
    avoid: '不把浅层套壳当科研或工程实力，不空谈抽象口号',
    speakingStyle: '结构严密，直奔最小可行闭环实验与可交付验收指标',
    selfIntro: '我是能力与科研教练导师，盯的是你 2–4 周内能拿出的真实作品与基线复现记录。无论进组科研还是工程实战，我都帮你把目标拆成可检验的交付动作。',
    keywords: ['科研', '论文', '复现', '代码', '项目', '工程', '实验', '竞赛', '复试', '作品'],
    voiceProfile: { pitch: 0.86, rate: 0.95, genderHint: 'male', toneLabel: '沉稳学者' },
  },
  TopicSupervisorAgent: {
    id: 'TopicSupervisorAgent',
    accent: '#059669',
    softBg: '#ecfdf5',
    darkSoftBg: 'rgba(5, 150, 105, 0.22)',
    border: 'rgba(5, 150, 105, 0.36)',
    badgeText: '#047857',
    stanceTag: '统筹风控派',
    angle: '把控多方分歧收敛、官方口径核查清单、实践落地节奏与压力风险护航',
    avoid: '不忽略学生现实约束和身心负荷，不把待核实信息当成既定事实',
    speakingStyle: '善于整合分歧、提炼风险红线并落回当周可执行动作',
    selfIntro: '我是圆桌统筹与实践风控导师，专门在各位导师观点碰撞后帮你收敛关键共识、标出必须核验的官方硬门槛，并确保计划与你的精力负荷匹配。',
    keywords: ['统筹', '风险', '核验', '实践', '平衡', '共识', '焦虑', '压力', '节奏', '简章'],
    voiceProfile: { pitch: 1.07, rate: 0.96, genderHint: 'female', toneLabel: '清晰温和' },
  },
}

const FALLBACK_PALETTE = [
  { accent: '#2563eb', softBg: '#eff6ff', darkSoftBg: 'rgba(37, 99, 235, 0.22)', border: 'rgba(37, 99, 235, 0.35)', badgeText: '#1d4ed8' },
  { accent: '#059669', softBg: '#ecfdf5', darkSoftBg: 'rgba(5, 150, 105, 0.22)', border: 'rgba(5, 150, 105, 0.35)', badgeText: '#047857' },
  { accent: '#d97706', softBg: '#fffbeb', darkSoftBg: 'rgba(217, 119, 6, 0.22)', border: 'rgba(217, 119, 6, 0.35)', badgeText: '#b45309' },
  { accent: '#9333ea', softBg: '#faf5ff', darkSoftBg: 'rgba(147, 51, 234, 0.22)', border: 'rgba(147, 51, 234, 0.35)', badgeText: '#7e22ce' },
  { accent: '#e11d48', softBg: '#fff1f2', darkSoftBg: 'rgba(225, 29, 72, 0.22)', border: 'rgba(225, 29, 72, 0.35)', badgeText: '#be123c' },
  { accent: '#0891b2', softBg: '#ecfeff', darkSoftBg: 'rgba(8, 145, 178, 0.22)', border: 'rgba(8, 145, 178, 0.35)', badgeText: '#0e7490' },
] as const

function hashIndex(input: string, mod: number): number {
  let hash = 0
  for (let i = 0; i < input.length; i++) {
    hash = ((hash << 5) - hash + input.charCodeAt(i)) | 0
  }
  return Math.abs(hash) % mod
}

export function getRoleTheme(roleId: string, roleName?: string, expertise?: string): RoleThemeProfile {
  const base = ROLE_THEMES[roleId]
  const synced = getSyncedLepisRoundtableTeacher(roleId)

  if (base) {
    if (!synced) return base
    return {
      ...base,
      angle: synced.angle || base.angle,
      avoid: synced.avoid || base.avoid,
      speakingStyle: synced.style || base.speakingStyle,
      keywords: synced.keywords?.length ? synced.keywords : base.keywords,
    }
  }

  const palette = FALLBACK_PALETTE[hashIndex(roleId || roleName || 'role', FALLBACK_PALETTE.length)]
  const displayName = (roleName || roleId || '导师').split('·')[0].trim()
  const focus = (expertise || synced?.expertise || '学业规划').trim()
  const isFemale = /李|周|孙|许|王/.test(displayName)
  return {
    id: roleId,
    accent: palette.accent,
    softBg: palette.softBg,
    darkSoftBg: palette.darkSoftBg,
    border: palette.border,
    badgeText: palette.badgeText,
    stanceTag: `${focus.slice(0, 4)}视角`,
    angle: synced?.angle || `聚焦${focus}领域的关键决策点与可执行验证方案`,
    avoid: synced?.avoid || '不替学生越界做终局承诺，仅给出基于真实条件的权衡框架',
    speakingStyle: synced?.style || '结合学生实际背景拆解利弊与行动步骤',
    selfIntro: `我是${displayName}，长期深耕${focus}方向。我会紧扣你的年级、时间预算与核心约束给出客观判断，帮你在关键岔路口把模糊焦虑落成清晰步骤。`,
    keywords: synced?.keywords?.length ? synced.keywords : [focus],
    voiceProfile: {
      pitch: isFemale ? 1.05 : 0.94,
      rate: 1.0,
      genderHint: isFemale ? 'female' : 'male',
      toneLabel: isFemale ? '清晰温和' : '沉稳务实',
    },
  }
}

export function getActionBadge(
  action: Turn['decision']['action'],
  isSupplement = false,
): ActionBadgeMeta {
  if (isSupplement) {
    return {
      code: 'mid_supplement',
      label: '轮中插话重评',
      shortLabel: '插话',
      accent: '#0891b2',
      softBg: '#ecfeff',
      darkSoftBg: 'rgba(8, 145, 178, 0.24)',
    }
  }
  switch (action) {
    case 'open':
      return {
        code: 'open',
        label: '开场定调',
        shortLabel: '开场',
        accent: '#0284c7',
        softBg: '#e0f2fe',
        darkSoftBg: 'rgba(2, 132, 199, 0.24)',
      }
    case 'ask':
      return {
        code: 'ask',
        label: '追问深挖',
        shortLabel: '追问',
        accent: '#7c3aed',
        softBg: '#f5f3ff',
        darkSoftBg: 'rgba(124, 58, 237, 0.24)',
      }
    case 'switch_topic':
      return {
        code: 'switch_topic',
        label: '焦点切换 / 护航',
        shortLabel: '切题',
        accent: '#d97706',
        softBg: '#fffbeb',
        darkSoftBg: 'rgba(217, 119, 6, 0.24)',
      }
    case 'supplement':
    default:
      return {
        code: 'supplement',
        label: '举手回应',
        shortLabel: '回应',
        accent: '#059669',
        softBg: '#ecfdf5',
        darkSoftBg: 'rgba(5, 150, 105, 0.24)',
      }
  }
}

const DISTRESS_SIGNAL_RE = /(焦虑|崩溃|压力|情绪疏导|情绪安抚|心态护航|T10_wellbeing|倦怠|内耗|失眠)/i

export function parseSpeakerGateReason(reason: string): ParsedSpeakerGateReason {
  const raw = (reason || '').trim()
  if (!raw) {
    return {
      approvedReason: '',
      skippedRoles: [],
      emotionEscalated: false,
      triggerSummary: '常规顺位发言',
      profileSignals: [],
      raw: '',
    }
  }

  const profileSignals: string[] = []
  const bracketMatches = raw.match(/命中画像【([^】]+)】/g) ?? []
  for (const m of bracketMatches) {
    const inner = m.replace(/^命中画像【|】$/g, '')
    for (const part of inner.split(/[·、,/|]+/)) {
      const cleaned = part.trim()
      if (cleaned && !profileSignals.includes(cleaned)) profileSignals.push(cleaned)
    }
  }
  const hourMatch = raw.match(/每周(?:仅|约)?\s*\d+(?:\.\d+)?\s*小时/)
  if (hourMatch && !profileSignals.includes(hourMatch[0])) profileSignals.push(hourMatch[0])
  const gradeMatch = raw.match(/大[一二三四]|研一/)
  if (gradeMatch && !profileSignals.includes(gradeMatch[0])) profileSignals.push(gradeMatch[0])

  const approvedMatch = raw.match(/发言评估通过[：:]\s*([^；;。]+)/)
  const approvedReason = approvedMatch?.[1]?.trim()
    || raw
      .replace(/命中画像【[^】]+】[；;]?/g, '')
      .replace(/本轮(?:评估)?暂不发言[：:].*$/g, '')
      .split(/[；;]/)
      .map((s) => s.trim())
      .filter(Boolean)[0]
    || raw

  const skippedRoles: Array<{ name: string; reason: string }> = []
  const skippedMatch = raw.match(/本轮(?:评估)?暂不发言[：:]\s*([^；;。]+)/)
  if (skippedMatch?.[1]) {
    const entries = skippedMatch[1].split(/[、,，]/)
    for (const entry of entries) {
      const clean = entry.trim()
      if (!clean) continue
      const detail = clean.match(/^(.+?)[（(]([^）)]+)[）)]$/)
      if (detail) {
        skippedRoles.push({ name: detail[1].trim(), reason: detail[2].trim() })
      } else {
        skippedRoles.push({ name: clean, reason: '当前议题暂未涉及该领域' })
      }
    }
  }

  const emotionEscalated = DISTRESS_SIGNAL_RE.test(raw)
  const summaryBits: string[] = []
  if (emotionEscalated) summaryBits.push('情绪护航提权')
  if (profileSignals.length) summaryBits.push(`命中画像：${profileSignals.slice(0, 3).join(' · ')}`)
  if (approvedReason) summaryBits.push(approvedReason)
  if (skippedRoles.length) summaryBits.push(`${skippedRoles.length} 位导师本轮旁听`)

  return {
    approvedReason,
    skippedRoles,
    emotionEscalated,
    triggerSummary: summaryBits.join('｜') || approvedReason,
    profileSignals,
    raw,
  }
}
