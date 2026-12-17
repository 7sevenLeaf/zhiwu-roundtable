import { reactive } from 'vue'
import type { Evidence, InterviewConfig, RoleSnapshot, SessionResult, SessionSnapshot, Turn } from '../domain/interview'
import { readExport } from '../domain/validateInterview'
import plan01 from './replay/cases/plan-01.json'

export interface ReplayCase {
  title: string
  subtitle?: string
  tags?: string[]
  highlightPersona?: string
  source: {
    synthetic: true
    mode: 'replay'
    caseId: string
    caseVersion: string
  }
  snapshots: SessionSnapshot[]
  result: SessionResult
  evidence: Evidence[]
}

function buildProgressiveSnapshots(
  id: string,
  config: InterviewConfig,
  roles: RoleSnapshot[],
  turns: Turn[],
  endReason: 'turn_limit' | 'topics_resolved' = 'topics_resolved',
): SessionSnapshot[] {
  const initial: SessionSnapshot = {
    schemaVersion: '1.0',
    id,
    mode: 'replay',
    status: 'queued',
    stage: 'turn',
    version: 1,
    config,
    roles,
    progress: {
      currentTopic: null,
      coveredTopics: [],
      openQuestions: [],
      remainingTurns: config.maxTurns,
      currentRound: 0,
      completedRounds: 0,
    },
    turns: [],
    endReason: null,
    failure: null,
  }
  const progressive: SessionSnapshot[] = turns.map((_, idx) => {
    const slice = turns.slice(0, idx + 1)
    const isLast = idx === turns.length - 1
    return {
      schemaVersion: '1.0',
      id,
      mode: 'replay',
      status: isLast ? 'completed' : 'running',
      stage: isLast ? 'done' : 'turn',
      version: idx + 2,
      config,
      roles,
      progress: slice[slice.length - 1].progressAfter,
      turns: slice,
      endReason: isLast ? endReason : null,
      failure: null,
    }
  })
  return [initial, ...progressive]
}

function buildPostgradInternCase(): ReplayCase {
  const id = 'demo02'
  const config: InterviewConfig = {
    major: '计算机科学与技术',
    grade: 3,
    goal: '大三绩点前 12% 但缺少顶会论文，夏令营投递与大厂暑期实习面试完全撞期，如何制定双线优先级与止损节点',
    weeklyHours: 12,
    maxTurns: 3,
    courses: ['算法设计', '机器学习', '数据库系统', '编译原理'],
    background: '绩点排名前 12%，拿过省级程序设计竞赛二等奖，有一段校内课题组打杂经历但未署一作论文，希望保研进头部 985 专硕或拿到大厂暑期实习转正。',
    constraints: [
      '4–6 月夏令营材料、机试与暑期实习面试高度重叠',
      '大三下仍有 3 门专业限选课需要结课答辩',
      '不希望因为贪多导致保研和实习双双踏空',
    ],
  }
  const roles: RoleSnapshot[] = [
    {
      id: 'stu-default',
      type: 'student',
      name: '周同学',
      expertise: '大三计科 · 绩点前 12%',
      knowledgeBoundary: '只陈述本人绩点排名、竞赛经历、时间约束与真实顾虑',
    },
    {
      id: 'T02_recommendation',
      type: 'teacher',
      name: '周老师 · 保研推免',
      expertise: '保研推免与夏令营统筹',
      knowledgeBoundary: '不承诺任何学校的录取结果，具体推免名额以本校教务通知为准',
    },
    {
      id: 'T09_career',
      type: 'teacher',
      name: '何老师 · 就业读研权衡',
      expertise: '实习窗口与职业回报',
      knowledgeBoundary: '不给出具体薪资数字，需学生参考权威就业报告',
    },
    {
      id: 'T05_research',
      type: 'teacher',
      name: '赵老师 · 科研经历规划',
      expertise: '科研与项目证据化呈现',
      knowledgeBoundary: '不建议包装或夸大经历，只基于真实经历做规划',
    },
    {
      id: 'T06_interview',
      type: 'teacher',
      name: '孙老师 · 复试与面试',
      expertise: '夏令营与技术面试深挖',
      knowledgeBoundary: '不预测具体院校的复试题目',
    },
  ]

  const finalOpenQuestions = [
    '核对本校教务处近三年推免名额分配细则，确认 12% 排名是否稳获本校推免资格。',
    '列出目标 6–8 所 985/双一流院校往年夏令营入营门槛及机试语言要求。',
  ]

  const evidence: Evidence[] = [
    {
      id: 'd2-e1',
      status: 'available',
      exportStatus: 'available',
      label: '全国推免服务系统 · 推免时间节点与夏令营/预推免衔接说明',
      locator: '学信网推免平台 · 推免资格确认与志愿填报窗口',
      excerpt: '推免资格通常在每年 9 月由本科院校公示并在推免服务系统正式填报；高校夏令营（5–7 月）与预推免（8–9 月）是提前锁定意向导师与复试考核的关键窗口。',
      sourceUrl: 'https://yz.chsi.com.cn/tm/',
    },
    {
      id: 'd2-e2',
      status: 'available',
      exportStatus: 'available',
      label: '国家大学生就业服务平台 · 互联网研发暑期实习转正窗口参考',
      locator: '校招趋势报告 · 暑期实习招聘节奏与转正考核标准',
      excerpt: '头部科技企业暑期实习招聘集中于每年 3–5 月，实习周期多要求连续在岗 8–12 周；具备暑期实习完整项目交付经历的候选人在秋招转正与社招竞争力上优势显著。',
      sourceUrl: 'https://www.ncss.cn/',
    },
    {
      id: 'd2-e3',
      status: 'available',
      exportStatus: 'available',
      label: '教育部硕士研究生复试录取工作规范（科研与实践经历核验）',
      locator: '研招网政策专栏 · 综合面试与真实能力考察原则',
      excerpt: '复试考核坚持真实性与专业性并重，考官会针对简历列出的项目架构、算法细节与个人贡献展开多轮追问；未经本人深度参与的“挂名经历”在面试中极易失分。',
      sourceUrl: 'https://yz.chsi.com.cn/kyzx/jybzc/',
    },
    {
      id: 'd2-e4',
      status: 'restricted',
      exportStatus: 'restricted',
      label: '多所 985 计算机学院往届夏令营入营背景与机试题型复盘样本',
      locator: '资料编号 d2-e4（历届学生匿名复盘语料）；公开转载与导出授权待项目组复核',
    },
  ]

  const turns: Turn[] = [
    {
      id: 'd2-t1',
      seq: 1,
      roleId: 'stu-default',
      round: 1,
      isSupplement: false,
      topic: '夏令营与实习撞期困境',
      text: '各位老师好，我是计科大三的周同学，绩点前 12%，有省赛二等奖和一段校内实验室打杂经历但没一作论文。现在每周能投 12 小时，可 4–6 月大厂暑期实习面试跟 985 夏令营材料、机试完全撞期。我想知道该全力押宝保研，还是先拿一段大厂实习保底？',
      decision: {
        action: 'open',
        reason: '命中画像【大三·计科·绩点前12%·每周12小时·夏令营与实习撞期】；开启第 1 轮，明确双线冲突焦点。',
        evidenceIds: [],
      },
      progressAfter: {
        currentTopic: '夏令营与实习撞期困境',
        coveredTopics: ['夏令营与实习撞期困境'],
        openQuestions: ['绩点前 12% 缺论文时，夏令营与暑期实习应如何定主次？'],
        remainingTurns: 3,
        currentRound: 1,
        completedRounds: 0,
      },
      stateChanges: [
        {
          roleId: 'stu-default',
          field: '核心矛盾',
          before: '保研与实习两头犹豫',
          after: '4–6 月时间窗口刚性重叠，须明确主线与止损线',
          basisTurnId: 'd2-t1',
          evidenceIds: [],
          confidence: 1.0,
        },
      ],
    },
    {
      id: 'd2-t2',
      seq: 2,
      roleId: 'T02_recommendation',
      round: 1,
      isSupplement: false,
      topic: '保研主线与时间窗口',
      text: '你大三排前 12%，只要本校推免资格稳妥，夏令营和预推免就是一次不可逆的窗口——错过了 6–9 月就只能重新走考研。你现在缺论文并非死穴，头部 985 专硕看重的是“高绩点 + 扎实的机试代码力 + 可验证的工程/科研素养”。我建议把保研定为 70% 权重的绝对主线：4 月中旬前定好“冲 2 所、稳 4 所、保 2 所”梯度名单与个人陈述，5 月集中刷高频机试题并打磨一份拿得出手的核心项目材料。',
      decision: {
        action: 'supplement',
        reason: '命中画像【大三·绩点前12%·缺顶会论文】；发言评估通过：优先锚定推免不可逆窗口与冲稳保节奏；主智能体调度周老师；本轮评估暂不发言：孙老师（待主线明确后再拆解面试失分点）',
        evidenceIds: ['d2-e1', 'd2-e4'],
      },
      progressAfter: {
        currentTopic: '保研主线与时间窗口',
        coveredTopics: ['夏令营与实习撞期困境', '保研主线与时间窗口'],
        openQuestions: ['如果押注保研主线，放弃暑期实习会不会在硕士秋招吃亏？'],
        remainingTurns: 3,
        currentRound: 1,
        completedRounds: 0,
      },
      stateChanges: [],
    },
    {
      id: 'd2-t3',
      seq: 3,
      roleId: 'T09_career',
      round: 1,
      isSupplement: false,
      topic: '职业回报与退路反驳',
      text: '周老师站在推免视角没问题，但我得提醒你一个就业侧的现实：如果你读专硕的终极目标本来就是进大厂做研发，大三暑假这段实习其实值千金。不过“双线并行”绝不是让你同时海投 30 家公司+15 个夏令营——那样两头都会崩。更聪明的打法是把大厂实习当成“精投演练 + 备胎防线”：3–4 月只精投 3–5 家技术栈匹配、流程快的研发实习，拿到面试既能倒逼你刷通算法题（直接复用给夏令营机试！），如果 5 月中旬前拿到顶级实习 Offer 且夏令营反馈一般，你手里也有随时切回就业或先实习再冲预推免的筹码。',
      decision: {
        action: 'supplement',
        reason: '命中画像【目标头部专硕或大厂实习转正·时间冲突】；发言评估通过：从职业回报视角纠偏纯保研思路，提出算法复用与精投防线；主智能体调度何老师；本轮评估暂不发言：孙老师',
        evidenceIds: ['d2-e2'],
      },
      progressAfter: {
        currentTopic: '职业回报与退路反驳',
        coveredTopics: ['夏令营与实习撞期困境', '保研主线与时间窗口', '职业回报与退路反驳'],
        openQuestions: ['实验室打杂经历如何在无一作论文前提下转化为面试亮点？'],
        remainingTurns: 2,
        currentRound: 1,
        completedRounds: 1,
      },
      stateChanges: [],
    },
    {
      id: 'd2-t4',
      seq: 4,
      roleId: 'stu-default',
      round: 2,
      isSupplement: false,
      topic: '实验室经历真实呈现',
      text: '把算法刷题同时复用给实习面试和夏令营机试，这个思路一下子省出好多时间！但我最心虚的是那段实验室经历——我主要帮师兄清洗数据、调过几个基线脚本，既没发论文也不是核心作者，写进简历怕被导师问穿，不写又显得科研空白，该怎么处理？',
      decision: {
        action: 'ask',
        reason: '主智能体开启第 2 轮：学生抛出核心短板（实验室“打杂”经历怕被面试问穿），触发科研与面试双导师深度诊断。',
        evidenceIds: [],
      },
      progressAfter: {
        currentTopic: '实验室经历真实呈现',
        coveredTopics: ['夏令营与实习撞期困境', '保研主线与时间窗口', '职业回报与退路反驳', '实验室经历真实呈现'],
        openQuestions: ['如何在 4 周内把实验室辅助经历升级为经得起追问的个人贡献？'],
        remainingTurns: 2,
        currentRound: 2,
        completedRounds: 1,
      },
      stateChanges: [],
    },
    {
      id: 'd2-t5',
      seq: 5,
      roleId: 'T05_research',
      round: 2,
      isSupplement: false,
      topic: '拒绝挂名与真实量化',
      text: '千万别把“帮师兄洗数据”硬包装成“主导算法创新”，高校导师和面试官两句就能拆穿。真实有效的改造方式是就地深挖你亲手干过的那一块：花两周时间把当时的数据清洗流水线和基线复现脚本整理成一份严谨的实验分析报告——具体写清楚你发现了哪类脏数据噪声、清洗前后验证集指标变化了多少、你在基线复现里定位过什么边界失效案例。没有一作论文不可怕，能把一小段真实贡献讲出“问题定位→对照实验→量化结论”的完整逻辑，反而比挂名五作却一问三不知更有说服力。',
      decision: {
        action: 'supplement',
        reason: '命中画像【实验室打杂无一作·怕被问穿】；发言评估通过：由科研规划导师拆解真实贡献量化方法，严守不造假边界；主智能体调度赵老师',
        evidenceIds: ['d2-e3'],
      },
      progressAfter: {
        currentTopic: '实验室经历真实呈现',
        coveredTopics: ['夏令营与实习撞期困境', '保研主线与时间窗口', '职业回报与退路反驳', '实验室经历真实呈现', '拒绝挂名与真实量化'],
        openQuestions: ['如何应对夏令营和实习面试官针对这段经历的三连深挖？'],
        remainingTurns: 2,
        currentRound: 2,
        completedRounds: 1,
      },
      stateChanges: [],
    },
    {
      id: 'd2-t6',
      seq: 6,
      roleId: 'stu-default',
      round: 2,
      isSupplement: true,
      topic: '补充信息',
      text: '补充一个关键点：我平时写代码还行，但一到英文自我介绍或者考官连续追问底层原理就特别容易紧张卡壳，有没有快速提分又省时间的面试准备法？',
      decision: {
        action: 'supplement',
        reason: '命中画像【新增约束：面试深挖与英语口语易紧张卡壳】；学生轮中插话（不加轮数），触发面试导师优先举手回应。',
        evidenceIds: [],
      },
      progressAfter: {
        currentTopic: '补充信息',
        coveredTopics: ['夏令营与实习撞期困境', '保研主线与时间窗口', '职业回报与退路反驳', '实验室经历真实呈现', '拒绝挂名与真实量化', '补充信息'],
        openQuestions: ['如何用有限时间攻克项目三连深挖与英语自我介绍卡壳？'],
        remainingTurns: 2,
        currentRound: 2,
        completedRounds: 1,
      },
      stateChanges: [
        {
          roleId: 'stu-default',
          field: '面试风险点',
          before: '未暴露表达短板',
          after: '英文自我介绍与底层原理连续追问容易紧张卡壳',
          basisTurnId: 'd2-t6',
          evidenceIds: [],
          confidence: 0.94,
        },
      ],
    },
    {
      id: 'd2-t7',
      seq: 7,
      roleId: 'T06_interview',
      round: 2,
      isSupplement: false,
      topic: '考官三连深挖防失分',
      text: '太好了，这个问题正撞在我的专业区上！从面试官打分表来看，大三生最常丢分的不是不会背八股，而是简历上自己写的东西顶不住三连追问。紧接着赵老师说的实验分析报告，你必须为自己简历上排第一的项目准备一张“三层追问底稿”：第一层 90 秒讲清背景、你的唯一职责和量化结果；第二层预写 5 个“为什么选方案 A 不选 B”的权衡题；第三层准备 1 个真实踩坑故障及排查过程。英语口语别背长难句，写 120 词极简版自我介绍+项目概述，每天大声念两遍录音复听，两周就能彻底脱稿不卡壳。',
      decision: {
        action: 'switch_topic',
        reason: '命中画像【英文口语与原理追问卡壳】；发言评估通过：孙老师针对轮中插话立即接棒，从考官打分视角给出防失分三层底稿；本轮评估暂不发言：周老师、何老师',
        evidenceIds: ['d2-e3'],
      },
      progressAfter: {
        currentTopic: '考官三连深挖防失分',
        coveredTopics: ['夏令营与实习撞期困境', '保研主线与时间窗口', '职业回报与退路反驳', '实验室经历真实呈现', '拒绝挂名与真实量化', '补充信息', '考官三连深挖防失分'],
        openQuestions: ['每周 12 小时在 4–6 月如何排定双线节奏与 5 月底止损开关？'],
        remainingTurns: 1,
        currentRound: 2,
        completedRounds: 2,
      },
      stateChanges: [],
    },
    {
      id: 'd2-t8',
      seq: 8,
      roleId: 'stu-default',
      round: 3,
      isSupplement: false,
      topic: '12 小时分阶段止损表',
      text: '最后请周老师和何老师帮我定一张 4–6 月每周 12 小时的明确排期，以及到了 5 月底如果出现时间硬冲突，我按什么标准果断二选一？',
      decision: {
        action: 'ask',
        reason: '主智能体开启第 3 轮（终局收敛）：请规划导师把双线共识落为每周 12 小时排期与 5 月底止损开关。',
        evidenceIds: [],
      },
      progressAfter: {
        currentTopic: '12 小时分阶段止损表',
        coveredTopics: ['夏令营与实习撞期困境', '保研主线与时间窗口', '职业回报与退路反驳', '实验室经历真实呈现', '拒绝挂名与真实量化', '补充信息', '考官三连深挖防失分', '12 小时分阶段止损表'],
        openQuestions: [...finalOpenQuestions],
        remainingTurns: 1,
        currentRound: 3,
        completedRounds: 2,
      },
      stateChanges: [],
    },
    {
      id: 'd2-t9',
      seq: 9,
      roleId: 'T02_recommendation',
      round: 3,
      isSupplement: false,
      topic: '双线止损时间表',
      text: '我整合各位老师意见给你定死 12 小时双线表：每周 5 小时刷高频算法与机试真题（同时赋能实习一面和夏令营机试），4 小时打磨简历头号项目的实验对照报告与三层追问底稿，2 小时处理 8 所目标院校的夏令营材料/套磁，1 小时练 120 词英文口语录音。5 月 25 日设为硬止损闸门：若已手握 ≥2 个目标梯队夏令营入营通知，果断暂停实习投递、全力冲刺 6–7 月入营考核与预推免；若入营反馈不理想且手握优质研发实习 Offer，则先接下 8 周暑期实习补足履历，9 月再以强工程背景冲刺预推免或直接走秋招转正。',
      decision: {
        action: 'supplement',
        reason: '命中画像【大三·每周12小时·5月底硬冲突】；发言评估通过：由保研推免导师整合四位导师共识，定稿每周 12 小时分配表与 5 月 25 日止损开关，议题圆满收敛。',
        evidenceIds: ['d2-e1', 'd2-e2'],
      },
      progressAfter: {
        currentTopic: '双线止损时间表',
        coveredTopics: ['夏令营与实习撞期困境', '保研主线与时间窗口', '职业回报与退路反驳', '实验室经历真实呈现', '拒绝挂名与真实量化', '补充信息', '考官三连深挖防失分', '12 小时分阶段止损表', '双线止损时间表'],
        openQuestions: [...finalOpenQuestions],
        remainingTurns: 0,
        currentRound: 3,
        completedRounds: 3,
      },
      stateChanges: [],
    },
  ]

  const result: SessionResult = {
    sessionId: id,
    recommendations: [
      {
        id: 'd2-r1',
        roleId: 'T02_recommendation',
        turnId: 'd2-t2',
        text: '将 6–9 月不可逆的保研夏令营与预推免定为主线（占 70% 精力），4 月中旬前先按“冲 2、稳 4、保 2”锁定目标院校梯度并核对本校 12% 推免资格线。',
        conditions: ['绩点排名前 12%', '目标为头部 985 专硕'],
        kind: 'fact',
        evidenceIds: ['d2-e1', 'd2-e4'],
        pendingChecks: [finalOpenQuestions[0]],
      },
      {
        id: 'd2-r2',
        roleId: 'T09_career',
        turnId: 'd2-t3',
        text: '放弃海投，3–4 月仅精投 3–5 家技术栈匹配的大厂研发暑期实习，把每周 5 小时算法训练同时复用给实习面试与夏令营机试。',
        conditions: ['4–6 月面试与夏令营高度重叠', '希望保留大厂就业保底筹码'],
        kind: 'role_opinion',
        evidenceIds: ['d2-e2'],
        pendingChecks: [],
      },
      {
        id: 'd2-r3',
        roleId: 'T05_research',
        turnId: 'd2-t5',
        text: '严禁夸大挂名经历，用两周将实验室数据清洗与基线复现沉淀为含对照指标和边界失效分析的个人技术报告。',
        conditions: ['有实验室辅助经历但无一作论文'],
        kind: 'role_opinion',
        evidenceIds: ['d2-e3'],
        pendingChecks: [],
      },
      {
        id: 'd2-r4',
        roleId: 'T06_interview',
        turnId: 'd2-t7',
        text: '为简历头号项目准备“90 秒概述 + 5 个方案权衡 + 1 个真实排障”三层防深挖底稿，并每日跟读 120 词极简英文自述录音。',
        conditions: ['面对考官连环追问与英文自述易卡壳'],
        kind: 'role_opinion',
        evidenceIds: ['d2-e3'],
        pendingChecks: [],
      },
      {
        id: 'd2-r5',
        roleId: 'T02_recommendation',
        turnId: 'd2-t9',
        text: '设立 5 月 25 日硬止损闸门：手握 ≥2 个目标夏令营入营通知即停投实习全力冲保研；否则先借 8 周优质研发实习补强履历再战预推免/秋招。',
        conditions: ['每周稳定投入 12 小时', '避免两头贪多导致双线踏空'],
        kind: 'model_inference',
        evidenceIds: ['d2-e1', 'd2-e2'],
        pendingChecks: [...finalOpenQuestions],
      },
    ],
    openQuestions: [...finalOpenQuestions],
    evidenceIndex: evidence.map((item) => (item.status === 'available' ? { ...item } : {
      id: item.id,
      status: item.status,
      exportStatus: item.exportStatus,
      label: item.label,
      locator: item.locator,
    })),
  }

  return {
    title: '大三计科：保研夏令营与暑期实习双线博弈',
    subtitle: '4 位导师围绕时间冲突、无论文短板与考官深挖展开交锋',
    tags: ['保研', '实习', '面试防失分'],
    highlightPersona: '大三 · 计科 · 绩点前 12% · 12h/周',
    source: {
      synthetic: true,
      mode: 'replay',
      caseId: 'plan-02',
      caseVersion: 'v2-deep',
    },
    snapshots: buildProgressiveSnapshots(id, config, roles, turns, 'topics_resolved'),
    result,
    evidence,
  }
}

function buildCrossAiWellbeingCase(): ReplayCase {
  const id = 'demo03'
  const config: InterviewConfig = {
    major: '信息管理与信息系统',
    grade: 2,
    goal: '非科班大二想切入大模型智能体应用开发，但看网帖每天都很焦虑、学不下去，不知先补哪些底层基础才不算盲目跟风',
    weeklyHours: 10,
    maxTurns: 3,
    courses: ['Python 程序设计', '概率统计', '数据挖掘'],
    background: '会写基础 Python 脚本与 SQL，熟悉业务流程分析，但未系统学过数据结构、操作系统和深度学习，近期被社交平台内卷帖搞到失眠拖延。',
    constraints: [
      '情绪焦虑严重，经常开十几个网课标签页却半小时写不出一行代码',
      '每周课余 10 小时，需避开过度透支',
      '非计算机本专业，缺乏实验室和同辈代码评审氛围',
    ],
  }
  const roles: RoleSnapshot[] = [
    {
      id: 'stu-default',
      type: 'student',
      name: '陈同学',
      expertise: '大二信管 · 跨方向转型中',
      knowledgeBoundary: '只陈述自身 Python 基础、非科班顾虑与真实情绪压力',
    },
    {
      id: 'T10_wellbeing',
      type: 'teacher',
      name: '许老师 · 心态与时间管理',
      expertise: '情绪减压与最小行动节奏',
      knowledgeBoundary: '如出现严重心理困扰，建议学生联系学校心理咨询中心',
    },
    {
      id: 'T04_cross',
      type: 'teacher',
      name: '王老师 · 跨专业申请',
      expertise: '非科班先修补足与路径设计',
      knowledgeBoundary: '不替学生判断兴趣，只帮助核对能力差距与可行性',
    },
    {
      id: 'teacher-engineering',
      type: 'teacher',
      name: '陈老师 · 工程实践',
      expertise: '大模型应用工程化交付',
      knowledgeBoundary: '聚焦可运行工程架构与评估基准，拒绝空壳 Demo',
    },
    {
      id: 'T05_research',
      type: 'teacher',
      name: '赵老师 · 科研经历规划',
      expertise: '技术评测与可迁移产出',
      knowledgeBoundary: '不建议包装或夸大经历，只基于真实产出做规划',
    },
  ]

  const finalOpenQuestions = [
    '查询本校是否开放计算机学院《数据结构》旁听或辅修学分认证。',
    '若连续两周仍存在明显失眠与情绪耗竭，建议及时预约校心理咨询中心免费支持。',
  ]

  const evidence: Evidence[] = [
    {
      id: 'd3-e1',
      status: 'available',
      exportStatus: 'available',
      label: '教育部高校学生心理健康与学业发展支持指引',
      locator: '高校学业压力疏导原则 · 拆解微目标与规律作息建议',
      excerpt: '面对信息过载引发的学业拖延与比较焦虑，减少无效信息源摄入、将宏大目标切分为 25–45 分钟可即时反馈的最小行动单元，并保持稳定作息，是恢复学习掌控感的有效策略。',
      sourceUrl: 'https://www.moe.gov.cn/',
    },
    {
      id: 'd3-e2',
      status: 'available',
      exportStatus: 'available',
      label: '研招网跨专业报考计算机与软件工程先修能力说明',
      locator: '跨学科升学与转方向核心基础模块参考',
      excerpt: '跨专业切入计算机与应用人工智能方向，核心考察数据结构与算法思维、工程编程实践及概率统计基础，通常更看重可验证的代码项目与问题拆解能力，而非泛泛罗列课程证书。',
      sourceUrl: 'https://yz.chsi.com.cn/kyzx/',
    },
    {
      id: 'd3-e3',
      status: 'available',
      exportStatus: 'available',
      label: '中科院软件所「开源之夏 OSPP」AI 应用与评测项目实践参考',
      locator: 'LLM 应用评测集、工具调用与可观测工程交付要点',
      excerpt: '高区分度的大模型应用项目不应仅停留在提示词对话界面，而应包含结构化检索评测集、失败案例回放日志、响应时延监控与可复现测试脚本。',
      sourceUrl: 'https://summer-ospp.ac.cn/',
    },
    {
      id: 'd3-e4',
      status: 'restricted',
      exportStatus: 'restricted',
      label: '非科班本科生转型 AI 应用研发成功与踩坑访谈实录',
      locator: '资料编号 d3-e4（校内跨专业转型调研样本）；公开转载与导出授权待项目组复核',
    },
  ]

  const turns: Turn[] = [
    {
      id: 'd3-t1',
      seq: 1,
      roleId: 'stu-default',
      round: 1,
      isSupplement: false,
      topic: '跨专业切入焦虑自述',
      text: '各位老师好，我是信管大二的陈同学，会一点 Python 和 SQL，但完全没学过数据结构和深度学习。最近每天刷到大模型智能体的帖子都觉得自己彻底晚了，焦虑到晚上睡不好，开了十几个教程链接却半小时都写不出一行代码。我每周能抽 10 小时，非科班到底还有没有机会切入？',
      decision: {
        action: 'open',
        reason: '命中画像【大二·非科班信管·焦虑失眠拖延·每周10小时】；学生暴露明显情绪压力与信息过载信号，进入第 1 轮全席评估。',
        evidenceIds: [],
      },
      progressAfter: {
        currentTopic: '跨专业切入焦虑自述',
        coveredTopics: ['跨专业切入焦虑自述'],
        openQuestions: ['如何先稳住焦虑拖延，再明确非科班切入大模型应用的最小路径？'],
        remainingTurns: 3,
        currentRound: 1,
        completedRounds: 0,
      },
      stateChanges: [
        {
          roleId: 'stu-default',
          field: '情绪与状态预警',
          before: '常规跨方向咨询',
          after: '触发高焦虑/失眠/信息过载拖延预警，需优先心理护航降噪',
          basisTurnId: 'd3-t1',
          evidenceIds: [],
          confidence: 0.96,
        },
      ],
    },
    {
      id: 'd3-t2',
      seq: 2,
      roleId: 'T10_wellbeing',
      round: 1,
      isSupplement: false,
      topic: '情绪护航与信息断舍离',
      text: '先深吸一口气，你并不是“太晚了”，大二下起步恰恰比绝大多数人早了整整一年。你现在写不出一行代码，不是能力不行，而是十几个教程标签页制造了极强的决策瘫痪——大脑把刷攻略的疲劳错当成了“我学不会”。在任何技术老师给你开书单之前，我们先把节拍稳住：今晚先关掉所有让你焦虑的经验贴，把这周目标缩成极小的一件事——只保留 1 份文档，每天固定 30 分钟打开编辑器敲代码，只要敲完就立刻合上电脑奖励自己。先找回“我能推进”的掌控感，焦虑就会退下去一半。',
      decision: {
        action: 'switch_topic',
        reason: '命中画像【焦虑·失眠·拖延】；发言评估通过：检测到学生明显情绪压力信号，情绪护航机制自动将许老师提权至首位先接住情绪、降噪控场；本轮评估暂不发言：赵老师（待学生稳住基础路线后再谈评测产出）',
        evidenceIds: ['d3-e1'],
      },
      progressAfter: {
        currentTopic: '情绪护航与信息断舍离',
        coveredTopics: ['跨专业切入焦虑自述', '情绪护航与信息断舍离'],
        openQuestions: ['非科班补基础最怕贪多，最小先修缺口具体是哪两块？'],
        remainingTurns: 3,
        currentRound: 1,
        completedRounds: 0,
      },
      stateChanges: [],
    },
    {
      id: 'd3-t3',
      seq: 3,
      roleId: 'T04_cross',
      round: 1,
      isSupplement: false,
      topic: '非科班最小先修补齐',
      text: '接过许老师的节奏，我专门帮你做“减法”。非科班切入大模型应用方向，最致命的坑就是一上来去啃 Transformer 源码和微积分推导——那会把你迅速劝退。你本身有信管的业务流程分析 + Python + SQL 底座，这反而是很多纯科班欠缺的场景理解力！你真正需要补的最小先修其实只有两块：① 工程级 Python 与基础数据结构（哈希、树、图、异步调用与异常处理）；② HTTP/API 与数据库检索基础（向量检索与结构化 SQL 联动）。前 6 周只补这两块，其它高深数学一律先放进“以后再看”清单。',
      decision: {
        action: 'supplement',
        reason: '命中画像【非科班信管·会Python与SQL·缺底层基础】；发言评估通过：由跨专业导师精准做减法，锁定最小两块先修能力；主智能体调度王老师；本轮评估暂不发言：赵老师',
        evidenceIds: ['d3-e2', 'd3-e4'],
      },
      progressAfter: {
        currentTopic: '非科班最小先修补齐',
        coveredTopics: ['跨专业切入焦虑自述', '情绪护航与信息断舍离', '非科班最小先修补齐'],
        openQuestions: ['做出什么样的作品才能摆脱“调 API 套壳 Demo”的质疑？'],
        remainingTurns: 2,
        currentRound: 1,
        completedRounds: 1,
      },
      stateChanges: [],
    },
    {
      id: 'd3-t4',
      seq: 4,
      roleId: 'stu-default',
      round: 2,
      isSupplement: false,
      topic: '摆脱套壳 Demo 陷阱',
      text: '许老师和王老师说完我心里松了一大口气，原来不用一上来硬啃底层公式！那如果我花 6 周补齐工程 Python 和检索基础，接下来想做一个能自证实力的大模型应用作品，怎么做才不会被别人说是“只调了个 API 的套壳玩具”？',
      decision: {
        action: 'ask',
        reason: '主智能体开启第 2 轮：学生焦虑缓解，聚焦非科班如何用高质量工程与评测作品打破“套壳”质疑。',
        evidenceIds: [],
      },
      progressAfter: {
        currentTopic: '摆脱套壳 Demo 陷阱',
        coveredTopics: ['跨专业切入焦虑自述', '情绪护航与信息断舍离', '非科班最小先修补齐', '摆脱套壳 Demo 陷阱'],
        openQuestions: ['怎样把信管业务优势转化为非套壳的硬核智能体工程作品？'],
        remainingTurns: 2,
        currentRound: 2,
        completedRounds: 1,
      },
      stateChanges: [
        {
          roleId: 'stu-default',
          field: '情绪状态',
          before: '高焦虑、信息过载拖延',
          after: '情绪显著回稳，焦点收敛到可验证作品设计',
          basisTurnId: 'd3-t4',
          evidenceIds: [],
          confidence: 0.9,
        },
      ],
    },
    {
      id: 'd3-t5',
      seq: 5,
      roleId: 'teacher-engineering',
      round: 2,
      isSupplement: false,
      topic: '非套壳工程三大件',
      text: '问到点子上了！套壳 Demo 和真工程作品之间，就隔着“工程三大件”：第一，**结构化工作流与容错**——别只写单轮聊天框，选一个你信管熟悉的真实痛点（比如校园规章问答或财务报销核对），把 SQL 查询、文档检索和 JSON Schema 强校验串成有重试、有降级的后端管线；第二，**可观测与时延成本账**——记录每次检索召回命中率、Token 消耗和 P95 响应耗时；第三，**自动化回归测试**——改一行提示词或切块策略，能一键跑完 30 条边界用例看有没有变差。做到这三件，哪怕没训练过模型，照样能打赢一半科班简历。',
      decision: {
        action: 'supplement',
        reason: '命中画像【信管业务思维·需要自证作品】；发言评估通过：工程实战导师定义“非套壳”三大硬工程标准；主智能体调度陈老师',
        evidenceIds: ['d3-e3'],
      },
      progressAfter: {
        currentTopic: '非套壳工程三大件',
        coveredTopics: ['跨专业切入焦虑自述', '情绪护航与信息断舍离', '非科班最小先修补齐', '摆脱套壳 Demo 陷阱', '非套壳工程三大件'],
        openQuestions: ['非科班怎样把这套评测数据整理成升学或求职都认的成果？'],
        remainingTurns: 2,
        currentRound: 2,
        completedRounds: 1,
      },
      stateChanges: [],
    },
    {
      id: 'd3-t6',
      seq: 6,
      roleId: 'T05_research',
      round: 2,
      isSupplement: false,
      topic: '评测集赋能科研与求职',
      text: '我非常赞同陈老师提出的“30 条边界用例回归测试”，再往上推一步，这就是非科班跨入学术与高质量竞赛的绝佳跳板。你把信管背景里最擅长的“领域知识整理”用起来，亲手构建 50–80 条带标准答案和错误分类的业务评测集，拿来对比不同检索切块长度、不同重排策略在幻觉率与召回率上的量化差异，再画出一张清晰的消融对照表。这份成果放进求职简历是扎实的评测工程，放进大创或跨专业复试材料里就是标准的方法论实证——完全靠真实数据说话，绝不虚。',
      decision: {
        action: 'supplement',
        reason: '命中画像【需要跨方向成果背书·擅长业务分析】；发言评估通过：第 1 轮旁听的赵老师举手补位，将工程测试升级为科研/竞赛通用评测资产；主智能体调度赵老师',
        evidenceIds: ['d3-e2', 'd3-e3'],
      },
      progressAfter: {
        currentTopic: '评测集赋能科研与求职',
        coveredTopics: ['跨专业切入焦虑自述', '情绪护航与信息断舍离', '非科班最小先修补齐', '摆脱套壳 Demo 陷阱', '非套壳工程三大件', '评测集赋能科研与求职'],
        openQuestions: ['如何在每周 10 小时内既推进补基础+做作品，又避免再次焦虑崩盘？'],
        remainingTurns: 1,
        currentRound: 2,
        completedRounds: 2,
      },
      stateChanges: [],
    },
    {
      id: 'd3-t7',
      seq: 7,
      roleId: 'stu-default',
      round: 3,
      isSupplement: false,
      topic: '可持续 10 小时节律',
      text: '原来我的信管背景做评测集和业务核验反而是优势！最后请许老师和王老师帮我把未来 8 周的 10 小时节奏定下来，尤其要防着我过两周又因为刷帖子焦虑半途而废。',
      decision: {
        action: 'ask',
        reason: '主智能体开启第 3 轮（终局收敛）：学生建立跨界信心，请求防复发焦虑的 8 周可持续执行节奏。',
        evidenceIds: [],
      },
      progressAfter: {
        currentTopic: '可持续 10 小时节律',
        coveredTopics: ['跨专业切入焦虑自述', '情绪护航与信息断舍离', '非科班最小先修补齐', '摆脱套壳 Demo 陷阱', '非套壳工程三大件', '评测集赋能科研与求职', '可持续 10 小时节律'],
        openQuestions: [...finalOpenQuestions],
        remainingTurns: 1,
        currentRound: 3,
        completedRounds: 2,
      },
      stateChanges: [],
    },
    {
      id: 'd3-t8',
      seq: 8,
      roleId: 'T10_wellbeing',
      round: 3,
      isSupplement: false,
      topic: '防内耗节律与 8 周路线',
      text: '我们把每周 10 小时锁成最轻盈、可坚持的“3+4+3 节律”：周一至周四任选 3 晚，每晚只学 1 小时（共 3 小时）补数据结构和工程 Python，绝不熬夜；周六安排 4 小时专注搭建你的信管业务智能体管线与 50 条评测集；周日留 2 小时跑回归对比并写公开周记，最后 1 小时只用来整理下周清单，周中全时段屏蔽焦虑向帖子。第 1–4 周完成最小先修+最小可运行检索 Demo，第 5–8 周补齐评测集消融表与时延日志。另外如果连续两周依然整夜失眠，别硬扛，直接去预约学校心理咨询中心聊聊，状态稳了走得才远。',
      decision: {
        action: 'supplement',
        reason: '命中画像【每周10小时·防焦虑复发】；发言评估通过：由心态护航导师综合跨专业、工程与科研建议，交付 8 周可持续节律与心理安全提示，圆满结案。',
        evidenceIds: ['d3-e1', 'd3-e3'],
      },
      progressAfter: {
        currentTopic: '防内耗节律与 8 周路线',
        coveredTopics: ['跨专业切入焦虑自述', '情绪护航与信息断舍离', '非科班最小先修补齐', '摆脱套壳 Demo 陷阱', '非套壳工程三大件', '评测集赋能科研与求职', '可持续 10 小时节律', '防内耗节律与 8 周路线'],
        openQuestions: [...finalOpenQuestions],
        remainingTurns: 0,
        currentRound: 3,
        completedRounds: 3,
      },
      stateChanges: [],
    },
  ]

  const result: SessionResult = {
    sessionId: id,
    recommendations: [
      {
        id: 'd3-r1',
        roleId: 'T10_wellbeing',
        turnId: 'd3-t2',
        text: '先做信息降噪：屏蔽焦虑向经验贴，只保留 1 份主线资料，从“每日 30 分钟打开编辑器写代码”的最小反馈闭环重建掌控感。',
        conditions: ['出现信息过载导致的失眠与拖延'],
        kind: 'fact',
        evidenceIds: ['d3-e1'],
        pendingChecks: [finalOpenQuestions[1]],
      },
      {
        id: 'd3-r2',
        roleId: 'T04_cross',
        turnId: 'd3-t3',
        text: '先修做减法：前 6 周仅聚焦「工程级 Python + 基础数据结构」与「HTTP API + SQL/向量检索」，暂不硬啃深度数学公式。',
        conditions: ['非科班信管背景', '具备基础 Python 与 SQL 能力'],
        kind: 'role_opinion',
        evidenceIds: ['d3-e2', 'd3-e4'],
        pendingChecks: [finalOpenQuestions[0]],
      },
      {
        id: 'd3-r3',
        roleId: 'teacher-engineering',
        turnId: 'd3-t5',
        text: '围绕熟悉业务场景补齐“结构化容错工作流 + 召回/时延可观测日志 + 30 条边界自动化测试”三大件，彻底跳出 API 套壳 Demo。',
        conditions: ['需要可自证能力的大模型应用作品'],
        kind: 'role_opinion',
        evidenceIds: ['d3-e3'],
        pendingChecks: [],
      },
      {
        id: 'd3-r4',
        roleId: 'T05_research',
        turnId: 'd3-t6',
        text: '利用信管领域分析优势自建 50–80 条业务评测集，量化对比检索切块与重排策略的幻觉率与召回率，产出求职与跨专业复试通用实证报告。',
        conditions: ['希望作品同时兼顾工程求职与升学/竞赛背书'],
        kind: 'model_inference',
        evidenceIds: ['d3-e2', 'd3-e3'],
        pendingChecks: [...finalOpenQuestions],
      },
    ],
    openQuestions: [...finalOpenQuestions],
    evidenceIndex: evidence.map((item) => (item.status === 'available' ? { ...item } : {
      id: item.id,
      status: item.status,
      exportStatus: item.exportStatus,
      label: item.label,
      locator: item.locator,
    })),
  }

  return {
    title: '非科班跨方向切入大模型与焦虑节奏护航',
    subtitle: '情绪预警自动触发心态导师首轮接管，跨界减法与评测工程闭环',
    tags: ['跨方向', '大模型', '情绪护航'],
    highlightPersona: '大二 · 信管 · 非科班 · 10h/周',
    source: {
      synthetic: true,
      mode: 'replay',
      caseId: 'plan-03',
      caseVersion: 'v2-deep',
    },
    snapshots: buildProgressiveSnapshots(id, config, roles, turns, 'topics_resolved'),
    result,
    evidence,
  }
}

export const defaultReplayCase: ReplayCase = {
  ...(plan01 as ReplayCase),
  subtitle: '4 位不同立场导师正面交锋，含轮中插话重评与真实证据溯源',
  tags: ['科研 vs 工程', '保研绩点', '轮中插话'],
  highlightPersona: '大二 · 软工 · 绩点前 22% · 8h/周',
}

export const replayCases: ReplayCase[] = [
  defaultReplayCase,
  buildPostgradInternCase(),
  buildCrossAiWellbeingCase(),
]

const frameById = reactive(new Map<string, number>())

export function findReplayCase(sessionId: string): ReplayCase | undefined {
  return replayCases.find((item) => item.snapshots[0]?.id === sessionId)
}

export function replayFrame(replay: ReplayCase): SessionSnapshot {
  const id = replay.snapshots[0].id
  if (!frameById.has(id) && replay.snapshots.length > 1) {
    frameById.set(id, 1)
  }
  const frame = frameById.get(id) ?? 0
  return replay.snapshots[frame] ?? replay.snapshots[0]
}

export function replayFrameIndex(replay: ReplayCase): number {
  const id = replay.snapshots[0].id
  if (!frameById.has(id) && replay.snapshots.length > 1) {
    frameById.set(id, 1)
  }
  return frameById.get(id) ?? 0
}

export function advanceReplay(replay: ReplayCase): void {
  const id = replay.snapshots[0].id
  const next = (frameById.get(id) ?? 0) + 1
  if (next < replay.snapshots.length) frameById.set(id, next)
}

export function jumpReplayToFrame(replay: ReplayCase, frameIndex: number): void {
  const id = replay.snapshots[0].id
  const clamped = Math.max(0, Math.min(replay.snapshots.length - 1, Math.round(frameIndex)))
  frameById.set(id, clamped)
}

export function resetReplay(replay: ReplayCase, startAtFirstTurn = true): void {
  const id = replay.snapshots[0].id
  if (startAtFirstTurn && replay.snapshots.length > 1) frameById.set(id, 1)
  else frameById.delete(id)
}

export function getReplayExport(replay: ReplayCase) {
  const { schemaVersion, roles, turns, ...session } = replayFrame(replay)
  return readExport({
    schemaVersion,
    exportedAt: new Date().toISOString(),
    source: replay.source,
    session,
    roles,
    turns,
    result: replay.result,
    evidence: replay.evidence,
  }, session.id, 'replay')
}
