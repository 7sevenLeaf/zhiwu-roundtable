import type { RoleSnapshot } from '../domain/interview'

export interface StudentPersona {
  id: string
  name: string
  shortTag: string
  brief: string
  major: string
  grade: number
  weeklyHours: number
  courses: string[]
  background: string
  confusion: string
  tags: string[]
}

export interface RankedTeacher {
  role: RoleSnapshot
  tags: string[]
  brief: string
  recommended: boolean
  score: number
}

export const TEACHER_FILTER_TAGS = ['全部', '科研', '工程', '保研', '求职', '跨方向'] as const
export type TeacherFilterTag = (typeof TEACHER_FILTER_TAGS)[number]

export const STUDENT_PERSONAS: StudentPersona[] = [
  {
    id: 'stu-research-eng',
    name: '林同学',
    shortTag: '大二 · 软工',
    brief: '纠结进组科研还是做工程项目',
    major: '软件工程',
    grade: 2,
    weeklyHours: 8,
    courses: ['数据结构', '操作系统', '计算机网络'],
    background: '课内绩点中等偏上，有小型全栈课程项目经验，尚未接触论文复现。',
    confusion: '每周课余时间大约 8 小时，不确定先跟老师做科研入门，还是先打磨工程作品。',
    tags: ['科研', '工程', '项目'],
  },
  {
    id: 'stu-postgrad-intern',
    name: '周同学',
    shortTag: '大三 · 计科',
    brief: '权衡保研夏令营与暑期实习',
    major: '计算机科学与技术',
    grade: 3,
    weeklyHours: 12,
    courses: ['算法设计', '机器学习', '数据库系统'],
    background: '绩点排名前 15%，有一段院级竞赛经历，面临夏令营材料与大厂暑期面试撞期。',
    confusion: '大三上学期精力有限，如何在保研夏令营准备与暑期工程实习之间做出最优取舍？',
    tags: ['保研', '求职', '实习'],
  },
  {
    id: 'stu-cross-ai',
    name: '陈同学',
    shortTag: '大二 · 信管',
    brief: '非科班想切入大模型应用开发',
    major: '信息管理与信息系统',
    grade: 2,
    weeklyHours: 10,
    courses: ['Python 程序设计', '概率统计', '数据挖掘'],
    background: '具备基础 Python 能力与业务分析思维，但缺少系统底层与算法工程背景。',
    confusion: '非计算机专业如何用一年时间补齐基础并切入大模型应用或智能体方向？',
    tags: ['跨方向', '工程', '求职', '科研'],
  },
  {
    id: 'stu-freshman-explore',
    name: '苏同学',
    shortTag: '大一 · 人工智能',
    brief: '刚入学想建立清晰的大学路线',
    major: '人工智能',
    grade: 1,
    weeklyHours: 9,
    courses: ['C++ 程序设计', '高等数学', '线性代数'],
    background: '对科研与开发都有好奇心，容易被各种比赛、社团和自学路线分散精力。',
    confusion: '大一阶段最值得先打牢哪些核心能力，避免盲目跟风内卷？',
    tags: ['科研', '工程', '保研'],
  },
  {
    id: 'stu-job-sprint',
    name: '陆同学',
    shortTag: '大三 · 数据科学',
    brief: '冲刺春招实习但简历亮点不足',
    major: '数据科学与大数据技术',
    grade: 3,
    weeklyHours: 14,
    courses: ['深度学习', '分布式计算', '软件测试'],
    background: '熟悉常见框架，但过往项目停留在课程作业级别，缺少可量化的线上成果。',
    confusion: '距离春招还有三个月，怎样快速把课程项目升级成面试官认可的工程履历？',
    tags: ['求职', '工程', '实习'],
  },
  {
    id: 'stu-paper-start',
    name: '许同学',
    shortTag: '大二 · 自动化',
    brief: '想发论文保研但无从下手',
    major: '自动化',
    grade: 2,
    weeklyHours: 11,
    courses: ['信号与系统', '数值分析', '模式识别'],
    background: '数学基础扎实，目标明确冲刺直博或名校保研，但不知如何联系导师和选课题。',
    confusion: '零科研背景如何高效套磁实验室、完成第一篇基线复现并积累保研成果？',
    tags: ['科研', '保研', '跨方向'],
  },
]

const TEACHER_META: Record<string, { tags: string[]; brief: string }> = {
  'teacher-research': {
    tags: ['科研', '保研', '跨方向'],
    brief: '擅长论文精读、基线复现与实验室入门路线规划，帮你迈出科研第一步。',
  },
  'teacher-engineering': {
    tags: ['工程', '求职', '跨方向'],
    brief: '专注软件架构拆解、工程规范与高含金量可交付作品打磨。',
  },
  'teacher-postgrad': {
    tags: ['保研', '科研'],
    brief: '精通保研时间线梳理、夏令营材料打磨与科研竞赛组合策略。',
  },
  'teacher-career': {
    tags: ['求职', '工程', '跨方向'],
    brief: '聚焦技术面试拆解、实习窗口把握与简历项目亮点包装。',
  },
  T01_positioning: {
    tags: ['保研', '跨方向'],
    brief: '结合成绩背景与学科优势，帮你精准锚定目标院校梯度与专业方向。',
  },
  T02_recommendation: {
    tags: ['保研', '科研'],
    brief: '专注保研推免全周期规划，梳理夏令营套磁、个人陈述与考核要点。',
  },
  T03_exam: {
    tags: ['保研', '跨方向'],
    brief: '擅长考研初试复习节奏拆解，平衡专业课、数学与英语高效提分。',
  },
  T04_cross: {
    tags: ['跨方向', '工程'],
    brief: '熟悉跨专业转型路径，帮你用最少弯路补齐核心基础与过渡作品。',
  },
  T05_research: {
    tags: ['科研', '保研'],
    brief: '带你从零拆解顶会论文、完成首个基线复现并积累可展示科研产出。',
  },
  T06_interview: {
    tags: ['保研', '求职'],
    brief: '聚焦复试与面试高频深挖题，训练项目讲述逻辑与临场应答表现。',
  },
  T07_advisor: {
    tags: ['科研', '保研'],
    brief: '指导高效联系课题组与意向导师，打磨学术套磁信与研究兴趣陈述。',
  },
  T08_phd: {
    tags: ['科研', '保研'],
    brief: '深度解析直博与申博路径，规划长期研究课题与学术潜力展示。',
  },
  T09_career: {
    tags: ['求职', '工程'],
    brief: '围绕春招秋招与大厂实习，打磨技术栈深度、算法刷题与简历转化率。',
  },
  T10_wellbeing: {
    tags: ['跨方向', '求职'],
    brief: '帮你拆解学业焦虑与时间冲突，建立可持续的每周执行节奏。',
  },
}

export function teacherMetadata(role: RoleSnapshot): { tags: string[]; brief: string } {
  const preset = TEACHER_META[role.id]
  if (preset) return preset
  const text = `${role.name} ${role.expertise}`
  const tags: string[] = []
  if (/科研|论文|实验|博/.test(text)) tags.push('科研')
  if (/工程|项目|代码|开发/.test(text)) tags.push('工程')
  if (/保研|升学|夏令营|读研|推免|考研|院校/.test(text)) tags.push('保研')
  if (/求职|实习|面试|简历|就业/.test(text)) tags.push('求职')
  if (/跨|AI|大模型|智能体|心态|节奏/.test(text)) tags.push('跨方向')
  if (!tags.length) tags.push('科研', '工程')
  return {
    tags,
    brief: `聚焦${role.expertise}方向，结合你的时间与基础拆解可执行路径。`,
  }
}

export interface ScoredStudentPersona {
  persona: StudentPersona
  similarity: number
}

export function rankStudentPersonasWithScore(input: {
  text: string
  major: string
  grade: number
  weeklyHours: number
}): ScoredStudentPersona[] {
  const signal = `${input.text} ${input.major}`.toLowerCase()
  const raw = STUDENT_PERSONAS.map((p) => {
    let s = 12
    if (input.grade === p.grade) s += 18
    else if (Math.abs(input.grade - p.grade) === 1) s += 8
    if (input.major && (p.major.includes(input.major) || input.major.includes(p.major.slice(0, 2)))) s += 24
    if (Math.abs(input.weeklyHours - p.weeklyHours) <= 2) s += 10
    for (const tag of p.tags) {
      if (signal.includes(tag.toLowerCase())) s += 14
    }
    if (/科研|论文|实验|直博|复现/.test(signal) && p.tags.includes('科研')) s += 16
    if (/工程|项目|开发|全栈|作品/.test(signal) && p.tags.includes('工程')) s += 16
    if (/保研|夏令营|绩点|推免/.test(signal) && p.tags.includes('保研')) s += 16
    if (/实习|春招|秋招|求职|简历|面试/.test(signal) && p.tags.includes('求职')) s += 16
    if (/跨|信管|非科班|大模型|ai|转行/.test(signal) && p.tags.includes('跨方向')) s += 16
    return { persona: p, rawScore: s }
  })
  raw.sort((a, b) => b.rawScore - a.rawScore)
  const maxRaw = Math.max(40, raw[0]?.rawScore ?? 40)
  return raw.map((item, idx) => {
    const ratio = item.rawScore / maxRaw
    const similarity = Math.max(58, Math.min(98, Math.round(58 + ratio * 38 - idx * 2)))
    return { persona: item.persona, similarity }
  })
}

export function rankStudentPersonas(input: {
  text: string
  major: string
  grade: number
  weeklyHours: number
}): StudentPersona[] {
  return rankStudentPersonasWithScore(input).map((item) => item.persona)
}

export interface StudentContextInput {
  major: string
  grade: number
  weeklyHours: number
  background?: string
  tags?: string[]
}

export function recommendTeachers(
  student: StudentContextInput,
  catalogRoles: RoleSnapshot[],
): RankedTeacher[] {
  const teachers = catalogRoles.filter((r) => r.type === 'teacher')
  const signalText = `${student.major} ${student.background ?? ''} ${(student.tags ?? []).join(' ')}`

  const ranked = teachers.map((role) => {
    const meta = teacherMetadata(role)
    let score = 1
    if (student.tags?.length) {
      for (const tag of student.tags) {
        if (meta.tags.includes(tag)) score += 4
      }
    }
    if (/科研|论文|实验|读研|直博/.test(signalText) && meta.tags.includes('科研')) score += 3
    if (/工程|项目|开发|全栈|作品/.test(signalText) && meta.tags.includes('工程')) score += 3
    if (/保研|夏令营|绩点|升学/.test(signalText) && meta.tags.includes('保研')) score += 3
    if (/实习|春招|秋招|求职|简历|大厂/.test(signalText) && meta.tags.includes('求职')) score += 3
    if (/跨|信管|非科班|自动化|大模型|AI/.test(signalText) && meta.tags.includes('跨方向')) score += 2
    if (student.grade >= 3 && (meta.tags.includes('保研') || meta.tags.includes('求职'))) score += 2
    if (student.grade <= 2 && (meta.tags.includes('科研') || meta.tags.includes('工程'))) score += 1
    return {
      role,
      tags: meta.tags,
      brief: meta.brief,
      score,
      recommended: false,
    }
  })

  ranked.sort((a, b) => b.score - a.score)
  const topCount = Math.min(2, ranked.length)
  for (let i = 0; i < topCount; i++) {
    if (ranked[i].score >= 3) ranked[i].recommended = true
  }
  return ranked
}

export function suggestQuestions(
  student: StudentContextInput,
  selectedTeachers: RoleSnapshot[],
): string[] {
  const gradeLabel = `大${['一', '二', '三', '四', '五'][Math.max(0, Math.min(4, student.grade - 1))]}`
  const major = student.major.trim() || '本科阶段'
  const hours = Math.max(2, Math.min(40, Math.round(student.weeklyHours || 8)))
  const teacherTags = new Set(selectedTeachers.flatMap((t) => teacherMetadata(t).tags))

  const questions: string[] = []

  if (teacherTags.has('科研') && teacherTags.has('工程')) {
    questions.push(`${gradeLabel}${major}每周只有 ${hours} 小时，先做科研入门还是先打磨工程项目更稳妥？`)
  }
  if (teacherTags.has('保研') && teacherTags.has('求职')) {
    questions.push(`${gradeLabel}阶段保研夏令营和暑期实习时间冲突，怎么分阶段排优先级？`)
  }
  if (teacherTags.has('科研')) {
    questions.push(`以我目前的${major}背景，每周投入 ${hours} 小时，怎样在 8 周内完成第一次论文基线复现？`)
  }
  if (teacherTags.has('工程')) {
    questions.push(`想在三个月内做出一个能写进简历的可交付工程作品，应该怎么拆解里程碑？`)
  }
  if (teacherTags.has('保研')) {
    questions.push(`冲刺保研时，绩点、科研经历和学科竞赛三者该如何分配这学期的精力？`)
  }
  if (teacherTags.has('求职')) {
    questions.push(`准备技术实习面试，如何把课程作业升级成面试官愿意深挖的工程亮点？`)
  }
  if (teacherTags.has('跨方向') && !questions.some((q) => q.includes('跨'))) {
    questions.push(`从${major}切入大模型与智能体方向，最值得先补齐哪两块底层能力？`)
  }

  if (student.background?.trim()) {
    const snippet = student.background.trim().slice(0, 18)
    questions.unshift(`结合我「${snippet}」的情况，这学期每周 ${hours} 小时最该聚焦哪一件事？`)
  }

  return Array.from(new Set(questions)).slice(0, 3)
}
