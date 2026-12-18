import type { InterviewConfig, RoleSnapshot } from '../domain/interview'
import { getRoleTheme } from './roleTheme'
import { getSyncedLepisMatches, type LepisArchetypeMatch } from './serverMode'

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
  selfIntro: string
  coreNeeds: string[]
  riskFocus: string
}

export interface RankedTeacher {
  role: RoleSnapshot
  tags: string[]
  brief: string
  recommended: boolean
  score: number
  matchPercent: number
  matchReasons: string[]
  complementaryTag: string
  selfIntro: string
  stanceTag: string
  accent: string
}

export interface RecommendedLineup {
  roleIds: string[]
  teachers: RankedTeacher[]
  summary: string
  coverageDimensions: string[]
  conflictHint: string
}

export interface MergedStudentMatch {
  persona: StudentPersona
  similarity: number
  reasons: string[]
  lepisMatch?: LepisArchetypeMatch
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
    background: '课内绩点排名前 22%，有小型全栈课程项目经验，尚未接触论文复现。',
    confusion: '每周课余时间大约 8 小时，不确定先跟老师做科研入门，还是先打磨工程作品。',
    tags: ['科研', '工程', '项目'],
    selfIntro: '我是软件工程大二的林同学，绩点目前排名前 22%，做过课内全栈项目但还没真正读过顶会论文。我每周只能挤出 8 小时且周中偏零散，特别想知道该先试论文复现还是打磨硬核工程，顺便保住大三的主动权。',
    coreNeeds: ['低成本验证科研适配度', '沉淀可展示工程作品', '守住专业课绩点底线'],
    riskFocus: '担心盲目两边铺开导致绩点下滑、科研和项目两头落空',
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
    background: '绩点排名前 12%，有一段院级竞赛经历，面临夏令营材料与大厂暑期面试撞期。',
    confusion: '大三上学期精力有限，如何在保研夏令营准备与暑期工程实习之间做出最优取舍？',
    tags: ['保研', '求职', '实习'],
    selfIntro: '我是计科大三的周同学，绩点前 12%，有院级竞赛但缺顶会论文。眼看 4–6 月夏令营投递和大厂暑期实习面试完全撞车，我每周能投入 12 小时，想听听各位导师如何帮我算清保研与就业的双线止损账。',
    coreNeeds: ['夏令营与暑期实习排期取舍', '补强项目/科研亮点陈述', '建立保研失利止损退路'],
    riskFocus: '害怕双线并行把夏令营机试和实习一面同时拖垮',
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
    background: '具备基础 Python 能力与业务分析思维，但缺少系统底层与算法工程背景，最近刷帖子很焦虑。',
    confusion: '非计算机专业如何用一年时间补齐基础并切入大模型应用或智能体方向？',
    tags: ['跨方向', '工程', '求职', '科研'],
    selfIntro: '我是信管大二的陈同学，会写基础 Python 也懂一点业务分析，但没系统学过操作系统和算法工程。看着大家都在卷大模型和智能体，我每周能挤 10 小时，既焦虑跟不上又怕学歪，想找到最稳的跨界补齐路径。',
    coreNeeds: ['识别非科班最小先修缺口', '做出可自证能力的大模型应用作品', '稳住节奏缓解信息焦虑'],
    riskFocus: '容易陷入只调 API 做套壳 Demo、或一上来啃数学公式被劝退的极端',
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
    selfIntro: '我是人工智能大一的苏同学，刚入学对算法科研、开源开发和学科竞赛都很有热情，但社团和网课信息太多，很容易每周换一个方向。我有 9 小时课余时间，希望搭一套不走弯路的大一底层能力路线。',
    coreNeeds: ['夯实数理与编程基本功', '筛掉低价值无效内卷活动', '为大二进组或项目埋好伏笔'],
    riskFocus: '大一精力被低质量社团与泛泛刷课稀释，导致高数和编程基础不牢',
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
    selfIntro: '我是数据科学大三的陆同学，常用框架都会一点，但简历上全是课程作业，投出去常常已读不回。离春招只剩三个月，我每周能拼 14 小时，急需知道怎么把旧课设改造成经得起面试官三连深挖的工程亮点。',
    coreNeeds: ['把课程作业升级为量化履历', '对齐校招高频深挖面试点', '三个月内跑通投递与复盘闭环'],
    riskFocus: '三个月时间紧，若从零开大坑项目可能春招前根本交不出可演示成果',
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
    selfIntro: '我是自动化大二的许同学，数理基础和英语还不错，打算冲名校保研甚至考虑直博，但目前完全零科研背景。每周能腾出 11 小时，想知道先做什么最小复现准备再去套磁课题组，才能真正拿到导师回复。',
    coreNeeds: ['完成首个可展示的论文基线复现', '打磨有针对性的课题组套磁信', '评估直博与硕博路径的长期成本'],
    riskFocus: '空手发模板套磁信石沉大海，或进了无指导的实验室浪费半年时间',
  },
]

const TEACHER_META: Record<string, { tags: string[]; brief: string; complementaryTag: string }> = {
  res: {
    tags: ['科研', '保研', '跨方向'],
    brief: '擅长论文精读、基线复现与实验室入门路线规划，帮你迈出科研第一步。',
    complementaryTag: '学术壁垒',
  },
  eng: {
    tags: ['工程', '求职', '跨方向'],
    brief: '专注软件架构拆解、工程规范与高含金量可交付作品打磨。',
    complementaryTag: '工程落地',
  },
  'teacher-research': {
    tags: ['科研', '保研', '跨方向'],
    brief: '擅长论文精读、基线复现与实验室入门路线规划，帮你迈出科研第一步。',
    complementaryTag: '学术壁垒',
  },
  'teacher-engineering': {
    tags: ['工程', '求职', '跨方向'],
    brief: '专注软件架构拆解、工程规范与高含金量可交付作品打磨。',
    complementaryTag: '工程落地',
  },
  'teacher-postgrad': {
    tags: ['保研', '科研'],
    brief: '精通保研时间线梳理、夏令营材料打磨与科研竞赛组合策略。',
    complementaryTag: '升学统筹',
  },
  'teacher-career': {
    tags: ['求职', '工程', '跨方向'],
    brief: '聚焦技术面试拆解、实习窗口把握与简历项目亮点包装。',
    complementaryTag: '求职转化',
  },
  T01_positioning: {
    tags: ['保研', '跨方向'],
    brief: '结合成绩背景与学科优势，帮你精准锚定目标院校梯度与专业方向。',
    complementaryTag: '梯度定位',
  },
  T02_recommendation: {
    tags: ['保研', '科研'],
    brief: '专注保研推免全周期规划，梳理夏令营套磁、个人陈述与考核要点。',
    complementaryTag: '推免节点',
  },
  T03_exam: {
    tags: ['保研', '跨方向'],
    brief: '擅长考研初试复习节奏拆解，平衡专业课、数学与英语高效提分。',
    complementaryTag: '备考节奏',
  },
  T04_cross: {
    tags: ['跨方向', '工程'],
    brief: '熟悉跨专业转型路径，帮你用最少弯路补齐核心基础与过渡作品。',
    complementaryTag: '跨界桥接',
  },
  T05_research: {
    tags: ['科研', '保研'],
    brief: '带你从零拆解顶会论文、完成首个基线复现并积累可展示科研产出。',
    complementaryTag: '学术证据',
  },
  T06_interview: {
    tags: ['保研', '求职'],
    brief: '聚焦复试与面试高频深挖题，训练项目讲述逻辑与临场应答表现。',
    complementaryTag: '面试防失分',
  },
  T07_advisor: {
    tags: ['科研', '保研'],
    brief: '指导高效联系课题组与意向导师，打磨学术套磁信与研究兴趣陈述。',
    complementaryTag: '套磁沟通',
  },
  T08_phd: {
    tags: ['科研', '保研'],
    brief: '深度解析直博与申博路径，规划长期研究课题与学术潜力展示。',
    complementaryTag: '长期学术',
  },
  T09_career: {
    tags: ['求职', '工程'],
    brief: '围绕春招秋招与大厂实习，打磨技术栈深度、算法刷题与简历转化率。',
    complementaryTag: '职业回报',
  },
  T10_wellbeing: {
    tags: ['跨方向', '求职'],
    brief: '帮你拆解学业焦虑与时间冲突，建立可持续的每周执行节奏。',
    complementaryTag: '心理节奏',
  },
  AcademicPositioningAgent: {
    tags: ['保研', '跨方向'],
    brief: '结合成绩背景与学科优势，精准锚定冲/稳/保院校梯度与专业方向。',
    complementaryTag: '梯度定位',
  },
  PathwayStrategyAgent: {
    tags: ['保研', '求职'],
    brief: '统筹考研、保研与实习就业的双线时间账、里程碑与止损切换策略。',
    complementaryTag: '路径权衡',
  },
  CompetencyCoachingAgent: {
    tags: ['科研', '工程'],
    brief: '聚焦论文精读、代码基线复现与高含金量可验收作品落地。',
    complementaryTag: '科研能力',
  },
  TopicSupervisorAgent: {
    tags: ['跨方向', '保研', '求职'],
    brief: '整合多方视角分歧，把关官方口径核验清单与精力负荷风控。',
    complementaryTag: '统筹风控',
  },
}

function gradeLabelOf(grade?: number): string {
  const idx = Math.max(0, Math.min(4, Math.round(grade || 2) - 1))
  return `大${['一', '二', '三', '四', '五'][idx]}`
}

export function buildStudentSelfIntro(
  input: Partial<InterviewConfig> & {
    name?: string
    confusion?: string
  },
): string {
  const name = input.name?.trim() || '我'
  const major = input.major?.trim() || '本科相关专业'
  const gradeText = gradeLabelOf(input.grade)
  const hours = Math.max(1, Math.min(40, Math.round(input.weeklyHours || 8)))
  const courses = (input.courses ?? []).filter((c) => c.trim()).slice(0, 3)
  const background = input.background?.trim()
  const constraints = (input.constraints ?? []).filter((c) => c.trim()).slice(0, 2)
  const focus = input.goal?.trim() || input.confusion?.trim()

  const parts: string[] = [
    name === '我'
      ? `我是${major}${gradeText}在读学生，每周大约能抽出 ${hours} 小时课余时间。`
      : `我是${major}${gradeText}的${name}，每周大约能抽出 ${hours} 小时课余时间。`,
  ]
  if (courses.length) {
    parts.push(`目前已修或正在推进${courses.join('、')}。`)
  }
  if (background) {
    const cleanBg = background.replace(/[。！!]+$/, '')
    parts.push(`${cleanBg}。`)
  }
  if (constraints.length) {
    parts.push(`现阶段约束主要是${constraints.join('，')}。`)
  }
  if (focus) {
    const cleanFocus = focus.replace(/[。！!？?]+$/, '')
    parts.push(`目前最想理清的是：${cleanFocus}，希望不同立场的导师帮我拆解可验证的行动方案。`)
  } else {
    parts.push('希望各位导师结合我的基础与时间约束，帮我权衡最稳妥的下一步路线。')
  }
  return parts.join('')
}

export function teacherMetadata(role: RoleSnapshot): { tags: string[]; brief: string; complementaryTag: string } {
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
  const theme = getRoleTheme(role.id, role.name, role.expertise)
  return {
    tags,
    brief: `聚焦${role.expertise}方向，结合你的时间与基础拆解可执行路径。`,
    complementaryTag: theme.stanceTag,
  }
}

export interface ScoredStudentPersona {
  persona: StudentPersona
  similarity: number
}

const PERSONA_INTENT_RULES: ReadonlyArray<{
  key: 'career' | 'research' | 'postgrad' | 'cross' | 'engineering'
  pattern: RegExp
  matchTags: string[]
  strong: boolean
}> = [
  { key: 'career', pattern: /实习|春招|秋招|求职|简历|面试|大厂|找工作|就业|岗位|校招|offer/i, matchTags: ['求职', '实习'], strong: true },
  { key: 'research', pattern: /科研|论文|实验|直博|复现|进组|实验室|课题组|顶会|学术|读博|套磁/i, matchTags: ['科研'], strong: true },
  { key: 'postgrad', pattern: /保研|夏令营|绩点|推免|预推免|九推|排名|升学/i, matchTags: ['保研'], strong: true },
  { key: 'cross', pattern: /跨专业|跨考|转码|非科班|转行|转方向|信管|零基础|大模型应用/i, matchTags: ['跨方向'], strong: true },
  { key: 'engineering', pattern: /工程作品|工程项目|全栈|架构|开源|部署|代码项目/i, matchTags: ['工程'], strong: false },
]

function detectPersonaIntents(text: string): Array<(typeof PERSONA_INTENT_RULES)[number]> {
  const clean = (text || '').trim()
  if (!clean) return []
  return PERSONA_INTENT_RULES.filter((rule) => rule.pattern.test(clean))
}

export function rankStudentPersonasWithScore(input: {
  text: string
  major: string
  grade: number
  weeklyHours: number
}): ScoredStudentPersona[] {
  const textOnly = (input.text || '').trim()
  const signal = `${textOnly} ${input.major}`.toLowerCase()
  const activeIntents = detectPersonaIntents(textOnly)
  const strongIntents = activeIntents.filter((r) => r.strong)

  const raw = STUDENT_PERSONAS.map((p) => {
    let s = 14
    if (input.grade === p.grade) s += 12
    else if (Math.abs(input.grade - p.grade) === 1) s += 6
    if (input.major && (p.major.includes(input.major) || input.major.includes(p.major.slice(0, 2)))) s += 14
    if (Math.abs(input.weeklyHours - p.weeklyHours) <= 2) s += 6

    for (const tag of p.tags) {
      if (textOnly.toLowerCase().includes(tag.toLowerCase())) s += 10
    }

    const personaBlob = `${p.brief} ${p.confusion} ${p.background} ${p.coreNeeds.join(' ')}`.toLowerCase()
    for (const rule of activeIntents) {
      const hasTag = rule.matchTags.some((t) => p.tags.includes(t))
      const isPrimaryTag = rule.matchTags.includes(p.tags[0] ?? '')
      if (hasTag) {
        s += rule.strong ? 32 : 18
        if (isPrimaryTag) s += 14
        if (rule.pattern.test(personaBlob)) s += 8
      } else if (rule.strong) {
        s -= 16
      }
    }

    if (!strongIntents.length) {
      for (const rule of PERSONA_INTENT_RULES) {
        if (rule.pattern.test(signal) && rule.matchTags.some((t) => p.tags.includes(t))) {
          s += 10
        }
      }
    }

    return { persona: p, rawScore: s }
  })
  raw.sort((a, b) => b.rawScore - a.rawScore)
  const maxRaw = Math.max(40, raw[0]?.rawScore ?? 40)
  const minRaw = Math.min(0, raw[raw.length - 1]?.rawScore ?? 0)
  const span = Math.max(24, maxRaw - minRaw)
  return raw.map((item, idx) => {
    const ratio = (item.rawScore - minRaw) / span
    const similarity = Math.max(52, Math.min(98, Math.round(54 + ratio * 42 - idx * 1.5)))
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

export interface BackendTeacherRecommendation {
  id: string
  name?: string
  expertise?: string
  score: number
  reason: string
}

export function mergeBackendTeacherRecommendations(
  localRanked: RankedTeacher[],
  backendList: BackendTeacherRecommendation[],
): RankedTeacher[] {
  if (!backendList.length) return localRanked
  const byId = new Map<string, { item: BackendTeacherRecommendation; order: number }>()
  backendList.forEach((item, idx) => {
    if (item.id) byId.set(item.id, { item, order: idx })
  })

  const merged = localRanked.map((entry) => {
    const remote = byId.get(entry.role.id)
    if (!remote) return entry
    const normalizedPct = remote.item.score <= 1
      ? Math.round(remote.item.score * 100)
      : Math.round(remote.item.score)
    const matchPercent = Math.max(55, Math.min(99, normalizedPct || entry.matchPercent))
    const remoteReason = remote.item.reason?.trim()
    const matchReasons = remoteReason
      ? Array.from(new Set([remoteReason, ...entry.matchReasons])).slice(0, 3)
      : entry.matchReasons
    return {
      ...entry,
      score: remote.item.score <= 1 ? remote.item.score * 20 : remote.item.score,
      matchPercent,
      matchReasons,
    }
  })

  merged.sort((a, b) => {
    const oa = byId.get(a.role.id)?.order ?? 999
    const ob = byId.get(b.role.id)?.order ?? 999
    if (oa !== ob) return oa - ob
    return b.matchPercent - a.matchPercent
  })

  return merged.map((item, idx) => ({
    ...item,
    recommended: idx < Math.min(2, merged.length),
  }))
}

export function mergeLepisMatchReasons(
  localMatches: ScoredStudentPersona[],
  lepisMatches?: LepisArchetypeMatch[],
): MergedStudentMatch[] {
  const remote = lepisMatches ?? getSyncedLepisMatches()
  const remoteWithIntents = remote.map((m, rankIdx) => {
    const blob = `${m.cluster_name} ${m.stage_goal ?? ''} ${m.speaking_style ?? ''} ${m.reasons.join(' ')}`
    return {
      match: m,
      rankIdx,
      intents: detectPersonaIntents(blob),
      blob,
    }
  })

  const result = localMatches.map((item) => {
    const baseReasons: string[] = [
      `阶段匹配：${item.persona.shortTag} · 每周 ${item.persona.weeklyHours}h`,
      `核心关注：${item.persona.coreNeeds.slice(0, 2).join('、')}`,
    ]
    if (!remoteWithIntents.length) {
      return {
        persona: item.persona,
        similarity: item.similarity,
        reasons: baseReasons,
      }
    }

    let bestRemote: (typeof remoteWithIntents)[number] | undefined
    let bestOverlap = 0
    for (const candidate of remoteWithIntents) {
      let overlap = 0
      for (const rule of candidate.intents) {
        const hasTag = rule.matchTags.some((t) => item.persona.tags.includes(t))
        if (hasTag) {
          overlap += rule.strong ? 3 : 1.5
          if (rule.matchTags.includes(item.persona.tags[0] ?? '')) overlap += 2
        }
      }
      for (const tag of item.persona.tags) {
        if (candidate.blob.includes(tag)) overlap += 1
      }
      if (overlap > 0) {
        const rankWeight = Math.max(0.2, 1.4 - candidate.rankIdx * 0.25)
        const weighted = overlap * rankWeight
        if (weighted > bestOverlap) {
          bestOverlap = weighted
          bestRemote = candidate
        }
      }
    }

    if (!bestRemote) {
      return {
        persona: item.persona,
        similarity: item.similarity,
        reasons: baseReasons,
      }
    }

    const topRankBonus = bestRemote.rankIdx === 0 && bestOverlap >= 3 ? 6 : 0
    const mergedScore = bestRemote.match.match_percentage > 0
      ? Math.max(52, Math.min(99, Math.round(item.similarity * 0.58 + bestRemote.match.match_percentage * 0.42 + topRankBonus)))
      : item.similarity

    const lepisReasons = bestRemote.match.reasons?.slice(0, 2).map((r) => `后端画像匹配：${r}`) ?? []
    return {
      persona: item.persona,
      similarity: mergedScore,
      reasons: Array.from(new Set([...lepisReasons, ...baseReasons])).slice(0, 3),
      lepisMatch: bestRemote.match,
    }
  })

  result.sort((a, b) => b.similarity - a.similarity)
  return result
}

export interface StudentContextInput {
  major: string
  grade: number
  weeklyHours: number
  background?: string
  tags?: string[]
  goal?: string
  courses?: string[]
  constraints?: string[]
}

export function recommendTeachers(
  student: StudentContextInput,
  catalogRoles: RoleSnapshot[],
): RankedTeacher[] {
  const teachers = catalogRoles.filter((r) => r.type === 'teacher')
  const signalText = [
    student.major,
    student.background ?? '',
    student.goal ?? '',
    (student.tags ?? []).join(' '),
    (student.courses ?? []).join(' '),
    (student.constraints ?? []).join(' '),
  ].join(' ')
  const signalLower = signalText.toLowerCase()
  const gradeLabel = gradeLabelOf(student.grade)

  const scored = teachers.map((role) => {
    const meta = teacherMetadata(role)
    const theme = getRoleTheme(role.id, role.name, role.expertise)
    let score = 2
    const reasons: string[] = []

    const matchedTags = (student.tags ?? []).filter((tag) => meta.tags.includes(tag))
    if (matchedTags.length) {
      score += matchedTags.length * 4
      reasons.push(`直击你关注的方向标签：${matchedTags.slice(0, 2).join(' / ')}`)
    }

    const matchedKeywords = theme.keywords.filter((kw) => kw.length >= 2 && signalLower.includes(kw.toLowerCase()))
    if (matchedKeywords.length) {
      score += Math.min(6, matchedKeywords.length * 2)
      reasons.push(`命中画像关键词「${matchedKeywords.slice(0, 3).join('、')}」`)
    }

    if (/科研|论文|实验|读研|直博|复现|课题/.test(signalText) && meta.tags.includes('科研')) {
      score += 3
      if (reasons.length < 3) reasons.push('可评估论文基线复现与进组科研的真实门槛')
    }
    if (/工程|项目|开发|全栈|作品|开源|代码/.test(signalText) && meta.tags.includes('工程')) {
      score += 3
      if (reasons.length < 3) reasons.push(`擅长把每周 ${Math.round(student.weeklyHours || 8)} 小时拆成可验收工程里程碑`)
    }
    if (/保研|夏令营|绩点|升学|推免|排名/.test(signalText) && meta.tags.includes('保研')) {
      score += 3
      if (reasons.length < 3) reasons.push(`紧盯${gradeLabel}保研绩点安全线与时间节点`)
    }
    if (/实习|春招|秋招|求职|简历|大厂|面试|岗位/.test(signalText) && meta.tags.includes('求职')) {
      score += 3
      if (reasons.length < 3) reasons.push('从技术面试与简历转化视角倒推当下投入')
    }
    if (/跨|信管|非科班|自动化|大模型|AI|零基础|转方向/i.test(signalText) && meta.tags.includes('跨方向')) {
      score += 2.5
      if (reasons.length < 3) reasons.push(`熟悉从${student.major || '非科班'}切入的最小先修补齐路径`)
    }
    if (/焦虑|崩溃|压力|拖延|迷茫|内耗|失眠|来不及/.test(signalText) && role.id === 'T10_wellbeing') {
      score += 6
      reasons.unshift('检测到时间与情绪压力信号，适合优先稳住执行节奏')
    }

    if (student.grade >= 3 && (meta.tags.includes('保研') || meta.tags.includes('求职'))) {
      score += 2
      if (reasons.length < 3) reasons.push(`${gradeLabel}决策窗口紧迫，需要明确升学/求职优先级`)
    }
    if (student.grade <= 2 && (meta.tags.includes('科研') || meta.tags.includes('工程'))) {
      score += 1.5
      if (reasons.length < 3) reasons.push(`${gradeLabel}试错成本低，适合建立科研或工程核心筹码`)
    }
    if (student.weeklyHours <= 8 && (meta.tags.includes('工程') || role.id === 'T10_wellbeing' || meta.tags.includes('保研'))) {
      score += 1
      if (reasons.length < 3) reasons.push(`适配每周 ${student.weeklyHours} 小时零散预算的分块推进`)
    }

    if (reasons.length < 2) {
      const cleanAngle = theme.angle.length <= 32 ? theme.angle : (theme.angle.split(/[，。；]/)[0] || theme.angle)
      reasons.push(`提供「${theme.stanceTag}」互补视角：${cleanAngle}`)
    }

    return {
      role,
      tags: meta.tags,
      brief: meta.brief,
      score,
      recommended: false,
      complementaryTag: meta.complementaryTag,
      selfIntro: theme.selfIntro,
      stanceTag: theme.stanceTag,
      accent: theme.accent,
      matchReasons: Array.from(new Set(reasons)).slice(0, 3),
    }
  })

  scored.sort((a, b) => b.score - a.score)
  const maxScore = Math.max(8, scored[0]?.score ?? 8)

  const ranked: RankedTeacher[] = scored.map((item, idx) => {
    const ratio = item.score / maxScore
    const matchPercent = Math.max(55, Math.min(99, Math.round(58 + ratio * 38 - idx * 2)))
    return {
      ...item,
      matchPercent,
      recommended: idx < Math.min(2, scored.length) && item.score >= 3,
    }
  })

  return ranked
}

export function buildRecommendedLineup(
  teachers: RankedTeacher[],
  config: StudentContextInput,
  count = 3,
): RecommendedLineup {
  const targetCount = Math.max(2, Math.min(4, Math.min(count, teachers.length)))
  if (!teachers.length) {
    return {
      roleIds: [],
      teachers: [],
      summary: '暂无可选导师',
      coverageDimensions: [],
      conflictHint: '',
    }
  }

  const picked: RankedTeacher[] = []
  const coveredTags = new Set<string>()
  const coveredStances = new Set<string>()

  // Always pick the top-ranked primary match first
  picked.push(teachers[0])
  teachers[0].tags.forEach((t) => coveredTags.add(t))
  coveredStances.add(teachers[0].stanceTag)

  // Greedily pick complementary teachers balancing matchPercent + new perspectives
  while (picked.length < targetCount) {
    let bestCandidate: RankedTeacher | undefined
    let bestUtility = -Infinity
    for (const candidate of teachers) {
      if (picked.some((p) => p.role.id === candidate.role.id)) continue
      const newTagCount = candidate.tags.filter((t) => !coveredTags.has(t)).length
      const stanceBonus = coveredStances.has(candidate.stanceTag) ? 0 : 12
      const utility = candidate.matchPercent + newTagCount * 10 + stanceBonus
      if (utility > bestUtility) {
        bestUtility = utility
        bestCandidate = candidate
      }
    }
    if (!bestCandidate) break
    picked.push(bestCandidate)
    bestCandidate.tags.forEach((t) => coveredTags.add(t))
    coveredStances.add(bestCandidate.stanceTag)
  }

  const coverageDimensions = Array.from(new Set(picked.map((t) => t.complementaryTag)))
  const shortNames = picked.map((t) => t.role.name.split('·')[0].trim())
  const gradeLabel = gradeLabelOf(config.grade)
  const summary = `为${gradeLabel}${config.major || '同学'}（每周 ${Math.round(config.weeklyHours || 8)}h）匹配「${shortNames.join(' + ')}」${picked.length}人互补阵容，兼顾${coverageDimensions.join('、')}。`

  const hasResearchAndEng = coveredTags.has('科研') && coveredTags.has('工程')
  const hasPostgradAndCareer = coveredTags.has('保研') && coveredTags.has('求职')
  const conflictHint = hasPostgradAndCareer
    ? '保研节点与求职回报视角形成正面交锋，帮你看清时间冲突与双线止损点'
    : hasResearchAndEng
      ? '学术壁垒与工程交付双视角对撞，避免单一立场盲区'
      : '多维度互补把关，既给执行步骤也守风险边界'

  return {
    roleIds: picked.map((t) => t.role.id),
    teachers: picked,
    summary,
    coverageDimensions,
    conflictHint,
  }
}

function extractCompleteBackgroundClause(raw: string): string {
  const clean = raw.replace(/\s+/g, ' ').trim()
  if (!clean) return ''
  const firstSentence = (clean.split(/[。！？!?\n]+/).map((s) => s.trim()).find(Boolean) ?? clean)
    .replace(/[，、；：,;:]+$/, '')
  if (firstSentence.length <= 36) return firstSentence
  const clauses = firstSentence.split(/[，；,;]+/).map((s) => s.trim()).filter(Boolean)
  let acc = ''
  for (const clause of clauses) {
    const next = acc ? `${acc}，${clause}` : clause
    if (next.length <= 36) {
      acc = next
    } else {
      break
    }
  }
  return acc || firstSentence
}

export function suggestQuestions(
  student: StudentContextInput,
  selectedTeachers: RoleSnapshot[],
): string[] {
  const gradeLabel = gradeLabelOf(student.grade)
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
    questions.push('想在三个月内做出一个能写进简历的可交付工程作品，应该怎么拆解里程碑？')
  }
  if (teacherTags.has('保研')) {
    questions.push('冲刺保研时，绩点、科研经历和学科竞赛三者该如何分配这学期的精力？')
  }
  if (teacherTags.has('求职')) {
    questions.push('准备技术实习面试，如何把课程作业升级成面试官愿意深挖的工程亮点？')
  }
  if (teacherTags.has('跨方向') && !questions.some((q) => q.includes('跨'))) {
    questions.push(`从${major}切入大模型与智能体方向，最值得先补齐哪两块底层能力？`)
  }

  if (student.background?.trim()) {
    const clause = extractCompleteBackgroundClause(student.background)
    if (clause) {
      questions.unshift(`结合我「${clause}」的情况，这学期每周 ${hours} 小时最该聚焦哪一件事？`)
    }
  }

  return Array.from(new Set(questions)).slice(0, 4)
}
