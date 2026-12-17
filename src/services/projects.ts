import { computed, reactive, ref } from 'vue'
import type { Catalog } from '../domain/catalog'
import type {
  Evidence,
  InterviewConfig,
  Recommendation,
  RoleSnapshot,
  SessionResult,
  SessionSnapshot,
  Turn,
} from '../domain/interview'
import { readExport } from '../domain/validateInterview'
import { defaultReplayCase, findReplayCase, replayCases, replayFrame, resetReplay } from './replay'
import { getRoleTheme } from './roleTheme'
import {
  deleteMyServerProject,
  fetchMyServerProjects,
  isServerAuthenticated,
  upsertMyServerProject,
  type ServerProjectRecord,
} from './serverMode'

export type ProjectMode = 'replay' | 'local' | 'live'

export interface SidebarProject {
  id: string
  mode: ProjectMode
  title: string
  pinned: boolean
  updatedAt: number
  builtin?: boolean
  config?: InterviewConfig
  liveStatus?: SessionSnapshot['status']
  liveTurns?: number
  liveMaxTurns?: number
  liveRoles?: RoleSnapshot[]
}

export interface LocalFollowUpOptions {
  targetRoleId?: string
  directive?: string
}

interface LocalSimulation {
  id: string
  title: string
  snapshots: SessionSnapshot[]
  frame: number
  result: SessionResult
  evidence: Evidence[]
}

const PROJECTS_KEY = 'zhiwu:projects:v1'
const LOCALS_KEY = 'zhiwu:local-sims:v1'

export const defaultLocalCatalog: Catalog = {
  presets: [
    {
      id: 'preset-research-eng',
      title: '科研入门还是工程实践',
      config: {
        major: '软件工程',
        grade: 2,
        goal: '每周可用时间有限，比较科研入门和工程实践该怎么选，同时守住专业课绩点',
        weeklyHours: 8,
        maxTurns: 4,
        courses: ['数据结构', '操作系统', '计算机网络'],
        background: '课内绩点排名前 22%，做过课内全栈项目但尚未读过顶会论文，缺公开开源履历。',
        constraints: ['周中仅 45–60 分钟零散时段', '仅周末有半天整块专注时间'],
      },
      roleIds: ['stu-default', 'teacher-research', 'teacher-engineering', 'teacher-postgrad'],
    },
    {
      id: 'preset-grad-intern',
      title: '准备保研还是先找实习',
      config: {
        major: '计算机科学与技术',
        grade: 3,
        goal: '大三上学期在保研夏令营和暑期大厂实习之间做取舍，避免双线踏空',
        weeklyHours: 12,
        maxTurns: 4,
        courses: ['算法设计', '机器学习', '数据库系统'],
        background: '绩点排名前 12%，有院级竞赛经历但缺少一作论文，夏令营与暑期实习面试撞期。',
        constraints: ['4–6 月时间窗口高度重叠', '需兼顾大三下专业限选课结课'],
      },
      roleIds: ['stu-default', 'teacher-postgrad', 'teacher-career', 'teacher-research'],
    },
    {
      id: 'preset-cross-major',
      title: '跨方向切入大模型应用',
      config: {
        major: '信息管理与信息系统',
        grade: 2,
        goal: '非计算机专业如何利用课余时间建立 AI 工程与研究基础，做出非套壳作品',
        weeklyHours: 10,
        maxTurns: 4,
        courses: ['Python 程序设计', '概率统计', '数据挖掘'],
        background: '具备基础 Python 与业务分析能力，但缺少数据结构与系统工程背景，容易信息焦虑。',
        constraints: ['非科班先修薄弱', '希望避免刷网课拖延与半途而废'],
      },
      roleIds: ['stu-default', 'teacher-engineering', 'teacher-research', 'teacher-career'],
    },
  ],
  roles: [
    {
      id: 'stu-default',
      type: 'student',
      name: '林同学',
      expertise: '本科在读',
      knowledgeBoundary: '本人已修课程、时间安排与真实困惑',
    },
    {
      id: 'teacher-research',
      type: 'teacher',
      name: '周教授 · 科研训练',
      expertise: '科研入门',
      knowledgeBoundary: '论文精读、基线复现与实验室入门要求',
    },
    {
      id: 'teacher-engineering',
      type: 'teacher',
      name: '陈老师 · 工程实践',
      expertise: '工程实践',
      knowledgeBoundary: '软件工程项目拆分、代码规范与可交付作品',
    },
    {
      id: 'teacher-postgrad',
      type: 'teacher',
      name: '李老师 · 升学规划',
      expertise: '升学保研',
      knowledgeBoundary: '保研时间线、夏令营材料与科研竞赛加分项',
    },
    {
      id: 'teacher-career',
      type: 'teacher',
      name: '王导师 · 实习求职',
      expertise: '实习求职',
      knowledgeBoundary: '技术面试准备、实习时间窗口与简历项目打磨',
    },
  ],
  fields: {
    major: { required: true, minLength: 1, maxLength: 40 },
    grade: { required: true, min: 1, max: 5 },
    goal: { required: true, minLength: 2, maxLength: 200 },
    weeklyHours: { required: true, min: 1, max: 40 },
    maxTurns: { required: true, min: 2, max: 8 },
    courses: { required: false },
    background: { required: false },
    constraints: { required: false },
  },
}

const builtinReplayProjects: SidebarProject[] = replayCases.map((replayCase, index) => ({
  id: replayCase.snapshots[0].id,
  mode: 'replay',
  title: replayCase.title,
  pinned: false,
  updatedAt: Date.now() - index * 1000,
  builtin: true,
  config: replayCase.snapshots[0].config,
}))

function loadJson<T>(key: string, fallback: T): T {
  try {
    const raw = localStorage.getItem(key)
    return raw ? (JSON.parse(raw) as T) : fallback
  } catch {
    return fallback
  }
}

function saveJson(key: string, value: unknown) {
  try {
    localStorage.setItem(key, JSON.stringify(value))
  } catch {
    // Ignore storage quota errors in restricted environments
  }
}

const state = reactive({
  projects: loadJson<SidebarProject[]>(PROJECTS_KEY, [...builtinReplayProjects]),
  locals: loadJson<Record<string, LocalSimulation>>(LOCALS_KEY, {}),
})

for (const builtinItem of [...builtinReplayProjects].reverse()) {
  const existing = state.projects.find((p) => p.id === builtinItem.id && p.mode === 'replay')
  if (!existing) {
    state.projects.unshift({ ...builtinItem })
  } else {
    existing.builtin = true
    existing.title = builtinItem.title
    existing.config = builtinItem.config
  }
}

function persist() {
  saveJson(PROJECTS_KEY, state.projects)
  saveJson(LOCALS_KEY, state.locals)
}

export const allProjects = computed(() => {
  return [...state.projects].sort((a, b) => {
    if (a.pinned !== b.pinned) return a.pinned ? -1 : 1
    return b.updatedAt - a.updatedAt
  })
})

export function findProject(mode: ProjectMode, id: string) {
  return state.projects.find((p) => p.mode === mode && p.id === id)
}

function toServerProject(item: SidebarProject): ServerProjectRecord {
  return {
    id: item.id,
    mode: item.mode,
    title: item.title,
    pinned: item.pinned,
    updatedAt: item.updatedAt,
    config: item.config as Record<string, unknown> | undefined,
    liveStatus: item.liveStatus,
    liveTurns: item.liveTurns,
    liveMaxTurns: item.liveMaxTurns,
    liveRoles: item.liveRoles,
  }
}

function mirrorProjectToServer(item: SidebarProject) {
  if (!isServerAuthenticated.value || item.builtin || item.mode !== 'live') return
  void upsertMyServerProject(toServerProject(item)).catch(() => {})
}

export async function syncProjectsWithServer(): Promise<number> {
  if (!isServerAuthenticated.value) return 0
  const remote = await fetchMyServerProjects()
  const remoteLiveIds = new Set(remote.filter((p) => p.mode === 'live').map((p) => p.id))
  state.projects = state.projects.filter((p) => p.mode !== 'live' || remoteLiveIds.has(p.id))
  for (const r of remote) {
    const existing = findProject(r.mode, r.id)
    if (existing) {
      if (r.updatedAt >= existing.updatedAt) {
        existing.title = r.title
        existing.pinned = Boolean(r.pinned)
        existing.updatedAt = r.updatedAt
        if (r.config) existing.config = r.config as unknown as InterviewConfig
        if (r.liveStatus) existing.liveStatus = r.liveStatus
        if (typeof r.liveTurns === 'number') existing.liveTurns = r.liveTurns
        if (typeof r.liveMaxTurns === 'number') existing.liveMaxTurns = r.liveMaxTurns
        if (r.liveRoles) existing.liveRoles = r.liveRoles
      }
    } else {
      state.projects.unshift({
        id: r.id,
        mode: r.mode,
        title: r.title,
        pinned: Boolean(r.pinned),
        updatedAt: r.updatedAt,
        config: r.config as unknown as InterviewConfig | undefined,
        liveStatus: r.liveStatus,
        liveTurns: r.liveTurns,
        liveMaxTurns: r.liveMaxTurns,
        liveRoles: r.liveRoles,
      })
    }
  }
  persist()
  return remote.length
}

export function clearSyncedServerProjects(): void {
  state.projects = state.projects.filter((p) => p.mode !== 'live')
  persist()
}

export function togglePinProject(mode: ProjectMode, id: string) {
  const item = findProject(mode, id)
  if (!item) return
  item.pinned = !item.pinned
  persist()
  mirrorProjectToServer(item)
}

export function renameProject(mode: ProjectMode, id: string, title: string) {
  const clean = title.trim()
  if (!clean) return
  const item = findProject(mode, id)
  if (!item) return
  item.title = clean
  item.updatedAt = Date.now()
  if (mode === 'local' && state.locals[id]) {
    state.locals[id].title = clean
  }
  persist()
  mirrorProjectToServer(item)
}

export function deleteProject(mode: ProjectMode, id: string) {
  const index = state.projects.findIndex((p) => p.mode === mode && p.id === id)
  if (index === -1 || state.projects[index].builtin) return false
  state.projects.splice(index, 1)
  if (mode === 'local') delete state.locals[id]
  persist()
  if (mode === 'live' && isServerAuthenticated.value) {
    void deleteMyServerProject(id).catch(() => {})
  }
  return true
}

export function registerLiveProject(snapshot: SessionSnapshot) {
  const existing = findProject('live', snapshot.id)
  const title = snapshot.config.goal.slice(0, 22) || '实时圆桌'
  const progressCount = snapshot.progress.completedRounds ?? snapshot.turns.length
  let target: SidebarProject
  if (existing) {
    existing.updatedAt = Date.now()
    existing.config = snapshot.config
    existing.liveStatus = snapshot.status
    existing.liveTurns = progressCount
    existing.liveMaxTurns = snapshot.config.maxTurns
    existing.liveRoles = snapshot.roles
    target = existing
  } else {
    target = {
      id: snapshot.id,
      mode: 'live',
      title,
      pinned: false,
      updatedAt: Date.now(),
      config: snapshot.config,
      liveStatus: snapshot.status,
      liveTurns: progressCount,
      liveMaxTurns: snapshot.config.maxTurns,
      liveRoles: snapshot.roles,
    }
    state.projects.unshift(target)
  }
  persist()
  mirrorProjectToServer(target)
}

function resolveLocalRoles(
  roleIds: string[],
  roleOverrides?: Record<string, Partial<Pick<RoleSnapshot, 'name' | 'expertise' | 'knowledgeBoundary'>>>,
) {
  return roleIds
    .map((roleId) => {
      const found = defaultLocalCatalog.roles.find((role) => role.id === roleId)
      if (!found) return undefined
      const override = roleOverrides?.[roleId]
      return override
        ? {
            ...found,
            name: override.name?.trim() || found.name,
            expertise: override.expertise?.trim() || found.expertise,
            knowledgeBoundary: override.knowledgeBoundary?.trim() || found.knowledgeBoundary,
          }
        : { ...found }
    })
    .filter((role): role is RoleSnapshot => Boolean(role))
}

function validLocalRoles(roles: RoleSnapshot[], roleIds: string[]) {
  return roles.length >= 2 && roles.length <= 6 && roles.length === roleIds.length &&
    new Set(roleIds).size === roleIds.length && roles.some((role) => role.type === 'student') &&
    roles.some((role) => role.type === 'teacher')
}

type TeacherArchetype =
  | 'research'
  | 'engineering'
  | 'postgrad'
  | 'career'
  | 'cross'
  | 'exam'
  | 'interview'
  | 'wellbeing'

function shortRoleName(role: RoleSnapshot): string {
  return role.name.split('·')[0]?.trim() || role.name
}

function gradeLabel(grade: number): string {
  return ['大一', '大二', '大三', '大四', '研一'][Math.max(0, Math.min(4, Math.round(grade) - 1))] ?? `大${grade}`
}

function classifyTeacher(role: RoleSnapshot): TeacherArchetype {
  const id = role.id
  if (id === 'teacher-research' || id === 'res' || id === 'T05_research' || id === 'T07_advisor' || id === 'T08_phd') return 'research'
  if (id === 'teacher-engineering' || id === 'eng') return 'engineering'
  if (id === 'teacher-postgrad' || id === 'T01_positioning' || id === 'T02_recommendation') return 'postgrad'
  if (id === 'teacher-career' || id === 'T09_career') return 'career'
  if (id === 'T04_cross') return 'cross'
  if (id === 'T03_exam') return 'exam'
  if (id === 'T06_interview') return 'interview'
  if (id === 'T10_wellbeing') return 'wellbeing'
  const text = `${role.name} ${role.expertise}`
  if (/科研|论文|博|套磁/.test(text)) return 'research'
  if (/工程|项目|开发|代码/.test(text)) return 'engineering'
  if (/保研|升学|推免|院校/.test(text)) return 'postgrad'
  if (/求职|实习|就业/.test(text)) return 'career'
  if (/跨/.test(text)) return 'cross'
  if (/考研|初试/.test(text)) return 'exam'
  if (/面试|复试/.test(text)) return 'interview'
  if (/心态|焦虑|时间/.test(text)) return 'wellbeing'
  return 'engineering'
}

const DISTRESS_RE = /(焦虑|崩溃|压力|失眠|拖延|迷茫|学不下去|内耗|撑不住)/

function buildEvidenceForTeacher(id: string, teacher: RoleSnapshot, index: number): Evidence {
  const kind = classifyTeacher(teacher)
  const evId = `${id}-ev-${index + 1}`
  switch (kind) {
    case 'research':
      return {
        id: evId,
        status: 'available',
        exportStatus: 'available',
        label: '全国硕士研究生招生工作管理规定（科研潜质与复现能力参考）',
        locator: '研招网公开政策 · 创新能力与学术实践考察口径',
        excerpt: '高校推免与复试考核重点评估学生的专业基础、实验复现能力与独立分析素养；本科阶段完整可查的基线复现记录与消融对照笔记，比空泛的科研兴趣陈述更具说服力。',
        sourceUrl: 'https://yz.chsi.com.cn/kyzx/jybzc/',
      }
    case 'engineering':
      return {
        id: evId,
        status: 'available',
        exportStatus: 'available',
        label: '中科院软件所「开源之夏 OSPP」工程实践与里程碑验收指南',
        locator: '学生项目执行规范 · 原子 Issue 与自动化测试标准',
        excerpt: '高质量工程交付强调双周里程碑、一键可复现脚本、核心单元测试与量化性能基准；将大任务拆解为 45–60 分钟原子 Issue，能够显著降低课余时间零散学生的中途放弃率。',
        sourceUrl: 'https://summer-ospp.ac.cn/',
      }
    case 'postgrad':
      return {
        id: evId,
        status: 'available',
        exportStatus: 'available',
        label: '全国推免服务系统与高校推免资格审查口径说明',
        locator: '学信网推免平台 · 核心绩点排名与综合加分原则',
        excerpt: '推免资格遴选普遍以核心专业课学业成绩（绩点排名）为基础门槛，并结合科研成果与学科竞赛择优评定；具体排名线与加分规则须以本校教务处当年正式文件为准。',
        sourceUrl: 'https://yz.chsi.com.cn/tm/',
      }
    case 'career':
      return {
        id: evId,
        status: 'available',
        exportStatus: 'available',
        label: '国家大学生就业服务平台 · 技术研发岗实习与校招能力模型',
        locator: '研发岗简历筛查与面试深挖核验要点',
        excerpt: '技术类实习与校招面试优先考察候选人在真实工程约束下量化指标（时延、吞吐、测试覆盖率）与排查故障的能力；附带公开代码仓库和基准报告的项目显著优于课程作业。',
        sourceUrl: 'https://www.ncss.cn/',
      }
    case 'cross':
      return {
        id: evId,
        status: 'available',
        exportStatus: 'available',
        label: '研招网跨专业申请与先修基础核验说明',
        locator: '跨学科转型 · 核心先修能力与自证作品参考',
        excerpt: '非科班跨方向切入软件与人工智能领域，应优先补齐数据结构、工程编程与概率统计底座，并通过可运行、带评测数据的跨学科作品证明迁移能力。',
        sourceUrl: 'https://yz.chsi.com.cn/kyzx/',
      }
    case 'wellbeing':
      return {
        id: evId,
        status: 'available',
        exportStatus: 'available',
        label: '教育部高校学生心理健康与学业节律支持指引',
        locator: '学业焦虑降噪与最小反馈闭环原则',
        excerpt: '面对信息过载引发的拖延与焦虑，屏蔽比较型干扰源、将任务缩减为 30–45 分钟可即时验证的小动作，并维持规律睡眠，是恢复执行掌控感的有效方式。',
        sourceUrl: 'https://www.moe.gov.cn/',
      }
    case 'exam':
    case 'interview':
    default:
      return {
        id: evId,
        status: 'available',
        exportStatus: 'available',
        label: `研招网公开政策 · ${teacher.expertise}核验要点`,
        locator: '官方招生考核口径与阶段备考规范',
        excerpt: '招生考核坚持真实能力导向，要求学生围绕真实背景建立可核查的阶段复习与陈述底稿，所有政策细节均以目标院校当年官网招生简章为准。',
        sourceUrl: 'https://yz.chsi.com.cn/kyzx/jybzc/',
      }
  }
}

function hasBalancedBrackets(text: string): boolean {
  const pairs: Array<[string, string]> = [
    ['（', '）'],
    ['(', ')'],
    ['「', '」'],
    ['“', '”'],
    ['【', '】'],
  ]
  for (const [open, close] of pairs) {
    let depth = 0
    for (const ch of text) {
      if (ch === open) depth++
      else if (ch === close) depth = Math.max(0, depth - 1)
    }
    if (depth !== 0) return false
  }
  return true
}

function summarizeCompleteSentences(raw: string, maxChars = 240): string {
  const clean = raw.trim()
  if (!clean) return ''
  if (clean.length <= maxChars && /[。！？!?]$/.test(clean) && hasBalancedBrackets(clean)) {
    return clean
  }
  // Find the last full sentence boundary (。！？) within maxChars whose prefix has balanced brackets
  const cap = Math.min(clean.length, maxChars)
  let bestEnd = -1
  for (let i = 0; i < cap; i++) {
    const ch = clean[i]
    if (ch === '。' || ch === '！' || ch === '？') {
      const candidate = clean.slice(0, i + 1)
      if (hasBalancedBrackets(candidate)) bestEnd = i + 1
    }
  }
  if (bestEnd >= 24) return clean.slice(0, bestEnd)

  // If the first sentence itself exceeds maxChars, keep the entire first complete sentence cleanly
  for (let i = 0; i < clean.length; i++) {
    const ch = clean[i]
    if (ch === '。' || ch === '！' || ch === '？') {
      const candidate = clean.slice(0, i + 1)
      if (hasBalancedBrackets(candidate)) return candidate
    }
  }
  return /[。！？!?]$/.test(clean) ? clean : `${clean}。`
}

function trimClauseSnippet(raw: string, maxChars: number): string {
  const clean = raw.trim().replace(/[。！？!?；;，,、]+$/, '')
  if (clean.length <= maxChars) return clean
  const head = clean.slice(0, maxChars)
  const breakIdx = Math.max(head.lastIndexOf('，'), head.lastIndexOf('、'), head.lastIndexOf('；'), head.lastIndexOf('。'))
  if (breakIdx >= Math.floor(maxChars * 0.45)) {
    const clipped = head.slice(0, breakIdx).replace(/[（(「“【]+$/, '').trim()
    if (clipped && hasBalancedBrackets(clipped)) return clipped
  }
  const safeHead = head.replace(/[，,、；;：:（(「“【]+$/, '').trim()
  return safeHead.length < clean.length ? `${safeHead}…` : safeHead
}

function buildTeacherRoundText(
  teacher: RoleSnapshot,
  config: InterviewConfig,
  round: number,
  prevTeacher: RoleSnapshot | undefined,
  extraContext?: string,
): { topic: string; text: string; kind: Recommendation['kind'] } {
  const kind = classifyTeacher(teacher)
  const gText = gradeLabel(config.grade)
  const hours = config.weeklyHours
  const courses = (config.courses ?? []).slice(0, 3).join('、') || `${config.major}核心专业课`
  const prevName = prevTeacher ? shortRoleName(prevTeacher) : ''
  const clashPrefix = prevName ? `补充并回应${prevName}刚才的判断：` : ''
  const bgSnippet = config.background?.trim() ? `结合你提到的「${trimClauseSnippet(config.background, 28)}」` : `结合你${gText}${config.major}的当前基础`
  const goalSnippet = trimClauseSnippet(config.goal, 26)
  const weekdaySlot = Math.max(1, Math.round(hours * 0.45))
  const weekendSlot = Math.max(2, Math.round((hours - weekdaySlot) * 10) / 10)

  if (round === 1) {
    switch (kind) {
      case 'research':
        return {
          topic: '科研门槛与基线验证',
          kind: 'role_opinion',
          text: `${clashPrefix}${bgSnippet}，每周 ${hours} 小时想试水科研，核心不是盲目找“宏大创新点”，而是把时间切出整块先过基线复现关。我建议前 4 周只锁 1 篇与你已修${courses}直接相关的开源论文，利用周中 ${weekdaySlot} 小时精读方法节与画消融表，周末留出 ${weekendSlot} 小时整块跑通官方代码并核对主表指标（误差压在 2% 内）。能独立讲清一次边界失效原因，再去套磁课题组才不会被敷衍。`,
        }
      case 'engineering':
        return {
          topic: '工程交付与原子拆解',
          kind: 'role_opinion',
          text: `${clashPrefix}我必须提醒一个现实风险：每周只有 ${hours} 小时时，如果一头扎进缺乏文档的学术环境配置，极容易连续两周卡死在依赖报错里颗粒无收。站在工程交付视角，把你围绕「${goalSnippet}」的目标落成一个小而硬核的可运行系统，按周中每次 45 分钟拆成原子 Issue（写单测、修边界、补接口），周末 ${weekendSlot} 小时做压测和性能剖析，4 周就能沉淀一个带一键运行脚本和性能数据的公开仓库，确定性高得多。`,
        }
      case 'postgrad':
        return {
          topic: '保研时间线与绩点红线',
          kind: 'fact',
          text: `${clashPrefix}在选科研还是工程之前，我必须先帮你算清${gText}的升学底账：高校推免遴选始终以核心专业课绩点排名为硬入场券，任何课外投入只要挤占了${courses}的复习导致排名掉出安全区，就是得不偿失。在每周 ${hours} 小时的约束下，我主张先划出两晚专业课零占用红线，其余时间单点押注一项既能进保研材料、又能留作复试追问素材的可验证成果，绝不在两条线上同时透支。`,
        }
      case 'career':
        return {
          topic: '实习窗口与简历转化',
          kind: 'role_opinion',
          text: `${clashPrefix}我直接站在技术面试官的桌对面给结论：招聘筛简历最反感没有约束、没有指标的课程作业。围绕「${goalSnippet}」，无论你前 4 周选复现还是做工程，都必须把产出锚定到岗位能验证的数字上——比如响应延迟降了多少、单测覆盖率是否过 70%、有没有合并进真实开源社区的 PR。按这个标准做出来，冲升学能讲清深度，万一转战春招/暑期实习也能直接过初筛、顶住三连深挖。`,
        }
      case 'cross':
        return {
          topic: '跨专业最小先修补齐',
          kind: 'role_opinion',
          text: `${clashPrefix}非科班或跨方向切入最怕一上来照着科班四年课表焦虑地全面铺开。${bgSnippet}，你每周 ${hours} 小时应该坚决做减法：前 6 周只补最关键的两块底座（工程级编程/数据结构 + 目标方向核心检索或系统工具链），同时用你原有专业视角做一个聚焦真实痛点的最小自证作品，让导师和面试官一眼看见你的可迁移优势。`,
        }
      case 'wellbeing':
        return {
          topic: '情绪护航与节律稳态',
          kind: 'fact',
          text: `${clashPrefix}先稳住呼吸，你现在把所有远期焦虑全压在这周的 ${hours} 小时里，反而最容易造成信息过载和拖延。在推进技术动作之前，先把每周固定成可重复的轻节律：周中挑三天每天只做 45 分钟有明确起止点的小任务，周末保留半天整块验证并留出完整休息时段。只有节奏可持续，你在${gText}的积累才能滚起雪球。`,
        }
      case 'interview':
      case 'exam':
      default:
        return {
          topic: `${teacher.expertise}关键抓手`,
          kind: 'role_opinion',
          text: `${clashPrefix}${bgSnippet}，在每周 ${hours} 小时预算下推进「${goalSnippet}」，切忌只看不练。建议前 2 周明确目标院校或岗位的硬考核指标，把每周拆出 ${weekdaySlot} 小时做高频题/核心拆解、${weekendSlot} 小时做模拟输出与复盘纠偏，用可量化进步替代主观焦虑。`,
        }
    }
  }

  // Round 2+ or follow-up deep execution & convergence
  const focusNote = extraContext ? `针对你刚聚焦的「${trimClauseSnippet(extraContext, 28)}」，` : ''
  switch (kind) {
    case 'research':
      return {
        topic: '4 周科研适配体检与止损',
        kind: 'model_inference',
        text: `${clashPrefix}${focusNote}我给你三条 4 周后的硬分流信号：① 能否独立读完目标论文核心方法节并复述实验假设；② 能否复现基线并定位至少 1 处边界失效原因；③ 周末连续调试 ${weekendSlot} 小时后是否仍有探索欲而非极度耗竭。命中 ≥2 条，第 5 周立刻带复现笔记和对照图表联系课题组导师；不足 2 条则果断转向工程作品路线，零沉没成本。`,
      }
    case 'engineering':
      return {
        topic: '原子周排班与工程验收红线',
        kind: 'role_opinion',
        text: `${clashPrefix}${focusNote}把每周 ${hours} 小时钉死成四步验收红线：周一/三/五晚各 45 分钟只做文档拆解与小粒提交，严禁熬夜改大架构；周末 ${weekendSlot} 小时集中攻关压测与核心逻辑。第 4 周末必须交付：① 一键复现/启动脚本；② 核心模块单测覆盖 ≥70%；③ 一份含真实耗时/内存/吞吐对比的实验记录；④ 至少 1 篇结构化踩坑复盘。`,
      }
    case 'postgrad':
      return {
        topic: '绩点保护与阶段止损开关',
        kind: 'model_inference',
        text: `${clashPrefix}${focusNote}把止损红线写进这学期的日历：一旦${courses}的阶段测验或实验成绩低于 85 分，立刻把课外投入从 ${hours} 小时压半到 ${Math.max(2, Math.round(hours / 2))} 小时优先保绩点；如果专业课稳在前列，则在第 4 周末整理一页成果摘要，同步核查本院推免细则、大创/SRTP 立项窗口与意向夏令营门槛，确保每一步都踩在官方节点上。`,
      }
    case 'career':
      return {
        topic: '面试防深挖与本周首步',
        kind: 'role_opinion',
        text: `${clashPrefix}${focusNote}为了防止做完项目却在面试里讲不明白，从第一周起就按“三层底稿”同步记录：① 90 秒讲清问题场景与个人唯一负责模块；② 写下 3 个“为什么选方案 A 放弃方案 B”的真实权衡数据；③ 保留 1 个线上/压测故障排查过程。本周 7 天内就完成选题定界和仓库初始化，下周末前拿到第一组可对比基准数字。`,
      }
    case 'wellbeing':
      return {
        topic: '防复发节律与最小首步',
        kind: 'role_opinion',
        text: `${clashPrefix}${focusNote}为了防止两周后因为比较心态再次内耗，我们加一条“防过载护栏”：周中只保留 1 份主线文档，关闭无关焦虑帖，每次只完成 1 个 30–45 分钟可划勾的小条目；周日晚花 20 分钟只记录“本周完成的三件小事”而非自我批评。稳住情绪和睡眠，你就能把这 ${hours} 小时真正兑现为持续产出。`,
      }
    default:
      return {
        topic: `${teacher.expertise}行动收敛`,
        kind: 'model_inference',
        text: `${clashPrefix}${focusNote}综合本轮各位导师的约束边界，建议本周先锁定最小验证范围并在 4 周末复盘耗时、产出质量与核心课影响三项指标；达标即加码投入，未达标及时收缩范围调整路线。`,
      }
  }
}

function buildResultFromTurns(
  id: string,
  config: InterviewConfig,
  roles: RoleSnapshot[],
  turns: Turn[],
  evidence: Evidence[],
): SessionResult {
  const teacherIds = new Set(roles.filter((r) => r.type === 'teacher').map((r) => r.id))
  const teacherTurns = turns.filter((t) => teacherIds.has(t.roleId))
  const evidenceIdsSet = new Set(evidence.map((e) => e.id))
  const finalOpenQuestions = [...(turns.at(-1)?.progressAfter.openQuestions ?? [])]

  // Keep latest turn per teacher plus any high-value earlier fact/inference turn (up to 6 recs)
  const seenRoleTurn = new Set<string>()
  const pickedTurns: Turn[] = []
  const byRoleLatest = new Map<string, Turn>()
  for (const t of teacherTurns) {
    byRoleLatest.set(t.roleId, t)
  }
  for (const role of roles) {
    if (role.type !== 'teacher') continue
    const firstTurn = teacherTurns.find((t) => t.roleId === role.id)
    const latestTurn = byRoleLatest.get(role.id)
    if (firstTurn && !seenRoleTurn.has(firstTurn.id)) {
      pickedTurns.push(firstTurn)
      seenRoleTurn.add(firstTurn.id)
    }
    if (latestTurn && !seenRoleTurn.has(latestTurn.id) && pickedTurns.length < 5) {
      pickedTurns.push(latestTurn)
      seenRoleTurn.add(latestTurn.id)
    }
  }

  const recommendations: Recommendation[] = pickedTurns.map((turn, idx) => {
    const role = roles.find((r) => r.id === turn.roleId)!
    const arch = classifyTeacher(role)
    const kind: Recommendation['kind'] =
      idx === 0 && (arch === 'postgrad' || arch === 'wellbeing')
        ? 'fact'
        : idx === pickedTurns.length - 1 && pickedTurns.length >= 2
          ? 'model_inference'
          : 'role_opinion'
    const validEvIds = turn.decision.evidenceIds.filter((eid) => evidenceIdsSet.has(eid))
    return {
      id: `${id}-rec-${idx + 1}`,
      roleId: turn.roleId,
      turnId: turn.id,
      text: summarizeCompleteSentences(turn.text, 240),
      conditions: [
        `学生画像：${gradeLabel(config.grade)}${config.major} · 每周 ${config.weeklyHours} 小时`,
        ...(config.constraints?.slice(0, 1) ?? ['保留每周固定复盘与核验节点']),
      ],
      kind,
      evidenceIds: validEvIds,
      pendingChecks: idx === pickedTurns.length - 1 ? [...finalOpenQuestions] : finalOpenQuestions.slice(0, 1),
    }
  })

  return {
    sessionId: id,
    recommendations,
    openQuestions: finalOpenQuestions,
    evidenceIndex: evidence.map((item) => (item.status === 'available' ? { ...item } : {
      id: item.id,
      status: item.status,
      exportStatus: item.exportStatus,
      label: item.label,
      locator: item.locator,
    })),
  }
}

function buildLocalSimulation(
  id: string,
  title: string,
  config: InterviewConfig,
  roles: RoleSnapshot[],
): LocalSimulation {
  const student = roles.find((role) => role.type === 'student')!
  const teachers = roles.filter((role) => role.type === 'teacher')
  const hours = config.weeklyHours
  const maxTurns = Math.max(2, Math.min(8, Math.round(config.maxTurns || 4)))
  const coursesText = (config.courses ?? []).filter(Boolean).join('、')
  const constraintsText = (config.constraints ?? []).filter(Boolean).join('；')
  const hasDistress = DISTRESS_RE.test(`${config.goal} ${config.background ?? ''} ${constraintsText}`)

  const evidence: Evidence[] = teachers.map((teacher, index) => buildEvidenceForTeacher(id, teacher, index))
  if (teachers.length >= 2) {
    evidence.push({
      id: `${id}-ev-restricted`,
      status: 'restricted',
      exportStatus: 'restricted',
      label: `${config.major}往届学生圆桌复盘案例集`,
      locator: `资料编号 ${id}-ev-restricted（校内教学复盘语料）；公开转载与原文导出授权待项目组复核`,
    })
  }
  const evByTeacherId = new Map<string, string>(teachers.map((t, i) => [t.id, evidence[i].id]))

  const orderedTeachers = [...teachers]
  if (hasDistress) {
    const wbIdx = orderedTeachers.findIndex((t) => classifyTeacher(t) === 'wellbeing')
    if (wbIdx > 0) {
      const [wb] = orderedTeachers.splice(wbIdx, 1)
      orderedTeachers.unshift(wb)
    }
  }

  const finalOpenQuestions = [
    `向${config.major}所在院系教务或导师核实本学期推免口径、科研立项或实践学分认定细则。`,
    `在未来 7 天内完成首个 45 分钟验证任务并记录真实耗时，再校准每周 ${hours} 小时的切块计划。`,
  ]

  const turns: Turn[] = []
  const covered = new Set<string>()
  const profileTag = `命中画像【${gradeLabel(config.grade)}·${config.major}·每周${hours}小时${hasDistress ? '·高压力信号' : ''}】`

  function pushTurn(params: {
    role: RoleSnapshot
    round: number
    completedRounds: number
    topic: string
    text: string
    action: Turn['decision']['action']
    reason: string
    evidenceIds: string[]
    openQuestions: string[]
    isSupplement?: boolean
    stateChanges?: Turn['stateChanges']
  }) {
    const seq = turns.length + 1
    covered.add(params.topic)
    turns.push({
      id: `t${seq}`,
      seq,
      roleId: params.role.id,
      round: params.round,
      isSupplement: Boolean(params.isSupplement),
      topic: params.topic,
      text: params.text,
      decision: {
        action: params.action,
        reason: params.reason,
        evidenceIds: params.evidenceIds,
      },
      progressAfter: {
        currentTopic: params.topic,
        coveredTopics: [...covered],
        openQuestions: [...params.openQuestions],
        remainingTurns: Math.max(0, maxTurns - params.completedRounds),
        currentRound: params.round,
        completedRounds: params.completedRounds,
      },
      stateChanges: params.stateChanges ?? [],
    })
  }

  // Round 1: Student opens + initial multi-teacher clash
  const openParts = [
    `各位老师好，我是${config.major}${gradeLabel(config.grade)}学生，每周大约能稳定投入 ${hours} 小时。`,
    coursesText ? `目前已修或正在推进${coursesText}。` : '',
    config.background?.trim() ? `${config.background.trim().replace(/[。！!]+$/, '')}。` : '',
    constraintsText ? `我目前的现实约束主要是：${constraintsText}。` : '',
    `我最核心的困惑是：${config.goal}。希望不同立场的导师帮我指出盲区并给出可验证的方案。`,
  ].filter(Boolean)

  pushTurn({
    role: student,
    round: 1,
    completedRounds: 0,
    topic: '明确诉求与背景画像',
    text: openParts.join(''),
    action: 'open',
    reason: `${profileTag}；主智能体开启第 1 轮，先由学生建立真实基础、时间预算与核心权衡目标。`,
    evidenceIds: [],
    openQuestions: [`在每周 ${hours} 小时约束下，${config.major}${gradeLabel(config.grade)}最优先应验证哪条主线？`],
    stateChanges: [
      {
        roleId: student.id,
        field: '专业与时间画像',
        before: null,
        after: `${config.major} · ${gradeLabel(config.grade)} · 每周 ${hours} 小时`,
        basisTurnId: 't1',
        evidenceIds: [],
        confidence: 1.0,
      },
    ],
  })

  // Round 1 teacher wave (up to 3 speakers in R1; remaining teacher stands by to showcase speaker gate)
  const r1Speakers = orderedTeachers.length >= 4 ? orderedTeachers.slice(0, 3) : orderedTeachers
  const r1Skipped = orderedTeachers.slice(r1Speakers.length)
  const r1SkippedNote = r1Skipped.length
    ? `；本轮评估暂不发言：${r1Skipped.map((t) => `${shortRoleName(t)}（待下轮结合学生补充约束再切入）`).join('、')}`
    : ''

  r1Speakers.forEach((teacher, idx) => {
    const prev = idx > 0 ? r1Speakers[idx - 1] : undefined
    const isLastOfR1 = idx === r1Speakers.length - 1
    const isEmotionLead = hasDistress && idx === 0 && classifyTeacher(teacher) === 'wellbeing'
    const draft = buildTeacherRoundText(teacher, config, 1, prev)
    const theme = getRoleTheme(teacher.id, teacher.name, teacher.expertise)
    const evId = evByTeacherId.get(teacher.id)
    pushTurn({
      role: teacher,
      round: 1,
      completedRounds: isLastOfR1 ? 1 : 0,
      topic: draft.topic,
      text: draft.text,
      action: isEmotionLead ? 'switch_topic' : 'supplement',
      reason: `${profileTag}；发言评估通过：${isEmotionLead ? '检测到学生焦虑与压力信号，优先提权情绪护航稳住节奏' : `切入「${theme.stanceTag}」专属视角回应核心诉求`}；主智能体按顺时针座次调度${shortRoleName(teacher)}${r1SkippedNote}`,
      evidenceIds: evId ? [evId] : [],
      openQuestions: isLastOfR1
        ? [`如果周中多为零散片段且不希望影响核心课绩点，上述建议如何拆成 4 周最小闭环？`]
        : [`${shortRoleName(teacher)}的方案在时间成本与风险兜底上还有哪些盲区？`],
    })
  })

  // Rounds 2 .. maxTurns
  for (let round = 2; round <= maxTurns; round++) {
    const isFinalRound = round === maxTurns
    const isSecondRound = round === 2
    const askSeq = turns.length + 1
    const studentQuestion = isSecondRound
      ? `听完各位老师的交锋，我更清楚风险点了。我平时周中单次空闲往往只有 45–60 分钟，整块时间主要在周末，而且我不想拖垮专业课绩点。如果只选一个 4 周最小闭环先试跑，怎样兼顾成果含金量和退路？`
      : isFinalRound
        ? `整体方向和排班我基本有数了。最后一轮想确认两件事：4 周结束时我具体看哪几条客观止损/加码信号拍板？以及这周 7 天内我必须先完成和向学院核实哪几步？`
        : `如果按刚才的思路推进到第 2–3 周时遇到卡点或时间撞车，我应该优先保住哪项核心产出，又怎么判断是不是该及时止损换轨？`

    pushTurn({
      role: student,
      round,
      completedRounds: round - 1,
      topic: isSecondRound ? '时间形态与风险追问' : isFinalRound ? '止损信号与本周首步' : '卡点应对与优先级',
      text: studentQuestion,
      action: 'ask',
      reason: `${profileTag}；主智能体开启第 ${round} 轮：学生结合上一轮导师交锋，继续追问可执行细节与风险边界。`,
      evidenceIds: [],
      openQuestions: isFinalRound ? finalOpenQuestions : ['如何制定量化验收指标与阶段止损红线？'],
      stateChanges: isSecondRound
        ? [
            {
              roleId: student.id,
              field: '执行约束确认',
              before: `每周 ${hours} 小时`,
              after: '周中零散 45–60 分钟 + 周末整块，须严守专业课绩点红线',
              basisTurnId: `t${askSeq}`,
              evidenceIds: [],
              confidence: 0.94,
            },
          ]
        : [],
    })

    // Select 1-2 teachers for this round (prioritizing any teacher who stood by in R1!)
    const roundSpeakers: RoleSnapshot[] = []
    if (isSecondRound && r1Skipped.length) {
      roundSpeakers.push(...r1Skipped)
      if (roundSpeakers.length < 2 && orderedTeachers[0]) {
        roundSpeakers.push(orderedTeachers[0])
      }
    } else if (isFinalRound) {
      const closingLead =
        orderedTeachers.find((t) => classifyTeacher(t) === 'postgrad' || classifyTeacher(t) === 'wellbeing') ??
        orderedTeachers[orderedTeachers.length - 1]
      roundSpeakers.push(closingLead)
    } else {
      const first = orderedTeachers[(round - 1) % orderedTeachers.length]
      roundSpeakers.push(first)
      if (orderedTeachers.length >= 2) {
        const second = orderedTeachers[round % orderedTeachers.length]
        if (second.id !== first.id) roundSpeakers.push(second)
      }
    }

    const skippedInRound = orderedTeachers.filter((t) => !roundSpeakers.some((s) => s.id === t.id))
    const skippedNote = skippedInRound.length
      ? `；本轮评估暂不发言：${skippedInRound.map((t) => `${shortRoleName(t)}（观点已充分覆盖，本轮旁听）`).join('、')}`
      : ''

    roundSpeakers.forEach((teacher, idx) => {
      const isLastTeacher = idx === roundSpeakers.length - 1
      const prev = idx > 0 ? roundSpeakers[idx - 1] : undefined
      const draft = buildTeacherRoundText(teacher, config, round, prev)
      const theme = getRoleTheme(teacher.id, teacher.name, teacher.expertise)
      const evIds: string[] = []
      const primaryEv = evByTeacherId.get(teacher.id)
      if (primaryEv) evIds.push(primaryEv)
      if (isSecondRound && idx === 0 && evidence.some((e) => e.id === `${id}-ev-restricted`)) {
        evIds.push(`${id}-ev-restricted`)
      }
      const switched = isSecondRound && r1Skipped.some((s) => s.id === teacher.id)
      pushTurn({
        role: teacher,
        round,
        completedRounds: isLastTeacher ? round : round - 1,
        topic: draft.topic,
        text: draft.text,
        action: switched ? 'switch_topic' : 'supplement',
        reason: `${profileTag}；发言评估通过：${switched ? `上轮旁听的${shortRoleName(teacher)}因新风险约束举手补位` : `由${shortRoleName(teacher)}基于「${theme.stanceTag}」沉淀可执行方案与验收标准`}${skippedNote}`,
        evidenceIds: evIds,
        openQuestions: isFinalRound && isLastTeacher
          ? finalOpenQuestions
          : ['下一步的时间投入、量化验收标准与止损信号如何落地？'],
      })
    })
  }

  const snapshots: SessionSnapshot[] = turns.map((_, index) => {
    const slice = turns.slice(0, index + 1)
    const isLast = index === turns.length - 1
    return {
      schemaVersion: '1.0',
      id,
      mode: 'replay',
      status: isLast ? 'completed' : 'running',
      version: index + 2,
      stage: isLast ? 'done' : 'turn',
      config: { ...config, maxTurns },
      roles,
      progress: slice[slice.length - 1].progressAfter,
      turns: slice,
      endReason: isLast ? 'topics_resolved' : null,
      failure: null,
    }
  })

  const result = buildResultFromTurns(id, { ...config, maxTurns }, roles, turns, evidence)
  return { id, title, snapshots, frame: 0, result, evidence }
}

export function createLocalProject(
  config: InterviewConfig,
  roleIds: string[],
  customTitle?: string,
  roleOverrides?: Record<string, Partial<Pick<RoleSnapshot, 'name' | 'expertise' | 'knowledgeBoundary'>>>,
) {
  const id = `local-${Date.now().toString(36)}`
  const resolvedRoles = resolveLocalRoles(roleIds, roleOverrides)
  const roles = validLocalRoles(resolvedRoles, roleIds)
    ? resolvedRoles
    : [defaultLocalCatalog.roles[0], defaultLocalCatalog.roles[1], defaultLocalCatalog.roles[2]]

  const title = (customTitle?.trim() || config.goal.trim()).slice(0, 24) || '新建圆桌访谈'
  const sim = buildLocalSimulation(id, title, config, roles)
  state.locals[id] = sim
  state.projects.unshift({
    id,
    mode: 'local',
    title,
    pinned: false,
    updatedAt: Date.now(),
    config,
  })
  persist()
  return id
}

export function updateLocalRoles(id: string, roleIds: string[]) {
  const sim = state.locals[id]
  if (!sim || sim.frame !== 0) return false
  const roles = resolveLocalRoles(roleIds)
  if (!validLocalRoles(roles, roleIds)) return false
  state.locals[id] = buildLocalSimulation(id, sim.title, sim.snapshots[0].config, roles)
  persist()
  return true
}

export function getLocalSimulation(id: string) {
  return state.locals[id]
}

export function getLocalSnapshot(id: string): SessionSnapshot | undefined {
  const sim = state.locals[id]
  if (!sim) return undefined
  return sim.snapshots[sim.frame] ?? sim.snapshots[sim.snapshots.length - 1]
}

export function advanceLocalSimulation(id: string) {
  const sim = state.locals[id]
  if (!sim) return
  if (sim.frame < sim.snapshots.length - 1) {
    sim.frame++
    const project = findProject('local', id)
    if (project) project.updatedAt = Date.now()
    persist()
  }
}

export function resetLocalSimulation(id: string) {
  const sim = state.locals[id]
  if (!sim) return
  sim.frame = 0
  persist()
}

function resolveMentionedTeacher(text: string, teachers: RoleSnapshot[], explicitRoleId?: string): RoleSnapshot | undefined {
  if (explicitRoleId) {
    const exact = teachers.find((t) => t.id === explicitRoleId)
    if (exact) return exact
  }
  const mentionMatches = text.match(/@([^\s，,。！？!?：:]+)/g) ?? []
  for (const m of mentionMatches) {
    const token = m.slice(1).trim().toLowerCase()
    if (!token) continue
    const hit = teachers.find((t) => {
      const full = t.name.toLowerCase()
      const short = shortRoleName(t).toLowerCase()
      return full.includes(token) || short.includes(token) || token.includes(short) || t.expertise.toLowerCase().includes(token)
    })
    if (hit) return hit
  }
  return undefined
}

function pickFollowUpTeachers(text: string, teachers: RoleSnapshot[], explicitRoleId?: string): RoleSnapshot[] {
  const mentioned = resolveMentionedTeacher(text, teachers, explicitRoleId)
  if (mentioned) {
    const second = teachers.find((t) => t.id !== mentioned.id)
    return second && text.length >= 16 && !explicitRoleId ? [mentioned, second] : [mentioned]
  }
  const lower = text.toLowerCase()
  const distress = DISTRESS_RE.test(text)
  const scored = teachers.map((t, idx) => {
    const theme = getRoleTheme(t.id, t.name, t.expertise)
    let score = 1
    if (distress && classifyTeacher(t) === 'wellbeing') score += 10
    for (const kw of theme.keywords) {
      if (kw.length >= 2 && lower.includes(kw.toLowerCase())) score += 3
    }
    if (/风险|止损|保研|绩点/.test(text) && classifyTeacher(t) === 'postgrad') score += 4
    if (/本周|清单|排班|工程|代码|测试/.test(text) && classifyTeacher(t) === 'engineering') score += 4
    if (/论文|复现|科研|课题组/.test(text) && classifyTeacher(t) === 'research') score += 4
    if (/面试|实习|简历|求职|大厂/.test(text) && classifyTeacher(t) === 'career') score += 4
    return { role: t, score, idx }
  })
  scored.sort((a, b) => b.score - a.score || a.idx - b.idx)
  const picked = scored.slice(0, Math.min(2, scored.length)).map((s) => s.role)
  return picked.length ? picked : teachers.slice(0, 1)
}

function buildFollowUpReplyText(
  teacher: RoleSnapshot,
  cleanPrompt: string,
  config: InterviewConfig,
  directive?: string,
  prevTeacher?: RoleSnapshot,
): string {
  const kind = classifyTeacher(teacher)
  const rawPrompt = cleanPrompt.replace(/@\S+/g, '').trim() || cleanPrompt
  const snippet = trimClauseSnippet(rawPrompt, 30)
  const prevNote = prevTeacher ? `顺着${shortRoleName(prevTeacher)}的观点我再补一刀：` : ''
  const hours = config.weeklyHours

  if (directive === 'weekly_plan' || /本周|清单|7天|七天|排班/.test(cleanPrompt)) {
    return `${prevNote}围绕「${snippet}」，给你一份可直接执行的本周 ${hours} 小时微清单：周三前完成资料与前置条件核查（≤1.5 小时）；周五前拆出 3 个 45 分钟原子小任务完成底座验证；周末集中 ${Math.max(2, Math.round(hours * 0.45))} 小时跑通核心产出并写下 1 页量化对照日志，周日晚用 30 分钟复盘下周是否扩容。`
  }
  if (directive === 'risk_check' || /风险|避坑|止损|雷区/.test(cleanPrompt)) {
    return `${prevNote}针对「${snippet}」，从${teacher.expertise}视角必须提前排掉三个高频暗雷：① 范围失控——别一上来开大坑，前两周只验最小假设；② 指标缺失——所有投入必须留存可对比数据或代码记录，否则后续面试/升学无法自证；③ 挤占主业——一旦核心课程成绩波动，立刻收缩课外投入先守住底线。`
  }
  if (directive === 'compare' || /对比|取舍|二选一|哪个好/.test(cleanPrompt)) {
    return `${prevNote}把「${snippet}」放在${gradeLabel(config.grade)}${config.major}的现实账本里对比：优先看两项硬指标——“4 周内能否产出外部可验证物证”和“是否与你每周 ${hours} 小时的时间形态兼容”。确定性高、可迁移复用的路线放主线（占 70% 精力），另一条保留最小验证窗口，4 周后按真实产出而非想象做取舍。`
  }

  const base = buildTeacherRoundText(teacher, config, 2, prevTeacher, snippet)
  if (kind === 'wellbeing' && DISTRESS_RE.test(cleanPrompt)) {
    return `先停下来给自己松一口气，针对你刚说的「${snippet}」，千万别把所有不确定性都压到今晚解决。今晚只做一件 25 分钟就能划掉的最小动作，把焦虑从脑海里落回纸面清单，节奏稳住了问题才有解。`
  }
  return base.text
}

export function appendLocalFollowUp(id: string, text: string, options?: LocalFollowUpOptions) {
  const sim = state.locals[id]
  const clean = text.trim()
  if (!sim || !clean) return
  const current = sim.snapshots[sim.frame] ?? sim.snapshots[sim.snapshots.length - 1]
  const student = current.roles.find((r) => r.type === 'student') ?? current.roles[0]
  const teachers = current.roles.filter((r) => r.type === 'teacher')
  const responders = pickFollowUpTeachers(clean, teachers, options?.targetRoleId)
  const mentioned = resolveMentionedTeacher(clean, teachers, options?.targetRoleId)

  const wasCompleted = current.status === 'completed'
  const lastTurn = current.turns.at(-1)
  const curRound = Math.max(1, Math.min(current.config.maxTurns, lastTurn?.round ?? current.progress.currentRound ?? 1))
  const completedRounds = current.progress.completedRounds ?? (wasCompleted ? current.config.maxTurns : Math.max(0, curRound - 1))
  const remainingTurns = Math.max(0, current.config.maxTurns - completedRounds)

  const baseSeq = current.turns.length
  const coveredAfterAsk = [...new Set([...current.progress.coveredTopics, '轮中追问'])]
  const askTurn: Turn = {
    id: `t${baseSeq + 1}`,
    seq: baseSeq + 1,
    roleId: student.id,
    round: curRound,
    isSupplement: true,
    topic: '轮中追问',
    text: clean,
    decision: {
      action: 'supplement',
      reason: mentioned
        ? `学生在第 ${curRound} 轮中定向点名 @${shortRoleName(mentioned)} 追问（不增加轮数），触发导师团重新评估回应。`
        : `学生在第 ${curRound} 轮中补充新条件并追问（不增加轮数），触发在座导师重新举手评估。`,
      evidenceIds: [],
    },
    progressAfter: {
      currentTopic: '轮中追问',
      coveredTopics: coveredAfterAsk,
      openQuestions: [clean.slice(0, 80)],
      remainingTurns,
      currentRound: curRound,
      completedRounds,
    },
    stateChanges: [],
  }

  const skippedTeachers = teachers.filter((t) => !responders.some((r) => r.id === t.id))
  const skippedSuffix = skippedTeachers.length
    ? `；本轮评估暂不发言：${skippedTeachers.map((t) => `${shortRoleName(t)}（已由最相关导师定向回应）`).join('、')}`
    : ''

  const replyTurns: Turn[] = []
  let coveredRunning = [...coveredAfterAsk]
  const keptOpenQuestions = current.progress.openQuestions.length
    ? [...current.progress.openQuestions]
    : ['确认本周最小验证任务的实际耗时与阶段验收方式。']

  responders.forEach((responder, idx) => {
    const seq = baseSeq + 2 + idx
    const prevTeacher = idx > 0 ? responders[idx - 1] : undefined
    const isEmotionBoost = DISTRESS_RE.test(clean) && classifyTeacher(responder) === 'wellbeing'
    const topicLabel = options?.directive === 'weekly_plan'
      ? '本周执行清单'
      : options?.directive === 'risk_check'
        ? '风险与止损拆解'
        : isEmotionBoost
          ? '情绪护航回应'
          : `${shortRoleName(responder)}定向补充`
    coveredRunning = [...new Set([...coveredRunning, topicLabel])]
    const matchedEv = sim.evidence.find((e) => e.status === 'available' && e.label?.includes(responder.expertise.slice(0, 2)))
      ?? sim.evidence.find((e) => e.status === 'available')
    const theme = getRoleTheme(responder.id, responder.name, responder.expertise)

    replyTurns.push({
      id: `t${seq}`,
      seq,
      roleId: responder.id,
      round: curRound,
      isSupplement: false,
      topic: topicLabel,
      text: buildFollowUpReplyText(responder, clean, current.config, options?.directive, prevTeacher),
      decision: {
        action: isEmotionBoost || Boolean(mentioned && idx === 0) ? 'switch_topic' : 'supplement',
        reason: `命中画像【${gradeLabel(current.config.grade)}·每周${current.config.weeklyHours}小时】；发言评估通过：${mentioned && idx === 0 ? `响应用户定向点名 @${shortRoleName(responder)}` : `基于「${theme.stanceTag}」回应本轮追问`}${skippedSuffix}`,
        evidenceIds: matchedEv ? [matchedEv.id] : [],
      },
      progressAfter: {
        currentTopic: topicLabel,
        coveredTopics: [...coveredRunning],
        openQuestions: keptOpenQuestions,
        remainingTurns,
        currentRound: curRound,
        completedRounds,
      },
      stateChanges: [],
    })
  })

  const injectedTurns = [askTurn, ...replyTurns]
  const mergedTurns = [...current.turns, ...injectedTurns]
  const lastInjected = injectedTurns[injectedTurns.length - 1]

  const updatedCurrentSnap: SessionSnapshot = {
    ...current,
    status: wasCompleted ? 'completed' : 'running',
    stage: wasCompleted ? 'done' : 'turn',
    version: current.version + 1,
    progress: lastInjected.progressAfter,
    turns: mergedTurns,
    endReason: wasCompleted ? (current.endReason ?? 'topics_resolved') : null,
  }

  // Rebase any remaining unplayed future turns so ongoing local sessions can keep advancing smoothly!
  const remainingOriginalTurns = !wasCompleted
    ? (sim.snapshots[sim.snapshots.length - 1]?.turns.slice(current.turns.length) ?? [])
    : []

  const rebasedFutureSnapshots: SessionSnapshot[] = []
  if (remainingOriginalTurns.length > 0) {
    const idRemap = new Map<string, string>()
    const runningTurns = [...mergedTurns]
    let nextVersion = updatedCurrentSnap.version + 1

    for (let i = 0; i < remainingOriginalTurns.length; i++) {
      const orig = remainingOriginalTurns[i]
      const newSeq = runningTurns.length + 1
      const newId = `t${newSeq}`
      idRemap.set(orig.id, newId)
      const safeRound = Math.max(curRound, orig.round ?? curRound)
      const safeCompleted = Math.max(completedRounds, orig.progressAfter.completedRounds ?? completedRounds)
      const rebasedTurn: Turn = {
        ...orig,
        id: newId,
        seq: newSeq,
        round: Math.min(current.config.maxTurns, safeRound),
        progressAfter: {
          ...orig.progressAfter,
          coveredTopics: [...new Set([...runningTurns[runningTurns.length - 1].progressAfter.coveredTopics, orig.topic])],
          currentRound: Math.min(current.config.maxTurns, safeRound),
          completedRounds: Math.min(current.config.maxTurns, safeCompleted),
          remainingTurns: Math.max(0, current.config.maxTurns - Math.min(current.config.maxTurns, safeCompleted)),
        },
        stateChanges: orig.stateChanges.map((sc) => ({
          ...sc,
          basisTurnId: idRemap.get(sc.basisTurnId) ?? sc.basisTurnId,
        })),
      }
      runningTurns.push(rebasedTurn)
      const isLastRebased = i === remainingOriginalTurns.length - 1
      rebasedFutureSnapshots.push({
        ...current,
        status: isLastRebased ? 'completed' : 'running',
        stage: isLastRebased ? 'done' : 'turn',
        version: nextVersion++,
        progress: rebasedTurn.progressAfter,
        turns: [...runningTurns],
        endReason: isLastRebased ? 'topics_resolved' : null,
      })
    }
  }

  sim.snapshots = [...sim.snapshots.slice(0, sim.frame + 1), updatedCurrentSnap, ...rebasedFutureSnapshots]
  sim.frame = sim.frame + 1
  const finalSnap = sim.snapshots[sim.snapshots.length - 1]
  sim.result = buildResultFromTurns(sim.id, finalSnap.config, finalSnap.roles, finalSnap.turns, sim.evidence)

  const project = findProject('local', id)
  if (project) project.updatedAt = Date.now()
  persist()
}

export function completeLocalProject(id: string): SessionSnapshot | undefined {
  const sim = state.locals[id]
  if (!sim) return undefined
  const current = sim.snapshots[sim.frame] ?? sim.snapshots[sim.snapshots.length - 1]
  if (!current) return undefined
  if (current.status === 'completed') {
    sim.result = buildResultFromTurns(sim.id, current.config, current.roles, current.turns, sim.evidence)
    persist()
    return current
  }

  const maxTurns = current.config.maxTurns
  const finalProgress = {
    ...current.progress,
    currentRound: maxTurns,
    completedRounds: maxTurns,
    remainingTurns: 0,
  }
  const finalizedTurns = current.turns.map((turn, idx) =>
    idx === current.turns.length - 1
      ? { ...turn, progressAfter: { ...finalProgress } }
      : turn,
  )
  const finalizedSnap: SessionSnapshot = {
    ...current,
    status: 'completed',
    stage: 'done',
    version: current.version + 1,
    progress: finalProgress,
    turns: finalizedTurns,
    endReason: 'topics_resolved',
  }

  sim.snapshots = [...sim.snapshots.slice(0, sim.frame + 1), finalizedSnap]
  sim.frame = sim.snapshots.length - 1
  sim.result = buildResultFromTurns(sim.id, finalizedSnap.config, finalizedSnap.roles, finalizedSnap.turns, sim.evidence)

  const project = findProject('local', id)
  if (project) project.updatedAt = Date.now()
  persist()
  return finalizedSnap
}

export function getLocalExport(id: string) {
  const sim = state.locals[id]
  if (!sim) throw new Error('找不到此本地圆桌项目。')
  const snap = getLocalSnapshot(id)!
  const { schemaVersion, roles, turns, ...session } = snap
  const syncedResult = buildResultFromTurns(sim.id, snap.config, roles, turns, sim.evidence)
  return readExport({
    schemaVersion,
    exportedAt: new Date().toISOString(),
    source: {
      synthetic: true,
      mode: 'replay',
      caseId: sim.id,
      caseVersion: 'local-2',
    },
    session,
    roles,
    turns,
    result: syncedResult,
    evidence: sim.evidence,
  }, snap.id, 'replay')
}

export function resetProjectSession(mode: ProjectMode, id: string) {
  if (mode === 'replay') resetReplay(findReplayCase(id) ?? defaultReplayCase, true)
  else if (mode === 'local') resetLocalSimulation(id)
}

const activePlayingProjectKey = ref<string | null>(null)

export function setActivePlayingProject(key: string | null) {
  activePlayingProjectKey.value = key
}

export interface ProjectSummaryMeta {
  progressPercent: number
  status: 'running' | 'completed'
  isFlowing: boolean
  roles: RoleSnapshot[]
  turnText: string
}

export function getProjectSummary(project: SidebarProject): ProjectSummaryMeta {
  const key = `${project.mode}:${project.id}`
  if (project.mode === 'replay') {
    const targetCase = findReplayCase(project.id) ?? defaultReplayCase
    const snap = replayFrame(targetCase)
    const maxTurns = Math.max(1, snap.config.maxTurns || 4)
    const count = Math.min(maxTurns, Math.max(0, snap.progress.completedRounds ?? snap.turns.length))
    const completed = snap.status === 'completed' || count >= maxTurns
    return {
      progressPercent: Math.min(100, Math.round((count / maxTurns) * 100)),
      status: completed ? 'completed' : 'running',
      isFlowing: !completed && activePlayingProjectKey.value === key,
      roles: snap.roles,
      turnText: `${count}/${maxTurns} 轮`,
    }
  }
  if (project.mode === 'local') {
    const snap = getLocalSnapshot(project.id)
    if (snap) {
      const maxTurns = Math.max(1, snap.config.maxTurns || 4)
      const count = Math.min(maxTurns, Math.max(0, snap.progress.completedRounds ?? snap.turns.length))
      const completed = snap.status === 'completed' || count >= maxTurns
      return {
        progressPercent: Math.min(100, Math.round((count / maxTurns) * 100)),
        status: completed ? 'completed' : 'running',
        isFlowing: !completed && activePlayingProjectKey.value === key,
        roles: snap.roles,
        turnText: `${count}/${maxTurns} 轮`,
      }
    }
  }
  if (project.mode === 'live') {
    const maxTurns = Math.max(1, project.liveMaxTurns || project.config?.maxTurns || 4)
    const count = Math.min(maxTurns, Math.max(0, project.liveTurns ?? 0))
    const completed = project.liveStatus === 'completed' || (project.liveStatus === undefined && count >= maxTurns)
    const activelyRunning = !completed && (project.liveStatus === 'queued' || project.liveStatus === 'running')
    const rawPercent = Math.round((count / maxTurns) * 100)
    return {
      progressPercent: completed ? 100 : Math.min(96, Math.max(14, rawPercent)),
      status: completed ? 'completed' : 'running',
      isFlowing: activelyRunning,
      roles: project.liveRoles?.length ? project.liveRoles : defaultLocalCatalog.roles.slice(0, 3),
      turnText: completed ? '已完成' : `${count}/${maxTurns} 轮`,
    }
  }
  return {
    progressPercent: 100,
    status: 'completed',
    isFlowing: false,
    roles: defaultLocalCatalog.roles.slice(0, 3),
    turnText: '已完成',
  }
}
