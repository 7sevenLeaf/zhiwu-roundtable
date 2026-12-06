import { computed, reactive } from 'vue'
import type { Catalog } from '../domain/catalog'
import type { Evidence, InterviewConfig, RoleSnapshot, SessionResult, SessionSnapshot, Turn } from '../domain/interview'
import { readExport } from '../domain/validateInterview'
import { defaultReplayCase, resetReplay } from './replay'

export type ProjectMode = 'replay' | 'local' | 'live'

export interface SidebarProject {
  id: string
  mode: ProjectMode
  title: string
  pinned: boolean
  updatedAt: number
  builtin?: boolean
  config?: InterviewConfig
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
        goal: '每周可用时间有限，比较科研入门和工程实践该怎么选',
        weeklyHours: 8,
        maxTurns: 4,
      },
      roleIds: ['stu-default', 'teacher-research', 'teacher-engineering'],
    },
    {
      id: 'preset-grad-intern',
      title: '准备保研还是先找实习',
      config: {
        major: '计算机科学与技术',
        grade: 3,
        goal: '大三上学期在保研夏令营和暑期大厂实习之间做取舍',
        weeklyHours: 12,
        maxTurns: 4,
      },
      roleIds: ['stu-default', 'teacher-postgrad', 'teacher-career'],
    },
    {
      id: 'preset-cross-major',
      title: '跨方向切入大模型应用',
      config: {
        major: '信息管理',
        grade: 2,
        goal: '非计算机专业如何利用课余时间建立 AI 工程与研究基础',
        weeklyHours: 10,
        maxTurns: 4,
      },
      roleIds: ['stu-default', 'teacher-research', 'teacher-career'],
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

const demoProject: SidebarProject = {
  id: defaultReplayCase.snapshots[0].id,
  mode: 'replay',
  title: defaultReplayCase.title,
  pinned: false,
  updatedAt: Date.now(),
  builtin: true,
  config: defaultReplayCase.snapshots[0].config,
}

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
  projects: loadJson<SidebarProject[]>(PROJECTS_KEY, [demoProject]),
  locals: loadJson<Record<string, LocalSimulation>>(LOCALS_KEY, {}),
})

if (!state.projects.some((p) => p.id === demoProject.id && p.mode === 'replay')) {
  state.projects.unshift(demoProject)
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

export function togglePinProject(mode: ProjectMode, id: string) {
  const item = findProject(mode, id)
  if (!item) return
  item.pinned = !item.pinned
  persist()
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
}

export function deleteProject(mode: ProjectMode, id: string) {
  const index = state.projects.findIndex((p) => p.mode === mode && p.id === id)
  if (index === -1 || state.projects[index].builtin) return false
  state.projects.splice(index, 1)
  if (mode === 'local') delete state.locals[id]
  persist()
  return true
}

export function registerLiveProject(snapshot: SessionSnapshot) {
  const existing = findProject('live', snapshot.id)
  const title = snapshot.config.goal.slice(0, 22) || '实时圆桌'
  if (existing) {
    existing.updatedAt = Date.now()
    existing.config = snapshot.config
  } else {
    state.projects.unshift({
      id: snapshot.id,
      mode: 'live',
      title,
      pinned: false,
      updatedAt: Date.now(),
      config: snapshot.config,
    })
  }
  persist()
}

function buildLocalSimulation(
  id: string,
  title: string,
  config: InterviewConfig,
  roles: RoleSnapshot[],
): LocalSimulation {
  const [student, teacherA, teacherB] = roles
  const hours = config.weeklyHours
  const maxTurns = Math.max(4, config.maxTurns)
  const finalOpenQuestions = ['需向本院系或意向导师确认近期是否有开放课题或实践名额。']
  const evA: Evidence = {
    id: `${id}-ev-a`,
    status: 'available',
    label: `${teacherA.expertise}入门评估清单`,
    locator: '时间投入与阶段门槛',
    excerpt: `${teacherA.expertise}方向通常建议每周保留连续 2 小时以上专注块，先完成一个最小闭环验证兴趣与适配度。`,
  }
  const evB: Evidence = {
    id: `${id}-ev-b`,
    status: 'available',
    label: `${teacherB.expertise}拆分训练建议`,
    locator: '模块化推进方案',
    excerpt: `当周内时间较零散时，${teacherB.expertise}可通过按周拆分里程碑（设计、实现、复盘）持续产出可见成果。`,
  }

  const turns: Turn[] = [
    {
      id: 't1',
      seq: 1,
      roleId: student.id,
      topic: '明确诉求',
      text: `我是${config.major}大${config.grade}学生，每周大概能抽出 ${hours} 小时。我目前的核心困惑是：${config.goal}。想听听两位老师的判断。`,
      decision: {
        action: 'open',
        reason: '先由学生陈述专业背景、时间预算与核心问题，建立圆桌讨论基准。',
        evidenceIds: [],
      },
      progressAfter: {
        currentTopic: '明确诉求',
        coveredTopics: ['明确诉求'],
        openQuestions: [`每周 ${hours} 小时是否包含连续整块时间？`],
        remainingTurns: maxTurns - 1,
      },
      stateChanges: [],
    },
    {
      id: 't2',
      seq: 2,
      roleId: teacherA.id,
      topic: teacherA.expertise,
      text: `从${teacherA.expertise}角度看，每周 ${hours} 小时可以起步，但关键在于能否留出至少一次连续 2 小时的整块时间。建议先用 2 周完成一个小试水任务，检验是否适合长期投入。`,
      decision: {
        action: 'supplement',
        reason: `学生尚未说明时间碎片化程度，由${teacherA.name}先明确${teacherA.expertise}的最低节奏要求。`,
        evidenceIds: [evA.id],
      },
      progressAfter: {
        currentTopic: teacherA.expertise,
        coveredTopics: ['明确诉求', teacherA.expertise],
        openQuestions: ['周内零散时间更适合哪一路径？'],
        remainingTurns: maxTurns - 2,
      },
      stateChanges: [],
    },
    {
      id: 't3',
      seq: 3,
      roleId: student.id,
      topic: teacherB.expertise,
      text: `我平时课程排得比较散，整块时间主要集中在周末。如果周中每次只有 1 小时左右的零散时间，${teacherB.expertise}这条线能拆开推进吗？`,
      decision: {
        action: 'ask',
        reason: '学生补充了真实时间形态，需要进一步追问零散时间下的可执行性。',
        evidenceIds: [],
      },
      progressAfter: {
        currentTopic: teacherB.expertise,
        coveredTopics: ['明确诉求', teacherA.expertise, teacherB.expertise],
        openQuestions: ['零散时间如何安排具体交付物？'],
        remainingTurns: maxTurns - 3,
      },
      stateChanges: [
        {
          roleId: student.id,
          field: '时间形态约束',
          before: `每周 ${hours} 小时（未区分整块/零散）`,
          after: '周中多为 1 小时零散时段，整块时间在周末',
          basisTurnId: 't3',
          evidenceIds: [],
        },
      ],
    },
    {
      id: 't4',
      seq: 4,
      roleId: teacherB.id,
      topic: '行动对比',
      text: `完全可以拆开做。周中 1 小时用来写小模块或整理文档，周末整块时间做联调或${teacherA.expertise}的深入验证。建议未来 4 周定一个具体可展示的产出，再根据反馈决定重心。`,
      decision: {
        action: 'supplement',
        reason: `针对学生周中碎片、周末整块的约束，由${teacherB.name}给出双轨组合与 4 周验证方案。`,
        evidenceIds: [evB.id],
      },
      progressAfter: {
        currentTopic: '行动对比',
        coveredTopics: ['明确诉求', teacherA.expertise, teacherB.expertise, '行动对比'],
        openQuestions: [...finalOpenQuestions],
        remainingTurns: maxTurns - 4,
      },
      stateChanges: [],
    },
  ]

  const snapshots: SessionSnapshot[] = turns.map((_, idx) => {
    const slice = turns.slice(0, idx + 1)
    const isLast = idx === turns.length - 1
    return {
      schemaVersion: '1.0',
      id,
      mode: 'replay',
      status: isLast ? 'completed' : 'running',
      version: idx + 2,
      stage: isLast ? 'done' : 'turn',
      config: { ...config, maxTurns },
      roles,
      progress: slice[slice.length - 1].progressAfter,
      turns: slice,
      endReason: isLast ? 'topics_resolved' : null,
      failure: null,
    }
  })

  const result: SessionResult = {
    sessionId: id,
    recommendations: [
      {
        id: `${id}-rec-1`,
        roleId: teacherA.id,
        turnId: 't2',
        text: `先用 2 周周末整块时间完成一次${teacherA.expertise}最小试水任务。`,
        conditions: ['周末能留出连续 2 小时以上', '愿意承担初期试错成本'],
        kind: 'role_opinion',
        evidenceIds: [evA.id],
        pendingChecks: ['确认本学期相关课程或实验室的入门门槛'],
      },
      {
        id: `${id}-rec-2`,
        roleId: teacherB.id,
        turnId: 't4',
        text: `用周中零散 1 小时推进${teacherB.expertise}模块化产出，4 周后按真实产出复盘。`,
        conditions: ['周中以 1 小时碎片时间为主', '希望短期看到可展示成果'],
        kind: 'role_opinion',
        evidenceIds: [evB.id],
        pendingChecks: ['明确 4 周后的验收标准或展示场景'],
      },
    ],
    openQuestions: [...finalOpenQuestions],
    evidenceIndex: [evA, evB],
  }

  return {
    id,
    title,
    snapshots,
    frame: 0,
    result,
    evidence: [evA, evB],
  }
}

export function createLocalProject(config: InterviewConfig, roleIds: string[], customTitle?: string) {
  const id = `local-${Date.now().toString(36)}`
  const resolvedRoles = roleIds
    .map((rid) => defaultLocalCatalog.roles.find((r) => r.id === rid))
    .filter((r): r is RoleSnapshot => Boolean(r))
  const roles: RoleSnapshot[] = resolvedRoles.length === 3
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

export function appendLocalFollowUp(id: string, text: string) {
  const sim = state.locals[id]
  const clean = text.trim()
  if (!sim || !clean) return
  const current = sim.snapshots[sim.frame] ?? sim.snapshots[sim.snapshots.length - 1]
  const student = current.roles.find((r) => r.type === 'student') ?? current.roles[0]
  const teachers = current.roles.filter((r) => r.type === 'teacher')
  const responder = teachers[current.turns.length % Math.max(1, teachers.length)] ?? current.roles[1]

  const baseSeq = current.turns.length
  const askTurn: Turn = {
    id: `t${baseSeq + 1}`,
    seq: baseSeq + 1,
    roleId: student.id,
    topic: '追加提问',
    text: clean,
    decision: {
      action: 'ask',
      reason: '用户主动追加提问，圆桌围绕新补充的条件展开回应。',
      evidenceIds: [],
    },
    progressAfter: {
      currentTopic: '追加提问',
      coveredTopics: [...new Set([...current.progress.coveredTopics, '追加提问'])],
      openQuestions: [clean],
      remainingTurns: 1,
    },
    stateChanges: [],
  }

  const replyTurn: Turn = {
    id: `t${baseSeq + 2}`,
    seq: baseSeq + 2,
    roleId: responder.id,
    topic: '补充建议',
    text: `针对你刚提到的「${clean.slice(0, 28)}」，建议先把它拆成一个本周就能验证的小步骤：记录实际耗时与卡点，再结合你每周 ${current.config.weeklyHours} 小时的节奏做取舍。`,
    decision: {
      action: 'supplement',
      reason: `由${responder.name}直接回应追加提问，并给出可执行验证动作。`,
      evidenceIds: sim.evidence[0] ? [sim.evidence[0].id] : [],
    },
    progressAfter: {
      currentTopic: '补充建议',
      coveredTopics: [...new Set([...current.progress.coveredTopics, '追加提问', '补充建议'])],
      openQuestions: current.progress.openQuestions,
      remainingTurns: 0,
    },
    stateChanges: [],
  }

  const rawNextTurns = [...current.turns, askTurn, replyTurn]
  const nextMaxTurns = Math.max(current.config.maxTurns, rawNextTurns.length)
  const nextTurns: Turn[] = rawNextTurns.map((turn, idx) => ({
    ...turn,
    seq: idx + 1,
    progressAfter: {
      ...turn.progressAfter,
      remainingTurns: nextMaxTurns - (idx + 1),
    },
  }))
  const finalProgress = nextTurns[nextTurns.length - 1].progressAfter
  const updatedSnapshot: SessionSnapshot = {
    ...current,
    status: 'completed',
    stage: 'done',
    version: current.version + 1,
    config: { ...current.config, maxTurns: nextMaxTurns },
    progress: finalProgress,
    turns: nextTurns,
    endReason: 'topics_resolved',
  }

  sim.snapshots = [...sim.snapshots.slice(0, sim.frame + 1), updatedSnapshot]
  sim.frame = sim.snapshots.length - 1
  sim.result = {
    ...sim.result,
    openQuestions: [...finalProgress.openQuestions],
  }
  const project = findProject('local', id)
  if (project) project.updatedAt = Date.now()
  persist()
}

export function getLocalExport(id: string) {
  const sim = state.locals[id]
  if (!sim) throw new Error('找不到此本地圆桌项目。')
  const snap = getLocalSnapshot(id)!
  const { schemaVersion, roles, turns, ...session } = snap
  return readExport({
    schemaVersion,
    exportedAt: new Date().toISOString(),
    source: {
      synthetic: true,
      mode: 'replay',
      caseId: sim.id,
      caseVersion: 'local-1',
    },
    session,
    roles,
    turns,
    result: sim.result,
    evidence: sim.evidence,
  }, snap.id, 'replay')
}

export function resetProjectSession(mode: ProjectMode, id: string) {
  if (mode === 'replay') resetReplay(defaultReplayCase, true)
  else if (mode === 'local') resetLocalSimulation(id)
}
