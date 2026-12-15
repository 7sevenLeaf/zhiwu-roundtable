import { computed, reactive, ref } from 'vue'
import type { Catalog } from '../domain/catalog'
import type { Evidence, InterviewConfig, RoleSnapshot, SessionResult, SessionSnapshot, Turn } from '../domain/interview'
import { readExport } from '../domain/validateInterview'
import { defaultReplayCase, replayFrame, resetReplay } from './replay'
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
  // Replace stale live entries with authenticated user's authoritative server projects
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

function resolveLocalRoles(roleIds: string[]) {
  return roleIds
    .map((roleId) => defaultLocalCatalog.roles.find((role) => role.id === roleId))
    .filter((role): role is RoleSnapshot => Boolean(role))
}

function validLocalRoles(roles: RoleSnapshot[], roleIds: string[]) {
  return roles.length >= 2 && roles.length <= 6 && roles.length === roleIds.length &&
    new Set(roleIds).size === roleIds.length && roles.some((role) => role.type === 'student') &&
    roles.some((role) => role.type === 'teacher')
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
  const maxTurns = Math.max(config.maxTurns, teachers.length + 1)
  const evidence: Evidence[] = teachers.map((teacher, index) => ({
    id: `${id}-ev-${index + 1}`,
    status: 'available',
    label: `${teacher.expertise}入门评估清单`,
    locator: '时间投入与阶段门槛',
    excerpt: `${teacher.expertise}方向建议先完成一个最小闭环，记录真实耗时与卡点，再验证兴趣、适配度和持续投入方式。`,
  }))
  const turns: Turn[] = []
  const covered = new Set<string>(['明确诉求'])

  function pushTurn(
    role: RoleSnapshot,
    topic: string,
    text: string,
    action: Turn['decision']['action'],
    reason: string,
    evidenceIds: string[],
    stateChanges: Turn['stateChanges'] = [],
  ) {
    const seq = turns.length + 1
    covered.add(topic)
    turns.push({
      id: `t${seq}`,
      seq,
      roleId: role.id,
      topic,
      text,
      decision: { action, reason, evidenceIds },
      progressAfter: {
        currentTopic: topic,
        coveredTopics: [...covered],
        openQuestions: ['下一步的时间投入与阶段成果如何确认？'],
        remainingTurns: maxTurns - seq,
      },
      stateChanges,
    })
  }

  pushTurn(
    student,
    '明确诉求',
    `我是${config.major}大${config.grade}学生，每周大概能抽出 ${hours} 小时。我目前的核心困惑是：${config.goal}。想听听各位老师的判断。`,
    'open',
    '先由学生陈述专业背景、时间预算与核心问题，建立圆桌讨论基准。',
    [],
  )

  teachers.forEach((teacher, index) => {
    if (index > 0 && turns.length + (teachers.length - index) < maxTurns) {
      const turnId = `t${turns.length + 1}`
      pushTurn(
        student,
        teacher.expertise,
        `我平时课程排得比较散，整块时间主要集中在周末。如果周中每次只有 1 小时左右的零散时间，${teacher.expertise}这条线能拆开推进吗？`,
        'ask',
        '学生补充真实时间形态，需要继续确认零散时间下的可执行性。',
        [],
        [{
          roleId: student.id,
          field: '时间形态约束',
          before: `每周 ${hours} 小时（未区分整块/零散）`,
          after: '周中多为 1 小时零散时段，整块时间在周末',
          basisTurnId: turnId,
          evidenceIds: [],
        }],
      )
    }
    pushTurn(
      teacher,
      teacher.expertise,
      `从${teacher.expertise}角度看，每周 ${hours} 小时可以起步，但要把目标收敛成一个两周内可验证的小任务。周中零散时间用于拆解与记录，周末整块时间完成关键实践，再根据真实产出判断是否继续投入。`,
      'supplement',
      `由${teacher.name}结合学生背景，给出${teacher.expertise}方向的时间安排与验证建议。`,
      [evidence[index].id],
    )
  })

  while (turns.length < maxTurns) {
    const teacher = teachers[(turns.length - 1) % teachers.length]
    pushTurn(student, '行动确认', `如果先做一次低成本尝试，我最应该观察哪些信号，再决定是否继续深入${teacher.expertise}？`, 'ask', '学生需要把各方建议收敛成可观察的行动标准。', [])
    if (turns.length < maxTurns) {
      pushTurn(teacher, '行动对比', `建议记录实际耗时、完成质量和主动投入程度。两周后如果仍能稳定推进，并产出一个可展示的小成果，再增加${teacher.expertise}的投入；否则及时缩小范围或调整方向。`, 'supplement', `由${teacher.name}帮助学生形成可复盘的行动标准。`, [evidence[teachers.indexOf(teacher)].id])
    }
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

  const result: SessionResult = {
    sessionId: id,
    recommendations: teachers.map((teacher, index) => ({
      id: `${id}-rec-${index + 1}`,
      roleId: teacher.id,
      turnId: turns.find((turn) => turn.roleId === teacher.id)!.id,
      text: `先用两周完成一次${teacher.expertise}最小验证任务，再依据实际产出和时间消耗决定下一阶段投入。`,
      conditions: ['每周能保留一次连续专注时段', '愿意记录过程并完成一次复盘'],
      kind: 'role_opinion',
      evidenceIds: [evidence[index].id],
      pendingChecks: ['确认该方向当前的入门要求与可获得的实践机会'],
    })),
    openQuestions: ['需向本院系或意向导师确认近期是否有开放课题或实践名额。'],
    evidenceIndex: evidence,
  }

  return { id, title, snapshots, frame: 0, result, evidence }
}

export function createLocalProject(config: InterviewConfig, roleIds: string[], customTitle?: string) {
  const id = `local-${Date.now().toString(36)}`
  const resolvedRoles = resolveLocalRoles(roleIds)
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

  const nextTurns = [...current.turns, askTurn, replyTurn]
  const updatedSnapshot: SessionSnapshot = {
    ...current,
    status: 'completed',
    stage: 'done',
    version: current.version + 1,
    config: { ...current.config, maxTurns: nextTurns.length },
    progress: replyTurn.progressAfter,
    turns: nextTurns,
    endReason: 'topics_resolved',
  }

  sim.snapshots = [...sim.snapshots.slice(0, sim.frame + 1), updatedSnapshot]
  sim.frame = sim.snapshots.length - 1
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
    const snap = replayFrame(defaultReplayCase)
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
