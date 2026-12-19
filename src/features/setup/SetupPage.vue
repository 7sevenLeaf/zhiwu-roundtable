<script setup lang="ts">
import { vPress, vReveal } from '../../services/motion'
import { computed, onMounted, onUnmounted, ref, watch } from 'vue'
import { useRoute, useRouter } from 'vue-router'
import { ArrowLeft, ArrowRight, Check, Compass, Pen, Play, Refresh, Sparkles, Stop, Users, VolumeUp, X } from 'reicon-vue'
import AppIcon from '../../components/AppIcon.vue'
import LiquidComposer from '../../components/LiquidComposer.vue'
import ParticipantEditDialog from '../../components/ParticipantEditDialog.vue'
import SelectMenu from '../../components/SelectMenu.vue'
import StudentAccordion from '../../components/StudentAccordion.vue'
import TeacherPickerStrip from '../../components/TeacherPickerStrip.vue'
import { catalogErrors, type Catalog, type OrchestratorTopology } from '../../domain/catalog'
import type { DiscussionDepth, InterviewConfig, RoleSnapshot } from '../../domain/interview'
import { avatarImage } from '../../services/avatars'
import { rolesForStage } from '../../services/campusAppearance'
import { resetHeaderState } from '../../services/headerState'
import {
  activeLiveBaseUrl,
  createLive,
  getCatalog,
  getThinkingSummaryPref,
  listLiveModels,
  LiveError,
  matchLivePersonas,
  probeLiveBaseUrl,
  recommendLiveQuestions,
  recommendLiveTeachers,
  setThinkingSummaryPref,
  type LiveModelOption,
} from '../../services/live'
import { recordLastRoundtable } from '../../services/onboarding'
import {
  buildRecommendedLineup,
  buildStudentSelfIntro,
  mergeBackendTeacherRecommendations,
  mergeLepisMatchReasons,
  rankStudentPersonasWithScore,
  recommendTeachers,
  STUDENT_PERSONAS,
  suggestQuestions,
  teacherMetadata,
  type BackendTeacherRecommendation,
  type MergedStudentMatch,
  type StudentPersona,
} from '../../services/personas'
import { createLocalProject, defaultLocalCatalog, registerLiveProject } from '../../services/projects'
import { replayCases, type ReplayCase } from '../../services/replay'
import { getRoleTheme } from '../../services/roleTheme'
import { isServerAuthenticated, serverModeState, type LepisArchetypeMatch } from '../../services/serverMode'
import { configureStage } from '../../services/stageState'
import { stopSpeech, toggleSpeak, ttsState } from '../../services/tts'
import '../../styles/setup-persona.css'

type SetupStep = 'student' | 'teachers' | 'question'

interface PendingLepisPersonaDraft {
  personaId?: string
  syntheticName?: string
  clusterName?: string
  highlights?: string[]
  speakingStyle?: string
}

const PENDING_LEPIS_PERSONA_KEY = 'zhiwu:pending-lepis-persona:v1'
const LIVE_ROLE_OVERRIDES_KEY = 'zhiwu:live-role-overrides:v1'
const SESSION_TOPOLOGY_KEY = 'zhiwu:session-topology:v1'

const DEPTH_OPTIONS: ReadonlyArray<{ key: DiscussionDepth; value: number; label: string }> = [
  { key: 'brief', value: 4, label: '简短' },
  { key: 'standard', value: 6, label: '标准' },
  { key: 'deep', value: 8, label: '深入' },
]

const TOPOLOGY_OPTIONS: ReadonlyArray<{ value: OrchestratorTopology; label: string }> = [
  { value: 'supervisor', label: '主持调度' },
  { value: 'selector', label: '防连麦点名' },
  { value: 'parallel_fanout', label: '并行共识' },
  { value: 'swarm', label: '自由交接' },
]

const MAJORS = ['软件工程', '计算机科学与技术', '人工智能', '数据科学', '信息管理', '自动化', '电子信息']
const GRADE_OPTIONS = [
  { value: 1, label: '大一' },
  { value: 2, label: '大二' },
  { value: 3, label: '大三' },
  { value: 4, label: '大四' },
  { value: 5, label: '研一' },
]

const route = useRoute()
const router = useRouter()

const catalog = ref<Catalog>(defaultLocalCatalog)
const liveAvailable = ref(false)
const step = ref<SetupStep>('student')
const customStudentMode = ref(false)
const casesMenuOpen = ref(false)
const lineupInfoOpen = ref(false)
const displayedPersonas = ref<StudentPersona[]>([...STUDENT_PERSONAS])
const personaSimilarity = ref<Record<string, number>>({})
const personaReasonsMap = ref<Record<string, string[]>>({})
const selectedPersonaId = ref<string>('')

const config = ref<InterviewConfig>({
  major: STUDENT_PERSONAS[0].major,
  grade: STUDENT_PERSONAS[0].grade,
  goal: '',
  weeklyHours: STUDENT_PERSONAS[0].weeklyHours,
  maxTurns: 6,
  courses: [...STUDENT_PERSONAS[0].courses],
  background: STUDENT_PERSONAS[0].background,
  constraints: [STUDENT_PERSONAS[0].riskFocus],
})

const selectedDepth = ref<DiscussionDepth>('standard')
const availableModels = ref<LiveModelOption[]>([])
const selectedModelId = ref('')
const showThinkingSummary = ref<boolean>(getThinkingSummaryPref())
const selectedTopology = ref<OrchestratorTopology>('supervisor')

const livePersonaMatches = ref<LepisArchetypeMatch[]>([])
const liveTeacherRecs = ref<BackendTeacherRecommendation[]>([])
const liveQuestions = ref<string[]>([])

const customBackground = ref('')
const selectedTeacherIds = ref<string[]>([])
const customRoles = ref<Record<string, RoleSnapshot>>({})
const submitting = ref(false)
const submitError = ref('')
const questionSeedOffset = ref(0)
const appliedLepisBanner = ref<{ name: string; cluster: string } | null>(null)
const roleEditNotice = ref('')
const participantEditDialog = ref<InstanceType<typeof ParticipantEditDialog>>()

let matchDebounceTimer: number | undefined
let roleNoticeTimer: number | undefined
let teacherRecTimer: number | undefined
let questionRecTimer: number | undefined
let personaMatchReqSeq = 0
let teacherRecReqSeq = 0
let questionRecReqSeq = 0

const majorOptions = computed(() =>
  [...new Set([...MAJORS, config.value.major])].map((value) => ({ value, label: value })),
)

const hourOptions = computed(() =>
  [...new Set([4, 6, 8, 10, 12, 16, config.value.weeklyHours])]
    .sort((a, b) => a - b)
    .map((value) => ({ value, label: `每周 ${value} 小时`, shortLabel: `${value}h/周` })),
)

const depthSelectOptions = computed(() =>
  DEPTH_OPTIONS.map((item) => ({
    value: item.key,
    label: `${item.label}（${item.value} 轮）`,
    shortLabel: item.label,
  })),
)

const modelSelectOptions = computed(() => {
  if (!availableModels.value.length) {
    return [{ value: '', label: '默认模型', shortLabel: '默认模型' }]
  }
  return availableModels.value.map((m) => ({
    value: m.id,
    label: m.isDefault ? `${m.label} · 默认` : m.label,
    shortLabel: m.label,
  }))
})

const activeModelMeta = computed(
  () => availableModels.value.find((m) => m.id === selectedModelId.value) ?? availableModels.value[0],
)

watch(selectedDepth, (key) => {
  const opt = DEPTH_OPTIONS.find((d) => d.key === key)
  if (opt) config.value.maxTurns = opt.value
})

watch(showThinkingSummary, (val) => {
  setThinkingSummaryPref(val)
})

function gradeChar(grade: number) {
  return ['一', '二', '三', '四', '五'][Math.max(0, Math.min(4, grade - 1))] ?? String(grade)
}

function shortRoleName(name: string) {
  return name.split('·')[0]?.trim() || name
}

const studentBaseRole = computed<RoleSnapshot>(() => {
  const fromCatalog = catalog.value.roles.find((r) => r.type === 'student') ?? defaultLocalCatalog.roles[0]
  if (customStudentMode.value) {
    return {
      ...fromCatalog,
      name: appliedLepisBanner.value?.name ? `${appliedLepisBanner.value.name} · 参考` : '我 · 学生',
      expertise: `${config.value.major} · 大${gradeChar(config.value.grade)}`,
      knowledgeBoundary: customBackground.value.trim() || '本人已修课程、时间安排与真实困惑',
    }
  }
  const persona = STUDENT_PERSONAS.find((p) => p.id === selectedPersonaId.value) ?? STUDENT_PERSONAS[0]
  return {
    ...fromCatalog,
    name: persona.name,
    expertise: persona.shortTag,
    knowledgeBoundary: persona.background,
  }
})

const selectedTeachers = computed<RoleSnapshot[]>(() => {
  return selectedTeacherIds.value
    .map((id) => customRoles.value[id] ?? catalog.value.roles.find((r) => r.id === id))
    .filter((r): r is RoleSnapshot => Boolean(r && r.type === 'teacher'))
})

const seatedRoles = computed<RoleSnapshot[]>(() => {
  const student = customRoles.value[studentBaseRole.value.id] ?? studentBaseRole.value
  if (step.value === 'student') return [student]
  return [student, ...selectedTeachers.value]
})

const studentContext = computed(() => {
  if (customStudentMode.value) {
    return {
      major: config.value.major,
      grade: config.value.grade,
      weeklyHours: config.value.weeklyHours,
      background: customBackground.value,
      goal: config.value.goal,
      courses: config.value.courses,
      constraints: config.value.constraints,
      tags: [] as string[],
    }
  }
  const persona = STUDENT_PERSONAS.find((p) => p.id === selectedPersonaId.value) ?? STUDENT_PERSONAS[0]
  return {
    major: persona.major,
    grade: persona.grade,
    weeklyHours: persona.weeklyHours,
    background: persona.background,
    goal: config.value.goal || persona.confusion,
    courses: persona.courses,
    constraints: [persona.riskFocus],
    tags: persona.tags,
  }
})

const customSelfIntroPreview = computed(() =>
  buildStudentSelfIntro({
    name: appliedLepisBanner.value?.name || '我',
    major: config.value.major,
    grade: config.value.grade,
    weeklyHours: config.value.weeklyHours,
    background: customBackground.value,
    goal: config.value.goal,
  }),
)

const isSpeakingCustomPreview = computed(() => ttsState.speakingKey === 'custom-stu-preview')

function handleSpeakCustomIntro() {
  toggleSpeak('custom-stu-preview', customSelfIntroPreview.value, 'stu-default', '我')
}

const rankedTeachers = computed(() => {
  const localRanked = recommendTeachers(studentContext.value, catalog.value.roles)
  if (liveAvailable.value && liveTeacherRecs.value.length) {
    return mergeBackendTeacherRecommendations(localRanked, liveTeacherRecs.value)
  }
  return localRanked
})

const recommendedLineup = computed(() =>
  buildRecommendedLineup(
    rankedTeachers.value,
    studentContext.value,
    Math.min(3, Math.max(2, rankedTeachers.value.length)),
  ),
)

const isUsingRecommendedLineup = computed(() => {
  const recIds = recommendedLineup.value.roleIds
  if (!recIds.length || selectedTeacherIds.value.length !== recIds.length) return false
  return recIds.every((id) => selectedTeacherIds.value.includes(id))
})

const activeConflictHint = computed(() => {
  if (!selectedTeachers.value.length) return recommendedLineup.value.conflictHint
  if (selectedTeachers.value.length === 1) {
    const only = selectedTeachers.value[0]
    const theme = getRoleTheme(only.id, only.name, only.expertise)
    return `当前仅入席「${theme.stanceTag}」视角，再邀 1 位不同立场导师可触发观点碰撞。`
  }
  const tags = new Set(selectedTeachers.value.flatMap((t) => teacherMetadata(t).tags))
  if (tags.has('保研') && tags.has('求职')) return '保研时间节点与求职回报视角正面交锋，看清双线冲突与止损开关。'
  if (tags.has('科研') && tags.has('工程')) return '学术壁垒与工程落地双视角对撞，避免单一立场盲区。'
  return recommendedLineup.value.summary
})

const recommendedQuestions = computed(() => {
  const localList = suggestQuestions(studentContext.value, selectedTeachers.value)
  const source = liveAvailable.value && liveQuestions.value.length >= 2
    ? liveQuestions.value
    : liveAvailable.value && liveQuestions.value.length
      ? Array.from(new Set([...liveQuestions.value, ...localList]))
      : localList
  if (!source.length) return []
  const shift = questionSeedOffset.value % source.length
  const rotated = [...source.slice(shift), ...source.slice(0, shift)]
  return rotated.slice(0, 3)
})

const canProceedToQuestion = computed(() => selectedTeachers.value.length >= 1)
const canStartMeeting = computed(
  () => config.value.goal.trim().length >= 2 && selectedTeachers.value.length >= 1 && !submitting.value,
)

function applyMergedMatches(merged: MergedStudentMatch[], autoSelectTop = false) {
  displayedPersonas.value = merged.map((item) => item.persona)
  const simMap: Record<string, number> = {}
  const reasonsMap: Record<string, string[]> = {}
  for (const item of merged) {
    simMap[item.persona.id] = item.similarity
    reasonsMap[item.persona.id] = item.reasons
  }
  personaSimilarity.value = simMap
  personaReasonsMap.value = reasonsMap
  if (autoSelectTop && displayedPersonas.value[0]) {
    selectedPersonaId.value = displayedPersonas.value[0].id
  }
}

function recomputeStudentMatches(autoSelectTop = false) {
  const textSignal = customStudentMode.value
    ? customBackground.value
    : `${config.value.background ?? ''} ${config.value.goal}`
  const scored = rankStudentPersonasWithScore({
    text: textSignal,
    major: config.value.major,
    grade: config.value.grade,
    weeklyHours: config.value.weeklyHours,
  })
  const remoteBase = livePersonaMatches.value.length
    ? livePersonaMatches.value
    : serverModeState.profileData?.lepis_matches
  const merged = mergeLepisMatchReasons(scored, remoteBase)
  applyMergedMatches(merged, autoSelectTop)

  if (liveAvailable.value) {
    const seq = ++personaMatchReqSeq
    void matchLivePersonas({
      major: config.value.major,
      grade: config.value.grade,
      weeklyHours: config.value.weeklyHours,
      goal: config.value.goal,
      text: textSignal,
      background: customStudentMode.value ? customBackground.value : config.value.background,
      courses: config.value.courses,
      topK: 6,
    })
      .then((matches) => {
        if (seq !== personaMatchReqSeq || !matches.length) return
        livePersonaMatches.value = matches
        const refreshed = mergeLepisMatchReasons(scored, matches)
        applyMergedMatches(refreshed, autoSelectTop)
      })
      .catch(() => {})
  }
}

function scheduleRemoteTeacherRecs() {
  window.clearTimeout(teacherRecTimer)
  if (!liveAvailable.value) {
    liveTeacherRecs.value = []
    return
  }
  teacherRecTimer = window.setTimeout(() => {
    const seq = ++teacherRecReqSeq
    const ctx = studentContext.value
    void recommendLiveTeachers({
      major: ctx.major,
      grade: ctx.grade,
      weeklyHours: ctx.weeklyHours,
      goal: ctx.goal || '',
      background: ctx.background || '',
      courses: ctx.courses ?? [],
      constraints: ctx.constraints ?? [],
      topK: 8,
    })
      .then((list) => {
        if (seq !== teacherRecReqSeq) return
        liveTeacherRecs.value = list
      })
      .catch(() => {})
  }, 180)
}

function scheduleRemoteQuestions(forceImmediate = false) {
  window.clearTimeout(questionRecTimer)
  if (!liveAvailable.value) {
    liveQuestions.value = []
    return
  }
  const run = () => {
    const seq = ++questionRecReqSeq
    const ctx = studentContext.value
    void recommendLiveQuestions({
      major: ctx.major,
      grade: ctx.grade,
      weeklyHours: ctx.weeklyHours,
      goal: ctx.goal || '',
      background: ctx.background || '',
      courses: ctx.courses ?? [],
      constraints: ctx.constraints ?? [],
      topK: 5,
    })
      .then((qs) => {
        if (seq !== questionRecReqSeq || !qs.length) return
        liveQuestions.value = qs
      })
      .catch(() => {})
  }
  if (forceImmediate) run()
  else questionRecTimer = window.setTimeout(run, 220)
}

function rotateRecommendedQuestions() {
  questionSeedOffset.value += 1
  if (liveAvailable.value && !liveQuestions.value.length) scheduleRemoteQuestions(true)
}

function scheduleDebouncedMatch() {
  window.clearTimeout(matchDebounceTimer)
  matchDebounceTimer = window.setTimeout(() => {
    recomputeStudentMatches(false)
  }, 260)
}

function setDropzoneHighlight(active: boolean) {
  const zone = document.querySelector<HTMLElement>('[data-roundtable-dropzone]')
  if (zone) zone.classList.toggle('is-role-dragover', active)
}

function handleSaveCustomRole(updated: RoleSnapshot) {
  customRoles.value = { ...customRoles.value, [updated.id]: updated }
  window.clearTimeout(roleNoticeTimer)
  roleEditNotice.value = `已保存「${shortRoleName(updated.name)}」的自定义称呼与专长`
  roleNoticeTimer = window.setTimeout(() => {
    roleEditNotice.value = ''
  }, 3200)
}

function openEditTeacher(role: RoleSnapshot) {
  void participantEditDialog.value?.open(role)
}

function syncStage() {
  const cameraMode = step.value === 'student' ? 'student-third-person' : 'setup-invite'
  configureStage(
    {
      visible: true,
      sceneKey: `setup:${step.value}`,
      cameraMode,
      roles: rolesForStage(seatedRoles.value, config.value.background),
      catalogRoles: catalog.value.roles,
      activeRoleId: step.value === 'student' ? seatedRoles.value[0]?.id : undefined,
      editable: step.value === 'teachers',
      condensedProgress: 0,
    },
    {
      onAddRole: addTeacher,
      onRemoveRole: removeTeacher,
      onSaveRole: handleSaveCustomRole,
      onSelectRole: (role) => {
        if (role.type === 'student') {
          step.value = 'student'
          return true
        }
        if (step.value === 'question' && role.type === 'teacher') {
          step.value = 'teachers'
          return true
        }
        return false
      },
    },
  )
}

function openCuratedReplay(item: ReplayCase) {
  const id = item.snapshots[0]?.id
  if (!id) return
  stopSpeech()
  casesMenuOpen.value = false
  recordLastRoundtable(`/interviews/replay/${id}`)
  void router.push({ name: 'interview', params: { mode: 'replay', id } })
}

function selectPersona(persona: StudentPersona) {
  selectedPersonaId.value = selectedPersonaId.value === persona.id ? '' : persona.id
  applyPersonaToConfig(persona)
}

function applyPersonaToConfig(persona: StudentPersona) {
  config.value = {
    ...config.value,
    major: persona.major,
    grade: persona.grade,
    weeklyHours: persona.weeklyHours,
    courses: [...persona.courses],
    background: persona.background,
    constraints: [persona.riskFocus],
  }
}

function confirmPersona(persona?: StudentPersona) {
  const target = persona ?? STUDENT_PERSONAS.find((p) => p.id === selectedPersonaId.value) ?? STUDENT_PERSONAS[0]
  stopSpeech()
  customStudentMode.value = false
  selectedPersonaId.value = target.id
  applyPersonaToConfig(target)
  step.value = 'teachers'
}

function openCustomStudentInput() {
  customStudentMode.value = true
  recomputeStudentMatches(false)
}

function closeCustomStudentInput() {
  customStudentMode.value = false
  if (ttsState.speakingKey === 'custom-stu-preview') stopSpeech()
}

function confirmCustomStudent() {
  stopSpeech()
  if (!config.value.major.trim()) config.value.major = '本科在读'
  config.value.background = customBackground.value.trim() || customSelfIntroPreview.value
  config.value.courses = undefined
  config.value.constraints = undefined
  step.value = 'teachers'
}

function addTeacher(role: RoleSnapshot) {
  if (role.type !== 'teacher') return
  if (selectedTeacherIds.value.includes(role.id)) return
  if (selectedTeacherIds.value.length >= 5) {
    submitError.value = '圆桌最多邀请 5 位导师。'
    return
  }
  submitError.value = ''
  selectedTeacherIds.value = [...selectedTeacherIds.value, role.id]
}

function removeTeacher(role: RoleSnapshot) {
  selectedTeacherIds.value = selectedTeacherIds.value.filter((id) => id !== role.id)
}

function applyRecommendedLineup() {
  if (!recommendedLineup.value.roleIds.length) return
  submitError.value = ''
  selectedTeacherIds.value = [...recommendedLineup.value.roleIds]
}

function goToQuestionStep() {
  if (!canProceedToQuestion.value) return
  stopSpeech()
  setDropzoneHighlight(false)
  submitError.value = ''
  step.value = 'question'
}

function pickSuggestedQuestion(q: string) {
  config.value.goal = q
  submitError.value = ''
}

function persistLiveRoleOverrides(
  sessionId: string,
  overrides: Record<string, Partial<Pick<RoleSnapshot, 'name' | 'expertise' | 'knowledgeBoundary'>>>,
) {
  if (!Object.keys(overrides).length) return
  try {
    const raw = window.localStorage.getItem(LIVE_ROLE_OVERRIDES_KEY)
    const parsed = raw ? (JSON.parse(raw) as Record<string, unknown>) : {}
    const next = typeof parsed === 'object' && parsed && !Array.isArray(parsed) ? { ...parsed } : {}
    next[sessionId] = overrides
    window.localStorage.setItem(LIVE_ROLE_OVERRIDES_KEY, JSON.stringify(next))
  } catch { /* ignore */ }
}

function persistSessionTopology(sessionId: string, topology: OrchestratorTopology) {
  try {
    const raw = window.localStorage.getItem(SESSION_TOPOLOGY_KEY)
    const parsed = raw ? (JSON.parse(raw) as Record<string, unknown>) : {}
    const next = typeof parsed === 'object' && parsed && !Array.isArray(parsed) ? { ...parsed } : {}
    next[sessionId] = topology
    window.localStorage.setItem(SESSION_TOPOLOGY_KEY, JSON.stringify(next))
  } catch { /* ignore */ }
}

function collectRoleOverrides() {
  const overrides: Record<string, Partial<Pick<RoleSnapshot, 'name' | 'expertise' | 'knowledgeBoundary'>>> = {}
  for (const role of seatedRoles.value) {
    const edited = customRoles.value[role.id]
    if (edited) {
      overrides[role.id] = {
        name: edited.name,
        expertise: edited.expertise,
        knowledgeBoundary: edited.knowledgeBoundary,
      }
    }
  }
  return overrides
}

async function startMeeting() {
  submitError.value = ''
  stopSpeech()
  const roleIds = seatedRoles.value.map((r) => r.id)
  const payloadConfig: InterviewConfig = {
    ...config.value,
    major: config.value.major.trim() || '本科在读',
    goal: config.value.goal.trim(),
    weeklyHours: Number(config.value.weeklyHours) || 8,
    maxTurns: Number(config.value.maxTurns) || 6,
    background: customStudentMode.value ? customBackground.value.trim() || undefined : config.value.background,
  }
  const errors = catalogErrors(catalog.value, payloadConfig, roleIds)
  if (Object.keys(errors).length) {
    submitError.value = Object.values(errors)[0]
    return
  }

  const roleOverrides = collectRoleOverrides()
  const hasOverrides = Object.keys(roleOverrides).length > 0

  submitting.value = true
  try {
    if (liveAvailable.value) {
      const chosenModel = activeModelMeta.value
      const livePayloadConfig: InterviewConfig = {
        ...payloadConfig,
        depth: selectedDepth.value,
        adaptiveConvergence: true,
        enableThinking: showThinkingSummary.value,
        ...(chosenModel?.provider ? { modelProvider: chosenModel.provider } : {}),
      }
      const created = await createLive({ config: livePayloadConfig, roleIds })
      if (hasOverrides) persistLiveRoleOverrides(created.id, roleOverrides)
      persistSessionTopology(created.id, selectedTopology.value)
      setThinkingSummaryPref(showThinkingSummary.value)
      setThinkingSummaryPref(showThinkingSummary.value, created.id)
      registerLiveProject(created)
      recordLastRoundtable(`/interviews/live/${created.id}`)
      await router.push({ name: 'interview', params: { mode: 'live', id: created.id } })
      return
    }
    const createdId = createLocalProject(payloadConfig, roleIds, undefined, hasOverrides ? roleOverrides : undefined)
    persistSessionTopology(createdId, selectedTopology.value)
    setThinkingSummaryPref(showThinkingSummary.value)
    setThinkingSummaryPref(showThinkingSummary.value, createdId)
    recordLastRoundtable(`/interviews/local/${createdId}`)
    await router.push({ name: 'interview', params: { mode: 'local', id: createdId } })
  } catch (err) {
    if (err instanceof LiveError && err.status >= 400 && err.status < 500) {
      submitError.value = err.message
    } else {
      const createdId = createLocalProject(payloadConfig, roleIds, undefined, hasOverrides ? roleOverrides : undefined)
      persistSessionTopology(createdId, selectedTopology.value)
      recordLastRoundtable(`/interviews/local/${createdId}`)
      await router.push({ name: 'interview', params: { mode: 'local', id: createdId } })
    }
  } finally {
    submitting.value = false
  }
}

function parseGradeNumber(gradeStr?: string | null): number | null {
  if (!gradeStr) return null
  const map: Record<string, number> = { 大一: 1, 大二: 2, 大三: 3, 大四: 4, 研一: 5 }
  return map[gradeStr] ?? null
}

function consumePendingLepisPersona() {
  let draft: PendingLepisPersonaDraft | null = null
  try {
    const raw = window.localStorage.getItem(PENDING_LEPIS_PERSONA_KEY)
    if (raw) {
      draft = JSON.parse(raw) as PendingLepisPersonaDraft
      window.localStorage.removeItem(PENDING_LEPIS_PERSONA_KEY)
    }
  } catch { /* ignore */ }

  const queryId = typeof route.query.lepisPersona === 'string' ? route.query.lepisPersona.trim() : ''
  const queryName = typeof route.query.lepisName === 'string' ? route.query.lepisName.trim() : ''
  if (!draft && !queryId) return

  const name = draft?.syntheticName?.trim() || queryName || queryId || '参考画像'
  const cluster = draft?.clusterName?.trim() || ''
  const highlights = Array.isArray(draft?.highlights) ? draft.highlights.filter(Boolean) : []
  const speakingStyle = draft?.speakingStyle?.trim() || ''

  const summaryParts = [
    cluster ? `参考定位：${cluster}` : '',
    highlights.length ? `关键特征：${highlights.join('；')}` : '',
    speakingStyle ? `表达倾向：${speakingStyle}` : '',
  ].filter(Boolean)

  const combinedText = summaryParts.join('。') || `套用参考学生画像：${name}`
  customBackground.value = combinedText
  config.value.background = combinedText
  customStudentMode.value = true
  step.value = 'student'
  appliedLepisBanner.value = { name, cluster }
  recomputeStudentMatches(true)
  if (queryId || queryName) void router.replace({ name: 'setup' })
}

function hydrateFromServerProfile() {
  const data = serverModeState.profileData
  if (!data || !isServerAuthenticated.value) return
  const p = data.profile
  if (p.major) config.value.major = p.major
  const g = parseGradeNumber(p.grade)
  if (g) config.value.grade = g
  if (typeof p.weekly_hours === 'number' && p.weekly_hours > 0) config.value.weeklyHours = p.weekly_hours
  if (p.experience && !customBackground.value.trim()) {
    customBackground.value = p.experience
    config.value.background = p.experience
  }
  if (data.goal && !config.value.goal.trim()) config.value.goal = data.goal
  recomputeStudentMatches(false)
}

async function syncLiveModels() {
  if (!liveAvailable.value) {
    availableModels.value = []
    selectedModelId.value = ''
    return
  }
  try {
    const res = await listLiveModels()
    availableModels.value = res.models
    if (!selectedModelId.value || !res.models.some((m) => m.id === selectedModelId.value)) {
      selectedModelId.value = res.defaultModelId || res.models[0]?.id || ''
    }
  } catch {
    availableModels.value = []
  }
}

async function syncCatalogForMode() {
  let base = activeLiveBaseUrl()
  if (!base) base = await probeLiveBaseUrl().catch(() => '')
  if (!base) {
    catalog.value = defaultLocalCatalog
    liveAvailable.value = false
    availableModels.value = []
    livePersonaMatches.value = []
    liveTeacherRecs.value = []
    liveQuestions.value = []
    selectedTeacherIds.value = selectedTeacherIds.value.filter((id) =>
      defaultLocalCatalog.roles.some((r) => r.id === id),
    )
    syncStage()
    return
  }
  try {
    const liveCatalog = await getCatalog()
    catalog.value = liveCatalog
    liveAvailable.value = true
    selectedTeacherIds.value = selectedTeacherIds.value.filter((id) =>
      liveCatalog.roles.some((r) => r.id === id),
    )
    syncStage()
    void syncLiveModels()
    recomputeStudentMatches(false)
    if (step.value === 'teachers') scheduleRemoteTeacherRecs()
    if (step.value === 'question') scheduleRemoteQuestions(true)
  } catch {
    catalog.value = defaultLocalCatalog
    liveAvailable.value = false
    availableModels.value = []
    syncStage()
  }
}

watch([step, seatedRoles], syncStage, { deep: true, immediate: true })
watch(
  () => [step.value, studentContext.value.major, studentContext.value.grade, studentContext.value.weeklyHours, studentContext.value.background, studentContext.value.goal, liveAvailable.value],
  ([currentStep]) => {
    if (!liveAvailable.value) return
    if (currentStep === 'teachers') scheduleRemoteTeacherRecs()
    else if (currentStep === 'question') scheduleRemoteQuestions()
  },
)
watch(
  () => [customBackground.value, config.value.major, config.value.grade, config.value.weeklyHours],
  () => {
    if (customStudentMode.value) scheduleDebouncedMatch()
  },
)
watch(() => [serverModeState.mode, serverModeState.apiBaseUrl], () => { void syncCatalogForMode() })
watch(() => serverModeState.profileData, () => { hydrateFromServerProfile() })
watch(() => route.query.lepisPersona, (val) => { if (val) consumePendingLepisPersona() })

onMounted(async () => {
  resetHeaderState('')
  recomputeStudentMatches(false)
  syncStage()
  hydrateFromServerProfile()
  consumePendingLepisPersona()
  await syncCatalogForMode()
})

onUnmounted(() => {
  window.clearTimeout(matchDebounceTimer)
  window.clearTimeout(roleNoticeTimer)
  window.clearTimeout(teacherRecTimer)
  window.clearTimeout(questionRecTimer)
  setDropzoneHighlight(false)
  stopSpeech()
})
</script>

<template>
  <Teleport to="#stage-top-slot">
    <Transition name="strip-reveal">
      <TeacherPickerStrip
        v-if="step === 'teachers'"
        :teachers="rankedTeachers"
        :selected-role-ids="selectedTeacherIds"
        @add="addTeacher"
        @remove="removeTeacher"
        @drag-state="setDropzoneHighlight"
      />
    </Transition>
  </Teleport>

  <section v-reveal="step" class="setup-guided-sheet liquid-glass-sheet" :data-step="step">
    <!-- STEP 1: Student Persona Selection -->
    <template v-if="step === 'student'">
      <div class="setup-sheet-head">
        <h1 class="setup-sheet-title">选择与你相似的学生画像</h1>
        <div class="sp-head-actions">
          <button
            v-if="replayCases.length"
            type="button"
            class="sp-cases-pill liquid-glass-pill"
            :aria-expanded="casesMenuOpen"
            @click="casesMenuOpen = !casesMenuOpen"
          >
            <AppIcon :icon="Compass" />
            <span>案例</span>
          </button>
          <button
            type="button"
            class="icon-btn"
            aria-label="刷新推荐画像"
            @click="recomputeStudentMatches(true)"
          >
            <AppIcon :icon="Refresh" />
          </button>
        </div>
      </div>

      <!-- Compact Curated Deep Cases Drawer (only when toggled) -->
      <div v-if="casesMenuOpen" class="sp-cases-popover liquid-glass" role="list" aria-label="精选深度圆桌案例">
        <button
          v-for="item in replayCases"
          :key="item.snapshots[0].id"
          type="button"
          role="listitem"
          class="sp-case-row"
          @click="openCuratedReplay(item)"
        >
          <span class="sp-case-row-copy">
            <strong>{{ item.title }}</strong>
            <small>{{ item.highlightPersona || item.tags?.slice(0, 2).join(' · ') }}</small>
          </span>
          <AppIcon :icon="Play" />
        </button>
      </div>

      <!-- Applied LEPIS Reference Persona Banner (only when applied) -->
      <div v-if="appliedLepisBanner" class="sp-lepis-chip liquid-glass-pill" role="status">
        <AppIcon :icon="Sparkles" />
        <span>已套用参考画像：{{ appliedLepisBanner.name }}</span>
        <button type="button" class="sp-chip-x" aria-label="关闭提示" @click="appliedLepisBanner = null">
          <AppIcon :icon="X" />
        </button>
      </div>

      <div class="student-grid-wrap">
        <StudentAccordion
          :personas="displayedPersonas"
          :active-id="selectedPersonaId"
          :similarity-map="personaSimilarity"
          :match-reasons-map="personaReasonsMap"
          @select="selectPersona"
          @confirm="confirmPersona"
        />

        <div class="smooth-collapse" :class="{ 'is-open': !customStudentMode }">
          <div class="smooth-collapse-inner">
            <button
              type="button"
              class="student-custom-bar liquid-glass"
              :tabindex="customStudentMode ? -1 : 0"
              @click="openCustomStudentInput"
            >
              <span class="student-custom-placeholder">可输入您的具体信息</span>
              <AppIcon :icon="ArrowRight" />
            </button>
          </div>
        </div>

        <div class="smooth-collapse" :class="{ 'is-open': customStudentMode }">
          <div class="smooth-collapse-inner">
            <div v-if="customStudentMode" class="sp-custom-wrap">
              <div class="sp-custom-mini-bar">
                <button type="button" class="text-action-btn" @click="closeCustomStudentInput">
                  <AppIcon :icon="ArrowLeft" />
                  <span>返回预设</span>
                </button>
                <button
                  v-if="ttsState.supported"
                  type="button"
                  class="text-action-btn"
                  @click="handleSpeakCustomIntro"
                >
                  <AppIcon :icon="isSpeakingCustomPreview ? Stop : VolumeUp" />
                  <span>{{ isSpeakingCustomPreview ? '停止' : '试听自述' }}</span>
                </button>
              </div>
              <LiquidComposer
                v-model="customBackground"
                placeholder="输入你的专业基础、已修课程或项目经历…"
                submit-aria-label="确认画像"
                :allow-empty-submit="true"
                :rows="2"
                @submit="confirmCustomStudent"
              >
                <template #left>
                  <div class="profile-tags">
                    <SelectMenu id="student-major" v-model="config.major" label="专业" :options="majorOptions" />
                    <SelectMenu id="student-grade" v-model="config.grade" label="年级" :options="GRADE_OPTIONS" />
                    <SelectMenu id="student-hours" v-model="config.weeklyHours" label="每周投入时间" :options="hourOptions" />
                  </div>
                </template>
              </LiquidComposer>
            </div>
          </div>
        </div>
      </div>
    </template>

    <!-- STEP 2: Invite Teachers -->
    <template v-else-if="step === 'teachers'">
      <div class="setup-step-bar">
        <button type="button" class="text-action-btn" @click="step = 'student'">
          <AppIcon :icon="ArrowLeft" />
          <span>重选画像</span>
        </button>
        <span class="setup-step-count">已入座 {{ selectedTeachers.length }} 位老师</span>
      </div>

      <!-- Compact One-Click Complementary Lineup Row -->
      <div v-if="recommendedLineup.roleIds.length" class="sp-lineup-row">
        <button
          type="button"
          class="sp-lineup-pill liquid-glass-pill"
          :class="{ 'is-applied': isUsingRecommendedLineup }"
          @click="applyRecommendedLineup"
        >
          <AppIcon :icon="isUsingRecommendedLineup ? Check : Users" />
          <span>{{ isUsingRecommendedLineup ? '已采用推荐阵容' : '一键推荐互补阵容' }}</span>
        </button>
        <button
          type="button"
          class="sp-hint-toggle"
          :aria-expanded="lineupInfoOpen"
          @click="lineupInfoOpen = !lineupInfoOpen"
        >
          {{ lineupInfoOpen ? '收起说明' : '碰撞预告' }}
        </button>
      </div>
      <p v-if="lineupInfoOpen && activeConflictHint" class="sp-conflict-note">{{ activeConflictHint }}</p>

      <div v-if="selectedTeachers.length" class="seated-teacher-chips">
        <div
          v-for="teacher in selectedTeachers"
          :key="teacher.id"
          class="seated-chip liquid-glass-pill"
        >
          <img
            v-if="avatarImage(teacher)"
            :src="avatarImage(teacher)"
            :alt="teacher.name"
            class="avatar-img avatar-xs"
          />
          <span>{{ shortRoleName(teacher.name) }}</span>
          <button
            type="button"
            class="sp-chip-icon"
            :aria-label="`自定义${teacher.name}的称呼与专长`"
            @click="openEditTeacher(teacher)"
          >
            <AppIcon :icon="Pen" />
          </button>
          <button
            type="button"
            class="sp-chip-icon"
            :aria-label="`移除${teacher.name}`"
            @click="removeTeacher(teacher)"
          >
            <AppIcon :icon="X" />
          </button>
        </div>
      </div>

      <p v-if="roleEditNotice" class="meta-text" role="status">{{ roleEditNotice }}</p>
      <p v-if="submitError" class="status-text status-error">{{ submitError }}</p>

      <button
        type="button"
        v-press
        class="btn btn-primary setup-full-btn"
        :disabled="!canProceedToQuestion"
        @click="goToQuestionStep"
      >
        <span>下一步</span>
        <AppIcon :icon="ArrowRight" />
      </button>
    </template>

    <!-- STEP 3: Ask Question & Start Meeting -->
    <template v-else>
      <div class="setup-sheet-head">
        <h1 class="setup-sheet-title">你想向老师提出哪些问题？</h1>
        <button
          type="button"
          class="icon-btn"
          aria-label="换一批推荐问题"
          @click="rotateRecommendedQuestions"
        >
          <AppIcon :icon="Refresh" />
        </button>
      </div>

      <!-- Compact Single-Row Control Bar (matches 48b7404 03-setup-questions.png) -->
      <div class="live-options">
        <SelectMenu
          id="setup-depth"
          v-model="selectedDepth"
          label="讨论深度"
          :options="depthSelectOptions"
        />
        <SelectMenu
          v-if="liveAvailable && availableModels.length"
          id="setup-model"
          v-model="selectedModelId"
          label="推理模型"
          :options="modelSelectOptions"
        />
        <SelectMenu
          v-else
          id="setup-topology"
          v-model="selectedTopology"
          label="调度模式"
          :options="TOPOLOGY_OPTIONS"
        />
        <label class="sp-thinking-check">
          <input v-model="showThinkingSummary" type="checkbox" />
          <span>显示思考摘要</span>
        </label>
      </div>

      <div class="suggested-questions">
        <button
          v-for="q in recommendedQuestions"
          :key="q"
          type="button"
          v-press
          class="suggested-question-pill liquid-glass"
          :class="{ 'is-picked': config.goal === q }"
          :disabled="submitting"
          @click="pickSuggestedQuestion(q)"
        >
          {{ q }}
        </button>
      </div>

      <LiquidComposer
        v-model="config.goal"
        :prompts="recommendedQuestions"
        placeholder="输入你想讨论的问题，或点击上方推荐问题"
        submit-aria-label="开始会议"
        :disabled="!canStartMeeting"
        :busy="submitting"
        :rows="2"
        @submit="startMeeting"
      >
        <template #left>
          <span v-if="submitting" role="status">正在进入圆桌…</span>
          <button v-else type="button" class="ppc-glass-chip" @click="step = 'teachers'">
            <AppIcon :icon="ArrowLeft" />
            <span>调整老师 ({{ selectedTeachers.length }})</span>
          </button>
        </template>
      </LiquidComposer>

      <p v-if="submitError" class="status-text status-error">{{ submitError }}</p>
    </template>
  </section>

  <ParticipantEditDialog ref="participantEditDialog" @save="handleSaveCustomRole" />
</template>
