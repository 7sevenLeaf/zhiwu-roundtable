<script setup lang="ts">
import { computed, onMounted, ref, watch } from 'vue'
import { useRouter } from 'vue-router'
import { ArrowLeft, ArrowRight, AngleDown, Refresh, Server, X } from 'reicon-vue'
import AppIcon from '../../components/AppIcon.vue'
import LiquidComposer from '../../components/LiquidComposer.vue'
import StudentAccordion from '../../components/StudentAccordion.vue'
import TeacherPickerStrip from '../../components/TeacherPickerStrip.vue'
import { catalogErrors, type Catalog } from '../../domain/catalog'
import type { InterviewConfig, RoleSnapshot } from '../../domain/interview'
import { avatarImage } from '../../services/avatars'
import { resetHeaderState } from '../../services/headerState'
import { activeLiveBaseUrl, createLive, getCatalog, LiveError } from '../../services/live'
import { recordLastRoundtable } from '../../services/onboarding'
import {
  rankStudentPersonasWithScore,
  recommendTeachers,
  STUDENT_PERSONAS,
  suggestQuestions,
  type StudentPersona,
} from '../../services/personas'
import { createLocalProject, defaultLocalCatalog, registerLiveProject } from '../../services/projects'
import {
  isServerAuthenticated,
  isServerMode,
  openServerModeDrawer,
  serverModeState,
} from '../../services/serverMode'
import { configureStage } from '../../services/stageState'

type SetupStep = 'student' | 'teachers' | 'question'

const router = useRouter()

const catalog = ref<Catalog>(defaultLocalCatalog)
const liveAvailable = ref(false)
const step = ref<SetupStep>('student')
const customStudentMode = ref(false)
const displayedPersonas = ref<StudentPersona[]>([...STUDENT_PERSONAS])
const personaSimilarity = ref<Record<string, number>>({})
const selectedPersonaId = ref<string>('')

const config = ref<InterviewConfig>({
  major: STUDENT_PERSONAS[0].major,
  grade: STUDENT_PERSONAS[0].grade,
  goal: '',
  weeklyHours: STUDENT_PERSONAS[0].weeklyHours,
  maxTurns: 4,
  background: STUDENT_PERSONAS[0].background,
})

const customBackground = ref('')
const openBgMenu = ref<'major' | 'grade' | 'hours' | null>(null)
const selectedTeacherIds = ref<string[]>([])
const userPickedTurns = ref(false)
const TURN_OPTIONS = [4, 6, 8] as const

function cycleMaxTurns() {
  userPickedTurns.value = true
  const current = Number(config.value.maxTurns) || 4
  const idx = TURN_OPTIONS.findIndex((n) => n > current)
  config.value.maxTurns = idx >= 0 ? TURN_OPTIONS[idx] : TURN_OPTIONS[0]
}

const MAJOR_OPTIONS = ['软件工程', '计算机科学与技术', '人工智能', '数据科学', '信息管理', '自动化', '电子信息']
const GRADE_OPTIONS = [
  { value: 1, label: '大一' },
  { value: 2, label: '大二' },
  { value: 3, label: '大三' },
  { value: 4, label: '大四' },
  { value: 5, label: '研一' },
]
const HOURS_OPTIONS = [4, 6, 8, 10, 12, 16]

const renderedBgMenu = ref<'major' | 'grade' | 'hours'>('major')

function toggleBgMenu(menu: 'major' | 'grade' | 'hours') {
  if (openBgMenu.value === menu) {
    openBgMenu.value = null
  } else {
    renderedBgMenu.value = menu
    openBgMenu.value = menu
  }
}

function onPopoverBeforeEnter(el: Element) {
  const node = el as HTMLElement
  node.style.height = '0px'
  node.style.opacity = '0'
  node.style.transform = 'translateY(8px)'
  node.style.overflow = 'hidden'
}

function onPopoverEnter(el: Element) {
  const node = el as HTMLElement
  // Force reflow so browser interpolates height smoothly even inside nested grid/flex containers
  void node.offsetHeight
  node.style.transition = 'height 300ms cubic-bezier(0.22, 1, 0.36, 1), opacity 240ms ease, transform 300ms cubic-bezier(0.22, 1, 0.36, 1)'
  node.style.height = `${node.scrollHeight}px`
  node.style.opacity = '1'
  node.style.transform = 'translateY(0)'
}

function onPopoverAfterEnter(el: Element) {
  const node = el as HTMLElement
  node.style.height = 'auto'
  node.style.overflow = ''
  node.style.transition = ''
}

function onPopoverBeforeLeave(el: Element) {
  const node = el as HTMLElement
  node.style.height = `${node.scrollHeight}px`
  node.style.opacity = '1'
  node.style.transform = 'translateY(0)'
  node.style.overflow = 'hidden'
}

function onPopoverLeave(el: Element) {
  const node = el as HTMLElement
  void node.offsetHeight
  node.style.transition = 'height 240ms cubic-bezier(0.22, 1, 0.36, 1), opacity 180ms ease, transform 240ms cubic-bezier(0.22, 1, 0.36, 1)'
  node.style.height = '0px'
  node.style.opacity = '0'
  node.style.transform = 'translateY(6px)'
}

function pickMajor(value: string) {
  config.value.major = value
  openBgMenu.value = null
}

function pickGrade(value: number) {
  config.value.grade = value
  openBgMenu.value = null
}

function pickHours(value: number) {
  config.value.weeklyHours = value
  openBgMenu.value = null
}
const customRoles = ref<Record<string, RoleSnapshot>>({})
const submitting = ref(false)
const submitError = ref('')
const questionSeedOffset = ref(0)

const studentBaseRole = computed<RoleSnapshot>(() => {
  const fromCatalog = catalog.value.roles.find((r) => r.type === 'student') ?? defaultLocalCatalog.roles[0]
  if (customStudentMode.value) {
    return {
      ...fromCatalog,
      name: '我 · 学生',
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
      tags: [] as string[],
    }
  }
  const persona = STUDENT_PERSONAS.find((p) => p.id === selectedPersonaId.value) ?? STUDENT_PERSONAS[0]
  return {
    major: persona.major,
    grade: persona.grade,
    weeklyHours: persona.weeklyHours,
    background: persona.background,
    tags: persona.tags,
  }
})

const rankedTeachers = computed(() => recommendTeachers(studentContext.value, catalog.value.roles))

const recommendedQuestions = computed(() => {
  const list = suggestQuestions(studentContext.value, selectedTeachers.value)
  if (!list.length) return []
  const shift = questionSeedOffset.value % list.length
  return [...list.slice(shift), ...list.slice(0, shift)]
})

const canProceedToQuestion = computed(() => selectedTeachers.value.length >= 1)
const canStartMeeting = computed(
  () => config.value.goal.trim().length >= 2 && selectedTeachers.value.length >= 1 && !submitting.value,
)

function gradeChar(grade: number) {
  return ['一', '二', '三', '四', '五'][Math.max(0, Math.min(4, grade - 1))] ?? String(grade)
}

function syncStage() {
  const cameraMode = step.value === 'student' ? 'student-third-person' : 'setup-invite'
  configureStage(
    {
      visible: true,
      sceneKey: `setup:${step.value}`,
      cameraMode,
      studentCallout: false,
      roles: seatedRoles.value,
      catalogRoles: catalog.value.roles,
      activeRoleId: step.value === 'student' ? seatedRoles.value[0]?.id : undefined,
      editable: step.value === 'teachers',
      roleStripOpen: false,
      condensedProgress: 0,
    },
    {
      onAddRole: addTeacher,
      onRemoveRole: removeTeacher,
      onSaveRole: (updated) => {
        customRoles.value = { ...customRoles.value, [updated.id]: updated }
      },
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

function refreshRecommendedPersonas() {
  const scored = rankStudentPersonasWithScore({
    text: customBackground.value,
    major: config.value.major,
    grade: config.value.grade,
    weeklyHours: config.value.weeklyHours,
  })
  displayedPersonas.value = scored.map((item) => item.persona)
  const map: Record<string, number> = {}
  for (const item of scored) map[item.persona.id] = item.similarity
  personaSimilarity.value = map
  if (displayedPersonas.value[0]) {
    selectedPersonaId.value = displayedPersonas.value[0].id
  }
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
    courses: persona.courses,
    background: persona.background,
  }
}

function confirmPersona(persona?: StudentPersona) {
  const target = persona ?? STUDENT_PERSONAS.find((p) => p.id === selectedPersonaId.value) ?? STUDENT_PERSONAS[0]
  customStudentMode.value = false
  selectedPersonaId.value = target.id
  applyPersonaToConfig(target)
  step.value = 'teachers'
}

function openCustomStudentInput() {
  customStudentMode.value = true
}

function confirmCustomStudent() {
  if (!config.value.major.trim()) config.value.major = '本科在读'
  config.value.background = customBackground.value.trim() || undefined
  step.value = 'teachers'
}

function addTeacher(role: RoleSnapshot) {
  if (role.type !== 'teacher') return
  if (selectedTeacherIds.value.includes(role.id)) return
  if (selectedTeacherIds.value.length >= 5) {
    submitError.value = '圆桌最多邀请 5 位老师。'
    return
  }
  submitError.value = ''
  selectedTeacherIds.value = [...selectedTeacherIds.value, role.id]
}

function removeTeacher(role: RoleSnapshot) {
  selectedTeacherIds.value = selectedTeacherIds.value.filter((id) => id !== role.id)
}

function goToQuestionStep() {
  if (!canProceedToQuestion.value) return
  submitError.value = ''
  if (!userPickedTurns.value) {
    config.value.maxTurns = Math.min(8, Math.max(4, selectedTeachers.value.length + 1))
  }
  step.value = 'question'
}

function pickSuggestedQuestion(q: string) {
  config.value.goal = q
  submitError.value = ''
}

async function startMeeting() {
  submitError.value = ''
  const roleIds = seatedRoles.value.map((r) => r.id)
  const payloadConfig: InterviewConfig = {
    ...config.value,
    major: config.value.major.trim() || '本科在读',
    goal: config.value.goal.trim(),
    weeklyHours: Number(config.value.weeklyHours) || 8,
    maxTurns: Number(config.value.maxTurns) || 4,
    background: customStudentMode.value ? customBackground.value.trim() || undefined : config.value.background,
  }
  const errors = catalogErrors(catalog.value, payloadConfig, roleIds)
  if (Object.keys(errors).length) {
    submitError.value = Object.values(errors)[0]
    return
  }

  submitting.value = true
  try {
    if (liveAvailable.value) {
      const created = await createLive({ config: payloadConfig, roleIds })
      registerLiveProject(created)
      const targetPath = `/interviews/live/${created.id}`
      recordLastRoundtable(targetPath)
      await router.push({ name: 'interview', params: { mode: 'live', id: created.id } })
      return
    }
    const createdId = createLocalProject(payloadConfig, roleIds)
    const targetPath = `/interviews/local/${createdId}`
    recordLastRoundtable(targetPath)
    await router.push({ name: 'interview', params: { mode: 'local', id: createdId } })
  } catch (err) {
    if (err instanceof LiveError && err.status >= 400 && err.status < 500) {
      submitError.value = err.message
    } else {
      const createdId = createLocalProject(payloadConfig, roleIds)
      const targetPath = `/interviews/local/${createdId}`
      recordLastRoundtable(targetPath)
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

function hydrateFromServerProfile() {
  const data = serverModeState.profileData
  if (!data || !isServerAuthenticated.value) return
  const p = data.profile
  if (p.major) config.value.major = p.major
  const g = parseGradeNumber(p.grade)
  if (g) config.value.grade = g
  if (typeof p.weekly_hours === 'number' && p.weekly_hours > 0) {
    config.value.weeklyHours = p.weekly_hours
  }
  if (p.experience && !customBackground.value.trim()) {
    customBackground.value = p.experience
    config.value.background = p.experience
  }
  if (data.goal && !config.value.goal.trim()) {
    config.value.goal = data.goal
  }
}

async function syncCatalogForMode() {
  const base = activeLiveBaseUrl()
  if (!base) {
    catalog.value = defaultLocalCatalog
    liveAvailable.value = false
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
  } catch {
    catalog.value = defaultLocalCatalog
    liveAvailable.value = false
    syncStage()
  }
}

watch([step, seatedRoles], syncStage, { deep: true, immediate: true })
watch(
  () => [serverModeState.mode, serverModeState.apiBaseUrl],
  () => {
    void syncCatalogForMode()
  },
)
watch(
  () => serverModeState.profileData,
  () => {
    hydrateFromServerProfile()
  },
)

onMounted(async () => {
  resetHeaderState('')
  syncStage()
  hydrateFromServerProfile()
  await syncCatalogForMode()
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
      />
    </Transition>
  </Teleport>

  <section class="setup-guided-sheet liquid-glass-sheet" :data-step="step">
    <!-- STEP 1: Student Persona + Inline Expandable Background Input -->
    <template v-if="step === 'student'">
      <div class="setup-sheet-head">
        <h1 class="setup-sheet-title">选择与你相似的学生画像</h1>
        <div class="setup-head-actions">
          <button
            type="button"
            class="mode-pill-btn"
            :class="{ 'is-server': isServerMode }"
            aria-label="切换本地模式或服务器模式"
            @click="openServerModeDrawer"
          >
            <AppIcon :icon="Server" />
            <span>{{ isServerMode ? (liveAvailable ? '服务器·Qwen4' : '服务器') : '本地模式' }}</span>
          </button>
          <button
            type="button"
            class="icon-btn"
            aria-label="根据输入刷新推荐画像"
            title="刷新相似画像"
            @click="refreshRecommendedPersonas"
          >
            <AppIcon :icon="Refresh" />
          </button>
        </div>
      </div>

      <div class="student-grid-wrap">
        <StudentAccordion
          :personas="displayedPersonas"
          :active-id="selectedPersonaId"
          :similarity-map="personaSimilarity"
          @select="selectPersona"
          @confirm="confirmPersona"
        />

        <div class="smooth-collapse" :class="{ 'is-open': !customStudentMode }">
          <div class="smooth-collapse-inner">
            <button
              type="button"
              class="student-custom-bar"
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
            <div class="student-custom-expanded">
              <div class="bg-popover-anchor">
                <Transition
                  mode="out-in"
                  @before-enter="onPopoverBeforeEnter"
                  @enter="onPopoverEnter"
                  @after-enter="onPopoverAfterEnter"
                  @before-leave="onPopoverBeforeLeave"
                  @leave="onPopoverLeave"
                >
                  <div
                    v-if="openBgMenu"
                    :key="openBgMenu"
                    class="bg-popover-motion"
                  >
                    <div
                      class="bg-glass-popover liquid-glass"
                      role="menu"
                      :aria-label="renderedBgMenu === 'major' ? '选择专业' : renderedBgMenu === 'grade' ? '选择年级' : '选择每周投入时间'"
                    >
                      <template v-if="renderedBgMenu === 'major'">
                  <button
                    v-for="item in MAJOR_OPTIONS"
                    :key="item"
                    type="button"
                    role="menuitemradio"
                    class="bg-popover-item"
                    :class="{ 'is-active': config.major === item }"
                    :aria-checked="config.major === item"
                    @click="pickMajor(item)"
                  >
                    {{ item }}
                  </button>
                </template>
                <template v-else-if="renderedBgMenu === 'grade'">
                  <button
                    v-for="item in GRADE_OPTIONS"
                    :key="item.value"
                    type="button"
                    role="menuitemradio"
                    class="bg-popover-item"
                    :class="{ 'is-active': config.grade === item.value }"
                    :aria-checked="config.grade === item.value"
                    @click="pickGrade(item.value)"
                  >
                    {{ item.label }}
                  </button>
                </template>
                <template v-else>
                  <button
                    v-for="h in HOURS_OPTIONS"
                    :key="h"
                    type="button"
                    role="menuitemradio"
                    class="bg-popover-item"
                    :class="{ 'is-active': config.weeklyHours === h }"
                    :aria-checked="config.weeklyHours === h"
                    @click="pickHours(h)"
                  >
                    每周 {{ h }} 小时
                  </button>
                    </template>
                  </div>
                </div>
                </Transition>

            <LiquidComposer
              v-model="customBackground"
              placeholder="输入你的专业基础、已修课程或项目经历…"
              submit-aria-label="确认画像"
              :rows="2"
              @submit="confirmCustomStudent"
            >
              <template #left>
                <button
                  type="button"
                  class="ppc-glass-chip"
                  :class="{ 'is-open': openBgMenu === 'major' }"
                  @click="toggleBgMenu('major')"
                >
                  <span>{{ config.major || '专业' }}</span>
                  <AppIcon :icon="AngleDown" />
                </button>
                <button
                  type="button"
                  class="ppc-glass-chip"
                  :class="{ 'is-open': openBgMenu === 'grade' }"
                  @click="toggleBgMenu('grade')"
                >
                  <span>大{{ gradeChar(config.grade) }}</span>
                  <AppIcon :icon="AngleDown" />
                </button>
                <button
                  type="button"
                  class="ppc-glass-chip"
                  :class="{ 'is-open': openBgMenu === 'hours' }"
                  @click="toggleBgMenu('hours')"
                >
                  <span>{{ config.weeklyHours }}h/周</span>
                  <AppIcon :icon="AngleDown" />
                </button>
              </template>
            </LiquidComposer>
              </div>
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

      <div v-if="selectedTeachers.length" class="seated-teacher-chips">
        <button
          v-for="teacher in selectedTeachers"
          :key="teacher.id"
          type="button"
          class="seated-chip"
          @click="removeTeacher(teacher)"
        >
          <img
            v-if="avatarImage(teacher)"
            :src="avatarImage(teacher)"
            :alt="teacher.name"
            class="avatar-img avatar-xs"
          />
          <span>{{ teacher.name.split('·')[0]?.trim() }}</span>
          <AppIcon :icon="X" />
        </button>
      </div>

      <p v-if="submitError" class="status-text status-error">{{ submitError }}</p>

      <button
        type="button"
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
          @click="questionSeedOffset += 1"
        >
          <AppIcon :icon="Refresh" />
        </button>
      </div>

      <div class="suggested-questions">
        <button
          v-for="q in recommendedQuestions"
          :key="q"
          type="button"
          class="suggested-question-pill"
          :class="{ 'is-picked': config.goal === q }"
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
        :rows="2"
        @submit="startMeeting"
      >
        <template #left>
          <button type="button" class="ppc-glass-chip" @click="step = 'teachers'">
            <AppIcon :icon="ArrowLeft" />
            <span>调整老师 ({{ selectedTeachers.length }})</span>
          </button>
          <button
            type="button"
            class="ppc-glass-chip"
            aria-label="切换圆桌发言轮次"
            title="点击切换发言轮次（4 / 6 / 8 轮）"
            @click="cycleMaxTurns"
          >
            <span>{{ config.maxTurns }} 轮</span>
          </button>
        </template>
      </LiquidComposer>

      <p v-if="submitError" class="status-text status-error">{{ submitError }}</p>
    </template>
  </section>
</template>

<style scoped>
.setup-head-actions {
  display: inline-flex;
  align-items: center;
  gap: 6px;
}

.mode-pill-btn {
  display: inline-flex;
  align-items: center;
  gap: 4px;
  padding: 4px 10px;
  border-radius: 999px;
  border: 1px solid var(--line);
  background: var(--surface);
  color: var(--text-secondary);
  font-size: 12px;
  font-weight: 500;
  cursor: pointer;
  transition: background 0.16s ease, border-color 0.16s ease, color 0.16s ease;
}

.mode-pill-btn.is-server {
  border-color: rgba(0, 113, 227, 0.3);
  background: var(--accent-soft);
  color: var(--accent);
}
</style>
