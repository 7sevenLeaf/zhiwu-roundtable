<script setup lang="ts">
import { computed, onMounted, ref, watch } from 'vue'
import { useRouter } from 'vue-router'
import { ArrowLeft, ArrowRight, ArrowUp, Check, Refresh, X } from 'reicon-vue'
import AppIcon from '../../components/AppIcon.vue'
import TeacherPickerStrip from '../../components/TeacherPickerStrip.vue'
import { catalogErrors, type Catalog } from '../../domain/catalog'
import type { InterviewConfig, RoleSnapshot } from '../../domain/interview'
import { avatarImage } from '../../services/avatars'
import { resetHeaderState } from '../../services/headerState'
import { createLive, getCatalog, liveBaseUrl, LiveError } from '../../services/live'
import { recordLastRoundtable } from '../../services/onboarding'
import {
  recommendTeachers,
  STUDENT_PERSONAS,
  suggestQuestions,
  type StudentPersona,
} from '../../services/personas'
import { createLocalProject, defaultLocalCatalog, registerLiveProject } from '../../services/projects'
import { configureStage } from '../../services/stageState'

type SetupStep = 'student' | 'teachers' | 'question'

const router = useRouter()

const catalog = ref<Catalog>(defaultLocalCatalog)
const liveAvailable = ref(false)
const step = ref<SetupStep>('student')
const customStudentMode = ref(false)
const inspectedPersona = ref<StudentPersona | null>(null)
const selectedPersonaId = ref<string>(STUDENT_PERSONAS[0].id)

const config = ref<InterviewConfig>({
  major: STUDENT_PERSONAS[0].major,
  grade: STUDENT_PERSONAS[0].grade,
  goal: '',
  weeklyHours: STUDENT_PERSONAS[0].weeklyHours,
  maxTurns: 4,
  background: STUDENT_PERSONAS[0].background,
})

const customBackground = ref('')
const selectedTeacherIds = ref<string[]>([])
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
      studentCallout: step.value === 'student',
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

function inspectPersona(persona: StudentPersona) {
  selectedPersonaId.value = persona.id
  inspectedPersona.value = persona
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
  const target = persona ?? inspectedPersona.value ?? STUDENT_PERSONAS.find((p) => p.id === selectedPersonaId.value) ?? STUDENT_PERSONAS[0]
  customStudentMode.value = false
  selectedPersonaId.value = target.id
  applyPersonaToConfig(target)
  inspectedPersona.value = null
  step.value = 'teachers'
}

function openCustomStudentInput() {
  inspectedPersona.value = null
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

watch([step, seatedRoles], syncStage, { deep: true, immediate: true })

onMounted(async () => {
  resetHeaderState('')
  syncStage()

  if (!liveBaseUrl) return
  try {
    const liveCatalog = await getCatalog()
    catalog.value = liveCatalog
    liveAvailable.value = true
    syncStage()
  } catch {
    liveAvailable.value = false
  }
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

  <section class="setup-guided-sheet" :data-step="step">
    <!-- STEP 1: Student Persona -->
    <template v-if="step === 'student'">
      <div class="setup-sheet-head">
        <h1 class="setup-sheet-title">
          {{ customStudentMode ? '填写你的个人背景' : '选择与你相似的学生画像' }}
        </h1>
        <button
          v-if="customStudentMode"
          type="button"
          class="text-action-btn"
          @click="customStudentMode = false"
        >
          <AppIcon :icon="ArrowLeft" />
          <span>画像列表</span>
        </button>
      </div>

      <Transition name="fade-slide" mode="out-in">
        <div v-if="!customStudentMode" key="grid-mode" class="student-grid-wrap">
          <div class="persona-grid-2col" role="list">
            <button
              v-for="persona in STUDENT_PERSONAS"
              :key="persona.id"
              type="button"
              role="listitem"
              class="persona-card"
              :class="{ 'is-selected': selectedPersonaId === persona.id }"
              @click="inspectPersona(persona)"
            >
              <div class="persona-card-top">
                <img :src="avatarImage(studentBaseRole)" :alt="persona.name" class="avatar-img avatar-sm" />
                <div class="persona-card-head">
                  <span class="persona-card-name">{{ persona.name }}</span>
                  <span class="persona-card-tag">{{ persona.shortTag }}</span>
                </div>
              </div>
              <p class="persona-card-brief">{{ persona.brief }}</p>
            </button>
          </div>

          <button
            type="button"
            class="student-custom-bar"
            @click="openCustomStudentInput"
          >
            <span class="student-custom-placeholder">可输入您的具体信息</span>
            <AppIcon :icon="ArrowRight" />
          </button>
        </div>

        <div v-else key="custom-mode" class="student-custom-expanded">
          <textarea
            v-model="customBackground"
            class="custom-student-textarea"
            rows="4"
            placeholder="输入你的专业基础、已修课程、最近卡住的真实困惑…"
          />

          <div class="background-field-list">
            <label class="bg-field-item">
              <span>专业</span>
              <input v-model="config.major" type="text" placeholder="例如：软件工程" />
            </label>
            <label class="bg-field-item">
              <span>年级</span>
              <select v-model.number="config.grade">
                <option :value="1">大一</option>
                <option :value="2">大二</option>
                <option :value="3">大三</option>
                <option :value="4">大四</option>
                <option :value="5">大五</option>
              </select>
            </label>
            <label class="bg-field-item">
              <span>每周投入</span>
              <div class="bg-hours-input">
                <input v-model.number="config.weeklyHours" type="number" min="1" max="40" />
                <span>小时</span>
              </div>
            </label>
          </div>

          <button type="button" class="btn btn-primary setup-full-btn" @click="confirmCustomStudent">
            <span>确认画像</span>
            <AppIcon :icon="ArrowRight" />
          </button>
        </div>
      </Transition>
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

      <form class="composer-box setup-question-box" @submit.prevent="startMeeting">
        <textarea
          v-model="config.goal"
          class="composer-input"
          rows="3"
          placeholder="输入你想讨论的问题，或点击上方推荐问题"
        />
        <div class="composer-footer">
          <button type="button" class="text-action-btn" @click="step = 'teachers'">
            <AppIcon :icon="ArrowLeft" />
            <span>调整老师 ({{ selectedTeachers.length }})</span>
          </button>

          <button
            type="submit"
            class="btn btn-primary start-meeting-btn"
            :disabled="!canStartMeeting"
          >
            <span>{{ submitting ? '正在开启…' : '开始会议' }}</span>
            <AppIcon :icon="ArrowUp" />
          </button>
        </div>
      </form>

      <p v-if="submitError" class="status-text status-error">{{ submitError }}</p>
    </template>

    <!-- Student Persona Detail Modal -->
    <Transition name="fade-slide">
      <div
        v-if="inspectedPersona"
        class="persona-detail-backdrop"
        role="dialog"
        aria-modal="true"
        :aria-label="`${inspectedPersona.name}详情`"
        @click.self="inspectedPersona = null"
      >
        <div class="persona-detail-card">
          <div class="persona-detail-head">
            <div class="persona-card-top">
              <img :src="avatarImage(studentBaseRole)" :alt="inspectedPersona.name" class="avatar-img avatar-md" />
              <div class="persona-card-head">
                <span class="persona-detail-name">{{ inspectedPersona.name }}</span>
                <span class="persona-card-tag">{{ inspectedPersona.major }} · 大{{ gradeChar(inspectedPersona.grade) }} · 每周 {{ inspectedPersona.weeklyHours }} 小时</span>
              </div>
            </div>
            <button type="button" class="icon-btn" aria-label="关闭详情" @click="inspectedPersona = null">
              <AppIcon :icon="X" />
            </button>
          </div>

          <div class="persona-detail-body">
            <div class="persona-detail-block">
              <span class="persona-detail-label">已修课程</span>
              <div class="persona-course-row">
                <span v-for="course in inspectedPersona.courses" :key="course" class="course-chip">{{ course }}</span>
              </div>
            </div>
            <div class="persona-detail-block">
              <span class="persona-detail-label">背景情况</span>
              <p>{{ inspectedPersona.background }}</p>
            </div>
            <div class="persona-detail-block">
              <span class="persona-detail-label">当前困惑</span>
              <p>{{ inspectedPersona.confusion }}</p>
            </div>
          </div>

          <button type="button" class="btn btn-primary setup-full-btn" @click="confirmPersona(inspectedPersona)">
            <AppIcon :icon="Check" />
            <span>选择此画像</span>
          </button>
        </div>
      </div>
    </Transition>
  </section>
</template>
