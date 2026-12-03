<script setup lang="ts">
import { computed, nextTick, onMounted, reactive, ref, watch } from 'vue'
import { useRoute, useRouter } from 'vue-router'
import { AngleDown, AngleUp, ArrowRight, ArrowUp, Refresh, Sliders } from 'reicon-vue'
import AppIcon from '../../components/AppIcon.vue'
import { catalogErrors, createSchema } from '../../domain/catalog'
import type { Catalog, CreateSession } from '../../domain/catalog'
import type { InterviewConfig } from '../../domain/interview'
import { avatarImage } from '../../services/avatars'
import { resetHeaderState } from '../../services/headerState'
import { createLive, getCatalog, getRecentLive, latestLiveSnapshot, liveBaseUrl, LiveError, liveMessage } from '../../services/live'
import { foreground, online } from '../../services/platform'
import { createLocalProject, defaultLocalCatalog, registerLiveProject } from '../../services/projects'
import { defaultReplayCase, resetReplay } from '../../services/replay'

const route = useRoute()
const router = useRouter()

const isLiveConfigured = Boolean(liveBaseUrl)
const catalog = ref<Catalog | undefined>(isLiveConfigured ? undefined : defaultLocalCatalog)
const recent = ref<Awaited<ReturnType<typeof getRecentLive>>>()
const loadingCatalog = ref(false)
const creating = ref(false)
const showParams = ref(false)
const catalogMessage = ref('')
const formMessage = ref('')
const errors = ref<Record<string, string>>({})
const preset = ref('')

const fields = reactive({
  major: '软件工程',
  grade: 2 as number | '',
  goal: '',
  weeklyHours: 8 as number | '',
  maxTurns: 4 as number | '',
  courses: '',
  background: '',
  constraints: '',
})
const selection = reactive({
  student: defaultLocalCatalog.roles[0].id,
  firstTeacher: defaultLocalCatalog.roles[1].id,
  secondTeacher: defaultLocalCatalog.roles[2].id,
})

const roleFields = [
  { key: 'student', label: '学生', type: 'student' },
  { key: 'firstTeacher', label: '第一位教师', type: 'teacher' },
  { key: 'secondTeacher', label: '第二位教师', type: 'teacher' },
] as const

const numberFields = [
  { key: 'grade', label: '年级', step: 1, chips: [1, 2, 3, 4] },
  { key: 'weeklyHours', label: '每周可用时间（小时）', step: 'any', chips: [4, 8, 12, 16] },
  { key: 'maxTurns', label: '话轮上限', step: 1, chips: [4, 6, 8] },
] as const

const rerun = computed(() => typeof route.query.repeat === 'string' &&
  latestLiveSnapshot.value?.id === route.query.repeat ? latestLiveSnapshot.value : undefined)
const hasRecent = computed(() => Boolean(recent.value?.pending || recent.value?.sessionId))
const replayId = defaultReplayCase.snapshots[0].id

const selectedTeacherNames = computed(() => {
  const roles = catalog.value?.roles ?? []
  const t1 = roles.find((r) => r.id === selection.firstTeacher)?.name
  const t2 = roles.find((r) => r.id === selection.secondTeacher)?.name
  return [t1, t2].filter(Boolean).join(' · ')
})

function allowedChips(fieldKey: 'grade' | 'weeklyHours' | 'maxTurns', chips: readonly number[]) {
  const rule = catalog.value?.fields[fieldKey]
  if (!rule) return chips
  return chips.filter((v) => (rule.min === undefined || v >= rule.min) && (rule.max === undefined || v <= rule.max))
}

function apply(config?: InterviewConfig, roles?: string[]) {
  Object.assign(fields, {
    major: config?.major ?? '软件工程',
    grade: config?.grade ?? 2,
    goal: config?.goal ?? '',
    weeklyHours: config?.weeklyHours ?? 8,
    maxTurns: config?.maxTurns ?? 4,
    courses: config?.courses?.join('\n') ?? '',
    background: config?.background ?? '',
    constraints: config?.constraints?.join('\n') ?? '',
  })
  const available = catalog.value?.roles ?? []
  const first = available.find((role) => role.type === 'teacher')
  selection.student = roles?.[0] ?? available.find((role) => role.type === 'student')?.id ?? ''
  selection.firstTeacher = roles?.[1] ?? first?.id ?? ''
  selection.secondTeacher = roles?.[2] ?? available.find((role) =>
    role.type === 'teacher' && role.expertise.trim() !== first?.expertise.trim())?.id ?? ''
  errors.value = {}
  formMessage.value = ''
}

function selectPreset(id: string) {
  preset.value = id
  const match = catalog.value?.presets.find((item) => item.id === id)
  if (match) apply(match.config, match.roleIds)
}

function openOfficialDemo() {
  resetReplay(defaultReplayCase, true)
  void router.push({ name: 'interview', params: { mode: 'replay', id: replayId } })
}

async function loadDirectory() {
  if (!isLiveConfigured || loadingCatalog.value || !online.value) return
  loadingCatalog.value = true
  catalogMessage.value = ''
  try {
    const data = await getCatalog()
    catalog.value = data
    if (rerun.value) {
      const roles = rerun.value.roles
      const roleIds = [
        roles.find((role) => role.type === 'student')?.id ?? '',
        ...roles.filter((role) => role.type === 'teacher').map((role) => role.id),
      ]
      apply(rerun.value.config, roleIds)
    } else if (recent.value?.pending) {
      const pending = recent.value.pending.request
      preset.value = pending.caseId ?? ''
      apply(pending.config, pending.roleIds)
    } else if (data.presets[0]) {
      apply(data.presets[0].config, data.presets[0].roleIds)
      fields.goal = ''
    }
  } catch (error) {
    catalogMessage.value = liveMessage(error)
  } finally {
    loadingCatalog.value = false
  }
}

async function readRecent() {
  if (!isLiveConfigured) return
  try { recent.value = await getRecentLive() }
  catch (error) { formMessage.value = liveMessage(error) }
}

async function initialize() {
  resetHeaderState('新建圆桌')
  await readRecent()
  if (isLiveConfigured && !catalog.value) await loadDirectory()
}

function lines(value: string) {
  const items = value.split(/\r?\n/).map((item) => item.trim()).filter(Boolean)
  return items.length ? items : undefined
}

function clearField(key: string) {
  if (errors.value[key]) delete errors.value[key]
}

async function focusError() {
  const keys = Object.keys(errors.value)
  if (!keys.length) return
  if (keys.some((k) => k !== 'goal')) showParams.value = true
  await nextTick()
  const field = document.getElementById('config-' + keys[0])
  const disclosure = field?.closest('details')
  if (disclosure) disclosure.open = true
  field?.focus({ preventScroll: true })
  field?.scrollIntoView({ block: 'center' })
}

function normalizedErrors(input: Record<string, string>) {
  return Object.fromEntries(Object.entries(input).map(([field, message]) => {
    const key = field.replace(/^config\./, '')
    const slot = /^roleIds[.\[]([0-2])/.exec(key)?.[1]
    return [slot !== undefined ? roleFields[Number(slot)].key : key, message]
  }))
}

async function submit() {
  if (!catalog.value || creating.value) return
  if (isLiveConfigured && !online.value) return
  formMessage.value = ''
  const input: InterviewConfig = {
    major: fields.major.trim(),
    grade: fields.grade === '' ? NaN : Number(fields.grade),
    goal: fields.goal.trim(),
    weeklyHours: fields.weeklyHours === '' ? NaN : Number(fields.weeklyHours),
    maxTurns: fields.maxTurns === '' ? NaN : Number(fields.maxTurns),
    courses: lines(fields.courses),
    background: fields.background.trim() || undefined,
    constraints: lines(fields.constraints),
  }
  const roleIds = [selection.student, selection.firstTeacher, selection.secondTeacher]
  errors.value = catalogErrors(catalog.value, input, roleIds)
  const validated = createSchema.safeParse({ caseId: preset.value || undefined, config: input, roleIds })
  if (!validated.success) {
    for (const issue of validated.error.issues) {
      const field = issue.path[0] === 'config' ? issue.path[1] : undefined
      if (typeof field === 'string') errors.value[field] ??= '请填写有效的值。'
    }
  }
  if (Object.keys(errors.value).length || !validated.success) {
    await focusError()
    return
  }

  if (!isLiveConfigured) {
    const localId = createLocalProject(validated.data.config, validated.data.roleIds)
    await router.push({ name: 'interview', params: { mode: 'local', id: localId } })
    return
  }

  await startLive(validated.data, Boolean(rerun.value && !recent.value?.pending))
}

async function startLive(request: CreateSession, forceNew = false) {
  if (creating.value) return
  creating.value = true
  formMessage.value = ''
  try {
    const snapshot = await createLive(request, forceNew)
    registerLiveProject(snapshot)
    await router.push({ name: 'interview', params: { mode: 'live', id: snapshot.id } })
  } catch (error) {
    formMessage.value = liveMessage(error)
    if (error instanceof LiveError) {
      errors.value = normalizedErrors(error.fields)
      await focusError()
    }
    await readRecent()
  } finally {
    creating.value = false
  }
}

async function continueRecent() {
  if (!online.value || creating.value) return
  if (recent.value?.pending) {
    await startLive(recent.value.pending.request)
  } else if (recent.value?.sessionId) {
    await router.push({ name: 'interview', params: { mode: 'live', id: recent.value.sessionId } })
  }
}

function onGoalKeydown(event: KeyboardEvent) {
  if ((event.ctrlKey || event.metaKey) && event.key === 'Enter') {
    event.preventDefault()
    void submit()
  }
}

onMounted(initialize)
watch([foreground, online], ([active, connected]) => {
  if (active && connected && isLiveConfigured) void initialize()
})
</script>

<template>
  <section class="setup-stage" aria-labelledby="setup-title">
    <h1 id="setup-title" class="setup-heading">你想让圆桌讨论什么问题？</h1>

    <div v-if="hasRecent && !rerun" class="setup-banner">
      <button type="button" class="btn btn-secondary" :disabled="!online || creating" @click="continueRecent">
        <span>{{ recent?.pending ? '重试上次提交' : '继续最近访谈' }}</span>
        <AppIcon :icon="ArrowRight" />
      </button>
    </div>

    <p v-if="isLiveConfigured && !online" class="meta-text" role="status">网络未连接</p>
    <p v-if="loadingCatalog" class="meta-text" role="status">正在载入角色目录…</p>

    <div v-if="catalogMessage" class="notice-text">
      <p class="field-error" role="alert">{{ catalogMessage }}</p>
      <div>
        <button type="button" class="btn btn-secondary" :disabled="!online" @click="loadDirectory">
          <AppIcon :icon="Refresh" />
          <span>重试</span>
        </button>
      </div>
    </div>

    <!-- Agent 对话式新建项目输入框 -->
    <form v-if="catalog" class="setup-form" novalidate @submit.prevent="submit">
      <div class="composer-box" :class="{ 'has-error': Boolean(errors.goal) }">
        <label class="sr-only" for="config-goal">规划目标</label>
        <textarea
          id="config-goal"
          v-model="fields.goal"
          class="composer-textarea"
          rows="3"
          placeholder="输入你的学业规划困惑，例如：大二每周 8 小时，比较科研入门和工程实践"
          :required="catalog.fields.goal.required"
          :aria-invalid="Boolean(errors.goal)"
          :aria-describedby="errors.goal ? 'error-goal' : undefined"
          @input="clearField('goal')"
          @keydown="onGoalKeydown"
        />

        <div class="composer-toolbar">
          <button
            type="button"
            class="toolbar-chip"
            :aria-expanded="showParams"
            @click="showParams = !showParams"
          >
            <AppIcon :icon="Sliders" />
            <span>{{ fields.major || '专业' }} · 大{{ fields.grade || '-' }} · {{ fields.weeklyHours || '-' }}h/周</span>
            <AppIcon :icon="showParams ? AngleUp : AngleDown" />
          </button>

          <div class="composer-right">
            <span class="meta-text desktop-only-inline">{{ selectedTeacherNames }}</span>
            <button
              type="submit"
              class="send-btn"
              :disabled="(isLiveConfigured && !online) || creating"
              aria-label="发起圆桌"
            >
              <AppIcon :icon="ArrowUp" />
            </button>
          </div>
        </div>
      </div>

      <p v-if="errors.goal" id="error-goal" class="field-error">{{ errors.goal }}</p>
      <p v-if="formMessage" class="field-error" role="alert">{{ formMessage }}</p>

      <!-- 可展开的详细背景与角色配置 -->
      <div v-show="showParams" class="params-panel">
        <fieldset class="form-group" :disabled="creating">
          <legend>个人背景</legend>

          <div class="form-field">
            <label class="field-label" for="config-major">专业</label>
            <input
              id="config-major"
              v-model="fields.major"
              class="input-control"
              type="text"
              :required="catalog.fields.major.required"
              :aria-invalid="Boolean(errors.major)"
              :aria-describedby="errors.major ? 'error-major' : undefined"
              @input="clearField('major')"
            />
            <p v-if="errors.major" id="error-major" class="field-error">{{ errors.major }}</p>
          </div>

          <div v-for="field in numberFields" :key="field.key" class="form-field">
            <label class="field-label" :for="'config-' + field.key">{{ field.label }}</label>
            <div class="choice-row">
              <button
                v-for="val in allowedChips(field.key, field.chips)"
                :key="val"
                type="button"
                class="choice-item"
                :aria-pressed="fields[field.key] === val"
                @click="fields[field.key] = val; clearField(field.key)"
              >{{ field.key === 'grade' ? `大${val}` : val }}</button>
            </div>
            <input
              :id="'config-' + field.key"
              v-model.number="fields[field.key]"
              class="input-control"
              type="number"
              :step="field.step"
              :min="catalog.fields[field.key].min"
              :max="catalog.fields[field.key].max"
              :required="catalog.fields[field.key].required"
              :aria-invalid="Boolean(errors[field.key])"
              :aria-describedby="errors[field.key] ? 'error-' + field.key : undefined"
              @input="clearField(field.key)"
            />
            <p v-if="errors[field.key]" :id="'error-' + field.key" class="field-error">{{ errors[field.key] }}</p>
          </div>

          <details class="disclosure-block">
            <summary>
              <span>补充背景</span>
              <AppIcon :icon="AngleDown" />
            </summary>
            <div class="disclosure-body">
              <div
                v-for="item in [
                  { key: 'courses', label: '已修课程（每行一项）' },
                  { key: 'background', label: '已有基础' },
                  { key: 'constraints', label: '其他限制（每行一项）' },
                ] as const"
                :key="item.key"
                class="form-field"
              >
                <label class="field-label" :for="'config-' + item.key">{{ item.label }}</label>
                <textarea
                  :id="'config-' + item.key"
                  v-model="fields[item.key]"
                  class="input-control"
                  rows="2"
                  :aria-invalid="Boolean(errors[item.key])"
                  :aria-describedby="errors[item.key] ? 'error-' + item.key : undefined"
                  @input="clearField(item.key)"
                />
                <p v-if="errors[item.key]" :id="'error-' + item.key" class="field-error">{{ errors[item.key] }}</p>
              </div>
            </div>
          </details>
        </fieldset>

        <fieldset class="form-group" :disabled="creating">
          <legend>参会角色</legend>
          <div v-for="field in roleFields" :key="field.key" class="form-field">
            <span :id="'label-' + field.key" class="field-label">{{ field.label }}</span>
            <div
              :id="'config-' + field.key"
              class="option-list"
              role="radiogroup"
              tabindex="-1"
              :aria-labelledby="'label-' + field.key"
              :aria-invalid="Boolean(errors[field.key])"
              :aria-describedby="errors[field.key] ? 'error-' + field.key : undefined"
            >
              <button
                v-for="role in catalog.roles.filter((item) => item.type === field.type)"
                :key="role.id"
                type="button"
                role="radio"
                class="option-row"
                :aria-checked="selection[field.key] === role.id"
                :aria-pressed="selection[field.key] === role.id"
                @click="selection[field.key] = role.id; clearField(field.key)"
              >
                <span class="option-avatar-row">
                  <img v-if="avatarImage(role)" class="avatar-img" :src="avatarImage(role)" :alt="role.name" />
                  <span v-else class="avatar-circle" :class="role.type === 'student' ? 'avatar-student' : 'avatar-teacher-a'">
                    {{ role.type === 'student' ? '学' : role.name.slice(0, 1) }}
                  </span>
                  <span class="option-title">{{ role.name }}</span>
                </span>
                <span class="option-meta">{{ role.expertise }}</span>
              </button>
            </div>
            <p v-if="errors[field.key]" :id="'error-' + field.key" class="field-error">{{ errors[field.key] }}</p>
          </div>
        </fieldset>
      </div>
    </form>

    <!-- 快捷示例与内置离线演示入口 -->
    <section class="starter-section" aria-label="快捷示例">
      <div class="starter-grid">
        <button type="button" class="starter-card starter-card-demo" @click="openOfficialDemo">
          <span class="starter-title">{{ defaultReplayCase.title }}</span>
          <span class="meta-text">内置演示 · 4 轮完整回放</span>
        </button>

        <button
          v-for="item in (catalog?.presets || []).slice(1)"
          :key="item.id"
          type="button"
          class="starter-card"
          @click="selectPreset(item.id)"
        >
          <span class="starter-title">{{ item.title }}</span>
          <span class="meta-text">{{ item.config.major }} · 大{{ item.config.grade }}</span>
        </button>
      </div>
    </section>
  </section>
</template>
