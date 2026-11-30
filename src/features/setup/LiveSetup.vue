<script setup lang="ts">
import { computed, nextTick, onMounted, reactive, ref, watch } from 'vue'
import { useRoute, useRouter } from 'vue-router'
import { catalogErrors, createSchema } from '../../domain/catalog'
import type { Catalog, CreateSession } from '../../domain/catalog'
import type { InterviewConfig } from '../../domain/interview'
import { createLive, getCatalog, getRecentLive, latestLiveSnapshot, liveBaseUrl, LiveError, liveMessage } from '../../services/live'
import { foreground, online } from '../../services/platform'

const route = useRoute()
const router = useRouter()
const catalog = ref<Catalog>()
const recent = ref<Awaited<ReturnType<typeof getRecentLive>>>()
const loadingCatalog = ref(false)
const creating = ref(false)
const catalogMessage = ref('')
const formMessage = ref('')
const errors = ref<Record<string, string>>({})
const preset = ref('')
const fields = reactive({
  major: '', grade: '' as number | '', goal: '', weeklyHours: '' as number | '',
  maxTurns: '' as number | '', courses: '', background: '', constraints: '',
})
const selection = reactive({ student: '', firstTeacher: '', secondTeacher: '' })
const roleFields = [
  { key: 'student', label: '学生', type: 'student' },
  { key: 'firstTeacher', label: '第一位教师', type: 'teacher' },
  { key: 'secondTeacher', label: '第二位教师', type: 'teacher' },
] as const
const textFields = [
  { key: 'major', label: '专业' },
  { key: 'goal', label: '规划目标' },
] as const
const numberFields = [
  { key: 'grade', label: '年级', step: 1 },
  { key: 'weeklyHours', label: '每周可用时间（小时）', step: 'any' },
  { key: 'maxTurns', label: '话轮上限', step: 1 },
] as const

const rerun = computed(() => typeof route.query.repeat === 'string' &&
  latestLiveSnapshot.value?.id === route.query.repeat ? latestLiveSnapshot.value : undefined)
const hasRecent = computed(() => Boolean(recent.value?.pending || recent.value?.sessionId))

function apply(config?: InterviewConfig, roles?: string[]) {
  Object.assign(fields, {
    major: config?.major ?? '', grade: config?.grade ?? '', goal: config?.goal ?? '',
    weeklyHours: config?.weeklyHours ?? '', maxTurns: config?.maxTurns ?? '',
    courses: config?.courses?.join('\n') ?? '', background: config?.background ?? '',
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

function selectPreset() {
  const match = catalog.value?.presets.find((item) => item.id === preset.value)
  apply(match?.config, match?.roleIds)
}

async function loadDirectory() {
  if (!liveBaseUrl || loadingCatalog.value || !online.value) return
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
    } else {
      preset.value = data.presets[0]?.id ?? ''
      selectPreset()
    }
  } catch (error) {
    catalogMessage.value = liveMessage(error)
  } finally {
    loadingCatalog.value = false
  }
}

async function readRecent() {
  try { recent.value = await getRecentLive() }
  catch (error) { formMessage.value = liveMessage(error) }
}

async function initialize() {
  await readRecent()
  if (!catalog.value) await loadDirectory()
}

function lines(value: string) {
  const items = value.split(/\r?\n/).map((item) => item.trim()).filter(Boolean)
  return items.length ? items : undefined
}

function clearField(key: string) {
  if (errors.value[key]) delete errors.value[key]
}

async function focusError() {
  await nextTick()
  const first = Object.keys(errors.value)[0]
  if (!first) return
  const field = document.getElementById('config-' + first)
  const disclosure = field?.closest('details')
  if (disclosure) disclosure.open = true
  field?.focus({ preventScroll: true })
  field?.scrollIntoView({ block: 'nearest' })
}

function normalizedErrors(input: Record<string, string>) {
  return Object.fromEntries(Object.entries(input).map(([field, message]) => {
    const key = field.replace(/^config\./, '')
    const slot = /^roleIds[.\[]([0-2])/.exec(key)?.[1]
    return [slot !== undefined ? roleFields[Number(slot)].key : key, message]
  }))
}

async function submit() {
  if (!catalog.value || creating.value || !online.value) return
  formMessage.value = ''
  const input: InterviewConfig = {
    major: fields.major.trim(),
    grade: fields.grade === '' ? NaN : Number(fields.grade),
    goal: fields.goal.trim(),
    weeklyHours: fields.weeklyHours === '' ? NaN : Number(fields.weeklyHours),
    maxTurns: fields.maxTurns === '' ? NaN : Number(fields.maxTurns),
    courses: lines(fields.courses), background: fields.background.trim() || undefined,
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
  await start(validated.data, Boolean(rerun.value && !recent.value?.pending))
}

async function start(request: CreateSession, forceNew = false) {
  if (creating.value) return
  creating.value = true
  formMessage.value = ''
  try {
    const snapshot = await createLive(request, forceNew)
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
    await start(recent.value.pending.request)
  } else if (recent.value?.sessionId) {
    await router.push({ name: 'interview', params: { mode: 'live', id: recent.value.sessionId } })
  }
}

onMounted(initialize)
watch([foreground, online], ([active, connected]) => {
  if (active && connected) void initialize()
})
</script>

<template>
  <section class="panel" aria-labelledby="live-title">
    <h2 id="live-title">实时访谈</h2>
    <p v-if="!liveBaseUrl">实时服务地址尚未配置。当前可以观看离线演示。</p>
    <template v-else>
      <div v-if="hasRecent && !rerun" class="recent-session">
        <button type="button" class="action action-secondary" :disabled="!online || creating" @click="continueRecent">
          {{ recent?.pending ? '重试上次提交' : '继续最近访谈' }}
        </button>
      </div>

      <p v-if="!online" role="status">网络未连接，联网后可开始或继续实时访谈。</p>
      <p v-if="loadingCatalog" role="status">正在载入场景与角色。</p>
      <div v-if="catalogMessage" class="notice">
        <p role="alert">{{ catalogMessage }}</p>
        <button type="button" class="action action-secondary" :disabled="!online" @click="loadDirectory">重试加载</button>
      </div>

      <form v-if="catalog" class="setup-form" novalidate @submit.prevent="submit">
        <p v-if="rerun">使用原配置创建一场新的访谈。</p>
        <fieldset :disabled="creating">
          <legend>场景配置</legend>
          <label for="case-preset">场景预设</label>
          <select id="case-preset" v-model="preset" @change="selectPreset">
            <option value="">手动配置</option>
            <option v-for="item in catalog.presets" :key="item.id" :value="item.id">{{ item.title }}</option>
          </select>

          <div v-for="field in textFields" :key="field.key" class="form-field">
            <label :for="'config-' + field.key">{{ field.label }}</label>
            <textarea
              v-if="field.key === 'goal'" id="config-goal" v-model="fields.goal" rows="3"
              :required="catalog.fields.goal.required" :aria-invalid="Boolean(errors.goal)"
              :aria-describedby="errors.goal ? 'error-goal' : undefined" @input="clearField('goal')"
            />
            <input
              v-else id="config-major" v-model="fields.major" type="text"
              :required="catalog.fields.major.required" :aria-invalid="Boolean(errors.major)"
              :aria-describedby="errors.major ? 'error-major' : undefined" @input="clearField('major')"
            />
            <p v-if="errors[field.key]" :id="'error-' + field.key" class="field-error">{{ errors[field.key] }}</p>
          </div>

          <div v-for="field in numberFields" :key="field.key" class="form-field">
            <label :for="'config-' + field.key">{{ field.label }}</label>
            <input
              :id="'config-' + field.key" v-model.number="fields[field.key]" type="number"
              :step="field.step" :min="catalog.fields[field.key].min" :max="catalog.fields[field.key].max"
              :required="catalog.fields[field.key].required" :aria-invalid="Boolean(errors[field.key])"
              :aria-describedby="errors[field.key] ? 'error-' + field.key : undefined" @input="clearField(field.key)"
            />
            <p v-if="errors[field.key]" :id="'error-' + field.key" class="field-error">{{ errors[field.key] }}</p>
          </div>

          <details class="form-field">
            <summary>补充学习背景</summary>
            <div
              v-for="item in [{ key: 'courses', label: '已修课程（每行一项）' }, { key: 'background', label: '已有基础' }, { key: 'constraints', label: '其他限制（每行一项）' }] as const"
              :key="item.key" class="form-field"
            >
              <label :for="'config-' + item.key">{{ item.label }}</label>
              <textarea
                :id="'config-' + item.key" v-model="fields[item.key]" rows="2"
                :aria-invalid="Boolean(errors[item.key])" :aria-describedby="errors[item.key] ? 'error-' + item.key : undefined"
                @input="clearField(item.key)"
              />
              <p v-if="errors[item.key]" :id="'error-' + item.key" class="field-error">{{ errors[item.key] }}</p>
            </div>
          </details>
        </fieldset>

        <fieldset :disabled="creating">
          <legend>访谈角色</legend>
          <div v-for="field in roleFields" :key="field.key" class="form-field">
            <label :for="'config-' + field.key">{{ field.label }}</label>
            <select
              :id="'config-' + field.key" v-model="selection[field.key]" required
              :aria-invalid="Boolean(errors[field.key])"
              :aria-describedby="errors[field.key] ? 'error-' + field.key : undefined" @change="clearField(field.key)"
            >
              <option value="">请选择</option>
              <option v-for="role in catalog.roles.filter((role) => role.type === field.type)" :key="role.id" :value="role.id">
                {{ role.name }}
              </option>
            </select>
            <div v-for="role in catalog.roles.filter((role) => role.id === selection[field.key])" :key="role.id" class="role-preview">
              <p>{{ role.expertise }}</p>
              <p>知识范围 {{ role.knowledgeBoundary }}</p>
            </div>
            <p v-if="errors[field.key]" :id="'error-' + field.key" class="field-error">{{ errors[field.key] }}</p>
          </div>
        </fieldset>
        <button type="submit" class="action action-primary" :disabled="!online || creating">
          {{ creating ? '正在创建访谈' : '开始实时访谈' }}
        </button>
      </form>
      <p v-if="formMessage" class="field-error" role="alert">{{ formMessage }}</p>
    </template>
  </section>
</template>
