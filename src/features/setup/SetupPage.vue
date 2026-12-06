<script setup lang="ts">
import { computed, nextTick, onBeforeUnmount, onMounted, reactive, ref, watch } from 'vue'
import { useRoute, useRouter } from 'vue-router'
import { AngleDown, AngleUp, ArrowRight, ArrowUp, Refresh, Sliders } from 'reicon-vue'
import AppIcon from '../../components/AppIcon.vue'
import RoleLibrary from '../../components/RoleLibrary.vue'
import SelectMenu from '../../components/SelectMenu.vue'
import { catalogErrors, createSchema } from '../../domain/catalog'
import type { Catalog, CreateSession } from '../../domain/catalog'
import type { InterviewConfig, RoleSnapshot } from '../../domain/interview'
import { avatarImage } from '../../services/avatars'
import { resetHeaderState } from '../../services/headerState'
import { createLive, getCatalog, getRecentLive, latestLiveSnapshot, liveBaseUrl, LiveError, liveMessage } from '../../services/live'
import { foreground, online } from '../../services/platform'
import { createLocalProject, defaultLocalCatalog, registerLiveProject } from '../../services/projects'
import { defaultReplayCase, resetReplay } from '../../services/replay'

const route = useRoute()
const router = useRouter()
const setupPage = ref<HTMLElement>()
let glowFrame = 0
let glowTargetX = 0
let glowTargetY = 0
let glowCurrentX = 0
let glowCurrentY = 0

function animateGlow() {
  glowCurrentX += (glowTargetX - glowCurrentX) * 0.055
  glowCurrentY += (glowTargetY - glowCurrentY) * 0.055
  setupPage.value?.style.setProperty('--glow-x', `${glowCurrentX.toFixed(2)}px`)
  setupPage.value?.style.setProperty('--glow-y', `${glowCurrentY.toFixed(2)}px`)

  if (Math.abs(glowTargetX - glowCurrentX) > 0.1 || Math.abs(glowTargetY - glowCurrentY) > 0.1) {
    glowFrame = requestAnimationFrame(animateGlow)
  } else {
    glowFrame = 0
  }
}

function followGlow(event: PointerEvent) {
  if (event.pointerType === 'touch' || !window.matchMedia('(pointer: fine)').matches ||
    window.matchMedia('(prefers-reduced-motion: reduce)').matches || !setupPage.value) return
  const bounds = setupPage.value.getBoundingClientRect()
  glowTargetX = event.clientX - bounds.left - bounds.width / 2
  glowTargetY = event.clientY - bounds.top - Math.min(bounds.height * 0.3, 280)
  if (!glowFrame) glowFrame = requestAnimationFrame(animateGlow)
}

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
const selection = ref<string[]>(defaultLocalCatalog.roles.slice(0, 3).map((role) => role.id))

const numberFields = [
  { key: 'grade', label: '年级', placeholder: '选择年级' },
  { key: 'weeklyHours', label: '每周可用时间', placeholder: '选择每周小时数' },
  { key: 'maxTurns', label: '话轮上限', placeholder: '选择话轮上限' },
] as const

const rerun = computed(() => typeof route.query.repeat === 'string' &&
  latestLiveSnapshot.value?.id === route.query.repeat ? latestLiveSnapshot.value : undefined)
const hasRecent = computed(() => Boolean(recent.value?.pending || recent.value?.sessionId))
const replayId = defaultReplayCase.snapshots[0].id

const selectedTeacherNames = computed(() => {
  const roles = catalog.value?.roles ?? []
  return selection.value.map((id) => roles.find((role) => role.id === id))
    .filter((role) => role?.type === 'teacher').map((role) => role?.name).filter(Boolean).join(' · ')
})

function fieldOptions(fieldKey: 'grade' | 'weeklyHours' | 'maxTurns') {
  const rule = catalog.value?.fields[fieldKey]
  const min = Math.max(1, Math.ceil(rule?.min ?? 1))
  const max = Math.min(fieldKey === 'weeklyHours' ? 80 : 12, Math.floor(rule?.max ?? (fieldKey === 'grade' ? 5 : 8)))
  return Array.from({ length: Math.max(0, max - min + 1) }, (_, index) => {
    const value = min + index
    const label = fieldKey === 'grade' ? `大${value}年级` : fieldKey === 'weeklyHours' ? `${value} 小时 / 周` : `${value} 轮`
    return { value, label }
  })
}

function addRole(role: RoleSnapshot) {
  if (selection.value.includes(role.id) || selection.value.length >= 6) return
  selection.value = [...selection.value, role.id]
  clearField('roles')
}

function removeRole(role: RoleSnapshot) {
  const remaining = selection.value.filter((id) => id !== role.id)
  const remainingRoles = remaining.map((id) => catalog.value?.roles.find((item) => item.id === id))
  if (remainingRoles.length < 2 ||
    (role.type === 'student' && !remainingRoles.some((item) => item?.type === 'student')) ||
    (role.type === 'teacher' && !remainingRoles.some((item) => item?.type === 'teacher'))) return
  selection.value = remaining
  clearField('roles')
}

function addDraggedRole(event: DragEvent) {
  event.preventDefault()
  const id = event.dataTransfer?.getData('application/x-roundtable-role')
  const role = catalog.value?.roles.find((item) => item.id === id)
  if (role) addRole(role)
}

function presetRoles(roleIds: string[]) {
  return roleIds.map((id) => catalog.value?.roles.find((role) => role.id === id))
    .filter((role): role is RoleSnapshot => Boolean(role))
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
  selection.value = roles?.length ? [...roles] : available.slice(0, 3).map((role) => role.id)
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
    return [key.startsWith('roleIds') ? 'roles' : key, message]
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
  const roleIds = [...selection.value]
  errors.value = catalogErrors(catalog.value, input, roleIds)
  const validated = createSchema.safeParse({ caseId: preset.value || undefined, config: input, roleIds })
  if (!validated.success) {
    for (const issue of validated.error.issues) {
      const field = issue.path[0] === 'config' ? issue.path[1] : issue.path[0] === 'roleIds' ? 'roles' : undefined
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
onBeforeUnmount(() => {
  if (glowFrame) cancelAnimationFrame(glowFrame)
})
watch([foreground, online], ([active, connected]) => {
  if (active && connected && isLiveConfigured) void initialize()
})
</script>

<template>
  <section ref="setupPage" class="setup-page" aria-labelledby="setup-title" @pointermove="followGlow">
    <div class="setup-glow" aria-hidden="true" />
    <div class="setup-stage">
      <div class="setup-heading-group">
        <h1 id="setup-title" class="setup-heading">你想让圆桌讨论什么问题？</h1>
        <p>描述你的真实困惑，再邀请合适的角色一起梳理。</p>
      </div>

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
      <Transition name="params-reveal">
        <div v-if="showParams" class="params-panel">
          <fieldset class="form-group setup-panel" :disabled="creating">
            <legend>个人背景</legend>
            <div class="background-grid">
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
                <SelectMenu
                  :id="'config-' + field.key"
                  v-model="fields[field.key]"
                  :options="fieldOptions(field.key)"
                  :placeholder="field.placeholder"
                  :disabled="creating"
                  :invalid="Boolean(errors[field.key])"
                  :described-by="errors[field.key] ? 'error-' + field.key : undefined"
                  @change="clearField(field.key)"
                />
                <p v-if="errors[field.key]" :id="'error-' + field.key" class="field-error">{{ errors[field.key] }}</p>
              </div>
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

          <fieldset class="form-group setup-panel" :disabled="creating">
            <legend>参会角色</legend>
            <p class="meta-text setup-panel-note">点击卡片添加；再次点击已加入的角色可移除。</p>
            <div id="config-roles" class="setup-role-library" tabindex="-1" @dragover.prevent @drop="addDraggedRole">
              <RoleLibrary
                :roles="catalog.roles"
                :selected-role-ids="selection"
                :show-heading="false"
                removable
                @add="addRole"
                @remove="removeRole"
              />
            </div>
            <p v-if="errors.roles" id="error-roles" class="field-error">{{ errors.roles }}</p>
          </fieldset>
        </div>
      </Transition>
    </form>

    <!-- 快捷示例与内置离线演示入口 -->
    <section class="starter-section" aria-label="快捷示例">
      <div class="starter-section-heading">
        <span class="field-label">从一个示例开始</span>
        <span class="meta-text">也可以直接输入自己的问题</span>
      </div>
      <div class="starter-grid">
        <button type="button" class="starter-card starter-card-demo" @click="openOfficialDemo">
          <span class="starter-card-top">
            <span class="starter-avatars" aria-hidden="true">
              <img v-for="role in defaultReplayCase.snapshots[0].roles" :key="role.id" :src="avatarImage(role)" alt="" />
            </span>
            <AppIcon :icon="ArrowRight" />
          </span>
          <span class="starter-title">{{ defaultReplayCase.title }}</span>
          <span class="meta-text">完整演示 · 4 轮回放</span>
        </button>

        <button
          v-for="item in (catalog?.presets || []).slice(1)"
          :key="item.id"
          type="button"
          class="starter-card"
          :class="{ 'is-selected': preset === item.id }"
          @click="selectPreset(item.id)"
        >
          <span class="starter-card-top">
            <span class="starter-avatars" aria-hidden="true">
              <img v-for="role in presetRoles(item.roleIds)" :key="role.id" :src="avatarImage(role)" alt="" />
            </span>
            <AppIcon :icon="ArrowRight" />
          </span>
          <span class="starter-title">{{ item.title }}</span>
          <span class="meta-text">{{ item.config.major }} · 大{{ item.config.grade }}</span>
        </button>
      </div>
    </section>
    </div>
  </section>
</template>
