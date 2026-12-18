<script setup lang="ts">
import { computed, nextTick, ref, useId } from 'vue'
import { ShieldCheck, X } from 'reicon-vue'
import type { RoleSnapshot } from '../domain/interview'
import { avatarImage } from '../services/avatars'
import { getRoleTheme } from '../services/roleTheme'
import AppIcon from './AppIcon.vue'

const emit = defineEmits<{
  save: [role: RoleSnapshot]
}>()

const headingId = useId()
const dialog = ref<HTMLDialogElement>()
const nameInput = ref<HTMLInputElement>()
const selected = ref<RoleSnapshot>()
const name = ref('')
const expertise = ref('')
const knowledgeBoundary = ref('')
const error = ref('')

const theme = computed(() =>
  selected.value
    ? getRoleTheme(selected.value.id, selected.value.name, selected.value.expertise)
    : null,
)

async function open(role: RoleSnapshot) {
  selected.value = role
  name.value = role.name
  expertise.value = role.expertise
  knowledgeBoundary.value = role.knowledgeBoundary ?? ''
  error.value = ''
  await nextTick()
  if (dialog.value && !dialog.value.open) dialog.value.showModal()
  nameInput.value?.focus()
  nameInput.value?.select()
}

function close() {
  dialog.value?.close()
}

function save() {
  if (!selected.value) return
  const cleanName = name.value.trim()
  const cleanExpertise = expertise.value.trim()
  if (!cleanName || !cleanExpertise) {
    error.value = '人物称呼和专长标注都不能为空。'
    return
  }
  emit('save', {
    ...selected.value,
    name: cleanName,
    expertise: cleanExpertise,
    knowledgeBoundary: knowledgeBoundary.value.trim() || selected.value.knowledgeBoundary,
  })
  close()
}

defineExpose({ open })
</script>

<template>
  <Teleport to="body">
    <dialog ref="dialog" class="participant-dialog" :aria-labelledby="headingId" @click.self="close">
    <form v-if="selected" class="participant-form" @submit.prevent="save">
      <div class="top-nav participant-head-row">
        <div class="participant-identity-row">
          <img
            v-if="avatarImage(selected)"
            :src="avatarImage(selected)"
            :alt="selected.name"
            class="avatar-img avatar-sm"
            :style="theme ? { boxShadow: `0 0 0 2px ${theme.accent}` } : undefined"
          />
          <div>
            <div class="participant-title-line">
              <h2 :id="headingId">自定义圆桌角色</h2>
              <span
                v-if="theme"
                class="participant-stance-badge"
                :style="{ color: theme.accent, borderColor: theme.border }"
              >
                {{ theme.stanceTag }}
              </span>
            </div>
            <p class="meta-text">{{ selected.type === 'student' ? '学生当事方' : '圆桌导师' }}</p>
          </div>
        </div>
        <button type="button" class="btn-inline" aria-label="关闭角色编辑" @click="close">
          <AppIcon :icon="X" />
        </button>
      </div>

      <p class="participant-effect-hint">
        <AppIcon :icon="ShieldCheck" />
        <span>自定义称呼、专长与边界将在本场圆桌展示中生效；本地演示会同步带入讨论内容，在线服务用于本场展示标注。</span>
      </p>

      <label class="form-field">
        <span class="field-label">人物称呼</span>
        <input
          ref="nameInput"
          v-model="name"
          class="input-control"
          maxlength="24"
          autocomplete="off"
          placeholder="例如：周教授 · 科研训练"
          required
        />
      </label>

      <label class="form-field">
        <span class="field-label">专长方向</span>
        <input
          v-model="expertise"
          class="input-control"
          maxlength="40"
          autocomplete="off"
          placeholder="例如：论文复现与课题组入门"
          required
        />
      </label>

      <label class="form-field">
        <span class="field-label">关注侧重与边界（选填）</span>
        <textarea
          v-model="knowledgeBoundary"
          class="input-control participant-boundary-input"
          rows="2"
          maxlength="120"
          placeholder="例如：只结合真实时间与课程基础判断，不承诺保研或发论文结果"
        />
      </label>

      <p v-if="error" class="field-error" role="alert">{{ error }}</p>
      <div class="participant-form-actions">
        <button type="button" class="btn btn-secondary" @click="close">取消</button>
        <button type="submit" class="btn btn-primary">保存并在本场生效</button>
      </div>
    </form>
    </dialog>
  </Teleport>
</template>
