<script setup lang="ts">
import { nextTick, ref, useId } from 'vue'
import { X } from 'reicon-vue'
import type { RoleSnapshot } from '../domain/interview'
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
const error = ref('')

async function open(role: RoleSnapshot) {
  selected.value = role
  name.value = role.name
  expertise.value = role.expertise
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
  if (!name.value.trim() || !expertise.value.trim()) {
    error.value = '姓名和角色标注都不能为空。'
    return
  }
  emit('save', { ...selected.value, name: name.value.trim(), expertise: expertise.value.trim() })
  close()
}

defineExpose({ open })
</script>

<template>
  <dialog ref="dialog" class="participant-dialog" :aria-labelledby="headingId" @click.self="close">
    <form v-if="selected" class="participant-form" @submit.prevent="save">
      <div class="top-nav">
        <div>
          <h2 :id="headingId">编辑圆桌人物</h2>
          <p class="meta-text">{{ selected.type === 'student' ? '学生角色' : '教师角色' }}</p>
        </div>
        <button type="button" class="btn-inline" aria-label="关闭人物编辑" @click="close">
          <AppIcon :icon="X" />
        </button>
      </div>

      <label class="form-field">
        <span class="field-label">人物姓名</span>
        <input ref="nameInput" v-model="name" class="input-control" maxlength="24" autocomplete="off" required />
      </label>
      <label class="form-field">
        <span class="field-label">角色标注</span>
        <input v-model="expertise" class="input-control" maxlength="40" autocomplete="off" required />
      </label>

      <p class="meta-text">修改会同步到当前访谈的圆桌标注与对话显示。</p>
      <p v-if="error" class="field-error" role="alert">{{ error }}</p>
      <div class="participant-form-actions">
        <button type="button" class="btn btn-secondary" @click="close">取消</button>
        <button type="submit" class="btn btn-primary">保存修改</button>
      </div>
    </form>
  </dialog>
</template>
