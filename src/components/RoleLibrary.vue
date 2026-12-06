<script setup lang="ts">
import { Check, Plus } from 'reicon-vue'
import type { RoleSnapshot } from '../domain/interview'
import { avatarImage } from '../services/avatars'
import AppIcon from './AppIcon.vue'

const props = withDefaults(defineProps<{
  roles: RoleSnapshot[]
  selectedRoleIds: string[]
  removable?: boolean
  showHeading?: boolean
}>(), {
  removable: false,
  showHeading: true,
})

const emit = defineEmits<{
  add: [role: RoleSnapshot]
  remove: [role: RoleSnapshot]
  dragState: [active: boolean]
}>()

function joined(role: RoleSnapshot) {
  return props.selectedRoleIds.includes(role.id)
}

function activate(role: RoleSnapshot) {
  if (joined(role)) {
    if (props.removable) emit('remove', role)
  } else {
    emit('add', role)
  }
}

function dragStart(role: RoleSnapshot, event: DragEvent) {
  if (joined(role) || !event.dataTransfer) {
    event.preventDefault()
    return
  }
  event.dataTransfer.effectAllowed = 'copy'
  event.dataTransfer.setData('application/x-roundtable-role', role.id)
  event.dataTransfer.setData('text/plain', role.id)
  emit('dragState', true)
}
</script>

<template>
  <section class="role-library" aria-label="角色库">
    <div v-if="showHeading" class="role-library-heading">
      <span>角色库</span>
      <small>{{ selectedRoleIds.length }} / 6 已加入</small>
    </div>
    <div class="role-library-track">
      <button
        v-for="role in roles"
        :key="role.id"
        type="button"
        class="role-card"
        :class="{ 'is-joined': joined(role) }"
        :draggable="!joined(role)"
        :aria-pressed="joined(role)"
        :aria-label="joined(role) ? (removable ? `从圆桌移除${role.name}` : `${role.name}已加入圆桌`) : `将${role.name}加入圆桌`"
        @click="activate(role)"
        @dragstart="dragStart(role, $event)"
        @dragend="emit('dragState', false)"
      >
        <img v-if="avatarImage(role)" class="role-card-image" :src="avatarImage(role)" alt="" draggable="false" />
        <span v-else class="role-card-fallback" aria-hidden="true">{{ role.name.slice(0, 1) }}</span>
        <span class="role-card-shade" aria-hidden="true" />
        <span class="role-card-state" aria-hidden="true">
          <AppIcon :icon="joined(role) ? Check : Plus" />
        </span>
        <span class="role-card-copy">
          <strong>{{ role.name }}</strong>
          <small>{{ role.expertise }}</small>
        </span>
      </button>
    </div>
  </section>
</template>
