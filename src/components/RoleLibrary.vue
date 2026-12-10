<script setup lang="ts">
import { onUnmounted, ref } from 'vue'
import { Check, Plus } from 'reicon-vue'
import type { RoleSnapshot } from '../domain/interview'
import { avatarImage } from '../services/avatars'
import AppIcon from './AppIcon.vue'

const props = withDefaults(defineProps<{
  roles: RoleSnapshot[]
  selectedRoleIds: string[]
  removable?: boolean
}>(), {
  removable: false,
})

const emit = defineEmits<{
  add: [role: RoleSnapshot]
  remove: [role: RoleSnapshot]
  dragState: [active: boolean]
}>()

const touchDraggingRole = ref<RoleSnapshot | null>(null)
const ghostPos = ref({ x: 0, y: 0 })
let activePointerId: number | null = null
let startPoint = { x: 0, y: 0 }
let suppressClick = false

function joined(role: RoleSnapshot) {
  return props.selectedRoleIds.includes(role.id)
}

function shortName(name: string) {
  return name.split('·')[0]?.trim() || name
}

function activate(role: RoleSnapshot) {
  if (suppressClick) {
    suppressClick = false
    return
  }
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

function isOverDropzone(x: number, y: number) {
  const zone = document.querySelector<HTMLElement>('[data-roundtable-dropzone]')
  if (!zone) return false
  const rect = zone.getBoundingClientRect()
  return x >= rect.left && x <= rect.right && y >= rect.top && y <= rect.bottom
}

function onPointerDown(role: RoleSnapshot, event: PointerEvent) {
  if (event.pointerType === 'mouse' || joined(role)) return
  activePointerId = event.pointerId
  startPoint = { x: event.clientX, y: event.clientY }
  window.addEventListener('pointermove', onWindowPointerMove, { passive: false })
  window.addEventListener('pointerup', onWindowPointerUp)
  window.addEventListener('pointercancel', cleanupTouchDrag)

  function onWindowPointerMove(moveEvent: PointerEvent) {
    if (moveEvent.pointerId !== activePointerId) return
    const dx = moveEvent.clientX - startPoint.x
    const dy = moveEvent.clientY - startPoint.y
    if (!touchDraggingRole.value) {
      if (Math.abs(dx) > 12 && Math.abs(dx) > Math.abs(dy)) {
        cleanupTouchDrag()
        return
      }
      if (dy > 14 && Math.abs(dy) > Math.abs(dx)) {
        touchDraggingRole.value = role
        suppressClick = true
      } else {
        return
      }
    }
    moveEvent.preventDefault()
    ghostPos.value = { x: moveEvent.clientX, y: moveEvent.clientY }
    emit('dragState', isOverDropzone(moveEvent.clientX, moveEvent.clientY))
  }

  function onWindowPointerUp(upEvent: PointerEvent) {
    if (upEvent.pointerId !== activePointerId) return
    if (touchDraggingRole.value && isOverDropzone(upEvent.clientX, upEvent.clientY)) {
      emit('add', touchDraggingRole.value)
    }
    cleanupTouchDrag()
  }

  function cleanupTouchDrag() {
    activePointerId = null
    touchDraggingRole.value = null
    emit('dragState', false)
    window.removeEventListener('pointermove', onWindowPointerMove)
    window.removeEventListener('pointerup', onWindowPointerUp)
    window.removeEventListener('pointercancel', cleanupTouchDrag)
  }
}

onUnmounted(() => {
  touchDraggingRole.value = null
  emit('dragState', false)
})
</script>

<template>
  <section class="role-library" aria-label="角色卡片栏">
    <div class="role-library-track">
      <button
        v-for="role in roles"
        :key="role.id"
        type="button"
        class="role-card"
        :class="{ 'is-joined': joined(role) }"
        :draggable="!joined(role)"
        :aria-pressed="joined(role)"
        :aria-label="joined(role) ? (removable ? `移除${role.name}` : `${role.name}已入座`) : `邀请${role.name}入座`"
        @click="activate(role)"
        @pointerdown="onPointerDown(role, $event)"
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
          <strong>{{ shortName(role.name) }}</strong>
          <small>{{ role.expertise }}</small>
        </span>
      </button>
    </div>

    <Teleport to="body">
      <div
        v-if="touchDraggingRole"
        class="role-drag-ghost"
        :style="{ left: `${ghostPos.x}px`, top: `${ghostPos.y}px` }"
        aria-hidden="true"
      >
        <img v-if="avatarImage(touchDraggingRole)" :src="avatarImage(touchDraggingRole)" alt="" />
        <span>{{ shortName(touchDraggingRole.name) }}</span>
      </div>
    </Teleport>
  </section>
</template>
