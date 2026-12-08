import { computed, onUnmounted, ref, watch } from 'vue'
import type { Ref } from 'vue'
import { foreground, online } from '../../services/platform'
import {
  getLiveSnapshot, latestLiveSnapshot, LiveError, liveMessage, rememberLiveSnapshot, resumeLive,
} from '../../services/live'
import { registerLiveProject } from '../../services/projects'

export function useLiveInterview(id: Ref<string | undefined>) {
  const snapshot = computed(() => id.value && latestLiveSnapshot.value?.id === id.value
    ? latestLiveSnapshot.value : undefined)
  const warning = ref('')
  const loading = ref(false)
  const resuming = ref(false)
  let generation = 0
  let reading = false
  let disposed = false
  let failures = 0
  let timer: number | undefined

  function clearTimer() {
    window.clearTimeout(timer)
    timer = undefined
  }

  function canRead() {
    return !disposed && id.value && online.value && foreground.value
  }

  async function poll() {
    const sessionId = id.value
    if (!sessionId || !canRead() || reading || resuming.value) return
    const ticket = generation
    reading = true
    loading.value = !snapshot.value
    let recover = true
    try {
      const data = await getLiveSnapshot(sessionId)
      if (disposed || ticket !== generation) return
      rememberLiveSnapshot(data)
      registerLiveProject(data)
      failures = 0
      warning.value = ''
    } catch (error) {
      if (disposed || ticket !== generation) return
      warning.value = liveMessage(error)
      recover = !(error instanceof LiveError && [401, 404].includes(error.status))
      if (!recover && latestLiveSnapshot.value?.id === sessionId) latestLiveSnapshot.value = undefined
      failures++
    } finally {
      reading = false
      loading.value = false
      if (canRead() && !resuming.value) {
        if (ticket !== generation) {
          void poll()
        } else if (recover && (failures || !snapshot.value || ['queued', 'running'].includes(snapshot.value.status))) {
          timer = window.setTimeout(poll, Math.min(2000 * 2 ** failures, 15000))
        }
      }
    }
  }

  function refresh() {
    generation++
    clearTimer()
    void poll()
  }

  async function resume() {
    const current = snapshot.value
    if (!current?.failure?.retryable || resuming.value || !canRead()) return
    generation++
    clearTimer()
    resuming.value = true
    const ticket = generation
    try {
      const next = await resumeLive(current.id, current.version)
      if (disposed || ticket !== generation) return
      rememberLiveSnapshot(next)
      registerLiveProject(next)
      warning.value = ''
      failures = 0
    } catch (error) {
      if (!disposed && ticket === generation) warning.value = liveMessage(error)
    } finally {
      resuming.value = false
      refresh()
    }
  }

  watch([id, online, foreground], ([sessionId], previous) => {
    if (sessionId !== previous?.[0]) {
      warning.value = ''
      failures = 0
    }
    refresh()
  }, { immediate: true })

  onUnmounted(() => {
    disposed = true
    clearTimer()
  })
  return { snapshot, warning, loading, resuming, resume, refresh }
}
