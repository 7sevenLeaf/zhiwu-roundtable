import { computed, onUnmounted, ref, watch } from 'vue'
import type { Ref } from 'vue'
import type { Evidence } from '../../domain/interview'
import {
  getCachedLiveEvidence,
  getCachedLiveEvidenceList,
  getLiveOrchestrator,
  getLiveSnapshot,
  latestLiveSnapshot,
  LiveError,
  liveMessage,
  prefetchLiveEvidence,
  rememberLiveSnapshot,
  resumeLive,
  type OrchestratorTrace,
} from '../../services/live'
import { foreground, online } from '../../services/platform'
import { registerLiveProject } from '../../services/projects'

export function useLiveInterview(id: Ref<string | undefined>) {
  const snapshot = computed(() => (id.value && latestLiveSnapshot.value?.id === id.value
    ? latestLiveSnapshot.value
    : undefined))
  const warning = ref('')
  const loading = ref(false)
  const resuming = ref(false)
  const orchestratorTrace = ref<OrchestratorTrace | null>(null)
  const loadingOrchestrator = ref(false)

  const canResume = computed(() =>
    Boolean(snapshot.value?.status === 'failed' && snapshot.value?.failure?.retryable),
  )

  const evidenceList = computed<Evidence[]>(() =>
    id.value ? getCachedLiveEvidenceList(id.value) : [],
  )

  let generation = 0
  let reading = false
  let disposed = false
  let failures = 0
  let timer: number | undefined
  let lastOrchestratorKey = ''

  function clearTimer() {
    window.clearTimeout(timer)
    timer = undefined
  }

  function canRead() {
    return !disposed && id.value && online.value && foreground.value
  }

  async function syncEvidenceForSnapshot(sessionId: string) {
    const snap = snapshot.value
    if (!snap || snap.id !== sessionId || !online.value) return
    const missingIds: string[] = []
    for (const turn of snap.turns) {
      for (const evId of turn.decision.evidenceIds) {
        const cached = getCachedLiveEvidence(sessionId, evId)
        if (!cached || (!cached.label && !cached.excerpt)) {
          missingIds.push(evId)
        }
      }
    }
    if (!missingIds.length) return
    await prefetchLiveEvidence(sessionId, missingIds)
  }

  async function refreshOrchestrator(force = false) {
    const sessionId = id.value
    const snap = snapshot.value
    if (!sessionId || !snap || !canRead()) return
    const key = `${sessionId}:${snap.status}:${snap.version}`
    if (!force && key === lastOrchestratorKey && orchestratorTrace.value) return
    loadingOrchestrator.value = true
    try {
      const trace = await getLiveOrchestrator(sessionId)
      if (disposed || id.value !== sessionId) return
      if (trace) {
        orchestratorTrace.value = trace
        lastOrchestratorKey = key
      }
    } finally {
      if (!disposed) loadingOrchestrator.value = false
    }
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
      void syncEvidenceForSnapshot(sessionId)
      if (data.status === 'completed' || data.status === 'failed') {
        void refreshOrchestrator()
      }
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

  watch(
    () => [id.value, snapshot.value?.turns.length ?? 0] as const,
    ([sessionId]) => {
      if (sessionId && snapshot.value) {
        void syncEvidenceForSnapshot(sessionId)
      }
    },
    { immediate: true },
  )

  watch(
    [id, online, foreground],
    ([sessionId], previous) => {
      if (sessionId !== previous?.[0]) {
        warning.value = ''
        failures = 0
        orchestratorTrace.value = null
        lastOrchestratorKey = ''
      }
      refresh()
    },
    { immediate: true },
  )

  onUnmounted(() => {
    disposed = true
    clearTimer()
  })

  return {
    snapshot,
    warning,
    loading,
    resuming,
    canResume,
    evidenceList,
    orchestratorTrace,
    loadingOrchestrator,
    resume,
    refresh,
    refreshOrchestrator,
  }
}
