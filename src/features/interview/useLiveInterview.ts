import { computed, onUnmounted, ref, watch } from 'vue'
import type { Ref } from 'vue'
import type { Evidence } from '../../domain/interview'
import {
  activeLiveBaseUrl,
  followupLive,
  getCachedLiveEvidence,
  getCachedLiveEvidenceList,
  getLiveOrchestrator,
  getLiveSnapshot,
  latestLiveSnapshot,
  LiveError,
  liveMessage,
  pauseLive,
  prefetchLiveEvidence,
  probeLiveBaseUrl,
  rememberLiveSnapshot,
  resumeLive,
  type OrchestratorTrace,
} from '../../services/live'
import { foreground, online } from '../../services/platform'
import { registerLiveProject } from '../../services/projects'
import { serverModeState } from '../../services/serverMode'

export function useLiveInterview(id: Ref<string | undefined>) {
  const snapshot = computed(() => (id.value && latestLiveSnapshot.value?.id === id.value
    ? latestLiveSnapshot.value
    : undefined))
  const warning = ref('')
  const loading = ref(false)
  const resuming = ref(false)
  const pausing = ref(false)
  const followingUp = ref(false)
  const orchestratorTrace = ref<OrchestratorTrace | null>(null)
  const loadingOrchestrator = ref(false)

  const isPaused = computed(() => Boolean(snapshot.value?.paused && snapshot.value?.status === 'running'))

  const canResume = computed(() =>
    Boolean(isPaused.value || (snapshot.value?.status === 'failed' && snapshot.value?.failure?.retryable)),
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

  function isActionBusy() {
    return resuming.value || pausing.value || followingUp.value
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
    if (!sessionId || !canRead() || reading || isActionBusy()) return
    if (snapshot.value?.paused && snapshot.value?.status === 'running') return
    const ticket = generation
    reading = true
    loading.value = !snapshot.value
    let recover = true
    try {
      if (!activeLiveBaseUrl()) {
        await probeLiveBaseUrl().catch(() => '')
      }
      if (disposed || ticket !== generation) return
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
      if (canRead() && !isActionBusy()) {
        if (ticket !== generation) {
          if (!snapshot.value?.paused) void poll()
        } else if (
          recover &&
          !snapshot.value?.paused &&
          (failures || !snapshot.value || ['queued', 'running'].includes(snapshot.value.status))
        ) {
          timer = window.setTimeout(poll, Math.min(2000 * 2 ** failures, 15000))
        }
      }
    }
  }

  function refresh() {
    generation++
    clearTimer()
    if (snapshot.value?.paused && snapshot.value?.status === 'running') return
    void poll()
  }

  async function pauseSession(reason?: string) {
    const current = snapshot.value
    if (!current || current.status !== 'running' || current.paused || isActionBusy() || !canRead()) return false
    generation++
    clearTimer()
    pausing.value = true
    const ticket = generation
    try {
      const next = await pauseLive(current.id, current.version, reason)
      if (disposed || ticket !== generation) return false
      registerLiveProject(next)
      warning.value = ''
      failures = 0
      return true
    } catch (error) {
      if (!disposed && ticket === generation) warning.value = liveMessage(error)
      return false
    } finally {
      pausing.value = false
    }
  }

  async function sendFollowup(message: string, nextRoleId?: string) {
    const current = snapshot.value
    if (!current || isActionBusy() || !canRead()) return null
    generation++
    clearTimer()
    followingUp.value = true
    const ticket = generation
    try {
      const next = await followupLive(current.id, message, {
        expectedVersion: current.version,
        nextRoleId: nextRoleId || undefined,
      })
      if (disposed || ticket !== generation) return null
      registerLiveProject(next)
      warning.value = ''
      failures = 0
      void syncEvidenceForSnapshot(current.id)
      return next
    } catch (error) {
      if (!disposed && ticket === generation) warning.value = liveMessage(error)
      throw error
    } finally {
      followingUp.value = false
      if (canRead() && snapshot.value && ['queued', 'running'].includes(snapshot.value.status) && !snapshot.value.paused) {
        timer = window.setTimeout(poll, 1600)
      }
    }
  }

  async function resume() {
    const current = snapshot.value
    const allowed = Boolean(current && (current.paused || (current.status === 'failed' && current.failure?.retryable)))
    if (!current || !allowed || isActionBusy() || !canRead()) return
    generation++
    clearTimer()
    resuming.value = true
    const ticket = generation
    try {
      const next = await resumeLive(current.id, current.version)
      if (disposed || ticket !== generation) return
      registerLiveProject(next)
      warning.value = ''
      failures = 0
      void syncEvidenceForSnapshot(current.id)
    } catch (error) {
      if (!disposed && ticket === generation) warning.value = liveMessage(error)
    } finally {
      resuming.value = false
      if (canRead() && snapshot.value && ['queued', 'running'].includes(snapshot.value.status) && !snapshot.value.paused) {
        refresh()
      }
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
    [id, online, foreground, () => serverModeState.mode, () => serverModeState.apiBaseUrl],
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
    pausing,
    followingUp,
    isPaused,
    canResume,
    evidenceList,
    orchestratorTrace,
    loadingOrchestrator,
    pauseSession,
    sendFollowup,
    resume,
    refresh,
    refreshOrchestrator,
  }
}
