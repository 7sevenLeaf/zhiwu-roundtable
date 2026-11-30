import { reactive } from 'vue'
import type { Evidence, SessionResult, SessionSnapshot } from '../domain/interview'
import { readExport } from '../domain/validateInterview'
import plan01 from './replay/cases/plan-01.json'

export interface ReplayCase {
  title: string
  source: {
    synthetic: true
    mode: 'replay'
    caseId: string
    caseVersion: string
  }
  snapshots: SessionSnapshot[]
  result: SessionResult
  evidence: Evidence[]
}

export const defaultReplayCase = plan01 as ReplayCase

const frameById = reactive(new Map<string, number>())

export function findReplayCase(sessionId: string) {
  return defaultReplayCase.snapshots[0].id === sessionId ? defaultReplayCase : undefined
}

export function replayFrame(replay: ReplayCase) {
  const id = replay.snapshots[0].id
  if (!frameById.has(id) && replay.snapshots.length > 1) {
    frameById.set(id, 1)
  }
  const frame = frameById.get(id) ?? 0
  return replay.snapshots[frame] ?? replay.snapshots[0]
}

export function advanceReplay(replay: ReplayCase) {
  const id = replay.snapshots[0].id
  const next = (frameById.get(id) ?? 0) + 1
  if (next < replay.snapshots.length) frameById.set(id, next)
}

export function resetReplay(replay: ReplayCase, startAtFirstTurn = true) {
  const id = replay.snapshots[0].id
  if (startAtFirstTurn && replay.snapshots.length > 1) frameById.set(id, 1)
  else frameById.delete(id)
}

export function getReplayExport(replay: ReplayCase) {
  const { schemaVersion, roles, turns, ...session } = replayFrame(replay)
  return readExport({
    schemaVersion,
    exportedAt: new Date().toISOString(),
    source: replay.source,
    session,
    roles,
    turns,
    result: replay.result,
    evidence: replay.evidence,
  }, session.id, 'replay')
}
