export interface InterviewConfig {
  major: string
  grade: number
  goal: string
  weeklyHours: number
  maxTurns: number
  courses?: string[]
  background?: string
  constraints?: string[]
}

export interface RoleSnapshot {
  id: string
  type: 'student' | 'teacher'
  name: string
  expertise: string
  knowledgeBoundary: string
}

export interface Progress {
  currentTopic: string | null
  coveredTopics: string[]
  openQuestions: string[]
  remainingTurns: number
}

export interface StateChange {
  roleId: string
  field: string
  before: string
  after: string
  basisTurnId: string
  evidenceIds: string[]
}

export interface Turn {
  id: string
  seq: number
  roleId: string
  topic: string
  text: string
  decision: {
    action: 'open' | 'ask' | 'supplement' | 'switch_topic'
    reason: string
    evidenceIds: string[]
  }
  progressAfter: Progress
  stateChanges: StateChange[]
}

export interface SessionSnapshot {
  schemaVersion: string
  id: string
  mode: 'live' | 'replay'
  status: 'queued' | 'running' | 'completed' | 'failed'
  version: number
  stage: 'turn' | 'finalize' | 'done'
  config: InterviewConfig
  roles: RoleSnapshot[]
  progress: Progress
  turns: Turn[]
  endReason: 'turn_limit' | 'topics_resolved' | null
  failure: { code: string; message: string; stage: 'turn' | 'finalize'; retryable: boolean } | null
}

export interface Evidence {
  id: string
  status: 'available' | 'pending' | 'restricted'
  label?: string
  locator?: string
  excerpt?: string
  sourceUrl?: string
}

export interface Recommendation {
  id: string
  roleId: string
  turnId: string
  text: string
  conditions: string[]
  kind: 'fact' | 'role_opinion' | 'model_inference'
  evidenceIds: string[]
  pendingChecks: string[]
}

export interface SessionResult {
  sessionId: string
  recommendations: Recommendation[]
  openQuestions: string[]
  evidenceIndex: Evidence[]
}
