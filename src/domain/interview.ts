import { z } from 'zod'

const id = z.string().min(1)
const text = z.string()
const texts = z.array(text)
const ids = z.array(id)
const version = z.int().positive()
const mode = z.enum(['live', 'replay'])
const evidenceStatus = z.enum(['available', 'pending', 'restricted'])

export const configSchema = z.object({
  major: text.trim().min(1), grade: version, goal: text.trim().min(1),
  weeklyHours: z.number().positive(), maxTurns: version,
  courses: texts.optional(), background: text.optional(), constraints: texts.optional(),
})

export const roleSchema = z.object({
  id, type: z.enum(['student', 'teacher']), name: text, expertise: text, knowledgeBoundary: text,
})

const progressSchema = z.object({
  currentTopic: text.nullable(),
  coveredTopics: texts,
  openQuestions: texts,
  remainingTurns: z.int().nonnegative(),
  currentRound: z.int().nonnegative().optional(),
  completedRounds: z.int().nonnegative().optional(),
})

const turnSchema = z.object({
  headline: text.optional(),
  highlights: texts.optional(),
  id,
  seq: version,
  roleId: id,
  round: z.int().positive().optional(),
  isSupplement: z.boolean().optional(),
  topic: text,
  text,
  decision: z.object({
    action: z.enum(['open', 'ask', 'supplement', 'switch_topic']), reason: text, evidenceIds: ids,
  }),
  progressAfter: progressSchema,
  stateChanges: z.array(z.object({
    roleId: id, field: text, before: z.json(), after: z.json(), basisTurnId: id, evidenceIds: ids,
    confidence: z.number().min(0).max(1).optional(),
  })),
})

export const sessionSchema = z.object({
  schemaVersion: z.literal('1.0'), id, mode,
  status: z.enum(['queued', 'running', 'completed', 'failed']), version,
  stage: z.enum(['turn', 'finalize', 'done']), config: configSchema, roles: z.array(roleSchema),
  progress: progressSchema, turns: z.array(turnSchema),
  endReason: z.enum(['turn_limit', 'topics_resolved']).nullable(),
  failure: z.object({
    code: text, message: text, stage: z.enum(['turn', 'finalize']), retryable: z.boolean(),
  }).nullable(),
})

export const evidenceSchema = z.object({
  id, status: evidenceStatus, exportStatus: evidenceStatus.optional(),
  label: text.optional(), locator: text.optional(), excerpt: text.optional(),
  sourceUrl: z.url({ protocol: /^https$/ }).optional(),
})

const recommendationSchema = z.object({
  headline: text.optional(), highlights: texts.optional(),
  id, roleId: id, turnId: id, text, conditions: texts, kind: z.enum(['fact', 'role_opinion', 'model_inference']),
  evidenceIds: ids, pendingChecks: texts,
})

export const resultSchema = z.object({
  sessionId: id, recommendations: z.array(recommendationSchema), openQuestions: texts,
  evidenceIndex: z.array(evidenceSchema),
})

export const exportSchema = z.object({
  schemaVersion: z.literal('1.0'), exportedAt: z.iso.datetime({ offset: true }),
  source: z.object({ synthetic: z.literal(true), mode, caseId: id.optional(), caseVersion: id.optional() }),
  session: sessionSchema.omit({ schemaVersion: true, roles: true, turns: true }),
  roles: z.array(roleSchema), turns: z.array(turnSchema), result: resultSchema, evidence: z.array(evidenceSchema),
})

export type InterviewConfig = z.infer<typeof configSchema>
export type RoleSnapshot = z.infer<typeof roleSchema>
export type Progress = z.infer<typeof progressSchema>
export type Turn = z.infer<typeof turnSchema>
export type SessionSnapshot = z.infer<typeof sessionSchema>
export type Evidence = z.infer<typeof evidenceSchema>
export type Recommendation = z.infer<typeof recommendationSchema>
export type SessionResult = z.infer<typeof resultSchema>
export type InterviewExport = z.infer<typeof exportSchema>
