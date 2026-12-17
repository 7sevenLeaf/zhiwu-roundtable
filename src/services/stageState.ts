import { reactive } from 'vue'
import type { RoleSnapshot, Turn } from '../domain/interview'
import { defaultLocalCatalog } from './projects'

export type StageCameraMode =
  | 'student-third-person'
  | 'setup-invite'
  | 'overview'
  | 'meeting-focus'
  | 'role-inspect'

export type CharacterAction =
  | 'idle'
  | 'listening'
  | 'speaking'
  | 'thinking'
  | 'nodding'
  | 'raising_hand'
  | 'writing'
  | 'greeting'
  | 'celebrating'

export type CharacterEmotion = 'neutral' | 'curious' | 'inspired' | 'warm' | 'focused'

export interface StageSpeechBubble {
  student: boolean
  highlights?: string[]
  roleId: string
  roleName: string
  expertise?: string
  text: string
  seq: number
  round?: number
  isSupplement?: boolean
  turnId: string
  action?: Turn['decision']['action']
  topic?: string
  evidenceCount?: number
  evidenceIds?: string[]
  firstEvidenceLabel?: string
}

interface StageHandlers {
  onAddRole?: (role: RoleSnapshot) => void
  onRemoveRole?: (role: RoleSnapshot) => void
  onSaveRole?: (role: RoleSnapshot) => void
  onSelectRole?: (role: RoleSnapshot) => boolean | void
  onBubbleClick?: (bubble: StageSpeechBubble) => void
  onBubbleEvidenceClick?: (bubble: StageSpeechBubble, event: MouseEvent) => void
}

let handlers: StageHandlers = {}

export const stageState = reactive({
  visible: true,
  sceneKey: 'setup',
  cameraMode: 'student-third-person' as StageCameraMode,
  roles: defaultLocalCatalog.roles.slice(0, 1) as RoleSnapshot[],
  catalogRoles: defaultLocalCatalog.roles as RoleSnapshot[],
  inspectedRoleId: undefined as string | undefined,
  turnId: undefined as string | undefined,
  paired: false,
  waiting: false,
  ready: false,
  activeRoleId: undefined as string | undefined,
  thinkingRoleId: undefined as string | undefined,
  linkFromRoleId: undefined as string | undefined,
  linkToRoleId: undefined as string | undefined,
  roleActions: {} as Record<string, CharacterAction>,
  roleEmotions: {} as Record<string, CharacterEmotion>,
  flyInToken: 0,
  flyInInProgress: false,
  speechBubble: null as StageSpeechBubble | null,
  editable: false,
  condensedProgress: 0,
})

export type ConfigureStageOptions = Partial<typeof stageState> & {
  /** @deprecated Ignored; preserved as optional for cross-package callers */
  studentCallout?: boolean
  /** @deprecated Ignored; preserved as optional for cross-package callers */
  roleStripOpen?: boolean
}

export function configureStage(
  options: ConfigureStageOptions,
  nextHandlers: StageHandlers = {},
) {
  const keyChanged = options.sceneKey !== undefined && options.sceneKey !== stageState.sceneKey
  if (options.visible !== undefined) stageState.visible = options.visible
  if (options.sceneKey !== undefined) stageState.sceneKey = options.sceneKey
  if (options.cameraMode !== undefined) stageState.cameraMode = options.cameraMode
  if (options.roles !== undefined) stageState.roles = options.roles
  if (options.catalogRoles !== undefined) stageState.catalogRoles = options.catalogRoles
  stageState.inspectedRoleId = options.inspectedRoleId
  stageState.turnId = options.turnId
  stageState.paired = options.paired ?? false
  stageState.waiting = options.waiting ?? false
  stageState.activeRoleId = options.activeRoleId
  stageState.thinkingRoleId = options.thinkingRoleId
  stageState.linkFromRoleId = options.linkFromRoleId
  stageState.linkToRoleId = options.linkToRoleId
  stageState.roleActions = options.roleActions ?? {}
  stageState.roleEmotions = options.roleEmotions ?? {}
  stageState.speechBubble = options.speechBubble ?? null
  if (options.editable !== undefined) {
    stageState.editable = options.editable
  }
  if (options.condensedProgress !== undefined) stageState.condensedProgress = options.condensedProgress
  else if (keyChanged) stageState.condensedProgress = 0
  handlers = nextHandlers
}

export function triggerStageAddRole(role: RoleSnapshot) {
  handlers.onAddRole?.(role)
}

export function triggerStageRemoveRole(role: RoleSnapshot) {
  handlers.onRemoveRole?.(role)
}

export function triggerStageSaveRole(role: RoleSnapshot) {
  handlers.onSaveRole?.(role)
}

export function triggerStageSelectRole(role: RoleSnapshot): boolean {
  return Boolean(handlers.onSelectRole?.(role))
}

export function triggerStageBubbleClick(bubble: StageSpeechBubble) {
  handlers.onBubbleClick?.(bubble)
}

export function triggerStageBubbleEvidenceClick(bubble: StageSpeechBubble, event: MouseEvent) {
  handlers.onBubbleEvidenceClick?.(bubble, event)
}

export function setCharacterAction(roleId: string, action: CharacterAction) {
  stageState.roleActions = { ...stageState.roleActions, [roleId]: action }
}

export function setCharacterEmotion(roleId: string, emotion: CharacterEmotion) {
  stageState.roleEmotions = { ...stageState.roleEmotions, [roleId]: emotion }
}

let flyInSafetyTimer: number | undefined

export function triggerCinematicFlyIn() {
  stageState.flyInInProgress = true
  stageState.flyInToken++
  if (typeof window !== 'undefined') {
    window.clearTimeout(flyInSafetyTimer)
    flyInSafetyTimer = window.setTimeout(() => {
      stageState.flyInInProgress = false
      flyInSafetyTimer = undefined
    }, 2600)
  }
}

export function finishCinematicFlyIn() {
  if (typeof window !== 'undefined' && flyInSafetyTimer !== undefined) {
    window.clearTimeout(flyInSafetyTimer)
    flyInSafetyTimer = undefined
  }
  stageState.flyInInProgress = false
}
