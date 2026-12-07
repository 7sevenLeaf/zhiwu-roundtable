import { reactive } from 'vue'
import type { RoleSnapshot } from '../domain/interview'
import { defaultLocalCatalog } from './projects'

interface StageHandlers {
  onAddRole?: (role: RoleSnapshot) => void
  onRemoveRole?: (role: RoleSnapshot) => void
  onSaveRole?: (role: RoleSnapshot) => void
}

let handlers: StageHandlers = {}

export const stageState = reactive({
  visible: true,
  sceneKey: 'setup',
  roles: defaultLocalCatalog.roles.slice(0, 3) as RoleSnapshot[],
  catalogRoles: defaultLocalCatalog.roles as RoleSnapshot[],
  activeRoleId: undefined as string | undefined,
  editable: true,
  roleStripOpen: false,
  condensedProgress: 0,
})

export function configureStage(
  options: Partial<Omit<typeof stageState, 'roleStripOpen'>> & { roleStripOpen?: boolean },
  nextHandlers: StageHandlers = {},
) {
  const keyChanged = options.sceneKey !== undefined && options.sceneKey !== stageState.sceneKey
  if (options.visible !== undefined) stageState.visible = options.visible
  if (options.sceneKey !== undefined) stageState.sceneKey = options.sceneKey
  if (options.roles !== undefined) stageState.roles = options.roles
  if (options.catalogRoles !== undefined) stageState.catalogRoles = options.catalogRoles
  stageState.activeRoleId = options.activeRoleId
  if (options.editable !== undefined) {
    stageState.editable = options.editable
    if (!options.editable) stageState.roleStripOpen = false
  }
  if (options.condensedProgress !== undefined) stageState.condensedProgress = options.condensedProgress
  else if (keyChanged) stageState.condensedProgress = 0
  if (options.roleStripOpen !== undefined) stageState.roleStripOpen = options.roleStripOpen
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
