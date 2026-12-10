import { reactive } from 'vue'

let contextToggleHandler: (() => void) | undefined

export const headerState = reactive({
  title: '',
  progressPercent: 0,
  progressText: '',
  showProgress: false,
  hasContextToggle: false,
  contextOpen: false,
})

export function resetHeaderState(title = '') {
  headerState.title = title
  headerState.progressPercent = 0
  headerState.progressText = ''
  headerState.showProgress = false
  headerState.hasContextToggle = false
  headerState.contextOpen = false
  contextToggleHandler = undefined
}

export function setHeaderContextToggle(handler?: () => void, open = false) {
  contextToggleHandler = handler
  headerState.hasContextToggle = Boolean(handler)
  headerState.contextOpen = open
}

export function triggerHeaderContextToggle() {
  contextToggleHandler?.()
}
