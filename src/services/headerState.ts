import { reactive } from 'vue'

export const headerState = reactive({
  title: '',
  progressPercent: 0,
  progressText: '',
  showProgress: false,
})

export function resetHeaderState(title = '') {
  headerState.title = title
  headerState.progressPercent = 0
  headerState.progressText = ''
  headerState.showProgress = false
}
