import { reactive } from 'vue'

export const headerState = reactive({
  title: '新建圆桌',
  modeLabel: '',
  progressPercent: 0,
  progressText: '',
  showProgress: false,
})

export function resetHeaderState(title = '新建圆桌', modeLabel = '') {
  headerState.title = title
  headerState.modeLabel = modeLabel
  headerState.progressPercent = 0
  headerState.progressText = ''
  headerState.showProgress = false
}
