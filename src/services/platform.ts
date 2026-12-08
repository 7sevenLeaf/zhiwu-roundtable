import { App } from '@capacitor/app'
import { Browser } from '@capacitor/browser'
import { Capacitor } from '@capacitor/core'
import { Network } from '@capacitor/network'
import { ref } from 'vue'

export const online = ref(navigator.onLine)
export const foreground = ref(!document.hidden)

export async function observePlatform(onBack: (canGoBack: boolean) => void) {
  if (!Capacitor.isNativePlatform()) {
    const updateNetwork = () => { online.value = navigator.onLine }
    window.addEventListener('online', updateNetwork)
    window.addEventListener('offline', updateNetwork)
    document.addEventListener('visibilitychange', () => { foreground.value = !document.hidden })
    return
  }
  if (Capacitor.getPlatform() === 'android') {
    await App.addListener('backButton', ({ canGoBack }) => onBack(canGoBack))
  }
  let networkRevision = 0
  let appRevision = 0
  await Promise.all([
    Network.addListener('networkStatusChange', (status) => {
      networkRevision++
      online.value = status.connected
    }),
    App.addListener('appStateChange', (state) => {
      appRevision++
      foreground.value = state.isActive
    }),
  ])
  const network = networkRevision
  const app = appRevision
  const [status, state] = await Promise.all([Network.getStatus(), App.getState()])
  if (networkRevision === network) online.value = status.connected
  if (appRevision === app) foreground.value = state.isActive
}

export function closeDetail() {
  const dialog = document.querySelector<HTMLDialogElement>('dialog[open]')
  if (dialog) {
    dialog.close()
    return true
  }
  const transcriptClose = document.querySelector<HTMLButtonElement>('[data-transcript-close]')
  if (transcriptClose) {
    transcriptClose.click()
    return true
  }
  const roleDrawerClose = document.querySelector<HTMLButtonElement>('[data-role-drawer-close]')
  if (roleDrawerClose) {
    roleDrawerClose.click()
    return true
  }
  const sidebarClose = document.querySelector<HTMLButtonElement>('[data-sidebar-close]')
  if (sidebarClose) {
    sidebarClose.click()
    return true
  }
  const roleStripToggle = document.querySelector<HTMLButtonElement>('[data-role-strip-toggle][aria-expanded="true"]')
  if (roleStripToggle && document.querySelector('[data-role-strip-open]')) {
    roleStripToggle.click()
    return true
  }
  const expanded = document.querySelector<HTMLButtonElement>('[data-turn-detail][aria-expanded="true"]')
  if (!expanded) return false
  expanded.click()
  expanded.focus({ preventScroll: true })
  return true
}

export async function openPublicSource(value: string) {
  const url = new URL(value)
  if (url.protocol !== 'https:' || url.username || url.password) return
  if (Capacitor.isNativePlatform()) await Browser.open({ url: url.href })
  else window.open(url.href, '_blank', 'noopener,noreferrer')
}
