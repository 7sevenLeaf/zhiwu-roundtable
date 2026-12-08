import { reactive } from 'vue'

const INTRO_SEEN_KEY = 'zhiwu:intro-seen:v1'
const LAST_ROUTE_KEY = 'zhiwu:last-roundtable:v1'

function readStorage(key: string): string | null {
  try {
    return localStorage.getItem(key)
  } catch {
    return null
  }
}

function writeStorage(key: string, value: string) {
  try {
    localStorage.setItem(key, value)
  } catch {
    // Ignore storage quota errors
  }
}

const alreadySeen = readStorage(INTRO_SEEN_KEY) === '1'

export const onboardingState = reactive({
  introActive: !alreadySeen,
  hasSeenIntro: alreadySeen,
})

export function completeIntro() {
  onboardingState.introActive = false
  onboardingState.hasSeenIntro = true
  writeStorage(INTRO_SEEN_KEY, '1')
}

export function replayIntro() {
  onboardingState.introActive = true
}

export function recordLastRoundtable(path: string) {
  if (!path.startsWith('/interviews/')) return
  writeStorage(LAST_ROUTE_KEY, path)
}

export function getLastRoundtable(): string | null {
  const saved = readStorage(LAST_ROUTE_KEY)
  return saved && saved.startsWith('/interviews/') ? saved : null
}

export function clearLastRoundtableIfMatches(pathPrefix: string) {
  const saved = readStorage(LAST_ROUTE_KEY)
  if (saved && saved.startsWith(pathPrefix)) {
    try {
      localStorage.removeItem(LAST_ROUTE_KEY)
    } catch {
      // Ignore
    }
  }
}
