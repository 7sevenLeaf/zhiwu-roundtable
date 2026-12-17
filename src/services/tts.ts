import { reactive } from 'vue'
import { getRoleTheme } from './roleTheme'

const hasSpeechApi = typeof window !== 'undefined'
  && typeof window.speechSynthesis !== 'undefined'
  && typeof SpeechSynthesisUtterance !== 'undefined'

export const ttsState = reactive({
  supported: hasSpeechApi,
  speakingKey: null as string | null,
  speakingRoleId: null as string | null,
  autoSpeak: false,
  rateMultiplier: 1,
  voicesReady: false,
})

let cachedVoices: SpeechSynthesisVoice[] = []
let playGeneration = 0

function refreshVoices(): SpeechSynthesisVoice[] {
  if (!hasSpeechApi) return []
  try {
    const list = window.speechSynthesis.getVoices()
    if (list.length) {
      cachedVoices = list
      ttsState.voicesReady = true
    }
  } catch {
    // Ignore restricted WebView voice queries
  }
  return cachedVoices
}

if (hasSpeechApi) {
  refreshVoices()
  try {
    window.speechSynthesis.addEventListener?.('voiceschanged', refreshVoices)
  } catch {
    // Fallback for browsers where addEventListener is unavailable on SpeechSynthesis
  }
}

const FEMALE_VOICE_RE = /(xiaoxiao|xiaoyi|xiaoxuan|xiaohan|xiaomeng|xiaomo|xiaoqiu|xiaorui|xiaoshuang|xiaoyan|xiaoyou|huihui|yaoyao|ting-?ting|mei-?jia|sin-?ji|lili|female|女)/i
const MALE_VOICE_RE = /(yunxi|yunjian|yunyang|yunfeng|yunhao|yunxia|yunye|yunze|kangkang|male|男)/i

function stableHash(str: string): number {
  let h = 0
  for (let i = 0; i < str.length; i++) {
    h = ((h << 5) - h + str.charCodeAt(i)) | 0
  }
  return Math.abs(h)
}

function pickVoiceForRole(roleId: string, genderHint: 'female' | 'male' | 'neutral'): SpeechSynthesisVoice | null {
  const voices = cachedVoices.length ? cachedVoices : refreshVoices()
  if (!voices.length) return null

  const zhVoices = voices.filter((v) => /^zh/i.test(v.lang))
  const pool = zhVoices.length ? zhVoices : voices
  if (!pool.length) return null

  const cnVoices = pool.filter((v) => /zh[-_]cn/i.test(v.lang))
  const preferredPool = cnVoices.length ? cnVoices : pool

  let genderFiltered: SpeechSynthesisVoice[] = []
  if (genderHint === 'female') {
    genderFiltered = preferredPool.filter((v) => FEMALE_VOICE_RE.test(`${v.name} ${v.voiceURI}`))
  } else if (genderHint === 'male') {
    genderFiltered = preferredPool.filter((v) => MALE_VOICE_RE.test(`${v.name} ${v.voiceURI}`))
  }

  const candidates = genderFiltered.length ? genderFiltered : preferredPool
  const idx = stableHash(roleId) % candidates.length
  return candidates[idx] ?? candidates[0] ?? null
}

function sanitizeForSpeech(text: string): string {
  return text
    .replace(/https?:\/\/\S+/g, '')
    .replace(/[*_`#>~[\]]+/g, '')
    .replace(/\s+/g, ' ')
    .trim()
}

export function stopSpeech(): void {
  playGeneration++
  ttsState.speakingKey = null
  ttsState.speakingRoleId = null
  if (!hasSpeechApi) return
  try {
    window.speechSynthesis.cancel()
  } catch {
    // Ignore cancellation failures in restricted environments
  }
}

export function speakRoleText(
  key: string,
  text: string,
  roleId: string,
  roleName?: string,
): boolean {
  if (!hasSpeechApi) return false
  const clean = sanitizeForSpeech(text)
  if (!clean) return false

  stopSpeech()
  const ticket = ++playGeneration
  const theme = getRoleTheme(roleId, roleName)
  const voice = pickVoiceForRole(roleId, theme.voiceProfile.genderHint)

  try {
    const utterance = new SpeechSynthesisUtterance(clean)
    utterance.lang = voice?.lang || 'zh-CN'
    if (voice) utterance.voice = voice
    utterance.pitch = Math.max(0.6, Math.min(1.6, theme.voiceProfile.pitch))
    utterance.rate = Math.max(0.6, Math.min(1.8, theme.voiceProfile.rate * ttsState.rateMultiplier))

    utterance.onstart = () => {
      if (ticket !== playGeneration) return
      ttsState.speakingKey = key
      ttsState.speakingRoleId = roleId
    }
    utterance.onend = () => {
      if (ticket !== playGeneration) return
      ttsState.speakingKey = null
      ttsState.speakingRoleId = null
    }
    utterance.onerror = () => {
      if (ticket !== playGeneration) return
      ttsState.speakingKey = null
      ttsState.speakingRoleId = null
    }

    ttsState.speakingKey = key
    ttsState.speakingRoleId = roleId
    window.speechSynthesis.speak(utterance)
    return true
  } catch {
    if (ticket === playGeneration) {
      ttsState.speakingKey = null
      ttsState.speakingRoleId = null
    }
    return false
  }
}

export function toggleSpeak(
  key: string,
  text: string,
  roleId: string,
  roleName?: string,
): boolean {
  if (ttsState.speakingKey === key) {
    stopSpeech()
    return false
  }
  return speakRoleText(key, text, roleId, roleName)
}

export function setAutoSpeak(enabled: boolean): void {
  ttsState.autoSpeak = Boolean(enabled)
  if (!ttsState.autoSpeak) {
    stopSpeech()
  }
}

export function setSpeechRate(multiplier: number): void {
  if (!Number.isFinite(multiplier)) return
  ttsState.rateMultiplier = Math.max(0.75, Math.min(1.5, Math.round(multiplier * 20) / 20))
}

export function previewRoleVoice(roleId: string, roleName?: string, text?: string): boolean {
  const theme = getRoleTheme(roleId, roleName)
  const sample = text?.trim() || theme.selfIntro
  return toggleSpeak(`preview:${roleId}`, sample, roleId, roleName)
}
