import { computed, reactive, type ComputedRef } from 'vue'

export type ThemeMode = 'light' | 'dark'

const THEME_STORAGE_KEY = 'zhiwu_theme_v1'

function readStoredTheme(): ThemeMode {
  if (typeof window === 'undefined') return 'light'
  try {
    const saved = window.localStorage.getItem(THEME_STORAGE_KEY)
    if (saved === 'dark' || saved === 'light') return saved
  } catch {
    // Ignore restricted storage access.
  }
  return 'light'
}

function writeStoredTheme(mode: ThemeMode): void {
  if (typeof window === 'undefined') return
  try {
    window.localStorage.setItem(THEME_STORAGE_KEY, mode)
  } catch {
    // Ignore storage quota errors.
  }
}

function applyThemeToDocument(mode: ThemeMode): void {
  if (typeof document === 'undefined') return
  const root = document.documentElement
  root.dataset.theme = mode
  root.style.colorScheme = mode
  const themeMeta = document.querySelector<HTMLMetaElement>('meta[name="theme-color"]')
  if (themeMeta) {
    themeMeta.content = mode === 'dark' ? '#0b1220' : '#ffffff'
  }
}

export const themeState = reactive<{ mode: ThemeMode }>({
  mode: readStoredTheme(),
})

export const isDarkTheme = computed(() => themeState.mode === 'dark')

export function setTheme(mode: ThemeMode): ThemeMode {
  const next: ThemeMode = mode === 'dark' ? 'dark' : 'light'
  themeState.mode = next
  writeStoredTheme(next)
  applyThemeToDocument(next)
  return next
}

export function toggleTheme(): ThemeMode {
  return setTheme(themeState.mode === 'dark' ? 'light' : 'dark')
}

export function initTheme(): ThemeMode {
  const mode = readStoredTheme()
  themeState.mode = mode
  applyThemeToDocument(mode)
  return mode
}

export interface UseThemeReturn {
  themeState: typeof themeState
  mode: ComputedRef<ThemeMode>
  isDark: ComputedRef<boolean>
  setTheme: typeof setTheme
  toggleTheme: typeof toggleTheme
}

export function useTheme(): UseThemeReturn {
  return {
    themeState,
    mode: computed(() => themeState.mode),
    isDark: isDarkTheme,
    setTheme,
    toggleTheme,
  }
}

// Apply immediately on module load to avoid a light/dark flash before mount.
applyThemeToDocument(themeState.mode)
