import { Capacitor, registerPlugin } from '@capacitor/core'
import { KeychainAccess, SecureStorage } from '@aparajita/capacitor-secure-storage'
import { z } from 'zod'
import { createSchema } from '../domain/catalog'

const key = 'zhiwu-live-state-v1'
const storageSchema = z.object({
  scope: z.string(),
  accessToken: z.string().min(1),
  sessionId: z.string().min(1).optional(),
  pending: z.object({ key: z.string().min(1), request: createSchema }).optional(),
})
export type LiveStorage = z.infer<typeof storageSchema>

const AndroidStorage = registerPlugin<{
  read(): Promise<{ value: string | null }>
  write(options: { value: string }): Promise<void>
  clear(): Promise<void>
}>('LiveStateStorage')

let memory: LiveStorage | undefined

function readWebSessionStorage(): unknown {
  if (typeof window === 'undefined') return undefined
  try {
    const raw = window.sessionStorage.getItem(key)
    return raw ? JSON.parse(raw) : undefined
  } catch {
    return undefined
  }
}

function writeWebSessionStorage(record: LiveStorage | null): void {
  if (typeof window === 'undefined') return
  try {
    if (record === null) window.sessionStorage.removeItem(key)
    else window.sessionStorage.setItem(key, JSON.stringify(record))
  } catch {
    // Ignore restricted storage contexts
  }
}

export async function loadLiveStorage(scope: string) {
  let raw: unknown = memory
  if (Capacitor.getPlatform() === 'android') {
    const { value } = await AndroidStorage.read()
    raw = value === null ? null : JSON.parse(value)
  } else if (Capacitor.getPlatform() === 'ios') {
    raw = await SecureStorage.get(key, false, false)
  } else if (raw == null) {
    raw = readWebSessionStorage()
    if (raw != null) {
      const restored = storageSchema.safeParse(raw)
      if (restored.success) memory = restored.data
    }
  }
  if (raw == null) return undefined
  const parsed = storageSchema.safeParse(raw)
  if (!parsed.success) throw new Error('本机访谈记录无法读取。')
  return parsed.data.scope === scope ? parsed.data : undefined
}

export async function saveLiveStorage(record: LiveStorage) {
  if (Capacitor.getPlatform() === 'android') {
    await AndroidStorage.write({ value: JSON.stringify(record) })
  } else if (Capacitor.getPlatform() === 'ios') {
    await SecureStorage.set(key, record, false, false, KeychainAccess.whenUnlockedThisDeviceOnly)
  } else {
    memory = record
    writeWebSessionStorage(record)
  }
}

export async function clearLiveStorage() {
  if (Capacitor.getPlatform() === 'android') await AndroidStorage.clear()
  else if (Capacitor.getPlatform() === 'ios') await SecureStorage.remove(key, false)
  else {
    memory = undefined
    writeWebSessionStorage(null)
  }
}
